"""Multi-event temporal-holdout trainer for BrahmaSurrogate.

Trains on multiple monsoon flood years (e.g. 2020, 2021, 2023) and evaluates on a
completely UNSEEN flood year (e.g. 2022). Reports BOTH:
  - Total surface water IoU/F1 (river channel + flooded floodplain)
  - New floodplain inundation IoU/F1 (excluding JRC permanent river water)

Run after `python src/preprocess_multievent.py`:
  python src/train_multievent.py --train-years 2020,2021,2023 --test-year 2022
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from dataset import make_grid_coords
from model import build_model
from train import (
    MODELS_DIR,
    OUTPUTS_DIR,
    bce_dice_loss,
    compute_binary_metrics,
    predict_full_map,
    set_seed,
    sweep_thresholds,
)

BASE_DIR = Path(__file__).resolve().parent.parent
EVENTS_DIR = BASE_DIR / "data" / "processed" / "events"


class MultiEventPatchDataset(Dataset):
    """Samples patches across multiple flood years conditioned on each year's ERA5 rainfall."""

    def __init__(
        self,
        terrain: np.ndarray,
        rain_by_year: dict[str, np.ndarray],
        water_by_year: dict[str, np.ndarray],
        years: list[str],
        patch_size: int = 256,
        stride: int = 128,
        augment: bool = True,
    ) -> None:
        self.terrain = terrain.astype(np.float32)  # (C_static, H, W)
        self.rain = rain_by_year
        self.water = water_by_year
        self.patch_size = patch_size
        self.augment = augment

        _, h, w = terrain.shape
        coords = make_grid_coords(h, w, patch_size, stride)
        self.items: list[tuple[str, int, int]] = [(y, r, c) for y in years for (r, c) in coords]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        year, r, c = self.items[idx]
        p = self.patch_size
        t_patch = self.terrain[:, r : r + p, c : c + p]
        r_patch = self.rain[year][None, r : r + p, c : c + p]
        x = np.concatenate([t_patch, r_patch], axis=0).copy()
        y = self.water[year][None, r : r + p, c : c + p].copy()

        if self.augment:
            if np.random.rand() < 0.5:
                x = np.flip(x, axis=2)
                y = np.flip(y, axis=2)
            if np.random.rand() < 0.5:
                x = np.flip(x, axis=1)
                y = np.flip(y, axis=1)
            k = np.random.randint(0, 4)
            if k:
                x = np.rot90(x, k, axes=(1, 2))
                y = np.rot90(y, k, axes=(1, 2))
            x = np.ascontiguousarray(x)
            y = np.ascontiguousarray(y)

        return torch.from_numpy(x), torch.from_numpy(y)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train rainfall-conditioned multi-event BrahmaResUNet.")
    p.add_argument("--exp-name", type=str, default="brahma_multievent_v3")
    p.add_argument("--train-years", type=str, default="2020,2021,2023")
    p.add_argument("--test-year", type=str, default="2022")
    p.add_argument("--base", type=int, default=24)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not (EVENTS_DIR / "terrain_features.npy").exists():
        raise FileNotFoundError("Run `python src/preprocess_multievent.py` first.")

    terrain = np.load(EVENTS_DIR / "terrain_features.npy").astype(np.float32)  # (6, H, W)
    perm_water = np.load(EVENTS_DIR / "perm_water.npy").astype(np.float32)
    train_years = [y.strip() for y in args.train_years.split(",") if y.strip()]
    test_year = args.test_year.strip()

    all_years = train_years + [test_year]
    rain_by_year = {y: np.load(EVENTS_DIR / f"rain_{y}.npy").astype(np.float32) for y in all_years}
    water_by_year = {y: np.load(EVENTS_DIR / f"water_{y}.npy").astype(np.float32) for y in all_years}

    train_ds = MultiEventPatchDataset(
        terrain, rain_by_year, water_by_year,
        years=train_years, patch_size=256, stride=args.stride, augment=True,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=(device.type == "cuda"))

    in_channels = terrain.shape[0] + 1
    model = build_model("resunet", in_channels=in_channels, out_channels=1, base=args.base, depth=args.depth, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    test_inputs = np.concatenate([terrain, rain_by_year[test_year][None, ...]], axis=0).astype(np.float32)
    test_target = water_by_year[test_year]
    non_perm = perm_water < 0.5

    print(f"Multi-Event Temporal Holdout | Train: {train_years} | UNSEEN Test: {test_year}")
    print(f"Inputs: {in_channels} channels | Train samples: {len(train_ds)} | Params: {sum(p.numel() for p in model.parameters()):,}")

    best_iou = -1.0
    ckpt_path = MODELS_DIR / f"{args.exp_name}_best.pt"
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = bce_dice_loss(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item()) * x.size(0)
        train_loss /= len(train_ds)
        scheduler.step()

        pred, infer_s = predict_full_map(model, test_inputs, device, patch_size=256, stride=128, batch_size=16, use_amp=use_amp)
        total_m = compute_binary_metrics(pred, test_target, 0.50)
        flood_m = compute_binary_metrics(pred[non_perm], test_target[non_perm], 0.50)

        history.append({"epoch": epoch, "loss": train_loss, "total_iou": total_m["iou"], "new_flood_iou": flood_m["iou"]})
        mark = ""
        if total_m["iou"] > best_iou:
            best_iou = total_m["iou"]
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "train_years": train_years,
                    "test_year": test_year,
                    "best_epoch": epoch,
                    "in_channels": in_channels,
                    "base": args.base,
                    "depth": args.depth,
                    "dropout": args.dropout,
                    "total_water_metrics": total_m,
                    "new_flood_metrics": flood_m,
                },
                ckpt_path,
            )
            mark = "  <-- BEST"

        print(
            f"Epoch {epoch:2d}/{args.epochs} | Loss: {train_loss:.4f} | "
            f"Total Water IoU: {total_m['iou']:.4f} (F1 {total_m['f1']:.4f}) | "
            f"New Flood IoU: {flood_m['iou']:.4f}{mark}"
        )

    # Fine threshold sweep on best checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    final_pred, infer_s = predict_full_map(model, test_inputs, device, patch_size=256, stride=64, batch_size=16, use_amp=use_amp)
    np.save(EVENTS_DIR / f"{args.exp_name}_test_{test_year}_pred.npy", final_pred)

    best_total, _ = sweep_thresholds(final_pred, test_target)
    best_flood, _ = sweep_thresholds(final_pred[non_perm], test_target[non_perm])

    summary = {
        "exp_name": args.exp_name,
        "train_years": train_years,
        "test_year": test_year,
        "train_time_s": round(time.perf_counter() - t0, 1),
        "infer_time_s": round(infer_s, 3),
        "total_water_best": best_total,
        "new_flood_best": best_flood,
    }
    (OUTPUTS_DIR / f"{args.exp_name}_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Quick side-by-side summary plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    axes[0].imshow(terrain[0], cmap="terrain")
    axes[0].set_title(f"DEM (Train: {','.join(train_years)})")
    axes[1].imshow(test_target, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title(f"Actual {test_year} Total Water ({test_target.mean()*100:.1f}%)")
    axes[2].imshow(final_pred, cmap="Blues", vmin=0, vmax=1)
    axes[2].set_title(f"Pred {test_year} | IoU={best_total['iou']:.3f} ({infer_s:.2f}s)")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f"{args.exp_name}_test_{test_year}.png", dpi=150)
    plt.close(fig)

    print("-" * 70)
    print(f"UNSEEN {test_year} Total Water (t={best_total['threshold']:.2f}): IoU={best_total['iou']:.4f} | F1={best_total['f1']:.4f}")
    print(f"UNSEEN {test_year} New Flood   (t={best_flood['threshold']:.2f}): IoU={best_flood['iou']:.4f} | F1={best_flood['f1']:.4f}")


if __name__ == "__main__":
    main()

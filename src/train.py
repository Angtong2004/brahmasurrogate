"""Leak-free, AMP-accelerated training pipeline for BrahmaSurrogate.

Features:
- Strict zero-overlap spatial block split (never leaks overlapping val pixels into train).
- Exact global validation metrics (IoU, F1/Dice, Precision, Recall, threshold sweep)
  computed via smooth Hann-blended sliding-window inference strictly on the held-out
  validation region.
- Reproducible CLI experiments for hackathon ablation tables.
- Saves best checkpoint WITH full config/metadata, plus curves PNG and metrics JSON.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import FloodPatchDataset, make_grid_coords, make_spatial_split
from model import build_model

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_blend_window(patch_size: int, eps: float = 0.05) -> np.ndarray:
    """2D raised-cosine (Hann) window to eliminate patch tiling seams during inference."""
    w1d = np.hanning(patch_size).astype(np.float32)
    w2d = np.outer(w1d, w1d)
    return np.clip(w2d, eps, 1.0).astype(np.float32)


@torch.no_grad()
def predict_full_map(
    model: nn.Module,
    inputs: np.ndarray,
    device: torch.device,
    patch_size: int = 256,
    stride: int = 128,
    batch_size: int = 16,
    use_amp: bool = True,
) -> tuple[np.ndarray, float]:
    """Fast batched AMP sliding-window inference with 2D Hann blending."""
    model.eval()
    _, h, w = inputs.shape
    coords = make_grid_coords(h, w, patch_size, stride)
    window = make_blend_window(patch_size)

    pred_sum = np.zeros((h, w), dtype=np.float32)
    weight_sum = np.zeros((h, w), dtype=np.float32)

    use_cuda_amp = use_amp and device.type == "cuda"
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for i in range(0, len(coords), batch_size):
        batch_coords = coords[i : i + batch_size]
        batch_np = np.stack(
            [inputs[:, r : r + patch_size, c : c + patch_size] for r, c in batch_coords],
            axis=0,
        )
        x = torch.from_numpy(batch_np).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_cuda_amp):
            probs = torch.sigmoid(model(x)).squeeze(1).float().cpu().numpy()

        for (r, c), p in zip(batch_coords, probs):
            pred_sum[r : r + patch_size, c : c + patch_size] += p * window
            weight_sum[r : r + patch_size, c : c + patch_size] += window

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return (pred_sum / np.maximum(weight_sum, 1e-6)).astype(np.float32), elapsed


def compute_binary_metrics(pred: np.ndarray, target: np.ndarray, thresh: float) -> dict[str, float]:
    p = pred >= thresh
    t = target > 0.5
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    tn = int((~p & ~t).sum())

    iou = tp / (tp + fp + fn + 1e-8)
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2.0 * tp / (2.0 * tp + fp + fn + 1e-8)
    spec = tn / (tn + fp + 1e-8)
    bal_acc = 0.5 * (rec + spec)
    return {
        "threshold": float(thresh),
        "iou": float(iou),
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "balanced_acc": float(bal_acc),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def sweep_thresholds(pred: np.ndarray, target: np.ndarray, thresholds: list[float] | None = None) -> tuple[dict, list[dict]]:
    if thresholds is None:
        thresholds = [round(x, 2) for x in np.arange(0.20, 0.71, 0.05)]
    table = [compute_binary_metrics(pred, target, t) for t in thresholds]
    best = max(table, key=lambda m: m["iou"])
    return best, table


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    smooth = 1.0
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2.0 * inter + smooth) / (denom + smooth)
    return bce + (1.0 - dice.mean())


def focal_dice_loss(logits: torch.Tensor, target: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
    bce_per_px = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(target > 0.5, probs, 1.0 - probs)
    focal = (((1.0 - pt) ** gamma) * bce_per_px).mean()
    smooth = 1.0
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2.0 * inter + smooth) / (denom + smooth)
    return focal + (1.0 - dice.mean())


def save_curves(history: list[dict], out_path: Path, title: str) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["val_iou"] for h in history], marker="o", color="tab:blue", label="Val IoU (strict)")
    axes[1].plot(epochs, [h["val_f1"] for h in history], marker="s", color="tab:green", label="Val F1 (strict)")
    axes[1].set_title("Held-Out Spatial Region Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train BrahmaSurrogate flood model (leak-free).")
    p.add_argument("--exp-name", type=str, default="brahma_resunet_v2")
    p.add_argument("--input", type=str, default="input_stack_v2.npy")
    p.add_argument("--train-target", type=str, default="flood_mask_aligned.npy")
    p.add_argument("--eval-target", type=str, default="flood_mask_aligned.npy")
    p.add_argument("--channels", type=str, default="0,1,2,3,4", help="Comma-separated channel indices (default drops single-event rain ch5).")
    p.add_argument("--arch", type=str, default="resunet", choices=["resunet", "legacy"])
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--base", type=int, default=24)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--patch-size", type=int, default=256)
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--val-frac", type=float, default=0.2)
    p.add_argument("--val-band", type=str, default="center_east", choices=["west", "center_west", "center", "center_east", "east"])
    p.add_argument("--buffer-px", type=int, default=0)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--loss", type=str, default="bce_dice", choices=["bce_dice", "focal_dice"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-aug", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    inputs_all = np.load(DATA_DIR / args.input).astype(np.float32)
    train_target = np.load(DATA_DIR / args.train_target).astype(np.float32)
    eval_target = np.load(DATA_DIR / args.eval_target).astype(np.float32)

    meta_path = DATA_DIR / "feature_meta.json"
    all_channel_names = json.loads(meta_path.read_text())["channels"] if meta_path.exists() else [f"ch{i}" for i in range(inputs_all.shape[0])]

    ch_idx = [int(x.strip()) for x in args.channels.split(",") if x.strip() != ""]
    sel_names = [all_channel_names[i] if i < len(all_channel_names) else f"ch{i}" for i in ch_idx]
    inputs_sel = inputs_all[ch_idx]

    _, h, w = inputs_sel.shape
    train_coords, val_mask, (val_c0, val_c1) = make_spatial_split(
        h, w,
        patch_size=args.patch_size,
        stride=args.stride,
        val_frac=args.val_frac,
        val_band=args.val_band,
        buffer_px=args.buffer_px,
    )

    print(f"Experiment: {args.exp_name} | Device: {device}")
    print(f"Arch: {args.arch} (depth={args.depth}, base={args.base}, dropout={args.dropout})")
    print(f"Channels ({len(ch_idx)}): {sel_names}")
    print(f"Train target: {args.train_target} | Eval target (raw honest): {args.eval_target}")
    print(f"Spatial split: val_band={args.val_band} cols=[{val_c0}:{val_c1}] ({val_mask.mean()*100:.1f}% px, flood={eval_target[val_mask].mean()*100:.2f}%)")
    print(f"Train patches (ZERO overlap with val): {len(train_coords)} | Augment: {not args.no_aug}")

    train_ds = FloodPatchDataset(
        inputs=inputs_sel,
        targets=train_target,
        coords=train_coords,
        patch_size=args.patch_size,
        augment=not args.no_aug,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = build_model(
        arch=args.arch,
        in_channels=len(ch_idx),
        out_channels=1,
        base=args.base,
        depth=args.depth,
        dropout=args.dropout,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = bce_dice_loss if args.loss == "bce_dice" else focal_dice_loss

    best_iou = -1.0
    best_epoch = -1
    best_val_metrics: dict = {}
    history: list[dict] = []
    ckpt_path = MODELS_DIR / f"{args.exp_name}_best.pt"

    val_tgt_flat = eval_target[val_mask]
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += float(loss.item()) * x.size(0)
        train_loss /= len(train_ds)
        scheduler.step()

        # Global leak-free validation via smooth blended prediction masked strictly to val_mask
        full_pred, _ = predict_full_map(
            model, inputs_sel, device,
            patch_size=args.patch_size, stride=args.stride,
            batch_size=16, use_amp=use_amp,
        )
        val_pred_flat = full_pred[val_mask]
        best_ep, _ = sweep_thresholds(val_pred_flat, val_tgt_flat, [0.35, 0.40, 0.45, 0.50, 0.55])

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_iou": best_ep["iou"],
            "val_f1": best_ep["f1"],
            "val_thresh": best_ep["threshold"],
            "lr": float(scheduler.get_last_lr()[0]),
        }
        history.append(row)

        marker = ""
        if best_ep["iou"] > best_iou:
            best_iou = best_ep["iou"]
            best_epoch = epoch
            best_val_metrics = best_ep
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": {
                        "exp_name": args.exp_name,
                        "input": args.input,
                        "train_target": args.train_target,
                        "eval_target": args.eval_target,
                        "channels": ch_idx,
                        "channel_names": sel_names,
                        "arch": args.arch,
                        "depth": args.depth,
                        "base": args.base,
                        "dropout": args.dropout,
                        "patch_size": args.patch_size,
                        "stride": args.stride,
                        "val_frac": args.val_frac,
                        "val_band": args.val_band,
                        "buffer_px": args.buffer_px,
                        "loss": args.loss,
                        "seed": args.seed,
                        "n_params": n_params,
                    },
                    "best_epoch": best_epoch,
                    "val_col_range": [val_c0, val_c1],
                    "best_threshold": best_ep["threshold"],
                    "val_metrics": best_ep,
                },
                ckpt_path,
            )
            marker = "  <-- BEST"

        print(
            f"Epoch {epoch:2d}/{args.epochs} | Loss: {train_loss:.4f} | "
            f"Val IoU: {best_ep['iou']:.4f} | F1: {best_ep['f1']:.4f} | "
            f"t={best_ep['threshold']:.2f} | LR: {row['lr']:.6f}{marker}"
        )

    train_time = time.perf_counter() - t_start

    # Final fine-grained threshold sweep on best checkpoint
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    final_pred, infer_time = predict_full_map(
        model, inputs_sel, device,
        patch_size=args.patch_size, stride=args.stride,
        batch_size=16, use_amp=use_amp,
    )
    final_best, final_table = sweep_thresholds(final_pred[val_mask], val_tgt_flat)
    full_metrics = compute_binary_metrics(final_pred, eval_target, final_best["threshold"])

    # Update checkpoint with fine-grained best threshold & metrics
    ckpt["best_threshold"] = final_best["threshold"]
    ckpt["val_metrics"] = final_best
    ckpt["full_metrics"] = full_metrics
    torch.save(ckpt, ckpt_path)

    curves_path = OUTPUTS_DIR / f"{args.exp_name}_curves.png"
    save_curves(history, curves_path, f"{args.exp_name} — Best Val IoU: {final_best['iou']:.4f} (ep {best_epoch})")

    summary = {
        "exp_name": args.exp_name,
        "config": ckpt["config"],
        "best_epoch": best_epoch,
        "train_time_s": round(train_time, 2),
        "infer_time_s": round(infer_time, 3),
        "val_col_range": [val_c0, val_c1],
        "val_metrics_best": final_best,
        "full_metrics_at_val_thresh": full_metrics,
        "val_threshold_sweep": final_table,
    }
    json_path = OUTPUTS_DIR / f"{args.exp_name}_metrics.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("-" * 70)
    print(f"Done in {train_time:.1f}s | Best epoch: {best_epoch} | Infer (full 1620x3240): {infer_time:.3f}s")
    print(
        f"STRICT HELD-OUT VAL  (t={final_best['threshold']:.2f}): "
        f"IoU={final_best['iou']:.4f} | F1={final_best['f1']:.4f} | "
        f"P={final_best['precision']:.4f} | R={final_best['recall']:.4f}"
    )
    print(
        f"FULL SCENE REFERENCE (t={full_metrics['threshold']:.2f}): "
        f"IoU={full_metrics['iou']:.4f} | F1={full_metrics['f1']:.4f}"
    )
    print(f"Saved: {ckpt_path.name}, {curves_path.name}, {json_path.name}")


if __name__ == "__main__":
    main()

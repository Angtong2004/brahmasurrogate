"""Inspect held-out validation patches (low / medium / high flood) for any checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import make_grid_coords
from model import build_model

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize representative held-out validation patches.")
    p.add_argument("--ckpt", type=str, default="models/brahma_resunet_v2_best.pt")
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt_path = BASE_DIR / args.ckpt
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    ps = cfg["patch_size"]
    val_c0, val_c1 = ckpt["val_col_range"]

    inputs_all = np.load(DATA_DIR / cfg["input"]).astype(np.float32)
    inputs_sel = inputs_all[cfg["channels"]]
    target = np.load(DATA_DIR / cfg["eval_target"]).astype(np.float32)

    model = build_model(
        arch=cfg["arch"],
        in_channels=len(cfg["channels"]),
        out_channels=1,
        base=cfg["base"],
        depth=cfg["depth"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Collect non-overlapping patches strictly inside the held-out val region
    all_coords = make_grid_coords(target.shape[0], val_c1 - val_c0, ps, ps)
    val_coords = [(r, c + val_c0) for r, c in all_coords]
    val_coords.sort(key=lambda rc: float(target[rc[0] : rc[0] + ps, rc[1] : rc[1] + ps].mean()))

    # Pick low (~20th pct), median, and high (~max) flood patches
    picks = [
        ("Low Flood", val_coords[max(0, len(val_coords) // 5)]),
        ("Median Flood", val_coords[len(val_coords) // 2]),
        ("High Flood", val_coords[-1]),
    ]

    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    for row_i, (label, (r, c)) in enumerate(picks):
        x = inputs_sel[:, r : r + ps, c : c + ps]
        y = target[r : r + ps, c : c + ps]
        with torch.no_grad():
            pred = torch.sigmoid(model(torch.from_numpy(x).unsqueeze(0))).squeeze().numpy()

        axes[row_i, 0].imshow(inputs_all[0, r : r + ps, c : c + ps], cmap="terrain", vmin=0, vmax=1)
        axes[row_i, 0].set_title(f"{label} — DEM (r={r}, c={c})")
        axes[row_i, 1].imshow(y, cmap="Blues", vmin=0, vmax=1)
        axes[row_i, 1].set_title(f"Actual SAR ({y.mean()*100:.1f}% flood)")
        axes[row_i, 2].imshow(pred, cmap="Blues", vmin=0, vmax=1)
        axes[row_i, 2].set_title(f"Pred Prob ({pred.min():.2f}–{pred.max():.2f})")
        for ax in axes[row_i]:
            ax.axis("off")

    fig.suptitle(f"Held-Out Validation Patches — {cfg['exp_name']} (t={ckpt['best_threshold']:.2f})", fontsize=13)
    plt.tight_layout()
    out_path = OUTPUTS_DIR / f"{cfg['exp_name']}_val_patches.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")
    if not args.no_show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

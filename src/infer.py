"""Batched, seam-free GPU inference & publication-ready figure generator for BrahmaSurrogate."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
from matplotlib.colors import ListedColormap

from model import build_model
from train import compute_binary_metrics, predict_full_map, sweep_thresholds

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run smooth batched inference and build 4-panel result map.")
    p.add_argument("--ckpt", type=str, default="models/brahma_resunet_v2_best.pt")
    p.add_argument("--stride", type=int, default=64, help="Inference stride (smaller = even smoother blending).")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = BASE_DIR / args.ckpt
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    cfg = ckpt["config"]
    exp_name = cfg["exp_name"]
    ch_idx = cfg["channels"]
    patch_size = cfg["patch_size"]
    val_c0, val_c1 = ckpt["val_col_range"]
    best_thresh = float(ckpt["best_threshold"])

    inputs_all = np.load(DATA_DIR / cfg["input"]).astype(np.float32)
    inputs_sel = inputs_all[ch_idx]
    target = np.load(DATA_DIR / cfg["eval_target"]).astype(np.float32)

    _, h, w = inputs_sel.shape
    val_mask = np.zeros((h, w), dtype=bool)
    val_mask[:, val_c0:val_c1] = True

    model = build_model(
        arch=cfg["arch"],
        in_channels=len(ch_idx),
        out_channels=1,
        base=cfg["base"],
        depth=cfg["depth"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    # Warm-up pass for accurate CUDA timing
    with torch.no_grad():
        dummy = torch.zeros(1, len(ch_idx), patch_size, patch_size, device=device)
        _ = model(dummy)

    full_pred, elapsed = predict_full_map(
        model,
        inputs_sel,
        device,
        patch_size=patch_size,
        stride=args.stride,
        batch_size=args.batch_size,
        use_amp=(device.type == "cuda"),
    )

    np.save(DATA_DIR / f"{exp_name}_pred.npy", full_pred)

    val_metrics = compute_binary_metrics(full_pred[val_mask], target[val_mask], best_thresh)
    full_metrics = compute_binary_metrics(full_pred, target, best_thresh)
    _, sweep = sweep_thresholds(full_pred[val_mask], target[val_mask])

    print(f"Checkpoint: {ckpt_path.name} ({cfg['n_params']:,} params)")
    print(f"Full 1620x3240 inference (stride={args.stride}, bs={args.batch_size}): {elapsed:.3f}s on {device}")
    print(f"Pred prob range: {full_pred.min():.4f} to {full_pred.max():.4f} (mean {full_pred.mean():.4f})")
    print(f"\nSTRICT HELD-OUT VAL  (cols {val_c0}:{val_c1}, t={best_thresh:.2f}):")
    print(f"  IoU={val_metrics['iou']:.4f} | F1={val_metrics['f1']:.4f} | P={val_metrics['precision']:.4f} | R={val_metrics['recall']:.4f}")
    print(f"FULL SCENE REFERENCE (t={best_thresh:.2f}):")
    print(f"  IoU={full_metrics['iou']:.4f} | F1={full_metrics['f1']:.4f} | P={full_metrics['precision']:.4f} | R={full_metrics['recall']:.4f}")

    print("\nHeld-Out Val Threshold Sweep:")
    print("  Thresh |   IoU  |   F1   |  Prec  |  Rec")
    for m in sweep:
        mark = " *" if abs(m["threshold"] - best_thresh) < 1e-6 else ""
        print(f"   {m['threshold']:.2f}  | {m['iou']:.4f} | {m['f1']:.4f} | {m['precision']:.4f} | {m['recall']:.4f}{mark}")

    # Load hillshade for crisp visual context if present
    hs_path = BASE_DIR / "app" / "hillshade.tif"
    hillshade = tifffile.imread(hs_path) if hs_path.exists() else None

    # Error map: 0=TN (light gray), 1=TP (blue), 2=FP (orange), 3=FN (red)
    pred_bin = full_pred >= best_thresh
    tgt_bin = target > 0.5
    err_map = np.zeros_like(target, dtype=np.uint8)
    err_map[pred_bin & tgt_bin] = 1
    err_map[pred_bin & ~tgt_bin] = 2
    err_map[~pred_bin & tgt_bin] = 3
    err_cmap = ListedColormap(["#efefef", "#1f6fb2", "#f59e0b", "#dc2626"])

    fig, axes = plt.subplots(2, 2, figsize=(16, 8.6))

    # Panel 1: DEM (+ subtle hillshade) & Val box
    axes[0, 0].imshow(inputs_all[0], cmap="terrain", vmin=0, vmax=1)
    if hillshade is not None:
        axes[0, 0].imshow(hillshade, alpha=0.28)
    rect = mpatches.Rectangle(
        (val_c0, 0), val_c1 - val_c0, h - 1,
        linewidth=2.2, edgecolor="#dc2626", facecolor="none", linestyle="--",
    )
    axes[0, 0].add_patch(rect)
    axes[0, 0].set_title("Majuli–Jorhat DEM (dashed = held-out val region)")

    # Panel 2: Actual SAR Flood Mask
    axes[0, 1].imshow(target, cmap="Blues", vmin=0, vmax=1)
    rect2 = mpatches.Rectangle(
        (val_c0, 0), val_c1 - val_c0, h - 1,
        linewidth=2.0, edgecolor="#dc2626", facecolor="none", linestyle="--",
    )
    axes[0, 1].add_patch(rect2)
    axes[0, 1].set_title(f"Actual Sentinel-1 SAR Flood Mask (aligned, {target.mean()*100:.1f}%)")

    # Panel 3: Predicted Probability
    im = axes[1, 0].imshow(full_pred, cmap="Blues", vmin=0, vmax=1)
    rect3 = mpatches.Rectangle(
        (val_c0, 0), val_c1 - val_c0, h - 1,
        linewidth=2.0, edgecolor="#dc2626", facecolor="none", linestyle="--",
    )
    axes[1, 0].add_patch(rect3)
    axes[1, 0].set_title(f"{exp_name} Predicted Prob ({elapsed:.2f}s on {device})")
    fig.colorbar(im, ax=axes[1, 0], fraction=0.025, pad=0.02)

    # Panel 4: TP / FP / FN Error Map
    axes[1, 1].imshow(err_map, cmap=err_cmap, vmin=0, vmax=3, interpolation="nearest")
    rect4 = mpatches.Rectangle(
        (val_c0, 0), val_c1 - val_c0, h - 1,
        linewidth=2.0, edgecolor="black", facecolor="none", linestyle="--",
    )
    axes[1, 1].add_patch(rect4)
    axes[1, 1].set_title(f"Error Map @ t={best_thresh:.2f} | Val IoU={val_metrics['iou']:.3f} | Full IoU={full_metrics['iou']:.3f}")
    legend_handles = [
        mpatches.Patch(color="#1f6fb2", label="TP (Hit)"),
        mpatches.Patch(color="#f59e0b", label="FP (False Alarm)"),
        mpatches.Patch(color="#dc2626", label="FN (Missed Flood)"),
        mpatches.Patch(color="#efefef", label="TN (Dry)"),
    ]
    axes[1, 1].legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=8)

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"BrahmaSurrogate — {exp_name} | Strict Val IoU: {val_metrics['iou']:.4f} (F1: {val_metrics['f1']:.4f}) | Full-Scene Inference: {elapsed:.2f}s",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path = OUTPUTS_DIR / f"{exp_name}_map.png"
    plt.savefig(out_path, dpi=160, bbox_inches="tight")
    print(f"\nSaved publication figure to {out_path}")
    if not args.no_show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

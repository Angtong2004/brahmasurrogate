"""Leak-free patch dataset and spatial block splitting for BrahmaSurrogate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"


def make_grid_coords(h: int, w: int, patch_size: int, stride: int) -> list[tuple[int, int]]:
    """Generate top-left (r, c) patch coords covering the entire image including right/bottom edges."""
    rows = list(range(0, max(1, h - patch_size + 1), stride))
    if rows[-1] != h - patch_size:
        rows.append(h - patch_size)
    cols = list(range(0, max(1, w - patch_size + 1), stride))
    if cols[-1] != w - patch_size:
        cols.append(w - patch_size)
    return [(r, c) for r in rows for c in cols]


def make_spatial_split(
    h: int,
    w: int,
    patch_size: int = 256,
    stride: int = 128,
    val_frac: float = 0.2,
    val_band: str = "center_east",
    buffer_px: int = 0,
) -> tuple[list[tuple[int, int]], np.ndarray, tuple[int, int]]:
    """Create a STRICT zero-overlap spatial block split along the West->East axis.

    Why West->East?
        The braided Brahmaputra channel runs SW->NE across the entire scene, so vertical
        bands keep representative river, sandbar, levee, and floodplain physics in BOTH
        train and validation sets.

    Returns:
        train_coords: patch (r, c) list guaranteed to have ZERO pixels inside the val band
                      (plus optional safety buffer_px gap).
        val_mask: boolean array (H, W) marking held-out validation pixels.
        (val_c0, val_c1): column bounds of the held-out validation region.
    """
    val_w = int(round(w * val_frac))
    band_starts = {
        "west": 0,
        "center_west": int(round(w * 0.2)),
        "center": (w - val_w) // 2,
        "center_east": int(round(w * 0.6)),
        "east": w - val_w,
    }
    if val_band not in band_starts:
        raise ValueError(f"Unknown val_band '{val_band}'. Choose from {list(band_starts)}")

    val_c0 = max(0, min(w - val_w, band_starts[val_band]))
    val_c1 = val_c0 + val_w

    val_mask = np.zeros((h, w), dtype=bool)
    val_mask[:, val_c0:val_c1] = True

    excl_c0 = max(0, val_c0 - buffer_px)
    excl_c1 = min(w, val_c1 + buffer_px)

    # Generate train patches strictly on the left and/or right side of the excluded zone
    train_coords: list[tuple[int, int]] = []
    rows = list(range(0, max(1, h - patch_size + 1), stride))
    if rows[-1] != h - patch_size:
        rows.append(h - patch_size)

    def add_col_range(c_start: int, c_end: int) -> None:
        if c_end - c_start < patch_size:
            return
        cols = list(range(c_start, c_end - patch_size + 1, stride))
        if cols[-1] != c_end - patch_size:
            cols.append(c_end - patch_size)
        for r in rows:
            for c in cols:
                train_coords.append((r, c))

    add_col_range(0, excl_c0)
    add_col_range(excl_c1, w)

    # Safety assertion: zero pixel leakage
    for _, c in train_coords:
        assert c + patch_size <= excl_c0 or c >= excl_c1, "Spatial leakage detected!"

    return train_coords, val_mask, (val_c0, val_c1)


class FloodPatchDataset(Dataset):
    """Patch-based PyTorch dataset supporting channel selection, explicit coords, and augmentation."""

    def __init__(
        self,
        inputs: np.ndarray,
        targets: np.ndarray,
        coords: list[tuple[int, int]],
        patch_size: int = 256,
        channel_indices: list[int] | None = None,
        augment: bool = False,
    ) -> None:
        if inputs.ndim != 3:
            raise ValueError(f"Expected inputs shape (C, H, W), got {inputs.shape}")
        if targets.ndim == 2:
            targets = targets[None, ...]

        self.inputs = inputs[channel_indices].astype(np.float32) if channel_indices is not None else inputs.astype(np.float32)
        self.targets = targets.astype(np.float32)
        self.coords = coords
        self.patch_size = patch_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        r, c = self.coords[idx]
        p = self.patch_size
        x = self.inputs[:, r : r + p, c : c + p].copy()
        y = self.targets[:, r : r + p, c : c + p].copy()

        if self.augment:
            # Random dihedral D4 symmetries (valid for DEM/slope/TPI/rain/flood rasters)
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


# Legacy wrapper kept for backwards compatibility
class TerrainPatchDataset(FloodPatchDataset):
    def __init__(
        self,
        patch_size: int = 256,
        stride: int = 128,
        input_path: Path | None = None,
        target_path: Path | None = None,
    ) -> None:
        inp = np.load(input_path or (DATA_DIR / "input_stack.npy")).astype(np.float32)
        tgt = np.load(target_path or (DATA_DIR / "flood_mask.npy")).astype(np.float32)
        _, h, w = inp.shape
        coords = make_grid_coords(h, w, patch_size, stride)
        super().__init__(inp, tgt, coords, patch_size=patch_size, augment=False)


if __name__ == "__main__":
    inp = np.load(DATA_DIR / "input_stack_v2.npy")
    _, h, w = inp.shape
    coords, val_mask, (c0, c1) = make_spatial_split(h, w, patch_size=256, stride=128, val_frac=0.2, val_band="center_east", buffer_px=32)
    print(f"Grid: ({h}, {w}) | Train patches (leak-free): {len(coords)} | Val cols: [{c0}:{c1}] ({val_mask.mean()*100:.1f}% pixels)")

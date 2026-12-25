"""Reproducible preprocessing & physics-informed feature engineering for BrahmaSurrogate.

What this script does:
1. Anchors all paths to the repository root (works regardless of CWD).
2. Reads GeoTIFF georeferencing tags (ModelPixelScaleTag, ModelTiepointTag).
3. Aligns GEE-exported rasters (flood mask, ERA5 rainfall) onto the exact DEM grid
   (fixes the ~2.1 px North / ~0.5 px East offset introduced by GEE dimensions export).
4. Cleans slope NoData (-9999.0) using edge replication (avoids artificial border medians).
5. Computes multi-scale physics-informed terrain features using GPU/CPU separable Gaussian blur:
   - ch0: floodplain-aware log-scaled DEM
   - ch1: log-scaled slope
   - ch2: TPI small (~450 m radius, sigma=15 px) — local channels & sandbars
   - ch3: TPI medium (~1.5 km radius, sigma=50 px) — sub-basins & embankments
   - ch4: TPI large (~4.5 km radius, sigma=150 px) — valley-bottom / HAND proxy
   - ch5: aligned ERA5-Land rainfall (optional for ablation studies)
6. Saves aligned raw flood mask AND a lightly despeckled training mask (evaluation always
   uses the raw aligned mask to stay honest).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tifffile
import torch
import torch.nn.functional as F

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUT_DIR = BASE_DIR / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def read_geotiff(path: Path) -> tuple[np.ndarray, dict]:
    """Read a GeoTIFF array plus minimal affine georeferencing metadata."""
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        arr = page.asarray()
        scale_tag = page.tags.get("ModelPixelScaleTag")
        tie_tag = page.tags.get("ModelTiepointTag")
        meta = {
            "path": str(path.name),
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "scale_x": float(scale_tag.value[0]) if scale_tag else None,
            "scale_y": float(scale_tag.value[1]) if scale_tag else None,
            "tie_x": float(tie_tag.value[3]) if tie_tag else None,
            "tie_y": float(tie_tag.value[4]) if tie_tag else None,
        }
    return arr, meta


def resample_to_reference(
    src_arr: np.ndarray,
    src_meta: dict,
    ref_meta: dict,
    mode: str = "bilinear",
) -> np.ndarray:
    """Resample src_arr onto ref_meta's exact pixel grid using GeoTIFF pixel-center coords."""
    ref_h, ref_w = ref_meta["shape"][:2]
    src_h, src_w = src_arr.shape[:2]

    # Target pixel-center lon/lat
    cols = np.arange(ref_w, dtype=np.float64)
    rows = np.arange(ref_h, dtype=np.float64)
    lon = ref_meta["tie_x"] + (cols + 0.5) * ref_meta["scale_x"]
    lat = ref_meta["tie_y"] - (rows + 0.5) * ref_meta["scale_y"]

    # Map into source fractional pixel coordinates
    src_c = (lon - src_meta["tie_x"]) / src_meta["scale_x"] - 0.5
    src_r = (src_meta["tie_y"] - lat) / src_meta["scale_y"] - 0.5

    # Normalize to [-1, 1] for grid_sample with align_corners=False
    norm_x = (2.0 * (src_c + 0.5) / src_w - 1.0).astype(np.float32)
    norm_y = (2.0 * (src_r + 0.5) / src_h - 1.0).astype(np.float32)

    gy, gx = np.meshgrid(norm_y, norm_x, indexing="ij")
    grid = torch.from_numpy(np.stack([gx, gy], axis=-1)).unsqueeze(0)  # (1, H, W, 2)
    src_t = torch.from_numpy(src_arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)

    out = F.grid_sample(src_t, grid, mode=mode, padding_mode="border", align_corners=False)
    return out.squeeze(0).squeeze(0).numpy().astype(np.float32)


def fill_slope_nodata(slope: np.ndarray, nodata_val: float = -9999.0) -> tuple[np.ndarray, int]:
    """Replace slope NoData values using nearest valid interior edge replication."""
    mask = slope == nodata_val
    count = int(mask.sum())
    clean = slope.astype(np.float32).copy()
    clean[mask] = np.nan

    # Fill 1-pixel outer border from adjacent interior pixels first
    if np.isnan(clean[0, :]).any():
        clean[0, :] = np.where(np.isnan(clean[0, :]), clean[1, :], clean[0, :])
    if np.isnan(clean[-1, :]).any():
        clean[-1, :] = np.where(np.isnan(clean[-1, :]), clean[-2, :], clean[-1, :])
    if np.isnan(clean[:, 0]).any():
        clean[:, 0] = np.where(np.isnan(clean[:, 0]), clean[:, 1], clean[:, 0])
    if np.isnan(clean[:, -1]).any():
        clean[:, -1] = np.where(np.isnan(clean[:, -1]), clean[:, -2], clean[:, -1])

    # Any remaining interior NaNs (if any) fall back to median
    if np.isnan(clean).any():
        med = float(np.nanmedian(clean))
        clean = np.where(np.isnan(clean), med, clean)
    return clean.astype(np.float32), count


def gaussian_blur_2d(arr: np.ndarray, sigma: float, device: torch.device) -> np.ndarray:
    """Fast separable Gaussian blur with reflect padding via PyTorch."""
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    kernel /= kernel.sum()

    k_t = torch.from_numpy(kernel).to(device)
    t = torch.from_numpy(arr.astype(np.float32)).to(device).unsqueeze(0).unsqueeze(0)

    # Horizontal pass
    kh = k_t.view(1, 1, 1, -1)
    t = F.pad(t, (radius, radius, 0, 0), mode="replicate")
    t = F.conv2d(t, kh)

    # Vertical pass
    kv = k_t.view(1, 1, -1, 1)
    t = F.pad(t, (0, 0, radius, radius), mode="replicate")
    t = F.conv2d(t, kv)

    return t.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)


def morphological_despeckle(mask: np.ndarray) -> np.ndarray:
    """Gentle 3x3 isolated-pixel filter (removes single-pixel salt-and-pepper SAR noise).

    Only flips a pixel when at least 7 of its 8 neighbors have the opposite value,
    so thin 1-2 px braided river channels are preserved.
    """
    t = torch.from_numpy((mask > 0.5).astype(np.float32)).unsqueeze(0).unsqueeze(0)
    kernel = torch.ones((1, 1, 3, 3), dtype=torch.float32)
    kernel[0, 0, 1, 1] = 0.0
    neighbor_sum = F.conv2d(F.pad(t, (1, 1, 1, 1), mode="replicate"), kernel)
    out = t.clone()
    out[(t > 0.5) & (neighbor_sum <= 1.0)] = 0.0  # isolated flood speck
    out[(t < 0.5) & (neighbor_sum >= 7.0)] = 1.0  # isolated dry pinhole
    return out.squeeze(0).squeeze(0).numpy().astype(np.float32)


def fill_nan_nearest_border(arr: np.ndarray) -> tuple[np.ndarray, int]:
    """Fill NaNs (e.g. edge gaps in ERA5-Land GEE exports) cleanly without breaking min/max."""
    clean = arr.astype(np.float32).copy()
    nan_count = int(np.isnan(clean).sum())
    if nan_count == 0:
        return clean, 0

    # Forward/backward pass along columns and rows to replicate nearest valid pixel
    h, w = clean.shape
    for r in range(1, h):
        m = np.isnan(clean[r])
        if m.any():
            clean[r, m] = clean[r - 1, m]
    for r in range(h - 2, -1, -1):
        m = np.isnan(clean[r])
        if m.any():
            clean[r, m] = clean[r + 1, m]
    for c in range(1, w):
        m = np.isnan(clean[:, c])
        if m.any():
            clean[m, c] = clean[m, c - 1]
    for c in range(w - 2, -1, -1):
        m = np.isnan(clean[:, c])
        if m.any():
            clean[m, c] = clean[m, c + 1]

    if np.isnan(clean).any():
        clean = np.where(np.isnan(clean), float(np.nanmedian(clean)), clean)
    return clean.astype(np.float32), nan_count


def robust_minmax(arr: np.ndarray, low_pct: float = 1.0, high_pct: float = 99.0) -> tuple[np.ndarray, float, float]:
    lo, hi = np.percentile(arr, [low_pct, high_pct])
    clipped = np.clip(arr, lo, hi)
    norm = (clipped - lo) / (hi - lo + 1e-8)
    return norm.astype(np.float32), float(lo), float(hi)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Preprocessing on device: {device}")

    dem_raw, dem_meta = read_geotiff(RAW_DIR / "dem_majuli.tif")
    slope_raw, slope_meta = read_geotiff(RAW_DIR / "slope_majuli.tif")
    flood_raw, flood_meta = read_geotiff(RAW_DIR / "flood_mask_majuli.tif")
    rain_raw, rain_meta = read_geotiff(RAW_DIR / "rain_majuli_2022.tif")

    dem = dem_raw.astype(np.float32)
    slope, nodata_count = fill_slope_nodata(slope_raw.astype(np.float32), -9999.0)

    # Report and fix geospatial offset
    dx_px = (flood_meta["tie_x"] - dem_meta["tie_x"]) / dem_meta["scale_x"]
    dy_px = (flood_meta["tie_y"] - dem_meta["tie_y"]) / dem_meta["scale_y"]
    print(f"Raw GEE vs DEM origin shift: dX = {dx_px:+.2f} px, dY = {dy_px:+.2f} px")
    print(f"Slope NoData pixels repaired (edge-replicated): {nodata_count}")

    rain_clean, rain_nans = fill_nan_nearest_border(rain_raw)
    print(f"Rain NaN pixels repaired (nearest-valid fill): {rain_nans}")
    flood_aligned = (resample_to_reference(flood_raw > 0, flood_meta, dem_meta, mode="nearest") > 0.5).astype(np.float32)
    rain_aligned = resample_to_reference(rain_clean, rain_meta, dem_meta, mode="bilinear")
    flood_clean = morphological_despeckle(flood_aligned)

    pct_raw = float(flood_aligned.mean() * 100)
    pct_clean = float(flood_clean.mean() * 100)
    changed_pct = float((flood_aligned != flood_clean).mean() * 100)
    print(f"Flood mask aligned positive %: raw={pct_raw:.2f}% | despeckled={pct_clean:.2f}% (changed={changed_pct:.2f}%)")

    # ch0: Floodplain-aware log-scaled DEM (expands 35–120 m Majuli relief)
    dem_floor = float(np.percentile(dem, 0.5))
    dem_log = np.log1p(np.maximum(dem - dem_floor, 0.0))
    dem_norm, dem_lo, dem_hi = robust_minmax(dem_log, 0.5, 99.0)

    # ch1: Log-scaled slope (separates flat channels from gentle levees vs steep hills)
    slope_log = np.log1p(np.maximum(slope, 0.0))
    slope_norm, slp_lo, slp_hi = robust_minmax(slope_log, 0.5, 99.0)

    # ch2-ch4: Multi-scale TPI / Relative Elevation (proxy for HAND & drainage basins)
    print("Computing multi-scale TPI features (sigma=15, 50, 150 px)...")
    tpi_small_m = dem - gaussian_blur_2d(dem, sigma=15.0, device=device)
    tpi_med_m = dem - gaussian_blur_2d(dem, sigma=50.0, device=device)
    tpi_large_m = dem - gaussian_blur_2d(dem, sigma=150.0, device=device)

    tpi_small = (np.clip(tpi_small_m, -15.0, 15.0) / 15.0).astype(np.float32)  # [-1, 1]
    tpi_med = (np.clip(tpi_med_m, -25.0, 25.0) / 25.0).astype(np.float32)      # [-1, 1]
    tpi_large = (np.clip(tpi_large_m, -40.0, 40.0) / 40.0).astype(np.float32)  # [-1, 1]

    # ch5: Aligned ERA5-Land rainfall (min-max normalized)
    rain_min, rain_max = float(rain_aligned.min()), float(rain_aligned.max())
    rain_norm = ((rain_aligned - rain_min) / (rain_max - rain_min + 1e-8)).astype(np.float32)

    input_stack_v2 = np.stack(
        [dem_norm, slope_norm, tpi_small, tpi_med, tpi_large, rain_norm],
        axis=0,
    ).astype(np.float32)

    for i in range(input_stack_v2.shape[0]):
        n_bad = int(np.isnan(input_stack_v2[i]).sum())
        assert n_bad == 0, f"NaNs detected in channel {i}: {n_bad}"
    assert not np.isnan(flood_aligned).any(), "NaNs detected in flood_mask_aligned!"

    np.save(OUT_DIR / "input_stack_v2.npy", input_stack_v2)
    np.save(OUT_DIR / "flood_mask_aligned.npy", flood_aligned)
    np.save(OUT_DIR / "flood_mask_clean.npy", flood_clean)

    # Also print flood % across 5 equal vertical bands so spatial split choice is transparent
    _, w = flood_aligned.shape
    band_w = w // 5
    print("Flood % by West->East vertical band:")
    for i in range(5):
        c0 = i * band_w
        c1 = (i + 1) * band_w if i < 4 else w
        b_pct = float(flood_aligned[:, c0:c1].mean() * 100)
        print(f"  Band {i} (cols {c0:4d}:{c1:4d}): {b_pct:5.2f}%")

    meta = {
        "channels": [
            "dem_log_norm",
            "slope_log_norm",
            "tpi_sigma15_norm",
            "tpi_sigma50_norm",
            "tpi_sigma150_norm",
            "rain_era5_norm",
        ],
        "shape": list(input_stack_v2.shape),
        "dem_floor_m": dem_floor,
        "dem_log_range": [dem_lo, dem_hi],
        "slope_log_range": [slp_lo, slp_hi],
        "rain_mm_range": [rain_min, rain_max],
        "gee_shift_px": {"dx": dx_px, "dy": dy_px},
        "flood_pct_raw": pct_raw,
        "flood_pct_despeckled": pct_clean,
        "speckle_changed_pct": changed_pct,
    }
    with open(OUT_DIR / "feature_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved input_stack_v2.npy {input_stack_v2.shape}, flood_mask_aligned.npy, flood_mask_clean.npy")
    print("Channel stats:")
    for i, name in enumerate(meta["channels"]):
        ch = input_stack_v2[i]
        print(f"  ch{i} ({name:18s}): min={ch.min():+.3f}, med={np.median(ch):+.3f}, max={ch.max():+.3f}, std={ch.std():.3f}")


if __name__ == "__main__":
    main()

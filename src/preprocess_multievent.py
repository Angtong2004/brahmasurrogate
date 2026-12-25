"""Multi-event dataset builder for BrahmaSurrogate (2020–2023 Assam monsoon floods).

Expects the GeoTIFFs exported by gee/export_multi_event.js inside data/raw/:
  - dem_majuli.tif (reference grid)
  - slope_majuli.tif
  - jrc_occurrence_majuli.tif        (0–100 permanent surface water occurrence)
  - water_total_YYYY.tif             (binary total surface water mask)
  - rain_era5_YYYY.tif               (cumulative 30-day antecedent + event rainfall, mm)

Outputs into data/processed/events/:
  - terrain_features.npy             (6, H, W): [dem_log, slope_log, tpi15, tpi50, tpi150, jrc_occ_norm]
  - perm_water.npy                   (H, W): binary JRC permanent water (occurrence >= 50%)
  - rain_YYYY.npy                    (H, W): globally scaled rainfall (consistent across years!)
  - water_YYYY.npy                   (H, W): aligned binary total water mask
  - events_meta.json                 exact metadata & global rainfall scale stats
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from preprocess import (
    BASE_DIR,
    RAW_DIR,
    fill_nan_nearest_border,
    read_geotiff,
    resample_to_reference,
)

PROCESSED_DIR = BASE_DIR / "data" / "processed"
EVENTS_DIR = PROCESSED_DIR / "events"
EVENTS_DIR.mkdir(parents=True, exist_ok=True)


def discover_years(raw_dir: Path) -> list[str]:
    years = []
    for p in sorted(raw_dir.glob("water_total_*.tif")):
        m = re.search(r"water_total_(\d{4})\.tif$", p.name)
        if m:
            y = m.group(1)
            if (raw_dir / f"rain_era5_{y}.tif").exists():
                years.append(y)
    return years


def main() -> None:
    years = discover_years(RAW_DIR)
    if not years:
        print("No multi-event files found yet in data/raw/.")
        print("Run gee/export_multi_event.js in Google Earth Engine and place the downloaded .tif files in data/raw/:")
        print("  - jrc_occurrence_majuli.tif")
        print("  - water_total_2020.tif, rain_era5_2020.tif")
        print("  - water_total_2021.tif, rain_era5_2021.tif")
        print("  - water_total_2022.tif, rain_era5_2022.tif")
        print("  - water_total_2023.tif, rain_era5_2023.tif")
        return

    print(f"Found {len(years)} complete flood events: {years}")
    _, dem_meta = read_geotiff(RAW_DIR / "dem_majuli.tif")

    # Load base 5 terrain features from preprocess.py (run src/preprocess.py first!)
    base_stack_path = PROCESSED_DIR / "input_stack_v2.npy"
    if not base_stack_path.exists():
        raise FileNotFoundError("Run `python src/preprocess.py` first to build input_stack_v2.npy.")
    base_terrain = np.load(base_stack_path)[:5].astype(np.float32)  # (5, H, W)

    # JRC permanent surface water occurrence (optional but strongly recommended)
    jrc_path = RAW_DIR / "jrc_occurrence_majuli.tif"
    if jrc_path.exists():
        jrc_raw, jrc_meta = read_geotiff(jrc_path)
        jrc_clean, jrc_nans = fill_nan_nearest_border(jrc_raw)
        jrc_aligned = resample_to_reference(jrc_clean, jrc_meta, dem_meta, mode="bilinear")
        jrc_occ_norm = np.clip(jrc_aligned / 100.0, 0.0, 1.0).astype(np.float32)
        perm_water = (jrc_aligned >= 50.0).astype(np.float32)
        print(f"JRC occurrence loaded (NaNs fixed: {jrc_nans}) | Permanent water %: {perm_water.mean()*100:.2f}%")
    else:
        print("WARNING: jrc_occurrence_majuli.tif not found; filling channel 5 with zeros.")
        jrc_occ_norm = np.zeros(dem_meta["shape"][:2], dtype=np.float32)
        perm_water = np.zeros(dem_meta["shape"][:2], dtype=np.float32)

    terrain_features = np.concatenate([base_terrain, jrc_occ_norm[None, ...]], axis=0).astype(np.float32)
    np.save(EVENTS_DIR / "terrain_features.npy", terrain_features)
    np.save(EVENTS_DIR / "perm_water.npy", perm_water)

    # Load all rainfall grids first so normalization is GLOBAL across all years
    # (preserves real dry-vs-wet year differences for rainfall conditioning!)
    rain_maps: dict[str, np.ndarray] = {}
    water_maps: dict[str, np.ndarray] = {}
    stats: dict[str, dict] = {}

    for y in years:
        w_raw, w_meta = read_geotiff(RAW_DIR / f"water_total_{y}.tif")
        r_raw, r_meta = read_geotiff(RAW_DIR / f"rain_era5_{y}.tif")

        r_clean, r_nans = fill_nan_nearest_border(r_raw)
        w_aligned = (resample_to_reference(w_raw > 0, w_meta, dem_meta, mode="nearest") > 0.5).astype(np.float32)
        r_aligned = resample_to_reference(r_clean, r_meta, dem_meta, mode="bilinear")

        rain_maps[y] = r_aligned
        water_maps[y] = w_aligned
        stats[y] = {
            "water_pct": float(w_aligned.mean() * 100),
            "new_flood_pct": float(((w_aligned > 0.5) & (perm_water < 0.5)).mean() * 100),
            "rain_min_mm": float(r_aligned.min()),
            "rain_mean_mm": float(r_aligned.mean()),
            "rain_max_mm": float(r_aligned.max()),
            "rain_nans_repaired": r_nans,
            "dx_px": float((w_meta["tie_x"] - dem_meta["tie_x"]) / dem_meta["scale_x"]),
            "dy_px": float((w_meta["tie_y"] - dem_meta["tie_y"]) / dem_meta["scale_y"]),
        }

    # Global rainfall scaling: 0 -> 0 mm, 1 -> 1.1 * max across all events (keeps physical units proportional)
    global_rain_max = float(max(r.max() for r in rain_maps.values()))
    rain_scale_max = global_rain_max * 1.1
    print(f"Global rainfall scale: 0.0 -> {rain_scale_max:.1f} mm")

    for y in years:
        r_norm = np.clip(rain_maps[y] / (rain_scale_max + 1e-8), 0.0, 1.0).astype(np.float32)
        np.save(EVENTS_DIR / f"rain_{y}.npy", r_norm)
        np.save(EVENTS_DIR / f"water_{y}.npy", water_maps[y])
        s = stats[y]
        print(
            f"  {y}: water={s['water_pct']:5.2f}% | new_flood={s['new_flood_pct']:5.2f}% | "
            f"rain={s['rain_mean_mm']:6.1f} mm (range {s['rain_min_mm']:.0f}–{s['rain_max_mm']:.0f}) | "
            f"shift=({s['dx_px']:+.2f}, {s['dy_px']:+.2f}) px"
        )

    meta = {
        "years": years,
        "terrain_channels": [
            "dem_log_norm",
            "slope_log_norm",
            "tpi_sigma15_norm",
            "tpi_sigma50_norm",
            "tpi_sigma150_norm",
            "jrc_occurrence_norm",
        ],
        "dynamic_channel": "rain_global_norm",
        "rain_scale_max_mm": rain_scale_max,
        "perm_water_pct": float(perm_water.mean() * 100),
        "events": stats,
    }
    (EVENTS_DIR / "events_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved multi-event tensors to {EVENTS_DIR}")


if __name__ == "__main__":
    main()

# BrahmaSurrogate

GPU-accelerated deep learning flood surrogate for the **Majuli–Jorhat reach of the Brahmaputra River** (`26.75°–27.20° N, 93.65°–94.55° E`, `1620 × 3240` grid, ~30 m / 1 arc-sec resolution, ~5.25M pixels), built for the **NSM AI for Science Hackathon 2027**.

---

## Verified Benchmark Progression (All Results on RTX 3050 6 GB)

| Stage / Experiment | Model & Features | Validation Protocol | IoU | F1 / Dice | Precision | Recall | Infer (`1620×3240`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| v1 PoC *(PDF)* | 2-lvl U-Net (DEM, Slope, Rain) | Random overlap *(leaked)* | *(0.3144 inflated)* / 0.3322 full | 0.4987 | — | — | 2.57s *(seamed)* |
| `abl_legacy_dem_slope` | 2-lvl U-Net (Log DEM, Log Slope) | Zero-overlap spatial block | 0.2733 | 0.4293 | 0.2988 | 0.7620 | **1.33s** |
| `brahma_resunet_v2` | 4-lvl ResUNet (Log DEM, Slope, 3× TPI) | Zero-overlap spatial block | 0.2903 | 0.4499 | 0.3206 | 0.7543 | 3.23s |
| `abl_resunet_with_rain` | 4-lvl ResUNet (+ 1-event ERA5 Rain) | Zero-overlap spatial block | 0.2835 *(-0.68 pt)* | 0.4418 | — | — | 2.97s |
| **`brahma_multievent_v3`** *(Total Water)* | **4-lvl ResUNet (7 ch: +JRC 1984–2021 + multi-yr ERA5)** | **Temporal Holdout (unseen 2022)** | **0.4999** | **0.6666** | **0.7136** | **0.6254** | **3.51s** *(seamless)* |
| **`brahma_multievent_v3`** *(New Flood only)* | Same model, JRC perm water excluded | **Temporal Holdout (unseen 2022)** | **0.4084** | **0.5800** | **0.5943** | **0.5664** | **3.51s** |

### Physical Rainfall Sensitivity (`brahma_multievent_v3`, unseen 2022 terrain @ `t=0.50`)
- `0.25×`: `23.10%` | `0.50×`: `23.16%` | `0.75×`: `23.80%` | **`1.00×`: `25.56%`** | `1.25×`: `29.00%` | `1.50×`: `29.39%` | `2.00×`: `27.63%` *(slight OOD dip past 2023 max ~1.57×)*

### Key Scientific Findings
1. **Pixel-locked multi-year dataset:** `gee/export_multi_event.js` locks all 9 exports (`2020–2023` + JRC GSW v1.4) to `dem_majuli.tif` with **`(+0.00, +0.00) px` shift** and zero NaNs.
2. **Eliminated spatial & temporal leakage:** JRC occurrence covers `1984–2021` (strictly pre-2022); training uses `2020, 2021, 2023` and testing evaluates on completely unseen **`2022` Assam floods**.
3. **Proved single-event rainfall overfits, multi-year rainfall generalizes:** Adding 1-year rain hurt unseen spatial IoU (`0.2903 → 0.2835`), whereas multi-year ERA5 rain + JRC permanent water jumped IoU to **`0.4999`** (Total Water, **`71.4%` Precision**) and **`0.4084`** (New Floodplain only) with monotonic physical sensitivity from `0.25×` to `1.50×` rainfall.

---

## Project Structure

```text
brahmasurrogate/
├── gee/export_multi_event.js      # Pixel-locked GEE export (JRC + 2020–2023 flood & rain)
├── src/
│   ├── preprocess.py              # Alignment, NaN repair, log-DEM & multi-scale TPI features
│   ├── preprocess_multievent.py   # Multi-year tensor builder (2020–2023 + JRC perm water)
│   ├── dataset.py                 # Leak-free spatial split + D4-augmented patch loader
│   ├── model.py                   # BrahmaResUNet (4-lvl ResUNet) + legacy 2-lvl BrahmaUNet
│   ├── train.py                   # CLI AMP trainer w/ strict global val metrics & ablations
│   ├── train_multievent.py        # Temporal-holdout trainer (train 2020/21/23, test 2022)
│   ├── infer.py                   # Batched Hann-blended inference + 4-panel error map
│   └── visualize.py               # Held-out low / median / high flood patch inspector
├── outputs/                       # Curves, metrics JSONs, publication figures
├── models/                        # Saved checkpoints (with embedded config & thresholds)
└── data/                          # raw/ GeoTIFFs & processed/ NumPy stacks
```

---

## Quickstart (`.venv-gpu`, Python 3.12 + CUDA)

```powershell
# Activate GPU environment
.\.venv-gpu\Scripts\Activate.ps1

# 1. Single-event v2 pipeline
python src/preprocess.py
python src/train.py --exp-name brahma_resunet_v2 --arch resunet --depth 4 --base 24 --channels 0,1,2,3,4 --train-target flood_mask_clean.npy --eval-target flood_mask_aligned.npy --epochs 30
python src/infer.py --ckpt models/brahma_resunet_v2_best.pt --stride 128 --batch-size 16
python src/visualize.py --ckpt models/brahma_resunet_v2_best.pt

# 2. Multi-event v3 upgrade (after running gee/export_multi_event.js and saving .tif files in data/raw/)
python src/preprocess_multievent.py
python src/train_multievent.py --train-years 2020,2021,2023 --test-year 2022
```

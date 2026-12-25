# Spatial-XAI-LSM: Explainable Multi-Source Landslide Susceptibility Mapping

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![CRS](https://img.shields.io/badge/CRS-UTM%2043N%20(EPSG%3A32643)-1F618D)
![Model](https://img.shields.io/badge/Model-Spatial--XAI--XGBoost-B03A2E)
![XAI](https://img.shields.io/badge/Explainability-Native%20TreeSHAP-1E7A56)
![App](https://img.shields.io/badge/Live%20Demo-Streamlit%20%2B%20Folium-FF4B4B?logo=streamlit&logoColor=white)

An end-to-end, leakage-free geospatial machine learning pipeline and interactive Explainable AI (XAI) web application for **30 m Landslide Susceptibility Mapping** across **Wayanad District, Kerala, India ($2,026.4\text{ km}^2$)**.

Conventional ML susceptibility pipelines often rely on single-source elevation rasters, evaluate accuracy with pixel-random splits that leak correlated neighbors, and output opaque risk scores. **Spatial-XAI-LSM** resolves these gaps by fusing **Copernicus DEM topography**, **cloud-masked Sentinel-2 L2A optical indices**, and **OpenStreetMap infrastructure proximity layers**, validating spatial structure with **Global Moran's I** and **VIF**, benchmarking strictly under **Spatial Block Cross-Validation**, and delivering live coordinate-level **TreeSHAP** explanations plus a counterfactual **What-If terrain simulator**.

<p align="center">
  <img src="outputs/05_wayanad_susceptibility_map.png" alt="Wayanad 30m Landslide Susceptibility Map" width="82%">
</p>

---

## Key Highlights

- **Multi-Source 30 m Raster Fusion:** Aligns **12 geospatial bands** across **2,251,534 valid pixels** in metric UTM Zone 43N (`EPSG:32643`) from Copernicus GLO-30 DEM, 12 cloud-free dry-season Sentinel-2 L2A scenes (100% clear coverage), and 18,042 OpenStreetMap road/stream geometries.
- **Formal Geospatial Validation:**
  - **Global Moran's I** (8-NN, 999 permutations) proves severe spatial clustering across labels ($I = 0.5537, Z = 26.06, p = 0.001$) and predictors.
  - **Iterative VIF ($\le 10$)** automatically prunes collinear bands (`ndvi` = 32.81, `tri` = 27.43), retaining 10 independent predictors.
- **+11.3% Multi-Source Ablation Gain:** Strict 5-block `GroupKFold` Spatial Block CV proves fusing Sentinel-2 and OSM lifts Spatial AUC from **0.7306** (DEM-only) to **0.8434** (Full Multi-Source).
- **Spatial Leakage Audit:** Benchmarks classical GIS and ML baselines across Random CV vs. Spatial Block CV, exposing a **3.2%–4.8% spatial leakage gap**.
- **Interactive XAI & What-If Explorer:** Sub-second Streamlit + Folium dashboard supporting live 12-band coordinate probing, exact C++ TreeSHAP plots, counterfactual road-cutting/land-cover sliders, and live held-out spatial block validation (`1.59 ms` on Block 0).

---

## System Pipeline

```text
[1. Multi-Source Data]       Copernicus 30m DEM + Sentinel-2 L2A (STAC) + OSM Roads/Streams + GSI Inventory (221 pts)
          │
          ▼
[2. Geospatial Stack]        Reproject & clip to Wayanad UTM 43N (EPSG:32643) → 12 aligned 30m bands (2.25M pixels)
          │
          ▼
[3. Spatial Validation]      500m buffered sampling (442 pts) → Moran's I (p=0.001) → Iterative VIF (12 → 10 bands) → 5 KMeans Blocks
          │
          ▼
[4. Modeling & Ablation]     3-Stage Spatial Ablation (DEM → +S2 → +OSM) + Random CV vs. Spatial Block CV (FR, LR, RF, Reg. XGBoost)
          │
          ▼
[5. XAI & Live Explorer]     Native C++ TreeSHAP + 5-Class Risk GeoTIFF (5.28 s) + Streamlit/Folium What-If Simulator
```

---

## Geospatial Diagnostics & Results

### 1. Spatial Autocorrelation (Global Moran's I, 8-NN, 999 Permutations)

| Geospatial Layer | Source | Moran's $I$ | $Z$-Score | $p$-Value | Interpretation |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `label` (Landslide) | GSI Inventory | **0.5537** | 26.06 | 0.001 | Strong clustering |
| `elevation` | Copernicus DEM | **0.4420** | 20.45 | 0.001 | Strong clustering |
| `dist_road_m` | OpenStreetMap | **0.3609** | 17.06 | 0.001 | Strong clustering |
| `slope` | Copernicus DEM | **0.3138** | 14.78 | 0.001 | Moderate-strong clustering |
| `dist_stream_m` | OpenStreetMap | **0.2970** | 13.43 | 0.001 | Moderate-strong clustering |
| `ndvi` | Sentinel-2 L2A | **0.1815** | 8.29 | 0.001 | Significant clustering |

> Because neighboring terrain pixels are strongly autocorrelated, standard random CV leaks spatial context. Iterative VIF filtering ($\le 10$) further pruned redundant `ndvi` (VIF `32.81`) and `tri` (VIF `27.43`), leaving 10 independent features (`VIF <= 7.83`).

---

### 2. 3-Stage Geospatial Feature Ablation (Strict Spatial Block CV)

| Ablation Stage | VIF Features | Logistic Reg. AUC | Random Forest AUC | Spatial-XAI-XGB AUC | XGB Spatial F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Stage A:** DEM-Only | 6 | 0.7023 | 0.7359 | 0.7306 | 0.6947 |
| **Stage B:** DEM + Sentinel-2 | 8 | 0.7082 | 0.7764 | 0.7714 | 0.7261 |
| **Stage C:** Full Multi-Source (DEM + S2 + OSM) | 10 | **0.8022** | **0.8438** | **0.8434** | **0.7945** |

<p align="center">
  <img src="outputs/06_geospatial_ablation.png" alt="Geospatial Feature Ablation Study" width="76%">
</p>

---

### 3. Model Benchmark: Random CV vs. Spatial Block CV ($n = 442$)

| Model | Random CV AUC | Spatial Block AUC | Leakage Gap | Spatial F1 | Spatial Recall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Frequency Ratio (GIS) | 0.8222 | 0.7792 | 0.0430 | 0.6943 | 0.6833 |
| Logistic Regression | 0.8499 | 0.8022 | 0.0477 | 0.7448 | 0.7330 |
| Random Forest | **0.8813** | **0.8438** | 0.0375 | 0.7770 | 0.7647 |
| **Spatial-XAI-XGBoost (Proposed)** | 0.8755 | 0.8434 | **0.0321** | **0.7945** | **0.7783** |

* **Why Spatial-XAI-XGBoost:** Regularized shallow depth-2 trees (`max_depth=2`, `reg_lambda=5.0`, `min_child_weight=5`) capture pairwise physical interactions (such as steep slope $\times$ hill-road proximity) without memorizing local blocks—achieving the **highest Spatial F1 (`0.7945`)**, **highest Landslide Recall (`0.7783`)**, **lowest spatial leakage gap (`3.21%`)**, and **48× faster held-out block inference** than Random Forest (`1.59 ms` vs. `76.02 ms` on Block 0).

<p align="center">
  <img src="outputs/02_roc_random_vs_spatial.png" alt="Random vs Spatial Block CV ROC Curves" width="49%">
  <img src="outputs/04_global_shap_summary.png" alt="Global TreeSHAP Terrain Drivers" width="49%">
</p>

---

### 4. Wayanad Full-District Susceptibility Area Breakdown ($2,026.4\text{ km}^2$)

Chunked CPU inference across all **2,251,534** 30 m pixels completes in **5.28 seconds**:

| Susceptibility Class | 30 m Pixels | Area ($\text{km}^2$) | District Share |
| :--- | :---: | :---: | :---: |
| Very Low | 1,029,633 | 926.67 | 45.73% |
| Low | 578,479 | 520.63 | 25.69% |
| Moderate | 308,812 | 277.93 | 13.72% |
| High | 219,906 | 197.92 | 9.77% |
| Very High | 114,704 | 103.23 | 5.09% |
| **Combined High + Very High** | **334,610** | **301.15** | **14.86%** |

---

## Interactive Streamlit Application (`app/demo.py`)

The local web application organizes exploration into three live views:

1. **Live Coordinate Probe & Counterfactual What-If Simulator:** Click any point inside Wayanad to extract all 12 real-time 30 m raster values, compute live risk probability and native C++ TreeSHAP attributions, and drag **Road Distance (`dist_road_m`)**, **Bare Soil Index (`bsi`)**, and **Surface Moisture (`ndwi`)** sliders to simulate hill-road excavation or land-cover change in real time.
2. **Live Held-Out Spatial Block Validation:** Select any held-out geographic block (Blocks 0–4) to run zero-leakage inference with models trained strictly on the other 4 blocks, printing live execution logs, latency, and side-by-side confusion matrices.
3. **Geospatial Diagnostics & Ablation:** Interactive dashboard summarizing Moran's I tests, VIF audit tables, 3-stage ablation gains, leakage bar charts, global TreeSHAP drivers, and district risk area breakdown.

---

## Repository Structure

```text
Spatial-XAI-LSM/
├── app/
│   └── demo.py                         # Interactive Streamlit + Folium explorer & What-If simulator
├── data/
│   ├── raw/                            # Downloaded DEM, Sentinel-2, OSM, & GSI data (gitignored)
│   └── processed/
│       └── dataset.csv                 # Balanced 442-point multi-source dataset with 5 spatial blocks
├── models/
│   ├── area_summary.json               # Wayanad 5-class susceptibility area breakdown
│   ├── metrics_summary.json            # Moran's I, VIF, ablation, and CV benchmark metrics
│   └── oof_predictions.csv             # Random CV and Spatial Block CV out-of-fold probabilities
├── outputs/
│   ├── 01_spatial_blocks_preview.png   # 5 KMeans geographic blocks over Wayanad
│   ├── 02_roc_random_vs_spatial.png    # Side-by-side Random vs. Spatial Block CV ROC curves
│   ├── 03_leakage_gap_bar.png          # Quantified spatial data leakage gap across models
│   ├── 04_global_shap_summary.png      # Global TreeSHAP feature importance ranking
│   ├── 05_wayanad_susceptibility_map.png # Final 30 m 5-class Wayanad susceptibility map
│   └── 06_geospatial_ablation.png      # 3-stage multi-source ablation gain chart
├── src/
│   ├── 00_fetch_data.py                # Fetch Wayanad ADM2 boundary & Copernicus GLO-30 DEM
│   ├── 00_fetch_extras.py              # Stream Sentinel-2 L2A indices & OSM road/stream rasters
│   ├── 01_build_rasters.py             # Derive 7 DEM bands & fuse 12-band UTM terrain_stack.tif
│   ├── 02_sample_dataset.py            # Extract GSI landslides, 500 m buffered absences & spatial blocks
│   ├── 03_train_compare.py             # Moran's I, VIF, ablation, 4-model CV, & TreeSHAP plots
│   └── 04_generate_map.py              # Full-district chunked inference & susceptibility GeoTIFF
├── .gitignore
└── requirements.txt
```

---

## Quick Start (Run Locally on CPU)

> **Prerequisite:** Heavy raster GeoTIFFs (`terrain_stack.tif`, `susceptibility_map.tif`) and raw downloads are excluded from Git via `.gitignore` and regenerated cleanly by scripts `00` through `04`. Place the GSI Pan-India Landslide Inventory parquet file (`gsi_landslides.parquet` from [Bharatlas](https://bharatlas.com/view/gsi_landslide_inventory)) inside `data/raw/` before running.

```bash
# 1. Clone the repository
git clone [https://github.com/Slk2006/Spatial-XAI-LSM.git](https://github.com/Slk2006/Spatial-XAI-LSM.git)
cd Spatial-XAI-LSM

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the full multi-source geospatial & XAI pipeline
python src/00_fetch_data.py
python src/00_fetch_extras.py
python src/01_build_rasters.py
python src/02_sample_dataset.py
python src/03_train_compare.py
python src/04_generate_map.py

# 5. Launch the interactive Streamlit explorer
streamlit run app/demo.py
```

---

## Data Sources & References

### Open Geospatial Datasets
- **Landslide Inventory:** Geological Survey of India (GSI) Pan-India Landslide Inventory via [Bharatlas](https://bharatlas.com/view/gsi_landslide_inventory) (221 unique Wayanad pixels).
- **Elevation & Optical Imagery:** Copernicus GLO-30 DEM and Sentinel-2 L2A streamed via [Microsoft Planetary Computer STAC](https://planetarycomputer.microsoft.com/).
- **Infrastructure Vectors:** Road and stream networks via [OpenStreetMap](https://www.openstreetmap.org/) (`osmnx`).
- **Administrative Boundary:** India ADM2 district polygons via [geoBoundaries](https://github.com/wmgeolab/geoBoundaries).

### Key Literature
- Reichenbach, P., Rossi, M., Malamud, B. D., Mihir, M., & Guzzetti, F. (2018). A review of statistically-based landslide susceptibility models. *Earth-Science Reviews*, 180, 60–91.
- Merghadi, A., Yunus, A. P., Dou, J., et al. (2020). Machine learning methods for landslide susceptibility studies: A comparative overview of algorithm performance. *Earth-Science Reviews*, 207, 103225.
- Ado, M., Amitab, K., Maji, A. K., et al. (2022). Landslide Susceptibility Mapping Using Machine Learning: A Literature Survey. *Remote Sensing*, 14(13), 3029.
- Yao, Z., Chen, M., Zhan, J., et al. (2023). Refined Landslide Susceptibility Mapping by Integrating the SHAP-CatBoost Model and InSAR Observations. *Applied Sciences*, 13(23), 12817.
- Pugliese Viloria, A. d. J., Folini, A., Carrion, D., & Brovelli, M. A. (2024). Hazard Susceptibility Mapping with Machine and Deep Learning: A Literature Review. *Remote Sensing*, 16(18), 3374.

---

## Author

**Shravan Konale** (`CS24B1023`)  
B.Tech Computer Science and Engineering, **IIIT Raichur**  
Course Project — *CS321: Geospatial Data Analysis (GDA)*  
GitHub: [@Slk2006](https://github.com/Slk2006)
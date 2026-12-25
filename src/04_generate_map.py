import json
import time
from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

STACK_PATH = Path("data/processed/terrain_stack.tif")
BOUNDARY_PATH = Path("data/raw/wayanad_boundary.geojson")
MODELS_PATH = Path("models/trained_models.joblib")
OUT_MAP_TIF = Path("data/processed/susceptibility_map.tif")
OUT_AREA_JSON = Path("models/area_summary.json")
OUT_PNG = Path("outputs/05_wayanad_susceptibility_map.png")

NODATA = -9999.0
CHUNK_SIZE = 250_000
CLASS_LABELS = ["Very Low", "Low", "Moderate", "High", "Very High"]
CLASS_COLORS = ["#1a9641", "#a6d96a", "#ffffbf", "#fdae61", "#d7191c"]


def prob_to_class(probs: np.ndarray) -> np.ndarray:
    """Map probabilities [0, 1] -> classes 1..5."""
    bins = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float32)
    return (np.digitize(probs, bins) + 1).astype(np.float32)


def main() -> None:
    t0 = time.perf_counter()
    bundle = joblib.load(MODELS_PATH)
    selected_features = bundle["selected_features"]
    xgb_model = bundle["final_models"]["Spatial-XAI-XGBoost"]
    lr_model = bundle["final_models"]["Logistic Regression"]

    with rasterio.open(STACK_PATH) as src:
        band_names = list(src.descriptions)
        profile = src.profile.copy()
        stack = src.read()  # (7, H, W)
        crs = src.crs
        transform = src.transform
        cell_area_km2 = (abs(transform.a) * abs(transform.e)) / 1e6

    feat_indices = [band_names.index(f) for f in selected_features]
    sub_stack = stack[feat_indices]  # (K, H, W)
    k_bands, height, width = sub_stack.shape

    valid_mask = np.all((sub_stack != NODATA) & np.isfinite(sub_stack), axis=0)
    n_valid = int(valid_mask.sum())
    print(f"[1/3] Running chunked inference on {n_valid:,} valid 30 m pixels ({k_bands} VIF-selected bands)...")

    X_valid = np.column_stack([sub_stack[i][valid_mask] for i in range(k_bands)]).astype(np.float32)

    xgb_probs = np.empty(n_valid, dtype=np.float32)
    lr_probs = np.empty(n_valid, dtype=np.float32)

    for start in range(0, n_valid, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, n_valid)
        xgb_probs[start:end] = xgb_model.predict_proba(X_valid[start:end])[:, 1]
        lr_probs[start:end] = lr_model.predict_proba(X_valid[start:end])[:, 1]

    xgb_classes = prob_to_class(xgb_probs)

    # Reconstruct 3-band raster
    out_arr = np.full((3, height, width), NODATA, dtype=np.float32)
    out_arr[0][valid_mask] = xgb_probs
    out_arr[1][valid_mask] = xgb_classes
    out_arr[2][valid_mask] = lr_probs

    profile.update(count=3, dtype="float32", nodata=NODATA, compress="lzw")
    with rasterio.open(OUT_MAP_TIF, "w", **profile) as dst:
        dst.write(out_arr)
        dst.set_band_description(1, "xgb_prob")
        dst.set_band_description(2, "xgb_class")
        dst.set_band_description(3, "lr_prob")

    elapsed = time.perf_counter() - t0
    print(f"[2/3] Saved 3-band susceptibility GeoTIFF -> {OUT_MAP_TIF} in {elapsed:.2f} s")

    # Compute district area distribution per susceptibility class
    area_rows = []
    total_area_km2 = n_valid * cell_area_km2
    print(f"\nWayanad District Susceptibility Area Breakdown (Total = {total_area_km2:.1f} km^2):")
    print(f"{'Class':<12} {'Pixels':>10} {'Area (km^2)':>13} {'Share (%)':>10}")
    print("-" * 49)
    for cls_id, cls_name in enumerate(CLASS_LABELS, start=1):
        cnt = int(np.sum(xgb_classes == cls_id))
        area_km2 = cnt * cell_area_km2
        pct = 100.0 * cnt / n_valid
        area_rows.append({
            "class_id": cls_id,
            "class_name": cls_name,
            "pixels": cnt,
            "area_km2": round(float(area_km2), 2),
            "percent": round(float(pct), 2),
        })
        print(f"{cls_name:<12} {cnt:>10,} {area_km2:>13.2f} {pct:>9.2f}%")

    with open(OUT_AREA_JSON, "w", encoding="utf-8") as f:
        json.dump({"total_area_km2": round(float(total_area_km2), 2), "classes": area_rows}, f, indent=2)

    # Export clean presentation-grade susceptibility map PNG
    print("\n[3/3] Exporting presentation-ready susceptibility map PNG...")
    cls_grid = np.where(valid_mask, out_arr[1], np.nan)
    cmap = ListedColormap(CLASS_COLORS)
    cmap.set_bad(color="white", alpha=0.0)

    extent = [
        transform.c,
        transform.c + width * transform.a,
        transform.f + height * transform.e,
        transform.f,
    ]

    boundary_utm = gpd.read_file(BOUNDARY_PATH).to_crs(crs)
    fig, ax = plt.subplots(figsize=(8.5, 6.8), dpi=220)
    ax.imshow(cls_grid, cmap=cmap, vmin=0.5, vmax=5.5, extent=extent, interpolation="nearest")
    boundary_utm.boundary.plot(ax=ax, color="#111111", linewidth=1.1)

    legend_handles = [
        Patch(facecolor=c, edgecolor="#333333", label=f"{lbl} ({row['percent']:.1f}%)")
        for c, lbl, row in zip(CLASS_COLORS, CLASS_LABELS, area_rows)
    ]
    ax.legend(
        handles=legend_handles,
        title="Susceptibility Class",
        loc="upper right",
        fontsize=8.5,
        title_fontsize=9,
        framealpha=0.95,
    )
    ax.set_title("Wayanad Landslide Susceptibility Map (Spatial-XAI-XGBoost, 30 m)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Easting (m, UTM 43N)")
    ax.set_ylabel("Northing (m, UTM 43N)")
    plt.tight_layout()
    plt.savefig(OUT_PNG)
    plt.close()
    print(f"[OK] Saved map figure -> {OUT_PNG}")


if __name__ == "__main__":
    main()
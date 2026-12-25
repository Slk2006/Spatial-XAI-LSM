from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from scipy.ndimage import convolve, distance_transform_edt, uniform_filter

RAW_DEM = Path("data/raw/wayanad_dem_utm43n.tif")
RAW_BOUNDARY = Path("data/raw/wayanad_boundary.geojson")
S2_TIF = Path("data/raw/wayanad_s2_indices.tif")
OSM_TIF = Path("data/raw/wayanad_osm_proximity.tif")
OUT_STACK = Path("data/processed/terrain_stack.tif")
OUT_STACK.parent.mkdir(parents=True, exist_ok=True)

NODATA = -9999.0
DEM_BAND_NAMES = [
    "elevation",
    "slope",
    "aspect_sin",
    "aspect_cos",
    "curvature",
    "tri",
    "tpi",
]


def fill_nan_nearest(arr: np.ndarray) -> np.ndarray:
    invalid = np.isnan(arr)
    if not np.any(invalid):
        return arr
    indices = distance_transform_edt(invalid, return_distances=False, return_indices=True)
    return arr[tuple(indices)]


def compute_terrain_features(dem: np.ndarray, cellsize: float) -> np.ndarray:
    dem_filled = fill_nan_nearest(dem).astype(np.float64)

    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64) / (8.0 * cellsize)
    ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float64) / (8.0 * cellsize)

    dz_dx = convolve(dem_filled, kx, mode="nearest")
    dz_dy = convolve(dem_filled, ky, mode="nearest")

    slope_deg = np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2)))
    aspect_rad = np.arctan2(dz_dx, dz_dy)
    aspect_sin = np.sin(aspect_rad)
    aspect_cos = np.cos(aspect_rad)

    laplacian_k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64) / (cellsize**2)
    curvature = -100.0 * convolve(dem_filled, laplacian_k, mode="nearest")

    mean_z = uniform_filter(dem_filled, size=3, mode="nearest")
    mean_z2 = uniform_filter(dem_filled**2, size=3, mode="nearest")
    sum_sq_diff = 9.0 * (mean_z2 - 2.0 * dem_filled * mean_z + dem_filled**2)
    tri = np.sqrt(np.maximum(sum_sq_diff / 8.0, 0.0))

    local_mean_5x5 = uniform_filter(dem_filled, size=5, mode="nearest")
    tpi = dem_filled - local_mean_5x5

    return np.stack(
        [dem_filled, slope_deg, aspect_sin, aspect_cos, curvature, tri, tpi],
        axis=0,
    ).astype(np.float32)


def main() -> None:
    if not RAW_DEM.exists():
        raise FileNotFoundError("Run src/00_fetch_data.py first.")

    with rasterio.open(RAW_DEM) as src:
        raw_dem = src.read(1).astype(np.float32)
        src_nodata = src.nodata
        crs = src.crs
        transform = src.transform
        cellsize = abs(transform.a)

    raw_dem[raw_dem == src_nodata] = np.nan
    print(f"[1/3] Computing 7 DEM terrain bands on {raw_dem.shape} grid ({cellsize:.1f} m pixels)...")
    dem_stack = compute_terrain_features(raw_dem, cellsize)

    boundary_utm = gpd.read_file(RAW_BOUNDARY).to_crs(crs)
    geoms = [boundary_utm.geometry.union_all()]

    mem_profile = {
        "driver": "GTiff",
        "height": dem_stack.shape[1],
        "width": dem_stack.shape[2],
        "count": len(DEM_BAND_NAMES),
        "dtype": "float32",
        "crs": crs,
        "transform": transform,
        "nodata": NODATA,
    }

    print("[2/3] Clipping DEM stack to exact Wayanad district polygon...")
    with rasterio.io.MemoryFile() as memfile:
        with memfile.open(**mem_profile) as mem:
            mem.write(dem_stack)
            clipped, clipped_transform = mask(
                mem, geoms, crop=True, nodata=NODATA, filled=True
            )

    fused_arrays = [clipped]
    band_names = list(DEM_BAND_NAMES)
    valid_mask = clipped[0] != NODATA

    print("[3/3] Fusing Sentinel-2 L2A & OpenStreetMap layers (if present)...")
    for extra_path, label in [(S2_TIF, "Sentinel-2 L2A"), (OSM_TIF, "OSM Proximity")]:
        if extra_path.exists():
            with rasterio.open(extra_path) as esrc:
                earr = esrc.read().astype(np.float32)
                edesc = list(esrc.descriptions)
            if earr.shape[1:] != clipped.shape[1:]:
                raise ValueError(f"{label} shape {earr.shape[1:]} does not match DEM shape {clipped.shape[1:]}.")
            earr[:, ~valid_mask] = NODATA
            fused_arrays.append(earr)
            band_names.extend(edesc)
            print(f"      + Fused {label}: {edesc}")
        else:
            print(f"      - Skipped {label} (not found at {extra_path})")

    final_stack = np.concatenate(fused_arrays, axis=0).astype(np.float32)
    out_profile = mem_profile.copy()
    out_profile.update(
        count=len(band_names),
        height=final_stack.shape[1],
        width=final_stack.shape[2],
        transform=clipped_transform,
        compress="lzw",
    )

    with rasterio.open(OUT_STACK, "w", **out_profile) as dst:
        dst.write(final_stack)
        for idx, name in enumerate(band_names, start=1):
            dst.set_band_description(idx, name)

    print(f"\n[OK] Saved {len(band_names)}-band multi-source stack -> {OUT_STACK} | shape={final_stack.shape}")
    print(f"{'Band':<15} {'Min':>10} {'Mean':>10} {'Max':>10} {'Valid Pixels':>14}")
    print("-" * 63)
    for idx, name in enumerate(band_names):
        band = final_stack[idx]
        valid = band[band != NODATA]
        print(f"{name:<15} {valid.min():>10.3f} {valid.mean():>10.3f} {valid.max():>10.3f} {valid.size:>14,}")


if __name__ == "__main__":
    main()
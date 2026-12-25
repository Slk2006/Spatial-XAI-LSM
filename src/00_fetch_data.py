from pathlib import Path
import requests
import geopandas as gpd
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import calculate_default_transform, reproject, Resampling
from rasterio.mask import mask
import pystac_client
import planetary_computer

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

TARGET_DISTRICT = "Wayanad"
TARGET_CRS = "EPSG:32643"  # UTM Zone 43N (meters) for Kerala / Western Ghats
TARGET_RES = 30.0          # 30 m x 30 m pixels

GEOBOUNDARIES_URL = (
    "https://github.com/wmgeolab/geoBoundaries/raw/9469f09/"
    "releaseData/gbOpen/IND/ADM2/geoBoundaries-IND-ADM2_simplified.geojson"
)


def fetch_wayanad_boundary() -> Path:
    out_path = RAW_DIR / "wayanad_boundary.geojson"
    if out_path.exists():
        print(f"[OK] Boundary already exists: {out_path}")
        return out_path

    india_path = RAW_DIR / "india_adm2.geojson"
    if not india_path.exists():
        print("[1/3] Downloading India ADM2 district boundaries (~7.6 MB)...")
        resp = requests.get(GEOBOUNDARIES_URL, timeout=120)
        resp.raise_for_status()
        india_path.write_bytes(resp.content)

    gdf = gpd.read_file(india_path)
    name_col = next(
        (c for c in gdf.columns if c.lower() in {"shapename", "district", "name", "dtname"}),
        None,
    )
    if name_col is None:
        raise ValueError(f"Could not find district name column in {list(gdf.columns)}")

    wayanad = gdf[gdf[name_col].str.contains(TARGET_DISTRICT, case=False, na=False)].copy()
    if wayanad.empty:
        raise ValueError(f"District '{TARGET_DISTRICT}' not found in {name_col}.")

    wayanad = wayanad.to_crs("EPSG:4326")
    wayanad.to_file(out_path, driver="GeoJSON")
    print(f"[OK] Saved Wayanad boundary ({len(wayanad)} feature) -> {out_path}")
    return out_path


def fetch_copernicus_dem(boundary_path: Path) -> Path:
    out_dem = RAW_DIR / "wayanad_dem_utm43n.tif"
    if out_dem.exists():
        print(f"[OK] DEM already exists: {out_dem}")
        return out_dem

    boundary_wgs84 = gpd.read_file(boundary_path).to_crs("EPSG:4326")
    minx, miny, maxx, maxy = boundary_wgs84.total_bounds
    # Small 0.05 deg (~5 km) buffer so 3x3 / 5x5 terrain kernels have no edge NaNs
    bbox = [minx - 0.05, miny - 0.05, maxx + 0.05, maxy + 0.05]

    print(f"[2/3] Querying Planetary Computer STAC for Copernicus GLO-30 DEM (bbox={bbox})...")
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )
    search = catalog.search(collections=["cop-dem-glo-30"], bbox=bbox)
    items = list(search.items())
    if not items:
        raise RuntimeError("No Copernicus GLO-30 DEM tiles found for this bounding box.")
    print(f"      Found {len(items)} DEM tile(s). Streaming & merging...")

    src_files = [rasterio.open(item.assets["data"].href) for item in items]
    try:
        mosaic, mosaic_transform = merge(src_files, bounds=bbox)
        src_crs = src_files[0].crs
        src_nodata = src_files[0].nodata
    finally:
        for src in src_files:
            src.close()

    # Reproject mosaic from EPSG:4326 to EPSG:32643 (30 m metric grid)
    print(f"      Reprojecting mosaic to {TARGET_CRS} at {TARGET_RES} m resolution...")
    height, width = mosaic.shape[1], mosaic.shape[2]
    src_bounds = rasterio.transform.array_bounds(height, width, mosaic_transform)
    dst_transform, dst_width, dst_height = calculate_default_transform(
        src_crs, TARGET_CRS, width, height, *src_bounds, resolution=TARGET_RES
    )

    dst_array = np.full((1, dst_height, dst_width), -9999.0, dtype=np.float32)
    reproject(
        source=mosaic.astype(np.float32),
        destination=dst_array,
        src_transform=mosaic_transform,
        src_crs=src_crs,
        src_nodata=src_nodata,
        dst_transform=dst_transform,
        dst_crs=TARGET_CRS,
        dst_nodata=-9999.0,
        resampling=Resampling.bilinear,
    )

    # Save temporary full-bbox UTM DEM, then clip with 1 km buffer around Wayanad
    profile = {
        "driver": "GTiff",
        "height": dst_height,
        "width": dst_width,
        "count": 1,
        "dtype": "float32",
        "crs": TARGET_CRS,
        "transform": dst_transform,
        "nodata": -9999.0,
        "compress": "lzw",
    }

    boundary_utm = boundary_wgs84.to_crs(TARGET_CRS)
    buffered_geom = [boundary_utm.geometry.buffer(1000).union_all()]

    with rasterio.io.MemoryFile() as memfile:
        with memfile.open(**profile) as mem:
            mem.write(dst_array)
            clipped, clipped_transform = mask(
                mem, buffered_geom, crop=True, nodata=-9999.0, filled=True
            )

    profile.update(
        height=clipped.shape[1],
        width=clipped.shape[2],
        transform=clipped_transform,
    )
    with rasterio.open(out_dem, "w", **profile) as dst:
        dst.write(clipped.astype(np.float32))
        dst.set_band_description(1, "elevation")

    print(f"[OK] Saved buffered Wayanad 30m DEM -> {out_dem} | shape={clipped.shape}")
    return out_dem


def verify_gsi_inventory(boundary_path: Path) -> None:
    print("[3/3] Checking GSI Landslide Inventory...")
    candidates = [
        RAW_DIR / "gsi_landslides.parquet",
        RAW_DIR / "gsi_landslides.geojson",
        RAW_DIR / "gsi_landslides.shp",
    ]
    inv_path = next((p for p in candidates if p.exists()), None)
    if inv_path is None:
        print(
            "[ACTION NEEDED] Place the downloaded Bharatlas GSI file at:\n"
            "  data/raw/gsi_landslides.parquet\n"
            "  URL: https://bharatlas.com/view/gsi_landslide_inventory"
        )
        return

    inv = gpd.read_parquet(inv_path) if inv_path.suffix == ".parquet" else gpd.read_file(inv_path)
    if inv.crs is None:
        inv = inv.set_crs("EPSG:4326")
    else:
        inv = inv.to_crs("EPSG:4326")

    boundary = gpd.read_file(boundary_path).to_crs("EPSG:4326")
    inside = gpd.sjoin(inv, boundary[["geometry"]], how="inner", predicate="within")
    print(f"[OK] Loaded {len(inv):,} total India landslides | {len(inside):,} inside {TARGET_DISTRICT}!")


if __name__ == "__main__":
    boundary = fetch_wayanad_boundary()
    fetch_copernicus_dem(boundary)
    verify_gsi_inventory(boundary)
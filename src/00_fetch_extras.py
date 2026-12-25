from collections import defaultdict
from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt
import pystac_client
import planetary_computer
import osmnx as ox

RAW_DIR = Path("data/raw")
REF_STACK = Path("data/processed/terrain_stack.tif")
BOUNDARY_PATH = RAW_DIR / "wayanad_boundary.geojson"

OUT_S2_TIF = RAW_DIR / "wayanad_s2_indices.tif"
OUT_OSM_TIF = RAW_DIR / "wayanad_osm_proximity.tif"
ROADS_CACHE = RAW_DIR / "wayanad_roads.parquet"
STREAMS_CACHE = RAW_DIR / "wayanad_streams.parquet"

NODATA = -9999.0
# Reject NoData(0), Saturated(1), Cloud Shadow(3), Med/High Cloud(8,9), Cirrus(10)
# Keep Topographic Shadow(2), Veg(4), Bare Soil(5), Water(6), Unclassified(7)
SCL_BAD_CLASSES = {0, 1, 3, 8, 9, 10}


def get_reference_grid():
    if not REF_STACK.exists():
        raise FileNotFoundError("Missing data/processed/terrain_stack.tif. Run Stage 1 first.")
    with rasterio.open(REF_STACK) as src:
        ref = {
            "crs": src.crs,
            "transform": src.transform,
            "height": src.height,
            "width": src.width,
            "cellsize": abs(src.transform.a),
            "valid_mask": src.read(1) != src.nodata,
        }
    return ref


def fill_nan_nearest(arr: np.ndarray) -> np.ndarray:
    invalid = ~np.isfinite(arr)
    if not np.any(invalid):
        return arr
    if np.all(invalid):
        return np.zeros_like(arr, dtype=np.float32)
    idx = distance_transform_edt(invalid, return_distances=False, return_indices=True)
    return arr[tuple(idx)]


def read_warped_band(href: str, ref: dict, resampling: Resampling) -> np.ndarray:
    with rasterio.open(href) as src:
        with WarpedVRT(
            src,
            crs=ref["crs"],
            transform=ref["transform"],
            height=ref["height"],
            width=ref["width"],
            resampling=resampling,
        ) as vrt:
            return vrt.read(1).astype(np.float32)


def fetch_sentinel2_indices(ref: dict) -> Path:
    if OUT_S2_TIF.exists():
        print(f"[OK] Sentinel-2 indices already exist: {OUT_S2_TIF}")
        return OUT_S2_TIF

    boundary_wgs84 = gpd.read_file(BOUNDARY_PATH).to_crs("EPSG:4326")
    bbox = list(boundary_wgs84.total_bounds)

    print("[1/2] Searching Planetary Computer STAC for cloud-free dry-season Sentinel-2 L2A...")
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    # Dry season in Kerala (Jan-Apr) yields the clearest optical composites
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime="2024-01-01/2025-04-30",
        query={"eo:cloud_cover": {"lt": 15}},
    )
    items = [
        it for it in search.items()
        if it.datetime is not None and it.datetime.month in {1, 2, 3, 4}
    ]
    if not items:
        raise RuntimeError("No low-cloud Sentinel-2 scenes found. Relax cloud cover threshold.")

    # Pick up to 3 cleanest scenes per MGRS tile so all parts of Wayanad get full coverage
    by_tile = defaultdict(list)
    for it in items:
        tile_id = it.properties.get("s2:mgrs_tile", "unknown")
        by_tile[tile_id].append(it)

    selected_items = []
    for tile_id, tile_items in sorted(by_tile.items()):
        tile_items.sort(key=lambda x: x.properties.get("eo:cloud_cover", 100.0))
        top_k = tile_items[:3]
        selected_items.extend(top_k)
        dates = [f"{x.datetime.strftime('%Y-%m-%d')} ({x.properties.get('eo:cloud_cover', 0):.1f}%)" for x in top_k]
        print(f"      Tile {tile_id}: selected {len(top_k)} scene(s) -> {', '.join(dates)}")

    h, w = ref["height"], ref["width"]
    ndvi_stack, ndwi_stack, bsi_stack = [], [], []

    for i, item in enumerate(selected_items, start=1):
        dt_str = item.datetime.strftime("%Y-%m-%d")
        baseline = float(item.properties.get("s2:processing_baseline", "04.00"))
        offset = 1000.0 if baseline >= 4.0 else 0.0
        print(f"      Streaming scene {i}/{len(selected_items)} ({dt_str}, baseline {baseline:.2f})...")

        scl = read_warped_band(item.assets["SCL"].href, ref, Resampling.nearest)
        clear_mask = ~np.isin(scl.astype(np.int32), list(SCL_BAD_CLASSES)) & (scl > 0)

        # Skip if scene doesn't overlap clear pixels inside Wayanad
        if not np.any(clear_mask & ref["valid_mask"]):
            continue

        b02 = np.clip((read_warped_band(item.assets["B02"].href, ref, Resampling.bilinear) - offset) / 10000.0, 0.0, 1.0)
        b03 = np.clip((read_warped_band(item.assets["B03"].href, ref, Resampling.bilinear) - offset) / 10000.0, 0.0, 1.0)
        b04 = np.clip((read_warped_band(item.assets["B04"].href, ref, Resampling.bilinear) - offset) / 10000.0, 0.0, 1.0)
        b08 = np.clip((read_warped_band(item.assets["B08"].href, ref, Resampling.bilinear) - offset) / 10000.0, 0.0, 1.0)
        b11 = np.clip((read_warped_band(item.assets["B11"].href, ref, Resampling.bilinear) - offset) / 10000.0, 0.0, 1.0)

        eps = 1e-6
        ndvi = np.where(clear_mask, (b08 - b04) / (b08 + b04 + eps), np.nan)
        ndwi = np.where(clear_mask, (b03 - b08) / (b03 + b08 + eps), np.nan)
        bsi = np.where(
            clear_mask,
            ((b11 + b04) - (b08 + b02)) / ((b11 + b04) + (b08 + b02) + eps),
            np.nan,
        )

        ndvi_stack.append(ndvi.astype(np.float32))
        ndwi_stack.append(ndwi.astype(np.float32))
        bsi_stack.append(bsi.astype(np.float32))

    if not ndvi_stack:
        raise RuntimeError("No valid clear Sentinel-2 pixels overlapped Wayanad.")

    print("      Computing cloud-free per-pixel median composite...")
    with np.errstate(all="ignore"):
        ndvi_med = np.nanmedian(np.stack(ndvi_stack, axis=0), axis=0)
        ndwi_med = np.nanmedian(np.stack(ndwi_stack, axis=0), axis=0)
        bsi_med = np.nanmedian(np.stack(bsi_stack, axis=0), axis=0)

    cov_pct = 100.0 * np.isfinite(ndvi_med[ref["valid_mask"]]).mean()
    print(f"      Clear-pixel Sentinel-2 coverage inside Wayanad: {cov_pct:.2f}%")

    # Fill any tiny residual cloud gaps smoothly via nearest clear neighbor, then clip to district
    out_bands = []
    for arr in (ndvi_med, ndwi_med, bsi_med):
        filled = np.clip(fill_nan_nearest(arr), -1.0, 1.0).astype(np.float32)
        filled[~ref["valid_mask"]] = NODATA
        out_bands.append(filled)

    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 3,
        "dtype": "float32",
        "crs": ref["crs"],
        "transform": ref["transform"],
        "nodata": NODATA,
        "compress": "lzw",
    }
    with rasterio.open(OUT_S2_TIF, "w", **profile) as dst:
        dst.write(np.stack(out_bands, axis=0))
        for idx, name in enumerate(["ndvi", "ndwi", "bsi"], start=1):
            dst.set_band_description(idx, name)

    print(f"[OK] Saved 3-band Sentinel-2 indices -> {OUT_S2_TIF}")
    return OUT_S2_TIF


def fetch_osm_vector(polygon_wgs84, tags: dict, cache_path: Path, label: str) -> gpd.GeoDataFrame:
    if cache_path.exists():
        gdf = gpd.read_parquet(cache_path)
        print(f"      Loaded cached OSM {label}: {len(gdf):,} geometries")
        return gdf

    print(f"      Querying OpenStreetMap Overpass API for Wayanad {label}...")
    ox.settings.requests_timeout = 180
    ox.settings.use_cache = True
    gdf = ox.features_from_polygon(polygon_wgs84, tags=tags)
    gdf = gdf[gdf.geometry.notnull()].copy()
    gdf = gdf[gdf.geometry.geom_type.isin(["LineString", "MultiLineString", "Polygon", "MultiPolygon"])].copy()
    gdf = gdf[["geometry"]].reset_index(drop=True)
    gdf.to_parquet(cache_path)
    print(f"      Cached {len(gdf):,} OSM {label} geometries -> {cache_path}")
    return gdf


def build_osm_proximity(ref: dict) -> Path:
    if OUT_OSM_TIF.exists():
        print(f"[OK] OSM proximity raster already exists: {OUT_OSM_TIF}")
        return OUT_OSM_TIF

    print("\n[2/2] Building OpenStreetMap Distance-to-Roads & Distance-to-Streams rasters...")
    boundary_wgs84 = gpd.read_file(BOUNDARY_PATH).to_crs("EPSG:4326")
    # 0.01 deg (~1.1 km) buffer avoids artificial edge distance jumps near the district border
    query_poly = boundary_wgs84.geometry.buffer(0.01).union_all()

    road_tags = {
        "highway": [
            "motorway", "trunk", "primary", "secondary",
            "tertiary", "unclassified", "residential", "road",
        ]
    }
    stream_tags = {"waterway": ["river", "stream", "canal", "drain"]}

    roads = fetch_osm_vector(query_poly, road_tags, ROADS_CACHE, "roads").to_crs(ref["crs"])
    streams = fetch_osm_vector(query_poly, stream_tags, STREAMS_CACHE, "streams").to_crs(ref["crs"])

    def compute_dist_raster(gdf: gpd.GeoDataFrame) -> np.ndarray:
        shapes = [(geom, 1) for geom in gdf.geometry if geom is not None and not geom.is_empty]
        burned = rasterize(
            shapes=shapes,
            out_shape=(ref["height"], ref["width"]),
            transform=ref["transform"],
            fill=0,
            all_touched=True,
            dtype=np.uint8,
        )
        dist_m = (distance_transform_edt(burned == 0) * ref["cellsize"]).astype(np.float32)
        dist_m[~ref["valid_mask"]] = NODATA
        return dist_m

    dist_road = compute_dist_raster(roads)
    dist_stream = compute_dist_raster(streams)

    profile = {
        "driver": "GTiff",
        "height": ref["height"],
        "width": ref["width"],
        "count": 2,
        "dtype": "float32",
        "crs": ref["crs"],
        "transform": ref["transform"],
        "nodata": NODATA,
        "compress": "lzw",
    }
    with rasterio.open(OUT_OSM_TIF, "w", **profile) as dst:
        dst.write(np.stack([dist_road, dist_stream], axis=0))
        dst.set_band_description(1, "dist_road_m")
        dst.set_band_description(2, "dist_stream_m")

    print(f"[OK] Saved 2-band OSM proximity raster -> {OUT_OSM_TIF}")
    return OUT_OSM_TIF


def main() -> None:
    ref = get_reference_grid()
    fetch_sentinel2_indices(ref)
    build_osm_proximity(ref)
    print("\n[DONE] Multi-source raw layers ready. Next: update & run src/01_build_rasters.py and src/02_sample_dataset.py.")


if __name__ == "__main__":
    main()
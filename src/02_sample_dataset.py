from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import rasterio
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

STACK_PATH = Path("data/processed/terrain_stack.tif")
BOUNDARY_PATH = Path("data/raw/wayanad_boundary.geojson")
OUT_CSV = Path("data/processed/dataset.csv")
OUT_PLOT = Path("outputs/01_spatial_blocks_preview.png")
OUT_PLOT.parent.mkdir(parents=True, exist_ok=True)

BUFFER_METERS = 500.0
N_SPATIAL_BLOCKS = 5
RANDOM_SEED = 42
NODATA = -9999.0


def load_inventory() -> gpd.GeoDataFrame:
    for p in [
        Path("data/raw/gsi_landslides.parquet"),
        Path("data/raw/gsi_landslides.geojson"),
        Path("data/raw/gsi_landslides.shp"),
    ]:
        if p.exists():
            gdf = gpd.read_parquet(p) if p.suffix == ".parquet" else gpd.read_file(p)
            return gdf.set_crs("EPSG:4326") if gdf.crs is None else gdf
    raise FileNotFoundError("Missing data/raw/gsi_landslides.parquet. Download from Bharatlas first.")


def sample_raster_at_points(src: rasterio.DatasetReader, coords: list[tuple[float, float]]) -> np.ndarray:
    return np.array(list(src.sample(coords)), dtype=np.float32)


def main() -> None:
    rng = np.random.default_rng(RANDOM_SEED)

    with rasterio.open(STACK_PATH) as src:
        crs = src.crs
        band_names = list(src.descriptions)
        transform = src.transform

        boundary_utm = gpd.read_file(BOUNDARY_PATH).to_crs(crs)
        district_poly = boundary_utm.geometry.union_all()

        # 1. Load & filter historical landslides inside Wayanad
        inv = load_inventory().to_crs(crs)
        inv["geometry"] = inv.geometry.centroid  # Safe if any records are polygons/multipoints
        inv_wayanad = inv[inv.geometry.within(district_poly)].copy()

        # Sample raster & drop any points outside valid raster cells
        pos_coords = [(pt.x, pt.y) for pt in inv_wayanad.geometry]
        pos_vals = sample_raster_at_points(src, pos_coords)
        valid_mask = np.all((pos_vals != NODATA) & np.isfinite(pos_vals), axis=1)
        inv_wayanad = inv_wayanad.iloc[valid_mask].copy().reset_index(drop=True)
        pos_vals = pos_vals[valid_mask]

        # Deduplicate points landing on the exact same 30 m pixel (prevents duplicate leakage)
        rows_cols = [src.index(pt.x, pt.y) for pt in inv_wayanad.geometry]
        inv_wayanad["pixel_rc"] = rows_cols
        keep_idx = ~inv_wayanad["pixel_rc"].duplicated()
        inv_wayanad = inv_wayanad.loc[keep_idx].reset_index(drop=True)
        pos_vals = pos_vals[keep_idx.to_numpy()]

        n_pos = len(inv_wayanad)
        print(f"[1/4] Valid unique-pixel landslides inside Wayanad: {n_pos}")
        if n_pos < 30:
            raise RuntimeError(f"Too few landslide points ({n_pos}). Check inventory CRS or district.")

        # 2. Generate 1:1 balanced pseudo-absence points >= 500 m away from landslides
        exclusion_zone = inv_wayanad.geometry.buffer(BUFFER_METERS).union_all()
        safe_area = district_poly.difference(exclusion_zone)
        minx, miny, maxx, maxy = safe_area.bounds

        neg_pts = []
        neg_vals_list = []
        used_pixels = set(inv_wayanad["pixel_rc"])

        attempts = 0
        while len(neg_pts) < n_pos and attempts < n_pos * 200:
            batch_size = max(500, (n_pos - len(neg_pts)) * 4)
            xs = rng.uniform(minx, maxx, size=batch_size)
            ys = rng.uniform(miny, maxy, size=batch_size)
            attempts += batch_size

            cand_pts = [Point(x, y) for x, y in zip(xs, ys)]
            cand_pts = [pt for pt in cand_pts if safe_area.contains(pt)]
            if not cand_pts:
                continue

            vals = sample_raster_at_points(src, [(p.x, p.y) for p in cand_pts])
            ok = np.all((vals != NODATA) & np.isfinite(vals), axis=1)
            for pt, val in zip(np.array(cand_pts, dtype=object)[ok], vals[ok]):
                rc = src.index(pt.x, pt.y)
                if rc not in used_pixels:
                    used_pixels.add(rc)
                    neg_pts.append(pt)
                    neg_vals_list.append(val)
                    if len(neg_pts) == n_pos:
                        break

        neg_vals = np.vstack(neg_vals_list)
        print(f"[2/4] Generated {len(neg_pts)} buffered non-landslide points (>= {int(BUFFER_METERS)} m buffer)")

    # 3. Assemble combined GeoDataFrame & compute WGS84 lon/lat
    pos_gdf = gpd.GeoDataFrame(
        pd.DataFrame(pos_vals, columns=band_names),
        geometry=inv_wayanad.geometry.values,
        crs=crs,
    )
    pos_gdf["label"] = 1

    neg_gdf = gpd.GeoDataFrame(
        pd.DataFrame(neg_vals, columns=band_names),
        geometry=neg_pts,
        crs=crs,
    )
    neg_gdf["label"] = 0

    full_gdf = pd.concat([pos_gdf, neg_gdf], ignore_index=True)
    full_gdf["x_utm"] = full_gdf.geometry.x
    full_gdf["y_utm"] = full_gdf.geometry.y

    wgs = full_gdf.to_crs("EPSG:4326")
    full_gdf["lon"] = wgs.geometry.x
    full_gdf["lat"] = wgs.geometry.y

    # 4. Assign 5 contiguous geographic spatial blocks via KMeans on metric UTM coordinates
    kmeans = KMeans(n_clusters=N_SPATIAL_BLOCKS, random_state=RANDOM_SEED, n_init=20)
    full_gdf["block_id"] = kmeans.fit_predict(full_gdf[["x_utm", "y_utm"]].to_numpy())

    # Enforce frozen column schema
    full_gdf.insert(0, "point_id", np.arange(1, len(full_gdf) + 1))
    ordered_cols = (
        ["point_id", "lon", "lat", "x_utm", "y_utm"]
        + band_names
        + ["label", "block_id"]
    )
    df_out = full_gdf[ordered_cols].copy()
    df_out.to_csv(OUT_CSV, index=False)

    print(f"[3/4] Saved frozen dataset -> {OUT_CSV} ({len(df_out)} rows)")
    print("\nSamples per Spatial Block (label 0 vs label 1):")
    print(pd.crosstab(df_out["block_id"], df_out["label"], margins=True))

    # 5. Export diagnostic preview plot for Slide 4
    fig, ax = plt.subplots(figsize=(8, 6), dpi=180)
    boundary_utm.boundary.plot(ax=ax, color="#222222", linewidth=1.3)
    colors = plt.cm.Set2(np.linspace(0, 1, N_SPATIAL_BLOCKS))
    for blk in range(N_SPATIAL_BLOCKS):
        sub0 = full_gdf[(full_gdf["block_id"] == blk) & (full_gdf["label"] == 0)]
        sub1 = full_gdf[(full_gdf["block_id"] == blk) & (full_gdf["label"] == 1)]
        ax.scatter(sub0["x_utm"], sub0["y_utm"], c=[colors[blk]], marker="o", s=16, alpha=0.55, label=f"Block {blk} (Non-LS)")
        ax.scatter(sub1["x_utm"], sub1["y_utm"], c=[colors[blk]], marker="^", s=34, edgecolor="black", linewidth=0.5, label=f"Block {blk} (Landslide)")

    ax.set_title("Wayanad Spatial Block Partitioning (5 KMeans Geographic Blocks)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Easting (m, UTM 43N)")
    ax.set_ylabel("Northing (m, UTM 43N)")
    ax.legend(ncol=2, fontsize=7, loc="upper right", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(OUT_PLOT)
    plt.close()
    print(f"[4/4] Saved spatial block preview -> {OUT_PLOT}")


if __name__ == "__main__":
    main()
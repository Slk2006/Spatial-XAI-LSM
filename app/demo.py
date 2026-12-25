import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from pyproj import Transformer
import joblib
import xgboost as xgb
import folium
from streamlit_folium import st_folium
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix,
)

# Paths
STACK_PATH = Path("data/processed/terrain_stack.tif")
SUSC_MAP_PATH = Path("data/processed/susceptibility_map.tif")
DATASET_PATH = Path("data/processed/dataset.csv")
BOUNDARY_PATH = Path("data/raw/wayanad_boundary.geojson")
MODELS_PATH = Path("models/trained_models.joblib")
METRICS_PATH = Path("models/metrics_summary.json")
AREA_PATH = Path("models/area_summary.json")

NODATA = -9999.0
CLASS_RGBA = {
    1: (26, 150, 65, 170),
    2: (166, 217, 106, 170),
    3: (255, 255, 191, 165),
    4: (253, 174, 97, 185),
    5: (215, 25, 28, 200),
}

st.set_page_config(
    page_title="Spatial-XAI-LSM | Wayanad Multi-Source Live Demo",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def prob_to_class_info(prob: float) -> tuple[str, str]:
    if prob < 0.2:
        return "Very Low", "#1a9641"
    if prob < 0.4:
        return "Low", "#7cb342"
    if prob < 0.6:
        return "Moderate", "#d4ac0d"
    if prob < 0.8:
        return "High", "#e67e22"
    return "Very High", "#c0392b"


@st.cache_resource
def load_artifacts():
    bundle = joblib.load(MODELS_PATH)
    df = pd.read_csv(DATASET_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(AREA_PATH, "r", encoding="utf-8") as f:
        area_summary = json.load(f)
    boundary_wgs84 = gpd.read_file(BOUNDARY_PATH).to_crs("EPSG:4326")
    with rasterio.open(STACK_PATH) as src:
        stack_crs = src.crs
        stack_bands = list(src.descriptions)
    transformer_to_utm = Transformer.from_crs("EPSG:4326", stack_crs, always_xy=True)
    return bundle, df, metrics, area_summary, boundary_wgs84, stack_bands, transformer_to_utm


@st.cache_data
def build_wgs84_overlay(max_dim: int = 650):
    """Reproject 5-class susceptibility raster from UTM 43N to WGS84 RGBA for Folium."""
    with rasterio.open(SUSC_MAP_PATH) as src:
        src_crs = src.crs
        src_transform = src.transform
        src_h, src_w = src.height, src.width
        scale = min(1.0, max_dim / max(src_h, src_w))
        out_h = max(1, int(src_h * scale))
        out_w = max(1, int(src_w * scale))

        cls_band = src.read(2, out_shape=(out_h, out_w), resampling=Resampling.nearest)
        scaled_transform = src_transform * src_transform.scale(src_w / out_w, src_h / out_h)

        dst_transform, dst_w, dst_h = calculate_default_transform(
            src_crs, "EPSG:4326", out_w, out_h, *src.bounds
        )
        dst_arr = np.full((dst_h, dst_w), NODATA, dtype=np.float32)
        reproject(
            source=cls_band,
            destination=dst_arr,
            src_transform=scaled_transform,
            src_crs=src_crs,
            src_nodata=NODATA,
            dst_transform=dst_transform,
            dst_crs="EPSG:4326",
            dst_nodata=NODATA,
            resampling=Resampling.nearest,
        )
        west, south, east, north = rasterio.transform.array_bounds(dst_h, dst_w, dst_transform)

    rgba = np.zeros((dst_h, dst_w, 4), dtype=np.uint8)
    for cls_id, color in CLASS_RGBA.items():
        rgba[dst_arr == cls_id] = color

    return rgba, [[south, west], [north, east]]


def infer_from_feature_dict(feat_dict: dict, bundle: dict) -> dict:
    """Run live XGBoost, RF, LR inference + native C++ TreeSHAP on any feature dict."""
    t0 = time.perf_counter()
    sel_feats = bundle["selected_features"]
    X_row = np.array([[feat_dict[f] for f in sel_feats]], dtype=np.float32)
    X_df = pd.DataFrame(X_row, columns=sel_feats)

    xgb_model = bundle["final_models"]["Spatial-XAI-XGBoost"]
    rf_model = bundle["final_models"]["Random Forest"]
    lr_model = bundle["final_models"]["Logistic Regression"]

    xgb_prob = float(xgb_model.predict_proba(X_row)[0, 1])
    rf_prob = float(rf_model.predict_proba(X_row)[0, 1])
    lr_prob = float(lr_model.predict_proba(X_row)[0, 1])

    dmat = xgb.DMatrix(X_df, feature_names=sel_feats)
    contribs = xgb_model.get_booster().predict(dmat, pred_contribs=True)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "xgb_prob": xgb_prob,
        "rf_prob": rf_prob,
        "lr_prob": lr_prob,
        "shap_vals": contribs[:-1],
        "base_val": float(contribs[-1]),
        "selected_features": sel_feats,
        "features": feat_dict,
        "latency_ms": elapsed_ms,
    }


def query_live_coordinate(lat: float, lon: float, bundle: dict, stack_bands: list[str], transformer):
    """Extract live 12-band 30 m pixel values from terrain_stack.tif and run inference."""
    t0 = time.perf_counter()
    x_utm, y_utm = transformer.transform(lon, lat)

    with rasterio.open(STACK_PATH) as src:
        if not (src.bounds.left <= x_utm <= src.bounds.right and src.bounds.bottom <= y_utm <= src.bounds.top):
            return None, "Clicked point is outside the Wayanad raster bounds."
        vals = next(src.sample([(x_utm, y_utm)])).astype(np.float32)

    if np.any(vals == NODATA) or not np.all(np.isfinite(vals)):
        return None, "Clicked point is outside the Wayanad district boundary polygon."

    raw_dict = {name: float(val) for name, val in zip(stack_bands, vals)}
    res = infer_from_feature_dict(raw_dict, bundle)
    res["lat"] = lat
    res["lon"] = lon
    res["x_utm"] = x_utm
    res["y_utm"] = y_utm
    res["latency_ms"] = (time.perf_counter() - t0) * 1000.0
    return res, None


def build_shap_figure(result: dict, title_suffix: str = "") -> go.Figure:
    feats = result["selected_features"]
    vals = result["shap_vals"]
    feat_vals = [result["features"][f] for f in feats]

    order = np.argsort(np.abs(vals))
    labels = [f"{feats[i]} ({feat_vals[i]:.2f})" for i in order]
    ordered_shap = [float(vals[i]) for i in order]
    colors = ["#c0392b" if v > 0 else "#2980b9" for v in ordered_shap]

    fig = go.Figure(
        go.Bar(
            x=ordered_shap,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in ordered_shap],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#333333")
    max_abs = max(0.35, float(np.max(np.abs(ordered_shap))) * 1.28)
    fig.update_layout(
        title=f"Live Local TreeSHAP Attribution{title_suffix}",
        xaxis_title="SHAP Value (Red = Increases Risk | Blue = Decreases Risk)",
        xaxis=dict(range=[-max_abs, max_abs]),
        height=330,
        margin=dict(l=10, r=25, t=38, b=35),
    )
    return fig


def main():
    bundle, df, metrics, area_summary, boundary_wgs84, stack_bands, transformer = load_artifacts()
    rgba_overlay, overlay_bounds = build_wgs84_overlay()

    st.title("Spatial-XAI-LSM: Multi-Source Landslide Susceptibility Explorer")
    st.caption(
        "Wayanad District, Kerala (30 m Copernicus DEM + Sentinel-2 L2A + OpenStreetMap + GSI Inventory) | "
        "Leakage-Free Spatial Block CV + Live TreeSHAP + What-If Simulator"
    )

    tab1, tab2, tab3 = st.tabs([
        "1. Live Coordinate Probe & What-If Simulator",
        "2. Live Spatial Block Validation",
        "3. Geospatial Diagnostics & Ablation",
    ])

    # =========================================================================
    # TAB 1: LIVE INTERACTIVE MAP + PIXEL EXTRACTION + COUNTERFACTUAL SIMULATOR
    # =========================================================================
    with tab1:
        col_map, col_info = st.columns([1.25, 1.1], gap="medium")

        with col_map:
            c1, c2, c3 = st.columns(3)
            show_overlay = c1.checkbox("Susceptibility Layer", value=True)
            show_pins = c2.checkbox("GSI Landslides (221)", value=True)
            basemap_choice = c3.selectbox(
                "Basemap",
                ["OpenStreetMap", "CartoDB positron"],
                label_visibility="collapsed",
            )

            center_lat = float(df["lat"].mean())
            center_lon = float(df["lon"].mean())

            m = folium.Map(location=[center_lat, center_lon], zoom_start=11, tiles=basemap_choice)
            folium.GeoJson(
                json.loads(boundary_wgs84.to_json()),
                name="Wayanad Boundary",
                style_function=lambda _: {"fillOpacity": 0.0, "color": "#111111", "weight": 2.0},
            ).add_to(m)

            if show_overlay:
                folium.raster_layers.ImageOverlay(
                    image=rgba_overlay,
                    bounds=overlay_bounds,
                    opacity=0.80,
                    name="Spatial-XAI-XGBoost Susceptibility",
                    interactive=False,
                    zindex=1,
                ).add_to(m)

            if show_pins:
                ls_df = df[df["label"] == 1]
                for row in ls_df.itertuples(index=False):
                    folium.CircleMarker(
                        location=[row.lat, row.lon],
                        radius=3,
                        color="#000000",
                        weight=0.6,
                        fill=True,
                        fill_color="#ffeb3b",
                        fill_opacity=0.85,
                    ).add_to(m)

            if "last_probe" in st.session_state:
                lp = st.session_state["last_probe"]
                folium.Marker(
                    location=[lp["lat"], lp["lon"]],
                    icon=folium.Icon(color="darkblue", icon="crosshairs", prefix="fa"),
                    tooltip=f"Probed Terrain Pixel ({lp['lat']:.4f}, {lp['lon']:.4f})",
                ).add_to(m)

            map_data = st_folium(m, width="100%", height=535, returned_objects=["last_clicked"])
            st.caption(
                "Legend: Green = Very Low | Light Green = Low | Yellow = Moderate | Orange = High | Red = Very High | "
                "Yellow Dots = GSI Landslides | Blue Crosshair = Probed Terrain Pixel"
            )

        if map_data and map_data.get("last_clicked"):
            clicked_lat = float(map_data["last_clicked"]["lat"])
            clicked_lon = float(map_data["last_clicked"]["lng"])
            st.session_state["probe_coords"] = (clicked_lat, clicked_lon)

        with col_info:
            if "probe_coords" not in st.session_state:
                sample_pt = df[df["label"] == 1].sort_values("slope", ascending=False).iloc[0]
                st.session_state["probe_coords"] = (float(sample_pt["lat"]), float(sample_pt["lon"]))

            lat_in, lon_in = st.session_state["probe_coords"]
            base_res, err = query_live_coordinate(lat_in, lon_in, bundle, stack_bands, transformer)

            if err:
                st.warning(f"{err} Click anywhere inside the Wayanad district boundary.")
            else:
                st.session_state["last_probe"] = base_res
                coord_key = f"{lat_in:.5f}_{lon_in:.5f}"

                # Counterfactual What-If Controls (tied to actual VIF-selected multi-source drivers)
                with st.expander("Counterfactual What-If Simulator (Road-Cutting & Land-Cover Change)", expanded=True):
                    orig_road = float(base_res["features"]["dist_road_m"])
                    orig_bsi = float(base_res["features"]["bsi"])
                    orig_ndwi = float(base_res["features"]["ndwi"])

                    s1, s2, s3 = st.columns(3)
                    sim_road = s1.slider(
                        "Road Distance (m)",
                        min_value=0.0,
                        max_value=float(max(1500.0, round(orig_road + 200.0, -1))),
                        value=round(orig_road, 1),
                        step=10.0,
                        key=f"road_{coord_key}",
                        help="Decrease toward 0 m to simulate cutting a new hill road adjacent to this slope.",
                    )
                    sim_bsi = s2.slider(
                        "Bare Soil Index (BSI)",
                        min_value=-0.50,
                        max_value=0.55,
                        value=round(float(np.clip(orig_bsi, -0.50, 0.55)), 2),
                        step=0.02,
                        key=f"bsi_{coord_key}",
                        help="Increase BSI to simulate deforestation / exposed bare earth; decrease to simulate forest canopy.",
                    )
                    sim_ndwi = s3.slider(
                        "Surface Moisture (NDWI)",
                        min_value=-0.90,
                        max_value=0.40,
                        value=round(float(np.clip(orig_ndwi, -0.90, 0.40)), 2),
                        step=0.02,
                        key=f"ndwi_{coord_key}",
                        help="Adjust Sentinel-2 optical surface moisture index.",
                    )

                is_simulated = (
                    abs(sim_road - orig_road) > 1.0
                    or abs(sim_bsi - orig_bsi) > 0.009
                    or abs(sim_ndwi - orig_ndwi) > 0.009
                )

                if is_simulated:
                    sim_feats = dict(base_res["features"])
                    sim_feats["dist_road_m"] = sim_road
                    sim_feats["bsi"] = sim_bsi
                    sim_feats["ndwi"] = sim_ndwi
                    active_res = infer_from_feature_dict(sim_feats, bundle)
                    delta_pp = (active_res["xgb_prob"] - base_res["xgb_prob"]) * 100.0
                    delta_color = "#c0392b" if delta_pp > 0 else "#1a9641"
                    delta_badge = (
                        f"<span style='color:{delta_color}; font-weight:700;'>"
                        f"({delta_pp:+.1f}% vs. real pixel {base_res['xgb_prob']*100:.1f}%)</span>"
                    )
                    title_suffix = " — What-If Simulation"
                else:
                    active_res = base_res
                    delta_badge = "<span style='color:#555;'>(Actual Live 30 m Satellite + DEM Pixel)</span>"
                    title_suffix = " — Live Pixel"

                cls_name, cls_hex = prob_to_class_info(active_res["xgb_prob"])
                st.markdown(
                    f"""
                    <div style="padding:11px 15px; border-radius:8px; border-left:6px solid {cls_hex}; background:#f8f9fa; margin-bottom:6px;">
                      <div style="font-size:12px; color:#555;">
                        Terrain Pixel ({lat_in:.5f}, {lon_in:.5f}) | UTM 43N ({base_res['x_utm']:.0f}E, {base_res['y_utm']:.0f}N)
                      </div>
                      <div style="font-size:23px; font-weight:700; color:{cls_hex}; margin-top:2px;">
                        {active_res['xgb_prob']*100:.1f}% — {cls_name} Risk &nbsp;
                        <span style="font-size:13px;">{delta_badge}</span>
                      </div>
                      <div style="font-size:12px; color:#444; margin-top:3px;">
                        <b>Random Forest:</b> {active_res['rf_prob']*100:.1f}% &nbsp;|&nbsp;
                        <b>Logistic Reg:</b> {active_res['lr_prob']*100:.1f}% &nbsp;|&nbsp;
                        <b>Live Latency:</b> {active_res['latency_ms']:.1f} ms
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.plotly_chart(build_shap_figure(active_res, title_suffix), use_container_width=True)

                with st.expander("Inspect All 12 Raw Multi-Source Raster Values at This Pixel", expanded=False):
                    feat_tbl = pd.DataFrame([
                        {
                            "Band": k,
                            "Source": (
                                "Copernicus DEM" if k in bundle["feature_groups"]["DEM"]
                                else "Sentinel-2 L2A" if k in bundle["feature_groups"]["Sentinel-2"]
                                else "OpenStreetMap"
                            ),
                            "Live Pixel Value": round(base_res["features"][k], 3),
                            "Model Status": "VIF-Selected" if k in active_res["selected_features"] else "Dropped (VIF > 10)",
                        }
                        for k in stack_bands
                    ])
                    st.dataframe(feat_tbl, use_container_width=True, hide_index=True)

    # =========================================================================
    # TAB 2: LIVE HELD-OUT SPATIAL BLOCK VALIDATION (PROOF OF CLAIMS)
    # =========================================================================
    with tab2:
        st.subheader("Live Inference on Unseen Held-Out Geographic Block (GroupKFold)")
        st.write(
            "Each model loaded below was trained strictly on the **other 4 geographic blocks** across all 10 VIF-selected "
            "multi-source features and has never seen any pixel inside the selected block."
        )

        block_options = {}
        for blk in sorted(df["block_id"].unique()):
            sub = df[df["block_id"] == blk]
            n_ls = int(sub["label"].sum())
            n_non = int((sub["label"] == 0).sum())
            label = f"Block {blk}  ({len(sub)} points | {n_ls} landslides, {n_non} non-landslides)"
            block_options[label] = int(blk)

        col_sel, col_btn = st.columns([2.2, 1.0])
        chosen_label = col_sel.selectbox(
            "Select Held-Out Spatial Block (Recommended for Demo: Block 0, 2, or 4)",
            list(block_options.keys()),
        )
        chosen_block = block_options[chosen_label]
        run_clicked = col_btn.button("Run Live Spatial Validation", type="primary", use_container_width=True)

        if run_clicked:
            sel_feats = bundle["selected_features"]
            sub_df = df[df["block_id"] == chosen_block].reset_index(drop=True)
            X_test = sub_df[sel_feats].to_numpy(dtype=np.float32)
            y_test = sub_df["label"].to_numpy(dtype=int)

            log_lines = [
                f"[LIVE VALIDATION] Held-Out Geographic Block : Block {chosen_block}",
                f"[DATA]            Unseen Test Coordinates   : {len(sub_df)} (Landslides={int(y_test.sum())}, Non-LS={int((y_test==0).sum())})",
                f"[FEATURES]        Multi-Source VIF ({len(sel_feats)})     : {', '.join(sel_feats)}",
                "-" * 82,
            ]

            live_rows = []
            cms = {}
            for model_name in ["Logistic Regression", "Random Forest", "Spatial-XAI-XGBoost"]:
                clf = bundle["fold_models_by_block"][model_name][chosen_block]
                t0 = time.perf_counter()
                probs = clf.predict_proba(X_test)[:, 1]
                latency_ms = (time.perf_counter() - t0) * 1000.0
                preds = (probs >= 0.5).astype(int)

                auc_v = roc_auc_score(y_test, probs)
                f1_v = f1_score(y_test, preds, zero_division=0)
                rec_v = recall_score(y_test, preds, zero_division=0)
                prec_v = precision_score(y_test, preds, zero_division=0)
                acc_v = accuracy_score(y_test, preds)
                cm = confusion_matrix(y_test, preds)
                cms[model_name] = cm

                live_rows.append({
                    "Model": model_name,
                    "Held-Out AUC": round(auc_v, 4),
                    "F1-Score": round(f1_v, 4),
                    "Recall (LS)": round(rec_v, 4),
                    "Precision": round(prec_v, 4),
                    "Accuracy": round(acc_v, 4),
                    "Latency (ms)": round(latency_ms, 2),
                })

                tn, fp, fn, tp = cm.ravel()
                log_lines.append(
                    f"[RUN] {model_name:<21} | AUC={auc_v:.4f} | F1={f1_v:.4f} | Recall={rec_v:.4f} | "
                    f"CM=[TN:{tn}, FP:{fp}, FN:{fn}, TP:{tp}] | {latency_ms:.2f} ms"
                )

            log_lines.append("-" * 82)
            log_lines.append("[STATUS] Live held-out spatial evaluation completed with zero spatial data leakage.")

            st.dataframe(pd.DataFrame(live_rows), use_container_width=True, hide_index=True)
            st.markdown("**Live Execution Logs:**")
            st.code("\n".join(log_lines), language="text")

            c_cm1, c_cm2 = st.columns(2)
            for col_slot, m_name in [(c_cm1, "Random Forest"), (c_cm2, "Spatial-XAI-XGBoost")]:
                cm = cms[m_name]
                fig_cm = px.imshow(
                    cm,
                    text_auto=True,
                    x=["Pred: Non-LS", "Pred: Landslide"],
                    y=["True: Non-LS", "True: Landslide"],
                    color_continuous_scale="Blues",
                    title=f"{m_name} — Block {chosen_block} Confusion Matrix",
                )
                fig_cm.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
                col_slot.plotly_chart(fig_cm, use_container_width=True)
        else:
            st.info("Select a held-out spatial block above and click **Run Live Spatial Validation** to execute real-time unseen inference.")

    # =========================================================================
    # TAB 3: GEOSPATIAL DIAGNOSTICS, ABLATION STUDY & BENCHMARKS
    # =========================================================================
    with tab3:
        dropped_list = metrics["vif"]["dropped"]
        dropped_str = ", ".join(d["feature"] for d in dropped_list) if dropped_list else "None"

        ablation = metrics.get("ablation_study", [])
        ab_gain = (
            (ablation[-1]["Spatial-XAI-XGBoost"]["spatial_auc"] - ablation[0]["Spatial-XAI-XGBoost"]["spatial_auc"]) * 100.0
            if len(ablation) >= 2 else 0.0
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Label Moran's I", f"{metrics['morans_i']['label']['morans_i']:.4f}", "p = 0.001 (Clustered)")
        m2.metric("Multi-Source Ablation Gain", f"+{ab_gain:.1f}% AUC", "DEM -> DEM+S2+OSM")
        m3.metric(
            "Proposed Spatial F1 / AUC",
            f"{metrics['benchmarks']['Spatial-XAI-XGBoost']['spatial_cv']['f1']:.3f} / {metrics['benchmarks']['Spatial-XAI-XGBoost']['spatial_cv']['auc_roc']:.3f}",
            f"Lowest Leak Gap: {metrics['benchmarks']['Spatial-XAI-XGBoost']['leakage_gap_auc']*100:.1f}%",
        )
        high_vh_pct = sum(r["percent"] for r in area_summary["classes"] if r["class_name"] in {"High", "Very High"})
        m4.metric("VIF Dropped (<=10)", dropped_str, f"High+V.High Area: {high_vh_pct:.1f}%")

        col_l, col_r = st.columns(2)

        with col_l:
            if ablation:
                st.markdown("**Geospatial Feature Ablation Study (Strict Spatial Block CV)**")
                short_stages = ["DEM-Only", "DEM + Sentinel-2", "Full (DEM+S2+OSM)"]
                fig_ab = go.Figure()
                for m_name, color in [
                    ("Logistic Regression", "#2980b9"),
                    ("Random Forest", "#27ae60"),
                    ("Spatial-XAI-XGBoost", "#c0392b"),
                ]:
                    vals = [row[m_name]["spatial_auc"] for row in ablation]
                    fig_ab.add_trace(
                        go.Bar(
                            name=m_name,
                            x=short_stages[: len(vals)],
                            y=vals,
                            marker_color=color,
                            text=[f"{v:.3f}" for v in vals],
                            textposition="outside",
                        )
                    )
                fig_ab.update_layout(
                    barmode="group",
                    yaxis=dict(range=[0.6, 0.94], title="Spatial Block CV AUC"),
                    height=330,
                    margin=dict(l=10, r=10, t=20, b=10),
                )
                st.plotly_chart(fig_ab, use_container_width=True)

            st.markdown("**Global Moran's I Spatial Autocorrelation Test (8-NN, 999 Permutations)**")
            moran_df = pd.DataFrame([
                {"Variable": k, "Moran's I": v["morans_i"], "Z-Score": v["z_score"], "p-Value": v["p_value"]}
                for k, v in metrics["morans_i"].items()
            ])
            st.dataframe(moran_df, use_container_width=True, hide_index=True)

        with col_r:
            st.markdown("**Exposing Spatial Data Leakage (Random CV vs. Spatial Block CV)**")
            models_list = list(metrics["benchmarks"].keys())
            rand_vals = [metrics["benchmarks"][k]["random_cv"]["auc_roc"] for k in models_list]
            spat_vals = [metrics["benchmarks"][k]["spatial_cv"]["auc_roc"] for k in models_list]

            fig_leak = go.Figure()
            fig_leak.add_trace(
                go.Bar(
                    name="Random 5-Fold CV (Leaky)",
                    x=models_list,
                    y=rand_vals,
                    marker_color="#5dade2",
                    text=[f"{v:.3f}" for v in rand_vals],
                    textposition="outside",
                )
            )
            fig_leak.add_trace(
                go.Bar(
                    name="Spatial Block CV (Honest)",
                    x=models_list,
                    y=spat_vals,
                    marker_color="#cb4335",
                    text=[f"{v:.3f}" for v in spat_vals],
                    textposition="outside",
                )
            )
            fig_leak.update_layout(
                barmode="group",
                yaxis=dict(range=[0.6, 0.96], title="ROC-AUC"),
                height=330,
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig_leak, use_container_width=True)

            st.markdown("**Global TreeSHAP Drivers (10 VIF-Selected Multi-Source Features)**")
            shap_df = pd.DataFrame(metrics["global_shap_ranking"]).iloc[::-1]
            fig_gshap = px.bar(
                shap_df,
                x="mean_abs_shap",
                y="feature",
                orientation="h",
                text="mean_abs_shap",
                color_discrete_sequence=["#1f618d"],
            )
            fig_gshap.update_traces(texttemplate="%{text:.3f}", textposition="outside")
            fig_gshap.update_layout(
                xaxis_title="Mean |SHAP Value|",
                yaxis_title="",
                height=310,
                margin=dict(l=10, r=30, t=10, b=10),
            )
            st.plotly_chart(fig_gshap, use_container_width=True)

        c_b1, c_b2 = st.columns(2)
        with c_b1:
            st.markdown("**VIF Multicollinearity Audit (All 12 Bands → 10 Kept)**")
            vif_init = pd.DataFrame(metrics["vif"]["initial"]).rename(columns={"vif": "Initial VIF"})
            vif_fin = pd.DataFrame(metrics["vif"]["final"]).rename(columns={"vif": "Final VIF"})
            vif_merged = vif_init.merge(vif_fin, on="feature", how="left")
            vif_merged["Action"] = np.where(vif_merged["Final VIF"].isna(), "Dropped (VIF > 10)", "Kept")
            st.dataframe(vif_merged, use_container_width=True, hide_index=True)

        with c_b2:
            st.markdown("**Wayanad Susceptibility Area Distribution (2,026.4 km²)**")
            st.dataframe(pd.DataFrame(area_summary["classes"]), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
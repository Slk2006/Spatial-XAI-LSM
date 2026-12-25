import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix,
)
import xgboost as xgb

DATA_CSV = Path("data/processed/dataset.csv")
MODELS_DIR = Path("models")
OUT_DIR = Path("outputs")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_GROUPS = {
    "DEM": ["elevation", "slope", "aspect_sin", "aspect_cos", "curvature", "tri", "tpi"],
    "Sentinel-2": ["ndvi", "ndwi", "bsi"],
    "OSM Proximity": ["dist_road_m", "dist_stream_m"],
}
ALL_FEATURES = (
    FEATURE_GROUPS["DEM"]
    + FEATURE_GROUPS["Sentinel-2"]
    + FEATURE_GROUPS["OSM Proximity"]
)

VIF_THRESHOLD = 10.0
RANDOM_SEED = 42


def compute_morans_i(
    coords: np.ndarray, values: np.ndarray, k: int = 8, n_perm: int = 999, seed: int = 42
) -> dict:
    """Compute Global Moran's I with row-standardized k-NN weights and permutation p-value."""
    rng = np.random.default_rng(seed)
    n = len(values)
    dists = cdist(coords, coords)
    np.fill_diagonal(dists, np.inf)

    W = np.zeros((n, n), dtype=np.float64)
    knn_idx = np.argpartition(dists, k, axis=1)[:, :k]
    rows = np.repeat(np.arange(n), k)
    W[rows, knn_idx.ravel()] = 1.0 / k

    z = values.astype(np.float64) - np.mean(values)
    denom = float(np.dot(z, z))
    if denom == 0.0:
        return {"morans_i": 0.0, "expected_i": -1.0 / (n - 1), "z_score": 0.0, "p_value": 1.0}

    i_obs = float((z @ W @ z) / denom)
    perm_vals = np.empty(n_perm, dtype=np.float64)
    for p in range(n_perm):
        zp = rng.permutation(z)
        perm_vals[p] = (zp @ W @ zp) / denom

    p_val = float((np.sum(perm_vals >= i_obs) + 1) / (n_perm + 1))
    z_score = float((i_obs - perm_vals.mean()) / (perm_vals.std() + 1e-12))
    return {
        "morans_i": round(i_obs, 4),
        "expected_i": round(-1.0 / (n - 1), 4),
        "z_score": round(z_score, 2),
        "p_value": round(p_val, 4),
    }


def compute_vif_table(df_X: pd.DataFrame) -> pd.DataFrame:
    """Standardize columns before OLS VIF for numerical stability across mixed units."""
    X_std = StandardScaler().fit_transform(df_X.to_numpy(dtype=np.float64))
    X_const = sm.add_constant(X_std, has_constant="add")
    rows = []
    for idx, col in enumerate(df_X.columns):
        vif_val = variance_inflation_factor(X_const, idx + 1)
        rows.append({"feature": col, "vif": round(float(vif_val), 3)})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def run_iterative_vif(df: pd.DataFrame, features: list[str], threshold: float = 10.0):
    avail = [f for f in features if f in df.columns]
    initial_vif = compute_vif_table(df[avail])
    kept = list(avail)
    dropped = []

    while len(kept) > 2:
        tbl = compute_vif_table(df[kept])
        max_row = tbl.iloc[0]
        if max_row["vif"] > threshold:
            dropped.append({"feature": str(max_row["feature"]), "vif_at_drop": float(max_row["vif"])})
            kept.remove(str(max_row["feature"]))
        else:
            break

    final_vif = compute_vif_table(df[kept])
    return kept, initial_vif, final_vif, dropped


def fit_predict_frequency_ratio(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_bins: int = 5
) -> np.ndarray:
    """Classical GIS Frequency Ratio baseline fitted strictly inside each training fold."""
    n_features = X_tr.shape[1]
    lsi_tr = np.zeros(len(X_tr), dtype=np.float64)
    lsi_te = np.zeros(len(X_te), dtype=np.float64)

    base_rate = float(np.sum(y_tr == 1)) / float(len(y_tr))
    for j in range(n_features):
        col_tr = X_tr[:, j]
        col_te = X_te[:, j]
        edges = np.unique(np.quantile(col_tr, np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 3:
            continue
        inner_edges = edges[1:-1]
        bins_tr = np.digitize(col_tr, inner_edges)
        bins_te = np.digitize(col_te, inner_edges)

        fr_lookup = {}
        for b in range(len(inner_edges) + 1):
            mask_b = bins_tr == b
            n_b = float(np.sum(mask_b))
            n_pos_b = float(np.sum(y_tr[mask_b] == 1))
            fr_lookup[b] = ((n_pos_b + 0.5) / (n_b + 1.0)) / (base_rate + 1e-9)

        lsi_tr += np.array([fr_lookup.get(b, 1.0) for b in bins_tr])
        lsi_te += np.array([fr_lookup.get(b, 1.0) for b in bins_te])

    cal = LogisticRegression(C=1.0, random_state=RANDOM_SEED)
    cal.fit(lsi_tr.reshape(-1, 1), y_tr)
    return cal.predict_proba(lsi_te.reshape(-1, 1))[:, 1]


def build_ml_model(name: str):
    if name == "Logistic Regression":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=RANDOM_SEED)),
        ])
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    if name == "Spatial-XAI-XGBoost":
        # Spatially regularized shallow boosting (depth=2 captures pairwise interactions
        # like slope x NDVI or slope x dist_road without memorizing local block coordinates)
        return xgb.XGBClassifier(
            n_estimators=160,
            max_depth=2,
            learning_rate=0.04,
            subsample=0.75,
            colsample_bytree=0.75,
            reg_lambda=5.0,
            reg_alpha=1.0,
            min_child_weight=5,
            gamma=0.2,
            eval_metric="logloss",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model: {name}")


def evaluate_oof(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds).tolist()
    return {
        "auc_roc": round(float(roc_auc_score(y_true, probs)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "confusion_matrix": cm,
    }


def compute_exact_treeshap(model: xgb.XGBClassifier, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    dmat = xgb.DMatrix(X, feature_names=list(X.columns))
    contribs = model.get_booster().predict(dmat, pred_contribs=True)
    return contribs[:, :-1], contribs[:, -1]


def run_ablation_study(df: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> list[dict]:
    """3-stage Geospatial Feature Ablation under strict Spatial Block CV (GroupKFold)."""
    stages = [
        ("Stage A: DEM-Only", FEATURE_GROUPS["DEM"]),
        ("Stage B: DEM + Sentinel-2", FEATURE_GROUPS["DEM"] + FEATURE_GROUPS["Sentinel-2"]),
        ("Stage C: Full Multi-Source (DEM + S2 + OSM)", ALL_FEATURES),
    ]
    gkf = GroupKFold(n_splits=5)
    results = []

    for stage_name, raw_cols in stages:
        kept_cols, _, _, dropped = run_iterative_vif(df, raw_cols, threshold=VIF_THRESHOLD)
        X_sub = df[kept_cols].to_numpy(dtype=np.float32)

        stage_metrics = {
            "stage": stage_name,
            "n_raw_features": len([c for c in raw_cols if c in df.columns]),
            "n_vif_features": len(kept_cols),
            "features_used": kept_cols,
            "dropped_vif": [d["feature"] for d in dropped],
        }

        for m_name in ["Logistic Regression", "Random Forest", "Spatial-XAI-XGBoost"]:
            oof_p = np.zeros(len(df), dtype=np.float64)
            for tr_idx, te_idx in gkf.split(X_sub, y, groups=groups):
                clf = build_ml_model(m_name)
                clf.fit(X_sub[tr_idx], y[tr_idx])
                oof_p[te_idx] = clf.predict_proba(X_sub[te_idx])[:, 1]
            ev = evaluate_oof(y, oof_p)
            stage_metrics[m_name] = {"spatial_auc": ev["auc_roc"], "spatial_f1": ev["f1"], "spatial_recall": ev["recall"]}

        results.append(stage_metrics)
    return results


def main() -> None:
    df = pd.read_csv(DATA_CSV)
    available_features = [f for f in ALL_FEATURES if f in df.columns]
    y = df["label"].to_numpy(dtype=int)
    groups = df["block_id"].to_numpy(dtype=int)
    coords = df[["x_utm", "y_utm"]].to_numpy(dtype=np.float64)

    # 1. Global Moran's I across modalities (Geospatial Proof #1)
    print("[1/6] Computing Global Moran's I across DEM, Sentinel-2, OSM & Labels (8-NN, 999 perms)...")
    moran_cols = [c for c in ["elevation", "slope", "ndvi", "dist_road_m", "dist_stream_m", "label"] if c in df.columns]
    morans_results = {}
    for col in moran_cols:
        morans_results[col] = compute_morans_i(coords, df[col].to_numpy(), k=8, n_perm=999, seed=RANDOM_SEED)
        r = morans_results[col]
        print(f"      {col:<14} | I = {r['morans_i']:>6.4f} | Z = {r['z_score']:>6.2f} | p = {r['p_value']:.4f}")

    # 2. Iterative VIF Filtering across all 12 bands (Geospatial Proof #2)
    print(f"\n[2/6] Running Iterative VIF Filtering across {len(available_features)} multi-source bands (threshold <= {VIF_THRESHOLD})...")
    selected_features, initial_vif, final_vif, dropped_vif = run_iterative_vif(
        df, available_features, threshold=VIF_THRESHOLD
    )
    print("      Initial VIF:\n", initial_vif.to_string(index=False))
    print(f"      Dropped due to VIF > {VIF_THRESHOLD}: {dropped_vif}")
    print(f"      Final VIF-selected features ({len(selected_features)}): {selected_features}")

    # 3. 3-Stage Geospatial Feature Ablation Study (Geospatial Proof #3)
    print("\n[3/6] Running 3-Stage Geospatial Feature Ablation Study (Strict Spatial Block CV)...")
    ablation_results = run_ablation_study(df, y, groups)
    ablation_rows = []
    for row in ablation_results:
        ablation_rows.append({
            "Stage": row["stage"],
            "Features": row["n_vif_features"],
            "LR Spat AUC": row["Logistic Regression"]["spatial_auc"],
            "RF Spat AUC": row["Random Forest"]["spatial_auc"],
            "XGB Spat AUC": row["Spatial-XAI-XGBoost"]["spatial_auc"],
            "XGB Spat F1": row["Spatial-XAI-XGBoost"]["spatial_f1"],
        })
    print("\n=== GEOSPATIAL FEATURE ABLATION TABLE (Slide 4 Justification) ===")
    print(pd.DataFrame(ablation_rows).to_string(index=False))

    # 4. Full 4-Model Benchmark on VIF-Selected Multi-Source Stack
    print("\n[4/6] Benchmarking 4 Models on Full Multi-Source Stack: Random CV vs. Spatial Block CV...")
    X = df[selected_features].to_numpy(dtype=np.float32)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    gkf = GroupKFold(n_splits=5)

    model_names = [
        "Frequency Ratio (GIS)",
        "Logistic Regression",
        "Random Forest",
        "Spatial-XAI-XGBoost",
    ]
    oof_random = {m: np.zeros(len(df), dtype=np.float64) for m in model_names}
    oof_spatial = {m: np.zeros(len(df), dtype=np.float64) for m in model_names}
    fold_models_by_block = {m: {} for m in model_names if m != "Frequency Ratio (GIS)"}

    for tr_idx, te_idx in skf.split(X, y):
        oof_random["Frequency Ratio (GIS)"][te_idx] = fit_predict_frequency_ratio(X[tr_idx], y[tr_idx], X[te_idx])
        for m in ["Logistic Regression", "Random Forest", "Spatial-XAI-XGBoost"]:
            clf = build_ml_model(m)
            clf.fit(X[tr_idx], y[tr_idx])
            oof_random[m][te_idx] = clf.predict_proba(X[te_idx])[:, 1]

    for tr_idx, te_idx in gkf.split(X, y, groups=groups):
        block_key = int(np.unique(groups[te_idx])[0])
        oof_spatial["Frequency Ratio (GIS)"][te_idx] = fit_predict_frequency_ratio(X[tr_idx], y[tr_idx], X[te_idx])
        for m in ["Logistic Regression", "Random Forest", "Spatial-XAI-XGBoost"]:
            clf = build_ml_model(m)
            clf.fit(X[tr_idx], y[tr_idx])
            oof_spatial[m][te_idx] = clf.predict_proba(X[te_idx])[:, 1]
            fold_models_by_block[m][block_key] = clf

    benchmark_rows = []
    metrics_by_model = {}
    for m in model_names:
        r_m = evaluate_oof(y, oof_random[m])
        s_m = evaluate_oof(y, oof_spatial[m])
        leak_gap = round(r_m["auc_roc"] - s_m["auc_roc"], 4)
        metrics_by_model[m] = {"random_cv": r_m, "spatial_cv": s_m, "leakage_gap_auc": leak_gap}
        benchmark_rows.append({
            "Model": m,
            "Rand AUC": r_m["auc_roc"],
            "Spat AUC": s_m["auc_roc"],
            "Leak Gap": leak_gap,
            "Spat F1": s_m["f1"],
            "Spat Recall": s_m["recall"],
        })

    print("\n=== BENCHMARK SUMMARY TABLE (Copy into Slide 6 & 1-Page PDF) ===")
    print(pd.DataFrame(benchmark_rows).to_string(index=False))

    per_block_xgb = {}
    print("\n=== PER-BLOCK HELD-OUT PERFORMANCE (Spatial-XAI-XGBoost) ===")
    for blk in sorted(np.unique(groups)):
        mask_b = groups == blk
        yb = y[mask_b]
        pb = oof_spatial["Spatial-XAI-XGBoost"][mask_b]
        mb = evaluate_oof(yb, pb)
        per_block_xgb[str(int(blk))] = {
            "n_samples": int(mask_b.sum()),
            "n_landslides": int(yb.sum()),
            "n_non_landslides": int((yb == 0).sum()),
            **mb,
        }
        print(
            f"Block {blk} (n={mask_b.sum():>3}, LS={yb.sum():>3}) | "
            f"AUC={mb['auc_roc']:.4f} | F1={mb['f1']:.4f} | Recall={mb['recall']:.4f}"
        )

    # 5. Train Final Full-Dataset Models & Global TreeSHAP
    print("\n[5/6] Training final multi-source models & computing Global TreeSHAP...")
    final_models = {}
    for m in ["Logistic Regression", "Random Forest", "Spatial-XAI-XGBoost"]:
        clf = build_ml_model(m)
        clf.fit(X, y)
        final_models[m] = clf

    X_df = pd.DataFrame(X, columns=selected_features)
    shap_vals, base_vals = compute_exact_treeshap(final_models["Spatial-XAI-XGBoost"], X_df)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_ranking = [
        {"feature": f, "mean_abs_shap": round(float(v), 4)}
        for f, v in sorted(zip(selected_features, mean_abs_shap), key=lambda t: t[1], reverse=True)
    ]
    print("      Top Global TreeSHAP Drivers:")
    for r in shap_ranking:
        print(f"        {r['feature']:<15} : {r['mean_abs_shap']:.4f}")

    # Save artifacts
    oof_df = df[["point_id", "lon", "lat", "label", "block_id"]].copy()
    for m in model_names:
        slug = m.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
        oof_df[f"rand_{slug}"] = oof_random[m]
        oof_df[f"spat_{slug}"] = oof_spatial[m]
    oof_df.to_csv(MODELS_DIR / "oof_predictions.csv", index=False)

    bundle = {
        "selected_features": selected_features,
        "all_features": available_features,
        "feature_groups": FEATURE_GROUPS,
        "final_models": final_models,
        "fold_models_by_block": fold_models_by_block,
        "xgb_base_value_logodds": float(base_vals[0]),
    }
    joblib.dump(bundle, MODELS_DIR / "trained_models.joblib")

    summary_payload = {
        "study_area": "Wayanad District, Kerala, India",
        "n_samples": int(len(df)),
        "n_landslides": int(y.sum()),
        "n_non_landslides": int((y == 0).sum()),
        "morans_i": morans_results,
        "vif": {
            "threshold": VIF_THRESHOLD,
            "initial": initial_vif.to_dict(orient="records"),
            "dropped": dropped_vif,
            "final": final_vif.to_dict(orient="records"),
            "selected_features": selected_features,
        },
        "ablation_study": ablation_results,
        "benchmarks": metrics_by_model,
        "per_block_xgb": per_block_xgb,
        "global_shap_ranking": shap_ranking,
    }
    with open(MODELS_DIR / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    # 6. Export 4 Slide-Ready Plots
    print("\n[6/6] Exporting ROC, Leakage Gap, Global SHAP, and Geospatial Ablation plots...")
    palette = {
        "Frequency Ratio (GIS)": "#7f8c8d",
        "Logistic Regression": "#2980b9",
        "Random Forest": "#27ae60",
        "Spatial-XAI-XGBoost": "#c0392b",
    }

    # Plot A: Side-by-Side ROC Curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), dpi=200)
    for ax, title, oof_dict in [
        (axes[0], "Random 5-Fold CV (Leaky Baseline)", oof_random),
        (axes[1], "Spatial Block 5-Fold CV (Leakage-Free)", oof_spatial),
    ]:
        for m in model_names:
            fpr, tpr, _ = roc_curve(y, oof_dict[m])
            auc_v = roc_auc_score(y, oof_dict[m])
            lw = 2.6 if m == "Spatial-XAI-XGBoost" else 1.7
            ax.plot(fpr, tpr, label=f"{m} (AUC={auc_v:.3f})", color=palette[m], linewidth=lw)
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.9, alpha=0.6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
        ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_roc_random_vs_spatial.png")
    plt.close()

    # Plot B: Spatial Data Leakage Gap Bar Chart
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=200)
    x_pos = np.arange(len(model_names))
    w = 0.35
    rand_aucs = [metrics_by_model[m]["random_cv"]["auc_roc"] for m in model_names]
    spat_aucs = [metrics_by_model[m]["spatial_cv"]["auc_roc"] for m in model_names]

    b1 = ax.bar(x_pos - w / 2, rand_aucs, width=w, label="Random 5-Fold CV (Inflated)", color="#5dade2")
    b2 = ax.bar(x_pos + w / 2, spat_aucs, width=w, label="Spatial Block CV (Honest)", color="#cb4335")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(model_names, rotation=12, ha="right", fontsize=9)
    ax.set_ylim(0.5, 1.04)
    ax.set_ylabel("ROC-AUC Score")
    ax.set_title("Exposing Spatial Data Leakage: Random CV vs. Spatial Block CV", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "03_leakage_gap_bar.png")
    plt.close()

    # Plot C: Global TreeSHAP Feature Importance
    fig, ax = plt.subplots(figsize=(7.8, 4.6), dpi=200)
    feats_ord = [r["feature"] for r in reversed(shap_ranking)]
    vals_ord = [r["mean_abs_shap"] for r in reversed(shap_ranking)]
    bars = ax.barh(feats_ord, vals_ord, color="#1f618d")
    for bar, v in zip(bars, vals_ord):
        ax.text(v + 0.012, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.5)
    ax.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds of Landslide)")
    ax.set_title("Global Multi-Source Terrain Drivers — Spatial-XAI-XGBoost", fontsize=11, fontweight="bold")
    ax.set_xlim(0, max(vals_ord) * 1.18)
    ax.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_global_shap_summary.png")
    plt.close()

    # Plot D: 3-Stage Geospatial Feature Ablation Chart (Slide 4)
    fig, ax = plt.subplots(figsize=(8.6, 4.6), dpi=200)
    short_labels = ["DEM-Only\n(Topography)", "DEM + Sentinel-2\n(+ Optical Indices)", "Full Multi-Source\n(+ OSM Roads/Streams)"]
    x_ab = np.arange(len(short_labels))
    w_ab = 0.25

    for offset, m_name, color in [
        (-w_ab, "Logistic Regression", "#2980b9"),
        (0.0, "Random Forest", "#27ae60"),
        (w_ab, "Spatial-XAI-XGBoost", "#c0392b"),
    ]:
        vals = [row[m_name]["spatial_auc"] for row in ablation_results]
        bars = ax.bar(x_ab + offset, vals, width=w_ab, label=m_name, color=color)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.007, f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x_ab)
    ax.set_xticklabels(short_labels, fontsize=9.5)
    ax.set_ylim(0.55, 0.96)
    ax.set_ylabel("Spatial Block CV ROC-AUC")
    ax.set_title("Geospatial Feature Ablation: Value of Multi-Source Data Fusion", fontsize=11, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT_DIR / "06_geospatial_ablation.png")
    plt.close()

    print("\n[OK] Saved multi-source models, metrics_summary.json, and 4 plots in outputs/.")


if __name__ == "__main__":
    main()
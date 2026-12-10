"""
04_modeling_cv.py
RQ2: Parcel-level prediction of top-decile 2025 commercial property-crime exposure
vs. prior-year ZIP-average baseline across:
  - 5-fold Spatial Block CV (GroupKFold on 1 km blocks)
  - 5-fold Stratified Random CV (to quantify spatial leakage inflation)
  - Temporal Holdout (2023 -> 2024 train; 2024 -> 2025 test)
Compares Structural-only vs. Full (including prior-year crime) feature sets,
plus 150m/400m/Retail-Fraud sensitivity checks and permutation feature importance.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = PROJECT_ROOT / "data" / "processed"
SEED = 42

STRUCTURAL_COLS = [
    "acreage",
    "is_industrial_301",
    "is_condo",
    "building_age",
    "has_year_built",
    "in_historic_district",
    "comm_parcels_250m",
    "in_sfha",
    "in_zone_d",
    "dist_to_sfha_m",
    "dist_to_fire_station_m",
    "hydrants_150m",
    "dist_to_downtown_m",
]

PRIOR_CRIME_SUFFIXES = [
    "bop_250m",
    "larceny_250m",
    "burglary_250m",
    "vandalism_250m",
    "robbery_arson_250m",
    "retail_fraud_250m",
]


def eval_scores(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    """Compute ROC-AUC, PR-AUC, Gini, and Top-Decile Precision/Recall/Lift."""
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    base_rate = float(y_true.mean())
    roc = float(roc_auc_score(y_true, y_score))
    pr = float(average_precision_score(y_true, y_score))
    gini = 2.0 * roc - 1.0

    # Top-decile cut (exact top 10% highest-scored parcels)
    k = max(1, int(round(0.10 * len(y_true))))
    top_idx = np.argsort(-y_score, kind="mergesort")[:k]
    prec10 = float(y_true[top_idx].mean())
    rec10 = float(y_true[top_idx].sum() / max(y_true.sum(), 1))
    lift10 = prec10 / base_rate if base_rate > 0 else 0.0

    return {
        "roc_auc": round(roc, 4),
        "pr_auc": round(pr, 4),
        "gini": round(gini, 4),
        "top10_precision": round(prec10, 4),
        "top10_recall": round(rec10, 4),
        "top10_lift": round(lift10, 2),
    }


def make_models():
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED),
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=10,
            class_weight="balanced", n_jobs=-1, random_state=SEED,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150, max_depth=4, learning_rate=0.05,
            min_samples_leaf=15, random_state=SEED,
        ),
        "kNN (k=15)": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=15, n_jobs=-1),
        ),
    }


def run_cv_oof(X: pd.DataFrame, y: np.ndarray, splitter, groups=None) -> dict:
    """Run out-of-fold CV for all models and return metrics + OOF probabilities."""
    oof_preds = {}
    metrics = {}
    for name, clf in make_models().items():
        oof = np.zeros(len(y), dtype=float)
        splits = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
        for tr_idx, te_idx in splits:
            clf.fit(X.iloc[tr_idx], y[tr_idx])
            oof[te_idx] = clf.predict_proba(X.iloc[te_idx])[:, 1]
        oof_preds[name] = oof
        metrics[name] = eval_scores(y, oof)
    return metrics, oof_preds


def main():
    df = pd.read_parquet(PROC_DIR / "parcel_features_internal.parquet")
    y25 = df["top10_250m_2025"].values.astype(int)
    y24 = df["top10_250m_2024"].values.astype(int)
    groups = df["block_1km"].values

    # Build Structural, Full-2024 (for 2025 target), and Full-2023 (for 2024 temporal train)
    X_struct = df[STRUCTURAL_COLS].copy()

    def build_full(prev_yr: int) -> pd.DataFrame:
        rename_map = {f"{s}_{prev_yr}": f"prev_{s}" for s in PRIOR_CRIME_SUFFIXES}
        cols = STRUCTURAL_COLS + list(rename_map.keys())
        out = df[cols].copy().rename(columns=rename_map)
        return out

    X_full_24 = build_full(2024)  # predicts 2025
    X_full_23 = build_full(2023)  # predicts 2024 (temporal train)

    # ------------------------------------------------------------------
    # 1. Prior-Year ZIP-Average Baseline (2024 ZCTA mean -> rank 2025)
    # ------------------------------------------------------------------
    zip_mean_24 = df.groupby("zcta")["bop_250m_2024"].transform("mean").values
    zip_baseline_metrics = eval_scores(y25, zip_mean_24)
    print("[1] ZIP Baseline (2024 ZCTA Mean -> 2025 Top-10%):", zip_baseline_metrics)

    # ------------------------------------------------------------------
    # 2. Spatial Block CV (GroupKFold) vs. Random CV (StratifiedKFold)
    # ------------------------------------------------------------------
    gkf = GroupKFold(n_splits=5)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print("\n[2] Running 5-fold Spatial Block CV vs. Random CV (Structural-only)...")
    struct_spatial, struct_spatial_oof = run_cv_oof(X_struct, y25, gkf, groups=groups)
    struct_random, struct_random_oof = run_cv_oof(X_struct, y25, skf)
    for m in struct_spatial:
        d_pr = struct_random[m]["pr_auc"] - struct_spatial[m]["pr_auc"]
        print(f"    {m:20s} | Spatial PR={struct_spatial[m]['pr_auc']:.4f} ROC={struct_spatial[m]['roc_auc']:.4f} Lift={struct_spatial[m]['top10_lift']:.2f}x"
              f" | Random PR={struct_random[m]['pr_auc']:.4f} (Leakage +{d_pr:.4f})")

    print("\n[3] Running 5-fold Spatial Block CV vs. Random CV (Full model with 2024 crime)...")
    full_spatial, full_spatial_oof = run_cv_oof(X_full_24, y25, gkf, groups=groups)
    full_random, full_random_oof = run_cv_oof(X_full_24, y25, skf)
    for m in full_spatial:
        d_pr = full_random[m]["pr_auc"] - full_spatial[m]["pr_auc"]
        print(f"    {m:20s} | Spatial PR={full_spatial[m]['pr_auc']:.4f} ROC={full_spatial[m]['roc_auc']:.4f} Lift={full_spatial[m]['top10_lift']:.2f}x"
              f" | Random PR={full_random[m]['pr_auc']:.4f} (Leakage +{d_pr:.4f})")

    # ------------------------------------------------------------------
    # 3. Temporal Holdout (Train 2023->2024, Test 2024->2025)
    # ------------------------------------------------------------------
    print("\n[4] Running Temporal Holdout (Train 2023->2024, Test 2024->2025)...")
    temporal_struct = {}
    temporal_full = {}
    temporal_full_probs = {}
    temporal_struct_probs = {}
    for name, clf in make_models().items():
        # Structural temporal
        clf.fit(X_struct, y24)
        p_s = clf.predict_proba(X_struct)[:, 1]
        temporal_struct[name] = eval_scores(y25, p_s)
        temporal_struct_probs[name] = p_s

        # Full temporal
        clf2 = make_models()[name]
        clf2.fit(X_full_23, y24)
        p_f = clf2.predict_proba(X_full_24)[:, 1]
        temporal_full[name] = eval_scores(y25, p_f)
        temporal_full_probs[name] = p_f
        print(f"    {name:20s} | Struct Temporal PR={temporal_struct[name]['pr_auc']:.4f} ROC={temporal_struct[name]['roc_auc']:.4f}"
              f" | Full Temporal PR={temporal_full[name]['pr_auc']:.4f} ROC={temporal_full[name]['roc_auc']:.4f} Lift={temporal_full[name]['top10_lift']:.2f}x")

    # ------------------------------------------------------------------
    # 4. Secondary Regression Target: log1p(bop_250m_2025) under Spatial CV
    # ------------------------------------------------------------------
    print("\n[5] Secondary Regression: log1p(bop_250m_2025) under Spatial Block CV...")
    y_reg = np.log1p(df["bop_250m_2025"].values.astype(float))
    zip_reg_pred = np.log1p(zip_mean_24)
    reg_results = {
        "ZIP Baseline": {
            "r2": round(float(r2_score(y_reg, zip_reg_pred)), 4),
            "rmse": round(float(root_mean_squared_error(y_reg, zip_reg_pred)), 4),
        }
    }
    for label, X_mat in [("Structural_RF", X_struct), ("Full_RF", X_full_24), ("Full_Ridge", X_full_24)]:
        oof_r = np.zeros(len(y_reg))
        for tr, te in gkf.split(X_mat, y_reg, groups):
            if "RF" in label:
                m = RandomForestRegressor(n_estimators=200, max_depth=10, min_samples_leaf=10, n_jobs=-1, random_state=SEED)
            else:
                m = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            m.fit(X_mat.iloc[tr], y_reg[tr])
            oof_r[te] = m.predict(X_mat.iloc[te])
        reg_results[label] = {
            "r2": round(float(r2_score(y_reg, oof_r)), 4),
            "rmse": round(float(root_mean_squared_error(y_reg, oof_r)), 4),
        }
    print("    Regression Spatial CV:", reg_results)

    # ------------------------------------------------------------------
    # 5. Sensitivity Checks: 150 m, 400 m, and Retail Fraud (250 m)
    # ------------------------------------------------------------------
    print("\n[6] Sensitivity Checks (150m, 400m, Retail Fraud 250m) under Spatial Block CV...")
    sensitivity = {}
    for sname, y_col, prev_col in [
        ("150m_buffer", "top10_150m_2025", "bop_150m_2024"),
        ("400m_buffer", "top10_400m_2025", "bop_400m_2024"),
        ("retail_fraud_250m", "top10_retail_250m_2025", "retail_fraud_250m_2024"),
    ]:
        ys = df[y_col].values.astype(int)
        z_base = df.groupby("zcta")[prev_col].transform("mean").values
        X_s_full = X_struct.copy()
        X_s_full["prev_count"] = df[prev_col].values

        oof_st = np.zeros(len(ys))
        oof_fu = np.zeros(len(ys))
        for tr, te in gkf.split(X_struct, ys, groups):
            m1 = GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, min_samples_leaf=15, random_state=SEED)
            m1.fit(X_struct.iloc[tr], ys[tr])
            oof_st[te] = m1.predict_proba(X_struct.iloc[te])[:, 1]

            m2 = GradientBoostingClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, min_samples_leaf=15, random_state=SEED)
            m2.fit(X_s_full.iloc[tr], ys[tr])
            oof_fu[te] = m2.predict_proba(X_s_full.iloc[te])[:, 1]

        sensitivity[sname] = {
            "zip_baseline": eval_scores(ys, z_base),
            "structural_gbm_spatial": eval_scores(ys, oof_st),
            "full_gbm_spatial": eval_scores(ys, oof_fu),
        }
        print(f"    {sname:18s} | ZIP PR={sensitivity[sname]['zip_baseline']['pr_auc']:.4f}"
              f" | Struct GBM PR={sensitivity[sname]['structural_gbm_spatial']['pr_auc']:.4f}"
              f" | Full GBM PR={sensitivity[sname]['full_gbm_spatial']['pr_auc']:.4f}")

    # ------------------------------------------------------------------
    # 6. Permutation Feature Importance (Spatial Block CV OOF / Temporal)
    # ------------------------------------------------------------------
    print("\n[7] Computing Permutation Importance (PR-AUC drop on Temporal Holdout)...")
    rf_struct = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=10, class_weight="balanced", n_jobs=-1, random_state=SEED)
    rf_struct.fit(X_struct, y24)
    pi_s = permutation_importance(rf_struct, X_struct, y25, scoring="average_precision", n_repeats=15, random_state=SEED, n_jobs=-1)
    imp_struct = [
        {"feature": col, "mean_drop": round(float(m), 4), "std": round(float(s), 4)}
        for col, m, s in sorted(zip(STRUCTURAL_COLS, pi_s.importances_mean, pi_s.importances_std), key=lambda x: -x[1])
    ]

    rf_full = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=10, class_weight="balanced", n_jobs=-1, random_state=SEED)
    rf_full.fit(X_full_23, y24)
    pi_f = permutation_importance(rf_full, X_full_24, y25, scoring="average_precision", n_repeats=15, random_state=SEED, n_jobs=-1)
    imp_full = [
        {"feature": col, "mean_drop": round(float(m), 4), "std": round(float(s), 4)}
        for col, m, s in sorted(zip(X_full_24.columns, pi_f.importances_mean, pi_f.importances_std), key=lambda x: -x[1])
    ]
    print("    Top 6 Structural features:", imp_struct[:6])
    print("    Top 6 Full features:      ", imp_full[:6])

    # Save curves for plotting
    np.savez(
        PROC_DIR / "rq2_oof_predictions.npz",
        y25=y25,
        zip_mean_24=zip_mean_24,
        struct_spatial_rf=struct_spatial_oof["Random Forest"],
        struct_random_rf=struct_random_oof["Random Forest"],
        struct_spatial_gbm=struct_spatial_oof["Gradient Boosting"],
        struct_random_gbm=struct_random_oof["Gradient Boosting"],
        full_spatial_rf=full_spatial_oof["Random Forest"],
        full_random_rf=full_random_oof["Random Forest"],
        full_spatial_gbm=full_spatial_oof["Gradient Boosting"],
        full_temporal_gbm=temporal_full_probs["Gradient Boosting"],
        full_temporal_rf=temporal_full_probs["Random Forest"],
    )

    results = {
        "n_units": int(len(df)),
        "base_rate_top10_2025": round(float(y25.mean()), 4),
        "zip_baseline_2024_to_2025": zip_baseline_metrics,
        "structural_spatial_cv": struct_spatial,
        "structural_random_cv": struct_random,
        "full_spatial_cv": full_spatial,
        "full_random_cv": full_random,
        "temporal_holdout_structural": temporal_struct,
        "temporal_holdout_full": temporal_full,
        "regression_log1p_spatial_cv": reg_results,
        "sensitivity_spatial_cv": sensitivity,
        "permutation_importance_structural": imp_struct,
        "permutation_importance_full": imp_full,
    }
    (PROC_DIR / "results_rq2_modeling.json").write_text(json.dumps(results, indent=2))
    print("\nSaved results_rq2_modeling.json and rq2_oof_predictions.npz.")


if __name__ == "__main__":
    main()

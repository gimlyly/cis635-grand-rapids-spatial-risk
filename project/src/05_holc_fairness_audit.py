"""
05_holc_fairness_audit.py
RQ3: Historical Redlining Disparate Impact Audit (Feldman et al., 2015).
- Descriptive comparison across 1937 HOLC strata (A/B, C/D, Ungraded Industrial & Commercial, Outside).
- BER predictability audit (LR, Linear SVM, GNB, RF) under Spatial Block CV and Random CV.
- Feature-group & single-feature BER ablation (separating flood, building age, fire, and prior crime).
- Rank-preserving Geometric Repair (lambda in [0.0, 1.0]) on continuous numerical risk features,
  tracking HOLC BER, observed DI, and risk-prediction utility under Spatial Block CV.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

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

# Continuous numerical risk features for Feldman geometric repair
# (binary indicators cannot be continuously quantile-matched without tie leakage)
CONTINUOUS_STRUCTURAL = [
    "acreage",
    "building_age",
    "comm_parcels_250m",
    "dist_to_sfha_m",
    "dist_to_fire_station_m",
    "hydrants_150m",
    "dist_to_downtown_m",
]

CRIME_24_COLS = [
    "bop_250m_2024",
    "larceny_250m_2024",
    "burglary_250m_2024",
    "vandalism_250m_2024",
    "robbery_arson_250m_2024",
    "retail_fraud_250m_2024",
]

FULL_COLS = STRUCTURAL_COLS + CRIME_24_COLS
CONTINUOUS_FULL = CONTINUOUS_STRUCTURAL + CRIME_24_COLS

FEATURE_GROUPS = {
    "Full (Structural + 2024 Crime)": FULL_COLS,
    "Structural Only (No Crime)": STRUCTURAL_COLS,
    "Prior Crime Only (2024)": CRIME_24_COLS,
    "Flood Hazard Only": ["in_sfha", "in_zone_d", "dist_to_sfha_m"],
    "Building & Parcel Only": ["acreage", "is_industrial_301", "is_condo", "building_age", "has_year_built", "in_historic_district"],
    "Fire Protection Only": ["dist_to_fire_station_m", "hydrants_150m"],
    "Urban Core / Density Only": ["comm_parcels_250m", "dist_to_downtown_m"],
}


def ber_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Feldman et al. (2015) Balanced Error Rate = 1 - Balanced Accuracy."""
    return float(1.0 - balanced_accuracy_score(y_true, y_pred))


def make_feldman_classifiers():
    """Exact Feldman et al. (2015) classifiers + RF nonlinear probe."""
    return {
        "LR": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED),
        ),
        "Linear SVM": make_pipeline(
            StandardScaler(),
            LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=3000, random_state=SEED),
        ),
        "GNB": make_pipeline(
            StandardScaler(),
            GaussianNB(priors=[0.5, 0.5]),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=8, min_samples_leaf=10,
            class_weight="balanced", n_jobs=-1, random_state=SEED,
        ),
    }


def eval_holc_ber(X: pd.DataFrame, g: np.ndarray, splitter, groups=None) -> dict:
    """Evaluate BER for each classifier predicting HOLC grade (C/D vs A/B)."""
    out = {}
    for name, clf in make_feldman_classifiers().items():
        oof_pred = np.zeros(len(g), dtype=int)
        splits = splitter.split(X, g, groups) if groups is not None else splitter.split(X, g)
        for tr, te in splits:
            if len(np.unique(g[tr])) < 2:
                oof_pred[te] = int(np.round(g[tr].mean()))
                continue
            clf.fit(X.iloc[tr], g[tr])
            oof_pred[te] = clf.predict(X.iloc[te])
        out[name] = round(ber_score(g, oof_pred), 4)
    out["min_BER"] = min(out.values())
    return out


def geometric_repair_dataset(X: np.ndarray, g: np.ndarray, lam: float, seed: int = SEED) -> np.ndarray:
    """
    Feldman et al. (2015) rank-preserving Geometric Repair (pre-processing repair
    applied to the continuous feature matrix X before downstream modeling/auditing).

    For each feature j and group g in {0, 1}:
    1. Break exact ties with tiny deterministic jitter (<1e-9 * std) so both groups
       span uniform empirical quantiles [0, 1] without encoding group identity via tie levels.
    2. Compute the common median quantile distribution F_med^{-1}(q) = 0.5 * (F_0^{-1}(q) + F_1^{-1}(q)).
    3. Linearly interpolate: x_rep = (1 - lam) * x + lam * F_med^{-1}(q_i).
    """
    X = np.asarray(X, dtype=float)
    if lam == 0.0:
        return X.copy()
    rng = np.random.default_rng(seed)
    g = np.asarray(g, dtype=int)
    X_rep = X.copy()
    q_grid = np.linspace(0.0, 1.0, 501)

    for j in range(X.shape[1]):
        col = X[:, j]
        std = float(np.std(col))
        if std == 0:
            continue
        # Tiny tie-breaker so discrete counts (e.g., hydrants_150m, crime counts) match quantiles cleanly
        col_jit = col + rng.uniform(-1e-9, 1e-9, size=len(col)) * std

        m0 = g == 0
        m1 = g == 1
        q0 = np.quantile(col[m0], q_grid)
        q1 = np.quantile(col[m1], q_grid)
        med_q = 0.5 * (q0 + q1)

        for mask in (m0, m1):
            vals_orig = col[mask]
            vals_j = col_jit[mask]
            ranks = stats.rankdata(vals_j, method="ordinal") - 1.0
            u = ranks / max(len(vals_j) - 1.0, 1.0)
            target = np.interp(u, q_grid, med_q)
            X_rep[mask, j] = (1.0 - lam) * vals_orig + lam * target
    return X_rep


def main():
    df = pd.read_parquet(PROC_DIR / "parcel_features_internal.parquet")
    df["holc_clean"] = df["holc_status"].astype(str).str.strip()
    df["holc_stratum"] = np.where(
        df["holc_clean"].isin(["A", "B"]), "A/B (Graded)",
        np.where(
            df["holc_clean"].isin(["C", "D"]), "C/D (Graded)",
            np.where(
                df["holc_clean"].str.contains("Industrial", case=False),
                "Ungraded Industrial/Commercial",
                "Outside 1937 HOLC",
            ),
        ),
    )

    # ------------------------------------------------------------------
    # 1. Descriptive Comparison Across All 4 HOLC Strata
    # ------------------------------------------------------------------
    print("[1] Descriptive Comparison Across 1937 HOLC Strata (n=4,803):")
    strata_stats = {}
    for stratum in ["A/B (Graded)", "C/D (Graded)", "Ungraded Industrial/Commercial", "Outside 1937 HOLC"]:
        sub = df[df["holc_stratum"] == stratum]
        strata_stats[stratum] = {
            "n_parcels": int(len(sub)),
            "pct_total": round(len(sub) / len(df) * 100, 1),
            "mean_bop_250m_2025": round(float(sub["bop_250m_2025"].mean()), 2),
            "median_bop_250m_2025": round(float(sub["bop_250m_2025"].median()), 1),
            "pct_top10_2025": round(float(sub["top10_250m_2025"].mean() * 100), 2),
            "mean_building_age": round(float(sub["building_age"].mean()), 1),
            "pct_sfha_or_zone_d": round(float(sub["in_sfha_or_zone_d"].mean() * 100), 2),
            "median_dist_sfha_m": round(float(sub["dist_to_sfha_m"].median()), 1),
            "median_dist_fire_m": round(float(sub["dist_to_fire_station_m"].median()), 1),
            "mean_hydrants_150m": round(float(sub["hydrants_150m"].mean()), 2),
        }
        print(f"    {stratum:32s}: n={len(sub):4d} | mean_crime25={strata_stats[stratum]['mean_bop_250m_2025']:5.2f} "
              f"| top10={strata_stats[stratum]['pct_top10_2025']:5.2f}% | age={strata_stats[stratum]['mean_building_age']:4.1f} "
              f"| sfha/D={strata_stats[stratum]['pct_sfha_or_zone_d']:5.2f}%")

    graded = df[df["holc_clean"].isin(["A", "B", "C", "D"])].copy().reset_index(drop=True)
    g = (graded["holc_clean"].isin(["C", "D"])).astype(int).values  # 1 = C/D, 0 = A/B
    y25_g = graded["top10_250m_2025"].values.astype(int)
    blocks_g = graded["block_1km"].values

    mw_tests = {}
    for col in ["bop_250m_2025", "bop_250m_2024", "building_age", "dist_to_sfha_m", "dist_to_fire_station_m", "hydrants_150m", "comm_parcels_250m", "dist_to_downtown_m"]:
        x_ab = graded.loc[g == 0, col].values
        x_cd = graded.loc[g == 1, col].values
        _, p_val = stats.mannwhitneyu(x_cd, x_ab, alternative="two-sided")
        mw_tests[col] = {
            "median_AB": round(float(np.median(x_ab)), 2),
            "median_CD": round(float(np.median(x_cd)), 2),
            "mean_AB": round(float(np.mean(x_ab)), 2),
            "mean_CD": round(float(np.mean(x_cd)), 2),
            "p_value": float(p_val),
        }

    rate_top10_ab = float(y25_g[g == 0].mean())
    rate_top10_cd = float(y25_g[g == 1].mean())
    raw_di_favorable = (1.0 - rate_top10_cd) / (1.0 - rate_top10_ab)
    raw_adverse_ratio = rate_top10_cd / rate_top10_ab
    print(f"\n    Graded sample n={len(graded):,} (A/B={sum(g==0)}, C/D={sum(g==1)})")
    print(f"    Raw Top-10% rate: A/B={rate_top10_ab*100:.2f}%, C/D={rate_top10_cd*100:.2f}% "
          f"(adverse ratio={raw_adverse_ratio:.2f}x, favorable DI={raw_di_favorable:.4f})")

    # ------------------------------------------------------------------
    # 2. Feldman et al. (2015) BER Certification (Spatial CV vs Random CV)
    # ------------------------------------------------------------------
    gkf = GroupKFold(n_splits=5)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    print("\n[2] Feldman BER Predictability Audit (predicting 1937 HOLC C/D vs A/B):")
    ber_by_group_spatial = {}
    ber_by_group_random = {}
    for gname, cols in FEATURE_GROUPS.items():
        ber_by_group_spatial[gname] = eval_holc_ber(graded[cols], g, gkf, groups=blocks_g)
        ber_by_group_random[gname] = eval_holc_ber(graded[cols], g, skf)
        sp = ber_by_group_spatial[gname]
        rn = ber_by_group_random[gname]
        print(f"    {gname:32s} | Spatial min_BER={sp['min_BER']:.4f} (LR={sp['LR']:.3f}, SVM={sp['Linear SVM']:.3f}, GNB={sp['GNB']:.3f}, RF={sp['Random Forest']:.3f})"
              f" | Random min_BER={rn['min_BER']:.4f}")

    # Single-feature BER ranking (Spatial Block CV)
    print("\n[3] Single-Feature HOLC Predictability (Spatial Block CV):")
    single_feat_ber = []
    for col in FULL_COLS:
        res = eval_holc_ber(graded[[col]], g, gkf, groups=blocks_g)
        single_feat_ber.append({"feature": col, "min_BER_spatial": res["min_BER"], "LR_BER": res["LR"], "GNB_BER": res["GNB"]})
    single_feat_ber.sort(key=lambda d: d["min_BER_spatial"])
    for row in single_feat_ber[:8]:
        print(f"    {row['feature']:26s}: min_BER={row['min_BER_spatial']:.4f} (LR={row['LR_BER']:.4f}, GNB={row['GNB_BER']:.4f})")

    # ------------------------------------------------------------------
    # 3. Geometric Repair Tradeoff Curve (lambda = 0.0 to 1.0, Spatial Block CV)
    # ------------------------------------------------------------------
    print("\n[4] Geometric Repair Tradeoff (continuous features, lambda in [0.0, 1.0], Spatial Block CV):")
    lambdas = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    repair_curve = {"structural": [], "full": []}

    for variant, cols in [("structural", CONTINUOUS_STRUCTURAL), ("full", CONTINUOUS_FULL)]:
        X_raw = graded[cols].values.astype(float)
        print(f"\n    --- Variant: {variant.upper()} ({len(cols)} continuous features) ---")
        for lam in lambdas:
            X_rep = geometric_repair_dataset(X_raw, g, lam=lam, seed=SEED)

            oof_holc_lr = np.zeros(len(g), dtype=int)
            oof_holc_svm = np.zeros(len(g), dtype=int)
            oof_holc_gnb = np.zeros(len(g), dtype=int)
            oof_risk_prob = np.zeros(len(g), dtype=float)

            for tr, te in gkf.split(X_rep, y25_g, blocks_g):
                if len(np.unique(g[tr])) == 2:
                    m_lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED))
                    m_lr.fit(X_rep[tr], g[tr])
                    oof_holc_lr[te] = m_lr.predict(X_rep[te])

                    m_svm = make_pipeline(StandardScaler(), LinearSVC(C=1.0, class_weight="balanced", dual="auto", max_iter=3000, random_state=SEED))
                    m_svm.fit(X_rep[tr], g[tr])
                    oof_holc_svm[te] = m_svm.predict(X_rep[te])

                    m_gnb = make_pipeline(StandardScaler(), GaussianNB(priors=[0.5, 0.5]))
                    m_gnb.fit(X_rep[tr], g[tr])
                    oof_holc_gnb[te] = m_gnb.predict(X_rep[te])

                m_risk = RandomForestClassifier(
                    n_estimators=200, max_depth=8, min_samples_leaf=10,
                    class_weight="balanced", n_jobs=-1, random_state=SEED,
                )
                m_risk.fit(X_rep[tr], y25_g[tr])
                oof_risk_prob[te] = m_risk.predict_proba(X_rep[te])[:, 1]

            ber_lr = ber_score(g, oof_holc_lr)
            ber_svm = ber_score(g, oof_holc_svm)
            ber_gnb = ber_score(g, oof_holc_gnb)
            min_ber = min(ber_lr, ber_svm, ber_gnb)

            risk_pr = float(average_precision_score(y25_g, oof_risk_prob))
            risk_roc = float(roc_auc_score(y25_g, oof_risk_prob))
            k10 = max(1, int(round(0.10 * len(y25_g))))
            pred_high = np.zeros(len(y25_g), dtype=int)
            pred_high[np.argsort(-oof_risk_prob, kind="mergesort")[:k10]] = 1
            risk_util_1_minus_ber = float(balanced_accuracy_score(y25_g, pred_high))

            p_high_ab = float(pred_high[g == 0].mean())
            p_high_cd = float(pred_high[g == 1].mean())
            di_favorable = (1.0 - p_high_cd) / max(1.0 - p_high_ab, 1e-9)
            adverse_ratio = p_high_cd / max(p_high_ab, 1e-9)

            beta_fav = min(1.0 - p_high_cd, 1.0 - p_high_ab)
            eps_thresh = 0.5 - beta_fav / 8.0

            row = {
                "lambda": lam,
                "holc_ber_lr": round(ber_lr, 4),
                "holc_ber_svm": round(ber_svm, 4),
                "holc_ber_gnb": round(ber_gnb, 4),
                "holc_min_ber": round(min_ber, 4),
                "feldman_eps_thresh": round(eps_thresh, 4),
                "risk_pr_auc": round(risk_pr, 4),
                "risk_roc_auc": round(risk_roc, 4),
                "risk_utility_1_minus_ber": round(risk_util_1_minus_ber, 4),
                "pred_high_rate_AB": round(p_high_ab, 4),
                "pred_high_rate_CD": round(p_high_cd, 4),
                "di_favorable": round(di_favorable, 4),
                "adverse_ratio_cd_over_ab": round(adverse_ratio, 2),
            }
            repair_curve[variant].append(row)
            print(f"      lam={lam:.1f} | HOLC min_BER={min_ber:.4f} (LR={ber_lr:.3f}, SVM={ber_svm:.3f}, GNB={ber_gnb:.3f})"
                  f" | Risk PR={risk_pr:.4f} ROC={risk_roc:.4f} Util={risk_util_1_minus_ber:.4f}"
                  f" | HighRate AB={p_high_ab*100:4.1f}% CD={p_high_cd*100:4.1f}% DI_fav={di_favorable:.3f}")

    results = {
        "strata_descriptive": strata_stats,
        "graded_n": int(len(graded)),
        "graded_ab_n": int(sum(g == 0)),
        "graded_cd_n": int(sum(g == 1)),
        "raw_top10_rate_ab": round(rate_top10_ab, 4),
        "raw_top10_rate_cd": round(rate_top10_cd, 4),
        "raw_di_favorable": round(float(raw_di_favorable), 4),
        "mann_whitney_cd_vs_ab": mw_tests,
        "ber_by_feature_group_spatial": ber_by_group_spatial,
        "ber_by_feature_group_random": ber_by_group_random,
        "single_feature_ber_spatial": single_feat_ber,
        "geometric_repair_curve": repair_curve,
    }
    (PROC_DIR / "results_rq3_holc_fairness.json").write_text(json.dumps(results, indent=2))
    print("\nSaved results_rq3_holc_fairness.json.")


if __name__ == "__main__":
    main()

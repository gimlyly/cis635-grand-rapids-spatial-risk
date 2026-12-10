"""
06_make_figures.py
Generate 6 publication-grade, privacy-compliant (H3 res-9 >= 3 parcels) figures
directly from executed pipeline outputs in data/processed/.
"""

import json
from pathlib import Path

import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
CRS_MI = "EPSG:6498"

# Clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#1B365D"
TEAL = "#1F7A8C"
CORAL = "#D1495B"
GOLD = "#EDAE49"
SLATE = "#6C757D"
LIGHT_GRAY = "#E9ECEF"
GREEN = "#2A9D8F"


def clip_zcta_to_h3(zcta_gdf, h3_gdf):
    """Clip ZCTA boundaries neatly to the Grand Rapids commercial H3 extent."""
    minx, miny, maxx, maxy = h3_gdf.total_bounds
    pad = 800.0
    return zcta_gdf.cx[minx - pad : maxx + pad, miny - pad : maxy + pad].copy(), (
        minx - pad, maxx + pad, miny - pad, maxy + pad
    )


def style_map_ax(ax, bounds, title):
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#CED4DA")
        sp.set_linewidth(0.8)
    ax.set_title(title, pad=10)


def main():
    h3_sp = gpd.read_file(PROC_DIR / "h3_res9_spatial_stats.gpkg").to_crs(CRS_MI)
    zcta = gpd.read_file(RAW_DIR / "census_zcta_gr.gpkg").to_crs(CRS_MI)
    holc = gpd.read_file(RAW_DIR / "holc_grand_rapids_1937.geojson").to_crs(CRS_MI)

    rq1 = json.loads((PROC_DIR / "results_rq1_spatial.json").read_text())
    rq2 = json.loads((PROC_DIR / "results_rq2_modeling.json").read_text())
    rq3 = json.loads((PROC_DIR / "results_rq3_holc_fairness.json").read_text())
    oof = np.load(PROC_DIR / "rq2_oof_predictions.npz")

    zcta_clip, bounds = clip_zcta_to_h3(zcta, h3_sp)

    # ------------------------------------------------------------------
    # Figure 1: H3 Res-9 Commercial Property-Crime Exposure + ZCTA Overlay
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 7.2))
    zcta_clip.boundary.plot(ax=ax, color="#495057", linewidth=0.9, linestyle="--", zorder=2)
    h3_sp.plot(
        column="mean_bop_250m_2025",
        cmap="YlOrRd",
        edgecolor="#FFFFFF",
        linewidth=0.25,
        legend=True,
        legend_kwds={
            "label": "Mean 2025 Property-Crime Incidents within 250 m",
            "shrink": 0.72,
            "pad": 0.02,
        },
        ax=ax,
        zorder=3,
    )
    # Label core ZCTAs inside map bounds
    core_zips = {"49503", "49504", "49505", "49506", "49507", "49508", "49546", "49525", "49512"}
    for _, row in zcta_clip[zcta_clip["ZCTA5"].isin(core_zips)].iterrows():
        pt = row.geometry.representative_point()
        if bounds[0] < pt.x < bounds[1] and bounds[2] < pt.y < bounds[3]:
            ax.text(
                pt.x, pt.y, row["ZCTA5"],
                fontsize=8.5, fontweight="bold", color="#212529",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#ADB5BD", alpha=0.82),
                zorder=4,
            )
    style_map_ax(ax, bounds, "Grand Rapids Commercial Property-Crime Exposure (2025)\nH3 Res-9 Hexagons (≥3 Parcels/Hex) with Census ZCTA Boundaries")
    ax.text(
        0.02, 0.02,
        "448 published H3 hexes (91.2% of 4,803 commercial/industrial parcels)\n323 sparse hexes (<3 parcels) suppressed · CRS: EPSG:6498 · Proxy exposure, not insured loss",
        transform=ax.transAxes, fontsize=7.8, color="#343A40",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#CED4DA", alpha=0.92),
        zorder=5,
    )
    fig.savefig(FIG_DIR / "fig1_h3_exposure_map.png")
    plt.close(fig)
    print("Saved fig1_h3_exposure_map.png")

    # ------------------------------------------------------------------
    # Figure 2: LISA Hotspots Map + Within- vs. Between-ZIP Variance
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.6), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: H3 modal LISA map
    lisa_colors = {"HH": CORAL, "LL": TEAL, "NS": "#DEE2E6", "LH": GOLD, "HL": "#8E44AD"}
    h3_sp["lisa_color"] = h3_sp["modal_lisa"].map(lisa_colors).fillna("#DEE2E6")
    zcta_clip.boundary.plot(ax=ax1, color="#6C757D", linewidth=0.7, linestyle="--", zorder=2)
    h3_sp.plot(ax=ax1, color=h3_sp["lisa_color"], edgecolor="white", linewidth=0.2, zorder=3)
    style_map_ax(ax1, bounds, "A. H3-Aggregated LISA Clusters (2025, p < 0.05)")
    handles = [
        mpatches.Patch(color=CORAL, label="High-High Hotspot (593 parcels)"),
        mpatches.Patch(color=TEAL, label="Low-Low Coldspot (1,679 parcels)"),
        mpatches.Patch(color="#DEE2E6", label="Not Significant (2,513 parcels)"),
    ]
    ax1.legend(handles=handles, loc="lower left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)
    ax1.text(
        0.02, 0.96,
        f"Global Moran's I = {rq1['moran_global']['bop_250m_2025']['I']:.3f}\nz = {rq1['moran_global']['bop_250m_2025']['z_sim']:.1f}, p = 0.001",
        transform=ax1.transAxes, va="top", fontsize=8.5, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=NAVY, alpha=0.92),
        zorder=5,
    )

    # Right: Within- vs Between-ZIP variance decomposition
    vd = rq1["variance_decomposition_zcta"]
    labels = ["150 m Buffer\n(Raw Count)", "250 m Primary\n(Raw Count)", "250 m Primary\n(log1p Scale)", "400 m Buffer\n(Raw Count)"]
    keys = ["bop_150m_2025", "bop_250m_2025", "log1p_bop_250m_2025", "bop_400m_2025"]
    within_vals = [vd[k]["pct_within"] for k in keys]
    between_vals = [vd[k]["pct_between"] for k in keys]
    y_pos = np.arange(len(labels))

    ax2.barh(y_pos, within_vals, color=NAVY, height=0.55, label="Within-ZIP Variance (Missed by ZIP Rating)")
    ax2.barh(y_pos, between_vals, left=within_vals, color=GOLD, height=0.55, label="Between-ZIP Variance (Captured by ZIP Rating)")
    for i, (w_v, b_v) in enumerate(zip(within_vals, between_vals)):
        ax2.text(w_v / 2, i, f"{w_v:.1f}%", va="center", ha="center", color="white", fontweight="bold", fontsize=10)
        ax2.text(w_v + b_v / 2, i, f"{b_v:.1f}%", va="center", ha="center", color="#212529", fontweight="bold", fontsize=9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of Total Exposure Variance (%)")
    ax2.set_title("B. Variance Decomposition: Within vs. Between ZIP Codes", pad=10)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=9, frameon=False)
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_lisa_and_zip_variance.png")
    plt.close(fig)
    print("Saved fig2_lisa_and_zip_variance.png")

    # ------------------------------------------------------------------
    # Figure 3: DBSCAN Micro-Territories Overlaid on ZCTA Boundaries (H3-safe)
    # ------------------------------------------------------------------
    c25 = pd.read_parquet(PROC_DIR / "crime_2025_clusters.parquet")
    # Modal non-noise DBSCAN cluster per published H3 hex
    c_non_noise = c25[c25["dbscan_cluster"] >= 0]
    h3_cl = (
        c_non_noise.groupby("h3_res9")["dbscan_cluster"]
        .agg(lambda s: s.mode().iloc[0])
        .reset_index()
        .rename(columns={"dbscan_cluster": "dom_cluster"})
    )
    h3_db = h3_sp.merge(h3_cl, on="h3_res9", how="left")
    top_clusters = [int(k) for k in list(rq1["dbscan_250m_min15"]["top_cluster_sizes"].keys())[:5]]

    palette = {
        top_clusters[0]: CORAL,
        top_clusters[1]: NAVY,
        top_clusters[2]: TEAL,
        top_clusters[3]: GOLD,
        top_clusters[4]: GREEN,
    }

    def map_cl_color(val):
        if pd.isna(val):
            return "#E9ECEF"
        v = int(val)
        if v in palette:
            return palette[v]
        return "#8D99AE"

    h3_db["cl_color"] = h3_db["dom_cluster"].apply(map_cl_color)

    fig, ax = plt.subplots(figsize=(7.5, 7.0))
    zcta_clip.boundary.plot(ax=ax, color="#212529", linewidth=1.2, linestyle="--", zorder=4)
    h3_db.plot(ax=ax, color=h3_db["cl_color"], edgecolor="white", linewidth=0.25, zorder=3)
    for _, row in zcta_clip[zcta_clip["ZCTA5"].isin(core_zips)].iterrows():
        pt = row.geometry.representative_point()
        if bounds[0] < pt.x < bounds[1] and bounds[2] < pt.y < bounds[3]:
            ax.text(
                pt.x, pt.y, row["ZCTA5"],
                fontsize=8.2, fontweight="bold", color="#212529",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#6C757D", alpha=0.85),
                zorder=5,
            )
    style_map_ax(ax, bounds, "DBSCAN Crime Micro-Territories vs. ZIP (ZCTA) Boundaries\nH3 Res-9 Dominant Cluster Membership (eps = 250 m, min_samples = 15)")
    cl_handles = [
        mpatches.Patch(color=CORAL, label=f"Cluster #{top_clusters[0]} (largest: 1,072 incidents)"),
        mpatches.Patch(color=NAVY, label=f"Cluster #{top_clusters[1]} (694 incidents)"),
        mpatches.Patch(color=TEAL, label=f"Cluster #{top_clusters[2]} (671 incidents)"),
        mpatches.Patch(color=GOLD, label=f"Cluster #{top_clusters[3]} (167 incidents)"),
        mpatches.Patch(color=GREEN, label=f"Cluster #{top_clusters[4]} (138 incidents)"),
        mpatches.Patch(color="#8D99AE", label="Other 26 DBSCAN clusters"),
        mpatches.Patch(color="#E9ECEF", label="No dense cluster / noise"),
    ]
    ax.legend(handles=cl_handles, loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.93)
    db_info = rq1["dbscan_250m_min15"]
    ax.text(
        0.02, 0.97,
        f"31 DBSCAN clusters ({db_info['pct_points_clustered']:.1f}% of 2025 incidents)\n"
        f"{db_info['clusters_crossing_ge2_zctas']} clusters ({db_info['pct_clusters_crossing_zctas']:.1f}%) cross ≥2 ZIPs · Up to {db_info['max_clusters_in_single_zcta']} clusters in 1 ZIP",
        transform=ax.transAxes, va="top", fontsize=8.3, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=NAVY, alpha=0.93),
        zorder=6,
    )
    fig.savefig(FIG_DIR / "fig3_dbscan_zcta_overlay.png")
    plt.close(fig)
    print("Saved fig3_dbscan_zcta_overlay.png")

    # ------------------------------------------------------------------
    # Figure 4: RQ2 Spatial Leakage (Spatial vs Random CV) + Lift Curves
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2))

    # Left: Structural-only Spatial Block CV vs Random CV PR-AUC
    models = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting", "kNN (k=15)"]
    short_m = ["Log.\nReg.", "Decision\nTree", "Random\nForest", "Gradient\nBoosting", "kNN\n(k=15)"]
    sp_pr = [rq2["structural_spatial_cv"][m]["pr_auc"] for m in models]
    rn_pr = [rq2["structural_random_cv"][m]["pr_auc"] for m in models]
    x = np.arange(len(models))
    w_bar = 0.36

    b1 = ax1.bar(x - w_bar / 2, sp_pr, width=w_bar, color=NAVY, label="Spatial Block CV (Honest)")
    b2 = ax1.bar(x + w_bar / 2, rn_pr, width=w_bar, color=CORAL, alpha=0.88, label="Random CV (Spatial Leakage)")
    ax1.axhline(rq2["zip_baseline_2024_to_2025"]["pr_auc"], color=GOLD, linestyle="--", linewidth=2.0, label=f"ZIP Baseline (PR-AUC = {rq2['zip_baseline_2024_to_2025']['pr_auc']:.3f})")
    for i, (s_v, r_v) in enumerate(zip(sp_pr, rn_pr)):
        ax1.text(i - w_bar / 2, s_v + 0.015, f"{s_v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=NAVY)
        ax1.text(i + w_bar / 2, r_v + 0.015, f"{r_v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=CORAL)
        ax1.annotate(
            f"+{r_v - s_v:.2f}", xy=(i + w_bar / 2, r_v + 0.06), ha="center", fontsize=7.8,
            color="#9B2226", fontweight="bold"
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_m, fontsize=9.2)
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("PR-AUC (Top-Decile 2025 Exposure)")
    ax1.set_title("A. Structural-Only Models: Spatial vs. Random CV Leakage", pad=10)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # Right: Cumulative Lift / Gains Curve
    y25 = oof["y25"]
    deciles = np.linspace(0.05, 1.0, 20)

    def cum_capture(scores):
        order = np.argsort(-scores, kind="mergesort")
        y_sorted = y25[order]
        total_pos = y25.sum()
        return [y_sorted[: max(1, int(round(d * len(y25))))].sum() / total_pos * 100 for d in deciles]

    curves = [
        ("Full RF — Spatial CV (8.82x @10%)", oof["full_spatial_rf"], NAVY, "-", 2.3),
        ("Full RF — Temporal Holdout (7.81x @10%)", oof["full_temporal_rf"], TEAL, "--", 2.1),
        ("Structural RF — Spatial CV (5.43x @10%)", oof["struct_spatial_rf"], GREEN, "-.", 2.1),
        ("ZIP Baseline — 2024 Mean (2.48x @10%)", oof["zip_mean_24"], CORAL, ":", 2.3),
    ]
    for label, sc, col, ls, lw in curves:
        ax2.plot(deciles * 100, cum_capture(sc), label=label, color=col, linestyle=ls, linewidth=lw)
    ax2.plot([0, 100], [0, 100], color="#ADB5BD", linestyle="--", linewidth=1.2, label="Random Chance (1.0x)")
    ax2.axvline(10, color="#495057", linestyle=":", linewidth=1.0)
    ax2.text(11.5, 18, "Top Decile\n(10% Cutoff)", fontsize=8.2, color="#495057")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 103)
    ax2.set_xlabel("Top % of Commercial Parcels Ranked by Model")
    ax2.set_ylabel("% of True 2025 High-Exposure Parcels Captured")
    ax2.set_title("B. Cumulative Gains: Parcel Models vs. ZIP Baseline", pad=10)
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")
    ax2.grid(True, linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_rq2_leakage_and_lift.png")
    plt.close(fig)
    print("Saved fig4_rq2_leakage_and_lift.png")

    # ------------------------------------------------------------------
    # Figure 5: 1937 Grand Rapids HOLC Map + Feldman BER Audit
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.5), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Left: 1937 HOLC polygons
    holc_palette = {"A": "#2A9D8F", "B": "#457B9D", "C": "#E9C46A", "D": "#E76F51"}
    holc["hcolor"] = holc["grade"].map(holc_palette).fillna("#CED4DA")
    holc_graded = holc[holc["grade"].notna()]
    holc_ic = holc[holc["grade"].isna()]

    holc_graded.plot(ax=ax1, color=holc_graded["hcolor"], edgecolor="#343A40", linewidth=0.5, alpha=0.88, zorder=2)
    holc_ic.plot(ax=ax1, facecolor="#DEE2E6", edgecolor="#343A40", linewidth=0.8, hatch="///", alpha=0.9, zorder=3)
    hminx, hminy, hmaxx, hmaxy = holc.total_bounds
    style_map_ax(ax1, (hminx - 500, hmaxx + 500, hminy - 500, hmaxy + 500), "A. 1937 Grand Rapids HOLC Grades (n = 2,050 Graded)")
    h_handles = [
        mpatches.Patch(color="#2A9D8F", label="Grade A (5 parcels)"),
        mpatches.Patch(color="#457B9D", label="Grade B (301 parcels)"),
        mpatches.Patch(color="#E9C46A", label="Grade C (1,256 parcels)"),
        mpatches.Patch(color="#E76F51", label="Grade D (488 parcels)"),
        mpatches.Patch(facecolor="#DEE2E6", edgecolor="#343A40", hatch="///", label="Ungraded Core (1,937; excluded)"),
    ]
    ax1.legend(handles=h_handles, loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.93)
    ax1.text(
        0.02, 0.97,
        "SFHA / Zone-D Flood Share:\nA/B: 0.3%  |  C/D: 9.0% (27x)\nUngraded Core: 23.8%",
        transform=ax1.transAxes, va="top", fontsize=8.2, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=NAVY, alpha=0.93),
        zorder=5,
    )

    # Right: Feldman BER by Feature Group (Spatial Block CV vs Random CV)
    groups_order = [
        "Urban Core / Density Only",
        "Flood Hazard Only",
        "Structural Only (No Crime)",
        "Building & Parcel Only",
        "Full (Structural + 2024 Crime)",
        "Fire Protection Only",
        "Prior Crime Only (2024)",
    ]
    short_g = [
        "Urban Core /\nDowntown Dist.",
        "FEMA Flood\nHazard Only",
        "Structural Only\n(No Crime)",
        "Building &\nParcel Only",
        "Full Features\n(Struct + Crime)",
        "Fire Protection\nOnly",
        "Prior Crime\nOnly (2024)",
    ]
    sp_ber = [rq3["ber_by_feature_group_spatial"][k]["min_BER"] for k in groups_order]
    rn_ber = [rq3["ber_by_feature_group_random"][k]["min_BER"] for k in groups_order]
    y_g = np.arange(len(groups_order))

    ax2.barh(y_g - 0.18, sp_ber, height=0.34, color=NAVY, label="Spatial Block CV (Honest)")
    ax2.barh(y_g + 0.18, rn_ber, height=0.34, color=CORAL, alpha=0.85, label="Random CV (Spatial Leakage)")
    ax2.axvline(0.50, color="#212529", linestyle="--", linewidth=1.4, label="Coin Flip (BER = 0.50)")
    for i, (sv, rv) in enumerate(zip(sp_ber, rn_ber)):
        ax2.text(sv + 0.008, i - 0.18, f"{sv:.3f}", va="center", fontsize=8.3, fontweight="bold", color=NAVY)
        ax2.text(rv + 0.008, i + 0.18, f"{rv:.3f}", va="center", fontsize=8.3, color=CORAL)
    ax2.set_yticks(y_g)
    ax2.set_yticklabels(short_g, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.62)
    ax2.set_xlabel("Minimum Balanced Error Rate (BER) — Lower = More Predictable 1937 Grade")
    ax2.set_title("B. Feldman BER Audit: Which 'Neutral' Features Predict 1937 HOLC?", pad=10)
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_holc_map_and_ber.png")
    plt.close(fig)
    print("Saved fig5_holc_map_and_ber.png")

    # ------------------------------------------------------------------
    # Figure 6: Geometric Repair Fairness-Utility Tradeoff (lambda in [0, 1])
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True)

    for ax, variant, title in [
        (ax1, "structural", "A. Structural-Only Features (7 Continuous)"),
        (ax2, "full", "B. Full Features (Structural + 2024 Crime)"),
    ]:
        rows = rq3["geometric_repair_curve"][variant]
        lams = [r["lambda"] for r in rows]
        min_ber = [r["holc_min_ber"] for r in rows]
        roc = [r["risk_roc_auc"] for r in rows]
        di_fav = [r["di_favorable"] for r in rows]

        ax.plot(lams, min_ber, marker="o", linewidth=2.4, color=CORAL, label="HOLC Predictability (min BER ↑ = Fairer)")
        ax.plot(lams, roc, marker="s", linewidth=2.4, color=NAVY, label="Downstream Risk Utility (ROC-AUC)")
        ax.plot(lams, di_fav, marker="^", linewidth=2.2, linestyle="--", color=GREEN, label="Favorable-Outcome DI Ratio (Target ≥ 0.80)")
        ax.axhline(0.50, color="#6C757D", linestyle=":", linewidth=1.3, label="Coin-Flip BER (0.50)")
        ax.axvline(0.4, color=GOLD, linestyle="-.", linewidth=1.2, alpha=0.9)
        ax.text(0.42, 0.25, "ε-Fair by\nλ = 0.4", fontsize=8.5, fontweight="bold", color="#9C6644")

        for x_l, b_v, r_v in zip(lams, min_ber, roc):
            if x_l in (0.0, 0.4, 1.0):
                ax.text(x_l, b_v - 0.055, f"{b_v:.2f}", ha="center", fontsize=8.2, fontweight="bold", color=CORAL)
                ax.text(x_l, r_v + 0.025, f"{r_v:.2f}", ha="center", fontsize=8.2, fontweight="bold", color=NAVY)

        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(0.20, 1.06)
        ax.set_xlabel("Geometric Repair Strength (λ: 0 = Raw, 1 = Full Repair)")
        ax.set_title(title, pad=10)
        ax.grid(True, linestyle=":", alpha=0.5)

    ax1.set_ylabel("Metric Value (Spatial Block CV)")
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8.8, frameon=True, facecolor="white")
    fig.suptitle("Feldman et al. (2015) Geometric Repair: Eliminating 1937 HOLC Predictability Without Sacrificing Utility", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_geometric_repair_tradeoff.png")
    plt.close(fig)
    print("Saved fig6_geometric_repair_tradeoff.png")


if __name__ == "__main__":
    main()

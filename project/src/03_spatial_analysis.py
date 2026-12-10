"""
03_spatial_analysis.py
RQ1: Spatial autocorrelation (Global Moran's I, LISA, Getis-Ord Gi*),
within- vs. between-ZIP variance decomposition, and DBSCAN / HDBSCAN
micro-territory clustering overlaid on Census ZCTAs.
"""

import json
from pathlib import Path

import esda
import geopandas as gpd
import libpysal
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.neighbors import NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
CRS_MI = "EPSG:6498"
SEED = 42


def variance_decomposition(df: pd.DataFrame, value_col: str, group_col: str = "zcta") -> dict:
    """Compute exact between-group vs. within-group sum-of-squares decomposition."""
    sub = df[[value_col, group_col]].dropna()
    y = sub[value_col].values
    grand_mean = y.mean()
    ss_total = float(np.sum((y - grand_mean) ** 2))

    groups = [g[value_col].values for _, g in sub.groupby(group_col)]
    ss_between = float(sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups))
    ss_within = float(sum(np.sum((g - g.mean()) ** 2) for g in groups))

    f_stat, p_val = stats.f_oneway(*groups)
    return {
        "n": int(len(sub)),
        "n_groups": int(len(groups)),
        "ss_total": round(ss_total, 2),
        "ss_between": round(ss_between, 2),
        "ss_within": round(ss_within, 2),
        "pct_between": round(ss_between / ss_total * 100, 2),
        "pct_within": round(ss_within / ss_total * 100, 2),
        "eta_squared": round(ss_between / ss_total, 4),
        "anova_f": round(float(f_stat), 3),
        "anova_p": float(p_val),
    }


def main():
    np.random.seed(SEED)
    df = pd.read_parquet(PROC_DIR / "parcel_features_internal.parquet")
    h3_gdf = gpd.read_file(PROC_DIR / "h3_res9_aggregated.gpkg")
    coords = np.column_stack([df["x_mi"].values, df["y_mi"].values])

    # ------------------------------------------------------------------
    # 1. KNN (k=8) Spatial Weights & Global Moran's I
    # ------------------------------------------------------------------
    print("[1] Building KNN (k=8) spatial weights on 4,803 parcel footprints (EPSG:6498)...")
    w = libpysal.weights.KNN.from_array(coords, k=8)
    w.transform = "r"

    moran_vars = [
        "bop_250m_2025",
        "bop_150m_2025",
        "bop_400m_2025",
        "retail_fraud_250m_2025",
        "building_age",
        "dist_to_sfha_m",
        "dist_to_fire_station_m",
        "hydrants_150m",
    ]
    moran_results = {}
    for col in moran_vars:
        vals = df[col].values.astype(float)
        mi = esda.Moran(vals, w, permutations=999)
        moran_results[col] = {
            "I": round(float(mi.I), 4),
            "expected_I": round(float(mi.EI), 5),
            "z_sim": round(float(mi.z_sim), 2),
            "p_sim": round(float(mi.p_sim), 4),
        }
        print(f"    Moran's I ({col:24s}): I={mi.I:.4f}, z={mi.z_sim:.2f}, p={mi.p_sim:.4f}")

    # Also log1p(bop_250m_2025)
    mi_log = esda.Moran(np.log1p(df["bop_250m_2025"].values), w, permutations=999)
    moran_results["log1p_bop_250m_2025"] = {
        "I": round(float(mi_log.I), 4),
        "expected_I": round(float(mi_log.EI), 5),
        "z_sim": round(float(mi_log.z_sim), 2),
        "p_sim": round(float(mi_log.p_sim), 4),
    }

    # ------------------------------------------------------------------
    # 2. Local Moran's I (LISA) & Getis-Ord Gi* on 2025 Exposure (250 m)
    # ------------------------------------------------------------------
    print("\n[2] Computing LISA & Getis-Ord Gi* on bop_250m_2025...")
    y25 = df["bop_250m_2025"].values.astype(float)
    lisa = esda.Moran_Local(y25, w, permutations=999, seed=SEED)
    # Quadrants: 1=HH, 2=LH, 3=LL, 4=HL
    quad_map = {1: "HH", 2: "LH", 3: "LL", 4: "HL"}
    df["lisa_q"] = [quad_map[q] if p < 0.05 else "NS" for q, p in zip(lisa.q, lisa.p_sim)]
    df["lisa_I"] = lisa.Is
    df["lisa_p"] = lisa.p_sim

    # Binary weights for Getis-Ord Gi* (includes self via star=True)
    w_bin = libpysal.weights.KNN.from_array(coords, k=8)
    w_bin.transform = "b"
    gstar = esda.G_Local(y25, w_bin, transform="B", star=True, permutations=999, seed=SEED)
    df["gstar_z"] = gstar.Zs
    df["gstar_p"] = gstar.p_sim
    df["gstar_class"] = np.where(
        (df["gstar_p"] < 0.05) & (df["gstar_z"] > 0), "Hotspot",
        np.where((df["gstar_p"] < 0.05) & (df["gstar_z"] < 0), "Coldspot", "NS"),
    )

    lisa_counts = df["lisa_q"].value_counts().to_dict()
    gstar_counts = df["gstar_class"].value_counts().to_dict()
    print("    Parcel LISA counts (p < 0.05):", lisa_counts)
    print("    Parcel Gi* counts  (p < 0.05):", gstar_counts)

    # Aggregate LISA & Gi* strictly to published H3 res-9 hexagons (>= 3 parcels)
    h3_lisa = (
        df.groupby("h3_res9")
        .agg(
            pct_lisa_hh=("lisa_q", lambda s: (s == "HH").mean()),
            pct_lisa_ll=("lisa_q", lambda s: (s == "LL").mean()),
            modal_lisa=("lisa_q", lambda s: s.mode().iloc[0]),
            mean_gstar_z=("gstar_z", "mean"),
            pct_gstar_hot=("gstar_class", lambda s: (s == "Hotspot").mean()),
        )
        .reset_index()
    )
    h3_out = h3_gdf.merge(h3_lisa, on="h3_res9", how="left")
    h3_out.to_file(PROC_DIR / "h3_res9_spatial_stats.gpkg", driver="GPKG")

    # ------------------------------------------------------------------
    # 3. Within- vs. Between-ZIP (ZCTA) Variance Decomposition
    # ------------------------------------------------------------------
    print("\n[3] Within- vs. Between-ZCTA Variance Decomposition:")
    df["log1p_bop_250m_2025"] = np.log1p(df["bop_250m_2025"])
    var_decomp = {}
    for col in ["bop_250m_2025", "log1p_bop_250m_2025", "bop_150m_2025", "bop_400m_2025"]:
        res = variance_decomposition(df, col, "zcta")
        var_decomp[col] = res
        print(f"    {col:22s}: within-ZIP={res['pct_within']:.2f}%, between-ZIP={res['pct_between']:.2f}% (F={res['anova_f']:.1f})")

    # ------------------------------------------------------------------
    # 4. DBSCAN & HDBSCAN on 2025 BOP Property Crimes + ZCTA Overlay
    # ------------------------------------------------------------------
    print("\n[4] DBSCAN & HDBSCAN clustering on 2025 BOP property-crime points...")
    crime = pd.read_parquet(PROC_DIR / "bop_crime_2023_2025_mi.parquet")
    c25 = crime[crime["year"] == 2025].copy().reset_index(drop=True)
    c_coords = np.column_stack([c25["x_mi"].values, c25["y_mi"].values])

    # k-distance curve for k = 15 (min_samples = 15)
    min_samples = 15
    nn = NearestNeighbors(n_neighbors=min_samples).fit(c_coords)
    k_dists = np.sort(nn.kneighbors(c_coords)[0][:, -1])
    # Save k-distance quantiles for elbow justification
    kdist_summary = {
        f"p{q}": round(float(np.percentile(k_dists, q)), 1)
        for q in [50, 75, 80, 85, 90, 95]
    }
    print("    15-NN distance quantiles (m):", kdist_summary)
    np.save(PROC_DIR / "dbscan_k15_distances.npy", k_dists)

    # Use eps = 250 m (aligned with primary exposure buffer & k-distance knee ~80-85th pct)
    eps_m = 250.0
    db = DBSCAN(eps=eps_m, min_samples=min_samples).fit(c_coords)
    c25["dbscan_cluster"] = db.labels_

    # HDBSCAN (min_cluster_size = 25)
    hdb = HDBSCAN(min_cluster_size=25, min_samples=10).fit(c_coords)
    c25["hdbscan_cluster"] = hdb.labels_

    # Overlay crime points with ZCTAs
    zcta = gpd.read_file(RAW_DIR / "census_zcta_gr.gpkg").to_crs(CRS_MI)
    c25_gdf = gpd.GeoDataFrame(
        c25,
        geometry=gpd.points_from_xy(c25["x_mi"], c25["y_mi"]),
        crs=CRS_MI,
    )
    c25_z = gpd.sjoin(c25_gdf, zcta[["ZCTA5", "geometry"]], how="left", predicate="within")
    c25_z = c25_z[~c25_z.index.duplicated(keep="first")].copy()

    def summarize_clusters(labels_col: str) -> dict:
        clustered = c25_z[c25_z[labels_col] >= 0]
        n_clusters = int(clustered[labels_col].nunique())
        pct_clustered = round(float(len(clustered) / len(c25_z) * 100), 2)
        zctas_per_cluster = clustered.groupby(labels_col)["ZCTA5"].nunique()
        clusters_crossing = int((zctas_per_cluster >= 2).sum())
        clusters_per_zcta = clustered.groupby("ZCTA5")[labels_col].nunique()
        zctas_split = int((clusters_per_zcta >= 2).sum())
        return {
            "n_points": int(len(c25_z)),
            "n_clusters": n_clusters,
            "n_noise_points": int((c25_z[labels_col] < 0).sum()),
            "pct_points_clustered": pct_clustered,
            "clusters_crossing_ge2_zctas": clusters_crossing,
            "pct_clusters_crossing_zctas": round(clusters_crossing / max(n_clusters, 1) * 100, 1),
            "zctas_containing_ge2_clusters": zctas_split,
            "max_clusters_in_single_zcta": int(clusters_per_zcta.max()) if len(clusters_per_zcta) else 0,
            "top_cluster_sizes": clustered[labels_col].value_counts().head(5).to_dict(),
        }

    db_sum = summarize_clusters("dbscan_cluster")
    hdb_sum = summarize_clusters("hdbscan_cluster")
    print("    DBSCAN (eps=250m, min_samples=15):", json.dumps(db_sum))
    print("    HDBSCAN (min_cluster_size=25):    ", json.dumps(hdb_sum))

    # Aggregate DBSCAN cluster membership to H3 res-9 for privacy-safe mapping
    import h3 as h3lib
    c25_wgs = c25_z.to_crs("EPSG:4326")
    c25_z["h3_res9"] = [h3lib.latlng_to_cell(pt.y, pt.x, 9) for pt in c25_wgs.geometry]
    c25_z[["year", "dbscan_cluster", "hdbscan_cluster", "ZCTA5", "h3_res9", "x_mi", "y_mi"]].to_parquet(
        PROC_DIR / "crime_2025_clusters.parquet", index=False
    )

    results = {
        "moran_global": moran_results,
        "lisa_parcel_counts": lisa_counts,
        "gstar_parcel_counts": gstar_counts,
        "variance_decomposition_zcta": var_decomp,
        "dbscan_k15_dist_quantiles_m": kdist_summary,
        "dbscan_250m_min15": db_sum,
        "hdbscan_min25": hdb_sum,
    }
    (PROC_DIR / "results_rq1_spatial.json").write_text(json.dumps(results, indent=2))
    print("\nSaved results_rq1_spatial.json and h3_res9_spatial_stats.gpkg.")


if __name__ == "__main__":
    main()

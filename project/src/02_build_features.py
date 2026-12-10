"""
02_build_features.py
Build the EPSG:6498 commercial/industrial parcel feature matrix (City of Grand Rapids,
GOVERNMENTALUNIT == '51') and H3 resolution-9 aggregated reporting layer (>= 3 parcels/cell).

Privacy & Data-Use Guardrails:
- Zero PII: no owner names, no mailing addresses, no street addresses, no raw parcel coords
  written to processed CSV/GeoPackage outputs.
- All published/mapped outputs are aggregated to H3 res-9 hexagons with >= 3 parcels.
"""

import json
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from shapely.geometry import Point, Polygon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

CRS_MI = "EPSG:6498"  # NAD83(2011) / Michigan South (meters)


def h3_to_polygon_wgs84(cell: str) -> Polygon:
    """Convert an H3 cell ID to a Shapely Polygon in WGS84 (lon, lat)."""
    boundary = h3.cell_to_boundary(cell)  # list of (lat, lon)
    return Polygon([(lon, lat) for lat, lon in boundary])


def main():
    # ------------------------------------------------------------------
    # 1. Load & filter Kent County parcels to City of Grand Rapids (gov=51)
    # ------------------------------------------------------------------
    parcels = gpd.read_file(RAW_DIR / "kent_parcels_gr_201_301.gpkg").to_crs(CRS_MI)
    parcels["gov"] = parcels["GOVERNMENTALUNIT"].astype(str).str.strip()
    parcels["pclass"] = parcels["PROPERTYCLASS"].astype(str).str.strip()
    parcels["pnum_clean"] = parcels["PNUM"].astype(str).str.strip()

    gr = parcels[parcels["gov"] == "51"].copy()
    print(f"[1] Filtered Kent parcels to City of Grand Rapids (gov=51): {len(gr):,} rows")

    # Group condo sub-parcels sharing identical geometry footprint
    gr["geom_wkb"] = gr.geometry.to_wkb()
    gr["is_condo"] = (gr["CONDO_FLAG"].astype(str).str.upper() == "YES").astype(int)
    gr["acreage_num"] = pd.to_numeric(gr["ACREAGE"], errors="coerce")

    # Aggregate stacked footprints into one modeling unit per unique footprint
    grouped = (
        gr.groupby("geom_wkb", sort=False)
        .agg(
            pnum_clean=("pnum_clean", "first"),
            pclass=("pclass", lambda s: s.mode().iloc[0]),
            n_subparcels=("pnum_clean", "size"),
            is_condo=("is_condo", "max"),
            acreage_reported=("acreage_num", "max"),
            geometry=("geometry", "first"),
        )
        .reset_index(drop=True)
    )
    units = gpd.GeoDataFrame(grouped, geometry="geometry", crs=CRS_MI)
    units["unit_id"] = [f"GR_{i:05d}" for i in range(len(units))]
    units["area_m2"] = units.geometry.area
    units["acreage"] = units["acreage_reported"].fillna(units["area_m2"] / 4046.8564224)
    units["is_industrial_301"] = (units["pclass"] == "301").astype(int)
    print(f"    Unique parcel footprints (modeling units): {len(units):,} "
          f"(201={sum(units['pclass']=='201'):,}, 301={sum(units['pclass']=='301'):,})")

    # Representative point (point-on-surface) in EPSG:6498 and WGS84 (for H3 only)
    rep_pts_mi = units.geometry.representative_point()
    rep_pts_wgs = rep_pts_mi.to_crs("EPSG:4326")
    units["x_mi"] = rep_pts_mi.x
    units["y_mi"] = rep_pts_mi.y
    units["h3_res9"] = [
        h3.latlng_to_cell(pt.y, pt.x, 9) for pt in rep_pts_wgs
    ]
    # 1 km spatial blocks in EPSG:6498 for GroupKFold spatial CV
    units["block_1km"] = (
        (units["x_mi"] // 1000).astype(int).astype(str)
        + "_"
        + (units["y_mi"] // 1000).astype(int).astype(str)
    )

    pts_gdf = gpd.GeoDataFrame(
        units[["unit_id", "pnum_clean"]],
        geometry=rep_pts_mi,
        crs=CRS_MI,
    )

    # ------------------------------------------------------------------
    # 2. City YearBuilt & Historic District supplement (PII already excluded)
    # ------------------------------------------------------------------
    city = pd.read_parquet(RAW_DIR / "city_parcels_yearbuilt.parquet")
    city["pnum_clean"] = city["PNUM"].astype(str).str.strip()
    city["yb_num"] = pd.to_numeric(city["YearBuilt"], errors="coerce")
    city.loc[~city["yb_num"].between(1800, 2026), "yb_num"] = np.nan
    city_dedup = city.sort_values("yb_num", ascending=False).drop_duplicates("pnum_clean")

    units = units.merge(
        city_dedup[["pnum_clean", "yb_num", "HistoricDi"]],
        on="pnum_clean",
        how="left",
    )
    units["has_year_built"] = units["yb_num"].notna().astype(int)
    median_yb = units["yb_num"].median()
    units["year_built_imputed"] = units["yb_num"].fillna(median_yb)
    units["building_age"] = 2025.0 - units["year_built_imputed"]
    units["in_historic_district"] = (
        units["HistoricDi"].fillna("").astype(str).str.strip().ne("")
        & ~units["HistoricDi"].fillna("").astype(str).str.upper().isin(["NONE", "N/A", "NULL", "0"])
    ).astype(int)
    print(f"[2] YearBuilt valid: {units['has_year_built'].sum():,}/{len(units):,} "
          f"({units['has_year_built'].mean()*100:.1f}%, median={median_yb:.0f})")

    # ------------------------------------------------------------------
    # 3. FEMA NFHL Flood Hazard Overlay & Distance to SFHA
    # ------------------------------------------------------------------
    fema = gpd.read_file(RAW_DIR / "fema_nfhl_gr.gpkg").to_crs(CRS_MI)
    pf = gpd.sjoin(pts_gdf[["unit_id", "geometry"]], fema[["FLD_ZONE", "SFHA_TF", "geometry"]], how="left", predicate="within")
    # If overlapping flood polygons, prioritize SFHA_TF == 'T'
    pf["sfha_rank"] = (pf["SFHA_TF"] == "T").astype(int)
    pf = pf.sort_values("sfha_rank", ascending=False).drop_duplicates("unit_id")
    units = units.merge(pf[["unit_id", "FLD_ZONE", "SFHA_TF"]], on="unit_id", how="left")
    units["in_sfha"] = (units["SFHA_TF"] == "T").astype(int)
    units["in_zone_d"] = (units["FLD_ZONE"] == "D").astype(int)
    units["in_sfha_or_zone_d"] = ((units["in_sfha"] == 1) | (units["in_zone_d"] == 1)).astype(int)

    sfha_polys = fema[fema["SFHA_TF"] == "T"]
    sfha_union = sfha_polys.geometry.union_all()
    units["dist_to_sfha_m"] = rep_pts_mi.distance(sfha_union)
    print(f"[3] FEMA: in_sfha={units['in_sfha'].sum()}, in_zone_d={units['in_zone_d'].sum()}, "
          f"median dist_to_sfha={units['dist_to_sfha_m'].median():.0f}m")

    # ------------------------------------------------------------------
    # 4. Fire Protection (12 active stations + 12,034 hydrants) & Location
    # ------------------------------------------------------------------
    st = gpd.read_file(RAW_DIR / "fire_stations_hydrantmap.gpkg").to_crs(CRS_MI)
    # Exclude Station 0 (Fire Training Center) -> 12 active dispatch stations (Stations 1-12)
    st_active = st[st["STATIONNUM"].astype(int) > 0].copy()
    st_coords = np.column_stack([st_active.geometry.x, st_active.geometry.y])
    unit_coords = np.column_stack([units["x_mi"], units["y_mi"]])

    d_st, _ = cKDTree(st_coords).query(unit_coords, k=1)
    units["dist_to_fire_station_m"] = d_st

    hyd = gpd.read_file(RAW_DIR / "fire_hydrants_gr.gpkg").to_crs(CRS_MI)
    hyd = hyd[hyd.geometry.notna() & ~hyd.geometry.is_empty].copy()
    hyd_coords = np.column_stack([hyd.geometry.x, hyd.geometry.y])
    hyd_tree = cKDTree(hyd_coords)
    units["hydrants_150m"] = [len(idx) for idx in hyd_tree.query_ball_point(unit_coords, r=150.0)]

    # Commercial parcel density within 250 m (excluding self)
    unit_tree = cKDTree(unit_coords)
    units["comm_parcels_250m"] = [len(idx) - 1 for idx in unit_tree.query_ball_point(unit_coords, r=250.0)]

    # Distance to Downtown Grand Rapids (Rosa Parks Circle: 42.9634, -85.6681)
    dt_pt = gpd.GeoSeries([Point(-85.6681, 42.9634)], crs="EPSG:4326").to_crs(CRS_MI).iloc[0]
    units["dist_to_downtown_m"] = rep_pts_mi.distance(dt_pt)
    print(f"[4] Fire & location: active stations={len(st_active)}, median dist={units['dist_to_fire_station_m'].median():.0f}m, "
          f"median hydrants_150m={units['hydrants_150m'].median():.0f}")

    # ------------------------------------------------------------------
    # 5. ZCTA & 1937 HOLC Spatial Joins
    # ------------------------------------------------------------------
    zcta = gpd.read_file(RAW_DIR / "census_zcta_gr.gpkg").to_crs(CRS_MI)
    pz = gpd.sjoin(pts_gdf[["unit_id", "geometry"]], zcta[["ZCTA5", "geometry"]], how="left", predicate="within").drop_duplicates("unit_id")
    units = units.merge(pz[["unit_id", "ZCTA5"]], on="unit_id", how="left")
    units.rename(columns={"ZCTA5": "zcta"}, inplace=True)

    holc = gpd.read_file(RAW_DIR / "holc_grand_rapids_1937.geojson").to_crs(CRS_MI)
    ph = gpd.sjoin(pts_gdf[["unit_id", "geometry"]], holc[["grade", "label", "geometry"]], how="left", predicate="within").drop_duplicates("unit_id")
    ph["holc_status"] = ph["grade"].fillna(ph["label"]).fillna("Outside_1937_HOLC")
    units = units.merge(ph[["unit_id", "holc_status"]], on="unit_id", how="left")
    units["holc_cd_flag"] = np.where(
        units["holc_status"].isin(["C", "D"]), 1,
        np.where(units["holc_status"].isin(["A", "B"]), 0, np.nan)
    )
    print("[5] HOLC distribution (unique footprints):", units["holc_status"].value_counts().to_dict())

    # ------------------------------------------------------------------
    # 6. GRPD Commercial-Relevant Property Crime Exposure (2023-2025)
    # ------------------------------------------------------------------
    crime = pd.read_parquet(RAW_DIR / "grpd_crime_incidents.parquet")
    crime["dt"] = pd.to_datetime(crime["USER_DATEOFOFFENSE"], unit="ms", errors="coerce")
    crime["year"] = crime["dt"].dt.year
    crime = crime[crime["year"].isin([2023, 2024, 2025])].copy()
    crime = crime.dropna(subset=["lon", "lat"])
    crime = crime[(crime["lon"].between(-86.0, -85.3)) & (crime["lat"].between(42.7, 43.2))].copy()

    # Tabulate Larceny sub-descriptions to verify auto-related exclusions
    larc_desc = crime.loc[crime["USER_NIBRS_GRP"] == "Larceny/Theft Offenses", "USER_Offense_Description"].value_counts()
    print("\n[6] Larceny/Theft sub-descriptions (2023-2025):")
    print(larc_desc.to_string())

    # Commercial-relevant BOP property crimes (exclude vehicle-only theft)
    auto_larceny_mask = crime["USER_Offense_Description"].fillna("").str.contains(
        "Motor Vehicle", case=False, regex=False
    )
    bop_groups = {
        "Larceny/Theft Offenses",
        "Burglary/Breaking & Entering",
        "Destruction/Damage/Vandalism of Property",
        "Robbery",
        "Arson",
    }
    bop_crime = crime[crime["USER_NIBRS_GRP"].isin(bop_groups) & ~auto_larceny_mask].copy()
    print(f"    Total BOP-relevant property crimes (2023-2025, valid coords): {len(bop_crime):,}")
    for yr in [2023, 2024, 2025]:
        print(f"      {yr}: {(bop_crime['year'] == yr).sum():,}")

    # Project crime points to EPSG:6498
    bop_gdf = gpd.GeoDataFrame(
        bop_crime[["year", "USER_NIBRS_GRP", "USER_Offense_Description"]],
        geometry=gpd.points_from_xy(bop_crime["lon"], bop_crime["lat"]),
        crs="EPSG:4326",
    ).to_crs(CRS_MI)
    bop_gdf["x_mi"] = bop_gdf.geometry.x
    bop_gdf["y_mi"] = bop_gdf.geometry.y

    # Save cleaned 2023-2025 BOP crime points (EPSG:6498 coords only, no addresses) for DBSCAN
    bop_gdf[["year", "USER_NIBRS_GRP", "USER_Offense_Description", "x_mi", "y_mi"]].to_parquet(
        PROC_DIR / "bop_crime_2023_2025_mi.parquet", index=False
    )

    # Count incidents within 150 m, 250 m, 400 m per year
    for yr in [2023, 2024, 2025]:
        sub = bop_gdf[bop_gdf["year"] == yr]
        tree = cKDTree(np.column_stack([sub["x_mi"], sub["y_mi"]]))
        for r in [150, 250, 400]:
            units[f"bop_{r}m_{yr}"] = [len(idx) for idx in tree.query_ball_point(unit_coords, r=float(r))]

        # Retail-fraud / commercial-only sub-target at 250 m
        sub_rf = sub[sub["USER_Offense_Description"].fillna("").str.contains("Retail Fraud", case=False)]
        if len(sub_rf) > 0:
            tree_rf = cKDTree(np.column_stack([sub_rf["x_mi"], sub_rf["y_mi"]]))
            units[f"retail_fraud_250m_{yr}"] = [len(idx) for idx in tree_rf.query_ball_point(unit_coords, r=250.0)]
        else:
            units[f"retail_fraud_250m_{yr}"] = 0

        # By offense group at 250 m (for 2023 & 2024 features)
        if yr in [2023, 2024]:
            grp_map = {
                "larceny": ["Larceny/Theft Offenses"],
                "burglary": ["Burglary/Breaking & Entering"],
                "vandalism": ["Destruction/Damage/Vandalism of Property"],
                "robbery_arson": ["Robbery", "Arson"],
            }
            for gname, gvals in grp_map.items():
                gsub = sub[sub["USER_NIBRS_GRP"].isin(gvals)]
                gtree = cKDTree(np.column_stack([gsub["x_mi"], gsub["y_mi"]]))
                units[f"{gname}_250m_{yr}"] = [len(idx) for idx in gtree.query_ball_point(unit_coords, r=250.0)]

    # Targets: Top-decile 2024 & 2025 exposure at 250 m (plus 150 m / 400 m sensitivity)
    for r in [150, 250, 400]:
        for yr in [2024, 2025]:
            thresh = np.percentile(units[f"bop_{r}m_{yr}"], 90)
            units[f"top10_{r}m_{yr}"] = (units[f"bop_{r}m_{yr}"] >= thresh).astype(int)

    rf_thresh = np.percentile(units["retail_fraud_250m_2025"], 90)
    units["top10_retail_250m_2025"] = (units["retail_fraud_250m_2025"] >= max(rf_thresh, 1)).astype(int)

    # ------------------------------------------------------------------
    # 7. Save internal modeling table (zero PII / zero street addresses)
    # ------------------------------------------------------------------
    drop_cols = ["geometry", "pnum_clean", "HistoricDi", "acreage_reported"]
    model_df = units.drop(columns=[c for c in drop_cols if c in units.columns]).copy()
    model_df.to_parquet(PROC_DIR / "parcel_features_internal.parquet", index=False)
    print(f"\n[7] Saved internal modeling dataset: {len(model_df):,} units x {model_df.shape[1]} cols")

    # ------------------------------------------------------------------
    # 8. Aggregate to H3 resolution-9 hexagons (>= 3 parcels suppression rule)
    # ------------------------------------------------------------------
    h3_agg = (
        model_df.groupby("h3_res9")
        .agg(
            n_parcels=("unit_id", "size"),
            pct_industrial=("is_industrial_301", "mean"),
            mean_bop_250m_2023=("bop_250m_2023", "mean"),
            mean_bop_250m_2024=("bop_250m_2024", "mean"),
            mean_bop_250m_2025=("bop_250m_2025", "mean"),
            pct_top10_2025=("top10_250m_2025", "mean"),
            mean_building_age=("building_age", "mean"),
            pct_sfha=("in_sfha", "mean"),
            pct_sfha_or_d=("in_sfha_or_zone_d", "mean"),
            mean_dist_fire_m=("dist_to_fire_station_m", "mean"),
            mean_hydrants_150m=("hydrants_150m", "mean"),
            modal_zcta=("zcta", lambda s: s.mode().iloc[0] if len(s.mode()) else None),
            modal_holc=("holc_status", lambda s: s.mode().iloc[0] if len(s.mode()) else None),
        )
        .reset_index()
    )
    total_hex = len(h3_agg)
    h3_pub = h3_agg[h3_agg["n_parcels"] >= 3].copy()
    h3_pub_gdf = gpd.GeoDataFrame(
        h3_pub,
        geometry=[h3_to_polygon_wgs84(c) for c in h3_pub["h3_res9"]],
        crs="EPSG:4326",
    ).to_crs(CRS_MI)
    h3_pub_gdf.to_file(PROC_DIR / "h3_res9_aggregated.gpkg", driver="GPKG")
    h3_pub.to_csv(PROC_DIR / "h3_res9_aggregated.csv", index=False)

    summary = {
        "n_units": int(len(model_df)),
        "n_201": int((model_df["pclass"] == "201").sum()),
        "n_301": int((model_df["pclass"] == "301").sum()),
        "bop_crime_2023": int((bop_crime["year"] == 2023).sum()),
        "bop_crime_2024": int((bop_crime["year"] == 2024).sum()),
        "bop_crime_2025": int((bop_crime["year"] == 2025).sum()),
        "top10_threshold_250m_2025": float(np.percentile(units["bop_250m_2025"], 90)),
        "top10_count_250m_2025": int(units["top10_250m_2025"].sum()),
        "h3_total_cells": int(total_hex),
        "h3_published_cells_ge3": int(len(h3_pub)),
        "h3_suppressed_cells_lt3": int(total_hex - len(h3_pub)),
        "h3_parcels_covered_pct": round(float(h3_pub["n_parcels"].sum() / len(model_df) * 100), 2),
        "n_blocks_1km": int(model_df["block_1km"].nunique()),
    }
    (PROC_DIR / "summary_features.json").write_text(json.dumps(summary, indent=2))
    print("[8] H3 res-9 summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

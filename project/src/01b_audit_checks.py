"""
01b_audit_checks.py
Run all Gate B Section 10 pre-modeling data audits + HOLC & FEMA coverage checks
using EPSG:6498 (NAD83(2011) / Michigan South, meters).
"""

from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CRS_MI = "EPSG:6498"


def main():
    print("=" * 72)
    print("CIS 635 GRAND RAPIDS DATA AUDIT (GATE B SECTION 10 + HOLC/FEMA)")
    print("=" * 72)

    # ------------------------------------------------------------------
    # 1. GRPD Crime: Date range, yearly counts, NIBRS & Offense tabulation
    # ------------------------------------------------------------------
    crime = pd.read_parquet(RAW_DIR / "grpd_crime_incidents.parquet")
    # ArcGIS dates are epoch milliseconds
    crime["dt"] = pd.to_datetime(crime["USER_DATEOFOFFENSE"], unit="ms", errors="coerce")
    crime["year"] = crime["dt"].dt.year
    print(f"\n[1] GRPD CRIME INCIDENTS: {len(crime):,} total rows")
    print(f"    Date range: {crime['dt'].min()} to {crime['dt'].max()}")
    print("    Counts by year (USER_DATEOFOFFENSE):")
    for yr, cnt in crime["year"].value_counts(dropna=False).sort_index().items():
        print(f"      {yr}: {cnt:,}")

    print("\n    Top 20 USER_NIBRS_GRP values (all years):")
    print(crime["USER_NIBRS_GRP"].fillna("<NULL>").value_counts().head(20).to_string())

    print("\n    Top 25 USER_Offense_Description values (2023-2025):")
    c2325 = crime[crime["year"].isin([2023, 2024, 2025])].copy()
    print(f"    Total 2023-2025 rows: {len(c2325):,}")
    print(c2325["USER_Offense_Description"].fillna("<NULL>").value_counts().head(25).to_string())

    print("\n    USER_NIBRS_Category counts (2023-2025):")
    print(c2325["USER_NIBRS_Category"].fillna("<NULL>").value_counts().head(20).to_string())

    # ------------------------------------------------------------------
    # 2. Crime Coordinate Quality & Block-Midpoint Spacing
    # ------------------------------------------------------------------
    valid_xy = c2325.dropna(subset=["lon", "lat"])
    valid_xy = valid_xy[(valid_xy["lon"].between(-86.0, -85.3)) & (valid_xy["lat"].between(42.7, 43.2))]
    print(f"\n[2] CRIME COORDINATES (2023-2025): {len(valid_xy):,} valid in-bounds / {len(c2325):,} ({len(valid_xy)/len(c2325)*100:.2f}%)")
    uniq_pts = valid_xy[["lon", "lat"]].drop_duplicates()
    print(f"    Unique (lon, lat) locations: {len(uniq_pts):,} (avg {len(valid_xy)/len(uniq_pts):.1f} incidents/point)")
    pts_gdf = gpd.GeoDataFrame(
        uniq_pts,
        geometry=gpd.points_from_xy(uniq_pts["lon"], uniq_pts["lat"]),
        crs="EPSG:4326",
    ).to_crs(CRS_MI)
    coords = np.column_stack([pts_gdf.geometry.x, pts_gdf.geometry.y])
    dists, _ = cKDTree(coords).query(coords, k=2)
    nn_dist = dists[:, 1]
    print(
        f"    Nearest-neighbor spacing between unique crime points (m): "
        f"median={np.median(nn_dist):.1f}m, p75={np.percentile(nn_dist,75):.1f}m, "
        f"p90={np.percentile(nn_dist,90):.1f}m, p95={np.percentile(nn_dist,95):.1f}m"
    )

    # ------------------------------------------------------------------
    # 3. Fire Station Reconciliation (11 vs 13)
    # ------------------------------------------------------------------
    st1 = gpd.read_file(RAW_DIR / "fire_stations_grfd.gpkg")
    st2 = gpd.read_file(RAW_DIR / "fire_stations_hydrantmap.gpkg")
    print(f"\n[3] FIRE STATION RECONCILIATION: GRFD={len(st1)} vs HydrantMap={len(st2)}")
    print("    --- GRFD_Fire_Stations (11) ---")
    print(st1[["STATIONNUM", "CITYSITE", "ADDRESS", "Label"]].sort_values("STATIONNUM").to_string(index=False))
    print("    --- HydrantMap Layer 0 (13) ---")
    print(st2[["STATIONNUM", "CITYSITE", "ADDRESS"]].sort_values("STATIONNUM").to_string(index=False))

    # ------------------------------------------------------------------
    # 4. Kent County Parcels & City YearBuilt Match Rate
    # ------------------------------------------------------------------
    parcels = gpd.read_file(RAW_DIR / "kent_parcels_gr_201_301.gpkg").to_crs(CRS_MI)
    parcels["pclass"] = parcels["PROPERTYCLASS"].astype(str).str.strip()
    parcels["pnum_clean"] = parcels["PNUM"].astype(str).str.strip()
    print(f"\n[4] KENT COUNTY PARCELS: {len(parcels):,} rows")
    print("    PROPERTYCLASS counts:", parcels["pclass"].value_counts().to_dict())
    print("    CONDO_FLAG counts:", parcels["CONDO_FLAG"].fillna("<NULL>").value_counts().to_dict())
    print("    Unique PNUM:", parcels["pnum_clean"].nunique())
    # Check identical geometry footprints (condo stacks)
    wkb_counts = parcels.geometry.to_wkb().value_counts()
    print(f"    Unique parcel footprints (WKB): {len(wkb_counts):,} (multi-parcel footprints: {(wkb_counts > 1).sum():,}, max stack={wkb_counts.max()})")

    # City YearBuilt match
    city = pd.read_parquet(RAW_DIR / "city_parcels_yearbuilt.parquet")
    city["pnum_clean"] = city["PNUM"].astype(str).str.strip()
    # Deduplicate city on PNUM keeping valid YearBuilt
    city["yb_num"] = pd.to_numeric(city["YearBuilt"], errors="coerce")
    city_valid = city.sort_values("yb_num", ascending=False).drop_duplicates("pnum_clean")
    merged = parcels[["pnum_clean", "pclass"]].merge(
        city_valid[["pnum_clean", "yb_num", "Decade", "Zoning", "HistoricDi"]],
        on="pnum_clean",
        how="left",
    )
    matched_any = merged["yb_num"].notna().sum()
    valid_yb = ((merged["yb_num"] >= 1800) & (merged["yb_num"] <= 2026)).sum()
    print(f"    City PNUM match: {matched_any:,}/{len(parcels):,} ({matched_any/len(parcels)*100:.1f}%)")
    print(f"    Valid YearBuilt (1800-2026): {valid_yb:,}/{len(parcels):,} ({valid_yb/len(parcels)*100:.1f}%)")
    print(f"    YearBuilt summary (valid): min={merged.loc[merged['yb_num'].between(1800,2026), 'yb_num'].min():.0f}, median={merged.loc[merged['yb_num'].between(1800,2026), 'yb_num'].median():.0f}, max={merged.loc[merged['yb_num'].between(1800,2026), 'yb_num'].max():.0f}")

    # ------------------------------------------------------------------
    # 5. ZCTA (ZIP) Parcel Counts
    # ------------------------------------------------------------------
    pts = parcels.copy()
    pts["geometry"] = parcels.geometry.representative_point()
    zcta = gpd.read_file(RAW_DIR / "census_zcta_gr.gpkg").to_crs(CRS_MI)
    pz = gpd.sjoin(pts[["pnum_clean", "geometry"]], zcta[["ZCTA5", "geometry"]], how="left", predicate="within")
    print(f"\n[5] ZCTA (ZIP) COVERAGE: {pz['ZCTA5'].notna().sum():,}/{len(parcels):,} matched across {pz['ZCTA5'].nunique()} ZCTAs")
    print(pz["ZCTA5"].value_counts(dropna=False).to_string())

    # ------------------------------------------------------------------
    # 6. 1937 HOLC Polygon Overlay
    # ------------------------------------------------------------------
    holc = gpd.read_file(RAW_DIR / "holc_grand_rapids_1937.geojson").to_crs(CRS_MI)
    print(f"\n[6] 1937 HOLC OVERLAY (columns: {list(holc.columns)})")
    grade_col = "grade" if "grade" in holc.columns else [c for c in holc.columns if "grade" in c.lower()][0]
    cat_col = "category" if "category" in holc.columns else None
    ph = gpd.sjoin(pts[["pnum_clean", "pclass", "geometry"]], holc[[grade_col] + ([cat_col] if cat_col else []) + ["geometry"]], how="left", predicate="within")
    ph = ph.drop_duplicates("pnum_clean")
    ph["holc_status"] = ph[grade_col].fillna("Outside_1937_HOLC")
    if cat_col:
        mask_ic = ph[grade_col].isna() & ph[cat_col].notna()
        ph.loc[mask_ic, "holc_status"] = "Ungraded_" + ph.loc[mask_ic, cat_col].astype(str)
    print("    Commercial/Industrial parcels by 1937 HOLC status:")
    print(ph["holc_status"].value_counts().to_string())
    ab = ph["holc_status"].isin(["A", "B"]).sum()
    cd = ph["holc_status"].isin(["C", "D"]).sum()
    print(f"    Graded A/B={ab:,} vs C/D={cd:,} (total graded={ab+cd:,}, {ab/(ab+cd)*100:.1f}% A/B vs {cd/(ab+cd)*100:.1f}% C/D)")

    # ------------------------------------------------------------------
    # 7. FEMA NFHL Flood Zone Overlay
    # ------------------------------------------------------------------
    fema = gpd.read_file(RAW_DIR / "fema_nfhl_gr.gpkg").to_crs(CRS_MI)
    pf = gpd.sjoin(pts[["pnum_clean", "geometry"]], fema[["FLD_ZONE", "SFHA_TF", "geometry"]], how="left", predicate="within")
    pf = pf.drop_duplicates("pnum_clean")
    print(f"\n[7] FEMA NFHL FLOOD ZONE OVERLAY:")
    print("    SFHA_TF counts:", pf["SFHA_TF"].fillna("<NULL>").value_counts().to_dict())
    print("    FLD_ZONE counts:", pf["FLD_ZONE"].fillna("<NULL>").value_counts().to_dict())


if __name__ == "__main__":
    main()

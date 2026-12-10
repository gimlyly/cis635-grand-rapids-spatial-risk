"""
01_fetch_data.py
Fetch all verified public datasets for the CIS 635 Grand Rapids Commercial Property
Spatial Risk & Historical Redlining Audit project.

Data-use & privacy guardrails enforced on ingestion:
- Owner names, mailing addresses, and street/block addresses are excluded at the
  API `outFields` level so PII is never downloaded or written to disk.
- All outputs are for academic, non-commercial research only.
"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import geopandas as gpd
import pandas as pd
import requests
from shapely.geometry import shape

# Use system CA bundle if available (needed in some Linux environments)
if os.path.exists("/etc/ssl/certs/ca-certificates.crt") and "REQUESTS_CA_BUNDLE" not in os.environ:
    os.environ["REQUESTS_CA_BUNDLE"] = "/etc/ssl/certs/ca-certificates.crt"

UA = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; Google-Agent; "
        "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
    )
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update(UA)


def fetch_arcgis_paginated(
    base_url: str,
    where: str = "1=1",
    out_fields: str = "*",
    return_geometry: bool = True,
    out_sr: int = 4326,
    page_size: int = 2000,
    extra_params: dict | None = None,
    max_workers: int = 6,
    fmt: str = "geojson",
    timeout: int = 60,
):
    """Fetch all features from an ArcGIS REST FeatureServer/MapServer layer."""
    count_params = {"where": where, "returnCountOnly": "true", "f": "json"}
    if extra_params:
        count_params.update(extra_params)
    for attempt in range(3):
        try:
            r = SESSION.get(f"{base_url}/query", params=count_params, timeout=timeout)
            r.raise_for_status()
            total = r.json().get("count", 0)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))

    print(f"  -> {base_url.split('/services/')[-1]}: {total:,} records")
    if total == 0:
        return []

    offsets = list(range(0, total, page_size))

    def _fetch_page(offset):
        params = {
            "where": where,
            "outFields": out_fields,
            "returnGeometry": "true" if return_geometry else "false",
            "resultOffset": offset,
            "resultRecordCount": page_size,
            "f": fmt,
        }
        if return_geometry:
            params["outSR"] = out_sr
        if extra_params:
            params.update(extra_params)
        for attempt in range(4):
            try:
                resp = SESSION.get(f"{base_url}/query", params=params, timeout=timeout)
                resp.raise_for_status()
                data = resp.json()
                if "error" in data:
                    raise RuntimeError(f"ArcGIS error at offset {offset}: {data['error']}")
                return data.get("features", [])
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))

    all_features = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_fetch_page, off): off for off in offsets}
        for fut in as_completed(futures):
            all_features.extend(fut.result())
    return all_features


def features_to_gdf(features, crs="EPSG:4326"):
    """Convert GeoJSON features list to GeoDataFrame."""
    rows = []
    geoms = []
    for f in features:
        rows.append(f.get("properties", {}))
        g = f.get("geometry")
        geoms.append(shape(g) if g is not None else None)
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=crs)


def main():
    force = "--force" in sys.argv
    t0 = time.time()

    # 1. Kent County Commercial (201) & Industrial (301) Parcels in Grand Rapids
    kent_path = RAW_DIR / "kent_parcels_gr_201_301.gpkg"
    if kent_path.exists() and not force:
        kent_gdf = gpd.read_file(kent_path)
        print(f"[1/8] Cached Kent County Parcels: {len(kent_gdf):,} parcels")
    else:
        print("[1/8] Fetching Kent County Parcels (GR class 201 & 301)...")
        kent_url = "https://gis.kentcountymi.gov/agisprod/rest/services/ParcelsPublicView/FeatureServer/0"
        kent_fields = (
            "OBJECTID,PNUM,PPN_TEXT,TAXPARCEL_FLAG,CONDO_FLAG,PROPERTYCLASS,"
            "PROPADDRESSCITY,PROPADDRESSSTATE_ZIPCODE,GOVERNMENTALUNIT,"
            "ACREAGE,SUMMARYTOTALACREAGE"
        )
        kent_feats = fetch_arcgis_paginated(
            kent_url,
            where="PROPADDRESSCITY LIKE '%GRAND RAPIDS%' AND (PROPERTYCLASS LIKE '201%' OR PROPERTYCLASS LIKE '301%')",
            out_fields=kent_fields,
            return_geometry=True,
            page_size=1000,
            fmt="geojson",
        )
        kent_gdf = features_to_gdf(kent_feats)
        kent_gdf.to_file(kent_path, driver="GPKG")
        print(f"  Saved {len(kent_gdf):,} parcels")

    minx, miny, maxx, maxy = kent_gdf.total_bounds
    bbox_str = f"{minx - 0.015},{miny - 0.015},{maxx + 0.015},{maxy + 0.015}"
    bbox_params = {
        "geometry": bbox_str,
        "geometryType": "esriGeometryEnvelope",
        "inSR": 4326,
        "spatialRel": "esriSpatialRelIntersects",
    }

    # 2. City Parcel YearBuilt (2024 Supplement) - strictly non-PII fields only
    city_path = RAW_DIR / "city_parcels_yearbuilt.parquet"
    if city_path.exists() and not force:
        print(f"[2/8] Cached City Parcel YearBuilt ({len(pd.read_parquet(city_path)):,} rows)")
    else:
        print("[2/8] Fetching City Parcel YearBuilt supplement (PII excluded)...")
        city_url = "https://services2.arcgis.com/L81TiOwAPO1ZvU9b/arcgis/rest/services/Parcels_DecadeBuilt_NeighbClass/FeatureServer/0"
        city_fields = (
            "FID,PNUM,PROPERTYCL,YearBuilt,TYPE,Decade,Neighborho,"
            "Zoning,HistoricDi,CID_Distri,CensusTrac,CensusBloc"
        )
        city_feats = fetch_arcgis_paginated(
            city_url,
            where="1=1",
            out_fields=city_fields,
            return_geometry=False,
            page_size=2000,
            fmt="json",
        )
        city_df = pd.DataFrame([f["attributes"] for f in city_feats])
        city_df.to_parquet(city_path, index=False)
        print(f"  Saved {len(city_df):,} city parcel rows")

    # 3. GRPD Crime Incidents (block address excluded; use X/Y + geometry)
    crime_path = RAW_DIR / "grpd_crime_incidents.parquet"
    if crime_path.exists() and not force:
        print(f"[3/8] Cached GRPD Crime Incidents ({len(pd.read_parquet(crime_path)):,} rows)")
    else:
        print("[3/8] Fetching GRPD Crime Incidents...")
        crime_url = "https://services2.arcgis.com/L81TiOwAPO1ZvU9b/arcgis/rest/services/CRIME_DALLLLLLL/FeatureServer/0"
        crime_fields = (
            "ObjectID,USER_INCNUMBER,USER_OFFENSECODE,USER_Beat__,USER_Service_Area,"
            "USER_Offense_Description,USER_NIBRS_Maping,USER_NIBRS_Category,"
            "USER_NIBRS_GRP,USER_OFFENSETITLE,USER_DATEOFOFFENSE,USER_Month,X,Y"
        )
        crime_feats = fetch_arcgis_paginated(
            crime_url,
            where="1=1",
            out_fields=crime_fields,
            return_geometry=True,
            out_sr=4326,
            page_size=2000,
            fmt="json",
        )
        crime_rows = []
        for f in crime_feats:
            attr = f.get("attributes", {})
            geom = f.get("geometry") or {}
            attr["lon"] = geom.get("x")
            attr["lat"] = geom.get("y")
            crime_rows.append(attr)
        crime_df = pd.DataFrame(crime_rows)
        crime_df.to_parquet(crime_path, index=False)
        print(f"  Saved {len(crime_df):,} crime records")

    # 4. FEMA NFHL Flood Hazard Zones (Layer 28) for Kent County (DFIRM_ID 26081C) + GR bbox
    fema_path = RAW_DIR / "fema_nfhl_gr.gpkg"
    if fema_path.exists() and not force:
        print(f"[4/8] Cached FEMA NFHL Flood Zones ({len(gpd.read_file(fema_path)):,} polygons)")
    else:
        print("[4/8] Fetching FEMA NFHL Flood Zones (Layer 28, DFIRM_ID LIKE '26081%')...")
        fema_url = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28"
        fema_feats = fetch_arcgis_paginated(
            fema_url,
            where="DFIRM_ID LIKE '26081%'",
            out_fields="OBJECTID,DFIRM_ID,FLD_ZONE,ZONE_SUBTY,SFHA_TF,STATIC_BFE",
            return_geometry=True,
            page_size=500,
            extra_params=bbox_params,
            fmt="geojson",
            max_workers=3,
            timeout=90,
        )
        fema_gdf = features_to_gdf(fema_feats)
        fema_gdf.to_file(fema_path, driver="GPKG")
        print(f"  Saved {len(fema_gdf):,} FEMA flood polygons")

    # 5. Fire Stations (both layers for reconciliation) & Hydrants
    hyd_path = RAW_DIR / "fire_hydrants_gr.gpkg"
    if hyd_path.exists() and not force:
        print("[5/8] Cached Fire Stations & Hydrants")
    else:
        print("[5/8] Fetching GRFD Fire Stations (2 sources) & Hydrants...")
        grfd_url = "https://services2.arcgis.com/L81TiOwAPO1ZvU9b/arcgis/rest/services/GRFD_Fire_Stations/FeatureServer/0"
        grfd_feats = fetch_arcgis_paginated(
            grfd_url,
            out_fields="OBJECTID,CITYSITE,ADDRESS,STATIONNUM,ZIP,District,Label",
            return_geometry=True,
            fmt="geojson",
        )
        features_to_gdf(grfd_feats).to_file(RAW_DIR / "fire_stations_grfd.gpkg", driver="GPKG")

        hydrant_base = "https://maps.grcity.us/arcgis/rest/services/ArcGIS_Online/Water_Adopt_A_Hydrant/MapServer"
        st2_feats = fetch_arcgis_paginated(
            f"{hydrant_base}/0",
            out_fields="OBJECTID_1,CITYSITE,ADDRESS,STATIONNUM", page_size=1000,
            return_geometry=True,
            fmt="geojson",
        )
        features_to_gdf(st2_feats).to_file(RAW_DIR / "fire_stations_hydrantmap.gpkg", driver="GPKG")

        hyd1_feats = fetch_arcgis_paginated(
            f"{hydrant_base}/1",
            out_fields="OBJECTID,HYDRANTID", page_size=1000,
            return_geometry=True,
            fmt="geojson",
        )
        hyd2_feats = fetch_arcgis_paginated(
            f"{hydrant_base}/2",
            out_fields="OBJECTID,HYDRANTID,PRIVATE", page_size=1000,
            return_geometry=True,
            fmt="geojson",
        )
        hyd_gdf = pd.concat([features_to_gdf(hyd1_feats), features_to_gdf(hyd2_feats)], ignore_index=True)
        hyd_gdf = gpd.GeoDataFrame(hyd_gdf, geometry="geometry", crs="EPSG:4326")
        hyd_gdf.to_file(hyd_path, driver="GPKG")
        print(f"  Saved {len(grfd_feats)} GRFD stations, {len(st2_feats)} HydrantMap stations, {len(hyd_gdf):,} hydrants")

    # 6. 1937 Grand Rapids HOLC Redlining GeoJSON (Mapping Inequality, CC BY-NC 2.5)
    holc_path = RAW_DIR / "holc_grand_rapids_1937.geojson"
    if holc_path.exists() and not force:
        print(f"[6/8] Cached 1937 HOLC GeoJSON ({len(gpd.read_file(holc_path))} polygons)")
    else:
        print("[6/8] Fetching 1937 Grand Rapids HOLC GeoJSON...")
        holc_url = "https://dsl.richmond.edu/panorama/redlining/static/citiesData/MIGrandRapids1937/geojson.json"
        r_holc = SESSION.get(holc_url, timeout=30)
        r_holc.raise_for_status()
        holc_path.write_bytes(r_holc.content)
        holc_gdf = gpd.read_file(holc_path)
        print(f"  Saved {len(holc_gdf)} HOLC polygons")

    # 7. Census TIGERweb ZCTA (ZIP Code Tabulation Areas) intersecting GR bbox
    zcta_path = RAW_DIR / "census_zcta_gr.gpkg"
    if zcta_path.exists() and not force:
        print(f"[7/8] Cached Census TIGERweb ZCTAs ({len(gpd.read_file(zcta_path))} polygons)")
    else:
        print("[7/8] Fetching Census TIGERweb ZCTAs...")
        zcta_url = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/PUMA_TAD_TAZ_UGA_ZCTA/MapServer/11"
        zcta_feats = fetch_arcgis_paginated(
            zcta_url,
            where="1=1",
            out_fields="ZCTA5,GEOID,BASENAME,AREALAND",
            return_geometry=True,
            extra_params=bbox_params,
            fmt="geojson",
            max_workers=4,
        )
        zcta_gdf = features_to_gdf(zcta_feats)
        zcta_gdf.to_file(zcta_path, driver="GPKG")
        print(f"  Saved {len(zcta_gdf)} ZCTA polygons")

    # 8. Census TIGERweb Block Groups for Kent County (STATE=26, COUNTY=081)
    bg_path = RAW_DIR / "census_blockgroups_gr.gpkg"
    if bg_path.exists() and not force:
        print(f"[8/8] Cached Census Block Groups ({len(gpd.read_file(bg_path))} polygons)")
    else:
        print("[8/8] Fetching Census TIGERweb Block Groups for Kent County...")
        bg_url = "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts_Blocks/MapServer/1"
        try:
            bg_feats = fetch_arcgis_paginated(
                bg_url,
                where="STATE='26' AND COUNTY='081'",
                out_fields="GEOID,TRACT,BLKGRP,AREALAND",
                return_geometry=True,
                extra_params=bbox_params,
                fmt="geojson",
                max_workers=4,
            )
            bg_gdf = features_to_gdf(bg_feats)
            bg_gdf.to_file(bg_path, driver="GPKG")
            print(f"  Saved {len(bg_gdf)} Block Group polygons")
        except Exception as e:
            print(f"  [WARN] Block Groups fetch skipped: {e}")

    print(f"\nDone in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()

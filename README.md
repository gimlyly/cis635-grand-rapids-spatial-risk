# Below the ZIP Code and Across the Red Line
### Spatial Mining of Commercial Property Risk Proxies and Historical Disparate Impact in Grand Rapids, Michigan

**Author:** Andrew Bouwens  
**Course:** CIS 635 — Knowledge Discovery and Data Mining (Fall 2026), M.S. in Artificial Intelligence, Grand Valley State University  
**Repository:** https://github.com/gimlyly/cis635-grand-rapids-spatial-risk  

---

## Overview

Small-commercial Business Owner's Policy (BOP) underwriters frequently price risk using coarse ZIP-code territories that mask steep block-level exposure gradients. Moving to parcel-level spatial modeling introduces two core data-mining risks:

1. **Spatial Leakage:** Standard random cross-validation lets flexible models memorize nearby street blocks rather than generalize to unseen neighborhoods.
2. **Historical Proxy Bias:** Ostensibly neutral public risk features (urban-core distance, flood-zone proximity, building age, fire protection) can act as proxies for 1937 Home Owners' Loan Corporation (HOLC) redlining lines.

Using **100% public, zero-PII geospatial data** across all **$n = 4,803$ commercial and industrial parcel footprints** inside the City of Grand Rapids, Michigan (Kent County classes `201` and `301`), this project evaluates three research questions:

| Research Question | Key Methods | Verified Finding |
| :--- | :--- | :--- |
| **RQ1: Spatial Structure vs. ZIP Codes** | Global Moran's $I$, LISA, Getis-Ord $G_i^*$, ANOVA variance decomposition, DBSCAN & HDBSCAN | **91.60%** of 2025 commercial property-crime exposure variance lies *within* ZIP codes ($F = 36.6, p < 0.001$; Moran's $I = 0.917$). **25.8%** of DBSCAN crime clusters cross $\ge 2$ ZCTAs. |
| **RQ2: Parcel Prediction & Spatial Leakage** | 5 classifiers (LR, DT, RF, GBM, kNN) under 5-fold Spatial Block CV (1 km blocks), Random CV, and Temporal Holdout (2023$\to$2024 train, 2024$\to$2025 test) | Parcel models beat the prior-year ZIP baseline (PR-AUC **0.183**, **2.48$\times$** lift) by ~3$\times$ using structural features alone (**0.547** LR / **0.536** RF Spatial CV) and reach **0.950** Spatial CV / **0.891** Temporal Holdout PR-AUC with prior-year crime. Random CV inflates structural GBM PR-AUC by **+0.453** via spatial leakage. |
| **RQ3: 1937 HOLC Disparate Impact & Repair** | Feldman et al. (2015) Balanced Error Rate (BER) predictability audit & rank-preserving continuous geometric repair ($\lambda \in [0, 1]$) across $n = 2,050$ graded parcels | Under honest Spatial Block CV, contemporary crime alone is a coin flip (**BER = 0.507**), whereas urban-core distance (**0.304**) and FEMA flood hazard (**0.367**; C/D parcels are **27$\times$** more likely to lie in flood zones than A/B) still trace 1937 lines. Geometric repair ($\lambda \ge 0.4$) eliminates HOLC predictability (**BER > 0.50**) with virtually zero utility loss (ROC-AUC **0.76** structural; **0.99** full). |

> **Academic Scope & Candor:** This study models **public exposure proxies** (nearby police-reported commercial property crime, FEMA flood zones, building age, and fire-protection assets), not proprietary insurer claims or loss ratios.

---

## Repository Structure

```text
cis635-grand-rapids-spatial-risk/
├── README.md
├── requirements.txt
├── .gitignore
└── project/
    ├── src/
    │   ├── 01_fetch_data.py              # Fetches all 8 live public datasets (zero PII)
    │   ├── 01b_audit_checks.py           # Data quality, coordinate spacing, and scope audits
    │   ├── 02_build_features.py          # EPSG:6498 feature engineering & H3 res-9 aggregation
    │   ├── 03_spatial_analysis.py        # RQ1: Moran's I, LISA, Gi*, variance decomp, DBSCAN/HDBSCAN
    │   ├── 04_modeling_cv.py             # RQ2: Spatial Block CV, Random CV, Temporal Holdout & sensitivity
    │   ├── 05_holc_fairness_audit.py     # RQ3: Feldman BER audit & rank-preserving geometric repair
    │   ├── 06_make_figures.py            # Generates all 6 publication-grade 300-DPI figures
    │   └── demo_walkthrough.py           # Fast 1-second CLI walkthrough for presentation demos
    ├── notebooks/
    │   └── CIS635_GrandRapids_Live_Demo.ipynb  # Interactive 4-cell Google Colab live demo
    ├── data/
    │   └── processed/
    │       ├── parcel_features_anon.csv        # Zero-PII anonymized parcel feature table (n = 4,803)
    │       ├── h3_res9_aggregated.csv          # Published H3 res-9 hex table (448 cells, >= 3 parcels/cell)
    │       ├── h3_res9_aggregated.gpkg         # Published H3 hex geometries
    │       ├── h3_res9_spatial_stats.gpkg      # Published H3 LISA & Gi* geometries
    │       ├── results_rq1_spatial.json        # Verified RQ1 metrics
    │       ├── results_rq2_modeling.json       # Verified RQ2 metrics
    │       ├── results_rq3_holc_fairness.json  # Verified RQ3 metrics
    │       └── summary_features.json           # Feature engineering summary counts
    ├── figures/
    │   ├── fig1_h3_exposure_map.png
    │   ├── fig2_lisa_and_zip_variance.png
    │   ├── fig3_dbscan_zcta_overlay.png
    │   ├── fig4_rq2_leakage_and_lift.png
    │   ├── fig5_holc_map_and_ber.png
    │   └── fig6_geometric_repair_tradeoff.png
    └── milestones/
        ├── 03-presentation/
        │   ├── CIS635_GrandRapids_Presentation.pptx
        │   └── PANOPTO_SCRIPT.md
        └── 04-final-report/
            ├── CIS635_Final_Report_GrandRapids.pdf
            └── CIS635_Final_Report_GrandRapids.tex
```

---

## Quick Start & Reproduction

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Fast Live Walkthrough (No API Fetch Needed)
Runs directly on the committed zero-PII `parcel_features_anon.csv` in ~1 second:
```bash
python3 project/src/demo_walkthrough.py
```
Or open `project/notebooks/CIS635_GrandRapids_Live_Demo.ipynb` in Google Colab / Jupyter to run the interactive 4-cell demo (Spatial vs. Random CV leakage + Feldman geometric repair).

### 3. Full End-to-End Pipeline Reproduction (Live Public APIs)
All data fetches are API-key-free and re-project to `EPSG:6498` (`NAD83(2011) / Michigan South`, meters):
```bash
python3 project/src/01_fetch_data.py
python3 project/src/01b_audit_checks.py
python3 project/src/02_build_features.py
python3 project/src/03_spatial_analysis.py
python3 project/src/04_modeling_cv.py
python3 project/src/05_holc_fairness_audit.py
python3 project/src/06_make_figures.py
```

---

## Privacy, Zero-PII & Attribution

- **Zero PII:** Owner names, mailing addresses, parcel street addresses, and raw block addresses are excluded at API query time. Raw parcel coordinates are never committed to this repository; all published maps and tables aggregate to H3 resolution-9 hexagons with a strict privacy threshold of **$\ge 3$ parcels per cell** (448 published cells covering 91.15% of parcels; 323 sparse cells suppressed from maps only, while all 4,803 footprints remain in modeling).
- **Data Sources & Licenses (Academic Non-Commercial Use Only):**
  - **Kent County GIS:** `ParcelsPublicView` (`https://gis.kentcountymi.gov/agisprod/rest/services/ParcelsPublicView/FeatureServer/0`), provided "as is" under Kent County Geospatial Data License.
  - **Grand Rapids Police Department (GRPD):** `CRIME_DALLLLLLL` (`Sheet2_Geocoded11`, `https://grpd-grandrapids.hub.arcgis.com/`), approximate block-level locations, academic non-commercial use only.
  - **City of Grand Rapids Open Data:** `Parcels_DecadeBuilt_NeighbClass`, `GRFD_Fire_Stations`, and `Water_Adopt_A_Hydrant` MapServer.
  - **FEMA National Flood Hazard Layer (NFHL):** Layer 28 (`https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28`).
  - **U.S. Census Bureau TIGERweb:** ZCTA5 Layer 11 (`https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/PUMA_TAD_TAZ_UGA_ZCTA/MapServer/11`).
  - **Mapping Inequality (University of Richmond Digital Scholarship Lab):** 1937 Grand Rapids HOLC GeoJSON (`https://dsl.richmond.edu/panorama/redlining/data/MI-GrandRapids`), licensed under **CC BY-NC 2.5**.

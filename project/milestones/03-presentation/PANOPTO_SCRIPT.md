# Milestone 3 Final Presentation — Panopto Spoken Script

> Plain spoken talking points, one block per slide, matching the speaker notes in `CIS635_GrandRapids_Presentation.pptx`. About **7–8 minutes** total at a relaxed pace. Say these in your own words—no need to read word for word!

## Slide 1: Title (\~25 sec)

* Hi everyone, I'm Andrew Bouwens.

* My CIS 635 project combines two questions about small-business property risk here in Grand Rapids.

* First, how much commercial risk gets hidden when insurers rate by ZIP code instead of property location?

* Second—picking up right where my Milestone 2 literature review of Feldman et al. (2015) left off—if we build a risk model from seemingly neutral public data, does it still end up tracing Grand Rapids' 1937 HOLC redlining map?

## Slide 2: Project Scope (\~40 sec)

* Here's the study at a glance.

* We fused public geospatial data for **4,803** commercial and industrial property footprints inside the City of Grand Rapids—that's 4,439 commercial and 364 industrial units.

* We paired those properties with **14,071** business-relevant property crimes from 2023 to 2025—things like larceny, shoplifting, burglary, vandalism, robbery, and arson, while excluding auto theft.

* One important candor note up front: public crime and FEMA flood layers are **exposure proxies**, not proprietary insurance claims.

* And to follow the City's privacy rules, every map in this deck is aggregated to **448 H3 resolution-9 hexagons** with at least 3 properties per hex—suppressing 323 sparse cells so no individual business can be identified.

## Slide 3: Four Data Audits Before Modeling (\~50 sec)

* Before training a single model, we ran a strict data audit—and caught two classic real-world data traps.

* First, filtering Kent County parcels by the mailing city "Grand Rapids" actually grabs **2,141 suburban properties** in Walker, Cascade, and Plainfield Township that GRPD doesn't patrol. Filtering strictly to **Municipal Unit 51** (the City of Grand Rapids) prevented thousands of fake zero-crime cold spots.

* Second, two city fire-station layers disagreed—11 vs. 13 stations. Auditing them showed 12 active stations plus "Station 0," which was actually the Fire Training Center.

* We also checked crime point spacing: 95th-percentile nearest-neighbor distance was 195 meters, confirming that a **250-meter buffer** comfortably clears block-level geocoding error.

* Finally, we dropped all owner names and street addresses right at API query time and ran all distance math in Michigan South meters (`EPSG:6498`).

## Slide 4: RQ1 — H3 Exposure Map (\~40 sec)

* Here's what 2025 commercial property-crime exposure looks like across Grand Rapids, aggregated to H3 hexagons with dashed Census ZIP borders on top.

* Even inside a single ZIP code like 49503 or 49507, adjacent commercial blocks swing from single-digit incidents to over 100 per year.

* Our top-decile target—the highest 10% of commercial properties—faced **44 or more** nearby property crimes in 2025.

* Global Moran's I is **0.917** ($p = 0.001$), with 593 High-High LISA hotspot parcels—though we note honestly that overlapping 250-meter buffers contribute to that high autocorrelation alongside underlying crime clustering.

## Slide 5: RQ1 — 91.6% Within-ZIP Variance (\~35 sec)

* This is the main takeaway from RQ1: when we split total variance in 2025 exposure into between-ZIP versus within-ZIP components, **91.6%** of the variation lies **inside** ZIP codes.

* Only **8.4%** is explained by which ZIP code a business sits in.

* And as you can see on the right, that finding isn't a fluke of our buffer size—whether we shrink to 150 meters (95.8% within-ZIP), widen to 400 meters (86.4%), or log-transform the counts (87.8%), roughly nine-tenths of exposure variation is invisible at the ZIP level.

## Slide 6: RQ1 — DBSCAN Micro-Territories (\~40 sec)

* Next, we ran DBSCAN ($\varepsilon = 250\text{ m}, \text{min\_samples} = 15$) on the 2025 crime points without telling it anything about ZIP codes, and then overlaid the ZIP borders.

* DBSCAN grouped **80.1%** of incidents into **31 compact clusters**.

* Over a quarter of those clusters—**8 of 31 (25.8%)**—cut straight across ZIP boundaries, like the main downtown corridor straddling 49503 and 49505.

* Meanwhile, 9 ZIP codes contain multiple distinct clusters—up to **8 separate hotspots inside a single ZIP**. HDBSCAN confirmed the exact same pattern.

## Slide 7: RQ2 — Prediction & Spatial Leakage (\~55 sec)

* In RQ2, we tested whether parcel-level models beat a prior-year ZIP-code average at flagging the top 10% highest-exposure businesses in 2025.

* Look at the teal bars first—that's honest **5-fold Spatial Block CV** holding out 1-kilometer map blocks, using **zero crime history** (only building age, flood distance, fire protection, commercial density, and downtown distance).

* Even without prior crime, Logistic Regression and Random Forest hit **0.54–0.55 PR-AUC**, about **3x** the ZIP baseline's **0.183**.

* Now look at the coral bars—what happens if you use naive **Random CV** instead of Spatial Block CV. Gradient Boosting explodes from **0.44 to 0.89**—a massive **+0.453 spatial leakage inflation**! The tree isn't generalizing; it's memorizing next-door neighbors.

## Slide 8: RQ2 — Validation Matrix (\~35 sec)

* Putting all three validation protocols side by side: adding 2024 crime history pushes Spatial Block CV PR-AUC up to **0.950** for Random Forest—an **8.82x lift** at the top decile.

* On our strict **temporal holdout**—training on 2023-to-2024 and testing on 2024-to-2025—Logistic Regression hits **0.891** and Random Forest hits **0.882** (7.8x lift), showing hotspots are very persistent year to year.

* And the same hierarchy holds across our 150 m, 400 m, and pure commercial **Retail Fraud** sensitivity checks.

## Slide 9: RQ3 — 1937 HOLC & Feldman BER Audit (\~55 sec)

* Now we connect straight back to my Milestone 2 paper, Feldman et al. (2015).

* First, separating Grand Rapids' **ungraded downtown "Industrial & Commercial" core** (1,937 properties) was essential—it sits along the Grand River and has the city's highest crime (20.6% top-decile) and flood share (23.8%).

* Among the **2,050 graded properties** (306 A/B vs. 1,744 C/D), C/D parcels are **27 times more likely** to sit in a FEMA flood zone (9.0% vs. 0.3%).

* Running Feldman's Balanced Error Rate (BER) test proved my Milestone 2 critique: under naive Random CV, full features predict 1937 grade with just **0.094 error**—massive spatial memorization. Under honest **Spatial Block CV**, error rises to **0.38–0.41**.

* And here's the real twist: **prior crime alone is a coin flip (0.507 BER)**, while **distance to downtown (0.304)** and **FEMA flood hazard (0.367)** still trace the 1937 lines—echoing Salazar-Miranda et al. (2024).

## Slide 10: RQ3 — Geometric Repair Tradeoff (\~45 sec)

* Finally, we applied Feldman et al.'s rank-preserving **geometric repair** ($\lambda$ from 0 to 1) to our continuous risk features under Spatial Block CV.

* The coral curve shows HOLC predictability (min BER) climbing cleanly past the **0.50 coin-flip line by** $\lambda = 0.4$—meaning a classifier can no longer tell 1937 A/B from C/D properties.

* Meanwhile, look at the navy line: downstream risk-prediction **ROC-AUC stays completely flat**—0.76 for the structural model and 0.99 for the full model—while the A/B vs. C/D high-risk flagging gap narrows substantially.

## Slide 11: Conclusions & Honest Limitations (\~45 sec)

* To wrap up, four main takeaways:

  1. ZIP codes hide **91.6%** of commercial exposure variance, and a quarter of crime clusters cross ZIP lines.

  2. Parcel-level models beat ZIP averages 3x–5x, but you *must* use spatial block CV to avoid +0.45 leakage illusions.

  3. In Grand Rapids, physical urban geography and FEMA flood exposure—not contemporary crime—carry the 1937 HOLC signal.

  4. Geometric repair ($\lambda \ge 0.4$) erases that legacy predictability with virtually no loss in risk-ranking utility.

* On the right are our honest limitations: these are public exposure proxies rather than insurer claims, GRPD points are block-level, 1937 overlap measures historical legacy rather than causation or intent, and a third of parcels lack City YearBuilt.

* Thanks for watching, and I look forward to your feedback!

## Slide 12: Sources (\~5 sec)

* *(Leave up silently for a couple seconds at the end of the recording.)*
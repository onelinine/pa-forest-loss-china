# Data sources

Every dataset used in the study, with the exact access route. This file is the working
basis for the AGU Data Availability Statement.

> **Status column** says whether we redistribute the data ourselves:
> `archive` = we publish it on Zenodo; `cite` = cite the provider, do not republish;
> `restricted` = cannot be redistributed, cite and describe how to obtain it.

---

## 1. Upstream datasets (public — cite, do not republish)

### 1.1 Forest loss and tree cover

| Item | Value |
|---|---|
| Dataset | Hansen Global Forest Change v1.12 |
| Variables | annual forest loss 2001–2024, tree cover 2000 |
| Resolution | 30 m |
| Access | `UMD/hansen/global_forest_change_2024_v1_12` (GEE) |
| Reference | Hansen, M. C., et al. (2013). *Science*, 342, 850–853 |
| Status | `cite` |

### 1.2 Forest-loss drivers

| Item | Value |
|---|---|
| Dataset | Global drivers of forest loss, v1.2 (Sims et al.) |
| Variables | dominant driver class per loss pixel, 2001–2024 |
| Resolution | 1 km |
| Access | `doi:10.5281/zenodo.15366671`; GEE `projects/landandcarbon/assets/wri_gdm_drivers_forest_loss_1km/v1_2_2001_2024` |
| Reference | Sims, M., et al. (2025) |
| Status | `cite` |

### 1.3 The 21 predictor variables

All 21 predictors, their ecological meaning, native resolution, and the exact GEE asset
identifier used in the extraction pipeline are listed in
[`../metadata/table_S1_covariates.csv`](../metadata/table_S1_covariates.csv).
That table is the authoritative record — it lets a reader re-extract every predictor
without contacting the authors.

Sources in brief:

| Group | Datasets |
|---|---|
| Human activity | GRIP4 roads; MODIS MCD12Q1 cropland; Malaria Atlas accessibility to cities 2015; WorldPop 100 m; ORNL LandScan; DMSP-OLS + VIIRS night lights |
| Climate / water | MODIS MOD11A2 LST; MOD16A2GF (≤2020) and MOD16A2 (2021+); derived ET/PET ratio and water deficit |
| Vegetation baseline | MODIS MOD13A3 NDVI/EVI; CFATD China forest AGB time series; Hansen tree cover 2000 |
| Topography | SRTMGL1 v3 elevation; derived slope, aspect, elevation × slope |

Status: `cite`. Formal citations for these are in
[`../metadata/table_S1b_data_citations.csv`](../metadata/table_S1b_data_citations.csv).

---

## 2. Nature-reserve boundaries — **restricted**

| Item | Value |
|---|---|
| Dataset | List and vector boundaries of nature reserves in China (2020 edition) |
| Content | 1,028 reserves used in this study; attribute table with name, protection level, type, area, establishment year |
| Upstream source | China Nature Reserve Specimen Resource Sharing Platform (中国自然保护区标本资源共享平台) |
| Local copy | `保护区.shp` + `全国保护区数据.xlsx`, distributed with a README stating an open licence |
| Status | **`restricted` — not redistributed here** |

**Why restricted.** The distributor's README refers to a `LICENSE` file that is not
actually present in the distributed archive, so the redistribution terms cannot be
established from the files we hold. The authors decided not to republish the boundaries
or any derivative of their geometry.

**What readers get instead.** Nothing boundary-derived is required. The archived
pixel-year table already carries, for every 1 km pixel, its `zone_id` (reserve interior
or one of the twelve 5 km rings), its `pa_inside_vec` flag, and its `pa_dist_km_vec`
distance to the nearest boundary. Every statistical result in the paper — Figures 1–6,
Table 1, all supplementary figures — can therefore be reproduced from the archived table
plus the public upstream datasets, with no access to the boundary file at all.

Only re-running step 1 (the zone raster itself) needs the original boundaries.

**To reproduce step 1.** Obtain the boundary file from the platform above (or the
current edition of the national nature-reserve inventory) and point `PA_SHP` in
`config.py` at it.

---

## 3. Standard Map of China GS(2024)0650 — **not redistributed**

Map outlines, province boundaries, the nine-dash line, and undrawn border segments come
from the Standard Map Service of the Ministry of Natural Resources, approval number
GS(2024)0650. These files carry cartographic approval conditions and must not be
republished in a third-party repository.

Used only to draw figure outlines. Download from the Standard Map Service and place the
files in `data/vector/GS2024_0650/` (`省.shp`, `海上陆地国界线.shp`, `九段线（独）.shp`,
`未定国界.shp`) to regenerate the maps.

---

## 4. Data generated in this study — **archived**

| Product | Content | Size |
|---|---|---|
| `ml_features_final_20260414_103528.parquet` | 41.6 M pixel-years × 61 columns | 4.8 GB |
| `ml_features_final_with_province_pa_methodA_*.parquet` | same, + province / reserve attributes and per-pixel zone assignment (69 columns) — main analysis table | 5.1 GB |
| `matched_sample_PSM.parquet`, `matched_sample_CEM.parquet` | matched samples behind Figure 3 and Table 1 | 30 MB |
| `xgb_dirC_v45113_pa_strat_*/` | six trained XGBoost classifiers (All / InsidePA / OutsidePA × logging / wildfire), metrics, SHAP summaries | 454 MB |
| `data_summary/*.csv` | every number plotted in Figures 1–6 | < 100 KB |

Archived on Zenodo: **DOI _to be assigned_**.

---

## 5. Google Earth Engine assets created in this study

Built by `code/01_gee_export/01_pa_distance_zones.py`. They are derived, not data, and
are rebuilt by re-running the script, so they are not archived as separate objects.

| Asset | Content |
|---|---|
| `spillover_zone14_1km_*` | 1 km `zone_id` raster, PA interior + 12 rings |
| `china_protectedGBK` | reserve boundaries uploaded for use inside GEE |
| `china_province_polygon` | province polygons uploaded for use inside GEE |

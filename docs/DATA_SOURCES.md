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
| Paper | Sims et al. (2025), *Environmental Research Letters* 20(7): 074027, `doi:10.1088/1748-9326/add606` |
| Status | `cite` |

**Version note.** v1.2 covers 2001–2024 and is the version this study uses. v1.3
(2001–2025) exists but must not be substituted: the analysis window ends in 2024, and
swapping in a later version would change the response variable without changing the
manuscript.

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

## 2. Nature-reserve boundaries — **archived upstream, cited not re-uploaded**

| Item | Value |
|---|---|
| Dataset | List and Vector Boundaries of Nature Reserves in China |
| Content | reserve list with 13 indicators (name, protection level, type, area, establishment year, province, department, …) plus vector boundaries; 1,028 reserves used in this study |
| Creator | China Nature Reserve Specimen Resource Sharing Platform |
| Archive | Zenodo, published 2024-09-06, v1 |
| DOI | **10.5281/zenodo.14875797** |
| Licence | **CC BY 4.0** |
| Local copy | `保护区.shp` + `全国保护区数据.xlsx` |
| Status | `cite` — already archived at a citable DOI, not re-uploaded |

**Why we do not re-upload it.** The dataset is already deposited on Zenodo under a DOI
and a CC BY 4.0 licence, so AGU's requirement is met by citing it. Re-uploading a CC BY
4.0 third-party dataset into our own record would create a duplicate archive that could
drift from the source. We cite it instead, which is what the licence and AGU both
prescribe. The attribution requirement of CC BY 4.0 is satisfied by citing the record.

Note for the record: the copy distributed inside the `.rar` archive contains a `README.md`
that refers to a `LICENSE` file. That file is present in the Zenodo record but was not in
our local extraction; the licence terms above come from the Zenodo record itself.

**Reproducing from the archived data.** The pixel-year table already carries, for every
1 km pixel, its `zone_id` (reserve interior or one of the twelve 5 km rings), its
`pa_inside_vec` flag, and its `pa_dist_km_vec` distance to the nearest boundary. Every
statistical result in the paper — Figures 1–6, Table 1, all supplementary figures — can
therefore be reproduced from the archived table plus the public upstream datasets.

Only re-running step 1 (building the zone raster) needs the boundary file itself.

**To reproduce step 1.** Download the dataset from `doi:10.5281/zenodo.14875797`, and
point `PA_SHP` in `config.py` at the extracted `保护区.shp`.

---

## 3. Standard Map of China GS(2024)0650 — **not redistributed**

Map outlines, province boundaries, the nine-dash line, and undrawn border segments come
from the Standard Map Service of the Ministry of Natural Resources, approval number
GS(2024)0650. These files carry cartographic approval conditions and must not be
republished in a third-party repository.

Used only to draw figure outlines. Download from the Standard Map Service and place the
files in `data/vector/GS2024_0650/` (`省.shp`, `海上陆地国界线.shp`, `九段线（独）.shp`,
`未定国界.shp`) to regenerate the maps.

### 3.1 `省面.shp` — administrative-division vector data

`config.py` exposes `PROVINCE_SHP = data/vector/省面.shp`, used by step 7 to attach
province attributes to the pixel-year table and by the Figure 1 pipeline.

| Item | Value |
|---|---|
| Dataset | National administrative-division vector data, province / prefecture-level city / county |
| Provider | National Platform for Common Geospatial Information Services (Tianditu), Ministry of Natural Resources |
| Map approval number | **GS(2024)0650** |
| Coordinate system | CGCS2000 (EPSG:4490) |
| Status | `restricted` — carries cartographic approval conditions; not redistributed |
| Access | Tianditu service centre → data resources → administrative-division visualisation (registration required); the vector product is published as GeoJSON, and the SHP used here is a conversion of it |

This is the same approval number as the standard-map layer in §3, so both the figure
outlines and the province attributes come from one MoNR-approved source. That matters for
the Data Availability Statement: it can name a single approval number and a single access
route for all administrative-geography inputs.

**Verification note.** Confirm against the metadata bundled with the copy used in the
analysis. Datasets circulated as "2025" administrative divisions generally still carry
the GS(2024)0650 approval number, and no separate GS(2025) approval number for this
product has been confirmed. If the local copy turns out to carry a different number,
update this table and the Statement together.

The archived analysis table already carries the resulting `province` attribute, so no
published result depends on redistributing the boundary file.

---

## 4. Data generated in this study — **archived**

| Product | Content | Size |
|---|---|---|
| `ml_features_final_with_province_pa_methodA_46col_*.parquet` | 41.6 M pixel-years × 46 columns — analysis table with province / reserve attributes and per-pixel zone assignment | 2.8 GB |
| `matched_sample_PSM.parquet`, `matched_sample_CEM.parquet` | matched samples behind Figure 3 and Table 1 | 30 MB |
| `xgb_dirC_v45113_pa_strat_*/` | six trained XGBoost classifiers on disk (All / InsidePA / OutsidePA × logging / wildfire). Figures 5–6 use the four InsidePA/OutsidePA classifiers; the pooled `All` pair is retained but not reported in the paper. Metrics and SHAP summaries included | 454 MB |
| `data_summary/*.csv` | every number plotted in Figures 1–6 | < 100 KB |

Archived on Zenodo: **[10.5281/zenodo.24784357](https://doi.org/10.5281/zenodo.24784357)** (published 2026-12-04, 59 files, 3.02 GB).

### 4.1 The deposited table is a 46-column subset of the 69-column master

The analysis was run on a 69-column table. The deposited table keeps **46** of those
columns: every column that any figure, model or reported number actually reads. The
other **23** were computed during feature engineering but never consumed downstream, so
they do not affect a single result in the paper.

Dropped columns (23):

```
vpd_mean                                    prob_perm_agri
prob_hard_commodity                         prob_shifting_cult
prob_settlements                            prob_other_natural
loss_binary_50pct                           elev_slope_interact
forest_age_proxy                            agb_mean_log1p
pa_dist_km_gee                              pa_dist_km_gee_log1p
dist_to_road_km_log1p                       on_road_flag
fire_count_log1p                            population_log1p
nightlight_log1p                            travel_time_min_log1p
years_since_last_loss                       ever_lost_flag
prior_year_loss                             year_norm
decade
```

Why each was judged unused:

- `vpd_mean` — vapour-pressure deficit. The manuscript states it was explored and dropped; no model, figure or table reads it.
- five `prob_*` driver probabilities — only `prob_logging` and `prob_wildfire` are read (Figure 4). The dominant-class one-hots `driver_*` carry the analysis, and all eight are kept.
- everything else — derived transforms (`*_log1p`, `elev_slope_interact`, `agb_mean_log1p`, `loss_binary_50pct`, `forest_age_proxy`) and temporal-state columns (`years_since_last_loss`, `ever_lost_flag`, `prior_year_loss`, `year_norm`, `decade`) that no archived script references, plus the duplicate distance implementation `pa_dist_km_gee*` (the vector-based `pa_dist_km_vec` is kept).

**Verification.** The trimmed table was rebuilt from the master and checked against it:
identical row count (41,646,936) and identical column sums for `loss_fraction`,
`zone_id`, `treecover2000`, `driver_logging`, `driver_wildfire`, `pa_inside_vec`,
`population` and `elevation`.

**What this costs a reproducer.** The 23 columns cannot be recovered from the deposited
file — they must be regenerated by re-running steps 2.2–2.3 from the public Earth Engine
assets. Nothing that any published figure or number depends on is in that set.

### 4.2 The 61-column intermediate table is not deposited

`ml_features_final_20260414_103528.parquet` (41.6 M pixel-years × 61 columns, 4.7 GB) is
the step-2.2 output, before province and reserve attributes are attached. It is not
deposited: it is regenerated by `code/02_feature_table/02_feature_engineering.py` from
the public GEE assets, and it contains several of the 23 columns above, so it is **not**
recoverable from the 46-column deposit. Cite the archived table, not this one.

---

## 5. Google Earth Engine assets created in this study

Built by `code/01_gee_export/01_pa_distance_zones.py`. They are derived, not data, and
are rebuilt by re-running the script, so they are not archived as separate objects.

| Asset | Content |
|---|---|
| `spillover_zone14_1km_*` | 1 km `zone_id` raster, PA interior + 12 rings |
| `china_protectedGBK` | reserve boundaries uploaded for use inside GEE |
| `china_province_polygon` | province polygons uploaded for use inside GEE |

---

## 6. Intermediate products that are **not** archived

The pipeline produces large intermediates that sit between the upstream data and the two
archived analysis tables. None of them is deposited, and this is a deliberate decision,
not an oversight.

| Product | Size | Why not archived |
|---|---|---|
| 96 annual 40-band GeoTIFFs (2001–2024, four tiles per year) | tens of GB | Fully regenerated by steps 1–2 from public GEE assets; the scripts and asset IDs are public |
| `ml_dataset_bandfix_*.parquet` | ~4.7 GB | Straight flattening of the 96 GeoTIFFs by step 3; no modelling decision is embedded in it |
| Matched-sample intermediate caches (`df_clean_cache.parquet`, per-run `causal_matching_*` directories) | varies | Byte-identical reruns of the archived matching scripts on the archived table |

The reproducibility guarantee is therefore: **archived tables + archived code + public
upstream data reproduces every figure and table.** Anyone wanting the GeoTIFFs can run
`01_gee_export/02_annual_bands_2001_2020.py` and `03_annual_bands_2021_2024.py`; this is
the same route the authors took.

If a reviewer asks for the intermediates during peer review, they can be regenerated in
roughly the time quoted in the README, or supplied privately without changing this
policy.

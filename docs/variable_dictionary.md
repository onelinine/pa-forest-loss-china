# Variable dictionary

Columns of the main analysis table
`ml_features_final_with_province_pa_methodA_20260420_220215.parquet`
(41,646,936 rows × 69 columns). One row = one 1 km pixel in one year.

Western China, mainland only; pixels with year-2000 tree cover < 30 % are excluded, as
are pixels beyond 60 km from any reserve boundary.

---

## Identifiers and geometry

| Column | Unit | Meaning |
|---|---|---|
| `longitude`, `latitude` | degrees | pixel centre, EPSG:4326 |
| `zone_id` | 1–13 | 1 = reserve interior; 2–13 = successive 5 km rings, 0–5 km … 55–60 km |
| `year` | 2001–2024 | — |
| `pixel_province` | — | province the pixel falls in |

## Response variables

| Column | Unit | Meaning |
|---|---|---|
| `loss_fraction` | fraction of pixel | share of the 1 km pixel with Hansen forest loss that year |
| `loss_binary_5pct` | 0/1 | `loss_fraction` > 5 % |
| `loss_binary_50pct` | 0/1 | `loss_fraction` > 50 % |

## Forest-loss driver (Sims et al. v1.2)

`prob_*` are the driver-probability bands; `driver_*` are one-hot indicators of the
dominant class. `driver_no_loss` marks pixels with no loss.

| Column | Meaning |
|---|---|
| `prob_perm_agri` | permanent agriculture |
| `prob_hard_commodity` | hard commodity (mining, industrial-scale clearing) |
| `prob_shifting_cult` | shifting cultivation |
| `prob_logging` | forestry / logging |
| `prob_wildfire` | wildfire |
| `prob_settlements` | settlements and infrastructure |
| `prob_other_natural` | other natural disturbance |
| `driver_*` | one-hot dominant class, one column per class above |

## Topography

| Column | Unit | Meaning |
|---|---|---|
| `elevation` | m a.s.l. | SRTMGL1 v3 |
| `slope` | degrees | derived from SRTM |
| `elev_slope_interact` | — | elevation × slope |
| `aspect_sin`, `aspect_cos` | −1…1 | aspect decomposed to avoid the 0°/360° wrap |

## Vegetation baseline

| Column | Unit | Meaning |
|---|---|---|
| `treecover2000` | % | Hansen tree canopy cover, year 2000 |
| `forest_age_proxy` | years | time since the pixel was last forested, from the loss record |
| `agb_mean` | Mg ha⁻¹ | above-ground biomass, CFATD |
| `agb_mean_log1p` | — | `log1p(agb_mean)` |
| `ndvi_mean`, `evi_mean` | −1…1 | MOD13A3 long-term means |

## Distance and access

| Column | Unit | Meaning |
|---|---|---|
| `pa_dist_km_gee` | km | distance to the nearest reserve boundary, from GEE cumulative cost |
| `pa_dist_km_gee_log1p` | — | `log1p` of the above |
| `dist_to_road_km` | km | GRIP4 |
| `dist_to_road_km_log1p` | — | `log1p` of the above |
| `on_road_flag` | 0/1 | pixel intersects a road |
| `dist_to_cropland_km` | km | MODIS MCD12Q1, 2020 |
| `travel_time_min` | minutes | Malaria Atlas accessibility to cities, 2015 |
| `travel_time_min_log1p` | — | `log1p` of the above |

## Climate and water

| Column | Unit | Meaning |
|---|---|---|
| `lst_day_mean`, `lst_night_mean` | °C | MOD11A2 long-term means |
| `lst_diurnal_range` | °C | day − night |
| `et_sum` | mm yr⁻¹ | actual evapotranspiration |
| `pet_sum` | mm yr⁻¹ | potential evapotranspiration |
| `water_deficit` | mm yr⁻¹ | `pet_sum − et_sum` |
| `et_pet_ratio` | dimensionless | `et_sum / pet_sum` |
| `vpd_mean` | kPa | mean vapour-pressure deficit |

## Fire and human pressure

| Column | Unit | Meaning |
|---|---|---|
| `fire_count` | count | MOD14A2 active-fire detections in the pixel-year |
| `fire_count_log1p` | — | `log1p` of the above |
| `population` | persons | WorldPop, summed to 1 km |
| `population_log1p` | — | `log1p` of the above |
| `population_land` | persons km⁻² | LandScan |
| `nightlight` | DN / nW cm⁻² sr⁻¹ | DMSP-OLS ≤ 2013, VIIRS thereafter |
| `nightlight_log1p` | — | `log1p` of the above |

## Temporal state

| Column | Unit | Meaning |
|---|---|---|
| `years_since_last_loss` | years | time since the previous loss in this pixel |
| `ever_lost_flag` | 0/1 | pixel has lost forest at least once by that year |
| `prior_year_loss` | fraction | previous year's `loss_fraction` |
| `year_norm` | 0–1 | `(year − 2001) / 23` |
| `decade` | — | decade label |

## Reserve attributes (added in step 5)

| Column | Meaning |
|---|---|
| `pa_保护区名称` | reserve name |
| `pa_级别` | protection level (national / provincial / …) |
| `pa_类型` | protection type |
| `pa_面积` | reserve area |
| `pa_始建时间` | establishment year |
| `pa_dist_km_vec` | distance to nearest boundary, from the vector file |
| `pa_inside_vec` | 1 = pixel centre falls inside a reserve polygon |

`pa_dist_km_gee` and `pa_dist_km_vec` are two independent implementations of the same
distance; disagreements between them were used to check the zone assignment.

---

## Model inputs differ from the table

The XGBoost classifiers do **not** use all 69 columns, and they do not use 21 either.

Each classifier takes **23 features**: 21 pixel-level covariates plus two fixed
effects, a province fixed effect and an elevation-band fixed effect. The elevation band
is constructed inside the training script and is not stored as a column in the analysis
table.

The 21 covariates are the model-facing subset of the table; the remaining columns are
identifiers, response variables, the raw driver probabilities, the reserve attributes,
and the alternative distance measure, none of which enter the models.

| Used as model input | Not used |
|---|---|
| the 21 predictors documented in `metadata/table_S1_covariates.csv` | `longitude`, `latitude`, `year`, `zone_id`, `pixel_province` |
| province fixed effect | `loss_fraction`, `loss_binary_*` (response) |
| elevation-band fixed effect (derived) | `prob_*`, `driver_*` (driver definition) |
| | `pa_*` attributes, `pa_dist_km_vec`, `pa_inside_vec` |

Two covariates that appear in earlier working versions of the analysis — VPD from ERA5
and ERA5-Land — are **not** among the 21 final predictors. They were explored and
dropped; no column derived from them remains in the table.


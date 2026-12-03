# Variable dictionary

Columns of the deposited analysis table
`ml_features_final_with_province_pa_methodA_46col_20260420_220215.parquet`
(41,646,936 rows × **46 columns**). One row = one 1 km pixel in one year.

The master table used for the analysis carries 69 columns; the 23 that no figure, model
or reported number reads are not deposited. They are listed at the end of this file.

Mainland China; pixels with year-2000 tree cover < 30 % are excluded, as are pixels
beyond 60 km from any reserve boundary.

---

## Identifiers, geometry and time

| Column | Unit | Meaning |
|---|---|---|
| `longitude`, `latitude` | degrees | pixel centre, EPSG:4326 |
| `zone_id` | 1–13 | 1 = reserve interior; 2–13 = successive 5 km rings, 0–5 km … 55–60 km |
| `year` | 2001–2024 | — |
| `pixel_province` | — | province the pixel falls in; enters the models as a fixed effect |

## Response variable

| Column | Unit | Meaning |
|---|---|---|
| `loss_fraction` | fraction of pixel | share of the 1 km pixel with Hansen forest loss that year |
| `loss_binary_5pct` | 0/1 | `loss_fraction` > 5 %; used by Figure 4 |

## Forest-loss driver (Sims et al. v1.2)

`driver_*` are one-hot indicators of the dominant class in that pixel-year.
`driver_no_loss` marks pixels with no loss.

| Column | Meaning |
|---|---|
| `driver_no_loss` | no forest loss recorded |
| `driver_perm_agri` | permanent agriculture |
| `driver_hard_commodity` | hard commodity (mining, industrial-scale clearing) |
| `driver_shifting_cult` | shifting cultivation |
| `driver_logging` | forestry / logging |
| `driver_wildfire` | wildfire |
| `driver_settlements` | settlements and infrastructure |
| `driver_other_natural` | other natural disturbance |

| Column | Meaning |
|---|---|
| `prob_logging` | driver-probability band, logging; used by Figure 4 |
| `prob_wildfire` | driver-probability band, wildfire; used by Figure 4 |

## Topography

| Column | Unit | Meaning |
|---|---|---|
| `elevation` | m a.s.l. | SRTMGL1 v3 |
| `slope` | degrees | derived from SRTM |
| `aspect_sin`, `aspect_cos` | −1…1 | aspect decomposed to avoid the 0°/360° wrap |

## Vegetation baseline

| Column | Unit | Meaning |
|---|---|---|
| `treecover2000` | % | Hansen tree canopy cover, year 2000 |
| `agb_mean` | Mg ha⁻¹ | above-ground biomass, CFATD |
| `ndvi_mean`, `evi_mean` | −1…1 | MOD13A3 long-term means |

## Distance and access

| Column | Unit | Meaning |
|---|---|---|
| `dist_to_road_km` | km | GRIP4 |
| `dist_to_cropland_km` | km | MODIS MCD12Q1, 2020 |
| `travel_time_min` | minutes | Malaria Atlas accessibility to cities, 2015 |

## Climate and water

| Column | Unit | Meaning |
|---|---|---|
| `lst_day_mean`, `lst_night_mean` | °C | MOD11A2 long-term means |
| `lst_diurnal_range` | °C | day − night |
| `et_sum` | mm yr⁻¹ | actual evapotranspiration |
| `pet_sum` | mm yr⁻¹ | potential evapotranspiration |
| `water_deficit` | mm yr⁻¹ | `pet_sum − et_sum` |
| `et_pet_ratio` | dimensionless | `et_sum / pet_sum` |

## Fire and human pressure

| Column | Unit | Meaning |
|---|---|---|
| `fire_count` | count | MOD14A2 active-fire detections in the pixel-year; used by Figure S7 |
| `population` | persons | WorldPop, summed to 1 km |
| `population_land` | persons km⁻² | LandScan |
| `nightlight` | DN / nW cm⁻² sr⁻¹ | DMSP-OLS ≤ 2013, VIIRS thereafter |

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

`pa_dist_km_vec` is the vector-based distance. The GEE-based duplicate
`pa_dist_km_gee` was used only to check the zone assignment and is not deposited.

---

## Model inputs differ from the table

The XGBoost classifiers do **not** use all 46 columns, and they do not use 21 either.

Each classifier takes **23 features**: 21 pixel-level covariates plus two fixed
effects, a province fixed effect and an elevation-band fixed effect. The elevation band
is constructed inside the training script and is not stored as a column.

The 21 covariates are the model-facing subset of the table; the remaining columns are
identifiers, response variables, driver definition, reserve attributes and the distance
measure, none of which enter the models.

| Used as model input | Not used |
|---|---|
| the 21 predictors documented in `metadata/table_S1_covariates.csv` | `longitude`, `latitude`, `year`, `zone_id` |
| province fixed effect (`pixel_province`) | `loss_fraction`, `loss_binary_5pct` (response) |
| elevation-band fixed effect (derived) | `prob_*`, `driver_*` (driver definition) |
| | `pa_*` attributes, `pa_dist_km_vec`, `pa_inside_vec` |

VPD from ERA5 and ERA5-Land appears in earlier working versions of the analysis but is
**not** among the 21 final predictors; the `vpd_mean` column is not deposited.

---

## Not deposited (23 of the 69 master columns)

These were computed during feature engineering but are read by no archived script,
figure, table or model.

| Column | Why it is not deposited |
|---|---|
| `vpd_mean` | explored and dropped; not a final predictor |
| `prob_perm_agri`, `prob_hard_commodity`, `prob_shifting_cult`, `prob_settlements`, `prob_other_natural` | raw driver probabilities; only `prob_logging` and `prob_wildfire` are read |
| `loss_binary_50pct` | no script references it |
| `elev_slope_interact` | not among the 21 predictors |
| `forest_age_proxy`, `agb_mean_log1p` | derived; not consumed downstream |
| `pa_dist_km_gee`, `pa_dist_km_gee_log1p` | duplicate of `pa_dist_km_vec`, used only for a consistency check |
| `dist_to_road_km_log1p`, `on_road_flag` | not among the 21 predictors |
| `fire_count_log1p`, `population_log1p`, `nightlight_log1p`, `travel_time_min_log1p` | log transforms; models use the raw values |
| `years_since_last_loss`, `ever_lost_flag`, `prior_year_loss`, `year_norm`, `decade` | temporal-state columns; no archived script reads them |

Regenerate them, if needed, by re-running steps 2.2–2.3; see `docs/DATA_SOURCES.md` §4.1.

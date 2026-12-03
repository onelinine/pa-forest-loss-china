# Code for "Forest loss is lower inside China's protected areas, but logging- and wildfire-driven loss diverge across 0–60 km boundary buffers"

Python and Google Earth Engine (GEE, Python API) code used to produce the results, figures and tables in the main text and Supplementary Information.

## Order of execution

| Step | Folder / script | Purpose | Main output |
|---|---|---|---|
| 1 | `01_gee_export/01_pa_distance_zones.py` | PA interior (zone 1) and twelve 5-km rings to 60 km (zones 2–13), `ee.Image.cumulativeCost` on a 1-km grid | GEE asset with `zone_id` |
| 2 | `01_gee_export/02_annual_bands_2001_2020.py`, `03_annual_bands_2021_2024.py` | Annual 40-band 1-km export: Hansen GFC v1.12 loss fraction, Sims et al. v1.2 drivers, covariates; mask treecover2000 ≥ 30% and zone 1–13 | 96 GeoTIFFs |
| 3 | `02_feature_table/01_tif_to_parquet.py` | GeoTIFF → pixel-year table | 41,646,936 rows |
| 4 | `02_feature_table/02_feature_engineering.py` | Cleaning, derived covariates, driver one-hot columns | `ml_features_final_*.parquet` |
| 5 | `02_feature_table/03_add_province_pa_attributes.py` | Adds province and reserve attributes (name, level, designation year) | `ml_features_final_with_province_pa_methodA_*.parquet` |
| 6 | `03_figure1/` | Province-level PA / non-PA loss statistics in GEE (`01_`) and maps (`02_`) | Figure 1 |
| 7 | `04_figure2/figure2_distance_gradient.py` | Loss prevalence, intensity and driver composition by distance zone | Figure 2 |
| 8 | `05_figure3_matching/figure3_table1_psm_cem.py` | Unmatched comparison, CEM and PSM (1:1 nearest neighbour without replacement, caliper 0.2 SD of logit propensity score) | Figure 3, Table 1, Supplementary Figures S1–S3, Tables S3–S4 |
|   | `05_figure3_matching/sensitivity_cem_bins_psm_caliper.py` | CEM bin-number and PSM caliper sensitivity | Supplementary Table S2 |
| 9 | `06_figure4/figure4_probability_lisa_kde.py` | Wildfire / logging probability maps, global and local Moran's I, KDE | Figure 4 |
| 10 | `07_figures5_6_xgb_shap/01_train_xgboost_models.py` | Inside- and outside-PA XGBoost classifiers for logging and wildfire (settings in `covariates_config.py`) | Model files |
|   | `02_figure5_shap_importance.py`, `03_figure6_shap_dependence.py` | TreeSHAP importance and dependence curves | Figures 5–6, Supplementary Figure S8 |
| 11 | `08_supplementary/` | Supplementary Figures S4 (split violins), S5 (spatial SHAP), S6 (study area), S7 (wildfire concentration, `figS7_wildfire_decomposition.py` then `figS7_plot.py`) and the cumulative-loss check | Supplementary Figures S4–S7 |

## Input data (not included; publicly available)

- Hansen Global Forest Change v1.12 (`UMD/hansen/global_forest_change_2024_v1_12` in GEE)
- Sims et al. global forest-loss driver dataset v1.2 (1 km, 2001–2024)
- Covariates listed in Supplementary Table S1 (GEE asset identifiers given there)
- Nature-reserve boundaries of China and the Standard Map of China (GS(2024)0650) for map boundaries

## Notes

- File paths at the top of each script point to the authors' local directories and must be edited before running.
- GEE scripts require an authenticated Earth Engine account and a Cloud project; replace the project ID with your own.
- Several scripts were exported from Jupyter notebook cells; the source notebook and cell are given in the first line where applicable.

## Environment

Python 3.12 with earthengine-api, numpy, pandas, pyarrow, geopandas, rasterio, scikit-learn, statsmodels, xgboost, shap, libpysal, esda, scipy, matplotlib.

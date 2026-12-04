# Forest loss inside and around China's protected areas

Analysis code for:

> **Forest loss is lower inside China's protected areas, but logging- and wildfire-driven
> loss diverge across 0–60 km boundary buffers**

Submitted to *Earth's Future* (AGU), manuscript 2026EF010586.

The study compares annual forest loss from 2001 to 2024 inside 1,028 nature reserves in
mainland China and in twelve 5 km rings extending to 60 km beyond their boundaries,
separating loss attributed to logging from loss attributed to wildfire. Methods include
coarsened exact matching (CEM) and propensity-score matching (PSM), XGBoost classifiers,
and TreeSHAP interpretation.

---

## Repository layout

```
code/
  01_gee_export/          protected-area distance zones; annual 40-band export
  02_feature_table/       GeoTIFF → pixel-year table → analysis-ready table
  03_figure1/             Figure 1: provincial inside/outside loss and driver mix
  04_figure2/             Figure 2: 0–60 km distance gradients
  05_figure3_matching/    Figure 3, Table 1: CEM / PSM ATT + sensitivity
  06_figure4/             Figure 4: wildfire vs logging probability, LISA, KDE
  07_figures5_6_xgb_shap/ Figures 5–6: XGBoost + SHAP importance and dependence
  08_supplementary/       Figures S4–S7, cumulative-loss check
data_summary/             the numbers behind every main figure (small CSVs)
metadata/                 Table S1 covariates with GEE asset IDs; data citations
docs/                     data sources, variable dictionary, deposit and release guides
tools/make_zenodo_package.py   builds the Zenodo upload tree and checksums
config.example.py         path configuration template
requirements.txt          Python 3.12 environment
```

Data and model outputs are **not** in this repository — see
[`docs/DATA_SOURCES.md`](docs/DATA_SOURCES.md).

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp config.example.py config.py     # then edit paths in config.py
```

Either set `PA_DATA_ROOT` to the folder holding your copy of the analysis tables, or
edit `config.py` directly. Every script imports `config`, so no script needs editing.

Your `config.py` is git-ignored.

---

## Pipeline

| Step | Script | Output |
|---|---|---|
| 1 | `01_gee_export/01_pa_distance_zones.py` | 1 km raster with `zone_id`: PA interior = 1, twelve 5 km rings = 2–13 |
| 2 | `01_gee_export/02_annual_bands_2001_2020.py`, `03_annual_bands_2021_2024.py` | 96 annual 40-band GeoTIFFs (tree cover ≥ 30 %, zones 1–13) |
| 3 | `02_feature_table/01_tif_to_parquet.py` | 41,646,936-row pixel-year table |
| 4 | `02_feature_table/02_feature_engineering.py` | 61-column feature table |
| 5 | `02_feature_table/03_add_province_pa_attributes.py` | 69-column analysis table (adds province and reserve attributes) |
| 6 | `03_figure1/` | Figure 1 |
| 7 | `04_figure2/` | Figure 2 |
| 8 | `05_figure3_matching/` | Figure 3, Table 1, Figures S1–S3, Tables S2–S4 |
| 9 | `06_figure4/` | Figure 4 |
| 10 | `07_figures5_6_xgb_shap/` | Figures 5–6, Figure S8 |
| 11 | `08_supplementary/` | Figures S4–S7 |

Steps 1–2 run in Google Earth Engine and need an authenticated account plus a Cloud
project; set `GEE_PROJECT` in `config.py` to your own. Steps 3 onward are local Python.

---

## Input data

All upstream datasets are public. Exact Google Earth Engine asset identifiers for every
predictor are listed in [`metadata/table_S1_covariates.csv`](metadata/table_S1_covariates.csv),
so each one can be re-extracted without contacting the authors.

| Dataset | Use | Access |
|---|---|---|
| Hansen Global Forest Change v1.12 | annual loss, year-2000 tree cover | `UMD/hansen/global_forest_change_2024_v1_12` |
| Sims et al. forest-loss drivers v1.2 | dominant driver of each loss pixel | `doi:10.5281/zenodo.15366671` |
| 21 environmental and socioeconomic predictors | XGBoost / SHAP | GEE asset IDs in Table S1 |
| Nature-reserve boundaries (1,028 reserves) | treatment definition | Zenodo, `doi:10.5281/zenodo.14875797` (CC BY 4.0) |
| Standard Map of China GS(2024)0650 | map outlines only | see `docs/DATA_SOURCES.md` |

---

## Outputs archived on Zenodo

| Record | Contents | DOI |
|---|---|---|
| Analysis data | pixel-year tables, matched samples, XGBoost models, SHAP summaries | [10.5281/zenodo.24784357](https://doi.org/10.5281/zenodo.24784357) |
| Software | this repository, tagged release `v1.0.0` | [10.5281/zenodo.24813904](https://doi.org/10.5281/zenodo.24813904) |

Build the data deposit with `python tools/make_zenodo_package.py --data-root <dir> --hash`;
details in [`docs/ZENODO_UPLOAD.md`](docs/ZENODO_UPLOAD.md).

---

## Licence

Code: MIT (see [`LICENSE`](LICENSE)).
Derived data archived on Zenodo: CC BY 4.0.
Third-party datasets keep their original licences.

## Citation

Li, Y., Gong, M., Qu, S., She, Y., Zhang, M., Wang, G., & Wang, Q. (2026).
*Forest loss is lower inside China's protected areas, but logging- and wildfire-driven
loss diverge across 0–60 km boundary buffers.* Manuscript submitted to Earth's Future.

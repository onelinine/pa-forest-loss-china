"""
Central path / environment configuration for the PA forest-loss analysis code.

USAGE
-----
    cp config.example.py config.py
    # then edit config.py to point at your local copies of the data

`config.py` is git-ignored. Every script in `code/` imports this module, so
you only edit paths in one place.

DATA LAYOUT
-----------
The scripts expect this layout under ``DATA_ROOT``:

    data/
      ml_dataset_bandfix_20260414_094827.parquet
      feature_engineering_20260414_103528/
        ml_features_final_20260414_103528.parquet
        ml_features_final_with_province_pa_methodA_20260420_220215.parquet
        xgb_dirC_v45113_pa_strat_20260512_171134/
          pixel_level_features.parquet
          InsidePA/{logging,wildfire}/model_*_final.json
          OutsidePA/{logging,wildfire}/model_*_final.json
      gee_covariate_0413/              # 96 annual GeoTIFFs from step 1
      China_Forest_Loss_20260319_105829_Province_PA_Split_v2.csv
      vector/
        保护区.shp                      # China nature-reserve boundaries
        省面.shp                        # province polygons
        GS2024_0650/                   # standard map, see docs/DATA_SOURCES.md
          省.shp
          海上陆地国界线.shp
          九段线（独）.shp
          未定国界.shp

The large tables are archived on Zenodo; see docs/DATA_SOURCES.md.
"""

import os
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────
# 1. Roots
# ─────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent

DATA_ROOT   = Path(os.environ.get("PA_DATA_ROOT",   REPO_ROOT / "data"))
OUTPUT_ROOT = Path(os.environ.get("PA_OUTPUT_ROOT", REPO_ROOT / "out"))

# ─────────────────────────────────────────────────────────────────────
# 2. Analysis tables
# ─────────────────────────────────────────────────────────────────────
FEATURE_DIR = DATA_ROOT / "feature_engineering_20260414_103528"

#: flattened pixel-year table straight out of the GeoTIFF stage (step 2.1)
BANDFIX_PARQUET = DATA_ROOT / "ml_dataset_bandfix_20260414_094827.parquet"

#: feature-engineered table, 61 columns (step 2.2 output).
#: Direct input to Figures 2 and 4.
FEATURE_PARQUET = FEATURE_DIR / "ml_features_final_20260414_103528.parquet"

#: same table plus province / reserve attributes, 69 columns (step 2.3 output).
#: Main analysis table: direct input to Figures 3, 5, 6 and SI Fig S4.
FEATURE_PARQUET_METHODA = (
    FEATURE_DIR / "ml_features_final_with_province_pa_methodA_20260420_220215.parquet"
)

#: trained XGBoost classifiers and SHAP summaries (step 7 output).
#: Six models on disk: {All, InsidePA, OutsidePA} x {logging, wildfire}.
#: Figures 5-6 use the four InsidePA/OutsidePA classifiers; All is not reported.
XGB_DIR = FEATURE_DIR / "xgb_dirC_v45113_pa_strat_20260512_171134"

#: 96 annual 40-band GeoTIFFs exported from GEE in step 1.
GEE_TIF_DIR = DATA_ROOT / "gee_covariate_0413"

#: province-level inside/outside loss table behind Figure 1.
PROVINCE_PA_SPLIT_CSV = (
    DATA_ROOT / "China_Forest_Loss_20260319_105829_Province_PA_Split_v2.csv"
)

# ─────────────────────────────────────────────────────────────────────
# 3. Vector inputs
# ─────────────────────────────────────────────────────────────────────
VECTOR_DIR = DATA_ROOT / "vector"

#: boundaries of the 1,028 nature reserves. Archived at Zenodo under
#: doi:10.5281/zenodo.14875797 (CC BY 4.0); download and extract there.
PA_SHP = VECTOR_DIR / "保护区.shp"

#: province / city / county administrative-division polygons, map approval number
#: GS(2024)0650 (Tianditu, Ministry of Natural Resources). Carries cartographic
#: approval conditions: not redistributed, see docs/DATA_SOURCES.md 3.1.
PROVINCE_SHP = VECTOR_DIR / "省面.shp"

#: Standard Map of China, approval number GS(2024)0650. NOT redistributed:
#: download it yourself from the Ministry of Natural Resources.
GS2024_DIR = VECTOR_DIR / "GS2024_0650"

# ─────────────────────────────────────────────────────────────────────
# 4. Google Earth Engine
# ─────────────────────────────────────────────────────────────────────
#: replace with your own Cloud project
GEE_PROJECT = "gee-forest-analysis-2025"

#: derived assets created in step 1
GEE_ZONE_ASSET     = f"projects/{GEE_PROJECT}/assets/spillover_zone14_1km"
GEE_PA_ASSET       = f"projects/{GEE_PROJECT}/assets/china_protectedGBK"
GEE_PROVINCE_ASSET = f"projects/{GEE_PROJECT}/assets/china_province_polygon"

#: the zone raster the published 2001-2024 annual exports were actually run
#: against. Step 1 mints a new timestamped asset on every run; this frozen ID
#: is what steps 2-3 read, and what reproduces the archived tables.
GEE_ZONE_ASSET_FROZEN = (
    f"projects/{GEE_PROJECT}/assets/spillover_zone14_1km_20260403_165855"
)

#: Google Drive folder prefix used for exporting the annual GeoTIFFs
GDRIVE_EXPORT_FOLDER = "GEE_covariate_tif"


# ─────────────────────────────────────────────────────────────────────
# 5. Helpers
# ─────────────────────────────────────────────────────────────────────
def require(path, what="input"):
    """Return ``path`` as a Path, raising a readable error if it is missing."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"Missing {what}: {p}\n"
            f"Edit config.py (or set PA_DATA_ROOT) so it points at your copy."
        )
    return p


def standard_map_layer(name):
    """Resolve a file inside the GS(2024)0650 standard-map folder."""
    return GS2024_DIR / name

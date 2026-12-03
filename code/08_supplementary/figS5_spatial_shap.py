# Source: D21.机器学习.ipynb, cell 98
# -*- coding: utf-8 -*-
"""
Figure 7 — Spatial SHAP Distribution of PA-Modulated Features  v5.1
=====================================================================
v5.0 → v5.1 改动说明:
  ★ 1. 修正左侧行标签 (Logging / Wildfire) 被面板遮挡的问题
        - GS_LEFT: 0.055 → 0.085  (向右推, 给左侧标签腾出更宽空间)
        - ROW_LABEL_X: 0.016 → 0.030 (标签本身也随之右移, 居中于留白带)
        ↕ 如果标签还太挤: 继续增大 GS_LEFT (每次 +0.01)
        ↕ 如果地图变太窄: 减小 GS_LEFT 往回调

  ★ 2. 减小顶部图例与面板之间的多余空白
        - GS_TOP: 0.895 → 0.935  (顶部可用区域扩大, 图例与第一行面板间距变小)
        ↕ 如果图例仍然和面板标题重叠: 降低 GS_TOP (每次 -0.01)
        ↕ 如果空白仍然太大: 继续升高 GS_TOP (每次 +0.01, 上限约 0.955)

  ★ 3. 所有可调参数均在对应位置加了 [调整说明] 注释, 方便手动微调

v4.0 → v5.0 改动 (不变, 保留说明):
  1. 地图填满 panel, 消除四周大片空白 (反推 FIG_H)
  2. 顶部图例不遮 panel 标题
  3. 南海诸岛小窗不压陆地

Companion to Figure 6 v4.3.
依赖: pandas numpy matplotlib geopandas shapely shap xgboost pyproj
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="findfont")
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
from matplotlib import gridspec
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib import cm
import xgboost as xgb
import shap

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config  # noqa: E402
import geopandas as gpd
from pyproj import Transformer

warnings.filterwarnings("ignore")


# =============================================================================
# 路径配置
# =============================================================================

V45113_DIR = str(config.XGB_DIR)

PARQUET_PATH = os.path.join(V45113_DIR, "pixel_level_features.parquet")

MODEL_PATHS = {
    ("InsidePA",  "Logging"):  os.path.join(V45113_DIR, "InsidePA",  "logging",  "model_Logging_final.json"),
    ("InsidePA",  "Wildfire"): os.path.join(V45113_DIR, "InsidePA",  "wildfire", "model_Wildfire_final.json"),
    ("OutsidePA", "Logging"):  os.path.join(V45113_DIR, "OutsidePA", "logging",  "model_Logging_final.json"),
    ("OutsidePA", "Wildfire"): os.path.join(V45113_DIR, "OutsidePA", "wildfire", "model_Wildfire_final.json"),
}

PATH_PA = str(config.PA_SHP)

GS2024_DATA_DIR = str(config.GS2024_DIR)
PROV_SHP  = os.path.join(GS2024_DATA_DIR, "省.shp")
BDRY_SHP  = os.path.join(GS2024_DATA_DIR, "海上陆地国界线.shp")

NINE_SHP_CN = os.path.join(GS2024_DATA_DIR, "九段线（独）.shp")
NINE_SHP_EN = os.path.join(GS2024_DATA_DIR, "九段线(独).shp")
NINE_SHP    = NINE_SHP_CN if os.path.exists(NINE_SHP_CN) else NINE_SHP_EN

UNDEF_SHP = os.path.join(GS2024_DATA_DIR, "未定国界.shp")

_TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
OUT_DIR = os.path.join(
    config.OUTPUT_ROOT,
    f"figure7_spatial_shap_v51_{_TIMESTAMP}"
)
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# Albers 等面积圆锥投影
# =============================================================================

ALBERS_EPSG_LIKE_WKT = (
    'PROJCS["China_Albers_Equal_Area_Conic",'
    'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
    'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],'
    'PROJECTION["Albers_Conic_Equal_Area"],'
    'PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],'
    'PARAMETER["longitude_of_center",105.0],'
    'PARAMETER["Standard_Parallel_1",25.0],PARAMETER["Standard_Parallel_2",47.0],'
    'PARAMETER["latitude_of_center",0.0],UNIT["Meter",1.0]]'
)
WGS84_CRS = "EPSG:4326"

SOUTH_CUT_LAT  = 17.0
SOUTH_CUT_LON  = 110.0
EAST_PAD_FRAC  = 0.10
MAP_MARGIN_FRAC = 0.012


# =============================================================================
# 采样配置
# =============================================================================

SAMPLE_PER_GROUP = 50_000
RNG_SEED         = 42
INSIDE_ZONES     = {1}
OUTSIDE_ZONES    = set(range(2, 14))


# =============================================================================
# 训练特征顺序 (23 列)
# =============================================================================

PIXEL_FEATURE_WHITELIST = [
    "dist_to_road_km", "dist_to_cropland_km", "travel_time_min",
    "population_lt_mean", "population_land_lt_mean", "nightlight_lt_mean",
    "lst_day_mean_lt_mean", "lst_night_mean_lt_mean", "lst_diurnal_range_lt_mean",
    "et_sum_lt_mean", "et_pet_ratio_lt_mean", "pet_sum_lt_mean", "water_deficit_lt_mean",
    "ndvi_mean_lt_mean", "evi_mean_lt_mean", "agb_mean_lt_mean", "treecover2000",
    "elevation", "slope", "aspect_cos", "aspect_sin",
]
FIXED_EFFECT_COLS      = ["province_id", "elev_bin_code"]
TRAINING_FEATURE_ORDER = PIXEL_FEATURE_WHITELIST + FIXED_EFFECT_COLS


# =============================================================================
# HIGHLIGHT_FEATURES
# =============================================================================

HIGHLIGHT_FEATURES = {
    "Logging": [
        "et_sum_lt_mean",
        "ndvi_mean_lt_mean",
        "et_pet_ratio_lt_mean",
        "lst_day_mean_lt_mean",
        "elevation",
        "travel_time_min",
    ],
    "Wildfire": [
        "pet_sum_lt_mean",
        "population_lt_mean",
        "ndvi_mean_lt_mean",
        "lst_night_mean_lt_mean",
        "dist_to_cropland_km",
        "elevation",
    ],
}

BORDERLINE_FINDING = set()


# =============================================================================
# 显示名
# =============================================================================

FEATURE_NICE = {
    "dist_to_road_km":            "Distance to road",
    "dist_to_cropland_km":        "Distance to cropland",
    "travel_time_min":            "Travel time",
    "population_lt_mean":         "Population density",
    "population_land_lt_mean":    "Population (land-masked)",
    "nightlight_lt_mean":         "Nightlight intensity",
    "lst_day_mean_lt_mean":       "LST day",
    "lst_night_mean_lt_mean":     "LST night",
    "lst_diurnal_range_lt_mean":  "LST diurnal range",
    "et_sum_lt_mean":             "Evapotranspiration sum",
    "et_pet_ratio_lt_mean":       "ET / PET ratio",
    "pet_sum_lt_mean":            "Potential ET sum",
    "water_deficit_lt_mean":      "Water deficit",
    "ndvi_mean_lt_mean":          "NDVI",
    "evi_mean_lt_mean":           "EVI",
    "agb_mean_lt_mean":           "Aboveground biomass",
    "treecover2000":              "Tree cover (2000)",
    "elevation":                  "Elevation",
    "slope":                      "Slope",
    "aspect_cos":                 "Aspect (cos)",
    "aspect_sin":                 "Aspect (sin)",
}


# =============================================================================
# 字号配置
# =============================================================================

FS_PANEL_LETTER = 30
FS_PANEL_TITLE  = 22
FS_AXIS_LABEL   = 19
FS_TICK         = 17
FS_STAT         = 16
FS_ROW_LABEL    = 28
FS_CBAR_LABEL   = 20
FS_CBAR_TICK    = 16
FS_LEGEND       = 18
FS_NEG_DAGGER   = 32
FS_SCS_TITLE    = 13


# =============================================================================
# 配色 / 地图样式
# =============================================================================

COLOR_LOG_LBL  = "#3C5488"
COLOR_FIRE_LBL = "#E64B35"

COLOR_BASEMAP    = "#F5F5F5"
COLOR_PROVINCE   = "#888888"
PROVINCE_LW      = 0.35
BOUNDARY_COLOR   = "#17202A"
BOUNDARY_LW      = 0.8
NINE_DASH_COLOR  = "#17202A"
NINE_DASH_LW     = 1.2
UNDEF_BDRY_COLOR = "#566573"
UNDEF_BDRY_LW    = 0.6
COLOR_PA_OUTLINE = "#1B5E20"
PA_OUTLINE_LW    = 0.7

GRATICULE_COLOR    = "#B0B7BF"
GRATICULE_LW       = 0.5
GRATICULE_ALPHA    = 0.55
LONLAT_LABEL_COLOR = "#1A1A1A"

SHAP_SPATIAL_COLORS = [
    "#1b6f74",
    "#5fb0af",
    "#fad4c9",
    "#e07b5f",
    "#b83a2e",
]
SHAP_OUTLIER_QUANTILE = 0.98

MARKER_INSIDE  = "o"
MARKER_OUTSIDE = "s"
STAR_POS_COLOR = "#8b0000"
STAR_NEG_COLOR = "#0e5759"

SCATTER_SIZE    = 5
SCATTER_ALPHA   = 0.75
SCATTER_EDGE_LW = 0.15
STAR_SIZE       = 340

SCS_INSET_POSITION     = [0.852, 0.013, 0.140, 0.40]
SCS_INSET_DEFAULT_XLIM = (105, 122)
SCS_INSET_DEFAULT_YLIM = (3, 24)
SCS_INSET_SHOW_TITLE   = False


# =============================================================================
# ★ v5.1 布局参数 (4 行 × 3 列)
# =============================================================================
#
# 【左侧行标签 Logging/Wildfire 的遮挡问题】
#   问题根源: GS_LEFT 太小, 留给左侧标签的空带不够宽, 标签与面板重叠。
#
#   ★ GS_LEFT: 左侧页边距 (figure 坐标, 0-1)
#     v5.0 = 0.055 → v5.1 = 0.085  (向右推 0.03, 给标签留出更宽空带)
#     [增大] → 左侧空带更宽, 标签不再被遮挡, 但地图列整体变窄
#     [减小] → 地图列更宽, 但标签可能再次被遮挡
#     建议调整步长: 0.005~0.010
#
#   ★ ROW_LABEL_X: 左侧 "Logging"/"Wildfire" 标签的 x 坐标 (figure 坐标)
#     v5.0 = 0.016 → v5.1 = 0.030  (居中于新的更宽空带内)
#     [增大] → 标签更靠近面板 (向右)
#     [减小] → 标签更靠近图边 (向左), 有被裁掉的风险
#     建议: ROW_LABEL_X ≈ GS_LEFT / 2  (经验值, 居中于空带)
#
# 【顶部图例空白过大的问题】
#   问题根源: GS_TOP = 0.895 使得图例 (LEGEND_Y=0.990) 与面板之间空带过宽。
#
#   ★ GS_TOP: gridspec 顶部边界 (figure 坐标, 0-1)
#     v5.0 = 0.895 → v5.1 = 0.935  (上移, 缩小图例与面板之间的空白)
#     [增大, 趋近 1.0] → 面板上移, 顶部空白减小, 图例与标题更近
#                        若超过约 0.955 则图例会开始压 panel 标题, 需同时降低 LEGEND_Y
#     [减小, 趋近 0] → 面板下移, 顶部空白增大
#     建议调整步长: 0.005~0.010
#
#   ★ LEGEND_Y: 图例锚点 y (figure 坐标, 顶端)
#     保持 0.990 (图例始终贴近图顶); 若想图例整体下移, 降低此值
#     [增大 → 1.0] → 图例更靠近图顶 (可能被裁)
#     [减小]        → 图例整体下移, 与面板标题更近

FIG_SIZE_W      = 19.0    # 图宽 (inch); 图高由地图纵横比自动反推

# ★ [调整左侧空带宽度] GS_LEFT: 增大 → 空带更宽 / 减小 → 地图更宽
GS_LEFT         = 0.085   # v5.0=0.055 → v5.1=0.085 (为左侧行标签腾出空间)

GS_RIGHT        = 0.905   # 右侧页边距 (给 colorbar 留位); [增大→colorbar更右/减小→更靠近地图]

# ★ [调整顶部空白] GS_TOP: 增大 → 顶部空白减小 / 减小 → 顶部空白增大
GS_TOP          = 0.925   # v5.0=0.895 → v5.1=0.935 (减小图例与面板间的多余空白)

GS_BOTTOM       = 0.038   # 底部页边距; [增大 → 底部空白增大 / 减小 → 底部更紧]
GS_WSPACE       = 0.06    # 列间距; [增大 → 面板间更宽 / 减小 → 更紧凑]
GS_HSPACE       = 0.13    # 行间距; [增大 → 行间更宽 / 减小 → 更紧凑]

# ★ [调整行标签位置] ROW_LABEL_X: 增大 → 标签右移(更靠近面板) / 减小 → 左移
ROW_LABEL_X     = 0.030   # v5.0=0.016 → v5.1=0.030 (居中于更宽的左侧空带)
                           # 经验: ROW_LABEL_X ≈ GS_LEFT / 2

CBAR_X          = 0.920   # colorbar 左缘 x; [增大 → colorbar 右移 / 减小 → 左移]
CBAR_W          = 0.015   # colorbar 宽度; [增大 → 更宽 / 减小 → 更窄]
CBAR_BLOCK_FRAC = 0.84    # colorbar 高 = driver 块高 × 此比例; [增大 → colorbar 更长]

# ★ [调整图例位置] LEGEND_Y: 增大趋近1 → 图例上移 / 减小 → 图例下移
LEGEND_Y        = 0.990   # 图例锚点 y; 若图例与 panel 标题重叠, 降低 GS_TOP 优先于降低此值


# =============================================================================
# 工具函数
# =============================================================================

def load_model(model_path):
    booster = xgb.Booster()
    booster.load_model(model_path)
    feat_names = booster.feature_names
    if feat_names is None:
        feat_names = list(TRAINING_FEATURE_ORDER)
        booster.feature_names = list(feat_names)
    return booster, list(feat_names)


def compute_shap_with_coords(model_path, df_zone, n_max, rng):
    """返回 (X_sub, shap_vals, feat_names, lon, lat) — lon/lat 为 WGS84。"""
    booster, feat_names = load_model(model_path)
    missing = [c for c in feat_names if c not in df_zone.columns]
    if missing:
        raise KeyError(f"parquet 缺少列: {missing}")
    if len(df_zone) > n_max:
        idx    = rng.choice(len(df_zone), n_max, replace=False)
        df_sub = df_zone.iloc[idx].reset_index(drop=True)
    else:
        df_sub = df_zone.reset_index(drop=True)
    X_sub     = df_sub[feat_names]
    explainer = shap.TreeExplainer(booster)
    shap_vals = explainer.shap_values(X_sub)
    if isinstance(shap_vals, np.ndarray) and shap_vals.shape[1] == X_sub.shape[1] + 1:
        shap_vals = shap_vals[:, :-1]
    lon = df_sub["longitude"].values.astype(float)
    lat = df_sub["latitude"].values.astype(float)
    print(f"    期望特征: {booster.num_features()}  实际列: {len(feat_names)}  ✓")
    return X_sub, shap_vals, feat_names, lon, lat


def safe_read_shp(path):
    if not path or not os.path.exists(path):
        print(f"  ⚠ 找不到: {path}")
        return None
    for enc in ["utf-8", "gbk"]:
        try:
            return gpd.read_file(path, encoding=enc)
        except Exception:
            continue
    try:
        return gpd.read_file(path)
    except Exception as e:
        print(f"  ⚠ 读取失败: {e}")
        return None


def to_albers(gdf):
    if gdf is None:
        return None
    if gdf.crs is None:
        gdf = gdf.set_crs(WGS84_CRS, allow_override=True)
    return gdf.to_crs(ALBERS_EPSG_LIKE_WKT)


def plot_lines_safe(gdf, ax, target_crs, color, linewidth,
                    zorder=10, linestyle="-"):
    if gdf is None or gdf.empty:
        return
    try:
        if gdf.crs is None:
            gdf = gdf.set_crs(WGS84_CRS, allow_override=True)
        gdf_proj = gdf.to_crs(target_crs) if str(gdf.crs) != str(target_crs) else gdf
        gdf_proj.plot(ax=ax, color=color, linewidth=linewidth,
                      linestyle=linestyle, zorder=zorder)
    except Exception as e:
        print(f"  ⚠ plot lines failed: {e}")


def draw_basemap(ax, china_map, bdry_gdf, nine_gdf, undef_gdf, pa_outline_geom):
    china_map.plot(ax=ax, facecolor=COLOR_BASEMAP, edgecolor=COLOR_PROVINCE,
                   linewidth=PROVINCE_LW, zorder=0)
    plot_lines_safe(bdry_gdf, ax, china_map.crs,
                    BOUNDARY_COLOR, BOUNDARY_LW, zorder=8)
    plot_lines_safe(nine_gdf, ax, china_map.crs,
                    NINE_DASH_COLOR, NINE_DASH_LW, zorder=8)
    if undef_gdf is not None:
        plot_lines_safe(undef_gdf, ax, china_map.crs,
                        UNDEF_BDRY_COLOR, UNDEF_BDRY_LW,
                        zorder=8, linestyle=(0, (4, 2)))
    if pa_outline_geom is not None:
        gpd.GeoSeries([pa_outline_geom], crs=china_map.crs).plot(
            ax=ax, facecolor="none", edgecolor=COLOR_PA_OUTLINE,
            linewidth=PA_OUTLINE_LW, zorder=4
        )


def add_graticule(ax, target_crs, extent,
                  lon_lines=(80, 90, 100, 110, 120, 130),
                  lat_lines=(20, 30, 40, 50),
                  show_lon_labels=True, show_lat_labels=True,
                  anchor_lat=None, anchor_lon=74.0, label_pad=5):
    if anchor_lat is None:
        anchor_lat = SOUTH_CUT_LAT
    tr = Transformer.from_crs(WGS84_CRS, target_crs, always_xy=True)
    xmin, xmax, ymin, ymax = extent

    lat_seq = np.linspace(SOUTH_CUT_LAT - 3, 57, 220)
    for lon in lon_lines:
        xs, ys = tr.transform([lon] * len(lat_seq), lat_seq)
        ax.plot(xs, ys, color=GRATICULE_COLOR, lw=GRATICULE_LW,
                ls="-", alpha=GRATICULE_ALPHA, zorder=1)

    lon_seq = np.linspace(71, 138, 220)
    for lat in lat_lines:
        xs, ys = tr.transform(lon_seq, [lat] * len(lon_seq))
        ax.plot(xs, ys, color=GRATICULE_COLOR, lw=GRATICULE_LW,
                ls="-", alpha=GRATICULE_ALPHA, zorder=1)

    if show_lon_labels:
        for lon in lon_lines:
            x_a, _ = tr.transform(lon, anchor_lat)
            if xmin <= x_a <= xmax:
                ax.annotate(f"{lon}°E", xy=(x_a, 0),
                            xycoords=("data", "axes fraction"),
                            xytext=(0, -label_pad), textcoords="offset points",
                            ha="center", va="top",
                            fontsize=FS_TICK, color=LONLAT_LABEL_COLOR)

    if show_lat_labels:
        for lat in lat_lines:
            _, y_a = tr.transform(anchor_lon, lat)
            if ymin <= y_a <= ymax:
                ax.annotate(f"{lat}°N", xy=(0, y_a),
                            xycoords=("axes fraction", "data"),
                            xytext=(-label_pad, 0), textcoords="offset points",
                            ha="right", va="center",
                            fontsize=FS_TICK, color=LONLAT_LABEL_COLOR)


def setup_panel_axes(ax, extent):
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(BOUNDARY_COLOR)
        sp.set_linewidth(0.8)


def _make_diverging_bins(values, n_bins=5, outlier_q=SHAP_OUTLIER_QUANTILE):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.linspace(-1, 1, n_bins + 1)
    vmax = np.quantile(np.abs(v), outlier_q)
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = float(np.max(np.abs(v)) or 1.0)
    return np.linspace(-vmax, vmax, n_bins + 1)


def draw_south_china_sea_inset(ax, china_map, bdry_gdf, nine_gdf,
                                position=None,
                                show_title=SCS_INSET_SHOW_TITLE):
    if position is None:
        position = SCS_INSET_POSITION
    ax_nh = ax.inset_axes(position)
    ax_nh.set_facecolor("white")
    china_map.plot(ax=ax_nh, facecolor=COLOR_BASEMAP, edgecolor=COLOR_PROVINCE,
                   linewidth=0.18, zorder=0)
    plot_lines_safe(bdry_gdf, ax_nh, china_map.crs,
                    BOUNDARY_COLOR, BOUNDARY_LW * 0.8, zorder=8)
    plot_lines_safe(nine_gdf, ax_nh, china_map.crs,
                    NINE_DASH_COLOR, NINE_DASH_LW, zorder=9)

    extent_set = False
    if nine_gdf is not None and not nine_gdf.empty:
        try:
            nine_proj = (nine_gdf.to_crs(china_map.crs)
                         if str(nine_gdf.crs) != str(china_map.crs) else nine_gdf)
            nb = nine_proj.total_bounds
            if not (np.isnan(nb).any() or np.isinf(nb).any()):
                nw, nh_v = nb[2] - nb[0], nb[3] - nb[1]
                ax_nh.set_xlim(nb[0] - nw * 0.05, nb[2] + nw * 0.05)
                ax_nh.set_ylim(nb[1] - nh_v * 0.05, nb[3] + nh_v * 0.05)
                extent_set = True
        except Exception:
            pass
    if not extent_set:
        tr = Transformer.from_crs(WGS84_CRS, china_map.crs, always_xy=True)
        lon0, lon1 = SCS_INSET_DEFAULT_XLIM
        lat0, lat1 = SCS_INSET_DEFAULT_YLIM
        xs, ys = tr.transform([lon0, lon1, lon0, lon1],
                              [lat0, lat0, lat1, lat1])
        ax_nh.set_xlim(min(xs), max(xs))
        ax_nh.set_ylim(min(ys), max(ys))

    ax_nh.set_aspect("equal")
    ax_nh.set_xticks([])
    ax_nh.set_yticks([])
    for s in ax_nh.spines.values():
        s.set_visible(True)
        s.set_color("#17202A")
        s.set_linewidth(0.7)

    if show_title:
        ax_nh.text(0.02, 0.97, "South China Sea",
                   transform=ax_nh.transAxes,
                   fontsize=FS_SCS_TITLE, fontweight="bold",
                   va="top", ha="left",
                   bbox=dict(boxstyle="square,pad=0.15",
                             fc="white", ec="none", alpha=0.75))
    return ax_nh


# =============================================================================
# 单 panel 绘制
# =============================================================================

def draw_spatial_shap_panel(ax, x_in, y_in, shap_in_f,
                             x_out, y_out, shap_out_f,
                             feat, shap_edges, map_extent,
                             china_map, bdry_gdf, nine_gdf, undef_gdf,
                             pa_outline_geom,
                             panel_letter=None,
                             is_borderline=False,
                             show_lon_labels=True,
                             show_lat_labels=True):
    n_bins = len(SHAP_SPATIAL_COLORS)

    if is_borderline:
        ax.set_facecolor("#F4F4F4")

    draw_basemap(ax, china_map, bdry_gdf, nine_gdf, undef_gdf, pa_outline_geom)

    add_graticule(ax, china_map.crs, map_extent,
                  show_lon_labels=show_lon_labels,
                  show_lat_labels=show_lat_labels)

    color_idx_in  = np.clip(np.digitize(shap_in_f,  shap_edges[1:-1]), 0, n_bins - 1)
    color_idx_out = np.clip(np.digitize(shap_out_f, shap_edges[1:-1]), 0, n_bins - 1)
    colors_in  = np.array([SHAP_SPATIAL_COLORS[i] for i in color_idx_in])
    colors_out = np.array([SHAP_SPATIAL_COLORS[i] for i in color_idx_out])

    if len(shap_in_f):
        order_in = np.argsort(np.abs(shap_in_f))
        ax.scatter(
            x_in[order_in], y_in[order_in], c=colors_in[order_in],
            marker=MARKER_INSIDE, s=SCATTER_SIZE, alpha=SCATTER_ALPHA,
            linewidths=SCATTER_EDGE_LW, edgecolors="white",
            rasterized=True, zorder=2,
        )
    if len(shap_out_f):
        order_out = np.argsort(np.abs(shap_out_f))
        ax.scatter(
            x_out[order_out], y_out[order_out], c=colors_out[order_out],
            marker=MARKER_OUTSIDE, s=SCATTER_SIZE, alpha=SCATTER_ALPHA,
            linewidths=SCATTER_EDGE_LW, edgecolors="white",
            rasterized=True, zorder=2,
        )

    all_x    = np.concatenate([x_in,      x_out])
    all_y    = np.concatenate([y_in,      y_out])
    all_shap = np.concatenate([shap_in_f, shap_out_f])
    finite_mask = np.isfinite(all_shap)
    if finite_mask.any():
        valid_idx = np.where(finite_mask)[0]
        i_pos = valid_idx[int(np.argmax(all_shap[finite_mask]))]
        i_neg = valid_idx[int(np.argmin(all_shap[finite_mask]))]
        ax.scatter(all_x[i_pos], all_y[i_pos],
                   marker="*", s=STAR_SIZE, color=STAR_POS_COLOR,
                   edgecolors="black", linewidths=1.0, zorder=21)
        ax.scatter(all_x[i_neg], all_y[i_neg],
                   marker="*", s=STAR_SIZE, color=STAR_NEG_COLOR,
                   edgecolors="black", linewidths=1.0, zorder=21)

    setup_panel_axes(ax, map_extent)

    nice = FEATURE_NICE.get(feat, feat)
    ax.set_title(nice, fontsize=FS_PANEL_TITLE, pad=6)

    if panel_letter:
        ax.text(0.025, 0.97, f"({panel_letter})",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=FS_PANEL_LETTER, fontweight="bold", color="black",
                zorder=20)

    mean_abs_in  = float(np.nanmean(np.abs(shap_in_f)))  if len(shap_in_f)  else np.nan
    mean_abs_out = float(np.nanmean(np.abs(shap_out_f))) if len(shap_out_f) else np.nan
    delta        = (mean_abs_out - mean_abs_in
                    if (np.isfinite(mean_abs_in) and np.isfinite(mean_abs_out))
                    else np.nan)
    stat_txt = (
        f"|SHAP|in  = {mean_abs_in:.3f}\n"
        f"|SHAP|out = {mean_abs_out:.3f}\n"
        f"Δ = {delta:+.3f}"
    )
    ax.text(0.025, 0.03, stat_txt,
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=FS_STAT, color="black",
            bbox=dict(boxstyle="round,pad=0.30",
                      facecolor="white", edgecolor="grey",
                      alpha=0.88, linewidth=0.5),
            zorder=20)

    if is_borderline:
        ax.text(0.97, 0.97, "†",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=FS_NEG_DAGGER, color="#666", fontweight="bold",
                zorder=20)

    draw_south_china_sea_inset(ax, china_map, bdry_gdf, nine_gdf)

    return mean_abs_in, mean_abs_out, delta


# =============================================================================
# 主图 (4 行 × 3 列)
# =============================================================================

def plot_figure7(shap_data, china_map, bdry_gdf, nine_gdf, undef_gdf,
                 pa_outline_geom, out_dir):

    plt.rcParams["font.family"]    = ["Arial", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"]   = 42
    plt.rcParams["ps.fonttype"]    = 42
    plt.rcParams["axes.linewidth"] = 0.8

    nrow, ncol = 4, 3

    # ── 计算 Albers 主图范围 ──
    b_full = china_map.total_bounds
    tr_cut = Transformer.from_crs(WGS84_CRS, china_map.crs, always_xy=True)
    _, y_cut = tr_cut.transform(SOUTH_CUT_LON, SOUTH_CUT_LAT)
    w_full   = b_full[2] - b_full[0]
    h_full   = b_full[3] - y_cut
    x_mrg    = w_full * MAP_MARGIN_FRAC
    y_mrg    = h_full * MAP_MARGIN_FRAC
    map_extent = (
        b_full[0] - x_mrg,
        b_full[2] + x_mrg + w_full * EAST_PAD_FRAC,
        y_cut    - y_mrg,
        b_full[3] + y_mrg,
    )
    map_w = map_extent[1] - map_extent[0]
    map_h = map_extent[3] - map_extent[2]
    map_aspect = map_w / map_h
    print(f"  Albers map_extent (m): x[{map_extent[0]:.0f}, {map_extent[1]:.0f}]  "
          f"y[{map_extent[2]:.0f}, {map_extent[3]:.0f}]")
    print(f"  map_aspect (W/H) = {map_aspect:.4f}")

    # ── 反推 FIG 高度 ──
    w_frac    = GS_RIGHT - GS_LEFT
    h_frac    = GS_TOP - GS_BOTTOM
    cell_w_in = FIG_SIZE_W * w_frac / (ncol + (ncol - 1) * GS_WSPACE)
    cell_h_in = cell_w_in / map_aspect
    fig_h     = cell_h_in * (nrow + (nrow - 1) * GS_HSPACE) / h_frac
    print(f"  每 panel ≈ {cell_w_in:.2f} × {cell_h_in:.2f} inch  "
          f"→ FIG = {FIG_SIZE_W} × {fig_h:.2f} inch")

    tr_pts = Transformer.from_crs(WGS84_CRS, china_map.crs, always_xy=True)

    fig = plt.figure(figsize=(FIG_SIZE_W, fig_h), dpi=150)
    gs  = gridspec.GridSpec(
        nrow, ncol, figure=fig,
        hspace=GS_HSPACE, wspace=GS_WSPACE,
        left=GS_LEFT, right=GS_RIGHT,
        top=GS_TOP, bottom=GS_BOTTOM,
    )

    # ── 由 gridspec 几何算出每行的 figure 坐标 ──
    ch = h_frac / (nrow + (nrow - 1) * GS_HSPACE)
    def _row_top(r): return GS_TOP - r * ch * (1 + GS_HSPACE)
    def _row_bot(r): return _row_top(r) - ch
    block_log = (_row_bot(1), _row_top(0))
    block_fir = (_row_bot(3), _row_top(2))
    print(f"  Logging 块 y[{block_log[0]:.3f}, {block_log[1]:.3f}]  "
          f"Wildfire 块 y[{block_fir[0]:.3f}, {block_fir[1]:.3f}]")

    # ── 每个 driver 一套独立 colorbar 分箱 ──
    row_edges = {}
    for driver in ["Logging", "Wildfire"]:
        all_shap = []
        for feat in HIGHLIGHT_FEATURES[driver]:
            for zone in ["InsidePA", "OutsidePA"]:
                _, shap_vals, feat_names, _, _ = shap_data[(zone, driver)]
                if feat in feat_names:
                    i_feat = feat_names.index(feat)
                    all_shap.append(shap_vals[:, i_feat])
        if all_shap:
            arr = np.concatenate(all_shap)
            row_edges[driver] = _make_diverging_bins(
                arr, n_bins=len(SHAP_SPATIAL_COLORS),
                outlier_q=SHAP_OUTLIER_QUANTILE,
            )
        else:
            row_edges[driver] = np.linspace(-0.5, 0.5, len(SHAP_SPATIAL_COLORS) + 1)
    print(f"  Logging  edges: {row_edges['Logging']}")
    print(f"  Wildfire edges: {row_edges['Wildfire']}")

    panel_letters = list("abcdefghijkl")
    stats_rows    = []

    for driver_idx, driver in enumerate(["Logging", "Wildfire"]):
        feats       = HIGHLIGHT_FEATURES[driver]
        shap_edges  = row_edges[driver]
        X_in,  shap_in,  fn_in,  lon_in,  lat_in  = shap_data[("InsidePA",  driver)]
        X_out, shap_out, fn_out, lon_out, lat_out = shap_data[("OutsidePA", driver)]

        x_in,  y_in  = tr_pts.transform(lon_in,  lat_in)
        x_out, y_out = tr_pts.transform(lon_out, lat_out)
        x_in  = np.asarray(x_in,  dtype=float)
        y_in  = np.asarray(y_in,  dtype=float)
        x_out = np.asarray(x_out, dtype=float)
        y_out = np.asarray(y_out, dtype=float)

        for i, feat in enumerate(feats):
            row = driver_idx * 2 + (i // 3)
            col = i % 3
            ax  = fig.add_subplot(gs[row, col])

            i_in  = fn_in.index(feat)  if feat in fn_in  else None
            i_out = fn_out.index(feat) if feat in fn_out else None

            if i_in is None or i_out is None:
                ax.text(0.5, 0.5, f"{feat}\n(not in model)",
                        ha="center", va="center", transform=ax.transAxes,
                        fontsize=12, color="grey")
                ax.set_axis_off()
                continue

            shap_in_f  = shap_in[:,  i_in]
            shap_out_f = shap_out[:, i_out]

            panel_idx = driver_idx * 6 + i
            letter    = panel_letters[panel_idx]
            is_border = (driver, feat) in BORDERLINE_FINDING

            print(f"    panel ({letter}) {FEATURE_NICE.get(feat, feat)}", end="", flush=True)
            t1 = time.time()

            show_lat_labels = (col == 0)
            show_lon_labels = (row == 3)

            m_in, m_out, delta = draw_spatial_shap_panel(
                ax,
                x_in, y_in, shap_in_f,
                x_out, y_out, shap_out_f,
                feat, shap_edges, map_extent,
                china_map, bdry_gdf, nine_gdf, undef_gdf,
                pa_outline_geom,
                panel_letter=letter,
                is_borderline=is_border,
                show_lon_labels=show_lon_labels,
                show_lat_labels=show_lat_labels,
            )
            print(f"  ({time.time()-t1:.1f}s)")

            stats_rows.append({
                "panel":                letter,
                "driver":               driver,
                "feature":              feat,
                "feature_nice":         FEATURE_NICE.get(feat, feat),
                "mean_abs_shap_inside": m_in,
                "mean_abs_shap_outside":m_out,
                "delta_mean_abs_shap":  delta,
                "n_inside":             len(shap_in_f),
                "n_outside":            len(shap_out_f),
                "borderline_finding":   is_border,
                "model_version":        "v4.5.11.3",
                "script_version":       "v5.1",
            })

    # ── 左侧 driver 大标签 ──
    # ★ [调整行标签位置] 若标签还与面板重叠, 减小 ROW_LABEL_X (向左) 同时增大 GS_LEFT
    fig.text(ROW_LABEL_X, (block_log[0] + block_log[1]) / 2, "Logging — Squeeze",
             rotation=90, ha="center", va="center",
             fontsize=FS_ROW_LABEL, fontweight="bold", color=COLOR_LOG_LBL)
    fig.text(ROW_LABEL_X, (block_fir[0] + block_fir[1]) / 2, "Wildfire — Expose",
             rotation=90, ha="center", va="center",
             fontsize=FS_ROW_LABEL, fontweight="bold", color=COLOR_FIRE_LBL)

    # ── Colorbar ──
    cmap_listed = ListedColormap(SHAP_SPATIAL_COLORS)
    for driver, (blk_bot, blk_top) in [("Logging",  block_log),
                                       ("Wildfire", block_fir)]:
        blk_h  = blk_top - blk_bot
        cax_h  = blk_h * CBAR_BLOCK_FRAC
        cax_y  = blk_bot + (blk_h - cax_h) / 2
        edges  = row_edges[driver]
        norm   = BoundaryNorm(edges, cmap_listed.N)
        sm     = cm.ScalarMappable(cmap=cmap_listed, norm=norm)
        sm.set_array([])
        cax = fig.add_axes([CBAR_X, cax_y, CBAR_W, cax_h])
        cb  = fig.colorbar(sm, cax=cax, ticks=edges, extend="both", spacing="uniform")
        cb.set_label(f"SHAP value (log-odds, {driver} model)",
                     fontsize=FS_CBAR_LABEL, labelpad=14,
                     rotation=270, va="bottom")
        cb.ax.set_yticklabels([f"{e:+.2f}" for e in edges], fontsize=FS_CBAR_TICK)
        cb.ax.tick_params(width=0.6, length=3.0)
        cb.outline.set_linewidth(0.5)

    # ── Legend ──
    # ★ [调整图例位置] 若图例遮挡 panel 标题, 降低 GS_TOP (每次 -0.005) 优先
    #                  若图例上方空白仍大, 升高 GS_TOP 或降低 LEGEND_Y
    legend_handles = [
        mlines.Line2D([0], [0], marker=MARKER_INSIDE, color="w",
                      markerfacecolor="#666", markersize=13,
                      markeredgecolor="white", markeredgewidth=0.5,
                      label="Inside PA pixel"),
        mlines.Line2D([0], [0], marker=MARKER_OUTSIDE, color="w",
                      markerfacecolor="#666", markersize=13,
                      markeredgecolor="white", markeredgewidth=0.5,
                      label="Outside PA pixel"),
        mlines.Line2D([0], [0], marker="*", color="w",
                      markerfacecolor=STAR_POS_COLOR, markersize=18,
                      markeredgecolor="black", markeredgewidth=0.8,
                      label="Max +SHAP"),
        mlines.Line2D([0], [0], marker="*", color="w",
                      markerfacecolor=STAR_NEG_COLOR, markersize=18,
                      markeredgecolor="black", markeredgewidth=0.8,
                      label="Max −SHAP"),
        mlines.Line2D([0], [0], color=COLOR_PA_OUTLINE, lw=1.8,
                      label="PA boundary"),
        mlines.Line2D([0], [0], color=BOUNDARY_COLOR, lw=BOUNDARY_LW * 1.6,
                      label="National border"),
        mlines.Line2D([0], [0], color=NINE_DASH_COLOR, lw=NINE_DASH_LW,
                      label="Nine-dash line"),
        mlines.Line2D([0], [0], color=COLOR_PROVINCE, lw=PROVINCE_LW * 4,
                      label="Province border"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, LEGEND_Y),
        ncol=4,
        fontsize=FS_LEGEND,
        frameon=True, framealpha=0.92, edgecolor="#999",
        handlelength=2.2, columnspacing=1.6,
    )

    out_png = os.path.join(out_dir, "Figure7_spatial_shap_v51.png")
    out_pdf = os.path.join(out_dir, "Figure7_spatial_shap_v51.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"\n  ✓ {out_png}")
    print(f"  ✓ {out_pdf}")

    return pd.DataFrame(stats_rows)


# =============================================================================
# Caption
# =============================================================================

CAPTION_TEXT = """\
Figure 7 | Spatial distribution of SHAP contributions for PA-modulated features
=================================================================================
Models : v4.5.11.3
Script : figure7_spatial_shap_v51.py

Changes from v5.0:
  1. Left row labels (Logging/Wildfire) no longer overlap the map panels.
     GS_LEFT: 0.055 → 0.085; ROW_LABEL_X: 0.016 → 0.030.
  2. Excessive whitespace above top legend reduced.
     GS_TOP: 0.895 → 0.935.
  3. All adjustable layout parameters now carry inline comments
     indicating which direction to move each value.

All v5.0 content preserved:
  Albers equal-area 1:1 projection; map fills panel with no white border;
  nine-dash-line with full-width Chinese parentheses; enlarged fonts;
  per-driver colorbar normalization; South China Sea inset.
"""


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  Figure 7 v5.1 — 修正行标签遮挡 / 减小顶部图例空白")
    print("=" * 70)
    print(f"  V45113_DIR: {V45113_DIR}")
    print(f"  OUT_DIR   : {OUT_DIR}")
    print(f"  NINE_SHP  : {NINE_SHP}")
    print()
    print(f"  ★ v5.1 改动:")
    print(f"    1) GS_LEFT={GS_LEFT} / ROW_LABEL_X={ROW_LABEL_X}")
    print(f"       → 左侧行标签不再被面板遮挡")
    print(f"    2) GS_TOP={GS_TOP}")
    print(f"       → 顶部图例与面板间多余空白减小")
    print(f"    3) 所有调整参数已在代码中加注 [调整说明]")

    if not os.path.exists(PARQUET_PATH):
        raise FileNotFoundError(f"找不到 parquet: {PARQUET_PATH}")
    for k, p in MODEL_PATHS.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"找不到模型 {k}: {p}")
    if not os.path.exists(PATH_PA):
        raise FileNotFoundError(f"找不到 PA shapefile: {PATH_PA}")

    wf = HIGHLIGHT_FEATURES["Wildfire"]
    assert "dist_to_cropland_km" in wf
    assert "nightlight_lt_mean"  not in wf
    assert "elevation"           in wf
    assert "slope"               not in wf
    for f in HIGHLIGHT_FEATURES["Logging"] + wf:
        if f not in TRAINING_FEATURE_ORDER:
            raise ValueError(f"'{f}' 不在 TRAINING_FEATURE_ORDER!")
    print(f"\n  ✓ 所有特征检查通过")
    print(f"  采样: {SAMPLE_PER_GROUP:,} per zone × driver")

    print("\n[1/5] 加载 parquet ...")
    t0 = time.time()
    df = pd.read_parquet(PARQUET_PATH)
    print(f"  {len(df):,} 行 ({time.time()-t0:.1f}s)")
    df_inside  = df[df["zone_id"].isin(INSIDE_ZONES)].copy()
    df_outside = df[df["zone_id"].isin(OUTSIDE_ZONES)].copy()
    print(f"  Inside  (zone_id == 1):       {len(df_inside):>12,}")
    print(f"  Outside (zone_id in [2,13]):  {len(df_outside):>12,}")

    print("\n[2/5] 加载 GS(2024)0650 底图 (投影到 Albers) ...")
    china_map = safe_read_shp(PROV_SHP)
    if china_map is None:
        raise RuntimeError(f"省界 shapefile 加载失败: {PROV_SHP}")
    china_map = to_albers(china_map)
    bdry_gdf  = to_albers(safe_read_shp(BDRY_SHP))
    nine_gdf  = to_albers(safe_read_shp(NINE_SHP))
    undef_gdf = to_albers(safe_read_shp(UNDEF_SHP))
    print(f"  ✓ 省界 ({len(china_map)} 个 polygon)  CRS=Albers")
    if bdry_gdf  is not None: print(f"  ✓ 国界 ({len(bdry_gdf)})")
    if nine_gdf  is not None: print(f"  ✓ 九段线 ({len(nine_gdf)})")
    if undef_gdf is not None: print(f"  ✓ 未定国界 ({len(undef_gdf)})")

    print("\n[3/5] 加载并简化 PA shapefile ...")
    t1 = time.time()
    pa_gdf = safe_read_shp(PATH_PA)
    if pa_gdf is None:
        raise RuntimeError(f"PA shapefile 加载失败: {PATH_PA}")
    if pa_gdf.crs is None:
        pa_gdf = pa_gdf.set_crs(WGS84_CRS, allow_override=True)
    if pa_gdf.crs.to_epsg() != 4326:
        pa_gdf = pa_gdf.to_crs(WGS84_CRS)
    pa_gdf["geometry"] = pa_gdf.geometry.make_valid()
    print(f"  原始: {len(pa_gdf):,} 个 polygon, union 中 ...")
    try:
        pa_union = pa_gdf.geometry.union_all()
    except Exception:
        pa_union = pa_gdf.geometry.unary_union
    pa_simplified = pa_union.simplify(tolerance=0.005, preserve_topology=True)
    pa_outline_albers = (gpd.GeoSeries([pa_simplified], crs=WGS84_CRS)
                         .to_crs(ALBERS_EPSG_LIKE_WKT).iloc[0])
    print(f"  ✓ union + simplify(tol=0.005) + to_crs(Albers)  ({time.time()-t1:.1f}s)")

    print("\n[4/5] 计算 SHAP (含 lon/lat) ...")
    rng = np.random.default_rng(RNG_SEED)
    shap_data = {}
    for (zone, driver), model_path in MODEL_PATHS.items():
        print(f"\n  {zone:<10} × {driver:<10}")
        t2 = time.time()
        df_zone = df_inside if zone == "InsidePA" else df_outside
        X_sub, shap_vals, feat_names, lon, lat = compute_shap_with_coords(
            model_path, df_zone, SAMPLE_PER_GROUP, rng
        )
        shap_data[(zone, driver)] = (X_sub, shap_vals, feat_names, lon, lat)
        print(f"    采样 {len(X_sub):,}, SHAP {time.time()-t2:.1f}s")

    print("\n[5/5] 绘图 (v5.1: 行标签修正 / 顶部空白修正) ...")
    t_plot = time.time()
    stats_df = plot_figure7(
        shap_data, china_map, bdry_gdf, nine_gdf, undef_gdf,
        pa_outline_albers, OUT_DIR
    )
    print(f"\n  绘图总耗时 {time.time()-t_plot:.1f}s")

    stats_csv = os.path.join(OUT_DIR, "figure7_stats_v51.csv")
    stats_df.to_csv(stats_csv, index=False)
    print(f"  ✓ {stats_csv}")

    print("\n  ── Stats preview ──")
    print(stats_df[["panel", "driver", "feature_nice",
                    "mean_abs_shap_inside", "mean_abs_shap_outside",
                    "delta_mean_abs_shap", "borderline_finding"]].to_string(index=False))

    caption_path = os.path.join(OUT_DIR, "figure7_caption_v51.txt")
    with open(caption_path, "w", encoding="utf-8") as f:
        f.write(CAPTION_TEXT)
    print(f"\n  ✓ {caption_path}")

    print("\n" + "=" * 70)
    print(f"  完成! v5.1 输出目录: {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
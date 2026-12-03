# -*- coding: utf-8 -*-
"""
Nature-Standard Figure — Combined (a) Buffer Zones + (b) Sample Distribution
=============================================================================
v15 修改（基于 v14）：
  ★ 1. 合并 a + b 两个图例为单一统一图例，居中放置（解决重叠）
  ★ 2. 缩小指北针（字号 22→18，箭头长度比例 0.055→0.035）
  ★ 3. 图例区高度减小（1.35→1.20，因为不再需要 title 行）

【手动微调注释】
  所有可调参数旁均有 ↑/↓ 或 增大/减小 的调整说明
=============================================================================
"""

import os
import shutil
import tempfile
import datetime
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.lines as mlines
import matplotlib.cm as cm
import matplotlib.colors as mcolors
from pyproj import Transformer

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config  # noqa: E402

warnings.filterwarnings("ignore")

# ─── 0. 路径配置 ─────────────────────────────────────────────────
PATH_PA  = str(config.PA_SHP)
OUT_DIR  = str(config.OUTPUT_ROOT / "figS6")
os.makedirs(OUT_DIR, exist_ok=True)

FEATURE_PARQUET = str(config.FEATURE_PARQUET)

GS2024_DATA_DIR = str(config.GS2024_DIR)
PROV_SHP  = os.path.join(GS2024_DATA_DIR, "省.shp")
BDRY_SHP  = os.path.join(GS2024_DATA_DIR, "海上陆地国界线.shp")
NINE_SHP  = os.path.join(GS2024_DATA_DIR, "九段线(独).shp")
UNDEF_SHP = os.path.join(GS2024_DATA_DIR, "未定国界.shp")

if not os.path.exists(NINE_SHP):
    NINE_SHP = os.path.join(GS2024_DATA_DIR, "九段线（独）.shp")


# ══════════════════════════════════════════════════════════════════
# ★★★ 字号集中配置区 ★★★
# ══════════════════════════════════════════════════════════════════
FONT_GLOBAL         = 20
FONT_AXIS_LABEL     = 24
FONT_TICK_LABEL     = 22
FONT_LEGEND         = 18
FONT_PANEL_LABEL    = 48
FONT_COLORBAR_TICK  = 18
FONT_COLORBAR_LABEL = 22
FONT_SCALE_BAR      = 18
FONT_NORTH_ARROW    = 18     # ★ v15: 22 → 18 (缩小指北针字号)
FONT_INSET_TITLE    = 16
FONT_INSET_AXIS     = 16
FONT_INSET_TICK     = 16
FONT_INSET_DIST     = 13
FONT_SCS_TITLE      = 16
FONT_LONLAT_LABEL   = 20


# ─── 1. 全局设置 ──────────────────────────────────────────────────
matplotlib.rcParams.update({
    'font.family':    'Arial',
    'font.size':      FONT_GLOBAL,
    'axes.linewidth': 1.0,
    'pdf.fonttype':   42,
    'ps.fonttype':    42,
})


# ─── 2. 投影与颜色配置 ────────────────────────────────────────────
ALBERS_WKT = (
    'PROJCS["China_Albers_Equal_Area_Conic",'
    'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
    'SPHEROID["WGS_1984",6378137.0,298.257223563]],'
    'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],'
    'PROJECTION["Albers_Conic_Equal_Area"],'
    'PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],'
    'PARAMETER["longitude_of_center",105.0],'
    'PARAMETER["Standard_Parallel_1",25.0],'
    'PARAMETER["Standard_Parallel_2",47.0],'
    'PARAMETER["latitude_of_center",0.0],UNIT["Meter",1.0]]'
)
WGS84_CRS = "EPSG:4326"

SOUTH_CUT_LAT = 3.0
SOUTH_CUT_LON = 110.0
EAST_PAD_FRAC = 0.02

COLOR_PA         = '#27AE60'
COLOR_PA_EDGE    = '#145A32'
COLOR_ZONE14     = '#E8E8E8'
COLOR_BASEMAP    = '#E8E8E8'
COLOR_PROVINCE   = '#666666'
COLOR_HU_LINE    = '#C0392B'
COLOR_INSET_BOX  = '#E74C3C'

BOUNDARY_COLOR       = "#17202A"
BOUNDARY_LW_MAIN     = 1.3
BOUNDARY_LW_INSET    = 0.9
NINE_DASH_COLOR      = "#17202A"
NINE_DASH_LW_MAIN    = 1.6
NINE_DASH_LW_INSET   = 1.3
UNDEF_BDRY_COLOR     = "#566573"
UNDEF_BDRY_LW        = 1.0
UNDEF_BDRY_LINESTYLE = (0, (4, 2))
MAP_ZORDER_BORDER    = 10

GRATICULE_COLOR  = "#B0B7BF"
GRATICULE_LW     = 0.6
GRATICULE_ALPHA  = 0.55
LONLAT_COLOR     = "#1A1A1A"

CMAP_BUFFER = cm.Blues
N_ZONES = 12
buffer_colors = [CMAP_BUFFER(0.25 + 0.70 * i / (N_ZONES - 1)) for i in range(N_ZONES)]
BUFFER_DISTANCES = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]

CRS_AEA = "+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"


# ══════════════════════════════════════════════════════════════════
# 各种小元素的位置集中配置（轴坐标 0-1）
# ══════════════════════════════════════════════════════════════════
PA_INSET_POS = [0.04, 0.04, 0.32, 0.32]
SCS_INSET_POS = [0.78, 0.02, 0.20, 0.32]
SCALE_BAR_X_FRAC = 0.42
SCALE_BAR_Y_FRAC = 0.04
NORTH_ARROW_X_FRAC = 0.92
NORTH_ARROW_Y_FRAC = 0.92


# ─── 3. 工具函数 ─────────────────────────────────────────────────
def safe_read_shp_native(src_shp, fallback_crs=WGS84_CRS):
    if not src_shp or not os.path.exists(src_shp):
        return None
    for enc in ["utf-8", "gbk"]:
        try:
            return gpd.read_file(src_shp, encoding=enc)
        except Exception:
            continue
    try:
        tmpdir = tempfile.mkdtemp(prefix="shp_safe_")
        base_src = os.path.splitext(src_shp)[0]
        base_name = "tmp_data"
        for ext in [".shp", ".dbf", ".shx", ".cpg", ".sbn", ".sbx"]:
            f = base_src + ext
            if os.path.exists(f):
                shutil.copy(f, os.path.join(tmpdir, base_name + ext))
        gdf = gpd.read_file(os.path.join(tmpdir, base_name + ".shp"), encoding="gbk")
        gdf.set_crs(fallback_crs, inplace=True, allow_override=True)
        return gdf
    except Exception as e:
        print(f"读取失败: {e}")
        return None
    finally:
        if 'tmpdir' in locals() and os.path.exists(tmpdir):
            shutil.rmtree(tmpdir, ignore_errors=True)


def to_albers(gdf):
    if gdf is None:
        return None
    if gdf.crs is None:
        gdf = gdf.set_crs(WGS84_CRS, allow_override=True)
    return gdf.to_crs(ALBERS_WKT)


def plot_lines_safe(gdf, ax, target_crs, color, linewidth, zorder=10, linestyle="-"):
    if gdf is None or gdf.empty:
        return False
    try:
        gdf_proj = gdf.to_crs(target_crs) if (gdf.crs is not None and str(gdf.crs) != str(target_crs)) else gdf
        gdf_proj.plot(ax=ax, color=color, linewidth=linewidth, linestyle=linestyle, zorder=zorder)
        return True
    except Exception:
        return False


def compute_map_extent(china_map_alb):
    b = china_map_alb.total_bounds
    tr = Transformer.from_crs(WGS84_CRS, ALBERS_WKT, always_xy=True)
    _, y_cut = tr.transform(SOUTH_CUT_LON, SOUTH_CUT_LAT)
    w = b[2] - b[0]
    h = b[3] - y_cut
    mrg = 0.010
    return (
        b[0] - w * mrg,
        b[2] + w * mrg + w * EAST_PAD_FRAC,
        y_cut - h * mrg,
        b[3] + h * mrg,
    )


def add_graticule_and_labels(ax, crs, extent,
                              lon_lines=(80, 90, 100, 110, 120, 130),
                              lat_lines=(10, 20, 30, 40, 50),
                              show_lon=True, show_lat=True, label_pad=8):
    tr = Transformer.from_crs(WGS84_CRS, crs, always_xy=True)
    xmin, xmax, ymin, ymax = extent

    lat_seq = np.linspace(SOUTH_CUT_LAT - 2, 57, 200)
    for lon in lon_lines:
        xs, ys = tr.transform([lon] * len(lat_seq), lat_seq)
        ax.plot(xs, ys, color=GRATICULE_COLOR, lw=GRATICULE_LW,
                alpha=GRATICULE_ALPHA, zorder=1)

    lon_seq = np.linspace(70, 140, 200)
    for lat in lat_lines:
        xs, ys = tr.transform(lon_seq, [lat] * len(lon_seq))
        ax.plot(xs, ys, color=GRATICULE_COLOR, lw=GRATICULE_LW,
                alpha=GRATICULE_ALPHA, zorder=1)

    if show_lon:
        anchor_lat = SOUTH_CUT_LAT
        for lon in lon_lines:
            x_a, _ = tr.transform(lon, anchor_lat)
            if xmin <= x_a <= xmax:
                ax.annotate(f"{lon}°E", xy=(x_a, 0),
                            xycoords=("data", "axes fraction"),
                            xytext=(0, -label_pad), textcoords="offset points",
                            ha="center", va="top",
                            fontsize=FONT_LONLAT_LABEL, color=LONLAT_COLOR)

    if show_lat:
        anchor_lon = 74.0
        for lat in lat_lines:
            _, y_a = tr.transform(anchor_lon, lat)
            if ymin <= y_a <= ymax:
                ax.annotate(f"{lat}°N", xy=(0, y_a),
                            xycoords=("axes fraction", "data"),
                            xytext=(-label_pad, 0), textcoords="offset points",
                            ha="right", va="center",
                            fontsize=FONT_LONLAT_LABEL, color=LONLAT_COLOR)


def setup_map_axes(ax, extent):
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(BOUNDARY_COLOR)
        sp.set_linewidth(1.5)


def draw_boundaries(ax, china_map, bdry_gdf, nine_gdf, undef_gdf,
                    bdry_lw=BOUNDARY_LW_MAIN, nine_lw=NINE_DASH_LW_MAIN):
    plot_lines_safe(bdry_gdf,  ax, china_map.crs, color=BOUNDARY_COLOR,
                    linewidth=bdry_lw, zorder=MAP_ZORDER_BORDER)
    plot_lines_safe(nine_gdf,  ax, china_map.crs, color=NINE_DASH_COLOR,
                    linewidth=nine_lw, zorder=MAP_ZORDER_BORDER)
    if undef_gdf is not None:
        plot_lines_safe(undef_gdf, ax, china_map.crs, color=UNDEF_BDRY_COLOR,
                        linewidth=UNDEF_BDRY_LW, zorder=MAP_ZORDER_BORDER,
                        linestyle=UNDEF_BDRY_LINESTYLE)


def draw_hu_line(ax, china_map_crs):
    tr = Transformer.from_crs(WGS84_CRS, china_map_crs, always_xy=True)
    lons = np.linspace(98.50, 127.48, 80)
    lats = np.linspace(25.02, 50.24, 80)
    xs, ys = tr.transform(lons, lats)
    ax.plot(xs, ys, color=COLOR_HU_LINE, linewidth=1.8,
            linestyle=(0, (6, 3)), zorder=5)


def add_scale_bar_albers(ax, china_map_crs, extent, length_km=500):
    xmin, xmax, ymin, ymax = extent
    w_map = xmax - xmin
    h_map = ymax - ymin

    x0 = xmin + w_map * SCALE_BAR_X_FRAC
    y0 = ymin + h_map * SCALE_BAR_Y_FRAC
    bar_len = length_km * 1000
    bar_h   = h_map * 0.011

    ax.add_patch(mpatches.FancyBboxPatch(
        (x0 - bar_len * 0.05, y0 - bar_h * 0.8),
        bar_len * 1.1, bar_h * 3.5,
        boxstyle="square,pad=0", linewidth=0, facecolor='white',
        alpha=0.80, zorder=8))

    ax.add_patch(mpatches.Rectangle(
        (x0, y0), bar_len, bar_h,
        linewidth=0.7, edgecolor='black', facecolor='black', zorder=9))

    ax.text(x0, y0 + bar_h * 1.5, '0',
            ha='center', va='bottom', fontsize=FONT_SCALE_BAR,
            fontweight='bold', zorder=10)
    ax.text(x0 + bar_len, y0 + bar_h * 1.5, f'{length_km} km',
            ha='center', va='bottom', fontsize=FONT_SCALE_BAR,
            fontweight='bold', zorder=10)


def add_north_arrow_albers(ax, extent):
    """
    指北针。
    ★ v15: 缩小尺寸
      - dy 比例:        0.055 → 0.035  [增大→箭头更长]
      - mutation_scale: 20    → 14     [增大→箭头头更大]
      - lw:             1.6   → 1.2    [增大→箭杆更粗]
      - FONT_NORTH_ARROW: 22  → 18     (在字号配置区调整)
    """
    xmin, xmax, ymin, ymax = extent
    w_map = xmax - xmin
    h_map = ymax - ymin
    x = xmin + w_map * NORTH_ARROW_X_FRAC
    y = ymin + h_map * NORTH_ARROW_Y_FRAC
    dy = h_map * 0.035   # ★ v15: 0.055 → 0.035 [增大→更长]

    ax.annotate('', xy=(x, y + dy), xytext=(x, y),
                arrowprops=dict(arrowstyle='->', color='black',
                                lw=1.2,             # ★ v15: 1.6 → 1.2
                                mutation_scale=14), # ★ v15: 20 → 14
                zorder=10)
    ax.text(x, y + dy + h_map * 0.010, 'N', ha='center', va='bottom',
            fontsize=FONT_NORTH_ARROW, fontweight='bold', zorder=10)


def draw_south_china_sea_inset(ax, china_map, bdry_gdf, nine_gdf, position=None):
    if position is None:
        position = SCS_INSET_POS

    ax_nh = ax.inset_axes(position)
    ax_nh.set_facecolor("white")
    china_map.plot(ax=ax_nh, facecolor=COLOR_BASEMAP, edgecolor=COLOR_PROVINCE,
                   linewidth=0.22, zorder=0)
    plot_lines_safe(bdry_gdf, ax_nh, china_map.crs, color=BOUNDARY_COLOR,
                    linewidth=BOUNDARY_LW_INSET, zorder=MAP_ZORDER_BORDER)
    plot_lines_safe(nine_gdf, ax_nh, china_map.crs, color=NINE_DASH_COLOR,
                    linewidth=NINE_DASH_LW_INSET, zorder=MAP_ZORDER_BORDER)

    extent_set = False
    if nine_gdf is not None and not nine_gdf.empty:
        try:
            nine_proj = nine_gdf.to_crs(china_map.crs)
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
        xs, ys = tr.transform([105, 122, 105, 122], [3, 3, 24, 24])
        ax_nh.set_xlim(min(xs), max(xs))
        ax_nh.set_ylim(min(ys), max(ys))

    ax_nh.set_aspect("equal")
    ax_nh.set_xticks([]); ax_nh.set_yticks([])
    for s in ax_nh.spines.values():
        s.set_visible(True)
        s.set_color(BOUNDARY_COLOR)
        s.set_linewidth(1.0)
    ax_nh.text(0.04, 0.97, "South\nChina Sea",
               transform=ax_nh.transAxes, fontsize=FONT_SCS_TITLE,
               fontweight='bold', va='top', ha='left',
               bbox=dict(boxstyle="square,pad=0.20", fc="white", ec="none", alpha=0.85))
    return ax_nh


def add_pa_zoom_inset(ax, china_map, inset_pa, inset_rings,
                       ins_xlim, ins_ylim, inset_cx, inset_cy,
                       buffer_colors, position=None):
    if position is None:
        position = PA_INSET_POS

    tr_ins = Transformer.from_crs(WGS84_CRS, china_map.crs, always_xy=True)
    x_ins_corners, y_ins_corners = tr_ins.transform(
        [ins_xlim[0], ins_xlim[1], ins_xlim[0], ins_xlim[1]],
        [ins_ylim[0], ins_ylim[0], ins_ylim[1], ins_ylim[1]])
    ins_xmin_a, ins_xmax_a = min(x_ins_corners), max(x_ins_corners)
    ins_ymin_a, ins_ymax_a = min(y_ins_corners), max(y_ins_corners)

    loc_rect = mpatches.FancyBboxPatch(
        (ins_xmin_a, ins_ymin_a),
        ins_xmax_a - ins_xmin_a, ins_ymax_a - ins_ymin_a,
        boxstyle="square,pad=0", linewidth=1.5, edgecolor=COLOR_INSET_BOX,
        facecolor='none', zorder=7)
    ax.add_patch(loc_rect)

    ins_cx_a, ins_cy_a = tr_ins.transform(inset_cx, inset_cy)
    ax.annotate('',
                xy=(position[0] + position[2] / 2,
                    position[1] + position[3]),
                xycoords='axes fraction',
                xytext=(ins_cx_a, ins_cy_a - (ins_ymax_a - ins_ymin_a) * 0.5),
                textcoords='data',
                arrowprops=dict(arrowstyle="->", color=COLOR_INSET_BOX,
                                lw=1.8, ls='--',
                                mutation_scale=22,
                                connectionstyle="arc3,rad=-0.2"),
                zorder=8)

    axins = ax.inset_axes(position)
    axins.set_facecolor('white')
    china_map.plot(ax=axins, facecolor=COLOR_ZONE14, edgecolor='none', zorder=0)
    for i, ring_gdf in enumerate(inset_rings):
        ring_gdf.to_crs(china_map.crs).plot(ax=axins, color=buffer_colors[i],
                                             zorder=1 + i, alpha=0.92)
    inset_pa.to_crs(china_map.crs).plot(ax=axins, color=COLOR_PA,
                                         alpha=0.95, zorder=14)
    inset_pa.to_crs(china_map.crs).plot(ax=axins, facecolor='none',
                                         edgecolor=COLOR_PA_EDGE,
                                         linewidth=1.0, zorder=15)
    axins.set_xlim(ins_xmin_a, ins_xmax_a)
    axins.set_ylim(ins_ymin_a, ins_ymax_a)
    axins.set_aspect("equal")
    axins.set_xticks([]); axins.set_yticks([])
    axins.set_title('5-km distance rings\n(0–60 km from PA boundary)',
                    fontsize=FONT_INSET_TITLE, pad=6, color='#333333')
    for spine in axins.spines.values():
        spine.set_linewidth(1.2)
        spine.set_edgecolor(COLOR_INSET_BOX)

    for dist_km, label_str in [(20, '20 km'), (40, '40 km'), (60, '60 km')]:
        d_m = dist_km * 1000
        tx = ins_cx_a + d_m * np.cos(np.radians(45))
        ty = ins_cy_a + d_m * np.sin(np.radians(45))
        axins.text(tx, ty, label_str, fontsize=FONT_INSET_DIST, color='white',
                   fontweight='bold', ha='center', va='center', zorder=20)

    return axins


# ─── 4. 读取底图并投影到 Albers ──────────────────────────────────
print("🗺️ 加载 GS(2024)0650 审图号标准底图并投影至 Albers ...")
china_map_wgs = safe_read_shp_native(PROV_SHP)
bdry_gdf_wgs  = safe_read_shp_native(BDRY_SHP)
nine_gdf_wgs  = safe_read_shp_native(NINE_SHP)
undef_gdf_wgs = safe_read_shp_native(UNDEF_SHP)

if china_map_wgs.crs is None or china_map_wgs.crs.to_epsg() != 4326:
    china_map_wgs = china_map_wgs.to_crs(WGS84_CRS)

china_map = to_albers(china_map_wgs)
bdry_gdf  = to_albers(bdry_gdf_wgs)
nine_gdf  = to_albers(nine_gdf_wgs)
undef_gdf = to_albers(undef_gdf_wgs)

MAP_EXTENT = compute_map_extent(china_map)
print(f"  Albers map_extent: x[{MAP_EXTENT[0]:.0f}, {MAP_EXTENT[1]:.0f}]  "
      f"y[{MAP_EXTENT[2]:.0f}, {MAP_EXTENT[3]:.0f}]")

MAP_W = MAP_EXTENT[1] - MAP_EXTENT[0]
MAP_H = MAP_EXTENT[3] - MAP_EXTENT[2]
MAP_ASPECT = MAP_W / MAP_H
print(f"  map_aspect (W/H) = {MAP_ASPECT:.4f}")


# ─── 5. 读取散点数据 ─────────────────────────────────────────────
print("\n📂 读取 Parquet 散点数据 (Panel b) ...")
try:
    df = pd.read_parquet(FEATURE_PARQUET, engine='pyarrow',
                         columns=['longitude', 'latitude', 'zone_id'])
    print(f"✅ Loaded {len(df):,} rows")
except Exception as e:
    print(f"⚠️ Parquet 加载失败，生成虚拟数据: {e}")
    df = pd.DataFrame({
        'longitude': np.random.uniform(80, 120, 1000),
        'latitude':  np.random.uniform(20, 45, 1000),
        'zone_id':   np.random.choice([1, 5, 14], 1000)
    })

df_inside  = df[df['zone_id'] == 1]
df_buffer  = df[(df['zone_id'] >= 2) & (df['zone_id'] <= 13)]
df_outside = df[df['zone_id'] == 14]
n_inside, n_buffer, n_outside = len(df_inside), len(df_buffer), len(df_outside)
# [audit 2026-10-30] legend reports unique 1-km pixels; rows are pixel-years
n_inside_px = df_inside[['longitude', 'latitude']].drop_duplicates().shape[0]
n_buffer_px = df_buffer[['longitude', 'latitude']].drop_duplicates().shape[0]
print(f'unique pixels: inside {n_inside_px:,}  buffer {n_buffer_px:,}')

ENABLE_SAMPLING = True
SAMPLE_PER_ZONE = 500_000
if ENABLE_SAMPLING:
    df_inside  = df_inside.sample(min(n_inside,  SAMPLE_PER_ZONE), random_state=42)
    df_buffer  = df_buffer.sample(min(n_buffer,  SAMPLE_PER_ZONE), random_state=42)
    df_outside = df_outside.sample(min(n_outside, SAMPLE_PER_ZONE), random_state=42)

tr_pts = Transformer.from_crs(WGS84_CRS, ALBERS_WKT, always_xy=True)

def df_to_albers(df_sub):
    xs, ys = tr_pts.transform(df_sub['longitude'].values, df_sub['latitude'].values)
    return np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)

x_in,  y_in  = df_to_albers(df_inside)
x_buf, y_buf = df_to_albers(df_buffer)
x_out, y_out = df_to_albers(df_outside)
zone_buf = df_buffer['zone_id'].values


# ─── 6. 保护区数据 ───────────────────────────────────────────────
print("\n🛡️ 加载保护区数据 (Panel a) ...")
pa_gdf = gpd.read_file(PATH_PA)
pa_gdf = pa_gdf.to_crs(epsg=4326)
pa_gdf['geometry'] = pa_gdf.geometry.make_valid()

try:
    china_union_wgs = china_map_wgs.union_all()
except Exception:
    china_union_wgs = china_map_wgs.unary_union

print("计算矢量缓冲区 (12 级) ...")
pa_aea = pa_gdf.to_crs(CRS_AEA)

buffer_rings = []
for i in range(len(BUFFER_DISTANCES) - 1):
    lo = BUFFER_DISTANCES[i]   * 1000
    hi = BUFFER_DISTANCES[i+1] * 1000
    buf_out = pa_aea.buffer(hi).union_all()
    buf_in  = pa_aea.buffer(lo).union_all()
    ring    = buf_out.difference(buf_in)
    gdf_ring = gpd.GeoDataFrame(geometry=[ring], crs=CRS_AEA)
    gdf_ring['zone_id'] = i + 2
    gdf_ring['dist_km'] = BUFFER_DISTANCES[i]
    buffer_rings.append(gdf_ring)
    print(f"   Zone {i+2}: {BUFFER_DISTANCES[i]}–{BUFFER_DISTANCES[i+1]} km ✓")

buffers_aea   = gpd.GeoDataFrame(gpd.pd.concat(buffer_rings, ignore_index=True), crs=CRS_AEA)
buffers_wgs84 = buffers_aea.to_crs(epsg=4326)
pa_wgs84      = pa_aea.to_crs(epsg=4326)
buffers_clipped = gpd.clip(buffers_wgs84, china_union_wgs)
pa_clipped      = gpd.clip(pa_wgs84, china_union_wgs)

buffers_alb = to_albers(buffers_clipped)
pa_alb      = to_albers(pa_clipped)


# ─── 7. 插图 PA ──────────────────────────────────────────────────
print("提取插图用代表性 PA ...")
pa_wgs84_copy = pa_wgs84.copy()
pa_wgs84_copy['cx'] = pa_wgs84_copy.geometry.centroid.x
pa_wgs84_copy['cy'] = pa_wgs84_copy.geometry.centroid.y
pa_aea['area_km2'] = pa_aea.geometry.area / 1e6

cand_mask  = (pa_wgs84_copy['cx'].between(110, 120) & pa_wgs84_copy['cy'].between(25, 30))
candidates = pa_wgs84_copy[cand_mask].copy()
candidates['area_km2'] = pa_aea.loc[cand_mask, 'area_km2'].values
med_area_cand = candidates[candidates['area_km2'].between(300, 3000)]
if len(med_area_cand) == 0:
    med_area_cand = candidates
if len(med_area_cand) == 0:
    inset_pa = pa_wgs84_copy.loc[[pa_aea['area_km2'].idxmax()]]
else:
    median_a = med_area_cand['area_km2'].median()
    best_idx = (med_area_cand['area_km2'] - median_a).abs().idxmin()
    inset_pa = pa_wgs84_copy.loc[[best_idx]]

inset_cx = float(inset_pa.geometry.centroid.iloc[0].x)
inset_cy = float(inset_pa.geometry.centroid.iloc[0].y)

print("计算插图 PA 的精细缓冲环 ...")
inset_pa_aea = inset_pa.to_crs(CRS_AEA)
inset_rings  = []
for i in range(len(BUFFER_DISTANCES) - 1):
    lo = BUFFER_DISTANCES[i]   * 1000
    hi = BUFFER_DISTANCES[i+1] * 1000
    ring_geom = (inset_pa_aea.geometry.buffer(hi).union_all()
                 .difference(inset_pa_aea.geometry.buffer(lo).union_all()))
    ring_gdf = gpd.GeoDataFrame(geometry=[ring_geom], crs=CRS_AEA).to_crs(epsg=4326)
    inset_rings.append(ring_gdf)

MARGIN_KM  = 70
margin_lat = MARGIN_KM / 111.0
margin_lon = MARGIN_KM / (111.0 * np.cos(np.radians(inset_cy)))
ins_xlim   = [inset_cx - margin_lon, inset_cx + margin_lon]
ins_ylim   = [inset_cy - margin_lat, inset_cy + margin_lat]


# ══════════════════════════════════════════════════════════════════
# 8. 主图绘制
# ══════════════════════════════════════════════════════════════════
print("\n🎨 开始排版组合图（v15: 单一图例 + 小指北针）...")

# ── 图幅尺寸设计 ──────────────────────────────────────────────────
PANEL_W_IN = 8.8    # 单个 panel 宽度 [增大→地图更宽]
PANEL_GAP  = 0.5    # 两 panel 间距 [增大→更宽]
FIG_W      = PANEL_W_IN * 2 + PANEL_GAP + 1.2

PANEL_H_IN = PANEL_W_IN / MAP_ASPECT

# ── 底部布局 ──
MARGIN_B          = 0.25
CBAR_LABEL_PAD    = 0.55
CBAR_H_IN         = 0.30
LEG_TO_CBAR_GAP   = 0.30
# ★ v15: 单一图例少了 title 行，区域高度可减小
LEG_AREA_H_IN     = 1.20   # v14: 1.35 [增大→图例区更高]
PANEL_TO_LEG_GAP  = 0.75
MARGIN_T          = 0.40

FIG_H = (MARGIN_T + PANEL_H_IN + PANEL_TO_LEG_GAP + LEG_AREA_H_IN
         + LEG_TO_CBAR_GAP + CBAR_H_IN + CBAR_LABEL_PAD + MARGIN_B)

print(f"  panel = {PANEL_W_IN:.2f} × {PANEL_H_IN:.2f} inch")
print(f"  figure = {FIG_W:.2f} × {FIG_H:.2f} inch")

cbar_b_in   = MARGIN_B + CBAR_LABEL_PAD
leg_b_in    = cbar_b_in + CBAR_H_IN + LEG_TO_CBAR_GAP
panels_b_in = leg_b_in + LEG_AREA_H_IN + PANEL_TO_LEG_GAP

fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=200)
fig.patch.set_facecolor('white')

def to_fig(x_in, y_in):
    return x_in / FIG_W, y_in / FIG_H

# Panel (a)
LEFT_A = 0.55
fa_l, fa_b = to_fig(LEFT_A, panels_b_in)
fa_w, fa_h = to_fig(PANEL_W_IN, PANEL_H_IN)
ax_a = fig.add_axes([fa_l, fa_b, fa_w, fa_h])

# Panel (b)
LEFT_B = LEFT_A + PANEL_W_IN + PANEL_GAP
fb_l, fb_b = to_fig(LEFT_B, panels_b_in)
ax_b = fig.add_axes([fb_l, fb_b, fa_w, fa_h])


# ══════════════════════════════════════════════════════════════════
# Panel (a) — 缓冲区地图
# ══════════════════════════════════════════════════════════════════
china_map.plot(ax=ax_a, facecolor=COLOR_ZONE14, edgecolor=COLOR_PROVINCE,
               linewidth=0.30, zorder=0)

for _, row in buffers_alb.iterrows():
    zone_idx = int(row['zone_id']) - 2
    color = buffer_colors[zone_idx]
    gdf_single = gpd.GeoDataFrame(geometry=[row.geometry], crs=china_map.crs)
    gdf_single.plot(ax=ax_a, color=color, zorder=1, alpha=0.85)

pa_alb.plot(ax=ax_a, color=COLOR_PA, alpha=0.92, zorder=2)
pa_alb.plot(ax=ax_a, facecolor='none', edgecolor=COLOR_PA_EDGE,
            linewidth=0.25, zorder=3)

draw_boundaries(ax_a, china_map, bdry_gdf, nine_gdf, undef_gdf)
draw_hu_line(ax_a, china_map.crs)
add_graticule_and_labels(ax_a, china_map.crs, MAP_EXTENT)
setup_map_axes(ax_a, MAP_EXTENT)
add_scale_bar_albers(ax_a, china_map.crs, MAP_EXTENT, length_km=500)
add_north_arrow_albers(ax_a, MAP_EXTENT)

draw_south_china_sea_inset(ax_a, china_map, bdry_gdf, nine_gdf)

add_pa_zoom_inset(ax_a, china_map, inset_pa, inset_rings,
                  ins_xlim, ins_ylim, inset_cx, inset_cy, buffer_colors)

ax_a.text(0.02, 0.98, '(a)', transform=ax_a.transAxes,
          fontsize=FONT_PANEL_LABEL, fontweight='bold', va='top', ha='left')


# ══════════════════════════════════════════════════════════════════
# Panel (b) — 散点样本分布
# ══════════════════════════════════════════════════════════════════
china_map.plot(ax=ax_b, color=COLOR_BASEMAP, edgecolor=COLOR_PROVINCE,
               linewidth=0.30, zorder=0)

PT_SIZE = 0.08
ALPHA   = 0.65
if n_outside > 0:
    ax_b.scatter(x_out, y_out, c='#CCCCCC', s=PT_SIZE, alpha=ALPHA,
                 linewidths=0, rasterized=True, zorder=1)
if n_buffer > 0:
    norm_buffer = mcolors.Normalize(vmin=2, vmax=13)
    ax_b.scatter(x_buf, y_buf, c=zone_buf, cmap=CMAP_BUFFER, norm=norm_buffer,
                 s=PT_SIZE, alpha=ALPHA, linewidths=0, rasterized=True, zorder=2)
if n_inside > 0:
    ax_b.scatter(x_in, y_in, c=COLOR_PA, s=0.12, alpha=0.8,
                 linewidths=0, rasterized=True, zorder=3)

draw_boundaries(ax_b, china_map, bdry_gdf, nine_gdf, undef_gdf)
draw_hu_line(ax_b, china_map.crs)
add_graticule_and_labels(ax_b, china_map.crs, MAP_EXTENT, show_lat=False)
setup_map_axes(ax_b, MAP_EXTENT)
add_scale_bar_albers(ax_b, china_map.crs, MAP_EXTENT, length_km=500)
add_north_arrow_albers(ax_b, MAP_EXTENT)

draw_south_china_sea_inset(ax_b, china_map, bdry_gdf, nine_gdf)

add_pa_zoom_inset(ax_b, china_map, inset_pa, inset_rings,
                  ins_xlim, ins_ylim, inset_cx, inset_cy, buffer_colors)

ax_b.text(0.02, 0.98, '(b)', transform=ax_b.transAxes,
          fontsize=FONT_PANEL_LABEL, fontweight='bold', va='top', ha='left')


# ══════════════════════════════════════════════════════════════════
# ★ v15: 单一统一图例，居中放置在色条上方
# ══════════════════════════════════════════════════════════════════
# 内容采用 b 图原本的 5 项（含样本数 n），代表两个 panel 通用的元素
# 布局: 2 行 × 3 列（第二行只有 2 项）
# ── 位置/样式微调 ──
#   bbox_to_anchor: x 增大→右移；y 增大→上移
#   ncol:           3 (3+2 两行) / 5 (一行) / 2 (3 行)，按需切换
#   columnspacing:  增大→列间距更宽
#   handlelength:   增大→图例符号更长

rep_blue = CMAP_BUFFER(0.6)

pa_p      = mpatches.Patch(color=COLOR_PA,
                            label=f'Inside PA (n = {n_inside_px:,} pixels)')
buf_p     = mpatches.Patch(color=rep_blue,
                            label=f'Buffer 0–60 km (n = {n_buffer_px:,} pixels)')
base_p    = mpatches.Patch(color=COLOR_BASEMAP,
                            label='Outside >60 km (Zone 14)')
nine_l    = mlines.Line2D([], [], color=NINE_DASH_COLOR,
                           linewidth=NINE_DASH_LW_MAIN,
                           label='Nine-dash line')
hu_l      = mlines.Line2D([], [], color=COLOR_HU_LINE, linewidth=1.8,
                           linestyle=(0, (6, 3)),
                           label='Hu Huanyong Line')

# 居中位置：以整张图水平中点 + 图例区垂直中点
unified_x_center_fig = (LEFT_A + PANEL_W_IN + PANEL_GAP / 2) / FIG_W
leg_y_center_fig     = (leg_b_in + LEG_AREA_H_IN / 2) / FIG_H

fig.legend(
    handles=[pa_p, buf_p, base_p, nine_l, hu_l],
    loc='center',
    bbox_to_anchor=(unified_x_center_fig, leg_y_center_fig),
    ncol=3,                # ★ v15: 3 列 × 2 行（3+2）
    fontsize=FONT_LEGEND,
    frameon=True, framealpha=0.92, edgecolor='#888',
    handlelength=2.2,      # [增大→图例符号更长]
    borderpad=1.0,         # [增大→框内 padding 更大]
    labelspacing=0.7,      # [增大→行间距更大]
    columnspacing=2.5,     # [增大→列间距更宽]
)


# ══════════════════════════════════════════════════════════════════
# 横向色条（最底部）
# ══════════════════════════════════════════════════════════════════
cbar_w_in = PANEL_W_IN * 2 + PANEL_GAP
cbar_l_in = LEFT_A

cbar_l_fig = cbar_l_in / FIG_W
cbar_b_fig = cbar_b_in / FIG_H
cbar_w_fig = cbar_w_in / FIG_W
cbar_h_fig = CBAR_H_IN / FIG_H

cax = fig.add_axes([cbar_l_fig, cbar_b_fig, cbar_w_fig, cbar_h_fig])

norm_cb = mcolors.BoundaryNorm(BUFFER_DISTANCES, ncolors=CMAP_BUFFER.N)
sm      = cm.ScalarMappable(cmap=CMAP_BUFFER, norm=norm_cb)
sm.set_array([])
cb = fig.colorbar(sm, cax=cax, boundaries=BUFFER_DISTANCES,
                  ticks=BUFFER_DISTANCES, spacing='uniform',
                  extend='neither', orientation='horizontal')

cb.ax.set_xticklabels([str(b) for b in BUFFER_DISTANCES],
                      fontsize=FONT_COLORBAR_TICK)

cb.set_label(
    'Distance to PA boundary (km)',
    fontsize=FONT_COLORBAR_LABEL,
    labelpad=12,
)

cb.outline.set_linewidth(0.8)
cb.ax.tick_params(width=0.8, length=5, direction='out')


# ─── 9. 导出 ─────────────────────────────────────────────────────
run_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
base   = os.path.join(OUT_DIR, f"FigS6_study_area_v16_pixels_{run_ts}")

plt.savefig(base + ".pdf",  dpi=600, bbox_inches='tight', format='pdf')
plt.savefig(base + ".tiff", dpi=400, bbox_inches='tight', format='tiff',
            pil_kwargs={"compression": "tiff_lzw"})
plt.savefig(base + ".png",  dpi=400, bbox_inches='tight', format='png')

print(f"\n✅ 组合图导出完成:\n -> {OUT_DIR}")
plt.show()
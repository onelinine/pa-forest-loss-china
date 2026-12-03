"""Rebuild the provincial PA/non-PA forest-loss figures.

Outputs (all written into ONE timestamped folder created at run time)
--------------------------------------------------------------------
<output-root>/Figure_PA_Loss_<YYYYmmdd_HHMMSS>/
    Figure_PA_Loss_Revised_Maps.{svg,pdf,png,tiff}
    Figure_PA_Loss_Revised_Comparisons.{svg,pdf,png,tiff}
    run_metadata.json
    source_data/province_pa_nonpa_metrics.csv
    source_data/national_driver_absolute_and_relative_metrics.csv
    source_data/<copy of the input CSV>

The default <output-root> is the folder containing the input CSV, so nothing
depends on __file__ or on the notebook's current working directory.

The script reports descriptive spatial patterns only. It does not estimate a
causal effect of protected-area designation.
"""

# =============================================================================
# 本次调整总览（v4）—— 所有“字号”和“空隙”的改动、方向、幅度都写在这里
# =============================================================================
# 你的问题 & 我的处理：
#
# 0) “渐变色条不见了”
#    原因：你手上那份旧代码里 colorbar 底部 = 0.15，而两张地图底部 = 0.165，
#    colorbar 直接被压在第二张地图下面 → 看不到。
#    本版把 colorbar 放到 MAP_COLORBAR_BOTTOM = 0.120（明显在两张地图下方，
#    地图底部 = MAP_SUBPLOT_BOTTOM = 0.235），中间留出约 1 cm 空白，一定会显示。
#
# 1) “所有字号再放大一点”
#    - 全局倍率 FONT_SCALE：1.18 -> 1.20（每个字号都会 ×1.20，方向=更大）。
#    - 地图各 FS_* 又单独上调（见下），所以地图文字整体明显更大。
#
# 2) “经纬度变纯黑 + 字号再放大一倍”
#    - 颜色：GRATICULE_TEXT_COLOR = "#000000"（纯黑）。
#    - 字号：FS_GRATICULE 18.5 -> 26（实际 26×1.20≈31 pt）。
#      相对你旧版的 14（≈16.5 pt）差不多是 2 倍，方向=大幅放大。
#      * 想“正好 2 倍你旧版”：设 28；觉得太抢眼：往 20 降。
#
# 3) “a/b 标题不要和经纬度互相遮挡”
#    - 标题离地图更远：MAP_PANEL_TITLE_PAD_PT 16 -> 20（方向=标题上移离开经纬度）。
#    - 两张地图之间拉开：MAP_PANEL_HSPACE 0.165 -> 0.200
#      （上图底部的经度标签变大后，避免顶到下图的标题）。
#    - 注意：经纬度被放到 31 pt 后，会比标题(≈26 pt)还大，这是你“放大一倍”的
#      直接结果。若想让标题重新压过经纬度，把 FS_GRATICULE 调回 ~20 即可。
#
# 4) “下边渐变色条字号也调大一点”
#    - 色条标题 FS_COLORBAR_LABEL 15.0 -> 17.5（实际≈21 pt）。
#    - 色条刻度 FS_COLORBAR_TICK 14.0 -> 16.0（实际≈19 pt）。
#
# -----------------------------------------------------------------------------
# 所有“空隙”一览（都在下面 section 3 的 C / D 小节，figure fraction: 0=底,1=顶）：
#   两张地图之间的空隙       MAP_PANEL_HSPACE      0.165 -> 0.200   增大=更松
#   地图↔渐变色条的空隙      由 MAP_SUBPLOT_BOTTOM(0.235) 与
#                            MAP_COLORBAR_BOTTOM(0.120) 共同决定；两者差越大越松
#   地图底部整体位置         MAP_SUBPLOT_BOTTOM    0.225 -> 0.235   增大=地图上收、底部更空
#   tips 文字位置            MAP_NOTE_Y            0.176 -> 0.178   增大=tips上移贴近地图
#   色条上下位置             MAP_COLORBAR_BOTTOM   0.112 -> 0.120   增大=色条上移
#   最底部图例位置           MAP_LEGEND_Y          0.020 -> 0.022   增大=图例上移
#   整图高度(放大空隙用)     MAP_FIGSIZE 高度      18.6 -> 19.0     增大=整体更高更松
#
# 调节口诀：每次只改一个值、重画一次，最容易看出是哪个空隙在动。
# =============================================================================

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import warnings
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from pyproj import Transformer

# ── repository configuration ─────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402


warnings.filterwarnings("ignore")


# =============================================================================
# 1. Inputs
# =============================================================================
DEFAULT_CSV     = config.PROVINCE_PA_SPLIT_CSV
DEFAULT_PA_SHP  = config.PA_SHP
DEFAULT_MAP_DIR = config.GS2024_DIR


# =============================================================================
# 2. Output folder (timestamped; created at run time, never reused)
# =============================================================================
# 输出目录不再是固定的 outputs/。每次运行都会新建一个带时间戳的文件夹，
# 默认建在输入 CSV 所在目录下。用 --out-root 可以改到别处。
OUTPUT_PREFIX = str(config.OUTPUT_ROOT / "Figure_PA_Loss")
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# Filled in by setup_output_dirs(); read by save_figure()/export_source_data().
OUTPUT_DIR: Path | None = None
SOURCE_DATA_DIR: Path | None = None


def setup_output_dirs(args: argparse.Namespace) -> Path:
    """Create <out-root>/Figure_PA_Loss_<timestamp>/ and its source_data/."""
    global OUTPUT_DIR, SOURCE_DATA_DIR
    root = Path(args.out_root) if args.out_root else Path(args.csv).parent
    OUTPUT_DIR = root / f"{OUTPUT_PREFIX}_{RUN_TIMESTAMP}"
    SOURCE_DATA_DIR = OUTPUT_DIR / "source_data"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DATA_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


# =============================================================================
# 3. MAP TYPOGRAPHY + SPACING CONTROLS
#    —— 地图字号与所有关键空隙统一放在这里，后续只改这一段即可
# =============================================================================
# Nature-style 说明：
# - Nature 官方建议最终出版尺寸使用 Helvetica/Arial 等 sans-serif；标准文字通常
#   约 5–7 pt，panel letter 约 8 pt bold。你的图包含 2 张全国地图 + 省名 + 饼图，
#   信息密度远高于普通 Nature figure，因此这里采用“Nature 风格的层级/简洁度”，
#   但为了屏幕与审稿 PDF 可读性，不机械压到 5–7 pt。
# - 不建议把 FONT_SCALE 直接继续增大，否则 comparison figure 也会一起变大。
# - 地图相关字号请优先改下面的 FS_*；最终实际字号 = FS_* × FONT_SCALE。
# =============================================================================

FONT_SCALE = 1.20  # 全局倍率。v3=1.18 -> v4=1.20（“所有字号再放大一点”）。

# -----------------------------------------------------------------------------
# A. 地图文字字号（最终实际字号 = 下面数值 × FONT_SCALE = ×1.20）
# -----------------------------------------------------------------------------
# 经纬度：纯黑 + 大幅放大（“字号再放大一倍”）。
#   增大 -> 90°E / 20°N 等更大
#   减小 -> 更小
#   推荐微调步长：±1.0
#   * 想“正好 2 倍旧版(14)”: 设 28；觉得太抢眼: 往 20 降。
FS_GRATICULE = 26.0          # 实际约 31.2 pt；v3 是 18.5×1.18≈21.8 pt（本版≈×1.5）
GRATICULE_TEXT_COLOR = "#000000"   # 纯黑（本次要求）
GRATICULE_TEXT_WEIGHT = "normal"   # 已经很大，不再额外加粗，避免糊成一坨

# 省名：整体再放大一点；Top10 继续用 bold 区分。
#   东部省名如果再次拥挤 -> 优先各减 0.5，而不是缩整张图。
FS_PROVINCE_NORM = 13.0      # 实际约 15.6 pt；v3=12.4
FS_PROVINCE_TOP = 14.2       # 实际约 17.0 pt；v3=13.6

# a/b panel 标题：本版继续放大；但经纬度按要求放到 31 pt 后会比标题更大，
# 这是“经纬度放大一倍”的直接结果。若要让标题重新压过经纬度，把 FS_GRATICULE 调回 ~20。
FS_PANEL_TITLE = 22.0        # 实际约 26.4 pt；v3=20.0

FS_NORTH_ARROW = 18.0        # N；v3=17.0
FS_SCALEBAR = 14.0           # 500 km；v3=13.3
FS_COLORBAR_LABEL = 17.5     # 渐变色条标题；实际约 21 pt；v3=15.0（本次要求调大）
FS_COLORBAR_TICK = 16.0      # 10^-4 ... 10^1；实际约 19 pt；v3=14.0（本次要求调大）
FS_MAP_LEGEND = 13.0         # Logging / Wildfire ...；v3=12.2
FS_MAP_NOTE = 11.8           # “All pies are...” tips；v3=11.2

# Comparison figure 保持原来的字号体系，不跟着本次地图继续放大。
FS_CMP_TITLE = 15.0
FS_CMP_AXIS_LABEL = 13.0
FS_CMP_TICK = 11.5
FS_CMP_LEGEND = 12.0
FS_CMP_BAR_VALUE = 11.5
FS_CMP_LETTER = 19.0
FS_FOOTNOTE = 11.0


# -----------------------------------------------------------------------------
# B. a/b 标题与经纬度标签的局部间距
# -----------------------------------------------------------------------------
# 标题距离地图上边框：
#   增大 -> 标题向上离地图更远，更不容易和 50°N 等文字抢空间
#   减小 -> 标题更贴近地图
MAP_PANEL_TITLE_PAD_PT = 20   # v3=16 -> v4=20（经纬度变大，标题多让出空间）

# 经度标签（90°E 等）相对于地图下边框的垂直偏移，单位 points：
#   更负 -> 往下移；接近 0 -> 往上贴近边框
GRATICULE_LON_OFFSET_PT = -9  # v3=-8（字号变大，稍微多离开边框一点）

# 纬度标签（20°N 等）相对于地图左边框的水平偏移，单位 points：
#   更负 -> 往左移；接近 0 -> 往右贴近边框
GRATICULE_LAT_OFFSET_PT = -9  # v3=-8


# -----------------------------------------------------------------------------
# C. 两张地图本身的布局 / 空隙
# -----------------------------------------------------------------------------
MAP_FIGSIZE = (12.0, 19.0)   # (宽, 高), inch；v3=(11.8,18.6)
#   第二个值增大 -> 整张图更高、所有纵向空隙视觉上更松
#   第二个值减小 -> 整张图更紧凑
#   本版把高度从 18.6 调到 19.0，给放大的字号多一点喘气空间。

MAP_SUBPLOT_LEFT = 0.070     # v3=0.060（经纬度纬度标签变大，左边多留一点）
MAP_SUBPLOT_RIGHT = 0.985
MAP_SUBPLOT_TOP = 0.968      # v3=0.972（标题变大，顶部多留一点）
MAP_SUBPLOT_BOTTOM = 0.235   # v3=0.225
#   BOTTOM 增大 -> 两张地图整体向上收，为 tips/colorbar/legend 留更多底部空间
#   BOTTOM 减小 -> 第二张地图向下扩展，底部空间变少
#   【地图↔渐变色条空隙】= 本值(0.235) 与 MAP_COLORBAR_BOTTOM(0.120) 的差；差越大越松。

MAP_PANEL_HSPACE = 0.200     # v3=0.165 -> v4=0.200（两张地图之间的空隙，本次要求项）
#   增大 -> a 与 b 两张地图之间更远
#   减小 -> 两张地图更靠近
#   本版加大，避免 panel b 标题与 panel a 放大后的经度标签互相遮挡。


# -----------------------------------------------------------------------------
# D. 第二张地图 -> tips -> colorbar -> legend 的纵向位置
#    这些都是 figure fraction：0=最底部，1=最顶部
# -----------------------------------------------------------------------------
# Tips：“All pies are the same size...”
MAP_NOTE_Y = 0.178           # v3=0.176
#   增大 -> tips 往上，靠近第二张地图
#   减小 -> tips 往下，靠近 colorbar

# 共享渐变色条（本版重新确认它在两张地图“下方”，不会被地图压住 -> 一定显示）
MAP_COLORBAR_LEFT = 0.22
MAP_COLORBAR_BOTTOM = 0.120  # v3=0.112 -> v4=0.120（色条上移一点，字号变大后更透气）
MAP_COLORBAR_WIDTH = 0.56
MAP_COLORBAR_HEIGHT = 0.020
#   LEFT 增大 -> 色条右移；减小 -> 左移
#   BOTTOM 增大 -> 色条上移；减小 -> 下移
#   WIDTH 增大 -> 色条更宽；减小 -> 更窄
#   HEIGHT 增大 -> 色条更厚；减小 -> 更薄

MAP_COLORBAR_LABELPAD_PT = 8   # v3=7（标题字号变大，稍微多让开一点）
#   增大 -> 色条标题离 tick/bar 更远；减小 -> 更靠近
MAP_COLORBAR_TICK_PAD_PT = 5
#   增大 -> 10^-4 等 tick label 离色条更远；减小 -> 更靠近

# 最底部 driver legend
MAP_LEGEND_Y = 0.022         # v3=0.020
#   增大 -> legend 上移、靠近色条标题
#   减小 -> legend 下移

# 推荐的手动调节顺序：
# 1) a/b 之间太挤或太松        -> MAP_PANEL_HSPACE
# 2) 第二张图和 tips 太远       -> MAP_NOTE_Y（增大=往上）
# 3) tips 和色条太远            -> MAP_COLORBAR_BOTTOM（增大=色条上移）
# 4) 色条和 legend 太远         -> MAP_LEGEND_Y（增大=legend上移）
# 5) 整个底部都太挤/太松        -> MAP_SUBPLOT_BOTTOM
# 6) 标题碰到 50°N / panel a x轴 -> MAP_PANEL_TITLE_PAD_PT 或 MAP_PANEL_HSPACE


def fs(size: float) -> float:
    """Apply the global font scale."""
    return size * FONT_SCALE


# =============================================================================
# 4. South China Sea (nine-dash-line) inset placement
# =============================================================================
# Fractions of the parent map axes:
#   LEFT   -> 0 = 面板左边缘, 1 = 面板右边缘。调大 = 向右移。
#   BOTTOM -> 0 = 面板下边缘, 1 = 面板上边缘。调大 = 向上移。
# LEFT + WIDTH 可以超过 1.0（小图会探出面板边框，savefig 用 bbox_inches="tight"
# 不会裁掉），但探出太多就是上一版的问题，所以这里收回到 0.905。
SCS_INSET_LEFT = 0.905
SCS_INSET_BOTTOM = 0.005
SCS_INSET_WIDTH = 0.090
SCS_INSET_HEIGHT = 0.150


# =============================================================================
# 5. Scientific definitions and visual vocabulary
# =============================================================================
WGS84_CRS = "EPSG:4326"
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

DRIVERS = [
    "Logging",
    "Wildfire",
    "Permanent_Agriculture",
    "Other_Natural_Disturbances",
    "Settlements_Infrastructure",
    "Hard_Commodities",
    "Shifting_Cultivation",
]
DRIVER_LABELS = {
    "Logging": "Logging",
    "Wildfire": "Wildfire",
    "Permanent_Agriculture": "Permanent agriculture",
    "Other_Natural_Disturbances": "Natural disturbance",
    "Settlements_Infrastructure": "Settlements & infrastructure",
    "Hard_Commodities": "Hard commodities",
    "Shifting_Cultivation": "Shifting cultivation",
}
DRIVER_COLORS = {
    "Logging": "#1F4E79",
    "Wildfire": "#B83232",
    "Permanent_Agriculture": "#DD6B20",
    "Other_Natural_Disturbances": "#2F8F4A",
    "Settlements_Infrastructure": "#6B46C1",
    "Hard_Commodities": "#7B5E3E",
    "Shifting_Cultivation": "#A02E70",
}
STATUS_COLORS = {"Non-PA land": "#3B6FB6", "Protected areas": "#D97732"}
BACKGROUND_COLORS = ["#F7FAFC", "#DCE8EA", "#9BC4C7", "#5B969B", "#285E63"]

# Colour bar / axis label. Item 1 of the review: this is the exact wording.
LOSS_METRIC_LABEL = (
    "Cumulative forest-loss area fraction (% of land area), 2001–2024"
)

GEE_TO_ZH = {
    "Anhui Sheng": "安徽", "Beijing Shi": "北京", "Chongqing Shi": "重庆",
    "Fujian Sheng": "福建", "Gansu Sheng": "甘肃", "Guangdong Sheng": "广东",
    "Guangxi Zhuangzu Zizhiqu": "广西", "Guizhou Sheng": "贵州",
    "Hainan Sheng": "海南", "Hebei Sheng": "河北", "Heilongjiang Sheng": "黑龙江",
    "Henan Sheng": "河南", "Hubei Sheng": "湖北", "Hunan Sheng": "湖南",
    "Jiangsu Sheng": "江苏", "Jiangxi Sheng": "江西", "Jilin Sheng": "吉林",
    "Liaoning Sheng": "辽宁", "Nei Mongol Zizhiqu": "内蒙古",
    "Ningxia Huizu Zizhiqu": "宁夏", "Qinghai Sheng": "青海",
    "Shaanxi Sheng": "陕西", "Shandong Sheng": "山东", "Shanghai Shi": "上海",
    "Shanxi Sheng": "山西", "Sichuan Sheng": "四川", "Taiwan": "台湾",
    "Tianjin Shi": "天津", "Xinjiang Uygur Zizhiqu": "新疆",
    "Xizang Zizhiqu": "西藏", "Yunnan Sheng": "云南", "Zhejiang Sheng": "浙江",
    "Hong Kong": "香港", "Macao": "澳门",
}
PROVINCE_EN = {
    "安徽": "Anhui", "北京": "Beijing", "重庆": "Chongqing", "福建": "Fujian",
    "甘肃": "Gansu", "广东": "Guangdong", "广西": "Guangxi", "贵州": "Guizhou",
    "海南": "Hainan", "河北": "Hebei", "黑龙江": "Heilongjiang", "河南": "Henan",
    "湖北": "Hubei", "湖南": "Hunan", "江苏": "Jiangsu", "江西": "Jiangxi",
    "吉林": "Jilin", "辽宁": "Liaoning", "内蒙古": "Inner Mongolia",
    "宁夏": "Ningxia", "青海": "Qinghai", "陕西": "Shaanxi", "山东": "Shandong",
    "上海": "Shanghai", "山西": "Shanxi", "四川": "Sichuan", "台湾": "Taiwan",
    "天津": "Tianjin", "新疆": "Xinjiang", "西藏": "Tibet", "云南": "Yunnan",
    "浙江": "Zhejiang", "香港": "Hong Kong", "澳门": "Macao",
}

# -----------------------------------------------------------------------------
# ONE offset table. 单位是 China Albers 投影下的米，(向东, 向北) 为正。
# -----------------------------------------------------------------------------
# 旧代码有 PIE_OFFSET 和 LARGE_TEXT_EXTRA_OFFSET_EN 两张表，且二者会相加，
# 结果很难预测（湖南实际被推了 -190 km 东 / +270 km 北，直接跑到湖北的纬度上）。
# 这里合并成一张表：写多少就是多少。
#
# 下面的值是根据上一版渲染结果肉眼调的起点，字号放大后仍可能有个别重叠，
# 直接在这里加减即可（100000 = 100 km）。
PIE_OFFSET = {
    "内蒙古": (-100000, 350000),
    "黑龙江": (180000, 80000),
    "北京": (-260000, 200000),
    # --- v5: 东部沿海整体重排，消除 panel a 的“文字 vs 饼图”重叠 ---
    # 原则：小型直辖市(天津/上海)推到海上，半岛/沿海大省错开成一列，
    #       并新增“辽宁”偏移(旧表没有->饼图落在天津头上)。
    "辽宁": (400000, 50000),       # v5d 旧(206000,-23000)：再东移入海，让 "Liaoning" 左端离开天津饼图
    "天津": (377000, 15000),       # v5 旧(280000,-20000)：推入渤海，夹在辽宁/山东之间
    "山西": (-50000, 0),           # v5c 新增：略西移，给河北标签让出渤海口袋
    "河北": (28000, -148000),      # v5c 旧(-20000,-80000)：塞进山西饼/山东饼之间的口袋
    "山东": (145000, -14000),      # v5 旧(230000,120000)：略抬高，标签不再压江苏饼图
    "江苏": (422000, 118000),      # v5b 旧(390000,150000)：推到黄海、抬高，和安徽拉开
    "上海": (509000, -135000),     # v5b 旧(280000,-30000)：直辖市推到东海最外
    "浙江": (102000, -140000),     # v5b 旧(380000,-80000)：下移，避开上海/江苏
    "福建": (159000, -197000),     # v5b 旧(400000,150000)：下移，和浙江拉开
    "安徽": (112000, -96000),      # v5c 旧(150000,-120000)：回到皖南，标签不再压 Henan
    "江西": (2000, -40000),        # v5c 旧(120000,60000)：左移下移，和 Zhejiang 拉开
    "湖北": (110000, -150000),
    "湖南": (-150000, 60000),
    "重庆": (-160000, -80000),
    "四川": (-250000, 180000),
    "贵州": (-120000, -120000),
    "云南": (-250000, -80000),
    "广西": (-150000, -200000),
    "广东": (-120000, -60000),
    "海南": (50000, 150000),
}

BOUNDARY_COLOR = "#17202A"
GRID_COLOR = "#AAB4BC"
EQUAL_PIE_DIAMETER = 0.060   # 等大饼图直径（面板比例）。所有省份共用一个值。
TOP_N = 10
SOUTH_CUT_LAT = 17


mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": fs(12),
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


# =============================================================================
# 6. Argument handling
# =============================================================================
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse options. Pass argv=[] from a notebook to use pure defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--pa-shp", type=Path, default=DEFAULT_PA_SHP)
    parser.add_argument("--map-dir", type=Path, default=DEFAULT_MAP_DIR)
    parser.add_argument(
        "--out-root", type=Path, default=None,
        help="Parent folder for the timestamped output folder. "
             "Default: the folder containing --csv.",
    )
    parser.add_argument(
        "--font-scale", type=float, default=FONT_SCALE,
        help="Multiply every font size by this. Larger = bigger text.",
    )
    parser.add_argument("--scs-left", type=float, default=SCS_INSET_LEFT)
    parser.add_argument("--scs-bottom", type=float, default=SCS_INSET_BOTTOM)
    parser.add_argument("--scs-width", type=float, default=SCS_INSET_WIDTH)
    parser.add_argument("--scs-height", type=float, default=SCS_INSET_HEIGHT)
    # parse_known_args so a Jupyter kernel's "-f /.../kernel-xxxx.json" is
    # ignored instead of raising SystemExit.
    args, _unknown = parser.parse_known_args(argv)
    return args


def apply_overrides(args: argparse.Namespace) -> None:
    """Let command-line flags override module-level style constants."""
    global FONT_SCALE
    global SCS_INSET_LEFT, SCS_INSET_BOTTOM, SCS_INSET_WIDTH, SCS_INSET_HEIGHT
    FONT_SCALE = args.font_scale
    SCS_INSET_LEFT = args.scs_left
    SCS_INSET_BOTTOM = args.scs_bottom
    SCS_INSET_WIDTH = args.scs_width
    SCS_INSET_HEIGHT = args.scs_height
    mpl.rcParams["font.size"] = fs(12)


# =============================================================================
# 7. Data preparation
# =============================================================================
def norm_province(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    for suffix in [
        "维吾尔自治区", "壮族自治区", "回族自治区", "自治区",
        "特别行政区", "省", "市",
    ]:
        if text.endswith(suffix):
            return text[:-len(suffix)]
    return text


def read_vector(path: Path, fallback_crs: str = WGS84_CRS) -> gpd.GeoDataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing vector file: {path}")
    last_error: Exception | None = None
    for encoding in ("utf-8", "gbk", None):
        try:
            kwargs = {} if encoding is None else {"encoding": encoding}
            gdf = gpd.read_file(path, **kwargs)
            if gdf.crs is None:
                gdf = gdf.set_crs(fallback_crs, allow_override=True)
            # The official map files carry Z coordinates and one invalid polygon.
            # Force valid 2-D geometry before matplotlib builds the collections.
            gdf["geometry"] = gdf.geometry.force_2d()
            invalid = ~gdf.geometry.is_valid
            if invalid.any():
                gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].make_valid()
            return gdf
        except Exception as exc:  # pragma: no cover - fallback path
            last_error = exc
    raise RuntimeError(f"Unable to read {path}: {last_error}")


def get_province_name_field(gdf: gpd.GeoDataFrame) -> str:
    candidates = [
        "省", "name", "NAME", "PROVINCE", "pr_name", "prov", "Name",
        "NAME_1", "名称", "省名", "省级", "NL_NAME_1", "ENG_NAME",
    ]
    for field in candidates:
        if field in gdf.columns:
            return field
    raise KeyError(f"No province-name field found. Columns: {list(gdf.columns)}")


def prepare_data(
    csv_path: Path,
    pa_path: Path,
    province_path: Path,
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    stats = pd.read_csv(csv_path, encoding="utf-8-sig")
    stats["_norm"] = stats["Province"].map(GEE_TO_ZH)
    missing_names = stats.loc[stats["_norm"].isna(), "Province"].tolist()
    if missing_names:
        # Fail loudly. The old code silently produced "Unknown" rows.
        raise ValueError(f"Province-name mapping is incomplete: {missing_names}")

    provinces = read_vector(province_path)
    name_field = get_province_name_field(provinces)
    provinces["_norm"] = provinces[name_field].map(norm_province)
    provinces = provinces.to_crs(ALBERS_WKT)
    provinces["Province_Area_ha"] = provinces.geometry.area / 10000.0

    pa = read_vector(pa_path)
    pa = pa.to_crs(ALBERS_WKT)
    pa["geometry"] = pa.geometry.buffer(0)
    pa = pa.loc[~pa.geometry.is_empty & pa.geometry.notna()].copy()
    pa_union = pa.geometry.union_all()   # unary_union is deprecated
    provinces["PA_Area_ha"] = [
        geom.intersection(pa_union).area / 10000.0 if geom is not None else 0.0
        for geom in provinces.geometry
    ]

    area_table = provinces[["_norm", "Province_Area_ha", "PA_Area_ha"]].copy()
    stats = stats.merge(area_table, on="_norm", how="left", validate="one_to_one")
    if stats[["Province_Area_ha", "PA_Area_ha"]].isna().any().any():
        bad = stats.loc[stats["Province_Area_ha"].isna(), ["Province", "_norm"]]
        raise ValueError(f"Missing geometry-derived areas:\n{bad}")

    stats["NonPA_Area_ha"] = (
        stats["Province_Area_ha"] - stats["PA_Area_ha"]
    ).clip(lower=0)
    stats["Province_EN"] = stats["_norm"].map(PROVINCE_EN)

    # --- Metric 1: absolute density = loss area / land area of that stratum ---
    # NOT clipped to [0, 100]: clipping would hide a wrong denominator.
    for driver in DRIVERS + ["Total"]:
        inside_area = stats[f"InsidePA_{driver}_ha"].astype(float)
        outside_area = stats[f"OutsidePA_{driver}_ha"].astype(float)
        stats[f"InsidePA_{driver}_density_pct"] = np.where(
            stats["PA_Area_ha"] > 0,
            inside_area / stats["PA_Area_ha"] * 100.0,
            0.0,
        )
        stats[f"OutsidePA_{driver}_density_pct"] = np.where(
            stats["NonPA_Area_ha"] > 0,
            outside_area / stats["NonPA_Area_ha"] * 100.0,
            0.0,
        )

    # --- Metric 2: relative composition = driver loss / all-driver loss --------
    for mode in ("InsidePA", "OutsidePA"):
        attributed_total = stats[
            [f"{mode}_{driver}_ha" for driver in DRIVERS]
        ].astype(float).sum(axis=1)
        stats[f"{mode}_Attributed_Total_ha"] = attributed_total
        for driver in DRIVERS:
            stats[f"{mode}_{driver}_composition_pct"] = np.where(
                attributed_total > 0,
                stats[f"{mode}_{driver}_ha"].astype(float) / attributed_total * 100.0,
                0.0,
            )

    return stats, provinces


# =============================================================================
# 8. Map drawing helpers
# =============================================================================
def add_axes_in_parent_fraction(parent_ax: plt.Axes, bounds: list[float]) -> plt.Axes:
    """Place a child axes using fractions of the parent axes.

    Compatibility helper for Matplotlib versions without Axes.inset_axes.
    """
    parent = parent_ax.get_position()
    left, bottom, width, height = bounds
    figure_bounds = [
        parent.x0 + left * parent.width,
        parent.y0 + bottom * parent.height,
        width * parent.width,
        height * parent.height,
    ]
    return parent_ax.figure.add_axes(figure_bounds, zorder=20)


def add_graticule(
    ax: plt.Axes,
    target_crs: object,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    transformer = Transformer.from_crs(WGS84_CRS, target_crs, always_xy=True)
    for lon in (80, 90, 100, 110, 120, 130):
        lat_values = np.linspace(15, 55, 250)
        x, y = transformer.transform(np.full_like(lat_values, lon), lat_values)
        ax.plot(x, y, color=GRID_COLOR, lw=0.35, alpha=0.55, zorder=1)
        x_lab, _ = transformer.transform(lon, 18.0)
        if xlim[0] <= x_lab <= xlim[1]:
            ax.annotate(
                f"{lon}°E", xy=(x_lab, 0), xycoords=("data", "axes fraction"),
                xytext=(0, GRATICULE_LON_OFFSET_PT), textcoords="offset points",
                ha="center", va="top",
                fontsize=fs(FS_GRATICULE), color=GRATICULE_TEXT_COLOR,
                fontweight=GRATICULE_TEXT_WEIGHT,
            )
    for lat in (20, 30, 40, 50):
        lon_values = np.linspace(70, 140, 250)
        x, y = transformer.transform(lon_values, np.full_like(lon_values, lat))
        ax.plot(x, y, color=GRID_COLOR, lw=0.35, alpha=0.55, zorder=1)
        _, y_lab = transformer.transform(73.0, lat)
        if ylim[0] <= y_lab <= ylim[1]:
            ax.annotate(
                f"{lat}°N", xy=(0, y_lab), xycoords=("axes fraction", "data"),
                xytext=(GRATICULE_LAT_OFFSET_PT, 0), textcoords="offset points",
                ha="right", va="center",
                fontsize=fs(FS_GRATICULE), color=GRATICULE_TEXT_COLOR,
                fontweight=GRATICULE_TEXT_WEIGHT,
            )


def draw_equal_pie(ax: plt.Axes, x: float, y: float, composition: list[float]) -> None:
    """Draw one pie. Diameter is the SAME for every province (review item 4).

    Size carries no information; only the sector angles do.
    """
    point_axes = ax.transAxes.inverted().transform(ax.transData.transform((x, y)))
    pie_ax = add_axes_in_parent_fraction(
        ax,
        [
            point_axes[0] - EQUAL_PIE_DIAMETER / 2,
            point_axes[1] - EQUAL_PIE_DIAMETER / 2,
            EQUAL_PIE_DIAMETER,
            EQUAL_PIE_DIAMETER,
        ],
    )
    values = np.maximum(np.asarray(composition, dtype=float), 0)
    if values.sum() <= 0:
        pie_ax.set_axis_off()
        return
    pie_ax.pie(
        values,
        colors=[DRIVER_COLORS[d] for d in DRIVERS],
        startangle=90,
        counterclock=False,
        wedgeprops={"linewidth": 0.35, "edgecolor": "white"},
    )
    pie_ax.set_axis_off()


def add_north_arrow(ax: plt.Axes) -> None:
    ax.annotate(
        "", xy=(0.10, 0.93), xytext=(0.10, 0.85), xycoords="axes fraction",
        arrowprops={"arrowstyle": "-|>", "color": BOUNDARY_COLOR, "lw": 1.0},
    )
    ax.text(
        0.10, 0.945, "N", transform=ax.transAxes, ha="center", va="bottom",
        fontsize=fs(FS_NORTH_ARROW), fontweight="bold", color=BOUNDARY_COLOR,
    )


def add_scale_bar(ax: plt.Axes, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
    width = xlim[1] - xlim[0]
    height = ylim[1] - ylim[0]
    x0 = xlim[0] + width * 0.18
    y0 = ylim[0] + height * 0.035
    total = 500_000.0
    bar_height = height * 0.008
    for index in range(2):
        ax.add_patch(
            mpatches.Rectangle(
                (x0 + index * total / 2, y0), total / 2, bar_height,
                facecolor=BOUNDARY_COLOR if index == 0 else "white",
                edgecolor=BOUNDARY_COLOR, linewidth=0.55, zorder=30,
            )
        )
    ax.text(
        x0 + total / 2, y0 + bar_height * 2.3, "500 km",
        ha="center", va="bottom", fontsize=fs(FS_SCALEBAR), color="#333333",
    )


def plot_lines(
    ax: plt.Axes,
    gdf: gpd.GeoDataFrame | None,
    target_crs: object,
    linewidth: float,
    linestyle: str = "-",
) -> None:
    if gdf is None or gdf.empty:
        return
    gdf.to_crs(target_crs).plot(
        ax=ax, color=BOUNDARY_COLOR, linewidth=linewidth,
        linestyle=linestyle, zorder=15,
    )


def add_scs_inset(
    ax: plt.Axes,
    province_map: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame | None,
    nine_dash: gpd.GeoDataFrame | None,
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
) -> None:
    """South China Sea / nine-dash-line inset, lower-right of each panel.

    Position is set by the SCS_INSET_* constants in section 4.
    """
    inset = add_axes_in_parent_fraction(
        ax, [SCS_INSET_LEFT, SCS_INSET_BOTTOM, SCS_INSET_WIDTH, SCS_INSET_HEIGHT]
    )
    province_map.plot(ax=inset, color="white", edgecolor="#D0D7DE", linewidth=0.15)
    positive = province_map[province_map["Val"] > 0]
    if not positive.empty:
        positive.plot(ax=inset, column="Val", cmap=cmap, norm=norm, linewidth=0)
    plot_lines(inset, boundary, province_map.crs, linewidth=0.45)
    plot_lines(inset, nine_dash, province_map.crs, linewidth=0.65)
    if nine_dash is not None and not nine_dash.empty:
        bounds = nine_dash.to_crs(province_map.crs).total_bounds
        dx = bounds[2] - bounds[0]
        dy = bounds[3] - bounds[1]
        inset.set_xlim(bounds[0] - 0.05 * dx, bounds[2] + 0.05 * dx)
        inset.set_ylim(bounds[1] - 0.05 * dy, bounds[3] + 0.10 * dy)
    inset.set_xticks([])
    inset.set_yticks([])
    for spine in inset.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_color(BOUNDARY_COLOR)


def plot_map_panel(
    ax: plt.Axes,
    stats: pd.DataFrame,
    provinces: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame | None,
    nine_dash: gpd.GeoDataFrame | None,
    undefined_boundary: gpd.GeoDataFrame | None,
    mode: str,
    panel_title: str,
    cmap: mpl.colors.Colormap,
    norm: mpl.colors.Normalize,
) -> None:
    density_col = f"{mode}_Total_density_pct"
    value_lookup = dict(zip(stats["_norm"], stats[density_col]))
    # Copy: never write "Val" back into the caller's GeoDataFrame, or panel b
    # would inherit panel a's values.
    province_map = provinces.copy()
    province_map["Val"] = province_map["_norm"].map(value_lookup).fillna(0.0)

    top_names = set(
        stats.sort_values(density_col, ascending=False).head(TOP_N)["_norm"]
    )
    province_map.plot(ax=ax, color="white", edgecolor="#C6CED5", linewidth=0.25)
    positive = province_map[province_map["Val"] > 0]
    if not positive.empty:
        positive.plot(
            ax=ax, column="Val", cmap=cmap, norm=norm,
            edgecolor="#B8C1C8", linewidth=0.25, zorder=3,
        )
    province_map[province_map["_norm"].isin(top_names)].plot(
        ax=ax, facecolor="none", edgecolor=BOUNDARY_COLOR, linewidth=0.9, zorder=10,
    )

    plot_lines(ax, boundary, province_map.crs, linewidth=0.8)
    plot_lines(ax, nine_dash, province_map.crs, linewidth=0.9)
    if undefined_boundary is not None:
        plot_lines(ax, undefined_boundary, province_map.crs, linewidth=0.55, linestyle="--")

    full_bounds = province_map.total_bounds
    map_width = full_bounds[2] - full_bounds[0]
    transform = Transformer.from_crs(WGS84_CRS, province_map.crs, always_xy=True)
    _, y_bottom = transform.transform(110, SOUTH_CUT_LAT)
    xlim = (full_bounds[0] - map_width * 0.006, full_bounds[2] + map_width * 0.006)
    ylim = (y_bottom, full_bounds[3] + (full_bounds[3] - y_bottom) * 0.008)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(BOUNDARY_COLOR)
        spine.set_linewidth(0.7)

    add_graticule(ax, province_map.crs, xlim, ylim)
    add_north_arrow(ax)
    add_scale_bar(ax, xlim, ylim)

    centroids = {
        row["_norm"]: (row.geometry.centroid.x, row.geometry.centroid.y)
        for _, row in province_map.iterrows()
        if row.geometry is not None
    }
    map_height = ylim[1] - ylim[0]
    for _, row in stats[stats[density_col] > 0].iterrows():
        province = row["_norm"]
        if province not in centroids or province not in PROVINCE_EN:
            continue
        x, y = centroids[province]
        # ONE offset table, applied once.
        dx, dy = PIE_OFFSET.get(province, (0, 0))
        x += dx
        y += dy
        composition = [row[f"{mode}_{d}_composition_pct"] for d in DRIVERS]
        draw_equal_pie(ax, x, y, composition)
        ax.text(
            x,
            y - EQUAL_PIE_DIAMETER * map_height * 0.56,
            PROVINCE_EN[province],
            ha="center", va="top",
            fontsize=fs(FS_PROVINCE_TOP if province in top_names else FS_PROVINCE_NORM),
            fontweight="bold" if province in top_names else "normal",
            color="#1F2328", zorder=25,
            bbox={
                "boxstyle": "round,pad=0.06",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.68,
            },
        )

    add_scs_inset(ax, province_map, boundary, nine_dash, cmap, norm)
    # Review item 2: the panel letter lives in the title, as "a, <description>".
    ax.set_title(
        panel_title, fontsize=fs(FS_PANEL_TITLE), fontweight="bold",
        pad=MAP_PANEL_TITLE_PAD_PT, color="#000000",
    )


# =============================================================================
# 9. Figure export
# =============================================================================
def save_figure(fig: plt.Figure, base_name: str, dpi: int = 600) -> None:
    if OUTPUT_DIR is None:
        raise RuntimeError("setup_output_dirs() must run before save_figure().")
    fig.savefig(OUTPUT_DIR / f"{base_name}.svg", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{base_name}.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT_DIR / f"{base_name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(
        OUTPUT_DIR / f"{base_name}.tiff", dpi=dpi, bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def make_revised_maps(
    stats: pd.DataFrame,
    provinces: gpd.GeoDataFrame,
    boundary: gpd.GeoDataFrame | None,
    nine_dash: gpd.GeoDataFrame | None,
    undefined_boundary: gpd.GeoDataFrame | None,
) -> dict[str, float]:
    # Review item 3: ONE colour range shared by both panels. vmin/vmax are taken
    # from the pooled inside+outside values, so identical shading in a and b
    # really does mean an identical number.
    combined = np.concatenate(
        [
            stats["OutsidePA_Total_density_pct"].to_numpy(float),
            stats["InsidePA_Total_density_pct"].to_numpy(float),
        ]
    )
    positive = combined[combined > 0]
    common_min = float(positive.min())
    common_max = float(positive.max())
    cmap = LinearSegmentedColormap.from_list("pa_loss_common", BACKGROUND_COLORS)
    norm = LogNorm(vmin=common_min, vmax=common_max)

    # -------------------------------------------------------------------------
    # Vertical layout: stack the two maps instead of putting them side by side.
    # This gives each map nearly the full figure width, so province labels, pies,
    # the north arrow, scale bar, and South China Sea inset are all much larger.
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=MAP_FIGSIZE, facecolor="white")
    fig.subplots_adjust(
        left=MAP_SUBPLOT_LEFT,
        right=MAP_SUBPLOT_RIGHT,
        top=MAP_SUBPLOT_TOP,
        bottom=MAP_SUBPLOT_BOTTOM,
        hspace=MAP_PANEL_HSPACE,
    )

    plot_map_panel(
        axes[0], stats, provinces, boundary, nine_dash, undefined_boundary,
        mode="OutsidePA",
        panel_title="a, Non-PA land within provinces",
        cmap=cmap, norm=norm,
    )
    plot_map_panel(
        axes[1], stats, provinces, boundary, nine_dash, undefined_boundary,
        mode="InsidePA",
        panel_title="b, Protected-area land within provinces",
        cmap=cmap, norm=norm,
    )

    # Shared colour bar below both panels.  Its width is increased because the
    # figure is now portrait-oriented and the maps occupy a full-width column.
    cax = fig.add_axes([
        MAP_COLORBAR_LEFT,
        MAP_COLORBAR_BOTTOM,
        MAP_COLORBAR_WIDTH,
        MAP_COLORBAR_HEIGHT,
    ])
    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    scalar.set_array([])
    colorbar = fig.colorbar(scalar, cax=cax, orientation="horizontal")
    colorbar.set_label(
        LOSS_METRIC_LABEL,
        fontsize=fs(FS_COLORBAR_LABEL),
        fontweight="bold",
        color="#000000",
        labelpad=MAP_COLORBAR_LABELPAD_PT,
    )
    colorbar.ax.tick_params(
        labelsize=fs(FS_COLORBAR_TICK),
        length=5,
        width=0.9,
        pad=MAP_COLORBAR_TICK_PAD_PT,
        colors="#000000",
    )
    colorbar.outline.set_linewidth(0.8)
    colorbar.outline.set_edgecolor("#000000")

    driver_handles = [
        mpatches.Patch(facecolor=DRIVER_COLORS[d], edgecolor="none", label=DRIVER_LABELS[d])
        for d in DRIVERS
    ]
    top_handle = mpatches.Patch(
        facecolor="none", edgecolor=BOUNDARY_COLOR, linewidth=1.2,
        label=f"Top {TOP_N} provinces within panel",
    )
    fig.legend(
        handles=driver_handles + [top_handle],
        loc="lower center", bbox_to_anchor=(0.5, MAP_LEGEND_Y), ncol=4,
        fontsize=fs(FS_MAP_LEGEND), handlelength=1.6, columnspacing=1.7,
    )
    fig.text(
        0.5, MAP_NOTE_Y,
        "All pies are the same size; only the sectors carry information "
        "(within-province driver composition).\n"
        "Province shading uses one common scale across both panels.",
        ha="center", va="center", fontsize=fs(FS_MAP_NOTE), color="#222222",
        linespacing=1.18,
    )
    save_figure(fig, "Figure_PA_Loss_Revised_Maps")
    return {"common_vmin_pct": common_min, "common_vmax_pct": common_max}


# =============================================================================
# 10. National driver summary (review item 7: both metrics, side by side)
# =============================================================================
def make_national_driver_summary(stats: pd.DataFrame) -> pd.DataFrame:
    pa_area = float(stats["PA_Area_ha"].sum())
    nonpa_area = float(stats["NonPA_Area_ha"].sum())
    inside_attributed_total = float(
        stats[[f"InsidePA_{driver}_ha" for driver in DRIVERS]].sum().sum()
    )
    outside_attributed_total = float(
        stats[[f"OutsidePA_{driver}_ha" for driver in DRIVERS]].sum().sum()
    )
    records: list[dict[str, object]] = []
    for driver in DRIVERS:
        inside_loss = float(stats[f"InsidePA_{driver}_ha"].sum())
        outside_loss = float(stats[f"OutsidePA_{driver}_ha"].sum())
        records.extend(
            [
                {
                    "Status": "Protected areas",
                    "Driver": driver,
                    "Driver_label": DRIVER_LABELS[driver],
                    "Loss_area_ha": inside_loss,
                    "Land_area_ha": pa_area,
                    "Absolute_density_pct": inside_loss / pa_area * 100.0 if pa_area > 0 else 0,
                    "Relative_composition_pct": (
                        inside_loss / inside_attributed_total * 100.0
                        if inside_attributed_total > 0 else 0
                    ),
                },
                {
                    "Status": "Non-PA land",
                    "Driver": driver,
                    "Driver_label": DRIVER_LABELS[driver],
                    "Loss_area_ha": outside_loss,
                    "Land_area_ha": nonpa_area,
                    "Absolute_density_pct": outside_loss / nonpa_area * 100.0 if nonpa_area > 0 else 0,
                    "Relative_composition_pct": (
                        outside_loss / outside_attributed_total * 100.0
                        if outside_attributed_total > 0 else 0
                    ),
                },
            ]
        )
    return pd.DataFrame.from_records(records)


def add_panel_letter(ax: plt.Axes, letter: str) -> None:
    ax.text(
        -0.11, 1.045, letter, transform=ax.transAxes,
        fontsize=fs(FS_CMP_LETTER), fontweight="bold", ha="left", va="top",
    )


def make_comparison_figure(stats: pd.DataFrame, national: pd.DataFrame) -> None:
    """Review item 6: paired PA vs non-PA comparison on a common scale,
    plus item 7: absolute density and relative composition reported separately.
    """
    fig = plt.figure(figsize=(12.8, 13.2), facecolor="white")
    grid = GridSpec(
        2, 2, width_ratios=[1.38, 1.0], height_ratios=[1.08, 0.80],
        left=0.135, right=0.985, top=0.94, bottom=0.17,
        wspace=0.46, hspace=1.05, figure=fig,
    )
    ax_pair = fig.add_subplot(grid[:, 0])
    ax_density = fig.add_subplot(grid[0, 1])
    ax_composition = fig.add_subplot(grid[1, 1])

    # --- Panel a: province-level paired comparison, one common numeric scale ---
    ordered = stats.sort_values("OutsidePA_Total_density_pct", ascending=False).copy()
    y = np.arange(len(ordered))
    nonpa = ordered["OutsidePA_Total_density_pct"].to_numpy(float)
    pa = ordered["InsidePA_Total_density_pct"].to_numpy(float)
    positives = np.concatenate([nonpa[nonpa > 0], pa[pa > 0]])
    lower = float(positives.min()) / 2.0
    nonpa_plot = np.where(nonpa > 0, nonpa, lower)
    pa_plot = np.where(pa > 0, pa, lower)
    for yi, x1, x2 in zip(y, nonpa_plot, pa_plot):
        ax_pair.plot([x1, x2], [yi, yi], color="#C6CCD2", lw=1.2, zorder=1)
    ax_pair.scatter(
        nonpa_plot, y, s=62, color=STATUS_COLORS["Non-PA land"],
        edgecolor="white", linewidth=0.45, zorder=3, label="Non-PA land",
    )
    ax_pair.scatter(
        pa_plot, y, s=62, color=STATUS_COLORS["Protected areas"],
        edgecolor="white", linewidth=0.45, zorder=4, label="Protected areas",
    )
    zero_rows = np.where(pa <= 0)[0]
    if len(zero_rows):
        ax_pair.scatter(
            np.full(len(zero_rows), lower), zero_rows, s=68, marker="x",
            color=STATUS_COLORS["Protected areas"], linewidth=0.8, zorder=5,
        )
    ax_pair.set_xscale("log")
    ax_pair.set_xlim(lower * 0.75, max(nonpa.max(), pa.max()) * 1.35)
    ax_pair.set_yticks(y)
    ax_pair.set_yticklabels(ordered["Province_EN"], fontsize=fs(FS_CMP_TICK))
    ax_pair.invert_yaxis()
    ax_pair.set_xlabel(
        "Cumulative forest-loss area fraction\n(% of land area), 2001–2024",
        fontsize=fs(FS_CMP_AXIS_LABEL),
    )
    ax_pair.set_title(
        "Province-level paired comparison",
        fontsize=fs(FS_CMP_TITLE), fontweight="bold",
    )
    ax_pair.grid(axis="x", which="both", color="#E4E7EB", lw=0.45)
    ax_pair.legend(loc="lower right", fontsize=fs(FS_CMP_LEGEND), markerscale=1.1)
    ax_pair.tick_params(axis="x", labelsize=fs(FS_CMP_TICK))
    ax_pair.spines["left"].set_visible(False)
    add_panel_letter(ax_pair, "a")

    # --- Panel b: driver-specific ABSOLUTE density ----------------------------
    x = np.arange(len(DRIVERS))
    width = 0.38
    nonpa_density = [
        float(
            national.loc[
                (national["Status"] == "Non-PA land") & (national["Driver"] == d),
                "Absolute_density_pct",
            ].iloc[0]
        )
        for d in DRIVERS
    ]
    pa_density = [
        float(
            national.loc[
                (national["Status"] == "Protected areas") & (national["Driver"] == d),
                "Absolute_density_pct",
            ].iloc[0]
        )
        for d in DRIVERS
    ]
    ax_density.bar(
        x - width / 2, nonpa_density, width=width,
        color=STATUS_COLORS["Non-PA land"], label="Non-PA land",
    )
    ax_density.bar(
        x + width / 2, pa_density, width=width,
        color=STATUS_COLORS["Protected areas"], label="Protected areas",
    )
    ax_density.set_yscale("log")
    ax_density.set_xticks(x)
    ax_density.set_xticklabels(
        [DRIVER_LABELS[d] for d in DRIVERS],
        rotation=90, ha="center", va="top", fontsize=fs(FS_CMP_TICK),
    )
    ax_density.set_ylabel(
        "Driver-specific absolute density (%)", fontsize=fs(FS_CMP_AXIS_LABEL),
    )
    ax_density.set_title(
        "Absolute density: driver loss / land area",
        fontsize=fs(FS_CMP_TITLE), fontweight="bold",
    )
    ax_density.tick_params(axis="y", labelsize=fs(FS_CMP_TICK))
    ax_density.grid(axis="y", which="both", color="#E4E7EB", lw=0.45)
    ax_density.legend(loc="upper right", fontsize=fs(FS_CMP_LEGEND))
    add_panel_letter(ax_density, "b")

    # --- Panel c: RELATIVE composition, two 100% stacked bars ------------------
    statuses = ["Non-PA land", "Protected areas"]
    y_bar = np.array([1, 0])
    left = np.zeros(2)
    light_text_drivers = {
        "Logging", "Wildfire", "Settlements_Infrastructure", "Hard_Commodities",
    }
    for driver in DRIVERS:
        values = np.array(
            [
                float(
                    national.loc[
                        (national["Status"] == status) & (national["Driver"] == driver),
                        "Relative_composition_pct",
                    ].iloc[0]
                )
                for status in statuses
            ]
        )
        bars = ax_composition.barh(
            y_bar, values, left=left, height=0.52,
            color=DRIVER_COLORS[driver], label=DRIVER_LABELS[driver],
            edgecolor="white", linewidth=0.35,
        )
        for rect, value, start in zip(bars, values, left):
            if value >= 6.0:
                ax_composition.text(
                    start + value / 2, rect.get_y() + rect.get_height() / 2,
                    f"{value:.0f}%", ha="center", va="center",
                    fontsize=fs(FS_CMP_BAR_VALUE),
                    color="white" if driver in light_text_drivers else "#111111",
                    fontweight="bold",
                )
        left += values
    ax_composition.set_xlim(0, 100)
    ax_composition.set_yticks(y_bar)
    ax_composition.set_yticklabels(statuses, fontsize=fs(FS_CMP_TICK))
    ax_composition.set_xlabel(
        "Share of driver-attributed forest loss (%)", fontsize=fs(FS_CMP_AXIS_LABEL),
    )
    ax_composition.set_title(
        "Relative composition: driver loss / attributed loss",
        fontsize=fs(FS_CMP_TITLE), fontweight="bold",
    )
    ax_composition.tick_params(axis="x", labelsize=fs(FS_CMP_TICK))
    ax_composition.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2,
        fontsize=fs(FS_CMP_LEGEND * 0.88), handlelength=1.3, columnspacing=1.4,
    )
    add_panel_letter(ax_composition, "c")

    fig.text(
        0.31, 0.035,
        "Descriptive comparison of contrasting spatial patterns and differences "
        "in driver composition; no causal effect of protected-area designation "
        "is estimated.",
        ha="center", va="center", fontsize=fs(FS_FOOTNOTE), color="#555555",
    )
    save_figure(fig, "Figure_PA_Loss_Revised_Comparisons")


# =============================================================================
# 11. Source data and metadata
# =============================================================================
def export_source_data(stats: pd.DataFrame, national: pd.DataFrame) -> None:
    province_columns = [
        "Province", "_norm", "Province_EN", "Province_Area_ha", "PA_Area_ha",
        "NonPA_Area_ha", "OutsidePA_Total_ha", "InsidePA_Total_ha",
        "OutsidePA_Attributed_Total_ha", "InsidePA_Attributed_Total_ha",
        "OutsidePA_Total_density_pct", "InsidePA_Total_density_pct",
    ]
    for mode in ("OutsidePA", "InsidePA"):
        for driver in DRIVERS:
            province_columns.extend(
                [
                    f"{mode}_{driver}_ha",
                    f"{mode}_{driver}_density_pct",
                    f"{mode}_{driver}_composition_pct",
                ]
            )
    stats[province_columns].to_csv(
        SOURCE_DATA_DIR / "province_pa_nonpa_metrics.csv",
        index=False, encoding="utf-8-sig",
    )
    national.to_csv(
        SOURCE_DATA_DIR / "national_driver_absolute_and_relative_metrics.csv",
        index=False, encoding="utf-8-sig",
    )


def write_run_metadata(
    args: argparse.Namespace,
    scale: dict[str, float],
    stats: pd.DataFrame,
) -> None:
    metadata = {
        "run_timestamp": RUN_TIMESTAMP,
        "output_dir": str(OUTPUT_DIR),
        "inputs": {
            "csv": str(args.csv),
            "pa_shapefile": str(args.pa_shp),
            "map_directory": str(args.map_dir),
        },
        "definitions": {
            "inside_total_density_pct": "InsidePA_Total_ha / PA_Area_ha * 100",
            "outside_total_density_pct": "OutsidePA_Total_ha / NonPA_Area_ha * 100",
            "driver_absolute_density_pct": "driver loss area / land area of that stratum * 100",
            "driver_relative_composition_pct": "driver loss area / sum of the seven driver-attributed loss areas * 100",
            "note": (
                "The denominator is LAND area, not year-2000 forest area. "
                "This is a cumulative area fraction, not an annual loss rate."
            ),
        },
        "encoding_choices": {
            "province_fill": "total loss density, common log colour scale across panels a and b",
            "pie_size": "constant; carries no information",
            "pie_sectors": "within-province relative driver composition",
            "panel_layout": "vertical stack (2 rows x 1 column)",
            "bold_outline": f"top {TOP_N} provinces by loss density within that panel",
        },
        "common_map_scale": scale,
        "font_scale": FONT_SCALE,
        "map_typography": {
            "graticule_base_pt": FS_GRATICULE,
            "panel_title_base_pt": FS_PANEL_TITLE,
            "province_normal_base_pt": FS_PROVINCE_NORM,
            "province_top_base_pt": FS_PROVINCE_TOP,
            "colorbar_label_base_pt": FS_COLORBAR_LABEL,
            "colorbar_tick_base_pt": FS_COLORBAR_TICK,
            "note_base_pt": FS_MAP_NOTE,
            "legend_base_pt": FS_MAP_LEGEND,
        },
        "map_layout": {
            "figsize_inches": MAP_FIGSIZE,
            "subplot_bottom": MAP_SUBPLOT_BOTTOM,
            "panel_hspace": MAP_PANEL_HSPACE,
            "panel_title_pad_pt": MAP_PANEL_TITLE_PAD_PT,
            "note_y": MAP_NOTE_Y,
            "colorbar_bottom": MAP_COLORBAR_BOTTOM,
            "colorbar_height": MAP_COLORBAR_HEIGHT,
            "legend_y": MAP_LEGEND_Y,
        },
        "scs_inset_bounds": {
            "left": SCS_INSET_LEFT,
            "bottom": SCS_INSET_BOTTOM,
            "width": SCS_INSET_WIDTH,
            "height": SCS_INSET_HEIGHT,
        },
        "claim_boundary": (
            "Descriptive comparison of contrasting spatial patterns and "
            "differences in driver composition. No causal PA effect estimated."
        ),
        "province_count": int(len(stats)),
        "software": {
            "python": sys.version,
            "pandas": pd.__version__,
            "geopandas": gpd.__version__,
            "matplotlib": mpl.__version__,
            "numpy": np.__version__,
        },
    }
    with (OUTPUT_DIR / "run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)


# =============================================================================
# 12. Main
# =============================================================================
def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    apply_overrides(args)
    out_dir = setup_output_dirs(args)
    print(f"Output folder for this run: {out_dir}")

    province_path = args.map_dir / "省.shp"
    boundary_path = args.map_dir / "海上陆地国界线.shp"
    nine_path = args.map_dir / "九段线（独）.shp"
    undefined_path = args.map_dir / "未定国界.shp"

    print("Preparing province, PA, and forest-loss metrics...")
    stats, provinces = prepare_data(args.csv, args.pa_shp, province_path)
    boundary = read_vector(boundary_path) if boundary_path.exists() else None
    nine_dash = read_vector(nine_path) if nine_path.exists() else None
    undefined = read_vector(undefined_path) if undefined_path.exists() else None

    national = make_national_driver_summary(stats)
    export_source_data(stats, national)

    print("Rendering revised provincial maps...")
    scale = make_revised_maps(stats, provinces, boundary, nine_dash, undefined)
    print("Rendering paired and driver-metric comparisons...")
    make_comparison_figure(stats, national)
    write_run_metadata(args, scale, stats)

    # Keep an exact copy of the core CSV input alongside the figures.
    input_copy = SOURCE_DATA_DIR / Path(args.csv).name
    if not input_copy.exists():
        shutil.copy2(args.csv, input_copy)

    print(f"Completed. Everything for this run is in: {out_dir}")
    print(f"  font_scale = {FONT_SCALE}")
    print(
        "  SCS inset (fraction of panel): "
        f"left={SCS_INSET_LEFT}, bottom={SCS_INSET_BOTTOM}, "
        f"width={SCS_INSET_WIDTH}, height={SCS_INSET_HEIGHT}"
    )
    print(
        "  Common map scale: "
        f"{scale['common_vmin_pct']:.6g}% to {scale['common_vmax_pct']:.6g}%"
    )
    print(
        "  Map layout: "
        f"hspace={MAP_PANEL_HSPACE}, subplot_bottom={MAP_SUBPLOT_BOTTOM}, "
        f"note_y={MAP_NOTE_Y}, colorbar_bottom={MAP_COLORBAR_BOTTOM}, "
        f"legend_y={MAP_LEGEND_Y}"
    )
    print(
        "  Map font bases: "
        f"graticule={FS_GRATICULE}, title={FS_PANEL_TITLE}, "
        f"province={FS_PROVINCE_NORM}/{FS_PROVINCE_TOP}, "
        f"colorbar={FS_COLORBAR_TICK}/{FS_COLORBAR_LABEL}"
    )
    return out_dir


# 在 Jupyter 里：直接把整段粘到一个 cell 运行即可。
# argv=[] 表示忽略 kernel 的启动参数，全部用上面的 DEFAULT_* 路径。
if __name__ == "__main__":
    main(argv=[])
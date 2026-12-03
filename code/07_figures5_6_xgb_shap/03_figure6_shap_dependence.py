# -*- coding: utf-8 -*-
"""
Figure 6 — Inside/outside PA model comparison of SHAP dependence  v4.7
======================================================================

v4.6 → v4.7 主要修改
-------------------
1. 删除旧的因果暗示词：
     "Logging — Squeeze"  -> "Logging model comparison"
     "Wildfire — Expose"  -> "Wildfire model comparison"
   独立 panel 标题同步改为非因果表述。

2. 所有 Figure 6 的字号与关键空隙参数集中到代码前部：
   - 画布尺寸
   - 四周边距
   - 行/列间距
   - 顶部图例位置
   - 两个 driver 行标签位置
   - panel 字母位置
   - x/y 轴 label padding
   后续只需要调这一块，不需要再进入绘图函数找数字。

3. 字体仍用 Arial / Helvetica 风格 sans-serif。
   本版没有把所有字号机械翻倍：12-panel 主图若直接 2× 会产生严重重叠。
   默认采用“可读性优先、接近 Nature 风格层级”的放大方案，并保留集中参数供继续微调。

4. 科学计算保持不变：
   - 模型、SHAP 数据
   - LOWESS
   - bootstrap CI
   - Spearman rho / delta rho
   - 颜色与统计逻辑
   均未修改。
"""

import os
import time
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="findfont")
warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import xgboost as xgb
import shap
from scipy.stats import spearmanr

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from statsmodels.nonparametric.smoothers_lowess import lowess


# =============================================================================
# 路径配置
# =============================================================================

V45113_DIR = str(config.XGB_DIR)

_TS = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = os.path.join(
    config.OUTPUT_ROOT,
    "fig6",
    f"figure6_v48_unitfix_{_TS}"
)

SHAP_SAMPLE_PER_GROUP = 80_000
RNG_SEED = 42

USE_BOOTSTRAP_CI    = True
BOOTSTRAP_N_ITER    = 100
BOOTSTRAP_SUBSAMPLE = 5_000
BOOTSTRAP_SEED      = 2026


# =============================================================================
# ★★★ Figure 6 字号 + 所有关键空隙集中调整区 ★★★
# =============================================================================
# 以后主要改这一块即可。
#
# Nature 风格原则：
# - Arial / Helvetica 类 sans-serif
# - 保持清晰的层级，不让标题、统计量和刻度互相竞争
# - 不建议把 12-panel 图所有字号直接乘 2；那会导致大量重叠
#
# ---------------------------------------------------------------------
# A. 字号
# ---------------------------------------------------------------------
# 调整方向：数字增大 -> 对应文字更大；数字减小 -> 更小。
#
# 本版相对 v4.6 采取“适度放大 + 层级更清楚”，不是机械 2×。
FS_PANEL_LETTER = 24.0   # a–l panel 字母；想更大 -> +2
FS_AXIS_LABEL   = 18.0   # x 轴 feature 名 + 单位；想更大 -> +1~2
FS_TICK         = 16.0   # x/y tick；想更大 -> +1
FS_STAT_RHO     = 17.0   # rho
FS_STAT_DELTA   = 18.0   # delta rho
FS_ROW_LABEL    = 22.0   # 左侧 "Logging model comparison" / "Wildfire model comparison"
FS_LEGEND       = 17.0   # 顶部图例
FS_NEG_DAGGER   = 28.0
FS_YLABEL       = 18.0   # "SHAP value (log-odds)"
FS_INDIV_TITLE  = 20.0   # 独立 panel 标题

# ---------------------------------------------------------------------
# B. 主图画布尺寸
# ---------------------------------------------------------------------
# 宽度增加 -> 每个 panel 横向更宽，长 xlabel 更不容易撞邻列。
# 高度增加 -> 行间空间更充裕，字体放大后更安全。
FIG_WIDTH_IN  = 12.8
FIG_HEIGHT_IN = 15.8
FIG_DPI       = 150
FIGSIZE_IN    = (FIG_WIDTH_IN, FIG_HEIGHT_IN)

# ---------------------------------------------------------------------
# C. GridSpec 四周边距（figure fraction，0~1）
# ---------------------------------------------------------------------
# LEFT 增大  -> 所有 panel 向右收，左侧行标签/ylabel 空间增加
# LEFT 减小  -> panel 向左扩
GS_LEFT   = 0.115
# RIGHT 增大 -> panel 向右扩；过大可能贴边
GS_RIGHT  = 0.985
# TOP 增大   -> 第一排 panel 向上，更靠近顶部 legend
# TOP 减小   -> 给顶部 legend 更多空间
GS_TOP    = 0.895
# BOTTOM 增大 -> 最后一排 panel 往上，底部留白增加
# BOTTOM 减小 -> 最后一排 panel 往下扩
GS_BOTTOM = 0.050

# ---------------------------------------------------------------------
# D. 12 个 panel 之间的空隙
# ---------------------------------------------------------------------
# HSPACE 增大 -> 上下两排距离更大
# HSPACE 减小 -> 上下两排更紧
GS_HSPACE = 0.36
# WSPACE 增大 -> 三列之间更宽，适合字号较大/长 xlabel
# WSPACE 减小 -> panel 更宽，但邻列文字更容易碰撞
GS_WSPACE = 0.30

# ---------------------------------------------------------------------
# E. 顶部 legend
# ---------------------------------------------------------------------
# LEGEND_Y 增大 -> legend 往上
# LEGEND_Y 减小 -> legend 往下、靠近第一排 panel
LEGEND_X = 0.50
LEGEND_Y = 0.982
LEGEND_NCOL = 3
LEGEND_HANDLE_LENGTH = 2.8
LEGEND_COLUMN_SPACING = 1.55

# ---------------------------------------------------------------------
# F. 左侧两个 driver 行标签
# ---------------------------------------------------------------------
# X 增大 -> 标签向右、靠近 y 轴标题
# X 减小 -> 标签向左
ROW_LABEL_X = 0.017
#
# Y 增大 -> 对应行标签往上；Y 减小 -> 往下
ROW_LABEL_Y_LOGGING  = 0.700
ROW_LABEL_Y_WILDFIRE = 0.247
ROW_LABEL_ROTATION = 90

# ---------------------------------------------------------------------
# G. panel 字母 a–l 的局部位置（axes fraction）
# ---------------------------------------------------------------------
# X 更负 -> 字母往左；增大 -> 往右
PANEL_LETTER_X = -0.20
# Y 增大 -> 字母往上；减小 -> 往下
PANEL_LETTER_Y = 1.06

# ---------------------------------------------------------------------
# H. 轴标题与轴之间的空隙（point）
# ---------------------------------------------------------------------
# 增大 -> label 离坐标轴更远；减小 -> 更贴近坐标轴
X_LABEL_PAD_PT = 7
Y_LABEL_PAD_PT = 8

# ---------------------------------------------------------------------
# I. 独立 panel
# ---------------------------------------------------------------------
INDIV_FIGSIZE = (6.2, 5.0)
INDIV_TITLE_PAD_PT = 14

# =============================================================================
# 配色 NPG
# =============================================================================

COLOR_INSIDE       = "#3C5488"
COLOR_OUTSIDE      = "#E64B35"
COLOR_SCATTER_IN   = "#8DA0BC"
COLOR_SCATTER_OUT  = "#D9A89C"
COLOR_NEUTRAL      = "#222222"
COLOR_NEG_BG       = "#F4F4F4"
COLOR_LOG_LBL      = "#3C5488"
COLOR_FIRE_LBL     = "#E64B35"

LOWESS_LW     = 3.2
SCATTER_SIZE  = 1.2
SCATTER_ALPHA = 0.08
CI_ALPHA      = 0.28
SHOW_SCATTER  = True
LOWESS_FRAC   = 0.4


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
# HIGHLIGHT_FEATURES (与 v4.5 一致)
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
# 模型路径
# =============================================================================

PARQUET_PATH = os.path.join(V45113_DIR, "pixel_level_features.parquet")

MODEL_PATHS = {
    ("InsidePA",  "Logging"):  os.path.join(V45113_DIR, "InsidePA",  "logging",  "model_Logging_final.json"),
    ("InsidePA",  "Wildfire"): os.path.join(V45113_DIR, "InsidePA",  "wildfire", "model_Wildfire_final.json"),
    ("OutsidePA", "Logging"):  os.path.join(V45113_DIR, "OutsidePA", "logging",  "model_Logging_final.json"),
    ("OutsidePA", "Wildfire"): os.path.join(V45113_DIR, "OutsidePA", "wildfire", "model_Wildfire_final.json"),
}

INSIDE_ZONES  = {1}
OUTSIDE_ZONES = set(range(2, 14))


# =============================================================================
# 显示名 / 单位 — ★ v4.6 缩短最长的三个 + Population 单位
# =============================================================================

FEATURE_NICE = {
    "dist_to_road_km":            "Distance to road",
    "dist_to_cropland_km":        "Distance to cropland",
    "travel_time_min":            "Travel time",
    "population_lt_mean":         "Pop. density",         # v4.5: "Population density"
    "population_land_lt_mean":    "Pop. (land-masked)",
    "nightlight_lt_mean":         "Nightlight intensity",
    "lst_day_mean_lt_mean":       "LST day",
    "lst_night_mean_lt_mean":     "LST night",
    "lst_diurnal_range_lt_mean":  "LST diurnal range",
    "et_sum_lt_mean":             "ET sum",               # v4.5: "Evapotranspiration sum"
    "et_pet_ratio_lt_mean":       "ET / PET ratio",
    "pet_sum_lt_mean":            "PET sum",              # v4.5: "Potential ET sum"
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

FEATURE_UNITS = {
    "dist_to_road_km":            "km",
    "dist_to_cropland_km":        "km",
    "travel_time_min":            "min",
    "population_lt_mean":         "km$^{-2}$",        # [audit] 上标改用 mathtext，原 Unicode 上标在 Arial 中缺字; v4.5: "persons km⁻²"
    "population_land_lt_mean":    "persons km$^{-2}$",
    "nightlight_lt_mean":         "nW cm$^{-2}$ sr$^{-1}$",
    "lst_day_mean_lt_mean":       "\u00b0C",
    "lst_night_mean_lt_mean":     "\u00b0C",
    "lst_diurnal_range_lt_mean":  "\u00b0C",
    "et_sum_lt_mean":             "mm yr$^{-1}$",
    "et_pet_ratio_lt_mean":       "\u2014",
    "pet_sum_lt_mean":            "mm yr$^{-1}$",
    "water_deficit_lt_mean":      "mm",
    "ndvi_mean_lt_mean":          "\u2014",
    "evi_mean_lt_mean":           "\u2014",
    "agb_mean_lt_mean":           "Mg ha$^{-1}$",
    "treecover2000":              "%",
    "elevation":                  "m",
    "slope":                      "\u00b0",
    "aspect_cos":                 "\u2014",
    "aspect_sin":                 "\u2014",
}


# =============================================================================
# 工具函数 (与 v4.5 一致)
# =============================================================================

def load_model(model_path):
    booster = xgb.Booster()
    booster.load_model(model_path)
    feat_names = booster.feature_names
    if feat_names is None:
        feat_names = list(TRAINING_FEATURE_ORDER)
        if booster.num_features() != len(feat_names):
            raise ValueError(
                f"\u6a21\u578b\u671f\u671b {booster.num_features()} \u7279\u5f81, "
                f"TRAINING_FEATURE_ORDER \u6709 {len(feat_names)}"
            )
        booster.feature_names = list(feat_names)
    return booster, list(feat_names)


def compute_shap_subset(model_path, df_zone, n_max, rng):
    booster, feat_names = load_model(model_path)
    missing = [c for c in feat_names if c not in df_zone.columns]
    if missing:
        raise KeyError(f"parquet \u7f3a\u5c11\u5217: {missing}")
    X_full = df_zone[feat_names]
    if len(X_full) > n_max:
        idx = rng.choice(len(X_full), n_max, replace=False)
        X_sub = X_full.iloc[idx].reset_index(drop=True)
    else:
        X_sub = X_full.reset_index(drop=True)
    explainer = shap.TreeExplainer(booster)
    shap_vals = explainer.shap_values(X_sub)
    if isinstance(shap_vals, np.ndarray) and shap_vals.shape[1] == X_sub.shape[1] + 1:
        shap_vals = shap_vals[:, :-1]
    print(f"    \u671f\u671b\u7279\u5f81: {booster.num_features()}  \u5b9e\u9645\u5217: {len(feat_names)}  \u2713")
    return X_sub, shap_vals, feat_names


def common_xrange(x_in, x_out, q=(1, 99)):
    arrs = []
    for x in [x_in, x_out]:
        x = np.asarray(x, dtype=float)
        x = x[np.isfinite(x)]
        if len(x):
            arrs.append(x)
    if not arrs:
        return 0.0, 1.0
    cat = np.concatenate(arrs)
    return tuple(np.percentile(cat, q))


def lowess_single(x, y, frac=LOWESS_FRAC, n_grid=200, x_grid=None):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 100:
        return None, None
    if x_grid is None:
        lo, hi = np.percentile(x, [1, 99])
        if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
            return None, None
        x_grid = np.linspace(lo, hi, n_grid)
    try:
        sm = lowess(y, x, frac=frac, it=1, return_sorted=True)
        ys = np.interp(x_grid, sm[:, 0], sm[:, 1])
        return x_grid, ys
    except Exception:
        return None, None


def bootstrap_lowess_ci(x, y, frac=LOWESS_FRAC, n_boot=BOOTSTRAP_N_ITER,
                         n_sub=BOOTSTRAP_SUBSAMPLE, n_grid=200, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 100:
        return None, None, None, None, np.nan
    lo, hi = np.percentile(x, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        return None, None, None, None, np.nan
    xs = np.linspace(lo, hi, n_grid)
    rho, _ = spearmanr(x, y)
    rho = float(rho) if np.isfinite(rho) else np.nan
    n_center = min(n_sub * 2, len(x))
    idx_c = rng.choice(len(x), n_center, replace=False)
    _, center_curve = lowess_single(x[idx_c], y[idx_c], frac=frac, x_grid=xs)
    if center_curve is None:
        return None, None, None, None, rho
    n_use = min(n_sub, len(x))
    boot_curves = []
    for _ in range(n_boot):
        idx = rng.choice(len(x), n_use, replace=True)
        _, ys_b = lowess_single(x[idx], y[idx], frac=frac, x_grid=xs)
        if ys_b is not None:
            boot_curves.append(ys_b)
    if len(boot_curves) < n_boot * 0.5:
        return xs, center_curve, center_curve, center_curve, rho
    boot_arr = np.array(boot_curves)
    lo_curve = np.percentile(boot_arr, 2.5,  axis=0)
    hi_curve = np.percentile(boot_arr, 97.5, axis=0)
    return xs, center_curve, lo_curve, hi_curve, rho


# =============================================================================
# 单 panel 绘制 (与 v4.5 一致)
# =============================================================================

def draw_panel(ax, feature, driver,
               x_in, y_in, x_out, y_out,
               panel_letter=None,
               is_borderline_finding=False,
               rng=None):

    if is_borderline_finding:
        ax.set_facecolor(COLOR_NEG_BG)

    if SHOW_SCATTER:
        ax.scatter(x_in,  y_in,  s=SCATTER_SIZE, alpha=SCATTER_ALPHA,
                   color=COLOR_SCATTER_IN,  rasterized=True, zorder=1, linewidths=0)
        ax.scatter(x_out, y_out, s=SCATTER_SIZE, alpha=SCATTER_ALPHA,
                   color=COLOR_SCATTER_OUT, rasterized=True, zorder=1, linewidths=0)

    if USE_BOOTSTRAP_CI:
        xs_i, mu_i, lo_i, hi_i, rho_i = bootstrap_lowess_ci(x_in,  y_in,  rng=rng)
        xs_o, mu_o, lo_o, hi_o, rho_o = bootstrap_lowess_ci(x_out, y_out, rng=rng)
    else:
        xs_i, mu_i = lowess_single(x_in,  y_in)
        xs_o, mu_o = lowess_single(x_out, y_out)
        def _rho(x, y):
            m = np.isfinite(x) & np.isfinite(y)
            return float(spearmanr(x[m], y[m])[0]) if m.sum() > 10 else np.nan
        rho_i, rho_o = _rho(x_in, y_in), _rho(x_out, y_out)
        lo_i = hi_i = mu_i
        lo_o = hi_o = mu_o

    if xs_i is not None:
        if USE_BOOTSTRAP_CI and lo_i is not None:
            ax.fill_between(xs_i, lo_i, hi_i,
                            color=COLOR_INSIDE, alpha=CI_ALPHA, lw=0, zorder=4)
        ax.plot(xs_i, mu_i, color=COLOR_INSIDE, lw=LOWESS_LW,
                solid_capstyle="round", zorder=10)

    if xs_o is not None:
        if USE_BOOTSTRAP_CI and lo_o is not None:
            ax.fill_between(xs_o, lo_o, hi_o,
                            color=COLOR_OUTSIDE, alpha=CI_ALPHA, lw=0, zorder=4)
        ax.plot(xs_o, mu_o, color=COLOR_OUTSIDE, lw=LOWESS_LW,
                linestyle=(0, (5.5, 2.5)), zorder=10)

    ax.axhline(0, color="grey", lw=0.6, ls=":", alpha=0.6, zorder=2)

    lo_x, hi_x = common_xrange(x_in, x_out)
    ax.set_xlim(lo_x, hi_x)

    if not np.isnan(rho_i):
        ax.text(0.04, 0.96, f"\u03c1 = {rho_i:+.2f}",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=FS_STAT_RHO, color=COLOR_INSIDE, fontweight="bold")
    if not np.isnan(rho_o):
        ax.text(0.04, 0.86, f"\u03c1 = {rho_o:+.2f}",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=FS_STAT_RHO, color=COLOR_OUTSIDE, fontweight="bold")
    if not np.isnan(rho_i) and not np.isnan(rho_o):
        delta = rho_o - rho_i
        ax.text(0.96, 0.04, f"\u0394\u03c1 = {delta:+.2f}",
                transform=ax.transAxes, ha="right", va="bottom",
                fontsize=FS_STAT_DELTA, color=COLOR_NEUTRAL, fontweight="bold")

    if is_borderline_finding:
        ax.text(0.96, 0.96, "\u2020",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=FS_NEG_DAGGER, color="#666", fontweight="bold")

    nice = FEATURE_NICE.get(feature, feature)
    unit = FEATURE_UNITS.get(feature, "\u2014")
    xlab = nice + (f"  ({unit})" if unit and unit != "\u2014" else "")
    ax.set_xlabel(xlab, fontsize=FS_AXIS_LABEL, labelpad=X_LABEL_PAD_PT)

    if panel_letter:
        ax.text(PANEL_LETTER_X, PANEL_LETTER_Y, panel_letter,
                transform=ax.transAxes, ha="left", va="bottom",
                fontsize=FS_PANEL_LETTER, fontweight="bold", color="black")

    ax.tick_params(labelsize=FS_TICK, length=3.5, width=0.8)
    ax.grid(True, alpha=0.18, linestyle=":", linewidth=0.5)

    for s in ["top", "right", "left", "bottom"]:
        ax.spines[s].set_visible(True)
        ax.spines[s].set_linewidth(0.9)

    return rho_i, rho_o


# =============================================================================
# 合并主图 — ★ v4.6 修复重叠
# =============================================================================

def plot_figure6(shap_data, out_dir):
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"]  = 42
    plt.rcParams["axes.linewidth"] = 0.9

    fig = plt.figure(figsize=FIGSIZE_IN, dpi=FIG_DPI)

    # ★ v4.6 几何
    gs = gridspec.GridSpec(
        4, 3, figure=fig,
        hspace=GS_HSPACE,
        wspace=GS_WSPACE,
        left=GS_LEFT,
        right=GS_RIGHT,
        top=GS_TOP,
        bottom=GS_BOTTOM,
    )

    panel_letters = list("abcdefghijkl")
    rng_boot      = np.random.default_rng(BOOTSTRAP_SEED)
    stats_rows    = []
    panel_idx     = 0

    for driver_block, driver in enumerate(["Logging", "Wildfire"]):
        feats = HIGHLIGHT_FEATURES[driver]
        X_in,  shap_in,  fn_in  = shap_data[("InsidePA",  driver)]
        X_out, shap_out, fn_out = shap_data[("OutsidePA", driver)]

        for i, feat in enumerate(feats):
            row = driver_block * 2 + (i // 3)
            col = i % 3
            ax  = fig.add_subplot(gs[row, col])

            i_in  = fn_in.index(feat)  if feat in fn_in  else None
            i_out = fn_out.index(feat) if feat in fn_out else None
            if i_in is None or i_out is None:
                ax.text(0.5, 0.5, f"{feat}\n(not in model)",
                        ha="center", va="center", transform=ax.transAxes,
                        fontsize=10, color="grey")
                ax.set_axis_off()
                panel_idx += 1
                continue

            x_in_v  = X_in[feat].values
            y_in_v  = shap_in[:, i_in]
            x_out_v = X_out[feat].values
            y_out_v = shap_out[:, i_out]

            letter    = panel_letters[panel_idx]
            is_border = (driver, feat) in BORDERLINE_FINDING

            print(f"      panel {letter}: {FEATURE_NICE.get(feat, feat)}", end="", flush=True)
            t1 = time.time()

            rho_i, rho_o = draw_panel(
                ax, feat, driver,
                x_in_v, y_in_v, x_out_v, y_out_v,
                panel_letter=letter,
                is_borderline_finding=is_border,
                rng=rng_boot,
            )
            print(f"  ({time.time()-t1:.1f}s)")

            stats_rows.append({
                "panel":              letter,
                "driver":             driver,
                "feature":            feat,
                "feature_nice":       FEATURE_NICE.get(feat, feat),
                "rho_inside":         rho_i,
                "rho_outside":        rho_o,
                "delta_rho":          (rho_o - rho_i)
                                      if (np.isfinite(rho_i) and np.isfinite(rho_o))
                                      else np.nan,
                "n_inside":           len(x_in_v),
                "n_outside":          len(x_out_v),
                "borderline_finding": is_border,
                "model_version":      "v4.5.11.3",
                "script_version":     "v4.7",
            })

            if col == 0:
                ax.set_ylabel(
                    "SHAP value (log-odds)",
                    fontsize=FS_YLABEL,
                    fontweight="normal",
                    labelpad=Y_LABEL_PAD_PT,
                )
            panel_idx += 1

    # ★ v4.6 Row 标签:位置左移 + y 重新对齐到块中心
    # Logging 块 (rows 0+1) y 中心 = (0.4964 + 0.900)/2 = 0.698
    # Wildfire 块 (rows 2+3) y 中心 = (0.0401 + 0.4438)/2 = 0.242
    fig.text(
        ROW_LABEL_X, ROW_LABEL_Y_LOGGING,
        "Logging model comparison",
        rotation=ROW_LABEL_ROTATION, ha="center", va="center",
        fontsize=FS_ROW_LABEL, fontweight="bold", color=COLOR_LOG_LBL,
    )
    fig.text(
        ROW_LABEL_X, ROW_LABEL_Y_WILDFIRE,
        "Wildfire model comparison",
        rotation=ROW_LABEL_ROTATION, ha="center", va="center",
        fontsize=FS_ROW_LABEL, fontweight="bold", color=COLOR_FIRE_LBL,
    )

    # legend
    legend_handles = [
        Line2D([0], [0], color=COLOR_INSIDE, lw=LOWESS_LW,
               label="Inside PA model"),
        Line2D([0], [0], color=COLOR_OUTSIDE, lw=LOWESS_LW,
               linestyle=(0, (5.5, 2.5)), label="Outside PA model"),
        Patch(facecolor="grey", alpha=CI_ALPHA, edgecolor="none",
              label="95% bootstrap CI"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=COLOR_SCATTER_IN, markersize=8, alpha=0.85,
               label="Inside PA samples"),
        Line2D([0], [0], marker="o", color="w",
               markerfacecolor=COLOR_SCATTER_OUT, markersize=8, alpha=0.85,
               label="Outside PA samples"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(LEGEND_X, LEGEND_Y),
        ncol=LEGEND_NCOL,
        fontsize=FS_LEGEND,
        frameon=True,
        framealpha=0.92,
        edgecolor="#999",
        handlelength=LEGEND_HANDLE_LENGTH,
        columnspacing=LEGEND_COLUMN_SPACING,
    )

    out_png = os.path.join(out_dir, "Figure6_inside_outside_model_comparison_v47.png")
    out_pdf = os.path.join(out_dir, "Figure6_inside_outside_model_comparison_v47.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"\n  \u2713 Figure6_inside_outside_model_comparison_v47.png  (300 dpi)")
    print(f"  \u2713 Figure6_inside_outside_model_comparison_v47.pdf  (vector)")
    return pd.DataFrame(stats_rows)


# =============================================================================
# 独立 panel 导出 (与 v4.5 一致)
# =============================================================================

def plot_individual_panels(shap_data, out_dir):
    """每个 panel 单独存为一张 PNG+PDF"""
    panels_dir = os.path.join(out_dir, "individual_panels")
    os.makedirs(panels_dir, exist_ok=True)

    print(f"\n[Extra] \u751f\u6210 12 \u4e2a\u72ec\u7acb panel \u6587\u4ef6 \u2192 individual_panels/")

    panel_letters = list("abcdefghijkl")
    rng_boot      = np.random.default_rng(BOOTSTRAP_SEED)
    panel_idx     = 0

    for driver in ["Logging", "Wildfire"]:
        feats     = HIGHLIGHT_FEATURES[driver]
        title_color = COLOR_LOG_LBL if driver == "Logging" else COLOR_FIRE_LBL
        X_in,  shap_in,  fn_in  = shap_data[("InsidePA",  driver)]
        X_out, shap_out, fn_out = shap_data[("OutsidePA", driver)]

        for i, feat in enumerate(feats):
            letter = panel_letters[panel_idx]

            i_in  = fn_in.index(feat)  if feat in fn_in  else None
            i_out = fn_out.index(feat) if feat in fn_out else None
            if i_in is None or i_out is None:
                print(f"    panel {letter}: SKIP (not in model)")
                panel_idx += 1
                continue

            x_in_v  = X_in[feat].values
            y_in_v  = shap_in[:, i_in]
            x_out_v = X_out[feat].values
            y_out_v = shap_out[:, i_out]

            print(f"    panel {letter}: {FEATURE_NICE.get(feat, feat)}", end="", flush=True)
            t1 = time.time()

            fig = plt.figure(figsize=INDIV_FIGSIZE, dpi=FIG_DPI)
            ax  = fig.add_subplot(111)

            draw_panel(
                ax, feat, driver,
                x_in_v, y_in_v, x_out_v, y_out_v,
                panel_letter=letter,
                is_borderline_finding=False,
                rng=rng_boot,
            )
            ax.set_ylabel(
                "SHAP value (log-odds)",
                fontsize=FS_YLABEL,
                labelpad=Y_LABEL_PAD_PT,
            )

            ax.set_title(
                f"{driver} model comparison",
                fontsize=FS_INDIV_TITLE,
                fontweight="bold",
                color=title_color,
                pad=INDIV_TITLE_PAD_PT,
            )

            inline_legend = [
                Line2D([0], [0], color=COLOR_INSIDE, lw=LOWESS_LW,
                       label="Inside PA"),
                Line2D([0], [0], color=COLOR_OUTSIDE, lw=LOWESS_LW,
                       linestyle=(0, (5.5, 2.5)), label="Outside PA"),
                Patch(facecolor="grey", alpha=CI_ALPHA, edgecolor="none",
                      label="95% bootstrap CI"),
            ]
            ax.legend(handles=inline_legend, loc="upper right",
                       fontsize=FS_LEGEND - 2, frameon=True, framealpha=0.92,
                       edgecolor="#999", handlelength=2.0,
                       borderaxespad=0.4)

            fname_base = f"panel_{letter}_{driver}_{feat}"
            fig.savefig(os.path.join(panels_dir, fname_base + ".png"),
                        dpi=300, bbox_inches="tight")
            fig.savefig(os.path.join(panels_dir, fname_base + ".pdf"),
                        bbox_inches="tight")
            plt.close(fig)

            print(f"  ({time.time()-t1:.1f}s)")
            panel_idx += 1

    print(f"  \u2713 \u5171\u751f\u6210 {panel_idx} \u4e2a\u72ec\u7acb panel (PNG+PDF) \u2192 {panels_dir}")


# =============================================================================
# Caption
# =============================================================================

def write_caption(stats_df, out_path):
    def _dr(p):
        row = stats_df[stats_df["panel"] == p]
        if row.empty or np.isnan(row.iloc[0]["delta_rho"]):
            return "N/A"
        return f"{row.iloc[0]['delta_rho']:+.2f}"

    text = f"""\
Figure 6 | Inside/outside PA model comparison of feature\u2013susceptibility relationships
==========================================================================
Models : v4.5.11.3
Script : figure6_inside_outside_model_comparison_v47.py
Display wording is descriptive/non-causal: inside-PA and outside-PA model comparison.
Legacy labels 'Squeeze' and 'Expose' were removed from all combined and individual panels.

Panel-by-panel \u0394\u03c1:
  a  ET sum              \u00d7 Logging   \u0394\u03c1 = {_dr("a")}
  b  NDVI                \u00d7 Logging   \u0394\u03c1 = {_dr("b")}
  c  ET / PET ratio      \u00d7 Logging   \u0394\u03c1 = {_dr("c")}
  d  LST day             \u00d7 Logging   \u0394\u03c1 = {_dr("d")}
  e  Elevation           \u00d7 Logging   \u0394\u03c1 = {_dr("e")}
  f  Travel time         \u00d7 Logging   \u0394\u03c1 = {_dr("f")}
  g  PET sum             \u00d7 Wildfire  \u0394\u03c1 = {_dr("g")}
  h  Pop. density        \u00d7 Wildfire  \u0394\u03c1 = {_dr("h")}
  i  NDVI                \u00d7 Wildfire  \u0394\u03c1 = {_dr("i")}
  j  LST night           \u00d7 Wildfire  \u0394\u03c1 = {_dr("j")}
  k  Dist. to cropland   \u00d7 Wildfire  \u0394\u03c1 = {_dr("k")}
  l  Elevation           \u00d7 Wildfire  \u0394\u03c1 = {_dr("l")}

NPG color palette: Inside PA = navy #3C5488; Outside PA = vermillion #E64B35.
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"  \u2713 figure6_caption_v47.txt")


# =============================================================================
# Sanity check
# =============================================================================

def sanity_check():
    print("\n[0/4] Sanity check ...")
    if not os.path.exists(PARQUET_PATH):
        raise FileNotFoundError(f"parquet \u4e0d\u5b58\u5728: {PARQUET_PATH}")
    for k, p in MODEL_PATHS.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"\u6a21\u578b\u4e0d\u5b58\u5728 {k}: {p}")
    for driver, feats in HIGHLIGHT_FEATURES.items():
        for f in feats:
            if f not in TRAINING_FEATURE_ORDER:
                raise ValueError(f"'{f}' \u4e0d\u5728 TRAINING_FEATURE_ORDER!")
    print(f"  \u2713 \u8def\u5f84 / \u7279\u5f81\u540d\u5168\u90e8\u901a\u8fc7")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 68)
    print("  Figure 6 v4.6 \u2014 \u4fee\u590d\u91cd\u53e0 (\u884c\u6807\u7b7e + xlabel \u4e0e panel \u5b57\u6bcd)")
    print("=" * 68)

    sanity_check()
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"\n  V45113_DIR: {V45113_DIR}")
    print(f"  OUT_DIR   : {OUT_DIR}")
    print(f"  \u2605 v4.6 \u6539\u52a8:")
    print(f"    1. GS_LEFT 0.09\u21920.10, \u884c\u6807\u7b7e x 0.025\u21920.013 \u2192 \u4e0d\u518d\u8986\u76d6 y \u8f74\u6807\u9898")
    print(f"    2. WSPACE 0.22\u21920.26, \u7f29\u77ed\u6700\u957f xlabel \u2192 \u4e0d\u518d\u649e panel \u5b57\u6bcd")
    print(f"       ET sum / PET sum / Pop. density (\u539f Evapotranspiration sum \u7b49)")

    print("\n[1/4] \u8bfb parquet ...")
    t0 = time.time()
    df = pd.read_parquet(PARQUET_PATH)
    print(f"  {len(df):,} \u884c, {time.time()-t0:.1f}s")
    df_inside  = df[df["zone_id"].isin(INSIDE_ZONES)]
    df_outside = df[df["zone_id"].isin(OUTSIDE_ZONES)]
    print(f"  InsidePA:  {len(df_inside):>10,}")
    print(f"  OutsidePA: {len(df_outside):>10,}")

    rng = np.random.default_rng(RNG_SEED)
    shap_data = {}
    for (zone, driver), model_path in MODEL_PATHS.items():
        print(f"\n[2/4] {zone:<10} \u00d7 {driver:<8}")
        t1 = time.time()
        df_zone = df_inside if zone == "InsidePA" else df_outside
        X_sub, shap_vals, feat_names = compute_shap_subset(
            model_path, df_zone, SHAP_SAMPLE_PER_GROUP, rng)
        shap_data[(zone, driver)] = (X_sub, shap_vals, feat_names)
        print(f"  \u6837\u672c {len(X_sub):,}, SHAP {time.time()-t1:.1f}s")

    print("\n[3/4] \u7ed8\u5408\u5e76\u56fe (LOWESS + bootstrap CI, 12 panels) ...")
    t_plot = time.time()
    stats_df = plot_figure6(shap_data, OUT_DIR)
    print(f"\n  \u5408\u5e76\u56fe\u8017\u65f6: {time.time()-t_plot:.1f}s")

    t_indiv = time.time()
    plot_individual_panels(shap_data, OUT_DIR)
    print(f"  \u72ec\u7acb panel \u8017\u65f6: {time.time()-t_indiv:.1f}s")

    print("\n[4/4] \u4fdd\u5b58\u5143\u6570\u636e ...")
    stats_df.to_csv(os.path.join(OUT_DIR, "figure6_stats_v47.csv"), index=False)
    print(f"  \u2713 figure6_stats_v47.csv")
    write_caption(stats_df, os.path.join(OUT_DIR, "figure6_caption_v47.txt"))

    print("\n" + "=" * 68)
    print(f"  \u5b8c\u6210. v4.6 \u8f93\u51fa:")
    print(f"    {OUT_DIR}/")
    print(f"      \u251c Figure6_inside_outside_model_comparison_v47.png/pdf")
    print(f"      \u251c figure6_stats_v47.csv")
    print(f"      \u251c figure6_caption_v47.txt")
    print(f"      \u2514 individual_panels/ (\u00d712)")
    print("=" * 68)


if __name__ == "__main__":
    main()
# -*- coding: utf-8 -*-
"""
Figure 5 — PA Zone SHAP Importance  v7.3
=========================================

v7.1 → v7.2 改动 (两类, 全部为视觉统一化):

  【改动 1】配色全面对齐 Figure 6 的 NPG palette
    Core PA       : "#27AE60" (深绿)   → "#3C5488" (NPG navy, 与 Figure 6 Inside PA 一致)
    Buffer Zone   : "#E67E22" (橙)     → "#E64B35" (NPG vermillion, 与 Figure 6 Outside PA 一致)
    Outside (5C)  : "#7F8C8D" (灰)     → "#F39B7F" (NPG salmon, 浅一档,与 vermillion 同色系)
    Logging 标题  : "#3C5488"          → 不变 (本来就一致)
    Wildfire 标题 : "#E64B35"          → 不变 (本来就一致)
    Figure 5B 单色:
      Logging  bars: "#3C5488" (NPG navy, 不变)
      Wildfire bars: "#E64B35" (NPG vermillion, 不变)
    Δrank 上升箭头: "#27AE60" (深绿)   → "#3C5488" (NPG navy, 跟 Core 同色)
    Δrank 下降箭头: "#C0392B" (深红)   → "#E64B35" (NPG vermillion, 跟 Buffer/Outside 同色)
    ※ 注意: Core PA 改成 navy 是关键, 这样 5A/5B/5C 之间以及与 Figure 6
       之间的视觉锚点完全统一 (深蓝=保护区/Inside, 红橙=非保护区/Outside).

  【改动 2】字号整体放大 (在 v7.1 基础上 +2 ~ +4)
    FS_PANEL_LETTER 28 → 30  面板编号 (a)(b)
    FS_PANEL_TITLE  20 → 22  driver 标题
    FS_AXIS_LABEL   16 → 18  x 轴说明
    FS_TICK         14 → 16  x 轴刻度
    FS_FEAT_LABEL   16 → 18  y 轴特征名
    FS_VALUE_LABEL  14 → 16  柱顶数值
    FS_LEGEND       16 → 18  图例
    FS_RANK_ARROW   14 → 16  Δrank 箭头数字

    布局微调以容纳更大字号:
      FIG5A/5C left  0.20 → 0.22  (特征名空间略增)
      FIG5B   left   0.22 → 0.24  (同上)
      所有 figsize  (22, 16) → (24, 17)  (整体放大 ~9%)

  保留 v7.1 所有功能不动:
    - 三图分工 (5A Core vs Buffer, 5B Core 绝对重要性, 5C Core vs Outside)
    - 全特征展示 (不截断 Top N)
    - 5B 已删除 #rank 数字 (避免与特征名重叠)
    - 配色注释 / 布局注释 / 参数微调指南

三图分工 (不变):
  Figure 5A: Core PA (navy) vs Buffer Zone (vermillion) ── 保护区与缓冲区的因子差异
  Figure 5B: Core PA 绝对重要性排名 (单色) ── 保护区内最重要的驱动因子
  Figure 5C: Core PA (navy) vs Outside (salmon) ── 保护区与一般区域的因子差异

依赖: pandas numpy matplotlib shap xgboost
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
from matplotlib.patches import Patch
import xgboost as xgb
import shap

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import config  # noqa: E402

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

_TIMESTAMP = time.strftime("%Y%m%d_%H%M%S")
OUT_DIR = os.path.join(
    config.OUTPUT_ROOT,
    "fig5",
    f"figure5_v74_outside0to60km_{_TIMESTAMP}"
)
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# 两区定义 (与 v7.1 一致)
# =============================================================================

CORE_ZONES    = {1}                    # 核心保护区 → 使用 InsidePA  模型
BUFFER_ZONES  = set(range(2, 14))     # [audit 2026-10-29] 原为 {2, 14}，运行时只取到 zone 2；改为 zone 2–13（0–60 km），与 OutsidePA 训练样本及 Figure 6 一致
OUTSIDE_ZONES = set(range(3, 14))     # 一般区域   → 使用 OutsidePA 模型 (Figure 5C)

SAMPLE_PER_ZONE = 30_000
RNG_SEED        = 42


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
TRAINING_FEATURE_ORDER = PIXEL_FEATURE_WHITELIST + FIXED_EFFECT_COLS  # 23 列


# =============================================================================
# 显示名 (与 Figure 6 v4.6 完全一致, 长名已缩短)
# =============================================================================

FEATURE_NICE = {
    "dist_to_road_km":            "Distance to road",
    "dist_to_cropland_km":        "Distance to cropland",
    "travel_time_min":            "Travel time",
    "population_lt_mean":         "Pop. density",
    "population_land_lt_mean":    "Pop. (land-masked)",
    "nightlight_lt_mean":         "Nightlight",
    "lst_day_mean_lt_mean":       "LST day",
    "lst_night_mean_lt_mean":     "LST night",
    "lst_diurnal_range_lt_mean":  "LST diurnal range",
    "et_sum_lt_mean":             "ET sum",
    "et_pet_ratio_lt_mean":       "ET / PET ratio",
    "pet_sum_lt_mean":            "PET sum",
    "water_deficit_lt_mean":      "Water deficit",
    "ndvi_mean_lt_mean":          "NDVI",
    "evi_mean_lt_mean":           "EVI",
    "agb_mean_lt_mean":           "Aboveground biomass",
    "treecover2000":              "Tree cover (2000)",
    "elevation":                  "Elevation",
    "slope":                      "Slope",
    "aspect_cos":                 "Aspect (cos)",
    "aspect_sin":                 "Aspect (sin)",
    "province_id":                "Province (fixed effect)",
    "elev_bin_code":              "Elev. bin (fixed effect)",
}


# =============================================================================
# ★ Figure 5 panel title wording — 非因果表述，统一在这里修改
# =============================================================================
# 旧版 "Squeeze" / "Expose" 已全部删除。
#
# 如果以后要改标题，只改下面两个常量即可：
#   LOGGING_PANEL_TITLE  -> Logging panel 的标题
#   WILDFIRE_PANEL_TITLE -> Wildfire panel 的标题
#
# 当前按正文/图注统一使用：
#   "PAs inside/outside model comparison"
#
LOGGING_PANEL_TITLE = "Logging — PAs inside/outside model comparison"
WILDFIRE_PANEL_TITLE = "Wildfire — PAs inside/outside model comparison"


# =============================================================================
# ★ v7.2 配色 — 全面对齐 Figure 6 的 NPG palette
# =============================================================================
# 设计原则:
#   - 深蓝 (#3C5488 NPG navy)        → 保护区 (Core PA / Inside PA)
#   - 红橙 (#E64B35 NPG vermillion)  → 非保护区 (Buffer / Outside PA, Figure 5A)
#   - 浅鲑 (#F39B7F NPG salmon)      → 一般区域 (Outside, Figure 5C)
#                                       浅一档以便与 Buffer 区分
# 这样 Figure 5/6/7 之间形成一致的视觉锚点:
#   深蓝 = "受保护 / Inside",  红橙 = "未受保护 / Outside"
# =============================================================================

COLOR_CORE      = "#3C5488"    # ★ NPG navy       → Core PA (核心保护区)
COLOR_BUFFER    = "#E64B35"    # ★ NPG vermillion → Buffer Zone (缓冲区, Figure 5A)
COLOR_OUTSIDE_5C= "#F39B7F"    # ★ NPG salmon     → Outside (一般区域, Figure 5C)
                                # ↑ 与 Buffer 同色系但浅一档, 避免 5A/5C 看上去完全一样

# Figure 5B 单色 (NPG palette, 与 Figure 6/7 一致, 不变)
COLOR_LOGGING   = "#3C5488"    # NPG navy
COLOR_WILDFIRE  = "#E64B35"    # NPG vermillion

# Δrank 箭头颜色 (也对齐 NPG)
COLOR_RANK_UP   = "#3C5488"    # 排名上升 → navy (跟 Core 同色, 强调"被保护时更重要")
COLOR_RANK_DOWN = "#E64B35"    # 排名下降 → vermillion (跟 Buffer/Outside 同色)
COLOR_RANK_FLAT = "#888888"    # 无变化


# =============================================================================
# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  字号配置 (★ v7.2 整体放大, 与 Figure 6 视觉风格统一)                   ║
# ║                                                                          ║
# ║  FS_PANEL_LETTER  面板编号 (a)(b)                  v7.1: 28 → v7.2: 30  ║
# ║  FS_PANEL_TITLE   panel 内 driver 标题             v7.1: 20 → v7.2: 22  ║
# ║  FS_AXIS_LABEL    x 轴 "Mean |SHAP|" 说明文字      v7.1: 16 → v7.2: 18  ║
# ║  FS_TICK          x 轴刻度数字                      v7.1: 14 → v7.2: 16  ║
# ║  FS_FEAT_LABEL    y 轴特征名                        v7.1: 16 → v7.2: 18  ║
# ║  FS_VALUE_LABEL   柱顶数值标注                      v7.1: 14 → v7.2: 16  ║
# ║  FS_LEGEND        顶部图例字号                      v7.1: 16 → v7.2: 18  ║
# ║  FS_RANK_ARROW    右侧 Δrank 箭头数字               v7.1: 14 → v7.2: 16  ║
# ║                                                                          ║
# ║  如需进一步调大: 所有值再 +2; 如果太大: 整体 -2                         ║
# ║  注意: 字号每 +2, 建议 left 也 +0.01~0.02 以避免特征名被截断           ║
# ╚══════════════════════════════════════════════════════════════════════════╝

FS_PANEL_LETTER = 30    # ★ v7.2 +2  面板编号 (a)(b)
FS_PANEL_TITLE  = 22    # ★ v7.2 +2  driver 标题
FS_AXIS_LABEL   = 18    # ★ v7.2 +2  x 轴说明
FS_TICK         = 16    # ★ v7.2 +2  x 轴刻度
FS_FEAT_LABEL   = 18    # ★ v7.2 +2  y 轴特征名
FS_VALUE_LABEL  = 16    # ★ v7.2 +2  柱顶数值
FS_LEGEND       = 18    # ★ v7.2 +2  图例字号
FS_RANK_ARROW   = 16    # ★ v7.2 +2  Δrank 箭头数字


# =============================================================================
# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  布局参数 (★ v7.2 整体放大 figsize + 略增 left 以容纳更大字号)          ║
# ╚══════════════════════════════════════════════════════════════════════════╝

# ── Figure 5A (Core PA vs Buffer Zone, 双色并排) ──
FIG5A_FIGSIZE  = (24.0, 17.0)  # ★ v7.2 (22, 16) → (24, 17) 整体放大约 9%
FIG5A_LEFT     = 0.22          # ★ v7.2 0.20 → 0.22 (FS_FEAT_LABEL +2 后留更多空间)
FIG5A_RIGHT    = 0.95
FIG5A_TOP      = 0.88
FIG5A_BOTTOM   = 0.06
FIG5A_WSPACE   = 0.42          # ★ v7.2 0.40 → 0.42 (字号变大后两 panel 略拉开)

# ── Figure 5B (Core PA 绝对重要性, 单色) ──
FIG5B_FIGSIZE  = (24.0, 16.0)  # ★ v7.2 (22, 15) → (24, 16)
FIG5B_LEFT     = 0.24          # ★ v7.2 0.22 → 0.24
FIG5B_RIGHT    = 0.97
FIG5B_TOP      = 0.92
FIG5B_BOTTOM   = 0.06
FIG5B_WSPACE   = 0.42          # ★ v7.2 0.40 → 0.42

# ── Figure 5C (Core PA vs Outside, 与 5A 布局一致) ──
FIG5C_FIGSIZE  = (24.0, 17.0)
FIG5C_LEFT     = 0.22
FIG5C_RIGHT    = 0.95
FIG5C_TOP      = 0.88
FIG5C_BOTTOM   = 0.06
FIG5C_WSPACE   = 0.42

# 条形粗细 (与 v7.1 一致, 字号变大不影响条形粗细)
BAR_H_5A = 0.38
BAR_H_5B = 0.52
BAR_H_5C = 0.38


# =============================================================================
# 工具函数 (与 v7.1 完全一致)
# =============================================================================

def load_model(model_path):
    booster = xgb.Booster()
    booster.load_model(model_path)
    feat_names = booster.feature_names
    if feat_names is None:
        feat_names = list(TRAINING_FEATURE_ORDER)
        booster.feature_names = list(feat_names)
    return booster, list(feat_names)


def compute_mean_abs_shap(model_path, df_zone, n_max, rng):
    booster, feat_names = load_model(model_path)
    missing = [c for c in feat_names if c not in df_zone.columns]
    if missing:
        raise KeyError(f"parquet 缺少列: {missing}")

    n_avail = len(df_zone)
    if n_avail > n_max:
        idx    = rng.choice(n_avail, n_max, replace=False)
        df_sub = df_zone.iloc[idx].reset_index(drop=True)
    else:
        df_sub = df_zone.reset_index(drop=True)

    X_sub     = df_sub[feat_names]
    explainer = shap.TreeExplainer(booster)
    shap_vals = explainer.shap_values(X_sub)
    if isinstance(shap_vals, np.ndarray) and shap_vals.shape[1] == len(feat_names) + 1:
        shap_vals = shap_vals[:, :-1]

    mean_abs = pd.Series(
        np.abs(shap_vals).mean(axis=0),
        index=feat_names,
        name="mean_abs_shap",
    )
    print(f"      n_sampled={len(df_sub):,}  n_feats={len(feat_names)}  ✓")
    return mean_abs


def compute_two_zone_importance(df_all, driver, rng):
    """计算 Core PA / Buffer / Outside 三区的 mean|SHAP|."""
    results = {}
    zone_defs = [
        ("Core",    CORE_ZONES,    "InsidePA"),
        ("Buffer",  BUFFER_ZONES,  "OutsidePA"),
        ("Outside", OUTSIDE_ZONES, "OutsidePA"),
    ]
    for zone_name, zone_ids, model_key in zone_defs:
        df_zone = df_all[df_all["zone_id"].isin(zone_ids)].copy()
        n       = len(df_zone)
        print(f"    [{driver}] {zone_name:<8}: {n:>9,} 像素 → {model_key} 模型")
        if n == 0:
            print(f"      ⚠ zone_id {zone_ids} 无数据, 跳过")
            results[zone_name] = pd.Series(dtype=float)
            continue
        results[zone_name] = compute_mean_abs_shap(
            MODEL_PATHS[(model_key, driver)], df_zone, SAMPLE_PER_ZONE, rng
        )
    return results


def build_two_zone_df(imp_dict):
    """合并 Core vs Buffer (Figure 5A)."""
    core_s   = imp_dict.get("Core",   pd.Series(dtype=float))
    buffer_s = imp_dict.get("Buffer", pd.Series(dtype=float))

    all_feats = sorted(set(core_s.index) | set(buffer_s.index))
    rows = []
    for f in all_feats:
        c = float(core_s.get(f,   0.0))
        b = float(buffer_s.get(f, 0.0))
        rows.append({
            "feature":   f,
            "nice_name": FEATURE_NICE.get(f, f),
            "core":      c,
            "buffer":    b,
            "max_val":   max(c, b),
        })
    df = (pd.DataFrame(rows)
          .sort_values("max_val", ascending=False)
          .reset_index(drop=True))

    df["rank_core"]   = df["core"].rank(ascending=False, method="min").astype(int)
    df["rank_buffer"] = df["buffer"].rank(ascending=False, method="min").astype(int)
    df["delta_rank"]  = df["rank_core"] - df["rank_buffer"]
    return df


def build_core_outside_df(imp_dict):
    """合并 Core vs Outside (Figure 5C)."""
    core_s    = imp_dict.get("Core",    pd.Series(dtype=float))
    outside_s = imp_dict.get("Outside", pd.Series(dtype=float))

    all_feats = sorted(set(core_s.index) | set(outside_s.index))
    rows = []
    for f in all_feats:
        c = float(core_s.get(f,    0.0))
        o = float(outside_s.get(f, 0.0))
        rows.append({
            "feature":   f,
            "nice_name": FEATURE_NICE.get(f, f),
            "core":      c,
            "outside":   o,
            "max_val":   max(c, o),
        })
    df = (pd.DataFrame(rows)
          .sort_values("max_val", ascending=False)
          .reset_index(drop=True))

    df["rank_core"]    = df["core"].rank(ascending=False, method="min").astype(int)
    df["rank_outside"] = df["outside"].rank(ascending=False, method="min").astype(int)
    df["delta_rank"]   = df["rank_core"] - df["rank_outside"]
    return df


# =============================================================================
# Figure 5A — Core PA vs Buffer Zone (★ 非因果标题 + NPG 配色)
# =============================================================================

def plot_figure5A(df_log, df_fire, out_dir):
    plt.rcParams["font.family"]    = ["Arial", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"]   = 42
    plt.rcParams["ps.fonttype"]    = 42
    plt.rcParams["axes.linewidth"] = 0.7

    fig, axes = plt.subplots(1, 2, figsize=FIG5A_FIGSIZE, dpi=150)
    plt.subplots_adjust(
        left=FIG5A_LEFT, right=FIG5A_RIGHT,
        top=FIG5A_TOP,   bottom=FIG5A_BOTTOM,
        wspace=FIG5A_WSPACE,
    )

    for ax, df, driver_name, panel_letter in [
        (axes[0], df_log,  LOGGING_PANEL_TITLE,  "a"),
        (axes[1], df_fire, WILDFIRE_PANEL_TITLE, "b"),
    ]:
        df_plot = df.iloc[::-1].reset_index(drop=True)
        n = len(df_plot)
        y = np.arange(n)

        # ── 条形图 (★ NPG 配色) ──
        ax.barh(y - BAR_H_5A / 2, df_plot["core"],   BAR_H_5A,
                color=COLOR_CORE,   edgecolor="white", lw=0.5, alpha=0.92,
                label="Core PA")
        ax.barh(y + BAR_H_5A / 2, df_plot["buffer"], BAR_H_5A,
                color=COLOR_BUFFER, edgecolor="white", lw=0.5, alpha=0.92,
                label="Buffer Zone")

        max_val = max(df_plot[["core", "buffer"]].max())
        x_off   = max_val * 0.012
        x_arrow = max_val * 1.22

        # ── 数值标签 ──
        for i in range(n):
            c = df_plot.iloc[i]["core"]
            b = df_plot.iloc[i]["buffer"]
            ax.text(c + x_off, y[i] - BAR_H_5A / 2,
                    f"{c:.3f}", va="center", ha="left",
                    fontsize=FS_VALUE_LABEL, color=COLOR_CORE)
            ax.text(b + x_off, y[i] + BAR_H_5A / 2,
                    f"{b:.3f}", va="center", ha="left",
                    fontsize=FS_VALUE_LABEL, color=COLOR_BUFFER)

        # ── Δrank 列标题 ──
        ax.text(x_arrow, n - 0.3, "Δrank\n(C→B)",
                ha="center", va="bottom",
                fontsize=FS_RANK_ARROW - 1, fontweight="bold",
                color="#444", style="italic")

        # ── Δrank 逐行标注 (★ NPG 配色) ──
        for i in range(n):
            dr = int(df_plot.iloc[i]["delta_rank"])
            if dr > 0:
                txt, col = f"↑{abs(dr)}", COLOR_RANK_UP    # navy
            elif dr < 0:
                txt, col = f"↓{abs(dr)}", COLOR_RANK_DOWN  # vermillion
            else:
                txt, col = "—", COLOR_RANK_FLAT
            ax.text(x_arrow, y[i], txt,
                    ha="center", va="center",
                    fontsize=FS_RANK_ARROW, fontweight="bold", color=col)

        # ── y 轴特征名 ──
        ax.set_yticks(y)
        ax.set_yticklabels(df_plot["nice_name"], fontsize=FS_FEAT_LABEL)

        # ── x 轴 ──
        ax.set_xlim(0, max_val * 1.35)
        ax.set_xlabel("Mean |SHAP|  (log-odds)", fontsize=FS_AXIS_LABEL, labelpad=6)
        ax.tick_params(axis="x", labelsize=FS_TICK)

        # ── driver 标题 (★ NPG 配色) ──
        title_color = COLOR_LOGGING if "Logging" in driver_name else COLOR_WILDFIRE
        ax.set_title(driver_name, fontsize=FS_PANEL_TITLE,
                     fontweight="bold", pad=12, color=title_color)

        # ── 面板编号 ──
        ax.text(-0.26, 0.99, f"({panel_letter})",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=FS_PANEL_LETTER, fontweight="bold", color="black")

        ax.grid(axis="x", alpha=0.3, lw=0.5, linestyle=":")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_linewidth(0.7)

    # ── 全局图例 ──
    legend_handles = [
        Patch(facecolor=COLOR_CORE,   edgecolor="white", lw=0.5,
              label="Core PA  (zone_id = 1,  InsidePA model)"),
        Patch(facecolor=COLOR_BUFFER, edgecolor="white", lw=0.5,
              label="Outside PA, 0–60 km  (zone_id = 2–13,  OutsidePA model)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=2,
        fontsize=FS_LEGEND,
        frameon=True, framealpha=0.95, edgecolor="#999",
        handlelength=2.2, columnspacing=2.5,
        borderpad=0.8, labelspacing=0.6,
    )

    out_png = os.path.join(out_dir, "Figure5A_core_vs_buffer.png")
    out_pdf = os.path.join(out_dir, "Figure5A_core_vs_buffer.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {out_png}")
    print(f"  ✓ {out_pdf}")


# =============================================================================
# Figure 5B — Core PA 绝对重要性 (单色 NPG)
# =============================================================================

def plot_figure5B(imp_log_core, imp_fire_core, out_dir):
    plt.rcParams["font.family"]    = ["Arial", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"]   = 42
    plt.rcParams["ps.fonttype"]    = 42
    plt.rcParams["axes.linewidth"] = 0.7

    fig, axes = plt.subplots(1, 2, figsize=FIG5B_FIGSIZE, dpi=150)
    plt.subplots_adjust(
        left=FIG5B_LEFT, right=FIG5B_RIGHT,
        top=FIG5B_TOP,   bottom=FIG5B_BOTTOM,
        wspace=FIG5B_WSPACE,
    )

    for ax, imp_series, driver_name, panel_letter, color in [
        (axes[0], imp_log_core,  "Logging — Core PA",  "a", COLOR_LOGGING),
        (axes[1], imp_fire_core, "Wildfire — Core PA", "b", COLOR_WILDFIRE),
    ]:
        df = (imp_series
              .rename("mean_abs")
              .reset_index()
              .rename(columns={"index": "feature"})
              .sort_values("mean_abs", ascending=False)
              .reset_index(drop=True))
        df["nice_name"] = df["feature"].map(FEATURE_NICE).fillna(df["feature"])

        df_plot = df.iloc[::-1].reset_index(drop=True)
        n = len(df_plot)
        y = np.arange(n)

        ax.barh(y, df_plot["mean_abs"], BAR_H_5B,
                color=color, edgecolor="white", lw=0.5, alpha=0.90)

        max_val = df_plot["mean_abs"].max()
        x_off   = max_val * 0.015

        for i in range(n):
            val = df_plot.iloc[i]["mean_abs"]
            ax.text(val + x_off, y[i],
                    f"{val:.3f}", va="center", ha="left",
                    fontsize=FS_VALUE_LABEL, color=color)

        ax.set_yticks(y)
        ax.set_yticklabels(df_plot["nice_name"], fontsize=FS_FEAT_LABEL)
        ax.set_xlim(0, max_val * 1.18)
        ax.set_xlabel("Mean |SHAP|  (log-odds)", fontsize=FS_AXIS_LABEL, labelpad=6)
        ax.tick_params(axis="x", labelsize=FS_TICK)

        title_color = COLOR_LOGGING if "Logging" in driver_name else COLOR_WILDFIRE
        ax.set_title(driver_name, fontsize=FS_PANEL_TITLE,
                     fontweight="bold", pad=10, color=title_color)

        ax.text(-0.28, 0.99, f"({panel_letter})",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=FS_PANEL_LETTER, fontweight="bold", color="black")

        ax.grid(axis="x", alpha=0.3, lw=0.5, linestyle=":")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_linewidth(0.7)

    fig.suptitle(
        "Feature importance within Core Protected Areas  (InsidePA model, Mean |SHAP|)",
        fontsize=FS_PANEL_TITLE + 2, fontweight="bold", y=0.97,
    )

    out_png = os.path.join(out_dir, "Figure5B_insidePA_importance_all.png")
    out_pdf = os.path.join(out_dir, "Figure5B_insidePA_importance_all.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {out_png}")
    print(f"  ✓ {out_pdf}")


# =============================================================================
# Figure 5C — Core PA vs Outside (★ 非因果标题 + NPG salmon)
# =============================================================================

def plot_figure5C(df_log, df_fire, out_dir):
    plt.rcParams["font.family"]    = ["Arial", "DejaVu Sans"]
    plt.rcParams["pdf.fonttype"]   = 42
    plt.rcParams["ps.fonttype"]    = 42
    plt.rcParams["axes.linewidth"] = 0.7

    fig, axes = plt.subplots(1, 2, figsize=FIG5C_FIGSIZE, dpi=150)
    plt.subplots_adjust(
        left=FIG5C_LEFT, right=FIG5C_RIGHT,
        top=FIG5C_TOP,   bottom=FIG5C_BOTTOM,
        wspace=FIG5C_WSPACE,
    )

    for ax, df, driver_name, panel_letter in [
        (axes[0], df_log,  LOGGING_PANEL_TITLE,  "a"),
        (axes[1], df_fire, WILDFIRE_PANEL_TITLE, "b"),
    ]:
        df_plot = df.iloc[::-1].reset_index(drop=True)
        n = len(df_plot)
        y = np.arange(n)

        # ── 条形图 (★ NPG: navy + salmon) ──
        ax.barh(y - BAR_H_5C / 2, df_plot["core"],    BAR_H_5C,
                color=COLOR_CORE,        edgecolor="white", lw=0.5, alpha=0.92,
                label="Core PA")
        ax.barh(y + BAR_H_5C / 2, df_plot["outside"], BAR_H_5C,
                color=COLOR_OUTSIDE_5C,  edgecolor="white", lw=0.5, alpha=0.88,
                label="Outside")

        max_val = max(df_plot[["core", "outside"]].max())
        x_off   = max_val * 0.012
        x_arrow = max_val * 1.22

        for i in range(n):
            c = df_plot.iloc[i]["core"]
            o = df_plot.iloc[i]["outside"]
            ax.text(c + x_off, y[i] - BAR_H_5C / 2,
                    f"{c:.3f}", va="center", ha="left",
                    fontsize=FS_VALUE_LABEL, color=COLOR_CORE)
            ax.text(o + x_off, y[i] + BAR_H_5C / 2,
                    f"{o:.3f}", va="center", ha="left",
                    fontsize=FS_VALUE_LABEL, color=COLOR_OUTSIDE_5C)

        ax.text(x_arrow, n - 0.3, "Δrank\n(C→O)",
                ha="center", va="bottom",
                fontsize=FS_RANK_ARROW - 1, fontweight="bold",
                color="#444", style="italic")
        for i in range(n):
            dr = int(df_plot.iloc[i]["delta_rank"])
            if dr > 0:
                txt, col = f"↑{abs(dr)}", COLOR_RANK_UP
            elif dr < 0:
                txt, col = f"↓{abs(dr)}", COLOR_RANK_DOWN
            else:
                txt, col = "—", COLOR_RANK_FLAT
            ax.text(x_arrow, y[i], txt,
                    ha="center", va="center",
                    fontsize=FS_RANK_ARROW, fontweight="bold", color=col)

        ax.set_yticks(y)
        ax.set_yticklabels(df_plot["nice_name"], fontsize=FS_FEAT_LABEL)
        ax.set_xlim(0, max_val * 1.35)
        ax.set_xlabel("Mean |SHAP|  (log-odds)", fontsize=FS_AXIS_LABEL, labelpad=6)
        ax.tick_params(axis="x", labelsize=FS_TICK)

        title_color = COLOR_LOGGING if "Logging" in driver_name else COLOR_WILDFIRE
        ax.set_title(driver_name, fontsize=FS_PANEL_TITLE,
                     fontweight="bold", pad=12, color=title_color)
        ax.text(-0.26, 0.99, f"({panel_letter})",
                transform=ax.transAxes, ha="left", va="top",
                fontsize=FS_PANEL_LETTER, fontweight="bold", color="black")

        ax.grid(axis="x", alpha=0.3, lw=0.5, linestyle=":")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_linewidth(0.7)

    legend_handles = [
        Patch(facecolor=COLOR_CORE,       edgecolor="white", lw=0.5,
              label="Core PA  (zone_id = 1,  InsidePA model)"),
        Patch(facecolor=COLOR_OUTSIDE_5C, edgecolor="white", lw=0.5,
              label="Outside  (zone_id = 3–13,  OutsidePA model)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=2,
        fontsize=FS_LEGEND,
        frameon=True, framealpha=0.95, edgecolor="#999",
        handlelength=2.2, columnspacing=2.5,
        borderpad=0.8, labelspacing=0.6,
    )

    out_png = os.path.join(out_dir, "Figure5C_core_vs_outside.png")
    out_pdf = os.path.join(out_dir, "Figure5C_core_vs_outside.pdf")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close()
    print(f"  ✓ {out_png}")
    print(f"  ✓ {out_pdf}")


# =============================================================================
# CSV
# =============================================================================

def save_stats(df_log, df_fire, imp_log, imp_fire, out_dir):
    df_log["driver"]  = "Logging"
    df_fire["driver"] = "Wildfire"
    df_ab = pd.concat([df_log, df_fire], ignore_index=True)
    df_ab["n_core_pixels"]   = f"~{SAMPLE_PER_ZONE:,}"
    df_ab["n_buffer_pixels"] = f"~{SAMPLE_PER_ZONE:,}"
    path_a = os.path.join(out_dir, "figure5A_two_zone_stats.csv")
    df_ab.to_csv(path_a, index=False, float_format="%.4f")
    print(f"  ✓ {path_a}")

    rows = []
    for driver, imp in [("Logging", imp_log["Core"]), ("Wildfire", imp_fire["Core"])]:
        df_tmp = (imp.rename("mean_abs_shap_core")
                  .reset_index()
                  .rename(columns={"index": "feature"})
                  .sort_values("mean_abs_shap_core", ascending=False)
                  .reset_index(drop=True))
        df_tmp["rank_core"] = df_tmp.index + 1
        df_tmp["nice_name"] = df_tmp["feature"].map(FEATURE_NICE).fillna(df_tmp["feature"])
        df_tmp["driver"]    = driver
        rows.append(df_tmp)
    path_b = os.path.join(out_dir, "figure5B_insidePA_importance.csv")
    pd.concat(rows, ignore_index=True).to_csv(path_b, index=False, float_format="%.4f")
    print(f"  ✓ {path_b}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    print("=" * 70)
    print("  Figure 5 v7.3 — PAs inside/outside model comparison")
    print("=" * 70)
    print(f"  V45113_DIR   : {V45113_DIR}")
    print(f"  PARQUET_PATH : {PARQUET_PATH}")
    print(f"  OUT_DIR      : {OUT_DIR}")
    print(f"  ★ v7.3 改动:")
    print(f"    1. 配色对齐 Figure 6 NPG palette:")
    print(f"       Core PA  '#27AE60' → '{COLOR_CORE}' (NPG navy)")
    print(f"       Buffer   '#E67E22' → '{COLOR_BUFFER}' (NPG vermillion)")
    print(f"       Outside  '#7F8C8D' → '{COLOR_OUTSIDE_5C}' (NPG salmon)")
    print(f"    2. 字号整体 +2 (FS_FEAT_LABEL {FS_FEAT_LABEL}, FS_VALUE_LABEL {FS_VALUE_LABEL}, "
          f"FS_LEGEND {FS_LEGEND}, FS_PANEL_LETTER {FS_PANEL_LETTER})")
    print(f"    3. figsize 整体放大约 9%, left 略增以容纳更大特征名")

    # 路径检查
    if not os.path.exists(PARQUET_PATH):
        raise FileNotFoundError(f"找不到 parquet: {PARQUET_PATH}")
    for k, p in MODEL_PATHS.items():
        if not os.path.exists(p):
            raise FileNotFoundError(f"找不到模型 {k}: {p}")

    print("\n[1/4] 加载 parquet ...")
    t0 = time.time()
    df_all = pd.read_parquet(PARQUET_PATH)
    print(f"  {len(df_all):,} 行 ({time.time()-t0:.1f}s)")

    print("  zone_id 分布:")
    for zid, cnt in df_all["zone_id"].value_counts().sort_index().items():
        if zid in CORE_ZONES:
            label = "★ Core PA     → InsidePA  模型"
        elif zid in BUFFER_ZONES:
            label = "★ Buffer Zone → OutsidePA 模型 (5A)"
        elif zid in OUTSIDE_ZONES:
            label = "★ Outside     → OutsidePA 模型 (5C)"
        else:
            label = "— 不参与本图"
        print(f"    zone_id={zid:<5}  {cnt:>10,}  {label}")

    print("\n[2/4] 计算 SHAP importance ...")
    rng = np.random.default_rng(RNG_SEED)

    print("\n  [Logging] ...")
    imp_log  = compute_two_zone_importance(df_all, "Logging",  rng)
    print("\n  [Wildfire] ...")
    imp_fire = compute_two_zone_importance(df_all, "Wildfire", rng)

    print("\n[3/4] 构建绘图数据 ...")
    df_log_ab   = build_two_zone_df(imp_log)
    df_fire_ab  = build_two_zone_df(imp_fire)
    df_log_co   = build_core_outside_df(imp_log)
    df_fire_co  = build_core_outside_df(imp_fire)
    print(f"  Logging  : {len(df_log_ab)} 个特征 (5A) / {len(df_log_co)} 个特征 (5C)")
    print(f"  Wildfire : {len(df_fire_ab)} 个特征 (5A) / {len(df_fire_co)} 个特征 (5C)")

    print("\n  ── Logging Top 8 (Core PA 重要性排序, 5A) ──")
    print(df_log_ab.head(8)[["nice_name", "core", "buffer", "delta_rank"]].to_string(index=False))
    print("\n  ── Wildfire Top 8 (Core PA 重要性排序, 5A) ──")
    print(df_fire_ab.head(8)[["nice_name", "core", "buffer", "delta_rank"]].to_string(index=False))

    print("\n[4/4] 绘图 ...")

    print("  → Figure 5A: Core PA vs Buffer Zone (NPG navy + vermillion) ...")
    plot_figure5A(df_log_ab, df_fire_ab, OUT_DIR)

    print("  → Figure 5B: Core PA 绝对重要性 (NPG 单色) ...")
    plot_figure5B(imp_log["Core"], imp_fire["Core"], OUT_DIR)

    print("  → Figure 5C: Core PA vs Outside (NPG navy + salmon) ...")
    plot_figure5C(df_log_co, df_fire_co, OUT_DIR)

    print("  → 保存 CSV ...")
    save_stats(df_log_ab, df_fire_ab, imp_log, imp_fire, OUT_DIR)

    print("\n" + "=" * 70)
    print(f"  完成! v7.3 输出 (PAs inside/outside model comparison):")
    print(f"    Figure 5A: Core (navy) vs Buffer (vermillion)")
    print(f"    Figure 5B: Core PA 单色 (Logging=navy, Wildfire=vermillion)")
    print(f"    Figure 5C: Core (navy) vs Outside (salmon)")
    print(f"  输出目录: {OUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
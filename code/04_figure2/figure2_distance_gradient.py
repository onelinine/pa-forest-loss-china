#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
spillover_final_v8.py
======================
v8 相对 v7 的修改 —— 修复图例与子图之间空白区域过大的问题：

  [FIX v8-1] ADJUST_TOP 0.86 → 0.92，子图区域上移，消除大空白
  [FIX v8-2] LEGEND_Y_ANCHOR 1.00 → 0.985，图例略下移紧贴子图
  [FIX v8-3] FIG_HEIGHT_MM 215 → 210，小幅回收多余高度
  [FIX v8-4] HSPACE 0.50 → 0.48，行间距微调
"""

import os
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from datetime import datetime
import string

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# ══════════════════════════════════════════════════════════════════════
# ★ 字号配置区
# ══════════════════════════════════════════════════════════════════════
# ▲ 整体加大：每个值 +1~2    ▼ 整体缩小：每个值 -1
FONT_SIZE_BASE       = 8.5
FONT_SIZE_TITLE      = 9.5
FONT_SIZE_LABEL      = 8.5
FONT_SIZE_TICK       = 7.5
FONT_SIZE_XTICK_BAR  = 7.5
FONT_SIZE_BAR_PCT    = 7.0
FONT_SIZE_SUBTITLE   = 8.0
FONT_SIZE_GROUP_TXT  = 7.0
FONT_SIZE_LEGEND     = 7.5
FONT_SIZE_LEGEND_TTL = 8.0
FONT_SIZE_ANNOT      = 7.5
FONT_SIZE_ZONE_TXT   = 8.0

matplotlib.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":         FONT_SIZE_BASE,
    "axes.titlesize":    FONT_SIZE_TITLE,
    "axes.labelsize":    FONT_SIZE_LABEL,
    "xtick.labelsize":   FONT_SIZE_TICK,
    "ytick.labelsize":   FONT_SIZE_TICK,
    "legend.fontsize":   FONT_SIZE_LEGEND,
    "lines.linewidth":   1.5,
    "lines.markersize":  4,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         False,
})

# ══════════════════════════════════════════════════════════════════════
# ★★★ v8 顶部布局调整区 —— 控制图例与子图间距 ★★★
# ══════════════════════════════════════════════════════════════════════
# 核心问题：ADJUST_TOP 太低 → 子图区域留有大片空白
#           LEGEND_Y_ANCHOR 太高 → 图例贴顶，两者间距过大
#
# ──【1】顶部图例垂直位置（fig 坐标，0=底部 1=顶部）──────────────────
# ▲ 图例更靠顶（可能被截）：LEGEND_Y_ANCHOR = 1.00
# ▼ 图例更靠下（紧贴子图）：LEGEND_Y_ANCHOR = 0.97
LEGEND_Y_ANCHOR = 0.985          # [v8] 0.985 — 略下移，与子图顶紧贴

# ──【2】子图区域顶边（fig 坐标）—— 控制子图能向上延伸到哪里 ────────
# ▲ 子图更靠上、空白更少（推荐）：ADJUST_TOP = 0.92
# ▼ 子图更靠下、空白更多（v7旧值）：ADJUST_TOP = 0.86
ADJUST_TOP = 0.875                # [v8] 0.86 → 0.92，消除顶部大空白 ★核心修复★

# ──【3】子图标题与子图框之间的距离（点）─────────────────────────────
# ▲ 标题离子图更远：BAR_TITLE_PAD = 8
# ▼ 标题更贴近子图：BAR_TITLE_PAD = 2
BAR_TITLE_PAD = 4

# ──【4】顶部图例内部 title 与色块的距离（点）────────────────────────
# ▲ title 与色块距离更大：LEGEND_TITLE_PAD = 6
# ▼ title 与色块更紧凑：LEGEND_TITLE_PAD = 1
LEGEND_TITLE_PAD = 2

# ──【5】顶部图例边框留白（handle/列间距）────────────────────────────
# ▲ 图例更宽松：LEGEND_HANDLELENGTH=1.5, LEGEND_COLUMNSPACING=1.2
# ▼ 图例更紧凑：LEGEND_HANDLELENGTH=1.0, LEGEND_COLUMNSPACING=0.7
LEGEND_HANDLELENGTH  = 1.2
LEGEND_COLUMNSPACING = 0.9

# ══════════════════════════════════════════════════════════════════════
# ★ 其余布局配置区
# ══════════════════════════════════════════════════════════════════════
NROWS_BAR = 2
NCOLS_BAR = 3

# ── X 轴标签旋转角度 ───────────────────────────────────────────────
# ▲ 更竖：XTICK_ROTATION = 90    ▼ 水平：XTICK_ROTATION = 0
XTICK_ROTATION = 90

# ── 行列间距 ───────────────────────────────────────────────────────
# ▲ 行间距更大：HSPACE = 0.60    ▼ 行间距更小：HSPACE = 0.35
HSPACE = 0.48                    # [v8] 0.50 → 0.48 微调
# ▲ 列间距更大：WSPACE = 0.35    ▼ 列间距更小：WSPACE = 0.20
WSPACE = 0.25

ADJUST_LEFT   = 0.08
ADJUST_RIGHT  = 0.92
# ADJUST_TOP 已在 v8 顶部布局调整区定义
ADJUST_BOTTOM = 0.07

# ── 图尺寸 ─────────────────────────────────────────────────────────
# ▲ 若子图变扁可增大高度：FIG_HEIGHT_MM = 220
# ▼ 紧凑出图：FIG_HEIGHT_MM = 200
FIG_WIDTH_MM  = 180
FIG_HEIGHT_MM = 210              # [v8] 215 → 210 小幅回收多余高度
HEIGHT_RATIOS = [1, 1, 1.35]

# ══════════════════════════════════════════════════════════════════════
# 路径配置
# ══════════════════════════════════════════════════════════════════════
PARQUET_PATH = str(config.FEATURE_PARQUET)

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
try:
    _base_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _base_dir = os.getcwd()
OUT_DIR = os.path.join(
    os.path.dirname(PARQUET_PATH),
    f"spillover_final_v8_{TIMESTAMP}"
)
os.makedirs(OUT_DIR, exist_ok=True)
print(f"Output folder: {OUT_DIR}")

# ══════════════════════════════════════════════════════════════════════
# Super zone 定义
# ══════════════════════════════════════════════════════════════════════
SUPER_ZONES = {
    "Inside PA":  [1],
    "0–10 km":    [2, 3],
    "10–20 km":   [4, 5],
    "20–30 km":   [6, 7],
    "30–40 km":   [8, 9],
    "40–60 km":   [10, 11, 12, 13],
}
SUPER_ZONE_LABELS = list(SUPER_ZONES.keys())
N_SUPER = len(SUPER_ZONE_LABELS)

expected_slots = NROWS_BAR * NCOLS_BAR
if N_SUPER > expected_slots:
    raise ValueError(
        f"Layout: {N_SUPER} super-zones > {expected_slots} slots")
print(f"Super zones ({N_SUPER}): {SUPER_ZONE_LABELS}")

ZONE_TO_SUPER = {}
for sname, zlist in SUPER_ZONES.items():
    for z in zlist:
        ZONE_TO_SUPER[z] = sname
ZONE_IDS = list(range(1, 14))

# ══════════════════════════════════════════════════════════════════════
# 驱动力配置
# ══════════════════════════════════════════════════════════════════════
DRIVER_COLORS = {
    1: "#cb181d", 2: "#fc8d59", 3: "#ffffb2", 4: "#08519c",
    5: "#e6550d", 6: "#8073ac", 7: "#74c476",
}
DRIVER_ABBR = {
    1: "Agri", 2: "Comm", 3: "Shift", 4: "Log",
    5: "Fire", 6: "Set",  7: "Nat",
}
DRIVER_SHORT = {
    1: "Perm. Agri.",   2: "Hard Comm.",      3: "Shift. Cult.",
    4: "Logging",       5: "Wildfire",        6: "Settlements",
    7: "Other Natural",
}
# Full names used in the legend. Keep these unabbreviated for publication.
DRIVER_FULL = {
    1: "Permanent Agriculture", 2: "Hard Commodities",
    3: "Shifting Cultivation",  4: "Logging",
    5: "Wildfire",              6: "Settlements & Infrastructure",
    7: "Other Natural Disturbance",
}
DRIVER_COLS = {
    1: "driver_perm_agri",    2: "driver_hard_commodity",
    3: "driver_shifting_cult",4: "driver_logging",
    5: "driver_wildfire",     6: "driver_settlements",
    7: "driver_other_natural",
}
CUSTOM_DRIVER_ORDER = [1, 2, 3, 4, 6, 5, 7]

# ══════════════════════════════════════════════════════════════════════
# 数据加载
# ══════════════════════════════════════════════════════════════════════
print("\nReading parquet ...")
df = pd.read_parquet(PARQUET_PATH, engine="pyarrow")
print(f"  Raw shape: {df.shape[0]:,} rows × {df.shape[1]} cols")

df["zone_id"] = df["zone_id"].astype(float).astype(int)
df = df[df["zone_id"].isin(ZONE_IDS)].copy()
df["year"] = df["year"].astype(int)
df["super_zone"] = df["zone_id"].map(ZONE_TO_SUPER)
print(f"  After zone filter: {df.shape[0]:,} rows")

print("  Building driver_code ...")
driver_code = np.zeros(len(df), dtype=int)
for code, col in DRIVER_COLS.items():
    if col in df.columns:
        mask = (df[col].values == 1) & (driver_code == 0)
        driver_code[mask] = code
df["driver_code"] = driver_code
df_loss = df[df["driver_code"] > 0].copy()
print(f"  Rows with an assigned driver: {len(df_loss):,}")

# ══════════════════════════════════════════════════════════════════════
# Method C 指标
# ══════════════════════════════════════════════════════════════════════
print("\nComputing Method C per super zone ...")
summary_C = []
for sz in SUPER_ZONE_LABELS:
    sub = df[df["super_zone"] == sz]
    n_tot = len(sub)
    lf_pos = sub.loc[sub["loss_fraction"] > 0, "loss_fraction"]
    n_loss = len(lf_pos)
    any_loss_pct = n_loss / n_tot * 100 if n_tot > 0 else np.nan
    lf_mean_cond = lf_pos.mean() if n_loss > 0 else np.nan
    lf_median_cond = lf_pos.median() if n_loss > 0 else np.nan
    lf_mean_all  = sub["loss_fraction"].mean() if n_tot > 0 else np.nan

    summary_C.append({
        "super_zone": sz,
        "n_total": n_tot,
        "n_any_loss": n_loss,
        "any_loss_pct": round(any_loss_pct, 4),
        "lf_mean_conditional": round(lf_mean_cond, 6),
        "lf_median_conditional": round(lf_median_cond, 6),
        "lf_mean_all": round(lf_mean_all, 6),
    })
    print(f"  {sz:<12}: n={n_tot:>9,d}  prevalence={any_loss_pct:5.2f}%  "
          f"intensity(cond)={lf_mean_cond*1000:6.2f}‰  "
          f"intensity(all)={lf_mean_all*1000:6.2f}‰")

df_summary_C = pd.DataFrame(summary_C)
df_summary_C.to_csv(os.path.join(OUT_DIR, "method_C_super.csv"), index=False)

# ══════════════════════════════════════════════════════════════════════
# 驱动力强度密度
# ══════════════════════════════════════════════════════════════════════
print("\nComputing driver intensity density ...")
driver_sum     = {sz: {} for sz in SUPER_ZONE_LABELS}
driver_density = {sz: {} for sz in SUPER_ZONE_LABELS}
for sz in SUPER_ZONE_LABELS:
    n_zone = (df["super_zone"] == sz).sum()
    sub_loss_sz = df_loss[df_loss["super_zone"] == sz]
    for d in range(1, 8):
        s = sub_loss_sz.loc[sub_loss_sz["driver_code"] == d,
                            "loss_fraction"].sum()
        driver_sum[sz][d]     = s
        driver_density[sz][d] = s / n_zone if n_zone > 0 else 0.0

logging_share_by_zone  = []
wildfire_share_by_zone = []
for sz in SUPER_ZONE_LABELS:
    total = sum(driver_sum[sz].values())
    log_share = driver_sum[sz][4] / total * 100 if total > 0 else 0.0
    fire_share = driver_sum[sz][5] / total * 100 if total > 0 else 0.0
    logging_share_by_zone.append(log_share)
    wildfire_share_by_zone.append(fire_share)

all_density_pm = [
    driver_density[sz][d] * 1000
    for sz in SUPER_ZONE_LABELS for d in range(1, 8)
]
global_max_pm = max(all_density_pm)

# ══════════════════════════════════════════════════════════════════════
# Panel (g) 背景
# ══════════════════════════════════════════════════════════════════════
def add_zone_background_g(ax):
    ax.axvspan(-0.5, 0.5, color="#e5f5e0", alpha=0.75, lw=0, zorder=0)
    ax.axvspan( 0.5, 2.5, color="#fde0dd", alpha=0.55, lw=0, zorder=0)
    ax.axvspan( 2.5, N_SUPER - 0.5, color="#f5f5f5",
               alpha=0.55, lw=0, zorder=0)


def add_zone_labels_g(ax, y_val, fs=None):
    fs = fs or FONT_SIZE_ZONE_TXT
    ax.text(0, y_val, "Protected\nArea", ha="center", va="bottom",
            fontsize=fs, fontweight="bold", color="#31a354")
    ax.text(1.5, y_val, "Intense Spillover\n(0–20 km)",
            ha="center", va="bottom",
            fontsize=fs, fontweight="bold", color="#cb181d")
    plateau_center = (2.5 + (N_SUPER - 0.5)) / 2
    ax.text(plateau_center, y_val, "Plateau Zone\n(>20 km)",
            ha="center", va="bottom",
            fontsize=fs, fontweight="bold", color="#636363")


# ══════════════════════════════════════════════════════════════════════
# 构图函数
# ══════════════════════════════════════════════════════════════════════
def build_figure():
    total_rows = NROWS_BAR + 1

    fig = plt.figure(figsize=(FIG_WIDTH_MM / 25.4, FIG_HEIGHT_MM / 25.4))
    gs = gridspec.GridSpec(
        total_rows, NCOLS_BAR,
        figure=fig,
        height_ratios=HEIGHT_RATIOS,
        hspace=HSPACE,
        wspace=WSPACE,
    )

    # ── 柱状图 (a)–(f) ────────────────────────────────────────────────
    axes_bar = []
    for i in range(N_SUPER):
        row = i // NCOLS_BAR
        col = i %  NCOLS_BAR
        ax = fig.add_subplot(gs[row, col])
        axes_bar.append(ax)

    for i, sz in enumerate(SUPER_ZONE_LABELS):
        ax     = axes_bar[i]
        letter = string.ascii_lowercase[i]

        ordered_vals_pm = [driver_density[sz][d] * 1000
                           for d in CUSTOM_DRIVER_ORDER]
        ordered_sums    = [driver_sum[sz][d] for d in CUSTOM_DRIVER_ORDER]
        xlbls  = [DRIVER_ABBR[d] for d in CUSTOM_DRIVER_ORDER]
        colors = [DRIVER_COLORS[d] for d in CUSTOM_DRIVER_ORDER]
        total_sum_sz = sum(ordered_sums)

        # Human / Natural 背景
        ax.axvspan(-0.5, 4.5, color="#e8f4fd", alpha=0.65, lw=0, zorder=0)
        ax.axvspan( 4.5, 6.5, color="#fff8e1", alpha=0.65, lw=0, zorder=0)

        bars = ax.bar(xlbls, ordered_vals_pm,
                      color=colors, edgecolor="white",
                      linewidth=0.5, width=0.70, zorder=3)

        for bar, code in zip(bars, CUSTOM_DRIVER_ORDER):
            if code in (4, 5):
                bar.set_edgecolor("black")
                bar.set_linewidth(0.9)

        # 柱顶百分比
        for bar, sm in zip(bars, ordered_sums):
            if total_sum_sz > 0:
                pct = sm / total_sum_sz * 100
                if pct > 5.0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + global_max_pm * 0.020,
                        f"{pct:.0f}%",
                        ha="center", va="bottom",
                        fontsize=FONT_SIZE_BAR_PCT,
                        color="#222", fontweight="bold", zorder=4,
                    )

        # Human / Natural 分组文字
        y_group = global_max_pm * 1.46
        ax.text(2,   y_group, "Human",   ha="center", va="center",
                fontsize=FONT_SIZE_GROUP_TXT,
                color="#1a5276", fontweight="bold")
        ax.text(5.5, y_group, "Natural", ha="center", va="center",
                fontsize=FONT_SIZE_GROUP_TXT,
                color="#784212", fontweight="bold")

        # ── 子图标题 ───────────────────────────────────────────────
        row_C = df_summary_C[df_summary_C["super_zone"] == sz].iloc[0]
        prevalence      = row_C["any_loss_pct"]
        mean_intensity  = row_C["lf_mean_all"] * 1000
        ax.set_title(
            f"({letter}) {sz}\n"
            f"Prevalence: {prevalence:.1f}%  |  "
            f"Intensity: {mean_intensity:.2f}‰",
            fontsize=FONT_SIZE_SUBTITLE, fontweight="bold",
            pad=BAR_TITLE_PAD, loc="left",
        )

        # Y 轴
        if i % NCOLS_BAR == 0:
            ax.set_ylabel("Driver intensity density (‰)",
                          fontsize=FONT_SIZE_LABEL)
        ax.set_ylim(0, global_max_pm * 1.60)

        # X 轴标签竖排
        ax.set_xticks(range(len(xlbls)))
        ax.set_xticklabels(
            xlbls,
            rotation=XTICK_ROTATION,
            ha="right" if XTICK_ROTATION > 45 else "center",
            fontsize=FONT_SIZE_XTICK_BAR,
        )

        ax.yaxis.grid(True, linestyle="-", color="#ffffff",
                      linewidth=0.8, zorder=1)
        ax.set_axisbelow(True)
        ax.yaxis.set_major_formatter(
            mticker.FuncFormatter(lambda x, _: f"{x:.2f}")
        )

    # ──────────────────────────────────────────────────────────────────
    # Panel (g)：Logging vs Wildfire
    # ──────────────────────────────────────────────────────────────────
    ax_g  = fig.add_subplot(gs[NROWS_BAR, :])
    ax_g2 = ax_g.twinx()

    x_pos     = list(range(N_SUPER))
    log_vals  = logging_share_by_zone
    wf_vals   = wildfire_share_by_zone
    y_max_log = max(log_vals)
    y_min_log = min(log_vals)
    y_max_wf  = max(wf_vals)

    add_zone_background_g(ax_g)
    add_zone_labels_g(ax_g, y_max_log * 1.05)

    ax_g.plot(x_pos, log_vals, "o-", color="#08519c",
              lw=2.5, ms=8, zorder=4, label="Logging (left)")
    ax_g.fill_between(x_pos, log_vals,
                      alpha=0.10, color="#08519c", zorder=3)
    ax_g2.plot(x_pos, wf_vals, "s--", color="#e6550d",
               lw=2.2, ms=7, zorder=4, label="Wildfire (right)")
    ax_g2.fill_between(x_pos, wf_vals,
                       alpha=0.10, color="#e6550d", zorder=3)

    # 数值标签
    for xi, v in zip(x_pos, log_vals):
        offset = (y_max_log - y_min_log) * 0.06
        ax_g.text(xi, v + offset, f"{v:.1f}%",
                  ha="center", va="bottom",
                  fontsize=FONT_SIZE_ANNOT,
                  color="#08519c", fontweight="bold", zorder=6)
    for xi, v in zip(x_pos, wf_vals):
        ax_g2.text(xi, v + y_max_wf * 0.06,
                   f"{v:.1f}%", ha="center", va="bottom",
                   fontsize=FONT_SIZE_ANNOT,
                   color="#e6550d", fontweight="bold", zorder=6)

    # 箭头注释
    log_span = max(y_max_log - y_min_log, 1e-9)
    ax_g.annotate(
        f"Logging lowest\ninside PA ({log_vals[0]:.1f}%)",
        xy=(0, log_vals[0]),
        xytext=(1.0, log_vals[0] - log_span * 0.35),
        fontsize=FONT_SIZE_ANNOT, color="#08519c", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#08519c",
                        lw=1.2, connectionstyle="arc3,rad=0.15"),
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white",
                  ec="#08519c", alpha=0.90, lw=0.8), zorder=7,
    )
    ax_g2.annotate(
        f"Wildfire peaks\ninside PA ({wf_vals[0]:.1f}%)",
        xy=(0, wf_vals[0]),
        xytext=(1.5, wf_vals[0] + y_max_wf * 0.55),
        fontsize=FONT_SIZE_ANNOT, color="#e6550d", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#e6550d",
                        lw=1.2, connectionstyle="arc3,rad=-0.2"),
        ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="white",
                  ec="#e6550d", alpha=0.90, lw=0.8), zorder=7,
    )

    ax_g.set_xticks(x_pos)
    ax_g.set_xticklabels(SUPER_ZONE_LABELS, rotation=0, ha="center",
                         fontsize=FONT_SIZE_TICK + 1)
    ax_g.set_xlabel("Distance from Protected Area boundary",
                    fontsize=FONT_SIZE_LABEL + 1)
    ax_g.set_ylabel("Logging share (%)",
                    fontsize=FONT_SIZE_LABEL + 0.5, color="#08519c")
    ax_g.tick_params(axis="y", labelcolor="#08519c",
                     labelsize=FONT_SIZE_TICK + 0.5)
    ax_g.set_xlim(-0.6, N_SUPER - 0.4)
    ax_g.set_ylim(max(0, y_min_log * 0.65), y_max_log * 1.22)

    ax_g2.set_ylabel("Wildfire share (%)",
                     fontsize=FONT_SIZE_LABEL + 0.5, color="#e6550d")
    ax_g2.tick_params(axis="y", labelcolor="#e6550d",
                      labelsize=FONT_SIZE_TICK + 0.5)
    ax_g2.set_ylim(0, y_max_wf * 1.85)
    ax_g2.spines["right"].set_visible(True)
    ax_g2.spines["right"].set_color("#e6550d")
    ax_g2.spines["right"].set_linewidth(0.8)
    ax_g.yaxis.grid(True, linestyle=":", color="#cccccc",
                    linewidth=0.5, zorder=1)

    # Panel G 图例
    h_log  = Line2D([0], [0], color="#08519c", marker="o",
                    lw=2.5, ms=7,
                    label="Logging share (%)")
    h_fire = Line2D([0], [0], color="#e6550d", marker="s",
                    lw=2.2, ms=6, ls="--",
                    label="Wildfire share (%)")
    ax_g.legend(handles=[h_log, h_fire], loc="center right",
                fontsize=FONT_SIZE_LEGEND + 0.5, frameon=True,
                framealpha=0.92, edgecolor="#cccccc")

    ax_g.set_title(
        f"({string.ascii_lowercase[N_SUPER]}) "
        "Logging vs Wildfire — driver share gradient across distance zones",
        fontsize=FONT_SIZE_TITLE, fontweight="bold",
        pad=8, loc="left"
    )

    # ──────────────────────────────────────────────────────────────────
    # ★★ 顶部驱动力图例 ★★
    # ──────────────────────────────────────────────────────────────────
    legend_handles = []
    legend_labels  = []
    for c in CUSTOM_DRIVER_ORDER:
        ec = "black" if c in (4, 5) else "#cccccc"
        lw = 0.9    if c in (4, 5) else 0.3
        legend_handles.append(
            Patch(facecolor=DRIVER_COLORS[c], edgecolor=ec, linewidth=lw)
        )
        # Publication legend: use full driver names; x-axis may remain abbreviated.
        legend_labels.append(DRIVER_FULL[c])

    top_legend = fig.legend(
        handles=legend_handles, labels=legend_labels,
        title="Forest loss drivers",
        title_fontsize=FONT_SIZE_LEGEND_TTL,
        loc="upper center",
        bbox_to_anchor=(0.5, LEGEND_Y_ANCHOR),   # [v8] 0.985
        ncol=4,
        fontsize=FONT_SIZE_LEGEND,
        frameon=True, framealpha=0.95, edgecolor="#aaaaaa",
        handlelength=LEGEND_HANDLELENGTH,
        handleheight=1.0,
        columnspacing=LEGEND_COLUMNSPACING,
        borderaxespad=0.3,
        borderpad=0.4,
    )
    top_legend._legend_box.sep = LEGEND_TITLE_PAD

    plt.subplots_adjust(
        left=ADJUST_LEFT,
        right=ADJUST_RIGHT,
        top=ADJUST_TOP,          # [v8] 0.86 → 0.92 ★核心修复★
        bottom=ADJUST_BOTTOM,
    )
    return fig


# ══════════════════════════════════════════════════════════════════════
# 导出
# ══════════════════════════════════════════════════════════════════════
print("\nSaving figures ...")
stem = f"spillover_final_v8_{TIMESTAMP}"

fig = build_figure()
fig.savefig(os.path.join(OUT_DIR, f"{stem}.png"),
            dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"  [1/3] PNG  -> {stem}.png")

fig = build_figure()
fig.savefig(os.path.join(OUT_DIR, f"{stem}.tiff"),
            dpi=600, bbox_inches="tight", facecolor="white",
            pil_kwargs={"compression": "tiff_lzw"})
plt.close(fig)
print(f"  [2/3] TIFF -> {stem}.tiff")

fig = build_figure()
fig.savefig(os.path.join(OUT_DIR, f"{stem}.pdf"),
            bbox_inches="tight", facecolor="white",
            metadata={"Title": "Spillover Effect v8"})
plt.close(fig)
print(f"  [3/3] PDF  -> {stem}.pdf")

# ══════════════════════════════════════════════════════════════════════
# 汇总 CSV
# ══════════════════════════════════════════════════════════════════════
df_out = df_summary_C.copy()
df_out["logging_share_pct"]  = logging_share_by_zone
df_out["wildfire_share_pct"] = wildfire_share_by_zone
for d in range(1, 8):
    df_out[f"sum_lf_{DRIVER_ABBR[d]}"]       = [
        driver_sum[sz][d] for sz in SUPER_ZONE_LABELS]
    df_out[f"density_permille_{DRIVER_ABBR[d]}"] = [
        driver_density[sz][d] * 1000 for sz in SUPER_ZONE_LABELS]
    df_out[f"share_pct_{DRIVER_ABBR[d]}"]    = [
        (driver_sum[sz][d] / sum(driver_sum[sz].values()) * 100)
        if sum(driver_sum[sz].values()) > 0 else 0
        for sz in SUPER_ZONE_LABELS
    ]
df_out.to_csv(os.path.join(OUT_DIR, "summary_C_drivers_super.csv"),
              index=False, encoding="utf-8-sig")
print(f"\n✅ Done.\n📁 {OUT_DIR}")

fig_preview = build_figure()
plt.show()
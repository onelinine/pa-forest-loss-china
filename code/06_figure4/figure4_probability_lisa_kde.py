#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig3_wildfire_vs_logging_v1_9_6.py
=============================================================================
★ v1.9.6 相对 v1.9.5 的改动（最小改动）:

  去掉 panel (a) 的指北针
    - 在 _panel_a() 里移除 add_north_arrow(ax) 调用
    - 比例尺（add_scale_bar）保留
    - 其他面板本来就没有指北针，不受影响

★ v1.9.5 改动（保留）:
  单独导出 panel a / b 不加 colorbar，所有 6 个独立面板尺寸统一
  为 5.5 × 5.0 英寸，底图轴位置 [0.14, 0.10, 0.83, 0.82]
  独立 colorbar 文件（Colorbar_wildfire / Colorbar_logging）仍然导出

★ v1.9.4 改动（保留）:
  - FS_PANEL: 13 → 16
  - GS_LEFT: 0.17 → 0.13
  - GS_HSPACE: 0.18 → 0.12，GS_WSPACE: 0.03 → 0.02
  - ROW_LABEL_X: 0.15 → 0.05

★ v1.9.2 改动（保留）: 四周边框全部显示
★ v1.9.1 改动（保留）: colorbar 上移、比例尺上移
=============================================================================
"""

import warnings
warnings.filterwarnings("ignore")

import os, shutil, tempfile, datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde as scipy_kde

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config  # noqa: E402

# ──────────────────────────────────────────────────────────────────────────
# 路径（九段线使用中文全角括号 （） ，请勿改为英文括号）
# ──────────────────────────────────────────────────────────────────────────
PARQUET_PATH    = str(config.FEATURE_PARQUET)
PATH_PA         = str(config.PA_SHP)
GS2024_DATA_DIR = str(config.GS2024_DIR)
PROV_SHP  = os.path.join(GS2024_DATA_DIR, "省.shp")
BDRY_SHP  = os.path.join(GS2024_DATA_DIR, "海上陆地国界线.shp")
NINE_SHP  = os.path.join(GS2024_DATA_DIR, "九段线（独）.shp")   # ★ 中文全角括号 (U+FF08/U+FF09)
UNDEF_SHP = os.path.join(GS2024_DATA_DIR, "未定国界.shp")
WGS84_CRS      = "EPSG:4326"
DRAW_UNDEFINED = True

_ts      = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR  = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        f"Fig4_WildVsLog_v1_9_7_audit_{_ts}")  # [audit] 输出到工作区
COMP_DIR = os.path.join(OUT_DIR, "panels")
os.makedirs(COMP_DIR, exist_ok=True)
print(f"Output : {OUT_DIR}")
print(f"Panels : {COMP_DIR}")

DRIVER_COLS_ORDER = [
    ("driver_perm_agri",      "Permanent Agriculture"),
    ("driver_hard_commodity", "Hard Commodity"),
    ("driver_shifting_cult",  "Shifting Cultivation"),
    ("driver_logging",        "Logging"),
    ("driver_wildfire",       "Wildfire"),
    ("driver_settlements",    "Settlement Expansion"),
    ("driver_other_natural",  "Other Natural"),
]

# ─── 色彩 ───
FIRE_CMAP = LinearSegmentedColormap.from_list(
    "fire", ["#fff7ec","#fdd49e","#fdbb84","#fc8d59","#d7301f","#7f0000"])
FIRE_PT   = "#d7301f";  FIRE_KDE = "#993404"

LOG_CMAP  = LinearSegmentedColormap.from_list(
    "log",  ["#f7fbff","#c6dbef","#6baed6","#2171b5","#084594"])
LOG_PT    = "#2171b5";  LOG_KDE  = "#084594"

LISA_FIRE = {1:"#b2182b", 3:"#f7c59c", 2:"#c6dbef", 4:"#fc8d59", 0:"#d4d4d4"}
LISA_LOG  = {1:"#2166ac", 3:"#d0e9ff", 2:"#fddbc7", 4:"#74add1", 0:"#d4d4d4"}
LISA_LABS = {1:"High–High", 3:"Low–Low", 2:"Low–High", 4:"High–Low", 0:"Not sig."}

PROV_FILL = "#f5f5f5";  PROV_EDGE = "#aaaaaa";  PROV_LW = 0.35
BDRY_CLR  = "#333333";  NINE_CLR  = "#333333"
BDRY_LW   = 0.9;        NINE_LW   = 1.1
UNDEF_CLR = "#777777";  UNDEF_LW  = 0.7

MAP_XLIM = (73.5, 135.5)
MAP_YLIM = (3.5,  54.0)

# ═══ 可调参数 ═══
FS_PANEL = 16
FS_AXIS  = 10
FS_TICK  = 9
FS_STATS = 9.5
FS_LEG   = 9
FS_CB    = 9
FS_COL   = 14
FS_ROW   = 14

ROW_LABEL_X = 0.05

GS_LEFT   = 0.13
GS_HSPACE = 0.12
GS_WSPACE = 0.02
GS_RIGHT  = 0.97
GS_TOP    = 0.97
GS_BOTTOM = 0.09

CB_BOTTOM_Y = 0.045
CB_BOTTOM_H = 0.012
CB_MRG      = 0.05

SCALE_BAR_X = 78.5
SCALE_BAR_Y = 27.0

FIG_W, FIG_H = 9.5, 12.0

PANEL_W    = 5.5
PANEL_H    = 5.0
PANEL_H_CB = 5.6   # 已废弃

TEXTBOX = dict(boxstyle="round,pad=0.40", fc="white",
               alpha=0.92, ec="#bbbbbb", lw=0.8)

LISA_LEG_ANCHOR = (0.01, 0.01)
LISA_LEG_LOC    = "lower left"

# ─── shp 工具 ───
def safe_read_shp(src, fallback_crs=WGS84_CRS):
    import geopandas as gpd
    if not src or not os.path.exists(src):
        print(f"  ⚠ 未找到: {src}"); return None
    for enc in ["utf-8","gbk"]:
        try: return gpd.read_file(src, encoding=enc)
        except Exception: continue
    try: return gpd.read_file(src, engine="pyogrio")
    except Exception: pass
    tmpd = None
    try:
        tmpd = tempfile.mkdtemp(prefix="shp_")
        base = os.path.splitext(src)[0]; bn = "t"
        for ext in [".shp",".dbf",".shx",".cpg"]:
            f = base+ext
            if os.path.exists(f): shutil.copy(f, os.path.join(tmpd, bn+ext))
        g = gpd.read_file(os.path.join(tmpd, bn+".shp"))
        return g.set_crs(fallback_crs, allow_override=True)
    except Exception as e:
        print(f"  ⚠ 读取失败: {e}"); return None
    finally:
        if tmpd: shutil.rmtree(tmpd, ignore_errors=True)


def plot_lines(gdf, ax, crs=None, color="#333", lw=0.8,
               zorder=9, ls="-", alpha=1.0):
    if gdf is None or gdf.empty: return False
    try:
        g = gdf.to_crs(crs) if (crs and gdf.crs) else gdf
        g.plot(ax=ax, color=color, linewidth=lw,
               linestyle=ls, zorder=zorder, alpha=alpha)
        return True
    except Exception as e:
        print(f"  ⚠ 线图层: {e}"); return False


# ─── 南海小窗口 ───
def add_nanhai(ax, prov_gdf, bdry_gdf, nine_gdf, pos=None):
    if pos is None:
        pos = [0.755, 0.035, 0.235, 0.290]
    ax_nh = ax.inset_axes(pos)
    if prov_gdf is not None:
        try:
            prov_gdf.plot(ax=ax_nh, color=PROV_FILL, edgecolor=PROV_EDGE,
                          linewidth=0.25, zorder=2)
        except Exception: pass
    plot_lines(bdry_gdf, ax_nh, WGS84_CRS, BDRY_CLR, 0.55, zorder=5)
    ok = plot_lines(nine_gdf, ax_nh, WGS84_CRS, NINE_CLR, 1.0, zorder=6)
    try:
        if ok and nine_gdf is not None and not nine_gdf.empty:
            nb = nine_gdf.total_bounds
            if not np.isnan(nb).any():
                nw, nv = nb[2]-nb[0], nb[3]-nb[1]
                ax_nh.set_xlim(nb[0]-nw*0.08, nb[2]+nw*0.08)
                ax_nh.set_ylim(nb[1]-nv*0.05, nb[3]+nv*0.12)
            else: raise ValueError
        else: raise ValueError
    except Exception:
        ax_nh.set_xlim(105, 125); ax_nh.set_ylim(3, 25)
    ax_nh.set_xticks([]); ax_nh.set_yticks([])
    for sp in ax_nh.spines.values():
        sp.set_visible(True); sp.set_color("#444"); sp.set_linewidth(0.8)
    return ax_nh


# ─── 底图 & 样式 ───
def draw_basemap(ax, prov_gdf, bdry_gdf, nine_gdf, undef_gdf):
    if prov_gdf is not None:
        prov_gdf.plot(ax=ax, color=PROV_FILL, edgecolor=PROV_EDGE,
                      linewidth=PROV_LW, zorder=2)
    plot_lines(bdry_gdf,  ax, WGS84_CRS, BDRY_CLR, BDRY_LW, zorder=8)
    plot_lines(nine_gdf,  ax, WGS84_CRS, NINE_CLR, NINE_LW, zorder=9)
    if DRAW_UNDEFINED:
        plot_lines(undef_gdf, ax, WGS84_CRS, UNDEF_CLR, UNDEF_LW,
                   zorder=8, ls=(0,(4,2)))


def style_ax(ax, show_x=True, show_y=True, show_ylabel=True):
    ax.set_xlim(*MAP_XLIM); ax.set_ylim(*MAP_YLIM)
    ax.spines["top"].set_visible(True);  ax.spines["right"].set_visible(True)
    ax.spines["left"].set_linewidth(0.7);   ax.spines["bottom"].set_linewidth(0.7)
    ax.spines["top"].set_linewidth(0.7);    ax.spines["right"].set_linewidth(0.7)
    if show_x:
        ax.set_xlabel("Longitude (°E)", fontsize=FS_AXIS, labelpad=3)
        ax.tick_params(axis="x", labelsize=FS_TICK, length=4, width=0.7, pad=2)
    else:
        ax.set_xticks([]); ax.tick_params(axis="x", length=0)
    if show_y:
        if show_ylabel:
            ax.set_ylabel("Latitude (°N)", fontsize=FS_AXIS, labelpad=3)
        else:
            ax.set_ylabel("")
        ax.tick_params(axis="y", labelsize=FS_TICK, length=4, width=0.7, pad=2)
    else:
        ax.set_yticks([]); ax.tick_params(axis="y", length=0)


def _base(ax, prov_gdf, bdry_gdf, nine_gdf, undef_gdf,
          show_x=True, show_y=True, show_ylabel=True):
    draw_basemap(ax, prov_gdf, bdry_gdf, nine_gdf, undef_gdf)
    style_ax(ax, show_x, show_y, show_ylabel=show_ylabel)
    add_nanhai(ax, prov_gdf, bdry_gdf, nine_gdf)


# ─── Cluster type 图例 ───
def _add_lisa_legend(ax, is_fire=True):
    cmap = LISA_FIRE if is_fire else LISA_LOG
    handles = [mpatches.Patch(color=cmap[k], label=LISA_LABS[k])
               for k in [1, 3, 2, 4, 0]]
    ax.legend(handles=handles,
              loc=LISA_LEG_LOC,
              bbox_to_anchor=LISA_LEG_ANCHOR,
              fontsize=FS_LEG,
              framealpha=0.92, edgecolor="#cccccc",
              handlelength=1.1, handleheight=0.9,
              borderpad=0.5, labelspacing=0.28,
              title="Cluster type", title_fontsize=FS_LEG+0.5)


# ─── 指北针（函数保留，但 v1.9.6 不再被调用）───
def add_north_arrow(ax, x=0.630, y=0.940, arrow_len=0.042):
    ax.annotate("", xy=(x, y+arrow_len), xytext=(x, y-arrow_len*0.15),
                xycoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", color="#1a1a1a",
                                lw=1.3, mutation_scale=13), zorder=22)
    ax.text(x, y+arrow_len+0.020, "N", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=FS_AXIS+2,
            fontweight="bold", color="#1a1a1a", zorder=22)


# ─── 比例尺 ───
def add_scale_bar(ax, x_data=None, y_data=None, length_km=500, lat_ref=35.0):
    if x_data is None:
        x_data = SCALE_BAR_X
    if y_data is None:
        y_data = SCALE_BAR_Y
    kpd = 111.32 * np.cos(np.deg2rad(lat_ref))
    ldeg = length_km / kpd
    yr = ax.get_ylim(); h = max((yr[1]-yr[0])*0.009, 0.3)
    for i, fc in enumerate(["#333","white"]):
        ax.add_patch(Rectangle((x_data+i*ldeg/2, y_data), ldeg/2, h,
                               fc=fc, ec="#333", lw=0.8, zorder=19))
    ax.text(x_data,      y_data-h*2.8, "0",
            ha="center", fontsize=FS_TICK-0.5, zorder=20, va="top")
    ax.text(x_data+ldeg, y_data-h*2.8, f"{length_km} km",
            ha="center", fontsize=FS_TICK-0.5, zorder=20, va="top")


# ─── colorbar ───
def _add_colorbar(fig, pos_obj, sc_obj, label, is_bbox=True):
    CB_H = 0.010; CB_GAP = 0.014; _MRG = 0.05
    if is_bbox:
        p = pos_obj
        cax = fig.add_axes([p.x0+p.width*_MRG, p.y0-CB_GAP-CB_H,
                             p.width*(1-2*_MRG), CB_H])
    else:
        x0, y0, w, h = pos_obj
        cax = fig.add_axes([x0+w*_MRG, y0-CB_GAP-CB_H,
                             w*(1-2*_MRG), CB_H])
    cb = fig.colorbar(sc_obj, cax=cax, orientation="horizontal")
    cb.set_label(label, fontsize=FS_CB, labelpad=3)
    cb.ax.tick_params(labelsize=FS_CB-0.5, length=2.5, width=0.7, pad=1.5)
    cb.ax.xaxis.set_label_position("bottom")
    cb.ax.xaxis.set_ticks_position("bottom")
    cb.outline.set_linewidth(0.6)
    return cb


# ─── 面板标签 ───
def plabel(ax, letter):
    ax.text(-0.01, 1.02, f"({letter})", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=FS_PANEL,
            fontweight="bold", color="#111")


# ─── 保存 ───
def save_all(fig, name, folder=None):
    base = os.path.join(folder or OUT_DIR, name)
    for ext in ["png","pdf","tif"]:
        kw = dict(dpi=300, bbox_inches="tight", pad_inches=0.05,
                  facecolor="white")
        if ext == "tif":
            fig.savefig(base+"."+ext, **kw, format="tiff",
                        pil_kwargs={"compression":"tiff_lzw"})
        else:
            fig.savefig(base+"."+ext, **kw)


# ─── 采样 ───
def stratified_sample(df, n=15000, grid=0.5, seed=42):
    df = df.copy()
    gx = np.floor(df["longitude"].values/grid).astype(int)
    gy = np.floor(df["latitude"].values /grid).astype(int)
    df["_c"] = gx*100_000+gy
    nc = df["_c"].nunique(); cap = max(int(np.ceil(n/nc*1.3)), 3)
    s  = df.groupby("_c", group_keys=False)\
           .apply(lambda x: x.sample(min(len(x),cap), random_state=seed))
    if len(s) > n: s = s.sample(n, random_state=seed)
    return s.drop(columns="_c").reset_index(drop=True)


# ═══ 模块化面板函数 ═══
def _panel_a(fig, ax, sdf, w_col, n_s, gdf_bundle,
             show_x=False, show_y=True, show_ylabel=True,
             add_legend=False):
    prov_gdf, bdry_gdf, nine_gdf, undef_gdf = gdf_bundle
    _base(ax, prov_gdf, bdry_gdf, nine_gdf, undef_gdf,
          show_x, show_y, show_ylabel)
    sc = ax.scatter(sdf["longitude"], sdf["latitude"],
                    c=sdf[w_col], cmap=FIRE_CMAP,
                    s=3, alpha=0.90, zorder=4, rasterized=True,
                    vmin=0, vmax=1, edgecolors="none")
    ax.text(0.02, 0.97, f"Mean = {sdf[w_col].mean():.3f}   n = {n_s:,}",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=FS_STATS, bbox=TEXTBOX, zorder=12)
    # ★ [v1.9.6] 去掉指北针，只保留比例尺
    # add_north_arrow(ax)   # ← v1.9.5 还在，v1.9.6 移除
    add_scale_bar(ax)
    if False:  # [audit 2026-10-29] LISA 图例只适用于 c、d
        _add_lisa_legend(ax, is_fire=True)
    plabel(ax, "a"); return sc


def _panel_b(fig, ax, sdf, l_col, n_s, gdf_bundle,
             show_x=False, show_y=False, show_ylabel=True,
             add_legend=False):
    prov_gdf, bdry_gdf, nine_gdf, undef_gdf = gdf_bundle
    _base(ax, prov_gdf, bdry_gdf, nine_gdf, undef_gdf,
          show_x, show_y, show_ylabel)
    sc = ax.scatter(sdf["longitude"], sdf["latitude"],
                    c=sdf[l_col], cmap=LOG_CMAP,
                    s=3, alpha=0.90, zorder=4, rasterized=True,
                    vmin=0, vmax=1, edgecolors="none")
    ax.text(0.02, 0.97, f"Mean = {sdf[l_col].mean():.3f}   n = {n_s:,}",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=FS_STATS, bbox=TEXTBOX, zorder=12)
    if False:  # [audit 2026-10-29] LISA 图例只适用于 c、d
        _add_lisa_legend(ax, is_fire=False)
    plabel(ax, "b"); return sc


def _panel_c(fig, ax, sdf, c_f, mi_f, gdf_bundle,
             show_x=False, show_y=True, show_ylabel=True,
             add_legend=False):
    prov_gdf, bdry_gdf, nine_gdf, undef_gdf = gdf_bundle
    _base(ax, prov_gdf, bdry_gdf, nine_gdf, undef_gdf,
          show_x, show_y, show_ylabel)
    for cat in [0,3,2,4,1]:
        m = c_f==cat
        if not m.any(): continue
        ax.scatter(sdf.loc[m,"longitude"], sdf.loc[m,"latitude"],
                   s=(12 if cat!=0 else 2.5), c=LISA_FIRE[cat],
                   alpha=(1.0 if cat!=0 else 0.4),
                   zorder=(5 if cat!=0 else 3),
                   rasterized=True, edgecolors="none")
    if add_legend:
        _add_lisa_legend(ax, is_fire=True)
    ax.text(0.02, 0.97,
            f"Moran\'s $I$ = {mi_f.I:.3f}\n"
            f"HH {(c_f==1).sum():,}   LL {(c_f==3).sum():,}",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=FS_STATS, bbox=TEXTBOX, zorder=12)
    plabel(ax, "c")


def _panel_d(fig, ax, sdf, c_l, mi_l, gdf_bundle,
             show_x=False, show_y=False, show_ylabel=True,
             add_legend=False):
    prov_gdf, bdry_gdf, nine_gdf, undef_gdf = gdf_bundle
    _base(ax, prov_gdf, bdry_gdf, nine_gdf, undef_gdf,
          show_x, show_y, show_ylabel)
    for cat in [0,3,2,4,1]:
        m = c_l==cat
        if not m.any(): continue
        ax.scatter(sdf.loc[m,"longitude"], sdf.loc[m,"latitude"],
                   s=(12 if cat!=0 else 2.5), c=LISA_LOG[cat],
                   alpha=(1.0 if cat!=0 else 0.4),
                   zorder=(5 if cat!=0 else 3),
                   rasterized=True, edgecolors="none")
    if add_legend:
        _add_lisa_legend(ax, is_fire=False)
    ax.text(0.02, 0.97,
            f"Moran\'s $I$ = {mi_l.I:.3f}\n"
            f"HH {(c_l==1).sum():,}   LL {(c_l==3).sum():,}",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=FS_STATS, bbox=TEXTBOX, zorder=12)
    plabel(ax, "d")


def _panel_e(fig, ax, df_fire, n_s, pct_f, KDE_BW, Xi, Yi, gdf_bundle,
             show_x=True, show_y=True, show_ylabel=True,
             add_legend=False):
    prov_gdf, bdry_gdf, nine_gdf, undef_gdf = gdf_bundle
    _base(ax, prov_gdf, bdry_gdf, nine_gdf, undef_gdf,
          show_x, show_y, show_ylabel)
    if len(df_fire) > 0:
        ax.scatter(df_fire["longitude"], df_fire["latitude"],
                   s=2.5, c=FIRE_PT, alpha=0.55, zorder=4,
                   rasterized=True, edgecolors="none")
        if len(df_fire) >= 10:
            try:
                kde = scipy_kde(np.vstack([df_fire["longitude"].values,
                                           df_fire["latitude"].values]),
                                bw_method=KDE_BW)
                Zf = kde(np.vstack([Xi.ravel(), Yi.ravel()])).reshape(Xi.shape)
                ax.contourf(Xi, Yi,
                            np.ma.masked_where(Zf<Zf.max()*0.05, Zf),
                            levels=7,
                            cmap=LinearSegmentedColormap.from_list(
                                "fk",["#fdd49e","#fc8d59","#d7301f","#7f0000"]),
                            alpha=0.55, zorder=5)
                ax.contour(Xi, Yi, np.ma.masked_where(Zf<Zf.max()*0.05, Zf), levels=np.linspace(Zf.max()*0.05, Zf.max(), 6)[1:], colors=FIRE_KDE,  # [audit] 去掉低密度尾部的多余等值线
                           linewidths=1.0, alpha=0.85, zorder=6)
            except Exception as e: print(f"  Wildfire KDE err: {e}")
    ax.text(0.02, 0.97,
            f"n = {len(df_fire):,} / {n_s:,}  ({pct_f:.1f}%)",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=FS_STATS, bbox=TEXTBOX, zorder=12)
    if False:  # [audit 2026-10-29] LISA 图例只适用于 c、d
        _add_lisa_legend(ax, is_fire=True)
    plabel(ax, "e")


def _panel_f(fig, ax, df_log, n_s, pct_l, KDE_BW, Xi, Yi, gdf_bundle,
             show_x=True, show_y=False, show_ylabel=True,
             add_legend=False):
    prov_gdf, bdry_gdf, nine_gdf, undef_gdf = gdf_bundle
    _base(ax, prov_gdf, bdry_gdf, nine_gdf, undef_gdf,
          show_x, show_y, show_ylabel)
    if len(df_log) > 0:
        ax.scatter(df_log["longitude"], df_log["latitude"],
                   s=2.5, c=LOG_PT, alpha=0.55, zorder=4,
                   rasterized=True, edgecolors="none")
        if len(df_log) >= 10:
            try:
                kde = scipy_kde(np.vstack([df_log["longitude"].values,
                                           df_log["latitude"].values]),
                                bw_method=KDE_BW)
                Zl = kde(np.vstack([Xi.ravel(), Yi.ravel()])).reshape(Xi.shape)
                ax.contourf(Xi, Yi,
                            np.ma.masked_where(Zl<Zl.max()*0.05, Zl),
                            levels=7,
                            cmap=LinearSegmentedColormap.from_list(
                                "lk",["#c6dbef","#6baed6","#2171b5","#084594"]),
                            alpha=0.55, zorder=5)
                ax.contour(Xi, Yi, np.ma.masked_where(Zl<Zl.max()*0.05, Zl), levels=np.linspace(Zl.max()*0.05, Zl.max(), 6)[1:], colors=LOG_KDE,  # [audit] 去掉低密度尾部的多余等值线
                           linewidths=1.0, alpha=0.85, zorder=6)
            except Exception as e: print(f"  Logging KDE err: {e}")
    ax.text(0.02, 0.97,
            f"n = {len(df_log):,} / {n_s:,}  ({pct_l:.1f}%)",
            transform=ax.transAxes, va="top", ha="left",
            fontsize=FS_STATS, bbox=TEXTBOX, zorder=12)
    if False:  # [audit 2026-10-29] LISA 图例只适用于 c、d
        _add_lisa_legend(ax, is_fire=False)
    plabel(ax, "f")


# ═══ 独立面板导出 ═══
def export_individual_panels(sdf, w_col, l_col, n_s,
                              c_f, mi_f, c_l, mi_l,
                              df_fire, df_log, pct_f, pct_l,
                              KDE_BW, Xi, Yi, gdf_bundle):
    print("\n[导出独立面板]")
    import matplotlib as mpl

    configs = [
        ("a", PANEL_H, False),
        ("b", PANEL_H, False),
        ("c", PANEL_H, False),
        ("d", PANEL_H, False),
        ("e", PANEL_H, False),
        ("f", PANEL_H, False),
    ]
    panel_fns = {
        "a": lambda fig,ax,kw: _panel_a(fig,ax,sdf,w_col,n_s,gdf_bundle,
                                        True,True,True,add_legend=True),
        "b": lambda fig,ax,kw: _panel_b(fig,ax,sdf,l_col,n_s,gdf_bundle,
                                        True,True,True,add_legend=True),
        "c": lambda fig,ax,kw: _panel_c(fig,ax,sdf,c_f,mi_f,gdf_bundle,
                                        True,True,True,add_legend=True),
        "d": lambda fig,ax,kw: _panel_d(fig,ax,sdf,c_l,mi_l,gdf_bundle,
                                        True,True,True,add_legend=True),
        "e": lambda fig,ax,kw: _panel_e(fig,ax,df_fire,n_s,pct_f,
                                        KDE_BW,Xi,Yi,gdf_bundle,True,True,True,
                                        add_legend=True),
        "f": lambda fig,ax,kw: _panel_f(fig,ax,df_log,n_s,pct_l,
                                        KDE_BW,Xi,Yi,gdf_bundle,True,True,True,
                                        add_legend=True),
    }
    names = {"a":"Panel_a_wildfire_prob","b":"Panel_b_logging_prob",
             "c":"Panel_c_wildfire_LISA","d":"Panel_d_logging_LISA",
             "e":"Panel_e_wildfire_KDE", "f":"Panel_f_logging_KDE"}
    cb_labels = {"a":"Wildfire probability","b":"Logging probability"}

    for pid, ph, has_cb in configs:
        fig = plt.figure(figsize=(PANEL_W, ph), facecolor="white")
        bot = 0.20 if has_cb else 0.10
        ax  = fig.add_axes([0.14, bot, 0.83, 0.92-bot])
        sc  = panel_fns[pid](fig, ax, {})
        if has_cb and sc is not None:
            _add_colorbar(fig,[0.14,bot,0.83,0.92-bot],sc,
                          cb_labels[pid],is_bbox=False)
        save_all(fig, names[pid], COMP_DIR)
        plt.close(fig)
        print(f"  ✓ Panel_{pid} (PNG/PDF/TIF)  [尺寸 {PANEL_W}×{ph} 英寸]")

    # 独立 colorbar
    for cmap, lbl, cname in [
        (FIRE_CMAP, "Wildfire probability", "Colorbar_wildfire"),
        (LOG_CMAP,  "Logging probability",  "Colorbar_logging"),
    ]:
        fig = plt.figure(figsize=(4.0, 0.65), facecolor="white")
        ax_cb = fig.add_axes([0.05, 0.50, 0.90, 0.38])
        norm = mpl.colors.Normalize(vmin=0, vmax=1)
        sm   = mpl.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
        cb   = fig.colorbar(sm, cax=ax_cb, orientation="horizontal")
        cb.set_label(lbl, fontsize=FS_CB+1, labelpad=3)
        cb.ax.tick_params(labelsize=FS_CB, length=3, width=0.8)
        cb.ax.xaxis.set_label_position("bottom")
        cb.ax.xaxis.set_ticks_position("bottom")
        cb.outline.set_linewidth(0.6)
        save_all(fig, cname, COMP_DIR)
        plt.close(fig)
        print(f"  ✓ {cname} (PNG/PDF/TIF)")

    print(f"  全部独立面板 → {COMP_DIR}")


# ═══ 主函数 ═══
def make_fig3():
    import geopandas as gpd

    print("[加载底图]")
    prov_gdf  = safe_read_shp(PROV_SHP)
    bdry_gdf  = safe_read_shp(BDRY_SHP)
    nine_gdf  = safe_read_shp(NINE_SHP)
    undef_gdf = safe_read_shp(UNDEF_SHP) if DRAW_UNDEFINED else None
    if prov_gdf is not None and prov_gdf.crs is not None:
        try: prov_gdf = prov_gdf.to_crs(WGS84_CRS)
        except Exception: pass
    for g, n in [(prov_gdf,"省"),(bdry_gdf,"国界"),
                 (nine_gdf,"九段线"),(undef_gdf,"未定")]:
        if g is not None:
            b = g.total_bounds
            print(f"  ✓ {n}: {len(g)} 要素  "
                  f"x=[{b[0]:.1f},{b[2]:.1f}] y=[{b[1]:.1f},{b[3]:.1f}]")
    gdf_bundle = (prov_gdf, bdry_gdf, nine_gdf, undef_gdf)

    print("[加载数据]")
    df_raw = pd.read_parquet(PARQUET_PATH, engine="pyarrow")
    df_raw["zone_id"] = df_raw["zone_id"].astype(float).astype(int)
    df_raw = df_raw[df_raw["zone_id"].between(1,13)].copy()
    drv_arr = np.full(len(df_raw), "", dtype=object)
    for col, name in DRIVER_COLS_ORDER:
        if col in df_raw.columns:
            m = (df_raw[col].values==1) & (drv_arr=="")
            drv_arr[m] = name
    df_raw["main_driver"] = drv_arr
    df = (df_raw[df_raw["loss_binary_5pct"]==1].copy()
          if "loss_binary_5pct" in df_raw.columns
          else df_raw[df_raw["main_driver"]!=""].copy()).reset_index(drop=True)
    print(f"  Loss pixels: {len(df):,}")

    w_col = "prob_wildfire" if "prob_wildfire" in df.columns else None
    l_col = "prob_logging"  if "prob_logging"  in df.columns else None
    if w_col is None:
        df["_wf"] = (df["main_driver"]=="Wildfire").astype(float); w_col="_wf"
    if l_col is None:
        df["_lg"] = (df["main_driver"]=="Logging").astype(float);  l_col="_lg"

    print("[采样 + LISA]")
    try:
        from libpysal.weights import KNN
        from esda.moran import Moran, Moran_Local
    except ImportError as e:
        print(f"  ✗ {e}"); return

    N_S, GRID, K, SEED = 15000, 0.5, 8, 42
    sdf = stratified_sample(
        df[["longitude","latitude","main_driver",w_col,l_col]].dropna(),
        n=N_S, grid=GRID, seed=SEED)
    n_s = len(sdf)
    W = KNN.from_array(sdf[["longitude","latitude"]].values, k=K); W.transform="R"
    mi_f = Moran(sdf[w_col].values, W)
    lm_f = Moran_Local(sdf[w_col].values, W, seed=SEED)
    c_f  = np.where(lm_f.p_sim < 0.05, lm_f.q, 0)
    mi_l = Moran(sdf[l_col].values, W)
    lm_l = Moran_Local(sdf[l_col].values, W, seed=SEED)
    c_l  = np.where(lm_l.p_sim < 0.05, lm_l.q, 0)
    print(f"  Sample={n_s:,}  Wildfire I={mi_f.I:.4f}  Logging I={mi_l.I:.4f}")

    df_fire = sdf[sdf["main_driver"]=="Wildfire"].copy()
    df_log  = sdf[sdf["main_driver"]=="Logging"].copy()
    pct_f   = len(df_fire)/n_s*100;  pct_l = len(df_log)/n_s*100
    KDE_BW  = 0.06
    xi = np.linspace(73,136,250); yi = np.linspace(3.0,54.5,200)
    Xi, Yi = np.meshgrid(xi, yi)

    plt.rcParams.update({
        "font.family":"sans-serif",
        "font.sans-serif":["Helvetica","Arial","DejaVu Sans"],
        "font.size": FS_STATS, "axes.linewidth": 0.8,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.major.size": 4,   "ytick.major.size": 4,
        "pdf.fonttype":42, "ps.fonttype":42,
    })

    print("[生成合并图]")
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")

    gs  = GridSpec(3, 2, figure=fig,
                   hspace=GS_HSPACE, wspace=GS_WSPACE,
                   left=GS_LEFT, right=GS_RIGHT,
                   top=GS_TOP,   bottom=GS_BOTTOM)

    ax_a = fig.add_subplot(gs[0,0]); ax_b = fig.add_subplot(gs[0,1])
    ax_c = fig.add_subplot(gs[1,0]); ax_d = fig.add_subplot(gs[1,1])
    ax_e = fig.add_subplot(gs[2,0]); ax_f = fig.add_subplot(gs[2,1])

    sc_f = _panel_a(fig,ax_a,sdf,w_col,n_s,gdf_bundle,
                    show_x=False, show_y=True, show_ylabel=True,
                    add_legend=True)
    sc_l = _panel_b(fig,ax_b,sdf,l_col,n_s,gdf_bundle,
                    show_x=False, show_y=False, show_ylabel=True,
                    add_legend=True)
    _panel_c(fig,ax_c,sdf,c_f,mi_f,gdf_bundle,
             show_x=False, show_y=True, show_ylabel=True,
             add_legend=True)
    _panel_d(fig,ax_d,sdf,c_l,mi_l,gdf_bundle,
             show_x=False, show_y=False, show_ylabel=True,
             add_legend=True)
    _panel_e(fig,ax_e,df_fire,n_s,pct_f,KDE_BW,Xi,Yi,gdf_bundle,
             show_x=True, show_y=True, show_ylabel=True,
             add_legend=True)
    _panel_f(fig,ax_f,df_log,n_s,pct_l,KDE_BW,Xi,Yi,gdf_bundle,
             show_x=True, show_y=False, show_ylabel=True,
             add_legend=True)

    for ax_row, rlbl in [(ax_a, "Probability"),
                          (ax_c, "LISA clusters"),
                          (ax_e, "KDE density")]:
        pos = ax_row.get_position()
        row_center_y = (pos.y0 + pos.y1) / 2
        fig.text(
            ROW_LABEL_X, row_center_y, rlbl,
            ha="center", va="center",
            fontsize=FS_ROW, fontweight="bold",
            rotation=90, color="#222222"
        )

    for ax_top, lbl, clr in [(ax_a, "Wildfire", "#b30000"),
                              (ax_b, "Logging",  "#084594")]:
        ax_top.text(0.50, 1.06, lbl, transform=ax_top.transAxes,
                    ha="center", va="bottom",
                    fontsize=FS_COL, fontweight="bold", color=clr)

    fig.canvas.draw()
    import matplotlib as mpl

    for ax_col, cmap, lbl in [
        (ax_e, FIRE_CMAP, "Predicted wildfire probability (panel a)"),  # [audit] 色标只对应 a、b
        (ax_f, LOG_CMAP,  "Predicted logging probability (panel b)"),
    ]:
        pos = ax_col.get_position()
        cax = fig.add_axes([
            pos.x0 + pos.width * CB_MRG,
            CB_BOTTOM_Y,
            pos.width * (1 - 2 * CB_MRG),
            CB_BOTTOM_H
        ])
        norm = mpl.colors.Normalize(vmin=0, vmax=1)
        sm   = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_label(lbl, fontsize=FS_CB, labelpad=3)
        cb.ax.tick_params(labelsize=FS_CB-0.5, length=2.5, width=0.7, pad=1.5)
        cb.ax.xaxis.set_label_position("bottom")
        cb.ax.xaxis.set_ticks_position("bottom")
        cb.outline.set_linewidth(0.6)

    save_all(fig, "Fig4_wildfire_vs_logging_v1_9_7_audit")
    plt.close(fig)
    print("  ✓ 合并图 (PNG/PDF/TIF)")

    export_individual_panels(
        sdf, w_col, l_col, n_s,
        c_f, mi_f, c_l, mi_l,
        df_fire, df_log, pct_f, pct_l,
        KDE_BW, Xi, Yi, gdf_bundle
    )

    print(f"\n✅ 完成  →  {OUT_DIR}")


if __name__ == "__main__":
    make_fig3()


# =============================================================================
# CHANGELOG  v1.9.5 → v1.9.6
# =============================================================================
# [FIX] 去掉 panel (a) 的指北针
#   - _panel_a() 里，add_north_arrow(ax) 调用被注释掉：
#       原：  add_north_arrow(ax); add_scale_bar(ax)
#       现：  # add_north_arrow(ax)   ← v1.9.6 移除
#                 add_scale_bar(ax)
#   - 比例尺仍然保留。
#   - add_north_arrow() 函数本体保留，只是不再被调用，
#     如果以后要加回去，把那行取消注释即可。
#   - 其他一切（合并图、其他 panel、独立 colorbar、布局参数）未动。
# =============================================================================
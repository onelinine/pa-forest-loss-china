# Source: E3-15雨云图.ipynb, cell 25
# -*- coding: utf-8 -*-
"""
Nature-Style ML Pipeline: Figure 2 — Split Violin Plots v17
================================================================================
[v17 相对 v16 的修改 — 共 2 项、只修 abcd 面板标签]

★ 修改 1：abcd 面板标签上移，避免与顶部 Cliff\'s δ 数字重叠
  PANEL_LABEL_Y: 1.08 → 1.22
  
  原因诊断：v16 中 FS_panel=28 + y=1.08 + va="top"，panel 高 2.94 inch，
  标签顶在 axes 上方 17 pt，标签底却在 axes 下方 11 pt（跌进数据区）。
  而 Cliff\'s δ 数字顶约在数据 y=5.88 处，与标签底 4.98 重叠。
  现调到 1.22 后，标签底在数据 y=6.19，与 δ 数字顶间隔 ~0.15 inch。

★ 修改 2：abcd 面板标签字号加大
  FS["panel"]: 28 → 32

保留不动：PANEL_LABEL_X = -0.10、其他所有 v16 设置（WF/LG tightbbox 动态定位、
  title 简化、几何参数、字号体系、图例布局、所有其他逻辑）
================================================================================
[v16 相对 v15 的修改 — 共 6 项]

★ 修改 1：WF/LG 数值行 绿定到每个 ax（修复 v15 与 c 图“贴错”问题）
  v15 用 fig.text + 全局 DY_WF_ROW0/ROW1 来绘制，受 HSPACE 影响，
  a 图下方的 WF/LG 在视觉上反而靠近 c 图。
  v16 用 ax.get_tightbbox(renderer) 取出每个子图实际的底边（含 xtick），
  把 WF/LG 行画在那条线下面，以后不论怎么调布局，
  a 图的 WF/LG 始终紧跟 a 图。

★ 修改 2：WF/LG 数值字号加大 + 加粗 + 千合震颜色
  FS["below_tbl"]:     15 → 19
  FS["below_tbl_hdr"]: 16 → 20
  数值加粗；WF 用火色，LG 用蓝色——对比度明显增强

★ 修改 3：简化每个子图的 title
  原："Human Activity  (n = 6 features)   — top bars: Cliff\'s δ"
  现："Human Activity"
  【Cliff\'s δ 的说明转移到图例里】

★ 修改 4：xtick / panel / title / legend 字号统一加大
  FS["xtick"]: 14 → 16
  FS["title"]: 17 → 20
  FS["panel"]: 26 → 28
  FS["legend"]: 15 → 17
  FS["annot"]: 13 → 15

★ 修改 5：四个 panel 拉大，减少左右留白
  GS_LEFT:   0.07 → 0.05
  GS_BOTTOM: 0.28 → 0.26  （WF/LG 不再占大块，需留出二行图例空间）
  HSPACE:    1.30 → 1.10  （适度缩小，避免 ab 的 WF/LG 视觉靠近 cd）
  WSPACE:    0.22 → 0.18

★ 修改 6：图例由 1 行 6 列 → 2 行 3 列，释放底部横向空间
  ncol: 6 → 3
  并将 δ>0 / δ<0 的文字改为“(top bar) Logging/Wildfire higher”，代替子图 title

保留不动：21 个特征、四簇结构、小提琴本体、Cliff\'s δ 顶部色条、
  overflow markers、中位数+IQR、CSV 输出逻辑
================================================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu, gaussian_kde
from datetime import datetime

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config  # noqa: E402

warnings.filterwarnings("ignore")

# =============================================================================
# 1. 路径配置
# =============================================================================
PARQUET_PATH = str(config.FEATURE_PARQUET_METHODA)
DRIVER_COL_LOGGING  = "driver_logging"
DRIVER_COL_WILDFIRE = "driver_wildfire"
LOSS_FRAC_COL       = "loss_fraction"

# =============================================================================
# 2. 21 特征清单
# =============================================================================
PIXEL_FEATURE_WHITELIST = [
    # ── Human Activity (6 features)
    "dist_to_road_km", "dist_to_cropland_km",
    "travel_time_min",
    "population_lt_mean", "population_land_lt_mean", "nightlight_lt_mean",
    # ── Climate / Water (7 features)
    "lst_day_mean_lt_mean", "lst_night_mean_lt_mean", "lst_diurnal_range_lt_mean",
    "et_sum_lt_mean", "et_pet_ratio_lt_mean", "pet_sum_lt_mean",
    "water_deficit_lt_mean",
    # ── Vegetation Baseline (4 features)
    "ndvi_mean_lt_mean", "evi_mean_lt_mean", "agb_mean_lt_mean", "treecover2000",
    # ── Topography (4 features)
    "elevation", "slope", "aspect_cos", "aspect_sin",
]
FIXED_EFFECT_COLS       = ["province_id", "elev_bin_code"]
ALL_FEATURES_FOR_DROPNA = PIXEL_FEATURE_WHITELIST + FIXED_EFFECT_COLS
ELEV_BINS               = [-100, 200, 500, 1000, 2000, 3500, 9000]
ELEV_BIN_LABELS         = [0, 1, 2, 3, 4, 5]

STATIC_COLS = [
    "elevation", "slope", "aspect_cos", "aspect_sin", "treecover2000",
    "dist_to_road_km", "dist_to_cropland_km", "travel_time_min",
]
DYNAMIC_COLS_RAW2LT = {
    "lst_day_mean":      "lst_day_mean_lt_mean",
    "lst_night_mean":    "lst_night_mean_lt_mean",
    "lst_diurnal_range": "lst_diurnal_range_lt_mean",
    "et_sum":            "et_sum_lt_mean",
    "et_pet_ratio":      "et_pet_ratio_lt_mean",
    "pet_sum":           "pet_sum_lt_mean",
    "water_deficit":     "water_deficit_lt_mean",
    "ndvi_mean":         "ndvi_mean_lt_mean",
    "evi_mean":          "evi_mean_lt_mean",
    "agb_mean":          "agb_mean_lt_mean",
    "population":        "population_lt_mean",
    "population_land":   "population_land_lt_mean",
    "nightlight":        "nightlight_lt_mean",
}

# =============================================================================
# 3. 4 簇结构
# =============================================================================
FEATURE_CLUSTERS = {
    "Human Activity": [
        "dist_to_road_km", "dist_to_cropland_km", "travel_time_min",
        "population_lt_mean", "population_land_lt_mean", "nightlight_lt_mean",
    ],
    "Climate / Water": [
        "lst_day_mean_lt_mean", "lst_night_mean_lt_mean", "lst_diurnal_range_lt_mean",
        "et_sum_lt_mean", "et_pet_ratio_lt_mean", "pet_sum_lt_mean",
        "water_deficit_lt_mean",
    ],
    "Vegetation Baseline": [
        "ndvi_mean_lt_mean", "evi_mean_lt_mean", "agb_mean_lt_mean", "treecover2000",
    ],
    "Topography": [
        "elevation", "slope", "aspect_cos", "aspect_sin",
    ],
}
CLUSTER_ORDER = list(FEATURE_CLUSTERS.keys())
CLUSTER_COLORS = {
    "Human Activity":      "#C0392B",
    "Climate / Water":     "#D68910",
    "Vegetation Baseline": "#1E8449",
    "Topography":          "#6C3483",
}

FEAT_SHORT_LABELS = {
    "dist_to_road_km":           "Dist. road (km)",
    "dist_to_cropland_km":       "Dist. cropland (km)",
    "travel_time_min":           "Travel time (min)",
    "population_lt_mean":        "Population (count)",
    "population_land_lt_mean":   "Pop. density (land)",
    "nightlight_lt_mean":        "Nightlight",
    "lst_day_mean_lt_mean":      "LST day (°C)",
    "lst_night_mean_lt_mean":    "LST night (°C)",
    "lst_diurnal_range_lt_mean": "LST diurnal (°C)",
    "et_sum_lt_mean":            "ET sum (mm)",
    "et_pet_ratio_lt_mean":      "ET / PET",
    "pet_sum_lt_mean":           "PET sum (mm)",
    "water_deficit_lt_mean":     "Water deficit (mm)",
    "ndvi_mean_lt_mean":         "NDVI",
    "evi_mean_lt_mean":          "EVI",
    "agb_mean_lt_mean":          "AGB (Mg/ha)",
    "treecover2000":             "Tree cover (%)",
    "elevation":                 "Elevation (m)",
    "slope":                     "Slope (°)",
    "aspect_cos":                "Aspect cos",
    "aspect_sin":                "Aspect sin",
}

SORT_BY_EFFECT = False
_ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = os.path.join(os.path.dirname(PARQUET_PATH), f"splitviolin_v17_{_ts}")
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"[Info] Output Directory: {OUTPUT_DIR}/")

# =============================================================================
# ★★★★★ 几何控制台 v16 ★★★★★
# =============================================================================

FIGSIZE_INCH = (16, 13)

# —— GridSpec 边界（拉大 panel）——
GS_TOP    = 0.96     # 原 0.94；title 简化，顶部可上提
GS_BOTTOM = 0.26     # 原 0.28；WF/LG 不再占面板下大块
GS_LEFT   = 0.05     # 原 0.07；向左拉宽
GS_RIGHT  = 0.985

HSPACE = 1.10        # 原 1.30；适度缩小，但仍需容纳 ab 的 xtick + WF/LG
WSPACE = 0.18        # 原 0.22

# —— 面板标签 a/b/c/d 位置 ——
PANEL_LABEL_X = -0.10
PANEL_LABEL_Y =  1.22

# —— 图例位置 ——
LEGEND_Y_ANCHOR = 0.02

# —— WF/LG 行位置参数（v16 新增） ——
# 距 xtick 标签底部多少英寸处画 WF 行
GAP_BELOW_TICKS_INCH = 0.18
# WF 行与 LG 行之间的间距（英寸）
WFLG_ROW_SPACING_INCH = 0.34


def _geom_check():
    fig_h, fig_w = FIGSIZE_INCH[1], FIGSIZE_INCH[0]
    p_h   = (GS_TOP - GS_BOTTOM) / (2 + HSPACE) * fig_h
    p_w   = (GS_RIGHT - GS_LEFT) / (2 + WSPACE) * fig_w
    print(f"\n[Geom Check v16]  FIG={FIGSIZE_INCH}, GS_TOP={GS_TOP}, GS_BOTTOM={GS_BOTTOM}")
    print(f"  HSPACE={HSPACE}  WSPACE={WSPACE}")
    print(f"  panel尺寸： {p_w:.2f} × {p_h:.2f} 英寸")
    print(f"  WF/LG 行： tightbbox 动态定位（紧跟每个 ax 的 xtick 标签下方）")


# =============================================================================
# 字号体系 v16
# =============================================================================
FS = {
    "base":           14,
    "xtick":          16,    # 原 14
    "ytick":          18,
    "axis_label":     19,
    "title":          20,    # 原 17；title 简化后可加大
    "panel":          32,    # 原 26，v17 从 28 加到 32
    "legend":         17,    # 原 15
    "annot":          15,    # 原 13；Cliff\'s δ 顶部文字
    "below_tbl":      19,    # 原 15；WF/LG 数值
    "below_tbl_hdr":  20,    # 原 16；WF/LG 表头
}

matplotlib.rcParams.update({
    "font.family":     "Arial",
    "font.size":       FS["base"],
    "axes.titlesize":  FS["title"],
    "axes.labelsize":  FS["axis_label"],
    "xtick.labelsize": FS["xtick"],
    "ytick.labelsize": FS["ytick"],
    "legend.fontsize": FS["legend"],
    "axes.linewidth":  1.0,
    "savefig.dpi":     300,
    "pdf.fonttype":    42,
})

COLORS = {"wildfire": "#D4675A", "logging": "#4E8BBF"}
DELTA_BAR_Y        = 4.55
DELTA_BAR_HEIGHT   = 0.22
DELTA_BAR_MAX_HALF = 0.36
DELTA_COLOR_POS    = COLORS["logging"]
DELTA_COLOR_NEG    = COLORS["wildfire"]


# =============================================================================
# 4. 数据加载（与 v15 一致）
# =============================================================================
def build_fixed_effects(df):
    if "elevation" in df.columns:
        df["elev_bin_code"] = pd.cut(
            df["elevation"], bins=ELEV_BINS, labels=ELEV_BIN_LABELS,
            include_lowest=True).astype(float)
        df["elev_bin_code"] = df["elev_bin_code"].fillna(-1).astype(np.int16)
    else:
        df["elev_bin_code"] = -1
    if "pixel_province" in df.columns:
        df["pixel_province"] = df["pixel_province"].fillna("Unknown")
        codes, uniques = pd.factorize(df["pixel_province"])
        df["province_id"] = codes.astype(np.int32)
        print(f"    province_id: {len(uniques)} 省")
    elif "province_id" in df.columns:
        df["province_id"] = df["province_id"].fillna(-1).astype(np.int32)
    else:
        raise ValueError("缺少 pixel_province / province_id")
    return df


def aggregate_to_pixel_level(df):
    print(f"  输入长表: {len(df):,} 行")
    df_tmp = df[["longitude", "latitude", LOSS_FRAC_COL]].copy()
    df_tmp["_is_logging_loss"]  = ((df[DRIVER_COL_LOGGING] == 1) & (df[LOSS_FRAC_COL]>0)).astype(np.int8)
    df_tmp["_is_wildfire_loss"] = ((df[DRIVER_COL_WILDFIRE]==1) & (df[LOSS_FRAC_COL]>0)).astype(np.int8)
    labels = df_tmp.groupby(["longitude","latitude"],sort=True).agg(
        ever_logging=("_is_logging_loss","max"),
        ever_wildfire=("_is_wildfire_loss","max")).astype(np.int8)
    agg = {}
    for c in STATIC_COLS:
        if c in df.columns: agg[c]="first"
    for c in DYNAMIC_COLS_RAW2LT:
        if c in df.columns: agg[c]="mean"
    for c in FIXED_EFFECT_COLS:
        if c in df.columns: agg[c]="first"
    df_px = df.groupby(["longitude","latitude"],sort=True).agg(agg)
    df_px = df_px.rename(columns=DYNAMIC_COLS_RAW2LT).join(labels,how="left").reset_index()
    print(f"  输出: {len(df_px):,} 行")
    return df_px


def load_and_prepare(path):
    print(f"\n[Info] Loading: {path}")
    df = pd.read_parquet(path, engine="pyarrow")
    print(f"   Raw: {df.shape[0]:,} rows × {df.shape[1]} cols")
    is_long = (DRIVER_COL_LOGGING in df.columns and LOSS_FRAC_COL in df.columns
               and df.duplicated(["longitude","latitude"]).any())
    if is_long:
        df = build_fixed_effects(df)
        df_pixel = aggregate_to_pixel_level(df)
    else:
        df_pixel = df.copy()
        if "province_id" not in df_pixel.columns and "pixel_province" in df_pixel.columns:
            df_pixel = build_fixed_effects(df_pixel)
        for col in ["ever_logging","ever_wildfire"]:
            if col not in df_pixel.columns: raise ValueError(f"缺少 {col}")
    avail = [f for f in ALL_FEATURES_FOR_DROPNA if f in df_pixel.columns]
    n0 = len(df_pixel)
    df_pixel = df_pixel.dropna(subset=avail).reset_index(drop=True)
    print(f"   dropna {n0-len(df_pixel):,}  Remaining: {len(df_pixel):,}")
    return df_pixel


# =============================================================================
# 5. 工具函数
# =============================================================================
def despine(ax, keep=("left","bottom")):
    for s in ("top","right","left","bottom"):
        ax.spines[s].set_visible(s in keep)


def panel_label(ax, label):
    ax.text(PANEL_LABEL_X, PANEL_LABEL_Y, label,
            transform=ax.transAxes, fontsize=FS["panel"],
            fontweight="bold", va="top", ha="right", color="#1a1a1a")


def cliff_delta(x, y, max_n=20000, seed=42):
    x = np.asarray(x,dtype=float); x=x[~np.isnan(x)]
    y = np.asarray(y,dtype=float); y=y[~np.isnan(y)]
    if len(x)<5 or len(y)<5: return np.nan
    rng=np.random.default_rng(seed)
    if len(x)>max_n: x=rng.choice(x,max_n,replace=False)
    if len(y)>max_n: y=np.random.default_rng(seed+1).choice(y,max_n,replace=False)
    try:
        U,_=mannwhitneyu(x,y,alternative="two-sided")
        return -(2*U/(len(x)*len(y))-1)
    except: return np.nan


def half_violin(ax, data, xc, side, color, width=0.36, bw=0.3):
    data=np.asarray(data,dtype=float); data=data[~np.isnan(data)]
    if len(data)<5: return
    rng=np.random.default_rng(42)
    dp=rng.choice(data,5000,replace=False) if len(data)>5000 else data
    try:
        kde=gaussian_kde(dp,bw_method=bw)
        yr=np.linspace(dp.min(),dp.max(),200)
        dens=kde(yr)
        if dens.max()>0: dens=dens/dens.max()*width
        if side=="left":
            ax.fill_betweenx(yr,xc-dens,xc,color=color,alpha=0.62,linewidth=0)
            ax.plot(xc-dens,yr,color=color,lw=1.0,alpha=0.90)
        else:
            ax.fill_betweenx(yr,xc,xc+dens,color=color,alpha=0.62,linewidth=0)
            ax.plot(xc+dens,yr,color=color,lw=1.0,alpha=0.90)
    except: pass
    q25,q50,q75=np.percentile(data,[25,50,75])
    off=-0.035 if side=="left" else 0.035
    ax.plot([xc+off]*2,[q25,q75],color="#1a1a1a",lw=1.8,solid_capstyle="round",zorder=4)
    ax.scatter([xc+off],[q50],s=28,color="white",edgecolors="#1a1a1a",linewidths=1.3,zorder=5)


def draw_delta_bar(ax, xc, delta, y_off=0):
    if np.isnan(delta): return
    color=DELTA_COLOR_POS if delta>0 else DELTA_COLOR_NEG
    hl=abs(delta)*DELTA_BAR_MAX_HALF
    x0=xc if delta>0 else xc-hl; x1=xc+hl if delta>0 else xc
    ax.add_patch(mpatches.Rectangle((x0,DELTA_BAR_Y),x1-x0,DELTA_BAR_HEIGHT,
                                     facecolor=color,edgecolor="none",alpha=0.85,zorder=6))
    ax.plot([xc]*2,[DELTA_BAR_Y,DELTA_BAR_Y+DELTA_BAR_HEIGHT],color="#333333",lw=0.6,zorder=7)
    ax.text(xc,DELTA_BAR_Y+DELTA_BAR_HEIGHT+0.10+y_off,
            ("+" if delta>=0 else "−")+f"{abs(delta):.2f}",
            ha="center",va="bottom",fontsize=FS["annot"],color="#333333",
            fontweight="bold",zorder=7)


def draw_overflow_markers(ax, xc, wf_z, lg_z, cmin, cmax):
    def _p(z,lo,hi):
        n=len(z); return (0.,0.) if n==0 else (np.sum(z<lo)/n,np.sum(z>hi)/n)
    wfl,wfh=_p(wf_z,cmin,cmax); lgl,lgh=_p(lg_z,cmin,cmax)
    if wfh>0.01 or lgh>0.01: ax.plot(xc,cmax+0.12,marker="^",ms=6,color="#666666",zorder=8,clip_on=False)
    if wfl>0.01 or lgl>0.01: ax.plot(xc,cmin-0.12,marker="v",ms=6,color="#666666",zorder=8,clip_on=False)


# =============================================================================
# ★★★ v16 核心函数：WF/LG 行 绿定到每个 ax ★★★
# =============================================================================
def draw_wflg_row_anchored_to_ax(fig, ax, feat_meta, base_y_fig):
    """在指定的图坐标 y（base_y_fig）处画出 WF/LG 两行。
    
    与 v15 区别：
    - v15 用全局参数 DY_WF_ROW0/ROW1 控制，跟 ax 本身没绑定。
    - v16 使用 ax.get_tightbbox() 取到该 ax 实际最底部（含 xtick 标签），
      然后在那个位置下方画 WF/LG，位置与 ax 完全绑定。
    """
    if not feat_meta:
        return

    def _fmt(v):
        if np.isnan(v): return "—"
        a = abs(v)
        if a >= 1000: return f"{v:,.0f}"
        if a >= 100:  return f"{v:.0f}"
        if a >= 10:   return f"{v:.1f}"
        if a >= 0.1:  return f"{v:.2f}"
        return f"{v:.3f}"

    bbox  = ax.get_position()
    fig_h = fig.get_size_inches()[1]
    y_wf  = base_y_fig
    y_lg  = base_y_fig - WFLG_ROW_SPACING_INCH / fig_h

    n  = len(feat_meta)
    xlo, xhi = -0.7, n - 0.3
    tx = lambda xd: bbox.x0 + (xd - xlo) / (xhi - xlo) * bbox.width
    x_label = tx(-0.55)

    # 表头 WF / LG（加粗，带色）
    fig.text(x_label, y_wf, "WF", ha="right", va="center",
             fontsize=FS["below_tbl_hdr"], color=COLORS["wildfire"],
             fontweight="bold")
    fig.text(x_label, y_lg, "LG", ha="right", va="center",
             fontsize=FS["below_tbl_hdr"], color=COLORS["logging"],
             fontweight="bold")

    # 数值（加粗，带色——对比度从 v15 的火水 vs 火水 明显增强）
    for xi, m in enumerate(feat_meta):
        xf = tx(xi)
        fig.text(xf, y_wf, _fmt(m["wf_median"]), ha="center", va="center",
                 fontsize=FS["below_tbl"], color=COLORS["wildfire"],
                 fontweight="bold")
        fig.text(xf, y_lg, _fmt(m["lg_median"]), ha="center", va="center",
                 fontsize=FS["below_tbl"], color=COLORS["logging"],
                 fontweight="bold")


def save_fig(fig, name):
    for ext,kw in [(".pdf",{}),(".png",{"dpi":300,"facecolor":"white"})]:
        fig.savefig(os.path.join(OUTPUT_DIR,name+ext),bbox_inches="tight",**kw)
    print(f"[Success] {name}.pdf / .png")


# =============================================================================
# 6. 主绘图
# =============================================================================
def figure_split_violin_by_cluster(df_wildfire, df_logging):
    n_wf, n_lg = len(df_wildfire), len(df_logging)
    fig = plt.figure(figsize=FIGSIZE_INCH, facecolor="white")
    gs = gridspec.GridSpec(2, 2, figure=fig,
                            hspace=HSPACE, wspace=WSPACE,
                            left=GS_LEFT, right=GS_RIGHT,
                            top=GS_TOP, bottom=GS_BOTTOM)
    Y_MIN, Y_MAX = -4.5, 5.5
    CMIN, CMAX   = -4.0, 4.5
    stats = []
    artifacts = []  # (ax, feat_meta, row_idx)

    for ci, cluster_name in enumerate(CLUSTER_ORDER):
        row, col = divmod(ci, 2)
        ax = fig.add_subplot(gs[row, col])
        feats = [f for f in FEATURE_CLUSTERS[cluster_name] if f in PIXEL_FEATURE_WHITELIST]
        cc = CLUSTER_COLORS[cluster_name]
        if not feats: continue
        feat_meta = []
        for feat in feats:
            if feat not in df_wildfire.columns or feat not in df_logging.columns: continue
            wfr = df_wildfire[feat].dropna().values
            lgr = df_logging[feat].dropna().values
            if len(wfr)<5 or len(lgr)<5: continue
            cb = np.concatenate([wfr, lgr])
            mu, sd = cb.mean(), cb.std()
            if sd == 0 or np.isnan(sd): continue
            delta = cliff_delta(wfr, lgr)
            try: _, p = mannwhitneyu(wfr, lgr, alternative="two-sided")
            except: p = 1.0
            feat_meta.append({"feat":feat, "wf_raw":wfr, "lg_raw":lgr,
                              "mu":mu, "sd":sd, "delta":delta, "p":p,
                              "wf_median":float(np.median(wfr)),
                              "lg_median":float(np.median(lgr))})
        if SORT_BY_EFFECT:
            feat_meta.sort(key=lambda m: -abs(m["delta"]) if not np.isnan(m["delta"]) else 0)
        n_feats = len(feat_meta)
        if n_feats == 0: continue

        for xi, m in enumerate(feat_meta):
            wz = (m["wf_raw"] - m["mu"]) / m["sd"]
            lz = (m["lg_raw"] - m["mu"]) / m["sd"]
            half_violin(ax, wz[(wz>=CMIN)&(wz<=CMAX)], xi, "left",  COLORS["wildfire"])
            half_violin(ax, lz[(lz>=CMIN)&(lz<=CMAX)], xi, "right", COLORS["logging"])
            draw_overflow_markers(ax, xi, wz, lz, CMIN, CMAX)
            draw_delta_bar(ax, xi, m["delta"], y_off=0.30 if xi%2==1 else 0.05)
            stats.append({"cluster":cluster_name, "feature":m["feat"],
                          "n_wildfire":int(len(m["wf_raw"])),
                          "n_logging":int(len(m["lg_raw"])),
                          "wf_median_raw":m["wf_median"],
                          "lg_median_raw":m["lg_median"],
                          "wf_iqr_raw":float(np.percentile(m["wf_raw"],75)-np.percentile(m["wf_raw"],25)),
                          "lg_iqr_raw":float(np.percentile(m["lg_raw"],75)-np.percentile(m["lg_raw"],25)),
                          "combined_mean":float(m["mu"]),
                          "combined_sd":float(m["sd"]),
                          "cliff_delta":float(m["delta"]) if not np.isnan(m["delta"]) else np.nan,
                          "p_value":float(m["p"])})

        ax.set_xticks(range(n_feats))
        ax.set_xticklabels([FEAT_SHORT_LABELS.get(m["feat"], m["feat"]) for m in feat_meta],
                            rotation=90, ha="center", va="top", fontsize=FS["xtick"])
        ax.tick_params(axis="y", labelsize=FS["ytick"])
        ax.set_ylabel("Standardized value (z-score)", fontsize=FS["axis_label"], labelpad=6)

        # ★ [v16] title 简化为纯簇名（需要加粗 + 变大）
        ax.set_title(cluster_name, color=cc, fontweight="bold",
                      loc="left", fontsize=FS["title"], pad=14)

        ax.axhline(0, color="#888888", lw=0.5, ls="--", alpha=0.6, zorder=1)
        ax.axhline(DELTA_BAR_Y, color="#cccccc", lw=0.4, ls=":", alpha=0.8, zorder=1)
        ax.set_xlim(-0.7, n_feats-0.3)
        ax.set_ylim(Y_MIN, Y_MAX)
        despine(ax)
        panel_label(ax, ["a","b","c","d"][ci])
        artifacts.append((ax, feat_meta, row))

    # ══ 关键步骤：渲染后用 tightbbox 动态取 ax 底边，然后画 WF/LG 行 ══
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_h = fig.get_size_inches()[1]

    # 策略：按行对齐——同行两个 panel 的 WF/LG 位置在 figure y 上齐。
    # 为此，取同行两个 ax 中 tightbbox.y0 较低的那个作为基准。
    row_base_y = {}
    for ax, feat_meta, row in artifacts:
        tbbox = ax.get_tightbbox(renderer)
        tbbox_fig = tbbox.transformed(fig.transFigure.inverted())
        # tightbbox.y0 是该 ax（含 xtick 标签）的实际最底部
        base_y = tbbox_fig.y0 - GAP_BELOW_TICKS_INCH / fig_h
        if row not in row_base_y or base_y < row_base_y[row]:
            row_base_y[row] = base_y

    # 正式画出 WF/LG（同行使用同一个 y，纵向对齐）
    for ax, feat_meta, row in artifacts:
        draw_wflg_row_anchored_to_ax(fig, ax, feat_meta, base_y_fig=row_base_y[row])

    # ══ 图例：2 行 3 列 ══
    legend_items = [
        mpatches.Patch(color=COLORS["wildfire"], alpha=0.75,
                       label=f"Wildfire (n = {n_wf:,})"),
        mpatches.Patch(color=COLORS["logging"],  alpha=0.75,
                       label=f"Logging (n = {n_lg:,})"),
        Line2D([0],[0], color="#1a1a1a", lw=1.8, marker="o",
               markerfacecolor="white", markersize=9, label="Median + IQR"),
        Line2D([0],[0], marker="^", color="#666666", lw=0, markersize=9,
               label="Tail clipped (>1% beyond ±4σ)"),
        mpatches.Patch(color=DELTA_COLOR_POS, alpha=0.85,
                       label="(top bar) δ > 0  Logging higher"),
        mpatches.Patch(color=DELTA_COLOR_NEG, alpha=0.85,
                       label="(top bar) δ < 0  Wildfire higher"),
    ]
    fig.legend(handles=legend_items, loc="lower center", ncol=3,
                fontsize=FS["legend"], frameon=True, framealpha=0.95,
                edgecolor="#bbbbbb",
                bbox_to_anchor=(0.5, LEGEND_Y_ANCHOR),
                columnspacing=2.5, handletextpad=0.8)

    save_fig(fig, "Figure2_SplitViolin_v17_Nature")
    plt.close(fig)
    pd.DataFrame(stats).to_csv(
        os.path.join(OUTPUT_DIR, "Figure2_SplitViolin_v17_stats_summary.csv"),
        index=False, encoding="utf-8-sig")
    print("[Success] Stats CSV saved.")


# =============================================================================
# 7. 主入口
# =============================================================================
def main():
    if not os.path.exists(PARQUET_PATH):
        print(f"[Error] {PARQUET_PATH}"); return
    _geom_check()
    df_pixel    = load_and_prepare(PARQUET_PATH)
    df_wildfire = df_pixel[df_pixel["ever_wildfire"]==1].copy()
    df_logging  = df_pixel[df_pixel["ever_logging"] ==1].copy()
    if len(df_wildfire)==0 or len(df_logging)==0:
        print("[Error] 至少一组为空"); return
    print(f"\n[Groups]  WF:{len(df_wildfire):,}  LG:{len(df_logging):,}")
    figure_split_violin_by_cluster(df_wildfire, df_logging)
    print("\n" + "═"*70)
    print("v17 修改摘要（相对 v16）")
    print("─"*70)
    print("① abcd 标签 PANEL_LABEL_Y 1.08→1.22，不再与 Cliff\'s δ 数字重叠")
    print("② abcd 标签 FS_panel 28→32，更明显")
    print("─"*70)
    print("(以下为 v16 原摘要)")
    print("v16 修改摘要（相对 v15）")
    print("─"*70)
    print("① WF/LG 行 绿定到每个 ax（tightbbox 动态定位）——修复贴错问题")
    print("② WF/LG 字号 15/16 → 19/20，加粗，WF 火色 + LG 蓝色，对比度强")
    print("③ title 简化为纯簇名（'Human Activity' 等）")
    print("④ xtick 14→16，title 17→20，panel 26→28，legend 15→17")
    print("⑤ panel 拉大：GS_LEFT 0.07→0.05，HSPACE 1.30→1.10，WSPACE 0.22→0.18")
    print("⑥ 图例 1×6 → 2×3，δ 释义文字更明确")
    print("═"*70)


if __name__ == "__main__":
    main()
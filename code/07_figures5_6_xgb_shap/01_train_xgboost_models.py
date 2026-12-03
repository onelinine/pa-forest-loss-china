# Source: D21.机器学习.ipynb, cell 0
# -*- coding: utf-8 -*-
"""
Direction C — v4.5.11.3 完整版 (PA 内/外分层建模 + 协变量共享配置 + MD5绝对哈希种子)
=============================================================================

【v4.5.11.3 修复说明】
  1. 彻底解决 Python 内置 hash() 导致的会话级随机性问题：
     - 引入 hashlib.md5 替代内置 hash()。
     - 确保跨进程、跨机器、跨次运行生成绝对一致的伪随机数种子 (SeedSequence)。
  2. 维持 GPU 加速 (device="cuda")：
     - 注意：XGBoost 在 GPU 上构建直方图时，底层多线程原子操作(Atomic Additions)
       仍会引入极其微小的浮点非确定性。这是预期内的正常现象，在锁死 MD5 种子后，
       特征的 SHAP 排名和方向推断将保持高度稳健。

【v4.5.11.2 改动】(基于 v4.5.11.1)
  1. 协变量从 covariates_config.py 统一导入, 不再在本文件硬编码.
  2. 永久剔除 pa_dist_km_vec (内生变量).

作者: Jianing × Gemini, 2026-05
"""

import os
import sys
import gc
import math
import warnings
import hashlib  # [v4.5.11.3 新增] 用于生成绝对稳定的随机种子
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import shap
import xgboost as xgb
from sklearn.metrics import roc_auc_score, average_precision_score

# ── repository configuration ─────────────────────────────────────────
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config  # noqa: E402
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy.stats import spearmanr
from scipy import stats
from datetime import datetime

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────
# ★ 协变量从共享配置导入
# ─────────────────────────────────────────────────────────────────────
_CUSTOM_COV_CFG_DIR = None    # optional override; normally leave as None (config.py is used)

def _ensure_covariates_config_on_path():
    candidates = []
    if _CUSTOM_COV_CFG_DIR:
        candidates.append(_CUSTOM_COV_CFG_DIR)
    try:
        candidates.append(os.path.dirname(os.path.abspath(__file__)))
    except NameError:
        pass    # Jupyter 里 __file__ 不存在, 这是正常的
    candidates.append(os.getcwd())

    for d in candidates:
        if d and os.path.isfile(os.path.join(d, "covariates_config.py")):
            if d not in sys.path:
                sys.path.insert(0, d)
            return d
    raise ImportError(
        "❌ 找不到 covariates_config.py. 已尝试以下目录:\n"
        + "\n".join(f"   • {d}" for d in candidates if d)
        + "\n\n请把 covariates_config.py 复制到上述任一目录,"
        + "\n或在本文件顶部的 _CUSTOM_COV_CFG_DIR 写它所在的绝对路径."
    )

_COV_CFG_DIR = _ensure_covariates_config_on_path()
print(f"  [setup] covariates_config.py 位于: {_COV_CFG_DIR}")

from covariates_config import (
    PIXEL_FEATURE_WHITELIST,
    FIXED_EFFECT_COLS,
    FEATURE_CLUSTERS,
    CLUSTER_COLORS,
    FEATURE_NICE_NAMES,
    FEATURE_UNITS,
    STATIC_COLS,
    DYNAMIC_COLS,
    EXCLUDED_VARIABLES,
    CONFIG_VERSION as COV_CFG_VERSION,
)


# 字体顺序 — Arial 优先 (英文图更协调)
plt.rcParams["font.sans-serif"]    = ["Arial", "Helvetica", "DejaVu Sans",
                                       "SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

# ── cartopy 可选依赖 (空间 SHAP 地图用) ──
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False
    print("⚠ cartopy 未安装 → Stage 10 空间 SHAP 地图将降级为纯 matplotlib 散点 (无省级边界)")
    print("   建议安装: conda install -c conda-forge cartopy")


# =============================================================================
# ★ CONFIG
# =============================================================================

FEATURE_PARQUET = str(config.FEATURE_PARQUET_METHODA)

DRIVER_COL_LOGGING  = "driver_logging"
DRIVER_COL_WILDFIRE = "driver_wildfire"
DRIVER_COL_NO_LOSS  = "driver_no_loss"
LOSS_FRAC_COL       = "loss_fraction"

OTHER_DRIVER_COLS = [
    "driver_perm_agri", "driver_hard_commodity",
    "driver_shifting_cult", "driver_settlements", "driver_other_natural",
]

ZONE_ID_COL = "zone_id"

# ── PA 距离分带编码 (情况 A) ──
ZONE_INSIDE_PA  = [1]
ZONE_OUTSIDE_PA = list(range(2, 14))

# ── PA 内/外分层建模 ──
ZONES_TO_RUN = [
    ("All",       None),
    ("InsidePA",  ZONE_INSIDE_PA),
    ("OutsidePA", ZONE_OUTSIDE_PA),
]

RUN_CV_PER_ZONE  = False
MIN_POS_PER_ZONE = 200
SUMMARY_TOP_N    = 25

# ── 数据集构建 ──
POS_MAX       = None
NEG_RATIO     = 3
NEG_MAX       = None
ADD_STD_TREND = False

# ── 方向判定 ──
RHO_THRESHOLD                 = 0.1
DIRECTION_N_SEGMENTS          = 3
DIRECTION_MIN_PTS_PER_SEG     = 200
DIRECTION_SEGMENT_RHO_THR     = 0.10
DIRECTION_USE_INTERACTIONS    = True

# ── L 型判定参数 ──
L_SHAPE_STEEP_THR              = 0.25
L_SHAPE_ATTENUATION_RATIO      = 0.50
L_SHAPE_ATTENUATION_MIN_GAP    = 0.30
L_SHAPE_TAIL_UPPER_CAP         = 0.35
L_SHAPE_MIDDLE_REBOUND_THR     = 0.15

DEPENDENCE_PER_PAGE = 6

# ── 训练 ──
EARLY_STOP_VAL_FRAC           = 0.1
USE_BALANCED_SCALE_POS_WEIGHT = False

# ── 三套 CV ──
CV_BLOCK_K         = 5
CV_BLOCK_DEG       = 1.0
CV_PROVINCE_TOP_N  = 10

# ── ★ v4.5.11.3 修改: 绝对确定性的 MD5 哈希种子工厂 ★ ──
MASTER_SEED = 42

def make_rng(*tags):
    # 使用 MD5 计算稳定哈希，确保跨进程、跨机器绝对一致
    seed_entropy = [MASTER_SEED]
    for t in tags:
        md5_hash = hashlib.md5(str(t).encode('utf-8')).hexdigest()
        # 取 MD5 前 8 位十六进制转为整数
        stable_int = int(md5_hash[:8], 16)
        seed_entropy.append(stable_int)
        
    ss = np.random.SeedSequence(seed_entropy)
    return np.random.default_rng(ss)

def derive_int_seed(*tags, high=2**31 - 1):
    rng = make_rng(*tags)
    return int(rng.integers(0, high))


XGB_PARAMS = dict(
    objective             = "binary:logistic",
    eval_metric           = "auc",
    n_estimators          = 800,
    learning_rate         = 0.04,
    max_depth             = 6,
    subsample             = 0.8,
    colsample_bytree      = 0.8,
    min_child_weight      = 10,
    reg_alpha             = 0.1,
    reg_lambda            = 1.0,
    scale_pos_weight      = 1,
    tree_method           = "hist",
    device                = "cuda",  # [注意] GPU直方图算法存在微小的底层非确定性
    random_state          = MASTER_SEED,
    n_jobs                = 1,
    early_stopping_rounds = 50,
)

SHAP_TEST_SAMPLES = 30_000
SHAP_PLOT_TOP     = 20

OUT_DIR = os.path.join(
    os.path.dirname(FEATURE_PARQUET),
    f"xgb_dirC_v45113_pa_strat_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
)

# =============================================================================
# 本地带审图号中国行政区划 shp 配置
# =============================================================================

CHINA_SHP_PATH = str(config.PROVINCE_SHP)

CHINA_NINE_DASH_SHP_PATH = None
CHINA_NATIONAL_BORDER_SHP_PATH = None

CHINA_PROVINCE_LINE_COLOR     = "black"
CHINA_PROVINCE_LINE_WIDTH     = 0.5
CHINA_PROVINCE_LINE_ALPHA     = 1.0

CHINA_NINE_DASH_LINE_COLOR    = "black"
CHINA_NINE_DASH_LINE_WIDTH    = 1.0

CHINA_SHP_FALLBACK_TO_NATURALEARTH = True


# =============================================================================
# Nature 期刊版式配置
# =============================================================================

MAP_LABEL_LANGUAGE = "en"
NATURE_FONT_FAMILY = "Arial"

NATURE_TITLE_FONTSIZE        = 13
NATURE_AXIS_LABEL_FONTSIZE   = 11
NATURE_TICK_LABEL_FONTSIZE   = 9
NATURE_LEGEND_TITLE_FONTSIZE = 10
NATURE_LEGEND_LABEL_FONTSIZE = 9

NATURE_TITLE_FONTWEIGHT  = "bold"
NATURE_TITLE_PAD         = 12
NATURE_LEGEND_FRAMEALPHA = 0.95
NATURE_LEGEND_EDGECOLOR  = "#555555"

DRIVER_DISPLAY_NAMES_EN = {
    "Logging":  "Logging",
    "Wildfire": "Wildfire",
}
DRIVER_DISPLAY_NAMES_CN = {
    "Logging":  "采伐 (Logging)",
    "Wildfire": "野火 (Wildfire)",
}

def _get_driver_display_name(driver_name):
    en = DRIVER_DISPLAY_NAMES_EN.get(driver_name, driver_name)
    cn = DRIVER_DISPLAY_NAMES_CN.get(driver_name, driver_name)
    if MAP_LABEL_LANGUAGE == "en":
        return en
    elif MAP_LABEL_LANGUAGE == "cn":
        return cn
    else:
        return f"{en} ({cn})" if en != cn else en

def _apply_nature_rcparams():
    plt.rcParams["font.family"]      = [NATURE_FONT_FAMILY,
                                          "DejaVu Sans", "sans-serif"]
    plt.rcParams["axes.titlesize"]   = NATURE_TITLE_FONTSIZE
    plt.rcParams["axes.labelsize"]   = NATURE_AXIS_LABEL_FONTSIZE
    plt.rcParams["xtick.labelsize"]  = NATURE_TICK_LABEL_FONTSIZE
    plt.rcParams["ytick.labelsize"]  = NATURE_TICK_LABEL_FONTSIZE
    plt.rcParams["legend.fontsize"]  = NATURE_LEGEND_LABEL_FONTSIZE
    plt.rcParams["legend.title_fontsize"] = NATURE_LEGEND_TITLE_FONTSIZE


# =============================================================================
# 空间图布局控制台
# =============================================================================

MAP_EXTENT_CHINA = (72.0, 136.0, 3.0, 55.0)
MAP_USE_FIXED_EXTENT = True

MAP_LON_TICK_STEP = 10
MAP_LAT_TICK_STEP = 10

MAP_SHOW_GRIDLINES       = True
MAP_GRIDLINE_COLOR       = "#BBBBBB"
MAP_GRIDLINE_ALPHA       = 0.5
MAP_GRIDLINE_LINEWIDTH   = 0.4
MAP_GRIDLINE_LINESTYLE   = "--"

MAP_SPINE_LINEWIDTH = 2.2

CHINA_PROVINCE_LINE_WIDTH_MAP    = 1.3
CHINA_NATIONAL_BORDER_LINEWIDTH  = 2.2
CHINA_NINE_DASH_LINEWIDTH_MAP    = 2.0

LEGEND_SIZE_LOC           = "upper center"
LEGEND_SIZE_BBOX_ANCHOR   = (0.40, 0.98)
LEGEND_SHAP_LOC           = "lower right"
LEGEND_SHAP_BBOX_ANCHOR   = (0.99, 0.02)
LEGEND_LABELSPACING       = 1.1
LEGEND_BORDERPAD          = 0.9


# =============================================================================
# 固定效应分箱 (ML 本地配置)
# =============================================================================

ELEV_BINS       = [-100, 200, 500, 1000, 2000, 3500, 9000]
ELEV_BIN_LABELS = [0, 1, 2, 3, 4, 5]


# =============================================================================
# Driver / Zone 可视化配置 (ML 本地)
# =============================================================================

DRIVER_VIZ = {
    "Logging":  {"color": "#2196F3", "en": "Logging",  "cn": "采伐 (Logging)",
                 "ever_col": "ever_logging"},
    "Wildfire": {"color": "#F44336", "en": "Wildfire", "cn": "野火 (Wildfire)",
                 "ever_col": "ever_wildfire"},
}

ZONE_VIZ = {
    "All":       {"color": "#7F8C8D", "label": "All pixels"},
    "InsidePA":  {"color": "#27AE60", "label": "Inside PA"},
    "OutsidePA": {"color": "#E67E22", "label": "Outside PA"},
}

DIR_COLOR_UP    = "#c0392b"
DIR_COLOR_DN    = "#2874a6"
DIR_COLOR_FLAT  = "#7f8c8d"
DIR_COLOR_INV_U = "#d35400"
DIR_COLOR_U     = "#16a085"
DIR_COLOR_L     = "#27ae60"

LOG_COLOR  = "#1f77b4"
WILD_COLOR = "#d62728"

HIGHLIGHT_DEFAULTS = [
    dict(
        feat="lst_diurnal_range_lt_mean",
        nice_name="LST diurnal range (long-term mean)",
        unit="°C",
        interpretation="Hot-dry gradient\nsuppresses logging · amplifies wildfire",
        panel_label="a",
    ),
    dict(
        feat="evi_mean_lt_mean",
        nice_name="EVI mean (long-term mean)",
        unit="—",
        interpretation="Vegetation productivity\nattracts logging · dampens wildfire",
        panel_label="b",
    ),
    dict(
        feat="et_sum_lt_mean",
        nice_name="Evapotranspiration sum (long-term)",
        unit="mm yr⁻¹",
        interpretation="Moisture flux\nfavours timber · inhibits fire spread",
        panel_label="c",
    ),
]


# =============================================================================
# 空间 SHAP 地图配置 (ML 本地)
# =============================================================================

SHAP_SPATIAL_COLORS = [
    "#1b6f74",
    "#5fb0af",
    "#fad4c9",
    "#e07b5f",
    "#b83a2e",
]

SIZE_LEVELS = [30, 120, 300]

STAR_POS_COLOR = "#8b0000"
STAR_NEG_COLOR = "#0e5759"
STAR_SIZE      = 580


# =============================================================================
# 通用工具 & Helpers
# =============================================================================

def mem_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2
    except Exception:
        return 0.0

def print_section(title):
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)

def make_dirs(*paths):
    for p in paths:
        os.makedirs(p, exist_ok=True)

def assign_cluster(feature):
    for cluster, feats in FEATURE_CLUSTERS.items():
        if feature in feats:
            return cluster
    return "Other"

def _feature_cluster(feat: str) -> str:
    return assign_cluster(feat)

def _filter_fixed_effects(df_imp):
    return df_imp[~df_imp["feature"].isin(FIXED_EFFECT_COLS)].reset_index(drop=True)

def _symbol_color(sym):
    return {
        "▲": DIR_COLOR_UP, "▼": DIR_COLOR_DN,
        "∩": DIR_COLOR_INV_U, "∪": DIR_COLOR_U,
        "L": DIR_COLOR_L,
    }.get(sym, DIR_COLOR_FLAT)

def _symbol_label(sym):
    return {
        "▲": "▲ Monotonic positive",
        "▼": "▼ Monotonic negative",
        "∩": "∩ Inverted-U (mid peak)",
        "∪": "∪ U-shape (mid trough)",
        "L": "L Threshold attenuation",
    }.get(sym, "~ Non-monotonic / weak")

def _direction_marker(rho: float, thr: float = 0.05) -> str:
    if np.isnan(rho): return "~"
    if rho > thr: return "▲"
    if rho < -thr: return "▼"
    return "~"

def _common_xrange(x1, x2, q_lo: float = 1, q_hi: float = 99):
    x1 = np.asarray(x1, dtype=float); x1 = x1[np.isfinite(x1)]
    x2 = np.asarray(x2, dtype=float); x2 = x2[np.isfinite(x2)]
    if len(x1) == 0 and len(x2) == 0:
        return 0.0, 1.0
    x_all = np.concatenate([x1, x2]) if (len(x1) and len(x2)) else (x1 if len(x1) else x2)
    return tuple(np.percentile(x_all, [q_lo, q_hi]))

def _lowess_curve(x, y, frac: float = 0.4, n_points: int = 120):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 50:
        return None, None, np.nan
    lo, hi = np.percentile(x, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo >= hi:
        return None, None, np.nan
    xs = np.linspace(lo, hi, n_points)
    try:
        smooth = lowess(y, x, frac=frac, it=1, return_sorted=True)
        ys = np.interp(xs, smooth[:, 0], smooth[:, 1])
    except Exception:
        return None, None, np.nan
    rho, _ = stats.spearmanr(x, y)
    return xs, ys, rho

def _lowess_trend(x, y, frac=0.3, n_points=300):
    try:
        step = max(1, len(x) // n_points)
        idx  = np.argsort(x)
        sm   = lowess(y[idx][::step], x[idx][::step], frac=frac)
        return sm[:, 0], sm[:, 1]
    except Exception:
        return None, None


# =============================================================================
# 方向判定 (主效应 + 分段形状分类 + 相对衰减 L 型判定)
# =============================================================================

def compute_main_effects(model, X_arr):
    try:
        explainer = shap.TreeExplainer(model)
        shap_int = explainer.shap_interaction_values(X_arr)
        if isinstance(shap_int, list):
            shap_int = shap_int[1] if len(shap_int) > 1 else shap_int[0]
        main_effects = np.diagonal(shap_int, axis1=1, axis2=2)
        return main_effects, True
    except Exception as e:
        print(f"    ⚠ shap_interaction_values 计算失败 ({type(e).__name__}: {e})"
              f" —— 回退到原始 SHAP values 做方向判定")
        return None, False


def _safe_spearman(x, y, min_pts=20):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < min_pts:
        return np.nan, int(m.sum())
    xv, yv = x[m], y[m]
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return np.nan, int(m.sum())
    try:
        r, _ = spearmanr(xv, yv)
        return (np.nan if np.isnan(r) else float(r)), int(m.sum())
    except Exception:
        return np.nan, int(m.sum())


def _is_l_shape(seg_rhos,
                steep_thr=L_SHAPE_STEEP_THR,
                attenuation_ratio=L_SHAPE_ATTENUATION_RATIO,
                attenuation_min_gap=L_SHAPE_ATTENUATION_MIN_GAP,
                tail_upper_cap=L_SHAPE_TAIL_UPPER_CAP,
                mid_rebound_thr=L_SHAPE_MIDDLE_REBOUND_THR):
    if len(seg_rhos) < 2:
        return False
    first, last = seg_rhos[0], seg_rhos[-1]
    def _bad(r):
        return r is None or (isinstance(r, float) and np.isnan(r))
    if _bad(first) or _bad(last):
        return False
    if first > -steep_thr:
        return False
    if abs(last) > abs(first) * attenuation_ratio:
        return False
    if (last - first) < attenuation_min_gap:
        return False
    if last > tail_upper_cap:
        return False
    if len(seg_rhos) >= 3:
        for mid in seg_rhos[1:-1]:
            if _bad(mid):
                continue
            if mid > mid_rebound_thr:
                return False
    return True


def _classify_shape_from_segments(rho_main, seg_rhos,
                                    seg_thr=DIRECTION_SEGMENT_RHO_THR,
                                    global_thr=RHO_THRESHOLD):
    sig = []
    for r in seg_rhos:
        if r is None or (isinstance(r, float) and np.isnan(r)):
            sig.append(None)
        elif abs(r) < seg_thr:
            sig.append(0)
        else:
            sig.append(int(np.sign(r)))

    n_valid_segs = sum(s is not None for s in sig)
    if n_valid_segs < 2:
        if not np.isnan(rho_main) and abs(rho_main) > global_thr:
            return ("mono_up", "▲") if rho_main > 0 else ("mono_down", "▼")
        return ("noisy", "~")

    sig2 = [0 if s is None else s for s in sig]

    if _is_l_shape(seg_rhos):
        return ("L_shape", "L")

    pos_set = set(sig2) <= {0, 1} and 1 in sig2
    neg_set = set(sig2) <= {0, -1} and -1 in sig2
    if pos_set:
        return ("mono_up", "▲")
    if neg_set:
        return ("mono_down", "▼")

    first, last = sig2[0], sig2[-1]
    if first >= 0 and last <= 0 and (first > 0 or last < 0):
        return ("inverted_U", "∩")
    if first <= 0 and last >= 0 and (first < 0 or last > 0):
        return ("U_shape", "∪")

    if not np.isnan(rho_main) and abs(rho_main) > global_thr:
        return ("mono_up", "▲") if rho_main > 0 else ("mono_down", "▼")
    return ("noisy", "~")


def compute_direction_robust(X_arr, effects_for_direction, feature_cols,
                              n_segments=DIRECTION_N_SEGMENTS,
                              min_pts_per_seg=DIRECTION_MIN_PTS_PER_SEG,
                              seg_thr=DIRECTION_SEGMENT_RHO_THR,
                              global_thr=RHO_THRESHOLD):
    assert X_arr.shape == effects_for_direction.shape
    rows = []
    for i, fname in enumerate(feature_cols):
        x = X_arr[:, i].astype(float)
        s = effects_for_direction[:, i].astype(float)
        mask = np.isfinite(x) & np.isfinite(s)
        n_valid = int(mask.sum())

        if n_valid < min_pts_per_seg * n_segments or np.nanstd(x) < 1e-12:
            rows.append(dict(
                feature=fname, main_rho=np.nan,
                segment_rhos=[np.nan] * n_segments,
                segment_rhos_str="[]",
                shape="insufficient", effective_sign="~",
                n_valid=n_valid,
            ))
            continue

        xv, sv = x[mask], s[mask]
        rho_main, _ = _safe_spearman(xv, sv, min_pts=20)

        try:
            edges = np.quantile(xv, np.linspace(0, 1, n_segments + 1))
            edges = np.unique(edges)
        except Exception:
            edges = np.array([xv.min(), xv.max()])

        seg_rhos = []
        if len(edges) - 1 == n_segments:
            for k in range(n_segments):
                lo_e = edges[k]; hi_e = edges[k + 1]
                if k == n_segments - 1:
                    m = (xv >= lo_e) & (xv <= hi_e)
                else:
                    m = (xv >= lo_e) & (xv < hi_e)
                if m.sum() >= min_pts_per_seg and np.std(xv[m]) > 1e-12:
                    r_k, _ = _safe_spearman(xv[m], sv[m], min_pts=min_pts_per_seg)
                    seg_rhos.append(r_k)
                else:
                    seg_rhos.append(np.nan)
        else:
            seg_rhos = [np.nan] * n_segments

        shape, eff = _classify_shape_from_segments(
            rho_main, seg_rhos, seg_thr=seg_thr, global_thr=global_thr
        )

        seg_str = "[" + ", ".join(
            f"{r:+.2f}" if (r is not None and not np.isnan(r)) else "NA"
            for r in seg_rhos
        ) + "]"

        rows.append(dict(
            feature=fname, main_rho=rho_main,
            segment_rhos=seg_rhos, segment_rhos_str=seg_str,
            shape=shape, effective_sign=eff,
            n_valid=n_valid,
        ))

    return pd.DataFrame(rows)


def compute_shap_direction(X_arr, shap_vals, feature_cols, rho_threshold=RHO_THRESHOLD):
    df = compute_direction_robust(X_arr, shap_vals, feature_cols,
                                    global_thr=rho_threshold)
    sym_map = {"▲": "▲", "▼": "▼", "L": "▼", "∩": "~", "∪": "~", "~": "~"}
    return pd.DataFrame({
        "feature": df["feature"],
        "rho":     df["main_rho"].fillna(0.0),
        "symbol":  df["effective_sign"].map(sym_map).fillna("~"),
    })


def diagnose_direction_flip(imp_df, driver_name, top_n=15, zone_tag=""):
    tag = f" — {zone_tag}" if zone_tag else ""
    print(f"\n  ── {driver_name}{tag} 三向方向判定对比 (Top {top_n}) ──")
    print(f"     [shap_mean vs main_rho vs effective_sign]")
    df = imp_df.head(top_n).copy()
    df["sym_by_mean"] = np.where(df["shap_mean"] > 0, "▲", "▼")
    df["sym_by_main_rho"] = df["main_rho"].apply(
        lambda r: "~" if np.isnan(r) else ("▲" if r > RHO_THRESHOLD
                                           else ("▼" if r < -RHO_THRESHOLD else "~"))
    )
    df["sym_v452"] = df["effective_sign"]

    disp_cols = ["feature", "shap_abs_mean", "shap_mean", "main_rho",
                 "segment_rhos_str", "shape",
                 "sym_by_mean", "sym_by_main_rho", "sym_v452"]
    disp = df[disp_cols].copy()
    disp["shap_abs_mean"] = disp["shap_abs_mean"].round(4)
    disp["shap_mean"]     = disp["shap_mean"].round(4)
    disp["main_rho"]      = disp["main_rho"].round(3)
    print(disp.to_string(index=False))

    n_flip_mean  = int((df["sym_by_mean"] != df["sym_v452"]).sum())
    n_diff_mono  = int((df["sym_by_main_rho"] != df["sym_v452"]).sum())
    non_mono_shapes = ["inverted_U", "U_shape", "L_shape"]
    n_non_mono   = int(df["shape"].isin(non_mono_shapes).sum())
    n_l_shape    = int((df["shape"] == "L_shape").sum())

    print(f"\n  【与 shap_mean 的朴素判定不同】: {n_flip_mean} / {len(df)}")
    print(f"  【与 main_rho 单调判定不同】: {n_diff_mono} / {len(df)}")
    print(f"  【识别为特殊形状 ∩ / ∪ / L 的特征】: {n_non_mono} / {len(df)}")
    print(f"  【其中 L 型 (阈值衰减) 特征数】: {n_l_shape}")
    return df


# =============================================================================
# 数据处理
# =============================================================================

def build_fixed_effects(df):
    if "elevation" in df.columns:
        df["elev_bin_code"] = pd.cut(
            df["elevation"], bins=ELEV_BINS, labels=ELEV_BIN_LABELS,
            include_lowest=True,
        ).astype(float)
        df["elev_bin_code"] = df["elev_bin_code"].fillna(-1).astype(np.int16)
    else:
        df["elev_bin_code"] = -1

    if "pixel_province" in df.columns:
        df["pixel_province"] = df["pixel_province"].fillna("Unknown")
        codes, uniques = pd.factorize(df["pixel_province"])
        df["province_id"] = codes.astype(np.int32)
        print(f"    Factorized pixel_province → province_id: {len(uniques)} 省")
    elif "province_id" in df.columns:
        df["province_id"] = df["province_id"].fillna(-1).astype(np.int32)
    else:
        raise ValueError("输入数据缺少 pixel_province 和 province_id")

    n_prov = df["province_id"].nunique()
    assert n_prov > 1, f"province_id 仍是常数列 (n_unique={n_prov})"
    print(f"    province_id unique: {n_prov}")
    return df


def aggregate_to_pixel_level(df):
    print_section("Aggregate to pixel level")
    print(f"  输入长表: {len(df):,} 行")
    print("  Step 1: building ever-labels with a SINGLE grouper ...")

    df_tmp = df[["longitude", "latitude",
                 LOSS_FRAC_COL, DRIVER_COL_NO_LOSS]].copy()
    df_tmp["_is_logging_loss"]  = ((df[DRIVER_COL_LOGGING]  == 1) &
                                    (df[LOSS_FRAC_COL] > 0)).astype(np.int8)
    df_tmp["_is_wildfire_loss"] = ((df[DRIVER_COL_WILDFIRE] == 1) &
                                    (df[LOSS_FRAC_COL] > 0)).astype(np.int8)
    df_tmp["_is_no_loss"]       = (df[DRIVER_COL_NO_LOSS] == 1).astype(np.int8)

    other_any_row = np.zeros(len(df), dtype=np.int8)
    for col in OTHER_DRIVER_COLS:
        if col in df.columns:
            other_any_row |= (df[col] == 1).values.astype(np.int8)
    df_tmp["_is_other_driver"] = other_any_row

    grouper_lbl = df_tmp.groupby(["longitude", "latitude"], sort=True)

    labels = grouper_lbl.agg(
        ever_logging      = ("_is_logging_loss",  "max"),
        ever_wildfire     = ("_is_wildfire_loss", "max"),
        max_loss          = (LOSS_FRAC_COL,       "max"),
        all_no_loss       = ("_is_no_loss",       "min"),
        ever_other_driver = ("_is_other_driver",  "max"),
    )

    labels["ever_nothing"] = (
        (labels["max_loss"] == 0) &
        (labels["all_no_loss"] == 1) &
        (labels["ever_other_driver"] == 0)
    ).astype(np.int8)

    labels = labels[["ever_logging", "ever_wildfire", "ever_nothing"]].astype(np.int8)

    assert ((labels["ever_logging"] == 1) & (labels["ever_nothing"] == 1)).sum() == 0
    assert ((labels["ever_wildfire"] == 1) & (labels["ever_nothing"] == 1)).sum() == 0
    print("    ✅ 标签互斥性自检通过")

    del df_tmp
    gc.collect()

    print("  Step 2: aggregating features ...")
    agg_dict = {}
    for c in STATIC_COLS:
        if c in df.columns:
            agg_dict[c] = "first"
    for c in DYNAMIC_COLS:
        if c in df.columns:
            agg_dict[c] = "mean"
    for c in FIXED_EFFECT_COLS + [ZONE_ID_COL]:
        if c in df.columns:
            agg_dict[c] = "first"

    grouper_feat = df.groupby(["longitude", "latitude"], sort=True)
    df_pixel = grouper_feat.agg(agg_dict)

    rename_map = {c: f"{c}_lt_mean" for c in DYNAMIC_COLS if c in df_pixel.columns}
    df_pixel   = df_pixel.rename(columns=rename_map)

    print("  Step 3: joining labels (index-aligned) ...")
    df_pixel = df_pixel.join(labels, how="left")
    df_pixel = df_pixel.reset_index()

    assert df_pixel[["ever_logging", "ever_wildfire", "ever_nothing"]].isna().sum().sum() == 0
    print(f"  输出像元表: {len(df_pixel):,} 行 × {df_pixel.shape[1]} 列")
    return df_pixel


# =============================================================================
# STAGE 1 & 2
# =============================================================================

def load_and_aggregate(path):
    print_section("Stage 1: Load + FE + Aggregate to Pixel Level")
    print(f"  Reading: {path}")
    df = pd.read_parquet(path, engine="pyarrow")

    print("\n  Building fixed effects ...")
    df = build_fixed_effects(df)

    df_pixel = aggregate_to_pixel_level(df)

    missing = [f for f in PIXEL_FEATURE_WHITELIST if f not in df_pixel.columns]
    if missing:
        print(f"\n  ⚠ {len(missing)} whitelist features missing: {missing}")
    else:
        print(f"\n  ✅ All {len(PIXEL_FEATURE_WHITELIST)} pixel-level features present.")

    for bad in EXCLUDED_VARIABLES:
        if bad in PIXEL_FEATURE_WHITELIST:
            raise AssertionError(
                f"❌ {bad} 出现在 PIXEL_FEATURE_WHITELIST! "
                f"这说明 covariates_config 配错了, 请立刻检查."
            )
        if bad in df_pixel.columns:
            print(f"  [info] parquet 里存在 {bad} 列, 但已不在 PIXEL_FEATURE_WHITELIST 中, "
                  f"将被忽略 (这是 v4.5.11.2 的预期行为)")

    del df
    gc.collect()

    n_before = len(df_pixel)
    df_pixel = df_pixel.dropna(subset=PIXEL_FEATURE_WHITELIST).reset_index(drop=True)
    n_after  = len(df_pixel)
    print(f"\n  Dropped {n_before - n_after:,} rows with NaN. Remaining: {n_after:,}")

    return df_pixel


def filter_pixel_by_zone(df_pixel, zone_filter, zone_name=""):
    """
    根据 zone_id 过滤 df_pixel.
    zone_filter 支持 None / int / list/tuple/set 过滤.
    """
    if zone_filter is None:
        return df_pixel.copy()

    if ZONE_ID_COL not in df_pixel.columns:
        raise ValueError(
            f"df_pixel 缺少 zone_id 列, 无法做 {zone_name} 过滤. "
            f"请检查源 parquet 是否包含 {ZONE_ID_COL} 字段."
        )

    n_before = len(df_pixel)

    if isinstance(zone_filter, (list, tuple, set)):
        zf_list = sorted(list(zone_filter))
        sub = df_pixel[df_pixel[ZONE_ID_COL].isin(zf_list)].reset_index(drop=True)
        if len(zf_list) > 6:
            zf_disp = f"[{zf_list[0]},{zf_list[1]},...,{zf_list[-1]}]"
        else:
            zf_disp = str(zf_list)
        filter_desc = f"in {zf_disp} ({len(zf_list)} bins)"
    else:
        sub = df_pixel[df_pixel[ZONE_ID_COL] == zone_filter].reset_index(drop=True)
        filter_desc = f"== {zone_filter}"

    n_after = len(sub)
    pct = (n_after / n_before * 100) if n_before else 0
    print(f"    [{zone_name}] zone_id {filter_desc}: "
          f"{n_after:,} / {n_before:,} 像元 ({pct:.1f}%)")
    return sub


def build_pixel_dataset(df_pixel, driver_name, zone_tag=""):
    tag = f" [{zone_tag}]" if zone_tag else ""
    print_section(f"Stage 2: Build Pixel Dataset — {driver_name}{tag}")

    ever_col = DRIVER_VIZ[driver_name]["ever_col"]
    df_pos   = df_pixel[df_pixel[ever_col] == 1].copy()
    n_pos    = len(df_pos)
    print(f"  Positive (ever_{driver_name.lower()}==1): {n_pos:,}")

    if POS_MAX is not None and n_pos > POS_MAX:
        pos_seed = derive_int_seed("sample_pos", driver_name, zone_tag)
        df_pos   = df_pos.sample(n=POS_MAX, random_state=pos_seed)

    df_neg = df_pixel[
        (df_pixel["ever_nothing"] == 1) &
        (df_pixel[ever_col] == 0)
    ].copy()
    n_neg_total  = len(df_neg)
    n_neg_target = min(len(df_pos) * NEG_RATIO,
                        NEG_MAX if NEG_MAX is not None else n_neg_total,
                        n_neg_total)

    if n_neg_total > n_neg_target:
        neg_seed = derive_int_seed("sample_neg", driver_name, zone_tag)
        df_neg   = df_neg.sample(n=int(n_neg_target), random_state=neg_seed)

    print(f"  Negative: {n_neg_total:,} available, {len(df_neg):,} sampled")

    df_pos["__label__"] = 1
    df_neg["__label__"] = 0

    shuffle_seed = derive_int_seed("shuffle_model_df", driver_name, zone_tag)
    df_model = (pd.concat([df_pos, df_neg], ignore_index=True)
                  .sample(frac=1, random_state=shuffle_seed).reset_index(drop=True))

    return df_model, n_pos


def get_XY(df_model):
    feature_cols_all = (
        [f for f in PIXEL_FEATURE_WHITELIST if f in df_model.columns] +
        [f for f in FIXED_EFFECT_COLS       if f in df_model.columns]
    )
    X    = df_model[feature_cols_all].values.astype(np.float32)
    y    = df_model["__label__"].values.astype(np.float32)
    zone = (df_model[ZONE_ID_COL].values
            if ZONE_ID_COL in df_model.columns else None)
    return X, y, feature_cols_all, zone


# =============================================================================
# STAGE 3 & 4 (CV)
# =============================================================================

def _build_xgb_params(y_train, xgb_random_state=MASTER_SEED):
    params = XGB_PARAMS.copy()
    params["random_state"] = int(xgb_random_state)
    if USE_BALANCED_SCALE_POS_WEIGHT:
        n_pos = float((y_train == 1).sum())
        n_neg = float((y_train == 0).sum())
        spw   = max(1.0, n_neg / max(n_pos, 1.0))
        params["scale_pos_weight"] = spw
    return params

def train_xgb(X_train, y_train, X_test, y_test, verbose=False,
               val_frac=EARLY_STOP_VAL_FRAC, seed_tag=("train",)):
    xgb_seed = derive_int_seed("xgb", *seed_tag)
    val_seed = derive_int_seed("val_split", *seed_tag)

    params = _build_xgb_params(y_train, xgb_random_state=xgb_seed)
    early  = params.pop("early_stopping_rounds")

    n_train = len(X_train)
    rng     = np.random.default_rng(val_seed)
    perm    = rng.permutation(n_train)
    n_val   = max(1, int(n_train * val_frac))
    val_idx = perm[:n_val]
    tr_idx  = perm[n_val:]

    X_tr, y_tr   = X_train[tr_idx], y_train[tr_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]

    if len(np.unique(y_val)) < 2 or len(np.unique(y_tr)) < 2:
        model = xgb.XGBClassifier(**params)
        model.fit(X_train, y_train, verbose=100 if verbose else 0)
    else:
        model = xgb.XGBClassifier(**params, early_stopping_rounds=early)
        model.fit(X_tr, y_tr,
                  eval_set=[(X_val, y_val)],
                  verbose=100 if verbose else 0)

    y_prob = model.predict_proba(X_test)[:, 1]
    auc    = roc_auc_score(y_test, y_prob)
    ap     = average_precision_score(y_test, y_prob)
    return model, auc, ap, y_prob

def cv_block_1deg(df_model, driver_name, out_sub, zone_tag=""):
    print_section(f"[CV-A] Block CV (1°) — {driver_name} [{zone_tag}]")
    df_model = df_model.copy()
    df_model["__block__"] = (
        np.floor(df_model["longitude"] / CV_BLOCK_DEG).astype(int) * 10000 +
        np.floor(df_model["latitude"]  / CV_BLOCK_DEG).astype(int)
    )
    unique_blocks = df_model["__block__"].unique()
    shuffle_rng = make_rng("cv_block_shuffle", driver_name, zone_tag)
    shuffle_rng.shuffle(unique_blocks)
    fold_size = max(1, len(unique_blocks) // CV_BLOCK_K)
    X_all, y_all, _, _ = get_XY(df_model)
    results = []
    for i in range(CV_BLOCK_K):
        test_blocks = unique_blocks[i*fold_size : (i+1)*fold_size]
        mask_test   = df_model["__block__"].isin(test_blocks).values
        mask_train  = ~mask_test
        if mask_train.sum() < 100 or mask_test.sum() < 100:
            continue
        _, auc, ap, _ = train_xgb(
            X_all[mask_train], y_all[mask_train],
            X_all[mask_test],  y_all[mask_test],
            seed_tag=("cv_block", driver_name, zone_tag, f"fold{i+1}")
        )
        results.append({"fold": i+1, "n_train": int(mask_train.sum()),
                         "n_test": int(mask_test.sum()), "auc": auc, "ap": ap})
    df_cv = pd.DataFrame(results)
    df_cv.to_csv(os.path.join(out_sub, f"cv_block_{driver_name}.csv"), index=False)
    return df_cv

def cv_province_loo(df_model, driver_name, out_sub, zone_tag=""):
    print_section(f"[CV-B] Province LOO — {driver_name} [{zone_tag}]")
    prov_counts = df_model["province_id"].value_counts()
    top_provs   = prov_counts.head(CV_PROVINCE_TOP_N).index.tolist()
    X_all, y_all, _, _ = get_XY(df_model)
    results = []
    for prov in top_provs:
        mask_test  = (df_model["province_id"] == prov).values
        mask_train = ~mask_test
        if mask_train.sum() < 100 or mask_test.sum() < 100:
            continue
        n_pos_test = y_all[mask_test].sum()
        if n_pos_test < 10 or (y_all[mask_test] == 0).sum() < 10:
            continue
        _, auc, ap, _ = train_xgb(
            X_all[mask_train], y_all[mask_train],
            X_all[mask_test],  y_all[mask_test],
            seed_tag=("cv_prov", driver_name, zone_tag, f"prov{int(prov)}")
        )
        results.append({"province_id": int(prov), "n_train": int(mask_train.sum()),
                         "n_test": int(mask_test.sum()),
                         "n_pos_test": int(n_pos_test), "auc": auc, "ap": ap})
    df_cv = pd.DataFrame(results)
    df_cv.to_csv(os.path.join(out_sub, f"cv_province_{driver_name}.csv"), index=False)
    return df_cv

def cv_latband_ns(df_model, driver_name, out_sub, zone_tag=""):
    print_section(f"[CV-C] Latitude Band (南北) — {driver_name} [{zone_tag}]")
    med_lat = df_model["latitude"].median()
    X_all, y_all, _, _ = get_XY(df_model)
    mask_south = (df_model["latitude"] < med_lat).values
    mask_north = ~mask_south
    results = []
    for name, tr, te in [("south->north", mask_south, mask_north),
                          ("north->south", mask_north, mask_south)]:
        _, auc, ap, _ = train_xgb(
            X_all[tr], y_all[tr], X_all[te], y_all[te],
            seed_tag=("cv_latband", driver_name, zone_tag, name)
        )
        results.append({"direction": name, "n_train": int(tr.sum()),
                         "n_test": int(te.sum()), "auc": auc, "ap": ap})
    df_cv = pd.DataFrame(results)
    df_cv.to_csv(os.path.join(out_sub, f"cv_latband_{driver_name}.csv"), index=False)
    return df_cv


# =============================================================================
# STAGE 5-7 可视化工具与 SHAP 汇总
# =============================================================================

def _make_imp_df(shap_vals, X_arr, feature_cols, main_effects=None):
    effects_for_dir = main_effects if main_effects is not None else shap_vals
    dir_df = compute_direction_robust(X_arr, effects_for_dir, feature_cols)

    imp = pd.DataFrame({
        "feature":            feature_cols,
        "shap_abs_mean":      np.abs(shap_vals).mean(axis=0),
        "shap_mean":          shap_vals.mean(axis=0),
        "main_rho":           dir_df["main_rho"].values,
        "segment_rhos_str":   dir_df["segment_rhos_str"].values,
        "shape":              dir_df["shape"].values,
        "effective_sign":     dir_df["effective_sign"].values,
        "n_valid_direction":  dir_df["n_valid"].values,
        "cluster":            [assign_cluster(f) for f in feature_cols],
    }).sort_values("shap_abs_mean", ascending=False).reset_index(drop=True)
    return imp


def plot_single_importance_with_direction(imp_df, driver_name, out_path,
                                            top_n=20, driver_color=None,
                                            zone_tag=""):
    imp_top = imp_df.head(top_n).copy()
    if driver_color is None:
        driver_color = DRIVER_VIZ.get(driver_name, {}).get("color", "#2196F3")

    fig, ax = plt.subplots(figsize=(11, 8))
    bars = ax.barh(imp_top["feature"][::-1], imp_top["shap_abs_mean"][::-1],
                    color=driver_color, alpha=0.85)
    x_off = imp_top["shap_abs_mean"].max() * 0.015
    for bar, (_, row) in zip(bars, imp_top[::-1].iterrows()):
        sym = row["effective_sign"]
        rho = row["main_rho"]
        rho_str = f"{rho:+.2f}" if not np.isnan(rho) else "NA"
        label = f"{_symbol_label(sym)} (ρ={rho_str})"
        ax.text(bar.get_width() + x_off,
                bar.get_y() + bar.get_height() / 2,
                label, va="center", fontsize=9,
                color=_symbol_color(sym), fontweight="bold")

    zone_disp = f"  [{zone_tag}]" if zone_tag else ""

    ax.set_xlim(0, imp_top["shap_abs_mean"].max() * 1.25)
    ax.set_xlabel("Mean |SHAP value| (log-odds space)", fontsize=11)
    ax.set_title(
        f"SHAP feature importance — {driver_name}{zone_disp} [v4.5.11.3]\n"
        f"Direction inference: main-effect Spearman ρ + segmented shape + relative-decay L test\n"
        f"▲ Monotonic positive | ▼ Monotonic negative | L Threshold attenuation | "
        f"∩ Inverted-U | ∪ U-shape | ~ Non-monotonic",
        fontsize=10
    )
    legend_patches = [
        mpatches.Patch(color=DIR_COLOR_UP,    label="▲ Monotonic positive"),
        mpatches.Patch(color=DIR_COLOR_DN,    label="▼ Monotonic negative"),
        mpatches.Patch(color=DIR_COLOR_L,     label="L Threshold attenuation"),
        mpatches.Patch(color=DIR_COLOR_INV_U, label="∩ Inverted-U (mid peak)"),
        mpatches.Patch(color=DIR_COLOR_U,     label="∪ U-shape (mid trough)"),
        mpatches.Patch(color=DIR_COLOR_FLAT,  label="~ Non-monotonic / weak"),
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=8,
              framealpha=0.9, ncol=2)
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_shap_comparison_with_direction(imp_log, imp_wild, out_dir, top_n=20,
                                         zone_tag=""):
    union   = list(set(imp_log["feature"].head(top_n)) |
                    set(imp_wild["feature"].head(top_n)))
    log_si  = imp_log.set_index("feature")
    wild_si = imp_wild.set_index("feature")

    def _get(si, f, col, default=0):
        return si.loc[f, col] if f in si.index else default

    df_cmp = pd.DataFrame({
        "feature":   union,
        "log_abs":   [_get(log_si,  f, "shap_abs_mean")  for f in union],
        "log_rho":   [_get(log_si,  f, "main_rho", np.nan) for f in union],
        "log_sym":   [_get(log_si,  f, "effective_sign", "~") for f in union],
        "log_shape": [_get(log_si,  f, "shape", "insufficient") for f in union],
        "wild_abs":  [_get(wild_si, f, "shap_abs_mean")  for f in union],
        "wild_rho":  [_get(wild_si, f, "main_rho", np.nan) for f in union],
        "wild_sym":  [_get(wild_si, f, "effective_sign", "~") for f in union],
        "wild_shape":[_get(wild_si, f, "shape", "insufficient") for f in union],
    })
    df_cmp["max_val"] = df_cmp[["log_abs", "wild_abs"]].max(axis=1)
    df_cmp = (df_cmp.sort_values("max_val", ascending=False)
                     .head(top_n).reset_index(drop=True))

    fig, axes = plt.subplots(1, 2, figsize=(20, 10), sharey=True)
    zone_disp = f" — {zone_tag}" if zone_tag else ""
    fig.suptitle(
        f"Direction C — Pixel-level Spatial Susceptibility{zone_disp} [v4.5.11.3]\n"
        "Logging vs Wildfire — Driver mechanism differences\n",
        fontsize=12, y=1.02
    )

    for ax, abs_col, sym_col, rho_col, drv in zip(
        axes,
        ["log_abs",  "wild_abs"],
        ["log_sym",  "wild_sym"],
        ["log_rho",  "wild_rho"],
        ["Logging",  "Wildfire"],
    ):
        color = DRIVER_VIZ[drv]["color"]
        bars  = ax.barh(df_cmp["feature"][::-1], df_cmp[abs_col][::-1],
                         color=color, alpha=0.85)
        x_off = df_cmp[abs_col].max() * 0.015

        for bar, (_, row) in zip(bars, df_cmp[::-1].iterrows()):
            sym = row[sym_col]; rho = row[rho_col]
            rho_str = f"{rho:+.2f}" if not np.isnan(rho) else "NA"
            ax.text(bar.get_width() + x_off,
                    bar.get_y() + bar.get_height() / 2,
                    f"{_symbol_label(sym)} (ρ={rho_str})",
                    va="center", fontsize=9,
                    color=_symbol_color(sym), fontweight="bold")

        ax.set_xlim(0, df_cmp[abs_col].max() * 1.25)
        ax.set_xlabel("Mean |SHAP value|", fontsize=10)
        ax.set_title(drv, fontsize=11, fontweight="bold")
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    fig.legend(handles=[
        mpatches.Patch(color=DIR_COLOR_UP,    label="▲ Monotonic positive"),
        mpatches.Patch(color=DIR_COLOR_DN,    label="▼ Monotonic negative"),
        mpatches.Patch(color=DIR_COLOR_L,     label="L Threshold attenuation"),
        mpatches.Patch(color=DIR_COLOR_INV_U, label="∩ Inverted-U"),
        mpatches.Patch(color=DIR_COLOR_U,     label="∪ U-shape"),
        mpatches.Patch(color=DIR_COLOR_FLAT,  label="~ Non-monotonic"),
    ], loc="lower center", ncol=6, fontsize=10, bbox_to_anchor=(0.5, -0.03))

    plt.tight_layout()
    fname = "dirC_shap_comparison_with_direction.png" if not zone_tag else \
            f"dirC_shap_comparison_{zone_tag}.png"
    fig.savefig(os.path.join(out_dir, fname),
                 dpi=180, bbox_inches="tight")
    plt.close()


def plot_diagonal_scatter(imp_log, imp_wild, out_dir, top_n=25, zone_tag=""):
    si_log  = imp_log.set_index("feature")
    si_wild = imp_wild.set_index("feature")
    common  = list(set(si_log.index) & set(si_wild.index))

    df = pd.DataFrame({
        "feature":  common,
        "log_abs":  [si_log.loc[f,  "shap_abs_mean"] for f in common],
        "wild_abs": [si_wild.loc[f, "shap_abs_mean"] for f in common],
    })
    df["sum"] = df["log_abs"] + df["wild_abs"]
    top_feats = df.nlargest(top_n, "sum").reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 10))
    max_val = max(top_feats["log_abs"].max(), top_feats["wild_abs"].max()) * 1.05

    ax.fill_between([0, max_val], [0, max_val], [max_val, max_val],
                     alpha=0.08, color="#F44336", zorder=0,
                     label="Wildfire-dominated region")
    ax.fill_between([0, max_val], [0, 0], [0, max_val],
                     alpha=0.08, color="#2196F3", zorder=0,
                     label="Logging-dominated region")
    ax.plot([0, max_val], [0, max_val], "k--", lw=1.3, alpha=0.5,
            label="Equal importance", zorder=1)
    ax.scatter(top_feats["log_abs"], top_feats["wild_abs"],
                s=130, color="steelblue", alpha=0.8,
                edgecolors="white", lw=1.2, zorder=5)

    for _, row in top_feats.iterrows():
        ax.annotate(row["feature"],
                     xy=(row["log_abs"], row["wild_abs"]),
                     xytext=(5, 5), textcoords="offset points",
                     fontsize=8, alpha=0.9, zorder=6)

    title = "Feature importance comparison — Logging vs Wildfire"
    if zone_tag:
        title += f"  [{zone_tag}]"
    ax.set_xlabel("Mean |SHAP| in Logging susceptibility model", fontsize=12)
    ax.set_ylabel("Mean |SHAP| in Wildfire susceptibility model", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlim(0, max_val); ax.set_ylim(0, max_val)
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fname = "dirC_diagonal_scatter.png" if not zone_tag else \
            f"dirC_diagonal_scatter_{zone_tag}.png"
    fig.savefig(os.path.join(out_dir, fname),
                 dpi=160, bbox_inches="tight")
    plt.close()


def _draw_one_dependence_ax(ax, x_all, y_all, c_all, feat_name, dir_info=None):
    lo_x, hi_x = np.nanpercentile(x_all, [1, 99])
    mask = (x_all >= lo_x) & (x_all <= hi_x) & np.isfinite(y_all)
    x_v = x_all[mask]; y_v = y_all[mask]; c_v = c_all[mask]

    if len(x_v) < 10:
        ax.set_visible(False)
        return None

    sc = ax.scatter(x_v, y_v, c=c_v, cmap="YlOrRd",
                     alpha=0.25, s=6, vmin=0, vmax=1)
    ax.axhline(0, color="black", lw=1, ls="--", alpha=0.7)

    tx, ty = _lowess_trend(x_v, y_v, frac=0.3)
    if tx is not None:
        ax.plot(tx, ty, "b-", lw=2.5, alpha=0.9, label="LOWESS")
        if dir_info is not None:
            sym = dir_info.get("effective_sign", "~")
            rho = dir_info.get("main_rho", np.nan)
            shape = dir_info.get("shape", "")
            seg_str = dir_info.get("segment_rhos_str", "")
            rho_txt = f"{rho:+.2f}" if not np.isnan(rho) else "NA"
            label_txt = f"{sym} {shape}\nρ_main={rho_txt}"
            if seg_str:
                label_txt += f"\nseg={seg_str}"
            c_lbl = _symbol_color(sym)
            ax.text(0.02, 0.97, label_txt,
                     transform=ax.transAxes,
                     fontsize=8.5, fontweight="bold", color=c_lbl,
                     va="top", ha="left",
                     bbox=dict(boxstyle="round,pad=0.3",
                                facecolor="white", alpha=0.9,
                                edgecolor=c_lbl))
        ax.legend(fontsize=8, loc="lower right")

    ax.set_xlabel(feat_name, fontsize=10)
    ax.set_ylabel("SHAP value (log-odds space)", fontsize=9)
    ax.set_title(f"{feat_name}\nPositive = increases susceptibility | Color = ever-label",
                  fontsize=9)
    ax.grid(alpha=0.3)
    return sc


def plot_dependence_panel_all(shap_vals, X_arr, feature_cols, y_label,
                                driver_name, out_sub, tag="Global",
                                exclude_features=None,
                                per_page=DEPENDENCE_PER_PAGE,
                                imp_df=None):
    exclude_features = set(exclude_features or [])
    feat_importance = np.abs(shap_vals).mean(axis=0)
    ordered_idx = np.argsort(feat_importance)[::-1]
    ordered_feats = [
        (feature_cols[i], i)
        for i in ordered_idx
        if feature_cols[i] not in exclude_features
    ]

    dir_lookup = {}
    if imp_df is not None and "effective_sign" in imp_df.columns:
        for _, row in imp_df.iterrows():
            dir_lookup[row["feature"]] = dict(
                effective_sign=row.get("effective_sign", "~"),
                main_rho=row.get("main_rho", np.nan),
                shape=row.get("shape", ""),
                segment_rhos_str=row.get("segment_rhos_str", ""),
            )

    n_feats  = len(ordered_feats)
    n_pages  = math.ceil(n_feats / per_page)
    n_cols   = 3

    for page in range(n_pages):
        chunk = ordered_feats[page * per_page : (page + 1) * per_page]
        n_chunk = len(chunk)

        actual_rows = math.ceil(n_chunk / n_cols)
        fig, axes = plt.subplots(actual_rows, n_cols,
                                  figsize=(n_cols * 5.8, actual_rows * 4.2))
        axes = np.atleast_1d(axes).flatten()

        last_sc = None
        for k, (feat_name, fi) in enumerate(chunk):
            sc = _draw_one_dependence_ax(
                axes[k],
                X_arr[:, fi].astype(float),
                shap_vals[:, fi].astype(float),
                y_label.astype(float),
                feat_name,
                dir_info=dir_lookup.get(feat_name),
            )
            if sc is not None:
                last_sc = sc

        for j in range(n_chunk, len(axes)):
            axes[j].set_visible(False)

        if last_sc is not None:
            fig.subplots_adjust(right=0.90)
            cbar_ax = fig.add_axes([0.92, 0.15, 0.012, 0.70])
            fig.colorbar(last_sc, cax=cbar_ax).set_label(
                "ever-label (0 = no event | 1 = event)", fontsize=9)

        plt.tight_layout(rect=[0, 0, 0.91, 0.96])
        out_path = os.path.join(
            out_sub,
            f"dirC_dependence_{driver_name}_{tag}_p{page+1:02d}.png"
        )
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close()


def _plot_beeswarm(shap_vals, X_arr, feature_cols, title, fpath,
                    exclude_features=None):
    if len(shap_vals) == 0:
        return
    exclude_features = exclude_features or []
    display_feats = [f for f in feature_cols if f not in exclude_features]
    display_idx   = [feature_cols.index(f) for f in display_feats]

    sv_disp = shap_vals[:, display_idx]
    X_disp  = X_arr[:, display_idx]

    top_feats = (
        pd.DataFrame({"f": display_feats, "v": np.abs(sv_disp).mean(axis=0)})
        .sort_values("v", ascending=False).head(SHAP_PLOT_TOP)["f"].tolist()
    )
    top_idx = [display_feats.index(f) for f in top_feats]
    X_df    = pd.DataFrame(X_disp[:, top_idx], columns=top_feats)

    fig, _ = plt.subplots(figsize=(10, 8))
    shap.summary_plot(sv_disp[:, top_idx], X_df,
                       feature_names=top_feats,
                       max_display=SHAP_PLOT_TOP,
                       show=False, plot_type="dot")
    plt.title(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fpath, dpi=150, bbox_inches="tight")
    plt.close()


# =============================================================================
# Susceptibility map 
# =============================================================================

def plot_susceptibility_map(df_pixel_all, scores, driver_name, out_path,
                              zone_tag=""):
    """Nature 期刊风格易感性地图."""
    _apply_nature_rcparams()

    driver_color = DRIVER_VIZ[driver_name]["color"]
    driver_show  = _get_driver_display_name(driver_name)
    if zone_tag:
        driver_show = f"{driver_show}  [{zone_tag}]"

    lon = df_pixel_all["longitude"].values.astype(float)
    lat = df_pixel_all["latitude"].values.astype(float)
    scores = np.asarray(scores, dtype=float)

    if MAP_USE_FIXED_EXTENT:
        extent = MAP_EXTENT_CHINA
    else:
        extent = (float(lon.min() - 1), float(lon.max() + 1),
                   float(lat.min() - 1), float(lat.max() + 1))

    if HAS_CARTOPY:
        proj = ccrs.PlateCarree()
        fig = plt.figure(figsize=(20, 9.5))
        ax0 = fig.add_subplot(1, 2, 1, projection=proj)
        ax1 = fig.add_subplot(1, 2, 2, projection=proj)
        _add_china_basemap(ax0, extent, proj)
        _add_china_basemap(ax1, extent, proj)
        transform_kw = dict(transform=proj)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(20, 9.5))
        ax0, ax1 = axes
        for _ax in (ax0, ax1):
            _ax.set_xlim(extent[:2]); _ax.set_ylim(extent[2:])
            _ax.set_aspect("equal")
        transform_kw = {}

    hb = ax0.hexbin(
        lon, lat, C=scores,
        gridsize=(140, 100),
        reduce_C_function=np.mean,
        cmap="RdYlBu_r", vmin=0, vmax=1, mincnt=3,
        zorder=2, **transform_kw,
    )
    cbar = fig.colorbar(hb, ax=ax0, shrink=0.75, pad=0.03, aspect=25)
    cbar.set_label("Susceptibility score",
                    fontsize=NATURE_AXIS_LABEL_FONTSIZE, labelpad=6)
    cbar.ax.tick_params(labelsize=NATURE_TICK_LABEL_FONTSIZE,
                         width=MAP_SPINE_LINEWIDTH * 0.5)
    cbar.outline.set_linewidth(MAP_SPINE_LINEWIDTH * 0.6)
    cbar.outline.set_edgecolor("black")

    ax0.set_title(
        f"Susceptibility score  →  {driver_show}",
        fontsize=NATURE_TITLE_FONTSIZE,
        fontweight=NATURE_TITLE_FONTWEIGHT,
        pad=NATURE_TITLE_PAD,
    )

    threshold = np.percentile(scores, 95)
    mask_hi   = scores >= threshold

    ax1.scatter(
        lon, lat, c="#dddddd", s=0.4, alpha=0.35,
        edgecolors="none", rasterized=True, zorder=2,
        label="All pixels", **transform_kw,
    )
    ax1.scatter(
        lon[mask_hi], lat[mask_hi],
        c=driver_color, s=2.2, alpha=0.80,
        edgecolors="none", rasterized=True, zorder=5,
        label=f"Top 5% high-risk (≥ {threshold:.3f})",
        **transform_kw,
    )
    ax1.legend(
        loc="lower right",
        fontsize=NATURE_LEGEND_LABEL_FONTSIZE,
        markerscale=4,
        frameon=True,
        framealpha=NATURE_LEGEND_FRAMEALPHA,
        edgecolor=NATURE_LEGEND_EDGECOLOR,
        borderpad=0.8,
    )
    ax1.set_title(
        f"Top 5% high-risk pixels  →  {driver_show}",
        fontsize=NATURE_TITLE_FONTSIZE,
        fontweight=NATURE_TITLE_FONTWEIGHT,
        pad=NATURE_TITLE_PAD,
    )

    lon_ticks = np.arange(
        np.ceil(extent[0] / MAP_LON_TICK_STEP) * MAP_LON_TICK_STEP,
        extent[1] + 0.001, MAP_LON_TICK_STEP,
    )
    lat_ticks = np.arange(
        np.ceil(extent[2] / MAP_LAT_TICK_STEP) * MAP_LAT_TICK_STEP,
        extent[3] + 0.001, MAP_LAT_TICK_STEP,
    )

    for ax in (ax0, ax1):
        if HAS_CARTOPY:
            ax.set_xticks(lon_ticks, crs=proj)
            ax.set_yticks(lat_ticks, crs=proj)
            from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
            ax.xaxis.set_major_formatter(LongitudeFormatter())
            ax.yaxis.set_major_formatter(LatitudeFormatter())
        else:
            ax.set_xticks(lon_ticks)
            ax.set_yticks(lat_ticks)

        if MAP_SHOW_GRIDLINES:
            ax.grid(
                True,
                color=MAP_GRIDLINE_COLOR,
                alpha=MAP_GRIDLINE_ALPHA,
                linewidth=MAP_GRIDLINE_LINEWIDTH,
                linestyle=MAP_GRIDLINE_LINESTYLE,
                zorder=1,
            )

        for spine in ax.spines.values():
            spine.set_linewidth(MAP_SPINE_LINEWIDTH)
            spine.set_edgecolor("black")
            spine.set_visible(True)

        ax.set_xlabel("Longitude",
                       fontsize=NATURE_AXIS_LABEL_FONTSIZE, labelpad=4)
        ax.set_ylabel("Latitude",
                       fontsize=NATURE_AXIS_LABEL_FONTSIZE, labelpad=4)
        ax.tick_params(
            axis="both",
            labelsize=NATURE_TICK_LABEL_FONTSIZE,
            length=5,
            width=MAP_SPINE_LINEWIDTH * 0.6,
            direction="out",
            color="black",
        )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cv_comparison_panel(cv_results, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, metric in zip(axes, ["auc", "ap"]):
        data_for_plot, labels, colors = [], [], []
        for drv in ["Logging", "Wildfire"]:
            for cv_name in ["block", "province", "latband"]:
                df_cv = cv_results[drv][cv_name]
                if len(df_cv) > 0 and metric in df_cv.columns:
                    data_for_plot.append(df_cv[metric].values)
                    labels.append(f"{drv}\n{cv_name}")
                    colors.append(DRIVER_VIZ[drv]["color"])

        if not data_for_plot:
            ax.text(0.5, 0.5, "No CV results", ha="center", va="center",
                     transform=ax.transAxes, fontsize=12)
            continue

        bp = ax.boxplot(data_for_plot, labels=labels, patch_artist=True,
                         showmeans=True, widths=0.6)
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color); patch.set_alpha(0.5)
        for i, vals in enumerate(data_for_plot):
            ax.scatter([i+1]*len(vals), vals, color=colors[i],
                        s=30, alpha=0.85, edgecolors="k", lw=0.5, zorder=5)

        ax.set_ylabel(metric.upper(), fontsize=11)
        ax.grid(axis="y", alpha=0.3)
        ax.tick_params(axis="x", labelsize=9)

    fig.suptitle("Cross-validation performance — Logging vs Wildfire",
                  fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


# =============================================================================
# STAGE 7: Final Model + SHAP
# =============================================================================

def final_model_and_analysis(df_model, df_pixel_all, driver_name, out_sub,
                              zone_tag=""):
    print_section(f"Stage 7: Final Model + SHAP — {driver_name} [{zone_tag}]")

    X, y, feature_cols, zone = get_XY(df_model)

    lon_all = df_model["longitude"].values.astype(np.float32)
    lat_all = df_model["latitude"].values.astype(np.float32)

    split_rng = make_rng("final_split", driver_name, zone_tag)
    idx       = split_rng.permutation(len(X))
    n_tr      = int(len(X) * 0.8)
    tr_idx, te_idx = idx[:n_tr], idx[n_tr:]

    print(f"  Training on {len(tr_idx):,} / evaluating on {len(te_idx):,}")
    model, auc, ap, _ = train_xgb(
        X[tr_idx], y[tr_idx], X[te_idx], y[te_idx], verbose=True,
        seed_tag=("final", driver_name, zone_tag),
    )
    print(f"\n  Held-out AUC: {auc:.4f}  AP: {ap:.4f}")
    model.save_model(os.path.join(out_sub, f"model_{driver_name}_final.json"))
    pd.DataFrame({"metric": ["AUC-ROC", "AP"], "value": [auc, ap]}).to_csv(
        os.path.join(out_sub, f"metrics_{driver_name}_final.csv"), index=False)

    X_test     = X[te_idx]
    y_test     = y[te_idx]
    zone_test  = zone[te_idx] if zone is not None else None

    if len(X_test) > SHAP_TEST_SAMPLES:
        shap_rng = make_rng("shap_sample", driver_name, zone_tag)
        ss       = shap_rng.choice(len(X_test), SHAP_TEST_SAMPLES, replace=False)
        X_shap = X_test[ss]; y_shap = y_test[ss]
        z_shap = zone_test[ss] if zone_test is not None else None
        lon_shap = lon_all[te_idx][ss]
        lat_shap = lat_all[te_idx][ss]
    else:
        X_shap = X_test; y_shap = y_test; z_shap = zone_test
        lon_shap = lon_all[te_idx]
        lat_shap = lat_all[te_idx]

    print(f"  Computing SHAP on {len(X_shap):,} samples ...")
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_shap)

    main_effects = None
    if DIRECTION_USE_INTERACTIONS:
        print(f"  Computing SHAP interaction values → main effects ...")
        main_effects, ok = compute_main_effects(model, X_shap)
        if not ok:
            print("    ↳ 回退到原始 SHAP 做方向判定")

    imp_full = _make_imp_df(shap_vals, X_shap, feature_cols,
                             main_effects=main_effects)
    imp_full.to_csv(
        os.path.join(out_sub, f"shap_importance_{driver_name}_Global_FULL.csv"),
        index=False)

    imp_global = _filter_fixed_effects(imp_full)
    imp_global.to_csv(
        os.path.join(out_sub, f"shap_importance_{driver_name}_Global.csv"),
        index=False)

    fe_rows    = imp_full[imp_full["feature"].isin(FIXED_EFFECT_COLS)]
    total_shap = imp_full["shap_abs_mean"].sum()
    fe_share   = fe_rows["shap_abs_mean"].sum() / total_shap * 100
    print(f"  Fixed effects absorbed {fe_share:.1f}% of total |SHAP|")

    diagnose_direction_flip(imp_global, driver_name, top_n=15, zone_tag=zone_tag)

    plot_single_importance_with_direction(
        imp_global, driver_name,
        os.path.join(out_sub, f"dirC_importance_{driver_name}_Global.png"),
        top_n=20, zone_tag=zone_tag,
    )

    _plot_beeswarm(
        shap_vals, X_shap, feature_cols,
        f"SHAP Beeswarm — {driver_name} [{zone_tag}] (Global, FE excluded)",
        os.path.join(out_sub, f"dirC_beeswarm_{driver_name}_Global.png"),
        exclude_features=FIXED_EFFECT_COLS
    )

    plot_dependence_panel_all(
        shap_vals, X_shap, feature_cols, y_shap,
        driver_name, out_sub, tag="Global",
        exclude_features=FIXED_EFFECT_COLS,
        per_page=DEPENDENCE_PER_PAGE,
        imp_df=imp_full,
    )

    print_section(f"Susceptibility Map — {driver_name} [{zone_tag}]")
    feature_cols_all = (
        [f for f in PIXEL_FEATURE_WHITELIST if f in df_pixel_all.columns] +
        [f for f in FIXED_EFFECT_COLS       if f in df_pixel_all.columns]
    )
    X_all  = df_pixel_all[feature_cols_all].values.astype(np.float32)
    scores = model.predict_proba(X_all)[:, 1]

    pd.DataFrame({
        "longitude":      df_pixel_all["longitude"].values,
        "latitude":       df_pixel_all["latitude"].values,
        "susceptibility": scores,
        "zone_id": (df_pixel_all[ZONE_ID_COL].values
                     if ZONE_ID_COL in df_pixel_all.columns else np.nan),
    }).to_parquet(
        os.path.join(out_sub, f"susceptibility_scores_{driver_name}.parquet"),
        compression="snappy"
    )

    plot_susceptibility_map(
        df_pixel_all, scores, driver_name,
        os.path.join(out_sub, f"dirC_susceptibility_map_{driver_name}.png"),
        zone_tag=zone_tag,
    )

    return {
        "global": imp_global,
        "imp_full": imp_full,
        "main_effects": main_effects,
        "shap_vals": shap_vals,
        "X_shap": pd.DataFrame(X_shap, columns=feature_cols),
        "feature_cols": list(feature_cols),
        "lon_shap": lon_shap,
        "lat_shap": lat_shap,
        "auc": auc,
        "ap":  ap,
    }


# =============================================================================
# STAGE 9: Logging vs Wildfire Overlay
# =============================================================================

def _get_dir_info(imp_full, feat):
    if imp_full is None:
        return None
    row = imp_full[imp_full["feature"] == feat]
    if len(row) == 0:
        return None
    r = row.iloc[0]
    return dict(
        effective_sign=r.get("effective_sign", "~"),
        main_rho=r.get("main_rho", np.nan),
        shape=r.get("shape", ""),
        segment_rhos_str=r.get("segment_rhos_str", ""),
    )


def _format_overlay_label(prefix, info, local_rho):
    if info is not None:
        sym = info["effective_sign"]
        sh  = info["shape"]
        mrho = info["main_rho"]
        mrho_txt = f"{mrho:+.2f}" if not np.isnan(mrho) else "NA"
        shape_short = {
            "mono_up": "mono↑", "mono_down": "mono↓",
            "L_shape": "L",
            "inverted_U": "∩U", "U_shape": "∪U",
            "noisy": "noise", "insufficient": "n/a",
        }.get(sh, sh)
        lo_rho_txt = f"{local_rho:+.2f}" if not np.isnan(local_rho) else "NA"
        return f"{prefix:<4s} {sym} {shape_short}  ρ_main={mrho_txt} / ρ_loc={lo_rho_txt}"
    else:
        rho_txt = f"{local_rho:+.2f}" if not np.isnan(local_rho) else "NA"
        return f"{prefix:<4s} {_direction_marker(local_rho)} ρ={rho_txt}"


def _draw_overlay_ax(ax, feat, res_log, res_wild, lowess_frac=0.4,
                      show_scatter=True, title_fontsize=9, legend_fontsize=7):
    fcols_log  = res_log["feature_cols"]
    fcols_wild = res_wild["feature_cols"]
    if feat not in fcols_log or feat not in fcols_wild:
        ax.set_visible(False)
        return None

    i_log, i_wild = fcols_log.index(feat), fcols_wild.index(feat)
    x_log = res_log["X_shap"][feat].values
    y_log = res_log["shap_vals"][:, i_log]
    x_wi  = res_wild["X_shap"][feat].values
    y_wi  = res_wild["shap_vals"][:, i_wild]

    lo, hi = _common_xrange(x_log, x_wi)

    if show_scatter:
        ax.scatter(x_log, y_log, s=2, alpha=0.05, color=LOG_COLOR, rasterized=True, zorder=1)
        ax.scatter(x_wi, y_wi, s=2, alpha=0.05, color=WILD_COLOR, rasterized=True, zorder=1)

    xs_l, ys_l, rho_l = _lowess_curve(x_log, y_log, frac=lowess_frac)
    xs_w, ys_w, rho_w = _lowess_curve(x_wi,  y_wi,  frac=lowess_frac)

    info_l = _get_dir_info(res_log.get("imp_full"),  feat)
    info_w = _get_dir_info(res_wild.get("imp_full"), feat)

    if xs_l is not None:
        ax.plot(xs_l, ys_l, color=LOG_COLOR, lw=2.2, zorder=5,
                 label=_format_overlay_label("Log", info_l, rho_l))
    if xs_w is not None:
        ax.plot(xs_w, ys_w, color=WILD_COLOR, lw=2.2, zorder=5,
                 label=_format_overlay_label("Wild", info_w, rho_w))

    ax.axhline(0, color="grey", lw=0.6, ls="--", alpha=0.5, zorder=2)
    ax.set_xlim(lo, hi)

    cluster = _feature_cluster(feat)
    ax.set_title(feat, fontsize=title_fontsize,
                  color=CLUSTER_COLORS.get(cluster, "black"))
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=legend_fontsize, loc="best", framealpha=0.85,
              handlelength=1.2, handletextpad=0.4)

    rho_diff = (rho_w - rho_l) if (not np.isnan(rho_l) and not np.isnan(rho_w)) else np.nan
    main_rho_log  = info_l["main_rho"] if info_l else np.nan
    main_rho_wild = info_w["main_rho"] if info_w else np.nan
    main_rho_diff = ((main_rho_wild - main_rho_log)
                       if (not np.isnan(main_rho_log) and not np.isnan(main_rho_wild))
                       else np.nan)

    return dict(
        feature=feat, cluster=cluster,
        rho_log=rho_l, rho_wild=rho_w, rho_diff=rho_diff,
        main_rho_log=main_rho_log, main_rho_wild=main_rho_wild,
        main_rho_diff=main_rho_diff,
        shape_log=(info_l["shape"] if info_l else ""),
        shape_wild=(info_w["shape"] if info_w else ""),
        effective_sign_log=(info_l["effective_sign"] if info_l else "~"),
        effective_sign_wild=(info_w["effective_sign"] if info_w else "~"),
        segments_log=(info_l["segment_rhos_str"] if info_l else ""),
        segments_wild=(info_w["segment_rhos_str"] if info_w else ""),
        n_log=int(np.isfinite(x_log).sum()),
        n_wild=int(np.isfinite(x_wi).sum()),
    )


def plot_overlay_all_features(res_log, res_wild, out_dir, lowess_frac=0.4,
                                zone_tag=""):
    os.makedirs(out_dir, exist_ok=True)
    feats = [f for f in res_log["feature_cols"] if f in res_wild["feature_cols"]]
    print(f"[Stage 9.1] Overlay ALL — {len(feats)} features, 4×6 grid [{zone_tag}]")

    mean_abs_log  = np.abs(res_log["shap_vals"]).mean(axis=0)
    mean_abs_wild = np.abs(res_wild["shap_vals"]).mean(axis=0)
    combined_imp = {
        f: mean_abs_log[res_log["feature_cols"].index(f)]
           + mean_abs_wild[res_wild["feature_cols"].index(f)]
        for f in feats
    }
    feats_sorted = sorted(feats, key=lambda x: -combined_imp[x])

    nrow, ncol = 4, 6
    fig, axes = plt.subplots(nrow, ncol, figsize=(22, 14), dpi=120)
    axes = axes.ravel()

    stats_rows = []
    for i, feat in enumerate(feats_sorted):
        info = _draw_overlay_ax(axes[i], feat, res_log, res_wild, lowess_frac=lowess_frac)
        if info is not None:
            stats_rows.append(info)
    for j in range(len(feats_sorted), nrow * ncol):
        axes[j].set_visible(False)

    suffix = f" — {zone_tag}" if zone_tag else ""
    fig.suptitle(f"Logging vs Wildfire — SHAP Dependence Overlay [v4.5.11.3]{suffix}",
                  fontsize=13, y=0.995)
    fig.supxlabel("Feature value", fontsize=11)
    fig.supylabel("SHAP value (log-odds contribution)", fontsize=11)
    fig.tight_layout(rect=[0.02, 0.02, 1.0, 0.98])

    out_fig = os.path.join(out_dir, "dirC_logvwf_dependence_overlay_ALL.png")
    fig.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ saved: {out_fig}")

    stats_df = pd.DataFrame(stats_rows)
    stats_df["combined_importance"] = stats_df["feature"].map(combined_imp)
    stats_df = stats_df.sort_values("combined_importance", ascending=False)
    out_csv = os.path.join(out_dir, "logging_vs_wildfire_lowess_stats.csv")
    stats_df.to_csv(out_csv, index=False)
    return stats_df


def plot_overlay_by_cluster(res_log, res_wild, out_dir, lowess_frac=0.4,
                              zone_tag=""):
    os.makedirs(out_dir, exist_ok=True)
    feats_all = [f for f in res_log["feature_cols"] if f in res_wild["feature_cols"]]

    cluster_feats = {}
    for c in FEATURE_CLUSTERS:
        cluster_feats[c] = [f for f in FEATURE_CLUSTERS[c] if f in feats_all]
    cluster_feats = {c: fs for c, fs in cluster_feats.items() if fs}

    nrow = len(cluster_feats)
    ncol = max(len(fs) for fs in cluster_feats.values())
    print(f"[Stage 9.2] Overlay BY CLUSTER — {nrow} rows × up to {ncol} cols [{zone_tag}]")

    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.3 * nrow), dpi=120)
    if nrow == 1:
        axes = axes[None, :]

    for r, (cluster, feats) in enumerate(cluster_feats.items()):
        for c in range(ncol):
            ax = axes[r, c]
            if c < len(feats):
                _draw_overlay_ax(ax, feats[c], res_log, res_wild, lowess_frac=lowess_frac)
            else:
                ax.set_visible(False)
        axes[r, 0].set_ylabel(
            f"{cluster}\nSHAP",
            fontsize=11, color=CLUSTER_COLORS.get(cluster, "black"),
            fontweight="bold",
        )

    suffix = f" — {zone_tag}" if zone_tag else ""
    fig.suptitle(f"Logging vs Wildfire — SHAP Dependence by Feature Cluster{suffix}",
                  fontsize=14, y=0.995)
    fig.tight_layout(rect=[0.02, 0.02, 1.0, 0.97])

    out_fig = os.path.join(out_dir, "dirC_logvwf_dependence_overlay_by_cluster.png")
    fig.savefig(out_fig, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ saved: {out_fig}")


def plot_highlight_triptych(res_log, res_wild, out_dir, highlights=None,
                              lowess_frac=0.35, save_pdf=True, zone_tag=""):
    highlights = highlights or HIGHLIGHT_DEFAULTS
    os.makedirs(out_dir, exist_ok=True)
    n = len(highlights)
    print(f"[Stage 9.3] Highlight triptych — {n} money-shot features [{zone_tag}]")

    fig, axes = plt.subplots(1, n, figsize=(5.8 * n, 5.6), dpi=150)
    if n == 1:
        axes = [axes]

    for ax, meta in zip(axes, highlights):
        feat = meta["feat"]
        fcols_log, fcols_wild = res_log["feature_cols"], res_wild["feature_cols"]
        if feat not in fcols_log or feat not in fcols_wild:
            ax.text(0.5, 0.5, f"{feat}\nnot in both models",
                     ha="center", va="center", transform=ax.transAxes, fontsize=11)
            ax.set_axis_off()
            continue

        i_log, i_wild = fcols_log.index(feat), fcols_wild.index(feat)
        x_log = res_log["X_shap"][feat].values
        y_log = res_log["shap_vals"][:, i_log]
        x_wi  = res_wild["X_shap"][feat].values
        y_wi  = res_wild["shap_vals"][:, i_wild]

        lo, hi = _common_xrange(x_log, x_wi)
        x_all_fin = np.concatenate([x_log[np.isfinite(x_log)],
                                      x_wi[np.isfinite(x_wi)]])
        p10, p90 = np.percentile(x_all_fin, [10, 90])

        ax.scatter(x_log, y_log, s=4, alpha=0.06, color=LOG_COLOR, rasterized=True, zorder=1)
        ax.scatter(x_wi, y_wi, s=4, alpha=0.06, color=WILD_COLOR, rasterized=True, zorder=1)
        ax.axvspan(p10, p90, color="grey", alpha=0.05, zorder=0)

        xs_l, ys_l, rho_l = _lowess_curve(x_log, y_log, frac=lowess_frac, n_points=200)
        xs_w, ys_w, rho_w = _lowess_curve(x_wi,  y_wi,  frac=lowess_frac, n_points=200)

        info_l = _get_dir_info(res_log.get("imp_full"),  feat)
        info_w = _get_dir_info(res_wild.get("imp_full"), feat)

        def _triptych_label(prefix, info, local_rho):
            if info is not None:
                sym = info["effective_sign"]
                sh = info["shape"]
                mrho = info["main_rho"]
                mrho_txt = f"{mrho:+.2f}" if not np.isnan(mrho) else "NA"
                shape_short = {
                    "mono_up": "mono↑", "mono_down": "mono↓",
                    "L_shape": "L",
                    "inverted_U": "∩U", "U_shape": "∪U",
                    "noisy": "noise", "insufficient": "n/a",
                }.get(sh, sh)
                return f"{prefix:<8s} {sym} {shape_short}   ρ_main = {mrho_txt}"
            else:
                rho_txt = f"{local_rho:+.2f}" if not np.isnan(local_rho) else "NA"
                return f"{prefix:<8s} {_direction_marker(local_rho)}  ρ = {rho_txt}"

        if xs_l is not None:
            ax.plot(xs_l, ys_l, color=LOG_COLOR, lw=3.0, zorder=5,
                     label=_triptych_label("Logging", info_l, rho_l))
        if xs_w is not None:
            ax.plot(xs_w, ys_w, color=WILD_COLOR, lw=3.0, zorder=5,
                     label=_triptych_label("Wildfire", info_w, rho_w))

        ax.axhline(0, color="grey", lw=0.8, ls="--", alpha=0.6, zorder=2)
        ax.set_xlim(lo, hi)

        xlabel = meta["nice_name"]
        if meta.get("unit") and meta["unit"] != "—":
            xlabel += f"  [{meta['unit']}]"
        ax.set_xlabel(xlabel, fontsize=11.5)
        ax.set_ylabel("SHAP value (log-odds)", fontsize=11.5)
        ax.tick_params(labelsize=10)
        ax.legend(fontsize=10.5, loc="best", framealpha=0.92, frameon=True, edgecolor="grey")
        ax.grid(True, ls=":", alpha=0.35, zorder=0)
        ax.set_title(meta["interpretation"], fontsize=10.8, pad=10, color="#2b2b2b", loc="center")

        delta_lines = []
        if not np.isnan(rho_l) and not np.isnan(rho_w):
            delta_lines.append(f"Δρ_loc  = {(rho_w - rho_l):+.2f}")
        if (info_l is not None and info_w is not None
                and not np.isnan(info_l["main_rho"])
                and not np.isnan(info_w["main_rho"])):
            delta_lines.append(f"Δρ_main = {(info_w['main_rho'] - info_l['main_rho']):+.2f}")
        if delta_lines:
            ax.text(0.97, 0.04, "\n".join(delta_lines),
                     transform=ax.transAxes, ha="right", va="bottom",
                     fontsize=10, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.35",
                                 fc="white", ec="#444444", lw=0.8, alpha=0.92))

        if meta.get("panel_label"):
            ax.text(-0.12, 1.06, meta["panel_label"],
                     transform=ax.transAxes, ha="left", va="bottom",
                     fontsize=16, fontweight="bold", color="black")

    suffix = f"  ({zone_tag})" if zone_tag else ""
    fig.suptitle(f"Counter-directional responses to climate-vegetation gradients{suffix}",
                  fontsize=14, y=1.03, fontweight="semibold")
    fig.tight_layout()

    out_png = os.path.join(out_dir, "dirC_logvwf_highlight_triptych.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    if save_pdf:
        fig.savefig(out_png.replace(".png", ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ saved: {out_png}" + ("  (+ .pdf)" if save_pdf else ""))
    return out_png


# =============================================================================
# STAGE 10: 空间 SHAP 地图
# =============================================================================

def _make_diverging_bins(values, n_bins=5, outlier_q=0.98):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.linspace(-1, 1, n_bins + 1)
    vmax = np.quantile(np.abs(v), outlier_q)
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = float(np.max(np.abs(v)) or 1.0)
    return np.linspace(-vmax, vmax, n_bins + 1)


def _make_size_bins(values, n_bins=3, method="quantile"):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.linspace(0, 1, n_bins + 1)
    if method == "quantile":
        edges = np.quantile(v, np.linspace(0, 1, n_bins + 1))
        edges = np.unique(edges)
        if len(edges) < n_bins + 1:
            edges = np.linspace(v.min(), v.max(), n_bins + 1)
        return edges
    return np.linspace(v.min(), v.max(), n_bins + 1)


def _fmt_range(lo, hi):
    def _f(x):
        if abs(x) >= 1000: return f"{x:,.0f}"
        if abs(x) >= 10:   return f"{x:.1f}"
        if abs(x) >= 1:    return f"{x:.2f}"
        return f"{x:.3f}"
    return f"{_f(lo)} ~ {_f(hi)}"


def _fmt_shap_range(lo, hi):
    return f"{lo:+.3f} ~ {hi:+.3f}"


# ── shapefile 加载与缓存 ──
_CHINA_SHP_CACHE = {
    "province":        None,
    "nine_dash":       None,
    "national_border": None,
    "loaded":          False,
    "n_province_geom": 0,
}


def _read_shp_crs(shp_path):
    if not shp_path:
        return None
    prj_path = os.path.splitext(shp_path)[0] + ".prj"
    if not os.path.exists(prj_path):
        return None
    try:
        import pyproj
        with open(prj_path, "r", encoding="utf-8", errors="ignore") as f:
            prj_wkt = f.read().strip()
        if not prj_wkt:
            return None
        return pyproj.CRS.from_wkt(prj_wkt)
    except Exception as e:
        print(f"    ⚠ .prj 解析失败 ({type(e).__name__}): {prj_path}\n       {e}")
        return None


def _reproject_geoms_to_wgs84(geoms, src_crs, verbose=True):
    if src_crs is None:
        return geoms, False
    try:
        import pyproj
        from shapely.ops import transform as shp_transform
        wgs84 = pyproj.CRS.from_epsg(4326)
        if src_crs.equals(wgs84):
            return geoms, False
        transformer = pyproj.Transformer.from_crs(src_crs, wgs84, always_xy=True)
        reproj = [shp_transform(transformer.transform, g) for g in geoms]
        if verbose:
            try:
                src_name = src_crs.name
            except Exception:
                src_name = str(src_crs)[:60]
            print(f"    📍 shp 非 WGS84 ({src_name}) — 已自动重投影到 WGS84")
        return reproj, True
    except Exception as e:
        print(f"    ⚠ 重投影失败 ({type(e).__name__}): {e}")
        print(f"       将按原始坐标加载 — 地图上可能看不到边界线!")
        return geoms, False


def _load_shp_as_feature(shp_path, edgecolor="black", linewidth=0.5,
                          alpha=1.0, facecolor="none", linestyle="-"):
    if not HAS_CARTOPY:
        return None
    if not shp_path:
        return None
    if not os.path.exists(shp_path):
        return None
    try:
        from cartopy.io.shapereader import Reader
        from cartopy.feature import ShapelyFeature

        reader = Reader(shp_path)
        geoms = list(reader.geometries())
        if len(geoms) == 0:
            return None

        src_crs = _read_shp_crs(shp_path)
        geoms, was_reprojected = _reproject_geoms_to_wgs84(geoms, src_crs, verbose=True)

        feat = ShapelyFeature(
            geoms, ccrs.PlateCarree(),
            edgecolor=edgecolor, facecolor=facecolor,
            linewidth=linewidth, alpha=alpha, linestyle=linestyle,
        )
        return feat, len(geoms)
    except Exception as e:
        print(f"    ⚠ 读取 shp 失败 ({type(e).__name__}): {shp_path}\n       {e}")
        return None


def _load_china_shapefiles(verbose=False):
    global _CHINA_SHP_CACHE
    if _CHINA_SHP_CACHE["loaded"]:
        return (_CHINA_SHP_CACHE["province"],
                 _CHINA_SHP_CACHE["nine_dash"],
                 _CHINA_SHP_CACHE["national_border"])

    province_res = _load_shp_as_feature(
        CHINA_SHP_PATH,
        edgecolor=CHINA_PROVINCE_LINE_COLOR,
        linewidth=CHINA_PROVINCE_LINE_WIDTH_MAP,
        alpha=CHINA_PROVINCE_LINE_ALPHA,
    )
    if province_res is not None:
        _CHINA_SHP_CACHE["province"], n_prov = province_res
        _CHINA_SHP_CACHE["n_province_geom"] = n_prov
        if verbose:
            print(f"    ✓ 已加载本地省面 shp: {n_prov} 个多边形")
            print(f"      路径: {CHINA_SHP_PATH}")
    else:
        if verbose and CHINA_SHP_PATH:
            print(f"    ⚠ 本地省面 shp 加载失败或未找到:\n       {CHINA_SHP_PATH}")

    nine_res = _load_shp_as_feature(
        CHINA_NINE_DASH_SHP_PATH,
        edgecolor=CHINA_NINE_DASH_LINE_COLOR,
        linewidth=CHINA_NINE_DASH_LINEWIDTH_MAP,
        facecolor="none",
    )
    if nine_res is not None:
        _CHINA_SHP_CACHE["nine_dash"], n_nine = nine_res
        if verbose:
            print(f"    ✓ 已加载九段线 shp: {n_nine} 条")

    border_res = _load_shp_as_feature(
        CHINA_NATIONAL_BORDER_SHP_PATH,
        edgecolor=CHINA_PROVINCE_LINE_COLOR,
        linewidth=CHINA_NATIONAL_BORDER_LINEWIDTH,
    )
    if border_res is not None:
        _CHINA_SHP_CACHE["national_border"], n_brd = border_res
        if verbose:
            print(f"    ✓ 已加载国界线 shp: {n_brd} 条")

    _CHINA_SHP_CACHE["loaded"] = True
    return (_CHINA_SHP_CACHE["province"],
             _CHINA_SHP_CACHE["nine_dash"],
             _CHINA_SHP_CACHE["national_border"])


def _add_china_basemap(ax, extent, proj, show_provinces=True):
    if not HAS_CARTOPY:
        ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:])
        ax.set_aspect("equal")
        return

    china_feat, nine_feat, border_feat = _load_china_shapefiles()

    if china_feat is not None:
        ax.add_feature(china_feat, zorder=3)
        if border_feat is not None:
            ax.add_feature(border_feat, zorder=4)
        if nine_feat is not None:
            ax.add_feature(nine_feat, zorder=4)
        ax.set_extent(extent, crs=proj)
        return

    if CHINA_SHP_FALLBACK_TO_NATURALEARTH:
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"),
                        linewidth=CHINA_NATIONAL_BORDER_LINEWIDTH,
                        edgecolor="black", zorder=3)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"),
                        linewidth=CHINA_NATIONAL_BORDER_LINEWIDTH,
                        edgecolor="black", zorder=3)
        if show_provinces:
            states = cfeature.NaturalEarthFeature(
                category="cultural",
                name="admin_1_states_provinces_lines",
                scale="50m",
                facecolor="none",
                edgecolor="black",
            )
            ax.add_feature(states, linewidth=CHINA_PROVINCE_LINE_WIDTH_MAP,
                            alpha=CHINA_PROVINCE_LINE_ALPHA, zorder=3)
    ax.set_extent(extent, crs=proj)


def plot_shap_spatial_map_commercial_style(
    lon, lat, feat_values, shap_values,
    feature_name, driver_name, out_path,
    feature_nice_name=None,
    feature_unit="—",
    driver_cn=None,
    n_shap_bins=5, n_size_bins=3,
    figsize=(11.5, 10.5),
    extent=None,
    title=None,
    outlier_q=0.98,
    show_provinces=True,
    zone_tag="",
):
    _apply_nature_rcparams()

    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    fv  = np.asarray(feat_values, dtype=float)
    sv  = np.asarray(shap_values, dtype=float)

    mask = (np.isfinite(lon) & np.isfinite(lat)
            & np.isfinite(fv) & np.isfinite(sv))
    lon, lat, fv, sv = lon[mask], lat[mask], fv[mask], sv[mask]
    if len(lon) < 10:
        print(f"  ⚠ {feature_name}: 有效点不足 ({len(lon)} 个), 跳过")
        return None

    shap_edges = _make_diverging_bins(sv, n_bins=n_shap_bins, outlier_q=outlier_q)
    size_edges = _make_size_bins(fv, n_bins=n_size_bins, method="quantile")

    color_idx = np.clip(np.digitize(sv, shap_edges[1:-1]), 0, n_shap_bins - 1)
    size_idx  = np.clip(np.digitize(fv, size_edges[1:-1]), 0, n_size_bins - 1)
    colors = np.array([SHAP_SPATIAL_COLORS[i] for i in color_idx])
    sizes  = np.array([SIZE_LEVELS[i] for i in size_idx])

    idx_max_pos = int(np.argmax(sv))
    idx_max_neg = int(np.argmin(sv))
    draw_order = np.argsort(sizes)

    if extent is None:
        if MAP_USE_FIXED_EXTENT:
            extent = MAP_EXTENT_CHINA
        else:
            extent = (float(lon.min() - 1), float(lon.max() + 1),
                       float(lat.min() - 1), float(lat.max() + 1))

    if HAS_CARTOPY:
        proj = ccrs.PlateCarree()
        fig = plt.figure(figsize=figsize)
        ax = plt.axes(projection=proj)
        _add_china_basemap(ax, extent, proj, show_provinces)
        transform_kw = dict(transform=proj)
    else:
        fig, ax = plt.subplots(figsize=figsize)
        _add_china_basemap(ax, extent, None)
        transform_kw = {}

    ax.scatter(lon[draw_order], lat[draw_order],
                s=sizes[draw_order], c=colors[draw_order],
                edgecolors="white", linewidths=0.4, alpha=0.85,
                zorder=5, **transform_kw)

    ax.scatter(lon[idx_max_pos], lat[idx_max_pos],
                marker="*", s=STAR_SIZE, color=STAR_POS_COLOR,
                edgecolors="black", linewidths=1.8, zorder=20, **transform_kw)
    ax.scatter(lon[idx_max_neg], lat[idx_max_neg],
                marker="*", s=STAR_SIZE, color=STAR_NEG_COLOR,
                edgecolors="black", linewidths=1.8, zorder=20, **transform_kw)

    lon_ticks = np.arange(
        np.ceil(extent[0] / MAP_LON_TICK_STEP) * MAP_LON_TICK_STEP,
        extent[1] + 0.001, MAP_LON_TICK_STEP
    )
    lat_ticks = np.arange(
        np.ceil(extent[2] / MAP_LAT_TICK_STEP) * MAP_LAT_TICK_STEP,
        extent[3] + 0.001, MAP_LAT_TICK_STEP
    )
    if HAS_CARTOPY:
        ax.set_xticks(lon_ticks, crs=proj)
        ax.set_yticks(lat_ticks, crs=proj)
        from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
        ax.xaxis.set_major_formatter(LongitudeFormatter())
        ax.yaxis.set_major_formatter(LatitudeFormatter())
    else:
        ax.set_xticks(lon_ticks)
        ax.set_yticks(lat_ticks)

    if MAP_SHOW_GRIDLINES:
        ax.grid(
            True,
            color=MAP_GRIDLINE_COLOR,
            alpha=MAP_GRIDLINE_ALPHA,
            linewidth=MAP_GRIDLINE_LINEWIDTH,
            linestyle=MAP_GRIDLINE_LINESTYLE,
            zorder=1,
        )

    for spine in ax.spines.values():
        spine.set_linewidth(MAP_SPINE_LINEWIDTH)
        spine.set_edgecolor("black")
        spine.set_visible(True)

    driver_show = _get_driver_display_name(driver_name)
    if zone_tag:
        driver_show = f"{driver_show} [{zone_tag}]"
    feat_show = feature_nice_name or feature_name

    ax.set_title(
        title or f"{feat_show}  →  {driver_show}",
        fontsize=NATURE_TITLE_FONTSIZE,
        fontweight=NATURE_TITLE_FONTWEIGHT,
        pad=NATURE_TITLE_PAD,
    )
    ax.set_xlabel("Longitude", fontsize=NATURE_AXIS_LABEL_FONTSIZE, labelpad=4)
    ax.set_ylabel("Latitude",  fontsize=NATURE_AXIS_LABEL_FONTSIZE, labelpad=4)
    ax.tick_params(axis="both", labelsize=NATURE_TICK_LABEL_FONTSIZE,
                    length=5, width=MAP_SPINE_LINEWIDTH * 0.6, direction="out",
                    color="black")

    size_title = feat_show + (f"  ({feature_unit})"
                                if feature_unit and feature_unit != "—" else "")
    size_handles = [
        plt.scatter([], [], s=SIZE_LEVELS[i], color="#555555",
                    edgecolors="white", alpha=0.9,
                    label=_fmt_range(size_edges[i], size_edges[i + 1]))
        for i in range(n_size_bins)
    ]
    leg_size = ax.legend(
        handles=size_handles, title=size_title,
        loc=LEGEND_SIZE_LOC,
        bbox_to_anchor=LEGEND_SIZE_BBOX_ANCHOR,
        fontsize=NATURE_LEGEND_LABEL_FONTSIZE,
        title_fontsize=NATURE_LEGEND_TITLE_FONTSIZE,
        frameon=True, framealpha=NATURE_LEGEND_FRAMEALPHA,
        edgecolor=NATURE_LEGEND_EDGECOLOR,
        labelspacing=LEGEND_LABELSPACING,
        borderpad=LEGEND_BORDERPAD,
    )
    ax.add_artist(leg_size)

    shap_handles = [
        plt.scatter([], [], s=90, color=SHAP_SPATIAL_COLORS[i],
                    edgecolors="white", alpha=0.95,
                    label=_fmt_shap_range(shap_edges[i], shap_edges[i + 1]))
        for i in range(n_shap_bins)
    ]
    shap_handles += [
        plt.Line2D([0], [0], marker="*", color="w",
                    markerfacecolor=STAR_POS_COLOR, markersize=15,
                    markeredgecolor="black", markeredgewidth=1.3,
                    label="Max positive SHAP"),
        plt.Line2D([0], [0], marker="*", color="w",
                    markerfacecolor=STAR_NEG_COLOR, markersize=15,
                    markeredgecolor="black", markeredgewidth=1.3,
                    label="Max negative SHAP"),
    ]
    shap_legend_title = f"SHAP value (log-odds on {driver_show})"
    ax.legend(
        handles=shap_handles, title=shap_legend_title,
        loc=LEGEND_SHAP_LOC,
        bbox_to_anchor=LEGEND_SHAP_BBOX_ANCHOR,
        fontsize=NATURE_LEGEND_LABEL_FONTSIZE,
        title_fontsize=NATURE_LEGEND_TITLE_FONTSIZE,
        frameon=True, framealpha=NATURE_LEGEND_FRAMEALPHA,
        edgecolor=NATURE_LEGEND_EDGECOLOR,
        borderpad=LEGEND_BORDERPAD,
    )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return dict(
        feature=feature_name,
        n_plotted=int(len(lon)),
        idx_max_pos=idx_max_pos, idx_max_neg=idx_max_neg,
        lon_max_pos=float(lon[idx_max_pos]), lat_max_pos=float(lat[idx_max_pos]),
        lon_max_neg=float(lon[idx_max_neg]), lat_max_neg=float(lat[idx_max_neg]),
        shap_max_pos=float(sv[idx_max_pos]), shap_max_neg=float(sv[idx_max_neg]),
        fv_max_pos=float(fv[idx_max_pos]), fv_max_neg=float(fv[idx_max_neg]),
    )


def plot_shap_spatial_maps_all_features(
    results_driver, driver_name, out_dir,
    feature_whitelist=None,
    excluded_features=None,
    fixed_effect_cols=tuple(FIXED_EFFECT_COLS),
    driver_cn_map=None,
    zone_tag="",
):
    required = ["imp_full", "shap_vals", "X_shap", "feature_cols",
                 "lon_shap", "lat_shap"]
    missing = [k for k in required if k not in results_driver]
    if missing:
        raise KeyError(
            f"results_driver 缺少 {missing} — 确保 final_model_and_analysis "
            f"已按 v4.5.4+ 的方式保存 lon_shap / lat_shap"
        )

    excluded = set(excluded_features or []) | set(fixed_effect_cols)
    whitelist = list(feature_whitelist) if feature_whitelist else list(PIXEL_FEATURE_WHITELIST)
    feats_to_plot = [f for f in whitelist
                      if f in results_driver["feature_cols"] and f not in excluded]

    print(f"\n  [Stage 10] {driver_name} [{zone_tag}] 空间 SHAP 图 — "
          f"共 {len(feats_to_plot)} 个特征")

    sub = os.path.join(out_dir, f"{driver_name.lower()}_spatial_shap")
    os.makedirs(sub, exist_ok=True)

    driver_cn_map = driver_cn_map or {
        "Logging":  "采伐 (Logging)",
        "Wildfire": "野火 (Wildfire)",
    }
    driver_cn = driver_cn_map.get(driver_name, driver_name)

    lon_shap  = results_driver["lon_shap"]
    lat_shap  = results_driver["lat_shap"]
    X_shap    = results_driver["X_shap"]
    shap_vals = results_driver["shap_vals"]
    fcols     = results_driver["feature_cols"]

    extent = None
    meta_rows = []
    for i, feat in enumerate(feats_to_plot, 1):
        i_feat = fcols.index(feat)
        out_path = os.path.join(sub, f"shap_spatial_{driver_name}_{feat}.png")

        print(f"    [{i:>2d}/{len(feats_to_plot)}] {feat}")
        meta = plot_shap_spatial_map_commercial_style(
            lon=lon_shap, lat=lat_shap,
            feat_values=X_shap[feat].values,
            shap_values=shap_vals[:, i_feat],
            feature_name=feat,
            feature_nice_name=FEATURE_NICE_NAMES.get(feat, feat),
            driver_name=driver_name,
            driver_cn=driver_cn,
            feature_unit=FEATURE_UNITS.get(feat, "—"),
            out_path=out_path,
            extent=extent,
            zone_tag=zone_tag,
        )
        if meta is not None:
            meta["driver"] = driver_name
            meta["zone"]   = zone_tag
            meta["path"]   = out_path
            meta_rows.append(meta)

    summary_df = pd.DataFrame(meta_rows)
    summary_csv = os.path.join(sub, f"spatial_shap_summary_{driver_name}.csv")
    if len(summary_df):
        summary_df.to_csv(summary_csv, index=False)
        print(f"    ✓ 汇总表保存: {summary_csv}")

    return summary_df


# =============================================================================
# PA 内 vs PA 外 跨 zone 对比图 + 4 模型汇总 CSV
# =============================================================================

def plot_pa_inside_vs_outside_comparison(imp_inside, imp_outside, driver_name,
                                          out_path, top_n=20):
    """单个 driver 在 InsidePA vs OutsidePA 的因子重要性对比图."""
    if imp_inside is None and imp_outside is None:
        print(f"  ⚠ {driver_name}: PA 内外 imp_df 都缺失, 跳过对比图")
        return
    if imp_inside is None or imp_outside is None:
        print(f"  ⚠ {driver_name}: PA 内外 imp_df 缺一, 跳过对比图")
        return

    si_in  = imp_inside.set_index("feature")
    si_out = imp_outside.set_index("feature")

    union = list(set(si_in.index) | set(si_out.index))
    df_cmp = pd.DataFrame({
        "feature": union,
        "in_abs":  [si_in.loc[f,  "shap_abs_mean"] if f in si_in.index  else 0.0 for f in union],
        "in_rho":  [si_in.loc[f,  "main_rho"]      if f in si_in.index  else np.nan for f in union],
        "in_sym":  [si_in.loc[f,  "effective_sign"] if f in si_in.index else "~" for f in union],
        "out_abs": [si_out.loc[f, "shap_abs_mean"] if f in si_out.index else 0.0 for f in union],
        "out_rho": [si_out.loc[f, "main_rho"]      if f in si_out.index else np.nan for f in union],
        "out_sym": [si_out.loc[f, "effective_sign"] if f in si_out.index else "~" for f in union],
    })
    df_cmp["max_val"] = df_cmp[["in_abs", "out_abs"]].max(axis=1)
    df_cmp = (df_cmp.sort_values("max_val", ascending=False)
                     .head(top_n).reset_index(drop=True))

    fig, axes = plt.subplots(1, 2, figsize=(20, 10), sharey=True)
    fig.suptitle(
        f"{driver_name} — Inside PA vs Outside PA  [v4.5.11.3]\n"
        f"Driver mechanism shift induced by protection status",
        fontsize=13, y=1.02, fontweight="bold",
    )

    panels = [
        ("InsidePA",  "in_abs",  "in_sym",  "in_rho"),
        ("OutsidePA", "out_abs", "out_sym", "out_rho"),
    ]

    for ax, (zone_lbl, abs_col, sym_col, rho_col) in zip(axes, panels):
        zone_color = ZONE_VIZ[zone_lbl]["color"]
        bars = ax.barh(df_cmp["feature"][::-1], df_cmp[abs_col][::-1],
                        color=zone_color, alpha=0.85)
        if df_cmp[abs_col].max() == 0:
            ax.text(0.5, 0.5, f"No data for {zone_lbl}",
                     ha="center", va="center", transform=ax.transAxes,
                     fontsize=14, color="grey")
            ax.set_title(f"{ZONE_VIZ[zone_lbl]['label']}", fontsize=11, fontweight="bold")
            continue
        x_off = df_cmp[abs_col].max() * 0.015

        for bar, (_, row) in zip(bars, df_cmp[::-1].iterrows()):
            sym = row[sym_col]; rho = row[rho_col]
            rho_str = f"{rho:+.2f}" if not np.isnan(rho) else "NA"
            ax.text(bar.get_width() + x_off,
                     bar.get_y() + bar.get_height() / 2,
                     f"{_symbol_label(sym)} (ρ={rho_str})",
                     va="center", fontsize=9,
                     color=_symbol_color(sym), fontweight="bold")

        ax.set_xlim(0, df_cmp[abs_col].max() * 1.25)
        ax.set_xlabel("Mean |SHAP value|", fontsize=10)
        ax.set_title(f"{ZONE_VIZ[zone_lbl]['label']}",
                      fontsize=11, fontweight="bold",
                      color=zone_color)
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    fig.legend(handles=[
        mpatches.Patch(color=DIR_COLOR_UP,    label="▲ Monotonic positive"),
        mpatches.Patch(color=DIR_COLOR_DN,    label="▼ Monotonic negative"),
        mpatches.Patch(color=DIR_COLOR_L,     label="L Threshold attenuation"),
        mpatches.Patch(color=DIR_COLOR_INV_U, label="∩ Inverted-U"),
        mpatches.Patch(color=DIR_COLOR_U,     label="∪ U-shape"),
        mpatches.Patch(color=DIR_COLOR_FLAT,  label="~ Non-monotonic"),
    ], loc="lower center", ncol=6, fontsize=10, bbox_to_anchor=(0.5, -0.03))

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"  ✓ saved: {out_path}")


def build_4model_summary(results_by_zone_driver, out_path, top_n=SUMMARY_TOP_N):
    """把 (zone × driver) 模型的 Top-N 因子汇成一张总表."""
    rows = []
    for (zone_name, driver_name), res in results_by_zone_driver.items():
        if res is None:
            continue
        imp = res.get("global")
        if imp is None or len(imp) == 0:
            continue
        top = imp.head(top_n).copy().reset_index(drop=True)
        top["rank"]  = top.index + 1
        top["model"] = f"{zone_name}-{driver_name}"
        top["zone"]  = zone_name
        top["driver"] = driver_name
        rows.append(top[[
            "rank", "model", "zone", "driver", "feature",
            "shap_abs_mean", "shap_mean", "main_rho",
            "effective_sign", "shape", "segment_rhos_str",
        ]])

    if not rows:
        print(f"  ⚠ build_4model_summary: 没有任何模型结果, 跳过")
        return None

    summary = pd.concat(rows, ignore_index=True)

    pivot_rank = summary.pivot_table(
        index="feature", columns="model", values="rank", aggfunc="first"
    )
    pivot_imp = summary.pivot_table(
        index="feature", columns="model", values="shap_abs_mean", aggfunc="first"
    )
    pivot_sign = summary.pivot_table(
        index="feature", columns="model", values="effective_sign", aggfunc="first"
    )

    pivot_rank["n_models_appear"] = pivot_rank.notna().sum(axis=1)
    pivot_rank["mean_imp_across_models"] = pivot_imp.mean(axis=1)
    pivot_rank = pivot_rank.sort_values(
        by=["n_models_appear", "mean_imp_across_models"],
        ascending=[False, False],
    )

    summary.to_csv(out_path, index=False)
    print(f"  ✓ 4-model summary 长表保存: {out_path}")

    wide_path = out_path.replace(".csv", "_wide_rank.csv")
    pivot_rank.to_csv(wide_path)
    print(f"  ✓ 4-model rank 宽表保存: {wide_path}")

    sign_path = out_path.replace(".csv", "_wide_sign.csv")
    pivot_sign.to_csv(sign_path)
    print(f"  ✓ 4-model sign 宽表保存: {sign_path}")

    return summary


def build_zone_metrics_table(results_by_zone_driver, out_path):
    """汇总所有 zone × driver 模型的 AUC / AP."""
    rows = []
    for (zone_name, driver_name), res in results_by_zone_driver.items():
        if res is None:
            continue
        rows.append({
            "zone":           zone_name,
            "driver":         driver_name,
            "model":          f"{zone_name}-{driver_name}",
            "auc":            res.get("auc", np.nan),
            "ap":             res.get("ap",  np.nan),
            "n_samples_shap": (len(res["X_shap"])
                                if "X_shap" in res else np.nan),
        })
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)
    print(f"  ✓ zone × driver 性能指标表保存: {out_path}")
    return df


# =============================================================================
# MAIN — v4.5.11.3: zone × driver 双重循环, 协变量从共享配置导入, MD5哈希种子
# =============================================================================

def main():
    make_dirs(OUT_DIR)
    print(f"\n  Output dir : {OUT_DIR}")
    print(f"  Version    : v4.5.11.3 "
          f"(covariates_config v{COV_CFG_VERSION}, "
          f"{len(PIXEL_FEATURE_WHITELIST)} pixel features)")
    print(f"    [v4.5.11.3] 引入 hashlib.md5 彻底消除 Python 会话级随机性")
    print(f"    [v4.5.11.3] 维持 GPU 直方图加速 (device='cuda')")
    print(f"    [v4.5.11.2] 协变量从 covariates_config.py 统一导入")
    print(f"    [v4.5.11.2] 永久剔除 pa_dist_km_vec (内生变量)")
    print(f"    [v4.5.11.1] 适配情况 A: zone_id == 1 是 PA 内, 2..13 是 PA 外距离环")
    print(f"  Language   : MAP_LABEL_LANGUAGE = '{MAP_LABEL_LANGUAGE}'")
    print(f"  Font       : {NATURE_FONT_FAMILY}")
    print(f"  shp 路径   : {CHINA_SHP_PATH}")
    print(f"  ZONES      : {[z[0] for z in ZONES_TO_RUN]}")
    print(f"  ZONE_INSIDE_PA   : {ZONE_INSIDE_PA}")
    print(f"  ZONE_OUTSIDE_PA  : {ZONE_OUTSIDE_PA}")
    print(f"  RUN_CV_PER_ZONE  : {RUN_CV_PER_ZONE}")
    print(f"  MIN_POS_PER_ZONE : {MIN_POS_PER_ZONE}")

    print(f"\n  Excluded variables (来自 covariates_config):")
    for var, reason in EXCLUDED_VARIABLES.items():
        print(f"    ✗ {var}")
        print(f"        {reason[:90]}...")

    print(f"\n  预加载本地中国行政区划 shp ...")
    _prov, _nine, _brd = _load_china_shapefiles(verbose=True)
    if _prov is None:
        if CHINA_SHP_FALLBACK_TO_NATURALEARTH:
            print(f"    ⚠⚠ 本地 shp 不可用, 将降级到 NaturalEarth (仅调试兜底)")
        else:
            print(f"    ❌ 本地 shp 不可用, 且 FALLBACK_TO_NATURALEARTH=False")

    print(f"\n  特征数 (FE 排除后): {len(PIXEL_FEATURE_WHITELIST)}")
    print(f"  cartopy   : {'已安装 (有省界)' if HAS_CARTOPY else '未安装 (无省界)'}")
    print(f"  Memory    : {mem_mb():.0f} MB")

    df_pixel_full = load_and_aggregate(FEATURE_PARQUET)

    df_pixel_full.to_parquet(
        os.path.join(OUT_DIR, "pixel_level_features.parquet"),
        compression="snappy"
    )

    if ZONE_ID_COL in df_pixel_full.columns:
        zone_counts = df_pixel_full[ZONE_ID_COL].value_counts(dropna=False).sort_index()
        print(f"\n  zone_id 分布 (sorted by id):")
        for zid, cnt in zone_counts.items():
            tag = ""
            if zid in ZONE_INSIDE_PA:
                tag = "  ← PA 内部"
            elif zid in ZONE_OUTSIDE_PA:
                tag = "  ← PA 外部 (距离环)"
            print(f"    zone_id = {zid}: {cnt:,} 像元{tag}")
    else:
        print(f"\n  ⚠⚠ df_pixel 缺少 {ZONE_ID_COL} 列, "
              f"InsidePA / OutsidePA 模型将无法运行")

    # ── 主循环: zone × driver ──
    results_by_zone_driver = {}
    cv_results_all_zone   = {}

    for zone_name, zone_filter in ZONES_TO_RUN:
        print("\n" + "█" * 70)
        print(f"  ZONE: {zone_name}  (filter = {zone_filter})")
        print("█" * 70)

        try:
            df_pixel_zone = filter_pixel_by_zone(
                df_pixel_full, zone_filter, zone_name=zone_name)
        except ValueError as e:
            print(f"  ❌ {zone_name} zone 切片失败: {e}")
            print(f"     跳过此 zone")
            continue

        if len(df_pixel_zone) == 0:
            print(f"  ❌ {zone_name}: 像元数为 0, 跳过此 zone")
            continue

        zone_root = os.path.join(OUT_DIR, zone_name)
        make_dirs(zone_root)

        cv_results_zone = {}

        for driver_name in ["Logging", "Wildfire"]:
            out_sub = os.path.join(zone_root, driver_name.lower())
            make_dirs(out_sub)

            try:
                df_model, n_pos = build_pixel_dataset(
                    df_pixel_zone, driver_name, zone_tag=zone_name)
            except Exception as e:
                print(f"  ❌ {zone_name} × {driver_name} 数据集构建失败: {e}")
                results_by_zone_driver[(zone_name, driver_name)] = None
                continue

            if n_pos < MIN_POS_PER_ZONE:
                print(f"\n  ⚠⚠ SKIP: {zone_name} × {driver_name} 正样本仅 {n_pos:,} "
                      f"(< MIN_POS_PER_ZONE = {MIN_POS_PER_ZONE})")
                results_by_zone_driver[(zone_name, driver_name)] = None
                del df_model
                gc.collect()
                continue

            if RUN_CV_PER_ZONE or zone_name == "All":
                cv_block = cv_block_1deg(df_model, driver_name, out_sub,
                                          zone_tag=zone_name)
                cv_prov  = cv_province_loo(df_model, driver_name, out_sub,
                                            zone_tag=zone_name)
                cv_lat   = cv_latband_ns(df_model, driver_name, out_sub,
                                          zone_tag=zone_name)
                cv_results_zone[driver_name] = {
                    "block": cv_block, "province": cv_prov, "latband": cv_lat,
                }
                if zone_name == "All":
                    cv_results_all_zone[driver_name] = cv_results_zone[driver_name]
            else:
                print(f"\n  [CV] 跳过 {zone_name} × {driver_name} 的 CV "
                      f"(RUN_CV_PER_ZONE={RUN_CV_PER_ZONE})")

            res = final_model_and_analysis(
                df_model, df_pixel_zone, driver_name, out_sub,
                zone_tag=zone_name,
            )
            results_by_zone_driver[(zone_name, driver_name)] = res

            del df_model
            gc.collect()

        # zone 内 cross-driver 对比
        res_log_z  = results_by_zone_driver.get((zone_name, "Logging"))
        res_wild_z = results_by_zone_driver.get((zone_name, "Wildfire"))

        if res_log_z is not None and res_wild_z is not None:
            print_section(f"Stage 8 — Cross-Driver Comparison [{zone_name}]")

            imp_log_z  = res_log_z["global"]
            imp_wild_z = res_wild_z["global"]

            plot_shap_comparison_with_direction(
                imp_log_z, imp_wild_z, zone_root,
                top_n=20, zone_tag=zone_name,
            )
            print(f"  ✅ {zone_name}/dirC_shap_comparison_*.png")

            plot_diagonal_scatter(
                imp_log_z, imp_wild_z, zone_root,
                top_n=25, zone_tag=zone_name,
            )
            print(f"  ✅ {zone_name}/dirC_diagonal_scatter_*.png")

            if zone_name == "All" and len(cv_results_all_zone) >= 2:
                plot_cv_comparison_panel(
                    cv_results_all_zone,
                    os.path.join(zone_root, "dirC_cv_comparison_panel.png"))
                print(f"  ✅ {zone_name}/dirC_cv_comparison_panel.png")

            print_section(f"Stage 9 — Logging vs Wildfire Overlay [{zone_name}]")
            plot_overlay_all_features(res_log_z, res_wild_z, zone_root,
                                       zone_tag=zone_name)
            plot_overlay_by_cluster(res_log_z, res_wild_z, zone_root,
                                     zone_tag=zone_name)
            plot_highlight_triptych(res_log_z, res_wild_z, zone_root,
                                     zone_tag=zone_name)

            print_section(f"Stage 10 — Spatial SHAP Maps [{zone_name}]")
            print(f"  对每个驱动的 {len(PIXEL_FEATURE_WHITELIST)} 个特征逐个绘图")
            for drv in ["Logging", "Wildfire"]:
                res_drv = results_by_zone_driver.get((zone_name, drv))
                if res_drv is None:
                    continue
                plot_shap_spatial_maps_all_features(
                    results_driver=res_drv,
                    driver_name=drv,
                    out_dir=zone_root,
                    zone_tag=zone_name,
                )
        else:
            print(f"\n  ⚠ {zone_name}: cross-driver 对比跳过 "
                  f"(其中至少一个 driver 缺失)")

    # =========================================================================
    # Stage 11: PA inside vs PA outside cross-zone comparison
    # =========================================================================
    print("\n" + "█" * 70)
    print("  Stage 11 (v4.5.11.3): PA inside vs PA outside cross-zone comparison")
    print("█" * 70)

    for driver_name in ["Logging", "Wildfire"]:
        res_in  = results_by_zone_driver.get(("InsidePA",  driver_name))
        res_out = results_by_zone_driver.get(("OutsidePA", driver_name))

        imp_in  = res_in["global"]  if res_in  is not None else None
        imp_out = res_out["global"] if res_out is not None else None

        if imp_in is None and imp_out is None:
            print(f"  ⚠ {driver_name}: PA 内外模型都没有跑出来, 跳过对比")
            continue
        if imp_in is None or imp_out is None:
            missing_zone = "InsidePA" if imp_in is None else "OutsidePA"
            print(f"  ⚠ {driver_name}: {missing_zone} 模型缺失, 跳过对比图")
            continue

        out_path = os.path.join(
            OUT_DIR, f"dirC_PA_inside_vs_outside_{driver_name}.png"
        )
        plot_pa_inside_vs_outside_comparison(
            imp_in, imp_out, driver_name, out_path, top_n=20,
        )

    # =========================================================================
    # Stage 12: 4-model Top-N 汇总 CSV
    # =========================================================================
    print("\n" + "█" * 70)
    print(f"  Stage 12 (v4.5.11.3): {SUMMARY_TOP_N}-row Top-N summary across all models")
    print("█" * 70)

    summary_path = os.path.join(
        OUT_DIR,
        f"shap_importance_summary_{len(results_by_zone_driver)}models_top{SUMMARY_TOP_N}.csv"
    )
    build_4model_summary(results_by_zone_driver, summary_path, top_n=SUMMARY_TOP_N)

    metrics_path = os.path.join(OUT_DIR, "model_metrics_by_zone_driver.csv")
    build_zone_metrics_table(results_by_zone_driver, metrics_path)

    # 记录本次实际使用的协变量, 便于复现
    with open(os.path.join(OUT_DIR, "covariates_used.txt"), "w", encoding="utf-8") as f:
        f.write(f"covariates_config version: {COV_CFG_VERSION}\n")
        f.write(f"ML script version: v4.5.11.3\n")
        f.write(f"n_pixel_features: {len(PIXEL_FEATURE_WHITELIST)}\n")
        f.write(f"n_fixed_effects:  {len(FIXED_EFFECT_COLS)}\n\n")
        f.write("PIXEL_FEATURE_WHITELIST:\n")
        for c in PIXEL_FEATURE_WHITELIST:
            f.write(f"  {c}\n")
        f.write("\nFIXED_EFFECT_COLS:\n")
        for c in FIXED_EFFECT_COLS:
            f.write(f"  {c}\n")
        f.write("\nExcluded variables:\n")
        for var, reason in EXCLUDED_VARIABLES.items():
            f.write(f"  {var}: {reason}\n")

    print("\n" + "=" * 70)
    print("  Direction C v4.5.11.3 (哈希固化版) Complete!")
    print(f"  Output: {OUT_DIR}")
    print(f"")
    print(f"  本版核心修改 (相对 v4.5.11.2):")
    print(f"    - 引入 hashlib.md5 替代内置 hash(), 彻底解决跨会话随机性问题")
    print(f"    - 保留了 GPU 训练 (device='cuda')")
    print(f"")
    print(f"  关键产物:")
    print(f"    - {OUT_DIR}/dirC_PA_inside_vs_outside_Logging.png")
    print(f"    - {OUT_DIR}/dirC_PA_inside_vs_outside_Wildfire.png")
    print(f"    - {OUT_DIR}/InsidePA/dirC_logvwf_highlight_triptych.png")
    print(f"    - {OUT_DIR}/OutsidePA/dirC_logvwf_highlight_triptych.png")
    print(f"    - {os.path.basename(summary_path)} ← result 第4点的核心总表")
    print(f"    - model_metrics_by_zone_driver.csv ← 各模型 AUC/AP")
    print(f"    - covariates_used.txt ← 本次使用的协变量清单, 便于复现")
    print("=" * 70)

if __name__ == "__main__":
    main()
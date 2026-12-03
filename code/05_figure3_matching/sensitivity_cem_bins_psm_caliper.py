# Source: F.PSM+CEM05.11龚老师补充.ipynb, cell 12
# -*- coding: utf-8 -*-
"""
SI_Figure_CausalDetail_FullPipeline.py
=======================================
End-to-end pipeline: 跑完全部 8 个匹配规范 + 生成 SI Figure（100% 真实数据）

8 个规范：
    1.  Naïve unmatched                    (无匹配)
    2.  CEM, 5 quantile bins
    3.  CEM, 8 quantile bins (main)
    4.  CEM, 10 quantile bins
    5.  PSM 1:1, caliper 0.05
    6.  PSM 1:1, caliper 0.10
    7.  PSM 1:1, caliper 0.20 (main)
    8.  PSM 1:2 nearest-neighbour
    9.  PSM kernel matching (Epanechnikov, Silverman bandwidth)

输出：
    output_dir/
    ├── results_summary.csv               所有规范的 ATT + 95% CI
    ├── balance_cem_8_main.csv            主 CEM 规范的协变量平衡
    ├── balance_psm_c020_main.csv         主 PSM 规范的协变量平衡
    ├── ps_data.npz                       PS 分布（匹配前 + 匹配后）
    ├── sample_cascade.csv                样本量瀑布
    └── SI_FigureSX_CausalDetail.{png, pdf, tif}

★ 缓存机制：每个规范跑完后保存结果。重新运行时，已有结果会被跳过。
  要强制重跑某个规范，删掉对应的缓存文件即可。
"""

import os, json, datetime, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors, KDTree

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import config  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── JSON Numpy 兼容编码器 ─────────────────────────────────────────────
class NumpyEncoder(json.JSONEncoder):
    """解决 np.float32, np.int64 无法序列化为 JSON 的问题"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

# ═════════════════════════════════════════════════════════════════════════
# 1. 配置区
# ═════════════════════════════════════════════════════════════════════════

PARQUET_PATH = str(config.FEATURE_PARQUET_METHODA)

DYNAMIC_COLS = [
    "population", "population_land", "nightlight",
    "lst_day_mean", "lst_night_mean", "lst_diurnal_range",
    "et_sum", "et_pet_ratio", "pet_sum", "water_deficit",
    "ndvi_mean", "evi_mean", "agb_mean"
]
STATIC_COLS = [
    "dist_to_road_km", "dist_to_cropland_km", "travel_time_min",
    "treecover2000", "elevation", "slope", "aspect_cos", "aspect_sin",
    "zone_id"
]
COVARIATES = [
    "dist_to_road_km", "dist_to_cropland_km", "travel_time_min",
    "population_lt_mean", "population_land_lt_mean", "nightlight_lt_mean",
    "lst_day_mean_lt_mean", "lst_night_mean_lt_mean", "lst_diurnal_range_lt_mean",
    "et_sum_lt_mean", "et_pet_ratio_lt_mean", "pet_sum_lt_mean", "water_deficit_lt_mean",
    "ndvi_mean_lt_mean", "evi_mean_lt_mean", "agb_mean_lt_mean", "treecover2000",
    "elevation", "slope", "aspect_cos", "aspect_sin",
]
OUTCOME_COL    = "loss_fraction"
TREATED_ZONES  = [1]
CONTROL_ZONES  = list(range(2, 14))

# 全部规范的参数定义 ────────────────────────────────────────────────────
SPECS = [
    # (key, label,                        method,        params,                                family, is_main)
    ("cem_5",         "CEM, 5 quantile bins",         "cem",        {"n_bins": 5},                         "cem", False),
    ("cem_8_main",    "CEM, 8 quantile bins (main)",  "cem",        {"n_bins": 8},                         "cem", True),
    ("cem_10",        "CEM, 10 quantile bins",        "cem",        {"n_bins": 10},                        "cem", False),
    ("psm_c005",      "PSM 1:1, caliper 0.05",        "psm_nn",     {"caliper": 0.05, "ratio": 1},         "psm", False),
    ("psm_c010",      "PSM 1:1, caliper 0.10",        "psm_nn",     {"caliper": 0.10, "ratio": 1},         "psm", False),
    ("psm_c020_main", "PSM 1:1, caliper 0.20 (main)", "psm_nn",     {"caliper": 0.20, "ratio": 1},         "psm", True),
    ("psm_12nn",      "PSM 1:2 nearest-neighbour",    "psm_nn",     {"caliper": 0.20, "ratio": 2},         "psm", False),
    ("psm_kernel",    "PSM kernel matching",          "psm_kernel", {"kernel": "epanechnikov"},            "psm", False),
]

N_BOOT = 2000          # bootstrap 抽样次数
RANDOM_SEED = 42

# 输出目录
_ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR = os.path.join(os.path.dirname(PARQUET_PATH), f"SI_causal_detail_{_ts}")
os.makedirs(OUT_DIR, exist_ok=True)
print(f"输出目录: {OUT_DIR}\n")

# 字体（中英文兼容）
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "SimHei", "Microsoft YaHei"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.linewidth": 0.8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.unicode_minus": False,
})


# ═════════════════════════════════════════════════════════════════════════
# 2. 辅助函数
# ═════════════════════════════════════════════════════════════════════════

def aggregate_to_pixel(df):
    """长表 → 像素级宽表"""
    print("  [预处理] 聚合长表 → 宽表...")
    agg = {}
    for c in STATIC_COLS:
        if c in df.columns: agg[c] = "first"
    for c in DYNAMIC_COLS:
        if c in df.columns: agg[c] = "mean"
    if OUTCOME_COL in df.columns: agg[OUTCOME_COL] = "mean"
    out = df.groupby(["longitude", "latitude"], sort=False).agg(agg).reset_index()
    rename = {c: f"{c}_lt_mean" for c in DYNAMIC_COLS if c in out.columns}
    out = out.rename(columns=rename)
    print(f"  [预处理] {len(df):,} 行 → {len(out):,} 像素")
    return out


def smd(t_col, c_col, t_w=None, c_w=None):
    """标准化均值差。可选加权（用于核匹配）"""
    if t_w is None:
        mt, st = t_col.mean(), t_col.std(ddof=1)
    else:
        mt = np.average(t_col, weights=t_w)
        st = np.sqrt(np.average((t_col - mt) ** 2, weights=t_w))
    if c_w is None:
        mc, sc = c_col.mean(), c_col.std(ddof=1)
    else:
        mc = np.average(c_col, weights=c_w)
        sc = np.sqrt(np.average((c_col - mc) ** 2, weights=c_w))
    pooled = np.sqrt((st**2 + sc**2) / 2)
    return (mt - mc) / pooled if pooled > 0 else 0.0


def balance_table(df_t, df_c, covariates, w_c=None):
    rows = []
    for col in covariates:
        if col not in df_t.columns: continue
        rows.append({
            "covariate": col,
            "mean_treated": float(df_t[col].mean()),
            "mean_control": float((np.average(df_c[col], weights=w_c) if w_c is not None
                             else df_c[col].mean())),
            "SMD": float(smd(df_t[col].values, df_c[col].values,
                       t_w=None, c_w=w_c)),
        })
    bal = pd.DataFrame(rows)
    bal["balanced"] = bal["SMD"].abs() < 0.1
    return bal


def att_paired_ci(diff):
    """对配准差异做 t-检验 + 95% CI"""
    n = len(diff)
    m = diff.mean()
    se = diff.std(ddof=1) / np.sqrt(n) if n > 1 else 0
    t_stat, p_val = stats.ttest_1samp(diff, 0)
    return {
        "att": float(m),
        "ci_lo": float(m - 1.96 * se),
        "ci_hi": float(m + 1.96 * se),
        "p_value": float(p_val),
        "n_pairs": int(n),
    }


# ═════════════════════════════════════════════════════════════════════════
# 3. 三种匹配方法
# ═════════════════════════════════════════════════════════════════════════

def run_cem(df_clean, covariates, outcome, n_bins, seed=RANDOM_SEED, n_boot=N_BOOT):
    """CEM: 等频分位数分箱"""
    df = df_clean.copy()
    for col in covariates:
        try:
            df[f"_bin_{col}"] = pd.qcut(df[col], q=n_bins, labels=False, duplicates="drop")
        except ValueError:
            df[f"_bin_{col}"] = pd.cut(df[col], bins=n_bins, labels=False, include_lowest=True)
    bin_cols = [f"_bin_{c}" for c in covariates]
    df["_stratum"] = df[bin_cols].apply(lambda r: "_".join(r.astype(str)), axis=1)

    strata_t = set(df.loc[df["treated"]==1, "_stratum"])
    strata_c = set(df.loc[df["treated"]==0, "_stratum"])
    common = strata_t & strata_c
    df_m = df[df["_stratum"].isin(common)].copy()

    # 分层加权 ATT
    rows = []
    for s, grp in df_m.groupby("_stratum"):
        yt = grp.loc[grp.treated==1, outcome]
        yc = grp.loc[grp.treated==0, outcome]
        if len(yt)==0 or len(yc)==0: continue
        rows.append({"n_t": len(yt), "att_s": yt.mean() - yc.mean()})
    df_att = pd.DataFrame(rows)
    n_t_total = df_att["n_t"].sum()
    att = (df_att["att_s"] * df_att["n_t"]).sum() / n_t_total if n_t_total>0 else 0.0

    # Bootstrap CI
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        sample = df_att.sample(n=len(df_att), replace=True, random_state=rng.integers(int(1e9)))
        w = sample["n_t"].sum()
        if w>0: boots.append((sample["att_s"]*sample["n_t"]).sum()/w)
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5]) if boots else (0,0)
    p_one = (np.array(boots) > 0).mean() if boots else 0.5
    p_val = float(min(p_one, 1-p_one) * 2)

    # 平衡表
    df_t_m = df_m[df_m.treated==1]
    df_c_m = df_m[df_m.treated==0]
    bal = balance_table(df_t_m, df_c_m, covariates)

    return {
        "att": float(att), "ci_lo": float(ci_lo), "ci_hi": float(ci_hi), "p_value": float(p_val),
        "n_treated": int((df_m.treated==1).sum()),
        "n_control": int((df_m.treated==0).sum()),
        "balance": bal,
    }


def fit_propensity_score(df_clean, covariates, seed=RANDOM_SEED):
    """拟合倾向得分（所有 PSM 变体共用）"""
    print("  [PS] 拟合逻辑回归...")
    X = StandardScaler().fit_transform(df_clean[covariates].values)
    y = df_clean["treated"].values
    lr = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=seed)
    lr.fit(X, y)
    ps = lr.predict_proba(X)[:, 1]
    ps = np.clip(ps, 1e-6, 1-1e-6)
    logit_ps = np.log(ps / (1-ps))
    return ps, logit_ps


def common_support_mask(df, ps_col="ps"):
    ps_t = df.loc[df.treated==1, ps_col]
    ps_c = df.loc[df.treated==0, ps_col]
    lo = max(ps_t.min(), ps_c.min())
    hi = min(ps_t.max(), ps_c.max())
    return (df[ps_col] >= lo) & (df[ps_col] <= hi), lo, hi


def run_psm_nn(df_clean, covariates, outcome, caliper, ratio,
               seed=RANDOM_SEED, ps=None, logit_ps=None):
    """PSM 最近邻匹配（支持 1:k 和 caliper）"""
    df = df_clean.copy()
    if ps is None:
        ps, logit_ps = fit_propensity_score(df, covariates, seed=seed)
    df["ps"] = ps
    df["logit_ps"] = logit_ps

    cs_mask, _, _ = common_support_mask(df, "ps")
    df_cs = df[cs_mask].copy()

    idx_t = df_cs[df_cs.treated==1].index
    idx_c = df_cs[df_cs.treated==0].index
    lp_t = df_cs.loc[idx_t, "logit_ps"].values.reshape(-1,1)
    lp_c = df_cs.loc[idx_c, "logit_ps"].values.reshape(-1,1)

    sd_lp = df_cs["logit_ps"].std()
    cap_abs = caliper * sd_lp if caliper else np.inf

    # k 近邻
    nn = NearestNeighbors(n_neighbors=max(ratio, 3), algorithm="kd_tree")
    nn.fit(lp_c)
    dists, neigh_idx = nn.kneighbors(lp_t)

    matched_t, matched_c = [], []
    used = set()
    for t_pos, (drow, crow) in enumerate(zip(dists, neigh_idx)):
        t_idx = idx_t[t_pos]
        # 为该 treated 找 ratio 个未使用的 control
        chosen = 0
        for d, ci in zip(drow, crow):
            if chosen >= ratio: break
            c_idx = idx_c[ci]
            if d <= cap_abs and c_idx not in used:
                matched_t.append(t_idx)
                matched_c.append(c_idx)
                used.add(c_idx)
                chosen += 1

    if not matched_t:
        return {"att": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "p_value": 1.0,
                "n_pairs": 0, "balance": pd.DataFrame()}

    df_tm = df_cs.loc[matched_t]
    df_cm = df_cs.loc[matched_c]

    # 对于 1:k，先把同一个 treated 的 k 个 control 平均后再做差
    if ratio == 1:
        diff = df_tm[outcome].values - df_cm[outcome].values
    else:
        d_t = df_tm[outcome].values.reshape(-1, ratio)
        d_c = df_cm[outcome].values.reshape(-1, ratio)
        diff = d_t.mean(1) - d_c.mean(1)

    res = att_paired_ci(diff)
    bal = balance_table(df_tm, df_cm, covariates)
    res["balance"] = bal
    res["ps_treated_matched"] = df_tm["ps"].values
    res["ps_control_matched"] = df_cm["ps"].values
    return res


def run_psm_kernel(df_clean, covariates, outcome,
                   seed=RANDOM_SEED, ps=None, logit_ps=None,
                   k_neighbors=200, n_boot=500):
    """PSM 核匹配（Epanechnikov 核 + Silverman 带宽）"""
    df = df_clean.copy()
    if ps is None:
        ps, logit_ps = fit_propensity_score(df, covariates, seed=seed)
    df["ps"] = ps
    df["logit_ps"] = logit_ps

    cs_mask, _, _ = common_support_mask(df, "ps")
    df_cs = df[cs_mask].copy()

    df_t = df_cs[df_cs.treated==1]
    df_c = df_cs[df_cs.treated==0]
    lp_t = df_t["logit_ps"].values
    lp_c = df_c["logit_ps"].values
    y_t  = df_t[outcome].values
    y_c  = df_c[outcome].values

    # Silverman 带宽
    n_eff = len(df_cs)
    h = 1.06 * df_cs["logit_ps"].std() * n_eff ** (-1/5)
    print(f"  [Kernel] Silverman 带宽 = {h:.4f}")

    # 一维 KD-Tree
    K = min(k_neighbors, len(lp_c))
    tree = KDTree(lp_c.reshape(-1,1))
    dists, idxs = tree.query(lp_t.reshape(-1,1), k=K)

    # Epanechnikov 核
    u = dists / h
    w = np.where(np.abs(u) <= 1, 0.75 * (1 - u**2), 0.0)
    w_sum = w.sum(axis=1)

    valid = w_sum > 1e-10
    if valid.sum() == 0:
        return {"att": 0.0, "ci_lo": 0.0, "ci_hi": 0.0,
                "p_value": 1.0, "n_pairs": 0}

    y_cf = (w * y_c[idxs]).sum(axis=1) / np.where(w_sum>1e-10, w_sum, 1)
    diff = (y_t - y_cf)[valid]

    att = float(diff.mean())
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        bidx = rng.integers(0, len(diff), size=len(diff))
        boots.append(diff[bidx].mean())
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    p_one = (np.array(boots) > 0).mean()
    p_val = float(min(p_one, 1-p_one) * 2)

    # 加权 SMD
    flat_c_weights = np.bincount(idxs.flatten(), weights=w.flatten(), minlength=len(lp_c))
    bal = balance_table(df_t.iloc[valid], df_c, covariates, w_c=flat_c_weights)

    return {
        "att": float(att), "ci_lo": float(ci_lo), "ci_hi": float(ci_hi), "p_value": float(p_val),
        "n_pairs": int(valid.sum()),
        "balance": bal,
        "ps_treated_matched": df_t["ps"].values[valid],
        "ps_control_matched": df_c["ps"].values,
        "kernel_weights": flat_c_weights,
    }


# ═════════════════════════════════════════════════════════════════════════
# 4. 主管线
# ═════════════════════════════════════════════════════════════════════════

CACHE_RESULTS = os.path.join(OUT_DIR, "results_cache.json")
CACHE_PS      = os.path.join(OUT_DIR, "ps_cache.npz")
CACHE_DATA    = os.path.join(OUT_DIR, "df_clean_cache.parquet")

print("="*70); print("1. 数据加载与预处理"); print("="*70)

if os.path.exists(CACHE_DATA):
    print(f"  缓存命中: 直接读取 {CACHE_DATA}")
    df_clean = pd.read_parquet(CACHE_DATA)
else:
    df_raw = pd.read_parquet(PARQUET_PATH, engine="pyarrow")
    df_raw["zone_id"] = df_raw["zone_id"].astype(float).astype(int)
    df = aggregate_to_pixel(df_raw)
    df = df[df["zone_id"].isin(TREATED_ZONES + CONTROL_ZONES)].copy()
    df["treated"] = df["zone_id"].isin(TREATED_ZONES).astype(int)
    use_cols = COVARIATES + [OUTCOME_COL, "treated", "zone_id"]
    df_clean = df[use_cols].dropna().copy().reset_index(drop=True)
    df_clean.to_parquet(CACHE_DATA, index=False)
    del df_raw, df

n_treated_raw  = int((df_clean.treated==1).sum())
n_control_raw  = int((df_clean.treated==0).sum())
print(f"  处理组 (PA)      : {n_treated_raw:>10,d}")
print(f"  对照组 (buffer)  : {n_control_raw:>10,d}")

# !!! 修复点：强制转换为原生 float !!!
naive_att = float((df_clean.loc[df_clean.treated==1, OUTCOME_COL].mean()
             - df_clean.loc[df_clean.treated==0, OUTCOME_COL].mean()))
print(f"  Naïve ATT       : {naive_att*1000:.4f}‰\n")

# 匹配前协变量平衡
bal_unmatched = balance_table(
    df_clean[df_clean.treated==1],
    df_clean[df_clean.treated==0],
    COVARIATES,
)
bal_unmatched.to_csv(os.path.join(OUT_DIR, "balance_unmatched.csv"), index=False)


# ── 拟合倾向得分 ─────────────────────────────
print("="*70); print("2. 拟合倾向得分（一次性，所有 PSM 变体复用）"); print("="*70)
if os.path.exists(CACHE_PS):
    print(f"  缓存命中: {CACHE_PS}")
    _z = np.load(CACHE_PS)
    ps_all, logit_ps_all = _z["ps"], _z["logit_ps"]
else:
    ps_all, logit_ps_all = fit_propensity_score(df_clean, COVARIATES)
    np.savez(CACHE_PS, ps=ps_all, logit_ps=logit_ps_all)
print(f"  PS 范围: [{ps_all.min():.4f}, {ps_all.max():.4f}]")

# 共同支撑
df_clean["ps"] = ps_all
df_clean["logit_ps"] = logit_ps_all
cs_mask, cs_lo, cs_hi = common_support_mask(df_clean, "ps")
n_after_cs = int(cs_mask.sum())
print(f"  共同支撑区间: [{cs_lo:.4f}, {cs_hi:.4f}]  "
      f"保留 {n_after_cs:,} / {len(df_clean):,}\n")


# ── 跑全部规范 ───────────────────────────────────────────────────
print("="*70); print("3. 跑全部 8 个匹配规范"); print("="*70)

if os.path.exists(CACHE_RESULTS):
    with open(CACHE_RESULTS, "r", encoding="utf-8") as f:
        results = json.load(f)
    print(f"  从缓存读到 {len(results)} 个已完成规范")
else:
    results = {}

# Naïve（无匹配） - 明确写入原生 float 和 int
if "naive" not in results:
    results["naive"] = {
        "label": "Naïve (unmatched)", "family": "naive", "is_main": False,
        "att": float(naive_att), "ci_lo": float("nan"), "ci_hi": float("nan"),
        "p_value": 0.0, "n_pairs": int(n_treated_raw),
    }

# 8 个匹配规范
for key, label, method, params, family, is_main in SPECS:
    if key in results:
        print(f"  [{key}] 已缓存，跳过")
        continue

    print(f"\n  ━━━ 规范: {label} ━━━")
    t0 = datetime.datetime.now()

    if method == "cem":
        r = run_cem(df_clean, COVARIATES, OUTCOME_COL,
                    n_bins=params["n_bins"])
    elif method == "psm_nn":
        r = run_psm_nn(df_clean, COVARIATES, OUTCOME_COL,
                       caliper=params["caliper"], ratio=params["ratio"],
                       ps=ps_all, logit_ps=logit_ps_all)
    elif method == "psm_kernel":
        r = run_psm_kernel(df_clean, COVARIATES, OUTCOME_COL,
                           ps=ps_all, logit_ps=logit_ps_all)
    else:
        raise ValueError(method)

    dt = (datetime.datetime.now() - t0).total_seconds()
    print(f"    ATT = {r['att']*1000:.4f}‰  "
          f"95% CI [{r['ci_lo']*1000:.4f}, {r['ci_hi']*1000:.4f}]‰  "
          f"({dt:.1f}s)")

    if "balance" in r and isinstance(r["balance"], pd.DataFrame) and not r["balance"].empty:
        r["balance"].to_csv(
            os.path.join(OUT_DIR, f"balance_{key}.csv"), index=False)

    if key == "psm_c020_main":
        np.savez(
            os.path.join(OUT_DIR, "ps_data.npz"),
            ps_all=ps_all, treated_all=df_clean["treated"].values,
            ps_treated_matched=r.get("ps_treated_matched", np.array([])),
            ps_control_matched=r.get("ps_control_matched", np.array([])),
            cs_lo=cs_lo, cs_hi=cs_hi,
        )

    results[key] = {
        "label": label, "family": family, "is_main": is_main,
        "att": float(r["att"]), "ci_lo": float(r["ci_lo"]),
        "ci_hi": float(r["ci_hi"]), "p_value": float(r["p_value"]),
        "n_pairs": int(r.get("n_pairs", r.get("n_treated", 0))),
    }
    
    # !!! 修复点：引入 cls=NumpyEncoder !!!
    with open(CACHE_RESULTS, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)

# 汇总
print("\n" + "="*70); print("4. 汇总结果"); print("="*70)
summary_rows = []
for key in ["naive"] + [s[0] for s in SPECS]:
    r = results[key]
    summary_rows.append({
        "key": key, "label": r["label"], "family": r["family"],
        "ATT (‰)":    float(r["att"])*1000,
        "CI low (‰)": float(r["ci_lo"])*1000,
        "CI hi (‰)":  float(r["ci_hi"])*1000,
        "p":          float(r["p"]),
        "n":          int(r["n"]),
    })
summary = pd.DataFrame(summary_rows)
print(summary.to_string(index=False))
summary.to_csv(os.path.join(OUT_DIR, "results_summary.csv"),
               index=False, encoding="utf-8-sig")


# ═════════════════════════════════════════════════════════════════════════
# 5. 生成 SI 图
# ═════════════════════════════════════════════════════════════════════════
print("\n" + "="*70); print("5. 生成 SI Figure"); print("="*70)

# 颜色方案
CLR_CONTROL   = "#E66100"
CLR_PROTECTED = "#5D3A9B"
CLR_GREY_LINE = "#cccccc"
CLR_THRESHOLD = "#999999"
CLR_NAIVE     = "#999999"
CLR_CEM       = "#1F77B4"
CLR_PSM       = "#5D3A9B"
THRESH_VAL    = 0.1

bal_un = pd.read_csv(os.path.join(OUT_DIR, "balance_unmatched.csv"))
bal_cem = pd.read_csv(os.path.join(OUT_DIR, "balance_cem_8_main.csv"))
bal_psm = pd.read_csv(os.path.join(OUT_DIR, "balance_psm_c020_main.csv"))

bal_un["abs_smd"] = bal_un["SMD"].abs()
bal_un = bal_un.sort_values("abs_smd", ascending=False).reset_index(drop=True)
ordered_cov = bal_un["covariate"].tolist()
cem_map = bal_cem.set_index("covariate")["SMD"].abs().to_dict()
psm_map = bal_psm.set_index("covariate")["SMD"].abs().to_dict()
smd_unmatched  = bal_un["abs_smd"].values
smd_after_cem  = np.array([cem_map.get(c, np.nan) for c in ordered_cov])
smd_after_psm  = np.array([psm_map.get(c, np.nan) for c in ordered_cov])

LABEL_MAP = {
    "lst_day_mean_lt_mean": "LST (Day)", "lst_night_mean_lt_mean": "LST (Night)",
    "travel_time_min": "Travel time", "evi_mean_lt_mean": "EVI mean",
    "et_sum_lt_mean": "ET sum", "elevation": "Elevation",
    "agb_mean_lt_mean": "AGB mean", "population_lt_mean": "Population",
    "et_pet_ratio_lt_mean": "ET / PET ratio", "pet_sum_lt_mean": "PET sum",
    "dist_to_road_km": "Dist. to road", "dist_to_cropland_km": "Dist. to cropland",
    "treecover2000": "Tree cover (2000)", "ndvi_mean_lt_mean": "NDVI mean",
    "population_land_lt_mean": "Pop. density (land)", "nightlight_lt_mean": "Nightlight",
    "aspect_cos": "Aspect cos", "slope": "Slope",
    "lst_diurnal_range_lt_mean": "LST diurnal range",
    "aspect_sin": "Aspect sin", "water_deficit_lt_mean": "Water deficit",
}
cov_labels = [LABEL_MAP.get(c, c) for c in ordered_cov]

ps_data = np.load(os.path.join(OUT_DIR, "ps_data.npz"))
ps_all_arr     = ps_data["ps_all"]
treated_arr    = ps_data["treated_all"]
ps_t_pre       = ps_all_arr[treated_arr==1]
ps_c_pre       = ps_all_arr[treated_arr==0]
ps_t_matched   = ps_data["ps_treated_matched"]
ps_c_matched   = ps_data["ps_control_matched"]
cs_lo_real     = float(ps_data["cs_lo"])
cs_hi_real     = float(ps_data["cs_hi"])

n_pix_year = None
try:
    df_raw_count = pd.read_parquet(PARQUET_PATH, columns=["zone_id"])
    n_pix_year = len(df_raw_count)
    del df_raw_count
except Exception:
    pass

SAMPLE_CASCADE = {}
if n_pix_year is not None:
    SAMPLE_CASCADE["Raw\npixel-yrs"] = n_pix_year
SAMPLE_CASCADE["Aggregated\npixels"] = len(df_clean)
SAMPLE_CASCADE["Cleaned\n(no NaN)"]  = len(df_clean)
SAMPLE_CASCADE["Common\nsupport"]    = n_after_cs

n_t_cem_main = results["cem_8_main"]["n_pairs"]
n_c_cem_main = n_t_cem_main 
df_cem_for_count = df_clean.copy()
for col in COVARIATES:
    try:
        df_cem_for_count[f"_bin_{col}"] = pd.qcut(
            df_cem_for_count[col], q=8, labels=False, duplicates="drop")
    except ValueError:
        df_cem_for_count[f"_bin_{col}"] = pd.cut(
            df_cem_for_count[col], bins=8, labels=False, include_lowest=True)
bin_cols_c = [f"_bin_{c}" for c in COVARIATES]
df_cem_for_count["_stratum"] = df_cem_for_count[bin_cols_c].apply(
    lambda r: "_".join(r.astype(str)), axis=1)
strata_t = set(df_cem_for_count.loc[df_cem_for_count.treated==1, "_stratum"])
strata_c = set(df_cem_for_count.loc[df_cem_for_count.treated==0, "_stratum"])
common_s = strata_t & strata_c
df_cem_m = df_cem_for_count[df_cem_for_count["_stratum"].isin(common_s)]
SAMPLE_CASCADE["CEM\nmatched"] = len(df_cem_m)
SAMPLE_CASCADE["PSM\nmatched"] = results["psm_c020_main"]["n_pairs"] * 2

pd.DataFrame([SAMPLE_CASCADE]).T.rename(columns={0:"n"}).to_csv(
    os.path.join(OUT_DIR, "sample_cascade.csv"))

# ── 画图 ─────────────────────────────────────────────────────────────
FIG_W, FIG_H = 7.5, 9.5
fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
gs = gridspec.GridSpec(3, 2, height_ratios=[2.4, 1.0, 1.2],
                       width_ratios=[1,1], hspace=0.55, wspace=0.55)

# Panel a — CEM Love
axA = fig.add_subplot(gs[0,0])
y_pos = np.arange(len(cov_labels))[::-1]
axA.axvline(THRESH_VAL, color=CLR_THRESHOLD, ls="--", lw=0.8, zorder=1)
for i,y in enumerate(y_pos):
    axA.plot([smd_after_cem[i], smd_unmatched[i]], [y,y],
             color=CLR_GREY_LINE, lw=0.8, zorder=2)
axA.scatter(smd_unmatched, y_pos, marker="o", s=22,
            facecolors="none", edgecolors=CLR_CONTROL, lw=1.0, zorder=4,
            label="Before matching")
axA.scatter(smd_after_cem, y_pos, marker="o", s=22,
            facecolors=CLR_PROTECTED, edgecolors=CLR_PROTECTED, lw=0.6, zorder=5,
            label="After CEM")
axA.set_yticks(y_pos); axA.set_yticklabels(cov_labels, fontsize=6.5)
axA.set_xlabel("|Standardised Mean Difference|", fontsize=7.5)
axA.set_xlim(-0.02, max(smd_unmatched.max(), smd_after_cem.max())*1.1 + 0.05)
for s in ["top","right"]: axA.spines[s].set_visible(False)
axA.legend(loc="lower right", frameon=False, fontsize=6.5)
axA.text(-0.32, 1.02, "a", transform=axA.transAxes, size=11, weight="bold")
n_bal_cem = int((smd_after_cem < THRESH_VAL).sum())
n_t_cem   = results["cem_8_main"]["n_pairs"]
axA.text(0.98, 1.0,
         f"{n_bal_cem}/{len(cov_labels)} balanced  •  N$_T$ = {n_t_cem:,}",
         transform=axA.transAxes, ha="right", va="top",
         fontsize=6.5, color="#444", fontstyle="italic")

# Panel b — PSM Love
axB = fig.add_subplot(gs[0,1])
axB.axvline(THRESH_VAL, color=CLR_THRESHOLD, ls="--", lw=0.8, zorder=1)
for i,y in enumerate(y_pos):
    axB.plot([smd_after_psm[i], smd_unmatched[i]], [y,y],
             color=CLR_GREY_LINE, lw=0.8, zorder=2)
axB.scatter(smd_unmatched, y_pos, marker="o", s=22,
            facecolors="none", edgecolors=CLR_CONTROL, lw=1.0, zorder=4,
            label="Before matching")
axB.scatter(smd_after_psm, y_pos, marker="o", s=22,
            facecolors=CLR_PROTECTED, edgecolors=CLR_PROTECTED, lw=0.6, zorder=5,
            label="After PSM")
axB.set_yticks(y_pos); axB.set_yticklabels(cov_labels, fontsize=6.5)
axB.set_xlabel("|Standardised Mean Difference|", fontsize=7.5)
axB.set_xlim(-0.02, max(smd_unmatched.max(), smd_after_psm.max())*1.1 + 0.05)
for s in ["top","right"]: axB.spines[s].set_visible(False)
axB.legend(loc="lower right", frameon=False, fontsize=6.5)
axB.text(-0.32, 1.02, "b", transform=axB.transAxes, size=11, weight="bold")
n_bal_psm = int((smd_after_psm < THRESH_VAL).sum())
n_t_psm   = results["psm_c020_main"]["n_pairs"]
axB.text(0.98, 1.0,
         f"{n_bal_psm}/{len(cov_labels)} balanced  •  N$_T$ = {n_t_psm:,}",
         transform=axB.transAxes, ha="right", va="top",
         fontsize=6.5, color="#444", fontstyle="italic")

# Panel c — PS before matching
axC = fig.add_subplot(gs[1,0])
bins_ps = np.linspace(0, max(ps_t_pre.max(), ps_c_pre.max(), 0.01), 51)
axC.hist(ps_c_pre, bins=bins_ps, density=True, alpha=0.55,
         color=CLR_CONTROL, edgecolor="white", lw=0.5,
         label=f"Control (n = {len(ps_c_pre):,})")
axC.hist(ps_t_pre, bins=bins_ps, density=True, alpha=0.55,
         color=CLR_PROTECTED, edgecolor="white", lw=0.5,
         label=f"PA (n = {len(ps_t_pre):,})")
axC.axvspan(cs_hi_real, 1.0, color="#000", alpha=0.08, zorder=0)
axC.set_xlabel("Propensity score", fontsize=7.5)
axC.set_ylabel("Density", fontsize=7.5)
axC.set_xlim(0, max(0.85, cs_hi_real*1.05))
for s in ["top","right"]: axC.spines[s].set_visible(False)
axC.legend(loc="upper right", frameon=False, fontsize=6.5)
axC.text(-0.18, 1.05, "c", transform=axC.transAxes, size=11, weight="bold")
in_supp = int(((ps_t_pre >= cs_lo_real) & (ps_t_pre <= cs_hi_real)).sum())
axC.text(0.5, 0.95,
         f"Common support [{cs_lo_real:.3f}, {cs_hi_real:.3f}]\n"
         f"{in_supp:,} / {len(ps_t_pre):,} treated in support",
         transform=axC.transAxes, ha="center", va="top",
         fontsize=5.8, color="#444", style="italic",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                   edgecolor="#ddd", lw=0.5))

# Panel d — PS after PSM matching
axD = fig.add_subplot(gs[1,1])
axD.hist(ps_c_matched, bins=bins_ps, density=True, alpha=0.55,
         color=CLR_CONTROL, edgecolor="white", lw=0.5,
         label=f"Matched Control (n = {len(ps_c_matched):,})")
axD.hist(ps_t_matched, bins=bins_ps, density=True, alpha=0.55,
         color=CLR_PROTECTED, edgecolor="white", lw=0.5,
         label=f"Matched PA (n = {len(ps_t_matched):,})")
axD.set_xlabel("Propensity score", fontsize=7.5)
axD.set_ylabel("Density", fontsize=7.5)
axD.set_xlim(0, max(0.85, cs_hi_real*1.05))
for s in ["top","right"]: axD.spines[s].set_visible(False)
axD.legend(loc="upper right", frameon=False, fontsize=6.5)
axD.text(-0.18, 1.05, "d", transform=axD.transAxes, size=11, weight="bold")
match_rate = len(ps_t_matched) / len(ps_t_pre) * 100
axD.text(0.5, 0.95,
         f"Match rate: {match_rate:.1f}% of treated paired\n"
         f"Caliper = 0.2 × SD(logit-PS)",
         transform=axD.transAxes, ha="center", va="top",
         fontsize=5.8, color="#444", style="italic",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                   edgecolor="#ddd", lw=0.5))

# Panel e — sample cascade
axE = fig.add_subplot(gs[2,0])
stages = list(SAMPLE_CASCADE.keys())
n_total = list(SAMPLE_CASCADE.values())
x = np.arange(len(stages))
bar_colors = ["#888"] * (len(stages)-2) + [CLR_CEM, CLR_PSM]
axE.bar(x, n_total, color=bar_colors, alpha=0.85,
        edgecolor="white", lw=0.5, width=0.7)
axE.set_yscale("log")
axE.set_xticks(x); axE.set_xticklabels(stages, fontsize=6.5)
axE.set_ylabel("Sample size (log scale)", fontsize=7.5)
for s in ["top","right"]: axE.spines[s].set_visible(False)
def fmt_n(n):
    if n>=1e6: return f"{n/1e6:.1f} M"
    if n>=1e3: return f"{n/1e3:.1f} k"
    return str(n)
for xi, n in zip(x, n_total):
    axE.text(xi, n*1.6, fmt_n(n), ha="center", va="bottom",
             fontsize=6, color="#222")
axE.set_ylim(top=axE.get_ylim()[1]*4)
axE.text(-0.18, 1.05, "e", transform=axE.transAxes, size=11, weight="bold")

# Panel f — ATT robustness
axF = fig.add_subplot(gs[2,1])
order = ["naive"] + [s[0] for s in SPECS]
labels_f = [results[k]["label"] for k in order]
atts_f   = np.array([results[k]["att"]*1000 for k in order])
ci_lo_f  = np.array([results[k]["ci_lo"]*1000 for k in order])
ci_hi_f  = np.array([results[k]["ci_hi"]*1000 for k in order])
fams     = [results[k]["family"] for k in order]
is_main  = [results[k]["is_main"] for k in order]

family_colors = {"naive": CLR_NAIVE, "cem": CLR_CEM, "psm": CLR_PSM}
colors_f = [family_colors[f] for f in fams]

y_pos_f = np.arange(len(labels_f))[::-1]
axF.axvline(0, color="black", ls="-", lw=0.7, zorder=1)
psm_atts = [a for a,f in zip(atts_f, fams) if f=="psm"]
if psm_atts:
    axF.axvspan(min(psm_atts)*1.05, max(psm_atts)*0.95,
                color=CLR_PSM, alpha=0.06, zorder=0)

for i in range(len(labels_f)):
    y = y_pos_f[i]
    if not np.isnan(ci_lo_f[i]):
        axF.plot([ci_lo_f[i], ci_hi_f[i]], [y,y], color=colors_f[i],
                 lw=1.3, zorder=2)
    axF.scatter(atts_f[i], y, color=colors_f[i], s=32,
                edgecolors="white", lw=0.6, zorder=3)

yticklabels = []
for k in order:
    lbl = results[k]["label"]
    if results[k]["is_main"]:
        lbl = lbl.replace(" (main)", " ★")
    yticklabels.append(lbl)
axF.set_yticks(y_pos_f); axF.set_yticklabels(yticklabels, fontsize=6.3)
axF.set_xlabel("ATT on forest loss (‰)", fontsize=7.5)
for s in ["top","right","left"]: axF.spines[s].set_visible(False)
axF.tick_params(axis="y", length=0)
xmin_f = min(atts_f.min(), np.nanmin(ci_lo_f)) - 0.2
xmax_f = max(atts_f.max(), 0.1) + 0.2
axF.set_xlim(xmin_f, xmax_f)

legend_handles = [
    mpatches.Patch(color=CLR_NAIVE, label="Naïve"),
    mpatches.Patch(color=CLR_CEM,   label="CEM"),
    mpatches.Patch(color=CLR_PSM,   label="PSM"),
]
axF.legend(handles=legend_handles, loc="lower left", frameon=False,
           fontsize=6.5, ncol=1, title="Method family", title_fontsize=6.5)
axF.text(-0.45, 1.05, "f", transform=axF.transAxes, size=11, weight="bold")
axF.text(0.98, 0.98, "● all values from real runs",
         transform=axF.transAxes, ha="right", va="top",
         fontsize=5.8, color="#666", style="italic",
         bbox=dict(boxstyle="round,pad=0.25", facecolor="white",
                   edgecolor="#ddd", lw=0.4))

# 保存
base = os.path.join(OUT_DIR, "SI_FigureSX_CausalDetail")
for ext in ["png", "pdf", "tif"]:
    kw = dict(dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    if ext == "tif":
        fig.savefig(f"{base}.{ext}", format="tiff",
                    pil_kwargs={"compression":"tiff_lzw"}, **kw)
    else:
        fig.savefig(f"{base}.{ext}", **kw)
    print(f"  保存: {base}.{ext}")
plt.close(fig)

print(f"\n✅ 全部完成！输出位于：\n   {OUT_DIR}")
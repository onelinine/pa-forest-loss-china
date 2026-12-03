# -*- coding: utf-8 -*-
"""
causal_matching_Full_Pipeline_Main_and_SI.py
============================================
功能: 
1. 读取真实数据 -> 执行聚合与 CEM/PSM 匹配 
2. 控制台打印详尽匹配报告 (与 V4 完全一致)
3. 导出全套独立 SI 素材 (独立的 Love 图、PS 密度图、数据表、Parquet等) -> 纯英文图表防止乱码，包含 Excel 日期修复
4. 生成清爽版 Nature 风格 3-Panel 组合图 (Figure 1)，专供正文使用
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from datetime import datetime

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)

# ══════════════════════════════════════════════════════════════════════
# ★ 1. 绘图与字体配置 (纯英文环境，防止豆腐块乱码)
# ══════════════════════════════════════════════════════════════════════
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], # 去除中文依赖，全英文字体
    "axes.unicode_minus": False,
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# ══════════════════════════════════════════════════════════════════════
# ★ 2. 配置区与数据路径
# ══════════════════════════════════════════════════════════════════════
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

# 已剔除 pa_dist_km_vec (共 21 个协变量)
COVARIATES = [
    "dist_to_road_km", "dist_to_cropland_km", "travel_time_min", 
    "population_lt_mean", "population_land_lt_mean", "nightlight_lt_mean",
    "lst_day_mean_lt_mean", "lst_night_mean_lt_mean", "lst_diurnal_range_lt_mean",
    "et_sum_lt_mean", "et_pet_ratio_lt_mean", "pet_sum_lt_mean", "water_deficit_lt_mean",
    "ndvi_mean_lt_mean", "evi_mean_lt_mean", "agb_mean_lt_mean", "treecover2000",
    "elevation", "slope", "aspect_cos", "aspect_sin",
]

CLEAN_LABEL_MAP = {
    "dist_to_road_km": "Dist. to road", "dist_to_cropland_km": "Dist. to cropland",
    "travel_time_min": "Travel time", "population_lt_mean": "Population",
    "population_land_lt_mean": "Pop. land", "nightlight_lt_mean": "Nightlight",
    "lst_day_mean_lt_mean": "LST (Day)", "lst_night_mean_lt_mean": "LST (Night)",
    "lst_diurnal_range_lt_mean": "LST (Diurnal)", "et_sum_lt_mean": "ET sum",
    "et_pet_ratio_lt_mean": "ET/PET", "pet_sum_lt_mean": "PET sum",
    "water_deficit_lt_mean": "Water deficit", "ndvi_mean_lt_mean": "NDVI",
    "evi_mean_lt_mean": "EVI", "agb_mean_lt_mean": "AGB", 
    "treecover2000": "Treecover 2000", "elevation": "Elevation",
    "slope": "Slope", "aspect_cos": "Aspect (cos)", "aspect_sin": "Aspect (sin)"
}

OUTCOME_COL = "loss_fraction"
TREATED_ZONES = [1]
CONTROL_ZONES = list(range(2, 14))

# 匹配参数
CEM_N_BINS = 8
PSM_RATIO   = 1
PSM_CALIPER = 0.2
PSM_SEED    = 42

TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
try:
    _base_dir = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _base_dir = os.getcwd()
OUT_DIR = os.path.join(os.path.dirname(_base_dir), f"causal_matching_results_fixedPSM_{TIMESTAMP}")  # [audit] 输出到工作区
os.makedirs(OUT_DIR, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════
# ★ 3. 核心计算与独立绘图函数
# ══════════════════════════════════════════════════════════════════════
def aggregate_to_pixel_level(df):
    print("  [预处理] 正在执行时空降维（长表 -> 宽表），按经纬度聚合...")
    agg_dict = {}
    for c in STATIC_COLS:
        if c in df.columns: agg_dict[c] = "first"
    for c in DYNAMIC_COLS:
        if c in df.columns: agg_dict[c] = "mean"
    if OUTCOME_COL in df.columns:
        agg_dict[OUTCOME_COL] = "mean"
        
    df_pixel = df.groupby(["longitude", "latitude"], sort=False).agg(agg_dict).reset_index()
    rename_map = {c: f"{c}_lt_mean" for c in DYNAMIC_COLS if c in df_pixel.columns}
    df_pixel = df_pixel.rename(columns=rename_map)
    print(f"  [预处理] 聚合完成。长表 {len(df):,} 行 -> 宽表 {len(df_pixel):,} 独立像素点。\n")
    return df_pixel

def smd(treated_col: pd.Series, control_col: pd.Series) -> float:
    mt, mc = treated_col.mean(), control_col.mean()
    st, sc = treated_col.std(ddof=1), control_col.std(ddof=1)
    pooled = np.sqrt((st**2 + sc**2) / 2)
    return (mt - mc) / pooled if pooled > 0 else 0.0

def balance_table(df_t: pd.DataFrame, df_c: pd.DataFrame, covariates: list) -> pd.DataFrame:
    rows = []
    for col in covariates:
        if col not in df_t.columns: continue
        rows.append({
            "covariate": col,
            "mean_treated": df_t[col].mean(), "mean_control": df_c[col].mean(),
            "std_treated": df_t[col].std(ddof=1), "std_control": df_c[col].std(ddof=1),
            "SMD": smd(df_t[col], df_c[col]),
        })
    return pd.DataFrame(rows).assign(balanced=lambda d: d["SMD"].abs() < 0.1)

def compute_att(treated_outcomes: pd.Series, control_outcomes: pd.Series) -> dict:
    diff = treated_outcomes.values - control_outcomes.values
    n = len(diff)
    mean_diff = diff.mean()
    se = diff.std(ddof=1) / np.sqrt(n) if n > 0 else 0
    t_stat, p_val = stats.ttest_1samp(diff, 0)
    return {
        "n_pairs": n, "ATT_pm": round(mean_diff * 1000, 4),
        "CI_lo": round(mean_diff - 1.96 * se, 6), "CI_hi": round(mean_diff + 1.96 * se, 6),
        "p_value": round(p_val, 6),
    }

def compute_unmatched_att(treated_out, control_out):
    res = stats.ttest_ind(treated_out, control_out, equal_var=False)
    diff = treated_out.mean() - control_out.mean()
    se = np.sqrt(treated_out.var(ddof=1)/len(treated_out) + control_out.var(ddof=1)/len(control_out))
    return diff * 1000, (diff - 1.96*se) * 1000, (diff + 1.96*se) * 1000

def generate_independent_love_plot(bal_before: pd.DataFrame, bal_after: pd.DataFrame, method: str, out_path: str):
    """为 SI 单独生成一张纯英文 Love 图"""
    merged = bal_before[["covariate", "SMD"]].rename(columns={"SMD": "SMD_before"}).merge(
        bal_after[["covariate", "SMD"]].rename(columns={"SMD": "SMD_after"}), on="covariate",
    )
    merged = merged.sort_values("SMD_before", ascending=False)
    y = range(len(merged))

    fig, ax = plt.subplots(figsize=(7, max(4, len(merged) * 0.45)))
    ax.scatter(merged["SMD_before"].abs(), y, label="Before matching", color="#e6550d", s=45, zorder=3)
    ax.scatter(merged["SMD_after"].abs(), y, label=f"After matching ({method})",  color="#08519c", s=45, zorder=4)
    for i, row in enumerate(merged.itertuples()):
        ax.plot([abs(row.SMD_before), abs(row.SMD_after)], [i, i], color="#aaa", lw=0.8, zorder=2)

    ax.axvline(0.1, color="#cb181d", lw=1.3, ls="--", label="SMD = 0.1 Threshold")
    ax.axvline(0.0, color="#ddd", lw=0.5)
    ax.set_yticks(list(y))
    # SI 里的独立图用映射好的短名字
    ax.set_yticklabels([CLEAN_LABEL_MAP.get(c, c) for c in merged["covariate"]], fontsize=8)
    ax.set_xlabel("|Standardised Mean Difference (SMD)|", fontsize=9)
    ax.set_title(f"Covariate Balance Diagnostics ({method})", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  独立 Love图已保存: {os.path.basename(out_path)}")


# ══════════════════════════════════════════════════════════════════════
# ★ 4. 执行报告流与匹配分析 (生成全套 SI 独立文件)
# ══════════════════════════════════════════════════════════════════════
print(f"输出目录: {OUT_DIR}\n")

# -- 4.1 数据加载与预处理 --
print("=" * 60)
print("1. 加载数据与聚合处理")
print("=" * 60)
df_raw = pd.read_parquet(PARQUET_PATH, engine="pyarrow")
df_raw["zone_id"] = df_raw["zone_id"].astype(float).astype(int)

df = aggregate_to_pixel_level(df_raw)
df = df[df["zone_id"].isin(TREATED_ZONES + CONTROL_ZONES)].copy()
df["treated"] = df["zone_id"].isin(TREATED_ZONES).astype(int)

print(f"  处理组（保护区内）  : {df['treated'].sum():>10,d} 像素")
print(f"  对照组（缓冲区）    : {(df['treated']==0).sum():>10,d} 像素")
print(f"  结局均值（处理组）  : {df.loc[df['treated']==1, OUTCOME_COL].mean()*1000:.3f}‰")
print(f"  结局均值（对照组）  : {df.loc[df['treated']==0, OUTCOME_COL].mean()*1000:.3f}‰")

naive_att = (df.loc[df['treated']==1, OUTCOME_COL].mean() - df.loc[df['treated']==0, OUTCOME_COL].mean()) * 1000
print(f"  未匹配 ATT（朴素）  : {naive_att:.3f}‰\n")

df_clean = df[COVARIATES + [OUTCOME_COL, "treated", "zone_id"]].dropna().copy()
print(f"  删除NaN后剩余: {len(df_clean):,} 行（共删除 {len(df)-len(df_clean):,} 行）\n")

df_treated = df_clean[df_clean["treated"] == 1]
df_control = df_clean[df_clean["treated"] == 0]

# -- 4.2 匹配前平衡性 --
print("=" * 60)
print("2. 匹配前协变量平衡性（Unmatched Balance）")
print("=" * 60)
bal_unmatched = balance_table(df_treated, df_control, COVARIATES)
print(bal_unmatched[["covariate", "mean_treated", "mean_control", "SMD", "balanced"]].to_string(index=False))
n_imbalanced = (~bal_unmatched["balanced"]).sum()
print(f"\n  {n_imbalanced}/{len(bal_unmatched)} 个协变量 |SMD| > 0.1，需要匹配调整\n")
unmatched_att, unmatched_ci_lo, unmatched_ci_hi = compute_unmatched_att(df_treated[OUTCOME_COL], df_control[OUTCOME_COL])

# -- 4.3 CEM 匹配 --
print("=" * 60)
print("3. CEM —— Coarsened Exact Matching（粗化精确匹配）")
print("=" * 60)
df_cem = df_clean.copy()
for col in COVARIATES:
    try:
        bins = pd.qcut(df_cem[col], q=CEM_N_BINS, labels=False, duplicates='drop')
    except ValueError:
        bins = pd.cut(df_cem[col], bins=CEM_N_BINS, labels=False, include_lowest=True)
    df_cem[f"bin_{col}"] = bins

bin_cols = [f"bin_{c}" for c in COVARIATES]
df_cem["stratum"] = df_cem[bin_cols].apply(lambda r: "_".join(r.astype(str)), axis=1)

strata_t, strata_c = set(df_cem.loc[df_cem["treated"] == 1, "stratum"]), set(df_cem.loc[df_cem["treated"] == 0, "stratum"])
common_strata = strata_t & strata_c
df_cem_matched = df_cem[df_cem["stratum"].isin(common_strata)].copy()

n_t_cem = (df_cem_matched["treated"] == 1).sum()
n_c_cem = (df_cem_matched["treated"] == 0).sum()
print(f"  公共分层数     : {len(common_strata):,}")
print(f"  保留处理组数   : {n_t_cem:,}  （保留率 {n_t_cem/len(df_treated)*100:.1f}%）")
print(f"  保留对照组数   : {n_c_cem:,}  （保留率 {n_c_cem/len(df_control)*100:.1f}%）")

att_cem_list = []
for s, grp in df_cem_matched.groupby("stratum"):
    yt, yc = grp.loc[grp["treated"] == 1, OUTCOME_COL], grp.loc[grp["treated"] == 0, OUTCOME_COL]
    if len(yt) > 0 and len(yc) > 0:
        att_cem_list.append({"stratum": s, "n_treated": len(yt), "n_control": len(yc), "att_s": yt.mean() - yc.mean()})
df_att_cem = pd.DataFrame(att_cem_list)

cem_att_pm, cem_ci_lo_pm, cem_ci_hi_pm, p_val_cem = 0, 0, 0, 1.0
total_treated_cem = df_att_cem["n_treated"].sum() if len(df_att_cem) > 0 else 0

if total_treated_cem > 0:
    att_cem = (df_att_cem["att_s"] * df_att_cem["n_treated"]).sum() / total_treated_cem
    rng = np.random.default_rng(42)
    boot_atts = []
    for _ in range(2000):
        sample = df_att_cem.sample(n=len(df_att_cem), replace=True, random_state=rng.integers(int(1e9)))
        w = sample["n_treated"].sum()
        if w > 0: boot_atts.append((sample["att_s"] * sample["n_treated"]).sum() / w)
    
    ci_lo_cem = np.percentile(boot_atts, 2.5)
    ci_hi_cem = np.percentile(boot_atts, 97.5)
    p_one = (np.array(boot_atts) > 0).mean()
    p_val_cem = min(p_one, 1 - p_one) * 2
    
    cem_att_pm, cem_ci_lo_pm, cem_ci_hi_pm = att_cem * 1000, ci_lo_cem * 1000, ci_hi_cem * 1000
    print(f"\n  CEM ATT = {cem_att_pm:.4f}‰  95% CI [{cem_ci_lo_pm:.4f}, {cem_ci_hi_pm:.4f}]‰  p = {p_val_cem:.4f}")
    print(f"  → 保护区使年均森林损失率降低 {abs(cem_att_pm):.3f}‰ / 像素（CEM调整后）\n")
    
    bal_cem = balance_table(df_cem_matched[df_cem_matched["treated"] == 1], df_cem_matched[df_cem_matched["treated"] == 0], COVARIATES)
    # 【SI 素材输出 1】：CEM 平衡表与截面数据
    bal_cem.to_csv(os.path.join(OUT_DIR, "cem_balance.csv"), index=False)
    df_cem_matched.to_parquet(os.path.join(OUT_DIR, "matched_sample_CEM.parquet"), index=False)
    # 【SI 素材输出 2】：独立生成纯英文 CEM Love Plot
    generate_independent_love_plot(bal_unmatched, bal_cem, "CEM", os.path.join(OUT_DIR, "love_plot_CEM.png"))
else:
    bal_cem = pd.DataFrame()
    print("\n  ⚠ CEM 匹配后样本过少，无法计算有效 ATT。\n")


# -- 4.4 PSM 匹配 --
print("=" * 60)
print("4. PSM —— Propensity Score Matching（倾向得分匹配）")
print("=" * 60)
X_raw = df_clean[COVARIATES].copy()
X_scaled = StandardScaler().fit_transform(X_raw)
y_treat = df_clean["treated"].values

print("  正在拟合逻辑回归估计倾向得分 ...")
lr = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=PSM_SEED)
lr.fit(X_scaled, y_treat)
ps = lr.predict_proba(X_scaled)[:, 1]

df_psm = df_clean.copy()
df_psm["propensity_score"] = ps
df_psm["logit_ps"] = np.log(ps / (1 - ps + 1e-12))

overlap_lo = max(df_psm.loc[df_psm["treated"] == 1, "propensity_score"].min(), df_psm.loc[df_psm["treated"] == 0, "propensity_score"].min())
overlap_hi = min(df_psm.loc[df_psm["treated"] == 1, "propensity_score"].max(), df_psm.loc[df_psm["treated"] == 0, "propensity_score"].max())
n_treated_support = ((df_psm.loc[df_psm["treated"] == 1, "propensity_score"] >= overlap_lo) & (df_psm.loc[df_psm["treated"] == 1, "propensity_score"] <= overlap_hi)).sum()
print(f"  共同支撑区间 [{overlap_lo:.3f}, {overlap_hi:.3f}]: {n_treated_support}/{len(df_treated)} 个处理单元在支撑区内")

df_psm_cs = df_psm[(df_psm["propensity_score"] >= overlap_lo) & (df_psm["propensity_score"] <= overlap_hi)].copy()

# 【SI 素材输出 3】：纯英文独立的 PSM 倾向得分直方图 (修复了豆腐块乱码)
fig_ps, axes_ps = plt.subplots(1, 2, figsize=(10, 3.8))
titles = ["Before trim", "After common support trim"]
for ax_ps, dfg, title in zip(axes_ps, [df_psm, df_psm_cs], titles):
    ax_ps.hist(dfg.loc[dfg["treated"] == 0, "propensity_score"], bins=50, alpha=0.55, color="#e6550d", density=True, label="Control")
    ax_ps.hist(dfg.loc[dfg["treated"] == 1, "propensity_score"], bins=50, alpha=0.55, color="#08519c", density=True, label="Protected Area")
    ax_ps.set_xlabel("Propensity Score", fontsize=9)
    ax_ps.set_ylabel("Density", fontsize=9)
    ax_ps.set_title(title, fontsize=10, fontweight="bold")
    ax_ps.legend(fontsize=8)
    ax_ps.spines["top"].set_visible(False)
    ax_ps.spines["right"].set_visible(False)
fig_ps.suptitle("Propensity Score Overlap Diagnostics", fontsize=11, fontweight="bold")
fig_ps.tight_layout()
fig_ps.savefig(os.path.join(OUT_DIR, "psm_propensity_score_plot.png"), dpi=200, bbox_inches="tight")
plt.close(fig_ps)
print(f"  独立重叠图已保存: psm_propensity_score_plot.png")

print(f"  正在进行 {PSM_RATIO}:1 最近邻匹配 ...")
idx_t, idx_c = df_psm_cs[df_psm_cs["treated"] == 1].index, df_psm_cs[df_psm_cs["treated"] == 0].index
logit_t, logit_c = df_psm_cs.loc[idx_t, "logit_ps"].values.reshape(-1, 1), df_psm_cs.loc[idx_c, "logit_ps"].values.reshape(-1, 1)

# [audit 2026-10-29] 原为 n_neighbors=PSM_RATIO(=1)：最近对照已被占用时，处理单元被直接丢弃。
# 改为每个处理单元取 50 个候选，按距离依次选第一个未被占用且在卡钳内的对照（1:1、无放回、贪婪）。
PSM_CANDIDATES = 50
nn = NearestNeighbors(n_neighbors=PSM_CANDIDATES, algorithm="ball_tree")
nn.fit(logit_c)
distances, nn_indices = nn.kneighbors(logit_t)
caliper_abs = PSM_CALIPER * df_psm_cs["logit_ps"].std()

matched_t_idx, matched_c_idx, used_c = [], [], set()
for t, dist_row, c_row in zip(idx_t, distances, nn_indices):
    for d, ci in zip(dist_row, c_row):
        c = idx_c[ci]
        if d <= caliper_abs and c not in used_c:
            matched_t_idx.append(t)
            matched_c_idx.append(c)
            used_c.add(c)
            break

n_pairs_psm = len(matched_t_idx)
print(f"  匹配对数: {n_pairs_psm:,}  （{n_pairs_psm/len(idx_t)*100:.1f}% 的处理单元成功匹配）")

df_psm_t, df_psm_c = df_psm_cs.loc[matched_t_idx].copy(), df_psm_cs.loc[matched_c_idx].copy()

if n_pairs_psm > 0:
    psm_res = compute_att(df_psm_t[OUTCOME_COL].reset_index(drop=True), df_psm_c[OUTCOME_COL].reset_index(drop=True))
    print(f"\n  PSM ATT = {psm_res['ATT_pm']:.4f}‰  95% CI [{psm_res['CI_lo']*1000:.4f}, {psm_res['CI_hi']*1000:.4f}]‰  p = {psm_res['p_value']:.4f}")
    print(f"  → 保护区使年均森林损失率降低 {abs(psm_res['ATT_pm']):.3f}‰ / 像素（PSM调整后）")
    
    bal_psm = balance_table(df_psm_t, df_psm_c, COVARIATES)
    # 【SI 素材输出 4】：PSM 平衡表与截面数据
    bal_psm.to_csv(os.path.join(OUT_DIR, "psm_balance.csv"), index=False)
    pd.concat([df_psm_t, df_psm_c], ignore_index=True).to_parquet(os.path.join(OUT_DIR, "matched_sample_PSM.parquet"), index=False)
    # 【SI 素材输出 5】：独立生成纯英文 PSM Love Plot
    generate_independent_love_plot(bal_unmatched, bal_psm, "PSM", os.path.join(OUT_DIR, "love_plot_PSM.png"))
else:
    psm_res = {"ATT_pm": 0.0, "CI_lo": 0.0, "CI_hi": 0.0, "p_value": 1.0}
    bal_psm = pd.DataFrame()


# -- 4.5 汇总结果与输出报告 (解决 2月21日 BUG) --
print("\n" + "=" * 60)
print("5. 汇总结果 (SI 表格)")
print("=" * 60)
summary = pd.DataFrame([
    {
        "Method":               "Unmatched",
        "N treated units":      len(df_treated),
        "ATT (‰)":             round(naive_att, 4),
        "CI lower (‰)":        round(unmatched_ci_lo, 4),
        "CI upper (‰)":        round(unmatched_ci_hi, 4),
        "p-value":              "—",
        # 【关键修复】使用 'out of' 阻断 Excel 将其解析为日期
        "Balanced covariates":  f"{(bal_unmatched['balanced']).sum()} out of {len(bal_unmatched)}",
    },
    {
        "Method":               "CEM",
        "N treated units":      int(total_treated_cem),
        "ATT (‰)":             round(cem_att_pm, 4),
        "CI lower (‰)":        round(cem_ci_lo_pm, 4),
        "CI upper (‰)":        round(cem_ci_hi_pm, 4),
        "p-value":              round(p_val_cem, 4),
        "Balanced covariates":  f"{(bal_cem['balanced']).sum() if len(bal_cem)>0 else 0} out of {len(COVARIATES)}",
    },
    {
        "Method":               "PSM",
        "N treated units":      n_pairs_psm,
        "ATT (‰)":             psm_res["ATT_pm"],
        "CI lower (‰)":        round(psm_res["CI_lo"] * 1000, 4),
        "CI upper (‰)":        round(psm_res["CI_hi"] * 1000, 4),
        "p-value":              psm_res["p_value"],
        "Balanced covariates":  f"{(bal_psm['balanced']).sum() if len(bal_psm)>0 else 0} out of {len(COVARIATES)}",
    },
])
print(summary.to_string(index=False))
# 【SI 素材输出 6】：核心汇总结果 CSV
summary.to_csv(os.path.join(OUT_DIR, "matching_results_summary.csv"), index=False, encoding="utf-8-sig")
print(f"\n✅ 数据处理完成！独立 SI 素材已全部保存。\n")


# ══════════════════════════════════════════════════════════════════════
# ★ 5. 生成正文用 Nature 风格 3-Panel 大图 (清爽版 Figure 1)
# ══════════════════════════════════════════════════════════════════════
print(">> 开始生成正文版 Nature 风格组合图 (Figure 1)...")

# Panel A 数据
ps_c = df_psm_cs.loc[df_psm_cs["treated"] == 0, "propensity_score"].values
ps_t = df_psm_cs.loc[df_psm_cs["treated"] == 1, "propensity_score"].values

# Panel B 数据 (正文图只展示 Before vs PSM After 以保清爽)
merged_bal = bal_unmatched[["covariate", "SMD"]].rename(columns={"SMD": "SMD_before"}).merge(
    bal_psm[["covariate", "SMD"]].rename(columns={"SMD": "SMD_after"}), on="covariate"
)
merged_bal["abs_SMD_before"] = merged_bal["SMD_before"].abs()
merged_bal["abs_SMD_after"] = merged_bal["SMD_after"].abs()
merged_bal = merged_bal.sort_values("abs_SMD_before", ascending=True)

real_cov_labels = [CLEAN_LABEL_MAP.get(c, c) for c in merged_bal["covariate"]]
real_smd_before = merged_bal["abs_SMD_before"].values
real_smd_after = merged_bal["abs_SMD_after"].values

# Panel C 数据 (展示 Unmatched, CEM, PSM 三者的 ATT)
real_methods = ["Unmatched", "CEM", "PSM"]
real_atts    = [unmatched_att, cem_att_pm, psm_res["ATT_pm"]]
real_ci_lo   = [unmatched_ci_lo, cem_ci_lo_pm, psm_res["CI_lo"]*1000]
real_ci_hi   = [unmatched_ci_hi, cem_ci_hi_pm, psm_res["CI_hi"]*1000]

# 画布基础配置 (与截图比例完全一致)
FIG_W, FIG_H = 7.5, 3.8
WIDTH_RATIOS = [1.0, 1.4, 0.8]
WSPACE = 0.45
CLR_CONTROL, CLR_PROTECTED = "#E66100", "#5D3A9B"
CLR_UNMATCHED, CLR_MATCHED = "#E66100", "#5D3A9B"

fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
gs  = gridspec.GridSpec(1, 3, width_ratios=WIDTH_RATIOS, wspace=WSPACE)

# ─── 【Panel a】 ───
ax1 = fig.add_subplot(gs[0])
ax1.hist(ps_c, bins=40, density=True, alpha=0.55, color=CLR_CONTROL, edgecolor="white", linewidth=0.5, label="Control", zorder=2)
ax1.hist(ps_t, bins=40, density=True, alpha=0.55, color=CLR_PROTECTED, edgecolor="white", linewidth=0.5, hatch="///", label="Protected Area", zorder=3)
ax1.set_xlabel("Propensity score")
ax1.set_ylabel("Density")
ax1.set_xlim(max(0, overlap_lo - 0.05), min(1, overlap_hi + 0.05))
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.legend(frameon=False, loc="upper right", fontsize=6.5)
ax1.text(-0.15, 1.05, "a", transform=ax1.transAxes, size=10, weight="bold")

# ─── 【Panel b】 ───
ax2 = fig.add_subplot(gs[1])
y_pos = np.arange(len(real_cov_labels))
ax2.axvline(0.1, color="#999999", linestyle="--", linewidth=0.8, zorder=1)
ax2.axvline(0.0, color="#dddddd", linestyle="-", linewidth=0.5, zorder=1)

for i in range(len(real_cov_labels)):
    ax2.plot([real_smd_after[i], real_smd_before[i]], [y_pos[i], y_pos[i]], color="#cccccc", linewidth=0.8, zorder=2)

ax2.scatter(real_smd_before, y_pos, marker="o", s=25, facecolors="none", edgecolors=CLR_UNMATCHED, linewidths=1.2, zorder=4)
ax2.scatter(real_smd_after, y_pos, marker="o", s=25, facecolors=CLR_MATCHED, edgecolors=CLR_MATCHED, linewidths=0.8, zorder=4)

ax2.set_yticks(y_pos)
ax2.set_yticklabels(real_cov_labels)
ax2.set_xlabel("Abs. Standardized Mean Difference")
ax2.set_xlim(-0.02, max(real_smd_before.max() + 0.05, 0.25))
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
ax2.text(-0.35, 1.05, "b", transform=ax2.transAxes, size=10, weight="bold")

# 放在子图内部下方的图例 (与图例要求一致，保持清爽)
h_thresh = mlines.Line2D([], [], color="#999999", linestyle="--", linewidth=0.8, label="SMD = 0.1")
h_unmatched = mlines.Line2D([], [], marker="o", color="none", markeredgecolor=CLR_UNMATCHED, markeredgewidth=1.2, markerfacecolor="none", markersize=6, label="Unmatched")
h_matched = mlines.Line2D([], [], marker="o", color="none", markeredgecolor=CLR_MATCHED, markeredgewidth=0.8, markerfacecolor=CLR_MATCHED, markersize=6, label="Matched (PSM)")
ax2.legend(handles=[h_thresh, h_unmatched, h_matched], loc="lower right", 
           fontsize=6.5, frameon=True, framealpha=0.92, edgecolor="#cccccc",
           handletextpad=0.4, borderpad=0.4, labelspacing=0.35)

# ─── 【Panel c】 ───
ax3 = fig.add_subplot(gs[2])
y_pos_c = np.arange(len(real_methods))[::-1]
ax3.axvline(0, color="black", linestyle="-", linewidth=0.8, zorder=1)

for i in range(len(real_methods)):
    ax3.plot([real_ci_lo[i], real_ci_hi[i]], [y_pos_c[i], y_pos_c[i]], color="#333333", linewidth=1.5, zorder=2)
    ax3.scatter(real_atts[i], y_pos_c[i], color=CLR_PROTECTED, s=45, edgecolors="white", linewidths=0.6, zorder=3)

ax3.set_yticks(y_pos_c)
ax3.set_yticklabels(real_methods)
ax3.set_xlabel("ATT on forest loss (‰)")
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
ax3.spines["left"].set_visible(False)
ax3.tick_params(axis="y", length=0)
ax3.text(-0.20, 1.05, "c", transform=ax3.transAxes, size=10, weight="bold")

# 正文主图保存
plt.tight_layout()
out_base = os.path.join(OUT_DIR, "Figure1_Nature_Style_Integrated")
for ext in ["png", "pdf", "tif"]:
    kw = dict(dpi=300, bbox_inches="tight", pad_inches=0.05, facecolor="white")
    if ext == "tif":
        fig.savefig(f"{out_base}.{ext}", **kw, format="tiff", pil_kwargs={"compression": "tiff_lzw"})
    else:
        fig.savefig(f"{out_base}.{ext}", **kw)
plt.close(fig)

print(f"✅ 全流程完成！所有文件均存入：{OUT_DIR}")
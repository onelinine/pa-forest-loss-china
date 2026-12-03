# -*- coding: utf-8 -*-
"""
特征工程脚本 v5（波段顺序修正后终版）
========================================
相对 v4 的核心改动（均源于波段错位修复）：

① INPUT_PARQUET → ml_dataset_bandfix_20260414_094827.parquet
② lst_diurnal_range 恢复启用
   （lst_day/night 均已是°C，物理可信，mean日夜差≈8.5°C）
③ water_deficit / et_pet_ratio 恢复启用
   （et_sum均值795mm/yr，pet_sum均值1420mm/yr，ET/PET=0.566，物理合理）
④ fire_count 数值更正：mean=0.009，max=26（不再是795）
   仍做 log1p（约50%为0，右偏），但阈值注释更新
⑤ vpd_mean 单位更正为 hPa（max≈12hPa），clip上限改为 15
⑥ on_road_flag 不再大量为1（dist_to_road_km 真实均值7km），保留但意义更小
⑦ dist_to_cropland_m 全为正值（max≈199km），无负值，删除 inside_cropland_flag
   inside_cropland_flag 相关代码移除，dist_to_cropland_abs 改为直接使用原列
⑧ population 真实 WorldPop 值（均值0.41人/km²，max=223），物理合理
⑨ 3.3 节 clip 范围全面更新
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['axes.unicode_minus'] = False
import seaborn as sns
import warnings, os
from datetime import datetime

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config  # noqa: E402
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════
# 路径配置
# ══════════════════════════════════════════════════════════════
RUN_TS        = datetime.now().strftime('%Y%m%d_%H%M%S')
INPUT_PARQUET = str(config.BANDFIX_PARQUET)
OUT_DIR       = str(config.DATA_ROOT / f"feature_engineering_{RUN_TS}")
os.makedirs(OUT_DIR, exist_ok=True)
print(f"📁 输出目录: {OUT_DIR}\n")

# ══════════════════════════════════════════════════════════════
# 列角色定义
# ══════════════════════════════════════════════════════════════
ID_COLS     = ['longitude', 'latitude', 'zone_id', 'year']
TARGET_COLS = ['loss_fraction', 'loss_binary_5pct', 'loss_binary_50pct']

WRI_CAT  = ['driver_code']
WRI_PROB = ['prob_perm_agri', 'prob_hard_commodity', 'prob_shifting_cult',
            'prob_logging', 'prob_wildfire', 'prob_settlements', 'prob_other_natural']

# ⚠️ 静态波段：跨年不变，tabular 模型可直接使用；
#    时序模型（LSTM/Transformer）应作为 pixel-level context 单独输入
STATIC_CONT = ['elevation', 'slope', 'pa_dist_km', 'province_id',
               'treecover2000', 'forest_age_proxy', 'agb_mean',
               'aspect_sin', 'aspect_cos',
               'dist_to_road_km', 'dist_to_cropland_m']

DYNAMIC_CONT = ['travel_time_min', 'population', 'population_land', 'nightlight',
                'lst_day_mean', 'lst_night_mean', 'et_sum', 'pet_sum',
                'ndvi_mean', 'evi_mean', 'fire_count', 'vpd_mean',
                'prior_year_loss', 'years_since_last_loss']

ALL_FEATURES = WRI_CAT + WRI_PROB + STATIC_CONT + DYNAMIC_CONT

# 右偏特征（log1p，同时保留原始值）
# fire_count：max=26，约50%为0，仍属右偏，log1p 有效
# dist_to_cropland_m：均值21km，max199km，正偏，适合log1p
LOG1P_COLS = ['travel_time_min', 'fire_count', 'pa_dist_km',
              'nightlight', 'dist_to_road_km', 'agb_mean',
              'population', 'dist_to_cropland_m']

# ══════════════════════════════════════════════════════════════
# 第一阶段：加载数据
# ══════════════════════════════════════════════════════════════
print("=" * 65)
print("  第一阶段：加载数据")
print("=" * 65)

df = pd.read_parquet(INPUT_PARQUET, engine='pyarrow')
print(f"✅ 加载完成：{len(df):,} 行 × {df.shape[1]} 列")
print(f"   年份范围: {df['year'].min()} - {df['year'].max()}")
print(f"   内存占用: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")

missing_cols = [c for c in ALL_FEATURES if c not in df.columns]
if missing_cols:
    print(f"\n⚠️ 以下列不存在，将被跳过: {missing_cols}")
    STATIC_CONT  = [c for c in STATIC_CONT  if c in df.columns]
    DYNAMIC_CONT = [c for c in DYNAMIC_CONT if c in df.columns]
    ALL_FEATURES = WRI_CAT + WRI_PROB + STATIC_CONT + DYNAMIC_CONT

# ══════════════════════════════════════════════════════════════
# 第二阶段：数据分布探索
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  第二阶段：数据分布探索")
print("=" * 65)

# ── 2.1 基础统计 ──
print("\n【各特征基础统计】")
numeric_feat = [c for c in ALL_FEATURES + TARGET_COLS
                if c in df.columns and df[c].dtype != 'category']
stats_df = df[numeric_feat].describe().T
stats_df['skewness'] = df[numeric_feat].skew()
stats_df['kurtosis'] = df[numeric_feat].kurt()
stats_df['nan_pct%'] = df[numeric_feat].isna().mean() * 100
print(stats_df[['count', 'mean', 'std', 'min', 'max',
                'skewness', 'kurtosis', 'nan_pct%']].to_string())
stats_df.to_csv(os.path.join(OUT_DIR, f"01_basic_stats_{RUN_TS}.csv"),
                encoding='utf-8-sig')

# ── 2.2 目标变量分布 ──
print("\n【目标变量分布】")
print(f"  loss_fraction > 0    : {(df['loss_fraction'] > 0).sum():>10,}"
      f"  ({(df['loss_fraction'] > 0).mean()*100:.2f}%)")
print(f"  loss_binary_5pct = 1 : {(df['loss_binary_5pct'] == 1).sum():>10,}"
      f"  ({(df['loss_binary_5pct'] == 1).mean()*100:.2f}%)")
print(f"  loss_binary_50pct= 1 : {(df['loss_binary_50pct']== 1).sum():>10,}"
      f"  ({(df['loss_binary_50pct']== 1).mean()*100:.2f}%)")
for col in ['loss_binary_5pct', 'loss_binary_50pct']:
    n_neg = (df[col] == 0).sum()
    n_pos = (df[col] == 1).sum()
    print(f"  {col} 负正比（scale_pos_weight 参考值）: {n_neg/n_pos:.1f}")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
lf_nonzero = df.loc[df['loss_fraction'] > 0, 'loss_fraction']
axes[0].hist(lf_nonzero, bins=100, color='steelblue', edgecolor='none')
axes[0].set_title(f'loss_fraction（非零部分, n={len(lf_nonzero):,}）')
axes[0].set_xlabel('loss_fraction')
axes[0].set_ylabel('像元数')
axes[1].bar(['无损失(0)', '有损失(>0)'],
            [(df['loss_fraction'] == 0).sum(), (df['loss_fraction'] > 0).sum()],
            color=['#2196F3', '#F44336'])
axes[1].set_title('loss_fraction 零/非零分布')
b5  = df['loss_binary_5pct'].value_counts().sort_index()
b50 = df['loss_binary_50pct'].value_counts().sort_index()
x = np.arange(2)
axes[2].bar(x - 0.2, b5.values,  width=0.4, label='b5pct',  color='#2196F3')
axes[2].bar(x + 0.2, b50.values, width=0.4, label='b50pct', color='#FF9800')
axes[2].set_xticks(x); axes[2].set_xticklabels(['0', '1'])
axes[2].set_title('二值目标变量分布'); axes[2].legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"02_target_distribution_{RUN_TS}.png"), dpi=150)
plt.show()
print("  ✅ 目标变量分布图已保存")

# ── 2.3 连续特征分布 ──
print("\n【连续特征分布可视化】")
cont_cols = [c for c in WRI_PROB + STATIC_CONT + DYNAMIC_CONT
             if c in df.columns and df[c].dtype != 'category'
             and c != 'province_id']
n_cols = 4
n_rows = int(np.ceil(len(cont_cols) / n_cols))
fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, n_rows * 3.5))
axes = axes.flatten()
for i, col in enumerate(cont_cols):
    data = df[col].dropna()
    axes[i].hist(data, bins=80, color='steelblue', edgecolor='none', alpha=0.8)
    axes[i].set_title(f'{col}\nskew={data.skew():.2f}', fontsize=9)
    axes[i].tick_params(labelsize=7)
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)
plt.suptitle('连续特征原始分布（波段顺序已修正）', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"03_feature_distributions_{RUN_TS}.png"),
            dpi=120, bbox_inches='tight')
plt.show()
print("  ✅ 特征分布图已保存")

# ── 2.4 异常值检测（IQR × 3）──
print("\n【异常值检测（IQR × 3）】")
outlier_report = []
check_cols = [c for c in DYNAMIC_CONT + STATIC_CONT
              if c in df.columns and df[c].dtype != 'category']
for col in check_cols:
    data = df[col].dropna()
    Q1, Q3 = data.quantile(0.25), data.quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 3 * IQR, Q3 + 3 * IQR
    n_out = ((data < lower) | (data > upper)).sum()
    pct   = n_out / len(data) * 100
    outlier_report.append({'feature': col, 'Q1': Q1, 'Q3': Q3,
                            'lower_3iqr': lower, 'upper_3iqr': upper,
                            'n_outliers': n_out, 'outlier_pct%': pct})
    if n_out > 0:
        print(f"  {col:25s} 异常值: {n_out:>8,} ({pct:.3f}%)  "
              f"范围外: [{lower:.2f}, {upper:.2f}]  "
              f"实际: [{data.min():.2f}, {data.max():.2f}]")
pd.DataFrame(outlier_report).to_csv(
    os.path.join(OUT_DIR, f"04_outlier_report_{RUN_TS}.csv"),
    index=False, encoding='utf-8-sig')
print("  ✅ 异常值报告已保存")

# ══════════════════════════════════════════════════════════════
# 第三阶段：缺失值处理 & 特殊值修正
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  第三阶段：缺失值处理 & 特殊值修正")
print("=" * 65)

df_fe = df.copy()

# ──────────────────────────────────────────────────────────────
# 3.0  特殊值修正
# ──────────────────────────────────────────────────────────────
print("\n【3.0 特殊值修正】")

# population = -1 → NaN（WorldPop：-1 = 水体/无人区 NoData）
n_pop_neg1 = (df_fe['population'] == -1).sum()
df_fe.loc[df_fe['population'] == -1, 'population'] = np.nan
print(f"  population = -1 → NaN: {n_pop_neg1:,} 行")

n_popland_neg1 = (df_fe['population_land'] == -1).sum()
if n_popland_neg1 > 0:
    df_fe.loc[df_fe['population_land'] == -1, 'population_land'] = np.nan
    print(f"  population_land = -1 → NaN: {n_popland_neg1:,} 行")

# dist_to_cropland_m：波段修正后均为正值（到耕地的正向距离，最大≈199km）
# 验证无负值
n_neg_crop = (df_fe['dist_to_cropland_m'] < 0).sum()
print(f"  dist_to_cropland_m < 0: {n_neg_crop:,} 行"
      f"  （预期为0，波段修正后均为正向距离）")
# 统一换算为 km，便于与 dist_to_road_km 同量纲比较
df_fe['dist_to_cropland_km'] = df_fe['dist_to_cropland_m'] / 1000.0
print(f"  → 已派生 dist_to_cropland_km（单位 km，mean="
      f"{df_fe['dist_to_cropland_km'].mean():.2f}km）")

# ──────────────────────────────────────────────────────────────
# 3.1  years_since_last_loss：业务语义填充
# ──────────────────────────────────────────────────────────────
print("\n【3.1 years_since_last_loss 业务语义填充】")
# NaN（28%）= 该像元在研究期内从未发生过森林损失
# 哨兵值 999 远大于真实最大值 23；ever_lost_flag 作为独立二值特征
n_never_lost = df_fe['years_since_last_loss'].isna().sum()
df_fe['ever_lost_flag'] = df_fe['years_since_last_loss'].notna().astype(np.uint8)
df_fe['years_since_last_loss'] = (
    df_fe['years_since_last_loss'].fillna(999).astype(np.float32)
)
print(f"  NaN 行数: {n_never_lost:,} ({n_never_lost/len(df_fe)*100:.1f}%)")
print(f"  ever_lost_flag: "
      f"0（从未损失）={( df_fe['ever_lost_flag']==0).sum():,}  "
      f"1（有记录）={(df_fe['ever_lost_flag']==1).sum():,}")

# ──────────────────────────────────────────────────────────────
# 3.2  常规缺失值填充
# ──────────────────────────────────────────────────────────────
print("\n【3.2 常规缺失值填充】")
impute_strategy = {
    'travel_time_min' : 'median_by_year',
    'lst_day_mean'    : 'median_by_year',
    'lst_night_mean'  : 'median_by_year',
    'et_sum'          : 'median_by_year',
    'pet_sum'         : 'median_by_year',
    'ndvi_mean'       : 'median_by_year',
    'evi_mean'        : 'median_by_year',
    'fire_count'      : 'median_by_year',   # max=26，约50%为0，中位数通常=0
    'vpd_mean'        : 'median_by_year',
    'population_land' : 'median_by_year',
    'population'      : 'median_by_province_year',
    'agb_mean'        : 'global_median',
    'aspect_sin'      : 'global_median',
    'aspect_cos'      : 'global_median',
}
impute_strategy = {k: v for k, v in impute_strategy.items() if k in df_fe.columns}
nan_before = df_fe[list(impute_strategy.keys())].isna().sum()

for col, strategy in impute_strategy.items():
    if strategy == 'median_by_year':
        med = df_fe.groupby('year')[col].transform('median')
        df_fe[col] = df_fe[col].fillna(med)
    elif strategy == 'median_by_province_year':
        med = df_fe.groupby(['province_id', 'year'])[col].transform('median')
        df_fe[col] = df_fe[col].fillna(med)
        df_fe[col] = df_fe[col].fillna(df_fe[col].median())
    elif strategy == 'global_median':
        df_fe[col] = df_fe[col].fillna(df_fe[col].median())

nan_after = df_fe[list(impute_strategy.keys())].isna().sum()
print(f"  {'特征':25s} {'填充前':>10} {'填充后':>10}  策略")
print("  " + "-" * 65)
for col in impute_strategy:
    print(f"  {col:25s} {nan_before[col]:>10,} {nan_after[col]:>10,}"
          f"  {impute_strategy[col]}")

# ──────────────────────────────────────────────────────────────
# 3.3  极端值截断（基于已知物理范围或分位数）
# ──────────────────────────────────────────────────────────────
print("\n【3.3 极端值截断】")

# vpd_mean：hPa，实测 max≈12hPa，取 p99.9 容忍极端干热
vpd_upper = df_fe['vpd_mean'].quantile(0.999)
df_fe['vpd_mean'] = df_fe['vpd_mean'].clip(lower=0, upper=vpd_upper)
print(f"  vpd_mean（hPa）       → [0, {vpd_upper:.2f}]  (p99.9={vpd_upper:.2f}hPa)")

# nightlight：VIIRS，max≈95.7，城市核心区极大值截断
nl_upper = df_fe['nightlight'].quantile(0.999)
df_fe['nightlight'] = df_fe['nightlight'].clip(lower=0, upper=nl_upper)
print(f"  nightlight            → [0, {nl_upper:.2f}]")

# population：WorldPop，max=223人/km²，截断城区边缘极高值
pop_upper = df_fe['population'].quantile(0.999)
df_fe['population'] = df_fe['population'].clip(lower=0, upper=pop_upper)
print(f"  population            → [0, {pop_upper:.4f}]  people/km²")

# dist_to_cropland_km：max≈199km，截断（上限250km为MAX_DIST_M）
dc_upper = df_fe['dist_to_cropland_km'].quantile(0.999)
df_fe['dist_to_cropland_km'] = df_fe['dist_to_cropland_km'].clip(lower=0, upper=dc_upper)
print(f"  dist_to_cropland_km  → [0, {dc_upper:.2f}]  km")

# et_sum：mm/yr，截断极端值（干旱年份全年ET几乎为0）
et_upper = df_fe['et_sum'].quantile(0.999)
df_fe['et_sum'] = df_fe['et_sum'].clip(lower=0, upper=et_upper)
print(f"  et_sum                → [0, {et_upper:.2f}]  mm/yr")

print("  ✅ 极端值截断完成")

# ══════════════════════════════════════════════════════════════
# 第四阶段：特征变换
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  第四阶段：特征变换")
print("=" * 65)

# ── 4.1 log1p 变换（保留原始列，新增 _log1p 派生列）──
print("\n  【log1p 变换】保留原始值 + 新增 _log1p 派生列")
LOG1P_COLS_actual = [c for c in LOG1P_COLS if c in df_fe.columns]

for col in LOG1P_COLS_actual:
    new_col = f'{col}_log1p'
    df_fe[new_col] = np.log1p(df_fe[col])
    orig_skew = df_fe[col].skew()
    new_skew  = df_fe[new_col].skew()
    print(f"  {col:30s} → {new_col:35s}  "
          f"偏度: {orig_skew:+.2f} → {new_skew:+.2f}")

# ── 4.2 province_id → category ──
df_fe['province_id'] = df_fe['province_id'].astype('category')
print("\n  ✅ province_id → category 类型")

# ── 4.3 driver_code 独热编码 ──
print("\n  【driver_code 独热编码】")
DRIVER_LABELS = {
    0: 'no_loss',        1: 'perm_agri',
    2: 'hard_commodity', 3: 'shifting_cult',
    4: 'logging',        5: 'wildfire',
    6: 'settlements',    7: 'other_natural'
}
df_fe['driver_code'] = df_fe['driver_code'].fillna(0).astype(int)
for code, label in DRIVER_LABELS.items():
    df_fe[f'driver_{label}'] = (df_fe['driver_code'] == code).astype(np.uint8)
    cnt = df_fe[f'driver_{label}'].sum()
    print(f"  driver_{label:20s}: {cnt:>10,} ({cnt/len(df_fe)*100:.2f}%)")

# ── 4.4 时间特征 ──
print("\n  【时间特征】")
df_fe['year_norm'] = (df_fe['year'] - 2001) / (2024 - 2001)
df_fe['decade']    = ((df_fe['year'] - 2001) // 5).astype(int)
print(f"  year_norm: [{df_fe['year_norm'].min():.2f}, {df_fe['year_norm'].max():.2f}]")
print(f"  decade 分布:\n{df_fe['decade'].value_counts().sort_index().to_string()}")

# ── 4.5 地形交互特征 ──
print("\n  【地形交互特征】")
df_fe['elev_slope_interact'] = df_fe['elevation'] * df_fe['slope'] / 1000
df_fe['elev_bin'] = pd.cut(
    df_fe['elevation'],
    bins=[-np.inf, 500, 1000, 2000, 3000, np.inf],
    labels=['<500m', '500-1k', '1k-2k', '2k-3k', '>3k']
)
print(f"  海拔分段分布:\n{df_fe['elev_bin'].value_counts().sort_index().to_string()}")

# ── 4.6 气候派生特征 ──
print("\n  【气候派生特征】")

# ✅ lst_diurnal_range：波段修正后两列均为°C，物理可信，正式启用
# lst_day_mean 均值≈16°C，lst_night_mean 均值≈8°C，日夜差≈8.5°C 合理
df_fe['lst_diurnal_range'] = df_fe['lst_day_mean'] - df_fe['lst_night_mean']
dtr_mean = df_fe['lst_diurnal_range'].mean()
dtr_min  = df_fe['lst_diurnal_range'].min()
dtr_max  = df_fe['lst_diurnal_range'].max()
print(f"  ✅ lst_diurnal_range（日夜温差°C）: "
      f"mean={dtr_mean:.2f}  min={dtr_min:.2f}  max={dtr_max:.2f}")
# 裁切异常（LST 云污染残留可能导致极端负值）
df_fe['lst_diurnal_range'] = df_fe['lst_diurnal_range'].clip(lower=-5, upper=40)

# ✅ water_deficit：波段修正后 ET/PET 单位一致（mm/yr），物理可信
df_fe['water_deficit'] = df_fe['pet_sum'] - df_fe['et_sum']
wdef_mean = df_fe['water_deficit'].mean()
print(f"  ✅ water_deficit（mm/yr）: mean={wdef_mean:.2f}"
      f"  （正值=大气需水未满足→干旱，合理）")

# ✅ et_pet_ratio：ET/PET 中位比=0.566，物理合理，正式启用
df_fe['et_pet_ratio'] = (
    df_fe['et_sum'] / df_fe['pet_sum'].replace(0, np.nan)
).clip(0, 1).fillna(0.0)
n_etr_nan = df_fe['et_pet_ratio'].isna().sum()
assert n_etr_nan == 0, f"et_pet_ratio 仍有 {n_etr_nan} 个 NaN！"
print(f"  ✅ et_pet_ratio: mean={df_fe['et_pet_ratio'].mean():.3f}  NaN={n_etr_nan}")

# ── 4.7 保护区距离分级 ──
df_fe['pa_dist_bin'] = pd.cut(
    df_fe['pa_dist_km'],
    bins=[-0.1, 5, 15, 30, 60, np.inf],
    labels=['<5km', '5-15km', '15-30km', '30-60km', '>60km']
)
print(f"\n  保护区距离分级:\n"
      f"{df_fe['pa_dist_bin'].value_counts().sort_index().to_string()}")

# ── 4.8 耕地距离分级（波段修正后全为正值，单位km）──
print("\n  【耕地接近度分级（km）】")
bins_crop   = [-0.1, 5, 20, 50, 100, np.inf]
labels_crop = ['<5km', '5-20km', '20-50km', '50-100km', '>100km']
df_fe['cropland_prox_bin'] = pd.cut(
    df_fe['dist_to_cropland_km'],
    bins=bins_crop,
    labels=labels_crop
)
print(f"  耕地接近度分布:\n"
      f"{df_fe['cropland_prox_bin'].value_counts().sort_index().to_string()}")

# ── 4.9 dist_to_road_km：on_road_flag ──
# 波段修正后 dist_to_road_km 均值=7km，真实道路距离，on_road_flag（=0km）较少
df_fe['on_road_flag'] = (df_fe['dist_to_road_km'] == 0).astype(np.uint8)
on_road_pct = df_fe['on_road_flag'].mean() * 100
print(f"\n  on_road_flag（dist_to_road=0km）: "
      f"{df_fe['on_road_flag'].sum():,} 像元 ({on_road_pct:.2f}%)")
print(f"  （波段修正后真实道路距离，on_road_flag 占比较小，仍作辅助特征保留）")

# ── 4.10 forest_age_proxy 自适应分桶 ──
print("\n  【forest_age_proxy 自适应分桶】")
if 'forest_age_proxy' in df_fe.columns:
    p10 = float(df_fe['forest_age_proxy'].quantile(0.10))
    p25 = float(df_fe['forest_age_proxy'].quantile(0.25))
    p50 = float(df_fe['forest_age_proxy'].quantile(0.50))
    p75 = float(df_fe['forest_age_proxy'].quantile(0.75))
    print(f"  分位数 p10={p10:.2f}, p25={p25:.2f}, "
          f"p50={p50:.2f}, p75={p75:.2f}")
    raw_bins = [-0.001, p10, p25, p50, p75, 100.001]
    fa_bins  = sorted(set(raw_bins))
    label_pool = ['very_low', 'low', 'medium', 'high', 'very_high']
    fa_labels  = label_pool[: len(fa_bins) - 1]
    print(f"  去重后实际 bins ({len(fa_bins)} 个): {[round(b,3) for b in fa_bins]}")
    df_fe['forest_age_bin'] = pd.cut(
        df_fe['forest_age_proxy'],
        bins=fa_bins, labels=fa_labels, duplicates='drop'
    )
    print(f"  分桶结果:\n"
          f"{df_fe['forest_age_bin'].value_counts().sort_index().to_string()}")

# ── 4.11 坡向（圆形编码，直接保留）──
print("\n  aspect_sin / aspect_cos：保留圆形编码（已适配 ML 算法）")

# ══════════════════════════════════════════════════════════════
# 第五阶段：相关性分析
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  第五阶段：相关性分析")
print("=" * 65)

corr_cols = (
    WRI_PROB +
    ['elevation', 'slope', 'pa_dist_km', 'elev_slope_interact',
     'treecover2000', 'forest_age_proxy', 'agb_mean',
     'aspect_sin', 'aspect_cos',
     'dist_to_cropland_km', 'dist_to_road_km', 'on_road_flag'] +
    ['lst_day_mean', 'lst_night_mean', 'lst_diurnal_range',
     'et_sum', 'pet_sum', 'water_deficit', 'et_pet_ratio',
     'ndvi_mean', 'evi_mean', 'vpd_mean'] +
    [c for c in df_fe.columns if c.endswith('_log1p')] +
    ['years_since_last_loss', 'ever_lost_flag', 'prior_year_loss',
     'population', 'population_land', 'nightlight',
     'year_norm', 'decade']
)
corr_cols = [c for c in corr_cols
             if c in df_fe.columns and df_fe[c].dtype != 'category']
corr_cols = list(dict.fromkeys(corr_cols))

sample_n  = min(500_000, len(df_fe))
df_sample = df_fe[corr_cols + TARGET_COLS].sample(n=sample_n, random_state=42)
print(f"\n  （相关性分析使用 {sample_n:,} 行随机样本）")

corr_with_target = {}
for target in TARGET_COLS:
    corr_with_target[target] = (
        df_sample[corr_cols + [target]].corr()[target].drop(target)
    )
corr_df = pd.DataFrame(corr_with_target).sort_values('loss_fraction', ascending=False)
print("\n  与目标变量的 Pearson 相关系数（按 loss_fraction 排序）：")
print(corr_df.to_string())
corr_df.to_csv(os.path.join(OUT_DIR, f"05_target_correlation_{RUN_TS}.csv"),
               encoding='utf-8-sig')

top_features = corr_df['loss_fraction'].abs().nlargest(20).index.tolist()
corr_matrix  = df_sample[top_features + ['loss_fraction']].corr()
fig, ax = plt.subplots(figsize=(14, 11))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
            cmap='RdBu_r', center=0, vmin=-1, vmax=1,
            ax=ax, annot_kws={'size': 7})
ax.set_title('Top 20 特征相关性热力图', fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"06_correlation_heatmap_{RUN_TS}.png"), dpi=130)
plt.show()
print("  ✅ 相关性热力图已保存")

fig, axes = plt.subplots(1, 2, figsize=(16, 9))
for ax, target in zip(axes, ['loss_fraction', 'loss_binary_5pct']):
    data   = corr_df[target].sort_values()
    colors = ['#F44336' if v > 0 else '#2196F3' for v in data.values]
    ax.barh(data.index, data.values, color=colors)
    ax.axvline(0, color='black', lw=0.8)
    ax.set_title(f'各特征与 {target} 的相关系数', fontsize=11)
    ax.set_xlabel('Pearson r'); ax.tick_params(labelsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"07_correlation_bar_{RUN_TS}.png"), dpi=130)
plt.show()
print("  ✅ 相关性条形图已保存")

fig, axes = plt.subplots(len(LOG1P_COLS_actual), 2,
                         figsize=(12, len(LOG1P_COLS_actual) * 2.5))
if len(LOG1P_COLS_actual) == 1:
    axes = axes.reshape(1, -1)
for i, col in enumerate(LOG1P_COLS_actual):
    axes[i, 0].hist(df_fe[col].dropna(), bins=80,
                    color='#FF9800', edgecolor='none', alpha=0.8)
    axes[i, 0].set_title(f'{col} 原始  skew={df_fe[col].skew():.2f}', fontsize=9)
    axes[i, 1].hist(df_fe[f'{col}_log1p'].dropna(), bins=80,
                    color='#4CAF50', edgecolor='none', alpha=0.8)
    axes[i, 1].set_title(
        f'{col}_log1p  skew={df_fe[f"{col}_log1p"].skew():.2f}', fontsize=9)
plt.suptitle('log1p 变换前后分布对比', fontsize=12, y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, f"08_log1p_comparison_{RUN_TS}.png"),
            dpi=130, bbox_inches='tight')
plt.show()
print("  ✅ 变换对比图已保存")

# ══════════════════════════════════════════════════════════════
# 第六阶段：确定最终特征集 & 保存
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("  第六阶段：确定最终特征集 & 保存")
print("=" * 65)

STATIC_FEATURES = (
    WRI_PROB +
    [f'driver_{v}' for v in DRIVER_LABELS.values()] +
    ['elevation', 'slope', 'elev_slope_interact'] +
    ['aspect_sin', 'aspect_cos'] +
    ['treecover2000', 'forest_age_proxy',
     'agb_mean', 'agb_mean_log1p'] +
    ['pa_dist_km',          'pa_dist_km_log1p',
     'dist_to_road_km',     'dist_to_road_km_log1p',     'on_road_flag',
     'dist_to_cropland_km', 'dist_to_cropland_km_log1p']
    # 说明：dist_to_cropland_m（原始米）保留在数据中可用；
    #       dist_to_cropland_km 是换算版，特征集以 km 版为主
)

DYNAMIC_FEATURES = (
    # 气候（全部启用，波段修正后单位已确认）
    ['lst_day_mean', 'lst_night_mean', 'lst_diurnal_range',
     'et_sum', 'pet_sum', 'water_deficit', 'et_pet_ratio',
     'ndvi_mean', 'evi_mean',
     'vpd_mean',                           # 单位 hPa
     'fire_count', 'fire_count_log1p'] +   # max=26，原始+log1p
    # 社会经济
    ['population',      'population_log1p',
     'population_land',
     'nightlight',      'nightlight_log1p',
     'travel_time_min', 'travel_time_min_log1p'] +
    # 历史损失
    ['years_since_last_loss', 'ever_lost_flag', 'prior_year_loss'] +
    # 时间
    ['year_norm', 'decade']
)

STATIC_FEATURES  = [c for c in STATIC_FEATURES  if c in df_fe.columns]
DYNAMIC_FEATURES = [c for c in DYNAMIC_FEATURES if c in df_fe.columns]
FINAL_FEATURES   = STATIC_FEATURES + DYNAMIC_FEATURES

FINAL_KEEP_RAW = ID_COLS + TARGET_COLS + FINAL_FEATURES
seen = set(); FINAL_KEEP = []
for c in FINAL_KEEP_RAW:
    if c not in seen and c in df_fe.columns:
        seen.add(c); FINAL_KEEP.append(c)

df_out = df_fe[FINAL_KEEP].copy()

assert df_out.columns.is_unique, \
    f"仍有重复列名: {df_out.columns[df_out.columns.duplicated()].tolist()}"
print(f"\n  ✅ 列名唯一性验证通过")
print(f"  静态特征数: {len(STATIC_FEATURES)}")
print(f"  动态特征数: {len(DYNAMIC_FEATURES)}")
print(f"  合计特征数: {len(FINAL_FEATURES)}")
print(f"  最终数据集: {len(df_out):,} 行 × {df_out.shape[1]} 列")

print(f"\n  【静态特征列表】")
for i, col in enumerate(STATIC_FEATURES, 1):
    print(f"    {i:>3}. {col}")
print(f"\n  【动态特征列表】")
for i, col in enumerate(DYNAMIC_FEATURES, 1):
    print(f"    {i:>3}. {col}")

final_nan = df_out[FINAL_FEATURES].isna().sum()
if final_nan.sum() == 0:
    print("\n  ✅ 最终数据集：无缺失值")
else:
    print("\n  ⚠️ 仍有缺失值：")
    print(final_nan[final_nan > 0].to_string())

OUTPUT_PARQUET = os.path.join(OUT_DIR, f"ml_features_final_{RUN_TS}.parquet")
df_out.to_parquet(OUTPUT_PARQUET, index=False, compression='snappy')
final_mb = os.path.getsize(OUTPUT_PARQUET) / 1024 / 1024
print(f"\n  📦 最终特征文件: {OUTPUT_PARQUET}  ({final_mb:.1f} MB)")

# 类别不平衡参考
imbalance_info = {}
for col in TARGET_COLS:
    if df_out[col].nunique() == 2:
        n_neg = (df_out[col] == 0).sum()
        n_pos = (df_out[col] == 1).sum()
        imbalance_info[col] = {
            'n_negative'      : int(n_neg),
            'n_positive'      : int(n_pos),
            'scale_pos_weight': round(n_neg / n_pos, 2) if n_pos > 0 else None,
            'pos_rate%'       : round(n_pos / len(df_out) * 100, 4)
        }
pd.DataFrame(imbalance_info).T.to_csv(
    os.path.join(OUT_DIR, f"10_class_imbalance_ref_{RUN_TS}.csv"),
    encoding='utf-8-sig')
print(f"\n  📋 类别不平衡参考（XGBoost scale_pos_weight）：")
for col, info in imbalance_info.items():
    print(f"     {col}: scale_pos_weight={info['scale_pos_weight']}"
          f"  正例率={info['pos_rate%']}%")

# 特征元数据
meta_rows = []
for col in FINAL_FEATURES:
    is_log = col.endswith('_log1p')
    orig   = col.replace('_log1p', '') if is_log else col
    ftype  = ('WRI_prob'              if col in WRI_PROB
              else 'driver_onehot'    if col.startswith('driver_')
              else 'static_terrain'   if col in ['elevation', 'slope',
                                                  'elev_slope_interact',
                                                  'aspect_sin', 'aspect_cos']
              else 'static_vegetation'if orig in ['treecover2000',
                                                   'forest_age_proxy', 'agb_mean']
              else 'static_spatial'   if any(x in col for x in
                                             ['pa_dist', 'road', 'cropland'])
              else 'dynamic_climate'  if orig in ['lst_day_mean', 'lst_night_mean',
                                                   'lst_diurnal_range',
                                                   'et_sum', 'pet_sum',
                                                   'water_deficit', 'et_pet_ratio',
                                                   'ndvi_mean', 'evi_mean',
                                                   'vpd_mean', 'fire_count']
              else 'dynamic_socioeco' if any(x in col for x in
                                             ['population', 'nightlight', 'travel'])
              else 'dynamic_history'  if col in ['years_since_last_loss',
                                                  'ever_lost_flag', 'prior_year_loss']
              else 'temporal')
    meta_rows.append({
        'feature'     : col,
        'type'        : ftype,
        'is_static'   : col in STATIC_FEATURES,
        'is_log1p'    : is_log,
        'original_col': orig,
        'unit'        : ('°C' if 'lst' in col
                         else 'mm/yr' if col in ['et_sum','pet_sum','water_deficit']
                         else 'hPa'   if col == 'vpd_mean'
                         else 'km'    if 'km' in col
                         else '[-]'   if col in ['ndvi_mean','evi_mean','et_pet_ratio']
                         else ''),
        'note'        : ('树模型建议使用 log1p 版；线性模型两版本选一' if is_log
                         else '可与对应 log1p 版配合使用'
                         if f'{col}_log1p' in FINAL_FEATURES else '')
    })
meta_df = pd.DataFrame(meta_rows)
meta_df.to_csv(os.path.join(OUT_DIR, f"09_feature_metadata_{RUN_TS}.csv"),
               index=False, encoding='utf-8-sig')
print(f"  📋 特征元数据已保存（含 unit / is_log1p / original_col 字段）")

print(f"\n{'='*65}")
print(f"  ✅ 特征工程（v5）全部完成！")
print(f"  数据来源: ml_dataset_bandfix_20260414_094827.parquet")
print(f"  输出目录: {OUT_DIR}")
print(f"  新增特征: lst_diurnal_range / water_deficit / et_pet_ratio")
print(f"             dist_to_cropland_km / dist_to_cropland_km_log1p")
print(f"{'='*65}")
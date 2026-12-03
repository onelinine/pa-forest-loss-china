# -*- coding: utf-8 -*-
"""
[方案 A] append_province_pa_attrs_methodA.py
==========================================================
核心逻辑:不依赖任何 inside_pa_flag,完全用 sjoin within 做几何判定
        (用 PA 矢量多边形精确判定"这个点是否真的落在某个 PA 内部")

在 61 列 feature_engineering parquet 基础上追加空间协变量

输入: ml_features_final_20260414_103528.parquet (61 列, 4164 万行)
输出: ml_features_final_with_province_pa_methodA_<TS>.parquet (68 列)

[核心原则]
  1. 不重做特征工程,不动原有 61 列任何内容
  2. 原 pa_dist_km (GEE 版) 改名为 pa_dist_km_gee
     原 pa_dist_km_log1p 改名为 pa_dist_km_gee_log1p
  3. 新增矢量版距离 pa_dist_km_vec
  4. 两个距离版本都保留

[方案 A 特有改动]
  【A-修改】第 5 步彻底重写:先 sjoin within 判定 PA 内外,然后:
            - within 匹配成功的点:赋属性 + 距离=0
            - within 未匹配的点:用 sjoin_nearest 找最近 PA + 距离
           不再依赖 inside_pa_flag 字段 (不管它存不存在)

新增 7 列:
  - pixel_province
  - pa_保护区名称 / pa_级别 / pa_类型 / pa_面积 / pa_始建时间
  - pa_dist_km_vec
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
from datetime import datetime
import psutil
import warnings

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import config  # noqa: E402
warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════
# 0. 路径配置
# ══════════════════════════════════════════════════════════════

INPUT_PARQUET = str(config.FEATURE_PARQUET)

PATH_PROVINCE = str(config.PROVINCE_SHP)
PATH_PA       = str(config.PA_SHP)

PA_KEEP_COLS = ["保护区名称", "级别", "类型", "面积", "始建时间"]

OUT_DIR   = os.path.dirname(INPUT_PARQUET)
TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_PARQUET = os.path.join(
    OUT_DIR, f"ml_features_final_with_province_pa_methodA_{TIMESTAMP}.parquet"
)


# ══════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════
def print_mem(label=""):
    p = psutil.Process(os.getpid())
    mem_mb = p.memory_info().rss / 1024 / 1024
    print(f"  [内存|{label}] 进程: {mem_mb:.0f} MB")


# ══════════════════════════════════════════════════════════════
# 1. 读取 61 列 parquet
# ══════════════════════════════════════════════════════════════
print("=" * 65)
print(f"[方案 A] 1. 读取 61 列特征工程 parquet")
print("=" * 65)
print_mem("开始")

df = pd.read_parquet(INPUT_PARQUET)
print(f"  ✓ 输入: {os.path.basename(INPUT_PARQUET)}")
print(f"  ✓ 总行数: {len(df):,}  总列数: {len(df.columns)}")
print(f"  ✓ 年份范围: {df['year'].min()} - {df['year'].max()}")
print_mem("读完parquet")


# ══════════════════════════════════════════════════════════════
# 2. 预处理 —— 把原 GEE 版 pa_dist_km 改名
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("2. 重命名原 GEE 版距离字段")
print("=" * 65)

rename_map = {}
if 'pa_dist_km' in df.columns:
    rename_map['pa_dist_km'] = 'pa_dist_km_gee'
if 'pa_dist_km_log1p' in df.columns:
    rename_map['pa_dist_km_log1p'] = 'pa_dist_km_gee_log1p'

if rename_map:
    df = df.rename(columns=rename_map)
    for old, new in rename_map.items():
        print(f"  ✓ {old}  →  {new}")
else:
    print("  ⚠️  未找到 pa_dist_km / pa_dist_km_log1p 字段,跳过重命名")


# ══════════════════════════════════════════════════════════════
# 3. 提取 unique (lon, lat) —— 【A-修改】不再依赖 inside_pa_flag
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("3. 提取唯一坐标点 [方案 A: 不依赖任何预先标签]")
print("=" * 65)

# 【A-修改】方案 A 完全不依赖 inside_pa_flag,只用坐标去重
unique_pts = (
    df[['longitude', 'latitude']]
    .drop_duplicates()
    .reset_index(drop=True)
)
print(f"  ✓ 唯一坐标数: {len(unique_pts):,}  "
      f"(相对 {len(df):,} 行压缩 ~{len(df)/len(unique_pts):.1f} 倍)")
print(f"  ✓ 方案 A 将通过 sjoin within 自主判定内外关系")
print_mem("构建unique点")


# ══════════════════════════════════════════════════════════════
# 4. 空间连接 —— 省份
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("4. 空间连接:省份信息")
print("=" * 65)

prov_gdf = gpd.read_file(PATH_PROVINCE).to_crs("EPSG:4326")
prov_col = next(
    (c for c in ["name", "NAME", "省", "PROV_NAME", "province"]
     if c in prov_gdf.columns),
    None
)
if prov_col is None:
    raise ValueError(f"省份矢量中找不到省名字段,实际列: {prov_gdf.columns.tolist()}")
print(f"  省名字段: {prov_col}")

gdf_pts = gpd.GeoDataFrame(
    unique_pts,
    geometry=gpd.points_from_xy(unique_pts['longitude'], unique_pts['latitude']),
    crs="EPSG:4326"
)

print("  正在执行 sjoin (intersects)...")
join_prov = gpd.sjoin(
    gdf_pts,
    prov_gdf[[prov_col, "geometry"]],
    how="left",
    predicate="intersects"
)
join_prov = join_prov[~join_prov.index.duplicated(keep='first')]
unique_pts['pixel_province'] = join_prov[prov_col].fillna("Unknown").values

n_known = (unique_pts['pixel_province'] != 'Unknown').sum()
print(f"  ✓ 省份匹配完成: {n_known:,}/{len(unique_pts):,} "
      f"({n_known/len(unique_pts)*100:.2f}%) 成功匹配")
print_mem("省份连接完")


# ══════════════════════════════════════════════════════════════
# 5. 空间连接 —— 【A-修改】sjoin within 判定 + 差异化赋值
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("5. 空间连接:保护区属性 [方案 A: sjoin within 主导]")
print("=" * 65)

pa_gdf = gpd.read_file(PATH_PA)
pa_gdf_proj = pa_gdf.to_crs("EPSG:4508")   # 等积投影用于距离
pa_gdf_wgs  = pa_gdf.to_crs("EPSG:4326")

real_pa_cols = [c for c in PA_KEEP_COLS if c in pa_gdf.columns]
missing = set(PA_KEEP_COLS) - set(real_pa_cols)
if missing:
    print(f"  ⚠️  以下字段在保护区矢量中不存在,已跳过: {missing}")
print(f"  保留的保护区属性: {real_pa_cols}")

# 初始化列
for c in real_pa_cols:
    unique_pts[f"pa_{c}"] = None
unique_pts["pa_dist_km_vec"] = np.nan
# 方案 A 自己产出一个 within 判定列 (供后续 CEM 代码使用 / 与 zone_id 对比)
unique_pts["pa_inside_vec"] = 0

gdf_pts_proj = gdf_pts.to_crs("EPSG:4508")

# ── 5a'. 【A-修改】第一步:用 sjoin within 判定 PA 内外 ──────
print(f"\n  [5a'] 用 sjoin within 判定每个点是否在 PA 多边形内部")
print(f"         (这是 WGS84 经纬度空间的几何包含判定)")
j_within = gpd.sjoin(
    gdf_pts,
    pa_gdf_wgs[real_pa_cols + ['geometry']],
    how="left",
    predicate="within"
)
j_within = j_within[~j_within.index.duplicated(keep='first')]

# within 匹配成功的点 = 几何上在 PA 内部
inside_mask = j_within['index_right'].notna()
n_inside = inside_mask.sum()
n_outside = (~inside_mask).sum()
print(f"         ✓ sjoin within 判定:")
print(f"           PA 内 (within 匹配):  {n_inside:>10,} "
      f"({n_inside/len(unique_pts)*100:.2f}%)")
print(f"           PA 外 (within 未匹配):{n_outside:>10,} "
      f"({n_outside/len(unique_pts)*100:.2f}%)")

# 对 within 匹配成功的点:赋 PA 属性 + 距离=0
if n_inside > 0:
    for c in real_pa_cols:
        unique_pts.loc[inside_mask.values, f"pa_{c}"] = j_within.loc[inside_mask, c].values
    unique_pts.loc[inside_mask.values, "pa_dist_km_vec"] = 0.0
    unique_pts.loc[inside_mask.values, "pa_inside_vec"] = 1
    print(f"         ✓ {n_inside:,} 个内部点属性赋值完成")


# ── 5b'. 【A-修改】第二步:外部点用 sjoin_nearest 找最近 PA ──
outside_mask = ~inside_mask
print(f"\n  [5b'] 对 {n_outside:,} 个 within 未匹配的点使用 sjoin_nearest")
print(f"         (这一步耗时最大,预计 10-30 分钟)")
if n_outside > 0:
    j_out = gpd.sjoin_nearest(
        gdf_pts_proj.loc[outside_mask.values],
        pa_gdf_proj[real_pa_cols + ['geometry']],
        how="left",
        distance_col="_dist_m"
    )
    j_out = j_out[~j_out.index.duplicated(keep='first')]
    for c in real_pa_cols:
        unique_pts.loc[outside_mask.values, f"pa_{c}"] = j_out[c].values
    unique_pts.loc[outside_mask.values, "pa_dist_km_vec"] = j_out["_dist_m"].values / 1000.0
    print(f"         ✓ {n_outside:,} 个外部点最近 PA 属性 + 距离赋值完成")

print_mem("保护区连接完")


# ══════════════════════════════════════════════════════════════
# 5.5 【方案 A 新增】 诊断:sjoin within 判定 vs zone_id==1
#      这是最重要的对比输出,让你看到两种定义差异多大
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("5.5 诊断: sjoin within 判定 vs zone_id==1 一致性对比")
print("=" * 65)

if 'zone_id' in df.columns:
    # 把 zone_id 的像素级信息取出来
    zone_uq = (
        df[['longitude', 'latitude', 'zone_id']]
        .groupby(['longitude', 'latitude'], as_index=False)
        ['zone_id']
        .first()
    )
    uq_with_zone = unique_pts.merge(
        zone_uq, on=['longitude', 'latitude'], how='left'
    )
    uq_with_zone['zone1_flag'] = (uq_with_zone['zone_id'] == 1).astype(int)

    ct = pd.crosstab(
        uq_with_zone['pa_inside_vec'],
        uq_with_zone['zone1_flag'],
        margins=True,
        margins_name='Total'
    )
    ct.index.name = 'sjoin_within (方案A)'
    ct.columns.name = 'zone_id==1 (方案B)'
    print("\n  交叉表 (唯一像素级):")
    print(ct.to_string())

    a_in_b_out = ((uq_with_zone['pa_inside_vec'] == 1) &
                  (uq_with_zone['zone1_flag'] == 0)).sum()
    a_out_b_in = ((uq_with_zone['pa_inside_vec'] == 0) &
                  (uq_with_zone['zone1_flag'] == 1)).sum()
    total = len(uq_with_zone)
    disagree = a_in_b_out + a_out_b_in

    print(f"\n  A 判 inside 但 B 判 outside: {a_in_b_out:>6,} "
          f"({a_in_b_out/total*100:.3f}%)")
    print(f"  A 判 outside 但 B 判 inside: {a_out_b_in:>6,} "
          f"({a_out_b_in/total*100:.3f}%)")
    print(f"  两方案总分歧: {disagree:>6,} / {total:,} "
          f"({disagree/total*100:.3f}%)")
    if disagree / total < 0.01:
        print(f"  ✅ 分歧 < 1%: 两方案等价,论文可放心用 zone_id 讲故事")
    elif disagree / total < 0.05:
        print(f"  ⚠️  分歧 1-5%: 微小差异,CEM 结果应该稳健")
    else:
        print(f"  ❌ 分歧 > 5%: 差异显著,需要在 Methods 里说明 PA 数据源")
else:
    print("  ⚠️  parquet 里没有 zone_id 字段,无法做对比诊断")


# ══════════════════════════════════════════════════════════════
# 6. 把 unique 结果 merge 回长表
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("6. 将空间属性 merge 回 4164 万行长表")
print("=" * 65)

new_cols = ['longitude', 'latitude', 'pixel_province'] \
           + [f"pa_{c}" for c in real_pa_cols] \
           + ['pa_dist_km_vec', 'pa_inside_vec']
unique_pts_slim = unique_pts[new_cols]

df = df.merge(unique_pts_slim, on=['longitude', 'latitude'], how='left')
print(f"  ✓ merge 完成: {df.shape[0]:,} 行 × {df.shape[1]:,} 列")
print_mem("merge完")


# ══════════════════════════════════════════════════════════════
# 7. 质检
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print("7. 质检")
print("=" * 65)

print("\n  新增字段有效率:")
check_cols = ['pixel_province'] + [f"pa_{c}" for c in real_pa_cols] \
             + ['pa_dist_km_vec', 'pa_inside_vec']
for c in check_cols:
    if c in df.columns:
        if c == 'pixel_province':
            valid = (df[c].notna()) & (df[c] != 'Unknown')
        else:
            valid = df[c].notna()
        print(f"    {c:<22} {valid.mean()*100:>6.2f}% 有效")

# 两个距离版本对比
if 'pa_dist_km_gee' in df.columns:
    print("\n  两个距离版本对比(全样本):")
    print(df[['pa_dist_km_gee', 'pa_dist_km_vec']].describe().to_string())

    print("\n  pa_dist_km_vec 按 pa_inside_vec 分组:")
    print(df.groupby('pa_inside_vec')['pa_dist_km_vec'].describe().to_string())

    if 'zone_id' in df.columns:
        print("\n  pa_dist_km_vec 按 zone_id 分组 (验证 zone_id==1 对应距离):")
        print(df.groupby('zone_id')['pa_dist_km_vec'].describe().head(14).to_string())

# 省份 Top10
print("\n  省份 Top10 分布:")
print(df['pixel_province'].value_counts().head(10).to_string())


# ══════════════════════════════════════════════════════════════
# 8. 保存
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 65)
print(f"8. 保存到 parquet")
print("=" * 65)

df.to_parquet(OUTPUT_PARQUET, index=False, compression='snappy')
file_mb = os.path.getsize(OUTPUT_PARQUET) / 1024 / 1024
print(f"  ✅ 输出: {OUTPUT_PARQUET}")
print(f"  📦 文件大小: {file_mb:.1f} MB")
print(f"  📊 数据维度: {df.shape[0]:,} 行 × {df.shape[1]:,} 列")
print_mem("全部完成")

# 最终列清单
print("\n  最终列清单:")
for i, col in enumerate(df.columns):
    print(f"    {i:02d} | {col}")

print("\n🎉 [方案 A] 省份 & 保护区属性(sjoin within 判定法)附加完成!")
# -*- coding: utf-8 -*-
"""
TIF → Parquet 转换脚本（波段顺序修正终版）
======================================================
根本原因：Python 脚本的 BANDS 列表与 GEE BAND_NAMES 顺序不一致，
          travel_time_min 之后的波段发生错位，导致所有"异常"。

修正内容（相对此前所有版本）：
  1. BANDS 列表完全与 GEE BAND_NAMES 对齐（唯一改动！）
  2. 删除所有 SCALE_CORRECTIONS（GEE 已正确换算，无需 Python 补正）
  3. 保留物理裁切（用于过滤云污染/传感器噪声，与波段错位无关）
  4. 保留 population -1 → NaN

GEE 已完成的换算（TIF 中存储的已是真实物理值）：
  lst_day_mean   × 0.02 - 273.15  → °C     （均值 ~18-22°C）
  lst_night_mean × 0.02 - 273.15  → °C     （均值 ~0.4°C，高海拔合理）
  ndvi_mean      × 0.0001         → [-1,1]  （均值 ~0.16）
  evi_mean       × 0.0001         → [-1,1]  （均值 ~0.08）
  et_sum         × 0.1 × sum      → mm/yr   （均值 ~795mm/yr）
  pet_sum        × 0.1 × sum      → mm/yr   （均值 ~1511mm/yr）
  vpd_mean       Magnus公式        → hPa     （均值 ~1.5hPa）

注意：vpd_mean 单位是 hPa（百帕），不是 kPa。
      dist_to_cropland_m 真实最大值是 250000m（MAX_DIST_M 上限），
      不是此前看到的 11.97m（那是错位读到的 vpd_mean）。
"""

import rasterio
import numpy as np
import pandas as pd
import psutil, os, gc
import pyarrow as pa
import pyarrow.parquet as pq
from datetime import datetime

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config  # noqa: E402

# ══════════════════════════════════════════════════════════════
# 内存监控
# ══════════════════════════════════════════════════════════════
def print_mem(label=""):
    process  = psutil.Process(os.getpid())
    mem_mb   = process.memory_info().rss / 1024 / 1024
    total_mb = psutil.virtual_memory().total / 1024 / 1024
    used_mb  = psutil.virtual_memory().used  / 1024 / 1024
    print(f"  [内存|{label}] 进程: {mem_mb:.0f} MB | 系统已用: {used_mb:.0f} / {total_mb:.0f} MB")

# ══════════════════════════════════════════════════════════════
# 文件路径（v4.9.x，4 瓦片/年）
# ══════════════════════════════════════════════════════════════
BASE = str(config.GEE_TIF_DIR)

TILES = [
    "0000000000-0000000000",
    "0000000000-0000005376",
    "0000005376-0000000000",
    "0000005376-0000005376",
]

file_list = []
for yr in range(2001, 2021):   # v493: 2001-2020
    for tile in TILES:
        file_list.append((yr, rf"{BASE}\covariate_v493_zone1_13_yr{yr}-{tile}.tif"))
for yr in range(2021, 2025):   # v496: 2021-2024
    for tile in TILES:
        file_list.append((yr, rf"{BASE}\covariate_v496_zone1_13_yr{yr}-{tile}.tif"))

print(f"共 {len(file_list)} 个文件（{2024-2001+1} 年 × 4 瓦片）\n")

# ══════════════════════════════════════════════════════════════
# ★ 波段定义：与 GEE BAND_NAMES 完全一致（这是修复的核心）
# ══════════════════════════════════════════════════════════════
BANDS = [
    # 空间标识（4个）
    'longitude', 'latitude', 'zone_id', 'inside_pa_flag',
    # 森林损失（3个）
    'loss_fraction', 'loss_binary_5pct', 'loss_binary_50pct',
    # 驱动因素（9个）
    'driver_code', 'treecover2000',
    'prob_perm_agri', 'prob_hard_commodity', 'prob_shifting_cult',
    'prob_logging', 'prob_wildfire', 'prob_settlements', 'prob_other_natural',
    # 静态地形与可达性（7个）
    'province_id', 'elevation', 'slope', 'pa_dist_km', 'travel_time_min',
    'aspect_sin', 'aspect_cos',                          # ← 在 population 之前！
    # 静态道路与农田（2个）
    'dist_to_road_km', 'dist_to_cropland_m',             # ← 在 population 之前！
    # 动态社会经济（3个）
    'population', 'population_land', 'nightlight',
    # 动态气候（6个）
    'lst_day_mean', 'lst_night_mean',
    'et_sum', 'pet_sum',
    'ndvi_mean', 'evi_mean',
    # 动态生态（2个）
    'fire_count', 'vpd_mean',
    # 动态森林时序（3个）
    'forest_age_proxy', 'years_since_last_loss', 'prior_year_loss',
    # 动态生物量（1个）
    'agb_mean',
]

assert len(BANDS) == 40, f"波段数应为40，实际 {len(BANDS)}"
print(f"波段数量: {len(BANDS)}  ✅")

idx = {n: i for i, n in enumerate(BANDS)}   # 0-based

NODATA_THRESHOLD = -9990

# ══════════════════════════════════════════════════════════════
# 物理裁切（GEE 换算后的真实单位，用于过滤噪声/云污染残留）
# 不做 scale 修正，仅裁掉超出物理范围的异常像元
# ══════════════════════════════════════════════════════════════
PHYSICAL_CLIPS = {
    # 波段名              (下限,    上限)   单位说明
    'lst_day_mean':    (-20,     80),   # °C
    'lst_night_mean':  (-25,     40),   # °C
    'ndvi_mean':       (-0.2,    1.0),  # [-]
    'evi_mean':        (-0.2,    1.0),  # [-]
    'et_sum':          (  0,   3000),   # mm/yr（GEE 已×0.1×sum）
    'pet_sum':         (  0,   5000),   # mm/yr
    'vpd_mean':        (  0,    100),   # hPa（Magnus公式，上限约80hPa）
    'elevation':       (-500,  8900),   # m
    'slope':           (  0,     90),   # 度
    'treecover2000':   (  0,    100),   # %
    'agb_mean':        (  0,   1000),   # Mg/ha
    'dist_to_road_km': (  0,    260),   # km（MAX_DIST_M=250km）
    'dist_to_cropland_m': (-300000, 260000),  # m，负值=在耕地内部
}

# 特殊 NoData 值
SPECIAL_NODATA = {
    'population':      -1.0,   # WorldPop：-1 表示水体/无数据
    'population_land': -1.0,   # LandScan：同上
}

def process_band(band_name, band_data):
    """清洗单个波段：① 通用 nodata→NaN  ② 物理裁切  ③ 特殊 nodata"""
    # ① 通用 nodata
    band_data = np.where(
        (band_data <= NODATA_THRESHOLD) | np.isnan(band_data) | np.isinf(band_data),
        np.nan, band_data
    ).astype(np.float32)

    # ② 物理裁切（超出范围 → NaN，不截断）
    if band_name in PHYSICAL_CLIPS:
        lo, hi = PHYSICAL_CLIPS[band_name]
        out_mask = (~np.isnan(band_data)) & ((band_data < lo) | (band_data > hi))
        band_data[out_mask] = np.nan

    # ③ 特殊业务 NoData
    if band_name in SPECIAL_NODATA:
        sentinel = SPECIAL_NODATA[band_name]
        band_data[~np.isnan(band_data) & (np.abs(band_data - sentinel) < 1e-6)] = np.nan

    return band_data

# ══════════════════════════════════════════════════════════════
# 输出路径
# ══════════════════════════════════════════════════════════════
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_PARQUET = str(config.DATA_ROOT / f"ml_dataset_bandfix_{timestamp}.parquet")

# ══════════════════════════════════════════════════════════════
# 主循环
# ══════════════════════════════════════════════════════════════
total_rows  = 0
clip_stats  = {b: 0 for b in PHYSICAL_CLIPS}
pq_writer   = None

print_mem("开始前")
print(f"\n输出文件：{OUTPUT_PARQUET}")
print("★ 无 scale 修正（GEE 已换算），仅做物理裁切")
print("-" * 80)

for i, (yr, path) in enumerate(file_list):
    tile_tag = "-".join(os.path.basename(path).replace(".tif","").split("-")[-2:])
    print(f"  [{i+1:>3}/{len(file_list)}] {yr} [{tile_tag}] ...", end=" ")

    if not os.path.exists(path):
        print("⚠️  不存在，跳过"); continue

    with rasterio.open(path) as src:
        if src.count != 40:
            print(f"\n  ⚠️  波段数={src.count}，预期40")
        data = src.read()   # (40, rows, cols)

    n_total = data.shape[1] * data.shape[2]
    lf_flat = data[idx['loss_fraction']].flatten()
    valid   = (lf_flat > NODATA_THRESHOLD) & (~np.isnan(lf_flat)) & (~np.isinf(lf_flat))
    n_valid = valid.sum()
    print(f"有效: {n_valid:>8,} / {n_total:>10,}")

    if n_valid == 0:
        del data; gc.collect(); continue

    rows = {'year': np.full(n_valid, yr, dtype=np.int16)}
    for bname in BANDS:
        raw  = data[idx[bname]].flatten()[valid].astype(np.float32)
        before_nan = np.isnan(raw).sum()
        band = process_band(bname, raw)
        if bname in PHYSICAL_CLIPS:
            clip_stats[bname] += int(np.isnan(band).sum() - before_nan)
        rows[bname] = band

    del data; gc.collect()

    df    = pd.DataFrame(rows)
    table = pa.Table.from_pandas(df, preserve_index=False)

    if pq_writer is None:
        pq_writer = pq.ParquetWriter(OUTPUT_PARQUET, table.schema, compression='snappy')
    pq_writer.write_table(table)
    total_rows += len(df)
    del df, table; gc.collect()

    if (i + 1) % 4 == 0:
        print_mem(f"{yr}年完成（累计 {total_rows:,} 行）")

if pq_writer: pq_writer.close()
print("-" * 80)
print(f"\n✅ 完成！总行数: {total_rows:,}")
print(f"📄 {OUTPUT_PARQUET}")
print_mem("完成后")

# 裁切统计
print("\n★ 物理裁切统计（超出范围→NaN）：")
for b, n in clip_stats.items():
    if n > 0:
        print(f"  {b:<28} {n:>10,} 像元 ({n/total_rows*100:.4f}%)")

# ══════════════════════════════════════════════════════════════
# 质量检查
# ══════════════════════════════════════════════════════════════
print("\n\n--- 质量检查（波段顺序修正后）---")
df = pd.read_parquet(OUTPUT_PARQUET)
df['year'] = df['year'].astype(int)
print(f"总行数: {len(df):,}  总列数: {len(df.columns)}")
print(f"年份: {df['year'].min()} - {df['year'].max()}")

# 缺失值
print("\n各波段缺失值（仅显示有缺失的波段）：")
for col in df.columns:
    n = df[col].isna().sum()
    if n > 0:
        print(f"  {col:<30} {n:>12,}  ({n/len(df)*100:.4f}%)")

# 关键波段合理性验证
print("\n★ 波段顺序修正后合理性验证：")
CHECKS = {
    # 波段名              期望范围        单位         说明
    'lst_day_mean':    (5,   55,  '°C',      '白天地表温度，均值~20°C'),
    'lst_night_mean':  (-5,  20,  '°C',      '夜间地表温度，高海拔均值~0.5°C'),
    'ndvi_mean':       (0.1, 0.5, 'NDVI',    '植被指数，森林应在0.1-0.5'),
    'evi_mean':        (0.0, 0.5, 'EVI',     '增强植被指数'),
    'et_sum':          (100, 1500,'mm/yr',   '实际蒸散量'),
    'pet_sum':         (300, 3000,'mm/yr',   '潜在蒸散量'),
    'vpd_mean':        (0,   30,  'hPa',     '水汽压差（hPa，非kPa）'),
    'dist_to_road_km': (0,   260, 'km',      '到道路距离（最大250km）'),
    'dist_to_cropland_m': (-300000,260000,'m','到耕地距离（负=在耕地内部）'),
    'population':      (0,   500, 'people/km²','WorldPop森林区人口密度'),
    'nightlight':      (0,   50,  'nW/cm²/sr','VIIRS夜光强度'),
    'elevation':       (0,  5000, 'm',        '海拔'),
    'agb_mean':        (50,  300, 'Mg/ha',    '地上生物量'),
    'fire_count':      (0,    46, 'count',    '每年高置信度火点期数（最多46期）'),
}
print(f"  {'波段名':<24} {'均值':>9} {'P5':>9} {'P95':>9} {'最大':>12} {'单位':<10} {'结果'}")
print("  " + "-" * 85)
for bname, (lo, hi, unit, desc) in CHECKS.items():
    if bname not in df.columns: continue
    v = df[bname].dropna()
    if len(v) == 0: continue
    mn, p05, p95, mx = v.mean(), v.quantile(0.05), v.quantile(0.95), v.max()
    ok = "✅" if lo <= mn <= hi else "⚠️"
    print(f"  {bname:<24} {mn:>9.3f} {p05:>9.3f} {p95:>9.3f} {mx:>12.3f} {unit:<10} {ok}  {desc}")

# ET/PET 比值
et = df['et_sum'].dropna(); pet = df['pet_sum'].dropna()
sub = pd.DataFrame({'et': et, 'pet': pet}).dropna()
sub = sub[sub['pet'] > 0]
if len(sub) > 0:
    ratio = (sub['et'] / sub['pet']).median()
    tag = "✅" if 0.1 <= ratio <= 1.0 else "⚠️"
    print(f"\n  ET/PET 中位比值 = {ratio:.3f}  → {tag}（理论范围 0.1–1.0）")

# aspect 特别检查
print(f"\n  aspect_sin: mean={df['aspect_sin'].mean():.4f}  range=[{df['aspect_sin'].min():.3f}, {df['aspect_sin'].max():.3f}]")
print(f"  aspect_cos: mean={df['aspect_cos'].mean():.4f}  range=[{df['aspect_cos'].min():.3f}, {df['aspect_cos'].max():.3f}]")
print(f"  （应在 [-1, 1] 之间，均值接近0表示坡向随机分布）")

print(f"\n✅ 质量检查完成。")
print(f"📄 {OUTPUT_PARQUET}")
print("""
波段顺序修正摘要（travel_time_min 之后）：
  错误顺序（之前）: population → population_land → nightlight
                    → lst_day_mean → ... → aspect_sin → aspect_cos
                    → dist_to_road_km → dist_to_cropland_m
  
  正确顺序（现在）: aspect_sin → aspect_cos
                    → dist_to_road_km → dist_to_cropland_m
                    → population → population_land → nightlight
                    → lst_day_mean → ...

GEE 换算已完成，无需 Python 端补正：
  lst_day/night_mean  → °C（GEE 已 ×0.02 - 273.15）
  ndvi/evi_mean       → [-1,1]（GEE 已 ×0.0001）
  et_sum / pet_sum    → mm/yr（GEE 已 ×0.1 后年内求和）
  vpd_mean            → hPa（GEE Magnus公式）
""")
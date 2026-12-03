# Source: C4省级相减计算保护区外的损失这个差异和sims较小的是对的¶.ipynb, cell 11 (run 20260319_105829, the CSV used by Figure 1)
"""
============================================================================
中国各省份 保护区外 森林损失驱动因素分析 v2（修正版）
============================================================================
修复说明：
  ❌ 旧版问题：用 updateMask(outside_pa_mask) 破坏了 reproject 链，
               导致 pixel_area 以30m分辨率被评估，面积高估约8-9倍

  ✅ 修复方案：
     1. 完整保留代码1的 reduceResolution → reproject 管道
     2. 将 pa_mask 作为第三波段（波段2）加入 combined 影像
     3. 使用代码3的双重分组思路（先按 in_pa 分组，再按 driver 分组）
     4. 统计结果中过滤 in_pa=0 的组 → 即为 PA外 损失

计算公式：
  valid_loss(30m)
    → reduceResolution(mean) → reproject(1km)  ← 保持与代码1完全一致
    → × pixel_area(ha)
    → addBands(classification) + addBands(pa_mask)
    → reduceRegion 双重分组
    → 取 in_pa=0 的组 = PA外损失
============================================================================
"""

import ee
import datetime  # ← 新增：用于生成时间戳

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config  # noqa: E402

# ============================================================================
# 初始化 Earth Engine
# ============================================================================
try:
    ee.Initialize(project=config.GEE_PROJECT)
except Exception:
    ee.Authenticate()
    ee.Initialize(project=config.GEE_PROJECT)

# ============================================================================
# ★ 新增：生成时间戳，用于导出文件夹和文件名
# ============================================================================
# 格式示例：20250319_143025（年月日_时分秒）
_TIMESTAMP = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')

# 导出根文件夹（Google Drive 中的顶级目录）
EXPORT_FOLDER = f'GEE_Forest_Loss_Exports_{_TIMESTAMP}'

# 文件名前缀（追加时间戳，便于区分多次运行结果）
_PREFIX = f'China_Forest_Loss_{_TIMESTAMP}'

print(f'  📁 本次导出文件夹: {EXPORT_FOLDER}')
print(f'  🏷️  文件名前缀:     {_PREFIX}')

# ============================================================================
# 配置参数
# ============================================================================
TREE_COVER_THRESHOLD = 30   # 最低树冠覆盖度（%）
LOSS_YEAR_START      = 1    # 对应2001年
LOSS_YEAR_END        = 24   # 对应2024年
SCALE_M              = 1000 # 分析分辨率（米）

DRIVER_NAMES = {
    1: 'Permanent_Agriculture',
    2: 'Hard_Commodities',
    3: 'Shifting_Cultivation',
    4: 'Logging',
    5: 'Wildfire',
    6: 'Settlements_Infrastructure',
    7: 'Other_Natural_Disturbances'
}

# Sims 2025 全国参考值（用于验证）
SIMS_RESULTS = {
    1: 1206740, 2: 297761, 3: 112300, 4: 9671908,
    5: 691353,  6: 597181, 7: 89443
}

print('=' * 80)
print('中国各省份 保护区外 森林损失驱动因素分析 v2（修正版）')
print('=' * 80)

# ============================================================================
# 步骤 1: 加载数据
# ============================================================================
print('\n步骤 1: 加载数据')

drivers = ee.Image(
    'projects/landandcarbon/assets/wri_gdm_drivers_forest_loss_1km/v1_2_2001_2024'
)
gfc = ee.Image('UMD/hansen/global_forest_change_2024_v1_12')

china_provinces = (
    ee.FeatureCollection('FAO/GAUL/2015/level1')
    .filter(ee.Filter.eq('ADM0_NAME', 'China'))
)
china_fc = (
    ee.FeatureCollection('FAO/GAUL/2015/level0')
    .filter(ee.Filter.eq('ADM0_NAME', 'China'))
)
china_geom = china_fc.geometry()

pa_fc = ee.FeatureCollection(
    config.GEE_PA_ASSET
)

n_provinces = china_provinces.size().getInfo()
print(f'  ✓ 省级行政区数量: {n_provinces}')
print('  ✓ 数据加载完成')

# ============================================================================
# 步骤 2: 构建计算影像（完整保留代码1的 reduceResolution 管道）
# ============================================================================
print('\n步骤 2: 构建计算影像（保持代码1的 reproject 链完整）')

treecover = gfc.select('treecover2000')
lossyear  = gfc.select('lossyear')

# --- 与代码1完全一致的计算管道 ---
valid_loss = (
    lossyear.gte(LOSS_YEAR_START)
    .And(lossyear.lte(LOSS_YEAR_END))
    .And(treecover.gte(TREE_COVER_THRESHOLD))
)

# ★ 关键：30m → 1km 降尺度（与代码1完全一致）
loss_fraction = (
    valid_loss
    .float()
    .reduceResolution(
        reducer   = ee.Reducer.mean(),
        maxPixels = 65536
    )
    .reproject(crs=drivers.projection())   # 锁定1km投影
    .rename('loss_fraction')
)

# pixel_area 在 1km 投影下评估 → 约 100ha/像元（正确）
pixel_area    = ee.Image.pixelArea().divide(10000).rename('pixel_area_ha')
loss_area     = loss_fraction.multiply(pixel_area).rename('loss_area_ha')
classification = drivers.select('classification')

print('  ✓ loss_fraction 已通过 reduceResolution + reproject 锁定到1km')

# ============================================================================
# 步骤 3: 构建 PA 掩膜波段（★ 不用 updateMask，作为第三波段加入）
# ============================================================================
print('\n步骤 3: 构建 PA 掩膜波段（第三波段，不破坏 reproject 链）')

# PA内 = 1，PA外 = 0
# ★ 关键：reproject 到与 drivers 完全相同的1km投影，保证三波段对齐
pa_mask = (
    ee.Image(0)
    .paint(pa_fc, 1)         # PA 内部涂为 1
    .unmask(0)               # 确保无漏洞
    .rename('is_pa')
    .reproject(
        crs   = drivers.projection(),
        scale = SCALE_M
    )
    .toByte()
)

print('  ✓ PA掩膜波段已 reproject 到1km，与 loss_area/classification 对齐')

# ============================================================================
# 步骤 4: 合并三波段影像
# ============================================================================
print('\n步骤 4: 合并三波段影像')

# 波段0: loss_area_ha   （损失面积，被 sum 的目标值）
# 波段1: classification  （groupField=1，按驱动因素分组）
# 波段2: is_pa           （groupField=2，按是否在PA内分组）
combined_image = (
    loss_area
    .addBands(classification)   # 波段索引 1
    .addBands(pa_mask)          # 波段索引 2
)

print('  ✓ 三波段影像合并完成')
print('    波段0: loss_area_ha')
print('    波段1: classification（驱动因素 1-7）')
print('    波段2: is_pa（PA内=1，PA外=0）')

# ============================================================================
# 步骤 5: 分省双重分组统计
# ============================================================================
print('\n步骤 5: 分省双重分组统计')
print('-' * 80)

def compute_province_pa_split(feature):
    """
    对每个省份执行双重分组统计：
      外层分组：is_pa（波段2）→ 区分 PA内 / PA外
      内层分组：classification（波段1）→ 区分7种驱动因素
    一次 reduceRegion 同时得到 PA内 和 PA外 的结果
    """
    stats = combined_image.reduceRegion(
        reducer = (
            ee.Reducer.sum()
            .group(groupField=1, groupName='driver')  # 内层：按驱动因素
            .group(groupField=2, groupName='in_pa')   # 外层：按PA内外
        ),
        geometry  = feature.geometry(),
        scale     = SCALE_M,
        maxPixels = 1e13,
        tileScale = 8
    )
    return feature.set({'pa_split_stats': stats.get('groups')})

province_results = china_provinces.map(compute_province_pa_split)

print(f'  ✓ 已提交 {n_provinces} 个省份的双重分组计算任务')
print('  ⏳ 正在从 GEE 获取结果（预计 3-10 分钟）...')

# ============================================================================
# 步骤 6: 解析结果（分别提取 PA内 / PA外 数据）
# ============================================================================
print('\n步骤 6: 解析结果')

features = province_results.getInfo()

# 汇总容器
total_inside_pa  = {i: 0 for i in range(1, 8)}
total_outside_pa = {i: 0 for i in range(1, 8)}
province_count   = 0
failed_provinces = []

# 分省详细数据（用于CSV导出和打印）
province_data_list = []

for feat in features['features']:
    province_name = feat['properties']['ADM1_NAME']
    pa_split      = feat['properties'].get('pa_split_stats', [])

    if not pa_split:
        failed_provinces.append(province_name)
        continue

    province_count += 1

    # 初始化该省数据结构
    pdata = {
        'province': province_name,
        'inside':  {i: 0 for i in range(1, 8)},
        'outside': {i: 0 for i in range(1, 8)},
    }

    # 外层遍历：in_pa 分组（0=PA外，1=PA内）
    for pa_group in pa_split:
        in_pa = pa_group.get('in_pa', -1)
        driver_groups = pa_group.get('groups', [])

        # 内层遍历：driver 分组
        for d_group in driver_groups:
            driver = d_group.get('driver', -1)
            area   = d_group.get('sum', 0)

            if driver not in range(1, 8):
                continue

            if in_pa == 1:   # PA 内
                pdata['inside'][driver]  += area
                total_inside_pa[driver]  += area
            else:            # PA 外（in_pa == 0）
                pdata['outside'][driver] += area
                total_outside_pa[driver] += area

    # 计算合计
    pdata['inside_total']  = sum(pdata['inside'].values())
    pdata['outside_total'] = sum(pdata['outside'].values())
    pdata['all_total']     = pdata['inside_total'] + pdata['outside_total']

    province_data_list.append(pdata)

print(f'  ✓ 成功解析: {province_count} / {len(features["features"])} 个省份')
if failed_provinces:
    print(f'  ⚠ 失败省份: {", ".join(failed_provinces)}')

# ============================================================================
# 步骤 7: 控制台结果展示
# ============================================================================

sep  = '=' * 110
sep2 = '-' * 110

# --- 全国汇总对比表 ---
print('\n' + sep)
print('全国汇总：PA内 / PA外 / 全部 vs Sims 2025（2001-2024，树冠覆盖 ≥30%）')
print(sep)
print(f'{"ID":<4}{"驱动因素":<36}{"PA外(ha)":>14}{"PA内(ha)":>14}'
      f'{"全部(ha)":>14}{"Sims(ha)":>14}{"全部/Sims":>10}')
print(sep2)

grand_inside  = 0
grand_outside = 0
grand_all     = 0
sims_total    = 0

for driver in range(1, 8):
    inside  = round(total_inside_pa[driver])
    outside = round(total_outside_pa[driver])
    all_    = inside + outside
    sims    = SIMS_RESULTS[driver]
    ratio   = all_ / sims if sims > 0 else 0
    name    = DRIVER_NAMES[driver]

    print(f'{driver:<4}{name:<36}{outside:>14,}{inside:>14,}'
          f'{all_:>14,}{sims:>14,}{ratio:>10.3f}')

    grand_inside  += inside
    grand_outside += outside
    grand_all     += all_
    sims_total    += sims

print(sep2)
grand_ratio = grand_all / sims_total if sims_total > 0 else 0
print(f'{"总计":<40}{grand_outside:>14,}{grand_inside:>14,}'
      f'{grand_all:>14,}{sims_total:>14,}{grand_ratio:>10.3f}')
print(sep)

# 结果评估
print('\n结果评估（全部 vs Sims）:')
diff = abs(1 - grand_ratio)
if diff < 0.05:
    print('  ✓✓✓ 结果高度一致！（总体差异 < 5%）')
elif diff < 0.10:
    print('  ✓✓  结果非常接近（总体差异 < 10%）')
elif diff < 0.20:
    print('  ✓   结果基本一致（总体差异 < 20%）')
else:
    print(f'  ⚠   存在较大差异（总体差异 = {diff*100:.1f}%），请检查数据或参数')

print(sep)

# --- 分省数据预览（前5省） ---
print('\n分省数据预览（前5个省份）:')
print('-' * 80)
for pdata in province_data_list[:5]:
    print(f"省份: {pdata['province']}")
    print(f"  {'驱动因素':<34} {'PA外(ha)':>12} {'PA内(ha)':>12} {'合计(ha)':>12}")
    print(f"  {'-'*72}")
    for i in range(1, 8):
        out = round(pdata['outside'][i])
        inn = round(pdata['inside'][i])
        tot = out + inn
        print(f"  {DRIVER_NAMES[i]:<34} {out:>12,} {inn:>12,} {tot:>12,}")
    print(f"  {'-'*72}")
    print(f"  {'合计':<34} {round(pdata['outside_total']):>12,} "
          f"{round(pdata['inside_total']):>12,} "
          f"{round(pdata['all_total']):>12,}\n")

# ============================================================================
# 步骤 8: 导出 CSV（PA外 / PA内 / 全部，三列并列）
# ============================================================================
print('\n步骤 8: 导出 CSV')
print('=' * 80)

# --- CSV 1: 分省详细数据（PA外 + PA内 + 全部） ---
province_features_list = []
for pdata in province_data_list:
    props = {'Province': pdata['province']}
    for i in range(1, 8):
        col = DRIVER_NAMES[i]
        props[f'OutsidePA_{col}_ha'] = round(pdata['outside'][i])
        props[f'InsidePA_{col}_ha']  = round(pdata['inside'][i])
        props[f'Total_{col}_ha']     = round(pdata['outside'][i] + pdata['inside'][i])
    props['OutsidePA_Total_ha'] = round(pdata['outside_total'])
    props['InsidePA_Total_ha']  = round(pdata['inside_total'])
    props['AllArea_Total_ha']   = round(pdata['all_total'])
    province_features_list.append(ee.Feature(None, props))

province_fc = ee.FeatureCollection(province_features_list)

# 构建字段顺序列表
selectors = ['Province']
for i in range(1, 8):
    col = DRIVER_NAMES[i]
    selectors += [
        f'OutsidePA_{col}_ha',
        f'InsidePA_{col}_ha',
        f'Total_{col}_ha'
    ]
selectors += ['OutsidePA_Total_ha', 'InsidePA_Total_ha', 'AllArea_Total_ha']

# ★ 修改：folder 和 fileNamePrefix 均含时间戳
task_csv1 = ee.batch.Export.table.toDrive(
    collection     = province_fc,
    description    = f'CSV_Province_PA_Split_Details_v2_{_TIMESTAMP}',
    folder         = EXPORT_FOLDER,
    fileNamePrefix = f'{_PREFIX}_Province_PA_Split_v2',
    fileFormat     = 'CSV',
    selectors      = selectors
)
task_csv1.start()
print(f'  ✓ CSV任务1: 分省 PA内外 详细数据（含全部对比）')
print(f'    文件名: {_PREFIX}_Province_PA_Split_v2.csv')
print(f'    文件夹: {EXPORT_FOLDER}')
print(f'    列格式: OutsidePA_XXX_ha | InsidePA_XXX_ha | Total_XXX_ha')

# --- CSV 2: 全国汇总对比（PA外 + PA内 + 全部 vs Sims） ---
summary_features = []
for driver in range(1, 8):
    inside  = round(total_inside_pa[driver])
    outside = round(total_outside_pa[driver])
    all_    = inside + outside
    sims    = SIMS_RESULTS[driver]
    ratio   = all_ / sims if sims > 0 else 0
    feat = ee.Feature(None, {
        'Driver_ID':           driver,
        'Driver_Name':         DRIVER_NAMES[driver],
        'OutsidePA_ha':        outside,
        'InsidePA_ha':         inside,
        'Total_ha':            all_,
        'Sims_2025_ha':        sims,
        'Total_vs_Sims_Ratio': float(f'{ratio:.3f}')
    })
    summary_features.append(feat)

summary_fc = ee.FeatureCollection(summary_features)

# ★ 修改：folder 和 fileNamePrefix 均含时间戳
task_csv2 = ee.batch.Export.table.toDrive(
    collection     = summary_fc,
    description    = f'CSV_National_PA_Split_Summary_v2_{_TIMESTAMP}',
    folder         = EXPORT_FOLDER,
    fileNamePrefix = f'{_PREFIX}_National_PA_Split_Summary_v2',
    fileFormat     = 'CSV',
    selectors      = [
        'Driver_ID', 'Driver_Name',
        'OutsidePA_ha', 'InsidePA_ha', 'Total_ha',
        'Sims_2025_ha', 'Total_vs_Sims_Ratio'
    ]
)
task_csv2.start()
print(f'  ✓ CSV任务2: 全国 PA内外 汇总（含 Sims 2025 对比）')
print(f'    文件名: {_PREFIX}_National_PA_Split_Summary_v2.csv')
print(f'    文件夹: {EXPORT_FOLDER}')

# ============================================================================
# 步骤 9: 导出 GeoTIFF
# ============================================================================
print('\n步骤 9: 导出 GeoTIFF')
print('=' * 80)

# GeoTIFF 1: 原始分类图（PA内为 nodata）
# ★ 这里用 updateMask 是对的：只用于导出可视化，不参与面积计算
outside_pa_mask  = pa_mask.eq(0)
classification_outside = (
    classification
    .updateMask(outside_pa_mask)
    .clip(china_geom)
)

# ★ 修改：folder 和 fileNamePrefix 均含时间戳
task_tif1 = ee.batch.Export.image.toDrive(
    image          = classification_outside,
    description    = f'GeoTIFF_Outside_PA_Classification_1km_v2_{_TIMESTAMP}',
    folder         = EXPORT_FOLDER,
    fileNamePrefix = f'{_PREFIX}_Outside_PA_Classification_1km_v2',
    region         = china_geom,
    scale          = SCALE_M,
    maxPixels      = 1e13,
    crs            = 'EPSG:4326',
    fileFormat     = 'GeoTIFF'
)
task_tif1.start()
print(f'  ✓ GeoTIFF任务1: PA外 驱动因素分类（1km，单波段）')
print(f'    像素值 1-7: 驱动因素类别；PA内: nodata')
print(f'    文件夹: {EXPORT_FOLDER}')

# GeoTIFF 2: RGB 可视化（1km，PA外）
driver_vis_rgb = classification_outside.visualize(
    min     = 1,
    max     = 7,
    palette = ['#E39D29', '#E58074', '#E9D700',
               '#51A44E', '#895128', '#A354A0', '#3A209A']
)

# ★ 修改：folder 和 fileNamePrefix 均含时间戳
task_tif2 = ee.batch.Export.image.toDrive(
    image          = driver_vis_rgb,
    description    = f'GeoTIFF_Outside_PA_RGB_1km_v2_{_TIMESTAMP}',
    folder         = EXPORT_FOLDER,
    fileNamePrefix = f'{_PREFIX}_Outside_PA_RGB_1km_v2',
    region         = china_geom,
    scale          = SCALE_M,
    maxPixels      = 1e13,
    crs            = 'EPSG:4326',
    fileFormat     = 'GeoTIFF'
)
task_tif2.start()
print(f'  ✓ GeoTIFF任务2: PA外 RGB可视化（1km，三波段）')
print(f'    文件夹: {EXPORT_FOLDER}')

# GeoTIFF 3: 全国完整分类图（含PA内外，供对比）
# ★ 修改：folder 和 fileNamePrefix 均含时间戳
task_tif3 = ee.batch.Export.image.toDrive(
    image          = classification.clip(china_geom),
    description    = f'GeoTIFF_Full_Classification_1km_v2_{_TIMESTAMP}',
    folder         = EXPORT_FOLDER,
    fileNamePrefix = f'{_PREFIX}_Full_Classification_1km_v2',
    region         = china_geom,
    scale          = SCALE_M,
    maxPixels      = 1e13,
    crs            = 'EPSG:4326',
    fileFormat     = 'GeoTIFF'
)
task_tif3.start()
print(f'  ✓ GeoTIFF任务3: 全国完整分类图（含PA内外，供对比）')
print(f'    文件夹: {EXPORT_FOLDER}')

# ============================================================================
# 导出任务总结
# ============================================================================
print('\n' + '=' * 80)
print(f'📋 导出任务总结（共5个任务） | 时间戳: {_TIMESTAMP}')
print('=' * 80)
print(f'\n📁 Google Drive 导出根目录: {EXPORT_FOLDER}')
print('\n📄 CSV 格式（2个）:')
print(f'  1. {_PREFIX}_Province_PA_Split_v2.csv')
print(f'     → 各省份 × 7驱动因素 × [PA外 | PA内 | 合计]')
print(f'  2. {_PREFIX}_National_PA_Split_Summary_v2.csv')
print(f'     → 全国 PA内外 汇总 + Sims 2025 对比')
print(f'\n🗺️  GeoTIFF 格式（3个）:')
print(f'  3. {_PREFIX}_Outside_PA_Classification_1km_v2.tif')
print(f'     → PA外 驱动因素分类（PA内为nodata）')
print(f'  4. {_PREFIX}_Outside_PA_RGB_1km_v2.tif')
print(f'     → PA外 RGB彩色可视化')
print(f'  5. {_PREFIX}_Full_Classification_1km_v2.tif')
print(f'     → 全国完整分类图（含PA内外，供对比）')
print(f'\n⏳ 请在 https://code.earthengine.google.com/tasks 查看任务进度')
print('=' * 80)
print(f'\n✅ v2 修正版（时间戳版）执行完成！时间戳: {_TIMESTAMP}')
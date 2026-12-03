# -*- coding: utf-8 -*-
# ══════════════════════════════════════════════════════════════════════
# PART G — Step A v3: 导出 zone_img 为 GEE Asset (终极边界修复版)
# 修复 1：用 cumulativeCost 替代 fastDistanceTransform (单位为米，更精确)
# 修复 2：【关键】使用用户上传的高精度完整中国边界 Asset 替代 FAO/GAUL 边界，
#         彻底解决藏南、阿克赛钦等边缘地区无数据（空白）的问题。
# 修改：每次生成带有时间戳的独立 Asset，且不会删除历史 Asset 数据。
# ══════════════════════════════════════════════════════════════════════

import ee
from datetime import datetime

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config  # noqa: E402

# ─── 初始化 GEE ───────────────────────────────────────────────────────
try:
    ee.Initialize(project=config.GEE_PROJECT)
except Exception as e:
    print("GEE 未验证，请先运行 ee.Authenticate()")
    raise e

SCALE_M   = 1000
RUN_TS    = datetime.now().strftime('%Y%m%d_%H%M%S')

# ★ 修改点 1：将时间戳直接加到 Asset ID 的末尾，保证每次导出都是全新的文件
GEE_ASSET = f'{config.GEE_PROJECT}/assets/spillover_zone14_1km_{RUN_TS}'

ZONE_DEFS = [
    ( 1, 'inside_PA',     0,    0   ),
    ( 2, '0_5km',         0,    5   ),
    ( 3, '5_10km',        5,   10   ),
    ( 4, '10_15km',      10,   15   ),
    ( 5, '15_20km',      15,   20   ),
    ( 6, '20_25km',      20,   25   ),
    ( 7, '25_30km',      25,   30   ),
    ( 8, '30_35km',      30,   35   ),
    ( 9, '35_40km',      35,   40   ),
    (10, '40_45km',      40,   45   ),
    (11, '45_50km',      45,   50   ),
    (12, '50_55km',      50,   55   ),
    (13, '55_60km',      55,   60   ),
    (14, 'outside_60km', 60,   None ),
]

# ─── Step 1: 加载 PA 与【完整的】中国边界 ────────────────────────────
print('Step 1: loading PA & FULL China boundary...')

pa_fc = ee.FeatureCollection(config.GEE_PA_ASSET)

# ★ 关键修复：不再使用 FAO/GAUL，改为使用你上传的带有完整国界的省级 Shp 资产
china_fc = ee.FeatureCollection(config.GEE_PROVINCE_ASSET)
china_geom = china_fc.geometry() # 自动获取所有省份合并后的完整多边形几何
print('  ok: 完整中国边界加载成功')

# ─── Step 2: 生成 PA 栅格（PA内=1，外=0）────────────────────────────
print('Step 2: rasterizing PA...')

pa_raster = (
    ee.Image(0)
    .paint(pa_fc, 1)
    .rename('pa')
    .unmask(0)
    .toByte()
    .clip(china_geom)
)
print('  ok')

# ─── Step 3: 用 cumulativeCost 计算到最近 PA 边界的距离（米）─────────
print('Step 3: computing distance-to-PA via cumulativeCost...')

# maxDistance = 62000m，覆盖最远 zone（60km + 2km 余量）
dist_m = (
    ee.Image.constant(1)               # 每像元通行成本 = 1
    .cumulativeCost(
        source      = pa_raster.eq(1).selfMask(),   # 从 PA 像元出发
        maxDistance = 62000,            # 最大搜索距离：62km
    )
    .rename('dist_m')
    .clip(china_geom)
)

# PA 内部像元：dist_m = 0（cumulativeCost 对 source 自身输出 0）
# 用 -1 标记 PA 内部，与缓冲环区分
dist_signed = dist_m.where(pa_raster.eq(1), ee.Image.constant(-1))

print('  ok: distance image built')

# ─── Step 4: 基于距离栅格生成 14 区 zone_id ─────────────────────────
print('Step 4: building 14-zone raster from distance image...')

zone_img = ee.Image.constant(0)

for zone_id, label, lo_km, hi_km in ZONE_DEFS:

    if lo_km == 0 and hi_km == 0:
        # zone 1: inside PA（dist_signed = -1）
        mask = dist_signed.eq(-1)

    elif hi_km is not None:
        # 中间缓冲环：lo_km <= dist_m < hi_km，且不在 PA 内（dist_signed >= 0）
        mask = (
            dist_signed.gte(lo_km * 1000)
            .And(dist_signed.lt(hi_km * 1000))
            .And(dist_signed.gte(0))
        )

    else:
        # zone 14: outside_60km — dist_m >= 60km，且不在 PA 内
        # 超出 maxDistance(62km) 的像元 cumulativeCost 会输出 null，需用 unmask
        dist_filled = dist_m.unmask(99999)
        mask = (
            dist_filled.gte(lo_km * 1000)
            .And(pa_raster.eq(0))      # 严格排除 PA 内像元
        )

    zone_img = zone_img.where(mask, ee.Image.constant(zone_id))
    print(f'  zone{zone_id:02d} [{label}] mask built')

zone_img = zone_img.rename('zone_id').toByte().clip(china_geom)
print('  ok: 14-zone raster done')

# ─── Step 5: 导出为 Asset ────────────────────────────────────────────
print('Step 5: submitting Asset export task...')

# ★ 修改点 2：移除了所有删除旧 Asset 的代码，直接使用新的带时间戳的名称导出

task = ee.batch.Export.image.toAsset(
    image             = zone_img,
    description       = f'export_zone14_asset_v3_fullborder_{RUN_TS}',
    assetId           = GEE_ASSET,
    region            = china_geom,
    scale             = SCALE_M,
    crs               = 'EPSG:4326',
    maxPixels         = 1e10,
    pyramidingPolicy  = {'.default': 'mode'},
)
task.start()

print(f"""
╔══════════════════════════════════════════════════════════════╗
║  Step A v3 (终极边界修复版) 任务已提交！                      ║
╠══════════════════════════════════════════════════════════════╣
║  修复内容：                                                   ║
║    ✅ 已将底层裁剪边界替换为你上传的高精度完整中国 Asset        ║
║    ✅ 藏南、阿克赛钦及南海海域的缓冲区计算将被完整保留          ║
║    ✅ 本次导出将生成带时间戳的新 Asset，历史数据安全保留        ║
╠══════════════════════════════════════════════════════════════╣
║  新建 Asset 路径: {GEE_ASSET}
║  预计耗时       : 15~30 分钟                                  ║
╚══════════════════════════════════════════════════════════════╝

请点击链接前往 GEE 后台查看任务进度: https://code.earthengine.google.com/tasks
""")
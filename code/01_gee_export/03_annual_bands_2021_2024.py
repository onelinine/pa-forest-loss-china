# -*- coding: utf-8 -*-
# ══════════════════════════════════════════════════════════════════════
# Step B — v4.9.6：[面积修复 + 终极防爆版] 专供 2021-2024 年
#
#   核心继承：
#     - build_loss_fraction 恢复 .unmask(0) 正确顺序，确保面积估算恢复正常。
#     - MAX_DIST_M = 250km，MODIS 500m 耕地替代，动态特征先 reduceResolution 至 1km。
#
#   防爆与数据集切换：
#     1. [safe_reduce 升级]：注入 dummy_img 占位影像，彻底阻断空集合导致的崩溃。
#     2. [ET/PET 动态切换]：2000-2020年使用 MOD16A2GF，2021年起动态回退至 MOD16A2。
#     3. [VPD 数据迁移]：全面迁移至 ERA5-Land 月度汇总版并更新对应波段名。
#
#   特征集：
#     - 完整保留 pa_dist_km (保护区距离)
#     - 总波段数：40 个
# ══════════════════════════════════════════════════════════════════════

import ee
import math
from datetime import datetime

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
import config  # noqa: E402

try:
    ee.Initialize(project=config.GEE_PROJECT)
except Exception as e:
    print("GEE 未验证，请先运行 ee.Authenticate()")
    raise e

# ══════════════════════════════════════════════════════════════════════
# 全局常量
# ══════════════════════════════════════════════════════════════════════
SCALE_M       = 1000
CRS_EXPORT    = 'EPSG:4326'
RUN_TS        = datetime.now().strftime('%Y%m%d_%H%M%S')
GDRIVE_FOLDER = f'GEE_covariate_tif_v496_{RUN_TS}'

GEE_ASSET_ZONE = config.GEE_ZONE_ASSET_FROZEN

MAX_DIST_M = 250000   # 250km，对应 501 像素内核直径（GEE 上限 512）

# ✅ [仅运行 2021 至 2024 年]
YEARS_TO_RUN = list(range(2021, 2025))

# ══════════════════════════════════════════════════════════════════════
# 完整波段名（40 个）
# ══════════════════════════════════════════════════════════════════════
BAND_NAMES = [
    # 空间标识（4个）
    'longitude', 'latitude',
    'zone_id', 'inside_pa_flag',
    # 森林损失（3个）
    'loss_fraction', 'loss_binary_5pct', 'loss_binary_50pct',
    # 驱动因素（9个）
    'driver_code',
    'treecover2000',
    'prob_perm_agri', 'prob_hard_commodity', 'prob_shifting_cult',
    'prob_logging', 'prob_wildfire', 'prob_settlements', 'prob_other_natural',
    # 静态地形与可达性（7个）
    'province_id', 'elevation', 'slope', 'pa_dist_km',
    'travel_time_min',
    'aspect_sin', 'aspect_cos',
    # 静态道路与农田（2个）
    'dist_to_road_km', 'dist_to_cropland_m',
    # 动态社会经济（3个）
    'population', 'population_land', 'nightlight',
    # 动态气候（6个）
    'lst_day_mean', 'lst_night_mean',
    'et_sum', 'pet_sum',
    'ndvi_mean', 'evi_mean',
    # 动态生态（2个）
    'fire_count', 'vpd_mean',
    # 动态森林时序（3个）
    'forest_age_proxy',
    'years_since_last_loss', 'prior_year_loss',
    # 动态生物量（1个）
    'agb_mean',
]

# ══════════════════════════════════════════════════════════════════════
# 模块级缓存
# ══════════════════════════════════════════════════════════════════════
WORLDPOP_NATIVE_PROJ = ee.ImageCollection('WorldPop/GP/100m/pop').first().projection()
VIIRS_NATIVE_PROJ    = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG').first().projection()
CFATD_COL            = ee.ImageCollection('projects/ee-caiyt33-catcd/assets/China_Forest_AGB_TimeSeries')

# ══════════════════════════════════════════════════════════════════════
# ★ safe_reduce — 终极防空集机制 ★
# ══════════════════════════════════════════════════════════════════════
def safe_reduce(col, reducer_fn, in_band_names, out_band_names, fill=-9999):
    """
    对 ImageCollection 应用 reducer，重命名并填充缺失值。
    注入防御性占位影像(dummy_img)，确保即使 col 为空，reduce 出来的影像依然具有正确的波段结构。
    """
    dummy_img = ee.Image.constant([0] * len(in_band_names)).rename(in_band_names).updateMask(0)
    safe_col = col.merge(ee.ImageCollection([dummy_img]))
    
    return (
        reducer_fn(safe_col)
        .rename(out_band_names)
        .unmask(fill)
        .toFloat()
    )

# ══════════════════════════════════════════════════════════════════════
# 模块 0：损失面积比例
# ══════════════════════════════════════════════════════════════════════
def build_loss_fraction(gfc_img, yr_short):
    forest_30m = gfc_img.select('treecover2000').gte(30)
    loss_yr_30m = (
        gfc_img.select('lossyear').eq(yr_short)
        .unmask(0)               # ★ 稳定分母
        .updateMask(forest_30m) 
    )
    loss_frac = (
        loss_yr_30m
        .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=2048)
        .reproject(crs=CRS_EXPORT, scale=SCALE_M)
        .rename('loss_fraction')
        .unmask(0)
    )
    loss_bin_5  = loss_frac.gte(0.05).rename('loss_binary_5pct')
    loss_bin_50 = loss_frac.gte(0.50).rename('loss_binary_50pct')
    return ee.Image([loss_frac, loss_bin_5, loss_bin_50])


# ══════════════════════════════════════════════════════════════════════
# 模块 1：静态协变量
# ══════════════════════════════════════════════════════════════════════
def get_static_covariates(china_geom, pa_fc):
    srtm = ee.Image('USGS/SRTMGL1_003')
    elevation = (
        srtm.select('elevation')
        .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=2048)
        .reproject(crs=CRS_EXPORT, scale=SCALE_M)
        .rename('elevation').unmask(-9999)
    )
    slope = (
        ee.Terrain.slope(srtm)
        .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=2048)
        .reproject(crs=CRS_EXPORT, scale=SCALE_M)
        .rename('slope').unmask(-9999)
    )
    aspect_deg = (
        ee.Terrain.aspect(srtm)
        .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=2048)
        .reproject(crs=CRS_EXPORT, scale=SCALE_M)
    )
    aspect_rad = aspect_deg.multiply(math.pi / 180.0)
    aspect_sin = aspect_rad.sin().rename('aspect_sin').unmask(-9999).toFloat()
    aspect_cos = aspect_rad.cos().rename('aspect_cos').unmask(-9999).toFloat()

    province_fc = ee.FeatureCollection(
        config.GEE_PROVINCE_ASSET
    )
    province_img = (
        province_fc
        .map(lambda f: f.set('gb_num', ee.Number.parse(f.get('gb')).mod(1000000)))
        .reduceToImage(properties=['gb_num'], reducer=ee.Reducer.first())
        .rename('province_id').unmask(-9999).toInt32()
    )

    pa_raster = ee.Image().paint(pa_fc, 1)
    pa_dist_km = (
        pa_raster
        .distance(kernel=ee.Kernel.euclidean(250000, 'meters'), skipMasked=False)
        .divide(1000)
        .rename('pa_dist_km')
        .unmask(250)
    )

    travel_time = (
        ee.Image('projects/malariaatlasproject/assets/accessibility/'
                 'accessibility_to_cities/2015_v1_0')
        .select('accessibility')
        .resample('bilinear')
        .rename('travel_time_min').unmask(-9999)
    )

    grip_roads = ee.FeatureCollection(
        'projects/sat-io/open-datasets/GRIP4/South-East-Asia'
    )
    road_mask = (
        ee.Image(0).paint(grip_roads, 1)
        .selfMask()
        .reproject(crs=CRS_EXPORT, scale=SCALE_M)
    )
    dist_to_road_km = (
        road_mask
        .distance(kernel=ee.Kernel.euclidean(MAX_DIST_M, 'meters'), skipMasked=False)
        .divide(1000)
        .rename('dist_to_road_km')
        .unmask(MAX_DIST_M / 1000)
        .toFloat()
    )

    modis_lc = (
        ee.ImageCollection('MODIS/061/MCD12Q1')
        .filter(ee.Filter.calendarRange(2020, 2020, 'year'))
        .first()
        .select('LC_Type1')
    )
    cropland_mask = (
        modis_lc.eq(12).Or(modis_lc.eq(14))
        .selfMask()
        .reproject(crs=CRS_EXPORT, scale=SCALE_M)
    )
    dist_to_cropland_m = (
        cropland_mask
        .distance(kernel=ee.Kernel.euclidean(MAX_DIST_M, 'meters'), skipMasked=False)
        .rename('dist_to_cropland_m')
        .unmask(MAX_DIST_M)
        .toFloat()
    )

    return ee.Image([
        elevation, slope, province_img, pa_dist_km, travel_time,
        aspect_sin, aspect_cos,
        dist_to_road_km,
        dist_to_cropland_m,
    ])

# ══════════════════════════════════════════════════════════════════════
# 模块 2：动态协变量
# ══════════════════════════════════════════════════════════════════════
def get_dynamic_covariates(year: int, gfc_img):
    yr_short = year - 2000

    # ── 2a. 人口 ──────────────────────────────────────────────────────
    safe_pop_yr = min(max(year, 2000), 2020)
    pop_world_col = (
        ee.ImageCollection('WorldPop/GP/100m/pop')
        .filter(ee.Filter.eq('year', safe_pop_yr))
        .filter(ee.Filter.eq('country', 'CHN'))
    )
    pop_world = (
        pop_world_col.mosaic()
        .setDefaultProjection(WORLDPOP_NATIVE_PROJ)
        .reduceResolution(reducer=ee.Reducer.sum(), maxPixels=2048)
        .reproject(crs=CRS_EXPORT, scale=SCALE_M)
        .rename('population').unmask(-9999)
    )

    safe_landscan_yr = min(max(year, 2000), 2023)
    pop_landscan = (
        ee.ImageCollection('projects/sat-io/open-datasets/ORNL/LANDSCAN_GLOBAL')
        .filter(ee.Filter.calendarRange(safe_landscan_yr, safe_landscan_yr, 'year'))
        .first()
        .select('b1').rename('population_land')
        .resample('bilinear').unmask(-9999)
    )

    # ── 2b. 夜间灯光 ──────────────────────────────────────────────────
    if year <= 2013:
        ntl_img = (
            ee.ImageCollection('NOAA/DMSP-OLS/NIGHTTIME_LIGHTS')
            .filter(ee.Filter.calendarRange(year, year, 'year'))
            .first()
            .select('stable_lights').rename('nightlight')
            .resample('bilinear').unmask(-9999)
        )
    else:
        viirs_col = (
            ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
            .filter(ee.Filter.calendarRange(year, year, 'year'))
            .select('avg_rad')
        )
        ntl_img = (
            viirs_col.mean()
            .setDefaultProjection(VIIRS_NATIVE_PROJ)
            .rename('nightlight').resample('bilinear').unmask(-9999)
        )

    # ── 2c. 地表温度 ──────────────────────────────────────────────────
    def lst_reducer(col):
        def scale_lst(img):
            d_raw = img.select('LST_Day_1km')
            n_raw = img.select('LST_Night_1km')
            day   = d_raw.multiply(0.02).subtract(273.15).updateMask(d_raw.neq(0)).toFloat()
            night = n_raw.multiply(0.02).subtract(273.15).updateMask(n_raw.neq(0)).toFloat()
            return day.rename('lst_day').addBands(night.rename('lst_night'))
        return col.map(scale_lst).mean()

    lst_col = (
        ee.ImageCollection('MODIS/061/MOD11A2')
        .filter(ee.Filter.calendarRange(year, year, 'year'))
        .select(['LST_Day_1km', 'LST_Night_1km'])
    )
    lst_bands      = safe_reduce(lst_col, lst_reducer,
                                 ['LST_Day_1km', 'LST_Night_1km'],
                                 ['lst_day_mean', 'lst_night_mean'])
    lst_day_mean   = lst_bands.select('lst_day_mean')
    lst_night_mean = lst_bands.select('lst_night_mean')

    # ── 2d. ET/PET ★ 动态切换与防爆机制 ★ ──────────────────────────────
    if year >= 2001:
        et_dataset_id = 'MODIS/061/MOD16A2GF' if year <= 2020 else 'MODIS/061/MOD16A2'
        et_col = (
            ee.ImageCollection(et_dataset_id)
            .filter(ee.Filter.calendarRange(year, year, 'year'))
            .select(['ET', 'PET'])
        )
        def et_reducer(col):
            def scale_et(img):
                et  = img.select('ET').updateMask(img.select('ET').neq(32767)).multiply(0.1).toFloat()
                pet = img.select('PET').updateMask(img.select('PET').neq(32767)).multiply(0.1).toFloat()
                return et.rename('et').addBands(pet.rename('pet'))
            return col.map(scale_et).reduce(ee.Reducer.sum()).rename(['et_sum', 'pet_sum'])
        et_pet_bands = safe_reduce(et_col, et_reducer, ['ET', 'PET'], ['et_sum', 'pet_sum'])
    else:
        et_pet_bands = ee.Image.constant([-9999, -9999]).rename(['et_sum', 'pet_sum']).toFloat()

    et_sum_img  = et_pet_bands.select('et_sum').toFloat()
    pet_sum_img = et_pet_bands.select('pet_sum').toFloat()

    # ── 2e. 植被指数 ──────────────────────────────────────────────────
    def vi_reducer(col):
        def scale_vi(img):
            ndvi = img.select('NDVI').updateMask(img.select('NDVI').gt(-2000)).multiply(0.0001).toFloat()
            evi  = img.select('EVI').updateMask(img.select('EVI').gt(-2000)).multiply(0.0001).toFloat()
            return ndvi.rename('ndvi').addBands(evi.rename('evi'))
        return col.map(scale_vi).mean()

    vi_col = (
        ee.ImageCollection('MODIS/061/MOD13A3')
        .filter(ee.Filter.calendarRange(year, year, 'year'))
        .select(['NDVI', 'EVI'])
    )
    vi_bands  = safe_reduce(vi_col, vi_reducer, ['NDVI', 'EVI'], ['ndvi_mean', 'evi_mean'])
    ndvi_mean = vi_bands.select('ndvi_mean')
    evi_mean  = vi_bands.select('evi_mean')

    # ── 2f. 火点 ──────────────────────────────────────────────────────
    def fire_reducer(col):
        return col.map(lambda img: img.gte(8).rename('fire')).sum()

    fire_col = (
        ee.ImageCollection('MODIS/061/MOD14A2')
        .filter(ee.Filter.calendarRange(year, year, 'year'))
        .select('FireMask')
    )
    fire_count = (
        safe_reduce(fire_col, fire_reducer, ['FireMask'], ['fire_count'], fill=0)
        .select('fire_count').unmask(0)
    )

    # ── 2g. VPD（迁移至 ERA5-Land）────────────────────────────────────
    def vpd_reducer(col):
        def calc_vpd(img):
            t_c  = img.select('temperature_2m').subtract(273.15)
            td_c = img.select('dewpoint_temperature_2m').subtract(273.15)
            es   = t_c.expression('6.112 * exp(17.67 * T / (T + 243.5))',    {'T':  t_c})
            ea   = td_c.expression('6.112 * exp(17.67 * Td / (Td + 243.5))', {'Td': td_c})
            return es.subtract(ea).max(0).rename('vpd')
        return col.map(calc_vpd).mean()

    era5_col = (
        ee.ImageCollection('ECMWF/ERA5_LAND/MONTHLY_AGGR')
        .filter(ee.Filter.calendarRange(year, year, 'year'))
        .select(['temperature_2m', 'dewpoint_temperature_2m'])
    )
    vpd_mean = (
        safe_reduce(era5_col, vpd_reducer,
                    ['temperature_2m', 'dewpoint_temperature_2m'],
                    ['vpd_mean'])
        .select('vpd_mean').resample('bilinear')
    )

    # ── 2h. 动态森林时序特征 ─────────────────────────────────────────
    lossyear_1km = (
        gfc_img.select('lossyear')
        .reduceResolution(reducer=ee.Reducer.mode(), maxPixels=2048)
        .reproject(crs=CRS_EXPORT, scale=SCALE_M)
    )
    treecover_1km = (
        gfc_img.select('treecover2000')
        .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=2048)
        .reproject(crs=CRS_EXPORT, scale=SCALE_M)
    )

    loss_prior_to_current = lossyear_1km.gt(0).And(lossyear_1km.lt(yr_short))
    forest_age_proxy = (
        treecover_1km
        .updateMask(treecover_1km.gte(30))
        .where(loss_prior_to_current, 0)
        .rename('forest_age_proxy')
        .unmask(0).toFloat()
    )

    years_since_last_loss = (
        ee.Image(yr_short)
        .subtract(lossyear_1km)
        .where(lossyear_1km.eq(0), yr_short)
        .clamp(0, 24)
        .rename('years_since_last_loss')
        .unmask(-9999).toFloat()
    )

    prior_yr_short = yr_short - 1
    if prior_yr_short >= 1:
        prior_year_loss = (
            lossyear_1km.eq(prior_yr_short)
            .rename('prior_year_loss').unmask(0).toFloat()
        )
    else:
        prior_year_loss = ee.Image.constant(0).rename('prior_year_loss').toFloat()

    # ── 2i. 地上生物量 ────────────────────────────────────────────────
    agb_img = (
        CFATD_COL
        .filter(ee.Filter.eq('year', min(year, 2023)))
        .first()
        .select('AGB')
        .resample('bilinear')
        .rename('agb_mean')
        .unmask(-9999).toFloat()
    )

    return ee.Image([
        pop_world, pop_landscan, ntl_img,
        lst_day_mean, lst_night_mean,
        et_sum_img, pet_sum_img,
        ndvi_mean, evi_mean,
        fire_count, vpd_mean,
        forest_age_proxy,
        years_since_last_loss, prior_year_loss,
        agb_img,
    ])


# ══════════════════════════════════════════════════════════════════════
# 模块 3：加载基础数据
# ══════════════════════════════════════════════════════════════════════
print('Step 1: 加载基础数据...')

china_fc   = ee.FeatureCollection(config.GEE_PROVINCE_ASSET)
china_geom = china_fc.geometry()
pa_fc      = ee.FeatureCollection(config.GEE_PA_ASSET)

zone_img       = ee.Image(GEE_ASSET_ZONE).rename('zone_id')
inside_pa_flag = zone_img.eq(1).rename('inside_pa_flag').toByte()
zone_mask_1_13 = zone_img.gte(1).And(zone_img.lte(13))

gfc = ee.Image('UMD/hansen/global_forest_change_2024_v1_12')

treecover = (
    gfc.select('treecover2000')
    .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=2048)
    .reproject(crs=CRS_EXPORT, scale=SCALE_M)
    .rename('treecover2000')
)

drivers_img     = ee.Image('projects/landandcarbon/assets/wri_gdm_drivers_forest_loss_1km/v1_2_2001_2024')
driver_code_img = drivers_img.select('classification').unmask(0).rename('driver_code')
prob_img        = (
    drivers_img
    .select([f'probability_{i}' for i in range(1, 8)])
    .divide(250.0).resample('bilinear').unmask(0)
    .rename(['prob_perm_agri', 'prob_hard_commodity', 'prob_shifting_cult',
             'prob_logging', 'prob_wildfire', 'prob_settlements', 'prob_other_natural'])
)

base_valid_mask = treecover.gte(30).And(zone_mask_1_13)
print('  ok')

# ══════════════════════════════════════════════════════════════════════
# 模块 4：静态协变量
# ══════════════════════════════════════════════════════════════════════
print('Step 2: 构建静态协变量...')
static_covs = get_static_covariates(china_geom, pa_fc)
lonlat      = ee.Image.pixelLonLat()
print('  ok')

# ══════════════════════════════════════════════════════════════════════
# 自检日志
# ══════════════════════════════════════════════════════════════════════
print(f'\n{"="*68}')
print(f'  v4.9.6 波段数量确认: {len(BAND_NAMES)} 个波段 (Float32)')
print(f'{"="*68}')

# ══════════════════════════════════════════════════════════════════════
# 模块 5：逐年提交导出任务
# ══════════════════════════════════════════════════════════════════════
print(f'\nStep 3: 提交 {len(YEARS_TO_RUN)} 个年份的导出任务...')
print(f'输出文件夹: {GDRIVE_FOLDER}\n')

for year in YEARS_TO_RUN:
    yr_short = year - 2000
    print(f'  [{year}] 构建影像...')

    loss_bands   = build_loss_fraction(gfc, yr_short)
    dynamic_covs = get_dynamic_covariates(year, gfc)

    pixel_img = (
        lonlat.toFloat()
        .addBands(zone_img)
        .addBands(inside_pa_flag)
        .addBands(loss_bands)
        .addBands(driver_code_img)
        .addBands(treecover)
        .addBands(prob_img)
        .addBands(static_covs)
        .addBands(dynamic_covs)
        .toFloat()
        .updateMask(base_valid_mask)
        .select(BAND_NAMES)
    )

    task = ee.batch.Export.image.toDrive(
        image          = pixel_img,
        description    = f'covariate_tif_v496_yr{year}_{RUN_TS}',
        folder         = GDRIVE_FOLDER,
        fileNamePrefix = f'covariate_v496_zone1_13_yr{year}',
        region         = china_geom,
        scale          = SCALE_M,
        crs            = CRS_EXPORT,
        maxPixels      = 1e13,
        fileFormat     = 'GeoTIFF',
        formatOptions  = {'cloudOptimized': True},
    )
    task.start()
    print(f'  [{year}] ✅ 任务已提交')

print(f"""
══════════════════════════════════════════════════════════════
✅ 全部 {len(YEARS_TO_RUN)} 个任务已提交！
📁 Google Drive 文件夹 : {GDRIVE_FOLDER}
👉 查看任务进度: https://code.earthengine.google.com/tasks
══════════════════════════════════════════════════════════════
""")
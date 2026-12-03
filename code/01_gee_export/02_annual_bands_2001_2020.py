# -*- coding: utf-8 -*-
# ══════════════════════════════════════════════════════════════════════
# Step B — v4.9.3：[面积修复版] 恢复 build_loss_fraction 的正确 unmask 顺序
#
#   核心修复（相对 v4.9.1 的唯一改动）：
#     build_loss_fraction 中恢复 .unmask(0)，与 v3.15 保持一致。
#     这是导致 loss_fraction 数值偏大 ~19 倍、面积估算达 207 万 ha 的根因。
#
#   修复前（v4.9.1）：
#     .eq(yr_short).updateMask(forest_30m)
#     → reduceResolution 分母 = 有林30m像元数（分母偏小，lf偏大）
#
#   修复后（v4.9.3 = v3.15 正确顺序）：
#     .eq(yr_short).unmask(0).updateMask(forest_30m)
#     → 先将Hansen掩膜区（水体等）填0，再只保留有林像元
#     → reduceResolution 分母更稳定，lf数值与v3.15一致（均值~0.0013）
#     → Python端面积还原公式：lf × (tc/100) × pixel_area ≈ 11万ha
#
#   继承 v4.9.1 的所有修复：
#     - MAX_DIST_M = 250km（规避 GEE 512 像素内核限制）
#     - 动态特征先 reduceResolution 至 1km（阻断 2^31 爆存）
#     - ee.Image.distance(kernel) 替代 fastDistanceTransform
#     - MODIS 500m 耕地替代 10m ESA WorldCover（规避960亿像元展开）
#     - pa_dist_km 保留（论文核心变量）
#
#   总波段数：40 个
#   使用说明：
#     1. 先跑 YEARS_TO_RUN = [2001]，用验证脚本确认面积 ~11 万 ha
#     2. 确认后改为 YEARS_TO_RUN = list(range(2001, 2025)) 跑全年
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
GDRIVE_FOLDER = f'GEE_covariate_tif_v493_{RUN_TS}'

GEE_ASSET_ZONE = config.GEE_ZONE_ASSET_FROZEN

MAX_DIST_M = 250000   # 250km，对应 501 像素内核直径（GEE 上限 512）

YEARS_TO_RUN = list(range(2001, 2025))   # ← 确认面积正确后改为 list(range(2001, 2025))

# ══════════════════════════════════════════════════════════════════════
# 完整波段名（40 个）
# ══════════════════════════════════════════════════════════════════════
BAND_NAMES = [
    # 空间标识（4个）
    'longitude', 'latitude',
    'zone_id', 'inside_pa_flag',
    # 森林损失（3个）
    'loss_fraction', 'loss_binary_5pct', 'loss_binary_50pct',
    # 驱动因素（8个）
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
# 模块级缓存（避免重复初始化）
# ══════════════════════════════════════════════════════════════════════
WORLDPOP_NATIVE_PROJ = ee.ImageCollection('WorldPop/GP/100m/pop').first().projection()
VIIRS_NATIVE_PROJ    = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG').first().projection()
CFATD_COL            = ee.ImageCollection('projects/ee-caiyt33-catcd/assets/China_Forest_AGB_TimeSeries')


def safe_reduce(col, reducer_fn, in_band_names, out_band_names, fill=-9999):
    """对 ImageCollection 应用 reducer，重命名并填充缺失值。"""
    return (
        reducer_fn(col)
        .rename(out_band_names)
        .unmask(fill)
        .toFloat()
    )


# ══════════════════════════════════════════════════════════════════════
# 模块 0：损失面积比例
# ★ v4.9.3 核心修复：恢复 .unmask(0)，与 v3.15 完全一致
# ══════════════════════════════════════════════════════════════════════
def build_loss_fraction(gfc_img, yr_short):
    """
    构建当年损失比例波段。

    计算逻辑：
      1. .eq(yr_short)         → 当年损失像元=1，其余（含无损失、其他年份）=0或掩膜
      2. .unmask(0)            → ★关键：将Hansen数据集的原生掩膜区（水体、无效区）
                                  强制填为0，确保 reduceResolution 分母稳定
      3. .updateMask(forest_30m) → 只保留有林像元参与聚合
      4. reduceResolution(mean)  → 1km格内有林像元的损失比例

    Python端面积还原公式（与本函数配套）：
      loss_area_ha = loss_fraction × (treecover2000/100) × pixel_area_ha
    """
    forest_30m = gfc_img.select('treecover2000').gte(30)

    loss_yr_30m = (
        gfc_img.select('lossyear').eq(yr_short)
        .unmask(0)              # ★ 恢复此行：先将所有掩膜像元填 0，稳定分母
        .updateMask(forest_30m) #   再只保留有林像元参与 mean() 聚合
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
    """
    构建所有静态（不随年份变化）协变量，共 9 个波段：
      elevation, slope, province_id, pa_dist_km, travel_time_min,
      aspect_sin, aspect_cos, dist_to_road_km, dist_to_cropland_m
    """

    # ── 地形：USGS SRTM 30m ──────────────────────────────────────────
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

    # ── 省级行政区 ID ────────────────────────────────────────────────
    province_fc = ee.FeatureCollection(
        config.GEE_PROVINCE_ASSET
    )
    province_img = (
        province_fc
        .map(lambda f: f.set('gb_num', ee.Number.parse(f.get('gb')).mod(1000000)))
        .reduceToImage(properties=['gb_num'], reducer=ee.Reducer.first())
        .rename('province_id').unmask(-9999).toInt32()
    )

    # ── 保护区距离：矢量 → 距离变换（无高分栅格展开风险）──────────────
    pa_raster = ee.Image().paint(pa_fc, 1)
    pa_dist_km = (
        pa_raster
        .distance(kernel=ee.Kernel.euclidean(250000, 'meters'), skipMasked=False)
        .divide(1000)
        .rename('pa_dist_km')
        .unmask(250)    # 超出250km内核范围的像元填250（上限值）
    )

    # ── 城市可达性：Malaria Atlas 2015 ──────────────────────────────
    travel_time = (
        ee.Image('projects/malariaatlasproject/assets/accessibility/'
                 'accessibility_to_cities/2015_v1_0')
        .select('accessibility')
        .resample('bilinear')
        .rename('travel_time_min').unmask(-9999)
    )

    # ── 道路距离：GRIP4 South-East-Asia 矢量路网（含中国）──────────────
    # 数据来源：projects/sat-io/open-datasets/GRIP4/South-East-Asia
    # 测试确认：5,244,510条要素，北京测试点≈12.2km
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
        .unmask(MAX_DIST_M / 1000)  # 超出搜索范围的像元填最大值
        .toFloat()
    )

    # ── 农田距离：MODIS MCD12Q1 500m（class 12=耕地, class 14=耕地/自然植被）
    # 注：v4.9.1起改用MODIS 500m替代ESA WorldCover 10m，
    #     规避 reduceResolution 展开约960亿像元导致的 2^31 超限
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
    """
    构建所有动态（随年份变化）协变量，共 15 个波段：
      population, population_land, nightlight,
      lst_day_mean, lst_night_mean, et_sum, pet_sum,
      ndvi_mean, evi_mean, fire_count, vpd_mean,
      forest_age_proxy, years_since_last_loss, prior_year_loss,
      agb_mean

    ★ v4.9.1修复：lossyear/treecover2000 先 reduceResolution 至 1km，
      阻断 30m 原生分辨率下 .eq()/.unmask() 触发全国展开（约106亿像元）。
    """
    yr_short = year - 2000

    # ── 2a. 人口：WorldPop 100m ──────────────────────────────────────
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

    # ── 2b. 人口：ORNL LandScan ──────────────────────────────────────
    safe_landscan_yr = min(max(year, 2000), 2023)
    pop_landscan = (
        ee.ImageCollection('projects/sat-io/open-datasets/ORNL/LANDSCAN_GLOBAL')
        .filter(ee.Filter.calendarRange(safe_landscan_yr, safe_landscan_yr, 'year'))
        .first()
        .select('b1').rename('population_land')
        .resample('bilinear').unmask(-9999)
    )

    # ── 2c. 夜间灯光：DMSP-OLS(≤2013) / VIIRS(>2013) ─────────────────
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

    # ── 2d. 地表温度：MODIS MOD11A2 ─────────────────────────────────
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

    # ── 2e. 蒸散发：MODIS MOD16A2GF（2001年起有数据）────────────────
    if year >= 2001:
        et_col = (
            ee.ImageCollection('MODIS/061/MOD16A2GF')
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

    et_sum_img  = et_pet_bands.select('et_sum').unmask(-9999).toFloat()
    pet_sum_img = et_pet_bands.select('pet_sum').unmask(-9999).toFloat()

    # ── 2f. 植被指数：MODIS MOD13A3 ─────────────────────────────────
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

    # ── 2g. 火点：MODIS MOD14A2 ─────────────────────────────────────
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

    # ── 2h. 水汽压差 VPD：ERA5 月均温+露点温度 ──────────────────────
    def vpd_reducer(col):
        def calc_vpd(img):
            t_c  = img.select('mean_2m_air_temperature').subtract(273.15)
            td_c = img.select('dewpoint_2m_temperature').subtract(273.15)
            es   = t_c.expression('6.112 * exp(17.67 * T / (T + 243.5))',    {'T':  t_c})
            ea   = td_c.expression('6.112 * exp(17.67 * Td / (Td + 243.5))', {'Td': td_c})
            return es.subtract(ea).max(0).rename('vpd')
        return col.map(calc_vpd).mean()

    era5_col = (
        ee.ImageCollection('ECMWF/ERA5/MONTHLY')
        .filter(ee.Filter.calendarRange(year, year, 'year'))
        .select(['mean_2m_air_temperature', 'dewpoint_2m_temperature'])
    )
    vpd_mean = (
        safe_reduce(era5_col, vpd_reducer,
                    ['mean_2m_air_temperature', 'dewpoint_2m_temperature'],
                    ['vpd_mean'])
        .select('vpd_mean').resample('bilinear')
    )

    # ── 2i. 动态森林时序特征 ─────────────────────────────────────────
    # ★ 关键：先将 lossyear/treecover2000 从 30m 降至 1km，
    #   阻断后续 .eq()/.unmask() 在 30m 全国尺度展开（约106亿像元 → 2^31超限）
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

    # forest_age_proxy：严格早于当前年份的损失区域标为0（已扰动），
    # 其余保留原始treecover2000值（作为林龄代理）
    loss_prior_to_current = lossyear_1km.gt(0).And(lossyear_1km.lt(yr_short))
    forest_age_proxy = (
        treecover_1km
        .updateMask(treecover_1km.gte(30))
        .where(loss_prior_to_current, 0)
        .rename('forest_age_proxy')
        .unmask(0).toFloat()
    )

    # years_since_last_loss：距上次损失的年数（未损失区域填当前yr_short）
    years_since_last_loss = (
        ee.Image(yr_short)
        .subtract(lossyear_1km)
        .where(lossyear_1km.eq(0), yr_short)
        .clamp(0, 24)
        .rename('years_since_last_loss')
        .unmask(-9999).toFloat()
    )

    # prior_year_loss：前一年是否发生损失（二值，2001年无前序数据填0）
    prior_yr_short = yr_short - 1
    if prior_yr_short >= 1:
        prior_year_loss = (
            lossyear_1km.eq(prior_yr_short)
            .rename('prior_year_loss').unmask(0).toFloat()
        )
    else:
        prior_year_loss = ee.Image.constant(0).rename('prior_year_loss').toFloat()

    # ── 2j. 地上生物量 AGB：CFATD 中山大学（1985-2023）──────────────
    # 2024年用2023年值代替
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

# treecover2000 降至 1km（用于 base_valid_mask 和 Python 端面积还原）
treecover = (
    gfc.select('treecover2000')
    .reduceResolution(reducer=ee.Reducer.mean(), maxPixels=2048)
    .reproject(crs=CRS_EXPORT, scale=SCALE_M)
    .rename('treecover2000')
)

# 驱动因素分类与概率
drivers_img     = ee.Image('projects/landandcarbon/assets/wri_gdm_drivers_forest_loss_1km/v1_2_2001_2024')
driver_code_img = drivers_img.select('classification').unmask(0).rename('driver_code')
prob_img        = (
    drivers_img
    .select([f'probability_{i}' for i in range(1, 8)])
    .divide(250.0).resample('bilinear').unmask(0)
    .rename(['prob_perm_agri', 'prob_hard_commodity', 'prob_shifting_cult',
             'prob_logging', 'prob_wildfire', 'prob_settlements', 'prob_other_natural'])
)

# 有效像元掩膜：treecover≥30% 且在 zone 1-13 内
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
print(f'  v4.9.3 波段数量确认: {len(BAND_NAMES)} 个波段')
print(f'{"="*68}')
print()
print('  ★ 相对 v4.9.1 的唯一改动：')
print('    build_loss_fraction 恢复 .unmask(0)（v3.15 正确顺序）')
print('    预期 loss_fraction 均值：~0.0013（与 v3.15 一致）')
print('    预期损失面积：~11 万公顷（而非 v4.9.1 的 207 万）')
print()
print('  继承 v4.9.1 的所有修复：')
print('    MAX_DIST_M=250km，ee.Image.distance()，MODIS 500m 耕地，')
print('    动态特征先 reduceResolution 至 1km，pa_dist_km 保留')
print()
print('  Python 端面积还原公式（与本版配套）：')
print('    loss_area_ha = loss_fraction × (treecover2000/100) × pixel_area_ha')
print()

# ══════════════════════════════════════════════════════════════════════
# 模块 5：逐年提交导出任务
# ══════════════════════════════════════════════════════════════════════
print(f'Step 3: 提交 {len(YEARS_TO_RUN)} 个年份的导出任务...')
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
        description    = f'covariate_tif_v493_yr{year}_{RUN_TS}',
        folder         = GDRIVE_FOLDER,
        fileNamePrefix = f'covariate_v493_zone1_13_yr{year}',
        region         = china_geom,
        scale          = SCALE_M,
        crs            = CRS_EXPORT,
        maxPixels      = 1e13,
        fileFormat     = 'GeoTIFF',
        formatOptions  = {'cloudOptimized': True},
    )
    task.start()
    print(f'  [{year}] ✅ 任务已提交')

print(f'\n全部 {len(YEARS_TO_RUN)} 个任务提交完成')
print(f'输出目录: {GDRIVE_FOLDER}')
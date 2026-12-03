# -*- coding: utf-8 -*-
"""
covariates_config.py — 协变量配置 (Single Source of Truth)
=============================================================================
唯一真相源 (Single Source of Truth) for:
  - ML 侧 (xgb_dirC v4.5.11.2 及后续版本) 的特征白名单
  - 因果匹配侧 (causal_matching_PA v4.1 及后续版本) 的匹配协变量
  - 特征聚类、显示名、单位等元数据

任何 ML / matching 脚本都必须 from covariates_config import ...
而不能在自己的脚本里另行硬编码同名列表, 否则会出现
"哪一侧又加/删了一个变量" 的不一致问题.

【关键设计原则】
  1. PIXEL_FEATURE_WHITELIST 与 MATCHING_COVARIATES 必须保持一致.
     当前两者都是 21 个变量, 通过 MATCHING_COVARIATES = list(PIXEL_FEATURE_WHITELIST)
     强制等价 — 不允许任何一侧偷偷加减.
  2. EXCLUDED_VARIABLES 显式记录"为什么被剔除", 避免后人不知情又加回来.
  3. import 时自动跑 _validate(), 保证至少不出现长度不匹配 / 重复 / 笔误.

【历史变更】
  v1.0 (2026-05): 从 v4.5.11.1 抽取, 同时永久剔除 pa_dist_km_vec
                  (违反 PA 内/外定义独立性, 见 EXCLUDED_VARIABLES 注释).
"""

CONFIG_VERSION = "1.0"


# =============================================================================
# 1. 像元级特征白名单 (21 个) — ML 与 matching 共用
# =============================================================================

PIXEL_FEATURE_WHITELIST = [
    # ── 可达性 (3) ──
    "dist_to_road_km",
    "dist_to_cropland_km",
    "travel_time_min",

    # ── 人类压力 (3) ──
    "population_lt_mean",
    "population_land_lt_mean",
    "nightlight_lt_mean",

    # ── 气候 / 热力 (7) ──
    "lst_day_mean_lt_mean",
    "lst_night_mean_lt_mean",
    "lst_diurnal_range_lt_mean",
    "et_sum_lt_mean",
    "et_pet_ratio_lt_mean",
    "pet_sum_lt_mean",
    "water_deficit_lt_mean",

    # ── 植被 (4) ──
    "ndvi_mean_lt_mean",
    "evi_mean_lt_mean",
    "agb_mean_lt_mean",
    "treecover2000",

    # ── 地形 (4) ──
    "elevation",
    "slope",
    "aspect_cos",
    "aspect_sin",
]


# =============================================================================
# 2. 固定效应列 (仅 ML 用; matching 不用)
# =============================================================================

FIXED_EFFECT_COLS = ["province_id", "elev_bin_code"]


# =============================================================================
# 3. 匹配协变量 — 与 PIXEL_FEATURE_WHITELIST 等价
# =============================================================================
# 用 list(...) 拷贝而不是直接赋值: 防止某一侧 append/pop 时把另一侧也改了.

MATCHING_COVARIATES = list(PIXEL_FEATURE_WHITELIST)


# =============================================================================
# 4. 显式剔除的变量 (记录原因, 不许偷偷加回)
# =============================================================================

EXCLUDED_VARIABLES = {
    "pa_dist_km_vec": (
        "Definitional / post-treatment variable. "
        "PA 内部所有像元 pa_dist_km_vec ≈ 0, PA 外部按定义 > 0; "
        "在 matching 侧违反 overlap (PSM 完全分离 / CEM 仅 0.3% 保留率); "
        "在 ML 侧使 InsidePA 模型该列近零方差、OutsidePA 模型该列与 zone_id 冗余, "
        "破坏 Inside vs Outside 的 SHAP 跨组对比. 任何 PA 因果味分析中均禁用."
    ),
}


# =============================================================================
# 5. 特征聚类 (主要 ML 侧用)
# =============================================================================

FEATURE_CLUSTERS = {
    "Human Activity": [
        "dist_to_road_km", "dist_to_cropland_km", "travel_time_min",
        "population_lt_mean", "population_land_lt_mean", "nightlight_lt_mean",
    ],
    "Climate / Water": [
        "lst_day_mean_lt_mean", "lst_night_mean_lt_mean", "lst_diurnal_range_lt_mean",
        "et_sum_lt_mean", "et_pet_ratio_lt_mean", "pet_sum_lt_mean",
        "water_deficit_lt_mean",
    ],
    "Vegetation Baseline": [
        "ndvi_mean_lt_mean", "evi_mean_lt_mean", "agb_mean_lt_mean", "treecover2000",
    ],
    "Topography": [
        "elevation", "slope", "aspect_cos", "aspect_sin",
    ],
    "Fixed Effects": [
        "province_id", "elev_bin_code",
    ],
}

CLUSTER_COLORS = {
    "Human Activity":      "#C0392B",
    "Climate / Water":     "#D68910",
    "Vegetation Baseline": "#1E8449",
    "Topography":          "#6C3483",
    "Fixed Effects":       "#7F8C8D",
}


# =============================================================================
# 6. 特征显示名与单位 (ML 侧绘图用)
# =============================================================================

FEATURE_NICE_NAMES = {
    "dist_to_road_km":               "Distance to road",
    "dist_to_cropland_km":           "Distance to cropland",
    "travel_time_min":               "Travel time",
    "population_lt_mean":            "Population density",
    "population_land_lt_mean":       "Population (land-masked)",
    "nightlight_lt_mean":            "Nightlight intensity",
    "lst_day_mean_lt_mean":          "LST day mean",
    "lst_night_mean_lt_mean":        "LST night mean",
    "lst_diurnal_range_lt_mean":     "LST diurnal range",
    "et_sum_lt_mean":                "Evapotranspiration sum",
    "et_pet_ratio_lt_mean":          "ET / PET ratio",
    "pet_sum_lt_mean":               "Potential ET sum",
    "water_deficit_lt_mean":         "Water deficit",
    "ndvi_mean_lt_mean":             "NDVI mean",
    "evi_mean_lt_mean":              "EVI mean",
    "agb_mean_lt_mean":              "Aboveground biomass",
    "treecover2000":                 "Tree cover (2000)",
    "elevation":                     "Elevation",
    "slope":                         "Slope",
    "aspect_cos":                    "Aspect (cos)",
    "aspect_sin":                    "Aspect (sin)",
}

FEATURE_UNITS = {
    "dist_to_road_km":               "km",
    "dist_to_cropland_km":           "km",
    "travel_time_min":               "min",
    "population_lt_mean":            "persons/km²",
    "population_land_lt_mean":       "persons/km²",
    "nightlight_lt_mean":            "nW·cm⁻²·sr⁻¹",
    "lst_day_mean_lt_mean":          "°C",
    "lst_night_mean_lt_mean":        "°C",
    "lst_diurnal_range_lt_mean":     "°C",
    "et_sum_lt_mean":                "mm",
    "et_pet_ratio_lt_mean":          "—",
    "pet_sum_lt_mean":               "mm",
    "water_deficit_lt_mean":         "mm",
    "ndvi_mean_lt_mean":             "—",
    "evi_mean_lt_mean":              "—",
    "agb_mean_lt_mean":              "Mg·ha⁻¹",
    "treecover2000":                 "%",
    "elevation":                     "m",
    "slope":                         "°",
    "aspect_cos":                    "—",
    "aspect_sin":                    "—",
}


# =============================================================================
# 7. STATIC / DYNAMIC 原始列 (聚合 _lt_mean 之前的列名, ML 端用)
# =============================================================================

STATIC_COLS = [
    "elevation", "slope", "aspect_cos", "aspect_sin",
    "treecover2000",
    "dist_to_road_km", "dist_to_cropland_km",
    "travel_time_min",
]

DYNAMIC_COLS = [
    "lst_day_mean", "lst_night_mean", "lst_diurnal_range",
    "et_sum", "et_pet_ratio", "pet_sum", "water_deficit",
    "ndvi_mean", "evi_mean", "agb_mean",
    "population", "population_land", "nightlight",
]


# =============================================================================
# 8. 自检 — import 时自动执行, 保证配置内部一致
# =============================================================================

def _validate():
    """Sanity check: 启动时自动运行, 保证四件事
       (1) 无重复名
       (2) ML 和 matching 完全一致
       (3) 显式剔除项不在任何相关列表里
       (4) 聚类覆盖完整
    """
    # (1) 无重复
    assert len(PIXEL_FEATURE_WHITELIST) == len(set(PIXEL_FEATURE_WHITELIST)), \
        f"PIXEL_FEATURE_WHITELIST 有重复"
    assert len(MATCHING_COVARIATES) == len(set(MATCHING_COVARIATES)), \
        f"MATCHING_COVARIATES 有重复"

    # (2) ML 与 matching 等价
    assert MATCHING_COVARIATES == list(PIXEL_FEATURE_WHITELIST), (
        "❌ MATCHING_COVARIATES 已和 PIXEL_FEATURE_WHITELIST 不一致! "
        "这违反了本文件的核心设计前提."
    )

    # (3) 已剔除变量不能潜回任何相关列表
    for bad in EXCLUDED_VARIABLES:
        assert bad not in PIXEL_FEATURE_WHITELIST, (
            f"❌ {bad} 在 EXCLUDED_VARIABLES 但又出现在 PIXEL_FEATURE_WHITELIST!\n"
            f"   原因: {EXCLUDED_VARIABLES[bad]}"
        )
        assert bad not in MATCHING_COVARIATES, \
            f"❌ {bad} 残留在 MATCHING_COVARIATES"
        for cluster_name, feats in FEATURE_CLUSTERS.items():
            assert bad not in feats, \
                f"❌ {bad} 残留在 FEATURE_CLUSTERS['{cluster_name}']"
        assert bad not in FEATURE_NICE_NAMES, f"❌ {bad} 残留在 FEATURE_NICE_NAMES"
        assert bad not in FEATURE_UNITS,      f"❌ {bad} 残留在 FEATURE_UNITS"
        assert bad not in STATIC_COLS,        f"❌ {bad} 残留在 STATIC_COLS"

    # (4) 聚类覆盖完整 (除固定效应外, 每个白名单特征都应在某个聚类里)
    clustered = set()
    for cname, feats in FEATURE_CLUSTERS.items():
        if cname == "Fixed Effects":
            continue
        clustered.update(feats)
    missing = set(PIXEL_FEATURE_WHITELIST) - clustered
    assert not missing, f"❌ 以下特征未被任何聚类收录: {missing}"


_validate()


# =============================================================================
# 9. CLI: 直接运行可打印配置摘要
# =============================================================================

if __name__ == "__main__":
    print("=" * 66)
    print(f"  covariates_config.py  (version {CONFIG_VERSION})")
    print("=" * 66)
    print(f"\n  PIXEL_FEATURE_WHITELIST: {len(PIXEL_FEATURE_WHITELIST)} 个特征")
    for cname, feats in FEATURE_CLUSTERS.items():
        if cname == "Fixed Effects":
            continue
        in_wl = [f for f in feats if f in PIXEL_FEATURE_WHITELIST]
        print(f"\n  [{cname}]  ({len(in_wl)})")
        for f in in_wl:
            unit = FEATURE_UNITS.get(f, "")
            unit_disp = f" [{unit}]" if unit and unit != "—" else ""
            print(f"    {f:<32s}{unit_disp}")

    print(f"\n  FIXED_EFFECT_COLS: {FIXED_EFFECT_COLS}")
    print(f"\n  MATCHING_COVARIATES: {len(MATCHING_COVARIATES)} 个 "
          f"(== PIXEL_FEATURE_WHITELIST? {MATCHING_COVARIATES == list(PIXEL_FEATURE_WHITELIST)})")

    print(f"\n  EXCLUDED_VARIABLES:")
    for var, reason in EXCLUDED_VARIABLES.items():
        print(f"    • {var}")
        print(f"        {reason}")

    print("\n  ✓ _validate() 通过")
    print("=" * 66)

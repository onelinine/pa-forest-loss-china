"""Read-only audit: is the inside-PA wildfire-labelled excess driven by a few years / PAs / provinces,
and how much of Sims-labelled loss co-occurs with an independent annual fire signal (MODIS MOD14A2 fire_count)?
Input (read-only): FE/ml_features_final_with_province_pa_methodA_20260420_220215.parquet
Outputs: CSV tables in ../out_<timestamp>/  (no figures, no GEE)."""
import os, time, json
import numpy as np, pandas as pd, pyarrow.parquet as pq

# ── repository configuration ─────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import config  # noqa: E402

SRC = str(config.FEATURE_PARQUET_METHODA)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out_" + time.strftime("%Y%m%d_%H%M%S"))
os.makedirs(OUT, exist_ok=True)
DRV = ["driver_perm_agri", "driver_hard_commodity", "driver_shifting_cult", "driver_logging",
       "driver_wildfire", "driver_settlements", "driver_other_natural"]
YEARS = np.arange(2001, 2025)

def load(filters, extra):
    cols = ["longitude", "latitude", "year", "loss_fraction", "fire_count"] + DRV + extra
    t = pq.read_table(SRC, columns=cols, filters=filters, read_dictionary=["pixel_province"] if "pixel_province" in extra else None)
    df = t.to_pandas()
    # priority encoding identical to Figure 2: first matching driver wins
    lab = np.zeros(len(df), np.int8); free = np.ones(len(df), bool)
    for k, c in enumerate(DRV, 1):
        m = free & (df[c].values == 1); lab[m] = k; free &= ~m
    df["lab"] = lab; df.drop(columns=DRV, inplace=True)
    # balanced panel -> reshape to (24, n_pix) after sorting by (year, lon, lat)
    o = np.lexsort((df["latitude"].values, df["longitude"].values, df["year"].values))
    df = df.iloc[o].reset_index(drop=True)
    n = len(df) // 24
    lon = df["longitude"].values.reshape(24, n); lat = df["latitude"].values.reshape(24, n)
    assert (lon == lon[0]).all() and (lat == lat[0]).all(), "panel not balanced"
    fc = np.nan_to_num(df["fire_count"].values.reshape(24, n)) > 0
    win = fc.copy(); win[1:] |= fc[:-1]; win[:-1] |= fc[1:]          # fire in y-1, y or y+1
    df["fire_same"] = fc.reshape(-1); df["fire_pm1"] = win.reshape(-1)
    return df

WF, LG = 5, 4
def metrics(d):
    lf = d["loss_fraction"].values; N = len(d)
    wf = lf * (d["lab"].values == WF); lg = lf * (d["lab"].values == LG)
    return dict(n_pixel_years=N, total=lf.sum() / N * 1e3, wf_label=wf.sum() / N * 1e3, logging_label=lg.sum() / N * 1e3,
                fire_assoc_same=(lf * d["fire_same"].values).sum() / N * 1e3,
                fire_assoc_pm1=(lf * d["fire_pm1"].values).sum() / N * 1e3,
                wf_label_with_fire_pm1_share=(wf * d["fire_pm1"].values).sum() / max(wf.sum(), 1e-12),
                logging_label_with_fire_pm1_share=(lg * d["fire_pm1"].values).sum() / max(lg.sum(), 1e-12),
                fire_assoc_pm1_in_wf_label_share=(lf * d["fire_pm1"].values * (d["lab"].values == WF)).sum() / max((lf * d["fire_pm1"].values).sum(), 1e-12))

# ---------- load ----------
ins = load([("zone_id", "==", 1)], ["pa_始建时间", "pa_保护区名称", "pixel_province"])
ins["est"] = pd.to_numeric(ins["pa_始建时间"].astype(str).str[:4], errors="coerce")
ins["grp"] = np.select([ins.est < 2001, (ins.est >= 2001) & (ins.year < ins.est), ins.est >= 2001],
                       ["PA_pre2001", "cohort2001_2011_before_est", "cohort2001_2011_after_est"], "PA_missing_year")
out = load([("zone_id", ">=", 2), ("zone_id", "<=", 13)], ["pixel_province"])
out["grp"] = "Outside_0_60km"
groups = {g: d for g, d in ins.groupby("grp")}; groups["Outside_0_60km"] = out

# ---------- T1 period and annual metrics, dynamic protection status ----------
rows = [dict(group=g, period="2001-2024", **metrics(d)) for g, d in groups.items()]
pd.DataFrame(rows).to_csv(os.path.join(OUT, "T1a_period_metrics.csv"), index=False, encoding="utf-8-sig")
rows = [dict(group=g, year=y, **metrics(dy)) for g, d in groups.items() for y, dy in d.groupby("year")]
T1 = pd.DataFrame(rows); T1.to_csv(os.path.join(OUT, "T1b_annual_metrics_dynamic_status.csv"), index=False, encoding="utf-8-sig")

# ---------- T2 concentration of wildfire-labelled loss in pre-2001 PAs ----------
pre = groups["PA_pre2001"]; pre = pre.assign(wfl=pre["loss_fraction"] * (pre["lab"] == WF))
tot = pre["wfl"].sum()
by_year = pre.groupby("year")["wfl"].sum().sort_values(ascending=False)
by_pa = pre.groupby("pa_保护区名称", observed=True).agg(wfl=("wfl", "sum"), n=("wfl", "size"),
                                                        prov=("pixel_province", "first")).sort_values("wfl", ascending=False)
by_pa["share"] = by_pa["wfl"] / tot; by_pa["cum_share"] = by_pa["share"].cumsum(); by_pa["n_pixels"] = by_pa["n"] // 24
by_prov = pre.groupby("pixel_province", observed=True)["wfl"].sum().sort_values(ascending=False) / tot
(by_year / tot).rename("share").to_csv(os.path.join(OUT, "T2a_wf_label_share_by_year_PApre2001.csv"), encoding="utf-8-sig")
by_pa.to_csv(os.path.join(OUT, "T2b_wf_label_by_PA_PApre2001.csv"), encoding="utf-8-sig")
by_prov.rename("share").to_csv(os.path.join(OUT, "T2c_wf_label_share_by_province_PApre2001.csv"), encoding="utf-8-sig")
# year x top-PA contribution for named peak years
peak = [2003, 2004, 2006, 2008, 2018, 2019]
yp = (pre[pre.year.isin(peak)].groupby(["year", "pa_保护区名称"], observed=True)["wfl"].sum().reset_index()
      .sort_values(["year", "wfl"], ascending=[True, False]).groupby("year").head(3))
yp["share_of_year"] = yp["wfl"] / yp["year"].map(pre.groupby("year")["wfl"].sum())
yp.to_csv(os.path.join(OUT, "T2d_top3_PAs_in_peak_years.csv"), index=False, encoding="utf-8-sig")

# ---------- T3 sensitivity: inside(pre-2001) / outside ratios ----------
def ratio(di, do, col):
    return metrics(di)[col] / metrics(do)[col]
sens = []
def add(label, di, do):
    sens.append(dict(scenario=label, wf_label_ratio=ratio(di, do, "wf_label"), fire_assoc_pm1_ratio=ratio(di, do, "fire_assoc_pm1"),
                     logging_label_ratio=ratio(di, do, "logging_label"), total_ratio=ratio(di, do, "total"),
                     inside_wf_label=metrics(di)["wf_label"], outside_wf_label=metrics(do)["wf_label"]))
P0, O0 = groups["PA_pre2001"], out
add("full 2001-2024", P0, O0)
top3 = list(by_year.index[:3])
for y in sorted(set(peak) | set(top3)):
    add(f"drop year {y}", P0[P0.year != y], O0[O0.year != y])
add(f"drop top-3 years {top3}", P0[~P0.year.isin(top3)], O0[~O0.year.isin(top3)])
add("drop 2003-2006 and 2018-2019", P0[~P0.year.isin([2003, 2004, 2005, 2006, 2018, 2019])], O0[~O0.year.isin([2003, 2004, 2005, 2006, 2018, 2019])])
add("2011-2024 only", P0[P0.year >= 2011], O0[O0.year >= 2011])
for k in (1, 3, 5, 10):
    drop = set(by_pa.index[:k]); add(f"drop top-{k} PAs by wf-label loss", P0[~P0["pa_保护区名称"].isin(drop)], O0)
# province-standardised outside: reweight outside province-years to the inside pixel distribution
w = P0.groupby("pixel_province", observed=True).size() / len(P0)
def prov_std(do, col_mask):
    g = do.assign(v=do["loss_fraction"] * col_mask(do)).groupby("pixel_province", observed=True)["v"].mean() * 1e3
    g = g.reindex(w.index); ok = g.notna()
    return float((g[ok] * w[ok]).sum() / w[ok].sum()), float(w[ok].sum())
o_wf, cov = prov_std(O0, lambda d: d["lab"] == WF); o_fire, _ = prov_std(O0, lambda d: d["fire_pm1"])
o_lg, _ = prov_std(O0, lambda d: d["lab"] == LG)
m0 = metrics(P0)
sens.append(dict(scenario=f"province-standardised outside (covers {cov:.3f} of inside pixels)", wf_label_ratio=m0["wf_label"] / o_wf,
                 fire_assoc_pm1_ratio=m0["fire_assoc_pm1"] / o_fire, logging_label_ratio=m0["logging_label"] / o_lg, total_ratio=np.nan,
                 inside_wf_label=m0["wf_label"], outside_wf_label=o_wf))
# PA-level bootstrap of the full-period wf-label ratio (resample PAs; outside fixed)
pa_tab = P0.groupby("pa_保护区名称", observed=True).agg(wfl=("loss_fraction", lambda s: 0), n=("loss_fraction", "size"))
pa_tab["wfl"] = P0.assign(v=P0["loss_fraction"] * (P0["lab"] == WF)).groupby("pa_保护区名称", observed=True)["v"].sum()
pa_tab["fpm"] = P0.assign(v=P0["loss_fraction"] * P0["fire_pm1"]).groupby("pa_保护区名称", observed=True)["v"].sum()
rng = np.random.default_rng(42); A = pa_tab.values; mo = metrics(O0)
bs = []
for _ in range(2000):
    s = A[rng.integers(0, len(A), len(A))]
    bs.append((s[:, 0].sum() / s[:, 1].sum() * 1e3 / mo["wf_label"], s[:, 2].sum() / s[:, 1].sum() * 1e3 / mo["fire_assoc_pm1"]))
bs = np.array(bs)
sens.append(dict(scenario=f"PA-cluster bootstrap 95% CI (n_PA={len(A)})",
                 wf_label_ratio=f"{np.percentile(bs[:,0],2.5):.2f}-{np.percentile(bs[:,0],97.5):.2f}",
                 fire_assoc_pm1_ratio=f"{np.percentile(bs[:,1],2.5):.2f}-{np.percentile(bs[:,1],97.5):.2f}"))
pd.DataFrame(sens).to_csv(os.path.join(OUT, "T3_sensitivity_inside_pre2001_vs_outside.csv"), index=False, encoding="utf-8-sig")

summary = dict(out=OUT, n_PA_pre2001_with_pixels=int(len(A)), top3_years=top3,
               top3_year_share=float(by_year.iloc[:3].sum() / tot),
               top1_PA=[str(by_pa.index[0]), float(by_pa["share"].iloc[0])], top5_PA_cum=float(by_pa["cum_share"].iloc[4]),
               top10_PA_cum=float(by_pa["cum_share"].iloc[9]))
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False))
print(pd.DataFrame(rows).groupby("group")[["wf_label", "fire_assoc_pm1"]].mean().round(3).to_string())
print(pd.read_csv(os.path.join(OUT, "T1a_period_metrics.csv")).round(3).to_string())
print(pd.read_csv(os.path.join(OUT, "T3_sensitivity_inside_pre2001_vs_outside.csv")).round(3).to_string())
print(by_pa.head(10)[["prov", "n_pixels", "share", "cum_share"]].round(3).to_string())
print(by_prov.head(6).round(3).to_string())
print(yp.round(3).to_string())

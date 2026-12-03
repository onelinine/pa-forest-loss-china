"""Verify that 24 x population-mean loss_fraction is a cumulative 2001-2024 forest-loss fraction (no double counting).
Input (read-only): FE/ml_features_final_20260414_103528.parquet. Output: cumulative_per_pixel_check.csv in the working dir."""
import sys, numpy as np, pandas as pd, pyarrow.parquet as pq
t = pq.read_table(sys.argv[1], columns=["longitude", "latitude", "year", "zone_id", "loss_fraction"]).to_pandas()
o = np.lexsort((t.latitude.values, t.longitude.values, t.year.values)); t = t.iloc[o]
n = len(t) // 24
lon = t.longitude.values.reshape(24, n); lat = t.latitude.values.reshape(24, n)
assert (lon == lon[0]).all() and (lat == lat[0]).all(), "panel not balanced"
s = t.loss_fraction.values.reshape(24, n).sum(0); z = t.zone_id.values.reshape(24, n)[0].astype(int)
SZ = {"Inside PA": [1], "0-10 km": [2, 3], "10-20 km": [4, 5], "20-30 km": [6, 7], "30-40 km": [8, 9], "40-60 km": [10, 11, 12, 13], "0-60 km (all exterior)": list(range(2, 14))}
rows = [dict(zone=k, n_pixels=int(np.isin(z, v).sum()), cumulative_pct=s[np.isin(z, v)].mean() * 100,
             any_loss_pixel_pct=(s[np.isin(z, v)] > 0).mean() * 100) for k, v in SZ.items()]
out = pd.DataFrame(rows); out["max_24yr_sum_all_pixels"] = s.max(); out["share_pixels_sum_gt_1.001"] = (s > 1.001).mean()
out.to_csv("cumulative_per_pixel_check.csv", index=False, encoding="utf-8-sig"); print(out.round(4).to_string(index=False))

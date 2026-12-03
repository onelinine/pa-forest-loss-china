"""Supplementary Figure S8: concentration of wildfire-attributed loss in PAs designated before 2001.
Inputs (read-only): out_20261029_204128/T2b_wf_label_by_PA_PApre2001.csv, T1b_annual_metrics_dynamic_status.csv."""
import sys, os
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = sys.argv[1]
pa = pd.read_csv(os.path.join(d, "T2b_wf_label_by_PA_PApre2001.csv")).sort_values("wfl", ascending=False).reset_index(drop=True)
an = pd.read_csv(os.path.join(d, "T1b_annual_metrics_dynamic_status.csv"))
EN = {"呼玛河": "Huma River", "黑龙江南瓮河": "Nanwenghe", "内蒙古汗玛": "Hanma", "黑龙江呼中": "Huzhong", "吉林长白山": "Changbaishan"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.32})
x = np.arange(1, len(pa) + 1); y = pa["cum_share"].values * 100
a.plot(x, y, color="#2a78d6", lw=1.6); a.scatter(x[:5], y[:5], s=14, color="#2a78d6", zorder=3)
for i in range(5):
    a.annotate(f"{i+1}. {EN.get(pa.loc[i,'pa_保护区名称'], pa.loc[i,'pa_保护区名称'])} ({pa.loc[i,'share']*100:.1f}%)",
               (x[i], y[i]), xytext=(60, 95 - 10 * i), textcoords="axes points", fontsize=6.5, color=INK)
a.set_xscale("log"); a.set_xticks([1, 10, 100]); a.set_xticklabels(["1", "10", "100"]); a.set_ylim(0, 102); a.set_xlim(0.8, len(pa) * 1.2)
a.set_xlabel("Reserves ranked by wildfire-attributed loss (log scale)"); a.set_ylabel("Cumulative share of wildfire-attributed loss (%)")
a.yaxis.grid(True, color=GRID, lw=0.5); a.set_axisbelow(True)
a.set_title(f"PAs designated before 2001 (n = {len(pa)} reserves)", loc="left", fontsize=7.5)
a.text(-0.16, 1.06, "a", transform=a.transAxes, fontsize=10, fontweight="bold")
S = {"PA_pre2001": ("PAs designated before 2001", "#2a78d6"), "Outside_0_60km": ("Exterior 0–60 km", INK)}
for g, (lab, c) in S.items():
    t = an[an.group == g].sort_values("year")
    b.plot(t.year, t.wf_label, color=c, lw=1.5, label=f"{lab}: wildfire-attributed (Sims)")
    b.plot(t.year, t.fire_assoc_pm1, color=c, lw=1.1, ls=(0, (3, 1.5)), label=f"{lab}: MODIS fire-associated (±1 yr)")
b.set_xlim(2000.5, 2024.5); b.set_xticks([2001, 2006, 2011, 2016, 2021])
b.set_ylabel("Forest-loss intensity (‰ per pixel-year)"); b.yaxis.grid(True, color=GRID, lw=0.5); b.set_axisbelow(True)
b.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
b.text(-0.16, 1.06, "b", transform=b.transAxes, fontsize=10, fontweight="bold")
for ax in (a, b): ax.tick_params(labelsize=7, colors=MUTED, length=2)
fig.savefig(os.path.join(d, "FigS8_wildfire_concentration.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(d, "FigS8_wildfire_concentration.pdf"), bbox_inches="tight")
print("ok")

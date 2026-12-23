"""Step 3 figure: model vs solver on the 77 test cases, for pattern weights and KPIs."""
import sys, os, warnings, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from rom import ROM
from train import load
rom, W = ROM.load(sys.argv[2]), np.load(sys.argv[3]); ct, _, _ = load(test=True)
INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.family": "Segoe UI", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#c2c2c2", "font.size": 9})
p = rom.predict(ct[rom.inputs].to_numpy(float))["kpis"]
p1 = ROM.load(sys.argv[5]).predict(ct[rom.inputs].to_numpy(float))["kpis"]
r2 = lambda y, m: 1 - ((y - m) ** 2).sum() / ((y - y.mean()) ** 2).sum()             # noqa: E731
sd = {k: W[f"{k}_true"].std(0) for k in ("T_solid_C", "P_bar")}
panels = [("Temperature map, pattern 1 (69 %)\nweight in typical steps", W["T_solid_C_true"][:, 0] / sd["T_solid_C"][0], {"model": W["T_solid_C_shared"][:, 0] / sd["T_solid_C"][0]}),
          ("Temperature map, pattern 2 (11 %)\nweight in typical steps", W["T_solid_C_true"][:, 1] / sd["T_solid_C"][1],
           {"model (shared GP)": W["T_solid_C_shared"][:, 1] / sd["T_solid_C"][1], "own GP (tested)": W["T_solid_C_own"][:, 1] / sd["T_solid_C"][1]}),
          ("Pressure map, pattern 1\nweight in typical steps", W["P_bar_true"][:, 0] / sd["P_bar"][0], {"model": W["P_bar_shared"][:, 0] / sd["P_bar"][0]}),
          ("Top gas temperature, °C", ct.out_top_gas_temperature_C.to_numpy(), {"model": p["out_top_gas_temperature_C"]}),
          ("Pressure drop, bar", ct.out_pressure_drop_bar.to_numpy(), {"model": p["out_pressure_drop_bar"]}),
          ("Hot metal temperature, °C", ct.out_hot_metal_temperature_C.to_numpy(), {"retrained (two starts)": p["out_hot_metal_temperature_C"], "first model (stuck)": p1["out_hot_metal_temperature_C"]})]
fig, ax = plt.subplots(2, 3, figsize=(12, 8.2), constrained_layout=True)
for a, (title, y, preds) in zip(ax.flat, panels):
    lo, hi = min(y.min(), *(v.min() for v in preds.values())), max(y.max(), *(v.max() for v in preds.values()))
    pad = 0.05 * (hi - lo); lo, hi = lo - pad, hi + pad
    a.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    for (name, m), col in zip(preds.items(), (BLUE, ORANGE)):
        a.plot(y, m, "o", ms=5.5, color=col, mec="white", mew=1, label=f"{name}: R² {r2(y, m):.2f}", zorder=3)
    a.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="solver", ylabel="model"); a.set_aspect("equal")
    a.set_title(title, loc="left", fontsize=10)
    a.legend(frameon=False, loc="upper left", fontsize=8.5, handletextpad=0.2)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
fig.suptitle("Step 3: model vs solver on the 77 test cases (dashed = perfect prediction)", x=0.01, ha="left", fontsize=12)
fig.savefig(os.path.join(sys.argv[4], "step3_gp_results.png"), dpi=115); print("saved")

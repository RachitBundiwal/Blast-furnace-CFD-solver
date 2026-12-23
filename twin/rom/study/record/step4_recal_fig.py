"""Step 4 recalibration figure: error-bar width / real error per KPI, before -> after (77 test cases).
args: step4_recal.npz, step4_tails.npz, out dir"""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
d, t = np.load(sys.argv[1]), np.load(sys.argv[2])
INK, INK2, LINE, BEFORE, AFTER = "#191919", "#666666", "#d4d4d4", "#84b9f3", "#1757ac"
plt.rcParams.update({"font.family": "Segoe UI", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "axes.edgecolor": "#c2c2c2", "font.size": 9.5})
LAB = {"out_hot_metal_t_per_day": "Production", "out_coke_rate_kg_tHM": "Coke rate", "out_total_fuel_kg_tHM": "Total fuel rate",
       "out_x_top_H2_pct": "Top gas H₂", "out_raft_C": "Flame temperature (RAFT)", "out_top_gas_temperature_C": "Top gas temperature",
       "out_eta_H2_pct": "H₂ utilisation", "out_x_top_CO_pct": "Top gas CO", "out_x_top_CO2_pct": "Top gas CO₂",
       "out_eta_CO_pct": "CO utilisation", "out_hm_silicon_pct": "Si in hot metal", "out_cz_bottom_m": "Cohesive zone bottom",
       "out_heat_loss_MW": "Heat loss", "out_hot_metal_temperature_C": "Hot metal temperature", "out_cz_top_m": "Cohesive zone top",
       "out_pressure_drop_bar": "Pressure drop / blast pressure"}
SENSOR = {"out_hot_metal_temperature_C", "out_hm_silicon_pct", "out_top_gas_temperature_C", "out_x_top_CO_pct",
          "out_x_top_CO2_pct", "out_x_top_H2_pct", "out_pressure_drop_bar"}
rows = [(n, v[1], v[5]) for k, n, v in zip(d["kind"], d["name"], d["v"]) if k == "kpi" and n in LAB]
rows.sort(key=lambda r: -r[1])

def without_worst(k):
    """width ratio after the fix with the single worst test case left out, that case and its miss in stds"""
    z = t[k]; i = np.argmax(np.abs(z))
    return 1 / np.sqrt((np.delete(z, i) ** 2).mean()), int(t["case_id"][i]), abs(z[i])

fig, ax = plt.subplots(figsize=(11, 6.8), constrained_layout=True)
n = len(rows); Y = np.arange(n)[::-1]
ax.axvspan(0.86, 1.19, color="#f1f1f1", zorder=0, lw=0)                     # 95 % scatter of rms(z) with 77 gaussian cases
ax.axvline(1, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
for y, (k, b, a) in zip(Y, rows):
    ax.plot([b, a], [y, y], color=LINE, lw=2, zorder=2, solid_capstyle="round")
    ax.plot(b, y, "o", ms=8.5, color=BEFORE, mec="white", mew=1.5, zorder=3)
    ax.plot(a, y, "o", ms=8.5, color=AFTER, mec="white", mew=1.5, zorder=4)
    if k in ("out_hot_metal_t_per_day", "out_coke_rate_kg_tHM", "out_total_fuel_kg_tHM", "out_x_top_H2_pct"):
        ax.text(b * 1.1, y, f"{b:.1f}×", va="center", ha="left", fontsize=9, color=INK2)
        ax.text(a / 1.1 if a < 1 else a * 1.1, y, f"{a:.2f}×", va="center", ha="right" if a < 1 else "left", fontsize=9, color=INK2)
    if k in ("out_total_fuel_kg_tHM", "out_pressure_drop_bar"):
        w, c, z = without_worst(k)
        ax.text(1.32 if k == "out_pressure_drop_bar" else b * 1.55, y, ("Unchanged by the fix. " if abs(b - a) < 0.03 else "") + f"One test case ({c}) misses by {z:.1f} std;\nwithout it the ratio is {w:.2f}×",
                va="center", ha="left", fontsize=8.5, color=INK2, linespacing=1.15)
        print(k, f"without case {c} ({z:.1f} std): {w:.3f}")
ax.set_yticks(Y, [LAB[r[0]] for r in rows])
for lab, r in zip(ax.get_yticklabels(), rows):
    if r[0] in SENSOR: lab.set_fontweight("bold")
ax.set_xscale("log"); ax.set_xlim(0.4, 22); ax.set_ylim(-0.7, n - 0.3)
ax.set_xticks([0.5, 1, 2, 4, 8, 16], ["0.5×", "1× = honest", "2×", "4×", "8×", "16×"]); ax.minorticks_off()
ax.set_xlabel("error-bar width ÷ real error on the 77 test cases   (computed as 1 / rms(error ÷ std))")
ax.text(0.95, 1.01, "← bars too narrow: model overconfident", transform=ax.get_xaxis_transform(), ha="right", va="bottom", fontsize=9, color=INK2)
ax.text(1.05, 1.01, "bars too wide: sensors under-used →", transform=ax.get_xaxis_transform(), ha="left", va="bottom", fontsize=9, color=INK2)
ax.grid(axis="y", color="#f1f1f1", lw=0.8, zorder=0); ax.tick_params(axis="y", length=0)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=8.5, color=BEFORE, mec="white", mew=1.5, label="before: size set with each GP's own shape"),
                   Line2D([], [], ls="", marker="o", ms=8.5, color=AFTER, mec="white", mew=1.5, label="after: size set with the shape the bars are drawn with"),
                   Patch(color="#f1f1f1", label="scatter expected from 77 test cases alone")],
          loc="center right", frameon=False, fontsize=9)
ax.set_title("Step 4: the recalibration, plant numbers (bold = read by a twin sensor)", loc="left", fontsize=12, pad=22)
fig.savefig(os.path.join(sys.argv[3], "step4_recalibration.png"), dpi=115); print("saved")

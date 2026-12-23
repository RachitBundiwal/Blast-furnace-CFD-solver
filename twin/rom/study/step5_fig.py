"""Step 5a figure: (a) other models vs the GP, (b) the solver's own repeatability, (c) where the temperature-map error sits.
args: rom dir, step5_models.npz, step5_targets_pairs.csv, out dir"""
import sys, os, warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, sys.argv[1])
from rom import ROM
from train import load
d, pairs = np.load(sys.argv[2]), pd.read_csv(sys.argv[3]); c = load()[0]; ct, Ft, _ = load(test=True)
INK, INK2, BLUE = "#191919", "#666666", "#257de0"
DIV = LinearSegmentedColormap.from_list("div", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#7d1b1c"])
plt.rcParams.update({"font.family": "Segoe UI", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#c2c2c2", "font.size": 9})
LAB = {"T_solid_C": "Temperature map, °C", "P_bar": "Pressure map, bar", "x_CO": "CO map, fraction", "softening": "Softening map, 0-1",
       "out_hot_metal_temperature_C": "Hot metal temperature, °C", "out_hm_silicon_pct": "Si in hot metal, wt%", "out_pressure_drop_bar": "Pressure drop, bar",
       "out_top_gas_temperature_C": "Top gas temperature, °C", "out_eta_CO_pct": "CO utilisation, %", "out_x_top_CO_pct": "Top gas CO, vol%",
       "out_x_top_CO2_pct": "Top gas CO₂, vol%", "out_x_top_H2_pct": "Top gas H₂, vol%", "out_cz_top_m": "Cohesive zone top, m",
       "out_cz_bottom_m": "Cohesive zone bottom, m", "out_total_fuel_kg_tHM": "Total fuel rate, kg/tHM", "out_heat_loss_MW": "Heat loss, MW",
       "out_raft_C": "Flame temperature, °C", "out_hot_metal_t_per_day": "Production, t/day", "out_coke_rate_kg_tHM": "Coke rate, kg/tHM",
       "out_eta_H2_pct": "H₂ utilisation, %"}
names, keys, score, sig = list(d["names"]), list(d["keys"]), d["score"], d["sig"]
maps = [k for k in keys if not k.startswith("out_")]
order = maps + sorted([k for k in keys if k.startswith("out_")], key=lambda k: score[keys.index(k), 0])     # hardest plant numbers first
ratio = np.array([[np.sqrt(d[f"se|{n}|{k}"].mean() / d[f"se|GP (now)|{k}"].mean()) for n in names] for k in order])

fig = plt.figure(figsize=(17.5, 7.6), constrained_layout=True)
gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 1, 0.62])
ax = fig.add_subplot(gs[0])
lr = np.clip(np.log(ratio) / np.log(1.6), -1, 1)                       # colour saturates at 1.6x better / worse
ax.imshow(lr, cmap=DIV, vmin=-1, vmax=1, aspect="auto")
for i, k in enumerate(order):
    for j, n in enumerate(names):
        txt = f"{np.sqrt(d[f'se|{n}|{k}'].mean()):.3g}" + ("*" if sig[keys.index(k), j] else "")
        ax.text(j, i, txt, ha="center", va="center", fontsize=8.5, color="white" if abs(lr[i, j]) > 0.6 else INK,
                fontweight="bold" if j == 0 else "normal")
ax.set_xticks(range(len(names)), [n.replace(" (now)", "\n(now)").replace(" ", "\n", 1) if n != "GP (now)" else "GP\n(now)" for n in names])
ax.set_yticks(range(len(order)), [LAB.get(k, k) for k in order])
ax.xaxis.tick_top(); ax.tick_params(length=0); ax.axhline(len(maps) - 0.5, color="white", lw=4)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title(f"(a) Test error (rms) of {len(names) - 1} other model types, same {len(c)} / {len(ct)} cases\ncolour = error relative to the GP's: blue smaller, red larger;  * = real, not test-set luck",
             loc="left", fontsize=10)

ax = fig.add_subplot(gs[1])
h = np.sqrt(d["se|GP (now)|out_hot_metal_temperature_C"].mean()); ax.axhspan(-h, h, color="#ececec", lw=0, zorder=0)
ax.axhline(0, color="#c2c2c2", lw=0.8, zorder=1)
ax.plot(pairs.dcoke_pct, pairs.dhm, "o", ms=4.5, color=BLUE, mec="white", mew=0.6, alpha=0.85, zorder=2)
big = (pairs.dhm.abs() > 50).mean()
ax.text(0.02, 0.98, f"{len(pairs)} pairs of closure passes in {pairs.case_id.nunique()} cases:\ncoke changed by less than 0.5 %, nothing else changed,"
        f"\nyet HMT moved by more than 50 °C in {big:.0%} of them.\ngrey band: the GP's typical HMT error, ±{h:.1f} °C", transform=ax.transAxes, va="top", fontsize=8.5, color=INK)
ax.set(xlim=(-0.5, 0.5), ylim=np.array([-1.05, 1.05]) * pairs.dhm.abs().max(), xlabel="change in coke rate between the two passes, %", ylabel="change in hot metal temperature, °C")
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.set_title("(b) The solver repeated: same inputs, different hot metal temperature", loc="left", fontsize=10)

rom = ROM.load(os.path.join(sys.argv[1], "model.pkl"))
p = rom.predict(ct[rom.inputs].to_numpy(float))
z = rom.z[:, 0] if rom.z.ndim == 2 else rom.z
prof = np.sqrt(np.nanmean((p["fields"]["T_solid_C"] - Ft["T_solid_C"]) ** 2, axis=(0, 2)))
cz = np.nanmean(Ft["in_cz"], axis=(0, 2)); czz = z[cz > 0.02]
ax = fig.add_subplot(gs[2])
ax.axhspan(czz.min(), czz.max(), color="#fde3d3", lw=0, zorder=0)
ax.text(prof.max() * 0.98, czz.max() - 0.3, "where the cohesive zone\nsits in the test cases", ha="right", va="top", fontsize=8.5, color=INK2)
ax.plot(prof, z, "-o", color=BLUE, lw=2, ms=3.5, mec="white", mew=0.5, zorder=2)
ax.set(xlim=(0, prof.max() * 1.05), ylim=(z.min(), z.max()), xlabel=f"temperature-map error (rms over the {len(ct)} test cases), °C", ylabel="height, m")
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
ax.set_title("(c) Where the map error is", loc="left", fontsize=10)
fig.suptitle("Step 5a: is it the model or the data?", x=0.005, ha="left", fontsize=12.5)
fig.savefig(os.path.join(sys.argv[4], "step5_model_or_data.png"), dpi=110); print("saved", f"CZ rows {czz.min():.1f}-{czz.max():.1f} m")

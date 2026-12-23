"""Learning-curve figure from step5_curve.npz. Best case at the larger training set: the improvement rate of the last
doubling (half -> all cases) continues, never below the GP's own scatter estimate. args: npz, out png"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = np.load(sys.argv[1]); names, sizes, m, noise = list(d["names"]), d["sizes"].astype(float), d["mse"], d["noise"]
reps, N, extra, nt = d["all_mse"], int(d["n_new"]), int(d["extra"]), int(d["n_test"])                                                     # (sizes-1, 3, outputs)
INK, INK2, BLUE, FLOOR = "#191919", "#666666", "#257de0", "#9c9c9c"
plt.rcParams.update({"font.family": "Segoe UI", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#c2c2c2", "font.size": 9})
LAB = {"T_solid_C": "Temperature map, °C", "P_bar": "Pressure map, bar", "out_hot_metal_temperature_C": "Hot metal temperature, °C",
       "out_hm_silicon_pct": "Si in hot metal, wt%", "out_pressure_drop_bar": "Pressure drop, bar", "out_cz_top_m": "Cohesive zone top, m",
       "out_cz_bottom_m": "Cohesive zone bottom, m", "out_heat_loss_MW": "Heat loss, MW", "out_top_gas_temperature_C": "Top gas temperature, °C",
       "out_x_top_CO_pct": "Top gas CO, vol%"}
r = np.sqrt(m); h = list(sizes).index(sizes[-1] // 2)
b = np.clip(np.log(r[h] / r[-1]) / np.log(sizes[-1] / sizes[h]), 0, None)             # rate of the last doubling
best = np.fmax(r[-1] * (N / sizes[-1]) ** -b, np.nan_to_num(noise, nan=0))
fig, axs = plt.subplots(2, 5, figsize=(17, 6.8), constrained_layout=True)
for ax, (j, k) in zip(axs.ravel(), enumerate(names)):
    lo = np.r_[np.sqrt(reps[:, :, j].min(1)), r[-1, j]]; hi = np.r_[np.sqrt(reps[:, :, j].max(1)), r[-1, j]]
    if np.isfinite(noise[j]):
        ax.axhline(noise[j], color=FLOOR, lw=1, ls=(0, (4, 3)))
        ax.text(sizes[0] * 1.1, noise[j], "solver scatter (GP's estimate)", va="bottom", fontsize=7.5, color=INK2)
    ax.vlines(sizes, lo, hi, color=BLUE, lw=1.2, alpha=0.45)
    ax.plot(sizes, r[:, j], "-o", color=BLUE, lw=1.6, ms=6, mec="white", mew=1)
    ax.plot([sizes[-1], N], [r[-1, j], best[j]], color=BLUE, lw=1.6, ls=(0, (2, 2)))
    ax.plot(N, best[j], "o", ms=7, mfc="white", mec=BLUE, mew=1.8)
    ax.text(0.97, 0.95, f"now {r[-1, j]:.3g}\nat best {best[j]:.3g} ({100 * (best[j] / r[-1, j] - 1):+.0f} %)", transform=ax.transAxes,
            ha="right", va="top", fontsize=8.5, color=INK)
    ax.set_xscale("log"); t = [*sizes[:3], sizes[-1], N]; ax.set_xticks(t, [f"{v:.0f}" for v in t]); ax.minorticks_off()
    ax.set_ylim(0, hi.max() * 1.1); ax.set_title(LAB.get(k, k), loc="left", fontsize=9.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    print(f"{k:30s} now {r[-1, j]:.4g}  best at {N} {best[j]:.4g}  ({100 * (best[j] / r[-1, j] - 1):+.0f} %)  rate {b[j]:.2f}")
for ax in axs[1]: ax.set_xlabel("training cases")
axs[0, 0].set_ylabel("test error (rms)"); axs[1, 0].set_ylabel("test error (rms)")
fig.suptitle(f"Step 5b: what would {extra} more cases buy with today's solver?   dots = measured on the {nt} test cases (bars: 3 random draws);"
             f"  open dot = best case at {N} training cases", x=0.005, ha="left", fontsize=11)
fig.savefig(sys.argv[2], dpi=110); print("saved")

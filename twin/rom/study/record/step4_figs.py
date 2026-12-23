"""Step 4 figure: error bars too narrow / about right / too wide, from the sensor predictions on the 77 test cases."""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
new, first = np.load(sys.argv[1]), np.load(sys.argv[2]); ids = list(new["ids"])
INK, INK2, BLUE, BAR = "#191919", "#666666", "#257de0", "#9dc8f7"
plt.rcParams.update({"font.family": "Segoe UI", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#c2c2c2", "font.size": 9})
H, T = ids.index("tap_HMT"), ids.index("top_T")
panels = [("Hot metal temperature, °C: first 326-case model\nerror bars far too narrow (memorising GP)", first, "current", H),
          ("Hot metal temperature, °C: retrained model\nerror bars about right", new, "current", H),
          ("Top gas temperature, °C: retrained model\nerror bars too wide", new, "current", T),
          ("Top gas temperature, °C: with the recalibration\nerror bars about right", new, "recalibrated", T)]
fig, ax = plt.subplots(1, 4, figsize=(16, 4.9), constrained_layout=True)
for a, (title, d, v, n) in zip(ax, panels):
    y, m, s = d[f"{v}_T"][:, n], d[f"{v}_M"][:, n], d[f"{v}_S"][:, n]
    lo, hi = (1440, 1600) if n == H else (115, 290)
    a.plot([lo, hi], [lo, hi], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    a.errorbar(y, m, yerr=2 * s, fmt="none", ecolor=BAR, elinewidth=1.4, zorder=2)
    a.plot(y, m, "o", ms=4.5, color=BLUE, mec="white", mew=0.8, zorder=3)
    inside = (np.abs(m - y) <= 2 * s).mean()
    a.text(0.03, 0.97, f"bars = model ± 2 std\ntruth inside the bar: {100 * inside:.0f} % (target 95 %)\n"
           f"typical claimed std {np.median(s):.3g}, real error {np.sqrt(((m - y) ** 2).mean()):.3g}",
           transform=a.transAxes, va="top", fontsize=8.5, color=INK)
    a.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="solver (truth)", ylabel="model"); a.set_aspect("equal")
    a.set_title(title, loc="left", fontsize=10)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
fig.suptitle("Step 4: are the model's error bars honest? (77 test cases)", x=0.01, ha="left", fontsize=12)
fig.savefig(os.path.join(sys.argv[3], "step4_error_bars.png"), dpi=115); print("saved")

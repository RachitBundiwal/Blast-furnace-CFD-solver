"""Step 2 figures: T_solid mean + leading modes + one test case rebuilt; error left vs number of modes. args: rom dir, out dir"""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as LSC
sys.path.insert(0, sys.argv[1]); out = sys.argv[2]
from train import load
c, F, d = load(); ct, Ft, _ = load(test=True); m, r, z = d["mask"], d["r"], d["z"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.family": "Segoe UI", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#c2c2c2", "font.size": 9})
DIV = LSC.from_list("div", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#7d1b1c"])
SEQ = LSC.from_list("seq", ["#fde7d9", "#f9b48a", "#f47230", "#c2531b", "#7a3310"])
edges = lambda x: np.r_[x[0] - (x[1] - x[0]) / 2, (x[1:] + x[:-1]) / 2, x[-1] + (x[-1] - x[-2]) / 2]  # noqa: E731
re, ze = edges(r), edges(z); re[0] = 0
def pod(k):
    X = F[k][:, m].astype(float); mean, sc = X.mean(0), X.std()
    U, s, Vt = np.linalg.svd((X - mean) / sc, full_matrices=False); return mean, sc, U * s, Vt, s
def show(ax, v, cmap, lim, title):
    g = np.full(m.shape, np.nan); g[m] = v
    full, xe = np.c_[g[:, ::-1], g], np.r_[-re[::-1], re[1:]]                    # mirror: whole furnace section
    pc = ax.pcolormesh(xe, ze, np.ma.masked_invalid(full), cmap=cmap, vmin=lim[0], vmax=lim[1], rasterized=True)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=9, loc="left"); ax.set_xticks(np.floor(re[-1]) * np.array([-1, 0, 1]))
    for s in ax.spines.values(): s.set_visible(False)
    plt.colorbar(pc, ax=ax, orientation="horizontal", pad=0.06, fraction=0.04, aspect=18).outline.set_visible(False)
mean, sc, C, Vt, s = pod("T_solid_C")
fig, ax = plt.subplots(2, 5, figsize=(12.5, 14.5), constrained_layout=True)
show(ax[0, 0], mean, SEQ, (0, 2300), f"Average furnace\n(mean of {len(c)} cases), °C")
for q in range(4):
    p = Vt[q] * C[:, q].std() * sc; p *= np.sign(p[np.abs(p).argmax()])           # +1 std of this mode's weight
    L = np.abs(p).max()
    show(ax[0, q + 1], p, DIV, (-L, L), f"Pattern {q + 1}: {100 * s[q] ** 2 / (s ** 2).sum():.1f} % of variation\n"
         f"typical swing in the {len(c)} cases, °C")
D = (Ft["T_solid_C"][:, m] - mean) / sc
dev = np.sqrt((D ** 2).mean(1)); n = np.argsort(dev)[int(0.75 * len(dev))]       # a clearly non-average test case
T = Ft["T_solid_C"][n][m]
show(ax[1, 0], T, SEQ, (0, 2300), f"Test case {ct.case_id[n]}: solver, °C\n(not used to build the patterns)")
for j, q in enumerate((0, 1, 10, 20)):
    e = mean + (D[n] @ Vt[:q].T @ Vt[:q]) * sc - T
    show(ax[1, j + 1], e, DIV, (-300, 300), ("Error: average only" if not q else f"Error: average + {q} pattern{'s' * (q > 1)}")
         + f"\n{np.sqrt((e ** 2).mean()):.0f} °C RMS, max {np.abs(e).max():.0f} °C")
for a in ax[:, 0]: a.set_ylabel("height, m")
for a in ax[1]: a.set_xlabel("radius, m")
fig.suptitle("POD of the solid temperature map", fontsize=12, x=0.01, ha="left")
fig.savefig(os.path.join(out, "step2_pod_modes.png"), dpi=110); plt.close(fig)

# Error left on the test cases vs number of modes kept, as % of the 'average furnace only' error
Q = np.arange(0, 101)
fig, ax = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
HI = {"P_bar": ("#257de0", "pressure"), "T_solid_C": ("#f47230", "solid temperature"),
      "softening": ("#00b894", "softening"), "in_cz": ("#f2a600", "cohesive-zone flag (in_cz)")}
for k in sorted(F, key=lambda k: k in HI):
    mean, sc, _, Vt, _ = pod(k); D = (Ft[k][:, m] - mean) / sc
    left = np.sqrt(np.clip((D ** 2).sum() - np.r_[0, np.cumsum(((D @ Vt[:100].T) ** 2).sum(0))], 0, None) / (D ** 2).sum())
    col, lab = HI.get(k, ("#d0d0d0", None))
    ax.plot(Q, 100 * left[Q], color=col, lw=2 if lab else 1, zorder=3 if lab else 2)
    if lab: ax.annotate(f"{lab}  {100 * left[20]:.0f} % at 20", (100, 100 * left[100]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
ax.axvline(20, color=INK2, lw=1, ls=(0, (4, 3))); ax.text(21, 96, "cap used now: 20 modes", color=INK2, va="top")
ax.set(xlim=(0, 100), ylim=(0, 100), xlabel="number of POD modes kept",
       ylabel="error left on test cases, % of the\n'average furnace only' error (RMS)")
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.text(52, 70, f"gray: the other {len(F) - len(HI)} maps", color=INK2)
ax.set_title("How many patterns does each map need?", loc="left", fontsize=12)
fig.savefig(os.path.join(out, "step2_modes_needed.png"), dpi=130); plt.close(fig)
print("saved")

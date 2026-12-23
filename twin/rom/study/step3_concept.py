"""Concept figure: a GP on made-up 1-D data, fitted with the same kernel as rom.py, and the effect of the length scale."""
import sys, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import ConstantKernel as Ck, Matern, WhiteKernel
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.family": "Segoe UI", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": "#c2c2c2", "font.size": 9})
f = lambda x: np.sin(8 * x) + x                                                 # noqa: E731
x = np.array([0.05, 0.14, 0.22, 0.31, 0.38, 0.47, 0.55, 0.93]); y = f(x)
xs = np.linspace(0, 1, 400)
fit = GPR(Ck(1) * Matern(0.3, (1e-2, 1e3), nu=2.5) + WhiteKernel(1e-3, (1e-6, 1)), n_restarts_optimizer=2, random_state=0).fit(x[:, None], y)
ls = fit.kernel_.k1.k2.length_scale
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True, sharey=True)
for a, (title, kern) in zip(ax, ((f"Fitted (as in rom.py): length scale {ls:.2f}", fit.kernel_),
                                 ("Too short (0.03): memorises, no trend", Ck(fit.kernel_.k1.k1.constant_value) * Matern(0.03, "fixed", nu=2.5) + WhiteKernel(1e-6, "fixed")),
                                 ("Too long (3): calls the wiggles noise", Ck(1) * Matern(3, "fixed", nu=2.5) + WhiteKernel(1e-2, (1e-6, 10))))):
    g = fit if kern is fit.kernel_ else GPR(kern, optimizer=None if "fixed" in str(kern.k2) else "fmin_l_bfgs_b").fit(x[:, None], y)
    m, s = g.predict(xs[:, None], return_std=True)
    a.fill_between(xs, m - 2 * s, m + 2 * s, color="#cce3fd", lw=0, label="± 2 std (error bar)")
    a.plot(xs, f(xs), color=INK2, lw=1, ls=(0, (4, 3)), label="true curve (hidden from the GP)")
    a.plot(xs, m, color="#257de0", lw=2, label="GP prediction")
    a.plot(x, y, "o", color=INK, ms=6, mec="white", mew=1.5, label="training cases", zorder=5)
    a.set_title(title, loc="left", fontsize=10); a.set_xlabel("input (scaled to 0-1)"); a.set_ylim(-2.2, 4.2)
    for sp in ("top", "right"): a.spines[sp].set_visible(False)
ax[0].set_ylabel("output"); ax[0].legend(frameon=False, loc="upper left", fontsize=8)
ax[0].annotate("no cases here:\nerror bar widens", (0.74, 2.6), ha="center", color=INK2, fontsize=8)
fig.suptitle("Illustration with made-up 1-D data: how a GP predicts", x=0.01, ha="left", fontsize=12)
fig.savefig(os.path.join(sys.argv[1], "step3_gp_concept.png"), dpi=120)
print(f"fitted length scale {ls:.3f}, amp {fit.kernel_.k1.k1.constant_value:.3g}, noise {fit.kernel_.k2.noise_level:.2g}")

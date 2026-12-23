"""Learning curve: the same ROM trained on 1/8 ... all of the training cases (3 random draws below all), test error on
the test cases; MSE(n) = floor + a n^-b fitted and read off at the training-set size that EXTRA more generated cases
would give (training cases grow in proportion). args: rom dir, out npz, [EXTRA, default 1000]"""
import sys, time, warnings, ctypes, numpy as np
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from scipy.optimize import curve_fit
from rom import ROM
from train import load, choose_inputs
c, F, d = load(); ct, Ft, _ = load(test=True)
inputs = choose_inputs(c); X, Xt = c[inputs].to_numpy(float), ct[inputs].to_numpy(float)
K = ["out_hot_metal_temperature_C", "out_hm_silicon_pct", "out_pressure_drop_bar", "out_cz_top_m", "out_cz_bottom_m",
     "out_heat_loss_MW", "out_top_gas_temperature_C", "out_x_top_CO_pct"]
FL, M = ["T_solid_C", "P_bar"], d["mask"]
EXTRA = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
names, sizes = FL + K, sorted({len(c) * j // 8 for j in (1, 2, 4, 6, 8)})
N_NEW = round(len(c) * (1 + EXTRA / len(d["case_id"])))                   # d["case_id"]: every generated case
mse, secs, noise = {n: [] for n in sizes}, {}, {}
for n in sizes:
    for rep in range(3 if n < len(c) else 1):
        ix = np.random.default_rng(rep).permutation(len(c))[:n]; t = time.time()
        rom = ROM(inputs, np.c_[X.min(0), X.max(0)], d["r"], d["z"], M).fit(X[ix], {f: F[f][ix] for f in FL}, {k: c[k].to_numpy()[ix] for k in K})
        secs[n] = time.time() - t; p = rom.predict(Xt)
        mse[n].append([((p["fields"][f][:, M] - Ft[f][:, M]) ** 2).mean() for f in FL] + [((p["kpis"][k] - ct[k].to_numpy()) ** 2).mean() for k in K])
        if n == len(c): noise = {k: np.sqrt(g["noise"]) * g["sd"][0] for k, g in rom.km.items()}    # GP's own estimate of the scatter
    print(f"n = {n:3d}: {secs[n]:.0f} s per fit | rmse " + " ".join(f"{v:.3g}" for v in np.sqrt(np.mean(mse[n], 0))), flush=True)
m = np.array([np.mean(mse[n], 0) for n in sizes]); ns = np.array(sizes, float)
print(f"\n{'':30s} {f'rmse now ({len(c)})':>15s} {f'at {N_NEW} (fit)':>13s} {'floor (fit)':>12s} {'GP scatter est.':>16s}")
pred = {}
for j, k in enumerate(names):
    f = lambda n, fl, a, b: fl + a * n ** -b                                     # noqa: E731
    try: (fl, a, b), _ = curve_fit(f, ns, m[:, j], p0=(m[-1, j] / 2, m[0, j] * sizes[0] ** 0.5, 0.5), bounds=([0, 0, 0.1], [np.inf, np.inf, 3]), maxfev=20000)
    except RuntimeError: fl, a, b = m[-1, j], 0.0, 1.0
    pred[k] = (np.sqrt(m[-1, j]), np.sqrt(f(N_NEW, fl, a, b)), np.sqrt(fl))
    print(f"{k:30s} {pred[k][0]:15.4g} {pred[k][1]:13.4g} {pred[k][2]:12.4g} {noise.get(k, np.nan):16.4g}")
np.savez(sys.argv[2], n_new=N_NEW, extra=EXTRA, n_test=len(ct), names=names, sizes=sizes, mse=m, secs=[secs[n] for n in sizes], pred=np.array([pred[k] for k in names]),
         noise=[noise.get(k, np.nan) for k in names], all_mse=np.array([np.array(mse[n]) for n in sizes[:-1]]))

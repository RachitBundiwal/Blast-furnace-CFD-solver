"""HMT: is the information in the inputs (linear model), and does a GP that may not memorise do better?"""
import sys, warnings, numpy as np
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import ConstantKernel as Ck, Matern, WhiteKernel
from rom import ROM
from train import load
rom = ROM.load(sys.argv[2]); c, _, _ = load(); ct, _, _ = load(test=True)
A, At = rom.scale(c[rom.inputs].to_numpy(float)), rom.scale(ct[rom.inputs].to_numpy(float))
for k in ("out_hot_metal_temperature_C", "out_pressure_drop_bar"):
    y, yt = c[k].to_numpy(), ct[k].to_numpy(); mu, sd = y.mean(), y.std()
    r2 = lambda m: 1 - ((yt - m) ** 2).sum() / ((yt - yt.mean()) ** 2).sum()           # noqa: E731
    X1, Xt1 = np.c_[np.ones(len(A)), A], np.c_[np.ones(len(At)), At]
    lin = Xt1 @ np.linalg.lstsq(X1, y, rcond=None)[0]
    print(f"{k}: model.pkl GP R2 {r2(rom.predict(ct[rom.inputs].to_numpy(float))['kpis'][k]):.3f} | straight-line fit R2 {r2(lin):.3f}")
    for floor in (0.05, 0.2):
        g = GPR(Ck(1, (1e-2, 1e2)) * Matern(np.ones(A.shape[1]), (1e-2, 1e3), nu=2.5) + WhiteKernel(0.3, (floor, 1)),
                n_restarts_optimizer=1, random_state=0).fit(A, (y - mu) / sd)
        ls = g.kernel_.k1.k2.length_scale; top = np.argsort(ls)[:3]
        print(f"   GP with noise >= {floor:.0%} of variance: R2 {r2(g.predict(At) * sd + mu):.3f}, noise {g.kernel_.k2.noise_level:.2f}, "
              f"log-likelihood {g.log_marginal_likelihood_value_:.1f} | top inputs " + ", ".join(f"{rom.inputs[i][3:]} {ls[i]:.2g}" for i in top))

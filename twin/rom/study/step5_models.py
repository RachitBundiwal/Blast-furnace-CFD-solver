"""Step 5a: is the GP the limit, or the data? Other model families on the same train / test cases.
Plant numbers: test R2. Maps: test RMSE, every model predicting the same POD patterns (only the regression differs).
Settings of each model chosen by 5-fold cross-validation on the training cases; the test cases are used once.
args: rom dir, model.pkl, out npz"""
import sys, time, warnings, ctypes, numpy as np
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from rom import ROM
from train import load
from sklearn.base import clone
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV, KFold
from joblib import Parallel, delayed
import os

cv, AL = KFold(5, shuffle=True, random_state=0), np.logspace(-6, 4, 31)
sq = lambda Y: Y[:, 0] if Y.shape[1] == 1 else Y                                # noqa: E731

class Each:                                       # one single-output model per column
    def __init__(self, ms): self.ms = ms
    def predict(self, A): return np.column_stack([m.predict(A) for m in self.ms])

def ridge(A, Y, deg=1):
    return make_pipeline(PolynomialFeatures(deg, include_bias=False), StandardScaler(), RidgeCV(AL, alpha_per_target=True)).fit(A, Y)

def boosted(A, Y):
    g = GridSearchCV(GradientBoostingRegressor(n_estimators=400, subsample=0.8, random_state=0),
                     {"max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1]}, cv=cv, n_jobs=4)
    return Each([clone(g).fit(A, y) for y in Y.T])

def forest(A, Y):
    return GridSearchCV(RandomForestRegressor(300, random_state=0), {"max_features": [0.33, 0.66, 1.0], "min_samples_leaf": [1, 3]},
                        cv=cv, n_jobs=4).fit(A, sq(Y))

class Net:                                        # 5 networks averaged, L2 strength from cross-validation
    def __init__(self, A, Y):
        self.mu, self.sd = Y.mean(0), (Y.std() if Y.shape[1] > 1 else Y.std(0))   # one scale per map: loss weighs patterns like the map error
        Yn = sq((Y - self.mu) / self.sd)
        g = GridSearchCV(MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh", solver="lbfgs", max_iter=3000, random_state=0),
                         {"alpha": [1e-2, 1e-1, 1, 10]}, cv=cv, n_jobs=4).fit(A, Yn)
        self.alpha = g.best_params_["alpha"]
        self.ms = Parallel(4)(delayed(clone(g.best_estimator_).set_params(random_state=s).fit)(A, Yn) for s in range(5))
    def predict(self, A): return np.mean([m.predict(A).reshape(len(A), -1) for m in self.ms], 0) * self.sd + self.mu

MODELS = {"linear": ridge, "quadratic": lambda A, Y: ridge(A, Y, 2), "boosted trees": boosted, "random forest": forest, "neural net": Net}

def main():
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    rom = ROM.load(sys.argv[2])
    c, F, _ = load(); ct, Ft, _ = load(test=True)
    A, At = rom.scale(c[rom.inputs].to_numpy(float)), rom.scale(ct[rom.inputs].to_numpy(float))
    gp = rom.predict(ct[rom.inputs].to_numpy(float)); M = rom.mask
    groups = {k: c[k].to_numpy(float)[:, None] for k in rom.kpis if k != "out_blast_pressure_bar"}   # = pressure drop + constant
    for m in ("T_solid_C", "P_bar", "x_CO", "softening"):
        f = rom.fm[m]; P = f["PhiT"].astype(float)
        groups[m] = (F[m][:, M] - f["mean"]) @ P.T / (P[0] ** 2).sum()                    # training POD weights
        rec = groups[m] @ P + f["mean"]
        print(f"{m}: {P.shape[0]} patterns, training rebuild rms {np.sqrt(((rec - F[m][:, M]) ** 2).mean()):.4g} vs floor {np.sqrt(f['trunc2'].mean()):.4g}")

    def case_se(k, Pt):                          # per test case squared error (maps: mean over the cells)
        if k in rom.fm:
            f = rom.fm[k]; v = np.clip(Pt @ f["PhiT"].astype(float) + f["mean"], f["lo"], f["hi"])
            return ((v - Ft[k][:, M]) ** 2).mean(1)
        return (Pt[:, 0] - ct[k].to_numpy()) ** 2
    se = {"GP (now)": {k: (((gp["fields"][k][:, M] - Ft[k][:, M]) ** 2).mean(1) if k in rom.fm else (gp["kpis"][k] - ct[k].to_numpy()) ** 2)
                       for k in groups}}
    for name, fit in MODELS.items():
        cache = f"{sys.argv[3]}.{name}.npz"
        if os.path.exists(cache): se[name] = dict(np.load(cache)); continue
        t = time.time(); se[name] = {}
        for k, Y in groups.items():
            se[name][k] = case_se(k, np.asarray(fit(A, Y).predict(At), float).reshape(len(At), -1))
        print(f"{name}: {time.time() - t:.0f} s", flush=True); np.savez(cache, **se[name])

    names, keys = list(se), list(groups)
    rng = np.random.default_rng(0); I = rng.integers(0, len(At), (2000, len(At)))
    score, sig = np.zeros((len(keys), len(names))), np.zeros((len(keys), len(names)), int)
    for i, k in enumerate(keys):
        base = se["GP (now)"][k]
        for j, n in enumerate(names):
            e = se[n][k]
            score[i, j] = np.sqrt(e.mean()) if k in rom.fm else 1 - e.mean() / ct[k].to_numpy().var()
            lo, hi = np.percentile((e - base)[I].mean(1) / base[I].mean(1), [2.5, 97.5])
            sig[i, j] = -1 if hi < 0 else (1 if lo > 0 else 0)                          # -1 = error significantly below the GP's
    print(f"\n{'':30s}" + "".join(f"{n:>15s}" for n in names) + "\n(plant numbers: test R2, maps: test RMSE; + = significantly better than the GP, - = worse)")
    for i, k in enumerate(keys):
        print(f"{k:30s}" + "".join(f"{score[i, j]:14.3g}{'+' if sig[i, j] < 0 else ('-' if sig[i, j] > 0 else ' ')}" for j in range(len(names))))
    np.savez(sys.argv[3], names=names, keys=keys, score=score, sig=sig, **{f"se|{n}|{k}": se[n][k] for n in names for k in keys})

if __name__ == "__main__":
    main()

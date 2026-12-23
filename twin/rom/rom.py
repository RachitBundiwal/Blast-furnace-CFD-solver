"""Reduced-order model of the bf2d solver (API: twin/CONTRACT.md section 2).

Per field: POD of the active-cell snapshots (centred, one scale per field) and
Gaussian-process regression from the inputs (scaled to [0, 1]) to the POD
coefficients. The leading mode gets its own GP, the tail shares one kernel.
KPIs: one GP each. sklearn fits the hyperparameters; prediction is hand-written
so a 100-row ensemble evaluates in milliseconds: every GP gives its own mean,
the std shape (distance to the training cases) comes from one shared GP.
The model file holds only numpy arrays, lists and dicts (no class references).
"""
import os, pickle, time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def matern52(A, B):
    """Matern-5/2 correlation between rows of A and B (already divided by the length scales)."""
    r = np.sqrt(np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T, 0))
    return (1 + np.sqrt(5) * r + 5 / 3 * r * r) * np.exp(-np.sqrt(5) * r)


def fit_gp(X, Y, inv=False, restarts=0):
    """GP on X (n, d) in [0, 1] -> Y (n, k); the k outputs share one kernel, each its own scale."""
    mu, sd = Y.mean(0), Y.std(0) + 1e-12
    Yn = (Y - mu) / sd
    k = lambda n0: ConstantKernel(1, (1e-2, 1e2)) * Matern(np.ones(X.shape[1]), (1e-2, 1e3), nu=2.5) + WhiteKernel(n0, (1e-6, 1))  # noqa: E731
    kk = max((GaussianProcessRegressor(k(n0), n_restarts_optimizer=restarts, random_state=0).fit(X, Yn) for n0 in (1e-3, 0.1)),
             key=lambda g: g.log_marginal_likelihood_value_).kernel_   # two noise starts: from ~0 alone it can stick memorising
    g = dict(amp=kk.k1.k1.constant_value, ls=kk.k1.k2.length_scale, noise=kk.k2.noise_level, mu=mu, sd=sd)
    g["Xs"] = X / g["ls"]
    c = cho_factor(kernel(g, X) + (g["noise"] + 1e-8) * np.eye(len(X)), lower=True)
    g["alpha"], Kinv = cho_solve(c, Yn), cho_solve(c, np.eye(len(X)))
    g["cal"] = np.sqrt(((g["alpha"] / np.sqrt(np.diag(Kinv))[:, None]) ** 2).mean(0))  # leave-one-out z rms, own q (ROM.recal redoes it)
    if inv: g["Kinv"] = Kinv
    return g


def kernel(g, A): return g["amp"] * matern52(A / g["ls"], g["Xs"])


def explained(g, A):
    """Fraction of the prior variance the training data explain at A: ~1 at a training case, 0 far away."""
    K = kernel(g, A)
    return np.clip(np.einsum("ij,ij->i", K @ g["Kinv"], K) / g["amp"], 0, 1)


def gp_predict(g, A, q):
    """Mean and std (n, k). The std takes the explained fraction q from the shared variance GP (one
    quadratic form per call instead of one per GP), includes the fitted noise (solver scatter) and is
    scaled so the closed-form leave-one-out errors of the training cases have unit z-score rms."""
    return kernel(g, A) @ g["alpha"] * g["sd"] + g["mu"], np.sqrt(g["amp"] * (1 - q) + g["noise"])[:, None] * (g["sd"] * g["cal"])


def fit_field(A, F, energy=0.995, cap=20, n_sep=1):
    """POD + GPs for one field; F (n, ncell) active-cell snapshots."""
    mean, scale = F.mean(0), F.std() + 1e-12
    U, s, Vt = np.linalg.svd((F - mean) / scale, full_matrices=False)
    m = int(min(cap, np.searchsorted(np.cumsum(s ** 2) / (s ** 2).sum(), energy) + 1, len(s)))
    C, Phi = U[:, :m] * s[:m], Vt[:m].T
    trunc2 = (((F - mean) / scale - C @ Phi.T) ** 2).mean(0)         # mean square of the dropped modes
    groups = [[i] for i in range(min(n_sep, m))] + ([list(range(n_sep, m))] if m > n_sep else [])
    PhiT = (Phi.T * scale).astype(np.float32)                         # outputs are float32 anyway
    return dict(mean=mean.astype(np.float32), PhiT=PhiT, PhiT2=PhiT ** 2, trunc2=(trunc2 * scale ** 2).astype(np.float32),
                lo=F.min(), hi=F.max(), c0=C[:, 0], energy=float((s[:m] ** 2).sum() / (s ** 2).sum()),
                gps=[(g, fit_gp(A, C[:, g])) for g in groups])


class ROM:
    def __init__(self, inputs, bounds, r, z, mask):
        self.inputs, self.bounds = list(inputs), np.asarray(bounds, float)
        self.r, self.z, self.mask = np.asarray(r), np.asarray(z), np.asarray(mask, bool)
        self.fields, self.kpis, self.fm, self.km = [], [], {}, {}

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f: d = pickle.load(f)
        rom = cls.__new__(cls)
        rom.__dict__.update(d)
        return rom

    def save(self, path):                               # atomic: other processes may be loading it
        with open(path + ".tmp", "wb") as f: pickle.dump(self.__dict__, f, protocol=4)
        for _ in range(50):                             # Windows refuses while a reader has it open
            try: return os.replace(path + ".tmp", path)
            except PermissionError: time.sleep(0.1)
        os.replace(path + ".tmp", path)

    def scale(self, X):
        lo, hi = self.bounds.T
        return (np.atleast_2d(np.asarray(X, float)) - lo) / (hi - lo)

    def fit(self, X, fields, kpis, **kw):
        """X (n, d) physical inputs; fields: name -> (n, nz, nr); kpis: name -> (n,)."""
        A = self.scale(X)
        for name, F in fields.items(): self.fm[name] = fit_field(A, F[:, self.mask].astype(float), **kw)
        for name, y in kpis.items(): self.km[name] = dict(fit_gp(A, np.asarray(y, float)[:, None]), lo=min(y), hi=max(y))
        Y = np.column_stack([f.pop("c0") for f in self.fm.values()] + [np.asarray(y, float) for y in kpis.values()])
        self.vg = fit_gp(A, Y, inv=True)                        # shared variance shape, see gp_predict
        self.fields, self.kpis = list(self.fm), list(self.km)
        return self.recal()

    def recal(self):
        """Set each GP's cal so the training cases' leave-one-out errors have unit z rms under predict's std (shared q)."""
        q = 1 - (1 / np.diag(self.vg["Kinv"]) - self.vg["noise"]) / self.vg["amp"]   # shared q at each case, that case left out
        for g in [g for f in self.fm.values() for _, g in f["gps"]] + list(self.km.values()):
            loo = g["alpha"] / np.diag(np.linalg.inv(kernel(g, g["Xs"] * g["ls"]) + (g["noise"] + 1e-8) * np.eye(len(q))))[:, None]
            g["cal"] = np.sqrt(((loo / np.sqrt(g["amp"] * (1 - q) + g["noise"])[:, None]) ** 2).mean(0))
        return self

    def predict(self, X):
        A = self.scale(X)
        q = explained(self.vg, A)
        p = {"fields": {}, "fields_std": {}, "kpis": {}, "kpis_std": {}}
        for name, f in self.fm.items():
            C, S = np.zeros((2, len(A), len(f["PhiT"])), np.float32)
            for g, gp in f["gps"]: C[:, g], S[:, g] = gp_predict(gp, A, q)
            v = np.clip(C @ f["PhiT"] + f["mean"], f["lo"], f["hi"])
            s = np.sqrt(S ** 2 @ f["PhiT2"] + f["trunc2"])                  # modes taken as independent
            p["fields"][name], p["fields_std"][name] = self.grid(v), self.grid(s)
        for name, g in self.km.items():
            m, s = gp_predict(g, A, q)
            p["kpis"][name], p["kpis_std"][name] = np.clip(m[:, 0], g["lo"], g["hi"]), s[:, 0]
        return p

    def grid(self, v):
        out = np.full((len(v),) + self.mask.shape, np.nan, np.float32)
        out[:, self.mask] = v
        return out

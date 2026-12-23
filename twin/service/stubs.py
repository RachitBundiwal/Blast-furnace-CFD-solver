"""Stand-ins for twin/rom (ROM) and twin/fusion (Twin, sensors.json), same interfaces as CONTRACT.md.

StubROM: inverse-distance blend of the dataset cases nearest in the in_* inputs (twin/data/dataset,
or the older cpp/dataset when that does not exist yet), plus simple analytic effects of the cal_*
parameters (Kozeny-Carman dP, wall cooling, softening band) so a filter has something to estimate.
StubTwin: a small ensemble Kalman filter on the cal_* parameters.
"""
import os, sys, warnings
import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "twin", "data"))
from merge import FIELDS, grids   # noqa: E402  (field name -> solver column; cells table -> grids)
from generate import CAL          # noqa: E402  (cal key, low, high)

CAL_NAMES = ["cal_" + k for k, _, _ in CAL]


def varying(cases):
    return [c for c in cases if c.startswith("in_") and cases[c].std() > 1e-9 * (1 + abs(cases[c].mean()))]


def load_dataset():
    """(cases, dict with r, z, mask and one (n, nz, nr) array per field): twin/data/dataset, or the older
    cpp/dataset (same 24 x 60 mesh, no cal_*) while the new one has fewer varied operating inputs."""
    d = os.path.join(ROOT, "twin", "data", "dataset")
    old = load_cpp_dataset()
    if not os.path.exists(os.path.join(d, "fields.npz")): return old
    cases, f = pd.read_csv(os.path.join(d, "cases.csv")), dict(np.load(os.path.join(d, "fields.npz")))
    ok = (cases.converged == 1).to_numpy()
    new = cases[ok].reset_index(drop=True), {k: (v[ok] if v.ndim == 3 else v) for k, v in f.items()}
    return new if len(varying(new[0])) >= len(varying(old[0])) else old


def load_cpp_dataset():
    d = os.path.join(ROOT, "cpp", "dataset")
    cases, cells = pd.read_csv(os.path.join(d, "cases.csv")), pd.read_csv(os.path.join(d, "cells.csv"))
    cases = cases[cases.case_id.isin(cells.case_id.unique())].reset_index(drop=True)
    nr, nz, pos = cells.i.max() + 1, cells.j.max() + 1, {k: n for n, k in enumerate(cases.case_id)}
    f = {"r": cells.groupby("i").r_m.first().to_numpy(), "z": cells.groupby("j").z_m.first().to_numpy(),
         "mask": np.zeros((nz, nr), bool), **grids(cells, pos)}
    f["mask"][cells.j, cells.i] = True
    return cases, f


class StubROM:
    def __init__(self):
        cases, f = load_dataset()
        ins = varying(cases)
        self.inputs, self.fields = ins + CAL_NAMES, list(FIELDS)
        self.kpis = [c for c in cases if c.startswith("out_")]
        self.r, self.z, self.mask = f["r"], f["z"], f["mask"]
        cal_b = np.array([[lo, hi] for _, lo, hi in CAL])
        self.bounds = np.vstack([cases[ins].agg(["min", "max"]).to_numpy().T, cal_b])
        self.X = cases[ins].to_numpy(float)
        self.cal_ref = cases[CAL_NAMES].to_numpy(float) if set(CAL_NAMES) <= set(cases) else \
            np.tile(cal_b.mean(1), (len(cases), 1))
        self.F = {k: f[k] for k in self.fields}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            self.Fstd = {k: 0.3 * np.nanstd(a, 0) + 0.01 * np.abs(np.nanmean(a, 0)) for k, a in self.F.items()}
        self.K = cases[self.kpis].to_numpy(float)

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        ni, span = len(self.X[0]), self.bounds[:, 1] - self.bounds[:, 0]
        d = np.linalg.norm((X[:, None, :ni] - self.X[None]) / span[:ni], axis=2)       # (n, cases)
        k = np.argsort(d, 1)[:, :min(4, len(self.X))]
        w = 1 / (np.take_along_axis(d, k, 1) + 1e-3) ** 2
        w /= w.sum(1, keepdims=True)
        wk = lambda A: w.reshape(w.shape + (1,) * (A.ndim - 1))                         # noqa: E731
        mix = lambda A: (A[k] * wk(A)).sum(1)                                           # noqa: E731
        spread = lambda A, m: np.sqrt((wk(A) * (A[k] - m[:, None]) ** 2).sum(1))       # noqa: E731
        a = (X[:, ni:] - self.bounds[ni:].mean(1)) / (span[ni:] / 2)                    # cal, scaled to [-1, 1]
        a0 = (mix(self.cal_ref) - self.bounds[ni:].mean(1)) / (span[ni:] / 2)
        da = a - a0
        f = {n: mix(A) for n, A in self.F.items()}
        fs = {n: np.broadcast_to(S, f[n].shape) for n, S in self.Fstd.items()}
        kp = mix(self.K)
        ks = spread(self.K, kp) + 0.01 * np.abs(kp)
        kc = lambda e: (1 - e) ** 2 / e ** 3                                           # noqa: E731
        void = lambda s: 0.40 + 0.04 * s                                                # noqa: E731
        g = kc(void(a[:, 2])) / kc(void(a0[:, 2])) * (1 - 0.08 * da[:, 0])              # dP factor
        top = np.nanmin(f["P_bar"], axis=(1, 2))
        f["P_bar"] = top[:, None, None] + (f["P_bar"] - top[:, None, None]) * g[:, None, None]
        wall = (self.r / self.r.max())[None, None, :] ** 4
        for n in ("T_solid_C", "T_gas_C"):
            f[n] = f[n] - 40 * da[:, 3, None, None] * wall + 15 * da[:, 4, None, None] * (self.z < 4)[None, :, None]
        ts, tm = (X[:, ni:ni + 2] - 273.15).T
        f["softening"] = np.clip((f["T_solid_C"] - ts[:, None, None]) / (tm - ts)[:, None, None], 0, 1)
        f["in_cz"] = ((f["softening"] > 0.01) & (f["softening"] < 0.99)).astype(np.float32)
        for n in ("softening", "in_cz"): f[n][:, ~self.mask] = np.nan
        eff = {"out_pressure_drop_bar": lambda v: v * g, "out_cz_top_m": lambda v: v - 1.2 * da[:, 0],
               "out_cz_bottom_m": lambda v: v - 0.8 * da[:, 1], "out_top_gas_temperature_C": lambda v: v + 8 * da[:, 0],
               "out_eta_CO_pct": lambda v: v - 0.6 * da[:, 0] - 0.3 * da[:, 2],
               "out_heat_loss_MW": lambda v: v * (1 + 0.15 * da[:, 3]),
               "out_hot_metal_temperature_C": lambda v: v - 12 * da[:, 3] + 10 * da[:, 4],
               "out_hm_silicon_pct": lambda v: v + 0.06 * da[:, 4] - 0.03 * da[:, 3]}
        for n, fn in eff.items():
            if n in self.kpis: kp[:, self.kpis.index(n)] = fn(kp[:, self.kpis.index(n)])
        return {"fields": f, "fields_std": fs, "kpis": dict(zip(self.kpis, kp.T)), "kpis_std": dict(zip(self.kpis, ks.T))}


def stub_sensors(rom):
    R, top = float(rom.r.max()), float(rom.z.max())
    s = [dict(id=f"P{k}", kind="pressure", field="P_bar", r=R, z=z, sigma=0.005, unit="bar")
         for k, z in enumerate((6, 10, 14, 18, 22), 1)]
    s += [dict(id=f"TW{k}", kind="wall_T", field="T_solid_C", r=R, z=z, sigma=8.0, unit="C")
          for k, z in enumerate((4, 8, 12, 16, 20, 24), 1)]
    s += [dict(id=f"BP{k}", kind="burden_probe", field="T_gas_C", r=r, z=top, sigma=10.0, unit="C")
          for k, r in enumerate((0.1, 1.0, 2.0, 3.0, 4.0), 1)]
    s += [dict(id=i, kind="top_gas", kpi=k, r=0.0, z=top, sigma=sg, unit=u) for i, k, sg, u in
          (("TG_CO", "out_x_top_CO_pct", 0.3, "%"), ("TG_CO2", "out_x_top_CO2_pct", 0.3, "%"),
           ("TG_H2", "out_x_top_H2_pct", 0.2, "%"), ("TG_T", "out_top_gas_temperature_C", 5.0, "C"))]
    s += [dict(id="TAP_HMT", kind="tap", kpi="out_hot_metal_temperature_C", r=0.0, z=0.0, sigma=8.0, unit="C"),
          dict(id="TAP_SI", kind="tap", kpi="out_hm_silicon_pct", r=0.0, z=0.0, sigma=0.05, unit="%")]
    return [x for x in s if x.get("field", "") in rom.fields or x.get("kpi", "") in rom.kpis]


class Observer:
    """Sensor readings from a ROM prediction: nearest active cell for field sensors, the KPI otherwise."""
    def __init__(self, rom, sensors):
        jj, ii = np.nonzero(rom.mask)
        rr, zz = np.asarray(rom.r)[ii], np.asarray(rom.z)[jj]
        self.sensors, self.cell = sensors, []
        for s in sensors:
            k = np.argmin((rr - s["r"]) ** 2 + (zz - s["z"]) ** 2) if "field" in s and s.get("r") is not None else 0
            self.cell.append((jj[k], ii[k]))

    def __call__(self, p):                                   # -> (n, n_sensors)
        return np.stack([p["fields"][s["field"]][:, j, i] if "field" in s else p["kpis"][s["kpi"]]
                         for s, (j, i) in zip(self.sensors, self.cell)], 1)


class StubTwin:
    def __init__(self, rom, sensors, n_ens=64, seed=0):
        self.rom, self.sensors, self.obs = rom, sensors, Observer(rom, sensors)
        self.ic = [k for k, n in enumerate(rom.inputs) if n.startswith("cal_")]
        self.rng, self.u, self.t = np.random.default_rng(seed), {}, 0.0
        self.lo, self.hi = np.asarray(rom.bounds)[self.ic].T
        self.ens = self.rng.uniform(self.lo, self.hi, (n_ens, len(self.ic)))
        self.zbar = np.zeros(len(sensors))

    def _predict(self, u):
        X = np.tile(np.asarray(self.rom.bounds).mean(1), (len(self.ens), 1))
        for k, n in enumerate(self.rom.inputs):
            if n in u: X[:, k] = u[n]
        X[:, self.ic] = self.ens
        return self.rom.predict(X)

    def _state(self, p, extra=()):
        cal = [self.rom.inputs[k] for k in self.ic]
        sd = lambda a, s: np.sqrt(np.nanvar(a, 0) + np.nanmean(s ** 2, 0))           # noqa: E731
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return {"t": self.t, "cal_mean": dict(zip(cal, self.ens.mean(0))), "cal_std": dict(zip(cal, self.ens.std(0))),
                    "fields_mean": {n: np.nanmean(a, 0) for n, a in p["fields"].items()},
                    "fields_std": {n: sd(a, p["fields_std"][n]) for n, a in p["fields"].items()},
                    "kpis_mean": {n: float(np.mean(a)) for n, a in p["kpis"].items()},
                    "kpis_std": {n: float(sd(a, p["kpis_std"][n])) for n, a in p["kpis"].items()},
                    "sensors": list(extra)}

    def step(self, u, y, t):
        self.u.update(u)
        self.t = t
        self.ens = np.clip(self.ens + self.rng.normal(0, 0.01 * (self.hi - self.lo), self.ens.shape), self.lo, self.hi)
        H = self.obs(self._predict(self.u))
        m, sig = H.mean(0), np.array([s["sigma"] for s in self.sensors], float)
        yv = np.array([y.get(s["id"], np.nan) for s in self.sensors], float)
        z = (yv - m) / np.sqrt(sig ** 2 + H.var(0))
        seen = np.isfinite(yv)
        self.zbar[seen] = 0.7 * self.zbar[seen] + 0.3 * z[seen]
        use = seen & (np.abs(self.zbar) < 3)
        if use.any():
            A, D = self.ens - self.ens.mean(0), H[:, use] - m[use]
            n1 = len(self.ens) - 1
            K = (A.T @ D / n1) @ np.linalg.inv(D.T @ D / n1 + np.diag(sig[use] ** 2))
            pert = yv[use] + self.rng.normal(0, sig[use], (len(self.ens), use.sum()))
            self.ens = np.clip(self.ens + (pert - H[:, use]) @ K.T, self.lo, self.hi)
        p = self._predict(self.u)
        pm = self.obs(p).mean(0)
        return self._state(p, ({"id": s["id"], "measured": (float(yv[k]) if seen[k] else None),
                                "predicted": float(pm[k]), "sigma": float(sig[k]),
                                "z_score": (float(z[k]) if seen[k] else None), "fault": bool(abs(self.zbar[k]) >= 3)}
                               for k, s in enumerate(self.sensors)))

    def whatif(self, u_changes):
        return self._state(self._predict({**self.u, **u_changes}))

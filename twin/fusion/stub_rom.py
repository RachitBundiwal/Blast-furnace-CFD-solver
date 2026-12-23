"""Stand-in ROM (same interface as twin/rom/rom.py): ridge regression inputs -> fields/KPIs, constant std.
Used only until twin/rom/model.pkl exists; see load_rom()."""
import os, pickle, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "dataset")
ROM_DIR = os.path.join(HERE, "..", "rom")
KPIS = ["out_hot_metal_temperature_C", "out_hm_silicon_pct", "out_pressure_drop_bar", "out_blast_pressure_bar",
        "out_top_gas_temperature_C", "out_eta_CO_pct", "out_x_top_CO_pct", "out_x_top_CO2_pct", "out_x_top_H2_pct",
        "out_cz_top_m", "out_cz_bottom_m", "out_total_fuel_kg_tHM", "out_heat_loss_MW"]


def good_cases():
    c = pd.read_csv(os.path.join(DATA, "cases.csv"))
    m = c.reindex(columns=["dP_drift_bar", "floor_drift_K"]).fillna(0)          # settled, as twin/rom/train.py
    return c[(c.converged == 1) & (c.out_energy_transient_pct <= 3) & (m.dP_drift_bar <= 0.05) & (m.floor_drift_K <= 20)].reset_index(drop=True)


class StubROM:
    def fit(self, cases, npz, alpha=1.0):
        d = np.load(npz)
        self.r, self.z, self.mask = d["r"], d["z"], d["mask"]
        self.inputs = [k for k in cases.columns if k.startswith("in_") and cases[k].std() > 0] + \
                      [k for k in cases.columns if k.startswith("cal_")]
        self.kpis = [k for k in KPIS if k in cases]
        self.fields = [k for k in d.files if k not in ("r", "z", "mask", "case_id")]
        pos = {k: n for n, k in enumerate(d["case_id"])}
        idx = [pos[k] for k in cases.case_id]
        X = cases[self.inputs].to_numpy(float)
        self.bounds = np.column_stack([X.min(0), X.max(0)])
        Y = np.hstack([d[f][idx][:, self.mask] for f in self.fields] + [cases[self.kpis].to_numpy(float)])
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-9
        A = self._feat(X)
        self.W = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ ((Y - self.ym) / self.ys))
        H = A @ np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T)     # leave-one-out residual -> std
        res = ((Y - self.ym) / self.ys - A @ self.W) / (1 - np.diag(H))[:, None].clip(0.05)
        self.std = np.sqrt((res ** 2).mean(0)) * self.ys
        return self

    def _feat(self, X):
        lo, hi = self.bounds.T
        return (X - (lo + hi) / 2) / np.maximum(hi - lo, 1e-12) * 2

    def predict(self, X):
        Y = (self._feat(np.atleast_2d(X)) @ self.W) * self.ys + self.ym
        S = np.broadcast_to(self.std, Y.shape)
        nc, n = self.mask.sum(), len(Y)

        def unpack(Y):
            f = {}
            for k, name in enumerate(self.fields):
                a = np.full((n,) + self.mask.shape, np.nan, np.float32)
                a[:, self.mask] = Y[:, k * nc:(k + 1) * nc]
                f[name] = a
            return f, {name: Y[:, len(self.fields) * nc + k] for k, name in enumerate(self.kpis)}
        (f, k), (fs, ks) = unpack(Y), unpack(S)
        return {"fields": f, "kpis": k, "fields_std": fs, "kpis_std": ks}

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            return pickle.load(f)


def load_rom(exclude_test=True):
    """The real ROM if twin/rom/model.pkl exists, else a stub fitted on the training cases."""
    if os.path.exists(os.path.join(ROM_DIR, "model.pkl")):
        sys.path.insert(0, ROM_DIR)
        from rom import ROM
        return ROM.load(os.path.join(ROM_DIR, "model.pkl"))
    c = good_cases()
    return StubROM().fit(c[c.case_id % 5 != 0] if exclude_test else c, os.path.join(DATA, "fields.npz"))

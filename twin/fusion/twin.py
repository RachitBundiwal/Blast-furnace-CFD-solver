"""Digital twin core: ensemble transform Kalman filter (ETKF) on the 5 cal_* parameters of the ROM.

    tw = Twin(rom, "twin/fusion/sensors.json", n_ens=64)
    state = tw.step(u, y, t)     # u: measured in_* inputs, y: {sensor id: value}, t: s
    state = tw.whatif({"in_blast_temp_C": 1200})

Members live in logit space of each [lo, hi] range so they stay physical. Observation error =
sensor sigma^2 + model error^2, model error = rom_inflate * ROM std (the ROM's std is honest per case,
but its error is a bias shared by neighbouring sensors) plus an optional model_sigma per sensor id or kind, plus the
lag error: the plant's response time is known only within a factor of 2, so the ROM (at the mean cal) also runs on the
inputs averaged over tau_u / 2 and 2 tau_u, and the larger squared deviation from tau_u counts as model error. The model
error is scaled by tau_rom / dt: at a steady operating point it repeats every step, so it is counted
once per tau_rom, not once per step. Each member also draws its own input measurement noise
(u_sigma), so the spread covers input uncertainty. A random walk (q per sqrt(hour)) follows drift.
Measured inputs are averaged over tau_u (EWMA, default 1 h; 0 = use them as measured): the furnace
responds over hours, and raw noisy inputs make the steady-state ROM's forecast jitter (~50 K per step at
a mid-stack wall TC). Each input is weighted by its own elapsed time, so a first or late reading counts
fully and a repeated timestamp not at all.
Faults: two tests per sensor, (1) innovation z against the predicted spread and (2) a jump test:
the innovation against its own recent baseline (EWMA over tau = 20 min, frozen while the sensor is
suspect or its reading is > 2.5 sigma off), which removes the ROM's persistent offset at that sensor, so a sudden bias shows against
the innovation's own step-to-step variability (at least the noise of innovation minus baseline; started at sensor
sigma^2 + the forecast spread, so it does not lock onto a too-small value) plus a lag allowance (2 a dg / z_fault)^2:
dg = change of the lag deviations since the baseline, a = the share of dg the other sensors' jumps show (least
squares, 0..1, 1 without evidence). So a plant 2x faster or slower than tau_u stays within half the fault limit, while
at a matching lag (a ~ 0) a fault during a transient stays visible; a flagged sensor gets no allowance. A sensor failing either test
(|z| > z_fault) is left out of that update; after n_fault such steps it is flagged and stays out
until it agrees again, or until it has been suspect for t_exp (default 6 h, about one burden residence
time): then its baseline restarts, so a lasting shift becomes the new normal (a lasting sensor bias
too, which only the innovation z test still sees). If many sensors disagree at once the plant changed, not the sensors: the
ensemble spread is inflated and the baselines restart from this step (suspicion dropped), except those of flagged
sensors whose jump the lag cannot explain.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
from generate import CAL as DESIGN  # noqa: E402  (key, low, high): the ranges the training cases are drawn from

CAL = {"cal_" + k: (lo, hi) for k, lo, hi in DESIGN}   # prior range of each cal_* input


def logit(p): return np.log(p / (1 - p))


def expit(x): return 1 / (1 + np.exp(-x))


class Twin:
    def __init__(self, rom, sensors, n_ens=64, q=0.15, z_fault=4.0, n_fault=3, u_sigma=0.01, tau_rom=3600.0,
                 rom_inflate=2.0, model_sigma=None, seed=0, tau_u=3600.0, t_exp=21600.0):
        if isinstance(sensors, str):
            with open(sensors, encoding="utf-8") as f: sensors = json.load(f)
        sensors = [s for s in sensors if s.get("field") in rom.fields or s.get("kpi") in rom.kpis]  # ROM can predict
        self.rom, self.sensors, self.n, self.q, self.zf, self.nf = rom, sensors, n_ens, q, z_fault, n_fault
        self.rng = np.random.default_rng(seed)
        b = np.asarray(rom.bounds, float)
        self.cal = [k for k in rom.inputs if k.startswith("cal_")]
        self.lo, self.hi = np.array([CAL.get(k, b[rom.inputs.index(k)]) for k in self.cal]).T
        self.u = {k: b[i].mean() for i, k in enumerate(rom.inputs) if not k.startswith("cal_")}
        self.ul = {k: np.full(3, v) for k, v in self.u.items()}   # inputs averaged over tau_u, tau_u / 2, 2 tau_u
        self.us = u_sigma                                 # input noise: dict name -> abs sigma, or relative float
        self.eps = self.rng.standard_normal((n_ens, len(self.u)))
        strat = (np.argsort(self.rng.random((n_ens, len(self.cal))), 0) + self.rng.random((n_ens, len(self.cal)))) / n_ens
        self.th = logit(0.05 + 0.9 * strat)              # stratified prior over 5..95 % of each range
        self.sig = np.array([s["sigma"] for s in sensors], float)
        ms, self.infl = model_sigma or {}, rom_inflate
        self.ms = np.array([ms.get(s["id"], ms.get(s["kind"], 0.0)) for s in sensors], float)
        self.cells = [self._cell(s) for s in sensors]
        self.bad, self.t, self.tau, self.tau_rom, self.tau_u = np.zeros(len(sensors)), None, 1200.0, tau_rom, tau_u
        self.b, self.v = np.full(len(sensors), np.nan), np.full(len(sensors), np.nan)   # innovation baseline
        self.gb = np.zeros((2, len(sensors)))            # lag deviations at the baseline
        self.sus, self.t_exp, self.tu = np.full(len(sensors), np.inf), t_exp, dict.fromkeys(self.u, -np.inf)  # suspect since; input last seen

    def _cell(self, s):
        if "field" not in s: return None
        jj, ii = np.nonzero(self.rom.mask)
        k = np.argmin((self.rom.z[jj] - s["z"]) ** 2 + (self.rom.r[ii] - s["r"]) ** 2)
        return jj[k], ii[k]

    def calibration(self):
        return self.lo + (self.hi - self.lo) * expit(self.th)

    def _predict(self, u):
        cal = self.calibration()
        sd = lambda k: self.us.get(k, 0.0) if isinstance(self.us, dict) else self.us * abs(u[k])
        uu = {k: u[k] + sd(k) * self.eps[:, n] for n, k in enumerate(self.u)}
        X = np.column_stack([cal[:, self.cal.index(k)] if k in self.cal else uu[k] for k in self.rom.inputs])
        return self.rom.predict(X)

    def observe(self, fields, kpis):
        """Sensor readings from one field set (nz, nr) / kpi dict, or (n, m) member readings from a prediction."""
        get = lambda s, c: (fields[s["field"]][..., c[0], c[1]] if c else kpis[s["kpi"]])
        return np.stack([np.asarray(get(s, c), float) for s, c in zip(self.sensors, self.cells)], -1)

    def step(self, u, y, t):
        dt = 0.0 if self.t is None else max(t - self.t, 0.0)
        self.t, w = t, min(1.0, dt / self.tau)
        for k, v in u.items():                           # measured inputs averaged over tau_u: the furnace lags them by hours
            if k in self.u and v is not None and np.isfinite(v):   # weight = this input's own elapsed time / tau
                wu = 1.0 if self.tau_u <= 0 else np.clip((t - self.tu[k]) / self.tau_u * np.array([1, 2, 0.5]), 0, 1)
                self.ul[k], self.tu[k] = (1 - wu) * self.ul[k] + wu * float(v), max(t, self.tu[k])
                self.u[k] = float(self.ul[k][0])
        self.th += self.q * np.sqrt(dt / 3600) * self.rng.standard_normal(self.th.shape)
        self.eps = self.rng.standard_normal(self.eps.shape)   # members see the inputs within their noise
        p = self._predict(self.u)
        hx, rs = self.observe(p["fields"], p["kpis"]), self.observe(p["fields_std"], p["kpis_std"]).mean(0)
        cm = self.calibration().mean(0)                  # lag error: ROM at the mean cal, inputs averaged over tau_u, tau_u / 2, 2 tau_u
        q = self.rom.predict(np.column_stack([np.full(3, cm[self.cal.index(k)]) if k in self.cal else self.ul[k] for k in self.rom.inputs]))
        g = self.observe(q["fields"], q["kpis"])
        g = g[1:] - g[0]                                 # (2, sensors): plant 2x faster, 2x slower
        mv = (self.infl * rs) ** 2 + self.ms ** 2 + (g ** 2).max(0)   # model error variance at the sensors
        ym = np.array([y.get(s["id"], np.nan) if y.get(s["id"]) is not None else np.nan for s in self.sensors], float)
        R = self.sig ** 2 + mv * (max(1.0, self.tau_rom / dt) if dt > 0 else 1.0)   # model error persists
        d, var = ym - hx.mean(0), hx.var(0, ddof=1) + self.sig ** 2 + mv
        j0, G, D = np.fmax(self.v, self.sig ** 2 * 2 / (2 - w)), g - self.gb, d - self.b   # noise floor (v: nan before a baseline); lag change, jump
        c = np.isfinite(D + G).all(0) & (self.bad < self.nf)   # sensors that can show the plant's lag error
        gd, gg = np.where(c, G * D / j0, 0), np.where(c, G ** 2 / j0, 0)
        sh = np.clip((gd.sum(1, keepdims=True) - gd + 1) / (gg.sum(1, keepdims=True) - gg + 1), 0, 1)   # share of it the other sensors show
        lj = ((sh * G) ** 2).max(0) * (2 / self.zf) ** 2
        zs, zj = d / np.sqrt(var), D / np.sqrt(j0 + lj * (self.bad < self.nf))   # flagged: no lag allowance
        have = np.isfinite(ym)
        out = have & ((abs(zs) > self.zf) | (abs(np.nan_to_num(zj)) > self.zf))
        if out.sum() > max(1, 0.25 * have.sum()):        # plant changed: widen the ensemble, no fault counting
            a = self.th - self.th.mean(0)
            self.th = self.th.mean(0) + a * np.clip(1.0 / (a.std(0) + 1e-9), 1.0, 3.0)
            r = ~((self.bad >= self.nf) & (abs(D) > self.zf * np.sqrt(j0 + lj)))   # all but faults the lag cannot explain
            out[:], self.b[r], self.bad[r], zj[r] = False, np.nan, 0, np.nan   # restart now, from this analysis
        else:
            self.bad[have] = np.clip(self.bad[have] + np.where(out[have], 1, -0.5), 0, 2 * self.nf)
        self.sus = np.where(self.bad > 0, np.minimum(self.sus, t), np.inf)
        x = self.sus <= t - self.t_exp                   # suspect for t_exp: restart its baseline
        self.bad[x], self.b[x], self.sus[x] = 0, np.nan, np.inf
        fault = self.bad >= self.nf
        use = have & ~out & ~fault
        if use.any():
            self._etkf(hx[:, use], ym[use], R[use])
            p = self._predict(self.u)
        ra = ym - self.observe(p["fields"], p["kpis"]).mean(0)   # analysis residual: next forecast starts here
        k = have & ~out & (self.bad == 0) & (abs(np.nan_to_num(zj)) < 2.5)   # clean readings only: a suspicious one must not become the new normal
        new = k & np.isnan(self.b)
        self.b[new], self.v[new], self.gb[:, new] = ra[new], self.sig[new] ** 2 + hx.var(0, ddof=1)[new], g[:, new]   # v: the forecast's own spread
        k &= ~new
        self.v[k] = (1 - w) * self.v[k] + w * (d[k] - self.b[k]) ** 2
        self.b[k] = (1 - w) * self.b[k] + w * ra[k]
        self.gb[:, k] = (1 - w) * self.gb[:, k] + w * g[:, k]
        return self._state(p, ym, zs, fault)

    def _etkf(self, hx, y, R):
        s, n = np.sqrt(R), self.n
        Y, d = (hx - hx.mean(0)) / s, (y - hx.mean(0)) / s
        lam, V = np.linalg.eigh(Y @ Y.T)
        lam = lam.clip(0)
        w = V @ ((V.T @ (Y @ d)) / (n - 1 + lam))
        W = V @ (np.sqrt((n - 1) / (n - 1 + lam))[:, None] * V.T)
        a = self.th - self.th.mean(0)
        self.th = self.th.mean(0) + (w[:, None] + W).T @ a

    def whatif(self, u_changes):
        p = self._predict({**self.u, **u_changes})
        return self._state(p, np.full(len(self.sensors), np.nan), np.full(len(self.sensors), np.nan), self.bad >= self.nf)

    def _state(self, p, ym, zs, fault):
        cal = self.calibration()
        stat = lambda m, s: (m.mean(0), np.sqrt(m.var(0) + ((self.infl * s) ** 2).mean(0)))
        F = {k: stat(p["fields"][k], p["fields_std"][k]) for k in self.rom.fields}
        K = {k: stat(np.asarray(p["kpis"][k]), np.asarray(p["kpis_std"][k])) for k in self.rom.kpis}
        pred = self.observe(p["fields"], p["kpis"]).mean(0)
        num = lambda x: None if not np.isfinite(x) else float(x)
        return {"t": self.t, "cal_mean": dict(zip(self.cal, cal.mean(0))), "cal_std": dict(zip(self.cal, cal.std(0))),
                "fields_mean": {k: v[0] for k, v in F.items()}, "fields_std": {k: v[1] for k, v in F.items()},
                "kpis_mean": {k: float(v[0]) for k, v in K.items()}, "kpis_std": {k: float(v[1]) for k, v in K.items()},
                "sensors": [{"id": s["id"], "measured": num(m), "predicted": float(pr), "sigma": s["sigma"],
                             "z_score": num(z), "fault": bool(f)}
                            for s, m, pr, z, f in zip(self.sensors, ym, pred, zs, fault)]}

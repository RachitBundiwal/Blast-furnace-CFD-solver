"""Synthetic plant for the twin: operating inputs u with slow drifts and steps, sensor readings y from
the ROM at a hidden, slowly drifting calibration plus noise. Like a furnace, the readings follow a first-order
lag of the inputs (time constant tau, default 1 h); u are the raw inputs. Deterministic for a given seed.

    plant = Plant(rom, sensors, seed=0, dt=60)
    t, u, y, truth = plant.tick()        # t in s; u {in_*: value}; y {sensor id: value};
                                         # truth {cal_*: value, fault_id, fault_at (s), fault_bias (sensor unit)}
"""
import numpy as np
from stubs import Observer

SCENARIO = {  # name -> f(minutes), as a fraction of the half-range around the middle of the training bounds
    "in_blast_temp_C": lambda m: 0.3 * np.sin(2 * np.pi * m / 360),
    "in_pci_kg_tHM": lambda m: 0.3 * np.tanh((m - 120) / 10),                 # PCI step up at 2 h
    "in_o2_enrich": lambda m: 0.25 * np.tanh((m - 300) / 10),                 # O2 up at 5 h
    "in_blast_rate_Nm3_min": lambda m: 0.15 * np.sin(2 * np.pi * m / 240),
}


class Plant:
    def __init__(self, rom, sensors, seed=0, dt=60.0, duration=600 * 60, soft_drift=-30.0, tap_every=120 * 60,
                 fault_at=240 * 60, fault_bias=6.0, tau=3600.0):
        self.rom, self.sensors, self.obs = rom, sensors, Observer(rom, sensors)
        self.rng, self.dt, self.t = np.random.default_rng(seed), dt, 0.0
        b = np.asarray(rom.bounds, float)
        self.mid, self.half = b.mean(1), (b[:, 1] - b[:, 0]) / 2
        self.iu = [k for k, n in enumerate(rom.inputs) if n.startswith("in_")]
        self.ic = [k for k, n in enumerate(rom.inputs) if n.startswith("cal_")]
        self.walk = np.zeros(len(rom.inputs))
        self.cal0 = self.mid[self.ic] + self.rng.uniform(-0.3, 0.3, len(self.ic)) * self.half[self.ic]
        self.soft = rom.inputs.index("cal_softening_temperature") if "cal_softening_temperature" in rom.inputs else None
        self.duration, self.soft_drift, self.tap_every = duration, soft_drift, tap_every
        self.fault_at, self.fault_bias, self.tau, self.lag = fault_at, fault_bias, tau, None
        wall = [s["id"] for s in sensors if s["kind"] == "wall_T"]
        self.fault_id = wall[len(wall) // 2] if wall else None

    def truth(self, t):
        cal = self.cal0.copy()
        if self.soft is not None:                                   # softening T: +15 K -> -15 K over the run
            cal[self.ic.index(self.soft)] = self.mid[self.soft] - self.soft_drift / 2 + self.soft_drift * min(t / self.duration, 1)
        return cal

    def inputs(self, t):
        m = t / 60
        self.walk = 0.98 * self.walk + 0.02 * self.rng.normal(0, 0.5, len(self.walk))   # slow random wander
        x = self.walk.copy()
        for k, n in enumerate(self.rom.inputs):
            if n in SCENARIO: x[k] += SCENARIO[n](m)
        return self.mid + np.clip(x, -0.9, 0.9) * self.half

    def tick(self):
        self.t += self.dt
        X = self.inputs(self.t)                                  # set points, sent as u
        w = self.dt / max(self.dt, self.tau)                     # min(1, dt / tau); tau = 0: instant response
        self.lag = X if self.lag is None else (1 - w) * self.lag + w * X     # the furnace follows over tau
        Xf = self.lag.copy()
        Xf[self.ic] = self.truth(self.t)
        p = self.rom.predict(Xf[None])
        clean, rs = self.obs(p)[0], self.obs({"fields": p["fields_std"], "kpis": p["kpis_std"]})[0]
        sig = np.array([s["sigma"] for s in self.sensors], float)
        meas = clean + self.rng.normal(0, sig)
        tap = int(self.t // self.tap_every) != int((self.t - self.dt) // self.tap_every)
        y = {s["id"]: float(v) for s, v in zip(self.sensors, meas) if np.isfinite(v) and (s["kind"] != "tap" or tap)}
        bias = 0.0
        if self.fault_id in y and self.t >= self.fault_at:      # bias in std of (sensor noise + ROM error)
            k = [s["id"] for s in self.sensors].index(self.fault_id)
            bias = self.fault_bias * float(np.hypot(sig[k], rs[k]))
            y[self.fault_id] += bias
        u = {self.rom.inputs[k]: float(X[k]) for k in self.iu}
        truth = {self.rom.inputs[k]: float(Xf[k]) for k in self.ic}
        return self.t, u, y, {**truth, "fault_id": self.fault_id, "fault_at": self.fault_at, "fault_bias": bias}

"""Step 4: do the error bars match the real errors on the test cases, at the twin's sensors? Current vs consistent LOO calibration.
args: rom dir, model, sensors.json, out npz"""
import sys, json, copy, warnings, numpy as np
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from rom import ROM, kernel
from train import load
rom = ROM.load(sys.argv[2]); ct, Ft, _ = load(test=True)
sensors = [s for s in json.load(open(sys.argv[3], encoding="utf-8")) if s.get("field") in rom.fields or s.get("kpi") in rom.kpis]
X = ct[rom.inputs].to_numpy(float)

def recal(rom):
    """Copy with each GP's cal recomputed so leave-one-out z-scores use the same std formula as gp_predict (shared q)."""
    r, vg = copy.deepcopy(rom), rom.vg
    qloo = 1 - (1 / np.diag(vg["Kinv"]) - vg["noise"]) / vg["amp"]           # shared GP's explained fraction, case left out
    def fix(g):
        Kinv = np.linalg.inv(kernel(g, g["Xs"] * g["ls"]) + (g["noise"] + 1e-8) * np.eye(len(g["Xs"])))
        res = g["alpha"] / np.diag(Kinv)[:, None]                               # leave-one-out residuals
        g["cal"] = np.sqrt(((res / np.sqrt(g["amp"] * (1 - qloo) + g["noise"])[:, None]) ** 2).mean(0))
    for f in r.fm.values():
        for _, g in f["gps"]: fix(g)
    for g in r.km.values(): fix(g)
    return r

def at_sensors(p):
    """(n_test, n_sensor) predicted mean, std and the solver truth, with the twin's nearest-cell mapping."""
    jj, ii = np.nonzero(rom.mask); M, Sd, T = [], [], []
    for s in sensors:
        if "field" in s:
            k = np.argmin((rom.z[jj] - s["z"]) ** 2 + (rom.r[ii] - s["r"]) ** 2); j, i = jj[k], ii[k]
            M.append(p["fields"][s["field"]][:, j, i]); Sd.append(p["fields_std"][s["field"]][:, j, i]); T.append(Ft[s["field"]][:, j, i])
        else:
            M.append(p["kpis"][s["kpi"]]); Sd.append(p["kpis_std"][s["kpi"]]); T.append(ct[s["kpi"]].to_numpy())
    return [np.column_stack(a).astype(float) for a in (M, Sd, T)]

res = {}
for name, r in (("current", rom), ("recalibrated", recal(rom))):
    M, Sd, T = at_sensors(r.predict(X)); res[name] = (M, Sd, T)
kinds = sorted({s["kind"] for s in sensors}, key=[s["kind"] for s in sensors].index)
print(f"{'sensor group':14s} {'n':>2s} | {'real error':>10s} | {'claimed std: now':>16s} {'recal':>7s} | {'inside +-2 std: now':>19s} {'now x2':>6s} {'recal':>6s}   (target 0.95)")
for kd in kinds:
    ix = [n for n, s in enumerate(sensors) if s["kind"] == kd]
    M, Sd, T = (a[:, ix] for a in res["current"]); Sd2 = res["recalibrated"][1][:, ix]
    e = np.abs(M - T); u = sensors[ix[0]]["unit"]
    print(f"{kd:14s} {len(ix):2d} | {np.sqrt((e ** 2).mean()):7.3g} {u:3s}| {np.median(Sd):12.3g} {u:3s} {np.median(Sd2):7.3g} | "
          f"{(e <= 2 * Sd).mean():19.2f} {(e <= 4 * Sd).mean():6.2f} {(e <= 2 * Sd2).mean():6.2f}")
print("\nper sensor (real error vs claimed std now -> recalibrated):")
M, Sd, T = res["current"]; Sd2 = res["recalibrated"][1]
for n, s in enumerate(sensors):
    e = np.abs(M[:, n] - T[:, n])
    print(f"  {s['id']:14s} error {np.sqrt((e ** 2).mean()):8.3g} | std {np.median(Sd[:, n]):8.3g} -> {np.median(Sd2[:, n]):8.3g} | "
          f"inside 2 std {(e <= 2 * Sd[:, n]).mean():.2f} -> {(e <= 2 * Sd2[:, n]).mean():.2f}")
np.savez(sys.argv[4], **{f"{k}_{n}": v for k, t in res.items() for n, v in zip("MST", t)}, ids=[s["id"] for s in sensors], kinds=[s["kind"] for s in sensors])

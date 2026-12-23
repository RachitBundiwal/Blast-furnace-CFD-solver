"""Train the same ROM on the settled cases only (dP moved <= 0.05 bar and floor liquid <= 20 K over the last 2000 it);
compare with the current model on the settled test cases. args: rom dir, step5_cycles.csv"""
import os, sys, time, warnings, ctypes, numpy as np, pandas as pd
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from rom import ROM
from train import load
rom = ROM.load(os.path.join(sys.argv[1], "model.pkl")); cy = pd.read_csv(sys.argv[2])
c, F, _ = load(); ct, Ft, _ = load(test=True)
ok = lambda d: d[["case_id"]].merge(cy, how="left").eval("dP_range_last <= 0.05 and Tfloor_range_last <= 20").to_numpy()   # noqa: E731
s, st = ok(c), ok(ct)
print(f"settled: train {s.sum()} of {len(s)}, test {st.sum()} of {len(st)}")
X, Xt = c[rom.inputs].to_numpy(float), ct[rom.inputs].to_numpy(float)
d = (X[~s].mean(0) - X[s].mean(0)) / X.std(0)
print("unsettled cases lean towards:", ", ".join(f"{rom.inputs[i]} {d[i]:+.2f} sd" for i in np.argsort(-np.abs(d))[:4]))
K = ["out_hot_metal_temperature_C", "out_hm_silicon_pct", "out_pressure_drop_bar", "out_cz_top_m", "out_cz_bottom_m", "out_heat_loss_MW", "out_top_gas_temperature_C"]
FL = ["T_solid_C", "P_bar"]
t = time.time()
new = ROM(rom.inputs, rom.bounds, rom.r, rom.z, rom.mask).fit(X[s], {f: F[f][s] for f in FL}, {k: c[k].to_numpy()[s] for k in K})
print(f"fit {time.time() - t:.0f} s")
po, pn = rom.predict(Xt), new.predict(Xt)
M = rom.mask
print(f"\n{'':30s} settled test cases ({st.sum()}): now -> trained on settled only   | all 77: now -> settled-only")
for k in K:
    y = ct[k].to_numpy()
    r2 = lambda p, m: 1 - ((p[m] - y[m]) ** 2).mean() / y[m].var()           # noqa: E731
    print(f"{k:30s} R2 {r2(po['kpis'][k], st):6.2f} -> {r2(pn['kpis'][k], st):5.2f}                         | {r2(po['kpis'][k], st | ~st):5.2f} -> {r2(pn['kpis'][k], st | ~st):5.2f}")
for f in FL:
    e = lambda p, m: np.sqrt(((p["fields"][f][m][:, M] - Ft[f][m][:, M]) ** 2).mean())   # noqa: E731
    print(f"{f:30s} RMSE {e(po, st):6.3g} -> {e(pn, st):5.3g}                        | {e(po, st | ~st):5.3g} -> {e(pn, st | ~st):5.3g}")

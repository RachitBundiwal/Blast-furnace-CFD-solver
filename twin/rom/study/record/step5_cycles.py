"""Is the pressure drop still moving when a case stops? dP trace of each case's final closure pass (run.log, every 25 it).
args: runs dir, rom dir, out csv"""
import os, sys, json, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore"); sys.path.insert(0, sys.argv[2])
from rom import ROM
from train import load
rows = []
for d in sorted(os.listdir(sys.argv[1])):
    tr = []
    for ln in open(os.path.join(sys.argv[1], d, "run.log"), encoding="utf-8", errors="replace"):
        if '"simulation_initialised"' in ln: tr = []                        # keep only the final pass
        elif '"message":"iteration"' in ln:
            try: j = json.loads(ln); tr.append((j["it"], j["dP_bar"], j["T_floor_liq_C"]))
            except Exception: pass
    if len(tr) < 20: continue
    it, dp, tf = np.array(tr).T
    w = it >= it[-1] - 2000                                                 # the last 2000 iterations
    rows.append(dict(case_id=int(d[5:]), it_final=it[-1], dP_final=dp[-1], dP_mean_last=dp[w].mean(), dP_range_last=np.ptp(dp[w]),
                     Tfloor_range_last=np.ptp(tf[w])))
r = pd.DataFrame(rows); r.to_csv(sys.argv[3], index=False)
rom = ROM.load(os.path.join(sys.argv[2], "model.pkl")); ct, _, _ = load(test=True)
t = ct[["case_id", "out_pressure_drop_bar"]].merge(r, how="left")
t["err"] = rom.predict(ct[rom.inputs].to_numpy(float))["kpis"]["out_pressure_drop_bar"] - t.out_pressure_drop_bar
print(f"dataset dP == last logged dP: {np.allclose(t.out_pressure_drop_bar, t.dP_final, atol=0.02)}")
print(f"dP range over the last 2000 iterations (77 test cases): median {t.dP_range_last.median():.3f} bar, 90 % {t.dP_range_last.quantile(0.9):.3f}, "
      f"max {t.dP_range_last.max():.2f}  (GP dP error: rms {np.sqrt((t.err ** 2).mean()):.3f} bar)")
q = t.dP_range_last > t.dP_range_last.quantile(0.8)
print(f"GP dP error rms: in the 20 % of cases still moving most {np.sqrt((t.err[q] ** 2).mean()):.3f} bar, in the rest {np.sqrt((t.err[~q] ** 2).mean()):.3f} bar")
print("biggest GP misses:\n" + t.reindex(t.err.abs().sort_values(ascending=False).index)[["case_id", "out_pressure_drop_bar", "err", "dP_range_last", "it_final"]].head(6).round(3).to_string(index=False))

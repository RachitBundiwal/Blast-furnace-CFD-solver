"""If the closure's random hot-metal target is what the model is missing, giving it to the GP as one more input should
lift the hot-metal numbers and leave the others alone. Same GP code, same train / test cases;
the target is cases.csv's hm_target_C (merge.py). args: rom dir, model.pkl"""
import sys, warnings, ctypes, numpy as np
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from rom import ROM, fit_gp, gp_predict
from train import load
rom = ROM.load(sys.argv[2])
c, _, _ = load(); ct, _, _ = load(test=True)
c, ct = c.assign(target=c.hm_target_C), ct.assign(target=ct.hm_target_C)
assert c.target.notna().all() and ct.target.notna().all()
A, At = rom.scale(c[rom.inputs].to_numpy(float)), rom.scale(ct[rom.inputs].to_numpy(float))
lo, hi = c.target.min(), c.target.max()
A2, At2 = np.c_[A, (c.target - lo) / (hi - lo)], np.c_[At, (ct.target - lo) / (hi - lo)]
gp = rom.predict(ct[rom.inputs].to_numpy(float))
yt = ct.out_hot_metal_temperature_C.to_numpy()
print(f"HMT predicted by the drawn target alone: R2 {1 - ((ct.target - yt) ** 2).mean() / yt.var():.2f}\n")
print(f"{'':30s} test R2: {len(rom.inputs)} inputs (now)   + drawn target   | length scale of the target (short = it matters)")
for k in ["out_hot_metal_temperature_C", "out_hm_silicon_pct", "out_total_fuel_kg_tHM", "out_coke_rate_kg_tHM", "out_heat_loss_MW",
          "out_pressure_drop_bar", "out_cz_top_m", "out_top_gas_temperature_C", "out_hot_metal_t_per_day"]:
    y, yt = c[k].to_numpy(float), ct[k].to_numpy(float)
    g = fit_gp(A2, y[:, None])
    r2 = lambda p: 1 - ((p - yt) ** 2).mean() / yt.var()                    # noqa: E731
    print(f"{k:30s} {r2(gp['kpis'][k]):12.2f} {r2(gp_predict(g, At2, np.zeros(len(At2)))[0][:, 0]):16.2f}   | {g['ls'][-1]:8.2f}", flush=True)

"""Step 5 report follow-up: which test cases carry the error? per-case T-map rms and KPI misses in std units."""
import sys, warnings, numpy as np
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from rom import ROM
from train import load
rom = ROM.load(sys.argv[2]); ct, Ft, _ = load(test=True); m = rom.mask
p = rom.predict(ct[rom.inputs].to_numpy(float))
tm = np.sqrt(((p["fields"]["T_solid_C"][:, m] - Ft["T_solid_C"][:, m]) ** 2).mean(1))
K = ["out_hot_metal_temperature_C", "out_pressure_drop_bar", "out_cz_top_m", "out_cz_bottom_m", "out_hm_silicon_pct", "out_heat_loss_MW"]
z = {k: (p["kpis"][k] - ct[k].to_numpy()) / p["kpis_std"][k] for k in K}
print(f"T-map rms per case: median {np.median(tm):.0f} C, worst 5: " + ", ".join(f"{ct.case_id[i]} {tm[i]:.0f}" for i in np.argsort(-tm)[:5]))
for k in K:
    e = p["kpis"][k] - ct[k].to_numpy(); i = np.argmax(np.abs(z[k]))
    print(f"{k:28s} rmse {np.sqrt((e**2).mean()):.4g} | without worst case {ct.case_id[i]} ({z[k][i]:+.1f} std): {np.sqrt((np.delete(e, i)**2).mean()):.4g} | |z|>3: {list(ct.case_id[np.abs(z[k]) > 3])}")
for cid in (0, 455):
    i = int(np.flatnonzero(ct.case_id == cid)[0])
    print(f"case {cid}: T-map rms {tm[i]:.0f} C (rank {int((tm > tm[i]).sum()) + 1} of {len(tm)}), " + ", ".join(f"{k[4:]} {z[k][i]:+.1f} std" for k in K))

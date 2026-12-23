"""Step 1 (data): what the merged dataset holds, which cases are dropped and where, the split, one case."""
import os, sys
import numpy as np, pandas as pd

D = sys.argv[1]
c = pd.read_csv(os.path.join(D, "cases.csv"))
f = np.load(os.path.join(D, "fields.npz"))
maps, m = [k for k in f.files if k not in ("r", "z", "mask", "case_id")], f["mask"]
X = [k for k in c if k.startswith(("in_", "cal_")) and c[k].nunique() > 1]           # what varies = ROM inputs
K = [k for k in c if k.startswith("out_")]
print(f"cases.csv : {len(c)} cases x {c.shape[1]} columns: {len(X)} varying inputs, {len(K)} out_ plant numbers")
print(f"fields.npz: {len(maps)} maps of shape {f[maps[0]].shape} (cases, nz, nr); {m.sum()} of {m.size} cells inside the furnace")
print(f"            per case: {len(maps)} x {m.sum()} = {len(maps) * m.sum():,} numbers from {len(X)} inputs\n")

ok = (c.converged == 1) & (c.out_energy_transient_pct <= 3)
print(f"usable {ok.sum()}, dropped {(~ok).sum()} (not converged {int((c.converged == 0).sum())}, "
      f"converged but energy transient > 3 %: {int(((c.converged == 1) & (c.out_energy_transient_pct > 3)).sum())})")
mv = c.reindex(columns=["dP_drift_bar", "floor_drift_K"]).fillna(0).eval("dP_drift_bar > 0.05 or floor_drift_K > 20")   # as train.load
print(f"  of the usable, still moving at the stop (dP > 0.05 bar or floor liquid > 20 K in the last 2000 it): {int((ok & mv).sum())}")
print(f"  iterations: dropped median {c.iterations[~ok].median():.0f} (max {c.iterations[~ok].max()}), usable median {c.iterations[ok].median():.0f}")
s = (c[X] - c[X].min()) / (c[X].max() - c[X].min())                                   # 0..1 position in each range
gap = (s[~ok].mean() - s[ok].mean()).sort_values(key=abs, ascending=False)
print("  inputs where dropped and usable cases differ most (mean position in range, 0 = low end, 1 = high end):")
for k in gap.index[:4]:
    rate = (~ok).groupby(pd.qcut(c[k], 4, labels=False)).mean()
    print(f"    {k:28s} dropped {s[k][~ok].mean():.2f}  usable {s[k][ok].mean():.2f}   failure rate per quarter, low->high: "
          + "  ".join(f"{x:.0%}" for x in rate))

t = c.case_id % 5 == 0
print(f"\nsplit (case_id % 5 == 0 -> test): train {int((ok & ~mv & ~t).sum())}, test {int((ok & ~mv & t).sum())} (settled)")

k = 1
r, n = c[c.case_id == k].iloc[0], int(np.flatnonzero(f["case_id"] == k)[0])
print(f"\ncase_{k:04d} (train, converged {int(r.converged)}, {int(r.iterations)} iterations)")
for g, keys in [("operating inputs", [x for x in X if x.startswith("in_")]), ("calibration", [x for x in X if x.startswith("cal_")])]:
    print(f"  {g}: " + ", ".join(f"{x.split('_', 1)[1]} {r[x]:.4g}" for x in keys))
P = ["out_hot_metal_temperature_C", "out_hm_silicon_pct", "out_hot_metal_t_per_day", "out_coke_rate_kg_tHM", "out_total_fuel_kg_tHM",
     "out_pressure_drop_bar", "out_top_gas_temperature_C", "out_eta_CO_pct", "out_raft_C", "out_cz_top_m", "out_cz_bottom_m", "out_heat_loss_MW"]
print("  plant numbers: " + ", ".join(f"{p[4:]} {r[p]:.4g}" for p in P))
print("  maps, min..max inside the furnace: " + ", ".join(f"{q} {np.nanmin(f[q][n][m]):.3g}..{np.nanmax(f[q][n][m]):.3g}" for q in maps))

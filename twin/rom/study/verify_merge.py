"""New fields.npz vs an older backup: shared cases identical? new maps sane? args: new fields.npz, old fields.npz, cases.csv"""
import sys, numpy as np, pandas as pd
new, old = np.load(sys.argv[1]), np.load(sys.argv[2])
cases = pd.read_csv(sys.argv[3])
print("r, z, mask identical:", all(np.array_equal(new[k], old[k]) for k in ("r", "z", "mask")))
pos = {k: n for n, k in enumerate(new["case_id"])}
idx = [pos[k] for k in old["case_id"]]
same = [k for k in old.files if old[k].ndim == 3 and np.array_equal(new[k][idx], old[k], equal_nan=True)]
print(f"shared cases {len(idx)}: {len(same)} of {sum(old[k].ndim == 3 for k in old.files)} old maps bit-identical")
print("cases.csv rows match npz order:", (cases.case_id.to_numpy() == new["case_id"]).all())
m = new["mask"]
print(f"\n{'map':14s} {'min':>10s} {'p50':>10s} {'max':>10s}  NaN only outside furnace")
for k in [k for k in new.files if new[k].ndim == 3 and k not in old.files]:
    a = new[k][:, m]
    print(f"{k:14s} {np.nanmin(a):10.4g} {np.nanmedian(a):10.4g} {np.nanmax(a):10.4g}  "
          f"{bool(np.isfinite(a).all() and np.isnan(new[k][:, ~m]).all())}")
ok = (cases.converged == 1) & (cases.out_energy_transient_pct <= 3)
print(f"\nmaps {sum(new[k].ndim == 3 for k in new.files)} | cases {len(cases)} | converged {int(cases.converged.sum())} | usable {int(ok.sum())}")

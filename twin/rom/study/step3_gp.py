"""Step 3: how well the GPs predict the POD weights on the test cases, the error budget, what they learned.
args: rom dir, model, [older model to compare with; default the same model]"""
import sys, warnings, numpy as np
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from rom import ROM, gp_predict, explained
from train import load
new, old = ROM.load(sys.argv[2]), ROM.load(sys.argv[-1])
ct, Ft, d = load(test=True)
rms = lambda a: np.sqrt(np.mean(a ** 2))                                              # noqa: E731
def parts(rom, k):
    """True and GP-predicted POD weights of the test cases, and the patterns (rows, physical units)."""
    f, A = rom.fm[k], rom.scale(ct[rom.inputs].to_numpy(float))
    P = f["PhiT"].astype(float); s2 = (P[0] ** 2).sum()
    D = Ft[k][:, rom.mask] - f["mean"]
    Cp = np.zeros((len(A), len(P)))
    for g, gp in f["gps"]: Cp[:, g] = gp_predict(gp, A, explained(rom.vg, A))[0]
    return D, D @ P.T / s2, Cp, P
print(f"same inputs in both models: {new.inputs == old.inputs}; {len(new.inputs)} inputs")
print(f"\n{'map':10s} {'avg only':>9s} {'old model':>9s} {'new model':>9s} = sqrt({'GP part':>8s}^2 + {'POD floor':>9s}^2) | test R2 of weights 1..8")
pn, po = new.predict(ct[new.inputs].to_numpy(float)), old.predict(ct[old.inputs].to_numpy(float))
for k in ("T_solid_C", "T_gas_C", "P_bar", "x_CO", "softening"):
    D, Ct, Cp, P = parts(new, k)
    r2 = 1 - ((Ct - Cp) ** 2).sum(0) / ((Ct - Ct.mean(0)) ** 2).sum(0)
    y = Ft[k][:, new.mask]
    print(f"{k:10s} {rms(D):9.4g} {rms(po['fields'][k][:, old.mask] - y) if k in old.fm else np.nan:9.4g} "
          f"{rms(pn['fields'][k][:, new.mask] - y):9.4g} = sqrt({rms((Cp - Ct) @ P):8.4g}^2 + {rms(D - Ct @ P):9.4g}^2) | "
          + " ".join(f"{v:.2f}" for v in r2[:8]))
print(f"\n{'KPI':30s} {'test std':>9s} | {'RMSE old':>9s} {'R2 old':>7s} | {'RMSE new':>9s} {'R2 new':>7s} | noise share | top inputs (length scale)")
for k in new.kpis:
    y = ct[k].to_numpy(); g = new.km[k]
    e = {n: p["kpis"][k] - y for n, p in (("old", po), ("new", pn)) if k in p["kpis"]}
    r2 = {n: 1 - (v ** 2).sum() / ((y - y.mean()) ** 2).sum() for n, v in e.items()}
    top = np.argsort(g["ls"])[:3]
    print(f"{k:30s} {y.std():9.4g} | {rms(e['old']):9.4g} {r2['old']:7.3f} | {rms(e['new']):9.4g} {r2['new']:7.3f} | "
          f"{100 * g['noise'] / (g['amp'] + g['noise']):10.1f}% | " + ", ".join(f"{new.inputs[i][3:]} {g['ls'][i]:.2g}" for i in top))
for k in ("T_solid_C", "P_bar"):
    for j, (grp, g) in enumerate(new.fm[k]["gps"]):
        top = np.argsort(g["ls"])[:5]
        print(f"{k} patterns {grp[0] + 1}-{grp[-1] + 1}: noise share {100 * g['noise'] / (g['amp'] + g['noise']):.1f}%, "
              f"shortest length scales: " + ", ".join(f"{new.inputs[i].split('_', 1)[1]} {g['ls'][i]:.2g}" for i in top)
              + f" | longest: {new.inputs[np.argmax(g['ls'])].split('_', 1)[1]} {g['ls'].max():.3g}")

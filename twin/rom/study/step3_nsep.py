"""Do patterns 2-5 predict better with their own GP than with the shared tail GP? (test cases)"""
import sys, time, warnings, numpy as np
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from rom import ROM, fit_gp, gp_predict, explained
from train import load
rom = ROM.load(sys.argv[2]); c, F, _ = load(); ct, Ft, _ = load(test=True)
A, At = rom.scale(c[rom.inputs].to_numpy(float)), rom.scale(ct[rom.inputs].to_numpy(float))
q, m, rms = explained(rom.vg, At), rom.mask, lambda a: np.sqrt(np.mean(a ** 2))
out = {}
for k, sep in (("T_solid_C", [1, 2, 3, 4]), ("P_bar", [1, 2])):
    f = rom.fm[k]; P = f["PhiT"].astype(float); s2 = (P[0] ** 2).sum()
    C, Ct = [(G[k][:, m] - f["mean"]) @ P.T / s2 for G in (F, Ft)]
    Cp = np.zeros_like(Ct)
    for g, gp in f["gps"]: Cp[:, g] = gp_predict(gp, At, q)[0]
    Cn, t = Cp.copy(), time.time()
    for j in sep:
        g = fit_gp(A, C[:, [j]]); Cn[:, j] = gp_predict(g, At, q)[0][:, 0]
        print(f"{k} pattern {j + 1}: own GP noise share {100 * g['noise'] / (g['amp'] + g['noise']):.1f} %")
    r2 = lambda X: 1 - ((Ct - X) ** 2).sum(0) / ((Ct - Ct.mean(0)) ** 2).sum(0)       # noqa: E731
    floor = rms(Ft[k][:, m] - f["mean"] - Ct @ P)
    print(f"{k}: test R2 of patterns {[j + 1 for j in sep]}  shared GP {np.round(r2(Cp)[sep], 2)} -> own GP {np.round(r2(Cn)[sep], 2)}"
          f" | map error (unclipped) {np.hypot(rms((Cp - Ct) @ P), floor):.4g} -> {np.hypot(rms((Cn - Ct) @ P), floor):.4g}"
          f" | {time.time() - t:.0f} s for {len(sep)} fits\n")
    out[k] = (Ct, Cp, Cn)
np.savez(sys.argv[3], **{f"{k}_{n}": v for k, t in out.items() for n, v in zip(("true", "shared", "own"), t)})

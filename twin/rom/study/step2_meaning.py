"""What does each leading T_solid mode follow? And in_cz: own POD vs derived from the softening POD."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from train import load, choose_inputs
c, F, d = load(); ct, Ft, _ = load(test=True); m = d["mask"]
ins = choose_inputs(c)
kp = ["out_total_fuel_kg_tHM", "out_coke_rate_kg_tHM", "out_hot_metal_t_per_day", "out_raft_C", "out_cz_top_m",
      "out_cz_bottom_m", "out_top_gas_temperature_C", "out_heat_loss_MW", "out_hot_metal_temperature_C", "out_eta_CO_pct"]
def pod(k):
    X = F[k][:, m].astype(float); mean, sc = X.mean(0), X.std()
    U, s, Vt = np.linalg.svd((X - mean) / sc, full_matrices=False); return mean, sc, U * s, Vt, s
mean, sc, C, Vt, s = pod("T_solid_C")
for q in range(5):
    r = {k: np.corrcoef(C[:, q], c[k])[0, 1] for k in ins + kp}
    top = sorted(r, key=lambda k: -abs(r[k]))[:4]
    print(f"mode {q + 1} ({100 * s[q] ** 2 / (s ** 2).sum():.1f} %, typical swing {C[:, q].std() * sc * np.abs(Vt[q]).max():.0f} C at its peak cell):",
          ", ".join(f"{k} {r[k]:+.2f}" for k in top))
# in_cz: own POD (20 modes, threshold 0.5) vs (softening POD, 20 modes) then the solver's rule 0.05 < s < 0.995
truth = Ft["in_cz"][:, m] > 0.5
for k, rule in (("in_cz", lambda v: v > 0.5), ("softening", lambda v: (v > 0.05) & (v < 0.995))):
    mu, sk, _, V, _ = pod(k); D = (Ft[k][:, m] - mu) / sk
    rec = (D @ V[:20].T @ V[:20]) * sk + mu
    wrong = rule(rec) != truth
    print(f"in_cz from {k:9s} POD (20 modes): {100 * wrong.mean():.2f} % of cells wrong, "
          f"{100 * (wrong & truth).sum() / truth.sum():.1f} % of true CZ cells missed")
print(f"CZ cells per case: {truth.sum(1).mean():.0f} of {m.sum()}")

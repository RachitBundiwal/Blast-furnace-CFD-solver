"""Step 2 teaching run: the POD of rom.fit_field alone (no GP), train split; test split only to measure."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1])
from train import load
c, F, d = load()
ct, Ft, _ = load(test=True)
m = d["mask"]
print(f"\n{'map':14s} {'case-to-case std':>16s} {'99%':>4s} {'99.5%':>5s} {'99.9%':>5s} {'kept@20':>7s} | test RMSE: mean map only, 5, 10, 20, 40, 80 modes")
for k in F:
    X, Xt = F[k][:, m].astype(float), Ft[k][:, m].astype(float)
    mean, scale = X.mean(0), X.std()
    U, s, Vt = np.linalg.svd((X - mean) / scale, full_matrices=False)
    e = np.cumsum(s ** 2) / (s ** 2).sum()
    n = lambda f: int(np.searchsorted(e, f) + 1)                                    # noqa: E731
    D = (Xt - mean) / scale
    err = [np.sqrt(((D - D @ Vt[:q].T @ Vt[:q]) ** 2).mean()) * scale for q in (0, 5, 10, 20, 40, 80)]
    print(f"{k:14s} {np.sqrt(((X - mean) ** 2).mean()):16.4g} {n(.99):4d} {n(.995):5d} {n(.999):5d} {100 * e[19]:6.2f}% | "
          + "  ".join(f"{v:.3g}" for v in err))

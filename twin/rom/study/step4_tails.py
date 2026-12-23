"""Are the too-narrow KPIs (fuel, heat loss, dP) a calibration problem or a few outlier cases?
Typical-case width = median |z| / 0.674 (Gaussian median), versus the rms one, on training leave-one-out and on test.
args: rom dir, model (old cal), out npz"""
import sys, warnings, ctypes, numpy as np
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from rom import ROM, kernel
from train import load
rom = ROM.load(sys.argv[2]).recal()
ct, _, _ = load(test=True); c, _, _ = load()
X = ct[rom.inputs].to_numpy(float); p = rom.predict(X)
vg = rom.vg; q = 1 - (1 / np.diag(vg["Kinv"]) - vg["noise"]) / vg["amp"]
print(f"\n{'KPI':30s} | train leave-one-out: rms-width typical-width | test: rms-width typical-width  outside 2 std | biggest test misses (case: error in stds)")
out = {}
for k, g in rom.km.items():
    loo = g["alpha"][:, 0] / np.diag(np.linalg.inv(kernel(g, g["Xs"] * g["ls"]) + (g["noise"] + 1e-8) * np.eye(len(q))))
    zt = loo / (np.sqrt(g["amp"] * (1 - q) + g["noise"]) * g["cal"][0])                 # training cases, each left out
    ze = (p["kpis"][k] - ct[k].to_numpy()) / p["kpis_std"][k]                            # test cases
    w = lambda z: (1 / np.sqrt((z ** 2).mean()), 0.674 / np.median(np.abs(z)))           # noqa: E731
    big = np.argsort(-np.abs(ze))[:3]
    print(f"{k:30s} |                 {w(zt)[0]:5.2f}  {w(zt)[1]:5.2f}          |       {w(ze)[0]:5.2f}  {w(ze)[1]:5.2f}  {(np.abs(ze) > 2).sum():3d} of {len(ze)} | "
          + ", ".join(f"{ct.case_id[i]}: {ze[i]:+.1f}" for i in big))
    out[k] = ze
print("\ntraining cases with |z| > 4 (leave-one-out), by KPI:")
for k, g in rom.km.items():
    loo = g["alpha"][:, 0] / np.diag(np.linalg.inv(kernel(g, g["Xs"] * g["ls"]) + (g["noise"] + 1e-8) * np.eye(len(q))))
    zt = loo / (np.sqrt(g["amp"] * (1 - q) + g["noise"]) * g["cal"][0])
    ix = np.nonzero(np.abs(zt) > 4)[0]
    if len(ix): print(f"  {k:30s}", ", ".join(f"{c.case_id[i]}: {zt[i]:+.1f}" for i in ix))
np.savez(sys.argv[3], case_id=ct.case_id.to_numpy(), **out)

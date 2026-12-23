"""Check ROM.recal before applying it: same cal as the tested recal(), idempotent, predicted values unchanged;
coverage and width ratio old vs new for all 22 maps and 17 KPIs (77 test cases); smoke test of the fit path.
args: rom dir, model to check, out npz"""
import sys, copy, time, warnings, ctypes, numpy as np
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from rom import ROM, kernel
from train import load, choose_inputs, KPIS

def recal_ref(rom):                       # the function tested last night (step4_errbars.py)
    r, vg = copy.deepcopy(rom), rom.vg
    qloo = 1 - (1 / np.diag(vg["Kinv"]) - vg["noise"]) / vg["amp"]
    def fix(g):
        Kinv = np.linalg.inv(kernel(g, g["Xs"] * g["ls"]) + (g["noise"] + 1e-8) * np.eye(len(g["Xs"])))
        g["cal"] = np.sqrt(((g["alpha"] / np.diag(Kinv)[:, None] / np.sqrt(g["amp"] * (1 - qloo) + g["noise"])[:, None]) ** 2).mean(0))
    for f in r.fm.values():
        for _, g in f["gps"]: fix(g)
    for g in r.km.values(): fix(g)
    return r

def gps(r): return [g for f in r.fm.values() for _, g in f["gps"]] + list(r.km.values())
old = ROM.load(sys.argv[2]); t = time.time(); new = ROM.load(sys.argv[2]).recal(); print(f"recal took {time.time() - t:.2f} s")
print("cal vs tested recal(): max rel diff", max(np.abs(a["cal"] / b["cal"] - 1).max() for a, b in zip(gps(new), gps(recal_ref(old)))))
print("idempotent: max rel diff", max(np.abs(a["cal"] / b["cal"] - 1).max() for a, b in zip(gps(copy.deepcopy(new).recal()), gps(new))))
same = all(np.array_equal(a[k], b[k]) for a, b in zip(gps(old), gps(new)) for k in a if k != "cal")
print("everything except cal unchanged:", same)

ct, Ft, _ = load(test=True)
X = ct[old.inputs].to_numpy(float)
po, pn = old.predict(X), new.predict(X)
dm = max([np.nanmax(np.abs(po["fields"][k] - pn["fields"][k])) for k in old.fields] + [np.abs(po["kpis"][k] - pn["kpis"][k]).max() for k in old.kpis])
print("predicted values old vs new: max abs diff", dm)

def score(e, s):
    """coverage inside +-2 std, width ratio = 1 / rms(error / std) (1 = honest), rms error, median std"""
    z = np.where(e == 0, 0, np.abs(e) / np.maximum(s, 1e-30))
    return (np.abs(e) <= 2 * s).mean(), 1 / np.sqrt((z ** 2).mean()), np.sqrt((e ** 2).mean()), np.median(s)
rows = []
for k in old.fields:
    e = (pn["fields"][k] - Ft[k])[:, old.mask]
    rows.append(("map", k, *score(e, po["fields_std"][k][:, old.mask]), *score(e, pn["fields_std"][k][:, old.mask])))
for k in old.kpis:
    e = pn["kpis"][k] - ct[k].to_numpy()
    rows.append(("kpi", k, *score(e, po["kpis_std"][k]), *score(e, pn["kpis_std"][k])))
print(f"\n{'':4s} {'output':32s} | inside 2 std: old  new | width ratio: old   new | real error | median std old -> new")
for kd, k, c0, w0, e0, s0, c1, w1, e1, s1 in rows:
    print(f"{kd:4s} {k:32s} |              {c0:4.2f} {c1:4.2f} |            {w0:5.2f} {w1:5.2f} | {e0:10.4g} | {s0:10.4g} -> {s1:.4g}")
for kd in ("map", "kpi"):
    r = np.array([x[2:] for x in rows if x[0] == kd], float)
    print(f"{kd}s: coverage mean {r[:, 0].mean():.3f} -> {r[:, 4].mean():.3f}, worst {r[:, 0].min():.2f} -> {r[:, 4].min():.2f}; "
          f"width ratio range {r[:, 1].min():.2f}-{r[:, 1].max():.2f} -> {r[:, 5].min():.2f}-{r[:, 5].max():.2f}")
np.savez(sys.argv[3], kind=[x[0] for x in rows], name=[x[1] for x in rows], v=np.array([x[2:] for x in rows], float))

# smoke test: the fit path now ends in recal(); 40 cases, 2 maps, 2 KPIs
c, F, d = load(); inputs = choose_inputs(c); n = 40
Xs = c[inputs].to_numpy(float)[:n]
t = time.time()
rom = ROM(inputs, np.c_[Xs.min(0), Xs.max(0)], d["r"], d["z"], d["mask"]).fit(
    Xs, {k: F[k][:n] for k in ("T_solid_C", "P_bar")}, {k: c[k].to_numpy()[:n] for k in KPIS[:2]})
p = rom.predict(X[:5])
ok = all(np.isfinite(g["cal"]).all() for g in gps(rom)) and all(np.isfinite(v[:, rom.mask]).all() for v in p["fields_std"].values())
print(f"fit smoke test ({time.time() - t:.0f} s): cal and std finite: {ok}")

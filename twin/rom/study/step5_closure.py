"""How repeatable is the solver's hot-metal temperature? Closure passes of every case, from run.log.
Pairs of consecutive converged passes with almost the same inputs (coke within 0.5 %, coal unchanged) give the
solver's own scatter: no model of the inputs can beat it.  args: runs dir, cases.csv, out csv (also writes <out>_pairs.csv)"""
import os, re, sys, json, numpy as np, pandas as pd
P = re.compile(r"closure pass (\d+): blast ([\d.e+-]+) Nm3/min, coke ([\d.e+-]+) kg/s -> hot metal ([\d.e+-]+) C "
               r"\(target ([\d.e+-]+)\).*?(NOT converged|converged) in (\d+) iterations")
COAL = re.compile(r"closure: coal ([\d.e+-]+) -> ([\d.e+-]+) kg/tHM")
rows, pairs = [], []
for d in sorted(os.listdir(sys.argv[1])):
    k, passes, coal_changed = int(d[5:]), [], False
    for ln in open(os.path.join(sys.argv[1], d, "run.log"), encoding="utf-8", errors="replace"):
        if '"line":"' not in ln: continue
        try: line = json.loads(ln)["line"]
        except Exception: line = ln
        if COAL.search(line): coal_changed = True
        m = P.search(line)
        if m:
            passes.append(dict(coke=float(m[3]), hm=float(m[4]), target=float(m[5]), conv=m[6] == "converged", coal_before=coal_changed))
            coal_changed = False
    if not passes: continue
    rows.append(dict(case_id=k, target=passes[0]["target"], passes=len(passes), hm_last=passes[-1]["hm"],
                     hm_range=max(p["hm"] for p in passes) - min(p["hm"] for p in passes)))
    for a, b in zip(passes, passes[1:]):
        if a["conv"] and b["conv"] and not b["coal_before"] and abs(b["coke"] / a["coke"] - 1) < 0.005:
            pairs.append(dict(case_id=k, dcoke_pct=100 * (b["coke"] / a["coke"] - 1), dhm=b["hm"] - a["hm"]))
r = pd.DataFrame(rows).merge(pd.read_csv(sys.argv[2])[["case_id", "converged", "out_energy_transient_pct", "out_hot_metal_temperature_C"]])
u = r[(r.converged == 1) & (r.out_energy_transient_pct <= 3)]
print(f"{len(r)} cases parsed, {len(u)} usable; dataset HMT == last pass HMT: {np.allclose(u.hm_last, u.out_hot_metal_temperature_C, atol=0.01)}")
print(f"closure passes per usable case: {u.passes.value_counts().sort_index().to_dict()}")
off = u.out_hot_metal_temperature_C - u.target
print(f"usable cases: HMT - drawn target: median |off| {off.abs().median():.1f} C, 90 % within {off.abs().quantile(0.9):.1f} C; "
      f"corr(HMT, target) {u.out_hot_metal_temperature_C.corr(u.target):.3f}; HMT std {u.out_hot_metal_temperature_C.std():.1f} C, target std {u.target.std():.1f} C")
print(f"cases whose HMT swung > 100 C between passes: {(u.hm_range > 100).sum()} of {len(u)}")
p = pd.DataFrame(pairs)
print(f"\nrepeat pairs (both passes converged, coke within 0.5 %, coal unchanged): {len(p)} from {p.case_id.nunique()} cases")
print(f"  coke change: median |{p.dcoke_pct.abs().median():.2f}| %;  HMT change: rms {np.sqrt((p.dhm ** 2).mean()):.1f} C, median |{p.dhm.abs().median():.1f}| C, "
      f"max |{p.dhm.abs().max():.0f}| C")
print(f"  -> solver repeatability per case (rms / sqrt 2): {np.sqrt((p.dhm ** 2).mean() / 2):.1f} C   (compare: the GP's HMT test error in eval_report.md)")
for t in (5, 20, 50): print(f"  pairs with |HMT change| > {t:2d} C: {(p.dhm.abs() > t).mean():.0%}")
r.to_csv(sys.argv[3], index=False)
p.to_csv(sys.argv[3][:-4] + "_pairs.csv", index=False)

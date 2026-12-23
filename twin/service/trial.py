"""Trial summary of a server.py --record file: fault detection, false flags, calibration tracking, KPI spread.

    python twin/service/server.py --speed 600 --minutes 600 --record run.jsonl
    python twin/service/trial.py run.jsonl
"""
import json, sys
import numpy as np

with open(sys.argv[1], encoding="utf-8") as f: meta, *rows = [json.loads(line) for line in f]
st = [s for s in rows if s.get("type") == "state"]
t, ids = np.array([s["t"] for s in st]) / 60, [x["id"] for x in st[0]["sensors"]]       # simulated minutes
ms = np.array([s.get("step_ms", np.nan) for s in st[1:]], float)                       # the first tick is not timed
print(f"{len(st)} ticks, t = {t[0]:g}..{t[-1]:g} min ({(t[-1] - t[0]) / 60:g} h), step median {np.nanmedian(ms):.0f} ms,"
      f" max {np.nanmax(ms):.0f} ms")
F, tr = np.array([[x["fault"] for x in s["sensors"]] for s in st]), st[-1]["truth"]     # (ticks, sensors) fault flags
fid, fat, ok = tr.get("fault_id"), tr.get("fault_at", np.inf) / 60, F.copy()
if fid in ids:
    k = ids.index(fid)
    ok[:, k] = False
    hit = np.nonzero(F[:, k] & (t >= fat))[0]
    print(f"fault: {fid} {max((s['truth'].get('fault_bias', 0) for s in st), key=abs):+.3g} from {fat:g} min: " +
          (f"flagged after {t[hit[0]] - fat:g} min, then on {F[hit[0]:, k].mean():.0%} of ticks" if len(hit) else "never flagged"))
    print(f"false flags on {fid} before the fault: {F[t < fat, k].sum()} ticks")
print(f"false flags on healthy sensors: {ok.sum()} sensor-ticks" + "".join(
    f"\n  {ids[j]}: {ok[:, j].sum()} ticks, {t[ok[:, j]][0]:g}..{t[ok[:, j]][-1]:g} min" for j in np.nonzero(ok.any(0))[0]))
print("calibration (error, std and moves as fractions of the range):")
for c in meta["cal"]:
    m, sd, x = (np.array([s[k].get(c) for s in st], float) for k in ("cal_mean", "cal_std", "truth"))
    lo, hi = meta["bounds"][c]
    j = np.argmax(abs(np.diff(m)))
    print(f"  {c:27s} truth within 2 std on {np.mean(abs(m - x) <= 2 * sd):4.0%} of ticks | end error {(m[-1] - x[-1]) / (hi - lo):+.3f},"
          f" std {sd[-1] / (hi - lo):.3f} | largest move {abs(m[j + 1] - m[j]) / (hi - lo):.3f} at {t[j + 1]:g} min")
print("KPI std, min..max (end):")
for k in meta["kpis"]:
    s = np.array([q["kpis_std"].get(k) for q in st], float)
    print(f"  {k:31s} {np.nanmin(s):8.3g} ..{np.nanmax(s):8.3g} ({s[-1]:.3g}) {meta.get('kpi_units', {}).get(k, '')}")

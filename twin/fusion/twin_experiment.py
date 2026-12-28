"""Twin experiment: the solver's TEST cases (case_id % 5 == 0) play the plant; the Twin only sees noisy sensors.
    python twin/data/merge.py
    python twin/fusion/twin_experiment.py
(a) static: estimate cal from the prior, (b) tracking: step change to another case, (c) fault: +80 K on the middle
wall TC of sensors.json.
Writes twin/fusion/experiment_report.md and twin/fusion/figs/*.png.
--rom-truth: the ROM itself plays the plant (perfect model), to separate filter behaviour from ROM error;
writes experiment_report_romtruth.md and figs/romtruth_*.png.
"""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from stub_rom import DATA, good_cases, load_rom, StubROM  # noqa: E402
from twin import Twin  # noqa: E402

DT, NS, TAP = 600.0, 36, 12                       # 10-min steps, 6 h per segment, taps every 2 h
EVAL = {"T_solid_C": "K", "T_gas_C": "K", "P_bar": "bar", "x_CO": "-"}
U_NOISE = {"in_blast_rate_Nm3_min": 0.01, "in_coke_rate_kg_s": 0.01, "in_ore_rate_kg_s": 0.01,
           "in_flux_rate_kg_s": 0.02, "in_pci_kg_tHM": 0.03, "in_moisture_g_Nm3": 0.05}   # relative
U_ABS = {"in_blast_temp_C": 5.0, "in_o2_enrich": 0.002, "in_top_pressure_Pa": 1000.0}
BIAS, T_FAULT = 80.0, 12
ROM_TRUTH = "--rom-truth" in sys.argv
FIG, TAG = os.path.join(HERE, "figs"), "romtruth_" if ROM_TRUTH else ""


def load_truth():
    c = good_cases()
    d = np.load(os.path.join(DATA, "fields.npz"))
    pos = {k: n for n, k in enumerate(d["case_id"])}
    c = c[(c.case_id % 5 == 0) & c.case_id.isin(pos)].reset_index(drop=True)
    F = {k: d[k] for k in d.files if k not in ("r", "z", "mask", "case_id")}   # each map read once: d[k] reads the whole file
    return [{"id": int(row.case_id), "row": row, "fields": {f: F[f][pos[row.case_id]] for f in F}}
            for _, row in c.iterrows()], d["mask"]


def x_true(rom, case):
    return case["row"][rom.inputs].to_numpy(float)[None]


def as_rom_truth(rom, case):
    p, row = rom.predict(x_true(rom, case)), case["row"].copy()
    for k in rom.kpis: row[k] = p["kpis"][k][0]
    return {"id": case["id"], "row": row, "fields": {f: p["fields"][f][0] for f in rom.fields}}


def fault_id(sensors):                           # the middle wall TC, as the service's plant_replay.py picks it
    wall = [s["id"] for s in sensors if s["kind"] == "wall_T"]
    assert wall, "the fault test (c) needs a wall_T sensor in sensors.json"
    return wall[len(wall) // 2]


def measure(tw, case, rng, k, bias=None):
    u = {n: v * (1 + rng.normal(0, U_NOISE[n])) if n in U_NOISE else v + rng.normal(0, U_ABS.get(n, 0.0))
         for n, v in case["row"].items() if n.startswith("in_")}
    yt = tw.observe(case["fields"], {s["kpi"]: case["row"][s["kpi"]] for s in tw.sensors if "kpi" in s})
    y = {s["id"]: v + rng.normal(0, s["sigma"]) for s, v in zip(tw.sensors, yt)
         if s["kind"] != "tap" or k % TAP == TAP - 1}
    if bias and (f := fault_id(tw.sensors)) in y: y[f] += bias
    return u, y


def rmse(st, case, mask):
    return {f: float(np.sqrt(np.mean((st["fields_mean"][f][mask] - case["fields"][f][mask]) ** 2))) for f in EVAL}


def run(rom, cases, mask, seed=0, bias=None, n=NS):
    """Feed the case sequence (n steps each) to a fresh Twin; return per-step records."""
    us = {**{k: v * abs(cases[0]["row"][k]) for k, v in U_NOISE.items()}, **U_ABS}
    tw = Twin(rom, os.path.join(HERE, "sensors.json"), 64, u_sigma=us, seed=seed)
    rng, rec = np.random.default_rng(seed + 1), []
    prior = tw.whatif(measure(tw, cases[0], rng, 0)[0])
    for seg, case in enumerate(cases):
        for k in range(n):
            u, y = measure(tw, case, rng, k, bias if (seg * n + k) >= T_FAULT else None)
            t0 = time.perf_counter()
            st = tw.step(u, y, (seg * n + k) * DT)
            rec.append({"t": st["t"], "dt": time.perf_counter() - t0, "case": case, "err": rmse(st, case, mask),
                        "mean": np.array([st["cal_mean"][c] for c in tw.cal]),
                        "std": np.array([st["cal_std"][c] for c in tw.cal]),
                        "true": case["row"][tw.cal].to_numpy(float), "sensors": st["sensors"],
                        "state": st if (seg, k) == (len(cases) - 1, n - 1) else None})   # full maps: last step only
    return tw, prior, rec


def oracle(rom, case, mask):
    p = rom.predict(x_true(rom, case))
    return {f: float(np.sqrt(np.nanmean((p["fields"][f][0][mask] - case["fields"][f][mask]) ** 2))) for f in EVAL}


def sensitivity(rom, tw, x0):
    """|d sensor| / sqrt(R) when one cal parameter moves across its whole range, at the mid point."""
    out = []
    for i, c in enumerate(tw.cal):
        X = np.repeat(x0[None], 2, 0)
        X[:, rom.inputs.index(c)] = tw.lo[i], tw.hi[i]
        p = rom.predict(X)
        h, s = tw.observe(p["fields"], p["kpis"]), tw.observe(p["fields_std"], p["kpis_std"]).mean(0)
        out.append(abs(h[1] - h[0]) / np.sqrt(tw.sig ** 2 + s ** 2))
    return np.array(out)


def plot_cal(tw, rec, path, title):
    t = np.array([r["t"] for r in rec]) / 3600
    m, s, tr = (np.array([r[k] for r in rec]) for k in ("mean", "std", "true"))
    fig, ax = plt.subplots(1, len(tw.cal), figsize=(18, 3.2), squeeze=False)
    ax = ax[0]                                                                  # a row of axes, also for one parameter
    for i, c in enumerate(tw.cal):
        ax[i].fill_between(t, m[:, i] - 2 * s[:, i], m[:, i] + 2 * s[:, i], color="C0", alpha=0.25, label="±2σ")
        ax[i].plot(t, m[:, i], "C0", label="estimate")
        ax[i].plot(t, tr[:, i], "k--", label="truth")
        ax[i].set(title=c[4:], xlabel="t [h]", ylim=(tw.lo[i], tw.hi[i]))
    ax[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]) + "\n"


def main():
    os.makedirs(FIG, exist_ok=True)
    rom = load_rom()
    fault_id(Twin(rom, os.path.join(HERE, "sensors.json")).sensors)   # fail fast, not after (a) and (b)
    cases, mask = load_truth()
    if not cases: return print("no test cases yet")
    if ROM_TRUTH: cases = [as_rom_truth(rom, c) for c in cases]
    print(f"{len(cases)} test cases, ROM = {type(rom).__name__}")
    rep = [f"# Twin experiment report\n\nROM: `{type(rom).__name__}`"
           f"{' (STAND-IN ridge model, not the real ROM)' if isinstance(rom, StubROM) else ''}; "
           f"{len(cases)} test cases{' with ROM output as truth (perfect-model check)' if ROM_TRUTH else ''} (case_id % 5 == 0, converged, energy transient <= 3 %, settled): "
           f"{', '.join(str(c['id']) for c in cases)}. Ensemble 64, step {DT / 60:.0f} min, {NS} steps "
           f"({NS * DT / 3600:.0f} h) per segment, tap samples every {TAP * DT / 3600:.0f} h, "
           f"operating inputs measured with noise.\n"]
    lo, hi = np.asarray(rom.bounds, float).T
    out = [c["id"] for c in cases if np.any((x_true(rom, c)[0] < lo) | (x_true(rom, c)[0] > hi))]
    rep.append(f"Test cases with an input outside the ROM's training box (the ROM extrapolates there): "
               f"{len(out)} {out if out else ''}. ROM inputs: {', '.join(rom.inputs)}.\n")

    # (a) static
    S = [run(rom, [c], mask, seed=n) for n, c in enumerate(cases)]
    tw = S[0][0]
    rng_ = tw.hi - tw.lo
    e0 = np.array([abs(r[2][0]["mean"] - r[2][0]["true"]) for r in S]) / rng_          # after first update
    prior_err = np.array([abs((tw.lo + tw.hi) / 2 - r[2][0]["true"]) for r in S]) / rng_
    eN = np.array([abs(r[2][-1]["mean"] - r[2][-1]["true"]) for r in S]) / rng_
    sN = np.array([r[2][-1]["std"] for r in S]) / rng_
    cover = np.mean(eN <= 2 * sN, 0)
    shrink = sN.mean(0) / (0.9 / np.sqrt(12))                                           # vs prior std
    rep.append("## (a) Static: one test case held for 6 h, filter started from the prior\n\n"
               "Calibration error |estimate - truth| as a fraction of the parameter range (mean over cases); "
               "a uniform-guess baseline would be ~0.25-0.33.\n\n")
    rep.append(table(["parameter", "prior (mid-range)", "after 1 step", "after 6 h", "posterior σ / prior σ",
                      "truth within ±2σ"],
                     [[c[4:], f"{prior_err[:, i].mean():.3f}", f"{e0[:, i].mean():.3f}", f"{eN[:, i].mean():.3f}",
                       f"{shrink[i]:.2f}", f"{cover[i] * 100:.0f} %"] for i, c in enumerate(tw.cal)]))
    pe = {f: np.mean([rmse(r[1], r[2][0]["case"], mask)[f] for r in S]) for f in EVAL}
    fe = {f: np.mean([r[2][-1]["err"][f] for r in S]) for f in EVAL}
    oe = {f: np.mean([oracle(rom, c, mask)[f] for c in cases]) for f in EVAL}
    rep.append("\nField RMSE vs the solver over all active cells (mean over cases). 'ROM at true cal' is the "
               "floor the filter can reach with this ROM.\n\n")
    rep.append(table(["field", "prior (ROM, mid-range cal)", "fused (6 h)", "ROM at true cal", "reduction"],
                     [[f"{f} [{u}]", f"{pe[f]:.4g}", f"{fe[f]:.4g}", f"{oe[f]:.4g}",
                       f"{(1 - fe[f] / pe[f]) * 100:.0f} %"] for f, u in EVAL.items()]))
    dts = np.concatenate([[x["dt"] for x in r[2]] for r in S])
    rep.append(f"\nstep() time, n_ens = 64: median {np.median(dts) * 1e3:.0f} ms, max {dts.max() * 1e3:.0f} ms.\n")
    best = int(np.argmax([sum(prior_err[i]) for i in range(len(S))]))               # hardest start = clearest plot
    plot_cal(tw, S[best][2], os.path.join(FIG, TAG + "static_cal.png"), f"(a) static, test case {cases[best]['id']}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    for k, f in enumerate(("T_solid_C", "P_bar")):
        for r in S: ax[k].plot([x["t"] / 3600 for x in r[2]], [x["err"][f] for x in r[2]], "C0", alpha=0.3, lw=0.8)
        ax[k].axhline(pe[f], color="C3", ls="--", label="prior (mean)")
        ax[k].axhline(oe[f], color="k", ls=":", label="ROM at true cal (mean)")
        ax[k].set(title=f"{f} RMSE vs solver", xlabel="t [h]", ylabel=EVAL[f])
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, TAG + "static_field_error.png"), dpi=110)
    plt.close(fig)
    c, st, pr = cases[best], S[best][2][-1]["state"], S[best][1]
    tru = c["fields"]["T_solid_C"]
    R, Z = np.meshgrid(rom.r, rom.z)
    fig, ax = plt.subplots(1, 4, figsize=(9, 6))
    for a, (lab, F) in zip(ax, [("solver truth", tru), ("prior", pr["fields_mean"]["T_solid_C"]),
                                ("fused", st["fields_mean"]["T_solid_C"])]):
        im = a.pcolormesh(R, Z, F, vmin=np.nanmin(tru), vmax=np.nanmax(tru), cmap="inferno")
        a.set(title=f"T_solid {lab}", xlabel="r [m]", aspect="equal")
    plt.colorbar(im, ax=ax[2], label="°C")
    im = ax[3].pcolormesh(R, Z, abs(pr["fields_mean"]["T_solid_C"] - tru) - abs(st["fields_mean"]["T_solid_C"] - tru),
                          cmap="RdBu_r", vmin=-50, vmax=50)
    ax[3].set(title="|prior err| - |fused err|", xlabel="r [m]", aspect="equal")
    plt.colorbar(im, ax=ax[3], label="K (red = fused better)")
    ax[0].set_ylabel("z [m]")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, TAG + "rz_T_solid.png"), dpi=110)
    plt.close(fig)
    rep.append("\n![cal traces](figs/" + TAG + "static_cal.png)\n\n![field error](figs/" + TAG + "static_field_error.png)\n\n"
               "![r-z map](figs/" + TAG + "rz_T_solid.png)\n")

    # identifiability from the ROM's sensor sensitivities
    sens = sensitivity(rom, tw, np.array(rom.bounds, float).mean(1))
    ids, kinds = [s["id"] for s in tw.sensors], [s["kind"] for s in tw.sensors]
    snr = np.sqrt((sens ** 2).sum(1))
    rep.append("\n## Identifiability\n\nSignal-to-noise of a full-range change of each parameter: "
               "|Δ reading| / sqrt(σ_sensor² + σ_ROM²), combined over all sensors (ROM, mid-point inputs). "
               ">> 1 means the sensors can see it.\n\n")
    ks = list(dict.fromkeys(kinds))                                             # the sensor kinds, in sensors.json order
    rep.append(table(["parameter", "combined SNR", "best sensor (SNR)", "by kind: " + " / ".join(ks)],
                     [[c[4:], f"{snr[i]:.1f}", f"{ids[int(np.argmax(sens[i]))]} ({sens[i].max():.1f})",
                       " / ".join(f"{np.sqrt((sens[i][[k == kk for k in kinds]] ** 2).sum()):.1f}" for kk in ks)]
                      for i, c in enumerate(tw.cal)]))
    verdict = ["identifiable" if eN[:, i].mean() < 0.5 * prior_err[:, i].mean() and shrink[i] < 0.6 else
               "weakly identifiable" if shrink[i] < 0.85 else "not identifiable" for i in range(len(tw.cal))]
    rep.append("\nVerdict from (a): " + "; ".join(f"**{c[4:]}**: {v}" for c, v in zip(tw.cal, verdict)) + ".\n")

    # (b) tracking
    T = [run(rom, [cases[i], cases[(i + 1) % len(cases)]], mask, seed=100 + i) for i in range(len(cases))] \
        if len(cases) > 1 else []
    if T:
        mid = [abs(r[2][NS - 1]["mean"] - r[2][NS - 1]["true"]) / rng_ for r in T]
        jump = [abs(r[2][NS]["mean"] - r[2][NS]["true"]) / rng_ for r in T]
        end = [abs(r[2][-1]["mean"] - r[2][-1]["true"]) / rng_ for r in T]
        cov = np.mean([abs(r[2][-1]["mean"] - r[2][-1]["true"]) <= 2 * r[2][-1]["std"] for r in T], 0)
        rep.append("\n## (b) Tracking: step change to another test case after 6 h (inputs and cal both jump)\n\n")
        rep.append(table(["parameter", "end of case A", "first step after switch", "6 h after switch",
                          "truth within ±2σ at end"],
                         [[c[4:], f"{np.mean(mid, 0)[i]:.3f}", f"{np.mean(jump, 0)[i]:.3f}",
                           f"{np.mean(end, 0)[i]:.3f}", f"{cov[i] * 100:.0f} %"] for i, c in enumerate(tw.cal)]))
        fe2 = {f: np.mean([r[2][-1]["err"][f] for r in T]) for f in EVAL}
        fj = {f: np.mean([r[2][NS]["err"][f] for r in T]) for f in EVAL}
        rep.append("\nField RMSE, first step after the switch -> 6 h later: " +
                   ", ".join(f"{f} {fj[f]:.4g} -> {fe2[f]:.4g}" for f in EVAL) + ".\n")
        k = int(np.argmax([np.sum(abs(r[2][0]["true"] - r[2][-1]["true"]) / rng_) for r in T]))
        plot_cal(tw, T[k][2], os.path.join(FIG, TAG + "tracking_cal.png"),
                 f"(b) tracking: case {T[k][2][0]['case']['id']} -> {T[k][2][-1]['case']['id']} at t = 6 h")
        rep.append("\n![tracking](figs/" + TAG + "tracking_cal.png)\n")

    # (c) fault on one wall thermocouple, same seeds as (a)
    F = [run(rom, [c], mask, seed=n, bias=BIAS) for n, c in enumerate(cases)]
    fi = ids.index(fault_id(tw.sensors))
    first = [next((x["t"] for x in r[2] if x["sensors"][fi]["fault"]), None) for r in F]
    false = [sum(any(s["fault"] for j, s in enumerate(x["sensors"]) if j != fi) for x in r[2]) for r in F]
    false0 = [sum(any(s["fault"] for s in x["sensors"]) for x in r[2]) for r in S]
    dcal = np.array([abs(f[2][-1]["mean"] - s[2][-1]["mean"]) / s[2][-1]["std"] for f, s in zip(F, S)])
    efault = np.array([abs(r[2][-1]["mean"] - r[2][-1]["true"]) for r in F]) / rng_
    det = [(t - T_FAULT * DT) / 60 for t in first if t is not None]
    rep.append(f"\n## (c) Fault: +{BIAS:.0f} K bias on {ids[fi]} from t = {T_FAULT * DT / 3600:.0f} h\n\n"
               f"- flagged in {len(det)} / {len(F)} cases; detection delay "
               f"{(f'median {np.median(det):.0f} min, max {max(det):.0f} min' if det else 'n/a')}\n"
               f"- steps with any other sensor flagged: {np.mean(false):.1f} per 36-step run "
               f"(fault-free runs: {np.mean(false0):.1f})\n"
               f"- final cal estimate, faulty run vs fault-free run (same noise): mean shift "
               f"{dcal.mean():.2f} posterior σ (max {dcal.max():.2f}); final cal error "
               f"{efault.mean():.3f} vs {eN.mean():.3f} of range without the fault\n")
    r = F[best][2]
    t = np.array([x["t"] for x in r]) / 3600
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(t, [x["sensors"][fi]["z_score"] for x in r], "C3", label=ids[fi])
    for j in range(len(ids)):
        if kinds[j] == "wall_T" and j != fi:
            ax[0].plot(t, [x["sensors"][j]["z_score"] for x in r], "C0", alpha=0.3, lw=0.8)
    ax[0].axhline(4, color="k", ls=":")
    ax[0].axvline(T_FAULT * DT / 3600, color="k", lw=0.5)
    fl = [x["t"] / 3600 for x in r if x["sensors"][fi]["fault"]]
    if fl: ax[0].axvspan(min(fl), t[-1], color="C3", alpha=0.1, label="flagged")
    ax[0].set(title="innovation z-score (other wall TCs blue)", xlabel="t [h]")
    ax[0].legend(fontsize=8)
    i = int(np.argmax(dcal[best]))                               # the calibration parameter the fault moved most
    for lab, rr, col in (("with fault", r, "C3"), ("fault-free", S[best][2], "C0")):
        ax[1].plot(t, [x["mean"][i] for x in rr], col, label=lab)
    ax[1].axhline(r[0]["true"][i], color="k", ls="--", label="truth")
    ax[1].set(title=f"{tw.cal[i][4:]} estimate (moved most by the fault)", xlabel="t [h]")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, TAG + "fault.png"), dpi=110)
    plt.close(fig)
    rep.append("\n![fault](figs/" + TAG + "fault.png)\n")
    with open(os.path.join(HERE, f"experiment_report{'_romtruth' if ROM_TRUTH else ''}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rep) + NOTES)
    print("report written")


NOTES = """
## Notes and limitations

- The plant is the solver, not the ROM, so ROM error is part of the test. ROM error is a fixed bias at a
  given operating point, not noise, so the filter can converge to the cal that best fits the ROM rather than
  the true cal. Two settings limit this: `rom_inflate` (default 2, multiplies the ROM's std, honest per case
  but a bias shared by neighbouring sensors; 1, 1.5 and 2 give the same maps, 2 the most honest calibration
  band) and `tau_rom` (default 1 h, counts the model error once per hour, not
  once per step). The ±2σ coverage columns show how well the band is calibrated. Run with `--rom-truth`
  to see how the filter does with a perfect model.
- Two fault tests are reported through the same flag. The jump test catches a sudden sensor bias (the
  +80 K case) at sensor-noise level. The innovation-z test also flags sensors that the ROM persistently
  cannot explain (model mismatch, not a broken sensor). Excluding them protects the estimate; the
  operator should treat such a flag as "model and sensor disagree".
- The filter is steady-state: each step compares the sensors with the ROM's steady state at the current
  inputs. The real furnace lags its inputs by hours (solid residence time ~6-8 h), so the twin averages
  the measured inputs over `tau_u` (default 1 h); this also keeps input noise from shaking the forecast
  (and the fault tests), but the twin lags a sudden change: the first steps after the instant switch in
  (b) are worse than without averaging. The response time only has to be right within a factor of 2: the
  forecast change between inputs averaged over `tau_u` / 2 and 2 `tau_u` counts as model error, and the jump
  test allows for it when the other sensors show the same lag. On plant data set `tau_u` to the furnace's
  response (an instant response, lag 0, is outside that band), or use a dynamic ROM.
- Tap samples (HMT, [Si]) are treated as current. In a plant they lag 1-2 h, which is harmless only while
  the furnace is near steady state.
- Call step() at the plant sampling interval with plant time t (e.g. once a minute), not once per
  display tick: each call counts the sensor noise as new information.
- Random-walk process noise is q = 0.15 logit units per sqrt(hour). Increase it for faster tracking and
  decrease it for smoother estimates.
"""

if __name__ == "__main__":
    main()

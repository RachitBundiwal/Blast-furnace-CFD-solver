"""Evaluate model.pkl on the TEST cases (case_id % 5 == 0) -> eval_report.md, eval_maps.png.
    python twin/rom/evaluate.py [dataset_dir] [model_path]
"""
import os, sys, time, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rom import ROM, fit_gp, gp_predict  # noqa: E402
from train import DATA, load  # noqa: E402

warnings.filterwarnings("ignore", module="sklearn.gaussian_process")


def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def field_table(rom, F, p):
    rows = ["| field | RMSE | range | RMSE % of range | max abs err | within 2 std |", "|---|---|---|---|---|---|"]
    for k in rom.fields:
        y, m, s = F[k][:, rom.mask], p["fields"][k][:, rom.mask], p["fields_std"][k][:, rom.mask]
        e, rng = np.abs(m - y), np.ptp(y)
        rows.append(f"| {k} | {np.sqrt((e ** 2).mean()):.4g} | {rng:.4g} | {100 * np.sqrt((e ** 2).mean()) / rng:.2f} "
                    f"| {e.max():.4g} | {(e <= 2 * s).mean():.2f} |")
    return rows


def kpi_table(rom, c, p):
    rows = ["| KPI | RMSE | test std | R2 | within 2 std |", "|---|---|---|---|---|"]
    for k in rom.kpis:
        y, m, s = c[k].to_numpy(), p["kpis"][k], p["kpis_std"][k]
        rows.append(f"| {k} | {np.sqrt(((m - y) ** 2).mean()):.4g} | {y.std():.4g} | {r2(y, m):.3f} "
                    f"| {(np.abs(m - y) <= 2 * s).mean():.2f} |")
    return rows


def learning_curve(rom, data, ct, kpis=("out_hot_metal_temperature_C", "out_pressure_drop_bar", "out_top_gas_temperature_C",
                                         "out_hm_silicon_pct")):
    """Test R2 of single-KPI GPs trained on a growing share of the training cases (cheap proxy)."""
    c = load(data)[0]
    A, At = rom.scale(c[rom.inputs].to_numpy(float)), rom.scale(ct[rom.inputs].to_numpy(float))
    rows = ["| train cases | " + " | ".join(kpis) + " |", "|---" * (len(kpis) + 1) + "|"]
    for n in sorted({max(5, len(c) // 4), max(5, len(c) // 2), len(c)}):
        idx = np.random.default_rng(0).permutation(len(c))[:n]
        q = np.zeros(len(At))
        res = [r2(ct[k].to_numpy(), gp_predict(fit_gp(A[idx], c[k].to_numpy()[idx, None], restarts=0), At, q)[0][:, 0])
               for k in kpis if k in c]
        rows.append(f"| {n} | " + " | ".join(f"{v:.3f}" for v in res) + " |")
    return rows


def maps(rom, F, p, cases, path, names=("T_solid_C", "P_bar", "softening")):
    """One row per test case: solver | ROM | ROM - solver for each field, as r-z maps."""
    fig, ax = plt.subplots(len(cases), 3 * len(names), figsize=(2 * 3 * len(names), 6.5 * len(cases)), squeeze=False)
    for i, (n, cid) in enumerate(cases):
        for j, k in enumerate(names):
            a, b = F[k][n], p["fields"][k][n]
            lo, hi, e = np.nanmin(a), np.nanmax(a), np.nanmax(np.abs(b - a)) + 1e-12
            for col, (v, t) in enumerate([(a, "solver"), (b, "ROM"), (b - a, "ROM - solver")]):
                x = ax[i, 3 * j + col]
                im = x.pcolormesh(rom.r, rom.z, v, shading="nearest", cmap="RdBu_r" if col == 2 else "inferno",
                                  vmin=-e if col == 2 else lo, vmax=e if col == 2 else hi)
                x.set_title(f"case {cid}\n{k}\n{t}", fontsize=8)
                x.set_aspect("equal")
                fig.colorbar(im, ax=x, orientation="horizontal", pad=0.06)
    fig.tight_layout()
    fig.savefig(path, dpi=80)


def main(data=DATA, model=os.path.join(HERE, "model.pkl")):
    rom = ROM.load(model)
    c, F, _ = load(data, test=True)
    X = c[rom.inputs].to_numpy(float)
    p = rom.predict(X)
    Xt = np.repeat(X, -(-100 // len(X)), 0)[:100]
    rom.predict(Xt)
    t = time.perf_counter()
    for _ in range(10): rom.predict(Xt)
    ms = (time.perf_counter() - t) * 100
    lines = [f"# ROM evaluation\n\n{len(c)} test cases (case_id % 5 == 0, converged, energy transient <= 3 %, settled); "
             f"model trained on {len(rom.vg['Xs'])} cases.\n\npredict() on 100 rows: {ms:.1f} ms\n",
             "inputs: " + ", ".join(rom.inputs) + "\n",
             "POD modes (energy kept): " + ", ".join(f"{k} {len(f['PhiT'])} ({f['energy']:.4f})"
                                                   for k, f in rom.fm.items()) + "\n",
             "## Fields (all active cells of all test cases)\n", *field_table(rom, F, p),
             "\n## KPIs\n", *kpi_table(rom, c, p)]
    if len(c) >= 5: lines += ["\n## Learning curve (single-KPI GPs, test R2)\n", *learning_curve(rom, data, c)]
    pick = [(n, c.case_id[n]) for n in sorted({0, len(c) - 1})]
    maps(rom, F, p, pick, os.path.join(HERE, "eval_maps.png"))
    lines.append(f"\n![solver vs ROM](eval_maps.png)  test cases {[int(k) for _, k in pick]}\n")
    open(os.path.join(HERE, "eval_report.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])

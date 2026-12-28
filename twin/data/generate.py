"""Training data for the twin: N solver cases, run in parallel, resumable.

Each case is `bf2d_run --sweep 1 --sweep-seed <k>` (one uniform random draw of
the operating inputs, closed to its hot-metal target) on a base file whose
calibration parameters -- the ones the fusion step estimates -- are a Latin hypercube.
    python twin/data/generate.py --n 400 --workers 8 --threads 2
"""
import argparse, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from scipy.stats import qmc

HERE = os.path.dirname(os.path.abspath(__file__))
CPP = os.path.join(HERE, "..", "..", "cpp")
EXE = os.path.join(CPP, "build", "bf2d_run.exe")
# Calibration parameters (key, low, high), the only copy: merge.py (cal_ columns), twin.py (prior), service/stubs.py.
CAL = [("softening_temperature", 1323.15, 1423.15), ("melting_temperature", 1623.15, 1723.15),
       ("ore_layer_voidage", 0.36, 0.44), ("bed_wall_h_contact", 100.0, 300.0), ("liquid_bed_htc", 10.0, 40.0)]


def base_lines(path):
    with open(path, encoding="utf-8-sig") as f:        # -sig: a BOM (PowerShell 5.1 utf8) would hide the first key
        return [l for l in f if l.split("=")[0].strip() not in {k for k, _, _ in CAL} | {"output_dir"}]


def done(d):                                           # the sweep opens its csv files at the start
    f = os.path.join(d, "run.log")
    return os.path.exists(f) and "sweep complete" in open(f, encoding="utf-8", errors="replace").read()


def run(k, cal, threads, out_root, base):
    d = os.path.join(out_root, f"case_{k:04d}")
    if done(d): return k, "skip", 0.0
    os.makedirs(d, exist_ok=True)
    pf = os.path.join(d, "params.txt")
    with open(pf, "w", encoding="utf-8") as f:
        f.writelines(base_lines(base))
        f.write(f"output_dir = {d}\n")
        f.writelines(f"{key} = {float(v)!r}\n" for (key, _, _), v in zip(CAL, cal))
    t = time.time()
    with open(os.path.join(d, "run.log"), "w", encoding="utf-8") as log:
        rc = subprocess.run([EXE, "--params", pf, "--sweep", "1", "--sweep-seed", str(1000 + k)], cwd=CPP,
                            stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS=str(threads)),
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)       # below-normal priority:
                            | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)).returncode  # the PC stays usable
    return k, f"exit {rc}", time.time() - t


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=400)
    a.add_argument("--workers", type=int, default=6)
    a.add_argument("--threads", type=int, default=4)
    a.add_argument("--out", default=os.path.join(HERE, "runs"))
    a.add_argument("--base", default=os.path.join(HERE, "base_24x60.txt"), help="solver file every case starts from")
    o = a.parse_args()
    with open(o.base, encoding="utf-8-sig") as f: keys = {l.split("=")[0].strip() for l in f}
    miss = [k for k, _, _ in CAL if k not in keys]                  # the solver would ignore a misspelt key
    assert not miss, f"CAL keys missing from {o.base}: {miss}"
    lo, hi = np.array([c[1] for c in CAL]), np.array([c[2] for c in CAL])
    design = qmc.scale(qmc.LatinHypercube(d=len(CAL), seed=7).random(o.n), lo, hi)
    t0 = time.time()
    with ThreadPoolExecutor(o.workers) as ex:
        futs = [ex.submit(run, k, design[k], o.threads, os.path.abspath(o.out), o.base) for k in range(o.n)]
        for n, f in enumerate(as_completed(futs), 1):
            k, status, dt = f.result()
            print(f"case {k:4d} {status:7s} {dt:6.0f} s   [{n}/{o.n}, {time.time() - t0:.0f} s]", flush=True)


if __name__ == "__main__":
    sys.exit(main())

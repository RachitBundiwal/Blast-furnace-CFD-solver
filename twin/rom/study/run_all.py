"""Rerun the whole ROM study on the current dataset and model.pkl, one script after another at low priority (4 BLAS threads).
Each script's printout goes to <out>/<script>.txt; figures, npz and csv files also go to <out>. About 40 min in all.
    python twin/rom/study/run_all.py [out dir, default twin/rom/study/out] [script to start from, e.g. step5_fig]"""
import glob, os, subprocess, sys, time
H = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(H); T = os.path.dirname(R)
O = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "out")); os.makedirs(O, exist_ok=True)
M, D = os.path.join(R, "model.pkl"), os.path.join(T, "data", "dataset")
def o(f): return os.path.join(O, f)
STEPS = [("step1_data", D), ("step2_pod", R), ("step2_meaning", R), ("step2_figs", R, O), ("step3_concept", O), ("step3_gp", R, M),
         ("step3_hmt", R, M), ("step3_nsep", R, M, o("step3_nsep.npz")), ("time_gp", R),
         ("step4_errbars", R, M, os.path.join(T, "fusion", "sensors.json"), o("step4_errbars.npz")), ("step4_tails", R, M, o("step4_tails.npz")),
         ("step5_cases", R, M), ("step5_models", R, M, o("step5_models.npz")),
         ("step5_closure", os.path.join(T, "data", "runs"), os.path.join(D, "cases.csv"), o("step5_targets.csv")),
         ("step5_fig", R, o("step5_models.npz"), o("step5_targets_pairs.csv"), O), ("step5_target", R, M),
         ("step5_curve", R, o("step5_curve.npz")), ("step5_curve_fig", o("step5_curve.npz"), o("step5_more_cases.png"))]
names = [s[0] for s in STEPS]; start = names.index(sys.argv[2]) if len(sys.argv) > 2 else 0
if start <= names.index("step5_models"):
    for f in glob.glob(o("step5_models.npz.*.npz")): os.remove(f)                # per-model caches left by an older run
env = {**os.environ, "OPENBLAS_NUM_THREADS": "4", "OMP_NUM_THREADS": "4"}
for name, *args in STEPS[start:]:
    t = time.time()
    with open(o(name + ".txt"), "w", encoding="utf-8") as log:
        rc = subprocess.run([sys.executable, os.path.join(H, name + ".py"), *args], stdout=log, stderr=subprocess.STDOUT, env=env,
                            creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)).returncode
    print(f"{name:16s} {'ok' if rc == 0 else f'FAILED (exit {rc}), see {log.name}'}  {time.time() - t:.0f} s", flush=True)

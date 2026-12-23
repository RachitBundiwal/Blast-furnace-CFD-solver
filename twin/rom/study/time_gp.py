"""How long one GP fit takes on all training cases: pattern 1 alone, patterns 2-20 shared. args: rom dir"""
import ctypes, sys, time, warnings, numpy as np
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # BELOW_NORMAL
sys.path.insert(0, sys.argv[1]); warnings.filterwarnings("ignore")
from train import load, choose_inputs
from rom import fit_gp
c, F, d = load(); ins = choose_inputs(c); X = c[ins].to_numpy(float)
A = (X - X.min(0)) / (X.max(0) - X.min(0))
Fm = F["T_solid_C"][:, d["mask"]].astype(float); mean, sc = Fm.mean(0), Fm.std()
U, s, Vt = np.linalg.svd((Fm - mean) / sc, full_matrices=False); C = U[:, :20] * s[:20]
for name, Y in (("pattern 1", C[:, :1]), ("patterns 2-20", C[:, 1:20])):
    t = time.time(); fit_gp(A, Y); print(f"{name}: {time.time() - t:.1f} s")

"""Merge twin/data/runs/case_*/ into twin/data/dataset/{cases.csv, fields.npz}.

cases.csv : one row per finished case: case_id, converged, in_* (operating inputs),
            cal_* (calibration parameters), out_* (plant KPIs), hm_target_C, dP_drift_bar, floor_drift_K (see drift)
fields.npz: r (nr,), z (nz,), mask (nz, nr) active cells, case_id (n,), and one
            (n, nz, nr) float32 array per field in FIELDS (NaN outside the mask)
Run again at any time: it picks up whatever cases have finished.
"""
import glob, json, os
import numpy as np
import pandas as pd
from generate import CAL, HERE, done

# Dataset name -> solver column in cells.csv; UNITS: solver column -> (scale, offset), other columns copied as is.
FIELDS = {"T_gas_C": "T_gas_K", "T_solid_C": "T_solid_K", "P_bar": "P_Pa", "u_r": "u_r_m_s", "u_z": "u_z_m_s",
          "u_solid": "u_solid_m_s", "u_liquid": "u_liquid_m_s", **{k: k for k in (
              "porosity", "liquid_holdup", "softening", "metallization", "x_CO", "x_CO2", "x_H2", "x_H2O",
              "f_Fe2O3", "f_Fe3O4", "f_FeO", "f_Fe", "f_C_coke", "in_cz", "in_raceway")}}
UNITS = {"T_gas_K": (1, -273.15), "T_solid_K": (1, -273.15), "P_Pa": (1e-5, 0)}


def grids(cells, pos):
    """One (n, nz, nr) float32 array per field, NaN outside the furnace; pos: case_id -> row number."""
    shape, out = (len(pos), cells.j.max() + 1, cells.i.max() + 1), {}
    n, j, i = cells.case_id.map(pos).to_numpy(), cells.j.to_numpy(), cells.i.to_numpy()
    for name, col in FIELDS.items():
        s, o = UNITS.get(col, (1, 0))
        out[name] = np.full(shape, np.nan, np.float32)
        out[name][n, j, i] = cells[col].to_numpy() * s + o
    return out


def drift(d, last=2000):
    """run.log: the closure's drawn hot-metal target, and how far dP and the floor-liquid T still moved in the last iterations."""
    tgt, tr = np.nan, []
    for ln in open(os.path.join(d, "run.log"), encoding="utf-8", errors="replace"):
        if "simulation_initialised" in ln: tr = []                                  # keep the final closure pass
        elif '"message":"iteration"' in ln: j = json.loads(ln); tr.append((j["it"], j["dP_bar"], j["T_floor_liq_C"]))
        elif "(target " in ln and np.isnan(tgt): tgt = float(ln.split("(target ")[1].split(")")[0])
    it, dp, tf = np.array(tr or [(0, np.nan, np.nan)]).T
    return dict(hm_target_C=tgt, dP_drift_bar=np.ptp(dp[it >= it[-1] - last]), floor_drift_K=np.ptp(tf[it >= it[-1] - last]))


def main():
    rows, cells = [], []
    for d in sorted(glob.glob(os.path.join(HERE, "runs", "case_*"))):
        if not done(d): continue
        if not all(os.path.exists(os.path.join(d, f)) for f in ("cases.csv", "cells.csv")):   # written only for a finished case
            print(f"skip {os.path.basename(d)}: no result (case failed or rejected, see its run.log)"); continue
        k = int(d[-4:])
        with open(os.path.join(d, "params.txt"), encoding="utf-8") as f:
            P = {a.strip(): b.strip() for a, b in (l.split("=", 1) for l in f if "=" in l and not l.startswith("#"))}
        rows.append({**pd.read_csv(os.path.join(d, "cases.csv")).to_dict("records")[0], "case_id": k, **drift(d),
                     **{"cal_" + key: float(P[key]) for key, _, _ in CAL}})
        cells.append(pd.read_csv(os.path.join(d, "cells.csv")).assign(case_id=k))
    if not rows: return print("no finished cases yet")
    cases, cells = pd.DataFrame(rows), pd.concat(cells, ignore_index=True)
    nr, nz = cells.i.max() + 1, cells.j.max() + 1
    r = cells.groupby("i").r_m.first().reindex(range(nr)).to_numpy()
    z = cells.groupby("j").z_m.first().reindex(range(nz)).to_numpy()
    ids = cases.case_id.to_numpy()
    mask = np.zeros((nz, nr), bool)
    mask[cells.j, cells.i] = True
    out = {"r": r, "z": z, "case_id": ids, "mask": mask, **grids(cells, {k: n for n, k in enumerate(ids)})}
    os.makedirs(os.path.join(HERE, "dataset"), exist_ok=True)
    cases.to_csv(os.path.join(HERE, "dataset", "cases.csv"), index=False)
    np.savez_compressed(os.path.join(HERE, "dataset", "fields.npz"), **out)
    print(f"{len(ids)} cases ({int(cases.converged.sum())} converged), mesh {nz}x{nr}, {mask.sum()} active cells")


if __name__ == "__main__":
    main()

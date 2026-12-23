"""Train the ROM on twin/data/dataset (train split: case_id % 5 != 0) -> twin/rom/model.pkl.
    python twin/rom/train.py [dataset_dir] [model_path]
"""
import os, sys, time, warnings
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rom import ROM  # noqa: E402

warnings.filterwarnings("ignore", module="sklearn.gaussian_process")  # length scales at bounds = irrelevant inputs

DATA = os.path.join(HERE, "..", "data", "dataset")
# Plant-measured operating inputs; constants and exact functions of the others are dropped at train time.
CANDIDATES = ["in_blast_rate_Nm3_min", "in_blast_temp_C", "in_o2_enrich", "in_moisture_g_Nm3", "in_pci_kg_tHM",
              "in_coke_rate_kg_s", "in_ore_rate_kg_s", "in_flux_rate_kg_s", "in_ore_fe_frac", "in_oc_center",
              "in_oc_wall", "in_ore_dia_m", "in_coke_dia_m", "in_top_pressure_Pa"]
CAL = ["cal_softening_temperature", "cal_melting_temperature", "cal_ore_layer_voidage",
       "cal_bed_wall_h_contact", "cal_liquid_bed_htc"]
KPIS = ["out_hot_metal_temperature_C", "out_hm_silicon_pct", "out_pressure_drop_bar", "out_top_gas_temperature_C",
        "out_eta_CO_pct", "out_x_top_CO_pct", "out_x_top_CO2_pct", "out_x_top_H2_pct", "out_cz_top_m",
        "out_cz_bottom_m", "out_total_fuel_kg_tHM", "out_heat_loss_MW", "out_blast_pressure_bar", "out_raft_C",
        "out_hot_metal_t_per_day", "out_coke_rate_kg_tHM", "out_eta_H2_pct"]


def load(data=DATA, test=False):
    """Converged, settled cases of one split with the solver's energy tolerance met: (cases, fields, npz)."""
    c, d = pd.read_csv(os.path.join(data, "cases.csv")), np.load(os.path.join(data, "fields.npz"))
    assert (c.case_id.to_numpy() == d["case_id"]).all()
    split = (c.case_id % 5 == 0) == test
    conv = c.converged == 1
    tol = c.get("out_energy_transient_pct", pd.Series(0.0, index=c.index)) <= 3
    m = c.reindex(columns=["dP_drift_bar", "floor_drift_K"]).fillna(0)          # older datasets lack these columns
    moving = (m.dP_drift_bar > 0.05) | (m.floor_drift_K > 20)                  # dP or hearth still moving at the stop: no steady state
    print(f"{'test' if test else 'train'}: {split.sum()} cases, {(split & ~conv).sum()} not converged, "
          f"{(split & conv & ~tol).sum()} energy transient > 3 %, {(split & conv & tol & moving).sum()} still moving at the stop, "
          f"{(split & conv & tol & ~moving & (c.n_warnings > 0)).sum()} kept with plausibility warnings")
    keep = (split & conv & tol & ~moving).to_numpy()
    names = [k for k in d.files if d[k].ndim == 3]
    return c[keep].reset_index(drop=True), {k: d[k][keep] for k in names}, d


def choose_inputs(c, r2_max=0.999):
    """Drop constant candidates, then (greedily) the one best explained linearly by the rest."""
    x = [k for k in CANDIDATES if k in c and c[k].std() > 1e-6 * (abs(c[k].mean()) + 1e-12)]
    print("constant, dropped:", [k for k in CANDIDATES if k not in x])
    while len(x) > 1 and len(c) > 3 * len(x):          # R2 is meaningless with few cases
        r2 = {}
        for k in x:
            A = np.c_[np.ones(len(c)), c[[o for o in x if o != k]].to_numpy()]
            res = c[k].to_numpy() - A @ np.linalg.lstsq(A, c[k].to_numpy(), rcond=None)[0]
            r2[k] = 1 - res.var() / c[k].var()
        k = max(r2, key=r2.get)
        if r2[k] < r2_max: break
        print(f"redundant, dropped: {k} (R2 {r2[k]:.5f} from the others)")
        x.remove(k)
    return x + CAL


def main(data=DATA, out=os.path.join(HERE, "model.pkl")):
    c, F, d = load(data)
    inputs = choose_inputs(c)
    kpis = [k for k in KPIS if k in c and c[k].std() > 0]
    X = c[inputs].to_numpy(float)
    t = time.time()
    rom = ROM(inputs, np.c_[X.min(0), X.max(0)], d["r"], d["z"], d["mask"])
    rom.fit(X, F, {k: c[k].to_numpy() for k in kpis})
    rom.save(out)
    print(f"{len(c)} training cases, {len(inputs)} inputs, {len(rom.fields)} fields, {len(kpis)} KPIs, "
          f"{time.time() - t:.0f} s -> {out}")
    print("inputs:", inputs)
    print("POD modes:", {k: len(f["PhiT"]) for k, f in rom.fm.items()})


if __name__ == "__main__":
    main(*sys.argv[1:])

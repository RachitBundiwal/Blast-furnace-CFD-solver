# bf2d digital twin: interfaces between the parts

Python 3.11 on Windows. Available: numpy, scipy, pandas, scikit-learn 1.9, matplotlib,
websockets. Not available: torch, paho-mqtt (do not add heavy dependencies).
Run every script from the repo root: `python twin/<part>/<script>.py`.
Keep code compact and readable; no solver (cpp/) changes.

```
twin/
  data/      generate.py, merge.py (lead)  -> data/dataset/cases.csv, fields.npz
  rom/       reduced-order model           (agent: rom)
  fusion/    sensors + ensemble Kalman     (agent: fusion)
  service/   live stream to Unity          (agent: service)
```

## 1. Dataset (`twin/data/dataset/`, rebuilt by `python twin/data/merge.py`)

The data grows while the solver runs (target ~400 cases on the 24 x 60 mesh), so
re-run merge.py and re-train; never hard-code the number of cases.

- `cases.csv`: one row per case. `case_id`, `converged` (0/1), `n_warnings`,
  `in_*` the operating inputs the furnace actually got (blast rate Nm3/min, blast
  temp C, O2 enrichment, moisture g/Nm3, PCI kg/tHM, coke/ore/flux kg/s, ore Fe,
  O/C centre and wall, ore and coke size m, ...), `cal_*` the 5 calibration
  parameters (below), `out_*` the plant KPIs (`out_hot_metal_temperature_C`,
  `out_hm_silicon_pct`, `out_pressure_drop_bar`, `out_top_gas_temperature_C`,
  `out_eta_CO_pct`, `out_x_top_CO_pct`, `out_x_top_CO2_pct`, `out_x_top_H2_pct`,
  `out_cz_top_m`, `out_cz_bottom_m`, `out_total_fuel_kg_tHM`, `out_heat_loss_MW`, ...).
- `fields.npz`: `r` (nr,), `z` (nz,) cell centres in m (z up from the hearth
  floor), `mask` (nz, nr) active cells, `case_id` (n,), and one float32 array
  (n, nz, nr) per field, NaN outside the mask: `T_gas_C, T_solid_C, P_bar, u_r,
  u_z, u_solid, u_liquid, porosity, liquid_holdup, softening, metallization, x_CO,
  x_CO2, x_H2, x_H2O, f_Fe2O3, f_Fe3O4, f_FeO, f_Fe, f_C_coke, in_cz, in_raceway`
  (22; list and unit conversions in `merge.py` FIELDS / UNITS).

**Train/test split (fixed, everyone uses it):** cases with `case_id % 5 == 0` are
TEST cases. The ROM never trains on them; the fusion twin experiment uses them as
the hidden "plant" (solver truth, so the ROM's own error is part of the test).
Use `converged == 1` cases with `out_energy_transient_pct <= 3` (the solver's own
convergence tolerance). Do NOT filter on `n_warnings`: its energy-transient
warning fires at 1 %, so most converged cases carry one warning (case 0: 1.8 %).
Report how many cases each filter removes.

Calibration parameters (sampled per case; the fusion step estimates them online). Their names and ranges are
`CAL` in `twin/data/generate.py`, the only copy: merge.py writes the `cal_*` columns from it, train.py takes every
`cal_*` column as an input, and twin.py takes its prior ranges from it. This table only documents today's values:

| column | range | meaning |
|---|---|---|
| cal_softening_temperature | 1323-1423 K | cohesive zone top |
| cal_melting_temperature | 1623-1723 K | cohesive zone bottom |
| cal_ore_layer_voidage | 0.36-0.44 | ore-layer permeability |
| cal_bed_wall_h_contact | 100-300 W/m2K | wall heat transfer |
| cal_liquid_bed_htc | 10-40 W/m3K | liquid-coke heat transfer |

## 2. ROM (`twin/rom/rom.py`, model file `twin/rom/model.pkl`)

```python
from rom import ROM
rom = ROM.load("twin/rom/model.pkl")
rom.inputs      # ordered list of input names: chosen in_* columns + all cal_* columns
rom.bounds      # (d, 2) array, training min/max per input
rom.fields      # list of field names;   rom.kpis  # list of out_* names
rom.r, rom.z, rom.mask
p = rom.predict(X)          # X: (n, d) array in rom.inputs order (physical units)
p["fields"][name]           # (n, nz, nr), NaN outside mask
p["kpis"][name]             # (n,)
p["fields_std"], p["kpis_std"]   # same shapes: model uncertainty
```
Speed target: predict on 100 rows in < 50 ms (the Kalman filter runs ensembles).
Until model.pkl exists other parts may use any stand-in with this interface.

## 3. Fusion (`twin/fusion/`)

- `sensors.json`: list of `{id, kind, field|kpi, r, z, sigma, unit}`. Kinds:
  `pressure` (stack pressure taps along the wall), `wall_T` (stave/lining
  thermocouples, solid or gas temperature near r = R), `top_gas` (CO, CO2, H2 %,
  temperature), `burden_probe` (above-burden gas temperature across the radius),
  `tap` (hot-metal temperature, [Si]; delayed and sparse).
- `twin.py`:
```python
tw = Twin(rom, sensors, n_ens=64)
state = tw.step(u, y, t)   # u: dict of measured operating inputs (in_* names),
                           # y: dict sensor id -> value (missing = not present), t: s
state = {"t", "cal_mean", "cal_std"  (dict per cal_*),
         "fields_mean", "fields_std" (dict name -> (nz, nr)),
         "kpis_mean", "kpis_std" (dict), "sensors": [{id, measured, predicted,
         sigma, z_score, fault (bool)}]}
tw.whatif(u_changes) -> same layout (forecast with the current calibration)
```

## 4. Service (`twin/service/`)

WebSocket server `ws://localhost:8765` (package `websockets`), one tick per second.
Server -> client, JSON text frames:
```json
{"type": "meta", "r": [...], "z": [...], "mask": [[0/1]], "fields": [...], "kpis": [...],
 "sensors": [{"id","kind","r","z","unit"}], "inputs": [...], "cal": [...],
 "bounds": {name: [lo, hi]}, "default_fields": [...],
 "field_units": {field: unit}, "kpi_units": {kpi: unit}}   // once on connect
{"type": "state", "t": 12.0, "inputs": {...}, "inputs_measured": {...}, "cal_mean": {...}, "cal_std": {...},
 "kpis_mean": {...}, "kpis_std": {...},
 "fields": {"T_solid_C": "<base64 float32, row-major (nz, nr), NaN outside mask>", ...},
 "sensors": [{"id","measured","predicted","z_score","fault"}]}
```
Client -> server: `{"type": "whatif", "inputs": {name: value}}` -> reply
`{"type": "whatif", ...same as state...}`; `{"type": "fields", "names": [...]}`
selects which fields are streamed (default `meta.default_fields`: those of T_solid_C, T_gas_C, P_bar,
softening, x_CO the ROM has). Meta keys after `cal` are additive; clients ignore keys they do not know.
`inputs` are the inputs the twin computed with (each measured input averaged over its tau_u, 1 h),
`inputs_measured` the raw readings; a what-if puts the requested changes on top of `inputs`, and its
reply's `inputs` are exactly what the forecast used.
Units come from the names: `u_*` m/s, else by suffix `_C` C, `_bar` bar, `_pct` %, `_m` m,
`_kg_tHM` kg/tHM, `_MW` MW, `_t_per_day` t/d, otherwise `-` (dimensionless or unknown).

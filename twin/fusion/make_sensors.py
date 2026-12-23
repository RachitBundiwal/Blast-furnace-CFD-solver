"""Write twin/fusion/sensors.json: a typical plant instrument layout snapped to the solver mesh.
    python twin/fusion/make_sensors.py
"""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, "..", "data", "dataset", "fields.npz")


def layout(r, z, mask):
    wall = lambda j: int(np.where(mask[j])[0].max())          # outermost active cell of row j
    row = lambda h: int(np.argmin(abs(z - h)))
    cell = lambda j, i: {"r": round(float(r[i]), 3), "z": round(float(z[j]), 3)}
    top = int(np.where(mask.any(1))[0].max())                  # burden surface row
    s = [{"id": "P_blast", "kind": "pressure", "kpi": "out_blast_pressure_bar", "sigma": 0.01, "unit": "bar",
          **cell(row(0.5), wall(row(0.5)))}]
    s += [{"id": f"P_stack_{h:g}m", "kind": "pressure", "field": "P_bar", "sigma": 0.01, "unit": "bar",
           **cell(row(h), wall(row(h)))} for h in (9.5, 13, 17, 21, 25)]
    s += [{"id": f"TC_wall_{h:g}m", "kind": "wall_T", "field": "T_solid_C", "sigma": 10.0, "unit": "C",
           **cell(row(h), wall(row(h)))} for h in (3, 5.5, 8, 10.5, 13, 15.5, 18, 21, 24.5)]
    s += [{"id": f"top_{g}", "kind": "top_gas", "kpi": f"out_x_top_{g}_pct", "sigma": sg, "unit": "vol%",
           **cell(top, 0)} for g, sg in (("CO", 0.3), ("CO2", 0.3), ("H2", 0.2))]
    s += [{"id": "top_T", "kind": "top_gas", "kpi": "out_top_gas_temperature_C", "sigma": 5.0, "unit": "C",
           **cell(top, 0)}]
    ii = np.linspace(0, wall(top), 5).round().astype(int)
    s += [{"id": f"probe_{k}", "kind": "burden_probe", "field": "T_gas_C", "sigma": 15.0, "unit": "C",
           **cell(top, i)} for k, i in enumerate(ii)]
    s += [{"id": "tap_HMT", "kind": "tap", "kpi": "out_hot_metal_temperature_C", "sigma": 8.0, "unit": "C",
           "period_s": 7200, **cell(0, wall(0))},
          {"id": "tap_Si", "kind": "tap", "kpi": "out_hm_silicon_pct", "sigma": 0.05, "unit": "wt%",
           "period_s": 7200, **cell(0, wall(0))}]
    return s


if __name__ == "__main__":
    d = np.load(NPZ)
    s = layout(d["r"], d["z"], d["mask"])
    with open(os.path.join(HERE, "sensors.json"), "w", encoding="utf-8") as f:
        f.write("[\n" + ",\n".join(json.dumps(x) for x in s) + "\n]\n")
    print(len(s), "sensors written")

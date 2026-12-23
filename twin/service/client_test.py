"""Acceptance test for server.py (CONTRACT section 4). Start the server, then:

    python twin/service/client_test.py [--url ws://localhost:8765] [--n 3]
Prints PASS/FAIL per check; exit code 1 if anything failed.
"""
import argparse, asyncio, base64, json, sys, time
import numpy as np
from websockets.asyncio.client import connect

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)


def decode(s, nz, nr):
    a = np.frombuffer(base64.b64decode(s), "<f4")
    return a.reshape(nz, nr) if a.size == nz * nr else a


async def recv(ws, types, timeout=10):
    """Next message whose type is in types (states arriving in between are skipped)."""
    end = time.monotonic() + timeout
    while True:
        m = json.loads(await asyncio.wait_for(ws.recv(), max(end - time.monotonic(), 0.01)))
        if m.get("type") in types: return m


async def main(url, n):
    async with connect(url, max_size=2 ** 24) as ws:
        meta = json.loads(await asyncio.wait_for(ws.recv(), 10))
        keys = {"type", "r", "z", "mask", "fields", "kpis", "sensors", "inputs", "cal"}
        check("first frame is meta with all keys", meta.get("type") == "meta" and keys <= set(meta),
              f"missing {keys - set(meta)}")
        nr, nz = len(meta["r"]), len(meta["z"])
        mask = np.array(meta["mask"], bool)
        check("mask is (nz, nr)", mask.shape == (nz, nr), f"{mask.shape} vs ({nz}, {nr}), {mask.sum()} active")
        check("sensors carry id/kind/r/z/unit", all({"id", "kind", "r", "z", "unit"} <= set(s) for s in meta["sensors"]),
              f"{len(meta['sensors'])} sensors")
        u = {**meta.get("field_units", {}), **meta.get("kpi_units", {})}
        check("units for every field and KPI", set(u) == set(meta["fields"]) | set(meta["kpis"]), " ".join(sorted(set(u.values()))))

        states = [await recv(ws, {"state"}, 15) for _ in range(n)]
        ts = [s["t"] for s in states]
        check(f"{n} states received, t increasing", all(b > a for a, b in zip(ts, ts[1:])), f"t = {ts}")
        s = states[-1]
        skeys = {"t", "inputs", "cal_mean", "cal_std", "kpis_mean", "kpis_std", "fields", "sensors"}
        check("state has all keys", skeys <= set(s), f"missing {skeys - set(s)}")
        default = ["T_solid_C", "T_gas_C", "P_bar", "softening", "x_CO"]
        check("default fields streamed", sorted(s["fields"]) == sorted(f for f in default if f in meta["fields"]),
              str(sorted(s["fields"])))
        check("cal and kpi std present", set(s["cal_std"]) == set(s["cal_mean"]) and set(s["kpis_std"]) == set(s["kpis_mean"]))
        check("sensor entries complete", all({"id", "measured", "predicted", "z_score", "fault"} <= set(x) for x in s["sensors"]))
        a = decode(s["fields"]["T_solid_C"], nz, nr)
        check("T_solid_C decodes to (nz, nr) float32", a.shape == (nz, nr), f"{a.shape}, {len(s['fields']['T_solid_C'])} b64 chars")
        if a.shape == (nz, nr):
            check("NaN exactly outside the mask", np.array_equal(np.isnan(a), ~mask),
                  f"T_solid {np.nanmin(a):.0f}..{np.nanmax(a):.0f} C")
            j, i = np.argwhere(mask).min(0)
            check("row-major: row j=0 is the hearth floor", meta["z"][0] < meta["z"][-1] and np.isfinite(a[j, i]))

        # a client that never reads must not stall the others
        async with connect(url, max_size=2 ** 24) as idle:
            t1, got = time.monotonic(), 0
            while time.monotonic() - t1 < 4:
                await recv(ws, {"state"}, 5)
                got += 1
            check("states keep flowing while another client does not read", got >= 2, f"{got} states in 4 s")
            await idle.close()

        sel = ["P_bar", "x_CO", "T_solid_C_std"]
        await ws.send(json.dumps({"type": "fields", "names": sel}))
        ack = await recv(ws, {"fields", "error"})
        check("fields selection acknowledged", ack.get("type") == "fields" and ack.get("names") == sel, str(ack)[:120])
        s = await recv(ws, {"state"}, 15)
        check("next state carries exactly the selection", sorted(s["fields"]) == sorted(sel), str(sorted(s["fields"])))

        name = next((x for x in ("in_blast_temp_C", "in_pci_kg_tHM") if x in meta["inputs"]), meta["inputs"][0])
        lo, hi = meta.get("bounds", {}).get(name, [s["inputs"][name]] * 2)
        val = lo + 0.8 * (hi - lo)
        tq = time.monotonic()
        await ws.send(json.dumps({"type": "whatif", "inputs": {name: val}}))
        w = await recv(ws, {"whatif", "error"}, 20)
        ok = w.get("type") == "whatif" and skeys <= set(w)
        check("whatif reply has the state layout", ok, f"{time.monotonic() - tq:.2f} s" if ok else str(w)[:200])
        if ok:
            check("whatif echoes the changed input", abs(w["inputs"][name] - val) < 1e-6 * (1 + abs(val)), f"{name} = {val:g}")
            check("whatif fields follow the selection", sorted(w["fields"]) == sorted(sel))
            k = "out_hot_metal_temperature_C"
            if k in w["kpis_mean"]:
                print(f"      {name} {s['inputs'][name]:g} -> {val:g}: HMT {s['kpis_mean'][k]:.1f} -> {w['kpis_mean'][k]:.1f} C")

        for label, msg in [("malformed JSON", "{not json"), ("unknown type", json.dumps({"type": "bogus"})),
                           ("unknown input", json.dumps({"type": "whatif", "inputs": {"in_nonsense": 1}})),
                           ("out-of-range input", json.dumps({"type": "whatif", "inputs": {name: hi + 10 * (hi - lo + 1)}})),
                           ("unknown field", json.dumps({"type": "fields", "names": ["no_such_field"]})),
                           ("non-object message", "[1, 2]")]:
            await ws.send(msg)
            e = await recv(ws, {"error", "whatif", "fields"})
            check(f"error reply for {label}", e.get("type") == "error" and e.get("message"), str(e.get("message"))[:90])
        s = await recv(ws, {"state"}, 15)
        check("server still streaming after bad messages", s["type"] == "state", f"t = {s['t']}")
    print(f"\n{sum(results)}/{len(results)} checks passed")
    return all(results)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--url", default="ws://localhost:8765")
    a.add_argument("--n", type=int, default=3)
    o = a.parse_args()
    try:
        sys.exit(0 if asyncio.run(main(o.url, o.n)) else 1)
    except (OSError, asyncio.TimeoutError) as e:
        print(f"FAIL  could not talk to {o.url}: {type(e).__name__} {e}")
        sys.exit(1)

"""Live digital-twin stream (twin/CONTRACT.md section 4).

    python twin/service/server.py [--port 8765] [--speed 60] [--tick 1.0] [--record run.jsonl] [--stub]

Each tick: the synthetic plant (plant_replay.py) gives inputs u and sensor readings y, Twin.step fuses
them, and every client gets a "state" frame with its selected fields. Real ROM / Twin / sensors.json
are used when importable and working, else the stand-ins in stubs.py.
"""
import argparse, asyncio, base64, json, os, sys, threading, time
import numpy as np
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

HERE = os.path.dirname(os.path.abspath(__file__))
TWIN = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(TWIN, "rom"), os.path.join(TWIN, "fusion")]
import stubs                                                    # noqa: E402
from plant_replay import Plant                                  # noqa: E402

DEFAULT_FIELDS = ["T_solid_C", "T_gas_C", "P_bar", "softening", "x_CO"]          # preferred, if the ROM has them
UNITS = {"_C": "C", "_bar": "bar", "_pct": "%", "_m": "m", "_kg_tHM": "kg/tHM", "_MW": "MW", "_t_per_day": "t/d"}


def unit(name):
    """Unit from the naming convention: u_* velocities, else by suffix; '-' = dimensionless or unknown."""
    return "m/s" if name.startswith("u_") else next((u for s, u in UNITS.items() if name.endswith(s)), "-")


def log(*a):
    try:
        print(time.strftime("%H:%M:%S"), *a, flush=True)
    except OSError:                                             # stdout closed (e.g. piped into head)
        pass


def load_models(force_stub=False):
    """(rom, sensors, twin, plant_dt) -> real modules where they import and run, else stubs."""
    rom = sensors = None
    if force_stub: log("ROM and Twin: stubs (--stub)")
    else:
        try:
            from rom import ROM
            rom = ROM.load(os.path.join(TWIN, "rom", "model.pkl"))
            rom.predict(np.asarray(rom.bounds, float).mean(1)[None])
            log("ROM: real twin/rom/model.pkl", f"({len(rom.inputs)} inputs, {len(rom.fields)} fields)")
        except Exception as e:
            rom = None
            log(f"ROM: stub (real one unavailable: {type(e).__name__}: {e})")
    rom = rom or stubs.StubROM()
    try:
        with open(os.path.join(TWIN, "fusion", "sensors.json"), encoding="utf-8") as f: sensors = json.load(f)
        log(f"sensors: twin/fusion/sensors.json ({len(sensors)})")
    except Exception as e:
        log(f"sensors: stub list ({type(e).__name__}: {e})")
        sensors = stubs.stub_sensors(rom)
    sensors = [s for s in sensors if s.get("field") in rom.fields or s.get("kpi") in rom.kpis]
    return rom, sensors


def make_twin(rom, sensors, plant, force_stub=False):
    """Real Twin if it imports and survives a first step on the plant's first tick, else StubTwin."""
    first = plant.tick()
    if not force_stub:
        try:
            from twin import Twin
            tw = Twin(rom, sensors, n_ens=64)
            st = tw.step(first[1], first[2], first[0])
            log("Twin: real twin/fusion/twin.py")
            return tw, first, st
        except Exception as e:
            log(f"Twin: stub (real one unavailable: {type(e).__name__}: {e})")
    tw = stubs.StubTwin(rom, sensors, n_ens=64)
    return tw, first, tw.step(first[1], first[2], first[0])


def num(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def b64(a, mask):
    return base64.b64encode(np.where(mask, a, np.nan).astype("<f4").tobytes()).decode("ascii")


class Service:
    def __init__(self, rom, sensors, twin, plant, record=None):
        self.rom, self.sensors, self.twin, self.plant = rom, sensors, twin, plant
        self.lock, self.clients, self.record = threading.Lock(), set(), record
        self.ui = [n for n in rom.inputs if n.startswith("in_")]
        self.bounds = {n: [float(v) for v in b] for n, b in zip(rom.inputs, np.asarray(rom.bounds, float))}
        self.names = set(rom.fields) | {f + "_std" for f in rom.fields}
        self.mask, self.default = np.asarray(rom.mask, bool), [f for f in DEFAULT_FIELDS if f in rom.fields]
        self.meta = json.dumps({
            "type": "meta", "r": [float(v) for v in rom.r], "z": [float(v) for v in rom.z],
            "mask": self.mask.astype(int).tolist(), "fields": list(rom.fields), "kpis": list(rom.kpis),
            "sensors": [{k: s.get(k) for k in ("id", "kind", "r", "z", "unit")} for s in sensors],
            "inputs": self.ui, "cal": [n for n in rom.inputs if n.startswith("cal_")], "bounds": self.bounds,
            "default_fields": self.default, "field_units": {f: unit(f) for f in rom.fields},
            "kpi_units": {k: unit(k) for k in rom.kpis}})
        self.state, self.u, self.um, self.cache = None, {}, {}, {}

    def body(self, st, kind, u):
        """State dict -> JSON-ready dict without fields, plus a field encoder with a per-state cache."""
        d = {"type": kind, "t": num(st["t"]), "inputs": {k: num(v) for k, v in u.items()},
             "inputs_measured": {k: num(v) for k, v in self.um.items()}}
        for k in ("cal_mean", "cal_std", "kpis_mean", "kpis_std"): d[k] = {n: num(v) for n, v in st[k].items()}
        d["sensors"] = [{"id": s["id"], "measured": num(s.get("measured")), "predicted": num(s.get("predicted")),
                         "z_score": num(s.get("z_score")), "fault": bool(s.get("fault"))} for s in st["sensors"]]
        cache = {}

        def field(n):
            if n not in cache:
                src = st["fields_std"][n[:-4]] if n.endswith("_std") and n not in st["fields_mean"] else st["fields_mean"][n]
                cache[n] = b64(np.asarray(src), self.mask)
            return cache[n]
        return d, field

    def frame(self, d, field, names):
        return json.dumps({**d, "fields": {n: field(n) for n in names}})

    async def tick_loop(self, period, first, minutes=None):
        t, u, y, truth = first[0]
        st, nxt = first[1], time.perf_counter()
        while True:
            self.publish(st, u, truth, (time.perf_counter() - nxt) * 1e3)
            if minutes and t >= minutes * 60: break
            nxt = max(nxt + period, time.perf_counter())
            await asyncio.sleep(max(0, nxt - time.perf_counter()))
            t0 = time.perf_counter()
            nxt = t0
            try:
                t, u, y, truth = await asyncio.to_thread(self.plant.tick)
                st = await asyncio.to_thread(self.locked, self.twin.step, u, y, t)
            except Exception as e:                      # keep serving the last good state
                log(f"tick failed, state not updated: {type(e).__name__}: {e}")
                st, u = self.state, self.um
        log("run finished")

    def locked(self, fn, *a):
        with self.lock: return fn(*a)

    def publish(self, st, u, truth, ms):
        self.state, self.u, self.um = st, dict(getattr(self.twin, "u", u)), u   # inputs the twin used (1 h average); as measured
        d, field = self.body(st, "state", self.u)
        frames = {}
        for c in list(self.clients):
            key = tuple(c.names)
            if key not in frames: frames[key] = self.frame(d, field, c.names)
            c.offer(frames[key])
        if self.record:
            self.record.write(json.dumps({**json.loads(self.frame(d, field, self.default)), "truth": truth, "step_ms": ms}) + "\n")
            self.record.flush()
        self.status(st, truth, ms)

    def status(self, st, truth, ms):
        km, ks, cm, cs = st["kpis_mean"], st["kpis_std"], st["cal_mean"], st["cal_std"]
        g = lambda d, k: d.get(k, float("nan"))                                        # noqa: E731
        ts = "cal_softening_temperature"
        faults = [s["id"] for s in st["sensors"] if s.get("fault")]
        log(f"t={st['t'] / 60:7.1f} min | HMT {g(km, 'out_hot_metal_temperature_C'):6.1f}+-{g(ks, 'out_hot_metal_temperature_C'):4.1f} C"
            f" | dP {g(km, 'out_pressure_drop_bar'):.3f}+-{g(ks, 'out_pressure_drop_bar'):.3f} bar"
            f" | Tsoft {g(cm, ts):6.1f}+-{g(cs, ts):4.1f} K (true {g(truth, ts):6.1f})"
            f" | faults {','.join(faults) or '-'} | step {ms:4.0f} ms | clients {len(self.clients)}")

    async def handler(self, ws):
        c = Client(ws, self.default)
        self.clients.add(c)
        log(f"client connected {ws.remote_address} ({len(self.clients)})")
        pump = asyncio.create_task(c.pump())
        try:
            await ws.send(self.meta)
            if self.state is not None:
                d, field = self.body(self.state, "state", self.u)
                c.offer(self.frame(d, field, c.names))
            async for msg in ws:
                try:
                    await ws.send(await self.reply(c, msg))
                except ConnectionClosed:
                    raise
                except Exception as e:
                    await ws.send(json.dumps({"type": "error", "message": f"{type(e).__name__}: {e}"}))
        except ConnectionClosed:
            pass
        finally:
            self.clients.discard(c)
            pump.cancel()
            log(f"client gone ({len(self.clients)})")

    async def reply(self, c, msg):
        if isinstance(msg, bytes): raise ValueError("binary frames are not supported, send JSON text")
        m = json.loads(msg)
        if not isinstance(m, dict): raise ValueError("message must be a JSON object")
        if m.get("type") == "fields":
            names = m.get("names")
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                raise ValueError("'names' must be a list of field names")
            bad = [n for n in names if n not in self.names]
            if bad: raise ValueError(f"unknown fields {bad}; available: {list(self.rom.fields)} (+ '_std' suffix)")
            c.names = list(dict.fromkeys(names))
            return json.dumps({"type": "fields", "names": c.names})
        if m.get("type") == "whatif":
            ch = m.get("inputs")
            if not isinstance(ch, dict) or not ch: raise ValueError("'inputs' must be an object {name: value}")
            for n, v in ch.items():
                if n not in self.ui: raise ValueError(f"unknown input '{n}'; available: {self.ui}")
                if num(v) is None or isinstance(v, bool): raise ValueError(f"input '{n}' must be a number")
                lo, hi = self.bounds[n]
                if not lo <= v <= hi: raise ValueError(f"input '{n}' = {v} outside the ROM range [{lo:g}, {hi:g}]")
            if self.state is None: raise ValueError("no state yet")
            st = await asyncio.to_thread(self.locked, self.twin.whatif, {n: float(v) for n, v in ch.items()})
            st = {**st, "t": self.state["t"]}
            d, field = self.body(st, "whatif", {**self.u, **ch})
            return self.frame(d, field, c.names)
        raise ValueError(f"unknown message type {m.get('type')!r}; expected 'whatif' or 'fields'")


class Client:
    """Per-client latest-only mailbox: a slow client skips states instead of stalling anyone."""
    def __init__(self, ws, names):
        self.ws, self.names, self.msg, self.ev = ws, list(names), None, asyncio.Event()

    def offer(self, msg):
        self.msg = msg
        self.ev.set()

    async def pump(self):
        try:
            while True:
                await self.ev.wait()
                self.ev.clear()
                await self.ws.send(self.msg)
        except ConnectionClosed:
            pass


async def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--port", type=int, default=8765)
    a.add_argument("--host", default="localhost")
    a.add_argument("--speed", type=float, default=60, help="simulated seconds per real second")
    a.add_argument("--tick", type=float, default=1.0, help="real seconds per tick")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--minutes", type=float, help="stop after this many simulated minutes")
    a.add_argument("--record", help="write meta + every state to this JSON-lines file")
    a.add_argument("--fault-at", type=float, default=240, help="simulated minute the wall-TC fault starts")
    a.add_argument("--fault-bias", type=float, default=6, help="fault size in std of sensor noise + ROM error")
    a.add_argument("--lag", type=float, default=60, help="plant response time constant, simulated minutes (0 = instant)")
    a.add_argument("--stub", action="store_true", help="force the stand-in ROM and Twin")
    o = a.parse_args()
    rom, sensors = load_models(o.stub)
    plant = Plant(rom, sensors, seed=o.seed, dt=o.speed * o.tick, fault_at=o.fault_at * 60, fault_bias=o.fault_bias,
                  tau=o.lag * 60)
    tw, first, st = make_twin(rom, sensors, plant, o.stub)
    rec = open(o.record, "w", encoding="utf-8") if o.record else None
    svc = Service(rom, sensors, tw, plant, rec)
    if rec: rec.write(svc.meta + "\n")
    log(f"{len(sensors)} sensors, fault scripted on {plant.fault_id} at {plant.fault_at / 60:.0f} min;"
        f" meta {len(svc.meta) / 1024:.0f} kB")
    async with serve(svc.handler, o.host, o.port, max_size=2 ** 20, ping_interval=20, ping_timeout=20):
        log(f"serving ws://{o.host}:{o.port}  (tick {o.tick} s = {o.speed * o.tick / 60:g} simulated min)")
        await svc.tick_loop(o.tick, (first, st), o.minutes)
    if rec: rec.close()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass

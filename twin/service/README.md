# twin/service: live twin stream

A synthetic plant feeds the twin once per tick; a WebSocket server streams the fused state to
Unity (or the browser viewer). Run everything from the repo root.

| file | what |
|---|---|
| `server.py` | tick loop (plant -> `Twin.step`) + WebSocket server, protocol below |
| `plant_replay.py` | synthetic plant: inputs `u` with drifts/steps, sensor readings `y` from the ROM at a first-order lag of the inputs and a hidden, drifting calibration + noise, scripted wall-thermocouple fault |
| `stubs.py` | stand-ins (`StubROM`, `StubTwin`, `stub_sensors`) used when `twin/rom` / `twin/fusion` are missing or broken |
| `client_test.py` | acceptance test (PASS/FAIL per check) |
| `trial.py` | summary of a `--record` file: fault detection delay, false flags, calibration tracking, KPI std |
| `trial_report.md` | the 10 h trial with the real ROM and Twin, and demo settings |
| `viewer.html` | browser viewer, no build step, no CDN |

## Run

```
python twin/service/server.py                    # ws://localhost:8765, 1 tick/s = 1 simulated min
python twin/service/server.py --speed 600        # 1 tick/s = 10 simulated min
python twin/service/server.py --record run.jsonl # also write meta + every state (+ hidden truth) as JSON lines
python twin/service/server.py --stub             # force the stand-in ROM and Twin
python twin/service/client_test.py [--url ws://localhost:8765]
python twin/service/trial.py run.jsonl           # summary of a recorded run
```
Other options: `--port`, `--host` (use `0.0.0.0` to accept other machines), `--tick` (real s per tick),
`--seed`, `--minutes` (stop after N simulated minutes), `--fault-at`, `--fault-bias`, `--lag` (plant
response time constant, simulated minutes, default 60; 0 = readings follow the inputs instantly).
The twin's results depend only on the simulated step `speed * tick`, not on the real-time pace.
Record lines: meta, then one state per tick (default fields only) plus `truth` (hidden `cal_*`, `fault_id`,
`fault_at` in s, `fault_bias` in the sensor's unit, 0 before the fault) and `step_ms` (plant + twin time).
Viewer: open `twin/service/viewer.html` in a browser while the server runs
(`viewer.html?ws=ws://host:port` for another address).
Live demo (Unity or the viewer): `--speed 300` (1 state/s, 5 simulated min per tick, the 10 h scenario in 2 min);
step time ~0.1 s per tick, so `--tick 0.5 --speed 600` (same 5 min step, 2 states/s) also keeps up. See `trial_report.md`.

At startup the server logs which parts are real: `twin/rom/model.pkl` + `rom.py`, `twin/fusion/sensors.json`,
`twin/fusion/twin.py`. Each is used only if it loads and survives a first call; otherwise the stub is used
and the reason is logged. Each tick prints one status line:
```
t=  300.0 min | HMT 1502.2+-4.0 C | dP 0.763+-0.005 bar | Tsoft 1377.6+-24.7 K (true 1384.5) | faults TC_wall_13m | step 85 ms | clients 1
```
(`true` is the plant's hidden calibration: it is never sent to clients, only written to the record file.)

Plant scenario (fractions of the ROM training half-range around its centre): blast temperature
sine (6 h period), PCI step up at 2 h, O2 step up at 5 h, blast-rate sine (4 h), slow random wander on
everything else; hidden softening temperature falls 30 K over 10 h; tap sensors (`kind: tap`) only
every 120 min; the middle wall thermocouple gets a bias of 6 std (its noise and the ROM error there
combined) from 240 min (`--fault-at`, `--fault-bias`). Like a furnace, the readings follow a first-order
lag of the inputs (`--lag`, 1 h), while `u` carries the raw inputs; the twin averages the measured inputs
over the same 1 h (`tau_u` in twin.py; a plant lag of 30 min to 2 h is tolerated). With an instant plant (`--lag 0`) every input step and the sines
look like a calibration change to the twin: false flags and calibration jumps (see `trial_report.md`).

## Protocol (CONTRACT.md section 4)

JSON text frames. Server -> client:

- `meta`, once on connect:
  `{"type":"meta","r":[nr],"z":[nz],"mask":[[0/1] x nr] x nz,"fields":[...],"kpis":[...],
  "sensors":[{"id","kind","r","z","unit"}],"inputs":[in_* names],"cal":[cal_* names],
  "bounds":{name:[lo,hi]},"default_fields":[...],"field_units":{field:unit},"kpi_units":{kpi:unit}}`
  (additions, ignore what you do not use: `bounds` ranges for what-if sliders, `default_fields` the fields
  streamed until the client selects others, units derived from the names: `u_*` m/s, else by suffix
  `_C` C, `_bar` bar, `_pct` %, `_m` m, `_kg_tHM` kg/tHM, `_MW` MW, `_t_per_day` t/d, otherwise `-`
  (dimensionless or unknown). Sensors carry their own `unit`.)
- `state`, every tick, to every client:
  `{"type":"state","t":s,"inputs":{},"inputs_measured":{},"cal_mean":{},"cal_std":{},"kpis_mean":{},"kpis_std":{},
  "fields":{name:"<base64>"},"sensors":[{"id","measured","predicted","z_score","fault"}]}`.
  `inputs` are what the twin computed with (the measured inputs averaged over 1 h), `inputs_measured`
  the raw readings (records replay from these). `measured`/`z_score` are `null` when the sensor gave no
  reading this tick (taps); every non-finite number is sent as `null`.

Client -> server:

- `{"type":"fields","names":["T_solid_C","P_bar"]}` selects the streamed fields (default
  `meta.default_fields`: those of `T_solid_C, T_gas_C, P_bar, softening, x_CO` the ROM has). Append `_std` for the twin's uncertainty of a field
  (`"T_solid_C_std"`). Acknowledged with `{"type":"fields","names":[...]}`.
- `{"type":"whatif","inputs":{"in_blast_temp_C":1200}}` -> `{"type":"whatif", ...state layout...}`,
  forecast with the current calibration estimate; `inputs` in the reply = the twin's averaged inputs with
  the changes on top, exactly what the forecast used (re-sending the streamed `inputs` changes nothing).
  Values must lie inside `meta.bounds`.
- Anything invalid -> `{"type":"error","message":"..."}`; the connection stays open.

Sizes: meta ~10 kB; state ~7.7 kB per field (base64 of nz*nr*4 = 5760 bytes) + ~2-9 kB (depends on the number of KPIs), so ~40-48 kB with
the 5 default fields. A slow client is never waited for: it just skips to the latest state.

### Fields in C# (Unity)

Each field is `nz * nr` little-endian float32, row-major `(nz, nr)`: value of cell `(j, i)` at
index `j * nr + i`, `j` = axial index (z up from the hearth floor, `meta.z[j]` in m), `i` = radial index
(`meta.r[i]` in m from the axis). Cells with `meta.mask[j][i] == 0` are outside the furnace and are NaN.
The model is axisymmetric: mirror `r` to `-r` (or revolve it) for the full cross-section.

```csharp
float[] DecodeField(string b64, int nz, int nr) {
    byte[] bytes = System.Convert.FromBase64String(b64);
    var v = new float[nz * nr];
    System.Buffer.BlockCopy(bytes, 0, v, 0, bytes.Length);   // little-endian on all Unity targets
    return v;                                                  // v[j * nr + i], float.IsNaN outside the mask
}
// e.g. var tex = new Texture2D(nr, nz, TextureFormat.RFloat, false) { filterMode = FilterMode.Point };
// tex.SetPixelData(v, 0); tex.Apply();   row j = height z[j]. No mipmaps and point filtering, so the NaN
// cells outside the mask do not bleed into their neighbours (or replace NaN before the upload).
```
Any WebSocket client works (e.g. `System.Net.WebSockets.ClientWebSocket`, or NativeWebSocket for WebGL);
parse the JSON with Newtonsoft.Json (`JObject`), since `fields`/`kpis_mean` are name-keyed dictionaries.
Cell edges for meshes: midpoints between neighbouring centres in `r` and `z`, the axis at `r = 0`.

# Live-service trial (step 7)

The server used the real parts (startup log): ROM `twin/rom/model.pkl` (retrained 12-23 on 288 cases;
18 inputs, 22 fields, 17 KPIs), `twin/fusion/sensors.json` (26 sensors) and Twin `twin/fusion/twin.py`
(with the A3/A4 fault-test fixes, `tau_u` = 1 h). `client_test.py`: 25/25 checks pass (24 + the new units check).
The old 24-check test also passes against the new server, so the new meta keys are backward compatible.

## Settings and commands

Seed 0, 64 members. 1 s tick = 10 simulated min, 60 ticks = 10 h. README scenario: PCI step at 2 h,
O2 step at 5 h, blast-temperature and blast-rate sines, hidden softening temperature -30 K over the run.
Fault on TC_wall_13m from 240 min, 6 std of (sensor noise + ROM std) = +376 K (the ROM std there is ~62 K).
```
python twin/service/server.py --speed 600 --minutes 600 --record after.jsonl            # ~1 min
python twin/service/server.py --speed 600 --minutes 600 --record before.jsonl --lag 0   # old plant
python twin/service/trial.py after.jsonl
```

## Results

Calibration figures are fractions of each `cal_*` range. Ranges in a cell cover the 5 parameters.

| | before: instant plant | after: 1 h lag | after, +81 K fault | after, 5 min steps | after, 1 min steps |
|---|---|---|---|---|---|
| fault flagged after | 20 min | 20 min | 20 min | 10 min | 2 min |
| fault still flagged afterwards | 43 % of ticks | 100 % | 100 % | 100 % | 100 % |
| false flags on the faulty TC before the fault | 0 | 0 | 0 | 0 | 0 |
| false flags on healthy sensors (sensor-ticks) | 117 on 8 sensors | 13, all TC_wall_3m | 13 | 0 | 0 |
| ticks with any healthy sensor flagged | 38 / 60 | 13 / 60 | 13 / 60 | 0 / 120 | 0 / 600 |
| truth within 2 std (each cal) | 100 % | 100 % | 100 % | 100 % | 100 % |
| largest one-tick move of a cal mean | 0.064-0.082 | 0.010-0.020 | 0.010-0.020 | 0.006-0.020 | 0.005-0.008 |
| largest cal error during the run | 0.13-0.32 | 0.07-0.16 | 0.07-0.16 | 0.07-0.16 | 0.07-0.16 |
| step time median / p90 / max | 95 / 119 / 138 ms | 92 / 115 / 314 ms | 93 / 116 / 138 ms | 96 / 119 / 140 ms | 91 / 123 / 183 ms |

How the variant columns were run: +81 K is `--fault-bias 1.3`. 5 min steps is `--speed 1500 --tick 0.2`. 1 min steps is `--speed 300 --tick 0.2`.
Results depend only on the simulated step `speed * tick`, not on the real-time pace.

End calibration error after the trial (after run): softening +0.096, melting -0.005, voidage +0.007,
wall h +0.095, liquid htc -0.092. The softening temperature is barely identifiable (step 6: SNR 0.5). Its
estimate moves about 5 K while the hidden truth drifts 30 K, but the truth stays inside the 2 std band.

KPI std over the after run, min..max (end): hot metal T 32.7..39.4 (33.5) C, [Si] 0.36..0.61 %,
pressure drop and blast pressure 0.166..0.243 bar, top gas T 7.7..16 C, eta CO 1.6..2.7 %, top CO / CO2 / H2
0.78..1.37 / 0.64..1.29 / 0.07..0.18 %, cohesive zone top / bottom 2.2..3.1 / 0.8..1.0 m, total fuel 6.1..8.6
and coke rate 5.5..8.4 kg/tHM, heat loss 1.2..1.9 MW, raft T 14.5..25.5 C, hot metal 46..67 t/d, eta H2 1.2..2.5 %.
The floor is the ROM's own std times `rom_inflate` 2 (at mid inputs: HMT 31.8 C, dP 0.174 bar). Calibration
cannot shrink this band. Only a better ROM can.

## What changed and why

- `plant_replay.py`: the readings now come from a first-order lag of the inputs (tau 1 h, `w = min(1, dt / tau)`).
  `u` still carries the raw inputs. The reason is that twin.py (A3) averages the measured inputs over `tau_u` = 1 h,
  while the old plant responded instantly. Every step and both sines then looked like a calibration change:
  - top_CO reached z = 4.3..4.7 within 10-30 min of the PCI step.
  - TC_wall_3m, top_CO and top_CO2 were flagged from 140 min (until 240-370 min).
  - The melting-temperature error grew from 0.00 to +0.32 of its range between 120 and 210 min, and only came
    back to +0.04 by 340 min.
  - At the O2 step (300 min) the twin's "plant changed" branch fired and cleared all jump-test baselines.
    After that only the innovation test (z 2-4.5, limit 4) watched the faulty TC_wall_13m, and its flag
    dropped at 400 min (43 %).

  `--lag 0` reproduces the old plant exactly (identical u, y and truth on all 60 ticks).
- `server.py`: new meta keys `field_units` and `kpi_units`. `default_fields` now lists only fields the ROM has.
  Tested with a ROM without x_CO: the old code raised `KeyError` in publish, which stops the tick loop.
  Record lines carry `truth.fault_id`, `fault_at`, `fault_bias` and `step_ms`. New option `--lag`.
- `client_test.py`: a units check. `trial.py`: new.

## Remaining false flags: TC_wall_3m (twin.py, not changed here)

The jump test flags TC_wall_3m while its innovation z is 0.0-0.2. This happens only at 10 min steps (210-420 min),
not at 5 or 1 min steps. Replaying the record through the Twin (it reproduces all 60 ticks) shows the cause:
- The jump test's scale `sqrt(v + sigma^2)` shrank to 11.6 K (sigma 10 K) in the quiet first 2 h and froze at 140 min.
- After the PCI step the reading there swings by about 700 K over the run, and the forecast spread grows
  to 55-196 K. Normal step-to-step innovations of 40-80 K then exceed 4 x 11.6 K.
- The baseline froze at 140 min, when the PCI step first pushed |zj| above 2.5 (the A4 gate, zj = 3.3), and
  stays frozen while `bad > 0` (the rule from before A4) until 480 min.

A fix belongs in twin.py, for example adding the current forecast spread to the jump-test variance.

A related twin.py risk showed up in the before run. A "plant changed" reset also clears the baseline of a sensor
that is already flagged. Where the ROM std is large, the z test cannot hold the flag on its own, so the fault
is dropped, and the restarted baseline then takes the biased reading as normal.

## Live demo in Unity

Step time per tick (plant + Twin, server log) is a median of 92 ms, p90 ~120 ms and max 140-180 ms, with one 314 ms outlier.
A state frame is 43 kB with the 5 default fields, and meta is 10 kB.
- Recommended: `python twin/service/server.py --speed 300`. That is 1 state/s, 5 simulated min per tick and the
  10 h scenario in 2 min: PCI step at 24 s, fault at 48 s (flagged 2 ticks later), O2 step at 60 s.
  The trial had no false flags at this step.
- Smoother: `--speed 600 --tick 0.5`, the same 5 min step at 2 states/s. Keep the tick at 0.25 s or more.
- Avoid `--speed 600` with a 1 s tick (10 min steps) for the demo because of the TC_wall_3m flags. The default
  `--speed 60` (1 min steps) also works, but the scenario then takes 10 min.
- These results need the plant's lag to equal the twin's `tau_u` (both exactly 1 h here). Review rerun at 5 min
  steps: `--lag 30` gave 115 and `--lag 120` 106 healthy false flags instead of 0 (TC_wall_3m, TC_wall_5.5m; with
  `--lag 30` also top_CO/CO2), and with `--lag 120` the melting-temperature truth was within 2 std on only 41 % of
  ticks. The fault was still caught after 10 min. On the real plant, set `tau_u` from its measured response first.

## How to rerun

Run the commands above, plus the variant options from the results section. Each run is deterministic (seed 0).
Use another `--port` if 8765 is busy. trial.py takes the sensor list, `cal_*`, KPIs and units from the record,
and nothing is tied to the 24 x 60 mesh, so the same commands work on the real plant's ROM and sensors.

# Live-service trial (step 7)

The server used the real parts (startup log): ROM `twin/rom/model.pkl` (retrained 12-23 on 288 cases;
18 inputs, 22 fields, 17 KPIs), `twin/fusion/sensors.json` (26 sensors) and Twin `twin/fusion/twin.py`
(A3-A5 plus the F1-F3 fix of 12-28, `tau_u` = 1 h). Rerun 12-28 with that twin. `client_test.py`: 25/25 checks
pass (24 + the units check). The old 24-check test also passes, so the step-7 meta keys are backward compatible.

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
| fault flagged after | 0 min (1) | 20 min | 20 min | 10 min | 2 min |
| fault still flagged afterwards (2) | 89 % of ticks | 97 % | 97 % | 99 % | 100 % |
| false flags on the faulty TC before the fault | 1 | 0 | 0 | 0 | 0 |
| false flags on healthy sensors (sensor-ticks) | 110 on 6 sensors | 0 | 0 | 0 | 0 |
| ticks with any healthy sensor flagged | 35 / 60 | 0 / 60 | 0 / 60 | 0 / 120 | 0 / 600 |
| truth within 2 std (each cal) | 100 % | 100 % | 100 % | 100 % | 100 % |
| largest one-tick move of a cal mean | 0.041-0.059 | 0.010-0.014 | 0.010-0.014 | 0.006-0.010 | 0.003-0.005 |
| largest cal error during the run | 0.12-0.26 | 0.07-0.15 | 0.07-0.15 | 0.07-0.16 | 0.07-0.16 |
| step time median / p90 / max | 81 / 98 / 135 ms | 79 / 103 / 163 ms | 81 / 113 / 142 ms | 76 / 103 / 176 ms | 78 / 99 / 181 ms |

(1) TC_wall_13m was already flagged one tick before the fault (the instant plant's own transient), so it counts as
caught at once. (2) The flag restarts at 600 min, 6 h after the sensor turned suspect (`t_exp`, A5).
On 12-23, before the fix: before 117 false flags on 8 sensors and the fault held on 43 %; after and +81 K 13 each,
all TC_wall_3m; largest one-tick cal move up to 0.082 (before) and 0.020; largest cal error 0.13-0.32 (before).

How the variant columns were run: +81 K is `--fault-bias 1.3`. 5 min steps is `--speed 1500 --tick 0.2`. 1 min steps is `--speed 300 --tick 0.2`.
Results depend only on the simulated step `speed * tick`, not on the real-time pace.

End calibration error after the trial (after run): softening +0.102, melting +0.018, voidage +0.004,
wall h +0.120, liquid htc -0.100. The softening temperature is barely identifiable (step 6: SNR 0.5). Its
estimate moves about 4 K while the hidden truth drifts 30 K, but the truth stays inside the 2 std band.

KPI std over the after run, min..max (end): hot metal T 32.9..39.4 (33.7) C, [Si] 0.36..0.61 %,
pressure drop and blast pressure 0.166..0.243 bar, top gas T 7.8..16 C, eta CO 1.6..2.7 %, top CO / CO2 / H2
0.78..1.37 / 0.64..1.29 / 0.07..0.18 %, cohesive zone top / bottom 2.2..3.1 / 0.8..1.0 m, total fuel 6.1..8.6
and coke rate 5.5..8.4 kg/tHM, heat loss 1.2..1.9 MW, raft T 14.5..25.5 C, hot metal 46..67 t/d, eta H2 1.2..2.5 %.
The floor is the ROM's own std times `rom_inflate` 2 (at mid inputs: HMT 31.8 C, dP 0.174 bar). Calibration
cannot shrink this band. Only a better ROM can.

## What changed in step 7 (12-23) and why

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

## F1-F3 fix in twin.py (12-28)

The step-7 review found three twin.py problems. The fix, chosen from four designs on 22 replayed records and the
70 solver cases (`twin/fusion/experiment_report.md`), removes all three here:
- F1, TC_wall_3m flagged at 10 min steps: the jump test's scale shrank to 11.6 K in the quiet first 2 h and froze,
  so normal 40-80 K innovations after the PCI step tripped it. It now has a floor (the noise of innovation minus
  baseline): 13 -> 0 false flags in after and +81 K.
- F2, a "plant changed" reset dropped a flagged fault: flagged sensors whose jump the lag cannot explain keep
  their baseline. In before the fault is held on 89 % of ticks instead of 43 %.
- F3, a plant lag other than `tau_u` gave false flags: the forecast change between inputs averaged over
  `tau_u` / 2 and 2 `tau_u` counts as model error, and the jump test allows for it when the other sensors show
  the same lag (lag 30 and 120 min: see below).

Remaining: an instant plant (`--lag 0`) is outside that factor-2 band. Each input step still looks like a
calibration change, so sensors are flagged for 1-3 h after the PCI and O2 steps: 110 sensor-ticks on 6 sensors
(12-23: 117 on 8). On four other lag-0 test records the fix gave more false flags than before (606 vs 470),
because a sensor flagged before a "plant changed" step can keep its flag until `t_exp` (6 h). On the real plant,
fit `tau_u` (per sensor kind if needed) before relying on the flags of fast sensors (blast pressure, top gas).

## Live demo in Unity

Step time per tick (plant + Twin, server log, 12-28) is a median of 76-81 ms, p90 ~100-115 ms and max 135-180 ms.
A state frame is 43 kB with the 5 default fields, and meta is 10 kB.
- Recommended: `python twin/service/server.py --speed 300`. That is 1 state/s, 5 simulated min per tick and the
  10 h scenario in 2 min: PCI step at 24 s, fault at 48 s (flagged 2 ticks later), O2 step at 60 s.
  The trial had no false flags at this step.
- Smoother: `--speed 600 --tick 0.5`, the same 5 min step at 2 states/s. Keep the tick at 0.25 s or more.
- `--speed 600` with a 1 s tick (10 min steps) is clean too since the 12-28 fix (it had 13 TC_wall_3m flags). The
  default `--speed 60` (1 min steps) also works, but the scenario then takes 10 min.
- The plant's lag may differ from the twin's `tau_u` (1 h) by a factor of 2. At 5 min steps
  (`--speed 1500 --tick 0.2 --lag 30`, or `--lag 120`) there are 0 healthy false flags (12-23: 115 and 106), the
  melting-temperature truth stays within 2 std on 100 % of ticks (12-23 at `--lag 120`: 41 %), and the fault is
  still caught after 10 min. `--lag 0` is outside that band (see above). On the real plant, set `tau_u` from its
  measured response first.

## How to rerun

Run the commands above, plus the variant options from the results section. Each run is deterministic (seed 0).
Use another `--port` if 8765 is busy. trial.py takes the sensor list, `cal_*`, KPIs and units from the record,
and nothing is tied to the 24 x 60 mesh, so the same commands work on the real plant's ROM and sensors.

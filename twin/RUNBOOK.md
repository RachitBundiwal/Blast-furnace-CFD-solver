# Twin runbook: rerun the whole cycle

For whoever reruns the twin after the plant calibration or on the real plant's geometry, on this Windows PC.
Run every command in PowerShell from the repo root: `cd "$env:USERPROFILE\Desktop\2D Solver R7"`.
Times were measured on this PC unless marked "est.". Reference numbers are those of 2026-12-28 (commit c4a20bf).
Interfaces between the parts: [CONTRACT.md](CONTRACT.md).

## 1. The cycle

```
solver cases  ->  dataset  ->  ROM          ->  twin experiment     ->  live service  ->  Unity viewer
generate.py       merge.py     train.py         twin_experiment.py      server.py         twin/unity
                               evaluate.py
```

| Part | Script | Output |
|---|---|---|
| Solver cases | `twin/data/generate.py` (runs `cpp/build/bf2d_run.exe`) | `twin/data/runs/case_NNNN/` |
| Dataset | `twin/data/merge.py` | `twin/data/dataset/cases.csv`, `fields.npz` |
| ROM | `twin/rom/train.py`, `twin/rom/evaluate.py` | `twin/rom/model.pkl`, `eval_report.md`, `eval_maps.png` |
| Twin experiment | `twin/fusion/twin_experiment.py` (+ `--rom-truth`) | `twin/fusion/experiment_report.md`, `experiment_report_romtruth.md`, `figs/` |
| Live service | `twin/service/server.py`, `client_test.py`, `trial.py` | `ws://localhost:8765` |
| Unity viewer | `twin/unity/trial.py` or the Unity editor | `twin/unity/Build/Windows/BFTwinViewer.exe`, `twin/unity/Build/WebGL/` |

Not in git, so keep copies: `twin/data/runs/`, `twin/data/dataset/`, `twin/rom/model.pkl`, `twin/unity/Build/`.

| What changed | Rerun | Not needed |
|---|---|---|
| Calibration: base parameters, `CAL` ranges or solver code | all of section 3, from an empty `runs/` (section 4) | Unity rebuild |
| Geometry or mesh | section 5, then all of section 3 | Unity rebuild: the viewer builds its mesh from the stream |
| Sensors (`sensors.json`) | 3.6, 3.7, 3.8 self-test (1) | 3.1-3.5 |
| Only `tau_u`, `model_sigma` or `rom_inflate` (twin.py) | 3.6, 3.7 | 3.1-3.5, 3.8 |
| Viewer code only (`twin/unity`) | 3.8 | every Python step |

(1) A sensor on a quantity the ROM lacks needs it in `FIELDS` (merge.py) or `KPIS` (train.py), then 3.3 and 3.4.

## 2. Prerequisites and one-time setup

| Tool | Where / how | Check |
|---|---|---|
| Python 3.11, per user | `%LOCALAPPDATA%\Programs\Python\Python311`. Packages: `python -m pip install numpy scipy pandas scikit-learn matplotlib websockets` (12-28: numpy 2.4.6, scipy 1.17.1, pandas 3.0.6, scikit-learn 1.9.1, matplotlib 3.10.9, websockets 17.2) | `python -c "import numpy, scipy, pandas, sklearn, matplotlib, websockets"` |
| MSYS2 UCRT64, the solver's compiler | `C:\msys64`; install steps in cpp/README.md, section Build | `Test-Path C:\msys64\ucrt64\bin\g++.exe` |
| Unity 6000.7.1f1 | You install it in Unity Hub. Hub install location `%USERPROFILE%\Unity\Editors` (Program Files needs admin). Module: Web Build Support (for WebGL); the Windows (Mono) player comes with the editor. Activate the Unity Personal licence in the Hub (batch mode is allowed). | `Test-Path "$env:USERPROFILE\Unity\Editors\6000.7.1f1\Editor\Unity.exe"` |
| .NET SDK 10, per user | `%LOCALAPPDATA%\Microsoft\dotnet\dotnet.exe`. Always call it by this full path: the `dotnet` on PATH has no SDK. | `& "$env:LOCALAPPDATA\Microsoft\dotnet\dotnet.exe" --list-sdks` shows 10.0.405 |
| Chrome | `C:\Program Files\Google\Chrome\Application\chrome.exe`, for the WebGL page | |
| Disk | `twin/data/runs` takes ~2.1 MB per case, ~2 GB per 1000 | |

Heavy jobs (train, evaluate, twin_experiment): below-normal priority and few BLAS threads keep the PC usable.
```powershell
$env:OPENBLAS_NUM_THREADS = "2"; $env:OMP_NUM_THREADS = "2"         # once per PowerShell window
cmd /c start "" /belownormal /b /wait python twin/rom/evaluate.py    # same pattern for any script
```
`start /b` ignores Ctrl+C (stop with Ctrl+Break) and does not pass the exit code on: read the last printed lines.
generate.py and rom/study/run_all.py lower their own child processes. Run one heavy job at a time.

## 3. Steps

| Step | Time | Output | Worked if |
|---|---|---|---|
| 3.1 Build and check the solver | 3 s unchanged, 45-60 s rebuild; tests 12 s; base case ~1 min | `cpp/build/bf2d_run.exe` | `==> up to date` or `==> done`; `failed: 0`; base case `CONVERGED`, exit 0 |
| 3.2 Generate cases | ~12 h per 400 cases, ~31 h per 1000 (est., 12-22 rate) | `twin/data/runs/` | pre-flight `converged : 1` in all 8 logs; full run ends at `[N/N, ...]` |
| 3.3 Merge | ~2 min (est.) | `twin/data/dataset/` | it prints `N cases (M converged), mesh ...` |
| 3.4 Train, evaluate | ~20 min + ~1 min (est.) | `twin/rom/model.pkl`, `eval_report.md` | `within 2 std` near 0.95; `predict()` under 50 ms |
| 3.5 ROM study (optional) | 40-60 min | `twin/rom/study/out/` | every script `ok` |
| 3.6 Twin experiment | ~14 min per run, 2 runs | `twin/fusion/experiment_report*.md`, `figs/` | `ROM = ROM` (not `StubROM`), then `report written` |
| 3.7 Service checks | ~2 min | console, a record file | `25/25 checks passed`; the trial flags the fault |
| 3.8 Viewer | build 4 min (WebGL 8 min), self-test under 1 min | `twin/unity/Build/`, `twin/unity/trials/` | `autotest PASSED (player exit 0)` |

### 3.1 Build and check the solver
```powershell
$env:MSYSTEM = "UCRT64"; & C:\msys64\usr\bin\bash.exe -lc "cd '$((Get-Location).Path -replace '\\','/')/cpp' && ./build.sh"
cpp\build\bf2d_tests.exe                                                                     # 12 s
cpp\build\bf2d_run.exe --params twin\data\base_24x60.txt --log-level WARNING --output $env:TEMP\bf2d_base; $LASTEXITCODE
```
- Build: `==> up to date` when no source changed (~3 s), else `==> done in N s` (45-60 s). In VS Code: Ctrl+Shift+B (task "bf2d: build").
- Tests end with `passed: 276    failed: 0` (12-28; the count may grow).
- Base case (the file every case starts from): the report's `status` line says `CONVERGED` and the exit code is 0 (4 = not
  converged). 12-28: 9294 iterations, 61 s at 2 threads.
  `$env:TEMP\bf2d_base\plots.html` shows residuals, profiles and maps. Always give `--output`: the file's own `output_dir` points outside the repo.
- Never rebuild while generate.py runs: Windows locks the running `bf2d_run.exe` and the build fails with "Permission denied".

### 3.2 Generate solver cases
Pre-flight after any solver or base-file change: 8 cases into a temp folder (merge.py never reads it). Delete the old
folder first: its finished cases would be skipped, and nothing tested.
```powershell
Remove-Item -Recurse -Force $env:TEMP\bf2d_preflight -ErrorAction SilentlyContinue
python twin/data/generate.py --n 8 --workers 8 --threads 2 --out $env:TEMP\bf2d_preflight   # ~20-30 min (est.)
Select-String -Path $env:TEMP\bf2d_preflight\case_*\run.log -Pattern "converged :"         # "converged : 1" per case
```
Full run (output `twin/data/runs/case_NNNN/`: params.txt, run.log, cases.csv, cells.csv, manifest.json). 12-28: the 1000
cases are on hold until the lower-zone fix and the calibration, then run from an empty `runs/` (section 4).
```powershell
python twin/data/generate.py --n 1000 --workers 8 --threads 2    # ~31 h; --n 400: ~12 h
```
- Each case is `bf2d_run --sweep 1 --sweep-seed 1000+k` on the base file (`--base`): one random operating point, closed to its
  hot-metal target, with the 5 calibration parameters from a Latin hypercube over `CAL` in generate.py. Each solver runs at below-normal priority.
- Defaults without flags: `--n 400 --workers 6 --threads 4 --out twin/data/runs --base twin/data/base_24x60.txt`.
- One line per case: `case   12 exit 0     846 s   [7/1000, 2400 s]`. With 8 running, one case takes 1-31 min, mean 14 (12-22: 60 cases in 1.85 h).
  `exit 1` (none so far): the case failed or was rejected (`sweep_case_failed`/`_rejected` in its run.log). It still counts
  as done (its seed would fail again) and has no cases.csv: merge.py skips it with `skip case_NNNN: no result ...`.
- Resumable: run the same command again after a stop, sleep or reboot. Finished cases print `skip`; a case without `sweep complete`
  in its run.log starts again. Keep `--n` and `--base` unchanged: the design depends on `--n`, and all cases must start from one
  base file. To add cases later, raise `--n` (12-22: `--n 460` added cases 400-459).
- Convergence is counted at the merge; train.py filters on it.

### 3.3 Merge
```powershell
python twin/data/merge.py      # ~2 min (est.) -> twin/data/dataset/cases.csv, fields.npz
```
It prints `460 cases (403 converged), mesh 60x24, 1231 active cells` (12-28). It holds every cell table in memory (~0.8 GB at 460
cases, ~1.7 GB at 1000, est.). Safe to rerun at any time: it takes every finished case.

### 3.4 Train and evaluate the ROM
```powershell
$env:OPENBLAS_NUM_THREADS = "4"; $env:OMP_NUM_THREADS = "4"
cmd /c start "" /belownormal /b /wait python twin/rom/train.py       # ~20 min -> twin/rom/model.pkl
cmd /c start "" /belownormal /b /wait python twin/rom/evaluate.py    # ~1 min (est.) -> twin/rom/eval_report.md, eval_maps.png
```
train.py prints the case filter, then the model (12-28):
```
train: 368 cases, 42 not converged, 0 energy transient > 3 %, 38 still moving at the stop, 118 kept with plausibility warnings
constant, dropped: ['in_top_pressure_Pa']
288 training cases, 18 inputs, 22 fields, 17 KPIs, ... s -> ...\twin\rom\model.pkl
```
GP fitting time grows about as n^2.4 (rom/study/README.md): ~2-4 h at ~630 training cases, i.e. 1000 generated (est.).
Test cases (`case_id % 5 == 0`) are never trained on. In `eval_report.md` read:
- the header: test and training case counts; `predict() on 100 rows`, target under 50 ms (CONTRACT.md; 12-28: 48.1 ms);
- Fields: `RMSE % of range`, and `within 2 std` (about 0.95 means honest error bars);
- KPIs: `R2` and `within 2 std`;
- Learning curve: if R2 still rises in the last row, more cases would help.

### 3.5 ROM study (optional)
```powershell
python twin/rom/study/run_all.py    # 40-60 min -> twin/rom/study/out/ (git-ignored)
```
It runs 18 scripts one after another at below-normal priority with 4 BLAS threads, and prints `<script> ok <s> s` for each.
After a failure, restart from that script: `python twin/rom/study/run_all.py twin/rom/study/out step5_fig`. What each script
answers: [rom/study/README.md](rom/study/README.md).

### 3.6 Twin experiment
```powershell
$env:OPENBLAS_NUM_THREADS = "2"; $env:OMP_NUM_THREADS = "2"
cmd /c start "" /belownormal /b /wait python twin/fusion/twin_experiment.py               # ~14 min -> experiment_report.md, figs/*.png
cmd /c start "" /belownormal /b /wait python twin/fusion/twin_experiment.py --rom-truth   # ~14 min -> experiment_report_romtruth.md, figs/romtruth_*.png
```
The held-out solver cases play the plant, and the twin sees only noisy sensors (`sensors.json`). With `--rom-truth` the ROM is the
plant (a perfect model), which separates the filter from the ROM error. Each run prints `<n> test cases, ROM = ROM` (12-28: 70),
then `report written`. `ROM = StubROM` means model.pkl is missing. The run time grows with the test cases (~150 at 1000
cases: ~30-60 min per run, est.).

| Report part | Number | Meaning | 12-28 solver truth | 12-28 ROM truth |
|---|---|---|---|---|
| header | test cases outside the training box | the ROM extrapolates there | 8 of 70 | 8 of 70 |
| (a) static | cal error after 6 h, fraction of range | guessing gives 0.25-0.33 | voidage 0.062, others 0.22-0.25 | voidage 0.040, others 0.15-0.26 |
| (a) | truth within +-2 sigma | ~95 % = honest band | 81-93 % | 89-99 % |
| (a) | T_solid RMSE: prior, fused (6 h), ROM at true cal | fused near the ROM floor or below | 100.2, 82.67, 86.13 K | 54.2, 23.69, 0 K |
| Identifiability | combined SNR per parameter | >> 1: the sensors see it | voidage 10.6, melting 3.9, liquid htc 2.8, wall h 1.6, softening 0.5 | same |
| (b) tracking | T_solid RMSE, first step after a switch -> 6 h later | recovery | 159.9 -> 86.33 K | 145.7 -> 27.27 K |
| (c) fault | +80 K on one wall TC: cases flagged, delay | fault test | 67/70, median 20 min, max 150 min | same |
| (c) | steps with another sensor flagged, per 36-step (6 h) run | false alarms | 0.6 (fault-free runs 1.0) | 0.6 (0.4) |

### 3.7 Live service
```powershell
python twin/service/server.py --speed 300      # demo pace: 1 state/s, 5 simulated min per tick; Ctrl+C stops it
python twin/service/client_test.py             # second window, server running: "25/25 checks passed", ~8 s
start twin\service\viewer.html                 # browser viewer, connects to ws://localhost:8765
```
The server is up in 3-5 s. Its startup log (time-stamped; 12-28 values) says which parts are real; `stub` on a line means
that part failed to load, and why:
```
ROM: real twin/rom/model.pkl (18 inputs, 22 fields)
sensors: twin/fusion/sensors.json (26)
Twin: real twin/fusion/twin.py
26 sensors, fault scripted on TC_wall_13m at 240 min; meta 10 kB
serving ws://localhost:8765  (tick 1.0 s = 5 simulated min)
```

| server.py option | Default | Meaning |
|---|---|---|
| `--port`, `--host` | 8765, localhost | `--host 0.0.0.0` accepts other machines (open the port in the firewall) |
| `--speed`, `--tick` | 60, 1.0 | simulated s per real s; real s per tick. Results depend only on `speed * tick`. |
| `--minutes` | none | stop after this many simulated minutes |
| `--record FILE` | none | write meta, every state and the hidden truth as JSON lines |
| `--lag` | 60 | response time of the synthetic plant, simulated min (0 = instant) |
| `--fault-at`, `--fault-bias` | 240, 6 | scripted wall-TC fault: start minute, size in std of noise + ROM error |
| `--seed`, `--stub` | 0, off | plant seed; force the stand-in ROM and Twin |

Trial on a record (deterministic, seed 0):
```powershell
python twin/service/server.py --speed 600 --minutes 600 --record $env:TEMP\after.jsonl   # ~1 min, stops by itself
python twin/service/trial.py $env:TEMP\after.jsonl                                       # seconds, console summary
```
Compare with column "after: 1 h lag" of [service/trial_report.md](service/trial_report.md) (the 12-28 rerun matched it, except step times):
```
fault: TC_wall_13m +376 from 240 min: flagged after 20 min, then on 97% of ticks
false flags on TC_wall_13m before the fault: 0 ticks
false flags on healthy sensors: 0 sensor-ticks
```
and `truth within 2 std on 100% of ticks` for every `cal_*`. After a retrain the numbers move: it worked if the fault is
flagged, healthy sensors show (almost) no false flags and each `cal_*` stays within 2 std on most ticks.
Variants from trial_report.md: `--lag 0` (instant plant, outside the twin's factor-2 lag band: 110 false flags on 6 sensors
are expected), `--speed 1500 --tick 0.2 --lag 30` or `--lag 120` (0 false flags), `--fault-bias 1.3` (+81 K fault).

### 3.8 Unity viewer
The viewer reads the mesh, fields, sensors and inputs from the stream, so a new ROM, calibration, geometry or sensor list needs no
rebuild. Rebuild after viewer code changes or on a fresh clone. Before a batch build, close the Unity editor (one Unity per
project) and any running `BFTwinViewer.exe`.

| Task | Command | Time | Worked if |
|---|---|---|---|
| Build the Windows player, then self-test | `python twin/unity/trial.py --build` | ~4 min (+ ~3.6 min import on a fresh clone) + under 1 min | `autotest PASSED (player exit 0)`, exit code 0 |
| Self-test only | `python twin/unity/trial.py` | under 1 min | same; autotest.json, 5 screenshots and logs in `twin/unity/trials/<timestamp>/` |
| Build in the editor | Unity Hub > Add project from disk > `twin/unity/BFTwinViewer`; menu BF Twin > Build Windows Player, or Build WebGL | 4 min, 8 min | `twin/unity/Build/Windows/BFTwinViewer.exe`, `twin/unity/Build/WebGL/` |
| Run the player | `twin\unity\Build\Windows\BFTwinViewer.exe -twinUrl ws://localhost:8765` (that URL is the default) | | status connected, furnace coloured |
| WebGL in Chrome | `python -m http.server 8000 --directory twin/unity/Build/WebGL`, then open `http://localhost:8000/?ws=ws://localhost:8765` | | the same view in the browser tab |

trial.py starts its own server (`--port 8769`, `--speed 600`, fault at `--fault-at 60` min) and runs the player's self-test: a
viewer window opens briefly, `--seconds 180` is the longest wait for the fault. Then it stops that server. `--unity <Unity.exe>`
is for another editor; the default is `%USERPROFILE%\Unity\Editors\<version in ProjectVersion.txt>\Editor\Unity.exe`.

Checks without Unity:
```powershell
$dotnet = "$env:LOCALAPPDATA\Microsoft\dotnet\dotnet.exe"
& $dotnet build twin/unity/dotnet/BFTwinCheck -c Release                                          # ~7 s -> BFTwinCheck/bin/Release/net10.0/
& $dotnet twin/unity/dotnet/BFTwinCheck/bin/Release/net10.0/BFTwinCheck.dll --fixture twin/unity/dotnet/BFTwinCheck/fixture.jsonl   # "26/26 checks passed", <1 s
& $dotnet twin/unity/dotnet/BFTwinCheck/bin/Release/net10.0/BFTwinCheck.dll --url ws://localhost:8765 --seconds 20                 # server running: "29/29", ~27 s
& $dotnet build twin/unity/dotnet/UnityCompileCheck -c Release --no-incremental -p:Part=player      # ~5 s each; then -p:Part=webgl, -p:Part=editor
```
UnityCompileCheck compiles the viewer scripts against the installed editor: expect `0 Warning(s)` and `0 Error(s)` for each part.

## 4. Rerun after calibration

What changes:
1. The calibrated solver parameters go into `twin/data/base_24x60.txt`, the base of every case (`key = value`, SI units,
   temperatures in K, unless the key names its unit, e.g. `blast_rate_Nm3_min`; `bf2d_run --write-params <file>` lists
   every key). Its calibration keys (those in `CAL`) and `output_dir` are ignored, because generate.py sets them per case;
   generate.py stops at the start if one of them is missing from the file (a misspelt key would be ignored by the solver).
2. New ranges for the calibration parameters, or a parameter added or dropped: `CAL` in `twin/data/generate.py`, the only
   copy (merge.py writes the `cal_*` columns from it, train.py takes every `cal_*` column, twin.py takes its prior ranges
   from it). Then update the table in CONTRACT.md section 1, which only documents it.
3. Solver code changes (e.g. the lower-zone fix): rebuild and test (3.1).

Then keep this round and start from an empty `runs/`:
```powershell
$old = "$env:USERPROFILE\twin_round_$(Get-Date -Format yyyy-MM-dd)"; New-Item -ItemType Directory $old | Out-Null
Move-Item twin\data\runs, twin\data\dataset $old; Copy-Item twin\rom\model.pkl $old     # seconds (same disk)
```
Run 3.1 (build, tests, base case), 3.2 (pre-flight, then the full run), 3.3, 3.4, 3.6 (both runs), 3.7 (client_test and the
trial) and the 3.8 self-test. To compare with today's numbers (section 6), `git diff` shows each changed line of the reports:
```powershell
git diff -- twin/rom/eval_report.md twin/fusion/experiment_report.md twin/fusion/experiment_report_romtruth.md
```
Look first at the settled share in train.py's filter line (12-28: 288 + 70 of 460), the HMT and dP R2, `within 2 std`, the
twin's cal coverage and fault detection, and the trial's false flags. trial_report.md is written by hand: put the new trial
output in it.

## 5. Move to the real plant

| What | Where | How |
|---|---|---|
| Geometry and mesh | `twin/data/base_24x60.txt` | Set `furnace_height`, the `hearth_`, `bosh_`, `belly_` radius and height keys, `stack_top_radius`, `gas_exit_r_max`, the `tuyere_` keys and `n_tuyeres`, `nr`, `nz`, `mesh_stretch_r`/`_z`, and the plant's lining, stave and base operating values. Edit the file in place, or write the plant's own base file and pass it to generate.py with `--base <file>` (in the pre-flight and on every resume too). 24 x 60 is the solver's validated mesh. Then run the base case (3.1, `--params <that file>`): it must converge, and plots.html must look sensible. |
| Operating envelope | `SweepSpec` in `cpp/include/bf2d/PinnExport.hpp` | The sampled ranges (blast T 1050-1280 C, O2 0-0.10, PCI 0-210 kg/tHM, coke 300-430 kg/tHM, productivity 1.7-2.4 t/m3/day, ...) must cover the plant's operation, or the ROM extrapolates. This is solver code: rebuild (3.1). A newly sampled input also goes in `CANDIDATES` (train.py), and its measurement noise in `U_NOISE` (relative) or `U_ABS` (absolute) in twin_experiment.py: an input in neither gets no noise in the experiments. |
| Sensors | `twin/fusion/sensors.json` | from the plant's sensor list (format below), not from make_sensors.py (today's synthetic layout) |
| Fault-test sensor | nothing to set | twin_experiment.py part (c) and the service's synthetic plant put their fault on the middle `wall_T` sensor of sensors.json (today TC_wall_13m). Without one, twin_experiment.py stops at the start, before part (a), with a message. Its figure shows the calibration parameter the fault moved most. |
| Model error | `model_sigma` in `Twin.__init__` (twin.py) | Extra model error per sensor id or kind, `{"wall_T": 15.0}`, in the sensor's unit, e.g. from the ROM residuals at the sensors (`rom/study/step4_errbars.py`). A default set in `__init__` reaches both server.py and twin_experiment.py. |
| Response time | `tau_u` in `Twin.__init__` (twin.py; s, default 3600) | Fit it from plant step tests: the first-order time constant of the readings after an input step. A plant lag within a factor of 2 of `tau_u` is tolerated. Fast sensors (lag ~0: blast pressure, top gas) are outside that band and get flagged for 1-3 h after input steps (trial_report.md, `--lag 0`). Test: the 3.7 trial with `--lag <tau_u in min>` should give 0 false flags, as `--lag 60` does with today's 1 h. |
| Plant data feed | `main()` in `twin/service/server.py` | Add a historian reader (below) beside `Plant(...)` (plant_replay.py), behind a new option: 3.7 and the 3.8 self-test need the synthetic plant and its scripted fault. |

`sensors.json` holds one object per sensor, e.g.
`{"id": "TC_wall_13m", "kind": "wall_T", "field": "T_solid_C", "sigma": 10.0, "unit": "C", "r": 5.017, "z": 13.002}`.
- `kind`: `pressure`, `wall_T`, `top_gas`, `burden_probe` or `tap` (the taps' `"period_s": 7200` is a note: nothing reads it).
- `field` (a map in `fields.npz`) or `kpi` (an `out_*` column of `cases.csv`); sensors the ROM cannot predict are dropped.
- `r` (m from the axis) and `z` (m above the hearth floor): the real position, inside the furnace. A field sensor reads the nearest
  active cell; a KPI sensor uses r and z only for its marker.
- Values in the ROM's units: C, bar absolute (`P_bar` is the solver's absolute pressure), vol % for the top gas, wt % for [Si].
  `sigma` is the sensor's noise (1 std, same unit).

Historian feed, per CONTRACT.md section 3: call `state = twin.step(u, y, t)` once per plant sample (e.g. every minute), not once
per display tick.
- `t`: plant time in s. `u`: `{in_* name: value}` in the units of `cases.csv`; the ROM's inputs are `rom.inputs` without `cal_*`
  (13 today). An input missing from `u` keeps its last value (at the start, the middle of its training range).
- `y`: `{sensor id: value}`; leave out missing readings.
- server.py only needs a plant object whose `tick()` returns `(t, u, y, {})`. Build yours in `main()` where `Plant(...)` is built,
  skip the startup log line about the scripted fault for it, and run the server with `--speed 1 --tick 60` (real time, one
  sample per minute; with the default `--speed 60` the log would call each tick 60 simulated min).

Then run all of section 3 with the synthetic plant, and switch to the historian feed last. The service, the viewer and the
checks take the mesh, sensors and names from the data.

## 6. Checks and reference numbers (12-28)

| Check | Step | 12-28 value | Source |
|---|---|---|---|
| Solver tests | 3.1 | passed 276, failed 0 | console |
| Cases | 3.3 | 460 cases, 403 converged; mesh 60x24, 1231 active cells | merge.py |
| Settled filter | 3.4 | train 368 -> 288 (42 not converged, 38 still moving); test 92 -> 70 (15, 7) | train.py, evaluate.py |
| ROM size | 3.4 | 18 inputs = 13 operating + 5 cal (`in_top_pressure_Pa` constant, dropped); 22 fields; 17 KPIs | eval_report.md, train.py |
| ROM speed | 3.4 | `predict()` on 100 rows 48.1 ms (target < 50 ms) | eval_report.md |
| ROM maps | 3.4 | T_solid_C RMSE 94.09 K (4.25 % of range), P_bar 0.06143 bar (3.65 %); within 2 std 0.95-0.99 | eval_report.md |
| ROM KPIs | 3.4 | R2: HMT 0.507 (RMSE 17.38 C), [Si] 0.949, dP 0.900, top gas T 0.988; within 2 std 0.90-0.97 | eval_report.md |
| Twin, solver truth | 3.6 | T_solid 82.67 K fused vs 86.13 K at true cal (prior 100.2); P 0.04579 bar; voidage error 0.062; coverage 81-93 %; fault 67/70, median 20 min, max 150 min; 0.6 steps per run with another sensor flagged (fault-free runs 1.0) | experiment_report.md |
| Twin, ROM truth | 3.6 | T_solid 54.2 -> 23.69 K; coverage 89-99 %; fault 67/70; flagged steps in fault-free runs 0.4 | experiment_report_romtruth.md |
| Twin step time | 3.6 | `step()` median 76 ms, max 201 ms (64 members) | experiment_report.md |
| Service | 3.7 | client_test 25/25 | trial_report.md |
| Trial, 1 h lag | 3.7 | fault flagged after 20 min, then on 97 % of ticks; 0 false flags; cal truth within 2 std on 100 % | trial_report.md |
| Viewer core | 3.8 | BFTwinCheck fixture 26/26, live 29/29 | console |
| Viewer scripts | 3.8 | UnityCompileCheck player, webgl, editor: 0 warnings, 0 errors | console |
| Viewer self-test | 3.8 | `autotest PASSED` | `twin/unity/trials/<timestamp>/autotest.json` |

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| PC slow | One heavy job at a time, at below-normal priority with 2-4 BLAS threads (section 2). `generate.py --workers 4` halves the solver load. |
| PC went to sleep in a long run (12-22: the power button) | Lock with Win+L, not the power button. Settings > System > Power: sleep "Never" while generating; Control Panel > Power Options > "Choose what the power buttons do". Event Viewer > Windows Logs > System, Kernel-Power event 42, says why it slept. Then rerun the same generate command (it resumes). |
| Port in use | `(netstat -ano) -match ':8765 .*LISTENING'`: the last number is the owner's PID (`Get-Process -Id <PID>`). `Get-NetTCPConnection` returned nothing in a 12-28 test, even for port 135. Or use another port everywhere: `server.py --port 8770`, `client_test.py --url ws://localhost:8770`, `BFTwinViewer.exe -twinUrl ws://localhost:8770`, `?ws=ws://localhost:8770` for WebGL and viewer.html, `unity/trial.py --port 8770`. |
| `ModuleNotFoundError: No module named 'numpy'` | MSYS2's python (`C:\msys64\ucrt64\bin`) is first on PATH; `(Get-Command python).Source` shows it. Call the Windows one: `& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" twin/data/merge.py`. |
| Build fails: "Permission denied" on an exe, or a file in use | A running program holds it: a generate run (`bf2d_run.exe`: let it finish), `BFTwinViewer.exe` (close it), a BFTwinCheck run. `Get-Process bf2d_run, BFTwinViewer -ErrorAction SilentlyContinue` lists them. |
| Unity batch build fails at once with a licence message in its log | Unity Hub > sign in > activate the Personal licence again (it lives in `%LOCALAPPDATA%\Unity\licenses\UnityEntitlementLicense.xml`). Close any editor that has the project open. |
| Low memory (~1 GB free on a busy day) | Close the Unity editor (~2 GB) and browsers before generate, merge, train or twin_experiment, and never run two of them at once. merge.py needs ~0.8 GB at 460 cases, ~1.7 GB at 1000 (est.). |
| Server log shows `stub` | That part did not load; the reason is on the line: `model.pkl` missing (retrain) or `sensors.json` unreadable. |

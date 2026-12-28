# bf2d digital twin (backend)

Solver runs -> fast surrogate (ROM) -> sensor fusion (ensemble Kalman) -> live
WebSocket stream for Unity / the browser viewer. Interfaces: [CONTRACT.md](CONTRACT.md).
Rerun the whole cycle (after calibration, or for the real plant): [RUNBOOK.md](RUNBOOK.md).

| Part | Folder | Entry points |
|---|---|---|
| Training data | [data/](data/) | `generate.py` (solver cases, resumable), `merge.py` (-> dataset/) |
| Surrogate | [rom/](rom/) | `train.py`, `evaluate.py` -> `eval_report.md`; `rom.py` (class ROM) |
| Fusion | [fusion/](fusion/) | `twin.py` (class Twin), `sensors.json`, `twin_experiment.py` -> `experiment_report.md` |
| Live service | [service/](service/) | `server.py`, `client_test.py`, `viewer.html`, README for the Unity side |
| 3D viewer | [unity/](unity/) | Unity 6 project `BFTwinViewer/`, `trial.py` (build + trial run), checks in `dotnet/`; see its README |

Run from the repo root (Windows Python with numpy, scipy, pandas, scikit-learn, matplotlib, websockets):

```
python twin/data/generate.py --n 400 --workers 8 --threads 2   # hours; below-normal priority
python twin/data/merge.py
python twin/rom/train.py
python twin/rom/evaluate.py
python twin/fusion/twin_experiment.py                          # proof against held-out solver cases
python twin/service/server.py                                  # ws://localhost:8765
python twin/service/client_test.py                             # acceptance test (25 checks)
```
then open `twin/service/viewer.html` in a browser.

Test cases: `case_id % 5 == 0`, never trained on. If MSYS2 is first on PATH, call
the Windows python by its full path (the MSYS one has no numpy).

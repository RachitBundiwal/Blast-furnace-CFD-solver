# ROM study scripts

These are the checks and figures behind training steps 1 to 5 (December 2026). They are kept so the study can be run again after the solver fix, after the plant calibration, and on the real plant geometry.

Nothing here assumes the 60 x 24 mesh, the sensor layout or the case counts:
- the mesh comes from `fields.npz` (r, z, mask);
- the sensors come from `twin/fusion/sensors.json`;
- the counts come from the data.

## Run everything

    python twin/rom/study/run_all.py        # about 40 min at low priority; output in twin/rom/study/out/

- Run it after `merge.py`, `train.py` and `evaluate.py`.
- Never run it while cases are being generated.
- If a script fails, fix it and restart from that script: `python twin/rom/study/run_all.py twin/rom/study/out step5_fig`.

## What each script answers

Arguments use these short names:
- `R` = `twin/rom`
- `M` = `twin/rom/model.pkl`
- `D` = `twin/data/dataset`
- `O` = an output folder

| Step | Script | Question | Arguments |
|---|---|---|---|
| 1 | step1_data.py | What is in the dataset? How many cases are usable and settled? Where do the failures cluster? | D |
| 1 | verify_merge.py | After a re-merge, are the shared cases unchanged and the new maps sane? (Not part of run_all.) | new fields.npz, old fields.npz, cases.csv |
| 2 | step2_pod.py | How many POD patterns does each map need? | R |
| 2 | step2_meaning.py | What do the leading temperature patterns follow? Is in_cz better from its own POD or from softening? | R |
| 2 | step2_figs.py | Figures `step2_pod_modes.png` and `step2_modes_needed.png` | R O |
| 3 | step3_concept.py | GP illustration on made-up 1-D data (`step3_gp_concept.png`) | O |
| 3 | step3_gp.py | How accurate are the pattern weights? What is the error budget (GP vs POD floor)? What are the KPI R², noise share and top inputs? | R M [older model to compare with] |
| 3 | step3_hmt.py | Is the hot-metal temperature in the inputs at all? (linear model vs GP with a noise floor) | R M |
| 3 | step3_nsep.py | Would patterns 2 to 5 do better with their own GP? | R M O/step3_nsep.npz |
| 3 | time_gp.py | How many seconds does one GP fit take? (it grows about as n^2.4) | R |
| 4 | step4_errbars.py | Are the error bars honest at the sensors? (inside ±2 std per sensor group, target 0.95) | R M sensors.json O/step4_errbars.npz |
| 4 | step4_tails.py | Are too-narrow bars a calibration problem or a few outlier cases? | R M O/step4_tails.npz |
| 5 | step5_cases.py | Which test cases carry the error? | R M |
| 5 | step5_models.py | Does any of 5 other model families beat the GP? (about 10 min; caches each model) | R M O/step5_models.npz |
| 5 | step5_closure.py | How repeatable is the solver's hot-metal temperature across closure passes? | runs dir, cases.csv, O/step5_targets.csv |
| 5 | step5_fig.py | Figure `step5_model_or_data.png` | R O/step5_models.npz O/step5_targets_pairs.csv O |
| 5 | step5_target.py | Does the closure's drawn hot-metal target, as an extra input, explain the hot-metal scatter? | R M |
| 5 | step5_curve.py | Learning curve: the expected error with EXTRA more generated cases (about 20 min) | R O/step5_curve.npz [EXTRA, default 1000] |
| 5 | step5_curve_fig.py | Figure `step5_more_cases.png` | O/step5_curve.npz, out png |

The figures in `twin/rom/` and the numbers in the 2026-12 notes come from these scripts. The runs dir is `twin/data/runs`.

## record/

`record/` holds the scripts behind this round's before-and-after figures:
- first model vs retrained model (`step3_figs`, `step4_figs`);
- before vs after recalibration (`step4_apply_check`, `step4_recal_fig`);
- all cases vs settled cases (`step5_cycles`, `step5_clean`).

They need that round's backup models, so they are a record, not a rerun tool. `merge.py`'s `drift()` and the settled filter in `train.py` now do the job of `step5_cycles` and `step5_clean`.

# Twin experiment report

ROM: `ROM`; 70 test cases (case_id % 5 == 0, converged, energy transient <= 3 %, settled): 0, 5, 10, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 75, 80, 95, 100, 115, 120, 125, 130, 135, 140, 150, 155, 160, 180, 185, 190, 195, 200, 215, 220, 225, 235, 240, 245, 250, 260, 265, 270, 280, 285, 295, 300, 305, 310, 315, 320, 325, 330, 335, 340, 355, 360, 370, 375, 380, 385, 390, 395, 400, 410, 415, 425, 430, 435, 440, 450, 455. Ensemble 64, step 10 min, 36 steps (6 h) per segment, tap samples every 2 h, operating inputs measured with noise.

Test cases with an input outside the ROM's training box (the ROM extrapolates there): 8 [30, 35, 185, 225, 250, 260, 265, 335]. ROM inputs: in_blast_rate_Nm3_min, in_blast_temp_C, in_o2_enrich, in_moisture_g_Nm3, in_pci_kg_tHM, in_coke_rate_kg_s, in_ore_rate_kg_s, in_flux_rate_kg_s, in_ore_fe_frac, in_oc_center, in_oc_wall, in_ore_dia_m, in_coke_dia_m, cal_softening_temperature, cal_melting_temperature, cal_ore_layer_voidage, cal_bed_wall_h_contact, cal_liquid_bed_htc.

## (a) Static: one test case held for 6 h, filter started from the prior

Calibration error |estimate - truth| as a fraction of the parameter range (mean over cases); a uniform-guess baseline would be ~0.25-0.33.


| parameter | prior (mid-range) | after 1 step | after 6 h | posterior σ / prior σ | truth within ±2σ |
|---|---|---|---|---|---|
| softening_temperature | 0.270 | 0.260 | 0.249 | 0.88 | 93 % |
| melting_temperature | 0.235 | 0.220 | 0.219 | 0.65 | 81 % |
| ore_layer_voidage | 0.235 | 0.109 | 0.062 | 0.32 | 91 % |
| bed_wall_h_contact | 0.255 | 0.257 | 0.217 | 0.81 | 90 % |
| liquid_bed_htc | 0.236 | 0.233 | 0.231 | 0.80 | 89 % |


Field RMSE vs the solver over all active cells (mean over cases). 'ROM at true cal' is the floor the filter can reach with this ROM.


| field | prior (ROM, mid-range cal) | fused (6 h) | ROM at true cal | reduction |
|---|---|---|---|---|
| T_solid_C [K] | 100.2 | 82.67 | 86.13 | 18 % |
| T_gas_C [K] | 99.9 | 82.37 | 85.81 | 18 % |
| P_bar [bar] | 0.1033 | 0.04579 | 0.04909 | 56 % |
| x_CO [-] | 0.02966 | 0.02828 | 0.02861 | 5 % |


step() time, n_ens = 64: median 69 ms, max 165 ms.


![cal traces](figs/static_cal.png)

![field error](figs/static_field_error.png)

![r-z map](figs/rz_T_solid.png)


## Identifiability

Signal-to-noise of a full-range change of each parameter: |Δ reading| / sqrt(σ_sensor² + σ_ROM²), combined over all sensors (ROM, mid-point inputs). >> 1 means the sensors can see it.


| parameter | combined SNR | best sensor (SNR) | by kind: pressure / wall_T / top_gas / burden_probe / tap |
|---|---|---|---|
| softening_temperature | 0.5 | TC_wall_5.5m (0.3) | 0.0 / 0.4 / 0.1 / 0.2 / 0.0 |
| melting_temperature | 3.9 | TC_wall_5.5m (1.9) | 0.7 / 3.2 / 1.2 / 0.3 / 1.8 |
| ore_layer_voidage | 10.6 | P_blast (5.0) | 10.6 / 0.0 / 0.4 / 0.0 / 0.1 |
| bed_wall_h_contact | 1.6 | tap_Si (0.8) | 0.0 / 0.6 / 1.1 / 0.2 / 1.0 |
| liquid_bed_htc | 2.8 | tap_HMT (2.3) | 0.7 / 1.2 / 0.3 / 0.2 / 2.4 |


Verdict from (a): **softening_temperature**: not identifiable; **melting_temperature**: weakly identifiable; **ore_layer_voidage**: identifiable; **bed_wall_h_contact**: weakly identifiable; **liquid_bed_htc**: weakly identifiable.


## (b) Tracking: step change to another test case after 6 h (inputs and cal both jump)


| parameter | end of case A | first step after switch | 6 h after switch | truth within ±2σ at end |
|---|---|---|---|---|
| softening_temperature | 0.284 | 0.271 | 0.256 | 89 % |
| melting_temperature | 0.198 | 0.288 | 0.252 | 73 % |
| ore_layer_voidage | 0.065 | 0.319 | 0.147 | 66 % |
| bed_wall_h_contact | 0.221 | 0.254 | 0.242 | 81 % |
| liquid_bed_htc | 0.220 | 0.280 | 0.279 | 66 % |


Field RMSE, first step after the switch -> 6 h later: T_solid_C 159.9 -> 86.33, T_gas_C 159.4 -> 86.03, P_bar 0.1947 -> 0.06015, x_CO 0.05706 -> 0.02883.


![tracking](figs/tracking_cal.png)


## (c) Fault: +80 K bias on TC_wall_13m from t = 2 h

- flagged in 67 / 70 cases; detection delay median 20 min, max 150 min
- steps with any other sensor flagged: 0.6 per 36-step run (fault-free runs: 1.0)
- final cal estimate, faulty run vs fault-free run (same noise): mean shift 0.01 posterior σ (max 0.25); final cal error 0.196 vs 0.196 of range without the fault


![fault](figs/fault.png)

## Notes and limitations

- The plant is the solver, not the ROM, so ROM error is part of the test. ROM error is a fixed bias at a
  given operating point, not noise, so the filter can converge to the cal that best fits the ROM rather than
  the true cal. Two settings limit this: `rom_inflate` (default 2, multiplies the ROM's std, honest per case
  but a bias shared by neighbouring sensors; 1, 1.5 and 2 give the same maps, 2 the most honest calibration
  band) and `tau_rom` (default 1 h, counts the model error once per hour, not
  once per step). The ±2σ coverage columns show how well the band is calibrated. Run with `--rom-truth`
  to see how the filter does with a perfect model.
- Two fault tests are reported through the same flag. The jump test catches a sudden sensor bias (the
  +80 K case) at sensor-noise level. The innovation-z test also flags sensors that the ROM persistently
  cannot explain (model mismatch, not a broken sensor). Excluding them protects the estimate; the
  operator should treat such a flag as "model and sensor disagree".
- The filter is steady-state: each step compares the sensors with the ROM's steady state at the current
  inputs. The real furnace lags its inputs by hours (solid residence time ~6-8 h), so the twin averages
  the measured inputs over `tau_u` (default 1 h); this also keeps input noise from shaking the forecast
  (and the fault tests), but the twin lags a sudden change: the first steps after the instant switch in
  (b) are worse than without averaging. The response time only has to be right within a factor of 2: the
  forecast change between inputs averaged over `tau_u` / 2 and 2 `tau_u` counts as model error, and the jump
  test allows for it when the other sensors show the same lag. On plant data set `tau_u` to the furnace's
  response (an instant response, lag 0, is outside that band), or use a dynamic ROM.
- Tap samples (HMT, [Si]) are treated as current. In a plant they lag 1-2 h, which is harmless only while
  the furnace is near steady state.
- Call step() at the plant sampling interval with plant time t (e.g. once a minute), not once per
  display tick: each call counts the sensor noise as new information.
- Random-walk process noise is q = 0.15 logit units per sqrt(hour). Increase it for faster tracking and
  decrease it for smoother estimates.

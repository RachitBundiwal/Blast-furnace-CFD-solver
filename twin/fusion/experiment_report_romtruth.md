# Twin experiment report

ROM: `ROM`; 70 test cases with ROM output as truth (perfect-model check) (case_id % 5 == 0, converged, energy transient <= 3 %, settled): 0, 5, 10, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 75, 80, 95, 100, 115, 120, 125, 130, 135, 140, 150, 155, 160, 180, 185, 190, 195, 200, 215, 220, 225, 235, 240, 245, 250, 260, 265, 270, 280, 285, 295, 300, 305, 310, 315, 320, 325, 330, 335, 340, 355, 360, 370, 375, 380, 385, 390, 395, 400, 410, 415, 425, 430, 435, 440, 450, 455. Ensemble 64, step 10 min, 36 steps (6 h) per segment, tap samples every 2 h, operating inputs measured with noise.

Test cases with an input outside the ROM's training box (the ROM extrapolates there): 8 [30, 35, 185, 225, 250, 260, 265, 335]. ROM inputs: in_blast_rate_Nm3_min, in_blast_temp_C, in_o2_enrich, in_moisture_g_Nm3, in_pci_kg_tHM, in_coke_rate_kg_s, in_ore_rate_kg_s, in_flux_rate_kg_s, in_ore_fe_frac, in_oc_center, in_oc_wall, in_ore_dia_m, in_coke_dia_m, cal_softening_temperature, cal_melting_temperature, cal_ore_layer_voidage, cal_bed_wall_h_contact, cal_liquid_bed_htc.

## (a) Static: one test case held for 6 h, filter started from the prior

Calibration error |estimate - truth| as a fraction of the parameter range (mean over cases); a uniform-guess baseline would be ~0.25-0.33.


| parameter | prior (mid-range) | after 1 step | after 6 h | posterior σ / prior σ | truth within ±2σ |
|---|---|---|---|---|---|
| softening_temperature | 0.270 | 0.262 | 0.258 | 0.89 | 90 % |
| melting_temperature | 0.235 | 0.211 | 0.149 | 0.68 | 94 % |
| ore_layer_voidage | 0.235 | 0.100 | 0.040 | 0.33 | 99 % |
| bed_wall_h_contact | 0.255 | 0.256 | 0.221 | 0.83 | 89 % |
| liquid_bed_htc | 0.236 | 0.234 | 0.211 | 0.83 | 96 % |


Field RMSE vs the solver over all active cells (mean over cases). 'ROM at true cal' is the floor the filter can reach with this ROM.


| field | prior (ROM, mid-range cal) | fused (6 h) | ROM at true cal | reduction |
|---|---|---|---|---|
| T_solid_C [K] | 54.2 | 23.69 | 0 | 56 % |
| T_gas_C [K] | 54.03 | 23.62 | 0 | 56 % |
| P_bar [bar] | 0.08016 | 0.01311 | 0 | 84 % |
| x_CO [-] | 0.006834 | 0.003356 | 0 | 51 % |


step() time, n_ens = 64: median 69 ms, max 181 ms.


![cal traces](figs/romtruth_static_cal.png)

![field error](figs/romtruth_static_field_error.png)

![r-z map](figs/romtruth_rz_T_solid.png)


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
| softening_temperature | 0.269 | 0.279 | 0.261 | 86 % |
| melting_temperature | 0.148 | 0.257 | 0.169 | 87 % |
| ore_layer_voidage | 0.038 | 0.319 | 0.127 | 80 % |
| bed_wall_h_contact | 0.225 | 0.248 | 0.235 | 84 % |
| liquid_bed_htc | 0.204 | 0.260 | 0.251 | 76 % |


Field RMSE, first step after the switch -> 6 h later: T_solid_C 145.7 -> 27.27, T_gas_C 145.4 -> 27.21, P_bar 0.1797 -> 0.03588, x_CO 0.0467 -> 0.00417.


![tracking](figs/romtruth_tracking_cal.png)


## (c) Fault: +80 K bias on TC_wall_13m from t = 2 h

- flagged in 67 / 70 cases; detection delay median 20 min, max 150 min
- steps with any other sensor flagged: 0.6 per 36-step run (fault-free runs: 0.4)
- final cal estimate, faulty run vs fault-free run (same noise): mean shift 0.01 posterior σ (max 0.08); final cal error 0.176 vs 0.176 of range without the fault


![fault](figs/romtruth_fault.png)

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

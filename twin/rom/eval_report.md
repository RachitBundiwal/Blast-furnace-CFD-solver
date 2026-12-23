# ROM evaluation

70 test cases (case_id % 5 == 0, converged, energy transient <= 3 %, settled); model trained on 288 cases.

predict() on 100 rows: 48.1 ms

inputs: in_blast_rate_Nm3_min, in_blast_temp_C, in_o2_enrich, in_moisture_g_Nm3, in_pci_kg_tHM, in_coke_rate_kg_s, in_ore_rate_kg_s, in_flux_rate_kg_s, in_ore_fe_frac, in_oc_center, in_oc_wall, in_ore_dia_m, in_coke_dia_m, cal_softening_temperature, cal_melting_temperature, cal_ore_layer_voidage, cal_bed_wall_h_contact, cal_liquid_bed_htc

POD modes (energy kept): T_gas_C 20 (0.9883), T_solid_C 20 (0.9882), P_bar 5 (0.9962), u_r 20 (0.8283), u_z 20 (0.9048), u_solid 20 (0.8543), u_liquid 20 (0.9743), porosity 20 (0.8448), liquid_holdup 20 (0.9735), softening 20 (0.9807), metallization 20 (0.9595), x_CO 20 (0.9882), x_CO2 20 (0.9926), x_H2 16 (0.9951), x_H2O 20 (0.9826), f_Fe2O3 20 (0.9776), f_Fe3O4 20 (0.9625), f_FeO 20 (0.9368), f_Fe 20 (0.8987), f_C_coke 20 (0.9258), in_cz 20 (0.7956), in_raceway 20 (0.9838)

## Fields (all active cells of all test cases)

| field | RMSE | range | RMSE % of range | max abs err | within 2 std |
|---|---|---|---|---|---|
| T_gas_C | 93.84 | 2224 | 4.22 | 663.1 | 0.95 |
| T_solid_C | 94.09 | 2214 | 4.25 | 670.2 | 0.95 |
| P_bar | 0.06143 | 1.681 | 3.65 | 0.4884 | 0.96 |
| u_r | 0.2611 | 58.26 | 0.45 | 4.702 | 0.96 |
| u_z | 0.2335 | 29.7 | 0.79 | 3.257 | 0.96 |
| u_solid | 0.0002606 | 0.005185 | 5.03 | 0.002956 | 0.97 |
| u_liquid | 0.002023 | 0.06 | 3.37 | 0.05782 | 0.97 |
| porosity | 0.01726 | 0.8894 | 1.94 | 0.2963 | 0.98 |
| liquid_holdup | 0.005145 | 0.05721 | 8.99 | 0.05656 | 0.98 |
| softening | 0.1335 | 1 | 13.35 | 0.9904 | 0.98 |
| metallization | 0.1178 | 1 | 11.78 | 1 | 0.96 |
| x_CO | 0.03103 | 0.8473 | 3.66 | 0.5995 | 0.97 |
| x_CO2 | 0.01264 | 0.2928 | 4.32 | 0.1742 | 0.98 |
| x_H2 | 0.003267 | 0.09626 | 3.39 | 0.05462 | 0.97 |
| x_H2O | 0.001735 | 0.06131 | 2.83 | 0.02292 | 0.97 |
| f_Fe2O3 | 0.02652 | 0.8056 | 3.29 | 0.7376 | 0.99 |
| f_Fe3O4 | 0.06874 | 0.8378 | 8.21 | 0.7506 | 0.97 |
| f_FeO | 0.09574 | 0.9927 | 9.64 | 0.8887 | 0.96 |
| f_Fe | 0.1106 | 0.9507 | 11.63 | 0.7812 | 0.96 |
| f_C_coke | 0.1462 | 1 | 14.62 | 0.9962 | 0.96 |
| in_cz | 0.1967 | 1 | 19.67 | 1 | 0.98 |
| in_raceway | 0.02469 | 1 | 2.47 | 0.8966 | 0.99 |

## KPIs

| KPI | RMSE | test std | R2 | within 2 std |
|---|---|---|---|---|
| out_hot_metal_temperature_C | 17.38 | 24.75 | 0.507 | 0.97 |
| out_hm_silicon_pct | 0.1803 | 0.7967 | 0.949 | 0.96 |
| out_pressure_drop_bar | 0.08141 | 0.2569 | 0.900 | 0.97 |
| out_top_gas_temperature_C | 3.784 | 34.54 | 0.988 | 0.90 |
| out_eta_CO_pct | 0.8583 | 3.593 | 0.943 | 0.91 |
| out_x_top_CO_pct | 0.4109 | 2.272 | 0.967 | 0.91 |
| out_x_top_CO2_pct | 0.386 | 1.748 | 0.951 | 0.93 |
| out_x_top_H2_pct | 0.04041 | 0.7432 | 0.997 | 0.96 |
| out_cz_top_m | 1.45 | 2.848 | 0.741 | 0.93 |
| out_cz_bottom_m | 0.3772 | 0.7641 | 0.756 | 0.97 |
| out_total_fuel_kg_tHM | 1.486 | 34.98 | 0.998 | 0.90 |
| out_heat_loss_MW | 0.6267 | 2.441 | 0.934 | 0.91 |
| out_blast_pressure_bar | 0.08141 | 0.2569 | 0.900 | 0.97 |
| out_raft_C | 6.925 | 70.6 | 0.990 | 0.90 |
| out_hot_metal_t_per_day | 6.299 | 757.5 | 1.000 | 0.96 |
| out_coke_rate_kg_tHM | 0.7541 | 36.22 | 1.000 | 0.94 |
| out_eta_H2_pct | 0.6972 | 3.292 | 0.955 | 0.94 |

## Learning curve (single-KPI GPs, test R2)

| train cases | out_hot_metal_temperature_C | out_pressure_drop_bar | out_top_gas_temperature_C | out_hm_silicon_pct |
|---|---|---|---|---|
| 72 | -0.270 | 0.716 | 0.976 | 0.577 |
| 144 | 0.117 | 0.830 | 0.990 | 0.911 |
| 288 | 0.507 | 0.900 | 0.988 | 0.940 |

![solver vs ROM](eval_maps.png)  test cases [0, 455]

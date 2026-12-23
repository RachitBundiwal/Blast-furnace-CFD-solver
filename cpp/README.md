# bf2d — 2D Axisymmetric Blast-Furnace Solver (C++)

C++17 port of the Python `bf2d` solver, with the process physics rebuilt.
Zero third-party dependencies: sparse linear algebra, thermodynamics and output
writers are all in-tree, so it builds with any C++17 compiler.

---

## Why the physics was changed

The Python version ran, but its reference results were not physically
attainable. Three numbers gave it away:

| Reported | Plant reality | Cause |
|---|---|---|
| `gas_utilization_% = 99.99` | 45–52 % | Reduction modelled as **irreversible** |
| `Fe_mean_% = 1.4–6.0` | 90–95 % metallization | Reduction too slow where it mattered |
| `raceway_flame_T_C = 1200` | 2000–2300 °C | **No flame temperature was computed** |

### 1. Reduction is equilibrium-limited, not irreversible

This is the single most important change. Wüstite reduction

```
FeO + CO  ⇌  Fe + CO₂        ΔG° = −22 800 + 24.26·T   J/mol
```

has `Keq ≈ 0.56` at 900 °C. The gas physically **cannot** fall below ~64 % CO in
the wüstite zone, no matter how long it dwells. That ceiling is precisely what
caps plant η_CO at 45–52 % and leaves ~22 % CO in the top gas.

Modelling the reaction as a one-way Arrhenius rate removes the ceiling, so CO is
consumed to exhaustion and η_CO runs to 100 %. Equilibrium here is not a
refinement — it is the controlling physics.

Every rate is now driven by distance from equilibrium, `(C_CO − C_CO₂/Keq)`, and
stops exactly at the Baur–Glaessner boundary.

**Validation** (computed by the code, checked in `tests/test_main.cpp`):

| Boundary | Model | Literature |
|---|---|---|
| FeO/Fe at 800 °C | 59.0 % CO | ~60 % |
| FeO/Fe at 900 °C | 64.1 % CO | ~65 % |
| Fe₃O₄/FeO at 800 °C | 29.6 % CO | ~30 % |
| Boudouard `Kp = 1 bar` | 705 °C | ~700 °C |
| WGS `Keq` at 1100 K | 1.09 | ~1.0 |

**Thermodynamic closure.** Only five reactions are fitted (three CO reductions,
Boudouard, water-gas). The H₂ reductions and the water-gas shift are *derived*
from those by Hess's law, so no cycle in the network carries a net driving
force. An independently-fitted set would let the solver drive species round a
loop and manufacture energy. The test suite checks the cycle closes to <1 J/mol.

### 2. Shrinking-core kinetics replaces `k·C·f^0.5` plus clamps

The Python rate law had no physical basis and needed two clamps to stay bounded:
an "availability cap" built on a hard-coded 0.5 s timestep and 1800 kg/m³ bulk
density, and a flat 60 mol/(m³·s) ceiling. Over much of the domain those clamps,
not the kinetics, determined the answer.

Replaced by the unreacted-shrinking-core model with three resistances in series:

```
r = a_ore · (C_A − C_B/Keq)
    ───────────────────────────────────────────────────────
    1/k_film + (d_p/2D_eff)·(1−y)/y + 1/(k_chem(1+1/Keq)y²)
```

with `y = (1−X)^⅓` the unreacted-core radius. For an 18 mm particle at 900 °C,
product-layer diffusion supplies over half the total resistance — the mechanism
that makes a particle slow down as it reduces. With literature rate constants
and no tuning, this gives ~0.9 mol/(m³·s) in the wüstite zone, which is exactly
the rate the global iron balance demands. **No clamp is needed**, because the
physics is self-limiting.

### 3. Real raceway adiabatic flame temperature (RAFT)

`raceway_flame_T_C` previously returned the blast temperature unchanged. RAFT is
now solved from a full enthalpy balance over the cavity using NASA-7
polynomials, including blast sensible heat, oxygen enrichment, blast moisture
decomposition (endothermic), PCI carbon, hydrogen, free moisture and ash.

Validated against the textbook case — dry air at 1000 °C blast, no PCI → 2150–2220 °C
(literature ~2200 °C) — and against plant sensitivities:

| Change | Model | Plant |
|---|---|---|
| +100 °C blast | +75 °C | +55–75 °C |
| +1 % O₂ | +42 °C | +35–45 °C |
| +10 g/Nm³ moisture | −60 °C | −45–60 °C |
| +100 kg/tHM PCI | −290 °C | −300 °C |

The PCI figure is worth a note. Taken in isolation — constant blast, constant
oxygen, coal simply substituting for coke — the enthalpy balance gives only
about −0.5 °C per kg/tHM. The plant figure of ≈ −3 °C per kg/tHM emerges only
once the **production loop is closed**: PCI is quoted per tonne of hot metal,
hot metal rate depends on how far the burden is reduced, reduction depends on
the flame temperature, and PCI carries its own moisture and ash as thermal
load. Iterating that loop (step 9 of the outer iteration) reproduces the plant
sensitivity from first principles rather than from a fitted coefficient.

### 4. Direct reduction no longer double-counts carbon

`FeO + C → Fe + CO` is **not** an independent reaction: it is the observable sum
of wüstite reduction by CO and the immediate regeneration of that CO by the
Boudouard reaction on coke. The Python model ran an explicit `R_DR` term
*alongside* both `R4` and `R5`, so carbon consumed that way was counted twice.

Here the coupled pair is modelled and direct reduction emerges; the
direct-reduction degree is reported as a derived diagnostic.

### 5. Corrected stoichiometry and discretisation bugs

| Bug | Effect |
|---|---|
| Boudouard consumed `2·R5` mol C — `C + CO₂ → 2CO` consumes **one** | Coke burnt at 2× the true rate |
| Radial conduction used the **east** face area on both east and west | Spurious outward heat flux in every cell, worst at the axis |
| Gas diagonal summed `D_z + D_z_north`, off-diagonals used a third value | Matrix did not conserve energy; heat leaked ∝ local temperature |
| `solid_cp_mass` divided by Σ(mass fractions) | Correct only while the sum is exactly 1; drifted in transients |
| Cell volume `2πr·dr·dz` | Wrong by a fixed factor in the axis cell — where central gas flow is decided. Now exact `π(r_e²−r_w²)dz` |
| Bulk density hard-coded at 1800 kg/m³ | Descent and thermal inertia blind to composition; ore is 5× denser than coke |
| Residuals were iteration-to-iteration **drift** | Drift → 0 whenever the solver stalls, so "converged" could be reported for a field that never satisfied continuity |

### 6. Physics that was missing entirely

- **Latent heat of melting** — the cohesive zone cost no energy, putting it
  metres too high. Now an apparent-heat-capacity bump across the softening window.
- **Thermal dispersion** — the mechanism by which raceway heat reaches the axis
  in a packed bed. Without it the centre stays unphysically cold.
- **Zehner–Bauer–Schlünder bed conductivity** — replaces a naive parallel
  average that ignored particle contact resistance and over-predicted by ~10×.
- **Wilke / Mason–Saxena mixture properties** — viscosity and conductivity were
  single power laws in T, blind to composition, though BF gas runs from air at
  the tuyere to CO/H₂-rich in the shaft.
- **Burden distribution** — radial ore/coke ratio, the main operating lever on a
  real furnace and previously absent, which is why the old field was almost
  radially uniform.
- **Deadman, liquid hold-up, Reichelt wall correction, raceway cavity as a void.**
- **Descent from mass conservation** rather than a fixed kinematic value, so the
  burden accelerates as coke gasifies and oxygen is stripped.
- **Series wall heat loss** (bed → lining → stave → water) instead of `h` backed
  out of a nominal 800 K ΔT.
- **TVD (van Leer) advection** by deferred correction; first-order upwind on a
  40×120 mesh smeared the thermal reserve zone over several metres.

### 7. Output prediction

The Python postprocessor reported nine numbers, several mislabelled, none
describing the product. A blast furnace exists to make hot metal of a given
temperature and analysis at a given rate for a given fuel input, so that is what
`PlantOutput` predicts:

- **Production** — hot metal t/day, productivity t/m³/day, slag rate
- **Quality** — hot metal temperature, [C], [Si], [S], [Mn], [P], metallization
- **Slag** — basicity B2 and B4, temperature, sulphur partition `Ls`
- **Fuel** — coke rate, PCI rate, replacement ratio, solution-loss carbon,
  and the carbon split: where each kilogram of carbon goes (round 10)
- **Top gas** — composition, temperature, volume, calorific value, η_CO, η_H₂
- **Process** — RAFT, direct-reduction degree, cohesive-zone position, ΔP,
  permeability index, residence times, thermal reserve zone temperature
- **Balances** — Fe, C, O, mass and energy closure, each with an explicit
  percentage error

Balance errors are **reported, not hidden**. A model whose carbon balance closes
to 0.3 % is saying something very different from one that closes to 30 %.
Plausibility checks flag any KPI outside plant experience.

---

## Build

Windows (MSYS2 / MinGW-w64), Linux and macOS all work. On Windows install the
toolchain once:

```powershell
winget install --id MSYS2.MSYS2 -e
C:\msys64\usr\bin\bash.exe -lc "pacman -S --noconfirm --needed \
    mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja"
```

then put `C:\msys64\ucrt64\bin` on PATH.

With CMake:

```bash
cd cpp
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Or with the bundled script, which needs nothing but a compiler:

```bash
cd cpp
./build.sh                # solver + tests into build/, only if something changed
./build.sh --debug        # -O0 -g into build-debug/ (what F5 uses)
./build.sh --no-tests     # solver only
./build.sh --force        # rebuild even if nothing changed
```

**A build is needed only after the code changes.** `build/bf2d_run.exe` stays
valid until a source file changes, and can be run directly any number of
times. `build.sh` keeps a fingerprint of the code beside the binaries (a hash
of every source file and header, the script, and the build mode); when it
matches the last build, it stops in about a second. So the VS Code run and
test tasks, which build first, cost about 3 seconds instead of a 45-60 s
rebuild. The fingerprint is taken on file contents, not file times, so
restoring an older copy of the code, whose files keep their old dates, is still
seen as a change.

When anything has changed, every translation unit is rebuilt. Partial rebuilds
are not offered on purpose: the solver passes structs by value across
translation units, so recompiling only the file whose header changed leaves
the others reading the old layout, and that fails as a segfault somewhere
unrelated.

Debug builds go to `build-debug/`, so debugging (F5) never replaces the
optimised `build/bf2d_run.exe` with an -O0 one several times slower. A build
cannot replace `bf2d_run.exe` while a solve is still running it (Windows locks
a running executable); the script says so when that is why it failed.

**Threads.** Both build paths compile with OpenMP (`-fopenmp`). The property
and cohesive-zone loops run in parallel; they hold no reductions, so the answer
does not depend on the thread count (1 and 4 threads give the same history,
digit for digit). `OMP_NUM_THREADS` sets the count. The second property update
of each iteration recomputes only the bulk density, the one property the
voidage update changes. The reference case at 24x60: 67 s on 1 thread, 57 s on
4. The momentum solve takes half the time and is still serial.

**Momentum passes.** Each outer iteration re-solves the pressure with the
Forchheimer resistance updated `n_darcy_inner` times. Round 10 cut it from 5 to
2. That takes 27 % off the reference case's wall time and gives the same
answer: HMT within 0.4 K, production within 0.03 %, [Si] within 0.012, in both
charge modes. 1 pass never converges. Loosening the linear tolerance (1e-11)
was tried and rejected: 1e-8 moved the top gas 5-7 K, and 1e-6 diverged.

**Both build paths link the C++ runtime statically on MinGW**
(`-static -static-libgcc -static-libstdc++`). Without it the executable depends
on `libstdc++-6.dll`, `libgcc_s_seh-1.dll` and `libwinpthread-1.dll` from the
toolchain, and the moment that directory leaves PATH -- or the toolchain is
uninstalled -- the program dies at startup with an access violation and **no
error message at all**. That is close to undiagnosable from the symptom, and
the binaries are only ~3 MB, so there is no reason to accept it. A built
`bf2d_run.exe` is self-contained and runs on a machine with no toolchain.

## Run

```bash
./bf2d_run                                  # reference industrial case
./bf2d_run --nr 20 --nz 50 --max-iter 200   # fast verification run
./bf2d_run --pci 180 --o2-enrich 0.06 --blast-temp-C 1230 --output case_A
./bf2d_run --help                           # full flag list
./bf2d_run --write-params case.txt          # every input, key = value, then exit
./bf2d_run --params case.txt --output case_B    # run it; other flags still override
```

**Input file.** `--write-params` writes every parameter of the case (defaults
plus whatever flags were given) as `key = value` lines, ready to edit and keep
with a plant's data. `--params` reads one back: it is applied first, on top of
the defaults (or of the case being resumed), and every other flag, wherever it
stands on the line, overrides it. A file need hold only the keys it changes; a key this build does not know
is warned about and ignored, a value that does not parse stops the run (exit
2). Units are SI (K, Pa, m, kg/s) unless the key names its own (`_C`,
`_Nm3_min`, `_kg_tHM`, `_gpm3`, `_ppm`, `_fraction`).

Exit status: `0` converged, `4` ran but did not converge, `5` paused, `2` bad
input, `3` output folder not writable, `1` solver failure — so a batch of cases
can be screened without parsing output.

### Outputs

```
output/
├── report.txt      human-readable operating report (also printed)
├── results.json    inputs, KPIs, balances, convergence history
├── fields.csv      every cell-centred field, one row per cell
├── fields.vtk      structured grid — opens directly in ParaView
├── profiles.csv    axial and radial line profiles
├── history.csv     per-equation residual trajectories
├── plots.html      the charts below, one self-contained page (any browser)
└── checkpoint.bf2d the complete solver state, to pause and continue the run
```

There is no plotting dependency. `plots.html` holds the data and draws:
- **Convergence:** every residual against iteration (log scale, with both
  tolerances), and the monitors (top gas, η_CO, pressure drop, the liquid
  leaving the floor, mean solid temperature).
- **Profiles along the height:** gas and solid temperature, pressure and η_CO
  at the centre, mid-radius and wall; gas composition; where the iron is
  (Fe2O3 / Fe3O4 / FeO / Fe); metallization.
- **Profiles across the radius:** gas and solid temperature at five heights.
- **r–z maps:** gas and solid temperature, pressure, metallization, the
  cohesive zone, η_CO.

Hover gives the values (arrow keys on a focused chart), each chart has a table
view, and **Download SVG** saves it for a report. Dark mode follows the system.
For 3D views, `fields.vtk` opens in ParaView (revolve the r–z plane), and
`profiles.csv` and `history.csv` drop straight into Excel, gnuplot or pandas.

### Pause, resume and continue

A run can be paused and continued later, and a finished run can be taken
further or used as the starting point of a neighbouring operating point.

**Pause.** Press Ctrl+C, or put a file named `PAUSE` in the output folder (from
another window, or when the run has no console). The solver finishes the
iteration it is in, writes all its outputs with status `PAUSED` and a
checkpoint, removes the `PAUSE` file, and exits with status 5. A second Ctrl+C
stops at once without saving. A checkpoint is also written every 500
iterations (`--checkpoint-every`), so a run killed outright, by a closed window
or a power cut, loses at most that much; and at the end of every run, whatever
ended it.

**Resume.** `--resume <folder>` (or the `.bf2d` file itself). The checkpoint
carries the parameters of the case, so nothing else needs to be given:

```powershell
.\build\bf2d_run.exe --nr 24 --nz 60 --output run_A        # Ctrl+C at any point
.\build\bf2d_run.exe --resume run_A                         # carries on to convergence
.\build\bf2d_run.exe --resume run_A --extra-iter 3000       # a stopped run, 3000 more
.\build\bf2d_run.exe --resume run_A --blast-temp-C 1150 --output run_B   # new operating point
.\build\bf2d_run.exe --resume run_A --nr 40 --nz 120 --output run_A40    # same case, finer mesh
```

What happens depends on what the flags change:

| Flags given with `--resume` | Result |
|---|---|
| none, or run control only: `--max-iter`, `--extra-iter`, `--tol`, `--transient-tol`, `--drift-tol`, `--output`, `--case`, `--no-vtk`, `--no-csv`, `--hm-target` | **Exact continuation.** Residual history, relaxation factors and iteration count carry on. The result is bit-for-bit the run that was never paused: the reference case paused at iteration 920 and resumed matches the uninterrupted run in every output file except the wall clock. |
| any operating or model input (blast, charge, burden, physics switches) | **Warm start.** The fields carry on; convergence is tracked afresh, because the old history says nothing about the new operating point. The changed keys are printed. From the converged reference, `--blast-temp-C 1150` converged in 2456 iterations against 4539 from a cold start (the convergence test needs about 2000 iterations of new history in any case). |
| `--close-carbon` / `--close-thermal` | The closure's first pass warm-starts from the checkpoint. A closure can be paused too; resuming it starts the closure again from the pass that was running. |
| `--nr`, `--nz` or the furnace lines | **Warm start on the new mesh** (round 10). Every cell takes the values of the nearest active cell of the saved mesh, the descent flows are recomputed for the new cells, and convergence is tracked afresh. Typical use: converge at 24x60, then refine. |

Without `--output` the continued run writes into the folder it was resumed
from, replacing that run's outputs; give `--output` to keep them. A run that
already reached its iteration limit needs `--extra-iter` or a larger
`--max-iter`. `--sweep` cannot be resumed (its cases are short; re-run it).

**The file.** Binary, about 1.2 MB at 24x60 and 4 MB at 40x120 plus the
history: the parameters as text (readable with any editor near the top of the
file), the loop scalars (relaxation factors, production estimate, coke
temperature and, from round 10, the [C] the carburisation aims at and the
iteration of the last charge rescale; older files load with 4.7 % and 0),
every field array by name and size, the residual history, an
end marker. A truncated or foreign file is refused with a message, never loaded.
Saving writes a temporary file and renames it, so an interrupted save keeps
the previous checkpoint. A checkpoint is for continuing runs of the same
build: a new field or format change is refused by the version check, and a
parameter added to the code later is reset to its default when an older
checkpoint is resumed (`Checkpoint.hpp` explains how to keep it complete).

### Production predicted from the blast (the default; `--fixed-charge` to turn off)

With a fixed charge (`--fixed-charge`; also the library default,
`Parameters::production_from_blast = false`) the blast, coke and ore rates are
all inputs, so carbon balances only when the three happen to agree: at 1300 C
and 8 % O2 the raceway burns ~53 kg coke/tHM more than 18.27 kg/s supplies, and
the model creates it (+11.8 % carbon). `bf2d_run` therefore lets the charge
follow the coke balance (round 10 default; `--production-from-blast` still
accepted), as in Jiao et al., Metall. Mater. Trans. B 51 (2020) 258 and Metals
15 (2025) 1048: ore, coke and flux are scaled together (coke per tonne kept)
until the coke reaching the raceway and hearth equals what they consume, within
0.5 kg/tHM. The given ore and coke rates only seed the search; production is
predicted. `--close-carbon` is not needed (it is switched off), and
`--close-thermal` moves the fuel rate -- coke per tonne of ore -- at fixed blast
instead of the blast. The PINN sweep runs the same way: each case's carbon
closes inside the solve, so only the thermal closure re-runs it. 24x60,
converged:

| | 1300 C, 8 % O2 | reference |
|---|---|---|
| carbon balance, fixed charge -> default | +11.8 % (unconverged run) -> -0.02 % | -0.02 -> -0.05 % |
| ore charged / hot metal | 74 -> 86.7 kg/s / 4912 t/day | 74 -> 74.1 / 4203 |
| coke rate / hot metal temperature | 376 kg/tHM / 1539 C | 376 / 1516 C |

## Key CLI flags

| Flag | Default | Meaning |
|---|---|---|
| `--blast-rate` | 3204 | cold blast, Nm³/min (round 9; 3078 in round 8, 3400 in round 7, 3600 in round 6, 2800 before) |
| `--blast-temp-C` | 1200 | hot blast temperature |
| `--o2-enrich` | 0.04 | oxygen enrichment beyond 0.21 |
| `--moisture` | 15 | blast moisture, g/Nm³ |
| `--pci` | 150 | pulverised coal injection, kg/tHM |
| `--coke-rate` / `--ore-rate` / `--flux-rate` | 18.27 / 74 / 4.405 | kg/s (round 9; coke 17.43 in round 8, 19.42 with 7.2 kg/s raw limestone in round 7) |
| `--flux-cao` / `--flux-mgo` / `--flux-co2` | 0.85 / 0.13 / 0.02 | flux composition as charged: calcined (round 8); raw limestone is 0.52 / 0.08 / 0.38 |
| `--ore-harmonic` | 0.65 | harmonic-mean / mean ore size, for the gas-flow resistance only (round 8) |
| `--solidus-shift` | 100 | rise of the softening onset from unreduced to fully metallized burden, K |
| `--ore-fe` | 0.62 | Fe mass fraction of the ferrous burden |
| `--oc-center` / `--oc-wall` | 2.6 / 4.6 | ore/coke ratio at axis and wall |
| `--nr` / `--nz` | 40 / 120 | mesh (24 / 60 is the validated working mesh) |
| `--max-iter` | 15000 | outer iterations; the reference case converges in ~4500 at 24x60 |
| `--tol` | 1e-3 | convergence on the scaled equation residuals |
| `--transient-tol` | 0.03 | convergence on the energy transient (fraction of the tuyere enthalpy) |
| `--drift-tol` | 3 | convergence: the mean solid temperature must have settled to within this, K. "Settled" means both the last 1000 iterations' move and what is left to come, extrapolated from two windows, are under it; a drift that is not slowing fails. The floor liquid (`liquid_drift_tol_K`, 2 K) and the pressure drop (`pressure_drift_pct`, 1 % of itself) are held the same way |
| `--close-carbon` | off | with `--fixed-charge`: move the coke rate (re-running, warm-started) until the charge supplies exactly the coke the furnace burns; ignored otherwise (the solve closes carbon itself) |
| `--close-thermal` / `--hm-target` | off / 1500 | re-run until the tapped hot metal is at the target: moves the fuel rate (coke per tonne of ore) at fixed blast; with `--fixed-charge`, the blast rate (round 7); a pass counts only if it converged (round 8) |
| `--tuyere-elev` | 0.5 | tuyere centreline above the hearth floor, m |
| `--persist-solids` | off | EXPERIMENTAL: carry the whole solid inventory between iterations |
| `--persist-coke` | off | EXPERIMENTAL: carry the coke inventory only |
| `--deadman-factor` | 0.06 | multiplier on the packed-bed velocity in the deadman |
| `--descent-flux` / `--legacy-flux` | on | condensed energy flux from the descent's per-phase mass flows (conservative; rounds 3, 6) / the old `rho_s_bulk x u` |
| `--hearth-structure` / `--no-hearth-structure` | on | structured hearth: deadman, tiered raceway feed, closed floor, deflection, gas-free pool (rounds 4, 6) |
| `--deadman-voidage` | 0.30 | voidage of the deadman coke bed |
| `--deadman-holdup` | 0.15 | share of the deadman's voids held by stagnant slag and fines (gas resistance) |
| `--deadman-top` / `--deadman-height` | 0 / hearth + bosh/2 | deadman top radius over base radius (0 = cone, round 9; 0.55 = the old frustum) and height above the grid base, m |
| `--axial-descent` / `--burden-follows-wall` | follows wall | pre-round-7 straight-down descent / burden fills the belly (round 7) |
| `--no-liquid-stream` / `--liquid-htc` / `--liquid-hearth-htc` | on / 20 / 2e4 | liquid iron and slag with their own temperature; liquid-coke heat transfer in the dripping zone and in the deadman, W/(m³ K) |
| `--mixed-bed` / `--layered-burden` | layered | gas-flow resistance of one mixed bed of spheres / of ore and coke layers with shape factors |
| `--wustite-shell` | 0.2 | wustite reduction rate factor at 800 C and below (dense iron shell), 1 = off |
| `--liquidus-shift` | 100 | rise of the liquidus from unreduced to fully metallized burden, K |
| `--hearth-loss` | 5 | heat the hearth sump loses before tapping, MW |
| `--resume` | -- | continue a saved run from its folder or `checkpoint.bf2d`; with a new `--nr`/`--nz`, warm start on that mesh (see "Pause, resume and continue") |
| `--extra-iter` | -- | with `--resume`: run up to this many more iterations |
| `--checkpoint-every` / `--no-checkpoint` | 500 / on | checkpoint interval in iterations / write no checkpoint |
| `--production-from-blast` / `--fixed-charge` | on | charge scaled until the coke balance closes, production predicted (round 10 default) / ore, coke and flux rates fixed as given |
| `--params` / `--write-params` | -- | read a `key = value` input file (applied first, flags override) / write every parameter of the case to one and exit |

Diagnostics, by environment variable: `BF2D_ENERGY_DEBUG=1` prints the
plant energy balance term by term, the discrete PDE energy budget per phase
(`PDE-GAS`, `PDE-SOLID`, `PDE-UNSTEADY`) and the enthalpy of what actually
leaves the domain (`PDE-EXIT`); `BF2D_ENERGY_TRACE=1` adds one line per
iteration with the storage term and the cell that moved most;
`BF2D_CLAMP_TRACE=1` lists cells held at a temperature clamp;
`BF2D_CARBON_DEBUG=1` prints the coke-carbon budget (charge, consumption,
outflow, phantom, clipping) and where the inventory sits.

Parameters without a flag -- among them the burden's Mn and P
(`ore_manganese_fraction` 0.0044, `manganese_yield` 0.6,
`ore_phosphorus_fraction` 0.00052) -- are set through `--params`.

## Programmatic use

```cpp
#include "bf2d/Simulation.hpp"
using namespace bf2d;

Parameters p;
p.oxygen_enrichment = 0.06;
p.pci_rate_kg_tHM   = 180.0;
p.validate();                         // throws ParameterValidationError

Simulation sim(p);
SimulationResult res = sim.run();

const PlantPrediction& q = res.prediction;
std::cout << q.hot_metal_t_per_day << " t/day, "
          << q.eta_CO_pct << "% eta_CO, "
          << q.hm_silicon_pct << "% Si\n";
```

---

## Architecture

```
include/bf2d/ + src/
├── Constants.hpp     species indexing, molar masses, true densities
├── Thermo            NASA-7 gas + Maier-Kelley solids, dG fits, Keq, RAFT
├── Parameters        operating conditions, fail-fast validation
├── Mesh              axisymmetric staggered mesh, exact ring volumes
├── Properties        Wilke/Mason-Saxena mixtures, ZBS bed conductivity,
│                     dispersion, Ergun + Reichelt + liquid hold-up
├── Kinetics          shrinking-core reduction, LH solution loss, combustion
├── Raceway           tuyere BC, RAFT enthalpy balance, cavity geometry
├── CohesiveZone      softening/melting, coke slits, dripping zone
├── LinearSolver      CSR, ILU(0), CG, BiCGSTAB, GMRES(m), Jacobi fallback
├── SolverMomentum    Darcy-Forchheimer pressure-Poisson
├── SolverEnergy      block-coupled gas + solid, TVD advection
├── SolverSpecies     conservative mass-fraction transport, burden descent
├── Simulation        outer Picard loop, adaptive relaxation, pause
├── Checkpoint        save the solver state; resume exactly or warm-start
├── PlantOutput       predicted KPIs and balance closure
├── Output            JSON / CSV / VTK / report writers
└── Logging           JSON-lines structured logging
```

### Design decisions

- **No third-party dependency.** SciPy's `spsolve` and `pyamg` are replaced by
  ILU(0)-preconditioned BiCGSTAB with a GMRES fallback (CG for the symmetric
  pressure equation, since the code audit). The upwind FV
  discretisations produce diagonally dominant M-matrices, on which ILU(0)-BiCGSTAB
  converges in tens of iterations, so losing algebraic multigrid costs little at
  plant mesh sizes.
- **Fail fast on input.** `Parameters::validate()` throws before any array is
  allocated. Every numeric field is checked for NaN/Inf.
- **No silent NaN propagation.** Properties clip to physical bounds; solvers
  clamp outputs; the outer loop aborts on a non-finite field.
- **Honest residuals.** Every reported residual is a real `‖Ax−b‖/‖b‖`, or for
  continuity the normalised mass imbalance. Convergence requires all equations
  below tolerance for five consecutive iterations.
- **Production loop is closed.** PCI is quoted per tonne of hot metal; hot metal
  rate depends on reduction; reduction depends on the flame temperature PCI
  affects. Iterating that loop is what makes the model predictive of output
  rather than merely descriptive of an input.

## Tests

```bash
./bf2d_tests            # or: ctest --test-dir build
```

Covers parameters, mesh, thermodynamics, RAFT, properties, kinetics, cohesive
zone, linear algebra, burden composition, end-to-end and robustness — plus
**regression tests pinned to each defect listed above**, so they cannot return:
Boudouard carbon stoichiometry, the 100 % gas-utilisation failure, the intensive
solid heat capacity, composition-dependent bulk density, and exact annular cell
volumes.

---

## Validation status

Built and tested with GCC 16.1 (MinGW-w64, UCRT): **clean at
`-Wall -Wextra -Wpedantic`, 276/276 tests passing** (round 9, plus pause and
resume: 26 tests, among them a save-load-continue run that must match the
uninterrupted one bit for bit; plus 3 for production from the blast; plus 10
for round 10: input file, carbon split, Mn/P, the [C] target, mesh remap;
plus 4 for the code audit: the settled-monitor test, a hostile checkpoint,
nan and overflowing inputs). The suite also passes under AddressSanitizer and
UBSan on Linux (GCC 15, `-D_GLIBCXX_ASSERTIONS`).

> **Round 9 changed the deadman and the reference charge.** The deadman is a
> cone, the hearth sump finishes reducing the slag, and the reference
> operating point is 3204 Nm3/min and 18.27 kg/s coke. See "Round 9" below.
>
> **Round 8 changed the charge.** The flux now comes calcined, as the lime
> of a sinter-fluxed burden does (4.405 kg/s, 85 % CaO); silicon transfer is
> one net reaction; Ergun takes the ore's harmonic-mean size. The reference
> operating point is 3078 Nm3/min and 17.43 kg/s coke, where
> `--close-thermal` meets 1500 C hot metal. See "Round 8" below.
>
> **Round 7 changed the defaults again.** The burden now fills the furnace,
> the dripping iron and slag carry their own temperature, the burden is
> layered for the gas, wustite reduction is held back below 900 C, and hot
> metal is reported as tapped. The reference charge is 3400 Nm3/min and
> 19.42 kg/s coke, the operating point `--close-thermal` finds for 1500 C hot
> metal. See "Round 7" below.
>
> **Round 6 changed the defaults.** The model now runs the conservative
> physics (`--descent-flux`, `--hearth-structure`) at a self-consistent
> reference charge (3600 Nm3/min, 19.8 kg/s coke), converges, and closes
> carbon, oxygen and energy to under 2 %. See "Round 6" below for the current
> reference results; the tables immediately below are the round-2 model,
> kept for the record.
>
> **Read this first (round 3).** The tables in this section, and every case of
> the earlier PINN sweeps, come from runs that stopped at "CONVERGED" after
> about 730 outer iterations. **None of them was a steady state.** The
> convergence test only looked at linear-solve residuals, which are ~1e-12
> after every solve whatever the field is doing; the energy field was in fact
> cycling in the hearth and the whole furnace was drifting. Run on, the
> unmodified round-2 model reaches, at 8000 iterations: pressure drop 0.45 bar,
> hot metal 1598 C, carbon -11 %, oxygen -8 %, energy +36 %. See "The energy
> field never converged" below. The convergence test now includes the energy
> transient, so these runs now report NOT CONVERGED -- correctly.

### Predicted vs plant-typical (default case, 24x60 mesh)

| Quantity | Model | Plant typical | |
|---|---|---|---|
| Hot metal | 4179 t/day | — | |
| Productivity | 2.00 t/(m3.day) | 1.8-2.6 | ok |
| **Hot metal temperature** | **1481 C** | **1470-1530** | ok |
| Hot metal [C] | 4.31 % | 4.4-4.9 | ~ |
| Hot metal [Si] | 0.31 % | 0.3-0.8 | ok |
| Slag rate | 313 kg/tHM | 250-350 | ok |
| Coke rate | 372 kg/tHM | 300-400 | ok |
| Total fuel rate | 523 kg/tHM | 480-540 | ok |
| Solution-loss carbon | 63 kg/tHM | 80-150 | low |
| Top gas CO / CO2 / N2 | 26.4 / 20.3 / 45.9 % | 20-25 / 18-24 / 48-55 | ~ |
| Gas utilisation eta_CO | 43.4 % (45.5-46.1 on finer meshes) | 45-52 | ~ |
| Top gas calorific value | 3699 kJ/Nm3 | 2800-3400 | high |
| Top gas temperature | 187 C | 100-250 | ok |
| **RAFT** | **2024 C** | **2000-2300** | ok |
| **Thermal reserve zone** | **935 C** | **900-1000** | ok |
| **Pressure drop** | **1.49 bar** | **1.0-1.8** | ok |
| **Direct reduction degree** | **0.28** | **0.25-0.45** | ok |

### Balance closure

| Balance | Closure |
|---|---|
| Iron | 0.0 % |
| Carbon | -1.1 % |
| Oxygen | -1.2 % |
| Total mass | -0.6 % |
| Energy | **+29 %** |

The energy figure ROSE from +17 % in the previous round, and that is a
correction, not a regression: the old figure was measured against a burden
enthalpy input that was 17 MW wrong (see "Carbon was not conserved" below).
Against a correct input, the true gap is +29 %.

### Mesh independence

Run to 8000 outer iterations at each resolution.

| Mesh | HM t/day | HM C | eta_CO | TRZ | dP bar | C % | O % | E % |
|---|---|---|---|---|---|---|---|---|
| 16x40 | 4178 | 1519 | 41.1 | 920 | 1.20 | **+40.4** | **+39.6** | -30.0 |
| 24x60 | 4179 | 1481 | 43.4 | 935 | 1.49 | -1.1 | -1.2 | +29.3 |
| 32x80 | 4183 | 1531 | 45.5 | 907 | 1.77 | -1.2 | -0.1 | +29.2 |
| 40x120 | 4186 | 1519 | 46.1 | 903 | 1.54 | -2.3 | -0.8 | +32.9 |

From 24x60 upward, carbon and oxygen close to within about two percent and
eta_CO reaches the plant band on the finer meshes.

**16x40 is not usable.** It reports CONVERGED after ~170 iterations with
carbon and oxygen both ~40 % out, and more iterations change nothing. Both
failures are printed as warnings and carried in `cases.csv`
(`out_carbon_balance_error_pct`, `out_oxygen_balance_error_pct`), so bad cases
are labelled rather than silently exported. **For PINN training, filter on the
balance columns, not on `converged` alone.** Use 24x60 or finer.

### The shrinking-core reversibility factor

Worth recording, because it was silent and it drove almost everything else.

For equimolar counter-diffusion -- one CO in for one CO2 out -- the correct
resistance-in-series form is

```
N = (C_A - C_B/K) / [ 1/(k y^2) + (1+1/K)(R_film + R_diff) ]
```

The (1+1/K) belongs on the TRANSPORT resistances: the product gas has to push
back out through the same film and pores the reactant came in through. This
model had it on the chemical term instead, and

```
(1+1/K) * D_wrong == D_right      identically
```

so every reduction rate was exactly that factor too fast, at every temperature
and every conversion. The damage was stage-selective because it scales with
1/K: hematite (K ~ 4e4) untouched, magnetite (K ~ 2.6) 1.4x fast, wustite
(K ~ 0.65 at 1100 K, 0.34 at 1500 K) **2.5-3.9x fast**.

Wustite is the stage whose over-running drove the burden to full metallization
before it reached the cohesive zone, which starved direct reduction, which left
the bosh without its main heat sink. One sign error, four symptoms.

It does not move the equilibrium point -- both forms vanish together at
C_A = C_B/K -- which is why every Baur-Glaessner regression test passed over it.

### The condensed-phase Cp data was wrong, and it cost tens of megawatts

Every aggregate check on the energy balance came back clean -- top gas, slag,
blast and burden all reproduced by hand to within a percent or two -- which
pointed at a per-species enthalpy rather than at any flow. `thermo_audit`
(`tests/thermo_audit.cpp`) prints the underlying data against Barin/JANAF, and
two entries were badly out:

| species | H(1600)-H(298), model | reference | error |
|---|---|---|---|
| Fe2O3 | 130.4 kJ/mol | 181.4 | **-51.0** |
| Fe metal | 55.5 kJ/mol | 41.3 | **+14.2** |

**Fe2O3 carried `b = 0`** -- the linear-in-T Maier-Kelley term was simply
absent, so hematite's Cp never rose with temperature. Real hematite runs
`98.28 + 77.82e-3 T` below the Neel transition near 950 K and about
148 J/(mol K) above it. The fit was 30 % low by 1200 K.

**Fe metal carried the alpha-iron fit** (`17.30 + 26.70e-3 T`), valid to
roughly 1033 K, applied all the way to the hearth. At 1600 K that gives
60 J/(mol K) against a true gamma/delta value near 30, so tapped metal was
charged about 20 kJ/mol -- some 17 MW -- more enthalpy than it carries.

Neither error is visible in any equilibrium test, because equilibrium comes
from the separate Turkdogan Gibbs fits. Only the heat balance sees them.

The hematite error was the worse of the two, because `dH(T) = dH(298) +
integral of dCp` and there are **three** moles of Fe2O3 on the reactant side:

```
3 Fe2O3 + CO -> 2 Fe3O4 + CO2     dH(1200 K)
    before:  +43.2 kJ/mol     <- endothermic, and wrong
    after:   -55.4 kJ/mol
    Turkdogan Gibbs fit A:  -52.1 kJ/mol
```

The model had the first reduction step absorbing heat when it releases it.

Both phases now use a two-range fit with a break at the transition
temperature, fitted to reproduce reference *enthalpy increments* rather than
published Cp coefficients -- a Cp fit that is excellent pointwise can still
drift once integrated across a transition. Agreement is better than 0.5 kJ/mol
at 800, 1200, 1600 and 1800 K.

The cross-check that matters: the enthalpies come from integrating the Cp
table, while the Turkdogan `A` coefficients are an independent fit to
equilibrium data, and the two are never fitted to each other. After the fix
four of the five independent reactions agree to within ~3 kJ/mol. Before it,
hematite disagreed by 95. `tests/test_main.cpp` pins all of this, plus Cp
continuity across each range break and monotonicity of H(T).

Energy closure: +30.5 % -> +16.7 %.

### What temperature is "hot metal temperature"

The model predicted 1638 C against a tapping range of 1470-1530, and -- worse
-- the number barely moved when the furnace was driven. Blast temperature
+-180 C, oxygen 2-8 %, PCI 120-220 kg/tHM all shifted it by under 10 C, while
RAFT swung over 350 C. Blast temperature and enrichment are the two levers a
plant actually uses to move hearth temperature, so a model that ignores them
is not usable for control work.

None of that was the temperature field. The field was right the whole time:
area-averaged over the hearth it sits at 1527-1534 C, and it responds by
+19.7 C to a 1100 -> 1280 C blast change. The defect was entirely in how the
field was reduced to one number, and it had two independent halves.

**The region.** The old sample ran from the hearth floor to the top of the
raceway -- a full metre ABOVE the tuyeres. That is metal in mid-fall, at peak
superheat, which has not been tapped and has not yet given its heat back to
the deadman coke. Those cells sit at 1700-1800 C against a pool at 1500, and
they carried most of the weight. What is tapped is what has finished
descending and collected BELOW the tuyeres, so that is what is sampled now.

**The weight.** The old form summed `vol * rho * u * T` over a VOLUME, which
is neither of the two things it could sensibly be. A mixing-cup (stream)
temperature is a flux integral over a PLANE, `dA` not `dV`. An inventory
temperature is a mass integral over a volume, with no velocity in it at all.
The volume form carries an extra length factor and biases hard toward wherever
liquid moves fastest -- the narrow, hot dripping channels, precisely the
material least representative of the pool.

The replacement is a liquid-volume-weighted mean over the sub-tuyere pool,
excluding the raceway void and excluding coke, which is drained past rather
than tapped.

One subtlety decides whether the number responds to anything at all: the
weight must **not** include `rho_s_bulk`. A real hearth is a continuous bath
at liquid fraction near one, but this model has no free-bath formulation and
carries the hearth as a packed bed with liquid trickling through it, so
`rho_s_bulk` there is the dripping-zone holdup correlation, 0.03-0.05, not a
bath density. That correlation is anti-correlated with temperature -- hotter
cells hold less -- so weighting by it cancels the very signal the KPI exists
to show. On identical fields:

| weight | T(1100 C) | T(1200 C) | T(1280 C) | response |
|---|---|---|---|---|
| liquid volume | 1520.6 | 1534.5 | 1540.3 | **+19.7** |
| liquid mass (`* rho_s_bulk`) | 1500.4 | 1500.6 | 1501.2 | +0.8 |

The other test is robustness to the arbitrary part of the choice. Over the
pool the answer moves about 20 C as the sampling band is widened tenfold;
flux-weighted over a volume it swings 1565 -> 1626 C over the same range and
lands outside the tapping band entirely. A KPI that depends that strongly on a
modelling convention is measuring the convention.

Result: 1638 -> 1497 C, inside the tapping range at every mesh from 24x60 up
(1488-1531). The same defect was inflating the energy balance, because the
metal stream was being priced at 1638 C on the way out; fixing it moved energy
closure from +35.0 % to +30.5 % as a side effect.

### The energy equation is solved in enthalpy form

A convective flux carries h_s(T), not cp(T)*T, and the two differ whenever cp
varies. Here it varies with both temperature and composition: the gas runs from
N2-rich and cold to CO2-rich and hot, the burden from hematite at 840 J/(kg K)
to metal and slag above 1100. Using cp*T overstates the enthalpy a stream
carries by 24 % at 2400 K and nearly 4x at 400 K, and the error does not cancel
between inlet and outlet because cp differs at the two ends -- about 13 MW on
the gas and 26 MW on the burden.

The fix is a deferred correction: the matrix still carries F*cp*T, which is what
keeps it diagonally dominant and bounded, and the difference F*(h_s - cp*T) is
evaluated from the previous iterate and moved to the right-hand side. At
convergence the scheme is exactly enthalpy-conservative. Carbon closure went
from -3.7 % to +0.26 % and oxygen from -2.8 % to +0.18 % on this change alone.

### Carbon was not conserved by the solid transport

The previous round concluded that the raceway "takes whatever carbon it
needs" and that this manufactured carbon. That was wrong, and it was found to
be wrong by measurement before anything was changed: a coke-carbon budget
(`BF2D_CARBON_DEBUG=1`) closes to 0.001 kg/s and shows the raceway sink
removing exactly what the gas receives. The leaks were elsewhere, all in the
solid transport, and they were invisible to every other output.

**1. The stockline did not charge what you set.** The transport charged
`|u| x f_in x rho_in` at the top face, with `u` derived from the current cell
composition. It took in 18.06 kg C/s against 15.66 intended, and raising the
coke rate 22 % raised the coke actually entering by only 4 %. Fixed by one
function, `columnCharge`, used by both the descent integration and the
transport, so the two can never disagree about what was charged.

**2. The bulk composition was not the bulk composition.**
`burdenInletComposition()` returned an AREA-weighted average of local mass
fractions across the radius. Coke-rich centre layers carry a high coke
fraction at a low bulk density, and mass fraction is convex in the local
ore/coke ratio, so the bias always ran the same way: 18 % too much coke at
the default charge, and too little iron oxide to match. The same function fed
the oxygen and enthalpy inputs to the balances, so they were being checked
against an input that was not the charge -- the burden enthalpy was 17 MW
off, which is why the energy closure now reads higher. Now computed directly
from the charged component masses, and pinned by tests to 1e-9.

**3. Face velocities were averaged, not upwinded.** Across the deadman
boundary, where the bed velocity drops seventeen-fold, a face average put the
transported flux at about half the descending flux. Each face now takes the
velocity of the cell the material is leaving.

**4. The liquid velocity switched on a binary flag.** `in_dripping` is just
`T_s >= T_liq`, and for metallised burden the liquidus sits at about the
hearth temperature. Cells there flipped class as their temperature moved by a
degree, and the two velocity formulas differ by about 20x. The inventory
density now blends continuously across the top of the softening window
(sigma 0.9 to 1.0); cells clearly packed or clearly dripping are unchanged.

What these moved, at the reference case:

| | before | after | plant |
|---|---|---|---|
| carbon balance | +3.2 % | -1.1 % | |
| oxygen balance | +3.8 % | -1.2 % | |
| CO / N2 | 28.9 / 42.9 % | 26.4 / 45.9 % | 20-25 / 48-55 |
| eta_CO | 41.7 % | 43.4 % | 45-52 |
| HM [Si] | 0.07 % | 0.31 % | 0.3-0.8 |

Across an 8-case designed sweep of the operating envelope, mean carbon error
fell from 15.4 % to 12.4 % and mean eta_CO rose from 40.8 % to 43.7 %.

**What is NOT fixed: the per-iteration inventory rebuild.** The transport
still restarts every outer iteration from `f_solid x rho_s_bulk`, where
`rho_s_bulk` comes from a voidage correlation rather than from the transport.
Wherever the two disagree -- the deadman and the hearth -- the pseudo-time
term stays non-zero at convergence and acts as a source or sink of mass. At
the reference case it is now small (0.14 kg C/s), but across the envelope it
still leaves carbon 4-25 % out per case.

Carrying the inventory forward instead (`--persist-solids`) is exactly
conservative and is implemented, but it is OFF by default because it exposes
a remaining instability: some cell, after the fixes above an outer-column
floor cell, still accumulates without bound. Under the rebuild that error was
wiped every iteration and never seen. Finding and removing that last
amplifier is what stands between this model and exact solid conservation.

**The convergence test could not see any of this.** The solid residual was
`||Ax - b|| / ||b||`, which is near zero after every linear solve by
construction, so a run could be CONVERGED while still creating or destroying
kilograms of carbon per second. The solid solve now also measures the rate of
inventory change as a fraction of the charge; it gates convergence when the
inventory is persisted.  Otherwise it is computed (`solid_transient` in the
solid solve's result) but not yet written to the report or `cases.csv` --
exporting it, so PINN rows can be filtered on it, is a small next step.

Two things were tried and rejected, by measurement:

- **Removing the deadman velocity factor** (`--deadman-factor 1.0`). It looks
  like pure error -- in a column-only descent it cannot change the steady coke
  flux -- but removing it pushed carbon and oxygen to 27-28 % out. The 0.06
  is entangled with the hearth bed structure and stays.
- **Raising the blast rate** to the model's own sizing rule, re-measured after
  these fixes. 2800 -> 3500 Nm3/min brings N2 into band (48.3 %) and the
  energy gap down to 12.6 %, but carbon goes from -1.1 % to +10.5 % and eta_CO
  falls. More blast oxygen asks the raceway for more carbon than an unchanged
  coke charge supplies, and the model manufactures the shortfall instead of
  reporting a coke deficit. Blast and coke have to move together, from a
  self-consistent charge balance -- and the model should flag a coke deficit
  rather than absorb it.

### Most of the envelope carbon error was an infeasible charge, not a bug

After the solid-transport fixes above, carbon still closed to 4-27 % per case
across the operating envelope. Decomposing each case with the carbon budget
showed the gas side closing to within a few tenths of a kg/s and the raceway
sink always met -- and the per-iteration inventory phantom accounting for the
whole of the excess, +1.3 to +4.8 kg C/s, always positive: the solver was
CREATING coke.

That is what the rebuild does when a charge does not supply the coke the
furnace consumes. Raceway combustion (set by blast oxygen), solution loss,
direct reduction and dissolution together asked for more coke than those
cases charged, and the rebuild refilled the bed each iteration. The test was
direct: adding exactly the measured shortfall as coke took the worst case
from **+25.9 % to -0.3 %**, with everything else staying in plant range.

So the model conserves carbon when the charge is feasible; the sweep was
building charges that are not. `makeConsistentOperatingPoint` sizes the blast
on an assumed 80 kg/tHM of solution loss and knows nothing of direct
reduction or dissolution. The worst case was 101 kg/tHM short of coke.

Three changes follow:

- **`coke deficit` is now an output** (report, JSON, `cases.csv`), in kg
  coke/tHM, with a warning above 5. Under the default solver it is the coke
  the solver had to manufacture; with a carried inventory it is the raceway
  sink the bed could not meet. The reference case reads 0.5 kg/tHM.
- **`--close-carbon`** raises the coke rate by the measured deficit and
  re-runs until the charge is feasible. The worst case needed three passes:
  101 kg/tHM short, then 4.6, then 0, ending at carbon -1.6 %.
- **The PINN sweep does this for every case by default** (`close_carbon`,
  `coke_passes = 3`, `coke_tol_kg_tHM = 2` in `SweepSpec`) and records the
  final, feasible coke rate.

Effect on the same 8-case envelope sweep (seed 7):

| | original | design charges | carbon-closed |
|---|---|---|---|
| carbon %, mean / worst | 15.4 / 28.3 | 13.0 / 26.8 | **-2.3 / 7.9** |
| coke deficit, kg/tHM | - | - | 0.0 every case |
| converged | 8 / 8 | 8 / 8 | 7 / 8 |

Seven of the eight cases close carbon to between -3.3 % and +1.1 %, in two or
three passes each. The eighth did not converge (8000 iterations, pressure drop
0.26 bar, oxygen -20 %) and is flagged `converged = 0` in `cases.csv`; filter it
out as you would any non-converged case.

**What closing carbon revealed.** The feasible charges need 386-487 kg of
coke per tonne of hot metal, mean 427, against a plant band of roughly 300-400
at these PCI rates. The model consumes more carbon than real furnaces do --
some combination of too much solution loss or direct reduction, or a raceway
burning more carbon than real blast practice. That is now a single, measurable
calibration target: plant coke rate against plant blast volume and top-gas
analysis.

### Two energy-equation defects

**The charge entered carrying the wrong enthalpy.** The deferred correction
that puts solid convection on sensible enthalpy took the stockline inflow at
the TOP CELL's enthalpy rather than the inlet's, so the burden entered the
furnace already holding the heat of the cell it was entering -- a source at
the stockline that grows as the top heats. It was worth about 9 MW at the
reference case and about 40 MW once the top had heated. The same code invented
an inflow at every stair-step of the shaft wall. Fixed in all modes: energy
closure 29 % -> 24 %, top gas 187 C -> 140 C.

**Mass moving from solid to gas carried no enthalpy in either phase.** The
reaction heat is `-dH(T) x rate`, evaluated at temperature, and that is
exactly the bookkeeping in which transferred mass must carry its own
sensible enthalpy. The gas received oxygen, gasified carbon and volatiles at
effectively zero enthalpy; the bed kept it. Fixed only with a carried
inventory, because only then does the solid side give the same enthalpy up.

### Carried-inventory modes: implemented, conservative, not yet calibrated

`--persist-solids` carries every phase's inventory between iterations. It is
exactly conservative -- the coke budget closes to 0.000 kg/s, with no
clipping -- and getting there needed four things: the kinetics bounding
consumption by the real inventory, sinks treated implicitly (Patankar's
linearisation), the solid solve going to its quasi-steady solution (under-
relaxing it let the inventory lag the velocity and release 39 kg/s bursts of
iron into single hearth cells), and the energy equation using the transport's
own mass flux.

It is OFF because the rest of the model was calibrated against the rebuild's
artefacts. With consistent fluxes the liquid dripping through the hearth
carries its real, small, thermal mass and heats to ~2000 C; the cohesive zone
reads 0.4 bar of pressure drop against 1.0-1.8; and only 2 of 8 envelope cases
converge. It also exposes that 3-13 % of the iron leaves the furnace unreduced
(slag FeO 10-33 % against under 1 % in plant). The rebuild had hidden that by
resetting the inventory and assuming all iron becomes metal; the carried mode
measures it (`iron leaving unreduced`, `slag FeO`). In the deadman, the 0.06
velocity factor builds a coke inventory 17x packing, which dilutes the FeO
fraction and slows direct reduction about 17x; setting `--deadman-factor 1.0`
restores a physical coke inventory and halves the unreduced iron.

`--persist-coke` carries coke only. It removes the coke phantom at a converged
solution, but moves the gas-side balances and the pressure drop enough that
it does not beat the default overall either.

Calibrating either mode -- hearth heat sinks, cohesive-zone permeability,
deadman structure, slag-coke reduction -- is what the plant data in the data
request is for: per-cast slag FeO, pressure taps by elevation, per-cast hot
metal temperature, and hearth geometry.

### The energy field never converged (round 3)

**How it was found.** `BF2D_ENERGY_DEBUG=1` now prints a discrete energy
budget of the assembled equations: every boundary flux, reaction heat,
exchange and wall term per phase, and every term that is none of those --
heat the discretisation itself makes or destroys. Its first reading at the
reference case did not close by 190 MW, and the missing term was the
pseudo-time storage: the field the run called converged was still moving.
`BF2D_ENERGY_TRACE=1` showed why. Every iteration, the same few hearth cells --
all metal and slag, no coke, sitting at their liquidus -- flipped between
packed and dripping and jumped 150-300 K, releasing up to +390 MW of storage.

**The amplifier: the condensed energy flux was not the mass flux.** The solid
energy equation carried `rho_s_bulk x u_mix`. But `u_liq` is computed for the
dripping-zone density `rho_eff`, up to 20x below `rho_s_bulk`, so in the hearth
the energy equation moved about six times the mass the furnace produces --
381 kg/s through the floor against ~63 -- and that phantom flux switched with
the softening state of exactly the cells that cycled. The budget measured it
directly: 407 MW of interior face non-conservation, 635 MW through the floor.

**What was fixed, in every mode**

| Defect | Size at the reference case | Fix |
|---|---|---|
| TVD correction taken from the upwind cell of each face, never given to the downwind one | +43 MW created | conservative face flux, both cells (`tvdFaceFlux`) |
| Gas diagonal kept the inflow capacity where inflow cp > outflow cp | -20 MW destroyed | diagonal = outflow capacity, always |
| Convergence blind to a moving energy field | runs CONVERGED mid-cycle | `energy_transient` gates convergence |

**What was added, opt-in: `--descent-flux`.** The condensed energy flux comes
from the descent integration's own per-phase mass flows, which are
conservative by construction:

- each face carries what its upwind cell sends, at the composition of the
  FLOW (metal-rich), not the inventory (coke-rich) -- pricing the total at the
  inventory composition sent 53 kg/s of iron through the floor against 45.9
  charged;
- consumed mass leaves at the enthalpy of what was consumed, phase by phase.
  Coke holds ~3.9 MJ/kg of sensible heat at 2000 C, the metal-and-slag mixture
  ~1.6; charging the mixture value left the difference behind and drove a row
  of tuyere-level cells past the flame temperature into the 2400 K clamp;
- a cell whose kinetics over-consume a phase scales its whole solid source by
  one factor, which conserves atoms (clipping each phase alone created iron).

With it the limit cycle is gone (largest per-iteration change 160 K -> 2 K, no
clamped cells), and **the PDE's own exit streams close energy to within the
storage still in flight**: 5.7 MW (1 % of throughput) at 8000 iterations,
25 MW at 3000.

Carbon and oxygen do NOT close in this mode, and it is worth saying why. The
kinetics act on the rebuilt inventory; the energy flux follows the flow. Where
the kinetics ask a cell for more FeO than the flow brings it, the descent
scales that cell's sources down -- but the gas has already received the
oxygen. At 3000 iterations: carbon -9.8 %, oxygen +7.7 %, 44 % of the iron
leaving unreduced. (An earlier version clipped each phase on its own; that
created iron, hid the unreduced FeO, and read +0.05 % / -0.17 %. The test
`descent flux: iron leaves the floor at the rate charged` pins this.)

**Why it is not the default: both modes drift into a chilled state.** Run
long enough, the default and the descent-flux model alike slide into a state in
which half the iron leaves the hearth unreduced:

| | round 2 @733 (old stop) | round 2 @8000 | default @8000 | `--descent-flux` @8000 |
|---|---|---|---|---|
| pressure drop, bar | 1.50 | 0.45 | 0.47 | 0.34 |
| hot metal, C | 1480 | 1598 | 1568 | 1549 |
| top gas, C | 140 | 206 | 158 | 143 |
| energy transient, % | (not measured) | -- | 410 | 18 |
| FeO / Fe leaving floor, kg/s | -- | -- | 26 / 25 | 32 / 20 |

The mechanism is structural. The hearth carbon sink is spread, weighted by
coke fraction, over every cell below `tuyere_elevation + max(raceway height,
1 m)`; once the coke reaching it no longer covers raceway combustion plus
dissolution, it takes ALL of it, and there is no coke left anywhere in the
hearth -- not even on the axis, where the deadman should be. FeO dripping into
a coke-free hearth cannot be reduced directly, less reduction means less gas
and heat, and the state keeps sliding. The hearth also holds gas at
2040-2085 C flowing below the tuyeres, which a real hearth (a liquid pool)
does not. The old default only ever looked plausible because its phantom flux
and limit cycle kept stirring the hearth, and because runs stopped early.

**Next step**: give the hearth a structure -- a deadman coke bed the raceway
does not consume, and no gas flow below the tuyere plane -- then make
`--descent-flux` the default and recalibrate.

Two experiments were tried and rejected by measurement: a C1 (smoothstep)
latent-heat distribution (cycle 160 -> 112 K, not the cause) and blending the
dripping-zone voidage and hold-up continuously (pressure drop 0.68 bar,
carbon +33 %).

**Reporting.** In `--descent-flux` mode `iron leaving unreduced`, `slag FeO`
and the oxide oxygen in the oxygen balance now come from the per-phase floor
flows. The plant energy balance still prices all iron as hot metal, so when
iron leaves as FeO it reports a gap equal to the FeO's formation enthalpy --
that is a reporting gap, not an energy error in the PDE; the `PDE-EXIT` line of
`BF2D_ENERGY_DEBUG` gives the PDE's own closure.

### A structured hearth (round 4, `--hearth-structure`)

Following Austin, Nogami & Yagi, *A mathematical model for blast furnace
reaction analysis based on the four fluid model*, ISIJ Int. 37 (1997) 748:
coke combustion is confined to the raceway; the deadman is a near-stagnant coke
bed (100x solid viscosity there) that loses coke only to chemical reactions;
carbon dissolves into the metal along its path. Dissection and probing data
agree: deadman coke stays one to four weeks, and its central voidage is 0.36 at
4.5 m and 0.27 at 1.5 m above the hearth bottom (another dissection: 0.55
average, 21 mm coke). `--hearth-structure` implements this as three changes:

1. **Raceway combustion only at the raceway cavity and the deadman top.** The
   deadman-top cells stand in for the coke that in a real furnace flows around
   the deadman into the raceway, which an axial-only descent cannot route.
   Each feed cell gives in proportion to the coke FLOWING INTO it.
2. **The deadman is never burnt**; dissolution (~50 kg/tHM) stays spread over
   the hearth, deadman included.
3. **No gas below the tuyere row**: every gas face of the pool rows carries
   10^4 x the Ergun resistance.

Two intermediate versions were measured and rejected. Weighting the feed by the
coke each cell HOLDS let the coke-packed deadman-top cells hand over all of
it, so the deadman emptied (43 % of iron unreduced). Feeding combustion from
every cell of the raceway BAND compounded, row by row, into a bed with no coke
below the tuyeres, where FeO dripping through had nothing to react with
(30 %).

At 8000 iterations, reference case, with `--descent-flux` (the hearth column
also with `--deadman-voidage 0.36`, the dissection value near tuyere level):

| | descent flux only | + hearth structure | plant |
|---|---|---|---|
| carbon / oxygen balance | -14.9 / +6.4 % | **+1.1 / +3.0 %** | 0 |
| direct reduction degree | 0.10 | **0.27** | 0.25-0.45 |
| iron leaving unreduced | 55 % | **21 %** | <1 % |
| energy transient | 18 % | 16 %, still falling | <1 % |
| pressure drop | 0.34 bar | 0.40 bar | 1.0-1.8 |
| reported hot metal | 1549 C | 1305 C | 1470-1530 |

Without `--descent-flux` the hearth structure does not help: the hearth still
cycles by +-370 K. The two belong together.

**What is left is a cold centre.** All of the remaining unreduced iron comes
from the columns inside r = 2.7 m, whose burden reaches the floor at
1000-1210 C without ever melting; the outer half reduces almost completely and
its metal leaves at 1460-1970 C (Fe-weighted mean about 1610 C). The reported
hot-metal temperature is dragged down by the unmelted central burden it
averages in. The cause is gas distribution: with the pressure drop at 0.4 bar
against 1.0-1.8, the raceway gas rises along the wall and little of it
penetrates the 4 m to the axis. Deadman voidage barely matters (0.30 -> 0.45
moves unreduced iron 30 % -> 26 %). The next step is the bed permeability
and radial gas distribution, calibrated against pressure taps by elevation.

`BF2D_HEARTH_DEBUG=1` prints the raceway demand against the coke arriving at
the feed cells each iteration; with `BF2D_ENERGY_DEBUG=1` the `FLOOR-FLOW`
lines list, column by column, the FeO, Fe and coke leaving the floor and their
temperature, and the `RXN` lines give every reaction's total rate (mol/s and
mol/tHM) and heat (MW). In `--descent-flux` mode the reported surplus coke is
now the coke leaving the floor in the descent flows.

### Every configuration drifts into a chilled furnace (round 5)

Run past the seeded initial condition, every configuration tried passes
through a plant-like state at 1500-2000 outer iterations and then slides into
the same chilled one. The mechanism shows in the reaction-by-reaction heat
breakdown (`RXN` lines of `BF2D_ENERGY_DEBUG`), reference charge,
`--descent-flux --hearth-structure`, blast 3300 Nm3/min:

| | 1500 iterations | 10000 iterations |
|---|---|---|
| wustite reduced by CO in the shaft | 365 mol/s | 157 mol/s |
| direct reduction | 178 mol/s, -25 MW | 367 mol/s, -51 MW |
| solution loss | 85 mol/s | 12 mol/s |
| hot metal | 1701 C | 1125 C |

As the shaft cools, gas reduction of wustite slows; the wustite reaches the
bosh and is reduced directly, whose endotherm cools the lower zone further.
It is the furnace-chilling feedback of real operation, and the model falls
into it at a charge (523 kg/tHM fuel) that a real furnace runs hot on.

What was tried, each at 8000-20000 iterations, all ending chilled:

| change | outcome |
|---|---|
| blast 2800 / 3100 / 3300 / 3500 Nm3/min | 3300 is in the plant band for N2, eta_CO and hot metal at 8000 iterations, then still chills by 20000 |
| coke rate 18 -> 16 -> 15 kg/s | the surplus coke at the floor stays (~40 kg/tHM) and a raceway deficit appears: the surplus is structural, not the charge |
| centre-coke charging (ore/coke 2.6 -> 1.0 / 0.5 at the axis) | no material change |
| deadman voidage 0.30 -> 0.36 -> 0.45 (dissection range) | unreduced iron 30 -> 26 % only |
| energy relaxation floor 0.5 | transient falls three times faster, same end state |
| raceway feed by priority (cavity first, deadman top keeps its own consumption) | rejected: 166 kg/tHM surplus coke, carbon +42 % |
| kinetics on the composition implied by the descent flows | rejected: 78-97 % unreduced, carbon +69 % |
| `--persist-solids --hearth-structure` | rejected: 71-94 % unreduced |

**What this means.** The plant-like numbers this model has ever produced came
from a hot initial condition caught early, plus (before round 3) the phantom
heat of the condensed-phase flux. Its honest steady state at the reference
charge is chilled. The remaining surplus-coke and carbon errors in
`--descent-flux` mode come from the solid being described twice -- the
kinetics act on the rebuilt transport inventory, the energy flux on the
descent flows -- and the two disagree wherever they react different material.

**What it needs next**, in order:

1. One description of the solid that the kinetics, the transport and the
   energy flux all share -- the carried inventory of `--persist-solids` is the
   right foundation, but it needs the descent's mass flows for its fluxes and
   a stable liquid-velocity model.
2. Calibration of the three things that set the shaft's thermal state, against
   plant data: in-burden probe temperatures and the thermal reserve zone,
   top-gas analysis (indirect reduction of wustite at 700-900 C), and pressure
   taps by elevation (cohesive-zone permeability).

`--descent-flux --hearth-structure` remains the best-founded combination (it
closes carbon and oxygen to 1-3 % at 8000 iterations); the defaults are
unchanged because no combination yet has a steady state worth defaulting to.

### Round 6: one consistent solid, a closed hearth, a furnace that runs hot

Round 5 ended with every configuration drifting into a chilled furnace. The
first measurement this round showed why the "hot" early states were never
real: the kinetics consumed material the burden flow never brought. At the
reference case the reduction kinetics asked for 47.6 kg/s of FeO in cells the
descent supplied with 29.3 -- they ran on the REBUILT transport inventory at
packed-bed density, while liquid FeO drains through the dripping zone an order
of magnitude thinner -- and the gas kept the oxygen, CO and heat of 18 kg/s of
FeO that went on down the furnace unreduced.

**What changed** (all of it is the new default):

| change | why |
|---|---|
| kinetics, hearth sinks, deflection and volatile release computed in ONE top-down sweep with the descent | every cell reacts with the flow that actually arrives in it; "asked" now equals "applied" exactly (`DESCENT` lines of `BF2D_ENERGY_DEBUG`, and a test) |
| reaction rates bounded by the flow arriving in the cell (`flow_in`) | the inventory bound could not see a thin, fast liquid stream |
| unmelted burden deflected outward around the deadman | an axial-only descent pushed cold central ore through the deadman; the radial solid flux is in the energy equation and exactly conservative |
| hearth floor closed to coke; raceway fed by the deadman top (keeping what the deadman itself consumes), then the cavity, then the floor | coke reaching the floor is deadman coke and can only burn or dissolve; discharging it lost up to 35 MW |
| direct-reduction onset ramped over softening 0.05-0.35 and 1150-1250 K | the hard switch at sigma = 0.10 made threshold cells flip the endotherm every iteration |
| wustite reduction kinetics from Takenaka et al., Comput. Chem. Eng. 10 (1986) 67 (CO 69.5 kJ/mol, H2 63.6) | the model carried 114 / 102 kJ/mol -- the hematite stage's value -- so gas reduction of wustite was 5-25x too slow across 900-1200 K |
| moisture and carbonate released per column, as that column heats through its band | spread over the band by volume, calcination took CO2 from the coke-rich centre where no flux flows: -20 MW, the whole of a -7 % energy error |
| relaxation adapts on the equation residuals only; energy relaxation floor 0.5 | steering by the energy transient (which grows with the relaxation) kept the factor bouncing 0.1-0.9 |
| energy balance taken on what the PDE actually discharges; carbon balance with the carbon actually dissolved; flame credited with the burnt coke at its own temperature | the plant balance priced idealised streams (all iron as hot metal) |
| convergence = equation residuals < 1e-3, energy transient < 3 %, AND mean solid temperature drifting < 3 K per 1000 iterations | the transient alone was met after 3000 iterations while hot metal was still 170 K from where it settled |
| `--close-carbon` two-sided (surplus lowers the coke rate) with a bracketing secant (`CokeClosure.hpp`); last pass kept | the plain update overshot and alternated between deficit and surplus |
| PINN residuals on the descent flows | the solid-carbon residual is now zero to machine precision on the exported data |

**The reference charge was infeasible.** A per-tonne Rist-type balance of the
old reference charge: at 2800 Nm3/min (961 Nm3/tHM) the lower zone can afford
direct reduction up to r_d ~ 0.31 while the shaft gas forces r_d >= ~0.41 --
no hot steady state exists, and the honest model correctly chills. At 3600
Nm3/min (1240 Nm3/tHM, ordinary practice for this fuel rate) one does. The
defaults are now blast 3600 Nm3/min and coke 19.8 kg/s, the carbon-closed
rate (coke deficit 1.7 kg/tHM, no surplus).

**Reference case, defaults, 24x60** -- converged after 7135 iterations
(138 s), energy transient 0.59 %:

| | model | plant |
|---|---|---|
| carbon / oxygen / energy balance | +0.3 / +1.6 / +0.05 % | 0 |
| hot metal, at the domain exit | 1567 C | 1470-1530 tapped (the hearth's own losses are not modelled) |
| [C] / [Si] / [S] | 4.48 / 0.71 / 0.009 % | 4.4-4.9 / 0.3-0.8 / 0.02-0.05 |
| top gas CO / CO2 / H2 / N2 | 22.0 / 21.5 / 3.0 / 49.9 % | 20-25 / 18-24 / 2-6 / 48-55 |
| gas utilisation eta_CO | 49.4 % | 45-52 |
| top gas temperature | 226 C | 100-250 |
| RAFT / raceway depth | 2114 C / 1.17 m | 2000-2300 C / 1.0-2.0 m |
| slag rate / productivity | 304 kg/tHM / 2.01 t/m3/day | 250-350 / 1.8-2.6 |
| metallization at the cohesive zone | 93 % | >90 |
| coke rate / total fuel rate | 407 / 557 kg/tHM | 300-400 / 480-540 |
| direct reduction degree | 0.20 | 0.25-0.45 |
| thermal reserve zone | 770 C | 900-1000 |
| pressure drop | 0.56 bar | 1.0-1.8 |
| iron leaving unreduced (slag FeO) | 8.0 % (24 %) | <1 % (<1 %) |

**Still wrong**:

- **Iron leaves partly unreduced** (8 %) and the slag carries far too much FeO.
  The hearth pool, where slag FeO is reduced over hours of contact with the
  deadman coke, is 0.5 m deep in this mesh.
- **Thermal reserve zone ~200 K low and pressure drop ~half the plant's.**
  Both point at the shaft and cohesive zone: gas-solid heat exchange and the
  permeability of the softening layers, which need pressure taps by elevation
  and in-burden probe temperatures to calibrate.
- **The model needs ~20-40 kg/tHM more fuel than plants** for a hot furnace at
  this burden (round 2 found the same).
- **The PINN sweep's envelope is too lean for this model.** It samples coke at
  300-430 kg/tHM and sizes the blast on an assumed solution loss; the low-fuel
  samples chill (two test cases: 1250 C and 1000 C hot metal, a third of the
  iron unreduced). The next step is an operator-style closure that adjusts
  the fuel rate to hold the thermal state, as a real furnace's control does.
- **Convergence**: 7000-15000 outer iterations at 24x60 (2-3 minutes). The
  energy transient keeps a noise floor of 1-3 % from cells near the onset of
  direct reduction; the drift criterion is what certifies a steady state.
- **The carbon closure is noisy near the balance point** because each pass is
  itself a converged-to-tolerance run; give it a looser tolerance or start it
  close to the balance.
- A lead not pursued: feeding the descent-implied composition to the
  properties and cohesive zone as well (not only the kinetics) cut unreduced
  iron from 7 % to 2 % in one test but converged more slowly and ran the hearth
  hotter.

The pre-round-6 physics is still available: `--legacy-flux
--no-hearth-structure`, with the old charge `--blast-rate 2800 --coke-rate 18`.

### Round 7: the burden fills the furnace, the liquid has its own temperature

Round 6 left four things wrong: ~8 % of the iron leaving unreduced, a thermal
reserve zone at ~770 C, a pressure drop of ~0.56 bar, and a fuel rate
20-40 kg/tHM above plants. Rechecking them found three structural defects and
two reporting errors behind them.

**What was wrong**

| defect | what it did |
|---|---|
| the burden fell straight down the columns it was charged into, all inside the 4.2 m throat | the 4.2-5.6 m annulus of the belly and bosh -- 40 % of the cross-section -- held no moving burden; 40 % of the bosh gas rose through it heating nothing, the shaft ran cold, the cohesive zone sat at 0-4.8 m, and the unmelted burden piled onto the deadman flank and left 8 % of the iron unreduced through one column |
| iron and slag shared one temperature with the coke | below the cohesive zone the coke is within tens of kelvin of the bosh gas, past 2000 C at the raceway, so the liquid left the domain at 1820 C (2050 C once the furnace was otherwise fixed): 15-30 MW of superheat a furnace keeps in its gas |
| the raceway cavity was centred on the tuyere axis | half of it hung below the tuyere row, in the gas-free hearth pool: coke "burnt" half a metre under the tuyeres and the liquid draining past was heated to flame temperature there |
| the gas saw one mixed bed of spheres at the mean size | the shaft burden is layers of small angular sinter and coke; Ergun's diameter is sphericity x size, and coke loses a third of its size before the tuyeres |
| wustite reduced as fast below 900 C as above | a dense iron shell holds it back below ~900 C (Noguchi et al., ISIJ Int. 53 (2013) 1350); without it a third of the iron was metallic by 800 C and the gas reached the wustite equilibrium high in the shaft |
| reporting | "direct reduction degree" divided by the oxygen of all three stages (0.20 for a Rist degree of 0.30); "solution-loss carbon" left out the explicit FeO + C route (13 kg/tHM for ~65); "hot metal temperature" was a pool average (1567 C) while the liquid actually leaving was at 1821 C; the reserve-zone figure averaged every row between 527 and 1127 C |

**What changed** (all on by default; each has a switch back)

| change | switch |
|---|---|
| the burden follows the wall: every column keeps its share of the cross-section from row to row (`Mesh::desc_src`), so it fills the belly and converges through the bosh. The descent, the kinetics sweep, the solid transport, the energy equation and the PINN residuals all use the one map | `--axial-descent` |
| the draining iron and slag carry their own temperature T_l (`LiquidStream.hpp`): melt joins the stream at its liquidus, exchanges heat weakly with the coke while it trickles through the dripping zone (`liquid_bed_htc`, 20 W/m3K -- the Hatano / Austin, Nogami & Yagi contact factor of 0.02) and strongly while it percolates the deadman; every transfer is priced once, so bed + liquid is exactly conservative | `--no-liquid-stream`, `--liquid-htc` |
| raceway cavity rises from the tuyere (centre at tuyere + 0.25 h), none of it below the tuyere row | -- |
| layered burden: ore and coke layers at their own voidage (0.40 / 0.50) and Ergun diameter (sphericity 0.65 / 0.72; coke at 0.65 of its size by the tuyeres), in series vertically and in parallel sideways; the deadman's voids 15 % held by stagnant slag and fines | `--mixed-bed`, `--deadman-holdup` |
| wustite reduction slowed below 900 C by the dense iron shell (x0.2 at 800 C, none above 1000 C) | `--wustite-shell 1` |
| liquidus of fully metallized burden 1500 C (+100 K over unreduced; was +140) | `--liquidus-shift` |
| hot metal reported as TAPPED: the liquid leaving the domain floor (the top of the sump) less the sump's heat loss, 5 MW (~0.1 GJ/tHM, the hearth heat load plants measure); the floor stream is reported as "entering the hearth" | `--hearth-loss` |
| direct reduction degree as Rist defines it (wustite stage); solution-loss carbon = all carbon gasified outside the raceway; reserve zone = the 100 K band the area-weighted shaft profile spans over the greatest height, with that height | -- |
| convergence also requires the liquid leaving the floor to have settled (< 5 K over 1000 iterations) | `liquid_drift_tol_K` |
| `--close-thermal`: the blast (so the fuel rate) is moved, each pass warm-started from the last, until the tapped hot metal is at `--hm-target`, while the coke rate closes the coke balance (`Closure.hpp`) | -- |
| the PINN sweep closes every case to a sampled hot-metal target (1470-1540 C) the same way | `--sweep-open` |

**The reference charge moved.** With the furnace corrected, round 6's 3600
Nm3/min ran the hearth 300-500 K hot. `--close-thermal --hm-target 1500`
from 3400 Nm3/min / 19.2 kg/s coke closes in two passes at **3400 Nm3/min
(about 1160 Nm3/tHM) and 19.42 kg/s coke**, now the defaults.

**Reference case, defaults, 24x60** -- converged after 6827 iterations (92 s)
from a cold start, energy transient 0.33 %:

| | round 6 | round 7 | plant |
|---|---|---|---|
| carbon / oxygen / energy balance | +0.3 / +1.6 / +0.05 % | +0.4 / +1.9 / +0.25 % | 0 |
| hot metal, tapped | 1567 C (pool average; the liquid left at 1821) | 1500 C (1589 entering the hearth) | 1470-1530 |
| [Si] / [S] | 0.71 / 0.009 % | 0.62 / 0.018 % | 0.3-0.8 / 0.02-0.05 |
| top gas temperature / eta_CO | 226 C / 49.4 % | 199 C / 50.7 % | 100-250 / 45-52 |
| direct reduction degree (Rist) | 0.30 (reported as 0.20) | 0.36 | 0.25-0.45 |
| solution-loss carbon | ~65 (reported as 13) kg/tHM | 75 kg/tHM | 80-150 |
| cohesive zone root / apex | 0.04 / 4.8 m | 3.4 / 5.1 m | apex 8-12 m |
| pressure drop | 0.56 bar | 0.71 bar | 1.0-1.8 |
| iron leaving unreduced / slag FeO | 8.0 / 24 % | 0.55 / 2.2 % | <1 / <1 |
| coke / total fuel rate | 407 / 557 kg/tHM | 400 / 551 kg/tHM | 300-400 / 480-540 |
| wall heat loss | 20.2 MW | 14.0 MW | -- |
| thermal reserve zone | 770 C (old metric) | 695 C over 5.9 m | 900-1000 |

Without the dense-shell kinetics (`--wustite-shell 1`) the same closure ends
at 3222 Nm3/min and 17.8 kg/s: fuel 518 kg/tHM, but eta_CO 56.9 % -- the
shaft over-reduces and leaves too little for the lower zone. With it, the gas
utilisation and the direct reduction degree fall into the plant ranges and
the fuel rate rises by 33 kg/tHM.

**Still wrong**:

- **The fuel rate is ~10-20 kg/tHM above the plant band.** The reference
  charge carries 148 kg/tHM of raw limestone (38 % CO2), which calcines in the
  middle of the shaft and costs ~25-30 kg/tHM against a modern sinter-fluxed
  burden: at a fixed blast, the same charge with its flux calcined
  (`--flux-co2 0.05`) needed ~17 kg/tHM less coke and still ran 65 K hotter.
  The charge is an input and was left as it was; its basicity, B2 1.43, is
  above the plant band too.
- **No thermal reserve zone plateau at 900-1000 C.** At mid-radius the shaft
  climbs ~20 K/m from 810 to 1000 C; the ore-rich, wall-cooled periphery
  (500-900 C) and the hot central coke column (1000-1200 C) average out to a
  steady decline with its flattest 100 K band at ~700 C. A plateau needs a
  band free of heat sinks with the gas and solid heat-capacity flows matched;
  here wall loss and the reduction sinks are spread over the whole shaft.
- **The cohesive zone apex is low (5 m) and the pressure drop ~half the plant
  value.** The two go together: the cohesive zone carries most of a furnace's
  pressure drop.
- **The gas-free cells under the annular raceway** sit near flame temperature
  (hearth pool volume mean ~1830 C), held there by conduction from a raceway
  that in two dimensions runs all the way round. The liquid falling past them
  is barely coupled to them, so the hot metal is not affected, but the cells
  themselves are not a real hearth.
- **eta_H2 57 % (plant 35-45)**, gas residence time 5.5 s (6-10).
- **Closures cost passes**: `--close-thermal` runs 1-8 converged passes
  (warm-started passes are faster), and a closed PINN sweep case costs
  correspondingly more than an open one.

The round-6 physics is available, except for the raceway cavity position,
as `--axial-descent --no-liquid-stream --mixed-bed --wustite-shell 1
--liquidus-shift 140`, with the round-6 charge `--blast-rate 3600
--coke-rate 19.8`. The reporting changes (tapped hot metal, Rist reduction
degree, solution-loss carbon, reserve-zone plateau) apply in every mode.

### Round 8: one silicon reaction, a fluxed-sinter charge, a closure that holds

Round 7 left the fuel rate, the pressure drop, the reserve zone and the
cohesive zone short of plant figures. Re-evaluating them found two defects
in the silicon chemistry, a temperature cap below the flame, two reporting
errors, a mean-size Ergun diameter and a charge carrying raw limestone --
and, in the closure and the PINN sweep, three ways a case could report
targets it had not reached.

**What was wrong**

| defect | what it did |
|---|---|
| hot-metal silicon was computed from the SiO generation recorded BEFORE the depletion limiter cut the reaction | [Si] read 0.62 % off 29 mol/s of SiO while the field reduced 11 |
| the slag was debited with the silica of all the SiO generated (capped at 25 % of the charge), not of the silicon the metal took up | slag SiO2 short by ~1 kg/s: B2 1.43 for ~1.2, slag rate low |
| the field carried the whole generation, SiO2 + C -> SiO(g) + CO, put the SiO's mass into the gas and its heat into the bed; the energy balance then added the metal's silicon a second time (50 kJ/mol) | a phantom gas mass, and a heat sink for SiO that in a furnace re-oxidises and returns to the slag |
| the solid temperature was capped at 2400 K, below the flame | at the round-7 charge the flame reached 2420 K (2146 C); coke beside the raceway sat on the cap, which destroyed energy every step |
| eta_H2 was taken from the top gas water, which includes the burden's own moisture driven off in the throat | ~8 points high (57 % for ~49) |
| the reserve zone was looked for on the cross-section mean profile | every radius had its own plateau at 820-860 C over 4-8 m, at different heights; their mean has none (695 C) |
| Ergun took the ore's mean size | the gas sees the harmonic mean, which the fines set: 0.6-0.7 of the mean for screened sinter (Geerdes et al., Modern Blast Furnace Ironmaking) |
| the reference charge carried 7.2 kg/s of raw limestone (38 % CO2) | its calcination, at ~830 C, set the reserve-zone temperature and cost ~26 kg/tHM of fuel; a sinter-fluxed burden brings the same lime calcined |
| closure: a pass was "met" without converging; the floor liquid counted as settled on one 1000-iteration window | the slow (deadman) part of its relaxation still had ~10 K to go, enough to hide a 2 % blast step; the secant through two such passes then moved the blast 20 % and chilled the hearth to 1281 C |
| PINN sweep: flux sized to a slag RATE | slag basicity fell where the gangue put it, 0.55-1.81 across one envelope, [S] 0.13 % at the low end |
| PINN sweep: flame window only at the sampled point | the closure then moved the blast at a fixed coal rate per tonne and the flame went to 2377-2456 C |

**What changed**

| change | switch |
|---|---|
| silicon transfer is one net reaction, SiO2 + 2C -> [Si] + 2CO, for the share of the SiO the dripping metal absorbs -- rising with the local liquid temperature, falling with the charge basicity (`Kinetics.cpp`); the silicon joins the metallic phase, so the field conserves mass exactly; [Si], the slag silica, the solution-loss carbon and the energy balance all take the one rate | -- |
| the solid temperature ceiling is the gas's (2800 K) | -- |
| eta_H2 on the hydrogen balance, burden moisture excluded | -- |
| reserve zone: the plateau each radius has (the 100 K band its axial profile spans over the greatest height, as a vertical probe sees it), averaged over the cross-section | -- |
| Ergun's ore diameter is shape factor x harmonic mean, the harmonic mean 0.65 of the mean size; the kinetics keep the mean | `--ore-harmonic` |
| default flux: the lime and magnesia of a sinter-fluxed burden, calcined, 4.405 kg/s (85 % CaO, 13 % MgO, 2 % CO2) -- the same CaO and MgO as the round-7 limestone, without its calcination | `--flux-rate 7.2 --flux-cao 0.52 --flux-mgo 0.08 --flux-co2 0.38` |
| closure: met only on a converged pass; the floor liquid must have settled to 2 K per 1000 iterations with what is left of its relaxation, extrapolated from two windows, under 2 K too; the secant slope is floored at 0.15 of the energy bound | `liquid_drift_tol_K` |
| closure: with `hold_raft` the coal rate (then the blast moisture) is re-set each pass to keep the flame in 2050-2300 C, priced with the coke temperature the last pass's raceway saw, and the coke rate gives way to the coal by their carbon at the tuyeres | -- |
| PINN sweep: flux sized to a sampled slag basicity (B2 1.05-1.25); flame held in its window at the sampled point and through the closure | -- |
| solidus shift with metallization exposed | `--solidus-shift` |

**The reference charge moved.** `--close-thermal --hm-target 1500` from
3400 Nm3/min / 19.42 kg/s with the calcined flux met its targets in seven
passes at **3078 Nm3/min (about 1060 Nm3/tHM) and 17.43 kg/s coke**, now the
defaults. Calcining the flux alone, on the round-7 physics, had closed at
525 kg/tHM; the silicon reaction and the temperature cap take it to 511.

**Reference case, defaults, 24x60** -- converged after 8158 iterations (114 s)
from a cold start, energy transient 0.37 %:

| | round 7 | round 8 | plant |
|---|---|---|---|
| carbon / oxygen / energy balance | +0.4 / +1.9 / +0.25 % | +0.8 / +1.8 / +0.65 % | 0 |
| hot metal, tapped | 1500 C (1589 entering the hearth) | 1494 C (1582) | 1470-1530 |
| [Si] / [S] | 0.62 % (off SiO the field never made) / 0.018 % | 0.30 / 0.037 % | 0.3-0.8 / 0.02-0.05 |
| slag basicity B2 / slag rate | 1.43 / 304 kg/tHM | 1.16 / 322 kg/tHM | 1.0-1.3 / 250-350 |
| top gas temperature / eta_CO | 199 C / 50.7 % | 186 C / 54.0 % | 100-250 / 45-52 |
| eta_H2 | 57 % (burden moisture counted) | 53 % | 35-45 |
| top gas volume / gas residence time | 1766 Nm3/tHM / 5.5 s | 1589 / 6.2 s | 1400-1700 / 6-10 |
| direct reduction degree (Rist) / solution-loss carbon | 0.36 / 75 kg/tHM | 0.34 / 72 kg/tHM | 0.25-0.45 / 80-150 |
| cohesive zone root / apex | 3.4 / 5.1 m | 3.4 / 6.2 m | apex 8-12 m |
| pressure drop | 0.71 bar | 0.87 bar | 1.0-1.8 |
| iron leaving unreduced / slag FeO | 0.55 / 2.2 % | 0.53 / 2.0 % | <1 / <1 |
| coke / total fuel rate | 400 / 551 kg/tHM | 360 / 511 kg/tHM | 300-400 / 480-540 |
| thermal reserve zone (per radius, cross-section mean) | 695 C (mean-profile metric) | 846 C over 4.3 m; 878-908 C at r = 0.8-4.3 m | 900-1000 |

The round-7 charge on the round-8 physics (`--flux-rate 7.2 --flux-cao 0.52
--flux-mgo 0.08 --flux-co2 0.38 --blast-rate 3400 --coke-rate 19.42`) runs
1526 C hot metal at 550 kg/tHM, with a reserve zone of 774 C: the limestone's
calcination, not the physics, held the reserve zone ~70 K down and carried
most of the fuel-rate excess.

**Still wrong**:

- **The tapped hot metal hardly measures the furnace's heat level.** About
  30 % of the iron drains through the deadman, which conduction from a
  raceway that in two dimensions runs all the way round holds at ~1810 C;
  the rest is born at its liquidus and drips through the active coke at
  ~1545 C on the weak liquid-coke contact. The floor mixing cup moves with
  their shares more than with the heat supply: in the closure, cutting the
  blast 3400 -> 3146 Nm3/min moved the hot metal 1534 -> 1525 C, and 2899
  chilled it to 1370 C. (Round 7 said the hot pool cells did not touch the
  hot metal. They do, through the deadman.) Calibrating needs the hearth
  heat load and a deadman that loses heat to the hearth -- the next target.
- **Two steady states at the reference rates.** The cold start converges to
  1494 C with the cohesive-zone apex at 6.2 m; the closure's last pass,
  warm-started from a hotter history at the same rates, holds the axis
  column 20-110 K hotter, an inverted-V cohesive zone up to 9.8 m and 1512 C
  hot metal. A run continued to 15000 iterations stays on the cold-start
  branch (energy transient 0.13 %), so this is hysteresis, not a run stopped
  early. The axis column sits within a few kelvin of its solidus over
  several metres, which is what makes the apex height history-dependent.
- **Pressure drop 0.87 bar.** The lumpy zone runs at ~2.8 kPa/m, plant-like;
  the cohesive band adds only ~0.2 bar where plants see 0.3-0.6, because
  the softening band is about a metre thick and the gas crosses it through
  coke slits at the coke-window voidage. Pressure taps would calibrate it.
- **eta_CO 54 % at the lower fuel rate**, and solution-loss carbon 72 kg/tHM,
  just under the plant band: the shaft reduces efficiently and little coke
  gasifies. **eta_H2 53 %** is still above 35-45.
- **[Si] 0.30 %**, at the bottom of the band, now that it is what the field
  actually transfers.
- **The axis column relaxes slowly** -- the coke-rich centre descends slowly
  -- and sets the energy transient (0.4-1.5 %) in most runs; the
  furnace-wide figures are steady to four digits.
- **Coke deficit 4 kg/tHM** at the defaults from a cold start (the warm
  closure pass had 0); under the 5 kg/tHM warning level.

### Round 9: a conical deadman, a hearth that finishes the slag

Round 8 left the tapped hot metal a poor gauge of the furnace's heat (flat
on the hot branch, then a cliff to chilled), the cohesive-zone apex
dependent on the run's history, and the slag FeO reported at tuyere level.

**What was wrong**

| defect | what it did |
|---|---|
| the deadman was a frustum: base radius 2.5 m, still 1.4 m across at its flat top 5.25 m above the grid base | central ore landed on the flat top unmelted and was pushed sideways to the flank, where it melted and drained down one or two edge columns of strongly-coupled coke at 1700-1815 C -- 30 % of the iron. The cohesive-zone apex sat on the deadman top, and where it sat depended on history: 6.2 m from a cold start, 8.3 m reached from a hotter state, 5.1 m from a chilled one. At 3400 Nm3/min 5.8 % of the iron left unreduced |
| the slag leaving the domain floor was reported as tapped | the floor is the top of the sump -- tuyere level. Tuyere drill samples of bosh slag carry ~1.7 % FeO and tapped slag 0.3-0.6 %: the hearth reduces about 70 % of it. Reporting the floor slag put "tapped" FeO at 2-3 % |
| a closure pass far off its coke balance entered the blast bracket | a PINN sweep case 14-16 kg/tHM short of coke read 1409 and 1440 C; the bracket took 1440 C as the cold end at 4156 Nm3/min and held the blast there for six passes, while that blast with the coke balanced ran at 1555 C |
| a closure pass was "met" whatever its flame | the flame is held before each pass on the last pass's coke temperature; a case converged at 2402 C, outside the window, and counted |

**What changed**

| change | switch |
|---|---|
| the deadman is a cone (apex 5.25 m above the grid base, as dissected furnaces show it): central ore meets its slope lower down and further out, after more of it has melted, and the liquid percolates through the whole deadman base (floor discharge at r = 0.35-2.2 m, not 2.0-2.5) | `--deadman-top 0.55` (old frustum), `--deadman-height` |
| the hearth sump reduces 70 % of the FeO the slag brings to the floor, FeO(l) + [C] -> Fe(l) + CO, its heat taken from the liquid before tapping; tapped slag FeO and unreduced iron are reported after it, and the floor slag as "entering the hearth". The domain balances are unchanged (the sump is below the floor, as for its 5 MW heat loss) | `hearth_feo_reduction` |
| closure: a pass more than 3x the coke tolerance off its coke balance corrects the coke at the same blast and is kept out of the blast bracket; with the flame hold on, a pass counts as met only within 25 K of the window | -- |
| the PINN sweep logs every closure pass (`sweep_closure` events) | -- |

Looked at and left: treating the unburnt coal char (17.6 kg/tHM, booked as
top dust) as burnt at the tuyeres -- the plants' replacement ratio of
0.85-0.9 says most of it is used in the furnace -- chilled the raceway by
43 K: char is heated there, not burnt, and is consumed by solution loss and
carburisation higher up. Done properly it needs char carried by the gas. And
the liquid-coke heat transfer in the dripping zone stays at 20 W/(m3 K): the
literature notes that models of the lower zone have to adjust these
coefficients by one to two orders of magnitude to get realistic
temperatures, so it is a calibration against hot-metal data, not a fix.

**The reference charge moved.** `--close-thermal --hm-target 1500` from
3078 Nm3/min / 17.43 kg/s met its targets in three passes at **3204 Nm3/min
(about 1100 Nm3/tHM) and 18.27 kg/s coke**, now the defaults. With the cone
the hot metal answers the blast again: +4 % blast, +24 K (on the frustum, a
2 % step had moved it by nothing).

**Reference case, defaults, 24x60** -- converged after 4539 iterations (69 s)
from a cold start, energy transient 0.85 %:

| | round 8 | round 9 | plant |
|---|---|---|---|
| carbon / oxygen / energy balance | +0.8 / +1.8 / +0.65 % | -0.0 / +2.2 / -0.3 % | 0 |
| hot metal, tapped | 1494 C (1582 entering the hearth) | 1514 C (1604) | 1470-1530 |
| [Si] / [S] | 0.30 / 0.037 % | 0.61 / 0.021 % | 0.3-0.8 / 0.02-0.05 |
| slag basicity B2 / slag rate | 1.16 / 322 kg/tHM | 1.23 / 317 kg/tHM | 1.0-1.3 / 250-350 |
| top gas temperature / eta_CO / eta_H2 | 186 C / 54.0 / 53 % | 201 C / 53.4 / 52 % | 100-250 / 45-52 / 35-45 |
| direct reduction degree / solution-loss carbon | 0.34 / 72 kg/tHM | 0.33 / 72 kg/tHM | 0.25-0.45 / 80-150 |
| cohesive zone root / apex | 3.4 / 6.2 m | 3.65 / 9.8 m | apex 8-12 m |
| pressure drop | 0.87 bar | 0.92 bar | 1.0-1.8 |
| iron leaving unreduced / slag FeO tapped | 0.53 / 2.0 % (floor slag) | 0.04 / 0.14 % (0.48 entering) | <1 / <1 |
| coke / total fuel rate | 360 / 511 kg/tHM | 377 / 527 kg/tHM | 300-400 / 480-540 |
| thermal reserve zone (per radius) | 846 C over 4.3 m | 844 C over 4.1 m; 871-908 C at r = 0.8-2.9 m | 900-1000 |
| burden / gas residence time | 8.4 h / 6.2 s | 7.1 h / 5.9 s | 6-8 h / 6-10 s |

**History.** The same operating point reached from three starts: cold, from
a hotter state (about 10 % more blast, with its coke) and from a chilled one
(6-8 % less):

| | cold start | from hot | from chilled |
|---|---|---|---|
| frustum (round 8), at its defaults: hot metal / apex / dP / [Si] | 1494 C / 6.2 m / 0.87 / 0.30 | 1501 / 8.3 / 0.77 / 0.14 | 1493 / 5.1 / 1.00 / 0.35 |
| cone (round 9), at its defaults | 1514 C / 9.8 m / 0.92 / 0.61 | 1522 / 10.4 / 0.78 / 0.45 | 1516 / 10.4 / 1.09 / 0.75 |

The hot metal is history-independent to within ~8 K and the apex to 0.6 m
(was 3.2 m); the pressure drop (0.8-1.1 bar) and [Si] (0.45-0.75 %) still
remember where the run came from.

**PINN sweep check** (3 cases, 14x34): every case converged and met its
targets with no warnings, flames 2162 / 2282 / 2289 C; 7, 4 and 5 passes.
Each case's design blast came out 7-20 % short of where it closed.

**Still wrong**:

- **The pressure drop is ~10-20 % low and history-dependent**, and so is
  [Si]: both depend on the hot zone and the cohesive layers, which settle
  differently from different starts. Pressure taps and [Si] against hot
  metal temperature would calibrate them.
- **The lower zone runs hot.** Coke around the raceway end is at 1700-2000 C
  where a dissected 2200 m3 furnace's "bird's nest" measured 1523-1709 C,
  and the gas-free pool cells under the raceway average ~1940 C -- the
  raceway runs all the way round in two dimensions.
- **eta_CO 53 % and eta_H2 52 %**, solution-loss carbon 72 kg/tHM: the shaft
  is a little too efficient.
- **The unburnt coal char** (17.6 kg/tHM) still leaves as top dust, so the
  coal replacement ratio reads 0.76 against 0.85-0.9 in plants (see above).
- **Closed sweep cases cost 4-7 passes**; a better design blast would cut
  that.

### Round 10: production from the blast, the carbon split, Mn and P

Round 9 balanced carbon only when the blast, coke and ore given happened to
agree, and the metal analysis carried fixed figures.

**What changed**

| change | switch |
|---|---|
| production from the blast is the `bf2d_run` default: ore, coke and flux scaled together until the coke balance closes (see "Production predicted from the blast"); `--close-thermal` moves the fuel rate at fixed blast; the sweep closes carbon in the solve | `--fixed-charge` |
| carbon split in the report (`CARBON SPLIT (kg C/tHM)`) and JSON, after Jiao et al. 2025, Fig. 9: `c_raceway_coke_kg_tHM`, `c_raceway_coal_kg_tHM` (burnt at the tuyeres), `c_gasified_kg_tHM` (Boudouard + water gas), `c_direct_reduction_kg_tHM` (molten FeO on coke), `c_silicon_kg_tHM` (SiO2 reduction), `c_carburisation_kg_tHM` (dissolved in the metal). Solution loss = gasified + direct reduction + SiO2 | -- |
| [Mn] and [P] from the charge: all the burden's P reports to the metal, Mn by its yield. They replace the fixed 0.4 / 0.08 % in the hot-metal rate and the Fe balance, and the [C] saturation takes -0.35 [P] and +0.03 [Mn]. Calibrate `manganese_yield` on the plant's [Mn] | `ore_manganese_fraction`, `manganese_yield`, `ore_phosphorus_fraction` (via `--params`) |
| the hearth carburisation sink aims at the predicted [C] (relaxed every 50 iterations) instead of a fixed 4.7 %, so the carbon the solve dissolves and the metal analysis agree; it is kept in the checkpoint, so a continued run stays bit-exact | -- |
| `--params` / `--write-params`: a complete, editable input file | -- |
| `--resume` onto another mesh: warm start, nearest-cell remap | `--nr`, `--nz` |
| OpenMP on the property and cohesive-zone loops; bulk-only second property update; 2 momentum passes instead of 5 (see "Build") | `OMP_NUM_THREADS`, `n_darcy_inner` |
| convergence waits 500 iterations after the last charge rescale, and needs the global energy balance within 1 %. Without these, runs stopped 10-60 K cold, inside a slow transient: their energy balance read -1.1 to -3.8 %, against -0.3 to -0.85 % for converged runs from 24x60 to 96x120 | `energy_balance_tol_pct` (via `--params`) |
| the mean solid temperature and the pressure drop must have *settled*, tested like the floor liquid (two 1000-iteration windows, what is left extrapolated). A 96x120 run had been declared converged at 10304 iterations while its mean solid temperature rose 2.6 K and its pressure drop 5 % per 1000 iterations, both speeding up; the old one-window 3 K test let it through, and the pressure drop was not tested at all | `--drift-tol`, `pressure_drift_pct` (via `--params`) |
| `--close-thermal` with production from the blast: the first guess assumes 1.2 K per kg coke/tHM (measured 1.1; was 4.5, so each pass moved only 3-6 K) | -- |

Sweep datasets (`cases.csv`) made by earlier builds have fewer `out_` columns
(no carbon split, [Mn], [P]): start a new file rather than appending to an old
one.

**Validation** (24x60, 4 threads; the new reference is `output_reference_r10`)

| | r9 | round 10 default | `--fixed-charge` | 1300 C / 8 % O2 |
|---|---|---|---|---|
| iterations / wall s | 4539 / 62 | 3852 / 45 | 4739 / 56 | 8379 / 93 |
| hot metal t/day | 4192 | 4134 | 4192 | 4871 |
| HMT C | 1514 | 1521 | 1516 | 1543 |
| [C] / [Si] / [Mn] / [P] % | 4.34 / 0.61 / - / - | 4.29 / 0.79 / 0.402 / 0.079 | 4.32 / 0.62 / 0.402 / 0.079 | 4.36 / 0.76 / 0.402 / 0.079 |
| coke kg/tHM | 376.5 | 376.0 | 376.6 | 375.9 |
| C split: tuyere coke / coal / gasified / DR / SiO2 / dissolved | - | 213.1 / 99.4 / 33.0 / 31.8 / 6.8 / 42.4 | 208.8 / 99.5 / 32.4 / 34.5 / 5.3 / 43.2 | 206.9 / 99.3 / 26.4 / 43.8 / 6.5 / 43.4 |
| C / energy balance % | -0.02 / -0.28 | +0.005 / -0.47 | +0.02 / -0.29 | -0.02 / +0.09 |
| coke deficit / surplus kg/tHM | 0.26 / 0 | 0.46 / 0 | 0 / 3.51 | 0.16 / 0 |

- **Settled-monitor test (12-08).** The table above stopped on the old convergence test, and the pressure drop had not settled. With the new test the default case runs 12050 iterations (88 s on 8 threads): pressure drop 1.00 bar (1.35 at the old stop), [Si] 0.72, top gas 206 C. HMT, production and coke are unchanged within 0.1 %. `output_reference_r10` now holds this run. 40x120: 7856 iterations (was 5218), pressure drop 0.95 bar (was 1.25). The 1300 C case had already settled: +244 iterations, nothing moved. A 96x120 run needed 15558 iterations instead of 10304, and its pressure drop rose from 0.98 to 1.10 bar. Raising `energy_pseudo_dt` saves only 9-17 % (1600-6400 s); at 25600 s the run settles into a different state (1.33 bar), so it stays at 400.
- With the charge fixed, about 4 kg C/tHM less dissolves (42-43 against the old 4.7 % target), and that coke is left over as surplus (3.5 kg/tHM). Production from the blast scales the surplus away instead: 1.4 % less hot metal and [Si] 0.79.
- `--close-thermal` (1500 C) met in 2 passes (was 3), at fixed blast: coke 376 -> 360 kg/tHM, 4134 -> 4350 t/day. The sweep case `--sweep 1` also met in 2 passes (was 3), in 180 s (was 1556 s).
- `--resume output_reference_r10 --nr 40 --nz 120` converged, but it is not a shortcut. A carbon swing at iteration ~5500 set off a rescale, and it took 6404 iterations against 5218 from cold. It also settled 8 K hotter with [Si] 0.25 higher than the cold run. Production and coke agree within 0.7 %. Both runs pass every convergence test, so the hearth state depends on where the run starts (see [Si] history below).

### Code audit (12-09)

Five agents read every source file line by line, one area each: linear algebra,
momentum and energy; species, kinetics, thermo and properties; the driver and
parameters; I/O, checkpoint, CLI and CI; plant output and the PINN export. Each
proposed change was measured on a scratch build first.

**Applied, solution unchanged** (`history.csv` and `fields.csv` byte for byte the
round-10 build's over 2000 iterations, default and `--fixed-charge`):

| area | change |
|---|---|
| checkpoint | every field array must match the mesh before it is read: a crafted file made the solver read and write out of bounds, or allocate 800 MB from 4 KB. Integers range-checked, `nan`/`inf` rejected, the file replaced atomically |
| inputs | every double parameter must be finite, and ~20 more get range checks (voidage, shape factors, wall construction, burden temperature, tolerances, the gas exit band); `--params` and the CLI reject `nan`, `inf` and overflowing integers |
| resume | results go beside the checkpoint, not to the `output_dir` stored in it (a crafted path wrote outside the run folder); a newline in `--case` can no longer inject parameter lines |
| failures | a run that throws or goes non-finite reports it (exit 1) and keeps the last good checkpoint instead of overwriting it; an output that cannot be written is an error, not "written" |
| plots, JSON | the case name is JSON-escaped, `<` as `\u003c` |
| build, CI | `build.sh` compiles in parallel (~15 s) and lost its byte-order mark; CTest no longer passes a failing smoke run; TruffleHog pinned to a commit, checkout credentials not kept; `.gitignore` anchored to the root (it ignored new headers and tests) |
| dead code | `momentum_relaxation` (adapted and saved, never applied), `hearth_volume`, `coke_internal_surface_m2_g`, no-op loops in the velocity reconstruction; VTK and checkpoint scalars come from one table each; `-DBF2D_BOUNDS_CHECK` adds bounds checks to `Array2D` |
| speed | gas-species matrix assembled once for all six species; Wilke coefficients tabulated; energy coefficients computed in parallel |

**Applied, reported numbers** (default case):

| quantity | change | round 10 -> audit |
|---|---|---|
| oxygen balance | counts the PCI moisture and the SiO2 oxygen | 2.35 -> 0.04 % |
| mass balance | counts the ore moisture, only the coke the model charges (fixed C + ash), Mn and P once | 0.36 -> -0.04 % |
| iron balance | from the floor discharge; it was zero by construction | now a check |
| residence times | volume-weighted (cell means over-weighted small cells) | gas 5.9 -> 8.2 s, burden 7.2 -> 8.8 h |
| blast pressure | area-weighted over the floor row | +0.007 bar |
| slag rate | Mn and P that go to the metal no longer also counted in the slag | 314 -> 310 kg/tHM |
| top gas H2O | reported (`x_top_H2O_pct`) | 4.2 % |
| labels | "metallization leaving the shaft", "coal replacement ratio (inputs)"; the PINN manifest's z origin and energy residuals | -- |

The predicted [C] steers the hearth carburisation sink (every 50 iterations),
and [C] depends on [S], so on the slag rate: the slag fix also moves the path
of the iteration a little (dP up to 7 % apart during the start-up transient).
The converged answer is round 10's (table below).

**Applied: CG for the pressure equation.** Every face transmissibility is shared
by its two cells, so the pressure matrix is symmetric positive definite:
ILU(0)-preconditioned CG replaces BiCGSTAB there (BiCGSTAB stays as fallback)
and halves the momentum solve.

**Found and verified, not applied: five physics defects**

| | defect | effect |
|---|---|---|
| A1 | axial conduction into an inactive cell (the stair-step wall) goes onto the diagonal with no neighbour: a sink to 0 K, 3.75 MW gas + 1.73 MW solid at 11 cells. The lining loss already uses the true slant area, so this is extra | alone: HMT +7 K, [Si] +0.23 |
| B1 | voidage, hold-up and particle size switch to the dripping-zone values in one step at the liquidus | -19 % iterations |
| B2 | the latent heat in the apparent Cp scales with the flow passed in, not per kg | HMT -0.5 K |
| B5 | the Sauter mean is weighted by mass, not particle volume: 20.5 mm for the charge, not 25.1 | -- |
| B7 | the water-gas shift is per m3 of gas; every other rate is per m3 of bed | -- |

Together they move the default case to HMT 1529 C, [Si] 1.00 (above the
0.3-0.8 band), dP 0.94 bar, 9648 iterations. They are held back because they
set off a slow pressure-drop oscillation in more cases. Eight cases were forced
to 15000 iterations (`--tol 1e-12`): default, `--fixed-charge`, 1300 C / 8 % O2,
PCI 200, blast 3400, 32x80, 32x80 `--fixed-charge`, 40x120. Round 10 leaves
three unsettled, one of them a large oscillation (PCI 200, dP +-14 %); with the
five fixes five are unsettled and four oscillate, `--fixed-charge` (0.86-1.33
bar) and 40x120 (0.85-1.13) among them. No single fix is to blame: without A1,
40x120 settles but the default case stops converging.

The oscillation is the cohesive zone's (layered burden). Through a cohesive
cell the vertical resistance is phi_o K_ore + (1 - phi_o) K_coke; the ore layer
compacts as it softens (to `cz_porosity_min`) until it resists ~1000x more than
coke, then drains away over sigma 0.9-1 (`drainingShare`), and the resistance
falls a few hundred times within 15-20 K. Over that stretch the feedback is
positive (a cell that drains takes more gas and heats faster), so a melting
front that the heat balance places inside a cell cannot rest there. In the
fixed-charge case the bottom cohesive layer (z 5.4 m) heats for a few thousand
iterations, chokes the gas (+83 mbar across one face), then opens. HMT,
production and top gas move less than 3 K / 0.1 % through a cycle; dP and
convergence are what suffer. The five fixes are kept, with binaries, in
`cpp_backup_2026-12-10_audit-with-physics`, and the two in the code carry a
"Known (code audit)" note. They go in together with a stability fix for the
cohesive zone and the plant calibration.

**Validation** (24x60, 4 threads, four runs side by side)

| | default r10 | audit | 1300 C / 8 % O2 r10 | audit | `--fixed-charge` | `--close-thermal` |
|---|---|---|---|---|---|---|
| iterations | 12050 | 9294 | 8623 | 8752 | 5396 | 2 passes |
| hot metal t/day | 4131 | 4132 | 4872 | 4875 | 4191 | 4332 |
| HMT C | 1520 | 1520 | 1543 | 1543 | 1516 | 1491 |
| [C] / [Si] / [S] % | 4.30 / 0.72 / 0.018 | 4.30 / 0.71 / 0.018 | 4.36 / 0.76 / 0.013 | 4.35 / 0.81 / 0.013 | 4.32 / 0.59 / 0.021 | 4.33 / 0.23 / 0.044 |
| coke kg/tHM | 376.2 | 376.3 | 375.8 | 375.7 | 376.7 | 361.2 |
| pressure drop bar | 1.00 | 1.02 | 0.88 | 0.89 | 0.95 | 0.82 |
| C / O / mass / energy balance % | 0.00 / 2.35 / 0.36 / -0.91 | 0.00 / 0.04 / -0.04 / -0.89 | -0.02 / 2.41 / 0.35 / +0.10 | -0.01 / 0.03 / -0.08 / +0.22 | +0.08 / 0.12 / -0.04 / -0.42 | 0.00 / 0.04 / -0.11 / +0.14 |

- Forced to 15000 iterations, the audit build behaves as round 10 in every case
  tried: default (settles at 0.982 bar against 0.978), `--fixed-charge` (0.954
  both), 40x120 (spread 1.7 % against 2.7 %), PCI 200 (oscillates in both, 28
  against 27 %), 32x80 `--fixed-charge` (drifts in both, 4.7 against 4.5 %).
- 276 tests pass, also under AddressSanitizer and UBSan with
  `-D_GLIBCXX_ASSERTIONS` (GCC 15, Linux), with a 300-iteration run and a resume.
- Speed (default case, 8 threads, each build run twice, one at a time): 85 ->
  47 s to convergence (-45 %). Per iteration 7.07 -> 5.01 ms (-29 %: CG and the
  speed items above); the rest is the shorter path to the stop (12050 -> 9294
  iterations), which varies by case (1300 C: +1.5 %).
- `--fixed-charge` and `--close-thermal` converge with an energy transient of
  1.8 and 2.2 % (the gate, `energy_transient_tol`, is 3 %), so the report's 1 %
  warning prints. Run on, the fixed-charge dP settles at 0.954 bar against 0.946
  at the stop.

**Found, not changed**

- The descent, coke-budget, transient and hearth-sink statistics are process
  globals: `predict()` reads whichever Simulation stepped last, and two
  Simulations cannot run in parallel. Correct in today's call order.
- The bulk density of cells outside the wall changes the solution, so some
  solver reads an inactive neighbour; not located yet.
- For the plant calibration: gas-solid radiation treats the gas as black; the
  Sherwood convective term is divided by the voidage; reduction rates use T_g
  where the comment says T_s; the cohesive zone takes B2 from the ore alone and
  the coke volume share from crystal densities.
- The flame is too hot if the burnt PCI carbon exceeds the blast oxygen (more
  than ~400 kg/tHM PCI).
- The PINN energy-residual columns leave out conduction, dispersion and TVD
  (sums of ~28 and 36 MW); the manifest now says so. `std::shuffle` makes
  sweep designs differ between standard libraries, and the sweep sizes the
  blast for [C] 4.7 % and 80 kg/tHM solution loss (~3 % low).
- About 150 lines could go without changing results: a table for the CLI
  flags, the debug block and repeated loops in `PlantOutput.cpp`,
  `computeFaceK`, the charge arithmetic copied three times, six copies of
  smoothstep, unused parameters and wrappers.

### What is still wrong, and why

(Round 2-5 list, kept for the record; see each round's own "still wrong".)

- **No mode reaches a steady state at the reference case yet.** See "The
  energy field never converged". The recommended combination,
  `--descent-flux --hearth-structure`, closes carbon and oxygen to 1-3 % and
  converges monotonically (energy transient 46 % -> 16 % over 8000
  iterations) but is not there, and leaves a cold, part-reduced centre -- see
  "A structured hearth".

- **Energy balance +24 %** at the reference case (round-2 figure, at the old
  early stop). Carbon and oxygen close to
  under one percent there, so masses and the CO/CO2 split are right. The
  mass-transfer enthalpy defect above is fixed only in the carried modes; the
  default mode still misplaces that enthalpy between phases.

- **Infeasible charges are now flagged, not fixed, in single runs.** A run
  whose coke deficit exceeds 5 kg/tHM warns; `--close-carbon` corrects it. The
  default reference charge is feasible (0.5 kg/tHM).

- **The default blast rate is below the model's own sizing.** It supplies
  961 Nm3/tHM; the tuyere-carbon rule asks for 1122-1205; plants run
  1100-1400. This is why N2 sits at ~46 % against 48-55 %. An operating-point
  error, best corrected against plant data.

- **eta_CO is fixed by atoms, not kinetics:** eta_CO = O_gas / C_gas - 1
  exactly. Reduction pre-exponentials cannot move it; the charge can.

- **Production is ore-determined** (`hm_kg_s = Fe_in / 0.945`).

- **The hearth barely responds to the raceway.** Only 0.5 m of hearth is meshed
  below the tuyeres, against 3-4 m in a real furnace.

- **The liquidus of metallised burden is ~1540 C+,** above the hearth
  temperature, so by the model's own definition the hearth is not molten.

- **The carried-inventory modes need calibration** before they can become the
  default -- see above.

### Bistability — read this before changing the initial condition

A blast furnace genuinely admits two solutions for the same charge and blast: a
working hot state and a **chilled** state in which the burden never reaches
reduction temperature, the chemistry stops generating gas, and the weakened flow
can no longer carry heat up the shaft. Chilling is a real and feared operating
failure, not a numerical artefact.

The solver will find and sit in the chilled state if started from a cold field.
`Simulation::initialiseFields` therefore seeds the three-zone profile a working
furnace actually holds. That is a deliberate physical choice, documented in
place; do not replace it with a bland linear or exponential profile.

### Known simplifications

- **Hearth** — hot metal and slag are predicted by balance, not by solving flow
  and heat transfer in the hearth. The domain stops at the hearth floor with no
  gas below the tuyeres, so hot-metal temperature is measured on the liquid
  crossing the raceway band rather than at a taphole.
- **Burden layering** — ore and coke are a mixed bed for heat and mass
  transfer; for the gas flow their layers are represented by series (vertical)
  and parallel (sideways) resistances (round 7), not resolved as discrete
  alternating layers, which needs a Lagrangian burden-descent model.
- **Solid descent** follows the wall by self-similar streamtubes (round 7),
  plus the deflection around the deadman; no wall friction, no funnel flow
  towards the raceway.
- **Liquid** — the dripping iron and slag have their own temperature but no
  momentum equation: they follow the solid routing down, with a calibrated
  contact to the coke (round 7).
- **Steady state.** Pseudo-transient marching is a means to the steady solution,
  not a simulation of a furnace upset.

### Tuning order for a specific furnace

1. Bosh endothermic load, against measured ΔP and hot-metal temperature
   together — they move as one.
2. Reduction pre-exponentials in `Kinetics.cpp` against top-gas η_CO.
3. Silicon and sulphur last: they ride on the hearth temperature, so tuning
   them before the thermal state is right just buries the error elsewhere.
   The burden's Mn and P and the Mn yield come straight from the plant's
   burden analysis and [Mn] (round 10).

---

## Generating PINN training data

```bash
# One case, with per-cell PDE residuals and dimensionless groups
./build/bf2d_run --nr 24 --nz 60 --pinn --output case_A

# A designed dataset over the operating envelope
./build/bf2d_run --nr 24 --nz 60 --sweep 200 --output dataset
```

Produces:

```
dataset/
├── cases.csv      one row per operating point: in_* (what was set)
│                  and out_* (every predicted KPI, incl. balance closure)
├── cells.csv      one row per active cell per case, 80 columns
└── manifest.json  self-describing: columns, units, conventions, guidance
```

### What `cells.csv` carries

| Group | Columns |
|---|---|
| Position | `r_m z_m` and `r_norm z_norm` (by bosh radius / height) |
| State | `T_gas_K T_solid_K P_Pa`, plus `*_norm` by that case's RAFT and top pressure |
| Velocities | gas `u_r u_z`, condensed `u_solid u_liquid` (two-velocity) |
| Properties | ρ, μ, k, cp for both phases, porosity, `dp_eff`, liquid hold-up |
| Composition | 6 gas mole fractions, 6 solid mass fractions, metallization |
| Sources | 13 reaction rates, `Q_gas`, `Q_solid`, `src_mass` |
| **PDE residuals** | continuity, gas energy, solid energy, species CO, solid carbon — in physical units **and** normalised |
| **Dimensionless** | `Re Pr Pe_ax Nu Sc Da_reduction Da_gasification Fr` |
| Flags | `is_wall is_tuyere is_deadman in_raceway in_cz in_dripping` |
| **Quality** | 0–1; 1 = interior cell, 0 = clamped, do not train on it |

### Three things that matter for the physics loss

**Use the quality column.** Cells that hit a temperature clamp, sit in the
raceway void or lie on a boundary are not samples of the interior physics.
Weight the loss by `quality`, or drop rows below 0.5. A typical case has ~80 %
of cells at quality ≥ 0.9.

**The residuals are the solver's, not zero.** On the reference case the
normalised residuals are:

| Equation | median | p95 |
|---|---|---|
| continuity | 2.2e-5 | 7.7e-4 |
| gas energy | 2.8e-3 | 2.2e-2 |
| species CO | 1.4e-4 | 3.3e-3 |

A physics loss cannot be driven below this floor, because the data itself does
not satisfy the equations more tightly than that. Treat these as the noise
level, not as a target.

**Conservation error is an upper bound on what the network can learn.** The
`out_*_balance_error_pct` columns say how much the data violates global
conservation. Across a sweep the medians are carbon 3.3 %, oxygen 3.5 %, mass
2.8 % -- tight enough to train against -- but **energy 25 %**, which is not. A
network trained on these fields without a separate energy constraint will
reproduce that inconsistency.

The energy error is not uniform: it concentrates in cases with a low specific
blast rate, where the hearth runs hottest. Filtering on it costs little:

```python
good  = cases[(cases.out_energy_balance_error_pct.abs() < 20) &
              (cases.out_energy_transient_pct < 1.0) &
              (cases.converged == 1)]
cells = cells[cells.case_id.isin(good.case_id) & (cells.quality >= 0.5)]
```

**Round 9:** every closure pass is logged (`sweep_closure` events with the
pass line), a pass far off its coke balance no longer enters the blast
search, and a case is "met" only with its flame within 25 K of the window.
Tapped slag FeO and unreduced iron are after the hearth sump
(`out_slag_FeO_hearth_inlet_pct` keeps the floor value). A three-case check
at 14x34: all converged and met, no warnings, flames 2162 / 2282 / 2289 C
(with the cone but the round-8 closure: one case not met after eight
passes, one flame at 2402 C).

**Round 8:** the flux of each case is sized to a sampled slag basicity
(B2 1.05-1.25) instead of a slag rate, and the raceway flame is held in
2050-2300 C -- at the sampled point and after every closure pass, by the coal
rate and then the blast moisture, as a crew holds it; the case row records
the coal rate and moisture actually run. The design has 13 sampled
variables (was 12), and the slag chemistry, silicon and solution-loss
carbon follow the round-8 silicon reaction, so regenerate older datasets.
A three-case check at 14x34: every case converged and met its targets,
flames 2106 / 2275 / 2296 C (round 7: 2096 / 2377 / 2456, two unconverged).

**Round 7:** `--sweep` now closes every case to a sampled tapped
hot-metal target (1470-1540 C) by moving its blast and coke rate, so no case
is chilled or overheated by construction; the sampled coke rate only seeds
the search, and the case row records the closed rates. `--sweep-open` runs
the cases at their sampled rates as before. A closed case costs one to eight
converged passes. The case rows carry the round-7 definitions of hot metal
(tapped), direct reduction degree (Rist) and solution-loss carbon, so
regenerate older datasets before mixing them.

**Round 6:** with the new defaults the convergence flag certifies a steady
state (residuals, transient under 3 %, and no drift), and the balance columns
close to under 2 %. Filter on `converged == 1` and the balance columns; a 3 %
transient threshold matches the solver's own. Note the envelope caveat in
"Round 6": regenerate older datasets, and expect the low-fuel corner of the
current envelope to produce chilled (but converged and conservative) cases.

**Round 3: filter on `out_energy_transient_pct`.** It is the heat still going
into or out of pseudo-time storage at the last iteration, as % of the tuyere
enthalpy -- zero only at a steady state. A steady-state physics loss applied to
a row with a large transient is fitting a field that does not satisfy the
steady equations. Rows from sweeps run before round 3 do not have the column
and should be regenerated: they were all stopped early (see "Validation
status"). With the current model no case passes this filter -- that is the
honest state of the data until the hearth is fixed.

Sorting the surviving cases by `in_blast_rate_Nm3_min / out_hot_metal_t_per_day`
shows the trend directly, and is worth plotting before committing to a design.

### The sweep design

The sweep varies what an operator actually sets — blast temperature, oxygen,
moisture, PCI and coke rates per tonne, productivity target, ore grade, burden
distribution, particle sizes — and **derives** the absolute ore, coke, flux and
blast rates so the element balances close at every sample
(`makeConsistentOperatingPoint`).

That distinction matters more than it looks. Sampling absolute blast and coke
rates independently gives better-looking coverage but puts most samples far off
the reachable manifold: carbon-starved by a factor of three, say, which no
furnace can hold and which the solver resolves to a chilled state. A network
trained on that learns the shape of an inconsistency. Deriving the blast from
the oxygen the charged carbon actually needs keeps every sample somewhere a
furnace could run.

Latin hypercube, so coverage per case is far better than uniform random —
worth having when each case costs a minute of solver time.

At 24x60 budget one to three minutes per case. Since round 10 each case's
charge follows its coke balance inside the solve (production from the blast),
so no coke-closure re-runs are needed; with `--fixed-charge` each case is
re-run until its charge is carbon-feasible (`close_carbon`), two or three
solves. The figures below are from the fixed-charge sweep.
Balance closure across the 8-case reference sweep, converged cases only:
carbon -3.3 % to +1.1 %, oxygen -7.4 % to +1.7 %. The coke rate in each case row
is the final, feasible one, not the design value; the design value and the
number of passes are in the log (`sweep_carbon_closed`).

---

## License

Proprietary — internal use, MECON Limited.

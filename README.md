# bf2d — 2D Axisymmetric Blast Furnace Solver (C++)

A steady-state process model of an ironmaking blast furnace on a 2D
axisymmetric (r–z) mesh. Written in C++17, with no third-party libraries:
the sparse linear algebra, thermodynamics and output writers are all in-tree.

From the operating inputs (blast, burden, fuel, geometry) it computes the
internal state of the furnace and predicts its outputs: hot metal production,
temperature and analysis, fuel rate, top gas, pressure drop and the mass and
energy balances.

> **Status:** the results are model predictions. They have not yet been
> validated against plant data; that is the next step.

---

## Features

- Gas flow, gas and solid heat transfer, gas species and solid phases solved
  together in an outer iteration
- Iron ore reduction by CO and H₂ with shrinking-core kinetics, driven by the
  distance from equilibrium
- Raceway flame temperature from an enthalpy balance; cohesive zone, dripping
  zone and a coke deadman
- **Production predicted from the blast:** ore, coke and flux are scaled until
  the coke balance closes
- Hot metal [C], [Si], [S], [Mn], [P]; slag basicity; top gas; a carbon split
  showing where each kilogram of carbon goes
- Iron, carbon, oxygen, mass and energy balances reported with their errors
- Pause and resume from a checkpoint; a resumed run reproduces an
  uninterrupted one bit for bit
- `plots.html` in every output folder: residuals, profiles and 2D maps,
  viewable in any browser
- 276 automated tests, also run under AddressSanitizer and UBSan

## Physics

| Part | Model |
|---|---|
| Gas flow | Darcy–Forchheimer (Ergun) law with wall correction and liquid hold-up, solved as a pressure equation |
| Heat transfer | Separate gas and solid temperatures, solved as one coupled system: convection, conduction, thermal dispersion, gas–solid exchange, reaction heat, latent heat of melting, wall heat loss |
| Reduction | Fe₂O₃ → Fe₃O₄ → FeO → Fe by CO and H₂; unreacted shrinking core with gas film, product layer and chemical resistances in series |
| Other reactions | Coke gasification by CO₂ and H₂O, water-gas shift, combustion, direct reduction of molten FeO, silicon transfer, flux calcination |
| Thermodynamics | NASA-7 gas polynomials, Maier–Kelley solids; H₂ reductions and the shift derived from the CO set by Hess's law, so the reaction network closes |
| Raceway | Adiabatic flame temperature from blast, oxygen, moisture and coal; cavity treated as a void |
| Cohesive zone | Softening and melting of the burden, coke slits, dripping zone, deadman |
| Burden | Radial ore/coke distribution; descent from mass conservation |

Every reaction rate stops at its equilibrium boundary, which is what caps the
gas utilisation. Checked in the test suite:

| Boundary | Model | Literature |
|---|---|---|
| FeO/Fe at 900 °C | 64.1 % CO | about 65 % |
| Fe₃O₄/FeO at 800 °C | 29.6 % CO | about 30 % |
| Boudouard, Kp = 1 bar | 705 °C | about 700 °C |

## Numerical method

- Finite volumes on a staggered axisymmetric mesh with exact ring volumes;
  TVD (van Leer) advection
- Outer Picard iteration: properties → cohesive zone → kinetics → momentum →
  burden descent → gas species → solid phases → coupled energy → raceway and
  production update
- In-tree ILU(0)-preconditioned CG for the pressure equation and BiCGSTAB
  for the others, with GMRES and Jacobi fallbacks;
  OpenMP on the cell loops (results do not depend on the thread count)
- **Convergence** requires all of the following:
  - equation residuals and the energy transient below tolerance for five
    iterations in a row
  - the global energy balance within 1 %
  - the mean solid temperature, the liquid leaving the hearth and the
    pressure drop settled, checked over two 1000-iteration windows

## Build

**Windows** (MSYS2 / MinGW-w64): install the toolchain once, then put
`C:\msys64\ucrt64\bin` on PATH.

```powershell
winget install --id MSYS2.MSYS2 -e
C:\msys64\usr\bin\bash.exe -lc "pacman -S --noconfirm --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja"
```

**Any platform with CMake:**

```bash
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Or the bundled script, which needs only a compiler and rebuilds only when
something changed:

```bash
cd cpp
./build.sh            # solver + tests into build/
./build.sh --force    # rebuild everything
```

## Run

```bash
bf2d_run --nr 24 --nz 60 --output case1                      # reference case
bf2d_run --nr 24 --nz 60 --blast-temp-C 1300 --o2-enrich 0.08 --output case2
bf2d_run --nr 24 --nz 60 --close-thermal --hm-target 1500     # adjust fuel rate to hit a hot metal temperature
bf2d_run --write-params inputs.txt                            # write every input to an editable file
bf2d_run --params inputs.txt --output case3                   # run from that file
bf2d_run --resume case1 --nr 40 --nz 120 --output case1_fine  # warm start on a finer mesh
```

Ctrl+C (or a file named `PAUSE` in the output folder) pauses a run and saves a
checkpoint; `bf2d_run --resume <folder>` continues it. `bf2d_run --help` lists
every option.

## Outputs

```
output/
├── report.txt       operating report (also printed)
├── results.json     inputs, predictions, balances, convergence
├── plots.html       residuals, monitors, profiles and r–z maps (any browser)
├── profiles.csv     axial profiles
├── history.csv      residuals at every iteration
├── fields.csv       every cell-centred field
├── fields.vtk       for ParaView
└── checkpoint.bf2d  solver state, to resume or warm-start
```

## Sample results

Reference case: 2,088 m³ working volume, blast 3,204 Nm³/min at 1,200 °C,
4 % O₂ enrichment, 150 kg/tHM PCI, 24 × 60 mesh. Converged in 9,294
iterations (47 s on 8 threads).

| Quantity | Model | Typical plant range |
|---|---|---|
| Hot metal production, t/day | 4,132 | – |
| Productivity, t/m³/day | 1.98 | 1.8–2.6 |
| Hot metal temperature, °C | 1,520 | 1,470–1,530 |
| Coke rate, kg/tHM | 376 | 300–400 |
| Flame temperature, °C | 2,148 | 2,000–2,300 |
| Pressure drop, bar | 1.02 | 1.0–1.8 |
| Top gas temperature, °C | 206 | 100–250 |
| Gas utilisation η_CO, % | 53.2 | 45–52 (model high) |
| Hot metal [C], % | 4.30 | 4.4–4.9 (model low) |
| Solution-loss carbon, kg/tHM | 71 | 80–150 (model low) |

Balance errors: iron, carbon and oxygen within 0.05 %, total mass 0.04 %,
energy 0.9 %.

## Known limitations

- Not yet validated against plant data
- 2D axisymmetric: individual tuyeres and circumferential effects are not
  resolved
- Gas utilisation reads high; hot metal carbon and solution loss read low
- Hot metal silicon and the hearth state can depend on where a run starts
- At some operating points the pressure drop never settles: the bottom of the
  cohesive zone slowly chokes the gas, then opens (for example at PCI
  200 kg/tHM). Such runs report NOT CONVERGED; their other outputs stay within
  a few kelvin
- Five physics defects found by the code audit wait for the plant calibration
  (see cpp/README.md, "Code audit")
- Alkali, zinc and titanium chemistry are not modelled

## Repository layout

```
cpp/
├── apps/main.cpp        command-line program (bf2d_run)
├── include/bf2d/        headers
├── src/                 solver modules: Thermo, Kinetics, Raceway, CohesiveZone,
│                        SolverMomentum, SolverEnergy, SolverSpecies, Simulation,
│                        PlantOutput, Checkpoint, Output, Plots, ...
├── tests/test_main.cpp  test suite
├── CMakeLists.txt, build.sh
└── README.md            full technical notes and development history
```

See [cpp/README.md](cpp/README.md) for the detailed physics, every option and
the development log.

## References

- Austin, Nogami & Yagi (1997), "A mathematical model of four-phase motion and
  heat transfer in the blast furnace", *ISIJ International* 37, 748.
- Yagi (1993), "Mathematical modeling of the flow of four fluids in a packed
  bed", *ISIJ International* 33, 619–639.
- Szekely, Evans & Sohn (1976), *Gas-Solid Reactions*, Academic Press.
- Turkdogan & Vinters (1970), "Kinetics of oxidation of graphite and coke in
  CO₂-CO mixtures", *Metallurgical Transactions* 1, 3189.
- Jiao et al. (2020), *Metallurgical and Materials Transactions B* 51, 258.

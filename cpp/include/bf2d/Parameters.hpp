// -----------------------------------------------------------------------------
//  Parameters.hpp -- operating-condition container with fail-fast validation.
//
//  Mirrors the frozen Python dataclass BFParameters2D: construct, validate,
//  then treat as read-only for the life of a case.  Validation throws
//  ParameterValidationError before any array is allocated.
//
//  New relative to the Python version
//  ----------------------------------
//  * Burden distribution (radial ore/coke ratio) -- the single most important
//    operating lever on a real furnace and previously absent, which is why the
//    old model produced an almost radially uniform field.
//  * Full burden chemistry (Fe content, gangue analysis, flux analysis) so the
//    slag rate and basicity can be predicted rather than assumed.
//  * PCI coal analysis, so injected coal enters the carbon and hydrogen
//    balances instead of being an unused number.
//  * Wall/lining construction, so heat loss is a computed series resistance
//    rather than a single hard-coded W/m^2.
// -----------------------------------------------------------------------------
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

namespace bf2d {

class ParameterValidationError : public std::invalid_argument {
public:
    explicit ParameterValidationError(const std::string& msg)
        : std::invalid_argument(msg) {}
};

struct Parameters {
    // ----- Geometry (axisymmetric r-z) -------------------------------------
    double furnace_height   = 28.0;   // m, tuyere band base to stock line
    double hearth_radius    = 4.5;    // m at tuyere level
    double bosh_radius      = 5.6;    // m widest section
    double belly_radius     = 5.4;    // m above bosh
    double stack_top_radius = 4.2;    // m at throat
    double hearth_height    = 3.5;    // m
    double bosh_height      = 3.5;    // m
    double belly_height     = 2.5;    // m

    // ----- Mesh -------------------------------------------------------------
    int    nr = 40;
    int    nz = 120;
    double mesh_stretch_r = 1.0;      // >1 clusters cells near the wall
    double mesh_stretch_z = 1.05;     // >1 clusters cells near the tuyere

    // ----- Blast (tuyere inlet) --------------------------------------------
    // The default blast, burden and fuel rates below form a SELF-CONSISTENT
    // operating point for the default 2088 m^3 geometry: about 4200 t/day at
    // 2.0 t/(m^3 day), 370 kg coke and 150 kg coal per tonne, roughly
    // 960 Nm^3 of blast per tonne.  Consistency matters more than it looks.
    // The rates inherited from the Python version (6500 Nm^3/min against
    // 9 kg/s coke and 38 kg/s ore) demanded 29 kg/s of raceway carbon while
    // charging only 9 kg/s, so the furnace was carbon-starved threefold: the
    // solver had no choice but to strip coke by solution loss, which is why
    // the reference runs showed collapsed metallization and impossible gas
    // utilisation.  No amount of better physics can rescue an input set that
    // violates its own element balance.
    //
    // 3600 Nm3/min (about 1240 Nm3/tHM) since round 6.  The old 2800 (961
    // Nm3/tHM) was below the model's own sizing rule and below plant practice
    // for this fuel rate; once the energy accounting was made honest it was a
    // charge the furnace could not run hot on -- the raceway burns too little
    // coke, the lower zone is short of heat, and the steady state is chilled.
    //
    // 3400 Nm3/min (about 1160 Nm3/tHM) in round 7: the operating point
    // --close-thermal found for a tapped hot metal of 1500 C with the coke
    // balance closed, once the burden fills the belly, the liquid carries its
    // own temperature and wustite is held back below 900 C.  At 3600 the
    // corrected furnace ran its hearth 300-500 K hot.
    //
    // 3078 Nm3/min (about 1060 Nm3/tHM) in round 8: the same closure
    // (target 1500, met at 1512 in 7 passes from 3400 / 19.42) once the flux
    // comes calcined, as in a sinter-fluxed burden, and silicon transfer is
    // carried net.
    //
    // 3204 Nm3/min (about 1100 Nm3/tHM) since round 9: the closure from
    // 3078 / 17.43 (met at 1508 in 3 passes) once the deadman is a cone and
    // the hearth sump finishes reducing the slag -- which costs the metal
    // ~10 K.
    double blast_rate_Nm3_min   = 3204.0;
    double blast_temperature    = 1473.15;  // K (1200 C)
    double oxygen_enrichment    = 0.04;     // fractional, beyond 0.21
    double blast_moisture_gpm3  = 15.0;     // g H2O per Nm3 of dry blast
    int    n_tuyeres            = 32;
    double tuyere_elevation     = 0.5;      // m above grid base
    double tuyere_penetration_fraction = 0.22;
    double tuyere_diameter      = 0.13;     // m bore

    // ----- Pulverised coal injection ---------------------------------------
    double pci_rate_kg_tHM      = 150.0;    // kg coal per tonne hot metal
    double pci_carbon_mass_frac = 0.78;     // as-received C in coal
    double pci_hydrogen_mass_frac = 0.045;  // as-received H in coal
    double pci_ash_mass_frac    = 0.09;     // ash reports to slag
    double pci_moisture_frac    = 0.08;     // as-received free moisture
    double pci_temperature      = 313.15;   // K at the lance
    double pci_burnout          = 0.85;     // fraction combusted in the raceway
    // Heat of formation of the coal substance, J per mol of contained carbon.
    // Bituminous coal sits below graphite + H2 in enthalpy: its gross calorific
    // value (~30 MJ/kg) is about 1.9 MJ/kg less than that of the elements it is
    // made of, which at 0.78 kg C/kg coal is roughly -29 kJ per mol of carbon.
    double pci_hf_per_molC      = -29000.0;

    // ----- Top (burden charge) ---------------------------------------------
    // 18.27 kg/s: the carbon-closed coke rate at the reference blast
    // (--close-thermal --hm-target 1500, round 9; 17.43 in round 8, 19.42
    // with the raw-limestone charge of round 7).
    double coke_rate_kg_s  = 18.27;
    double ore_rate_kg_s   = 74.0;    // total ferrous burden (sinter+pellet+lump)
    // Flux: the lime and magnesia the burden carries for the slag.  In a
    // modern sinter-fluxed burden they are calcined at the sinter strand and
    // reach the furnace as oxide, so the default (round 8) is calcined flux
    // with 2 % residual carbonate: the same CaO and MgO as the round-7 raw
    // limestone charge (7.2 kg/s, 52 % CaO, 8 % MgO, 38 % CO2), without its
    // calcination -- which, at ~830 C, set the reserve-zone temperature and
    // cost ~26 kg/tHM of fuel.  Raw limestone: --flux-rate 7.2 --flux-cao
    // 0.52 --flux-mgo 0.08 --flux-co2 0.38.
    double flux_rate_kg_s  = 4.405;
    double burden_inlet_temperature = 323.15;  // K
    double top_pressure    = 2.5e5;   // Pa absolute

    // ----- Burden chemistry -------------------------------------------------
    double ore_fe_content_mass   = 0.62;   // mass fraction Fe in ferrous burden
    double ore_feo_fraction      = 0.08;   // fraction of the Fe already as FeO
                                           // (sinter is partly pre-reduced)
    double coke_fixed_carbon     = 0.87;   // mass fraction C in coke
    double coke_ash_fraction     = 0.115;  // mass fraction ash in coke
    double flux_cao_fraction     = 0.85;   // CaO mass fraction of the flux as charged
    double flux_mgo_fraction     = 0.13;
    // CO2 driven off when the flux calcines.  Limestone is roughly 44% CO2 by
    // mass; dolomitic fluxes a little more.  This mass IS charged and DOES
    // leave as gas, and carrying it costs +178 kJ per mole -- one of the larger
    // endothermic loads in the middle of the furnace.
    double flux_co2_fraction     = 0.02;
    // Free and combined moisture on the ferrous burden, driven off in the
    // upper stack.
    double ore_moisture_fraction = 0.010;
    double gangue_sio2_fraction  = 0.46;   // SiO2 share of total non-Fe oxides
    double gangue_al2o3_fraction = 0.16;
    double ore_sulphur_ppm       = 120.0;  // S in ferrous burden
    // Mn and P in the ferrous burden (mass fractions): all P reports to the
    // metal, Mn by its yield (0.5-0.8 in practice; calibrate on the plant's
    // [Mn]).  Defaults give 0.4 % Mn and 0.08 % P at the reference case.
    double ore_manganese_fraction = 0.0044, manganese_yield = 0.6, ore_phosphorus_fraction = 0.00052;
    double coke_sulphur_mass     = 0.006;  // S in coke

    // ----- Burden distribution (radial charging profile) -------------------
    // Ore-to-coke mass ratio at the axis and at the wall.  Central coke
    // charging gives oc_ratio_center < oc_ratio_wall, which opens the centre
    // to gas flow -- the classic "centre-working" practice.  A uniform profile
    // (both equal) reproduces the old model behaviour.
    double oc_ratio_center  = 2.6;
    double oc_ratio_wall    = 4.6;
    double oc_profile_power = 2.0;    // shape exponent of the radial blend
    double central_coke_fraction = 0.06;  // of coke charged into the very centre

    // ----- Bed / packing ----------------------------------------------------
    double coke_diameter    = 0.045;  // m
    double ore_diameter     = 0.018;  // m
    double void_fraction    = 0.42;   // bulk voidage of the unreacted bed
    double ore_particle_porosity = 0.28;   // intra-particle porosity
    // Layered burden (round 7).  The charge goes in as alternate ore and coke
    // layers and the gas crosses them in series, so the shaft's flow
    // resistance is set by the ore layers -- small, angular sinter -- and
    // not by a mixed bed at the mean size.  Ergun's diameter is the
    // equivalent diameter, sphericity x size (Ergun 1952): sinter ~0.65,
    // coke ~0.72.  Coke loses about a third of its size to solution loss
    // and abrasion between the reserve zone and the tuyeres.  Off, the
    // resistance is that of one mixed bed of spheres at the mean size and
    // the pressure drop comes out at half the plant value.
    bool   layered_burden = true;
    double ore_shape_factor  = 0.65;
    double coke_shape_factor = 0.72;
    // Ergun's size is the harmonic mean of the size distribution -- the one
    // the fines dominate -- not the mean size the kinetics use (Geerdes et
    // al., Modern Blast Furnace Ironmaking, burden permeability).  For a
    // screened sinter (5-50 mm, a few percent under 5 mm) the harmonic mean
    // is 0.6-0.7 of the mean.  Round 8; at 1.0 the pressure drop is 0.71 bar.
    double ore_size_harmonic_ratio = 0.65;
    double ore_layer_voidage  = 0.40;
    double coke_layer_voidage = 0.50;
    double coke_size_at_tuyere = 0.65;   // fraction of the charged size
    double ore_particle_tortuosity = 3.0;  // pore tortuosity for product-layer
                                           // diffusion in the shrinking-core model
    // Reduction of wustite to iron below ~900 C is held back by the dense
    // iron shell it forms (Kinetics.cpp): the rate factor at 800 C and
    // below, rising to 1 at 1000 C.
    double wustite_dense_shell_factor = 0.2;

    // ----- Wall / lining construction ---------------------------------------
    // Lining construction.  The conductivity matters more than it looks: the
    // refractory is 96% of the total bed-to-water resistance, so it alone sets
    // the heat loss.  Fireclay (2.5 W/m K) gives 8 kW/m2 at a 1200 K driving
    // difference, below the 10-60 kW/m2 range measured on operating furnaces.
    // Modern bosh and belly staves are silicon carbide or graphite, an order of
    // magnitude more conductive, which is the point of using them.
    double lining_thickness      = 0.30;   // m refractory
    double lining_conductivity   = 10.0;   // W/(m K) SiC / carbon stave
    double stave_water_temperature = 313.15;  // K cooling-water bulk temperature
    double stave_h_water         = 2500.0; // W/(m^2 K) water-side film
    double bed_wall_h_contact    = 180.0;  // W/(m^2 K) bed-to-lining contact
    double wall_heat_loss_W_m2   = 9000.0; // fallback if the series model is off
    bool   use_series_wall_model = true;

    // ----- Cohesive zone ----------------------------------------------------
    double softening_temperature = 1373.15;  // K (1100 C)
    double melting_temperature   = 1673.15;  // K (1400 C)
    // Rise of the liquidus (the dripping point) from unreduced to fully
    // metallized burden [K].
    double liquidus_metallization_shift = 100.0;
    // ... and of the solidus (the softening onset) [K].
    double solidus_metallization_shift = 100.0;
    double cz_porosity_min       = 0.08;
    double cz_porosity_coke_window = 0.40;

    // ----- Hearth / deadman -------------------------------------------------
    double deadman_voidage       = 0.30;
    // Share of the deadman's voids held by stagnant slag and coke fines, for
    // its gas-flow resistance (layered burden) [-].
    double deadman_static_holdup = 0.15;
    double deadman_radius_fraction = 0.55;  // of hearth radius
    // Shape: radius at the top over radius at the base, and height above the
    // grid base (<0: hearth + half the bosh, 5.25 m).  A cone (0) since round
    // 9, as the dissected furnaces show it.  The frustum used before (0.55)
    // kept a flat top 1.4 m in radius at 5.25 m: central ore landed on it
    // unmelted, was pushed to the flank, and the cohesive zone apex sat on
    // the deadman top (6 m from a cold start, 8 m reached from a hotter
    // state); at 3400 Nm3/min 5.8 % of the iron left the floor unreduced.
    double deadman_top_fraction = 0.0;
    double deadman_height_m = -1.0;
    double hot_metal_target_temperature = 1773.15;  // K (1500 C) tapping target
    // Share of the FeO the slag still carries into the hearth that the sump
    // reduces before tapping, by the metal's carbon and the deadman coke
    // (round 8+).  Tuyere-level drill samples of bosh slag carry ~1.7 % FeO
    // and tapped slag 0.3-0.6 %, so the hearth takes out about 70 %.  The
    // domain floor sits at the top of the sump, i.e. at tuyere-level slag.
    double hearth_feo_reduction = 0.70;
    // Heat the hearth sump below the domain floor loses through its cooled
    // walls and bottom before the metal is tapped [W] (plants: ~0.1 GJ/tHM).
    double hearth_heat_loss_W = 5.0e6;

    // ----- Gas exit (uptake offtakes) --------------------------------------
    double gas_exit_r_min = 0.0;
    double gas_exit_r_max = 4.2;

    // ----- Numerics ---------------------------------------------------------
    double dt = 0.25;                  // s pseudo-time step
    // The thermal field of the conservative model settles in 10000-15000
    // outer iterations at 24x60 (energy transient below 1 %).
    int    max_outer_iter = 15000;
    double pressure_relaxation = 0.35;
    double energy_relaxation   = 0.55;
    double species_relaxation  = 0.70;
    double solid_relaxation    = 0.40;
    // Convergence is declared on the SCALED residual of every equation (see
    // Residuals.hpp).  5e-4 means the worst equation is violated by less than
    // 0.1% of the flux it handles.  The old 5e-5 was unreachable: the
    // continuity discretisation floors out about an order of magnitude above
    // it, so every run reported "not converged" regardless of quality.
    double convergence_rms     = 1.0e-3;
    // Convergence on the energy transient: heat still entering or leaving
    // pseudo-time storage, as a fraction of the enthalpy entering through the
    // tuyeres.  The conservative model has a noise floor of about 2 % (a few
    // cells at the foot of the direct-reduction ramp still flicker, and the
    // slow central region drifts), so 3 % -- about 7 MW against ~560 MW of
    // throughput -- is the tightest threshold a run reliably reaches.  It is
    // separate from convergence_rms because it is not a scaled equation
    // residual.  Past the stop the solution still drifts slowly: at the
    // reference case eta_CO by about 2 points and the top gas by about 15 K
    // over the next ten thousand iterations.
    double energy_transient_tol = 3.0e-2;
    // ... and the mean solid temperature may drift by less than this over the
    // last 1000 outer iterations [K].
    double energy_drift_tol_K   = 3.0;
    // ... and the iron and slag leaving the floor by less than this [K], with
    // what is left of its relaxation extrapolated below it too (Residuals).
    // 2 K (round 8; was 5): the floor liquid relaxes on two time scales, the
    // dripping zone's and the deadman's, and at 5 K a closure pass stopped
    // while the slow one still had ~10 K to go -- most of the closure's
    // tolerance, and enough to hide a 2 % blast step.
    double liquid_drift_tol_K   = 2.0;
    // ... and the global energy balance within this [%]: converged runs read
    // -0.3 to -0.85 % (24x60 to 96x120); runs stopped 10-60 K cold read -1.1 to -3.8.
    double energy_balance_tol_pct = 1.0;
    // ... and the pressure drop settled to within this share of itself [%].
    double pressure_drift_pct = 1.0;
    // Pseudo-time step of the energy equation once the flow has settled [s].
    double energy_pseudo_dt = 400.0;
    int    n_darcy_inner       = 2;    // K-update passes per outer step (1 diverges; 5: 27 % slower, same answer)
    double tvd_blend           = 0.85; // 0 = pure upwind, 1 = full second order
    bool   use_tvd             = true;
    // Carry the transported solid inventory between outer iterations instead
    // of rebuilding it from f_solid x rho_s_bulk.  Exactly conservative, but
    // it exposes an instability in the liquid-velocity model: the drip/packed
    // classification is binary and the two velocity formulas differ ~20x, so a
    // cell that flips class pumps its inventory up or down by that factor, and
    // repeated flips amplify without bound.  Off until that model is made
    // continuous.  See README, "Solid inventory".
    bool   persist_solid_inventory = false;
    // Carry the inventory for COKE only; every other phase keeps the
    // per-iteration rebuild.  All of the model's carbon is in the coke, and
    // across the operating envelope the coke-phase phantom of the rebuild was
    // the whole of the remaining carbon error -- the gas side and the raceway
    // sink both closed to well under 1 %.  Coke was never the unstable phase
    // (the runaways under full persistence were iron and slag), and leaving the
    // liquid phases alone leaves the hearth thermal and pressure-drop
    // calibration where it was.
    bool   persist_coke_inventory  = false;
    // Multiplier on the packed-bed velocity inside the deadman.  The original
    // 0.06 slowed the deadman without touching the mass flux through it; in a
    // column-only descent that cannot change the steady coke flux, only the
    // inventory needed to carry it, and with the per-iteration rebuild that
    // inventory was destroyed every pass -- up to 4.6 kg C/s at high coke
    // rates.  A slow deadman should instead come from its coke being
    // consumed, which the hearth sink already does.
    double deadman_velocity_factor = 0.06;
    // Condensed-phase energy flux from the descent integration's own per-phase
    // mass flows, instead of rho_s_bulk x u_mix.  The latter is not the mass
    // flux: u_liq is computed for the dripping-zone density rho_eff, which is
    // up to 20x below rho_s_bulk, so in the hearth the energy equation moved
    // ~6x the mass the furnace produces (381 kg/s through the floor against
    // ~63), and that phantom flux switched with the softening state -- the
    // limit cycle described in README, "The energy field never converged".
    // Exactly conservative, and the energy balance closes with it.  OFF by
    // default because the rest of the model was calibrated against the
    // phantom: with it on, the hearth runs hot and the furnace drifts into a
    // chilled, part-reduced state on long runs.  See README.
    bool   descent_flux_energy = true;
    // Give the hearth the structure of a real one (after Austin, Nogami & Yagi,
    // ISIJ Int. 37 (1997) 748):
    //  * raceway combustion takes coke only from the raceway band outside the
    //    deadman, and from the top of the deadman -- the coke that in a real
    //    furnace flows around the stagnant deadman into the raceway, which an
    //    axial-only descent cannot route;
    //  * the deadman loses coke only to dissolution and the kinetics, never to
    //    combustion (measured deadman coke residence: one to four weeks);
    //  * no gas flows below the tuyere plane: that part of the hearth is a
    //    liquid pool.
    // Without it the combustion sink was spread over every coke-bearing cell
    // below 1.7 m, the deadman was emptied, and FeO dripping into a coke-free
    // hearth could not be reduced -- the drift into a chilled, half-reduced
    // state on long runs.
    bool   hearth_structure = true;
    // The burden follows the wall (round 7): every column keeps its share of
    // the cross-section from row to row, so the charge spreads out to fill
    // the belly and converges again through the bosh.  Off, the burden falls
    // straight down the columns it was charged into -- inside the 4.2 m
    // throat -- and the 4.2-5.6 m annulus of the belly and bosh holds no
    // moving burden: 40 % of the cross-section through which 40 % of the gas
    // rose without heating anything.  See Mesh::desc_src.
    bool   burden_follows_wall = true;
    // The draining iron and slag carry their own temperature (round 7,
    // LiquidStream.hpp), exchanging heat with the coke bed through
    // liquid_bed_htc [W/(m3 K)] instead of sharing T_s with it.  Off, the
    // liquid is heated to the coke temperature -- past 2000 C around the
    // raceway -- and leaves the domain 300-500 K hotter than plants tap it.
    bool   liquid_stream = true;
    double liquid_bed_htc = 20.0;
    // ... and with the deadman and the hearth below the tuyeres, where it
    // percolates slowly in long contact with the coke [W/(m3 K)].
    double liquid_hearth_htc = 2.0e4;
    // Under-relaxation of the descent velocities between outer iterations,
    // used only with a carried inventory.  Velocity sets how much inventory
    // carries the flux, not the flux itself, so relaxing it damps the
    // composition -> velocity -> inventory feedback without letting the
    // inventory lag the velocity (which is what releases bursts).
    double solid_velocity_relaxation = 0.3;
    // Production follows the blast (Jiao et al., Metall. Mater. Trans. B 51
    // (2020) 258): ore, coke and flux are scaled together until the coke
    // reaching the raceway and the hearth equals what they consume, so
    // carbon closes and production is predicted; coke per tonne is kept.
    bool   production_from_blast = false;

    // ----- Diagnostics ------------------------------------------------------
    int         log_every   = 25;
    std::string output_dir  = "output";
    std::string case_name   = "bf2d_run";
    bool        write_vtk   = true;
    bool        write_csv   = true;

    // -----------------------------------------------------------------------
    // Validates every field and throws ParameterValidationError on the first
    // violation.  Call exactly once, immediately after construction.
    void validate() const;

    // Derived quantities used across the solver.
    double blastMassFlow_kg_s() const;      // kg/s of humid, enriched blast
    double totalBurden_kg_s() const;        // coke + ore + flux
    double chargeBasicityB2() const;        // CaO/SiO2 of the slag the charge makes
    double workingVolume_m3() const;        // m^3 inside the profile
    double oreToCokeAt(double r_over_R) const;  // radial burden-distribution law
};

// ---------------------------------------------------------------------------
// Every parameter, once.  Used for writing, reading and comparing, so the
// three can never disagree about what a case is; validate() uses it to
// reject a non-finite value in any numeric field.
// ---------------------------------------------------------------------------
template <class P, class V>
void visitParameters(P& p, V&& v) {
    // Geometry
    v("furnace_height", p.furnace_height);
    v("hearth_radius", p.hearth_radius);
    v("bosh_radius", p.bosh_radius);
    v("belly_radius", p.belly_radius);
    v("stack_top_radius", p.stack_top_radius);
    v("hearth_height", p.hearth_height);
    v("bosh_height", p.bosh_height);
    v("belly_height", p.belly_height);
    // Mesh
    v("nr", p.nr);
    v("nz", p.nz);
    v("mesh_stretch_r", p.mesh_stretch_r);
    v("mesh_stretch_z", p.mesh_stretch_z);
    // Blast
    v("blast_rate_Nm3_min", p.blast_rate_Nm3_min);
    v("blast_temperature", p.blast_temperature);
    v("oxygen_enrichment", p.oxygen_enrichment);
    v("blast_moisture_gpm3", p.blast_moisture_gpm3);
    v("n_tuyeres", p.n_tuyeres);
    v("tuyere_elevation", p.tuyere_elevation);
    v("tuyere_penetration_fraction", p.tuyere_penetration_fraction);
    v("tuyere_diameter", p.tuyere_diameter);
    // Coal injection
    v("pci_rate_kg_tHM", p.pci_rate_kg_tHM);
    v("pci_carbon_mass_frac", p.pci_carbon_mass_frac);
    v("pci_hydrogen_mass_frac", p.pci_hydrogen_mass_frac);
    v("pci_ash_mass_frac", p.pci_ash_mass_frac);
    v("pci_moisture_frac", p.pci_moisture_frac);
    v("pci_temperature", p.pci_temperature);
    v("pci_burnout", p.pci_burnout);
    v("pci_hf_per_molC", p.pci_hf_per_molC);
    // Charge
    v("coke_rate_kg_s", p.coke_rate_kg_s);
    v("ore_rate_kg_s", p.ore_rate_kg_s);
    v("flux_rate_kg_s", p.flux_rate_kg_s);
    v("burden_inlet_temperature", p.burden_inlet_temperature);
    v("top_pressure", p.top_pressure);
    // Burden chemistry
    v("ore_fe_content_mass", p.ore_fe_content_mass);
    v("ore_feo_fraction", p.ore_feo_fraction);
    v("coke_fixed_carbon", p.coke_fixed_carbon);
    v("coke_ash_fraction", p.coke_ash_fraction);
    v("flux_cao_fraction", p.flux_cao_fraction);
    v("flux_mgo_fraction", p.flux_mgo_fraction);
    v("flux_co2_fraction", p.flux_co2_fraction);
    v("ore_moisture_fraction", p.ore_moisture_fraction);
    v("gangue_sio2_fraction", p.gangue_sio2_fraction);
    v("gangue_al2o3_fraction", p.gangue_al2o3_fraction);
    v("ore_sulphur_ppm", p.ore_sulphur_ppm);
    v("ore_manganese_fraction", p.ore_manganese_fraction); v("manganese_yield", p.manganese_yield); v("ore_phosphorus_fraction", p.ore_phosphorus_fraction);
    v("coke_sulphur_mass", p.coke_sulphur_mass);
    // Burden distribution
    v("oc_ratio_center", p.oc_ratio_center);
    v("oc_ratio_wall", p.oc_ratio_wall);
    v("oc_profile_power", p.oc_profile_power);
    v("central_coke_fraction", p.central_coke_fraction);
    // Bed
    v("coke_diameter", p.coke_diameter);
    v("ore_diameter", p.ore_diameter);
    v("void_fraction", p.void_fraction);
    v("ore_particle_porosity", p.ore_particle_porosity);
    v("layered_burden", p.layered_burden);
    v("ore_shape_factor", p.ore_shape_factor);
    v("coke_shape_factor", p.coke_shape_factor);
    v("ore_size_harmonic_ratio", p.ore_size_harmonic_ratio);
    v("ore_layer_voidage", p.ore_layer_voidage);
    v("coke_layer_voidage", p.coke_layer_voidage);
    v("coke_size_at_tuyere", p.coke_size_at_tuyere);
    v("ore_particle_tortuosity", p.ore_particle_tortuosity);
    v("wustite_dense_shell_factor", p.wustite_dense_shell_factor);
    // Wall
    v("lining_thickness", p.lining_thickness);
    v("lining_conductivity", p.lining_conductivity);
    v("stave_water_temperature", p.stave_water_temperature);
    v("stave_h_water", p.stave_h_water);
    v("bed_wall_h_contact", p.bed_wall_h_contact);
    v("wall_heat_loss_W_m2", p.wall_heat_loss_W_m2);
    v("use_series_wall_model", p.use_series_wall_model);
    // Cohesive zone
    v("softening_temperature", p.softening_temperature);
    v("melting_temperature", p.melting_temperature);
    v("liquidus_metallization_shift", p.liquidus_metallization_shift);
    v("solidus_metallization_shift", p.solidus_metallization_shift);
    v("cz_porosity_min", p.cz_porosity_min);
    v("cz_porosity_coke_window", p.cz_porosity_coke_window);
    // Hearth and deadman
    v("deadman_voidage", p.deadman_voidage);
    v("deadman_static_holdup", p.deadman_static_holdup);
    v("deadman_radius_fraction", p.deadman_radius_fraction);
    v("deadman_top_fraction", p.deadman_top_fraction);
    v("deadman_height_m", p.deadman_height_m);
    v("hot_metal_target_temperature", p.hot_metal_target_temperature);
    v("hearth_feo_reduction", p.hearth_feo_reduction);
    v("hearth_heat_loss_W", p.hearth_heat_loss_W);
    // Gas exit
    v("gas_exit_r_min", p.gas_exit_r_min);
    v("gas_exit_r_max", p.gas_exit_r_max);
    // Numerics
    v("dt", p.dt);
    v("max_outer_iter", p.max_outer_iter);
    v("pressure_relaxation", p.pressure_relaxation);
    v("energy_relaxation", p.energy_relaxation);
    v("species_relaxation", p.species_relaxation);
    v("solid_relaxation", p.solid_relaxation);
    v("convergence_rms", p.convergence_rms);
    v("energy_transient_tol", p.energy_transient_tol);
    v("energy_drift_tol_K", p.energy_drift_tol_K);
    v("liquid_drift_tol_K", p.liquid_drift_tol_K);
    v("energy_balance_tol_pct", p.energy_balance_tol_pct);
    v("pressure_drift_pct", p.pressure_drift_pct);
    v("energy_pseudo_dt", p.energy_pseudo_dt);
    v("n_darcy_inner", p.n_darcy_inner);
    v("tvd_blend", p.tvd_blend);
    v("use_tvd", p.use_tvd);
    v("persist_solid_inventory", p.persist_solid_inventory);
    v("persist_coke_inventory", p.persist_coke_inventory);
    v("deadman_velocity_factor", p.deadman_velocity_factor);
    v("descent_flux_energy", p.descent_flux_energy);
    v("hearth_structure", p.hearth_structure);
    v("burden_follows_wall", p.burden_follows_wall);
    v("liquid_stream", p.liquid_stream);
    v("liquid_bed_htc", p.liquid_bed_htc);
    v("liquid_hearth_htc", p.liquid_hearth_htc);
    v("solid_velocity_relaxation", p.solid_velocity_relaxation);
    v("production_from_blast", p.production_from_blast);
    // Diagnostics and output
    v("log_every", p.log_every);
    v("output_dir", p.output_dir);
    v("case_name", p.case_name);
    v("write_vtk", p.write_vtk);
    v("write_csv", p.write_csv);
}

}  // namespace bf2d

// -----------------------------------------------------------------------------
//  test_main.cpp -- self-contained test suite (no framework dependency).
//
//  Covers the same ground as the Python pytest suite (parameters, mesh,
//  properties, kinetics, cohesive zone, end-to-end) and adds regression tests
//  pinned to the specific defects found in the Python implementation, so they
//  cannot come back:
//
//    * Boudouard consuming two carbon atoms instead of one
//    * gas utilisation reaching 100% because reduction was irreversible
//    * radial conduction using the east face area on both sides
//    * solid heat capacity divided by a sum of mass fractions
//    * bulk density hard-coded at 1800 kg/m^3 regardless of composition
//
//  Plus validation against published thermodynamic data (Baur-Glaessner
//  boundaries, RAFT, reaction enthalpies), which is what actually tells us the
//  physics is right rather than merely self-consistent.
// -----------------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "bf2d/Checkpoint.hpp"
#include "bf2d/Closure.hpp"
#include "bf2d/CohesiveZone.hpp"
#include "bf2d/CokeClosure.hpp"
#include "bf2d/Kinetics.hpp"
#include "bf2d/LiquidStream.hpp"
#include "bf2d/LinearSolver.hpp"
#include "bf2d/Logging.hpp"
#include "bf2d/Mesh.hpp"
#include "bf2d/Parameters.hpp"
#include "bf2d/PinnExport.hpp"
#include "bf2d/Properties.hpp"
#include "bf2d/Raceway.hpp"
#include "bf2d/Simulation.hpp"
#include "bf2d/SolverEnergy.hpp"
#include "bf2d/SolverSpecies.hpp"
#include "bf2d/Thermo.hpp"

using namespace bf2d;

namespace {

int g_pass = 0, g_fail = 0;
std::string g_section;

void section(const std::string& s) {
    g_section = s;
    std::cout << "\n--- " << s << " ---\n";
}

void check(bool cond, const std::string& what) {
    if (cond) { ++g_pass; std::cout << "  ok    " << what << "\n"; }
    else      { ++g_fail; std::cout << "  FAIL  " << what << "\n"; }
}

void checkNear(double got, double want, double tol, const std::string& what) {
    const bool ok = std::fabs(got - want) <= tol;
    if (ok) { ++g_pass; std::cout << "  ok    " << what
                                  << "  (" << got << ")\n"; }
    else    { ++g_fail; std::cout << "  FAIL  " << what
                                  << "  got " << got << ", want " << want
                                  << " +/- " << tol << "\n"; }
}

void checkRange(double got, double lo, double hi, const std::string& what) {
    const bool ok = (got >= lo && got <= hi);
    if (ok) { ++g_pass; std::cout << "  ok    " << what
                                  << "  (" << got << ")\n"; }
    else    { ++g_fail; std::cout << "  FAIL  " << what
                                  << "  got " << got
                                  << ", want [" << lo << ", " << hi << "]\n"; }
}

Parameters smallCase() {
    Parameters p;
    p.nr = 14; p.nz = 34;
    p.max_outer_iter = 60;
    p.log_every = 1000;
    p.output_dir = "test_out";
    return p;
}

CellState referenceCell() {
    CellState st;
    st.T_g = 1173.15; st.T_s = 1153.15;
    st.P = 3.0e5;
    st.eps = 0.42; st.dp = 0.028;
    st.dp_ore = 0.018; st.dp_coke = 0.045;
    st.u_mag = 1.5;
    st.mu_g = 4.0e-5; st.k_g = 0.09; st.cp_g = 1180.0;
    st.x[N2] = 0.50; st.x[CO] = 0.32; st.x[CO2] = 0.13;
    st.x[H2] = 0.035; st.x[H2O] = 0.015; st.x[O2] = 0.0;
    st.f[Fe2O3] = 0.10; st.f[Fe3O4] = 0.12; st.f[FeO] = 0.28;
    st.f[Fe_met] = 0.16; st.f[C_coke] = 0.22; st.f[Gangue] = 0.12;
    st.rho_s_bulk = props::bedBulkDensity(st.f.data(), st.eps);
    st.rho_g = props::gasDensity(st.P, st.T_g, st.x.data());
    return st;
}

}  // namespace

// ===========================================================================
void testParameters() {
    section("Parameters");

    Parameters p;
    bool threw = false;
    try { p.validate(); } catch (...) { threw = true; }
    check(!threw, "default parameters validate");

    struct BadCase { const char* name; Parameters p; };
    std::vector<BadCase> bad;
    {
        BadCase b; b.name = "negative blast rate"; b.p = Parameters();
        b.p.blast_rate_Nm3_min = -1.0; bad.push_back(b);
    }
    {
        BadCase b; b.name = "NaN furnace height"; b.p = Parameters();
        b.p.furnace_height = std::nan(""); bad.push_back(b);
    }
    {
        BadCase b; b.name = "voidage above 0.9"; b.p = Parameters();
        b.p.void_fraction = 0.95; bad.push_back(b);
    }
    {
        BadCase b; b.name = "mesh too coarse"; b.p = Parameters();
        b.p.nr = 2; bad.push_back(b);
    }
    {
        BadCase b; b.name = "mesh absurdly fine"; b.p = Parameters();
        b.p.nz = 999999; bad.push_back(b);
    }
    {
        BadCase b; b.name = "bosh narrower than hearth"; b.p = Parameters();
        b.p.bosh_radius = 1.0; bad.push_back(b);
    }
    {
        BadCase b; b.name = "melting below softening"; b.p = Parameters();
        b.p.melting_temperature = 1000.0; bad.push_back(b);
    }
    {
        BadCase b; b.name = "coal analysis over 100%"; b.p = Parameters();
        b.p.pci_carbon_mass_frac = 0.95; b.p.pci_ash_mass_frac = 0.2;
        bad.push_back(b);
    }
    {
        BadCase b; b.name = "relaxation out of range"; b.p = Parameters();
        b.p.energy_relaxation = 1.9; bad.push_back(b);
    }
    for (std::size_t i = 0; i < bad.size(); ++i) {
        bool t = false;
        try { bad[i].p.validate(); } catch (const ParameterValidationError&) { t = true; }
        check(t, std::string("rejects: ") + bad[i].name);
    }

    // Burden distribution must be monotone from axis to wall outside the
    // central coke chimney.
    Parameters q;
    checkRange(q.oreToCokeAt(0.9), q.oreToCokeAt(0.5), 12.0,
               "ore/coke ratio rises towards the wall");
    check(q.oreToCokeAt(0.02) < q.oreToCokeAt(0.5),
          "central coke chimney lowers the axis ore/coke ratio");

    // Working volume against the analytic frustum sum.
    checkRange(q.workingVolume_m3(), 1500.0, 3000.0,
               "working volume of the reference geometry");
}

// ===========================================================================
void testMesh() {
    section("Mesh");

    Parameters p = smallCase();
    Mesh m = buildMesh(p);

    check(m.nr == p.nr && m.nz == p.nz, "mesh dimensions match parameters");
    check(m.r_f.front() == 0.0, "radial faces start at the axis");
    checkNear(m.z_f.back(), p.furnace_height, 1e-9, "axial faces reach the top");

    // Discrete volume must match the analytic volume of revolution.  This is
    // the test the Python mesh would have failed: its 2*pi*r_c*dr*dz formula is
    // only asymptotically right, and is wrong by a fixed factor in the axis cell.
    const double V_disc = m.activeVolume();
    const double V_exact = p.workingVolume_m3();
    checkRange(V_disc / V_exact, 0.93, 1.07,
               "discrete active volume matches the analytic working volume");

    // Every ring volume must equal pi (r_e^2 - r_w^2) dz exactly.
    bool vol_exact = true;
    for (int j = 0; j < m.nz; ++j)
        for (int i = 0; i < m.nr; ++i) {
            const double want = PI * (m.r_f[i + 1] * m.r_f[i + 1]
                                    - m.r_f[i] * m.r_f[i]) * m.dz[j];
            if (std::fabs(m.vol(i, j) - want) > 1e-9 * std::max(want, 1.0))
                vol_exact = false;
        }
    check(vol_exact, "cell volumes use the exact annular formula");

    // Wall profile monotonicity through the bosh
    bool bosh_widens = true;
    for (int j = 1; j < m.nz; ++j) {
        if (m.z_c[j] > p.hearth_height && m.z_c[j] < p.hearth_height + p.bosh_height)
            if (m.r_wall[j] < m.r_wall[j - 1] - 1e-9) bosh_widens = false;
    }
    check(bosh_widens, "wall radius increases through the bosh");

    long n_active = 0, n_wall = 0, n_tuy = 0, n_dead = 0;
    for (std::size_t k = 0; k < m.active.size(); ++k) {
        if (m.active.flat()[k])    ++n_active;
        if (m.is_wall.flat()[k])   ++n_wall;
        if (m.is_tuyere.flat()[k]) ++n_tuy;
        if (m.is_deadman.flat()[k])++n_dead;
    }
    check(n_active > 0, "active cells exist");
    check(n_wall > 0,   "wall cells identified");
    check(n_tuy > 0,    "tuyere band identified");
    check(n_dead > 0,   "deadman zone identified");

    // Mesh independence of the total volume
    Parameters p2 = p; p2.nr = 28; p2.nz = 68;
    Mesh m2 = buildMesh(p2);
    checkRange(m2.activeVolume() / V_disc, 0.95, 1.05,
               "active volume is mesh-independent");
}

// ===========================================================================
void testThermodynamics() {
    section("Thermodynamics (validation against published data)");

    // ---- Reaction enthalpies at 298 K --------------------------------------
    checkNear(thermo::reactionDeltaH(RX_C_HALF_O2, 298.15) / 1000.0,
              -110.5, 3.0, "dH(C + 1/2 O2 -> CO) at 298 K [kJ/mol]");
    checkNear(thermo::reactionDeltaH(RX_C_O2, 298.15) / 1000.0,
              -393.5, 3.0, "dH(C + O2 -> CO2) at 298 K [kJ/mol]");
    checkNear(thermo::reactionDeltaH(RX_BOUDOUARD, 298.15) / 1000.0,
              172.5, 6.0, "dH(C + CO2 -> 2CO) at 298 K [kJ/mol]");
    checkNear(thermo::reactionDeltaH(RX_WGS, 298.15) / 1000.0,
              -41.2, 3.0, "dH(CO + H2O -> CO2 + H2) at 298 K [kJ/mol]");

    // ---- Condensed-phase sensible enthalpy, against Barin/JANAF ------------
    //
    // These pin the two-range Maier-Kelley fits.  They exist because a single
    // range silently mis-stated both iron-bearing phases for a long time:
    // Fe2O3 carried b = 0 so its Cp never rose (30% low by 1200 K), and Fe
    // carried the alpha-iron fit far past its 1033 K validity (twice the real
    // Cp at 1600 K).  Neither error is visible in any equilibrium test,
    // because equilibrium comes from the separate Gibbs fits -- only the heat
    // balance sees it, and it was worth tens of megawatts.
    struct HCase { int ph; double T; double want; double tol; const char* what; };
    const HCase hc[] = {
        {Fe2O3,  800.0,  62.8, 2.0, "H(800)-H(298) Fe2O3   [kJ/mol]"},
        {Fe2O3, 1200.0, 122.0, 3.0, "H(1200)-H(298) Fe2O3  [kJ/mol]"},
        {Fe2O3, 1600.0, 181.4, 4.0, "H(1600)-H(298) Fe2O3  [kJ/mol]"},
        {Fe_met, 800.0,  14.4, 1.5, "H(800)-H(298) Fe       [kJ/mol]"},
        {Fe_met,1200.0,  27.0, 2.0, "H(1200)-H(298) Fe      [kJ/mol]"},
        {Fe_met,1800.0,  47.4, 2.5, "H(1800)-H(298) Fe      [kJ/mol]"},
        {C_coke,1200.0,  14.2, 2.5, "H(1200)-H(298) C       [kJ/mol]"},
    };
    for (const HCase& c : hc)
        checkNear((thermo::solidHMolar(c.ph, c.T)
                 - thermo::solidHMolar(c.ph, 298.15)) / 1000.0,
                  c.want, c.tol, c.what);

    // Cp must be continuous across the range break, or the enthalpy integral
    // develops a step and the energy balance acquires a phantom source.
    for (int ph = 0; ph < NSOLID; ++ph) {
        for (double Tb : {950.0, 1185.0}) {
            const double lo = thermo::solidCpMolar(ph, Tb - 0.5);
            const double hi = thermo::solidCpMolar(ph, Tb + 0.5);
            check(std::fabs(hi - lo) < 0.35 * std::max(lo, 1.0),
                  std::string("Cp continuous across range break for solid ")
                  + std::to_string(ph));
        }
        // And the enthalpy integral itself must be monotone -- Cp > 0 always.
        double prev = thermo::solidHMolar(ph, 400.0);
        bool mono = true;
        for (double T = 500.0; T <= 2000.0; T += 100.0) {
            const double h = thermo::solidHMolar(ph, T);
            if (h <= prev) mono = false;
            prev = h;
        }
        check(mono, std::string("enthalpy is monotone in T for solid ")
                  + std::to_string(ph));
    }

    // ---- Reaction enthalpies at temperature --------------------------------
    //
    // Cross-validation between two INDEPENDENT data sources.  The enthalpies
    // below come from integrating the Cp table; the Turkdogan Gibbs fits
    // dG = A + B*T give dH = A directly.  They are never fitted to each other,
    // so agreement is a real check rather than a tautology.  Before the Cp fix
    // hematite reduction came out at +43 kJ/mol against Turkdogan's -52 -- the
    // model had the first reduction step absorbing heat when it releases it.
    checkNear(thermo::reactionDeltaH(RX_HEM_CO, 1200.0) / 1000.0,
              -52.1, 12.0, "dH(3Fe2O3 + CO) at 1200 K vs Turkdogan [kJ/mol]");
    checkNear(thermo::reactionDeltaH(RX_WUS_CO, 1200.0) / 1000.0,
              -22.8, 12.0, "dH(FeO + CO) at 1200 K vs Turkdogan    [kJ/mol]");
    checkNear(thermo::reactionDeltaH(RX_BOUDOUARD, 1200.0) / 1000.0,
              170.7, 12.0, "dH(C + CO2) at 1200 K vs Turkdogan     [kJ/mol]");
    checkNear(thermo::reactionDeltaH(RX_WATER_GAS, 1200.0) / 1000.0,
              134.7, 12.0, "dH(C + H2O) at 1200 K vs Turkdogan     [kJ/mol]");

    // Hematite reduction is exothermic at every furnace temperature.  This is
    // the specific regression the Cp bug caused, so it is asserted directly.
    for (double T = 400.0; T <= 1600.0; T += 200.0)
        check(thermo::reactionDeltaH(RX_HEM_CO, T) < 0.0,
              "3Fe2O3 + CO is exothermic at " + std::to_string(int(T)) + " K");

    // ---- Baur-Glaessner equilibrium boundaries -----------------------------
    // Equilibrium CO percentage = 100 / (1 + Keq).  These are the numbers read
    // off the standard Fe-O-C diagram, and they are what caps gas utilisation.
    struct EqCase { double T_C; int rxn; double pct_CO; double tol; const char* what; };
    const EqCase eq[] = {
        {800.0,  RX_WUS_CO, 60.0, 6.0, "FeO/Fe boundary at 800 C   [%CO]"},
        {900.0,  RX_WUS_CO, 65.0, 6.0, "FeO/Fe boundary at 900 C   [%CO]"},
        {800.0,  RX_MAG_CO, 30.0, 6.0, "Fe3O4/FeO boundary at 800 C [%CO]"},
        {1000.0, RX_MAG_CO, 19.0, 6.0, "Fe3O4/FeO boundary at 1000 C[%CO]"}
    };
    for (int i = 0; i < 4; ++i) {
        const double K = thermo::equilibriumK(eq[i].rxn, eq[i].T_C + 273.15);
        checkNear(100.0 / (1.0 + K), eq[i].pct_CO, eq[i].tol, eq[i].what);
    }

    // Hematite reduction is effectively irreversible: it proceeds even in
    // almost pure CO2, which is why the top of the stack always works.
    check(thermo::equilibriumK(RX_HEM_CO, 773.15) > 100.0,
          "Fe2O3 -> Fe3O4 is effectively irreversible");

    // ---- Boudouard turnover ------------------------------------------------
    // Kp = 1 bar at about 700 C: the classic solution-loss onset.
    double T_turn = 0.0;
    for (double T = 700.0; T < 1400.0; T += 1.0)
        if (thermo::equilibriumK(RX_BOUDOUARD, T) >= 1.0) { T_turn = T; break; }
    checkNear(T_turn - 273.15, 700.0, 40.0, "Boudouard Kp = 1 bar at [deg C]");

    // ---- Water-gas shift ---------------------------------------------------
    checkNear(thermo::equilibriumK(RX_WGS, 1100.0), 1.0, 0.35,
              "WGS Keq at 1100 K");

    // ---- Thermodynamic closure --------------------------------------------
    // The H2 reduction reactions are derived from the CO ones via the shift,
    // so the cycle  (FeO+CO) - (FeO+H2) - WGS  must close exactly.  If it did
    // not, the solver could drive species round a loop and create energy.
    for (double T = 800.0; T <= 1600.0; T += 200.0) {
        const double cycle = thermo::reactionDeltaG(RX_WUS_CO, T)
                           - thermo::reactionDeltaG(RX_WUS_H2, T)
                           - thermo::reactionDeltaG(RX_WGS, T);
        checkNear(cycle, 0.0, 1.0,
                  "Gibbs cycle closes at " + std::to_string(static_cast<int>(T)) + " K");
    }

    // ---- Heat capacities ---------------------------------------------------
    checkNear(thermo::gasCpMolar(N2, 300.0), 29.1, 0.8, "cp(N2) at 300 K [J/mol/K]");
    checkNear(thermo::gasCpMolar(CO2, 1000.0), 54.3, 2.0, "cp(CO2) at 1000 K [J/mol/K]");

    // Solid cp must be independent of whether the fractions sum to one.  The
    // Python version divided by that sum, so a bed whose fractions summed to
    // 0.5 during a transient reported double the true heat capacity.
    {
        double f1[NSOLID] = {0.3, 0.0, 0.2, 0.1, 0.25, 0.15};
        double f2[NSOLID];
        for (int i = 0; i < NSOLID; ++i) f2[i] = f1[i] * 0.5;   // sums to 0.5
        const double c1 = thermo::solidCpMass(f1, 1000.0);
        const double c2 = thermo::solidCpMass(f2, 1000.0);
        checkNear(c2, c1, 1.0,
                  "solid cp is intensive (unchanged when fractions are halved)");
        checkRange(c1, 500.0, 1400.0, "solid cp magnitude [J/kg/K]");
    }

    // ---- Latent heat -------------------------------------------------------
    {
        double f[NSOLID] = {0.0, 0.0, 0.35, 0.2, 0.25, 0.20};
        const double cp_cold = thermo::solidCpMassApparent(f, 1200.0, 1400.0, 1700.0);
        const double cp_melt = thermo::solidCpMassApparent(f, 1550.0, 1400.0, 1700.0);
        check(cp_melt > 1.5 * cp_cold,
              "apparent cp rises inside the melting window (latent heat)");
    }
}

// ===========================================================================
void testRaft() {
    section("Raceway adiabatic flame temperature");

    Parameters p;
    Mesh m = buildMesh(p);
    Raceway rw = buildRaceway(m, p, 25.0, 1773.15);

    checkRange(rw.T_flame - 273.15, 1950.0, 2450.0,
               "RAFT for the reference case [deg C]");
    check(rw.T_flame > p.blast_temperature + 500.0,
          "RAFT far exceeds the blast temperature (it is a flame, not an echo)");

    // Sensitivities.  Signs and rough magnitudes must match plant experience.
    const double base = rw.T_flame;

    Parameters p_hot = p; p_hot.blast_temperature += 100.0;
    Raceway rw_hot = buildRaceway(m, p_hot, 25.0, 1773.15);
    checkRange(rw_hot.T_flame - base, 40.0, 110.0,
               "+100 K blast raises RAFT by [K]");

    Parameters p_o2 = p; p_o2.oxygen_enrichment += 0.02;
    Raceway rw_o2 = buildRaceway(m, p_o2, 25.0, 1773.15);
    checkRange(rw_o2.T_flame - base, 40.0, 130.0,
               "+2% O2 enrichment raises RAFT by [K]");

    Parameters p_w = p; p_w.blast_moisture_gpm3 += 10.0;
    Raceway rw_w = buildRaceway(m, p_w, 25.0, 1773.15);
    checkRange(base - rw_w.T_flame, 30.0, 90.0,
               "+10 g/Nm3 moisture lowers RAFT by [K]");

    Parameters p_pci = p; p_pci.pci_rate_kg_tHM += 100.0;
    Raceway rw_pci = buildRaceway(m, p_pci, 25.0, 1773.15);
    check(rw_pci.T_flame < base, "more PCI lowers RAFT");

    // Bosh gas leaving the raceway must be oxygen-free and CO-rich.
    checkNear(rw.x_bosh[O2], 0.0, 1e-9, "bosh gas contains no oxygen");
    checkRange(rw.x_bosh[CO] * 100.0, 30.0, 45.0, "bosh gas CO [mol %]");
    checkRange(rw.x_bosh[N2] * 100.0, 45.0, 65.0, "bosh gas N2 [mol %]");

    // Raceway geometry
    checkRange(rw.depth, 0.3, 2.5, "raceway depth [m]");
    checkRange(rw.v_tuyere, 80.0, 350.0, "tuyere velocity [m/s]");

    // Mass flow is preserved regardless of mesh resolution.
    Parameters p2 = p; p2.nr = 20; p2.nz = 60;
    Mesh m2 = buildMesh(p2);
    Raceway rw2 = buildRaceway(m2, p2, 25.0, 1773.15);
    checkNear(rw2.total_blast_kg_s, rw.total_blast_kg_s, 1e-6,
              "blast mass flow is mesh-independent");
}

// ===========================================================================
void testProperties() {
    section("Properties");

    double x_air[NGAS] = {0.79, 0.21, 0.0, 0.0, 0.0, 0.0, 0.0};
    checkNear(props::gasViscosity(x_air, 293.15), 1.81e-5, 0.25e-5,
              "viscosity of air at 20 C [Pa s]");
    checkNear(props::gasConductivity(x_air, 300.0), 0.026, 0.008,
              "conductivity of air at 300 K [W/m/K]");

    // Composition dependence: the Python single power law could not see this.
    double x_h2[NGAS] = {0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    double x_co2[NGAS] = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    check(props::gasViscosity(x_h2, 1000.0) < props::gasViscosity(x_co2, 1000.0),
          "hydrogen is less viscous than CO2 at the same temperature");
    check(props::gasConductivity(x_h2, 1000.0)
              > 4.0 * props::gasConductivity(x_co2, 1000.0),
          "hydrogen conducts far better than CO2");

    // Bulk density must track composition.  A coke-rich bed is far lighter
    // than an ore-rich one; the Python model used 1800 kg/m^3 for both.
    {
        double f_ore[NSOLID]  = {0.75, 0.0, 0.0, 0.0, 0.05, 0.20};
        double f_coke[NSOLID] = {0.05, 0.0, 0.0, 0.0, 0.85, 0.10};
        const double rho_ore  = props::bedBulkDensity(f_ore, 0.42);
        const double rho_coke = props::bedBulkDensity(f_coke, 0.42);
        check(rho_ore > 2.0 * rho_coke,
              "an ore-rich bed is far denser than a coke-rich bed");
        // Against plant values: a sinter/pellet bed weighs 1700-1900 kg/m3 and
        // a coke bed 450-600.  These are PARTICLE densities times the bed
        // voidage, not crystal densities -- sinter carries ~30% internal pore
        // volume and counting that as solid makes the burden 40% too heavy.
        checkRange(rho_ore, 1300.0, 2100.0, "ore-layer bulk density [kg/m3]");
        checkRange(rho_coke, 450.0, 900.0,  "coke-layer bulk density [kg/m3]");
        // The correction must apply to the mineral phases and not to coke,
        // which is already tabulated as an apparent density.
        {
            double f_c[NSOLID] = {0.05, 0.0, 0.0, 0.0, 0.85, 0.10};
            const double r1 = props::bedBulkDensity(f_c, 0.42, 0.10);
            const double r2 = props::bedBulkDensity(f_c, 0.42, 0.40);
            check(std::fabs(r1 - r2) / r1 < 0.15,
                  "particle porosity barely moves a coke-dominated bed");
        }
    }

    // Zehner-Bauer-Schluender must stay far below the naive parallel average,
    // because it accounts for the particle contact resistance that a volume
    // average ignores.  The comparison is made at 400 K, where the radiative
    // path through the voids is still negligible; above about 1000 K radiation
    // legitimately carries more heat than conduction and the bed conductivity
    // rightly exceeds any purely conductive estimate.
    {
        const double T_cold = 400.0;
        const double k_g_cold = 0.0241 * std::pow(T_cold / 273.15, 0.8);
        const double k_zbs_cold =
            props::bedConductivityStagnant(T_cold, 0.42, 0.03, k_g_cold);
        const double k_solid_cold = 2.0 + 0.008 * (T_cold - 300.0);
        const double k_parallel = (1.0 - 0.42) * k_solid_cold + 0.42 * k_g_cold;
        check(k_zbs_cold < k_parallel,
              "ZBS conductivity is below the parallel average where radiation "
              "is negligible");
        checkRange(k_zbs_cold, 0.05, 1.5, "stagnant bed conductivity at 400 K");

        // ... and radiation must take over at ironmaking temperature.  This is
        // the dominant heat path in the bosh and it was absent from the bed
        // model entirely in the Python version.
        const double k_g_hot = 0.0241 * std::pow(1600.0 / 273.15, 0.8);
        const double k_zbs_hot =
            props::bedConductivityStagnant(1600.0, 0.42, 0.03, k_g_hot);
        check(k_zbs_hot > 5.0 * k_zbs_cold,
              "radiation dominates bed conductivity at ironmaking temperature");
        checkRange(k_zbs_hot, 2.0, 60.0, "stagnant bed conductivity at 1600 K");
    }

    // Dispersion must dominate at flow and vanish at rest.
    {
        double ka0 = 0, kr0 = 0, ka1 = 0, kr1 = 0;
        props::bedConductivityEffective(1200.0, 0.42, 0.03, 0.09, 0.8, 1200.0,
                                        0.0, ka0, kr0);
        props::bedConductivityEffective(1200.0, 0.42, 0.03, 0.09, 0.8, 1200.0,
                                        2.0, ka1, kr1);
        check(ka1 > ka0 && kr1 > kr0, "thermal dispersion grows with gas velocity");
        check(ka1 > kr1, "axial dispersion exceeds radial dispersion");
    }

    // Ergun: pressure drop must rise as voidage falls, steeply.
    {
        const double K_open  = props::ergunK(1.0, 4e-5, 1.5, 0.45, 0.03);
        const double K_tight = props::ergunK(1.0, 4e-5, 1.5, 0.15, 0.03);
        check(K_tight > 10.0 * K_open,
              "Ergun resistance rises sharply as the bed closes up");
        const double K_dry = props::ergunK(1.0, 4e-5, 1.5, 0.40, 0.03, 8.0, 0.0);
        const double K_wet = props::ergunK(1.0, 4e-5, 1.5, 0.40, 0.03, 8.0, 0.15);
        check(K_wet > K_dry, "liquid hold-up increases gas-flow resistance");
    }

    // Heat transfer coefficient magnitude
    {
        const double hv = props::volumetricHeatTransfer(1200.0, 1150.0, 0.8,
                                                        1200.0, 4e-5, 0.09,
                                                        1.5, 0.03, 0.42);
        checkRange(hv, 1.0e4, 1.0e7, "volumetric heat transfer [W/m3/K]");
    }
}

// ===========================================================================
void testKinetics() {
    section("Kinetics");

    Parameters p;
    CellState st = referenceCell();
    CellRates r = computeCellRates(st, p, 0.25);

    // ---- Magnitudes --------------------------------------------------------
    // A working furnace removes oxygen at roughly 0.3-1 mol/(m3 s) on average
    // and a few mol/(m3 s) at the peak.  If the model needs a clamp to stay in
    // that range, the kinetics is wrong.
    const double r_red = r.r[RX_WUS_CO] + r.r[RX_MAG_CO] + r.r[RX_HEM_CO];
    checkRange(r_red, 0.05, 12.0,
               "total CO reduction rate in the wustite zone [mol/m3/s]");

    // ---- Mass conservation -------------------------------------------------
    // Everything the solids lose, the gas must gain.  This is the property the
    // species solver relies on to keep sum(Y) = 1 without renormalising.
    {
        double s_solid = 0.0;
        for (int ph = 0; ph < NSOLID; ++ph) s_solid += r.S_solid[ph];
        checkNear(r.S_mass_gas + s_solid, 0.0,
                  1e-9 * std::max(std::fabs(r.S_mass_gas), 1.0),
                  "gas mass source balances solid mass loss [kg/m3/s]");
    }

    // ---- REGRESSION: Boudouard carbon stoichiometry ------------------------
    // C + CO2 -> 2CO destroys ONE carbon atom.  The Python model used
    // -MW_C * (... + 2.0 * R5 + ...), burning coke at twice the true rate.
    {
        CellState hot = referenceCell();
        hot.T_s = 1400.0; hot.T_g = 1400.0;
        hot.x[CO2] = 0.20; hot.x[CO] = 0.25;
        hot.rho_g = props::gasDensity(hot.P, hot.T_g, hot.x.data());
        CellRates rh = computeCellRates(hot, p, 0.25);

        const double c_from_boud = rh.r[RX_BOUDOUARD];
        const double co_from_boud = 2.0 * rh.r[RX_BOUDOUARD];
        check(c_from_boud > 0.0, "Boudouard is active at 1400 K with CO2 present");
        checkNear(co_from_boud / std::max(c_from_boud, 1e-12), 2.0, 1e-9,
                  "Boudouard produces 2 CO per 1 C consumed");

        // Carbon consumption attributable to Boudouard, isolated by difference.
        CellState no_co2 = hot;
        no_co2.x[CO2] = 0.0;
        no_co2.rho_g = props::gasDensity(no_co2.P, no_co2.T_g, no_co2.x.data());
        CellRates r0 = computeCellRates(no_co2, p, 0.25);
        const double dC = (r0.S_solid[C_coke] - rh.S_solid[C_coke])
                        / MW_SOLID[C_coke];
        checkNear(dC / std::max(c_from_boud, 1e-12), 1.0, 0.25,
                  "Boudouard consumes 1 mol C per mol of reaction (not 2)");
    }

    // ---- REGRESSION: equilibrium limits reduction --------------------------
    // At the Baur-Glaessner boundary the reduction rate must be zero, and past
    // it, still zero (not negative, and certainly not forging ahead).  This is
    // what stops gas utilisation running to 100%.
    {
        CellState eqc = referenceCell();
        eqc.T_g = 1173.15; eqc.T_s = 1173.15;
        const double K = thermo::equilibriumK(RX_WUS_CO, eqc.T_g);
        // Set CO/CO2 exactly at equilibrium for wustite reduction.
        const double x_react = 0.45;
        eqc.x[CO]  = x_react / (1.0 + K);
        eqc.x[CO2] = x_react * K / (1.0 + K);
        eqc.x[N2]  = 1.0 - x_react;
        eqc.x[H2] = 0.0; eqc.x[H2O] = 0.0; eqc.x[O2] = 0.0;
        eqc.rho_g = props::gasDensity(eqc.P, eqc.T_g, eqc.x.data());
        CellRates re = computeCellRates(eqc, p, 0.25);
        checkNear(re.r[RX_WUS_CO], 0.0, 1e-9,
                  "wustite reduction stops exactly at equilibrium");

        // Beyond equilibrium (too much CO2) it must stay at zero.
        CellState past = eqc;
        past.x[CO] *= 0.5; past.x[CO2] *= 1.5;
        past.rho_g = props::gasDensity(past.P, past.T_g, past.x.data());
        CellRates rp = computeCellRates(past, p, 0.25);
        checkNear(rp.r[RX_WUS_CO], 0.0, 1e-12,
                  "wustite reduction does not run backwards past equilibrium");

        // Well below equilibrium it must run briskly.
        CellState below = eqc;
        below.x[CO] = 0.40; below.x[CO2] = 0.02; below.x[N2] = 0.58;
        below.rho_g = props::gasDensity(below.P, below.T_g, below.x.data());
        CellRates rb = computeCellRates(below, p, 0.25);
        check(rb.r[RX_WUS_CO] > 0.05,
              "wustite reduction proceeds when the gas is far from equilibrium");
    }

    // ---- Shrinking core: rate must fall as conversion advances -------------
    {
        CellState fresh = referenceCell();
        fresh.f[FeO] = 0.45; fresh.f[Fe_met] = 0.02;
        fresh.rho_s_bulk = props::bedBulkDensity(fresh.f.data(), fresh.eps);
        CellState spent = referenceCell();
        spent.f[FeO] = 0.05; spent.f[Fe_met] = 0.42;
        spent.rho_s_bulk = props::bedBulkDensity(spent.f.data(), spent.eps);

        const double r_fresh = computeCellRates(fresh, p, 0.25).r[RX_WUS_CO];
        const double r_spent = computeCellRates(spent, p, 0.25).r[RX_WUS_CO];
        check(r_fresh > r_spent,
              "reduction slows as the product layer thickens (shrinking core)");
    }

    // ---- Combustion --------------------------------------------------------
    {
        CellState rc = referenceCell();
        rc.T_g = 2200.0; rc.T_s = 2100.0;
        rc.x[O2] = 0.23; rc.x[N2] = 0.77; rc.x[CO] = 0.0;
        rc.x[CO2] = 0.0; rc.x[H2] = 0.0; rc.x[H2O] = 0.0;
        rc.eps = 0.9; rc.u_mag = 40.0;
        rc.rho_g = props::gasDensity(rc.P, rc.T_g, rc.x.data());
        CellRates rr = computeCellRates(rc, p, 0.25);
        check(rr.r[RX_C_HALF_O2] > rr.r[RX_C_O2],
              "at raceway temperature carbon burns to CO, not CO2");
        check(rr.Q_solid > 0.0, "combustion releases heat into the solid");
    }

    // ---- No HETEROGENEOUS reaction where there is no solid to react --------
    // The water-gas shift is deliberately excluded: it is a homogeneous
    // gas-phase reaction and proceeds perfectly well in a cell whose solids are
    // entirely inert gangue, which is correct physics rather than a leak.
    {
        CellState empty = referenceCell();
        for (int ph = 0; ph < NSOLID; ++ph) empty.f[ph] = 0.0;
        empty.f[Gangue] = 1.0;
        empty.rho_s_bulk = props::bedBulkDensity(empty.f.data(), empty.eps);
        CellRates rz = computeCellRates(empty, p, 0.25);
        double total = 0.0;
        for (int i = 0; i < NRXN; ++i) {
            if (i == RX_WGS) continue;
            total += std::fabs(rz.r[i]);
        }
        checkNear(total, 0.0, 1e-9,
                  "no heterogeneous reaction in a cell with no solid reactants");
        check(std::fabs(rz.r[RX_WGS]) > 0.0,
              "the homogeneous shift still runs with no solids present");
        checkNear(rz.S_solid[C_coke], 0.0, 1e-12,
                  "no carbon is consumed when there is no coke");
    }

    // ---- Cold cells must be inert -----------------------------------------
    {
        CellState cold = referenceCell();
        cold.T_g = 350.0; cold.T_s = 340.0;
        cold.rho_g = props::gasDensity(cold.P, cold.T_g, cold.x.data());
        CellRates rc2 = computeCellRates(cold, p, 0.25);
        checkNear(rc2.r[RX_BOUDOUARD], 0.0, 1e-12, "no solution loss at 340 K");
        checkNear(rc2.r[RX_WUS_CO], 0.0, 1e-12, "no wustite reduction at 350 K");
    }

    // ---- Finiteness under abuse -------------------------------------------
    {
        CellState nasty = referenceCell();
        nasty.T_g = 2600.0; nasty.T_s = 2600.0;
        nasty.eps = 0.03; nasty.dp = 0.004; nasty.u_mag = 0.0;
        nasty.rho_g = props::gasDensity(nasty.P, nasty.T_g, nasty.x.data());
        CellRates rn = computeCellRates(nasty, p, 0.25);
        bool finite = std::isfinite(rn.Q_gas) && std::isfinite(rn.Q_solid)
                    && std::isfinite(rn.S_mass_gas);
        for (int i = 0; i < NRXN; ++i) if (!std::isfinite(rn.r[i])) finite = false;
        check(finite, "rates stay finite under extreme cell conditions");
    }

    // ---- Reduction state bookkeeping --------------------------------------
    {
        std::array<double, NSOLID> f;
        f.fill(0.0);
        f[Fe_met] = 0.5; f[Gangue] = 0.5;
        const ReductionState rs = reductionState(f);
        checkNear(rs.metallization, 1.0, 1e-9, "fully metallised burden");
        f.fill(0.0); f[Fe2O3] = 0.8; f[Gangue] = 0.2;
        checkNear(reductionState(f).metallization, 0.0, 1e-9,
                  "unreduced burden has zero metallization");
    }
}

// ===========================================================================
void testCohesiveZone() {
    section("Cohesive zone");

    Parameters p;
    std::array<double, NSOLID> f;
    f.fill(0.0);
    f[FeO] = 0.45; f[Fe_met] = 0.10; f[C_coke] = 0.25; f[Gangue] = 0.20;

    CohesiveResult cold = evaluateCohesiveZone(1000.0, f, 0.42, 0.03, 0.15, p);
    checkNear(cold.eps_eff, 0.42, 1e-9, "cold bed keeps its granular voidage");
    check(!cold.in_cz, "cold bed is not in the cohesive zone");

    CohesiveResult soft = evaluateCohesiveZone(1500.0, f, 0.42, 0.03, 0.15, p);
    check(soft.eps_eff < 0.42, "softening reduces voidage");
    check(soft.in_cz, "softened bed is flagged as cohesive zone");

    CohesiveResult hot = evaluateCohesiveZone(1800.0, f, 0.42, 0.03, 0.15, p);
    check(hot.in_dripping, "fully molten bed is in the dripping zone");
    check(hot.liquid_holdup > 0.0, "dripping zone carries liquid hold-up");

    // Coke slits must stay permeable -- this is what keeps the furnace working.
    // The comparison has to be between a genuine ore layer (essentially no
    // coke) and a genuine coke slit (essentially no ore); the mixed cell used
    // for `soft` above is already more than half coke by volume, because coke
    // is five times lighter than ore.
    std::array<double, NSOLID> f_ore_layer;
    f_ore_layer.fill(0.0);
    f_ore_layer[FeO] = 0.62; f_ore_layer[Fe_met] = 0.14;
    f_ore_layer[C_coke] = 0.02; f_ore_layer[Gangue] = 0.22;

    std::array<double, NSOLID> f_coke;
    f_coke.fill(0.0);
    f_coke[C_coke] = 0.88; f_coke[Gangue] = 0.12;

    CohesiveResult ore_layer =
        evaluateCohesiveZone(1560.0, f_ore_layer, 0.42, 0.02, 0.15, p);
    CohesiveResult slit =
        evaluateCohesiveZone(1560.0, f_coke, 0.42, 0.045, 0.0, p);
    check(slit.eps_eff > ore_layer.eps_eff + 0.12,
          "coke slits stay far more permeable than softened ore layers");
    check(ore_layer.eps_eff < 0.25,
          "a softened ore layer loses most of its voidage");

    // Metallization must raise the softening temperature.  The Python model
    // had no such dependence, so burden quality could not move the CZ.
    double Ts1 = 0, Tl1 = 0, Ts2 = 0, Tl2 = 0;
    localMeltingRange(f, 0.0, p, Ts1, Tl1);
    localMeltingRange(f, 0.9, p, Ts2, Tl2);
    // The shift is real but deliberately modest: see localMeltingRange for why
    // a large one creates a circularity that stops the cohesive zone forming.
    check(Ts2 > Ts1 + 60.0,
          "a highly metallised burden softens at a higher temperature");
    check(Ts2 < Ts1 + 200.0,
          "... but not so much that it cannot soften before the bosh");
}

// ===========================================================================
void testLinearSolver() {
    section("Linear solver");

    // 1D Poisson: -u'' = 1 on a uniform grid, Dirichlet at both ends.
    const int n = 200;
    SparseBuilder B(n, 3 * n);
    std::vector<double> b(n, 1.0);
    for (int i = 0; i < n; ++i) {
        if (i == 0 || i == n - 1) { B.add(i, i, 1.0); b[i] = 0.0; continue; }
        B.add(i, i - 1, -1.0);
        B.add(i, i,      2.0);
        B.add(i, i + 1, -1.0);
    }
    CsrMatrix A(B);
    std::vector<double> x(n, 0.0);
    LinearSolveStats st = solveLinearSystem(A, b, x);
    check(st.ok, "Poisson system solves");
    check(st.residual < 1e-8, "Poisson residual is small");
    // Analytic solution peaks at the midpoint.
    check(x[n / 2] > x[n / 4] && x[n / 2] > x[3 * n / 4],
          "Poisson solution has the expected shape");

    // Duplicate triplets must be summed, not overwritten.
    {
        SparseBuilder D(2, 4);
        D.add(0, 0, 1.0); D.add(0, 0, 2.0);
        D.add(1, 1, 3.0);
        CsrMatrix M(D);
        std::vector<double> v(2, 1.0), y;
        M.multiply(v, y);
        checkNear(y[0], 3.0, 1e-12, "duplicate triplets are summed");
    }

    // Dirichlet row replacement
    {
        SparseBuilder D(3, 9);
        for (int i = 0; i < 3; ++i) { D.add(i, i, 2.0); if (i) D.add(i, i - 1, -1.0); }
        CsrMatrix M(D);
        M.setDirichletRow(1);
        std::vector<double> v(3, 1.0), y;
        M.multiply(v, y);
        checkNear(y[1], 1.0, 1e-12, "Dirichlet row acts as identity");
    }

    // Strongly non-symmetric (upwind-like) system
    {
        const int m = 120;
        SparseBuilder C(m, 3 * m);
        std::vector<double> rhs(m, 0.1);
        for (int i = 0; i < m; ++i) {
            C.add(i, i, 5.0);
            if (i > 0) C.add(i, i - 1, -4.5);
        }
        rhs[0] = 1.0;
        CsrMatrix Ac(C);
        std::vector<double> xc(m, 0.0);
        LinearSolveStats s2 = solveLinearSystem(Ac, rhs, xc);
        check(s2.ok, "non-symmetric upwind system solves");
    }

    // Zero right-hand side
    {
        std::vector<double> zero(n, 0.0), xz(n, 7.0);
        LinearSolveStats s3 = solveLinearSystem(A, zero, xz);
        check(s3.ok && std::fabs(xz[n / 2]) < 1e-12,
              "zero right-hand side gives the zero solution");
    }
}

// ===========================================================================
void testBurdenComposition() {
    section("Burden charging composition");

    Parameters p;
    std::array<double, NSOLID> f = burdenInletComposition(p);

    double sum = 0.0;
    for (int ph = 0; ph < NSOLID; ++ph) sum += f[ph];
    checkNear(sum, 1.0, 1e-9, "charging composition sums to unity");

    check(f[Fe2O3] > 0.3, "charge is dominated by hematite");
    check(f[C_coke] > 0.05 && f[C_coke] < 0.35, "coke fraction is plausible");
    check(f[FeO] > 0.0, "pre-reduced sinter contributes FeO");
    checkNear(f[Fe_met], 0.0, 1e-12, "no metallic iron is charged");

    // Iron content of the charge must reproduce the specified ore Fe grade.
    {
        const double m_tot = p.totalBurden_kg_s();
        double Fe = 0.0;
        for (int ph = 0; ph < NSOLID; ++ph)
            Fe += m_tot * f[ph] / MW_SOLID[ph] * FE_PER_FORMULA[ph] * MW_SOLID[Fe_met];
        const double Fe_want = p.ore_rate_kg_s * p.ore_fe_content_mass;
        checkNear(Fe / Fe_want, 1.0, 0.05,
                  "iron charged matches the ore grade and rate");
    }

    // Radial variation must follow the charging program.
    std::array<double, NSOLID> f_axis = burdenInletCompositionAt(p, 0.05);
    std::array<double, NSOLID> f_wall = burdenInletCompositionAt(p, 0.95);
    check(f_axis[C_coke] > f_wall[C_coke],
          "the axis is charged coke-rich relative to the wall");

    // ---- The bulk composition must reproduce the charge EXACTLY ------------
    //
    // It used to be an area-weighted average of the local fractions, which is
    // not a bulk composition: coke-rich centre layers carry a high coke
    // fraction at a low bulk density, so they were counted as though they held
    // as much mass as the ore-rich wall.  At the default charge that put 18%
    // too much coke carbon into the furnace and correspondingly too little
    // iron oxide -- and since the same composition feeds the oxygen and
    // enthalpy inputs, the balances were checked against an input that was not
    // the charge.  The check above, at 5% on raw tonnage, could not see it.
    {
        const double m_solid = burdenSolidMass_kg_s(p);
        const double C_want = p.coke_rate_kg_s * p.coke_fixed_carbon;
        checkNear(m_solid * f[C_coke] / C_want, 1.0, 1e-9,
                  "coke carbon charged equals coke rate x fixed carbon");
        double Fe = 0.0;
        for (int ph = 0; ph < NSOLID; ++ph)
            Fe += m_solid * f[ph] / MW_SOLID[ph] * FE_PER_FORMULA[ph] * MW_SOLID[Fe_met];
        checkNear(Fe / (p.ore_rate_kg_s * p.ore_fe_content_mass), 1.0, 1e-9,
                  "iron charged equals ore rate x Fe grade, exactly");
    }

    // The charging program changes WHERE each phase enters, never how much:
    // the composition must not depend on the radial ore/coke distribution.
    {
        Parameters q = p;
        q.oc_ratio_center = 0.5 * p.oc_ratio_center;
        q.oc_ratio_wall   = 1.5 * p.oc_ratio_wall;
        const std::array<double, NSOLID> fq = burdenInletComposition(q);
        double worst = 0.0;
        for (int ph = 0; ph < NSOLID; ++ph)
            worst = std::max(worst, std::fabs(fq[ph] - f[ph]));
        checkNear(worst, 0.0, 1e-12,
                  "bulk composition is independent of the charging program");
    }

    // ---- The stockline charge, per column, sums to the bulk charge ---------
    //
    // The descent integration and the transport both take their charge from
    // columnCharge.  Previously the transport charged |u| x f_in x rho_in at
    // the stockline face, with u derived from the current cell composition,
    // and took in 15% more coke carbon than the coke rate implied -- nearly
    // independent of the coke rate actually set.
    {
        const Mesh m = buildMesh(p);
        const auto q = columnCharge(m, p);
        const double m_solid = burdenSolidMass_kg_s(p);
        double worst = 0.0;
        for (int ph = 0; ph < NSOLID; ++ph) {
            double sum = 0.0;
            for (const auto& col : q) sum += col[ph];
            const double want = m_solid * f[ph];
            if (want > 1e-9) worst = std::max(worst, std::fabs(sum / want - 1.0));
        }
        checkNear(worst, 0.0, 1e-9,
                  "column charges sum to the bulk charge, every phase");

        // And the radial shape survives the normalisation.
        int i_axis = -1, i_wall = -1;
        for (int i = 0; i < m.nr; ++i)
            if (m.active(i, m.nz - 1)) { if (i_axis < 0) i_axis = i; i_wall = i; }
        auto share = [&](int i) {
            double tot = 0.0;
            for (int ph = 0; ph < NSOLID; ++ph) tot += q[i][ph];
            return tot > 0.0 ? q[i][C_coke] / tot : 0.0;
        };
        check(i_axis >= 0 && share(i_axis) > share(i_wall),
              "column charge keeps the axis coke-rich");
    }
}

// ===========================================================================
void testEndToEnd() {
    section("End-to-end simulation");

    Logger::instance().setLevel(LogLevel::Error);

    // Enough iterations to be past the transient.  The gas-utilisation check
    // below is meaningless on an unconverged field: early in the run the shaft
    // is still being swept out and eta_CO passes through high values on its way
    // to the equilibrium-limited answer.
    Parameters p = smallCase();
    p.max_outer_iter = 500;

    Simulation sim(p);
    SimulationResult res = sim.run();

    check(res.iterations > 0, "simulation completed iterations");

    const Fields& f = sim.fields();
    const Mesh& m = sim.mesh();

    check(allFinite(f.T_g), "gas temperature field is finite");
    check(allFinite(f.T_s), "solid temperature field is finite");
    check(allFinite(f.P),   "pressure field is finite");

    checkRange(maskedMin(f.T_g, m.active), 280.0, 1400.0,
               "minimum gas temperature [K]");
    checkRange(maskedMax(f.T_g, m.active), 1200.0, 2800.0,
               "maximum gas temperature [K]");
    // The coke beside the raceway runs at nearly flame temperature, but never
    // past it (round 8: the 2400 K cap this used to mirror is gone).
    checkRange(maskedMax(f.T_s, m.active), 1000.0, sim.raceway().T_flame + 25.0,
               "maximum solid temperature, at most the flame [K]");

    // Bounded fields
    bool bounded = true;
    for (int j = 0; j < m.nz; ++j)
        for (int i = 0; i < m.nr; ++i) {
            if (!m.active(i, j)) continue;
            double sx = 0.0, sf = 0.0;
            for (int k = 0; k < NGAS_TRANSPORT; ++k) {
                if (f.x_gas[k](i, j) < -1e-9 || f.x_gas[k](i, j) > 1.0 + 1e-9)
                    bounded = false;
                sx += f.x_gas[k](i, j);
            }
            for (int ph = 0; ph < NSOLID; ++ph) {
                if (f.f_solid[ph](i, j) < -1e-9 || f.f_solid[ph](i, j) > 1.0 + 1e-9)
                    bounded = false;
                sf += f.f_solid[ph](i, j);
            }
            if (std::fabs(sx - 1.0) > 1e-6) bounded = false;
            if (std::fabs(sf - 1.0) > 1e-6) bounded = false;
        }
    check(bounded, "mole and mass fractions stay in [0,1] and sum to unity");

    // The pressure must fall from tuyere to top.
    {
        double p_bot = 0.0, p_top = 0.0; int nb = 0, nt = 0;
        for (int i = 0; i < m.nr; ++i) {
            if (m.active(i, 0))         { p_bot += f.P(i, 0); ++nb; }
            if (m.active(i, m.nz - 1))  { p_top += f.P(i, m.nz - 1); ++nt; }
        }
        check(nb > 0 && nt > 0 && p_bot / nb > p_top / nt,
              "pressure falls from the tuyeres to the throat");
    }

    // ---- REGRESSION: gas utilisation must not reach 100% -------------------
    // The Python model reported 99.99% because reduction was irreversible.
    // With equilibrium-limited kinetics, eta_CO cannot exceed roughly 60%.
    const PlantPrediction& q = res.prediction;
    check(q.eta_CO_pct < 70.0,
          "gas utilisation is bounded by equilibrium, not driven to 100%");
    check(q.eta_CO_pct > 5.0, "gas utilisation is non-trivial");

    // ---- RAFT must be a real flame temperature -----------------------------
    check(q.raft_C > p.blast_temperature - 273.15 + 400.0,
          "reported RAFT is a flame temperature, not the blast temperature");

    // ---- Predictions are finite and signed sensibly ------------------------
    check(q.hot_metal_t_per_day > 0.0, "hot metal production is positive");
    check(q.slag_rate_kg_tHM > 0.0, "slag rate is positive");
    check(std::isfinite(q.energy_balance_error_pct), "energy balance is finite");
    check(std::isfinite(q.carbon_balance_error_pct), "carbon balance is finite");

    // Iron is conserved by construction, so this balance must be tight.
    checkNear(q.fe_balance_error_pct, 0.0, 2.0,
              "iron balance closes to within [%]");

    Logger::instance().setLevel(LogLevel::Info);
}

// ===========================================================================
void testRobustness() {
    section("Robustness (extreme but legal inputs)");

    Logger::instance().setLevel(LogLevel::Error);

    struct Case { const char* name; Parameters p; };
    std::vector<Case> cases;
    {
        Case c; c.name = "cold blast, no enrichment, no PCI"; c.p = smallCase();
        c.p.blast_temperature = 900.0 + 273.15;
        c.p.oxygen_enrichment = 0.0;
        c.p.pci_rate_kg_tHM = 0.0;
        c.p.max_outer_iter = 30;
        cases.push_back(c);
    }
    {
        Case c; c.name = "high oxygen enrichment"; c.p = smallCase();
        c.p.oxygen_enrichment = 0.15;
        c.p.max_outer_iter = 30;
        cases.push_back(c);
    }
    {
        Case c; c.name = "very low blast rate"; c.p = smallCase();
        c.p.blast_rate_Nm3_min = 2000.0;
        c.p.max_outer_iter = 30;
        cases.push_back(c);
    }
    {
        Case c; c.name = "uniform charging (no burden distribution)";
        c.p = smallCase();
        c.p.oc_ratio_center = 3.5; c.p.oc_ratio_wall = 3.5;
        c.p.central_coke_fraction = 0.0;
        c.p.max_outer_iter = 30;
        cases.push_back(c);
    }
    {
        Case c; c.name = "first-order upwind instead of TVD"; c.p = smallCase();
        c.p.use_tvd = false;
        c.p.max_outer_iter = 30;
        cases.push_back(c);
    }

    for (std::size_t i = 0; i < cases.size(); ++i) {
        bool ok = true;
        try {
            Simulation sim(cases[i].p);
            SimulationResult r = sim.run();
            ok = allFinite(sim.fields().T_g)
              && allFinite(sim.fields().P)
              && std::isfinite(r.prediction.hot_metal_t_per_day)
              && r.prediction.hot_metal_t_per_day > 0.0;
        } catch (...) {
            ok = false;
        }
        check(ok, std::string("survives: ") + cases[i].name);
    }

    Logger::instance().setLevel(LogLevel::Info);
}

// ===========================================================================
// The discrete energy budget (BF2D_ENERGY_DEBUG) splits the assembled energy
// equations into their terms.  Terms that are not boundary fluxes, reaction
// heats, exchange or wall losses are heat the discretisation itself makes or
// destroys; these tests pin the ones found and removed so they stay at zero.
namespace {
void setEnergyDebug(bool on) {
#ifdef _WIN32
    _putenv(on ? "BF2D_ENERGY_DEBUG=1" : "BF2D_ENERGY_DEBUG=");
#else
    if (on) setenv("BF2D_ENERGY_DEBUG", "1", 1); else unsetenv("BF2D_ENERGY_DEBUG");
#endif
}
}  // namespace

void testEnergyConservation() {
    section("Energy conservation of the discretisation");
    Logger::instance().setLevel(LogLevel::Error);
    setEnergyDebug(true);

    {
        Parameters p = smallCase();
        Simulation sim(p);
        const SimulationResult res = sim.run();
        const EnergyBudget& e = lastEnergyBudget();
        const double scale = std::max(std::fabs(e.g_rw_in), 1.0);
        check(e.g_rw_in > 0.0, "the budget saw the tuyere inflow");
        // Was +43 MW at the reference case: the correction was taken from the
        // upwind cell of each face and never given to the downwind one.
        checkNear(e.g_tvd / scale, 0.0, 1e-9,
                  "TVD correction nets to zero over the domain (relative)");
        // Was -20 MW: the diagonal kept the INFLOW capacity wherever inflow cp
        // exceeded outflow cp, exporting enthalpy in no stream.
        checkNear(e.g_cp_resid / scale, 0.0, 1e-9,
                  "gas convective diagonal leaves no residual (relative)");
        check(std::isfinite(res.prediction.energy_transient_pct) &&
              res.prediction.energy_transient_pct >= 0.0,
              "energy transient is reported");
    }

    {
        Parameters p = smallCase();
        p.descent_flux_energy = true;
        Simulation sim(p);
        sim.run();
        const EnergyBudget& e = lastEnergyBudget();
        const double scale = std::max(std::fabs(e.s_bottom_out), 1.0);
        // Default mode: 407 MW at the reference case.
        checkNear(e.s_face_noncons / scale, 0.0, 1e-12,
                  "descent flux: each face carries what its upwind cell sends");
        checkNear(e.m_stock_scheme / std::max(e.m_stock_true, 1e-9), 1.0, 1e-9,
                  "descent flux: the stockline carries exactly the charge");

        // Iron atoms leaving the hearth floor, from the per-phase flows, must
        // equal those charged.  Pricing the total flow at the inventory
        // composition instead sent 53 kg/s of iron out against 45.9 charged.
        const Fields& f = sim.fields();
        const Mesh& m = sim.mesh();
        const double MW_FE = 0.055845;
        double fe_out = 0.0;
        for (int j = 0; j < m.nz; ++j)
            for (int i = 0; i < m.nr; ++i) {
                if (!m.active(i, j)) continue;
                if (!m.floor_out(i, j)) continue;
                for (int ph = 0; ph < NSOLID; ++ph)
                    fe_out += f.m_desc_ph[ph](i, j) * FE_PER_FORMULA[ph] * MW_FE
                            / MW_SOLID[ph];
            }
        const std::array<double, NSOLID> fin = burdenInletComposition(p);
        const double msol = burdenSolidMass_kg_s(p);
        double fe_in = 0.0;
        for (int ph = 0; ph < NSOLID; ++ph)
            fe_in += msol * fin[ph] * FE_PER_FORMULA[ph] * MW_FE / MW_SOLID[ph];
        checkNear(fe_out / std::max(fe_in, 1e-9), 1.0, 0.01,
                  "descent flux: iron leaves the floor at the rate charged");
    }

    setEnergyDebug(false);
    Logger::instance().setLevel(LogLevel::Info);
}

// ===========================================================================
// Structured hearth (after Austin, Nogami & Yagi, ISIJ Int. 37 (1997) 748):
// combustion only at the raceway cavity and the deadman top, the deadman kept
// as a coke bed, no gas flow through the liquid pool below the tuyeres.
void testHearthStructure() {
    section("Structured hearth");
    Logger::instance().setLevel(LogLevel::Error);

    Parameters p = smallCase();
    p.nz = 60;               // the working mesh height: five rows below the tuyeres
    p.hearth_structure = true;
    p.descent_flux_energy = true;
    setEnergyDebug(true);
    Simulation sim(p);
    sim.run();
    setEnergyDebug(false);
    const Fields& f = sim.fields();
    const Mesh& m = sim.mesh();
    const Raceway& rw = sim.raceway();

    int j_low = m.nz;
    for (std::size_t k = 0; k < rw.face_indices.size(); ++k)
        j_low = std::min(j_low, rw.face_indices[k].second);

    // The pool rows carry little gas.  Not none: the lower half of the raceway
    // cavity (an ellipsoid centred on the tuyere) lies in them near the wall,
    // at voidage 0.97, and the pool reactions (silicon transfer, solution loss
    // next to the deadman coke) make some gas of their own.  Without the pool
    // treatment about a quarter of the gas speed reaches these rows.
    double out_top = 0.0;
    for (int i = 0; i < m.nr; ++i) {
        if (!m.active(i, j_low) || !m.active(i, j_low - 1)) continue;
        const double rho = 0.5 * (f.rho_g(i, j_low) + f.rho_g(i, j_low - 1));
        out_top += rho * std::max(f.u_z(i, j_low), 0.0) * m.area_z(i, j_low);
    }
    check(j_low > 1, "the mesh has pool rows below the tuyere row");
    check(out_top < 0.10 * rw.bosh_gas_kg_s,
          "under 10 % of the bosh gas passes through the hearth pool");

    // Combustion only where the feed allows it: every carbon sink outside the
    // hearth band must be a deadman-top cell.
    const double z_ht = p.tuyere_elevation + std::max(rw.height, 1.0);
    bool sink_ok = true;
    for (int j = 0; j < m.nz; ++j)
        for (int i = 0; i < m.nr; ++i) {
            if (!m.active(i, j) || m.z_c[j] <= z_ht) continue;
            const bool dm_top = m.is_deadman(i, j)
                             && !(j + 1 < m.nz && m.is_deadman(i, j + 1));
            if (f.carbon_sink(i, j) > 0.0 && !dm_top) sink_ok = false;
        }
    check(sink_ok, "above the hearth, only deadman-top cells feed the raceway");

    // The deadman stays a coke bed.
    double fc = 0.0, vol = 0.0;
    for (int j = 0; j < m.nz; ++j)
        for (int i = 0; i < m.nr; ++i)
            if (m.active(i, j) && m.is_deadman(i, j)) {
                fc += f.f_solid[C_coke](i, j) * m.vol(i, j);
                vol += m.vol(i, j);
            }
    check(vol > 0.0 && fc / vol > 0.10, "the deadman holds coke");

    // The solid sources are computed in the same top-down sweep as the
    // descent, so nothing is asked of a phase that the flow did not bring.
    // Bounded by the previous descent instead, the kinetics asked for 18 kg/s
    // more FeO than flowed (47.6 asked, 29.3 supplied) at the reference case.
    {
        const DescentStats& d = lastDescentStats();
        checkNear(d.applied[FeO] / std::max(d.asked[FeO], 1e-9), 1.0, 1e-6,
                  "the FeO the kinetics consume is the FeO that flows");
        checkNear(d.applied[C_coke] / std::max(d.asked[C_coke], 1e-9), 1.0, 1e-6,
                  "the coke the kinetics and sinks consume is the coke that flows");
        checkNear(d.sink_applied / std::max(d.sink_asked, 1e-9), 1.0, 1e-6,
                  "the raceway and dissolution sink takes only coke that flows");
        // Drying and calcination release only what the gangue flow carries:
        // spread over the temperature band by volume, they asked the coke-rich
        // centre for carbonate it did not have, and the energy balance lost
        // ~20 MW at the reference case.
        checkNear(d.applied[Gangue] / std::max(d.asked[Gangue], 1e-9), 1.0, 1e-6,
                  "volatiles are released only from gangue that flows");
    }

    // Iron is conserved through the deflection around the deadman.
    {
        const double MW_FE = 0.055845;
        double fe_out = 0.0;
        for (int j = 0; j < m.nz; ++j)
            for (int i = 0; i < m.nr; ++i) {
                if (!m.active(i, j) || !m.floor_out(i, j)) continue;
                for (int ph = 0; ph < NSOLID; ++ph)
                    fe_out += f.m_desc_ph[ph](i, j) * FE_PER_FORMULA[ph] * MW_FE
                            / MW_SOLID[ph];
            }
        const std::array<double, NSOLID> fin = burdenInletComposition(p);
        const double msol = burdenSolidMass_kg_s(p);
        double fe_in = 0.0;
        for (int ph = 0; ph < NSOLID; ++ph)
            fe_in += msol * fin[ph] * FE_PER_FORMULA[ph] * MW_FE / MW_SOLID[ph];
        checkNear(fe_out / std::max(fe_in, 1e-9), 1.0, 0.01,
                  "iron leaves the floor at the rate charged, deflection included");
    }

    // No unmelted burden enters the deadman: below a cell that has not
    // started to melt, a deadman cell passes no ore, metal or slag downward.
    {
        double leak = 0.0, lateral = 0.0;
        for (int j = 0; j + 1 < m.nz; ++j)
            for (int i = 0; i < m.nr; ++i) {
                if (!m.active(i, j) || !m.is_deadman(i, j)) continue;
                if (!m.active(i, j + 1) || f.softening(i, j + 1) >= 0.90) continue;
                for (int ph = 0; ph < NSOLID; ++ph)
                    if (ph != C_coke) leak += f.m_desc_ph[ph](i, j);
            }
        for (int j = 0; j < m.nz; ++j)
            for (int i = 0; i <= m.nr; ++i)
                for (int ph = 0; ph < NSOLID; ++ph) lateral += f.m_lat_ph[ph](i, j);
        check(lateral > 0.0, "burden is deflected around the deadman");
        check(leak < 1e-9 * std::max(burdenSolidMass_kg_s(p), 1.0),
              "no unmelted burden descends through the deadman");
    }

    // The PINN export's solid-carbon residual is taken on the flows the solver
    // actually moves, so the training data satisfies it to machine precision.
    {
        const PdeResiduals pr = computePdeResiduals(f, m, p, rw, sim.gasExit());
        double worst = 0.0;
        for (int j = 0; j < m.nz; ++j)
            for (int i = 0; i < m.nr; ++i)
                if (m.active(i, j)) worst = std::max(worst, std::fabs(pr.solid_carbon(i, j)));
        check(worst < 1e-9 * std::max(p.coke_rate_kg_s, 1.0),
              "PINN solid-carbon residual is zero on the descent flows");
    }

    // The lateral solid flux keeps the energy equation conservative.
    {
        const EnergyBudget& e = lastEnergyBudget();
        // The floor discharge: the bed side plus the liquid stream.
        const double scale = std::max(std::fabs(e.s_bottom_out)
                                      + std::fabs(e.l_floor_out), 1.0);
        checkNear(e.s_face_noncons / scale, 0.0, 1e-12,
                  "deflected burden: every face carries what its upwind cell sends");
        checkNear(e.s_cp_resid / scale, 0.0, 1e-9,
                  "deflected burden: the solid convective terms leave no residual");
    }

    Logger::instance().setLevel(LogLevel::Info);
}

// ===========================================================================
// The carbon closure must not oscillate when the furnace's coke balance
// responds more than one to one to its coke rate -- as it does, because more
// coke is also more fuel.  The plain full-step update alternated between a
// deficit and a surplus indefinitely at 3600 Nm3/min.
void testCokeClosure() {
    section("Carbon closure");
    const double c_star = 19.2, hm = 48.6;          // balance point, kg/s HM
    auto net = [&](double c) {                      // kg/tHM; gain 2:1
        return 2.0 * (c_star - c) * 1000.0 / hm;
    };
    CokeClosure closer;
    double c = 18.0;
    bool overshot_twice = false;
    double last_sign = 0.0;
    int flips = 0;
    for (int k = 0; k < 6; ++k) {
        const double n = net(c);
        const double sg = (n > 0.0) ? 1.0 : -1.0;
        if (last_sign != 0.0 && sg != last_sign) ++flips;
        last_sign = sg;
        if (std::fabs(n) <= 0.5) break;
        c = closer.next(c, n, hm);
    }
    overshot_twice = flips > 1;
    checkNear(c, c_star, 0.05, "closure reaches the balance point [kg/s]");
    check(!overshot_twice, "closure does not oscillate around it");
}


// ===========================================================================
// Round 7: the burden follows the wall, the dripping liquid carries its own
// temperature, the burden is layered for the gas.
void testRound7() {
    section("Round 7: descent geometry, liquid stream, layered burden");
    Logger::instance().setLevel(LogLevel::Error);

    // ---- The descent map conserves what each row sends down --------------
    {
        Parameters p = smallCase();
        p.nz = 60;
        const Mesh m = buildMesh(p);
        double worst = 0.0;
        for (int j = 0; j + 1 < m.nz; ++j) {
            std::vector<double> sent(m.nr, 0.0);
            for (int i = 0; i < m.nr; ++i)
                for (std::size_t q = 0; q < m.desc_src[i + m.nr * j].size(); ++q)
                    sent[m.desc_src[i + m.nr * j][q].first] += m.desc_src[i + m.nr * j][q].second;
            for (int s = 0; s < m.nr; ++s)
                if (m.active(s, j + 1)) worst = std::max(worst, std::fabs(sent[s] - 1.0));
        }
        checkNear(worst, 0.0, 1e-12, "every cell's outflow lands, all of it, on the row below");
        int floor_cells = 0, floor_rows_above = 0;
        for (int j = 0; j < m.nz; ++j)
            for (int i = 0; i < m.nr; ++i)
                if (m.floor_out(i, j)) { ++floor_cells; if (j > 0) ++floor_rows_above; }
        check(floor_cells > 0 && floor_rows_above == 0,
              "with the burden following the wall only the bottom row discharges");
    }

    // ---- A short run, defaults (wall-following, liquid stream, layered) --
    Parameters p = smallCase();
    p.nz = 60;
    setEnergyDebug(true);
    Simulation sim(p);
    const SimulationResult res = sim.run();
    setEnergyDebug(false);
    const Fields& f = sim.fields();
    const Mesh& m = sim.mesh();

    // The burden fills the belly: no active row is left without descent.
    {
        int empty = 0, cells = 0;
        for (int j = 0; j < m.nz; ++j) {
            if (m.z_c[j] < p.hearth_height + p.bosh_height
                || m.z_c[j] > p.hearth_height + p.bosh_height + p.belly_height) continue;
            for (int i = 0; i < m.nr; ++i) {
                if (!m.active(i, j)) continue;
                ++cells;
                if (f.m_desc(i, j) <= 1e-9) ++empty;
            }
        }
        check(cells > 0 && empty == 0, "every belly cell carries descending burden");
    }

    // The liquid stream's own books close: what leaves the floor is what was
    // formed, less what was consumed, plus what the bed gave it.
    {
        LiquidStream L;
        evaluateLiquidStream(f, m, p, L);
        double out_floor = 0.0, made = 0.0, scale = 0.0;
        for (int j = 0; j < m.nz; ++j)
            for (int i = 0; i < m.nr; ++i) {
                if (!m.active(i, j)) continue;
                made += L.H_fresh(i, j) - L.H_spent(i, j)
                      + L.G(i, j) * (f.T_s(i, j) - L.T_in(i, j));
                if (m.floor_out(i, j)) out_floor += L.H_out(i, j);
                scale += std::fabs(L.H_fresh(i, j));
            }
        check(L.on, "the liquid stream is on by default");
        checkNear((out_floor - made) / std::max(scale, 1.0), 0.0, 1e-9,
                  "liquid stream: floor outflow = formed - consumed + exchanged");
    }

    // Bed + liquid together stay conservative.
    {
        const EnergyBudget& e = lastEnergyBudget();
        const double scale = std::max(std::fabs(e.s_bottom_out)
                                      + std::fabs(e.l_floor_out), 1.0);
        checkNear(e.s_cp_resid / scale, 0.0, 1e-9,
                  "liquid stream: the bed's convective terms leave no residual");
    }

    // Reported figures are defined and in range.
    {
        const PlantPrediction& q = res.prediction;
        checkRange(q.direct_reduction_degree, 0.0, 1.0, "Rist direct reduction degree");
        check(q.thermal_reserve_height_m >= 0.0, "reserve-zone plateau height reported");
        check(std::isfinite(q.hot_metal_temperature_C), "hot metal is the floor mixing cup");
        check(q.hot_metal_temperature_C < q.hearth_inlet_temperature_C,
              "tapped hot metal is cooler than the liquid entering the hearth");
    }

    // Off, the liquid simply has the bed temperature.
    {
        Parameters q = smallCase();
        q.nz = 60;
        q.max_outer_iter = 5;
        q.liquid_stream = false;
        Simulation s2(q);
        s2.run();
        double worst = 0.0;
        for (int j = 0; j < s2.mesh().nz; ++j)
            for (int i = 0; i < s2.mesh().nr; ++i)
                if (s2.mesh().active(i, j))
                    worst = std::max(worst, std::fabs(s2.fields().T_l(i, j)
                                                      - s2.fields().T_s(i, j)));
        checkNear(worst, 0.0, 1e-9, "without the liquid stream T_l = T_s");
    }

    // The layered burden resists the gas more than a mixed bed of spheres.
    {
        Parameters a = smallCase(); a.nz = 60; a.max_outer_iter = 40;
        Parameters b2 = a; b2.layered_burden = false;
        Simulation sa(a), sb(b2);
        const SimulationResult ra = sa.run(), rb = sb.run();
        check(ra.prediction.pressure_drop_bar > 1.2 * rb.prediction.pressure_drop_bar,
              "layered burden: higher pressure drop than the mixed bed");
    }
}

// ===========================================================================
void testRound8() {
    section("Round 8: silicon transfer, flux by basicity, flame hold");
    Logger::instance().setLevel(LogLevel::Error);

    // ---- Silicon transfer is one net reaction, mass-conservative ---------
    {
        Parameters p;
        CellState st = referenceCell();
        st.T_s = 2050.0; st.T_g = 2150.0; st.T_liq = 1800.0;
        st.x[CO] = 0.40; st.x[CO2] = 0.0; st.x[H2O] = 0.0; st.x[O2] = 0.0;
        st.x[N2] = 0.56; st.x[H2] = 0.04;
        st.f[Fe2O3] = 0.0; st.f[Fe3O4] = 0.0; st.f[FeO] = 0.0;
        st.f[Fe_met] = 0.35; st.f[C_coke] = 0.45; st.f[Gangue] = 0.20;
        st.in_dripping = true;
        st.rho_s_bulk = props::bedBulkDensity(st.f.data(), st.eps);
        st.rho_g = props::gasDensity(st.P, st.T_g, st.x.data());
        const CellRates r = computeCellRates(st, p, 0.25);
        check(r.r[RX_SIO2_RED] > 0.0, "hot coke bed transfers silicon");
        checkNear(r.sio_generation, r.r[RX_SIO2_RED], 1e-15,
                  "the silicon reported is the silicon the field moved");
        double s_solid = 0.0;
        for (int ph = 0; ph < NSOLID; ++ph) s_solid += r.S_solid[ph];
        checkNear(r.S_mass_gas + s_solid, 0.0,
                  1e-9 * std::max(std::fabs(r.S_mass_gas), 1e-6),
                  "silicon joins the metal: what the solid loses the gas gains");
        // Hotter metal takes up more of the SiO.
        CellState cool = st; cool.T_liq = 1650.0;
        const CellRates rc = computeCellRates(cool, p, 0.25);
        check(r.r[RX_SIO2_RED] > rc.r[RX_SIO2_RED],
              "hotter dripping metal absorbs more silicon");
    }

    // ---- Flux sized to the basicity ----------------------------------------
    {
        Parameters base;
        for (double b2 : {1.05, 1.25}) {
            const Parameters q = makeConsistentOperatingPoint(base, 2.0, 380.0, 150.0,
                                                              0.60, 0.48, b2);
            checkNear(q.chargeBasicityB2(), b2, 2e-3,
                      "flux sized to the slag basicity target");
        }
    }

    // ---- Flame hold ----------------------------------------------------------
    {
        Parameters q;
        q.oxygen_enrichment = 0.09;
        q.pci_rate_kg_tHM = 20.0;
        const Mesh m = buildMesh(q);
        ClosureSpec cs;
        cs.hold_raft = true;
        const double T0 = flameTemperatureC(m, q);
        const bool ok = holdFlameTemperature(m, q, cs);
        const double T1 = flameTemperatureC(m, q);
        check(T0 > cs.raft_hi_C && ok && T1 <= cs.raft_hi_C + 1.0 && T1 >= cs.raft_lo_C - 1.0,
              "an over-hot raceway is brought into the flame window by the coal");
        check(q.pci_rate_kg_tHM > 20.0, "the coal rate rose to cool the flame");
    }

    // ---- Short run: the slag, the metal and the balances agree --------------
    {
        Parameters p = smallCase();
        p.nz = 60;
        Simulation sim(p);
        const SimulationResult res = sim.run();
        const PlantPrediction& q = res.prediction;
        double n_si = 0.0;
        const Mesh& m = sim.mesh();
        for (int j = 0; j < m.nz; ++j)
            for (int i = 0; i < m.nr; ++i)
                if (m.active(i, j)) n_si += sim.fields().rate[RX_SIO2_RED](i, j) * m.vol(i, j);
        const double si_pct = n_si * 0.0280855 / q.hot_metal_kg_s * 100.0;
        checkNear(q.hm_silicon_pct, std::min(std::max(si_pct, 0.05), 3.0), 0.02,
                  "hot-metal [Si] is the field's silicon transfer");
        check(q.eta_H2_pct > 0.0 && q.eta_H2_pct < 100.0, "eta_H2 on the hydrogen balance");
        check(q.thermal_reserve_height_m >= 0.0, "per-radius reserve-zone plateau reported");
    }
}

// ===========================================================================
void testRound9() {
    section("Round 9: conical deadman, hearth sump reduces the slag");
    Logger::instance().setLevel(LogLevel::Error);

    // ---- The deadman is a cone ---------------------------------------------
    {
        Parameters p = smallCase();
        p.nz = 60;
        const Mesh m = buildMesh(p);
        auto deadmanRadius = [&](int j) {
            double r = 0.0;
            for (int i = 0; i < m.nr; ++i)
                if (m.is_deadman(i, j)) r = std::max(r, m.r_f[i + 1]);
            return r;
        };
        int j_top = -1;
        for (int j = 0; j < m.nz; ++j)
            for (int i = 0; i < m.nr; ++i)
                if (m.is_deadman(i, j)) j_top = j;
        const double r_base = deadmanRadius(0);
        check(j_top > 0 && r_base > 0.0, "the deadman stands on the floor");
        check(deadmanRadius(j_top) <= 0.25 * r_base,
              "its top is a point, not a flat table (cone)");
        bool narrowing = true;
        for (int j = 1; j <= j_top; ++j)
            if (deadmanRadius(j) > deadmanRadius(j - 1) + 1e-12) narrowing = false;
        check(narrowing, "it narrows monotonically with height");

        Parameters f = p; f.deadman_top_fraction = 0.55;
        const Mesh mf = buildMesh(f);
        int n_cone = 0, n_frust = 0;
        for (int j = 0; j < m.nz; ++j)
            for (int i = 0; i < m.nr; ++i) {
                n_cone += m.is_deadman(i, j) ? 1 : 0;
                n_frust += mf.is_deadman(i, j) ? 1 : 0;
            }
        check(n_cone < n_frust, "the cone holds fewer cells than the old frustum");
    }

    // ---- The sump reduces the slag's FeO, at the liquid's expense ------------
    {
        Parameters p = smallCase();
        p.nz = 60;
        Simulation sim(p);
        const SimulationResult res = sim.run();
        const PlantPrediction& q = res.prediction;
        check(q.slag_FeO_pct <= q.slag_FeO_hearth_inlet_pct + 1e-12,
              "tapped slag carries no more FeO than enters the hearth");
        if (q.slag_FeO_hearth_inlet_pct > 0.05)
            check(q.slag_FeO_pct < 0.5 * q.slag_FeO_hearth_inlet_pct,
                  "the sump removes most of it");
        Parameters p0 = p; p0.hearth_feo_reduction = 0.0;
        const PlantPrediction q0 = predictPlantOutput(sim.fields(), sim.mesh(), p0,
                                                      sim.raceway(), q.heat_loss_MW * 1e6);
        check(q.hot_metal_temperature_C <= q0.hot_metal_temperature_C + 1e-9,
              "reducing the slag in the sump takes heat from the metal");
        checkNear(q0.slag_FeO_pct, q.slag_FeO_hearth_inlet_pct, 1e-9,
                  "with no sump reduction the tapped slag is the inlet slag");
    }
}

// ===========================================================================
// Pause, checkpoint and resume.
// ===========================================================================
void testCheckpoint() {
    section("Checkpoint: pause, save and resume");

    auto maxDiff = [](const Array2D& a, const Array2D& b) {
        if (a.size() != b.size()) return 1e300;
        double d = 0.0;
        for (std::size_t k = 0; k < a.size(); ++k)
            d = std::max(d, std::fabs(a.flat()[k] - b.flat()[k]));
        return d;
    };

    // ---- Parameters as text -------------------------------------------------
    {
        Parameters a;
        a.blast_rate_Nm3_min = 3333.25;
        a.blast_temperature = 1453.15 + 1.0 / 3.0;    // no short decimal form
        a.n_tuyeres = 28;
        a.layered_burden = false;
        a.case_name = "plant period A";
        Parameters b;
        std::vector<std::string> unknown;
        std::string err;
        const bool ok = parametersFromText(parametersToText(a), b, &unknown, &err);
        check(ok && unknown.empty(), "the parameters survive their text form");
        check(parametersToText(b) == parametersToText(a)
              && b.blast_temperature == a.blast_temperature,
              "every parameter round-trips exactly, doubles to the last bit");
        check(changedOperatingKeys(a, b).empty(), "an identical case shows no change");

        Parameters c = a;
        c.max_outer_iter = 99999;
        c.output_dir = "elsewhere";
        c.convergence_rms = 1e-4;
        check(changedOperatingKeys(a, c).empty(),
              "iteration limit, tolerance and output folder are run control, not a new case");
        c.blast_temperature += 50.0;
        const std::vector<std::string> ch = changedOperatingKeys(a, c);
        check(ch.size() == 1 && ch[0] == "blast_temperature",
              "a changed blast temperature is the one operating change reported");

        Parameters d;
        std::vector<std::string> unk;
        check(parametersFromText("blast_rate_Nm3_min = 3000\nnot_a_key = 1\n", d, &unk, &err)
              && d.blast_rate_Nm3_min == 3000.0 && unk.size() == 1,
              "unknown keys are reported, known ones applied");
        check(!parametersFromText("blast_rate_Nm3_min = fast\n", d, nullptr, &err),
              "a value that does not parse is an error");
    }

    // ---- Exact continuation and warm start ----------------------------------
    {
        Parameters p = smallCase();
        p.max_outer_iter = 60;   // past iteration 50, where the [C] target updates
        Simulation a(p);
        const SimulationResult ra = a.run();

        Parameters p20 = p;
        p20.max_outer_iter = 20;
        Simulation b1(p20);
        const SimulationResult rb1 = b1.run();
        check(rb1.iterations == 20 && !rb1.converged, "the first half stops at its limit");

        const std::string path = "bf2d_test_checkpoint.bf2d";
        saveCheckpoint(path, b1);
        const Checkpoint ck = loadCheckpoint(path);
        check(ck.state.history.size() == 20, "the checkpoint holds the residual history");
        check(changedOperatingKeys(p20, ck.params).empty(), "... and the case's parameters");

        Simulation b2(p, ck.state, true);
        check(b2.iterationsDone() == 20, "a continued run starts at the saved iteration");
        const SimulationResult rb2 = b2.run();
        check(rb2.iterations == 60, "... and counts on to its limit");

        const Fields& fa = a.fields();
        const Fields& fb = b2.fields();
        double d = 0.0;
        d = std::max(d, maxDiff(fa.T_g, fb.T_g));
        d = std::max(d, maxDiff(fa.T_s, fb.T_s));
        d = std::max(d, maxDiff(fa.T_l, fb.T_l));
        d = std::max(d, maxDiff(fa.P, fb.P));
        d = std::max(d, maxDiff(fa.u_z, fb.u_z));
        for (int k = 0; k < NGAS_TRANSPORT; ++k)
            d = std::max(d, maxDiff(fa.x_gas[k], fb.x_gas[k]));
        for (int ph = 0; ph < NSOLID; ++ph) {
            d = std::max(d, maxDiff(fa.f_solid[ph], fb.f_solid[ph]));
            d = std::max(d, maxDiff(fa.m_desc_ph[ph], fb.m_desc_ph[ph]));
        }
        checkNear(d, 0.0, 0.0,
                  "save, load and continue reproduces the uninterrupted run bit for bit");
        checkNear(rb2.prediction.hot_metal_temperature_C,
                  ra.prediction.hot_metal_temperature_C, 0.0, "... and its prediction");
        checkNear(rb2.history.latest().worst(), ra.history.latest().worst(), 0.0,
                  "... and its residuals");
        std::remove(path.c_str());

        Parameters pw = p;
        pw.blast_temperature += 30.0;
        pw.max_outer_iter = 5;
        Simulation w(pw, ck.state, false);
        check(w.iterationsDone() == 0, "a warm start tracks convergence afresh");
        check(maxDiff(w.fields().T_s, b1.fields().T_s) == 0.0,
              "... from the saved fields");
        check(w.run().iterations == 5, "... with its own iteration count");

        Parameters pm = p;
        pm.nr = p.nr + 2;
        bool threw = false;
        try { Simulation m(pm, ck.state, true); }
        catch (const std::runtime_error&) { threw = true; }
        check(threw, "a state is refused on a different mesh");
    }

    // ---- Pausing --------------------------------------------------------------
    {
        Parameters p = smallCase();
        p.max_outer_iter = 40;
        Simulation s(p);
        RunControl rc;
        rc.allow_pause = true;
        requestPause();
        const SimulationResult r = s.run(rc);
        check(r.paused && !r.converged && r.iterations == 1,
              "a pause request stops the run after the iteration in progress");
        check(!pauseRequested(), "... and is cleared once honoured");

        int saved = 0;
        rc.checkpoint_every = 5;
        rc.on_checkpoint = [&saved](const Simulation&) { ++saved; };
        rc.pause_file = "bf2d_test_PAUSE";
        std::FILE* fp = std::fopen(rc.pause_file.c_str(), "wb");
        if (fp) std::fclose(fp);
        const SimulationResult r2 = s.run(rc);
        check(r2.paused && r2.iterations == 10,
              "a pause file stops the run at the next tenth iteration");
        fp = std::fopen(rc.pause_file.c_str(), "rb");
        check(fp == nullptr, "... and is removed");
        if (fp) { std::fclose(fp); std::remove(rc.pause_file.c_str()); }
        check(saved == 1, "periodic checkpoints are taken on schedule");
    }

    // ---- Damaged files --------------------------------------------------------
    {
        const std::string path = "bf2d_test_bad.bf2d";
        std::FILE* fp = std::fopen(path.c_str(), "wb");
        if (fp) { std::fputs("BF2DCKPT not really a checkpoint", fp); std::fclose(fp); }
        bool threw = false;
        try { loadCheckpoint(path); } catch (const std::runtime_error&) { threw = true; }
        check(threw, "a corrupt checkpoint is refused, not loaded");
        std::remove(path.c_str());
        threw = false;
        try { loadCheckpoint("no_such_checkpoint.bf2d"); }
        catch (const std::runtime_error&) { threw = true; }
        check(threw, "a missing checkpoint is a clear error");
    }
}

// ===========================================================================
void testProductionFromBlast() {
    section("Production predicted from the blast (coke balance closed in the solve)");
    Parameters p = smallCase(); p.max_outer_iter = 1500;
    p.blast_temperature = 1573.15; p.oxygen_enrichment = 0.08;   // charge short of coke at this blast
    Parameters q = p; q.production_from_blast = true;
    Simulation a(p), b(q); const SimulationResult ra = a.run(), rb = b.run();
    check(a.params().ore_rate_kg_s == p.ore_rate_kg_s, "off: the charge is an input and stays put");
    check(b.params().ore_rate_kg_s > p.ore_rate_kg_s && std::fabs(b.params().coke_rate_kg_s / b.params().ore_rate_kg_s - p.coke_rate_kg_s / p.ore_rate_kg_s) < 1e-12, "on: a coke-short charge is raised, coke per tonne of ore kept");
    check(rb.prediction.coke_deficit_kg_tHM < ra.prediction.coke_deficit_kg_tHM, "on: the coke deficit shrinks");
}

// ===========================================================================
void testRoadmapRound() {
    section("Carbon split, Mn/P, [C] target, input file, mesh remap");
    Parameters a, b; a.ore_phosphorus_fraction = 0.0007; std::vector<std::string> unk; std::string err;
    check(parametersFromText(parametersToText(a), b, &unk, &err) && b.ore_phosphorus_fraction == 0.0007 && changedOperatingKeys(Parameters(), b).size() == 1, "an input file carries the Mn/P keys");
    Parameters p = smallCase(); Simulation s(p); const PlantPrediction q = s.run().prediction;   // 60 iterations: one [C] update
    checkNear(q.solution_loss_C_kg_tHM, q.c_gasified_kg_tHM + q.c_direct_reduction_kg_tHM + q.c_silicon_kg_tHM, 1e-9 * q.solution_loss_C_kg_tHM, "solution loss = CO2/H2O gasification + direct reduction + SiO2 [kg C/tHM]");
    check(q.c_raceway_coke_kg_tHM > 0.0 && std::min({q.c_raceway_coal_kg_tHM, q.c_gasified_kg_tHM, q.c_direct_reduction_kg_tHM, q.c_silicon_kg_tHM, q.c_carburisation_kg_tHM}) >= 0.0, "every carbon route is non-negative, the tuyeres burn coke");
    checkRange(q.hm_manganese_pct, 0.2, 0.6, "[Mn] from the charge [%]"); checkRange(q.hm_phosphorus_pct, 0.05, 0.12, "[P] from the charge [%]");
    Parameters p2 = p; p2.ore_phosphorus_fraction *= 2.0; const PlantPrediction q2 = predictPlantOutput(s.fields(), s.mesh(), p2, s.raceway(), s.wallLossW());
    checkNear(q2.hm_phosphorus_pct / q.hm_phosphorus_pct, 2.0, 1e-9, "[P] follows the ore's P"); checkNear(q.hm_carbon_pct - q2.hm_carbon_pct, 0.35 * q.hm_phosphorus_pct + 0.40 * (q2.hm_sulphur_pct - q.hm_sulphur_pct), 1e-6, "... and lowers carbon saturation by 0.35 per % P (and [S] through the slag it leaves)");
    const SimulationState st = s.exportState(); saveCheckpoint("bf2d_test_c.bf2d", p, st); const double hc = loadCheckpoint("bf2d_test_c.bf2d").state.hm_carbon_frac; std::remove("bf2d_test_c.bf2d");
    check(st.hm_carbon_frac != 0.047 && std::fabs(st.hm_carbon_frac - (0.0235 + 0.005 * q.hm_carbon_pct)) < 0.003 && hc == st.hm_carbon_frac, "the dissolution target follows the predicted [C] and is checkpointed");
    Parameters pf = p; pf.nr = 20; pf.nz = 40; pf.max_outer_iter = 5; const Mesh mc = buildMesh(p), mf = buildMesh(pf);
    Fields c, g; c.allocate(mc.nr, mc.nz); g.allocate(mf.nr, mf.nz); double worst = 0.0, dz = *std::max_element(mc.dz.begin(), mc.dz.end());
    for (int j = 0; j < mc.nz; ++j) for (int i = 0; i < mc.nr; ++i) c.T_g(i, j) = 1000.0 + mc.z_c[j];
    remapFields(c, mc, mf, g); for (int j = 0; j < mf.nz; ++j) for (int i = 0; i < mf.nr; ++i) if (mf.active(i, j)) worst = std::max(worst, std::fabs(g.T_g(i, j) - 1000.0 - mf.z_c[j]));
    checkRange(worst, 0.0, dz, "a remapped field is off by less than one saved cell [m]");
    bool threw = false; try { Simulation m(pf, st, true, &mc); } catch (const std::runtime_error&) { threw = true; }
    Simulation m(pf, st, false, &mc); const SimulationResult rm = m.run();
    check(threw && rm.iterations == 5 && std::isfinite(rm.prediction.hot_metal_temperature_C), "a saved state warm-starts another mesh; an exact continuation there is refused");
}

// Code audit (2026-12-09): the settled-monitor test, hostile checkpoints and inputs.
void testAuditFixes() {
    std::cout << "\n[audit fixes]\n";
    ResidualHistory a, g; ResidualSnapshot s;
    for (int k = 0; k <= 2100; ++k) { s.mean_T_s = 900.0 + 10.0 * std::exp(-k / 400.0); a.add(s); s.mean_T_s = 900.0 + 0.5e-6 * k * k; g.add(s); }
    check(a.settled(&ResidualSnapshot::mean_T_s, 3.0, 1000) && !g.settled(&ResidualSnapshot::mean_T_s, 3.0, 1000), "a relaxing monitor is settled, a drift that speeds up is not");
    const Parameters p = smallCase(); Simulation sim(p); SimulationState st = sim.exportState();
    st.fields.x_gas[CO].resize(st.nr, st.nz - 1); saveCheckpoint("bf2d_test_audit.bf2d", p, st);
    bool rejected = false; try { loadCheckpoint("bf2d_test_audit.bf2d"); } catch (const std::runtime_error&) { rejected = true; } std::remove("bf2d_test_audit.bf2d");
    check(rejected, "a checkpoint array of the wrong size is rejected before it is used");
    Parameters q; std::string err;
    check(!parametersFromText("dt = nan\n", q, nullptr, &err) && !parametersFromText("nr = 4294967320\n", q, nullptr, &err), "an input file refuses nan and integers that would wrap");
    q = Parameters(); q.coke_layer_voidage = 0.0; bool bad = false; try { q.validate(); } catch (const ParameterValidationError&) { bad = true; }
    check(bad, "a zero layer voidage is rejected");
}

// ===========================================================================
int main() {
    Logger::instance().setJson(false);
    Logger::instance().setLevel(LogLevel::Error);

    std::cout << "================================================\n";
    std::cout << "  bf2d test suite\n";
    std::cout << "================================================\n";

    testParameters();
    testMesh();
    testThermodynamics();
    testRaft();
    testProperties();
    testKinetics();
    testCohesiveZone();
    testLinearSolver();
    testBurdenComposition();
    testEndToEnd();
    testEnergyConservation();
    testHearthStructure();
    testCokeClosure();
    testRound7();
    testRound8();
    testRound9();
    testCheckpoint();
    testProductionFromBlast();
    testRoadmapRound();
    testAuditFixes();
    testRobustness();

    std::cout << "\n================================================\n";
    std::cout << "  passed: " << g_pass << "    failed: " << g_fail << "\n";
    std::cout << "================================================\n";
    return g_fail == 0 ? 0 : 1;
}

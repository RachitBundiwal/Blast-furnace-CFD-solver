// -----------------------------------------------------------------------------
//  Kinetics.hpp -- reaction rates, species sources and heat release.
//
//  WHAT CHANGED AND WHY
//  --------------------
//  The Python kinetics evaluated every reduction step as an irreversible
//  first-order Arrhenius rate  k(T) * C_CO * f_phase^0.5, then defended itself
//  against the resulting blow-up with two hard caps: an "availability" cap
//  built on a hard-coded 0.5 s pseudo-timestep and a 1800 kg/m^3 bulk density,
//  and a flat 60 mol/(m^3 s) ceiling.  Three things were wrong with that:
//
//   1. Irreversibility.  Wustite reduction is equilibrium-limited: at 900 C the
//      gas cannot fall below about 64% CO however long it dwells.  Modelling it
//      as irreversible lets the solver consume CO to exhaustion, which is why
//      the reference runs report 99.99% gas utilisation instead of the 45-52%
//      every operating furnace reports.  Equilibrium is the controlling
//      physics, not a correction to it.
//
//   2. No intra-particle resistance.  For an 18 mm ore particle above 900 C,
//      diffusion through the reduced iron product layer supplies over half the
//      total resistance.  A model that omits it has no mechanism to slow down
//      as a particle reduces, so it either runs away or must be clamped.
//
//   3. The f^0.5 concentration dependence has no physical basis, and the caps
//      it required silently dominated the answer over much of the domain.
//
//  This module replaces all of that with the unreacted-shrinking-core model
//  used in plant-scale blast-furnace CFD: three resistances in series (gas
//  film, product-layer diffusion, interfacial chemical reaction), each driven
//  by the distance from chemical equilibrium.  No rate clamp is needed,
//  because the physics itself is self-limiting.
//
//  DIRECT REDUCTION
//  ----------------
//  Granular wustite: FeO + C is the sum of reduction by CO and Boudouard on
//  coke, so it is not a separate rate there (the Python model counted that
//  carbon twice).  MOLTEN FeO on coke, once the ore softens and the gas can no
//  longer reach it, has its own rate, RX_DIRECT_RED (Kinetics.cpp, 5b).
//
//  References
//  ----------
//  * Szekely, J., Evans, J.W., Sohn, H.Y., "Gas-Solid Reactions", Academic
//    Press (1976), Ch. 4 -- shrinking-core resistance-in-series formulation.
//  * Yagi, J., "Mathematical modeling of the flow of four fluids in a packed
//    bed", ISIJ Int. 33 (1993) 619-639.
//  * Austin, P.R., Nogami, H., Yagi, J., "A mathematical model of four-phase
//    motion and heat transfer in the blast furnace", ISIJ Int. 37 (1997) 748.
//  * Turkdogan, E.T. & Vinters, J.V., "Kinetics of oxidation of graphite and
//    coke in CO2-CO mixtures", Metall. Trans. 1 (1970) 3189 -- the
//    Langmuir-Hinshelwood CO inhibition used for solution loss.
// -----------------------------------------------------------------------------
#pragma once

#include <array>

#include "bf2d/Constants.hpp"
#include "bf2d/Parameters.hpp"

namespace bf2d {

// Local state handed to the rate evaluator for one cell.
struct CellState {
    double T_g   = 300.0;      // K
    double T_s   = 300.0;      // K
    double P     = 2.5e5;      // Pa
    double rho_g = 1.0;        // kg/m^3
    double mu_g  = 2.0e-5;     // Pa s
    double k_g   = 0.03;       // W/(m K)
    double cp_g  = 1100.0;     // J/(kg K)
    double u_mag = 1.0;        // m/s superficial gas speed
    double eps   = 0.42;       // local voidage
    double dp    = 0.03;       // Sauter diameter of the bed
    double dp_ore  = 0.018;    // m
    double dp_coke = 0.045;    // m
    double rho_s_bulk = 1800.0;   // kg/m^3 bed solids
    std::array<double, NGAS>   x;   // gas mole fractions
    std::array<double, NSOLID> f;   // solid mass fractions
    bool   in_raceway = false;
    bool   in_deadman = false;
    double softening  = 0.0;    // 0 granular, 1 fully molten
    bool   in_dripping = false; // below the cohesive zone: liquid on coke
    double liquid_holdup = 0.0;
    double T_liq      = 0.0;    // K, dripping liquid (0: none, use T_s)
    double slag_B2    = 1.2;    // CaO/SiO2 of the slag the charge makes

    // Residence times of each phase in THIS cell [s].  The depletion limiter
    // needs them: nothing can be consumed faster than it is delivered, and
    // what is delivered is set by how long the material stays, not by whatever
    // pseudo-time step the solver happens to be marching with.
    double tau_solid = 1.0e4;
    double tau_gas   = 1.0;

    // Transported inventory of each solid phase [kg/m^3 of bed], when the
    // solver carries it between iterations.  The depletion limiter then bounds
    // consumption by what is actually in the cell, not by f x rho_s_bulk --
    // which comes from a voidage correlation and can claim material the cell
    // does not hold.  A nearly empty cell would otherwise keep reacting at a
    // full-bed rate, its reactants would go negative in the transport, the
    // clip back to zero would create them, and the products would be real.
    std::array<double, NSOLID> inv;
    bool has_inv = false;

    // Mass flow of each solid phase ARRIVING in this cell from above, per unit
    // cell volume [kg/(m^3 s)], when the descent supplies it.  At a steady
    // state a cell cannot consume more of a phase than flows into it, and the
    // inventory bound above cannot see that: f x rho_s_bulk is the PACKED-bed
    // density, while liquid FeO draining through the dripping zone holds an
    // order of magnitude less.  Without this bound the kinetics reduced 18 kg/s
    // of FeO that the burden never brought (47.6 asked, 29.3 supplied).
    std::array<double, NSOLID> flow_in;
    bool has_flow = false;

    CellState() { x.fill(0.0); f.fill(0.0); inv.fill(0.0); flow_in.fill(0.0); }
};

// Everything the rate evaluator produces for one cell.
struct CellRates {
    std::array<double, NRXN>   r;        // mol/(m^3 s), reaction extent
    std::array<double, NGAS>   S_gas;    // mol/(m^3 s), net gas production
    std::array<double, NSOLID> S_solid;  // kg/(m^3 s),  net solid production
    double Q_gas        = 0.0;   // W/m^3 deposited in the gas phase
    double Q_solid      = 0.0;   // W/m^3 deposited in the solid phase
    double S_mass_gas   = 0.0;   // kg/(m^3 s) net mass transferred solid -> gas
    double sio_generation = 0.0; // mol/(m^3 s) silicon transferred to the metal

    CellRates() { r.fill(0.0); S_gas.fill(0.0); S_solid.fill(0.0); }
};

// Evaluate the complete reaction set at one cell.
//   dt is the solver time step; it is used only for the depletion limiter,
//   which prevents a reaction from consuming more of a phase than exists.
//   dt is retained for interface stability but no longer sets the depletion
//   limit; the per-cell residence times in CellState do.
CellRates computeCellRates(const CellState& st, const Parameters& p, double dt);

// Fractional conversion of each of the three reduction stages, derived from
// the local iron distribution.  Exposed for diagnostics and for the
// cohesive-zone and descent models.
struct ReductionState {
    double X_hematite  = 0.0;  // fraction of Fe past the Fe2O3 stage
    double X_magnetite = 0.0;  // fraction of Fe past the Fe3O4 stage
    double X_wustite   = 0.0;  // fraction of Fe reduced to metal
    double n_Fe_total  = 0.0;  // mol Fe per kg of bed solids
    double metallization = 0.0;  // Fe_metal / Fe_total
};
ReductionState reductionState(const std::array<double, NSOLID>& f);

}  // namespace bf2d

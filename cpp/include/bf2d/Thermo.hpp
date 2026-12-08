// -----------------------------------------------------------------------------
//  Thermo.hpp -- NASA-7 gas thermodynamics, Maier-Kelley condensed-phase
//  thermodynamics, and reaction equilibrium constants.
//
//  WHY THIS MODULE EXISTS
//  ----------------------
//  The original Python solver carried a table of *constant* standard reaction
//  enthalpies (DELTA_H_RXN) and evaluated every reduction reaction as an
//  irreversible forward Arrhenius rate.  Two consequences followed:
//
//   1. Heat release was wrong away from 298 K.  A reaction whose dH298 is
//      -16.5 kJ/mol has a markedly different dH at 1200 K; ignoring the
//      Kirchhoff correction mis-states the thermal reserve zone.
//
//   2. More seriously, irreversible kinetics let CO be consumed to
//      exhaustion.  That is why the reference runs report a gas utilisation
//      of 99.99%.  In a real furnace, wustite reduction stalls at
//      CO2/CO = Keq ~ 0.5, which is precisely what caps plant eta_CO at
//      45-52% and leaves ~22% CO in the top gas.  Equilibrium is not a
//      refinement here, it is the controlling physics.
//
//  This module supplies both: temperature-dependent enthalpies of reaction
//  (from formation data, via Hess + Kirchhoff) and equilibrium constants.
//
//  THERMODYNAMIC CLOSURE
//  ---------------------
//  Equilibrium constants for the CO-reduction series, Boudouard and water-gas
//  come from standard ironmaking dG(T) fits.  The H2-reduction series and the
//  water-gas shift are then *derived* from those by Hess's law rather than
//  fitted independently.  That guarantees the reaction network contains no
//  thermodynamic cycle with non-zero net dG -- an independently-fitted set
//  would let the solver drive species round a loop and manufacture energy.
//
//  References
//  ----------
//  * Burcat & Ruscic, "Third Millennium Ideal Gas and Condensed Phase
//    Thermochemical Database", ANL-05/20 (NASA-7 coefficients, GRI-Mech 3.0
//    subset).
//  * Turkdogan, E.T., "Physical Chemistry of High Temperature Technology",
//    Academic Press (1980), Ch. 1 and Table 1.1 (dG fits).
//  * Bodsworth & Bell, "Physical Chemistry of Iron and Steel Manufacture",
//    2nd ed. (1972).
//  * Rist, A. & Meysson, N., "A dual graphic representation of the blast
//    furnace mass and heat balances", JOM 19 (1967) 50-59.
// -----------------------------------------------------------------------------
#pragma once

#include <array>
#include "bf2d/Constants.hpp"

namespace bf2d {
namespace thermo {

// ---------------------------------------------------------------------------
// Ideal-gas properties from two-range NASA-7 polynomials.
//   cp/R  = a1 + a2 T + a3 T^2 + a4 T^3 + a5 T^4
//   h/(RT)= a1 + a2 T/2 + a3 T^2/3 + a4 T^3/4 + a5 T^4/5 + a6/T
//   s/R   = a1 lnT + a2 T + a3 T^2/2 + a4 T^3/3 + a5 T^4/4 + a7
// h already includes the enthalpy of formation, so reaction enthalpies follow
// from a plain difference of species enthalpies.
// ---------------------------------------------------------------------------
double gasCpMolar(int sp, double T);     // J/(mol K)
double gasHMolar (int sp, double T);     // J/mol   (absolute, includes Hf298)
double gasSMolar (int sp, double T);     // J/(mol K) at 1 bar standard state
double gasGMolar (int sp, double T);     // J/mol   g = h - T s

// Mixture helpers -- x is a mole-fraction array of length NGAS.
double mixMW      (const double* x);                 // kg/mol
double mixCpMolar (const double* x, double T);       // J/(mol K)
double mixCpMass  (const double* x, double T);       // J/(kg K)
double mixHMolar  (const double* x, double T);       // J/mol
double mixHMass   (const double* x, double T);       // J/kg

// SENSIBLE enthalpy per unit mass, measured from 298.15 K [J/kg].
//
// This is what a convective flux must carry, not cp(T)*T.  The two differ
// whenever cp varies with temperature or composition, and in a blast furnace
// it does both: the gas runs from N2-rich and cold to CO2-rich and hot, the
// burden from hematite at 840 J/(kg K) to metal and slag above 1100.  Using
// cp*T overstates the enthalpy a stream carries by 24% at 2400 K and by
// nearly 4x at 400 K, and the error does not cancel between inlet and outlet
// because cp is different at the two ends.
double mixHSensibleMass(const double* x, double T);

// ---------------------------------------------------------------------------
// Condensed phases: Maier-Kelley Cp = a + b T + c/T^2, anchored to Hf298/S298.
// ---------------------------------------------------------------------------
double solidCpMolar(int ph, double T);   // J/(mol K)
double solidHMolar (int ph, double T);   // J/mol   (absolute, includes Hf298)
double solidSMolar (int ph, double T);   // J/(mol K)
double solidGMolar (int ph, double T);   // J/mol
// Latent heat of melting of a condensed phase [J/mol] (0 if it does not melt
// in a blast furnace); solidHMolar is the solid's enthalpy and excludes it.
double solidFusionMolar(int ph);

// Mass-basis solid heat capacity from a mass-fraction vector (length NSOLID).
double solidCpMass(const double* f, double T);        // J/(kg K)

// Sensible enthalpy of the bed solids from 298.15 K [J/kg], including the
// latent heat smeared across the softening window so that it is the exact
// integral of solidCpMassApparent.
double solidHSensibleMass(const double* f, double T,
                          double T_solidus, double T_liquidus);

// Apparent heat capacity including latent heats.  Melting of the ore burden
// and formation of primary slag absorb 250-400 kJ/kg across the cohesive
// zone.  The original model omitted latent heat entirely, which let solids
// sail through the softening-melting window with no thermal penalty and put
// the cohesive zone several metres too high.
double solidCpMassApparent(const double* f, double T,
                           double T_solidus, double T_liquidus);  // J/(kg K)

// ---------------------------------------------------------------------------
// Reaction thermodynamics.
//   reactionDeltaH : J per mole of reaction as written, at temperature T
//                    (negative = exothermic).  Kirchhoff-corrected.
//   reactionDeltaG : standard Gibbs energy change, J/mol
//   equilibriumK   : Keq = exp(-dG/RT), dimensionless (partial pressures in bar)
// ---------------------------------------------------------------------------
double reactionDeltaH(int rxn, double T);
double reactionDeltaG(int rxn, double T);
double equilibriumK  (int rxn, double T);

// Split of a reaction's heat release between the gas and the solid phase.
// Heterogeneous reactions release their heat at the particle surface: the
// convention here follows Yagi (ISIJ Int. 33, 1993) -- reactions whose
// condensed reactant is consumed deposit their enthalpy in the solid, purely
// homogeneous gas reactions (WGS) deposit it in the gas.
double heatToSolidFraction(int rxn);

// ---------------------------------------------------------------------------
// Binary diffusion coefficient in the CO/CO2/N2/H2 system [m^2/s].
// Fuller-Schettler-Giddings correlation; needed by the shrinking-core model
// for the gas-film and product-layer resistances.
// ---------------------------------------------------------------------------
double binaryDiffusivity(int sp, double T, double P);

// Adiabatic flame (raceway) temperature solved by Newton iteration on an
// enthalpy balance.  See Raceway.cpp for the caller.
struct FlameBalanceInput {
    std::array<double, NGAS> n_in_gas;   // mol/s entering as blast
    double T_blast;                      // K
    double n_C_coke;                     // mol/s carbon burnt from coke
    double T_coke;                       // K   temperature of descending coke
    double n_C_pci;                      // mol/s carbon burnt from injected coal
    double n_H_pci;                      // mol/s hydrogen from injected coal (as H atoms)
    double n_H2O_pci;                    // mol/s free moisture carried in with the coal
    double n_ash_pci;                    // kg/s  coal ash, heated and melted in the cavity
    double T_pci;                        // K
    double hf_pci;                       // J/mol C  formation enthalpy of coal
};
struct FlameBalanceResult {
    double T_flame;                      // K
    std::array<double, NGAS> n_out_gas;  // mol/s leaving the raceway
    double heat_release;                 // W  net chemical enthalpy released
    bool converged;
};
FlameBalanceResult adiabaticFlameTemperature(const FlameBalanceInput& in);

}  // namespace thermo
}  // namespace bf2d

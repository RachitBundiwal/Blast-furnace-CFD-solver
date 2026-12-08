// -----------------------------------------------------------------------------
//  Properties.hpp -- thermophysical closures for the gas mixture and the bed.
//
//  Upgrades over the Python correlations
//  -------------------------------------
//  * Viscosity and conductivity were single power laws in temperature, blind to
//    composition.  Blast-furnace gas swings from air at the tuyere to a
//    CO/H2-rich mixture in the shaft; hydrogen alone changes mixture viscosity
//    by tens of percent.  Wilke mixing (viscosity) and Mason-Saxena mixing
//    (conductivity) are used instead, over per-species Sutherland laws.
//
//  * Bed conductivity used a naive parallel (volume-weighted) average, which
//    overestimates the solid contribution by an order of magnitude because it
//    ignores the contact resistance between particles.  Replaced with the
//    Zehner-Bauer-Schluender model, the standard for packed beds, including
//    its radiative term -- which dominates above 1200 K and was previously
//    absent from the bed entirely.
//
//  * Added axial and radial thermal dispersion, the mechanism that actually
//    governs lateral heat spreading in a packed bed at the Reynolds numbers a
//    blast furnace runs at.  Without it, raceway heat cannot reach the axis.
//
//  * Ergun coefficient now carries the Reichelt wall correction and a
//    liquid-holdup penalty in the dripping zone.
// -----------------------------------------------------------------------------
#pragma once

#include "bf2d/Constants.hpp"

namespace bf2d {
namespace props {

// ---------------------------------------------------------------------------
// Gas phase.  x is a mole-fraction array of length NGAS.
// ---------------------------------------------------------------------------
double gasDensity(double P, double T, const double* x);          // kg/m^3
double speciesViscosity(int sp, double T);                       // Pa s
double gasViscosity(const double* x, double T);                  // Pa s (Wilke)
double speciesConductivity(int sp, double T);                    // W/(m K)
double gasConductivity(const double* x, double T);               // W/(m K)

// ---------------------------------------------------------------------------
// Packed bed
// ---------------------------------------------------------------------------

// Sauter-mean particle diameter of the local bed from solid mass fractions.
double sauterDiameter(const double* f_solid, double dp_coke, double dp_ore);

// Bulk density of the bed solids from composition and voidage [kg/m^3].
// Replaces the hard-coded 1800 kg/m^3 of the Python model.
//
// particle_porosity is the internal pore volume of the mineral particles
// (sinter, pellet, lump), which converts their crystal density to the particle
// density a packed bed actually weighs.  Coke is already tabulated apparent and
// is left alone.
double bedBulkDensity(const double* f_solid, double eps,
                      double particle_porosity = 0.30);

// Zehner-Bauer-Schluender effective stagnant bed conductivity, including the
// radiative contribution through the voids [W/(m K)].
double bedConductivityStagnant(double T_s, double eps, double dp,
                               double k_gas, double emissivity = 0.85);

// Effective bed conductivity including thermal dispersion by the flowing gas.
// Returns the axial and radial components separately: dispersion is strongly
// anisotropic in a packed bed (axial Peclet ~ 2, radial ~ 8-12).
void bedConductivityEffective(double T_s, double eps, double dp,
                              double k_gas, double rho_g, double cp_g,
                              double u_superficial,
                              double& k_axial, double& k_radial);

// Ergun / Darcy-Forchheimer resistance coefficient K such that
//     grad(p) = -K u_superficial - rho g
// [Pa s / m^2].  Includes the Reichelt wall correction and, when
// liquid_holdup > 0, the extra resistance of dripping metal and slag.
double ergunK(double rho, double mu, double u_mag, double eps, double dp,
              double d_column = 0.0, double liquid_holdup = 0.0);

// Volumetric gas-solid heat transfer coefficient [W/(m^3 K)].
// Convective part from Ranz-Marshall, plus a particle-to-particle radiative
// path that becomes the dominant mechanism above about 1300 K.
double volumetricHeatTransfer(double T_g, double T_s, double rho_g,
                              double cp_g, double mu_g, double k_g,
                              double u_mag, double dp, double eps);

// Gas-film mass-transfer coefficient for species sp [m/s], from the
// Ranz-Marshall Sherwood correlation.  Required by the shrinking-core model.
double filmMassTransfer(int sp, double T_g, double P, double rho_g,
                        double mu_g, double u_mag, double dp, double eps);

// Renormalise a mole-fraction array in place: clip negatives, rescale to unity.
void normalizeMoleFractions(double* x, int n = NGAS_TRANSPORT);

}  // namespace props
}  // namespace bf2d

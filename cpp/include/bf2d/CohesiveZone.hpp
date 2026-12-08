// -----------------------------------------------------------------------------
//  CohesiveZone.hpp -- softening-melting zone and liquid hold-up.
//
//  The cohesive zone is the inverted-V band where ore softens, loses its void
//  space and finally melts, while the coke layers between the ore layers stay
//  granular and keep the bed permeable.  It sets the gas distribution of the
//  whole furnace: 60-70% of the total pressure drop is developed across it.
//
//  Changes from the Python model
//  -----------------------------
//  * Softening now depends on the local reduction state as well as temperature.
//    A highly reduced, metallised particle softens much later than an
//    unreduced wustite-rich one -- this is the measured behaviour in every
//    softening-melting test rig, and it is the mechanism that links burden
//    quality to cohesive-zone position.  The old model looked only at T_s.
//
//  * The dripping zone below the cohesive zone now carries a liquid hold-up,
//    which feeds the extra gas-flow resistance in Properties::ergunK.  Without
//    it, the bosh looks far more permeable than it is.
//
//  * The coke-slit permeability window is now derived from the local coke
//    volume fraction rather than a mass-fraction rule of thumb.
// -----------------------------------------------------------------------------
#pragma once

#include <array>

#include "bf2d/Array2D.hpp"
#include "bf2d/Constants.hpp"
#include "bf2d/Parameters.hpp"

namespace bf2d {

struct CohesiveResult {
    double softening_degree = 0.0;  // 0 below solidus, 1 above liquidus
    double eps_eff          = 0.42; // volume-average voidage: holdup, reactions
    double eps_flow         = 0.42; // voidage that reproduces the true FLOW
                                    // resistance of the layered structure
    double dp_eff           = 0.03; // effective Sauter diameter
    double liquid_holdup    = 0.0;  // volume fraction of the void filled by melt
    bool   in_cz            = false;
    bool   in_dripping      = false;
};

// Porosity that reproduces a given Ergun viscous resistance.
//
// Gas rising through the cohesive zone crosses alternating ore and coke layers
// in SERIES, so their resistances ADD.  A cell-averaged porosity averages the
// wrong quantity: it lets a cell that is half coke behave almost as well as one
// that is all coke, when in reality the softened ore layer chokes the flow
// whatever sits beside it.  Since Ergun resistance goes as (1-eps)^2/eps^3, the
// series average is taken on that group and inverted back to an equivalent
// porosity, which the momentum solver then uses in place of the volumetric one.
double flowPorosityFromResistance(double g_target);

// Evaluate the cohesive-zone state of a single cell.
//   f          : solid mass fractions
//   T_s        : solid temperature [K]
//   eps_base   : voidage the bed would have if it were cold and granular
//   dp_base    : Sauter diameter of the granular bed
//   metallization : Fe_metal / Fe_total, from Kinetics::reductionState
CohesiveResult evaluateCohesiveZone(double T_s,
                                    const std::array<double, NSOLID>& f,
                                    double eps_base, double dp_base,
                                    double metallization,
                                    const Parameters& p);

// Effective solidus and liquidus of the local burden.  Higher metallization and
// higher slag basicity both raise the softening temperature, pushing the
// cohesive zone lower in the furnace.
void localMeltingRange(const std::array<double, NSOLID>& f,
                       double metallization, const Parameters& p,
                       double& T_solidus, double& T_liquidus);

}  // namespace bf2d

// -----------------------------------------------------------------------------
//  SolverMomentum.hpp -- Darcy-Forchheimer gas flow and the pressure field.
//
//  At blast-furnace conditions (superficial velocity 0.5-5 m/s, voidage ~0.4,
//  particle diameter 20-50 mm) the Ergun drag exceeds the inertial and viscous
//  transport terms of the full Navier-Stokes momentum equation by roughly three
//  orders of magnitude.  The momentum equation therefore collapses to a local
//  balance between pressure gradient, drag and buoyancy:
//
//      grad(p) = -K(|u|) u - rho g
//
//  Substituting into continuity gives one elliptic equation for pressure:
//
//      div[ (rho/K) grad(p) ]  =  -S_mass  -  div[ (rho^2/K) g ]
//
//  K depends on |u| through the Forchheimer term, so the solve is wrapped in a
//  short fixed-point loop on K.
//
//  Corrections relative to the Python implementation
//  -------------------------------------------------
//  * The residuals reported by the Python solver were iteration-to-iteration
//    drift in u and P, not equation residuals.  Drift goes to zero whenever the
//    solver stops moving, including when it stalls, so "converged" could be
//    reported for a field that never satisfied continuity.  This version
//    reports the true normalised mass imbalance, sum|div(rho u) - S| / m_in.
//
//  * The Python outlet treatment rescaled the top-face velocity to force the
//    global mass balance after the pressure solve.  That papers over an
//    inconsistent pressure field.  Here the outlet is a proper pressure
//    Dirichlet and the mass balance closes because the discrete equation is
//    conservative; the global imbalance is reported rather than patched.
//
//  * The raceway cavity is treated as a high-voidage void rather than packed
//    bed, so gas actually expands into it instead of fighting Ergun drag.
// -----------------------------------------------------------------------------
#pragma once

#include "bf2d/Array2D.hpp"
#include "bf2d/Fields.hpp"
#include "bf2d/LinearSolver.hpp"
#include "bf2d/Mesh.hpp"
#include "bf2d/Parameters.hpp"
#include "bf2d/Raceway.hpp"

namespace bf2d {

struct MomentumResult {
    double mass_imbalance   = 0.0;  // normalised sum|div(rho u) - S| / m_in
    double max_local_div    = 0.0;  // worst single-cell imbalance, same scale
    double dP_total         = 0.0;  // Pa, tuyere to top
    double u_z_max          = 0.0;  // m/s
    double drift_P          = 0.0;  // relative change in P this outer iteration
    LinearSolveStats linear;
};

// Solve the pressure-velocity system.  Updates f.P, f.u_r, f.u_z in place.
MomentumResult solveMomentum(Fields& f, const Mesh& mesh, const Parameters& p,
                             const Raceway& rw, const Mask2D& gas_exit,
                             double relax_p);

}  // namespace bf2d

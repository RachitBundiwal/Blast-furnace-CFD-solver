// -----------------------------------------------------------------------------
//  SolverEnergy.hpp -- block-coupled gas and solid energy equations.
//
//  Two enthalpy equations solved simultaneously as one 2N x 2N system, coupled
//  through the volumetric heat-transfer coefficient h_v.  Solving them together
//  rather than in sequence matters because h_v is large: at typical bed
//  conditions the two phases exchange several MW per cubic metre per kelvin of
//  difference, so a segregated solve needs impractically heavy relaxation.
//
//  Bugs fixed relative to the Python implementation
//  ------------------------------------------------
//  * Radial conduction used the EAST face area on both the east and the west
//    side (`2.0 * D_r` with `D_r` built from `A_e`).  On an axisymmetric mesh
//    the west face of a cell is strictly smaller than its east face, so this
//    injected a spurious outward heat flux in every cell -- worst at the axis,
//    where the area ratio is largest.  Each face now carries its own area.
//
//  * The gas diagonal summed `D_z + D_z_north`, double-counting axial
//    conduction, while the off-diagonal entries used a third, inconsistent
//    value.  A matrix whose diagonal does not equal the negated sum of its
//    off-diagonals does not conserve energy; the discrete equation was
//    leaking heat at a rate proportional to the local temperature.
//
//  * Conductivity was a hard-coded constant 0.0241 W/(m K) for the gas and a
//    naive parallel average for the bed, with no thermal dispersion at all.
//    See Properties.hpp.
//
//  * Wall heat loss derived h from a nominal 800 K temperature difference.  It
//    is now a real series resistance: bed film, refractory lining, stave and
//    cooling water.
//
//  * Solid enthalpy now includes the latent heat of melting through an
//    apparent heat capacity, so the cohesive zone actually costs energy.
//
//  * Advection uses a deferred-correction TVD scheme (van Leer limiter) rather
//    than pure first-order upwind, which on a 40x120 mesh smeared the thermal
//    reserve zone over several metres.
// -----------------------------------------------------------------------------
#pragma once

#include "bf2d/Array2D.hpp"
#include "bf2d/Fields.hpp"
#include "bf2d/Mesh.hpp"
#include "bf2d/Parameters.hpp"
#include "bf2d/Raceway.hpp"

namespace bf2d {

struct EnergyResult {
    double res_gas    = 0.0;   // normalised L2 residual of the gas equation
    double res_solid  = 0.0;   // normalised L2 residual of the solid equation
    double wall_loss_W = 0.0;  // total heat lost through the lining
    double T_g_max    = 0.0;
    double T_s_max    = 0.0;
    double T_top_gas  = 0.0;   // flow-weighted top-gas temperature
    // Heat still going into or out of pseudo-time and relaxation storage,
    // summed in absolute value over every cell of both phases, as a fraction of
    // the enthalpy entering through the tuyeres.  The linear residuals above
    // are ~1e-12 after every solve by construction, whether or not the field
    // is still moving; this is zero only once it has stopped.  A limit cycle
    // in a handful of hearth cells read ~1e-12 on the residuals and ~0.7 here.
    double transient  = 0.0;
    bool   ok         = true;
};

// Discrete energy budget of the last solveEnergy call [W, + = into the phase],
// evaluated on the field the call started from (at convergence, the solution).
// Filled only when BF2D_ENERGY_DEBUG is set.  Every term is what the assembled
// equations actually do, so each phase's terms sum to its residual -- and any
// term that is not a physical boundary flux, a reaction heat, exchange or wall
// loss is energy the discretisation itself creates or destroys.
struct EnergyBudget {
    // Gas.
    double g_rw_in = 0.0;        // tuyere face inflow, as the scheme carries it
    double g_rw_in_hs = 0.0;     // the same mass at hs(T_flame)
    double g_inactive_in = 0.0;  // inflow from inactive cells other than tuyeres
    double g_top_out = 0.0;      // leaving through the top (>= 0, an outflow)
    double g_cp_resid = 0.0;     // diagonal surplus where a cell loses mass (cp*T)
    double g_tvd = 0.0;          // TVD deferred correction (one-sided)
    double g_Q = 0.0, g_exch = 0.0, g_wall = 0.0, g_masstr = 0.0;
    double g_resid = 0.0;
    double m_rw_in = 0.0, m_top_out = 0.0, m_created = 0.0;   // kg/s
    double g_created_hs = 0.0;   // created gas mass leaving at hs(T_g)
    // Solid.
    double s_stock_in = 0.0;     // stockline inflow as the scheme carries it
    double s_stock_hs_true = 0.0;// charged solid mass x hs_inlet
    double s_bottom_out = 0.0;   // leaving through the hearth floor (>= 0)
    double s_face_noncons = 0.0; // interior faces: inflow != neighbour's outflow
    double s_cp_resid = 0.0;
    double s_consumed = 0.0;     // enthalpy leaving with reacted/sunk mass (<= 0)
    double s_Q = 0.0, s_exch = 0.0, s_wall = 0.0;
    double s_csink = 0.0, s_vsink = 0.0;    // (<= 0)
    // Liquid stream: what the liquid gives the bed (consumed liquid at its
    // own enthalpy, less the liquid formed, plus the exchange), and the
    // liquid leaving the floor -- in total, and the part of it formed in the
    // floor cells themselves.
    double s_liq_in = 0.0;
    double l_floor_out = 0.0, l_floor_fresh = 0.0, m_l_floor = 0.0;
    double s_resid = 0.0;
    double m_stock_scheme = 0.0, m_stock_true = 0.0, m_bottom = 0.0;   // kg/s
    double m_solid_consumed = 0.0;   // -sum(src_solid) V, kg/s
    // Pseudo-time + relaxation storage released by this call's update:
    // sum (a_t + (1-w)/w a_P) (T_old - T_new).  Non-zero means the field is
    // still moving; the budget above then cannot close.
    double g_unsteady = 0.0, s_unsteady = 0.0;
    double g_dT_max = 0.0, s_dT_max = 0.0;     // largest |T_new - T_old|, K
    int    n_clamped = 0;                      // cells held at a T clamp
    int    s_dT_i = -1, s_dT_j = -1;           // where s_dT_max happened
    double s_dT_old = 0.0, s_dT_new = 0.0;
};
const EnergyBudget& lastEnergyBudget();

// EnergyResult::transient from the most recent solveEnergy call.
double lastEnergyTransient();

// Advance the coupled temperature fields.  dt_energy allows the caller to run
// the energy equation at a much larger pseudo-time step than the flow once the
// flow field has settled -- the standard energy-continuation trick.
EnergyResult solveEnergy(Fields& f, const Mesh& mesh, const Parameters& p,
                         const Raceway& rw, const Mask2D& gas_exit,
                         double relaxation, double dt_energy);

// Effective wall heat-transfer coefficient from the lining construction
// [W/(m^2 K)], referenced to the bed-side temperature.
double wallHeatTransferCoefficient(const Parameters& p);

}  // namespace bf2d

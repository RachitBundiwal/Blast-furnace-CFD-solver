// -----------------------------------------------------------------------------
//  SolverSpecies.hpp -- gas species transport, burden descent and solid phases.
//
//  Gas species are solved in conservative mass-fraction form,
//
//      d(eps rho Y_k)/dt + div(rho u Y_k) = S_k        [kg/(m^3 s)]
//
//  because with mass-balanced kinetics (sum S_k = 0 across gas and solid) the
//  discrete upwind equation preserves sum(Y_k) = 1 exactly, with no
//  renormalisation.  The public interface stays in mole fractions.
//
//  Solid descent
//  -------------
//  The Python model set the descent velocity kinematically from the total
//  burden mass flow divided by a constant 1800 kg/m^3 bulk density and the
//  local cross-section.  Three things follow from that which are wrong:
//
//   * Descent was independent of composition, although a coke-rich column is
//     five times lighter than an ore-rich one and therefore descends far
//     faster at equal mass flow.
//   * Descent was independent of consumption, so the burden did not accelerate
//     as coke gasified and oxygen was stripped from the ore -- yet that
//     acceleration is precisely what a real furnace shows between the throat
//     and the tuyeres.
//   * The deadman descended at the same rate as the active coke, which it
//     emphatically does not.
//
//  Here the descent velocity is obtained from solid-phase mass conservation,
//  integrated downward column by column, with a deadman retardation factor.
// -----------------------------------------------------------------------------
#pragma once

#include <array>
#include <vector>

#include "bf2d/Array2D.hpp"
#include "bf2d/Fields.hpp"
#include "bf2d/Mesh.hpp"
#include "bf2d/Parameters.hpp"
#include "bf2d/Raceway.hpp"

namespace bf2d {

// Coke-carbon budget of one solid solve [kg/s], positive = into the bed.
//
// Diagnostic only.  At a true conservative steady state
//     charge_in + reactions - bottom_out + phantom = 0
// with phantom = 0.  A non-zero phantom is carbon the discretisation itself
// is creating or destroying, and it is invisible in every other output.
struct CokeBudget {
    double charge_in    = 0.0;  // coke carbon entering at the stockline
    double reactions    = 0.0;  // all solid sources (negative = consumption)
    double hearth_sink  = 0.0;  // the raceway + dissolution sink alone (<= 0)
    double bottom_out   = 0.0;  // coke carbon leaving through the bottom face
    double phantom      = 0.0;  // pseudo-time + relaxation residual source
    double clipped      = 0.0;  // rate of inventory forgiven by c = max(x, 0)
    // Hearth sink: what was asked of the bed, and what it actually gave up.
    // The difference is a COKE DEFICIT -- carbon the raceway burnt that the
    // charge did not supply.  Under the per-iteration rebuild it was silently
    // created; with a carried inventory it is measured.
    double sink_demand  = 0.0;
    double sink_actual  = 0.0;

    // Phantom and clipping split by where they happen.
    double ph_deadend = 0.0, ph_deadman = 0.0, ph_hearth = 0.0, ph_other = 0.0;
    double cl_deadend = 0.0, cl_deadman = 0.0, cl_hearth = 0.0, cl_other = 0.0;
    int    n_deadend  = 0;
    // Coke carbon arriving at dead-end cells from above [kg/s].
    double into_deadend = 0.0;
};

// Charged mass flow of each solid phase into each stockline column [kg/s],
// indexed [column][phase].
//
// One function, used by both the descent integration and the transport, so the
// two can never disagree about what was charged.  The radial ore/coke
// distribution reshapes WHERE each phase enters but is normalised per phase, so
// it cannot change HOW MUCH enters: the column sums reproduce
// burdenSolidMass_kg_s(p) x burdenInletComposition(p) exactly.
std::vector<std::array<double, NSOLID> > columnCharge(const Mesh& mesh,
                                                      const Parameters& p);

// Budget from the most recent solveSolidPhases call.
const CokeBudget& lastCokeBudget();

// SpeciesResult::solid_transient from the most recent solveSolidPhases call.
double lastSolidTransient();

// What the descent integration did with the solid sources at its last call
// [kg/s].  "asked" is the consumption the kinetics and sinks requested of each
// phase (positive part only); "applied" is what the atom-conserving scaling let
// through.  The difference is consumption the gas side received but the
// descent flows never lost.
struct DescentStats {
    std::array<double, NSOLID> asked, applied, floor_out;
    double sink_asked = 0.0, sink_applied = 0.0;   // hearth carbon sink only
    int    n_scaled = 0;                           // cells with s_lim < 1
    DescentStats() { asked.fill(0.0); applied.fill(0.0); floor_out.fill(0.0); }
};
const DescentStats& lastDescentStats();

// The hearth carbon sink at the last kinetics update [kg C/s]: what raceway
// combustion and dissolution into the metal asked of the coke, and what the
// coke flow actually gave.  Written by Simulation, read by the plant balance.
struct HearthSinkStats {
    double comb_demand = 0.0, comb_applied = 0.0;
    double diss_demand = 0.0, diss_applied = 0.0;
};
HearthSinkStats& hearthSinkStats();

// The flow of each phase arriving in every cell of row j from the row above
// [kg/s]: out_above[s] is what leaves cell (s, j+1), spread over row j along
// the burden's streamtubes (Mesh::desc_src).  Inactive cells get nothing.
// The single routing rule the descent, the kinetics sweep, the energy
// equation and the PINN residuals all share.
void remapIntoRow(const Mesh& mesh, int j,
                  const std::vector<std::array<double, NSOLID> >& out_above,
                  std::vector<std::array<double, NSOLID> >& arriving);

// The same for one cell, from the descent flows stored in f.m_desc_ph (the
// charge at the top row), BEFORE any deflection around the deadman.
std::array<double, NSOLID> arrivingFromAbove(
        const Fields& f, const Mesh& mesh,
        const std::vector<std::array<double, NSOLID> >& charge, int i, int j);

// Share of a cell's non-coke outflow that leaves it as draining liquid, from
// its softening degree: 0 below sigma = 0.9, 1 at full melting, smooth in
// between.  The same blend sets the descent's packed-to-dripping velocity,
// decides what passes through the deadman, and splits the condensed outflow
// between the bed and the liquid stream in the energy equation.
inline double drainingShare(double sigma) {
    const double t = clampd((sigma - 0.90) / 0.10, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Fraction of the non-coke flow in each cell of row j that the deadman
// deflection passes on to the next cell east (0 outside the deadman).
std::vector<double> deadmanDeflectionShares(const Fields& f, const Mesh& mesh, int j);

// Unmelted burden cannot enter the deadman.  At every deadman cell of row j
// the non-coke flow present, insofar as it has not melted (judged by the
// softening of the cell above), moves outward to the next cell of the row,
// cascading to the first cell outside the deadman; coke is not moved.  The
// moved flow is added to (*lat)[ph](k, j) for the receiving cell k if lat is
// given; share[i], if given, is the fraction cell i passed on east.
void deflectAroundDeadman(const Fields& f, const Mesh& mesh, int j,
                          std::vector<std::array<double, NSOLID> >& flows,
                          std::array<Array2D, NSOLID>* lat,
                          std::vector<double>* share = nullptr);

struct SpeciesResult {
    double res_max      = 0.0;                 // worst normalised residual
    std::array<double, NGAS> res_gas;          // per-species residual
    std::array<double, NSOLID> res_solid;      // per-phase residual
    double mass_fraction_drift = 0.0;          // max |sum Y - 1| over the domain
    double solid_drift         = 0.0;          // max |sum f - 1| over the domain
    // Largest per-phase rate of inventory change through the pseudo-time and
    // relaxation terms, as a fraction of the total charge rate.
    double solid_transient     = 0.0;

    SpeciesResult() { res_gas.fill(0.0); res_solid.fill(0.0); }
};

// Charging composition of the burden, in solid mass fractions, derived from the
// ore/coke/flux rates and their analyses.
std::array<double, NSOLID> burdenInletComposition(const Parameters& p);

// Mass flow that the composition vector above actually represents [kg/s].
//
// This is NOT Parameters::totalBurden_kg_s(): the charged tonnage includes the
// coke volatiles, which never enter the bed as a tracked phase.  The flux
// carbonate CO2 and the burden moisture DO -- they ride in the lumped gangue
// phase until the drying and calcination bands release them (see
// burdenInletCompositionAt).  Multiplying the normalised composition by the raw
// tonnage inflates every phase by a few percent -- harmless for a mass fraction
// but not for an absolute enthalpy, where a 3% error on the oxide formation
// enthalpy of the charge is tens of megawatts.
double burdenSolidMass_kg_s(const Parameters& p);

// Radially-resolved charging composition, accounting for the ore/coke ratio
// profile set by the charging program.
std::array<double, NSOLID> burdenInletCompositionAt(const Parameters& p,
                                                    double r_over_R);

// Compute the burden descent velocity field from solid mass conservation.
void computeSolidDescent(Fields& f, const Mesh& mesh, const Parameters& p,
                         const Raceway& rw);

// Advance the six transported gas species.
//   dt is the pseudo-time step for this equation.  It is passed explicitly
//   rather than taken from p.dt so the orchestrator can run each equation at
//   the step its own physics needs -- see the note on solveSolidPhases.
SpeciesResult solveGasSpecies(Fields& f, const Mesh& mesh, const Parameters& p,
                              const Raceway& rw, const Mask2D& gas_exit,
                              double relaxation, double dt);

// Advance the six solid phases.
//
//   The burden takes five to six hours to descend the furnace, so a pseudo-
//   time step sized for the gas (0.25 s) advances the solids by 0.002% of
//   their journey per iteration: reaching steady state would need roughly
//   75,000 outer iterations.  Anything short of that leaves the solid field
//   pinned to its initial guess, and every quantity derived from it --
//   metallization, coke consumption, the cohesive-zone position -- reports
//   the initial condition rather than a solution.
//
//   The caller therefore raises dt for this equation by three to four orders
//   of magnitude once the flow has settled, which is the same continuation
//   the energy equation uses and is legitimate because only the steady state
//   is wanted.
SpeciesResult solveSolidPhases(Fields& f, const Mesh& mesh, const Parameters& p,
                               double relaxation, double dt);

}  // namespace bf2d

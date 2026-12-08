// -----------------------------------------------------------------------------
//  Closure.hpp -- close an operating point the way a furnace crew does.
//
//  A blast furnace is not run at a blast and coke rate picked in advance.  The
//  crew holds the hot metal at its target temperature by moving the fuel
//  rate, and the coke charged has to match what the furnace then burns.  A
//  model run at a fixed blast and coke rate does neither: too lean a charge
//  chills, too rich a one runs the hearth hundreds of kelvin hot, and both
//  "converge".  The PINN sweep sampled exactly such charges, and half its
//  cases came out chilled or overheated.
//
//  closeOperatingPoint() repeats the run, each pass starting from the last
//  pass's fields, and moves two levers:
//
//    blast rate   -> hot metal temperature  (more blast burns more carbon at
//                    the tuyeres: more heat per tonne, i.e. a higher fuel rate)
//    coke rate    -> coke balance           (deficit - surplus = 0)
//
//  The blast is found by a bracketing secant (regula falsi, Illinois), so it
//  cannot oscillate; until a bracket exists each step is limited.  The coke
//  rate moves with the blast by the tuyere stoichiometry -- each extra Nm3 of
//  blast burns (2 x_O2 + x_H2O) mol of carbon -- plus a damped correction for
//  the measured imbalance.  With the thermal closure off it reduces to the
//  coke-only closure of --close-carbon (CokeClosure.hpp).
// -----------------------------------------------------------------------------
#pragma once

#include <iosfwd>
#include <memory>

#include "bf2d/Mesh.hpp"
#include "bf2d/Parameters.hpp"
#include "bf2d/Simulation.hpp"

namespace bf2d {

struct ClosureSpec {
    bool   thermal = false;          // move the blast to hit the hot-metal target
    bool   carbon  = true;           // move the coke rate to close the coke balance
    double hm_target_C = 1500.0;     // hot-metal (floor liquid) target [C]
    double hm_tol_K = 15.0;          // accepted |HMT - target|
    double coke_tol_kg_tHM = 2.0;    // accepted |deficit - surplus|
    int    max_pass = 8;
    double max_blast_step = 0.20;    // largest fractional blast move per pass
    double min_blast_frac = 0.5;     // blast stays within [min, max] x the start
    double max_blast_frac = 1.6;

    // Flame temperature (round 8).  Moving the blast at a fixed coal rate per
    // tonne moves the flame -- more wind, the same coal, a hotter raceway --
    // and a crew does not let it: the coal rate goes with the wind.  On, each
    // pass's coal rate is re-set to keep the raceway flame in [raft_lo_C,
    // raft_hi_C] (within [pci_min, pci_max], then by the blast moisture), and
    // the coke rate gives way to the coal by their carbon at the tuyeres.
    bool   hold_raft = false;
    double raft_lo_C = 2050.0, raft_hi_C = 2300.0;
    double pci_min = 0.0, pci_max = 250.0;            // kg/tHM
    double moisture_min = 3.0, moisture_max = 60.0;   // g/Nm3
};

// Raceway adiabatic flame temperature of an operating point [C], from the
// raceway balance alone (no field solve); the mesh fixes the tuyere faces.
// The coke burnt enters at T_coke [K]: a converged run's own value
// (Simulation::cokeTuyereTemperature) when there is one -- the solver's
// raceway takes coke far hotter than the 1500 C default, and in the round-8
// sweep check the default read the flame 75-85 K low (2300 for 2373-2383).
double flameTemperatureC(const Mesh& mesh, const Parameters& p,
                         double T_coke = 1773.15);

// Move p's coal rate (then its blast moisture) until the flame is inside
// spec's window, the blast unchanged.  Returns whether it got there.
bool holdFlameTemperature(const Mesh& mesh, Parameters& p, const ClosureSpec& spec,
                          double T_coke = 1773.15);

struct ClosureOutcome {
    Parameters p;                       // operating point of the last pass
    SimulationResult res;               // its result
    std::unique_ptr<Simulation> sim;    // and its fields
    int  passes = 0;
    bool met = false;                   // every active target within tolerance
};

// Run p, then adjust and re-run until the targets in spec are met or
// spec.max_pass passes are spent.  Progress lines go to log if given.
// start, if given, warm-starts the first pass (a resumed checkpoint); rc, if
// given, is handed to every pass -- checkpoints are then of the pass running,
// and a paused pass ends the closure with res.paused set.
ClosureOutcome closeOperatingPoint(const Parameters& p, const ClosureSpec& spec,
                                   std::ostream* log,
                                   const Simulation* start = nullptr,
                                   const RunControl* rc = nullptr);

}  // namespace bf2d

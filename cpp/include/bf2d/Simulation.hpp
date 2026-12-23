// -----------------------------------------------------------------------------
//  Simulation.hpp -- top-level driver.
//
//  Outer Picard loop, one pass per iteration:
//
//    1. thermophysical properties from the current fields
//    2. cohesive zone -> effective voidage, particle size, liquid hold-up
//    3. reaction kinetics -> species, solid and energy sources
//    4. Darcy-Forchheimer pressure / velocity solve
//    5. burden descent from solid mass conservation
//    6. gas species transport
//    7. solid phase transport
//    8. coupled gas + solid energy solve
//    9. raceway thermal balance refreshed against the new production estimate
//   10. residuals, adaptive relaxation, convergence test
//
//  Step 9 closes a loop the Python version did not have: PCI rate is quoted per
//  tonne of hot metal, hot metal rate depends on how far the burden is reduced,
//  and how far it is reduced depends on the raceway flame temperature that PCI
//  affects.  Iterating that loop is what makes the model genuinely predictive
//  of output rather than merely descriptive of a prescribed input.
// -----------------------------------------------------------------------------
#pragma once

#include <functional>
#include <memory>
#include <string>

#include "bf2d/Fields.hpp"
#include "bf2d/Mesh.hpp"
#include "bf2d/Parameters.hpp"
#include "bf2d/PlantOutput.hpp"
#include "bf2d/Raceway.hpp"
#include "bf2d/Residuals.hpp"

namespace bf2d {

class Simulation;

struct SimulationResult {
    bool   converged      = false;
    // Stopped on request (Ctrl+C or a pause file) at the end of a complete
    // iteration; the state can be saved and continued (Checkpoint.hpp).
    bool   paused         = false;
    // A step threw or a field went non-finite: no solution, and no checkpoint
    // is written over the last good one.
    bool   failed         = false;
    int    iterations     = 0;      // all iterations of the case, every session
    double worst_residual = 0.0;
    double wall_clock_s   = 0.0;    // solver time of the case, every session
    PlantPrediction prediction;
    ResidualHistory history;
};

// Everything the outer loop carries from one iteration to the next.  With it
// a run can be saved (Checkpoint.hpp) and continued exactly where it stopped:
// the continuation reproduces an uninterrupted run bit for bit.  The raceway
// is not stored -- it is rebuilt from the parameters, the production estimate
// and the coke temperature, which is exactly how the loop maintains it.
struct SimulationState {
    int nr = 0, nz = 0;
    Mask2D active;                  // the mesh the fields belong to
    Fields fields;
    ResidualHistory history;
    double omega_momentum = 0.5, omega_energy = 0.5;   // omega_momentum: unused, keeps the file layout
    double omega_species  = 0.7, omega_solid  = 0.4;
    double hot_metal_estimate_kg_s = 25.0;
    double wall_loss_W   = 0.0;
    double T_coke_tuyere = 1773.15;
    double comb_T_num = 0.0, comb_T_den = 0.0;
    Array2D comb_applied;
    double wall_clock_s = 0.0;
    double hm_carbon_frac = 0.047;  // [C] the dissolution sink aims at
    int    last_rescale = -1000000; // iteration of the last charge scaling
};

// What run() does besides iterating: periodic checkpoints and pausing.
struct RunControl {
    // Call on_checkpoint every this many iterations of the case (0: never).
    int checkpoint_every = 0;
    std::function<void(const Simulation&)> on_checkpoint;
    // Stop at the end of the current iteration when requestPause() has been
    // called (the Ctrl+C handler) or when pause_file appears (it is then
    // removed).  Off, neither is looked at.
    bool allow_pause = false;
    std::string pause_file;
};

// Ask a running solve to pause at the end of its current iteration.  Only
// sets an atomic flag, so it is safe to call from a signal handler.
void requestPause();
bool pauseRequested();
void clearPauseRequest();

class Simulation {
public:
    explicit Simulation(const Parameters& p);

    // Warm start: a case at a nearby operating point (same geometry and mesh)
    // starts from another's converged fields instead of the seeded profile.
    // The raceway is rebuilt for THIS case's blast.  Used by the operating
    // point closures, where each pass differs from the last by a few percent
    // of blast or coke and a cold start would repeat most of the work.
    Simulation(const Parameters& p, const Simulation& warm);

    // Start from a saved state.  continue_run: the residual history, the
    // relaxation factors and the iteration count carry on, so a paused run
    // continues exactly as if it had never stopped (use it when p is the
    // state's own operating point).  Otherwise a warm start: the fields carry
    // on and convergence is tracked afresh, as it must be once an operating
    // input has changed.  Throws std::runtime_error if the state belongs to a
    // different mesh or furnace profile.
    // saved_mesh: the mesh the state was computed on, when it differs from p's
    // (a warm start only): every cell takes the nearest saved cell's values.
    Simulation(const Parameters& p, const SimulationState& s, bool continue_run,
               const Mesh* saved_mesh = nullptr);

    // The state to save in a checkpoint.
    SimulationState exportState() const;

    // Run the outer loop to convergence, to max_outer_iter iterations of the
    // case (counting those of earlier sessions when continued), or until
    // paused.
    SimulationResult run(const RunControl& rc = RunControl());

    // Outer iterations done so far, every session.
    int iterationsDone() const { return static_cast<int>(history_.size()); }

    // One outer iteration; exposed so diagnostics can step the solver manually.
    ResidualSnapshot step(int iteration);

    const Fields&     fields()  const { return f_; }
    const Mesh&       mesh()    const { return mesh_; }
    const Raceway&    raceway() const { return rw_; }
    // Temperature of the coke the raceway burns, as the flame balance takes it [K].
    double cokeTuyereTemperature() const { return T_coke_tuyere_; }
    const Parameters& params()  const { return p_; }
    const Mask2D&     gasExit() const { return gas_exit_; }
    double            wallLossW() const { return wall_loss_W_; }

    PlantPrediction predict() const;

private:
    void initialiseFields();
    void buildGasExitMask();
    void updateProperties(bool bulk_only = false);
    void updateCohesiveZone();
    void updateKinetics();
    void adaptRelaxation();
    void logIteration(const ResidualSnapshot& s) const;

    Parameters p_;
    Mesh       mesh_;
    Raceway    rw_;
    Fields     f_;
    Mask2D     gas_exit_;
    ResidualHistory history_;

    double omega_energy_   = 0.5;
    double omega_species_  = 0.7;
    double omega_solid_    = 0.4;

    double hot_metal_estimate_kg_s_ = 25.0;
    double wall_loss_W_ = 0.0;
    double T_coke_tuyere_ = 1773.15;
    // Combustion-weighted temperature of the coke the raceway feed takes
    // (structured hearth), accumulated by updateKinetics.
    double comb_T_num_ = 0.0, comb_T_den_ = 0.0;
    // Combustion share of each cell's carbon sink at the previous iteration
    // [kg/(m3 s)], so a deadman column's own consumption can be told apart
    // from the coke it passed on to the raceway.
    Array2D comb_applied_;
    // Solver time spent on this case so far, every session [s].
    double wall_clock_s_ = 0.0;
    // Coke balance (production_from_blast): coke the hearth was short of,
    // less coke left over at the floor [kg C/s], and whether it is in tolerance.
    double carbon_imbalance_ = 0.0;
    bool   carbon_closed_ = true;
    // Carbon the metal dissolves (mass fraction): the predicted [C], relaxed
    // every 50 iterations, so the sink and the metal analysis agree.
    double hm_carbon_frac_ = 0.047;
    // Iteration of the last charge scaling: convergence waits 500 after it,
    // or it is declared while the fields still answer the new charge.
    int last_rescale_ = -1000000;
};

}  // namespace bf2d

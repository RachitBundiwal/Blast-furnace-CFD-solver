// -----------------------------------------------------------------------------
//  PinnExport.hpp -- training-data export for physics-informed neural networks.
//
//  A PINN is trained on two things: field samples, and the residuals of the
//  equations those fields are supposed to satisfy. Exporting only the fields
//  makes the network a curve fitter; exporting the residuals is what lets the
//  physics enter the loss. This module produces both, plus the geometric and
//  dimensionless context a network needs to generalise across operating points.
//
//  WHAT A PINN NEEDS THAT A REPORT DOES NOT
//  ----------------------------------------
//  * Pointwise PDE residuals. For every active cell, the discrete imbalance of
//    each governing equation in its own physical units, and normalised. These
//    are what a physics loss is compared against. If the solver's own residuals
//    are large somewhere, the network must not be asked to fit that region as
//    though it were truth -- so they are exported per cell, not just as norms.
//
//  * Non-dimensional coordinates and groups. Training in metres and kelvin
//    across cases with different furnace sizes and blast rates forces the
//    network to learn unit conversions instead of physics. Normalised position,
//    temperature and the governing dimensionless groups (Re, Pr, Pe, Nu, Sh,
//    Damkohler) transfer across the operating envelope.
//
//  * An honest quality flag per cell. Cells that hit a clamp, sit inside the
//    raceway void, or belong to an unconverged run are not data. They are
//    labelled so they can be weighted down or excluded rather than silently
//    poisoning the loss.
//
//  * Many operating points, not one. A single converged case teaches a network
//    nothing about sensitivity. The sweep writer produces a designed set.
//
//  UNITS ARE ALWAYS STATED IN THE HEADER ROW. Nothing here is normalised
//  silently: every normalised column is accompanied by the scale used, so the
//  export can be inverted.
// -----------------------------------------------------------------------------
#pragma once

#include <string>
#include <vector>

#include "bf2d/Fields.hpp"
#include "bf2d/Mesh.hpp"
#include "bf2d/Parameters.hpp"
#include "bf2d/PlantOutput.hpp"
#include "bf2d/Raceway.hpp"
#include "bf2d/Simulation.hpp"

namespace bf2d {

// Per-cell residuals of the governing equations, in physical units.
struct PdeResiduals {
    Array2D continuity;    // kg/s      div(rho u) - S_mass, per cell
    Array2D gas_energy;    // W         convection + exchange + reaction imbalance
    Array2D solid_energy;  // W
    Array2D species_CO;    // kg/s      representative species imbalance
    Array2D solid_carbon;  // kg/s
    Array2D quality;       // 0..1      1 = trustworthy, 0 = do not train on this

    // Scales used to normalise each of the above, so the export is invertible.
    double scale_continuity = 1.0;
    double scale_energy     = 1.0;
    double scale_species    = 1.0;

    void allocate(int nr, int nz);
};

// Evaluate the discrete residual of every governing equation, cell by cell.
PdeResiduals computePdeResiduals(const Fields& f, const Mesh& mesh,
                                 const Parameters& p, const Raceway& rw,
                                 const Mask2D& gas_exit);

// Per-cell dimensionless groups.
struct DimensionlessGroups {
    Array2D Re;       // particle Reynolds number
    Array2D Pr;       // Prandtl
    Array2D Pe_ax;    // axial thermal Peclet
    Array2D Nu;       // Nusselt (gas-solid)
    Array2D Sc;       // Schmidt
    Array2D Da_red;   // Damkohler: reduction rate vs convective supply
    Array2D Da_gas;   // Damkohler: gasification rate vs convective supply
    Array2D Fr;       // Froude, gas inertia vs bed weight
    void allocate(int nr, int nz);
};

DimensionlessGroups computeDimensionless(const Fields& f, const Mesh& mesh,
                                         const Parameters& p);

// Write the full per-cell training table: coordinates (physical and
// normalised), all state variables, all reaction rates, all residuals, all
// dimensionless groups, and the quality flag.
void writePinnCellData(const std::string& path, const Fields& f,
                       const Mesh& mesh, const Parameters& p,
                       const Raceway& rw, const PdeResiduals& res,
                       const DimensionlessGroups& nd, int case_id,
                       bool write_header);

// Write the operating-condition row for one case: every input the sweep varied
// plus every predicted output. One row per case; this is the table a surrogate
// or an inverse model trains on.
void writePinnCaseRow(const std::string& path, const Parameters& p,
                      const Raceway& rw, const SimulationResult& res,
                      int case_id, bool write_header);

// A machine-readable description of the export: column names, units and
// meanings. Written once alongside the data so the dataset is self-describing.
void writePinnManifest(const std::string& path, const Parameters& p,
                       const Mesh& mesh);

// ---------------------------------------------------------------------------
// Operating-envelope sweep
// ---------------------------------------------------------------------------
// The sweep samples SPECIFIC rates -- the quantities an operator actually
// sets -- and derives the absolute feed and blast rates from the element
// balance, rather than sampling absolute rates independently.
//
// Sampling blast and coke independently looks like better coverage but is not.
// Most of the resulting combinations are carbon-starved or carbon-surplus by
// large factors, so they are operating points no furnace can hold, and the
// solver converges them to a chilled or a flooded state. A network trained on
// that learns the shape of an inconsistency rather than the shape of a blast
// furnace. Deriving the blast rate from the oxygen the charged carbon needs
// keeps every sample on the reachable manifold, which is where the physics is.
struct SweepSpec {
    int    n_cases   = 32;
    unsigned seed    = 12345;
    bool   write_fields = true;   // per-cell tables as well as case rows

    // ---- Sampled: what an operator sets ----------------------------------
    double blast_temp_C_lo   = 1050.0, blast_temp_C_hi   = 1280.0;
    double o2_enrich_lo      = 0.00,   o2_enrich_hi      = 0.10;
    double moisture_lo       = 5.0,    moisture_hi       = 35.0;
    double pci_lo            = 0.0,    pci_hi            = 210.0;   // kg/tHM
    double coke_rate_lo      = 300.0,  coke_rate_hi      = 430.0;   // kg/tHM
    double productivity_lo   = 1.7,    productivity_hi   = 2.4;     // t/(m3 day)
    double ore_fe_lo         = 0.56,   ore_fe_hi         = 0.66;
    double oc_center_lo      = 1.8,    oc_center_hi      = 4.2;
    double oc_wall_lo        = 3.2,    oc_wall_hi        = 6.0;
    double ore_dia_lo        = 0.012,  ore_dia_hi        = 0.026;
    double coke_dia_lo       = 0.035,  coke_dia_hi       = 0.060;

    // Assumed gas utilisation used only to size the blast; the solver then
    // predicts the actual value, and the difference is a useful check.
    double eta_CO_design     = 0.48;
    // Slag basicity CaO/SiO2 the flux is sized to (round 8; sampled).  The
    // flux used to be sized to a slag RATE, which left the basicity to fall
    // where the gangue put it: 0.55-1.81 across one envelope, with sulphur
    // at 0.13 % at the low end.  Crews hold the basicity.
    double basicity_lo       = 1.05,   basicity_hi       = 1.25;

    // Carbon feasibility.  makeConsistentOperatingPoint sizes the blast on an
    // ASSUMED solution loss and has no knowledge of direct reduction or
    // dissolution, so a fair share of the cases it builds charge less coke
    // than the furnace then consumes -- 8 to 27 % of the coke carbon across the
    // envelope.  Such a case is not a steady state, and with the default solid
    // treatment the solver manufactures the missing coke, which shows up only
    // as a carbon-balance error.  Each case is therefore re-run with the
    // measured coke deficit added to its coke rate, until the deficit is under
    // the tolerance or the pass limit is reached.  The case row records the
    // final, feasible coke rate.
    bool   close_carbon       = true;
    int    coke_passes        = 3;
    double coke_tol_kg_tHM    = 2.0;

    // Thermal closure (round 7).  A furnace crew holds the hot metal at its
    // target by moving the fuel rate; a case run at a sampled fuel rate
    // instead comes out chilled (too lean) or hundreds of kelvin hot (too
    // rich), and the round-6 envelope produced both.  With this on, each
    // case's blast -- hence fuel rate -- is moved until the hot metal is at a
    // sampled target, and the coke rate closes the coke balance at the same
    // time (Closure.hpp).  The sampled coke rate then only seeds the search.
    bool   close_thermal      = true;
    double hm_target_lo       = 1470.0, hm_target_hi = 1540.0;   // C
    int    thermal_passes     = 8;

    // Flame-temperature window (round 8).  A sampled case whose raceway
    // flame falls outside it has its coal rate moved (up to pci_max), then
    // its blast moisture, until it is inside -- as a crew does -- and the
    // closure holds it there after every pass (ClosureSpec::hold_raft).
    bool   hold_raft          = true;
    double raft_lo_C          = 2050.0, raft_hi_C = 2300.0;
    double pci_max            = 250.0;    // kg/tHM
};

// Build a self-consistent operating point from specific rates.  Sets the ore,
// coke, flux and blast rates so that the carbon, oxygen and slag balances close
// for the requested productivity.  Exposed because it is equally useful for
// setting up a single case by hand.
Parameters makeConsistentOperatingPoint(const Parameters& base,
                                        double productivity_t_m3_day,
                                        double coke_kg_tHM,
                                        double pci_kg_tHM,
                                        double ore_fe_frac,
                                        double eta_CO_design,
                                        double slag_B2_target);

struct SweepResult {
    int n_requested = 0;
    int n_completed = 0;
    int n_converged = 0;
    int n_plausible = 0;      // completed with no plausibility warnings
    double wall_clock_s = 0.0;
};

// Run the sweep and write the dataset. base supplies everything the sweep does
// not vary (geometry, mesh, numerics).
SweepResult runSweep(const Parameters& base, const SweepSpec& spec,
                     const std::string& out_dir);

}  // namespace bf2d

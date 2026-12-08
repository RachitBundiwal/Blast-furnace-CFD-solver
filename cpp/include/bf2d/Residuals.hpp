// -----------------------------------------------------------------------------
//  Residuals.hpp -- per-equation convergence tracking.
//
//  Every residual here is a genuine  ||A x - b|| / ||b||  for the equation
//  named, or, for continuity, the normalised mass imbalance.  None of them is
//  an iteration-to-iteration difference.  That distinction matters: a change
//  metric goes to zero whenever the solver stops moving, including when it has
//  stalled short of a solution, so it can certify convergence that never
//  happened.
// -----------------------------------------------------------------------------
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace bf2d {

struct ResidualSnapshot {
    int    iteration   = 0;
    double continuity  = 0.0;
    double gas_energy  = 0.0;
    double solid_energy= 0.0;
    double species_max = 0.0;
    double solid_max   = 0.0;
    double energy_transient = 0.0;   // EnergyResult::transient

    // Carried along for the convergence log, not part of the residual test.
    double T_g_max     = 0.0;
    double T_top_gas   = 0.0;
    double metallization = 0.0;
    double eta_CO      = 0.0;
    double dP_bar      = 0.0;
    double mean_T_s    = 0.0;   // volume-weighted solid temperature, C
    double T_floor_liq = 0.0;   // iron and slag leaving the floor, C (0: none)
    double omega       = 0.0;

    double worst() const {
        return std::max(equationWorst(), energy_transient);
    }
    // The equation residuals alone, without the energy transient -- what the
    // relaxation adapts on.  The transient measures how far an iteration
    // MOVES the field, which grows with the relaxation factor itself; steering
    // the relaxation by it cut the factor whenever it rose, and kept it
    // bouncing between 0.1 and 0.9 (mean 0.26) long after the field had
    // stopped cycling.
    double equationWorst() const {
        double w = continuity;
        w = std::max(w, gas_energy);
        w = std::max(w, solid_energy);
        w = std::max(w, species_max);
        w = std::max(w, solid_max);
        return w;
    }
    bool allBelow(double tol) const { return worst() < tol; }
};

class ResidualHistory {
public:
    void add(const ResidualSnapshot& s) { snaps_.push_back(s); }
    std::size_t size() const { return snaps_.size(); }
    bool empty() const { return snaps_.empty(); }
    const ResidualSnapshot& latest() const { return snaps_.back(); }
    const std::vector<ResidualSnapshot>& all() const { return snaps_; }

    // True when the worst residual has failed to fall materially over the
    // window.  Used to trigger a relaxation change rather than to stop.
    bool isStalled(int window = 8, double factor = 0.97) const {
        if (static_cast<int>(snaps_.size()) < window + 1) return false;
        const std::size_t n = snaps_.size();
        const double baseline = snaps_[n - window - 1].equationWorst();
        if (baseline < 1e-14) return false;
        double best = 1e300;
        for (std::size_t k = n - window; k < n; ++k)
            best = std::min(best, snaps_[k].equationWorst());
        return best > factor * baseline;
    }

    bool isDiverging(int window = 4) const {
        if (static_cast<int>(snaps_.size()) < window) return false;
        const std::size_t n = snaps_.size();
        for (std::size_t k = n - window + 1; k < n; ++k)
            if (snaps_[k].equationWorst() <= snaps_[k - 1].equationWorst()) return false;
        return true;
    }

    // Converged only when every equation has been below tolerance for several
    // consecutive iterations -- one lucky iteration proves nothing.
    //
    // The equation residuals are held to tol; the energy transient to its own
    // tolerance (a fraction of the tuyere enthalpy), since it measures heat
    // still moving through storage rather than a scaled equation residual.
    //
    // And, when drift_K > 0, the volume-weighted solid temperature must have
    // moved by less than drift_K over the last drift_window iterations.  The
    // per-iteration transient cannot see a slow drift: a run at the reference
    // case met a 3 % transient after 3000 iterations while its hot metal was
    // still 170 K away from where it settled.
    //
    // The furnace-average temperature cannot see the hearth either: a warm
    // start converged in 1000 iterations while the liquid it discharges was
    // still moving 20-30 K -- the very quantity the thermal closure steers
    // on.  So with liquid_drift_K > 0 that must have settled as well.
    //
    // Settled means what is LEFT to come, not the last window's move: the
    // liquid relaxes over several windows, and a 5 K window drift then hid
    // 15 K more -- a closure pass after a small blast step converged at
    // 1001 iterations reading the hot metal of the step before (round 8).
    // Two successive windows, d1 then d2, give the ratio q = d1/d2 of a
    // first-order relaxation and what remains, d1 q/(1-q).  A drift below a
    // fifth of the tolerance is taken as noise.
    //
    // The same test holds the mean solid temperature (drift_K) and the
    // pressure drop (dp_drift_pct of it): a 96x120 run passed a plain
    // one-window 3 K test at +2.6 K, its pressure drop +5 % per window and
    // both speeding up.
    bool converged(double tol, int consecutive = 5,
                   double transient_tol = -1.0,
                   double drift_K = -1.0, int drift_window = 1000,
                   double liquid_drift_K = -1.0, double dp_drift_pct = -1.0) const {
        if (static_cast<int>(snaps_.size()) < consecutive) return false;
        const double tt = (transient_tol > 0.0) ? transient_tol : tol;
        for (std::size_t k = snaps_.size() - consecutive; k < snaps_.size(); ++k) {
            if (snaps_[k].equationWorst() >= tol) return false;
            if (snaps_[k].energy_transient >= tt) return false;
        }
        return settled(&ResidualSnapshot::mean_T_s, drift_K, drift_window)
            && settled(&ResidualSnapshot::T_floor_liq, liquid_drift_K, drift_window)
            && settled(&ResidualSnapshot::dP_bar, dp_drift_pct * 0.01 * snaps_.back().dP_bar, drift_window);
    }
    // What is left to come of one monitor is below tol (tol <= 0: not tested).
    bool settled(double ResidualSnapshot::*m, double tol, int w) const {
        const std::size_t n = snaps_.size();
        if (tol <= 0.0) return true;
        if (n <= std::size_t(2 * w)) return false;
        const double a = snaps_[n - 1].*m, b = snaps_[n - 1 - w].*m, c = snaps_[n - 1 - 2 * w].*m;
        if (a <= 0.0 || b <= 0.0 || c <= 0.0) return true;   // not there yet (no liquid)
        const double d1 = a - b, d2 = b - c, q = (std::fabs(d2) > 1e-12) ? d1 / d2 : 0.0;
        if (std::fabs(d1) >= tol) return false;
        if (std::fabs(d1) < 0.2 * tol) return true;                  // noise
        return q < 0.95 && (q <= 0.0 || std::fabs(d1 * q / (1.0 - q)) < tol);   // relaxing, little left
    }

private:
    std::vector<ResidualSnapshot> snaps_;
};

}  // namespace bf2d

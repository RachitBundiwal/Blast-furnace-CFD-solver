#include "bf2d/Closure.hpp"

#include <algorithm>
#include <cmath>
#include <ostream>

#include "bf2d/Constants.hpp"
#include "bf2d/CokeClosure.hpp"
#include "bf2d/Raceway.hpp"

namespace bf2d {

namespace {

// Root bracket for HMT(blast) - target, Illinois variant of regula falsi.
struct BlastSearch {
    bool   has_lo = false, has_hi = false;   // lo: too cold, hi: too hot
    double B_lo = 0.0, e_lo = 0.0, B_hi = 0.0, e_hi = 0.0;
    int    last_side = 0;                    // -1 lo replaced, +1 hi replaced
    bool   has_prev = false;
    double B_prev = 0.0, e_prev = 0.0;

    void record(double B, double e) {
        if (e > 0.0) {
            if (last_side == +1 && has_lo) e_lo *= 0.5;   // Illinois
            B_hi = B; e_hi = e; has_hi = true; last_side = +1;
        } else {
            if (last_side == -1 && has_hi) e_hi *= 0.5;
            B_lo = B; e_lo = e; has_lo = true; last_side = -1;
        }
    }
};

}  // namespace

double flameTemperatureC(const Mesh& mesh, const Parameters& q, double T_coke) {
    const double hm = q.ore_rate_kg_s * q.ore_fe_content_mass / 0.945;
    return buildRaceway(mesh, q, hm, T_coke).T_flame - 273.15;
}

bool holdFlameTemperature(const Mesh& mesh, Parameters& p, const ClosureSpec& s,
                          double T_coke) {
    auto inWindow = [&](double T) {
        return T >= s.raft_lo_C - 1.0 && T <= s.raft_hi_C + 1.0;
    };
    double T = flameTemperatureC(mesh, p, T_coke);
    if (inWindow(T)) return true;

    // Coal first: the flame falls as the coal rate rises.
    const double target = (T > s.raft_hi_C) ? s.raft_hi_C : s.raft_lo_C;
    Parameters q = p;
    auto at = [&](double pci) { q.pci_rate_kg_tHM = pci; return flameTemperatureC(mesh, q, T_coke); };
    double lo = s.pci_min, hi = s.pci_max;
    if ((at(lo) - target) * (at(hi) - target) <= 0.0) {
        for (int it = 0; it < 40; ++it) {
            const double mid = 0.5 * (lo + hi);
            if (at(mid) > target) lo = mid; else hi = mid;
        }
        p.pci_rate_kg_tHM = 0.5 * (lo + hi);
    } else {
        p.pci_rate_kg_tHM = (T > s.raft_hi_C) ? s.pci_max : s.pci_min;
    }

    // Then the blast moisture, once the coal is at a limit.
    for (int it = 0; it < 40; ++it) {
        T = flameTemperatureC(mesh, p, T_coke);
        if (inWindow(T)) return true;
        const double m = clampd(p.blast_moisture_gpm3 + ((T > s.raft_hi_C) ? 2.0 : -2.0),
                                s.moisture_min, s.moisture_max);
        if (m == p.blast_moisture_gpm3) break;
        p.blast_moisture_gpm3 = m;
    }
    return inWindow(flameTemperatureC(mesh, p, T_coke));
}

ClosureOutcome closeOperatingPoint(const Parameters& p0, const ClosureSpec& spec,
                                   std::ostream* log, const Simulation* start,
                                   const RunControl* rc) {
    ClosureOutcome out;
    Parameters p = p0;
    const double B0 = p0.blast_rate_Nm3_min;
    const bool two_sided = p.descent_flux_energy && !p.persist_solid_inventory;
    const Mesh mesh0 = buildMesh(p0);
    if (spec.hold_raft) holdFlameTemperature(mesh0, p, spec);

    BlastSearch bs;
    CokeClosure coke_only;
    std::unique_ptr<Simulation> prev;

    for (int pass = 0; pass < spec.max_pass; ++pass) {
        const Simulation* warm = prev ? prev.get() : start;
        std::unique_ptr<Simulation> sim(warm ? new Simulation(p, *warm)
                                             : new Simulation(p));
        SimulationResult res = rc ? sim->run(*rc) : sim->run();
        p = sim->params();   // the charge the pass ended on (production_from_blast scales it)
        if (res.paused) {
            if (log)
                *log << "closure paused in pass " << pass + 1 << " after "
                     << res.iterations << " iterations: blast "
                     << p.blast_rate_Nm3_min << " Nm3/min, coke "
                     << p.coke_rate_kg_s << " kg/s" << std::endl;
            out.passes = pass + 1;
            out.p = p;
            out.res = res;
            out.met = false;
            prev = std::move(sim);
            break;
        }
        const PlantPrediction& q = res.prediction;
        const double hm = q.hot_metal_kg_s;
        const double T  = q.hot_metal_temperature_C;
        const double eT = T - spec.hm_target_C;
        const double d  = q.coke_deficit_kg_tHM;
        const double s  = two_sided ? q.surplus_coke_kg_tHM : 0.0;
        const double net = d - s;

        const bool met_T = !spec.thermal || std::fabs(eT) <= spec.hm_tol_K;
        const bool met_C = !spec.carbon  || std::fabs(net) <= spec.coke_tol_kg_tHM;
        // The flame is held before each pass on the coke temperature the
        // last one saw; the pass it starts may still move it.  It counts only
        // if it converged within 25 K of the window.
        const bool met_F = !spec.hold_raft
            || (q.raft_C >= spec.raft_lo_C - 25.0 && q.raft_C <= spec.raft_hi_C + 25.0);
        // A pass far off its coke balance is starved (or flooded) of coke:
        // its hot metal says what the coke imbalance did, not what the blast
        // does.  Such a pass corrects the coke at the same blast and stays
        // out of the blast bracket.  Without this, a sweep case 14-16 kg/tHM
        // short of coke read 1409 and 1440 C, the bracket took 1440 C as the
        // cold end at 4156 Nm3/min, and pinned the blast there while the
        // same blast with the coke balanced ran at 1555 C.
        const bool coke_far = spec.thermal && spec.carbon
            && std::fabs(net) > 3.0 * spec.coke_tol_kg_tHM;

        if (log)
            *log << "closure pass " << pass + 1 << ": blast "
                 << p.blast_rate_Nm3_min << " Nm3/min, coke " << p.coke_rate_kg_s
                 << " kg/s -> hot metal " << T << " C (target "
                 << spec.hm_target_C << "), coke deficit " << d << ", surplus "
                 << s << " kg/tHM, " << (res.converged ? "converged" : "NOT converged")
                 << " in " << res.iterations << " iterations" << std::endl;

        out.passes = pass + 1;
        out.p = p;
        out.res = res;
        prev = std::move(sim);
        // A pass that did not converge proves nothing about its targets.
        out.met = met_T && met_C && met_F && res.converged;
        if (out.met) break;
        if (pass == spec.max_pass - 1) break;

        if (spec.thermal && p.production_from_blast && !met_T) {   // Jiao 2025: fuel rate, blast fixed
            const double x = p.coke_rate_kg_s / p.ore_rate_kg_s;  // coke per kg ore, kept by the scaling
            bs.record(x, eT);
            const double xn = (bs.has_lo && bs.has_hi) ? (bs.B_lo * bs.e_hi - bs.B_hi * bs.e_lo) / (bs.e_hi - bs.e_lo)
                                                       : x * (1.0 - eT / (1.2 * q.coke_rate_kg_tHM));   // ~1.1 K per kg/tHM measured
            p.coke_rate_kg_s = clampd(xn, 0.9 * x, 1.1 * x) * p.ore_rate_kg_s;   // flame hold below still applies
        }
        // ---- Blast ----------------------------------------------------------
        const double B = p.blast_rate_Nm3_min;
        double B_new = B;
        if (spec.thermal && !met_T && !coke_far && !p.production_from_blast) {
            bs.record(B, eT);
            if (bs.has_lo && bs.has_hi && bs.e_hi - bs.e_lo > 1e-9) {
                B_new = (bs.B_lo * bs.e_hi - bs.B_hi * bs.e_lo) / (bs.e_hi - bs.e_lo);
            } else {
                // Not bracketed yet: the secant through the last two passes if
                // it slopes the right way (more blast, hotter), else an energy
                // estimate -- each Nm3/min of blast delivers ~2 MJ/Nm3 to the
                // lower zone, and the liquid carries ~850 J/(kg K).
                const double m_liq = std::max(hm + q.slag_kg_s, 1.0);
                const double slope_E = 2.0e6 / (60.0 * m_liq * 850.0);
                double slope = 0.0;   // K per Nm3/min
                if (bs.has_prev && std::fabs(B - bs.B_prev) > 1e-6)
                    slope = (eT - bs.e_prev) / (B - bs.B_prev);
                // The energy estimate is an upper bound (it gives the liquid
                // all the extra heat); measured slopes run ~1/6 of it (3400 ->
                // 3209 Nm3/min took 18 K off), so a fallback at the bound
                // crept 60 Nm3/min a pass.  A secant flatter than 0.15 of it
                // is noise between two passes and would send the blast to
                // the step limit: a 2 K difference once moved it 20 % and
                // chilled the hearth 250 K.
                if (!(slope > 1e-4)) slope = 0.2 * slope_E;
                slope = std::max(slope, 0.15 * slope_E);
                B_new = B - eT / slope;
            }
            const double step = spec.max_blast_step * B;
            B_new = clampd(B_new, B - step, B + step);
            B_new = clampd(B_new, spec.min_blast_frac * B0, spec.max_blast_frac * B0);
            bs.has_prev = true; bs.B_prev = B; bs.e_prev = eT;
        }

        // ---- Coke -----------------------------------------------------------
        double C_new = p.coke_rate_kg_s;
        if (spec.carbon || B_new != B) {
            if (!spec.thermal) {
                C_new = two_sided ? coke_only.next(p.coke_rate_kg_s, net, hm)
                                  : p.coke_rate_kg_s + d * hm / 1000.0;
            } else {
                // The tuyeres burn (2 x_O2 + x_H2O) mol of carbon per mol of
                // blast; the coke moves with the blast by that much, plus a
                // damped share of the imbalance just measured.
                const Raceway& rw = prev->raceway();
                const double kgC_per_Nm3 = (2.0 * rw.x_blast[O2] + rw.x_blast[H2O])
                                         / MOL_VOL_NTP * MW_SOLID[C_coke];
                const double fc = std::max(p.coke_fixed_carbon, 0.1);
                C_new = p.coke_rate_kg_s
                      + (B_new - B) / 60.0 * kgC_per_Nm3 / fc
                      + (spec.carbon ? 0.8 * net * hm / 1000.0 : 0.0);
            }
            C_new = std::max(C_new, 0.3 * p.coke_rate_kg_s);
        }
        p.blast_rate_Nm3_min = B_new;
        p.coke_rate_kg_s = C_new;

        // ---- Coal: hold the flame at the new blast ---------------------------
        if (spec.hold_raft) {
            const double pci_old = p.pci_rate_kg_tHM;
            const double T_coke = prev->cokeTuyereTemperature();
            holdFlameTemperature(mesh0, p, spec, T_coke);
            // Coal carbon burnt at the tuyeres displaces coke carbon there.
            const double d_pci_kg_s = (p.pci_rate_kg_tHM - pci_old) * hm / 1000.0;
            const double fc = std::max(p.coke_fixed_carbon, 0.1);
            p.coke_rate_kg_s = std::max(p.coke_rate_kg_s
                - d_pci_kg_s * p.pci_carbon_mass_frac * p.pci_burnout / fc,
                0.3 * p.coke_rate_kg_s);
            if (log && std::fabs(p.pci_rate_kg_tHM - pci_old) > 1e-6)
                *log << "closure: coal " << pci_old << " -> " << p.pci_rate_kg_tHM
                     << " kg/tHM, moisture " << p.blast_moisture_gpm3
                     << " g/Nm3 to hold the flame at "
                     << flameTemperatureC(mesh0, p, T_coke) << " C" << std::endl;
        }
    }
    out.sim = std::move(prev);
    return out;
}

}  // namespace bf2d

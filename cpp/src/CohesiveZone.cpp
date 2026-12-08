#include "bf2d/CohesiveZone.hpp"

#include <algorithm>
#include <cmath>

namespace bf2d {

void localMeltingRange(const std::array<double, NSOLID>& f,
                       double metallization, const Parameters& p,
                       double& T_solidus, double& T_liquidus) {
    T_solidus  = p.softening_temperature;
    T_liquidus = p.melting_temperature;

    // Metallisation shift.  A particle that has already been reduced to metallic
    // iron has a far higher melting point (Fe melts at 1811 K) than a
    // wustite-rich one whose FeO-SiO2 eutectic runs at about 1450 K.  Every
    // softening-melting test shows the softening onset climbing with the degree
    // of reduction, which is why high-reducibility burden lowers the cohesive
    // zone and improves permeability above it.
    //
    // The shift is deliberately modest.  Softening-melting tests do show the
    // onset climbing with reduction degree, but making it large creates a
    // circularity in a coupled model: metallic ore softens later, so it stays
    // gas-permeable longer, so it metallizes further, so it softens later
    // still.  The furnace then arrives at its cohesive zone fully metallic,
    // the zone never tightens, and the pressure drop comes out at a third of
    // plant.  Raising this from 100 K to 260 K alone moved the predicted
    // pressure drop from 1.04 bar to 0.36.
    const double m = clampd(metallization, 0.0, 1.0);
    T_solidus  += p.solidus_metallization_shift * m;
    T_liquidus += p.liquidus_metallization_shift * m;

    // Slag chemistry shift.  A more basic slag (more CaO relative to SiO2)
    // melts higher, again pushing the cohesive zone down.
    const double f_gang = std::max(f[Gangue], 0.0);
    if (f_gang > 1e-6) {
        const double sio2 = p.gangue_sio2_fraction;
        const double cao  = clampd(1.0 - p.gangue_sio2_fraction
                                     - p.gangue_al2o3_fraction, 0.0, 1.0);
        const double B2 = cao / std::max(sio2, 1e-6);
        T_solidus  += clampd(90.0 * (B2 - 1.0), -120.0, 160.0);
        T_liquidus += clampd(70.0 * (B2 - 1.0), -100.0, 140.0);
    }

    if (T_liquidus < T_solidus + 40.0) T_liquidus = T_solidus + 40.0;
}

namespace {
// Ergun viscous shape function: resistance ~ (1-eps)^2 / eps^3.
inline double ergunShape(double eps) {
    const double e = clampd(eps, 0.02, 0.95);
    return (1.0 - e) * (1.0 - e) / (e * e * e);
}
}  // namespace

double flowPorosityFromResistance(double g_target) {
    // Monotone decreasing in eps, so bisection is safe and quick.
    double lo = 0.02, hi = 0.95;
    if (g_target <= ergunShape(hi)) return hi;
    if (g_target >= ergunShape(lo)) return lo;
    for (int it = 0; it < 40; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (ergunShape(mid) > g_target) lo = mid; else hi = mid;
    }
    return 0.5 * (lo + hi);
}

CohesiveResult evaluateCohesiveZone(double T_s,
                                    const std::array<double, NSOLID>& f,
                                    double eps_base, double dp_base,
                                    double metallization,
                                    const Parameters& p) {
    CohesiveResult out;
    out.eps_eff = eps_base;
    out.dp_eff  = dp_base;

    double T_sol = 0.0, T_liq = 0.0;
    localMeltingRange(f, metallization, p, T_sol, T_liq);

    const double sigma = clampd((T_s - T_sol) / std::max(T_liq - T_sol, 1.0),
                                0.0, 1.0);
    out.softening_degree = sigma;

    // ---- Coke-slit preservation -------------------------------------------
    // Softening collapses the void space of the ore layers only.  Coke does not
    // soften at any blast-furnace temperature, so a cell whose solids are
    // mostly coke keeps almost all of its permeability.  Working in volume
    // fraction (not mass fraction) matters: coke is five times lighter than
    // ore, so a 30% coke mass fraction is nearly 65% by volume.
    double v_coke = std::max(f[C_coke], 0.0) / RHO_TRUE_SOLID[C_coke];
    double v_tot  = v_coke;
    for (int ph = 0; ph < NSOLID; ++ph) {
        if (ph == C_coke) continue;
        v_tot += std::max(f[ph], 0.0) / RHO_TRUE_SOLID[ph];
    }
    const double phi_coke = (v_tot > 1e-12) ? v_coke / v_tot : 0.5;

    // Gas rising through the cohesive zone crosses alternating ore and coke
    // layers in SERIES, so the total resistance is dominated by the softened
    // ore layer even when coke occupies most of the volume.  The coke credit
    // is therefore sub-linear in coke volume fraction: only a cell that is
    // almost entirely coke -- a true coke slit -- keeps its permeability.
    // A linear blend (used previously) gave a half-coke cell three quarters
    // of the coke window, which makes the cohesive zone far too transparent.
    const double preserve = clampd(phi_coke * phi_coke * phi_coke, 0.0, 1.0);
    const double eps_soft_target = preserve * p.cz_porosity_coke_window
                                 + (1.0 - preserve) * p.cz_porosity_min;

    out.eps_eff = (1.0 - sigma) * eps_base + sigma * eps_soft_target;
    out.eps_eff = clampd(out.eps_eff, 0.03, 0.95);

    // ---- Flow resistance of the layered structure -------------------------
    // The ore layers collapse towards cz_porosity_min; the coke slits between
    // them keep the coke-window porosity.  Their resistances add in series,
    // weighted by how much of the path length each occupies.
    {
        const double eps_ore_layer =
            (1.0 - sigma) * eps_base + sigma * p.cz_porosity_min;
        const double eps_coke_layer =
            (1.0 - sigma) * eps_base + sigma * p.cz_porosity_coke_window;
        const double g_series = (1.0 - phi_coke) * ergunShape(eps_ore_layer)
                              + phi_coke * ergunShape(eps_coke_layer);
        out.eps_flow = flowPorosityFromResistance(g_series);
        // Never let the flow porosity exceed the volumetric one: a layered bed
        // is always harder to push gas through than its average suggests.
        out.eps_flow = std::min(out.eps_flow, out.eps_eff);
    }

    // ---- Particle size ----------------------------------------------------
    // Softened ore coalesces into large sticky lumps whose effective hydraulic
    // diameter falls, because the flow channels between them shrink even as the
    // lumps themselves grow.
    out.dp_eff = std::max(dp_base * (1.0 - 0.60 * sigma * (1.0 - preserve)),
                          4.0e-3);

    out.in_cz = (sigma > 0.05 && sigma < 0.995);

    // ---- Dripping zone -----------------------------------------------------
    // Once fully molten, iron and slag trickle down through the coke bed.  The
    // static hold-up of a coke packing is around 3-6% of the bed volume and the
    // dynamic hold-up adds a few percent more; both obstruct the rising gas.
    if (T_s >= T_liq) {
        out.in_dripping = true;
        // Only the non-coke solids melt and drip.
        const double melt_fraction = 1.0 - phi_coke;
        out.liquid_holdup = clampd(0.09 * melt_fraction, 0.0, 0.6 * out.eps_eff);
        // Below the cohesive zone the bed is coke only, so the voidage recovers
        // towards the coke packing value minus what the liquid occupies.
        const double eps_coke_bed = clampd(0.45 - 0.10 * (1.0 - phi_coke),
                                           0.25, 0.55);
        out.eps_eff = std::max(eps_coke_bed - out.liquid_holdup, 0.10);
        // Below the cohesive zone the bed is coke only, so it is no longer
        // layered and the flow porosity is simply the volumetric one.
        out.eps_flow = out.eps_eff;
        out.dp_eff  = std::max(dp_base, p.coke_diameter * 0.8);
    } else if (sigma > 0.5) {
        // Partially molten: primary slag has formed but has not yet drained.
        out.liquid_holdup = clampd(0.05 * (sigma - 0.5) * 2.0 * (1.0 - phi_coke),
                                   0.0, 0.5 * out.eps_eff);
    }

    return out;
}

}  // namespace bf2d

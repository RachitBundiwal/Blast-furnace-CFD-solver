#include "bf2d/LiquidStream.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "bf2d/CohesiveZone.hpp"
#include "bf2d/SolverSpecies.hpp"
#include "bf2d/Thermo.hpp"

namespace bf2d {

bool liquidStreamOn(const Parameters& p) {
    return p.liquid_stream && p.descent_flux_energy && !p.persist_solid_inventory;
}

namespace {

double flowTotal(const std::array<double, NSOLID>& m) {
    double t = 0.0;
    for (int ph = 0; ph < NSOLID; ++ph) t += std::max(m[ph], 0.0);
    return t;
}

void ensure(Array2D& a, int nr, int nz) {
    if (a.nr() != nr || a.nz() != nz) a.resize(nr, nz, 0.0);
    else a.fill(0.0);
}

}  // namespace

double flowEnthalpy(const std::array<double, NSOLID>& m, double T,
                    double T_sol, double T_liq) {
    const double tot = flowTotal(m);
    if (tot <= 0.0) return 0.0;
    std::array<double, NSOLID> c;
    for (int ph = 0; ph < NSOLID; ++ph) c[ph] = std::max(m[ph], 0.0);
    return tot * thermo::solidHSensibleMass(c.data(), T, T_sol, T_liq);
}

double flowTemperature(const std::array<double, NSOLID>& m, double H,
                       double T_sol, double T_liq, double T_guess) {
    const double tot = flowTotal(m);
    if (tot <= 1e-12) return T_guess;
    std::array<double, NSOLID> c;
    for (int ph = 0; ph < NSOLID; ++ph) c[ph] = std::max(m[ph], 0.0);
    const double target = H / tot;   // J/kg
    // h(T) rises monotonically; Newton safeguarded by bisection.
    double lo = 250.0, hi = 3200.0;
    double T = clampd(T_guess, lo + 1.0, hi - 1.0);
    for (int it = 0; it < 80; ++it) {
        const double r = thermo::solidHSensibleMass(c.data(), T, T_sol, T_liq) - target;
        if (std::fabs(r) <= 1e-7 * std::max(std::fabs(target), 1.0e4)) break;
        if (r > 0.0) hi = T; else lo = T;
        const double cp = thermo::solidCpMassApparent(c.data(), T, T_sol, T_liq);
        double Tn = T - r / std::max(cp, 1.0);
        if (!(Tn > lo && Tn < hi)) Tn = 0.5 * (lo + hi);
        T = Tn;
        if (hi - lo < 1e-7) break;
    }
    return T;
}

double floorLiquidTemperature(const Fields& f, const Mesh& mesh,
                              const Parameters& p, double* m_out) {
    double mT = 0.0, mm = 0.0;
    const bool on = liquidStreamOn(p);
    for (int j = 0; j < mesh.nz; ++j)
        for (int i = 0; i < mesh.nr; ++i) {
            if (!mesh.active(i, j) || !mesh.floor_out(i, j)) continue;
            double ml = 0.0;
            for (int ph = 0; ph < NSOLID; ++ph)
                if (ph != C_coke) ml += std::max(f.m_desc_ph[ph](i, j), 0.0);
            const double lam = on ? drainingShare(clampd(f.softening(i, j), 0.0, 1.0)) : 0.0;
            mT += ml * (lam * f.T_l(i, j) + (1.0 - lam) * f.T_s(i, j));
            mm += ml;
        }
    if (m_out) *m_out = mm;
    return (mm > 1e-9) ? mT / mm : 0.0;
}

void evaluateLiquidStream(const Fields& f, const Mesh& mesh, const Parameters& p,
                          LiquidStream& L) {
    const int nr = mesh.nr, nz = mesh.nz;
    L.on = liquidStreamOn(p);
    for (int ph = 0; ph < NSOLID; ++ph) {
        ensure(L.out[ph], nr, nz);
        ensure(L.pass[ph], nr, nz);
        ensure(L.fresh[ph], nr, nz);
        ensure(L.spent[ph], nr, nz);
        ensure(L.lat[ph], nr + 1, nz);
    }
    ensure(L.H_lat, nr + 1, nz);
    ensure(L.T_in, nr, nz);
    ensure(L.H_pass, nr, nz);
    ensure(L.H_spent, nr, nz);
    ensure(L.H_fresh, nr, nz);
    ensure(L.G, nr, nz);
    ensure(L.H_out, nr, nz);
    L.T_l = f.T_s;
    if (!L.on) return;

    // Melting range of every cell, as the energy equation takes it.
    Array2D Tsol(nr, nz, 1400.0), Tliq(nr, nz, 1700.0);
    for (int j = 0; j < nz; ++j)
        for (int i = 0; i < nr; ++i) {
            if (!mesh.active(i, j)) continue;
            std::array<double, NSOLID> fs;
            for (int ph = 0; ph < NSOLID; ++ph) fs[ph] = f.f_solid[ph](i, j);
            localMeltingRange(fs, f.metallization(i, j), p, Tsol(i, j), Tliq(i, j));
        }

    // The liquid each cell sends on: the draining share of its non-coke flow.
    for (int j = 0; j < nz; ++j)
        for (int i = 0; i < nr; ++i) {
            if (!mesh.active(i, j)) continue;
            const double lam = drainingShare(clampd(f.softening(i, j), 0.0, 1.0));
            for (int ph = 0; ph < NSOLID; ++ph)
                L.out[ph](i, j) = (ph == C_coke) ? 0.0
                                : lam * std::max(f.m_desc_ph[ph](i, j), 0.0);
        }

    // Two regimes.  Trickling through the dripping zone -- rivulets over a
    // small part of the coke, past channels the bosh gas takes, mostly
    // between the raceways in three dimensions -- the liquid exchanges
    // little heat (liquid_bed_htc).  Percolating slowly through the deadman
    // it is in long contact with the coke and takes its temperature
    // (liquid_hearth_htc).  The gas-free cells under the annular raceway are
    // NOT deadman: in an axisymmetric model they sit beneath a raceway that
    // runs all the way round, and conduction from it holds them near flame
    // temperature, which the liquid falling past them never meets in a
    // furnace whose raceways are separate jets.
    const double U_drip   = std::max(p.liquid_bed_htc, 0.0);
    const double U_hearth = std::max(p.liquid_hearth_htc, 0.0);
    std::vector<std::array<double, NSOLID> > arr(nr);
    std::vector<double> Harr(nr, 0.0);

    for (int j = nz - 1; j >= 0; --j) {
        // What reaches each cell of this row from the row above.
        for (int i = 0; i < nr; ++i) {
            arr[i].fill(0.0);
            Harr[i] = 0.0;
            if (!mesh.active(i, j) || j == nz - 1) continue;
            const std::vector<std::pair<int, double> >& src = mesh.desc_src[i + nr * j];
            for (std::size_t q = 0; q < src.size(); ++q) {
                const int s = src[q].first;
                const double w = src[q].second;
                for (int ph = 0; ph < NSOLID; ++ph) arr[i][ph] += w * L.out[ph](s, j + 1);
                Harr[i] += w * L.H_out(s, j + 1);
            }
        }
        // Deflected around the deadman with the burden it is mixed with, at
        // the enthalpy it arrived with: the same shares, in the same order,
        // as the descent applies to the total flow.
        if (p.hearth_structure) {
            const std::vector<double> sh = deadmanDeflectionShares(f, mesh, j);
            for (int i = 0; i + 1 < nr; ++i) {
                if (sh[i] <= 0.0) continue;
                const int k = i + 1;
                for (int ph = 0; ph < NSOLID; ++ph) {
                    if (ph == C_coke) continue;
                    const double d = sh[i] * arr[i][ph];
                    arr[i][ph] -= d;
                    arr[k][ph] += d;
                    L.lat[ph](k, j) += d;
                }
                const double dH = sh[i] * Harr[i];
                Harr[i] -= dH;
                Harr[k] += dH;
                L.H_lat(k, j) += dH;
            }
        }
        for (int i = 0; i < nr; ++i) {
            if (!mesh.active(i, j)) continue;
            const double Ts = f.T_s(i, j);
            const double tsol = Tsol(i, j), tliq = Tliq(i, j);
            std::array<double, NSOLID> pass, fresh, spent, outv;
            for (int ph = 0; ph < NSOLID; ++ph) {
                outv[ph]  = L.out[ph](i, j);
                pass[ph]  = std::min(std::max(arr[i][ph], 0.0), outv[ph]);
                fresh[ph] = outv[ph] - pass[ph];
                spent[ph] = std::max(arr[i][ph], 0.0) - pass[ph];
                L.pass[ph](i, j)  = pass[ph];
                L.fresh[ph](i, j) = fresh[ph];
                L.spent[ph](i, j) = spent[ph];
            }
            const double m_arr = flowTotal(arr[i]);
            const double T_in = (m_arr > 1e-12)
                ? flowTemperature(arr[i], Harr[i], tsol, tliq, Ts) : Ts;
            const double H_pass = flowEnthalpy(pass, T_in, tsol, tliq);
            L.T_in(i, j)    = T_in;
            L.H_pass(i, j)  = H_pass;
            L.H_spent(i, j) = Harr[i] - H_pass;      // exactly what is left

            double G = 0.0;
            const double m_pass = flowTotal(pass);
            const double U = mesh.is_deadman(i, j) ? U_hearth : U_drip;
            if (m_pass > 1e-12 && U > 0.0) {
                std::array<double, NSOLID> c = pass;
                const double cpm = m_pass * thermo::solidCpMassApparent(c.data(), T_in, tsol, tliq);
                const double ntu = U * mesh.vol(i, j) / std::max(cpm, 1e-9);
                G = (1.0 - std::exp(-ntu)) * cpm;
            }
            L.G(i, j) = G;

            // Liquid forms at its melting point, not at whatever a coarse
            // row of the mesh holds the bed at.
            const double H_fresh = flowEnthalpy(fresh, std::min(Ts, tliq), tsol, tliq);
            L.H_fresh(i, j) = H_fresh;
            const double H_out = H_pass + G * (Ts - T_in) + H_fresh;
            L.H_out(i, j) = H_out;
            L.T_l(i, j) = (flowTotal(outv) > 1e-12)
                ? flowTemperature(outv, H_out, tsol, tliq, Ts) : Ts;
        }
    }
}

}  // namespace bf2d

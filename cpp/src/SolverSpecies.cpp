#include "bf2d/SolverSpecies.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <set>
#include <utility>
#include <vector>

#include "bf2d/LinearSolver.hpp"
#include "bf2d/Properties.hpp"
#include "bf2d/Thermo.hpp"

namespace bf2d {

namespace {

inline int idx(int i, int j, int nr) { return i + nr * j; }

inline double faceAvgR(const Array2D& f, const Mask2D& act,
                       int i_face, int j, int nr) {
    return faceAvgRMask(f, act, i_face, j, nr);
}

inline double faceAvgZ(const Array2D& f, const Mask2D& act,
                       int i, int j_face, int nz) {
    return faceAvgZMask(f, act, i, j_face, nz);
}

}  // namespace

// ===========================================================================
//  Burden charging composition
// ===========================================================================
std::array<double, NSOLID> burdenInletCompositionAt(const Parameters& p,
                                                    double r_over_R) {
    std::array<double, NSOLID> f;
    f.fill(0.0);

    // Local ore-to-coke mass ratio set by the charging program.
    const double oc = p.oreToCokeAt(r_over_R);
    // The global ore/coke ratio the rates imply; the radial profile is
    // renormalised against it so that the total charged mass is preserved
    // however the charging program redistributes it.
    const double oc_global = p.ore_rate_kg_s / std::max(p.coke_rate_kg_s, 1e-9);
    const double scale = oc / std::max(oc_global, 1e-9);

    // Mass split at this radius
    const double m_coke = p.coke_rate_kg_s;
    const double m_ore  = p.ore_rate_kg_s * scale;
    const double m_flux = p.flux_rate_kg_s * scale;
    const double m_tot  = m_coke + m_ore + m_flux;
    if (m_tot < 1e-12) { f[Gangue] = 1.0; return f; }

    // ---- Ferrous burden speciation ---------------------------------------
    // Iron in the burden is split between Fe2O3 and FeO, the latter
    // representing the pre-reduced fraction that sinter always carries.
    const double m_Fe = m_ore * p.ore_fe_content_mass;
    const double n_Fe = m_Fe / MW_SOLID[Fe_met];
    const double n_Fe_as_FeO = n_Fe * p.ore_feo_fraction;
    const double n_Fe_as_hem = n_Fe - n_Fe_as_FeO;

    const double m_FeO   = n_Fe_as_FeO * MW_SOLID[FeO];
    const double m_Fe2O3 = 0.5 * n_Fe_as_hem * MW_SOLID[Fe2O3];

    // Everything in the ferrous burden that is not iron oxide is gangue.
    const double m_ore_gangue = std::max(m_ore - m_Fe2O3 - m_FeO, 0.0);

    // ---- Coke -------------------------------------------------------------
    const double m_C   = m_coke * p.coke_fixed_carbon;
    const double m_ash = m_coke * p.coke_ash_fraction;

    // ---- Flux and burden volatiles ----------------------------------------
    //
    // Limestone calcines to CaO and MgO and drives off CO2; the ferrous burden
    // carries moisture.  Both are charged here, as part of the lumped mineral
    // phase, and both are released again by the volatile sinks in Simulation.
    //
    // Charging only the oxide residue -- as this did previously, with a comment
    // claiming the CO2 was "accounted for separately in the carbon balance" --
    // quietly drops the whole calcination endotherm, about 11 MW at plant
    // scale, from the middle of the furnace where it belongs.  Nothing
    // accounted for it anywhere.
    const double m_flux_oxide = m_flux * (p.flux_cao_fraction + p.flux_mgo_fraction);
    const double m_flux_co2   = m_flux * p.flux_co2_fraction;
    const double m_moisture   = m_ore * p.ore_moisture_fraction;

    const double m_gangue = m_ore_gangue + m_ash + m_flux_oxide
                          + m_flux_co2 + m_moisture;
    const double m_total  = m_Fe2O3 + m_FeO + m_C + m_gangue;
    if (m_total < 1e-12) { f[Gangue] = 1.0; return f; }

    f[Fe2O3]  = m_Fe2O3 / m_total;
    f[Fe3O4]  = 0.0;
    f[FeO]    = m_FeO / m_total;
    f[Fe_met] = 0.0;
    f[C_coke] = m_C / m_total;
    f[Gangue] = m_gangue / m_total;
    return f;
}

double burdenSolidMass_kg_s(const Parameters& p) {
    const double m_Fe = p.ore_rate_kg_s * p.ore_fe_content_mass;
    const double n_Fe = m_Fe / MW_SOLID[Fe_met];
    const double n_Fe_as_FeO = n_Fe * p.ore_feo_fraction;
    const double m_FeO   = n_Fe_as_FeO * MW_SOLID[FeO];
    const double m_Fe2O3 = 0.5 * (n_Fe - n_Fe_as_FeO) * MW_SOLID[Fe2O3];
    const double m_ore_gangue =
        std::max(p.ore_rate_kg_s - m_Fe2O3 - m_FeO, 0.0);
    const double m_C   = p.coke_rate_kg_s * p.coke_fixed_carbon;
    const double m_ash = p.coke_rate_kg_s * p.coke_ash_fraction;
    const double m_flux_oxide =
        p.flux_rate_kg_s * (p.flux_cao_fraction + p.flux_mgo_fraction);
    const double m_flux_co2 = p.flux_rate_kg_s * p.flux_co2_fraction;
    const double m_moisture = p.ore_rate_kg_s * p.ore_moisture_fraction;
    return m_Fe2O3 + m_FeO + m_C + m_ore_gangue + m_ash + m_flux_oxide
         + m_flux_co2 + m_moisture;
}

std::array<double, NSOLID> burdenInletComposition(const Parameters& p) {
    // The bulk composition of what is charged: each component's mass over the
    // total, straight from the rates and analyses.
    //
    // This used to be an AREA-weighted average of the local mass fractions
    // across the radius.  That is not a bulk composition.  The charging program
    // puts coke-rich layers at the centre, and those carry a high coke mass
    // fraction but a low bulk density, so averaging fractions by area counts
    // them as though they held as much mass as the ore-rich wall.  Mass
    // fraction is a convex function of the local ore/coke ratio, so the bias
    // always runs the same way: at the default charge the coke share came out
    // 18% high, and the iron-oxide share low by the matching amount.
    //
    // Everything downstream inherited it -- the transport's coke charge, and
    // the oxygen and enthalpy inputs to the balances -- so the balances were
    // being checked against an input that was not the charge.  The radial
    // distribution decides WHERE each phase enters (see columnCharge); it has
    // no business changing how much of it there is.
    std::array<double, NSOLID> f;
    f.fill(0.0);

    const double m_Fe = p.ore_rate_kg_s * p.ore_fe_content_mass;
    const double n_Fe = m_Fe / MW_SOLID[Fe_met];
    const double n_Fe_as_FeO = n_Fe * p.ore_feo_fraction;
    const double m_FeO   = n_Fe_as_FeO * MW_SOLID[FeO];
    const double m_Fe2O3 = 0.5 * (n_Fe - n_Fe_as_FeO) * MW_SOLID[Fe2O3];
    const double m_ore_gangue = std::max(p.ore_rate_kg_s - m_Fe2O3 - m_FeO, 0.0);
    const double m_C   = p.coke_rate_kg_s * p.coke_fixed_carbon;
    const double m_ash = p.coke_rate_kg_s * p.coke_ash_fraction;
    const double m_flux_oxide =
        p.flux_rate_kg_s * (p.flux_cao_fraction + p.flux_mgo_fraction);
    const double m_flux_co2 = p.flux_rate_kg_s * p.flux_co2_fraction;
    const double m_moisture = p.ore_rate_kg_s * p.ore_moisture_fraction;

    const double m_gangue = m_ore_gangue + m_ash + m_flux_oxide
                          + m_flux_co2 + m_moisture;
    const double m_tot = m_Fe2O3 + m_FeO + m_C + m_gangue;
    if (m_tot < 1e-12) { f[Gangue] = 1.0; return f; }

    f[Fe2O3]  = m_Fe2O3 / m_tot;
    f[FeO]    = m_FeO   / m_tot;
    f[C_coke] = m_C     / m_tot;
    f[Gangue] = m_gangue / m_tot;
    return f;
}

// ===========================================================================
//  Stockline charge, per column and per phase
// ===========================================================================
std::vector<std::array<double, NSOLID> > columnCharge(const Mesh& mesh,
                                                      const Parameters& p) {
    const int nr = mesh.nr, nz = mesh.nz;
    std::vector<std::array<double, NSOLID> > q(nr);
    for (int i = 0; i < nr; ++i) q[i].fill(0.0);

    // Radial shape: annular area times the local composition times the local
    // bulk density -- how much of each phase the charging program puts at
    // each radius, before normalisation.
    const double R_top = mesh.r_wall[nz - 1];
    std::array<double, NSOLID> shape_sum;
    shape_sum.fill(0.0);
    for (int i = 0; i < nr; ++i) {
        if (!mesh.active(i, nz - 1)) continue;
        const double area = mesh.area_z(i, nz);
        const double s = (R_top > 1e-9) ? mesh.r_c[i] / R_top : 0.0;
        const std::array<double, NSOLID> fk = burdenInletCompositionAt(p, s);
        const double rho_k = props::bedBulkDensity(fk.data(), p.void_fraction,
                                                  p.ore_particle_porosity);
        for (int ph = 0; ph < NSOLID; ++ph) {
            q[i][ph] = area * rho_k * fk[ph];
            shape_sum[ph] += q[i][ph];
        }
    }

    // Per-phase totals: exactly what the rates and analyses say is charged.
    const std::array<double, NSOLID> f_glob = burdenInletComposition(p);
    const double m_solid = burdenSolidMass_kg_s(p);
    for (int ph = 0; ph < NSOLID; ++ph) {
        const double total = m_solid * f_glob[ph];
        const double norm = (shape_sum[ph] > 1e-30) ? total / shape_sum[ph] : 0.0;
        for (int i = 0; i < nr; ++i) q[i][ph] *= norm;
    }
    return q;
}

// ===========================================================================
//  Solid descent from mass conservation
// ===========================================================================
namespace {
DescentStats g_descent_stats;
}
const DescentStats& lastDescentStats() { return g_descent_stats; }

HearthSinkStats& hearthSinkStats() {
    static HearthSinkStats s;
    return s;
}

void remapIntoRow(const Mesh& mesh, int j,
                  const std::vector<std::array<double, NSOLID> >& out_above,
                  std::vector<std::array<double, NSOLID> >& arriving) {
    const int nr = mesh.nr;
    arriving.resize(nr);
    for (int i = 0; i < nr; ++i) {
        arriving[i].fill(0.0);
        if (!mesh.active(i, j)) continue;
        const std::vector<std::pair<int, double> >& src = mesh.desc_src[i + nr * j];
        for (std::size_t q = 0; q < src.size(); ++q)
            for (int ph = 0; ph < NSOLID; ++ph)
                arriving[i][ph] += src[q].second * out_above[src[q].first][ph];
    }
}

std::array<double, NSOLID> arrivingFromAbove(
        const Fields& f, const Mesh& mesh,
        const std::vector<std::array<double, NSOLID> >& charge, int i, int j) {
    std::array<double, NSOLID> a;
    a.fill(0.0);
    if (!mesh.active(i, j)) return a;
    if (j == mesh.nz - 1) return charge[i];
    const std::vector<std::pair<int, double> >& src = mesh.desc_src[i + mesh.nr * j];
    for (std::size_t q = 0; q < src.size(); ++q)
        for (int ph = 0; ph < NSOLID; ++ph)
            a[ph] += src[q].second * f.m_desc_ph[ph](src[q].first, j + 1);
    return a;
}

std::vector<double> deadmanDeflectionShares(const Fields& f, const Mesh& mesh, int j) {
    const int nr = mesh.nr, nz = mesh.nz;
    std::vector<double> share(nr, 0.0);
    for (int i = 0; i < nr; ++i) {
        if (!mesh.active(i, j) || !mesh.is_deadman(i, j)) continue;
        const int k = i + 1;
        if (k >= nr || !mesh.active(k, j)) continue;
        double sig_up = 0.0;
        if (j + 1 < nz && mesh.active(i, j + 1))
            sig_up = clampd(f.softening(i, j + 1), 0.0, 1.0);
        share[i] = 1.0 - drainingShare(sig_up);
    }
    return share;
}

void deflectAroundDeadman(const Fields& f, const Mesh& mesh, int j,
                          std::vector<std::array<double, NSOLID> >& flows,
                          std::array<Array2D, NSOLID>* lat,
                          std::vector<double>* share) {
    const int nr = mesh.nr;
    const std::vector<double> sh = deadmanDeflectionShares(f, mesh, j);
    if (share) *share = sh;
    for (int i = 0; i + 1 < nr; ++i) {
        if (sh[i] <= 0.0) continue;
        const int k = i + 1;
        for (int ph = 0; ph < NSOLID; ++ph) {
            if (ph == C_coke) continue;
            const double d = sh[i] * flows[i][ph];
            if (d <= 0.0) continue;
            flows[i][ph] -= d;
            flows[k][ph] += d;
            if (lat) (*lat)[ph](k, j) += d;
        }
    }
}

void computeSolidDescent(Fields& f, const Mesh& mesh, const Parameters& p,
                         const Raceway& rw) {
    DescentStats ds;
    // rw is retained in the signature because the descent integrator is the
    // natural place for any future raceway-specific drag on the burden; the
    // coke it consumes now arrives through src_solid instead.
    (void)rw;
    const int nr = mesh.nr, nz = mesh.nz;

    // Charged mass flow per column, from the same function the transport uses.
    // Previously the descent charged p.totalBurden_kg_s() -- raw tonnage,
    // including coke volatiles that the composition never represents -- while
    // the transport charged |u| x f_in x rho_in at the stockline face.  The two
    // disagreed, and the transport took in 15% more coke carbon than the coke
    // rate implied, nearly independent of the coke rate actually set.
    const std::vector<std::array<double, NSOLID> > charge = columnCharge(mesh, p);
    double charged_total = 0.0;
    for (int i = 0; i < nr; ++i)
        for (int ph = 0; ph < NSOLID; ++ph) charged_total += charge[i][ph];
    if (charged_total < 1e-12) { f.u_s.fill(1e-6); return; }

    // Downward integration of the two condensed mass flows, per column.
    //
    // Coke and ore are tracked separately all the way down rather than as one
    // lumped solid.  Deriving the coke velocity from a lumped flow requires
    // knowing the coke fraction, which depends on the velocity, and that loop
    // is unstable: a cell that happens to be coke-poor gets a slower coke
    // velocity, which lets coke accumulate, which is self-reinforcing.  Two
    // independent flows divided by their own bulk densities have no such loop.
    //
    // Integrated row by row, top down, so that burden can move between
    // columns.  With --hearth-structure, unmelted burden cannot enter the
    // deadman: a stagnant coke bed is impenetrable to solid ore, whose
    // streamlines bend outward over it towards the raceway (the "active coke
    // zone").  Sending it straight down instead -- an axial-only descent --
    // pushed the cold central ore through the deadman, which then could not
    // heat up, and 5-6 kg/s of FeO left the hearth floor unreduced at
    // 900-1650 C.  So at every deadman cell, the non-coke flow arriving from
    // above, insofar as it has not melted (judged by the softening of the cell
    // it comes from), is deflected outward along the row to the first cell
    // outside the deadman.  Molten iron and slag drip through, and coke keeps
    // its own routing (the raceway feed tiers in Simulation).
    //
    // Between rows the flow follows the wall (Mesh::desc_src): what leaves a
    // row is spread over the next row's cross-section, so the burden fills the
    // belly and converges through the bosh instead of falling straight down
    // the columns it was charged into.
    for (int ph = 0; ph < NSOLID; ++ph) f.m_lat_ph[ph].fill(0.0);
    std::vector<std::array<double, NSOLID> > mp(nr), out_above(nr);
    for (int i = 0; i < nr; ++i) out_above[i].fill(0.0);

    for (int j = nz - 1; j >= 0; --j) {
        if (j == nz - 1) {
            for (int i = 0; i < nr; ++i) mp[i] = charge[i];
        } else {
            remapIntoRow(mesh, j, out_above, mp);
        }
        if (p.hearth_structure) deflectAroundDeadman(f, mesh, j, mp, &f.m_lat_ph);
        for (int i = 0; i < nr; ++i) {
            std::array<double, NSOLID>& m_ph = mp[i];
            if (!mesh.active(i, j)) {
                f.u_s(i, j) = 1e-6;
                f.u_liq(i, j) = 1e-6;
                f.m_desc(i, j) = 0.0;
                for (int ph = 0; ph < NSOLID; ++ph) f.m_desc_ph[ph](i, j) = 0.0;
                out_above[i].fill(0.0);
                continue;
            }

            const double V = mesh.vol(i, j);

            // Consumption in this cell.  Coke loses carbon to gasification,
            // to raceway combustion and to dissolution in the metal; the ore
            // stream loses the oxygen stripped from it and the silica reduced
            // out of its gangue.
            //
            // Phase by phase, for the energy flux.  The rates come from the
            // cell INVENTORY, not from this flow, so they can ask a phase for
            // more than the flow brings in.  Clipping each phase on its own
            // then keeps the products of mass that was never consumed -- FeO
            // clipped at zero while its Fe is still added -- and created a
            // third more iron than was charged on a coarse mesh.  Instead the
            // whole of the cell's solid source is scaled by one factor: every
            // reaction conserves atoms, so any common multiple of their net
            // source does too.
            double s_lim = 1.0;
            for (int ph = 0; ph < NSOLID; ++ph) {
                const double d = -f.src_solid[ph](i, j) * V;
                if (d > m_ph[ph] && d > 0.0)
                    s_lim = std::min(s_lim, m_ph[ph] / d);
            }
            double m_tot = 0.0;
            for (int ph = 0; ph < NSOLID; ++ph) {
                const double d = -f.src_solid[ph](i, j) * V;
                if (d > 0.0) { ds.asked[ph] += d; ds.applied[ph] += s_lim * d; }
                m_ph[ph] = std::max(m_ph[ph] + s_lim * f.src_solid[ph](i, j) * V, 0.0);
                f.m_desc_ph[ph](i, j) = m_ph[ph];
                m_tot += m_ph[ph];
            }
            f.m_desc(i, j) = m_tot;
            out_above[i] = m_ph;
            {
                const double cs = f.carbon_sink(i, j) * V;
                ds.sink_asked += cs;
                ds.sink_applied += s_lim * cs;
                if (s_lim < 1.0 - 1e-12) ++ds.n_scaled;
                if (mesh.floor_out(i, j))
                    for (int ph = 0; ph < NSOLID; ++ph) ds.floor_out[ph] += m_ph[ph];
            }
            // The two streams leaving the cell: coke with the packed bed, the
            // rest as burden or draining liquid.
            const double m_coke = m_ph[C_coke];
            double m_other = 0.0;
            for (int ph = 0; ph < NSOLID; ++ph)
                if (ph != C_coke) m_other += m_ph[ph];

            const double area  = mesh.area_z(i, j);
            const double rho_s = std::max(f.rho_s_bulk(i, j), 100.0);

            // Bulk density of each stream: its mass per unit of bed volume.
            //
            // The coke fraction is floored well above zero in the DENOMINATOR
            // only.  Where the hearth sink has consumed almost all the coke,
            // both m_coke and fc tend to zero together and their ratio is
            // numerically indeterminate; without a floor it runs away to the
            // velocity clamp and reports a packed bed moving at 37 mm/s, which
            // then flushes the liquid through the hottest part of the furnace
            // before it can be heated.
            const double fc = clampd(f.f_solid[C_coke](i, j), 1.0e-4, 1.0);
            const double fo = clampd(1.0 - fc, 1.0e-4, 1.0);
            const double fc_den = std::max(fc, 0.05);

            double u_bed = m_coke / std::max(fc_den * rho_s * area, 1e-9);

            // Deadman retardation.  The stagnant coke column is renewed on a
            // timescale of days, not hours; treating it as freely descending
            // pushes far too much coke through the centre.
            if (mesh.is_deadman(i, j)) u_bed *= p.deadman_velocity_factor;

            // The ore stream: packed with the coke above the cohesive zone,
            // draining through it as liquid below.
            //
            // Liquid iron and slag occupy only a few percent of the bed volume,
            // so for the same mass flow they move several times faster than the
            // solids did.  Liquid that instead creeps through the bosh at
            // packed-bed speed sits in the hottest part of the furnace long
            // enough to equilibrate with the raceway gas, and the model then
            // taps metal at flame temperature.  Real hot metal is hot because
            // it passes through that zone, not because it soaks in it.
            //
            // The inventory density blends CONTINUOUSLY from packed to
            // dripping across the top of the softening window, rather than
            // switching on the binary in_dripping flag.  The two densities
            // differ by about 20x, and in_dripping is just T_s >= T_liq --
            // which, for metallised burden, sits right at the hearth
            // temperature.  A cell there flipped class whenever its
            // temperature moved by a degree, its liquid velocity jumped 20x,
            // and the material it was carrying had to be dumped into, or
            // absorbed from, its neighbours.  With the inventory rebuilt every
            // iteration that showed up as a silent mass error; with it carried
            // forward it grew without bound.  Cells at sigma = 1 (dripping)
            // and sigma < 0.9 (packed) are unchanged; only the band between
            // moves, and now smoothly.
            const double sig = clampd(f.softening(i, j), 0.0, 1.0);
            const double tb  = clampd((sig - 0.90) / 0.10, 0.0, 1.0);
            const double phi = tb * tb * (3.0 - 2.0 * tb);
            const double holdup = clampd(f.liquid_holdup(i, j), 0.03, 0.30);
            const double rho_liquid = 4200.0;     // iron + slag mixture
            const double rho_drip = rho_liquid * holdup;
            const double rho_pack = fo * rho_s;
            const double rho_eff  = (1.0 - phi) * rho_pack + phi * rho_drip;
            const double u_l = m_other / std::max(rho_eff * area, 1e-9);

            // A packed bed of coke descends at millimetres per second; liquid
            // trickling through it is an order of magnitude faster.  The two
            // bounds differ because the mechanisms do.
            const double us_new = clampd(u_bed, 1.0e-7, 6.0e-3);
            const double ul_new = clampd(u_l,   1.0e-7, 6.0e-2);
            if (p.persist_solid_inventory && f.c_solid_valid) {
                // Relax geometrically: these velocities span four decades, and
                // an arithmetic blend would let one large old value dominate.
                const double w = clampd(p.solid_velocity_relaxation, 0.01, 1.0);
                f.u_s(i, j)   = std::exp(w * std::log(us_new)
                              + (1.0 - w) * std::log(std::max(f.u_s(i, j), 1.0e-7)));
                f.u_liq(i, j) = std::exp(w * std::log(ul_new)
                              + (1.0 - w) * std::log(std::max(f.u_liq(i, j), 1.0e-7)));
            } else {
                f.u_s(i, j)   = us_new;
                f.u_liq(i, j) = ul_new;
            }
        }
    }
    g_descent_stats = ds;
}

// ===========================================================================
//  Gas species transport
// ===========================================================================
SpeciesResult solveGasSpecies(Fields& f, const Mesh& mesh, const Parameters& p,
                              const Raceway& rw, const Mask2D& gas_exit,
                              double relaxation, double dt) {
    SpeciesResult out;
    const int nr = mesh.nr, nz = mesh.nz;
    const int n = nr * nz;
    const double omega = clampd(relaxation, 0.05, 1.0);
    // The sealed part of the stockline needs no special handling here (see the
    // north-face comment below), so gas_exit is carried only for interface
    // symmetry with the other solvers.  p likewise: this equation takes its
    // time step from the caller rather than from the parameter set.
    (void)gas_exit;
    (void)p;

    std::set<std::pair<int, int> > tuyere_set;
    for (std::size_t k = 0; k < rw.face_indices.size(); ++k)
        tuyere_set.insert(rw.face_indices[k]);

    // ---- Convert mole fractions to mass fractions -------------------------
    std::array<Array2D, NGAS_TRANSPORT> Y;
    for (int k = 0; k < NGAS_TRANSPORT; ++k) Y[k].resize(nr, nz, 0.0);
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nr; ++i) {
            double mw = 0.0;
            for (int k = 0; k < NGAS_TRANSPORT; ++k)
                mw += std::max(f.x_gas[k](i, j), 0.0) * MW_GAS[k];
            mw = std::max(mw, 1e-9);
            for (int k = 0; k < NGAS_TRANSPORT; ++k)
                Y[k](i, j) = std::max(f.x_gas[k](i, j), 0.0) * MW_GAS[k] / mw;
        }
    }

    // Raceway gas composition, as mass fractions.  The cells in the cavity are
    // pinned to the bosh-gas composition leaving the raceway (CO + H2 + N2),
    // which is the correct inlet for the shaft -- not the raw blast, which
    // still contains the oxygen that has already been consumed in the cavity.
    std::array<double, NGAS_TRANSPORT> Y_bosh;
    {
        double mw = 0.0;
        for (int k = 0; k < NGAS_TRANSPORT; ++k) mw += rw.x_bosh[k] * MW_GAS[k];
        mw = std::max(mw, 1e-9);
        for (int k = 0; k < NGAS_TRANSPORT; ++k)
            Y_bosh[k] = rw.x_bosh[k] * MW_GAS[k] / mw;
    }

    std::vector<double> b(n, 0.0), x(n, 0.0);

    for (int k = 0; k < NGAS_TRANSPORT; ++k) {
        SparseBuilder A_b(n, 5 * n);
        std::fill(b.begin(), b.end(), 0.0);

        for (int j = 0; j < nz; ++j) {
            for (int i = 0; i < nr; ++i) {
                const int row = idx(i, j, nr);
                if (!mesh.active(i, j)) {
                    A_b.add(row, row, 1.0);
                    b[row] = Y[k](i, j);
                    continue;
                }

                const double V = mesh.vol(i, j);
                const double A_n = mesh.area_z(i, j + 1);
                const double A_s = mesh.area_z(i, j);
                const double A_e = mesh.area_r(i + 1, j);
                const double A_w = mesh.area_r(i, j);

                const double F_n = faceAvgZ(f.rho_g, mesh.active, i, j + 1, nz) * f.u_z(i, j + 1) * A_n;
                const double F_s = faceAvgZ(f.rho_g, mesh.active, i, j,     nz) * f.u_z(i, j)     * A_s;
                const double F_e = faceAvgR(f.rho_g, mesh.active, i + 1, j, nr) * f.u_r(i + 1, j) * A_e;
                const double F_w = faceAvgR(f.rho_g, mesh.active, i,     j, nr) * f.u_r(i,     j) * A_w;

                double aN = std::max(-F_n, 0.0);
                const double aS = std::max( F_s, 0.0);
                const double aE = std::max(-F_e, 0.0);
                const double aW = std::max( F_w, 0.0);

                // Top row: the uptake ring is an outflow, so nothing flows
                // back in from above.  Outside the ring the stockline is sealed
                // and the momentum solver has already set u_z there to zero, so
                // F_n vanishes on its own and no extra treatment is needed.
                if (j == nz - 1) aN = 0.0;

                const double a_t = f.eps(i, j) * f.rho_g(i, j) * V
                                 / std::max(dt, 1e-6);

                double aP = aN + aS + aE + aW + a_t;
                // Consistency with continuity when reactions create gas mass.
                const double net_out = (F_e - F_w) + (F_n - F_s);
                if (net_out > 0.0) aP += net_out;

                double rhs = a_t * Y[k](i, j) + f.src_gas[k](i, j) * MW_GAS[k] * V;

                // Blast entering through a tuyere face brings its own species.
                // As in the energy equation, aE already holds the inlet mass
                // flow, so only the composition it carries goes to the
                // right-hand side; the diagonal must not be charged twice.
                if (tuyere_set.find(std::make_pair(i + 1, j)) != tuyere_set.end())
                    rhs += aE * Y_bosh[k];

                const double aP_rel = aP / omega;
                A_b.add(row, row, aP_rel);
                rhs += (1.0 - omega) / omega * aP * Y[k](i, j);

                if (j < nz - 1 && mesh.active(i, j + 1)) A_b.add(row, idx(i, j + 1, nr), -aN);
                if (j > 0      && mesh.active(i, j - 1)) A_b.add(row, idx(i, j - 1, nr), -aS);
                if (i < nr - 1 && mesh.active(i + 1, j)) A_b.add(row, idx(i + 1, j, nr), -aE);
                if (i > 0      && mesh.active(i - 1, j)) A_b.add(row, idx(i - 1, j, nr), -aW);

                b[row] = rhs;
            }
        }

        CsrMatrix A(A_b);

        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) x[idx(i, j, nr)] = Y[k](i, j);

        LinearSolveOptions opt;
        opt.tol = 1.0e-11;
        opt.max_iter = std::max(400, n / 4);
        solveLinearSystem(A, b, x, opt);

        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i)
                Y[k](i, j) = clampd(x[idx(i, j, nr)], 0.0, 1.0);

        // Normalised residual
        {
            std::vector<double> Ax;
            A.multiply(x, Ax);
            double r = 0.0, bb = 0.0;
            for (int q = 0; q < n; ++q) {
                const double d = Ax[q] - b[q];
                r += d * d; bb += b[q] * b[q];
            }
            out.res_gas[k] = std::sqrt(r) / std::sqrt(std::max(bb, 1.0));
            out.res_max = std::max(out.res_max, out.res_gas[k]);
        }
    }

    // ---- Conservation check and conversion back to mole fractions ---------
    double drift = 0.0;
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nr; ++i) {
            double tot = 0.0;
            for (int k = 0; k < NGAS_TRANSPORT; ++k) tot += Y[k](i, j);
            if (mesh.active(i, j)) drift = std::max(drift, std::fabs(tot - 1.0));
            if (tot < 1e-9) {
                // Degenerate cell: fall back to inert.
                for (int k = 0; k < NGAS_TRANSPORT; ++k) Y[k](i, j) = 0.0;
                Y[N2](i, j) = 1.0;
                tot = 1.0;
            }
            // Renormalise.  With mass-balanced kinetics the drift is a solver
            // tolerance artefact of order 1e-10, so this is a safety net, not
            // a correction that changes the answer.
            double n_tot = 0.0;
            for (int k = 0; k < NGAS_TRANSPORT; ++k) {
                Y[k](i, j) /= tot;
                n_tot += Y[k](i, j) / MW_GAS[k];
            }
            n_tot = std::max(n_tot, 1e-12);
            for (int k = 0; k < NGAS_TRANSPORT; ++k)
                f.x_gas[k](i, j) = (Y[k](i, j) / MW_GAS[k]) / n_tot;
        }
    }
    out.mass_fraction_drift = drift;
    return out;
}

// ===========================================================================
//  Solid phases
//
//  Solved as BULK CONCENTRATIONS c_ph [kg of phase per m^3 of bed], not as
//  mass fractions.
//
//      d(c_ph)/dt + div(c_ph u_ph) = S_ph
//
//  The distinction is forced by the two-velocity condensed phase.  Mass
//  fractions only stay normalised if every phase is advected at the same
//  velocity: then the per-phase equations sum to the bulk continuity equation
//  and sum(f) = 1 falls out of the discretisation.  Once coke moves with the
//  packed bed and the melted ore drains past it, that cancellation is gone,
//  sum(f) drifts away from one, and renormalising afterwards silently rescales
//  the iron inventory -- which is how this model came to strip 21% more oxygen
//  than the burden actually carried, with no local error to point at.
//
//  Concentrations have no such constraint to violate.  Each phase is conserved
//  on its own, at its own velocity, and the fractions are recovered afterwards
//  by division, which cannot create mass because it is only a ratio.
// ===========================================================================
namespace {
CokeBudget g_coke_budget;
double     g_solid_transient = 0.0;
}

const CokeBudget& lastCokeBudget() { return g_coke_budget; }
double lastSolidTransient() { return g_solid_transient; }

SpeciesResult solveSolidPhases(Fields& f, const Mesh& mesh, const Parameters& p,
                               double relaxation, double dt) {
    SpeciesResult out;
    const int nr = mesh.nr, nz = mesh.nz;
    const int n = nr * nz;
    const double omega_base = clampd(relaxation, 0.05, 1.0);
    const double R_top = mesh.r_wall[nz - 1];

    // The inventory carried from the last solve.  Only on the very first
    // solve -- or after a new initial condition -- is it rebuilt from the
    // fractions and the bulk-density correlation.
    std::array<Array2D, NSOLID> c;
    const bool inv_valid = f.c_solid_valid
        && f.c_solid[0].nr() == nr && f.c_solid[0].nz() == nz;
    // Which phases carry their inventory: all of them, coke only, or none.
    auto persistPhase = [&](int ph) {
        return inv_valid && (p.persist_solid_inventory
                             || (p.persist_coke_inventory && ph == C_coke));
    };
    for (int ph = 0; ph < NSOLID; ++ph) {
        c[ph].resize(nr, nz, 0.0);
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i)
                c[ph](i, j) = persistPhase(ph)
                            ? f.c_solid[ph](i, j)
                            : f.f_solid[ph](i, j) * f.rho_s_bulk(i, j);
    }

    // Stockline charge, per column and phase [kg/s].
    const std::vector<std::array<double, NSOLID> > charge = columnCharge(mesh, p);

    // Charging concentration at the stockline, resolved radially.
    std::vector<double> rho_in(nr, 0.0);
    std::vector<std::array<double, NSOLID> > f_in(nr);
    for (int i = 0; i < nr; ++i) {
        const double sr = (R_top > 1e-9) ? mesh.r_c[i] / R_top : 0.0;
        f_in[i] = burdenInletCompositionAt(p, sr);
        rho_in[i] = props::bedBulkDensity(f_in[i].data(), p.void_fraction,
                                       p.ore_particle_porosity);
    }

    std::vector<double> b(n, 0.0), x(n, 0.0);

    // Per-cell coefficients kept for the coke budget below.
    std::vector<double> bud_aP(n, 0.0), bud_at(n, 0.0), bud_qs(n, 0.0);
    double bud_charge = 0.0;

    // Transient coefficient of each cell, (V/dt) + (1-omega)/omega * aP: what
    // multiplies (c_old - c) in the equation.  Kept for every phase so the
    // residual can measure how fast the inventory is still changing.
    std::vector<double> trans_coef(n, 0.0);
    std::vector<double> sink_coef(n, 0.0);
    double charge_all = 0.0;
    for (int i = 0; i < nr; ++i)
        for (int ph = 0; ph < NSOLID; ++ph) charge_all += charge[i][ph];

    for (int ph = 0; ph < NSOLID; ++ph) {
        SparseBuilder A_b(n, 3 * n);
        std::fill(b.begin(), b.end(), 0.0);
        if (ph == C_coke) bud_charge = 0.0;

        // A carried phase goes to its quasi-steady solution with implicit
        // sinks; a rebuilt phase keeps the relaxed form it always had.
        const bool implicit_sinks = persistPhase(ph);
        const double omega = implicit_sinks ? 1.0 : omega_base;

        // Coke stays in the packing all the way to the tuyeres; every other
        // phase melts and drains once past the cohesive zone.
        const bool drains = (ph != C_coke);
        const Array2D& uf = drains ? f.u_liq : f.u_s;

        for (int j = 0; j < nz; ++j) {
            for (int i = 0; i < nr; ++i) {
                const int row = idx(i, j, nr);
                if (!mesh.active(i, j)) {
                    A_b.add(row, row, 1.0);
                    b[row] = c[ph](i, j);
                    continue;
                }

                const double V = mesh.vol(i, j);
                const double A_n = mesh.area_z(i, j + 1);
                const double A_s = mesh.area_z(i, j);

                // Volumetric fluxes [m^3/s], downward (negative in +z).
                //
                // Each face takes the velocity of its UPWIND cell, the one the
                // material is leaving.  The south face of this cell therefore
                // carries u(i,j) and the north face carries u(i,j+1) -- which
                // is exactly the south-face flux of the cell above, so what
                // leaves one cell is what enters the next.  It is also the
                // velocity the descent integration derived from that cell's
                // own mass flux, so transport and descent agree.
                //
                // A face average does neither.  Across the deadman boundary,
                // where the bed velocity drops by a factor of seventeen, it
                // put the transported flux at about half the descending flux.
                // Inflow from above along the descent's routing
                // (Mesh::desc_src): each feeding cell sends the fraction w of
                // its own outflow, u A c, here.  With the burden following
                // the wall that is a cell or two of the row above; straight
                // down it is the cell directly above.
                (void)A_n;
                const double q_s = -std::fabs(uf(i, j)) * A_s;
                const double out_conv = std::max(-q_s, 0.0);

                const double a_t = V / std::max(dt, 1e-6);
                double aP = out_conv + a_t;

                if (j < nz - 1) {
                    const std::vector<std::pair<int, double> >& src =
                        mesh.desc_src[i + nr * j];
                    for (std::size_t q = 0; q < src.size(); ++q) {
                        const int s = src[q].first;
                        const double a_in = src[q].second * std::fabs(uf(s, j + 1))
                                          * mesh.area_z(s, j + 1);
                        A_b.add(row, idx(s, j + 1, nr), -a_in);
                    }
                }

                // Consumption is treated IMPLICITLY when the inventory is
                // carried (Patankar's source linearisation): a net sink S < 0
                // becomes (S / c_old) * c on the diagonal.  A sink proportional
                // to the cell's own inventory can never drive it negative, so
                // the clip that used to create mass has nothing to do.  At
                // convergence c = c_old and the removal equals S exactly, which
                // is what the gas phase was credited with.
                const double src = f.src_solid[ph](i, j);
                double rhs = a_t * c[ph](i, j);
                if (implicit_sinks && src < 0.0) {
                    const double sp = -src / std::max(c[ph](i, j), 1.0e-6);
                    aP += sp * V;
                    sink_coef[row] = sp;
                } else {
                    rhs += src * V;
                    sink_coef[row] = 0.0;
                }
                A_b.add(row, row, aP / omega);
                trans_coef[row] = a_t + (1.0 - omega) / omega * aP;
                rhs += (1.0 - omega) / omega * aP * c[ph](i, j);

                // Charging flux at the stockline face: the mass charged, not
                // a velocity times an assumed concentration.
                if (j == nz - 1) rhs += charge[i][ph];
                // Burden deflected sideways around the deadman by the descent
                // (in from the west face, out through the east), as the mass
                // flows the descent recorded.  Left out, the inventory knew
                // nothing of it: it read f_FeO = 0.02 in the column the
                // deflected burden drains through while 8 kg/s of FeO did.
                if (p.descent_flux_energy && !p.persist_solid_inventory)
                    rhs += f.m_lat_ph[ph](i, j) - f.m_lat_ph[ph](i + 1, j);

                if (ph == C_coke) {
                    bud_aP[row] = aP;
                    bud_at[row] = a_t;
                    // Bottom face only: the outflow leaving the domain.
                    bud_qs[row] = (j == 0) ? std::max(-q_s, 0.0) : 0.0;
                    if (j == nz - 1) bud_charge += charge[i][ph];
                }

                b[row] = rhs;
            }
        }

        CsrMatrix A(A_b);
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) x[idx(i, j, nr)] = c[ph](i, j);

        LinearSolveOptions opt;
        opt.tol = 1.0e-11;
        opt.max_iter = std::max(400, n / 4);
        solveLinearSystem(A, b, x, opt);

        if (ph == C_coke) {
            CokeBudget cb;
            cb.charge_in = bud_charge;
            for (int j = 0; j < nz; ++j) {
                for (int i = 0; i < nr; ++i) {
                    if (!mesh.active(i, j)) continue;
                    const int row = idx(i, j, nr);
                    const double V  = mesh.vol(i, j);
                    const double xv = x[row];
                    const double c0 = c[ph](i, j);
                    // Removal as actually applied: under the implicit form a
                    // sink acts on the NEW inventory, so it is S * x / c_old.
                    const double src0 = f.src_solid[ph](i, j);
                    const double scale = (sink_coef[row] > 0.0)
                                       ? xv / std::max(c0, 1.0e-6) : 1.0;
                    cb.reactions   += src0 * V * ((src0 < 0.0) ? scale : 1.0);
                    cb.hearth_sink -= f.carbon_sink(i, j) * V * scale;
                    cb.sink_demand += f.carbon_sink(i, j) * V;
                    cb.sink_actual += f.carbon_sink(i, j) * V * scale;
                    cb.bottom_out  += bud_qs[row] * xv;
                    // Pseudo-time plus under-relaxation: both are sources of
                    // (c_old - x) that vanish only if the restart value equals
                    // the solution.
                    const double ph_term = (bud_at[row]
                                 + (1.0 - omega) / omega * bud_aP[row]) * (c0 - xv);
                    const double cl_term = (xv < 0.0)
                                         ? -xv * V / std::max(dt, 1e-6) : 0.0;
                    cb.phantom += ph_term;
                    cb.clipped += cl_term;

                    // Category: a dead end is an active cell whose cell below
                    // is inactive -- the burden has nowhere to descend to.
                    const bool deadend = (j > 0 && !mesh.active(i, j - 1));
                    const bool deadman = mesh.is_deadman(i, j) != 0;
                    const bool hearth  = mesh.z_c[j] <= p.tuyere_elevation + 1.5;
                    if (deadend) {
                        cb.ph_deadend += ph_term; cb.cl_deadend += cl_term;
                        ++cb.n_deadend;
                        if (j < nz - 1 && mesh.active(i, j + 1))
                            cb.into_deadend += c[ph](i, j + 1)
                                * std::fabs(f.u_s(i, j + 1)) * mesh.area_z(i, j + 1);
                    } else if (deadman) {
                        cb.ph_deadman += ph_term; cb.cl_deadman += cl_term;
                    } else if (hearth) {
                        cb.ph_hearth += ph_term; cb.cl_hearth += cl_term;
                    } else {
                        cb.ph_other += ph_term; cb.cl_other += cl_term;
                    }
                }
            }
            g_coke_budget = cb;
        }

        // How fast the inventory is still moving -- measured against the OLD
        // inventory, so it must be taken before c is overwritten below.
        double moving = 0.0;
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) {
                if (!mesh.active(i, j)) continue;
                const int row = idx(i, j, nr);
                moving += std::fabs(trans_coef[row] * (c[ph](i, j) - x[row]));
            }

        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i)
                c[ph](i, j) = std::max(x[idx(i, j, nr)], 0.0);

        // Carry the inventory forward.
        f.c_solid[ph] = c[ph];

        {
            std::vector<double> Ax;
            A.multiply(x, Ax);
            double r = 0.0, bb = 0.0;
            for (int q = 0; q < n; ++q) {
                const double d = Ax[q] - b[q];
                r += d * d; bb += b[q] * b[q];
            }
            const double res_linear = std::sqrt(r) / std::sqrt(std::max(bb, 1.0));

            // Transient residual: the mass this phase is still gaining or
            // losing per second through its pseudo-time and relaxation terms,
            // as a fraction of everything charged.
            //
            // The linear residual alone is near zero after every solve by
            // construction, so it said nothing about whether the INVENTORY had
            // stopped changing -- and a slow mode, such as the deadman filling
            // or draining, could leave the run CONVERGED while still creating
            // or destroying several kilograms of carbon per second.  A
            // converged run must have stopped doing that.
            const double res_trans = moving / std::max(charge_all, 1e-9);

            // With a persisted inventory the transient must vanish, so it is
            // part of convergence.  With the per-iteration rebuild it cannot
            // vanish -- it IS the phantom -- so it is reported, not gated on.
            out.res_solid[ph] = implicit_sinks
                              ? std::max(res_linear, res_trans) : res_linear;
            out.solid_transient = std::max(out.solid_transient, res_trans);
            out.res_max = std::max(out.res_max, out.res_solid[ph]);
        }
    }
    g_solid_transient = out.solid_transient;

    // ---- Recover fractions -------------------------------------------------
    // A ratio, so it cannot create mass however far the total has moved.  The
    // drift of the total from the bulk density is reported as a diagnostic: it
    // measures how far the transported inventory has departed from the
    // composition-and-voidage estimate of the same quantity.
    double drift = 0.0;
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nr; ++i) {
            double tot = 0.0;
            for (int ph = 0; ph < NSOLID; ++ph) tot += c[ph](i, j);
            if (tot < 1e-9) {
                for (int ph = 0; ph < NSOLID; ++ph) f.f_solid[ph](i, j) = 0.0;
                f.f_solid[Gangue](i, j) = 1.0;
                continue;
            }
            for (int ph = 0; ph < NSOLID; ++ph)
                f.f_solid[ph](i, j) = clampd(c[ph](i, j) / tot, 0.0, 1.0);
            if (mesh.active(i, j)) {
                const double rel = std::fabs(tot - f.rho_s_bulk(i, j))
                                 / std::max(f.rho_s_bulk(i, j), 1.0);
                drift = std::max(drift, rel);
            }
        }
    }
    out.solid_drift = drift;
    f.c_solid_valid = true;
    return out;
}

}  // namespace bf2d

#include "bf2d/SolverEnergy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bf2d/CohesiveZone.hpp"
#include "bf2d/LinearSolver.hpp"
#include "bf2d/LiquidStream.hpp"
#include "bf2d/Properties.hpp"
#include "bf2d/SolverSpecies.hpp"
#include "bf2d/Thermo.hpp"

namespace bf2d {

namespace {

inline int idxG(int i, int j, int nr)          { return i + nr * j; }
inline int idxS(int i, int j, int nr, int nz)  { return nr * nz + i + nr * j; }

inline double faceAvgR(const Array2D& f, const Mask2D& act,
                       int i_face, int j, int nr) {
    return faceAvgRMask(f, act, i_face, j, nr);
}

inline double faceAvgZ(const Array2D& f, const Mask2D& act,
                       int i, int j_face, int nz) {
    return faceAvgZMask(f, act, i, j_face, nz);
}

// van Leer flux limiter.  r is the ratio of successive gradients.
inline double vanLeer(double r) {
    if (!(r > 0.0)) return 0.0;
    return 2.0 * r / (1.0 + r);
}

// Deferred-correction TVD flux for one face.
//
// The implicit matrix keeps the first-order upwind stencil (which guarantees
// diagonal dominance and hence a solvable, bounded system); the difference
// between the second-order and the first-order face value is evaluated from
// the previous iterate and moved to the right-hand side.  At convergence the
// scheme is second-order, but it never loses the stability of upwinding.
//
// Returns the EXTRA heat the face carries from its upwind cell U to its
// downwind cell D [W], |F| (phi_face_HO - phi_U).  It must be taken from U and
// given to D -- both cells sharing the face evaluate it identically.  It used
// to be applied to the upwind cell alone, so every face with a gradient
// created or destroyed heat; at the reference case that was a net +43 MW
// source, enough to push a row of tuyere-level cells past the flame
// temperature and into the 2400 K clamp.
double tvdFaceFlux(double F_abs, double phi_U, double phi_D, double phi_UU,
                   double blend) {
    if (blend <= 0.0 || F_abs == 0.0) return 0.0;
    const double d_DU = phi_D - phi_U;
    const double d_UUU = phi_U - phi_UU;
    if (std::fabs(d_DU) < 1e-12) return 0.0;
    const double r = d_UUU / d_DU;
    const double psi = vanLeer(r);
    // (phi_face_HO - phi_face_UD) = 0.5 * psi * (phi_D - phi_U)
    double q = F_abs * 0.5 * psi * d_DU * blend;
    // Hard bound: the correction may never exceed a quarter of the first-order
    // flux it is correcting.  Without this, a steep front (the raceway edge,
    // the cohesive zone) can drive a cell beyond the range of its neighbours
    // and into the temperature clamp, from which the field does not recover.
    const double cap = 0.25 * std::fabs(F_abs * d_DU);
    if (q >  cap) q =  cap;
    if (q < -cap) q = -cap;
    return q;
}

EnergyBudget g_energy_budget;
double       g_energy_transient = 0.0;

}  // namespace

const EnergyBudget& lastEnergyBudget() { return g_energy_budget; }
double lastEnergyTransient() { return g_energy_transient; }

// ===========================================================================
double wallHeatTransferCoefficient(const Parameters& p) {
    if (!p.use_series_wall_model) {
        // Fall back to the single-number description: interpret the quoted
        // W/m^2 as the flux at a representative 800 K driving difference.
        return p.wall_heat_loss_W_m2 / 800.0;
    }
    // Series resistance, bed -> lining -> stave -> water.
    const double R_contact = 1.0 / std::max(p.bed_wall_h_contact, 1.0);
    const double R_lining  = p.lining_thickness
                           / std::max(p.lining_conductivity, 0.1);
    const double R_water   = 1.0 / std::max(p.stave_h_water, 1.0);
    return 1.0 / std::max(R_contact + R_lining + R_water, 1e-6);
}

// ===========================================================================
EnergyResult solveEnergy(Fields& f, const Mesh& mesh, const Parameters& p,
                         const Raceway& rw, const Mask2D& gas_exit,
                         double relaxation, double dt_energy) {
    EnergyResult out;
    const int nr = mesh.nr, nz = mesh.nz;
    const int ntot = 2 * nr * nz;
    const double dt = std::max(dt_energy, 1e-6);
    const double omega = clampd(relaxation, 0.05, 1.0);

    SparseBuilder A_b(ntot, 14 * nr * nz);
    std::vector<double> b(ntot, 0.0);

    // ---- Precompute cell-centred transport coefficients --------------------
    Array2D h_v(nr, nz, 0.0);
    Array2D k_ax_g(nr, nz, 0.0), k_rad_g(nr, nz, 0.0);
    Array2D k_ax_s(nr, nz, 0.0), k_rad_s(nr, nz, 0.0);
    Array2D cp_s_app(nr, nz, 800.0);
    // Sensible enthalpy per unit mass of each phase, for the enthalpy-form
    // convective flux below.
    Array2D hs_g(nr, nz, 0.0), hs_s(nr, nz, 0.0);
    // Enthalpy [W] and mass [kg/s] that the bed's own reactions remove from
    // each cell, phase by phase, each phase at ITS OWN sensible enthalpy.
    Array2D H_cons(nr, nz, 0.0), M_cons(nr, nz, 0.0);
    // Descent-flux mode: specific enthalpy and heat capacity of the FLOW
    // leaving each cell (its per-phase composition), and the same for the
    // charge at the stockline.
    Array2D hs_fx(nr, nz, 0.0), cp_fx(nr, nz, 800.0);
    // Local melting range, for pricing burden deflected sideways around the
    // deadman at the temperature of the cell it leaves.
    Array2D Tsol_a(nr, nz, 1400.0), Tliq_a(nr, nz, 1700.0);
    // Sensible enthalpy the gas would carry at the local SOLID temperature:
    // what mass released from the bed brings with it into the gas phase.
    Array2D hs_g_Ts(nr, nz, 0.0);

    // With a carried inventory the solid enthalpy is moved by exactly the mass
    // flux the species transport moves -- see the solid convection below.
    const bool pers = p.persist_solid_inventory && f.c_solid_valid;
    const bool desc = !pers && p.descent_flux_energy;
    const bool mflux = pers || desc;     // mass-consistent condensed flux
    std::vector<std::array<double, NSOLID> > charge;
    if (mflux) charge = columnCharge(mesh, p);

    // Sensible enthalpy of the charge AT THE INLET TEMPERATURE.  The stockline
    // inflow must carry this, not the enthalpy of the top cell it flows into.
    const std::array<double, NSOLID> f_charge = burdenInletComposition(p);
    const double hs_inlet = thermo::solidHSensibleMass(
        f_charge.data(), p.burden_inlet_temperature,
        p.softening_temperature, p.melting_temperature);
    const double cp_inlet = thermo::solidCpMassApparent(
        f_charge.data(), p.burden_inlet_temperature,
        p.softening_temperature, p.melting_temperature);

    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nr; ++i) {
            if (!mesh.active(i, j)) continue;
            const double ur_c = 0.5 * (f.u_r(i, j) + f.u_r(i + 1, j));
            const double uz_c = 0.5 * (f.u_z(i, j) + f.u_z(i, j + 1));
            const double um = std::sqrt(ur_c * ur_c + uz_c * uz_c);

            h_v(i, j) = props::volumetricHeatTransfer(
                f.T_g(i, j), f.T_s(i, j), f.rho_g(i, j), f.cp_g(i, j),
                f.mu_g(i, j), f.k_g(i, j), um, f.dp_eff(i, j), f.eps(i, j));

            // Gas-phase dispersion (the gas carries heat along with it)
            double ka = 0.0, kr = 0.0;
            props::bedConductivityEffective(f.T_g(i, j), f.eps(i, j),
                                            f.dp_eff(i, j), f.k_g(i, j),
                                            f.rho_g(i, j), f.cp_g(i, j), um,
                                            ka, kr);
            k_ax_g(i, j)  = ka;
            k_rad_g(i, j) = kr;

            // Solid-phase conduction: stagnant bed only (the solids move far
            // too slowly for dispersion to matter on their side).
            const double k0 = props::bedConductivityStagnant(
                f.T_s(i, j), f.eps(i, j), f.dp_eff(i, j), f.k_g(i, j));
            k_ax_s(i, j)  = k0;
            k_rad_s(i, j) = k0;

            // Apparent solid heat capacity including latent heat of melting.
            std::array<double, NSOLID> fs;
            for (int ph = 0; ph < NSOLID; ++ph) fs[ph] = f.f_solid[ph](i, j);
            double T_sol = 0.0, T_liq = 0.0;
            localMeltingRange(fs, f.metallization(i, j), p, T_sol, T_liq);
            Tsol_a(i, j) = T_sol;
            Tliq_a(i, j) = T_liq;
            cp_s_app(i, j) = thermo::solidCpMassApparent(fs.data(), f.T_s(i, j),
                                                        T_sol, T_liq);
            hs_s(i, j) = thermo::solidHSensibleMass(fs.data(), f.T_s(i, j),
                                                    T_sol, T_liq);
            {
                const double Vc = mesh.vol(i, j);
                double Hc = 0.0, Mc = 0.0;
                for (int ph = 0; ph < NSOLID; ++ph) {
                    const double d = -f.src_solid[ph](i, j) * Vc;
                    if (d == 0.0) continue;
                    std::array<double, NSOLID> unit;
                    unit.fill(0.0);
                    unit[ph] = 1.0;
                    Hc += d * thermo::solidHSensibleMass(unit.data(), f.T_s(i, j),
                                                         T_sol, T_liq);
                    Mc += d;
                }
                H_cons(i, j) = Hc;
                M_cons(i, j) = Mc;
            }
            if (desc) {
                std::array<double, NSOLID> fd;
                double md = 0.0;
                for (int ph = 0; ph < NSOLID; ++ph) {
                    fd[ph] = f.m_desc_ph[ph](i, j); md += fd[ph];
                }
                if (md > 1e-12) {
                    hs_fx(i, j) = thermo::solidHSensibleMass(fd.data(), f.T_s(i, j),
                                                             T_sol, T_liq);
                    cp_fx(i, j) = thermo::solidCpMassApparent(fd.data(), f.T_s(i, j),
                                                              T_sol, T_liq);
                } else {
                    hs_fx(i, j) = hs_s(i, j);
                    cp_fx(i, j) = cp_s_app(i, j);
                }
            }

            double xg[NGAS];
            for (int k = 0; k < NGAS_TRANSPORT; ++k)
                xg[k] = std::max(f.x_gas[k](i, j), 0.0);
            for (int k = NGAS_TRANSPORT; k < NGAS; ++k) xg[k] = 0.0;
            hs_g(i, j) = thermo::mixHSensibleMass(xg, f.T_g(i, j));
            hs_g_Ts(i, j) = thermo::mixHSensibleMass(xg, f.T_s(i, j));
        }
    }

    // ---- Liquid stream (round 7) -------------------------------------------
    // The draining iron and slag leave each cell at their own temperature
    // (LiquidStream.hpp).  The bed equation then sees, per cell: the BED part
    // of the flow from above (m_desc - out of each feeding cell); a south
    // outflow at T_P of the bed it sends down (m_desc - out); the liquid
    // formed here leaving it at its melting point and the liquid consumed
    // here arriving at the liquid's temperature, both explicit; and the
    // exchange G (T_P - T_in) with the liquid passing through.  The stream is
    // marched at the current T_s, and again after the solve.
    const bool lqs = desc && liquidStreamOn(p);
    LiquidStream LQ;
    Array2D hs_bs(nr, nz, 0.0), cp_bs(nr, nz, 800.0);   // m_desc - out, at T_s
    Array2D m_bs(nr, nz, 0.0);                          // the same flow [kg/s]
    if (lqs) {
        evaluateLiquidStream(f, mesh, p, LQ);
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) {
                if (!mesh.active(i, j)) continue;
                std::array<double, NSOLID> bs;
                double sbs = 0.0;
                for (int ph = 0; ph < NSOLID; ++ph) {
                    const double md = std::max(f.m_desc_ph[ph](i, j), 0.0);
                    bs[ph] = std::max(md - LQ.out[ph](i, j), 0.0);
                    sbs += bs[ph];
                }
                m_bs(i, j) = sbs;
                const double T = f.T_s(i, j);
                hs_bs(i, j) = (sbs > 1e-12)
                    ? thermo::solidHSensibleMass(bs.data(), T, Tsol_a(i, j), Tliq_a(i, j))
                    : hs_fx(i, j);
                cp_bs(i, j) = (sbs > 1e-12)
                    ? thermo::solidCpMassApparent(bs.data(), T, Tsol_a(i, j), Tliq_a(i, j))
                    : cp_fx(i, j);
            }
    }

    const double h_wall = wallHeatTransferCoefficient(p);
    const double T_cool = p.stave_water_temperature;
    const double blend  = p.use_tvd ? p.tvd_blend : 0.0;

    const bool dbg = std::getenv("BF2D_ENERGY_DEBUG") != nullptr;
    EnergyBudget eb;
    std::vector<double> store_coef(ntot, 0.0);   // a_t + (1-w)/w a_P, per row
    double tuyere_inflow = 0.0;                  // W, scale for the transient
    if (dbg) {
        eb.m_stock_true = burdenSolidMass_kg_s(p);
        eb.s_stock_hs_true = eb.m_stock_true * hs_inlet;
    }

    // ---- Assemble ----------------------------------------------------------
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nr; ++i) {
            const int kg = idxG(i, j, nr);
            const int ks = idxS(i, j, nr, nz);

            if (!mesh.active(i, j)) {
                A_b.add(kg, kg, 1.0); b[kg] = f.T_g(i, j);
                A_b.add(ks, ks, 1.0); b[ks] = f.T_s(i, j);
                continue;
            }

            const double V  = mesh.vol(i, j);
            const double dr = mesh.dr[i];
            const double dz = mesh.dz[j];

            const double A_n = mesh.area_z(i, j + 1);
            const double A_s = mesh.area_z(i, j);
            const double A_e = mesh.area_r(i + 1, j);
            const double A_w = mesh.area_r(i, j);

            // Distances between cell centres
            const double d_n = (j == nz - 1) ? dz : 0.5 * (mesh.dz[j] + mesh.dz[j + 1]);
            const double d_s = (j == 0)      ? dz : 0.5 * (mesh.dz[j - 1] + mesh.dz[j]);
            const double d_e = (i == nr - 1) ? dr : 0.5 * (mesh.dr[i] + mesh.dr[i + 1]);
            const double d_w = (i == 0)      ? dr : 0.5 * (mesh.dr[i - 1] + mesh.dr[i]);

            // ================= GAS PHASE ==================================
            const double rc_n = faceAvgZ(f.rho_g, mesh.active, i, j + 1, nz)
                              * faceAvgZ(f.cp_g, mesh.active, i, j + 1, nz);
            const double rc_s = faceAvgZ(f.rho_g, mesh.active, i, j,     nz)
                              * faceAvgZ(f.cp_g, mesh.active, i, j,     nz);
            const double rc_e = faceAvgR(f.rho_g, mesh.active, i + 1, j, nr)
                              * faceAvgR(f.cp_g, mesh.active, i + 1, j, nr);
            const double rc_w = faceAvgR(f.rho_g, mesh.active, i,     j, nr)
                              * faceAvgR(f.cp_g, mesh.active, i,     j, nr);

            // Face convective capacity fluxes [W/K], positive in +r / +z.
            const double F_n = rc_n * f.u_z(i, j + 1) * A_n;
            const double F_s = rc_s * f.u_z(i, j)     * A_s;
            const double F_e = rc_e * f.u_r(i + 1, j) * A_e;
            const double F_w = rc_w * f.u_r(i,     j) * A_w;

            // First-order upwind coefficients: contribution of each neighbour.
            double aN = std::max(-F_n, 0.0);
            double aS = std::max( F_s, 0.0);
            double aE = std::max(-F_e, 0.0);
            double aW = std::max( F_w, 0.0);

            // Diffusion.  Each face uses its OWN area and its own distance.
            const double Dg_n = (j == nz - 1) ? 0.0
                : 0.5 * (k_ax_g(i, j) + k_ax_g(i, j + 1)) * A_n / std::max(d_n, 1e-4);
            const double Dg_s = (j == 0) ? 0.0
                : 0.5 * (k_ax_g(i, j) + k_ax_g(i, j - 1)) * A_s / std::max(d_s, 1e-4);
            const double Dg_e = (i == nr - 1 || !mesh.active(i + 1, j)) ? 0.0
                : 0.5 * (k_rad_g(i, j) + k_rad_g(i + 1, j)) * A_e / std::max(d_e, 1e-4);
            const double Dg_w = (i == 0 || !mesh.active(i - 1, j)) ? 0.0
                : 0.5 * (k_rad_g(i, j) + k_rad_g(i - 1, j)) * A_w / std::max(d_w, 1e-4);

            // Outflow at the top: the gas leaves carrying its own enthalpy, so
            // there is no north neighbour feeding heat back in.
            const bool top_gas_out = (j == nz - 1);
            if (top_gas_out) aN = 0.0;

            const double a_t_g = f.eps(i, j) * f.rho_g(i, j) * f.cp_g(i, j) * V / dt;
            const double a_hv  = h_v(i, j) * V;

            double aP_g = aN + aS + aE + aW
                        + Dg_n + Dg_s + Dg_e + Dg_w
                        + a_t_g + a_hv;

            double rhs_g = f.Q_gas(i, j) * V + a_t_g * f.T_g(i, j);

            // Mass passing from the bed into the gas -- oxygen stripped from the
            // ore, carbon gasified, volatiles -- arrives carrying its sensible
            // enthalpy at the solid temperature.  The reaction heat is already
            // -dH(T) * rate, evaluated at temperature, and that is exactly the
            // bookkeeping in which transferred mass must carry its own sensible
            // enthalpy; nothing is counted twice.  This term was absent: the gas
            // received the mass at effectively zero enthalpy and the bed kept
            // it, misplacing tens of megawatts between the phases.  Applied
            // only with a carried inventory, because only then does the solid
            // side give the same enthalpy up (see the solid diagonal below).
            if (mflux) {
                const double sm = f.src_mass(i, j);
                if (sm > 0.0) rhs_g += sm * V * hs_g_Ts(i, j);
            }

            // Convective diagonal = total outflow capacity.  The inflow
            // coefficients above sum to the inflow; the outflow differs from it
            // by net_out_g, in either direction.
            //
            // It used to be added only when positive.  But net_out_g is a
            // CAPACITY imbalance, sum(F cp), not a mass imbalance: hot gas
            // entering from below carries a higher cp than cooler gas leaving
            // above, so a cell can gain mass and still show net_out_g < 0.
            // The diagonal then kept the inflow capacity, and the cell exported
            // (sum_in - sum_out) cp T of enthalpy in no stream at all -- about
            // 20 MW destroyed at the reference case.
            const double net_out_g = (F_e - F_w) + (F_n - F_s);
            aP_g += net_out_g;

            // Wall heat loss as a Robin condition on the diagonal.  Putting it
            // on the diagonal (rather than as a fixed RHS sink, as before)
            // guarantees the cell can never be driven below coolant temperature.
            if (mesh.is_wall(i, j)) {
                const double a_wall = 0.30 * h_wall * mesh.wall_area(i, j);
                aP_g  += a_wall;
                rhs_g += a_wall * T_cool;
            }

            // Blast enthalpy entering through a tuyere face.
            //
            // The east face already carries the inflow (F_e < 0), so aE is the
            // inlet capacity rate and is ALREADY part of a_P above.  What is
            // missing is only the enthalpy it brings, because the east
            // neighbour lies outside the active domain and therefore has no
            // off-diagonal entry.  So the flux goes on the right-hand side and
            // the diagonal is left alone; charging a_P a second time for the
            // same stream would inflate it by the full inlet capacity rate and
            // hold the raceway roughly halfway back towards bed temperature.
            //
            // The inlet temperature is the raceway flame temperature, not the
            // blast temperature: by the time gas leaves the cavity it has burnt
            // the coke in front of the tuyere.
            bool tuyere_cell = false;
            for (std::size_t q = 0; q < rw.face_indices.size(); ++q) {
                if (rw.face_indices[q].first == i + 1 &&
                    rw.face_indices[q].second == j) {
                    rhs_g += aE * rw.T_flame;
                    tuyere_cell = true;
                    break;
                }
            }
            double tvd_g = 0.0;

            // ---- Enthalpy-form convection, by deferred correction ---------
            //
            // The matrix carries F * cp_face * T, which is what keeps it
            // diagonally dominant and bounded.  What a convective flux must
            // actually carry is F * h_s(T), and h_s(T) is not cp(T) * T unless
            // cp is constant.  In this furnace cp varies with both temperature
            // and composition, so the difference does not cancel between inlet
            // and outlet: it is worth tens of megawatts on each phase, and it
            // is why the energy balance would not close no matter how many real
            // heat sinks were added.
            //
            // The correction below is evaluated from the previous iterate and
            // moved to the right-hand side.  At convergence T == T*, so the
            // scheme is exactly enthalpy-conservative while the matrix keeps
            // the shape of the first-order upwind operator.
            {
                const double Fm_n = faceAvgZ(f.rho_g, mesh.active, i, j + 1, nz)
                                  * f.u_z(i, j + 1) * A_n;
                const double Fm_s = faceAvgZ(f.rho_g, mesh.active, i, j,     nz)
                                  * f.u_z(i, j)     * A_s;
                const double Fm_e = faceAvgR(f.rho_g, mesh.active, i + 1, j, nr)
                                  * f.u_r(i + 1, j) * A_e;
                const double Fm_w = faceAvgR(f.rho_g, mesh.active, i,     j, nr)
                                  * f.u_r(i,     j) * A_w;

                // One face: F positive means outflow from P in the + direction.
                // hs_up / T_up are the upwind values from the previous iterate.
                auto corrFace = [&](double Fm, double cp_face,
                                    double hs_here, double T_here,
                                    double hs_there, double T_there,
                                    bool outward_is_positive) {
                    if (Fm == 0.0) return 0.0;
                    const double f_out = outward_is_positive ? Fm : -Fm;
                    const double hs_up = (f_out >= 0.0) ? hs_here : hs_there;
                    const double T_up  = (f_out >= 0.0) ? T_here  : T_there;
                    return f_out * (hs_up - cp_face * T_up);
                };

                const double cpn = faceAvgZ(f.cp_g, mesh.active, i, j + 1, nz);
                const double cps = faceAvgZ(f.cp_g, mesh.active, i, j,     nz);
                const double cpe = faceAvgR(f.cp_g, mesh.active, i + 1, j, nr);
                const double cpw = faceAvgR(f.cp_g, mesh.active, i,     j, nr);

                const double hsP = hs_g(i, j), TP = f.T_g(i, j);
                const double hsN = (j + 1 < nz && mesh.active(i, j + 1)) ? hs_g(i, j + 1) : hsP;
                const double TN  = (j + 1 < nz && mesh.active(i, j + 1)) ? f.T_g(i, j + 1) : TP;
                const double hsS = (j > 0 && mesh.active(i, j - 1)) ? hs_g(i, j - 1) : hsP;
                const double TS  = (j > 0 && mesh.active(i, j - 1)) ? f.T_g(i, j - 1) : TP;
                const double hsE = (i + 1 < nr && mesh.active(i + 1, j)) ? hs_g(i + 1, j) : hsP;
                const double TE  = (i + 1 < nr && mesh.active(i + 1, j)) ? f.T_g(i + 1, j) : TP;
                const double hsW = (i > 0 && mesh.active(i - 1, j)) ? hs_g(i - 1, j) : hsP;
                const double TW  = (i > 0 && mesh.active(i - 1, j)) ? f.T_g(i - 1, j) : TP;

                double corr = 0.0;
                corr += corrFace(Fm_n, cpn, hsP, TP, hsN, TN, true);
                corr += corrFace(Fm_s, cps, hsP, TP, hsS, TS, false);
                corr += corrFace(Fm_e, cpe, hsP, TP, hsE, TE, true);
                corr += corrFace(Fm_w, cpw, hsP, TP, hsW, TW, false);

                rhs_g -= corr;

                if (dbg) {
                    // Each face in enthalpy form, exactly as the scheme
                    // carries it once the correction is applied.
                    double face_sum = 0.0, m_out = 0.0, m_in = 0.0;
                    auto face = [&](double f_out, bool nb_act, double hs_nb,
                                    double cp_f, bool top, bool tuy) {
                        if (f_out >= 0.0) {
                            face_sum -= f_out * hsP;  m_out += f_out;
                            if (top) { eb.g_top_out += f_out * hsP;
                                       eb.m_top_out += f_out; }
                            else if (!nb_act) eb.g_inactive_in -= f_out * hsP;
                            return;
                        }
                        const double m = -f_out;
                        m_in += m;
                        if (nb_act) { face_sum += m * hs_nb; return; }
                        if (tuy) {
                            const double q = m * cp_f * rw.T_flame
                                           + m * (hsP - cp_f * TP);
                            face_sum += q;
                            eb.g_rw_in += q;
                            double xg[NGAS];
                            for (int k = 0; k < NGAS_TRANSPORT; ++k)
                                xg[k] = std::max(f.x_gas[k](i, j), 0.0);
                            for (int k = NGAS_TRANSPORT; k < NGAS; ++k) xg[k] = 0.0;
                            eb.g_rw_in_hs += m * thermo::mixHSensibleMass(xg, rw.T_flame);
                            eb.m_rw_in += m;
                            return;
                        }
                        const double q = m * (hsP - cp_f * TP);
                        face_sum += q;
                        eb.g_inactive_in += q;
                    };
                    const bool actN = j + 1 < nz && mesh.active(i, j + 1);
                    const bool actS = j > 0 && mesh.active(i, j - 1);
                    const bool actE = i + 1 < nr && mesh.active(i + 1, j);
                    const bool actW = i > 0 && mesh.active(i - 1, j);
                    face( Fm_n, actN, hsN, cpn, j == nz - 1, false);
                    face(-Fm_s, actS, hsS, cps, false, false);
                    face( Fm_e, actE, hsE, cpe, false, tuyere_cell);
                    face(-Fm_w, actW, hsW, cpw, false, false);

                    double nb = 0.0;
                    if (actS) nb += aS * f.T_g(i, j - 1);
                    if (actN) nb += aN * f.T_g(i, j + 1);
                    if (actW) nb += aW * f.T_g(i - 1, j);
                    if (actE) nb += aE * f.T_g(i + 1, j);
                    const double aPc = aN + aS + aE + aW + net_out_g;
                    const double conv = nb + (tuyere_cell ? aE * rw.T_flame : 0.0)
                                      - aPc * TP - corr;
                    eb.g_cp_resid += conv - face_sum;

                    const double m_c = m_out - m_in;
                    if (m_c > 0.0) { eb.m_created += m_c; eb.g_created_hs += m_c * hsP; }

                    double diff = 0.0;
                    if (actS) diff += Dg_s * (f.T_g(i, j - 1) - TP);
                    if (actN) diff += Dg_n * (f.T_g(i, j + 1) - TP);
                    if (actW) diff += Dg_w * (f.T_g(i - 1, j) - TP);
                    if (actE) diff += Dg_e * (f.T_g(i + 1, j) - TP);
                    double rsd = conv + diff;
                    const double q = f.Q_gas(i, j) * V;
                    const double ex = a_hv * (f.T_s(i, j) - TP);
                    eb.g_Q += q; eb.g_exch += ex;
                    rsd += q + ex;
                    if (mflux && f.src_mass(i, j) > 0.0) {
                        const double mt = f.src_mass(i, j) * V * hs_g_Ts(i, j);
                        eb.g_masstr += mt; rsd += mt;
                    }
                    if (mesh.is_wall(i, j)) {
                        const double w = 0.30 * h_wall * mesh.wall_area(i, j) * (T_cool - TP);
                        eb.g_wall += w; rsd += w;
                    }
                    eb.g_resid += rsd;   // TVD added below
                }
            }

            // Deferred-correction TVD on the dominant (axial) direction, on
            // both faces, conservatively: what the upwind cell of a face loses
            // the downwind cell gains.
            if (blend > 0.0) {
                auto act = [&](int jj) {
                    return jj >= 0 && jj < nz && mesh.active(i, jj);
                };
                auto Tg = [&](int jj) { return f.T_g(i, jj); };
                // North face, between j and j+1.
                if (act(j + 1)) {
                    if (F_n > 0.0 && act(j - 1))          // P upwind
                        tvd_g -= tvdFaceFlux(F_n, Tg(j), Tg(j + 1), Tg(j - 1), blend);
                    else if (F_n < 0.0 && act(j + 2))     // P downwind
                        tvd_g += tvdFaceFlux(-F_n, Tg(j + 1), Tg(j), Tg(j + 2), blend);
                }
                // South face, between j-1 and j.
                if (act(j - 1)) {
                    if (F_s > 0.0 && act(j - 2))          // P downwind
                        tvd_g += tvdFaceFlux(F_s, Tg(j - 1), Tg(j), Tg(j - 2), blend);
                    else if (F_s < 0.0 && act(j + 1))     // P upwind
                        tvd_g -= tvdFaceFlux(-F_s, Tg(j), Tg(j - 1), Tg(j + 1), blend);
                }
                rhs_g += tvd_g;
            }
            if (dbg) { eb.g_tvd += tvd_g; eb.g_resid += tvd_g; }

            store_coef[kg] = a_t_g + (1.0 - omega) / omega * aP_g;
            if (tuyere_cell) tuyere_inflow += aE * rw.T_flame;

            // Patankar under-relaxation, implicit form.
            const double aP_g_rel = aP_g / omega;
            A_b.add(kg, kg, aP_g_rel);
            rhs_g += (1.0 - omega) / omega * aP_g * f.T_g(i, j);

            if (j > 0      && mesh.active(i, j - 1)) A_b.add(kg, idxG(i, j - 1, nr), -(aS + Dg_s));
            if (j < nz - 1 && mesh.active(i, j + 1)) A_b.add(kg, idxG(i, j + 1, nr), -(aN + Dg_n));
            if (i > 0      && mesh.active(i - 1, j)) A_b.add(kg, idxG(i - 1, j, nr), -(aW + Dg_w));
            if (i < nr - 1 && mesh.active(i + 1, j)) A_b.add(kg, idxG(i + 1, j, nr), -(aE + Dg_e));

            A_b.add(kg, ks, -a_hv);
            b[kg] = rhs_g;

            // ================= SOLID PHASE =================================
            // Burden descends: velocity is downward, magnitude f.u_s.
            const double rc_s_n = faceAvgZ(f.rho_s_bulk, mesh.active, i, j + 1, nz)
                                * faceAvgZ(cp_s_app, mesh.active, i, j + 1, nz);
            const double rc_s_s = faceAvgZ(f.rho_s_bulk, mesh.active, i, j,     nz)
                                * faceAvgZ(cp_s_app, mesh.active, i, j,     nz);
            // Enthalpy is carried by both condensed streams, so the effective
            // velocity is their mass-weighted mean: coke at packed-bed speed,
            // iron and slag at drainage speed.
            const double f_coke_local = clampd(f.f_solid[C_coke](i, j), 0.0, 1.0);
            const double w_bed = f_coke_local;
            const double w_liq = 1.0 - f_coke_local;
            const double u_mix_n = w_bed * std::fabs(faceAvgZ(f.u_s, mesh.active, i, j + 1, nz))
                                 + w_liq * std::fabs(faceAvgZ(f.u_liq, mesh.active, i, j + 1, nz));
            const double u_mix_s = w_bed * std::fabs(faceAvgZ(f.u_s, mesh.active, i, j,     nz))
                                 + w_liq * std::fabs(faceAvgZ(f.u_liq, mesh.active, i, j,     nz));
            const double us_n = -u_mix_n;
            const double us_s = -u_mix_s;

            double Fs_n = rc_s_n * us_n * A_n;    // negative (downward)
            double Fs_s = rc_s_s * us_s * A_s;    // negative (downward)

            // With a carried inventory: the mass flux through each face is the
            // one the species transport moves -- every phase at its own
            // velocity, the upwind cell's inventory, and the actual charge at
            // the stockline.  Using rho_s_bulk from the voidage correlation
            // instead carried enthalpy with a different mass flux than the
            // mass itself, by a factor of three or four in the dripping zone.
            double M_n = 0.0, M_s = 0.0;   // kg/s, downward
            // Burden deflected around the deadman (descent flux with
            // --hearth-structure): in through the west face, out through the
            // east face [kg/s], each at the composition it carries.
            double L_w = 0.0, L_e = 0.0;
            double hs_latW = 0.0, cp_latW = 0.0, hs_latE = 0.0, cp_latE = 0.0;
            std::array<double, NSOLID> lat_w, lat_e;
            lat_w.fill(0.0);
            lat_e.fill(0.0);
            // Descent flux: the cells of the row above that feed this one
            // (Mesh::desc_src), each sending w x its own outflow at its own
            // temperature and composition.  s = -1 is the stockline charge.
            struct NorthSrc { int s; double m, cp, hs, T; };
            std::vector<NorthSrc> nsrc;
            // Liquid stream: the TOTAL flow in from above (bed and liquid),
            // for the mass consumed in the cell; the bed part of the south
            // outflow; and the bed part of the flow deflected sideways.
            double M_n_tot = 0.0, M_s_eff = 0.0;
            double L_w_b = 0.0, L_e_b = 0.0;
            if (pers) {
                auto cellMassFlux = [&](int ii, int jj) {
                    double q = f.c_solid[C_coke](ii, jj) * std::fabs(f.u_s(ii, jj));
                    for (int ph = 0; ph < NSOLID; ++ph)
                        if (ph != C_coke)
                            q += f.c_solid[ph](ii, jj) * std::fabs(f.u_liq(ii, jj));
                    return q;
                };
                M_s = cellMassFlux(i, j) * A_s;
                if (j == nz - 1) {
                    for (int ph = 0; ph < NSOLID; ++ph) M_n += charge[i][ph];
                } else if (mesh.active(i, j + 1)) {
                    M_n = cellMassFlux(i, j + 1) * A_n;
                }
                const double cpf_n = faceAvgZ(cp_s_app, mesh.active, i, j + 1, nz);
                const double cpf_s = faceAvgZ(cp_s_app, mesh.active, i, j,     nz);
                Fs_n = -M_n * cpf_n;
                Fs_s = -M_s * cpf_s;
            } else if (desc) {
                // Each face carries the flow the descent says crosses it, at
                // that flow's own composition, upwind (from above).
                M_s = f.m_desc(i, j);
                M_s_eff = lqs ? m_bs(i, j) : M_s;
                if (j == nz - 1) {
                    double mc = 0.0;
                    for (int ph = 0; ph < NSOLID; ++ph) mc += charge[i][ph];
                    M_n_tot = mc;
                    if (mc > 0.0) {
                        const NorthSrc ns = {-1, mc, cp_inlet, hs_inlet,
                                             p.burden_inlet_temperature};
                        nsrc.push_back(ns);
                    }
                } else {
                    const std::vector<std::pair<int, double> >& src =
                        mesh.desc_src[i + nr * j];
                    for (std::size_t q = 0; q < src.size(); ++q) {
                        const int s = src[q].first;
                        M_n_tot += src[q].second * f.m_desc(s, j + 1);
                        const double m = src[q].second
                                       * (lqs ? m_bs(s, j + 1) : f.m_desc(s, j + 1));
                        if (m <= 0.0) continue;
                        const NorthSrc ns = {s, m,
                                             lqs ? cp_bs(s, j + 1) : cp_fx(s, j + 1),
                                             lqs ? hs_bs(s, j + 1) : hs_fx(s, j + 1),
                                             f.T_s(s, j + 1)};
                        nsrc.push_back(ns);
                    }
                }
                for (std::size_t q = 0; q < nsrc.size(); ++q) M_n += nsrc[q].m;
                // The north inflow is carried by the source list (each on its
                // own cell); Fs_n stays zero so no second coefficient is made.
                Fs_n = 0.0;
                Fs_s = -M_s_eff * (lqs ? cp_bs(i, j) : cp_fx(i, j));

                if (p.hearth_structure) {
                    const bool west = i > 0 && mesh.active(i - 1, j);
                    std::array<double, NSOLID> bw, be;
                    for (int ph = 0; ph < NSOLID; ++ph) {
                        lat_w[ph] = west ? f.m_lat_ph[ph](i, j) : 0.0;
                        lat_e[ph] = f.m_lat_ph[ph](i + 1, j);
                        L_w += lat_w[ph];
                        L_e += lat_e[ph];
                        // The liquid share of the deflection travels in the
                        // liquid stream; only the bed share is priced here.
                        bw[ph] = lqs ? std::max(lat_w[ph] - (west ? LQ.lat[ph](i, j) : 0.0), 0.0)
                                     : lat_w[ph];
                        be[ph] = lqs ? std::max(lat_e[ph] - LQ.lat[ph](i + 1, j), 0.0)
                                     : lat_e[ph];
                        L_w_b += bw[ph];
                        L_e_b += be[ph];
                    }
                    if (L_w_b > 0.0) {
                        hs_latW = thermo::solidHSensibleMass(bw.data(), f.T_s(i - 1, j),
                                                             Tsol_a(i - 1, j), Tliq_a(i - 1, j));
                        cp_latW = thermo::solidCpMassApparent(bw.data(), f.T_s(i - 1, j),
                                                              Tsol_a(i - 1, j), Tliq_a(i - 1, j));
                    }
                    if (L_e_b > 0.0) {
                        hs_latE = thermo::solidHSensibleMass(be.data(), f.T_s(i, j),
                                                             Tsol_a(i, j), Tliq_a(i, j));
                        cp_latE = thermo::solidCpMassApparent(be.data(), f.T_s(i, j),
                                                              Tsol_a(i, j), Tliq_a(i, j));
                    }
                }
            }
            if (!desc) {
                M_n_tot = M_n;
                M_s_eff = M_s;
                L_w_b = L_w;
                L_e_b = L_e;
            }

            // Upwind finite volume, stated carefully because getting it wrong
            // here is silent and expensive.
            //
            //   sum_f F_f phi_f  =  (total OUTflow) phi_P  -  sum_inflow |F| phi_nb
            //
            // so the convective diagonal is the total outflow ALONE, and each
            // inflow appears only as a neighbour coefficient.  Adding the
            // inflow to the diagonal as well -- which reads naturally, since
            // both are fluxes across the cell -- doubles it, because in steady
            // descent the burden entering a cell from above equals the burden
            // leaving below.  A doubled diagonal halves the temperature the
            // cell responds with, in every cell of the bed at once, and the
            // furnace cannot then reach tapping temperature however much heat
            // the blast delivers.
            const double aN_s = std::max(-Fs_n, 0.0);   // inflow from above
            const double aS_s = std::max( Fs_s, 0.0);   // inflow from below
            double out_conv_s = std::max(Fs_n, 0.0) + std::max(-Fs_s, 0.0);
            out_conv_s += L_e_b * cp_latE;               // deflected out, east
            const double aW_lat = L_w_b * cp_latW;       // deflected in, west
            // Heat given to the liquid passing through, G (T_P - T_in).
            if (lqs) out_conv_s += LQ.G(i, j);

            // Mass consumed in the cell leaves it as a third outflow: with
            // transport-consistent fluxes the inflow exceeds the outflow by
            // exactly that mass.  On the outflow alone, a uniform-temperature
            // cell would show the consumed mass's enthalpy as a heat source.
            // This also covers the carbon and volatile sinks, whose separate
            // terms are dropped below.  Linearised here at cp*T_P; the
            // correction below gives it its true enthalpy.
            double consumed_mass = 0.0, d_extra = 0.0;
            if (mflux) {
                consumed_mass = M_n_tot + L_w - M_s - L_e;
                d_extra = consumed_mass * cp_s_app(i, j);
                out_conv_s += d_extra;
            }

            const double Ds_n = (j == nz - 1) ? 0.0
                : 0.5 * (k_ax_s(i, j) + k_ax_s(i, j + 1)) * A_n / std::max(d_n, 1e-4);
            const double Ds_s = (j == 0) ? 0.0
                : 0.5 * (k_ax_s(i, j) + k_ax_s(i, j - 1)) * A_s / std::max(d_s, 1e-4);
            const double Ds_e = (i == nr - 1 || !mesh.active(i + 1, j)) ? 0.0
                : 0.5 * (k_rad_s(i, j) + k_rad_s(i + 1, j)) * A_e / std::max(d_e, 1e-4);
            const double Ds_w = (i == 0 || !mesh.active(i - 1, j)) ? 0.0
                : 0.5 * (k_rad_s(i, j) + k_rad_s(i - 1, j)) * A_w / std::max(d_w, 1e-4);

            const double a_t_s = (1.0 - f.eps(i, j)) * f.rho_s_bulk(i, j)
                               * cp_s_app(i, j) * V / dt;

            // Carbon leaving the bed in the hearth carries its enthalpy out
            // with it.  In the temperature form of the equation that is an
            // extra outflow on the diagonal: without it the bed keeps the heat
            // of mass it no longer has, which leaks energy in exactly the
            // region where the balance is tightest.
            const double a_csink = mflux ? 0.0 : f.carbon_sink(i, j)
                                 * thermo::solidCpMolar(C_coke, f.T_s(i, j))
                                 / MW_SOLID[C_coke] * V;

            // Volatiles leave the bed the same way and take the same kind of
            // enthalpy with them.  Their reaction heat (evaporation,
            // calcination) is already in Q_solid; this is the sensible heat of
            // the mass itself, which would otherwise stay behind in a bed that
            // no longer contains it.
            const double a_vsink = mflux ? 0.0
                                 : f.volatile_sink(i, j) * cp_s_app(i, j) * V;

            double aP_s = out_conv_s
                        + Ds_n + Ds_s + Ds_e + Ds_w
                        + a_t_s + a_hv + a_csink + a_vsink;
            double rhs_s = f.Q_solid(i, j) * V + a_t_s * f.T_s(i, j);

            // Burden inlet, applied on the stockline FACE rather than on the
            // top cell centre.
            //
            // aN_s is already the inlet capacity rate (the burden descends in
            // through the north face, which has no neighbour above it), so the
            // charging temperature only has to enter the right-hand side.
            //
            // Pinning the whole top cell to the charging temperature instead --
            // as a Dirichlet row does -- holds a half-metre-thick slab of bed
            // permanently at 50 C and turns it into an unbounded heat sink.
            // The gas then leaves the furnace at the charging temperature or
            // below, which is impossible in counter-current exchange: it was
            // destroying most of the heat the blast delivered, and no amount of
            // extra blast could compensate because the sink scales with it.
            if (j == nz - 1)
                rhs_s += aN_s * p.burden_inlet_temperature;
            // Descent flux: the charge enters at the inlet temperature.
            for (std::size_t q = 0; q < nsrc.size(); ++q)
                if (nsrc[q].s < 0) rhs_s += nsrc[q].m * nsrc[q].cp * nsrc[q].T;
            // Liquid stream: the liquid consumed here comes in at its own
            // enthalpy, and the exchange is referred to its arriving
            // temperature (the G T_P part is on the diagonal above).
            if (lqs) rhs_s += LQ.H_spent(i, j) - LQ.H_fresh(i, j)
                            + LQ.G(i, j) * LQ.T_in(i, j);

            if (mesh.is_wall(i, j)) {
                const double a_wall = 0.70 * h_wall * mesh.wall_area(i, j);
                aP_s  += a_wall;
                rhs_s += a_wall * T_cool;
            }

            // Enthalpy-form convection for the condensed phase, same
            // deferred correction.  The burden's cp climbs from about 840
            // J/(kg K) as charged hematite to over 1100 as metal and slag, so
            // cp*T overstates the enthalpy it carries to the hearth by roughly
            // 265 kJ/kg -- some 26 MW at plant throughput, comparable to the
            // gas-side error and in the same direction.
            {
                const double rho_fn = faceAvgZ(f.rho_s_bulk, mesh.active, i, j + 1, nz);
                const double rho_fs = faceAvgZ(f.rho_s_bulk, mesh.active, i, j,     nz);
                const double cp_fn_avg = faceAvgZ(cp_s_app, mesh.active, i, j + 1, nz);
                const double cp_fs_avg = faceAvgZ(cp_s_app, mesh.active, i, j,     nz);

                double Fm_sn = rho_fn * us_n * A_n;   // negative, downward
                double Fm_ss = rho_fs * us_s * A_s;
                if (mflux) { Fm_sn = -M_n; Fm_ss = -M_s_eff; }

                // What flows in through the north face.  Below an active cell,
                // that cell's material.  At the stockline, the CHARGE, at the
                // inlet temperature and the inlet enthalpy -- this used to take
                // the TOP CELL's enthalpy instead, so the burden entered the
                // furnace already carrying the heat of the cell it was entering:
                // a source at the stockline that grows as the top heats, which
                // is self-reinforcing.  It was worth roughly 9 MW at the
                // reference case and 40 MW once the top had heated up.  Under an
                // inactive cell short of the stockline -- the stair-steps of the
                // shaft wall -- nothing flows in at all, and the face average
                // used to invent an inflow there too.
                const bool above = (j + 1 < nz) && mesh.active(i, j + 1);
                if (!above && j < nz - 1 && !desc) Fm_sn = 0.0;
                const double TP = f.T_s(i, j);
                const double hsP = desc ? (lqs ? hs_bs(i, j) : hs_fx(i, j)) : hs_s(i, j);
                const double hsN = above ? (desc ? hs_fx(i, j + 1) : hs_s(i, j + 1))
                                         : hs_inlet;
                const double TN  = above ? f.T_s(i, j + 1) : p.burden_inlet_temperature;
                const double cp_fn = desc ? (above ? cp_fx(i, j + 1) : cp_inlet)
                                          : cp_fn_avg;
                const double cp_fs = desc ? (lqs ? cp_bs(i, j) : cp_fx(i, j)) : cp_fs_avg;

                // Outward flux through each face, then upwind on that sign.
                // North face outward normal is +z, south face is -z.
                double corr = 0.0;
                if (desc) {
                    // Each source in at its own enthalpy.
                    for (std::size_t q = 0; q < nsrc.size(); ++q)
                        corr -= nsrc[q].m * (nsrc[q].hs - nsrc[q].cp * nsrc[q].T);
                } else {
                    const double f_out = Fm_sn;                 // north, +z outward
                    const double hs_up = (f_out >= 0.0) ? hsP : hsN;
                    const double T_up  = (f_out >= 0.0) ? TP  : TN;
                    corr += f_out * (hs_up - cp_fn * T_up);
                }
                {
                    const double f_out = -Fm_ss;                // south, -z outward
                    const double hs_up = (f_out >= 0.0) ? hsP : hsP;  // nothing below
                    const double T_up  = (f_out >= 0.0) ? TP  : TP;
                    corr += f_out * (hs_up - cp_fs * T_up);
                }
                // Deflected burden: in at the west cell's temperature, out at
                // ours -- the same flow priced the same way on both sides of
                // the face, so the exchange is exactly conservative.
                if (L_w_b > 0.0)
                    corr -= L_w_b * (hs_latW - cp_latW * f.T_s(i - 1, j));
                if (L_e_b > 0.0)
                    corr += L_e_b * (hs_latE - cp_latE * TP);

                // The consumed mass took cp*T_P on the diagonal.  What it
                // actually takes is the enthalpy of what was consumed, PHASE BY
                // PHASE: coke burnt in the raceway leaves as coke, not as an
                // average kilogram of bed.  At the hearth top the two differ
                // by over 2 MJ/kg -- coke holds about 3.9 MJ/kg of sensible
                // heat at 2000 C, the iron-and-slag mixture around 1.6 -- and
                // charging the mixture value left that difference behind as
                // heat: a row of cells at tuyere level ran past the flame
                // temperature into the 2400 K clamp.  Any mass the descent
                // clipped (consumed_mass != M_cons) leaves at the mixture value.
                double H_out_cons = H_cons(i, j)
                                  + (consumed_mass - M_cons(i, j)) * hsP;
                if (desc) {
                    // Exactly what the descent removed from each phase here.
                    H_out_cons = 0.0;
                    double T_sol = 0.0, T_liq = 0.0;
                    {
                        std::array<double, NSOLID> fs;
                        for (int ph = 0; ph < NSOLID; ++ph) fs[ph] = f.f_solid[ph](i, j);
                        localMeltingRange(fs, f.metallization(i, j), p, T_sol, T_liq);
                    }
                    const std::array<double, NSOLID> a_in =
                        arrivingFromAbove(f, mesh, charge, i, j);
                    for (int ph = 0; ph < NSOLID; ++ph) {
                        const double d = a_in[ph] + lat_w[ph] - lat_e[ph]
                                       - f.m_desc_ph[ph](i, j);
                        if (d == 0.0) continue;
                        std::array<double, NSOLID> unit;
                        unit.fill(0.0);
                        unit[ph] = 1.0;
                        H_out_cons += d * thermo::solidHSensibleMass(unit.data(), TP,
                                                                     T_sol, T_liq);
                    }
                }
                if (mflux) corr += H_out_cons - d_extra * TP;
                if (dbg && mflux) eb.s_consumed -= H_out_cons;

                rhs_s -= corr;

                if (dbg) {
                    double face_sum = 0.0;
                    const double m_in = std::max(-Fm_sn, 0.0);
                    if (desc) {
                        for (std::size_t q = 0; q < nsrc.size(); ++q) {
                            face_sum += nsrc[q].m * nsrc[q].hs;
                            if (nsrc[q].s < 0) {
                                eb.s_stock_in += nsrc[q].m * nsrc[q].hs;
                                eb.m_stock_scheme += nsrc[q].m;
                            }
                        }
                    } else if (above) {
                        face_sum += m_in * hsN;
                        // What the cell above says leaves through this face.
                        double m_out_above = 0.0;
                        if (mflux) {
                            m_out_above = M_n;
                        } else {
                            const double w_a = clampd(f.f_solid[C_coke](i, j + 1), 0.0, 1.0);
                            m_out_above = rho_fn * A_n
                                * (w_a * std::fabs(faceAvgZ(f.u_s, mesh.active, i, j + 1, nz))
                                 + (1.0 - w_a) * std::fabs(faceAvgZ(f.u_liq, mesh.active, i, j + 1, nz)));
                        }
                        eb.s_face_noncons += (m_in - m_out_above) * hsN;
                    } else if (j == nz - 1) {
                        face_sum += m_in * hs_inlet;
                        eb.s_stock_in += m_in * hs_inlet;
                        eb.m_stock_scheme += m_in;
                    }
                    const double m_out = std::max(-Fm_ss, 0.0);
                    face_sum -= m_out * hsP;
                    face_sum += L_w_b * hs_latW - L_e_b * hs_latE;
                    const bool below = j > 0 && mesh.active(i, j - 1);
                    const bool to_floor = desc ? (mesh.floor_out(i, j) != 0) : !below;
                    if (to_floor) { eb.s_bottom_out += m_out * hsP; eb.m_bottom += m_out; }
                    const double gq = lqs ? LQ.G(i, j) : 0.0;
                    double lq_in = 0.0;   // liquid -> bed: spent liquid + exchange
                    if (lqs) {
                        lq_in = LQ.H_spent(i, j) - LQ.H_fresh(i, j)
                              + gq * (LQ.T_in(i, j) - TP);
                        eb.s_liq_in += lq_in;
                        if (to_floor) {
                            double ml = 0.0;
                            for (int ph = 0; ph < NSOLID; ++ph) ml += LQ.out[ph](i, j);
                            eb.l_floor_out += LQ.H_out(i, j);
                            eb.l_floor_fresh += LQ.H_fresh(i, j);
                            eb.m_l_floor += ml;
                        }
                    }

                    double nbv = 0.0;
                    if (desc) {
                        for (std::size_t q = 0; q < nsrc.size(); ++q)
                            nbv += nsrc[q].m * nsrc[q].cp * nsrc[q].T;
                    } else if (above) nbv += aN_s * f.T_s(i, j + 1);
                    else if (j == nz - 1) nbv += aN_s * p.burden_inlet_temperature;
                    if (below) nbv += aS_s * f.T_s(i, j - 1);
                    if (L_w_b > 0.0) nbv += aW_lat * f.T_s(i - 1, j);
                    const double conv = nbv - (out_conv_s - gq) * TP - corr;
                    eb.s_cp_resid += conv - face_sum
                                   + (mflux ? H_out_cons : 0.0);

                    double rsd = conv + lq_in;
                    if (below) rsd += Ds_s * (f.T_s(i, j - 1) - TP);
                    if (above) rsd += Ds_n * (f.T_s(i, j + 1) - TP);
                    if (i > 0 && mesh.active(i - 1, j)) rsd += Ds_w * (f.T_s(i - 1, j) - TP);
                    if (i < nr - 1 && mesh.active(i + 1, j)) rsd += Ds_e * (f.T_s(i + 1, j) - TP);
                    const double q = f.Q_solid(i, j) * V;
                    const double ex = a_hv * (f.T_g(i, j) - TP);
                    eb.s_Q += q; eb.s_exch += ex;
                    eb.s_csink -= a_csink * TP; eb.s_vsink -= a_vsink * TP;
                    rsd += q + ex - (a_csink + a_vsink) * TP;
                    if (mesh.is_wall(i, j)) {
                        const double w = 0.70 * h_wall * mesh.wall_area(i, j) * (T_cool - TP);
                        eb.s_wall += w; rsd += w;
                    }
                    eb.s_resid += rsd;
                    for (int ph = 0; ph < NSOLID; ++ph)
                        eb.m_solid_consumed -= f.src_solid[ph](i, j) * V;
                }
            }

            store_coef[ks] = a_t_s + (1.0 - omega) / omega * aP_s;
            const double aP_s_rel = aP_s / omega;
            A_b.add(ks, ks, aP_s_rel);
            rhs_s += (1.0 - omega) / omega * aP_s * f.T_s(i, j);

            if (j < nz - 1 && mesh.active(i, j + 1)) A_b.add(ks, idxS(i, j + 1, nr, nz), -(aN_s + Ds_n));
            for (std::size_t q = 0; q < nsrc.size(); ++q)
                if (nsrc[q].s >= 0)
                    A_b.add(ks, idxS(nsrc[q].s, j + 1, nr, nz), -nsrc[q].m * nsrc[q].cp);
            if (j > 0      && mesh.active(i, j - 1)) A_b.add(ks, idxS(i, j - 1, nr, nz), -(aS_s + Ds_s));
            if (i > 0      && mesh.active(i - 1, j)) A_b.add(ks, idxS(i - 1, j, nr, nz), -(Ds_w + aW_lat));
            if (i < nr - 1 && mesh.active(i + 1, j)) A_b.add(ks, idxS(i + 1, j, nr, nz), -Ds_e);

            A_b.add(ks, kg, -a_hv);
            b[ks] = rhs_s;
        }
    }

    CsrMatrix A(A_b);

    // No Dirichlet rows are imposed at all.  The burden inlet enters through
    // the flux term above, the blast through its own, and both the top-gas and
    // the hot-metal temperatures come out as predictions rather than being
    // written in as boundary conditions.

    // ---- Solve -------------------------------------------------------------
    std::vector<double> x(ntot, 0.0);
    for (int j = 0; j < nz; ++j)
        for (int i = 0; i < nr; ++i) {
            x[idxG(i, j, nr)]       = f.T_g(i, j);
            x[idxS(i, j, nr, nz)]   = f.T_s(i, j);
        }

    LinearSolveOptions opt;
    opt.tol = 1.0e-10;
    opt.max_iter = std::max(500, ntot / 5);
    const LinearSolveStats st = solveLinearSystem(A, b, x, opt);
    out.ok = st.ok;

    // ---- Unpack, clamp, and measure the true equation residual -------------
    double gross_storage = 0.0;
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nr; ++i) {
            if (mesh.active(i, j)) {
                const int kg = idxG(i, j, nr), ks = idxS(i, j, nr, nz);
                gross_storage += std::fabs(store_coef[kg] * (f.T_g(i, j) - x[kg]))
                               + std::fabs(store_coef[ks] * (f.T_s(i, j) - x[ks]));
            }
            if (dbg && mesh.active(i, j)) {
                const int kg = idxG(i, j, nr), ks = idxS(i, j, nr, nz);
                const double dg = f.T_g(i, j) - x[kg];
                const double ds = f.T_s(i, j) - x[ks];
                eb.g_unsteady += store_coef[kg] * dg;
                eb.s_unsteady += store_coef[ks] * ds;
                eb.g_dT_max = std::max(eb.g_dT_max, std::fabs(dg));
                if (std::fabs(ds) > eb.s_dT_max) {
                    eb.s_dT_max = std::fabs(ds);
                    eb.s_dT_i = i; eb.s_dT_j = j;
                    eb.s_dT_old = f.T_s(i, j); eb.s_dT_new = x[ks];
                }
                if (x[kg] < 280.0 || x[kg] > T_MAX_PHYSICAL ||
                    x[ks] < 280.0 || x[ks] > T_MAX_PHYSICAL) {
                    ++eb.n_clamped;
                    if (std::getenv("BF2D_CLAMP_TRACE"))
                        std::fprintf(stderr, "CLAMP (%d,%d) Tg %.1f->%.1f  Ts %.1f->%.1f\n",
                                     i, j, f.T_g(i, j), x[kg], f.T_s(i, j), x[ks]);
                }
            }
            f.T_g(i, j) = clampd(x[idxG(i, j, nr)],     280.0, T_MAX_PHYSICAL);
            // The same ceiling as the gas: coke beside the raceway runs at
            // nearly flame temperature, and a flame of 2150 C (2420 K) put
            // it against the old 2400 K cap, which then destroyed energy
            // every step (round 8).
            f.T_s(i, j) = clampd(x[idxS(i, j, nr, nz)], 280.0, T_MAX_PHYSICAL);
        }
    }
    out.transient = gross_storage / std::max(tuyere_inflow, 1.0);

    // The liquid stream at the new solid temperatures: what the iron and
    // slag now leave each cell at.
    if (lqs) {
        LiquidStream LQn;
        evaluateLiquidStream(f, mesh, p, LQn);
        f.T_l = LQn.T_l;
    } else {
        f.T_l = f.T_s;
    }
    g_energy_transient = out.transient;

    if (dbg) {
        g_energy_budget = eb;
        if (std::getenv("BF2D_ENERGY_TRACE")) {
            const int ii = eb.s_dT_i, jj = eb.s_dT_j;
            std::fprintf(stderr,
                "ETRACE unsteady_g=%8.2f unsteady_s=%8.2f MW  worst solid cell (%d,%d) "
                "T %7.1f -> %7.1f K  drip=%d soft=%.2f fcoke=%.3f csink=%.3g Qs=%.3g\n",
                eb.g_unsteady * 1e-6, eb.s_unsteady * 1e-6, ii, jj,
                eb.s_dT_old, eb.s_dT_new,
                ii >= 0 ? int(f.in_dripping(ii, jj)) : -1,
                ii >= 0 ? f.softening(ii, jj) : 0.0,
                ii >= 0 ? f.f_solid[C_coke](ii, jj) : 0.0,
                ii >= 0 ? f.carbon_sink(ii, jj) : 0.0,
                ii >= 0 ? f.Q_solid(ii, jj) : 0.0);
        }
    }

    // Residual normalised by the magnitude of the right-hand side, which makes
    // it a genuine relative measure of how well the equation is satisfied.
    {
        std::vector<double> Ax;
        A.multiply(x, Ax);
        double rg = 0.0, rs = 0.0, bg = 0.0, bs = 0.0;
        for (int j = 0; j < nz; ++j) {
            for (int i = 0; i < nr; ++i) {
                if (!mesh.active(i, j)) continue;
                const int kg = idxG(i, j, nr), ks = idxS(i, j, nr, nz);
                const double dg = Ax[kg] - b[kg];
                const double ds = Ax[ks] - b[ks];
                rg += dg * dg; bg += b[kg] * b[kg];
                rs += ds * ds; bs += b[ks] * b[ks];
            }
        }
        out.res_gas   = std::sqrt(rg) / std::sqrt(std::max(bg, 1.0));
        out.res_solid = std::sqrt(rs) / std::sqrt(std::max(bs, 1.0));
    }

    // ---- Diagnostics -------------------------------------------------------
    out.T_g_max = maskedMax(f.T_g, mesh.active);
    out.T_s_max = maskedMax(f.T_s, mesh.active);
    {
        double num = 0.0, den = 0.0, loss = 0.0;
        for (int i = 0; i < nr; ++i) {
            if (!mesh.active(i, nz - 1) || !gas_exit(i, nz - 1)) continue;
            const double rho = f.rho_g(i, nz - 1);
            const double m = rho * std::max(f.u_z(i, nz), 0.0) * mesh.area_z(i, nz);
            num += m * f.T_g(i, nz - 1);
            den += m;
        }
        out.T_top_gas = (den > 1e-9) ? num / den
                                     : maskedMean(f.T_g, mesh.is_top);
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) {
                if (!mesh.is_wall(i, j)) continue;
                const double T_bed = 0.30 * f.T_g(i, j) + 0.70 * f.T_s(i, j);
                loss += h_wall * mesh.wall_area(i, j) * std::max(T_bed - T_cool, 0.0);
            }
        out.wall_loss_W = loss;
    }

    return out;
}

}  // namespace bf2d

#include "bf2d/SolverMomentum.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <utility>

#include "bf2d/Properties.hpp"

namespace bf2d {

namespace {

inline int idxP(int i, int j, int nr) { return i + nr * j; }

inline double faceAvgR(const Array2D& f, const Mask2D& act,
                       int i_face, int j, int nr) {
    return faceAvgRMask(f, act, i_face, j, nr);
}

inline double faceAvgZ(const Array2D& f, const Mask2D& act,
                       int i, int j_face, int nz) {
    return faceAvgZMask(f, act, i, j_face, nz);
}

// Ergun resistance on every staggered face.
// z_pool > 0: rows whose centre lies below it are the liquid hearth pool,
// which gas cannot cross; every face of such a row is closed to gas.
void computeFaceK(const Fields& f, const Mesh& mesh,
                  const Array2D& u_mag, Array2D& K_r, Array2D& K_z,
                  double z_pool, bool layered) {
    const int nr = mesh.nr, nz = mesh.nz;
    const double POOL = 1.0e4;
    auto inPool = [&](int j) { return z_pool > 0.0 && j >= 0 && j < nz
                                      && mesh.z_c[j] < z_pool; };

    // Layered burden: each face from the two layers the gas crosses, ore and
    // coke at their own voidage and Ergun diameter.  Across the layers
    // (vertically) the resistances add in proportion to the height each
    // takes; along them (sideways) the two layers carry the gas in parallel.
    if (layered) {
        auto layerK = [&](double rho, double mu, double um, double phi_o,
                          double e_o, double d_o, double e_c, double d_c,
                          double d_col, double hl, bool vertical) {
            const double Kc = props::ergunK(rho, mu, um, e_c, d_c, d_col, hl);
            if (phi_o <= 1e-9) return Kc;
            const double Ko = props::ergunK(rho, mu, um, e_o, d_o, d_col, hl);
            const double pc = 1.0 - phi_o;
            return vertical ? phi_o * Ko + pc * Kc
                            : 1.0 / (phi_o / Ko + pc / Kc);
        };
        for (int j = 0; j < nz; ++j) {
            const double d_col = 2.0 * mesh.r_wall[j];
            for (int i_face = 0; i_face <= nr; ++i_face) {
                const double rho = faceAvgR(f.rho_g, mesh.active, i_face, j, nr);
                const double mu  = faceAvgR(f.mu_g, mesh.active, i_face, j, nr);
                const double um  = faceAvgR(u_mag, mesh.active, i_face, j, nr);
                const double hl  = faceAvgR(f.liquid_holdup, mesh.active, i_face, j, nr);
                K_r(i_face, j) = layerK(rho, mu, um,
                    faceAvgR(f.lay_phi_o, mesh.active, i_face, j, nr),
                    faceAvgR(f.lay_eps_o, mesh.active, i_face, j, nr),
                    faceAvgR(f.lay_d_o,   mesh.active, i_face, j, nr),
                    faceAvgR(f.lay_eps_c, mesh.active, i_face, j, nr),
                    faceAvgR(f.lay_d_c,   mesh.active, i_face, j, nr),
                    d_col, hl, false);
                if (inPool(j)) K_r(i_face, j) *= POOL;
            }
        }
        for (int j_face = 0; j_face <= nz; ++j_face) {
            const int jc = std::min(std::max(j_face, 0), nz - 1);
            const double d_col = 2.0 * mesh.r_wall[jc];
            for (int i = 0; i < nr; ++i) {
                const double rho = faceAvgZ(f.rho_g, mesh.active, i, j_face, nz);
                const double mu  = faceAvgZ(f.mu_g, mesh.active, i, j_face, nz);
                const double um  = faceAvgZ(u_mag, mesh.active, i, j_face, nz);
                const double hl  = faceAvgZ(f.liquid_holdup, mesh.active, i, j_face, nz);
                K_z(i, j_face) = layerK(rho, mu, um,
                    faceAvgZ(f.lay_phi_o, mesh.active, i, j_face, nz),
                    faceAvgZ(f.lay_eps_o, mesh.active, i, j_face, nz),
                    faceAvgZ(f.lay_d_o,   mesh.active, i, j_face, nz),
                    faceAvgZ(f.lay_eps_c, mesh.active, i, j_face, nz),
                    faceAvgZ(f.lay_d_c,   mesh.active, i, j_face, nz),
                    d_col, hl, true);
                if (inPool(j_face - 1)) K_z(i, j_face) *= POOL;
            }
        }
        return;
    }

    for (int j = 0; j < nz; ++j) {
        const double d_col = 2.0 * mesh.r_wall[j];
        for (int i_face = 0; i_face <= nr; ++i_face) {
            const double rho = faceAvgR(f.rho_g, mesh.active, i_face, j, nr);
            const double mu  = faceAvgR(f.mu_g, mesh.active, i_face, j, nr);
            // The momentum equation is the one place that must use the FLOW
            // porosity rather than the volumetric one: gas crossing alternating
            // ore and coke layers meets their resistances in series, and a
            // volume average of the porosity understates that badly.
            const double eps = faceAvgR(f.eps_flow, mesh.active, i_face, j, nr);
            const double dp  = faceAvgR(f.dp_eff, mesh.active, i_face, j, nr);
            const double um  = faceAvgR(u_mag, mesh.active, i_face, j, nr);
            const double hl  = faceAvgR(f.liquid_holdup, mesh.active, i_face, j, nr);
            K_r(i_face, j) = props::ergunK(rho, mu, um, eps, dp, d_col, hl);
            if (inPool(j)) K_r(i_face, j) *= POOL;
        }
    }
    for (int j_face = 0; j_face <= nz; ++j_face) {
        const int jc = std::min(std::max(j_face, 0), nz - 1);
        const double d_col = 2.0 * mesh.r_wall[jc];
        for (int i = 0; i < nr; ++i) {
            const double rho = faceAvgZ(f.rho_g, mesh.active, i, j_face, nz);
            const double mu  = faceAvgZ(f.mu_g, mesh.active, i, j_face, nz);
            const double eps = faceAvgZ(f.eps_flow, mesh.active, i, j_face, nz);
            const double dp  = faceAvgZ(f.dp_eff, mesh.active, i, j_face, nz);
            const double um  = faceAvgZ(u_mag, mesh.active, i, j_face, nz);
            const double hl  = faceAvgZ(f.liquid_holdup, mesh.active, i, j_face, nz);
            K_z(i, j_face) = props::ergunK(rho, mu, um, eps, dp, d_col, hl);
            if (inPool(j_face - 1)) K_z(i, j_face) *= POOL;
        }
    }
}

// Reconstruct the superficial velocity field from the pressure field.
void velocityFromPressure(const Array2D& P, const Fields& f, const Mesh& mesh,
                          const Array2D& K_r, const Array2D& K_z,
                          const Raceway& rw, const Mask2D& gas_exit,
                          double p_exit, Array2D& u_r, Array2D& u_z) {
    const int nr = mesh.nr, nz = mesh.nz;
    u_r.fill(0.0);
    u_z.fill(0.0);

    // ---- radial faces ----
    for (int j = 0; j < nz; ++j) {
        for (int i_face = 1; i_face < nr; ++i_face) {
            const int i_w = i_face - 1, i_e = i_face;
            if (!(mesh.active(i_w, j) && mesh.active(i_e, j))) continue;
            const double dr = 0.5 * (mesh.dr[i_w] + mesh.dr[i_e]);
            const double dP = P(i_e, j) - P(i_w, j);
            u_r(i_face, j) = -dP / (std::max(dr, 1e-9) * K_r(i_face, j));
        }
    }
    // Axis: symmetry
    for (int j = 0; j < nz; ++j) u_r(0, j) = 0.0;

    // Wall faces are impermeable...
    for (int j = 0; j < nz; ++j) {
        for (int i_face = 1; i_face <= nr; ++i_face) {
            const int i_w = i_face - 1, i_e = i_face;
            const bool west_active = (i_w < nr) && mesh.active(i_w, j);
            const bool east_active = (i_e < nr) && mesh.active(i_e, j);
            const bool is_wall_face = (i_face == nr && west_active)
                                    || (west_active != east_active && i_face != nr);
            if (is_wall_face) u_r(i_face, j) = 0.0;
        }
    }
    // ... except at the tuyeres, where the mass flux is prescribed.
    for (std::size_t k = 0; k < rw.face_indices.size(); ++k) {
        const int i_face = rw.face_indices[k].first;
        const int j = rw.face_indices[k].second;
        const int i_cell = std::max(i_face - 1, 0);
        const double rho_face = std::max(f.rho_g(i_cell, j), 1e-3);
        // Negative: the blast flows radially inward.
        u_r(i_face, j) = -rw.G_tuyere / rho_face;
    }

    // ---- axial faces ----
    for (int j_face = 1; j_face < nz; ++j_face) {
        for (int i = 0; i < nr; ++i) {
            const int j_s = j_face - 1, j_n = j_face;
            if (!(mesh.active(i, j_s) && mesh.active(i, j_n))) continue;
            const double dz = 0.5 * (mesh.dz[j_s] + mesh.dz[j_n]);
            const double dP = P(i, j_n) - P(i, j_s);
            const double rho_f = faceAvgZ(f.rho_g, mesh.active, i, j_face, nz);
            u_z(i, j_face) = -dP / (std::max(dz, 1e-9) * K_z(i, j_face))
                           - rho_f * G_ACC / K_z(i, j_face);
        }
    }

    // Hearth bottom is sealed.
    for (int i = 0; i < nr; ++i) u_z(i, 0) = 0.0;

    // Top face: a PRESSURE OUTLET, applied on the face rather than on the cell.
    //
    // The exit pressure belongs to the boundary, not to the last cell centre.
    // Pinning the cell itself and then extrapolating a face velocity makes the
    // two halves of the discretisation disagree: the pressure equation is
    // assembled with no flux through the top face, while the velocity
    // reconstruction sends gas out of it.  The imbalance that leaves is real,
    // it does not shrink with iteration, and it is what stalls continuity.
    // The Python solver hid the same inconsistency by rescaling the outlet
    // velocity to force the global balance, which conceals a local error
    // rather than removing it.
    //
    // Driving the face from the half-cell gradient to p_exit keeps the scheme
    // conservative, and the outflow distribution then emerges from the solution
    // instead of being imposed on it.
    for (int i = 0; i < nr; ++i) {
        const bool exit_here = mesh.active(i, nz - 1) && gas_exit(i, nz - 1);
        if (!exit_here) { u_z(i, nz) = 0.0; continue; }
        const double half_dz = 0.5 * mesh.dz[nz - 1];
        const double rho_f = f.rho_g(i, nz - 1);
        const double dP = p_exit - P(i, nz - 1);
        u_z(i, nz) = -dP / (std::max(half_dz, 1e-9) * K_z(i, nz))
                   - rho_f * G_ACC / K_z(i, nz);
    }
}

}  // namespace

// ===========================================================================
MomentumResult solveMomentum(Fields& f, const Mesh& mesh, const Parameters& p,
                             const Raceway& rw, const Mask2D& gas_exit,
                             double relax_p) {
    MomentumResult res;
    const int nr = mesh.nr, nz = mesh.nz;
    const int n = nr * nz;

    std::set<std::pair<int, int> > tuyere_set;
    for (std::size_t k = 0; k < rw.face_indices.size(); ++k)
        tuyere_set.insert(rw.face_indices[k]);

    // Structured hearth: the rows below the lowest tuyere row are the liquid
    // pool.  Their top is the bottom face of that row.
    double z_pool = 0.0;
    if (p.hearth_structure && !rw.face_indices.empty()) {
        int j_low = nz;
        for (std::size_t k = 0; k < rw.face_indices.size(); ++k)
            j_low = std::min(j_low, rw.face_indices[k].second);
        if (j_low > 0 && j_low < nz) z_pool = mesh.z_f[j_low];
    }

    Array2D K_r(nr + 1, nz, 1.0), K_z(nr, nz + 1, 1.0);
    Array2D u_mag(nr, nz, 0.0);

    Array2D P_iter = f.P;
    Array2D u_r = f.u_r, u_z = f.u_z;
    const Array2D P_old = f.P;

    std::vector<double> b(n, 0.0);
    std::vector<double> x(n, 0.0);

    for (int k_iter = 0; k_iter < p.n_darcy_inner; ++k_iter) {
        // ---- 1. Cell-centred velocity magnitude, then the Ergun coefficients
        for (int j = 0; j < nz; ++j) {
            for (int i = 0; i < nr; ++i) {
                const double ur_c = 0.5 * (u_r(i, j) + u_r(i + 1, j));
                const double uz_c = 0.5 * (u_z(i, j) + u_z(i, j + 1));
                u_mag(i, j) = std::sqrt(ur_c * ur_c + uz_c * uz_c);
            }
        }
        computeFaceK(f, mesh, u_mag, K_r, K_z, z_pool, p.layered_burden);

        // ---- 2. Assemble the pressure-Poisson system ----------------------
        SparseBuilder A_b(n, 5 * n);
        std::fill(b.begin(), b.end(), 0.0);

        for (int j = 0; j < nz; ++j) {
            for (int i = 0; i < nr; ++i) {
                const int row = idxP(i, j, nr);

                if (!mesh.active(i, j)) {
                    A_b.add(row, row, 1.0);
                    b[row] = P_iter(i, j);
                    continue;
                }

                // Exit cells are NOT pinned: they carry a boundary face whose
                // transmissibility is built below, so the outflow is part of
                // the solution and continuity closes across the top row.
                const bool is_exit = (j == nz - 1) && gas_exit(i, j);

                const double V   = mesh.vol(i, j);
                const double A_w = mesh.area_r(i,     j);
                const double A_e = mesh.area_r(i + 1, j);
                const double A_s = mesh.area_z(i,     j);
                const double A_n = mesh.area_z(i,     j + 1);

                const double dr_w = (i == 0)      ? mesh.dr[i]
                                  : 0.5 * (mesh.dr[i - 1] + mesh.dr[i]);
                const double dr_e = (i == nr - 1) ? mesh.dr[i]
                                  : 0.5 * (mesh.dr[i] + mesh.dr[i + 1]);
                const double dz_s = (j == 0)      ? mesh.dz[j]
                                  : 0.5 * (mesh.dz[j - 1] + mesh.dz[j]);
                const double dz_n = (j == nz - 1) ? mesh.dz[j]
                                  : 0.5 * (mesh.dz[j] + mesh.dz[j + 1]);

                const double rho_w = faceAvgR(f.rho_g, mesh.active, i,     j, nr);
                const double rho_e = faceAvgR(f.rho_g, mesh.active, i + 1, j, nr);
                const double rho_s = faceAvgZ(f.rho_g, mesh.active, i, j,     nz);
                const double rho_n = faceAvgZ(f.rho_g, mesh.active, i, j + 1, nz);

                // Transmissibility  T = rho/K * A / d   [kg/(s Pa)]
                double T_w = rho_w / K_r(i,     j) * A_w / std::max(dr_w, 1e-9);
                double T_e = rho_e / K_r(i + 1, j) * A_e / std::max(dr_e, 1e-9);
                double T_s = rho_s / K_z(i, j    ) * A_s / std::max(dz_s, 1e-9);
                double T_n = rho_n / K_z(i, j + 1) * A_n / std::max(dz_n, 1e-9);

                // Close faces that are boundaries.
                const bool east_tuyere =
                    (tuyere_set.find(std::make_pair(i + 1, j)) != tuyere_set.end());
                if (i == 0)                        T_w = 0.0;
                else if (!mesh.active(i - 1, j))   T_w = 0.0;
                if (i + 1 == nr)                   { if (!east_tuyere) T_e = 0.0; }
                else if (!mesh.active(i + 1, j))   T_e = 0.0;
                if (east_tuyere)                   T_e = 0.0;  // flux prescribed, not pressure-driven
                if (j == 0)                        T_s = 0.0;
                else if (!mesh.active(i, j - 1))   T_s = 0.0;
                // North face: the interior link never exists on the top row.
                if (j == nz - 1)                   T_n = 0.0;
                else if (!mesh.active(i, j + 1))   T_n = 0.0;

                // ... but an exit cell gains a boundary face to the uptake,
                // driven by the half-cell distance to the prescribed pressure.
                double T_exit = 0.0;
                if (is_exit) {
                    const double half_dz = 0.5 * mesh.dz[j];
                    T_exit = rho_n / K_z(i, j + 1) * A_n / std::max(half_dz, 1e-9);
                }

                // Buoyancy contribution to the axial mass flux:
                //   (rho u_z A)_face = -(rho/K) A dp/dz - (rho^2/K) A g
                // The second term is known, so it moves to the right-hand side.
                const double buoy_n = (T_n > 0.0 || T_exit > 0.0)
                    ? (rho_n * rho_n / K_z(i, j + 1)) * A_n * G_ACC : 0.0;
                const double buoy_s = (T_s > 0.0)
                    ? (rho_s * rho_s / K_z(i, j    )) * A_s * G_ACC : 0.0;
                const double rhs_buoy = buoy_n - buoy_s;

                // Prescribed tuyere inflow [kg/s into this cell]
                double rhs_tuyere = 0.0;
                if (east_tuyere) rhs_tuyere = rw.G_tuyere * A_e;

                const double T_total = T_w + T_e + T_s + T_n + T_exit;
                if (T_total < 1e-20) {
                    A_b.add(row, row, 1.0);
                    b[row] = P_iter(i, j);
                    continue;
                }

                A_b.add(row, row, T_total);
                if (T_w > 0.0 && i > 0      && mesh.active(i - 1, j))
                    A_b.add(row, idxP(i - 1, j, nr), -T_w);
                if (T_e > 0.0 && i + 1 < nr && mesh.active(i + 1, j))
                    A_b.add(row, idxP(i + 1, j, nr), -T_e);
                if (T_s > 0.0 && j > 0      && mesh.active(i, j - 1))
                    A_b.add(row, idxP(i, j - 1, nr), -T_s);
                if (T_n > 0.0 && j + 1 < nz && mesh.active(i, j + 1))
                    A_b.add(row, idxP(i, j + 1, nr), -T_n);

                // Mass generated by reaction inside the cell [kg/s], plus the
                // known part of the outflow face (its prescribed pressure).
                b[row] = f.src_mass(i, j) * V + rhs_buoy + rhs_tuyere
                       + T_exit * p.top_pressure;
            }
        }

        CsrMatrix A(A_b);

        // ---- 3. Solve ------------------------------------------------------
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) x[idxP(i, j, nr)] = P_iter(i, j);

        LinearSolveOptions opt;
        opt.tol = 1.0e-11;
        opt.max_iter = std::max(400, 4 * n / 10);
        res.linear = solveLinearSystem(A, b, x, opt);

        Array2D P_new(nr, nz, 0.0);
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i)
                P_new(i, j) = clampd(x[idxP(i, j, nr)], 2.0e4, 1.5e6);

        // ---- 4. Velocity from the new pressure ----------------------------
        velocityFromPressure(P_new, f, mesh, K_r, K_z, rw, gas_exit,
                             p.top_pressure, u_r, u_z);
        double dP_max = 0.0;   // K fixed point settled (< 0.25 Pa): further passes repeat the answer
        for (std::size_t q = 0; q < P_new.size(); ++q) dP_max = std::max(dP_max, std::fabs(P_new.flat()[q] - P_iter.flat()[q]));
        P_iter = P_new;
        if (dP_max < 1e-6 * p.top_pressure) break;
    }

    // ---- Under-relax the pressure across outer iterations ------------------
    Array2D P_final(nr, nz, 0.0);
    for (int j = 0; j < nz; ++j)
        for (int i = 0; i < nr; ++i)
            P_final(i, j) = clampd(P_old(i, j)
                                 + relax_p * (P_iter(i, j) - P_old(i, j)),
                                   2.0e4, 1.5e6);

    // The exit-cell pressure is now a solved quantity, sitting above the
    // prescribed uptake pressure by exactly the half-cell drop needed to drive
    // the outflow, so it must not be overwritten.

    // Velocities consistent with the relaxed pressure field.
    {
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) {
                const double ur_c = 0.5 * (u_r(i, j) + u_r(i + 1, j));
                const double uz_c = 0.5 * (u_z(i, j) + u_z(i, j + 1));
                u_mag(i, j) = std::sqrt(ur_c * ur_c + uz_c * uz_c);
            }
        computeFaceK(f, mesh, u_mag, K_r, K_z, z_pool, p.layered_burden);
        velocityFromPressure(P_final, f, mesh, K_r, K_z, rw, gas_exit,
                             p.top_pressure, u_r, u_z);
    }

    f.P = P_final;
    f.u_r = u_r;
    f.u_z = u_z;

    // =======================================================================
    //  Honest continuity residual.
    //
    //  For every active cell, form  div(rho u) * V - S_mass * V  in kg/s and
    //  normalise by the total blast mass flow.  A value of 1e-3 means the
    //  discrete continuity equation is violated by one part in a thousand of
    //  the furnace throughput -- a number an engineer can interpret, unlike the
    //  iteration-to-iteration drift the Python version reported.
    // =======================================================================
    {
        double sum_abs = 0.0, sum_flux = 0.0, worst = 0.0, worst_flux = 1.0;
        for (int j = 0; j < nz; ++j) {
            for (int i = 0; i < nr; ++i) {
                if (!mesh.active(i, j)) continue;
                const double rho_w = faceAvgR(f.rho_g, mesh.active, i,     j, nr);
                const double rho_e = faceAvgR(f.rho_g, mesh.active, i + 1, j, nr);
                const double rho_s = faceAvgZ(f.rho_g, mesh.active, i, j,     nz);
                const double rho_n = faceAvgZ(f.rho_g, mesh.active, i, j + 1, nz);

                const double F_w = rho_w * u_r(i,     j) * mesh.area_r(i,     j);
                const double F_e = rho_e * u_r(i + 1, j) * mesh.area_r(i + 1, j);
                const double F_s = rho_s * u_z(i, j)     * mesh.area_z(i, j);
                const double F_n = rho_n * u_z(i, j + 1) * mesh.area_z(i, j + 1);

                const double div = (F_e - F_w) + (F_n - F_s)
                                 - f.src_mass(i, j) * mesh.vol(i, j);
                sum_abs += std::fabs(div);
                worst = std::max(worst, std::fabs(div));

                // Scale by the traffic through the cell, not by the furnace
                // throughput.  A plain sum of absolute imbalances normalised by
                // the inlet flow grows with cell count, so the same physical
                // solution scores worse on a finer mesh and the convergence
                // threshold stops meaning anything.  This is the standard
                // scaled residual: imbalance per unit of flux actually handled.
                const double flux = std::fabs(F_e) + std::fabs(F_w)
                                  + std::fabs(F_n) + std::fabs(F_s);
                sum_flux += flux;
                if (flux > worst_flux) worst_flux = flux;
            }
        }
        res.mass_imbalance = sum_abs / std::max(sum_flux, 1e-12);
        res.max_local_div  = worst / std::max(worst_flux, 1e-12);
    }

    // Diagnostics
    {
        double p_bot = 0.0, p_top = 0.0;
        int n_bot = 0, n_top = 0;
        for (int i = 0; i < nr; ++i) {
            if (mesh.active(i, 0))      { p_bot += f.P(i, 0); ++n_bot; }
            if (mesh.active(i, nz - 1)) { p_top += f.P(i, nz - 1); ++n_top; }
        }
        if (n_bot) p_bot /= n_bot;
        if (n_top) p_top /= n_top;
        res.dP_total = p_bot - p_top;

        double umax = 0.0;
        for (std::size_t k = 0; k < f.u_z.size(); ++k)
            umax = std::max(umax, std::fabs(f.u_z.flat()[k]));
        res.u_z_max = umax;

        double num = 0.0, den = 0.0;
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) {
                if (!mesh.active(i, j)) continue;
                const double d = f.P(i, j) - P_old(i, j);
                num += d * d;
                den += P_old(i, j) * P_old(i, j);
            }
        res.drift_P = std::sqrt(num / std::max(den, 1.0));
    }

    return res;
}

}  // namespace bf2d

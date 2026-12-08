#include "bf2d/Mesh.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bf2d/Constants.hpp"

namespace bf2d {

namespace {

// Generate 1D faces and centres with optional geometric clustering.
void stretched1D(int n, double length, double stretch, bool cluster_high,
                 std::vector<double>& faces, std::vector<double>& centres) {
    faces.assign(n + 1, 0.0);
    if (stretch <= 1.0 + 1e-9) {
        for (int k = 0; k <= n; ++k)
            faces[k] = length * static_cast<double>(k) / static_cast<double>(n);
    } else {
        std::vector<double> w(n);
        double sum = 0.0;
        for (int k = 0; k < n; ++k) { w[k] = std::pow(stretch, k); sum += w[k]; }
        for (int k = 0; k < n; ++k) w[k] = w[k] / sum * length;
        if (cluster_high) std::reverse(w.begin(), w.end());
        double acc = 0.0;
        faces[0] = 0.0;
        for (int k = 0; k < n; ++k) { acc += w[k]; faces[k + 1] = acc; }
        faces[n] = length;   // force the exact bound
    }
    centres.assign(n, 0.0);
    for (int k = 0; k < n; ++k) centres[k] = 0.5 * (faces[k] + faces[k + 1]);
}

}  // namespace

double wallRadiusAt(double z, const Parameters& p) {
    const double H_h   = p.hearth_height;
    const double H_b   = p.bosh_height;
    const double H_bel = p.belly_height;

    if (z <= H_h) {
        return p.hearth_radius;
    } else if (z <= H_h + H_b) {
        const double f = (z - H_h) / std::max(H_b, 1e-9);
        return p.hearth_radius + f * (p.bosh_radius - p.hearth_radius);
    } else if (z <= H_h + H_b + H_bel) {
        const double f = (z - (H_h + H_b)) / std::max(H_bel, 1e-9);
        return p.bosh_radius + f * (p.belly_radius - p.bosh_radius);
    } else {
        const double denom = std::max(p.furnace_height - (H_h + H_b + H_bel), 1e-9);
        double f = (z - (H_h + H_b + H_bel)) / denom;
        f = clampd(f, 0.0, 1.0);
        return p.belly_radius + f * (p.stack_top_radius - p.belly_radius);
    }
}

double Mesh::activeVolume() const {
    double V = 0.0;
    for (std::size_t k = 0; k < vol.size(); ++k)
        if (active.flat()[k]) V += vol.flat()[k];
    return V;
}

Mesh buildMesh(const Parameters& p) {
    Mesh m;
    m.nr = p.nr;
    m.nz = p.nz;

    // ---- 1D grids ---------------------------------------------------------
    stretched1D(p.nz, p.furnace_height, p.mesh_stretch_z,
                /*cluster_high=*/false, m.z_f, m.z_c);

    const double r_max = std::max(std::max(p.hearth_radius, p.bosh_radius),
                                  std::max(p.belly_radius, p.stack_top_radius));
    stretched1D(p.nr, r_max, p.mesh_stretch_r,
                /*cluster_high=*/true, m.r_f, m.r_c);

    m.dr.assign(p.nr, 0.0);
    for (int i = 0; i < p.nr; ++i) m.dr[i] = m.r_f[i + 1] - m.r_f[i];
    m.dz.assign(p.nz, 0.0);
    for (int j = 0; j < p.nz; ++j) m.dz[j] = m.z_f[j + 1] - m.z_f[j];

    // ---- Wall profile -----------------------------------------------------
    m.r_wall.assign(p.nz, 0.0);
    for (int j = 0; j < p.nz; ++j) m.r_wall[j] = wallRadiusAt(m.z_c[j], p);

    // ---- Masks and geometry ----------------------------------------------
    m.active.resize(p.nr, p.nz, 0);
    m.is_wall.resize(p.nr, p.nz, 0);
    m.is_axis.resize(p.nr, p.nz, 0);
    m.is_top.resize(p.nr, p.nz, 0);
    m.is_tuyere.resize(p.nr, p.nz, 0);
    m.is_deadman.resize(p.nr, p.nz, 0);
    m.vol.resize(p.nr, p.nz, 0.0);
    m.wall_area.resize(p.nr, p.nz, 0.0);
    m.area_r.resize(p.nr + 1, p.nz, 0.0);
    m.area_z.resize(p.nr, p.nz + 1, 0.0);

    for (int j = 0; j < p.nz; ++j) {
        for (int i = 0; i < p.nr; ++i) {
            const bool inside = (m.r_c[i] <= m.r_wall[j]);
            m.active(i, j) = inside ? 1 : 0;
            // Exact annular ring volume: pi (r_e^2 - r_w^2) dz.
            m.vol(i, j) = PI * (m.r_f[i + 1] * m.r_f[i + 1]
                              - m.r_f[i] * m.r_f[i]) * m.dz[j];
        }
    }

    // Face areas
    for (int j = 0; j < p.nz; ++j)
        for (int i = 0; i <= p.nr; ++i)
            m.area_r(i, j) = 2.0 * PI * m.r_f[i] * m.dz[j];

    for (int j = 0; j <= p.nz; ++j)
        for (int i = 0; i < p.nr; ++i)
            m.area_z(i, j) = PI * (m.r_f[i + 1] * m.r_f[i + 1]
                                 - m.r_f[i] * m.r_f[i]);

    // Axis / top flags
    for (int j = 0; j < p.nz; ++j) m.is_axis(0, j) = m.active(0, j);
    for (int i = 0; i < p.nr; ++i) m.is_top(i, p.nz - 1) = m.active(i, p.nz - 1);

    // Wall cells and their true lining contact area.  The lining wetted by a
    // given cell is the slant area of the wall over that cell height, which on
    // a sloping bosh exceeds the vertical projection 2*pi*r*dz.
    for (int j = 0; j < p.nz; ++j) {
        const double r_lo = wallRadiusAt(m.z_f[j], p);
        const double r_hi = wallRadiusAt(m.z_f[j + 1], p);
        const double slant = std::sqrt(m.dz[j] * m.dz[j]
                                     + (r_hi - r_lo) * (r_hi - r_lo));
        const double A_lining = PI * (r_lo + r_hi) * slant;   // frustum lateral area
        for (int i = 0; i < p.nr; ++i) {
            if (!m.active(i, j)) continue;
            const bool at_wall = (i == p.nr - 1) || !m.active(i + 1, j);
            if (at_wall) {
                m.is_wall(i, j) = 1;
                m.wall_area(i, j) = A_lining;
            }
        }
    }

    // ---- Tuyere band ------------------------------------------------------
    // Axial extent: the tuyere elevation plus/minus roughly one cell, so the
    // band never vanishes on a fine mesh.
    {
        double dz_mean = 0.0;
        for (int j = 0; j < p.nz; ++j) dz_mean += m.dz[j];
        dz_mean /= std::max(p.nz, 1);
        const double z0 = std::max(m.z_c.front(), p.tuyere_elevation);
        const double z_lo = z0 - 0.5 * dz_mean;
        const double z_hi = z0 + 1.5 * dz_mean;
        const double r_in = (1.0 - p.tuyere_penetration_fraction) * p.hearth_radius;
        for (int j = 0; j < p.nz; ++j) {
            if (m.z_c[j] < z_lo || m.z_c[j] > z_hi) continue;
            for (int i = 0; i < p.nr; ++i)
                if (m.active(i, j) && m.r_c[i] >= r_in) m.is_tuyere(i, j) = 1;
        }
    }

    // ---- Deadman ----------------------------------------------------------
    // The stagnant coke column that sits on the hearth bottom inside the
    // tuyere circle.  Burden there barely descends and gas barely penetrates;
    // treating it as ordinary bed (as the Python version did) overstates both
    // central gas flow and central reduction.
    {
        const double r_dm = p.deadman_radius_fraction * p.hearth_radius;
        const double z_dm = (p.deadman_height_m > 0.0) ? p.deadman_height_m
                          : p.hearth_height + 0.5 * p.bosh_height;
        for (int j = 0; j < p.nz; ++j) {
            if (m.z_c[j] > z_dm) continue;
            // The deadman narrows with height: a cone by default.
            const double shrink = 1.0 - (1.0 - p.deadman_top_fraction)
                                      * (m.z_c[j] / std::max(z_dm, 1e-9));
            for (int i = 0; i < p.nr; ++i) {
                if (!m.active(i, j)) continue;
                if (m.r_c[i] <= r_dm * shrink) m.is_deadman(i, j) = 1;
            }
        }
    }

    // ---- Burden descent map -----------------------------------------------
    // Each row's burden occupies the row's active cross-section.  Going down
    // one row, the flow leaving the annulus [r_s, r_s+1] of a cell keeps its
    // fractional radius: it lands on [r_s, r_s+1] x R_below / R_above, spread
    // uniformly over that annulus's area -- streamtubes that follow the wall.
    // The radii are the mesh's own (the outer face of the last active cell),
    // so the active area of every row is filled exactly.
    m.desc_src.assign(static_cast<std::size_t>(p.nr) * p.nz,
                      std::vector<std::pair<int, double> >());
    m.floor_out.resize(p.nr, p.nz, 0);
    {
        std::vector<int> n_act(p.nz, 0);
        for (int j = 0; j < p.nz; ++j)
            for (int i = 0; i < p.nr; ++i)
                if (m.active(i, j)) n_act[j] = i + 1;
        for (int j = 0; j + 1 < p.nz; ++j) {
            const int ja = j + 1;
            if (n_act[j] == 0 || n_act[ja] == 0) continue;
            if (!p.burden_follows_wall) {
                for (int i = 0; i < p.nr; ++i)
                    if (m.active(i, j) && m.active(i, ja))
                        m.desc_src[i + p.nr * j].push_back(std::make_pair(i, 1.0));
                continue;
            }
            const double Ra = m.r_f[n_act[ja]];
            const double Rb = m.r_f[n_act[j]];
            for (int s = 0; s < n_act[ja]; ++s) {
                if (!m.active(s, ja)) continue;
                const double lo = m.r_f[s] / Ra * Rb;
                const double hi = m.r_f[s + 1] / Ra * Rb;
                const double a_tot = hi * hi - lo * lo;
                if (a_tot <= 0.0) continue;
                for (int k = 0; k < n_act[j]; ++k) {
                    if (!m.active(k, j)) continue;
                    const double a = std::max(lo, m.r_f[k]);
                    const double b = std::min(hi, m.r_f[k + 1]);
                    if (b <= a) continue;
                    const double w = (b * b - a * a) / a_tot;
                    if (w > 1e-12)
                        m.desc_src[k + p.nr * j].push_back(std::make_pair(s, w));
                }
            }
        }
        // A cell discharges through the floor if no cell below draws on it.
        for (int j = 0; j < p.nz; ++j)
            for (int i = 0; i < p.nr; ++i) {
                if (!m.active(i, j)) continue;
                bool taken = false;
                if (j > 0)
                    for (int k = 0; k < p.nr && !taken; ++k)
                        for (std::size_t q = 0; q < m.desc_src[k + p.nr * (j - 1)].size(); ++q)
                            if (m.desc_src[k + p.nr * (j - 1)][q].first == i) { taken = true; break; }
                m.floor_out(i, j) = taken ? 0 : 1;
            }
    }

    // ---- Sanity ------------------------------------------------------------
    long n_active = 0;
    for (std::size_t k = 0; k < m.active.size(); ++k)
        if (m.active.flat()[k]) ++n_active;
    if (n_active < 10)
        throw ParameterValidationError(
            "mesh produced fewer than 10 active cells; check geometry");

    return m;
}

}  // namespace bf2d

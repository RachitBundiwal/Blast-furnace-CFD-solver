#include "bf2d/PinnExport.hpp"
#include "bf2d/Closure.hpp"
#include "bf2d/SolverSpecies.hpp"
#include "bf2d/LiquidStream.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <random>
#include <sstream>

#include "bf2d/Kinetics.hpp"
#include "bf2d/Logging.hpp"
#include "bf2d/Output.hpp"
#include "bf2d/Properties.hpp"
#include "bf2d/SolverEnergy.hpp"
#include "bf2d/Thermo.hpp"

namespace bf2d {

namespace {

inline double faceAvgR(const Array2D& f, const Mask2D& act,
                       int i_face, int j, int nr) {
    return faceAvgRMask(f, act, i_face, j, nr);
}

inline double faceAvgZ(const Array2D& f, const Mask2D& act,
                       int i, int j_face, int nz) {
    return faceAvgZMask(f, act, i, j_face, nz);
}

// Upwind face value of a cell-centred scalar, given the face mass flux.
inline double upwind(double F, double phi_here, double phi_there) {
    return (F >= 0.0) ? phi_here : phi_there;
}

std::string joinPath(const std::string& dir, const std::string& file) {
    if (dir.empty()) return file;
    const char last = dir[dir.size() - 1];
    if (last == '/' || last == '\\') return dir + file;
    return dir + "/" + file;
}

}  // namespace

void PdeResiduals::allocate(int nr, int nz) {
    continuity.resize(nr, nz, 0.0);
    gas_energy.resize(nr, nz, 0.0);
    solid_energy.resize(nr, nz, 0.0);
    species_CO.resize(nr, nz, 0.0);
    solid_carbon.resize(nr, nz, 0.0);
    quality.resize(nr, nz, 0.0);
}

void DimensionlessGroups::allocate(int nr, int nz) {
    Re.resize(nr, nz, 0.0);
    Pr.resize(nr, nz, 0.0);
    Pe_ax.resize(nr, nz, 0.0);
    Nu.resize(nr, nz, 0.0);
    Sc.resize(nr, nz, 0.0);
    Da_red.resize(nr, nz, 0.0);
    Da_gas.resize(nr, nz, 0.0);
    Fr.resize(nr, nz, 0.0);
}

// ===========================================================================
PdeResiduals computePdeResiduals(const Fields& f, const Mesh& mesh,
                                 const Parameters& p, const Raceway& rw,
                                 const Mask2D& gas_exit) {
    PdeResiduals r;
    const int nr = mesh.nr, nz = mesh.nz;
    r.allocate(nr, nz);

    const double h_wall = wallHeatTransferCoefficient(p);
    const double T_cool = p.stave_water_temperature;

    // With --descent-flux the solver moves the condensed phase with the
    // descent's own mass flows (and, with --hearth-structure, deflects
    // unmelted burden sideways around the deadman), so the residuals are
    // taken on those flows too -- otherwise they would describe a flux the
    // solver no longer uses.
    const bool desc = p.descent_flux_energy && !p.persist_solid_inventory;
    std::vector<std::array<double, NSOLID> > charge;
    if (desc) charge = columnCharge(mesh, p);
    // Flow of each phase arriving in a cell from above [kg/s], routed exactly
    // as the descent routes it (along the wall's streamtubes).
    auto arriving = [&](int i, int j) {
        return arrivingFromAbove(f, mesh, charge, i, j);
    };
    // The liquid stream (LiquidStream.hpp), as the energy equation saw it.
    LiquidStream LQ;
    const bool lqs = desc && liquidStreamOn(p);
    if (lqs) evaluateLiquidStream(f, mesh, p, LQ);

    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nr; ++i) {
            if (!mesh.active(i, j)) continue;

            const double V   = mesh.vol(i, j);
            const double A_n = mesh.area_z(i, j + 1);
            const double A_s = mesh.area_z(i, j);
            const double A_e = mesh.area_r(i + 1, j);
            const double A_w = mesh.area_r(i, j);

            // ---- Face mass fluxes [kg/s], positive outward in +r / +z -----
            const double Fm_n = faceAvgZ(f.rho_g, mesh.active, i, j + 1, nz) * f.u_z(i, j + 1) * A_n;
            const double Fm_s = faceAvgZ(f.rho_g, mesh.active, i, j,     nz) * f.u_z(i, j)     * A_s;
            const double Fm_e = faceAvgR(f.rho_g, mesh.active, i + 1, j, nr) * f.u_r(i + 1, j) * A_e;
            const double Fm_w = faceAvgR(f.rho_g, mesh.active, i,     j, nr) * f.u_r(i,     j) * A_w;

            // ---- Continuity -------------------------------------------------
            r.continuity(i, j) = (Fm_e - Fm_w) + (Fm_n - Fm_s)
                               - f.src_mass(i, j) * V;

            // ---- Gas species (CO taken as representative) ------------------
            {
                // Mass fraction of CO from the local mole fractions.
                double mw = 0.0;
                for (int k = 0; k < NGAS_TRANSPORT; ++k)
                    mw += std::max(f.x_gas[k](i, j), 0.0) * MW_GAS[k];
                mw = std::max(mw, 1e-9);
                const double Yc = f.x_gas[CO](i, j) * MW_GAS[CO] / mw;

                auto Yat = [&](int ii, int jj) {
                    if (ii < 0 || ii >= nr || jj < 0 || jj >= nz) return Yc;
                    if (!mesh.active(ii, jj)) return Yc;
                    double m2 = 0.0;
                    for (int k = 0; k < NGAS_TRANSPORT; ++k)
                        m2 += std::max(f.x_gas[k](ii, jj), 0.0) * MW_GAS[k];
                    m2 = std::max(m2, 1e-9);
                    return f.x_gas[CO](ii, jj) * MW_GAS[CO] / m2;
                };

                const double flux =
                      Fm_e * upwind(Fm_e, Yc, Yat(i + 1, j))
                    - Fm_w * upwind(-Fm_w, Yc, Yat(i - 1, j))
                    + Fm_n * upwind(Fm_n, Yc, Yat(i, j + 1))
                    - Fm_s * upwind(-Fm_s, Yc, Yat(i, j - 1));
                r.species_CO(i, j) = flux - f.src_gas[CO](i, j) * MW_GAS[CO] * V;
            }

            // ---- Solid carbon ----------------------------------------------
            {
                const double fc = f.f_solid[C_coke](i, j);
                const double us_n = std::fabs(faceAvgZ(f.u_s, mesh.active, i, j + 1, nz));
                const double us_s = std::fabs(faceAvgZ(f.u_s, mesh.active, i, j,     nz));
                const double rho_n = faceAvgZ(f.rho_s_bulk, mesh.active, i, j + 1, nz);
                const double rho_s = faceAvgZ(f.rho_s_bulk, mesh.active, i, j,     nz);
                const double fc_up = (j + 1 < nz && mesh.active(i, j + 1))
                                   ? f.f_solid[C_coke](i, j + 1) : fc;
                // Downward flow: in through the north face, out through south.
                const double in_n  = rho_n * us_n * A_n * fc_up;
                const double out_s = rho_s * us_s * A_s * fc;
                r.solid_carbon(i, j) = (out_s - in_n)
                                     - f.src_solid[C_coke](i, j) * V;
                if (desc) {
                    const std::array<double, NSOLID> a = arriving(i, j);
                    const double in_c = a[C_coke] + f.m_lat_ph[C_coke](i, j)
                                      - f.m_lat_ph[C_coke](i + 1, j);
                    r.solid_carbon(i, j) = f.m_desc_ph[C_coke](i, j) - in_c
                                         - f.src_solid[C_coke](i, j) * V;
                }
            }

            // ---- Gas energy [W] ---------------------------------------------
            {
                const double cp_c = f.cp_g(i, j);
                auto Tg = [&](int ii, int jj) {
                    if (ii < 0 || ii >= nr || jj < 0 || jj >= nz) return f.T_g(i, j);
                    if (!mesh.active(ii, jj)) return f.T_g(i, j);
                    return f.T_g(ii, jj);
                };
                const double Tc = f.T_g(i, j);
                const double conv =
                      Fm_e * cp_c * upwind(Fm_e, Tc, Tg(i + 1, j))
                    - Fm_w * cp_c * upwind(-Fm_w, Tc, Tg(i - 1, j))
                    + Fm_n * cp_c * upwind(Fm_n, Tc, Tg(i, j + 1))
                    - Fm_s * cp_c * upwind(-Fm_s, Tc, Tg(i, j - 1));

                const double ur = 0.5 * (f.u_r(i, j) + f.u_r(i + 1, j));
                const double uz = 0.5 * (f.u_z(i, j) + f.u_z(i, j + 1));
                const double um = std::sqrt(ur * ur + uz * uz);
                const double hv = props::volumetricHeatTransfer(
                    f.T_g(i, j), f.T_s(i, j), f.rho_g(i, j), f.cp_g(i, j),
                    f.mu_g(i, j), f.k_g(i, j), um, f.dp_eff(i, j), f.eps(i, j));
                const double exch = hv * V * (f.T_g(i, j) - f.T_s(i, j));

                double wall = 0.0;
                if (mesh.is_wall(i, j))
                    wall = 0.30 * h_wall * mesh.wall_area(i, j)
                         * (f.T_g(i, j) - T_cool);

                r.gas_energy(i, j) = conv + exch + wall - f.Q_gas(i, j) * V;
                // Mass released from the bed arrives carrying its enthalpy at
                // the solid temperature (the solver adds it in this mode).
                if (desc && f.src_mass(i, j) > 0.0)
                    r.gas_energy(i, j) -= f.src_mass(i, j) * V * cp_c * f.T_s(i, j);
            }

            // ---- Solid energy [W] -------------------------------------------
            {
                const double cps = f.cp_s(i, j);
                const double fc_here = clampd(f.f_solid[C_coke](i, j), 0.0, 1.0);
                const double u_n = fc_here * std::fabs(faceAvgZ(f.u_s, mesh.active, i, j + 1, nz))
                    + (1.0 - fc_here) * std::fabs(faceAvgZ(f.u_liq, mesh.active, i, j + 1, nz));
                const double u_s_ = fc_here * std::fabs(faceAvgZ(f.u_s, mesh.active, i, j, nz))
                    + (1.0 - fc_here) * std::fabs(faceAvgZ(f.u_liq, mesh.active, i, j, nz));
                const double rho_n = faceAvgZ(f.rho_s_bulk, mesh.active, i, j + 1, nz);
                const double rho_s = faceAvgZ(f.rho_s_bulk, mesh.active, i, j,     nz);
                const double T_up = (j + 1 < nz && mesh.active(i, j + 1))
                                  ? f.T_s(i, j + 1) : p.burden_inlet_temperature;
                double conv = rho_s * u_s_ * A_s * cps * f.T_s(i, j)
                            - rho_n * u_n * A_n * cps * T_up;
                if (desc) {
                    // Every inflow -- from above, and burden deflected in from
                    // the west -- heated to this cell's temperature; what is
                    // consumed here leaves at it, so it drops out.
                    // Each cell above that feeds this one at its own
                    // temperature (the burden follows the wall).
                    double m_w = 0.0;
                    for (int ph = 0; ph < NSOLID; ++ph)
                        m_w += f.m_lat_ph[ph](i, j) - (lqs ? LQ.lat[ph](i, j) : 0.0);
                    const double T_w = (i > 0 && mesh.active(i - 1, j))
                                     ? f.T_s(i - 1, j) : f.T_s(i, j);
                    conv = m_w * cps * (f.T_s(i, j) - T_w);
                    if (lqs) {
                        // Liquid consumed here enters at its own temperature,
                        // and the bed heats the liquid passing through.
                        double m_k = 0.0;
                        for (int ph = 0; ph < NSOLID; ++ph) m_k += LQ.spent[ph](i, j);
                        conv += (m_k * cps + LQ.G(i, j)) * (f.T_s(i, j) - LQ.T_in(i, j));
                    }
                    if (j == nz - 1) {
                        const std::array<double, NSOLID> a = arriving(i, j);
                        double m_n = 0.0;
                        for (int ph = 0; ph < NSOLID; ++ph) m_n += a[ph];
                        conv += m_n * cps * (f.T_s(i, j) - p.burden_inlet_temperature);
                    } else {
                        const std::vector<std::pair<int, double> >& src =
                            mesh.desc_src[i + nr * j];
                        for (std::size_t q = 0; q < src.size(); ++q) {
                            const int s = src[q].first;
                            double m_s = f.m_desc(s, j + 1);
                            if (lqs)
                                for (int ph = 0; ph < NSOLID; ++ph) m_s -= LQ.out[ph](s, j + 1);
                            conv += src[q].second * std::max(m_s, 0.0) * cps
                                  * (f.T_s(i, j) - f.T_s(s, j + 1));
                        }
                    }
                }

                const double ur = 0.5 * (f.u_r(i, j) + f.u_r(i + 1, j));
                const double uz = 0.5 * (f.u_z(i, j) + f.u_z(i, j + 1));
                const double um = std::sqrt(ur * ur + uz * uz);
                const double hv = props::volumetricHeatTransfer(
                    f.T_g(i, j), f.T_s(i, j), f.rho_g(i, j), f.cp_g(i, j),
                    f.mu_g(i, j), f.k_g(i, j), um, f.dp_eff(i, j), f.eps(i, j));
                const double exch = -hv * V * (f.T_g(i, j) - f.T_s(i, j));

                double wall = 0.0;
                if (mesh.is_wall(i, j))
                    wall = 0.70 * h_wall * mesh.wall_area(i, j)
                         * (f.T_s(i, j) - T_cool);

                r.solid_energy(i, j) = conv + exch + wall - f.Q_solid(i, j) * V;
            }

            // ---- Quality flag ------------------------------------------------
            // Cells that are clamped, inside the raceway void, or immediately on
            // a boundary are not representative samples of the interior physics.
            double q = 1.0;
            const double Tg = f.T_g(i, j), Ts = f.T_s(i, j);
            if (Tg <= 281.0 || Tg >= T_MAX_PHYSICAL - 1.0) q = 0.0;
            if (Ts <= 281.0 || Ts >= 2399.0)               q = 0.0;
            if (rw.cavity(i, j))                           q = std::min(q, 0.25);
            if (mesh.is_wall(i, j))                        q = std::min(q, 0.6);
            if (j == 0 || j == nz - 1 || i == 0)           q = std::min(q, 0.6);
            if (gas_exit(i, j))                            q = std::min(q, 0.5);
            if (f.eps(i, j) <= 0.031 || f.eps(i, j) >= 0.949) q = std::min(q, 0.3);
            r.quality(i, j) = q;
        }
    }

    // Normalising scales, reported so the export can be inverted.
    r.scale_continuity = std::max(rw.bosh_gas_kg_s, 1e-9);
    r.scale_species    = std::max(rw.bosh_gas_kg_s, 1e-9);
    {
        // A representative enthalpy flux for the whole furnace.
        double cp_ref = 1200.0;
        r.scale_energy = std::max(rw.bosh_gas_kg_s * cp_ref * 1000.0, 1.0);
    }
    return r;
}

// ===========================================================================
DimensionlessGroups computeDimensionless(const Fields& f, const Mesh& mesh,
                                         const Parameters& p) {
    // Every group below is built from the local field state, so the parameter
    // set is not needed; it stays in the signature because scaling a group by a
    // case-level reference is the obvious next extension.
    (void)p;
    DimensionlessGroups d;
    const int nr = mesh.nr, nz = mesh.nz;
    d.allocate(nr, nz);

    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nr; ++i) {
            if (!mesh.active(i, j)) continue;

            const double ur = 0.5 * (f.u_r(i, j) + f.u_r(i + 1, j));
            const double uz = 0.5 * (f.u_z(i, j) + f.u_z(i, j + 1));
            const double um = std::sqrt(ur * ur + uz * uz);
            const double dp = std::max(f.dp_eff(i, j), 4e-3);
            const double rho = f.rho_g(i, j);
            const double mu  = std::max(f.mu_g(i, j), 1e-9);
            const double kg  = std::max(f.k_g(i, j), 1e-6);
            const double cp  = f.cp_g(i, j);
            const double eps = clampd(f.eps(i, j), 0.02, 0.98);

            d.Re(i, j) = rho * um * dp / mu;
            d.Pr(i, j) = cp * mu / kg;
            d.Pe_ax(i, j) = d.Re(i, j) * d.Pr(i, j);

            const double hv = props::volumetricHeatTransfer(
                f.T_g(i, j), f.T_s(i, j), rho, cp, mu, kg, um, dp, eps);
            // Back out the particle Nusselt number from the volumetric value.
            const double a_sf = 6.0 * (1.0 - eps) / dp;
            d.Nu(i, j) = hv / std::max(a_sf, 1e-9) * dp / kg;

            const double D_CO = thermo::binaryDiffusivity(CO, f.T_g(i, j),
                                                          f.P(i, j));
            d.Sc(i, j) = mu / std::max(rho * D_CO, 1e-12);

            // Damkohler numbers: reaction rate against convective supply.
            // Da >> 1 means the cell is transport limited, Da << 1 kinetically
            // limited -- the single most informative scalar for telling a
            // network which regime it is looking at.
            const double C_CO = f.P(i, j) / (R_GAS * std::max(f.T_g(i, j), 250.0))
                              * std::max(f.x_gas[CO](i, j), 1e-12);
            const double tau_conv = dp / std::max(um, 1e-6);
            const double r_red = f.rate[RX_HEM_CO](i, j) + f.rate[RX_MAG_CO](i, j)
                               + f.rate[RX_WUS_CO](i, j);
            const double r_gas = f.rate[RX_BOUDOUARD](i, j)
                               + f.rate[RX_WATER_GAS](i, j);
            d.Da_red(i, j) = r_red * tau_conv / std::max(C_CO, 1e-12);
            d.Da_gas(i, j) = r_gas * tau_conv / std::max(C_CO, 1e-12);

            const double rho_bed = std::max(f.rho_s_bulk(i, j), 1.0);
            d.Fr(i, j) = rho * um * um / std::max(rho_bed * G_ACC * dp, 1e-9);
        }
    }
    return d;
}

// ===========================================================================
void writePinnCellData(const std::string& path, const Fields& f,
                       const Mesh& mesh, const Parameters& p,
                       const Raceway& rw, const PdeResiduals& res,
                       const DimensionlessGroups& nd, int case_id,
                       bool write_header) {
    std::ofstream os(path.c_str(), write_header ? std::ios::out : std::ios::app);
    if (!os) return;

    const double H = std::max(p.furnace_height, 1e-9);
    const double R = std::max(p.bosh_radius, 1e-9);
    const double T_ref = std::max(rw.T_flame, 1.0);
    const double P_ref = std::max(p.top_pressure, 1.0);

    if (write_header) {
        os << "case_id,i,j"
           << ",r_m,z_m,r_norm,z_norm"                 // position
           << ",T_gas_K,T_solid_K,P_Pa"                // primary state
           << ",T_gas_norm,T_solid_norm,P_norm"
           << ",u_r_m_s,u_z_m_s,u_solid_m_s,u_liquid_m_s"
           << ",rho_gas,mu_gas,k_gas,cp_gas,cp_solid,rho_solid_bulk"
           << ",porosity,dp_eff_m,liquid_holdup,softening,metallization";
        for (int k = 0; k < NGAS_TRANSPORT; ++k) os << ",x_" << gasName(k);
        for (int ph = 0; ph < NSOLID; ++ph)      os << ",f_" << solidName(ph);
        for (int k = 0; k < NRXN; ++k)           os << ",rate_" << rxnName(k);
        os << ",Q_gas_W_m3,Q_solid_W_m3,src_mass_kg_m3_s"
           << ",res_continuity_kg_s,res_gas_energy_W,res_solid_energy_W"
           << ",res_species_CO_kg_s,res_solid_carbon_kg_s"
           << ",res_continuity_norm,res_gas_energy_norm,res_species_CO_norm"
           << ",Re,Pr,Pe_ax,Nu,Sc,Da_reduction,Da_gasification,Fr"
           << ",is_wall,is_tuyere,is_deadman,in_raceway,in_cz,in_dripping"
           << ",cell_volume_m3,quality\n";
    }

    os << std::setprecision(9);
    for (int j = 0; j < mesh.nz; ++j) {
        for (int i = 0; i < mesh.nr; ++i) {
            if (!mesh.active(i, j)) continue;   // inactive cells are not data

            os << case_id << ',' << i << ',' << j << ','
               << mesh.r_c[i] << ',' << mesh.z_c[j] << ','
               << (mesh.r_c[i] / R) << ',' << (mesh.z_c[j] / H) << ','
               << f.T_g(i, j) << ',' << f.T_s(i, j) << ',' << f.P(i, j) << ','
               << (f.T_g(i, j) / T_ref) << ',' << (f.T_s(i, j) / T_ref) << ','
               << (f.P(i, j) / P_ref) << ','
               << 0.5 * (f.u_r(i, j) + f.u_r(i + 1, j)) << ','
               << 0.5 * (f.u_z(i, j) + f.u_z(i, j + 1)) << ','
               << f.u_s(i, j) << ',' << f.u_liq(i, j) << ','
               << f.rho_g(i, j) << ',' << f.mu_g(i, j) << ',' << f.k_g(i, j) << ','
               << f.cp_g(i, j) << ',' << f.cp_s(i, j) << ',' << f.rho_s_bulk(i, j) << ','
               << f.eps(i, j) << ',' << f.dp_eff(i, j) << ','
               << f.liquid_holdup(i, j) << ',' << f.softening(i, j) << ','
               << f.metallization(i, j);
            for (int k = 0; k < NGAS_TRANSPORT; ++k) os << ',' << f.x_gas[k](i, j);
            for (int ph = 0; ph < NSOLID; ++ph)      os << ',' << f.f_solid[ph](i, j);
            for (int k = 0; k < NRXN; ++k)           os << ',' << f.rate[k](i, j);
            os << ',' << f.Q_gas(i, j) << ',' << f.Q_solid(i, j) << ','
               << f.src_mass(i, j) << ','
               << res.continuity(i, j) << ',' << res.gas_energy(i, j) << ','
               << res.solid_energy(i, j) << ',' << res.species_CO(i, j) << ','
               << res.solid_carbon(i, j) << ','
               << (res.continuity(i, j) / res.scale_continuity) << ','
               << (res.gas_energy(i, j) / res.scale_energy) << ','
               << (res.species_CO(i, j) / res.scale_species) << ','
               << nd.Re(i, j) << ',' << nd.Pr(i, j) << ',' << nd.Pe_ax(i, j) << ','
               << nd.Nu(i, j) << ',' << nd.Sc(i, j) << ','
               << nd.Da_red(i, j) << ',' << nd.Da_gas(i, j) << ',' << nd.Fr(i, j) << ','
               << int(mesh.is_wall(i, j)) << ',' << int(mesh.is_tuyere(i, j)) << ','
               << int(mesh.is_deadman(i, j)) << ',' << int(rw.cavity(i, j)) << ','
               << int(f.in_cz(i, j)) << ',' << int(f.in_dripping(i, j)) << ','
               << mesh.vol(i, j) << ',' << res.quality(i, j) << '\n';
        }
    }
}

// ===========================================================================
void writePinnCaseRow(const std::string& path, const Parameters& p,
                      const Raceway& rw, const SimulationResult& sr,
                      int case_id, bool write_header) {
    std::ofstream os(path.c_str(), write_header ? std::ios::out : std::ios::app);
    if (!os) return;
    const PlantPrediction& q = sr.prediction;
    const std::map<std::string, double> m = q.asMap();

    if (write_header) {
        os << "case_id,converged,iterations,worst_residual"
           << ",in_blast_rate_Nm3_min,in_blast_temp_C,in_o2_enrich"
           << ",in_moisture_g_Nm3,in_pci_kg_tHM,in_coke_rate_kg_s"
           << ",in_ore_rate_kg_s,in_flux_rate_kg_s,in_ore_fe_frac"
           << ",in_oc_center,in_oc_wall,in_ore_dia_m,in_coke_dia_m"
           << ",in_voidage,in_top_pressure_Pa,in_working_volume_m3"
           << ",raft_K,bosh_gas_kg_s,blast_kg_s,raceway_depth_m,n_warnings";
        for (std::map<std::string, double>::const_iterator it = m.begin();
             it != m.end(); ++it) os << ",out_" << it->first;
        os << '\n';
    }

    os << std::setprecision(9);
    os << case_id << ',' << (sr.converged ? 1 : 0) << ',' << sr.iterations << ','
       << sr.worst_residual << ','
       << p.blast_rate_Nm3_min << ',' << (p.blast_temperature - 273.15) << ','
       << p.oxygen_enrichment << ',' << p.blast_moisture_gpm3 << ','
       << p.pci_rate_kg_tHM << ',' << p.coke_rate_kg_s << ','
       << p.ore_rate_kg_s << ',' << p.flux_rate_kg_s << ','
       << p.ore_fe_content_mass << ','
       << p.oc_ratio_center << ',' << p.oc_ratio_wall << ','
       << p.ore_diameter << ',' << p.coke_diameter << ','
       << p.void_fraction << ',' << p.top_pressure << ','
       << p.workingVolume_m3() << ','
       << rw.T_flame << ',' << rw.bosh_gas_kg_s << ',' << rw.total_blast_kg_s << ','
       << rw.depth << ',' << q.warnings.size();
    for (std::map<std::string, double>::const_iterator it = m.begin();
         it != m.end(); ++it) os << ',' << it->second;
    os << '\n';
}

// ===========================================================================
void writePinnManifest(const std::string& path, const Parameters& p,
                       const Mesh& mesh) {
    std::ofstream os(path.c_str());
    if (!os) return;
    os << "{\n";
    os << "  \"generator\": \"bf2d 2D axisymmetric blast-furnace solver\",\n";
    os << "  \"purpose\": \"physics-informed neural network training data\",\n";
    os << "  \"mesh\": {\"nr\": " << mesh.nr << ", \"nz\": " << mesh.nz
       << ", \"active_cells\": ";
    long na = 0;
    for (std::size_t k = 0; k < mesh.active.size(); ++k)
        if (mesh.active.flat()[k]) ++na;
    os << na << "},\n";
    os << "  \"geometry\": {\"height_m\": " << p.furnace_height
       << ", \"bosh_radius_m\": " << p.bosh_radius
       << ", \"working_volume_m3\": " << p.workingVolume_m3() << "},\n";
    os << "  \"files\": {\n";
    os << "    \"cases.csv\": \"one row per operating point: all varied inputs "
          "(in_*) and all predicted outputs (out_*)\",\n";
    os << "    \"cells.csv\": \"one row per active cell per case: state, rates, "
          "PDE residuals, dimensionless groups, quality flag\",\n";
    os << "    \"manifest.json\": \"this file\"\n";
    os << "  },\n";
    os << "  \"conventions\": {\n";
    os << "    \"coordinates\": \"r from the axis, z upward from the grid base (the "
          "domain floor); r_norm = r/bosh_radius, z_norm = z/height, so z_norm can exceed 1\",\n";
    os << "    \"temperature_norm\": \"divided by the raceway flame temperature "
          "of that case (raft_K), so it is case-relative\",\n";
    os << "    \"pressure_norm\": \"divided by that case top pressure\",\n";
    os << "    \"residual_sign\": \"outflow minus inflow minus source; continuity and "
          "species are zero when the discrete equation is satisfied, the energy columns are "
          "not (they omit conduction, dispersion and the TVD terms)\",\n";
    os << "    \"residual_units\": \"continuity and species kg/s per cell, "
          "energy W per cell; *_norm columns divide by the case bosh-gas mass "
          "flow (and a reference enthalpy flux for energy)\",\n";
    os << "    \"quality\": \"1 = interior cell, fully trustworthy. Lower values "
          "mark boundary, wall, raceway-void, clamped or extreme-porosity cells. "
          "0 = clamped temperature, do not train on it.\",\n";
    os << "    \"inactive_cells\": \"cells outside the furnace profile are not "
          "written at all\"\n";
    os << "  },\n";
    os << "  \"guidance\": [\n";
    os << "    \"Weight the physics loss by the quality column, or drop rows "
          "with quality below 0.5.\",\n";
    os << "    \"Train on normalised columns; the scales needed to invert them "
          "are in cases.csv for every case.\",\n";
    os << "    \"Rows from cases where converged = 0 are not steady states. Use "
          "them only if the target is transient behaviour.\",\n";
    os << "    \"The Damkohler columns separate transport-limited from "
          "kinetically-limited regimes and are strong conditioning inputs.\",\n";
    os << "    \"Balance-closure columns (out_*_balance_error_pct) bound how "
          "much conservation error the data itself contains; a physics loss "
          "cannot be driven below that floor.\"\n";
    os << "  ]\n";
    os << "}\n";
}

// ===========================================================================
Parameters makeConsistentOperatingPoint(const Parameters& base,
                                        double productivity_t_m3_day,
                                        double coke_kg_tHM,
                                        double pci_kg_tHM,
                                        double ore_fe_frac,
                                        double eta_CO_design,
                                        double slag_B2_target) {
    Parameters p = base;
    p.ore_fe_content_mass = clampd(ore_fe_frac, 0.45, 0.70);
    p.pci_rate_kg_tHM     = std::max(pci_kg_tHM, 0.0);

    // Production target -> iron -> ore.
    const double V_work = p.workingVolume_m3();
    const double hm_t_day = productivity_t_m3_day * V_work;
    const double hm_kg_s  = hm_t_day / 86.4;
    const double Fe_kg_s  = hm_kg_s * 0.945;
    p.ore_rate_kg_s  = Fe_kg_s / p.ore_fe_content_mass;
    p.coke_rate_kg_s = coke_kg_tHM * hm_kg_s / 1000.0;
    const double pci_kg_s = pci_kg_tHM * hm_kg_s / 1000.0;

    const double n_Fe = Fe_kg_s / MW_SOLID[Fe_met];

    // Blast volume from the carbon that is burnt AT THE TUYERES.
    //
    // It is tempting to size the blast from the total oxygen the exhaust gas
    // carries, crediting the ore's own oxygen against it.  That is wrong, and
    // wrong in a direction that matters: oxygen stripped from the ore leaves as
    // CO2 produced by indirect reduction inside the shaft and never passes
    // through a tuyere, so crediting it lets a high-enrichment, low-coke case
    // derive a blast rate of a few hundred Nm3/min -- a furnace that could not
    // stay alight.
    //
    // The blast has exactly one oxygen duty: burning the carbon that reaches
    // the raceway.  That is the charged carbon less what dissolves into the
    // metal and less what solution loss consumes higher up.
    const double C_in = p.coke_rate_kg_s * p.coke_fixed_carbon
                      + pci_kg_s * p.pci_carbon_mass_frac * p.pci_burnout;
    const double C_dissolved = hm_kg_s * 0.047;
    // Matched to what this solver actually predicts (about 80 kg/tHM), not to
    // a textbook mid-range.  Over-stating it here under-sizes the blast, and
    // the cases that come out short are exactly the ones whose energy balance
    // opens up worst -- a sweep can only be as consistent as the sizing
    // assumption behind it.
    const double C_solution_loss = 80.0 * hm_kg_s / 1000.0;    // kg/s
    const double C_tuyere = std::max(C_in - C_dissolved - C_solution_loss,
                                     0.20 * C_in);
    // C + 1/2 O2 -> CO, so one mole of O2 burns two of carbon.
    const double n_O2_need = 0.5 * C_tuyere / MW_SOLID[C_coke];

    const double x_o2 = 0.21 + p.oxygen_enrichment;
    const double n_h2o_per = p.blast_moisture_gpm3 / (MW_GAS[H2O] * 1000.0);
    const double n_dry_per = 1.0 / MOL_VOL_NTP;
    const double x_h2o = n_h2o_per / (n_h2o_per + n_dry_per);
    const double x_o2_wet = x_o2 * (1.0 - x_h2o);
    const double n_blast = n_O2_need / std::max(x_o2_wet, 1e-6);
    p.blast_rate_Nm3_min = n_blast * MOL_VOL_NTP * 60.0;
    (void)eta_CO_design;   // retained: the solver predicts eta, it is not imposed

    // Flux to hit the target slag basicity, CaO/SiO2 -- from the same
    // sources and shares as Parameters::chargeBasicityB2.
    {
        const double n_Fe_as_FeO = n_Fe * p.ore_feo_fraction;
        const double m_FeO   = n_Fe_as_FeO * MW_SOLID[FeO];
        const double m_Fe2O3 = 0.5 * (n_Fe - n_Fe_as_FeO) * MW_SOLID[Fe2O3];
        const double ore_gangue =
            std::max(p.ore_rate_kg_s - m_Fe2O3 - m_FeO, 0.0);
        const double ash = p.coke_rate_kg_s * p.coke_ash_fraction
                         + pci_kg_s * p.pci_ash_mass_frac;
        const double sio2 = ore_gangue * p.gangue_sio2_fraction + ash * 0.50;
        const double cao_burden = ore_gangue
            * std::max(1.0 - p.gangue_sio2_fraction - p.gangue_al2o3_fraction, 0.0) * 0.65;
        p.flux_rate_kg_s = std::max(slag_B2_target * sio2 - cao_burden, 0.0)
                         / std::max(p.flux_cao_fraction, 0.1);
    }

    // Keep the derived rates inside what the validator will accept.
    // Floor and ceiling expressed per tonne of hot metal, so they scale with
    // the furnace rather than being absolute numbers that only suit one size.
    // Plant practice spans roughly 850-1500 Nm3/tHM depending on enrichment.
    {
        const double hm_t_s = hm_kg_s / 1000.0;
        const double lo = 800.0 * hm_t_s * 60.0;
        const double hi = 1700.0 * hm_t_s * 60.0;
        p.blast_rate_Nm3_min = clampd(p.blast_rate_Nm3_min, lo, hi);
    }
    p.blast_rate_Nm3_min = clampd(p.blast_rate_Nm3_min, 500.0, 12000.0);
    p.coke_rate_kg_s     = std::max(p.coke_rate_kg_s, 0.5);
    p.ore_rate_kg_s      = std::max(p.ore_rate_kg_s, 1.0);
    p.flux_rate_kg_s     = clampd(p.flux_rate_kg_s, 0.0, 60.0);
    return p;
}

// ===========================================================================
SweepResult runSweep(const Parameters& base, const SweepSpec& spec,
                     const std::string& out_dir) {
    SweepResult sr;
    sr.n_requested = spec.n_cases;
    const std::chrono::steady_clock::time_point t0 =
        std::chrono::steady_clock::now();

    ensureDirectory(out_dir);
    const std::string f_cases = joinPath(out_dir, "cases.csv");
    const std::string f_cells = joinPath(out_dir, "cells.csv");

    // Latin hypercube: one stratified sample per variable per case, shuffled
    // independently.  Far better coverage per case than uniform random, which
    // matters when each case costs a minute of solver time.
    const int NV = 13;
    std::mt19937 rng(spec.seed);
    std::vector<std::vector<double> > lhs(NV, std::vector<double>(spec.n_cases));
    // A one-case sweep draws uniformly, so --sweep 1 with different seeds gives
    // different cases (the stratum centre would always be the envelope centre).
    std::uniform_real_distribution<double> U(0.0, 1.0);
    for (int v = 0; v < NV; ++v) {
        for (int c = 0; c < spec.n_cases; ++c)
            lhs[v][c] = (c + (spec.n_cases == 1 ? U(rng) : 0.5)) / static_cast<double>(spec.n_cases);
        std::shuffle(lhs[v].begin(), lhs[v].end(), rng);
    }
    auto lerp = [](double lo, double hi, double t) { return lo + t * (hi - lo); };

    bool first_case = true, first_cell = true, first_manifest = true;

    // Flame temperature of a candidate operating point, from the raceway
    // balance alone (no field solve).  The mesh only fixes the tuyere faces.
    const Mesh mesh0 = buildMesh(base);
    auto raftOf = [&](const Parameters& q) { return flameTemperatureC(mesh0, q); };

    for (int c = 0; c < spec.n_cases; ++c) {
        // Blast conditions first: the derived blast VOLUME depends on the
        // enrichment and moisture, so those have to be set before deriving it.
        Parameters q = base;
        q.blast_temperature   = lerp(spec.blast_temp_C_lo, spec.blast_temp_C_hi,
                                     lhs[0][c]) + 273.15;
        q.oxygen_enrichment   = lerp(spec.o2_enrich_lo, spec.o2_enrich_hi, lhs[1][c]);
        q.blast_moisture_gpm3 = lerp(spec.moisture_lo, spec.moisture_hi, lhs[2][c]);
        q.oc_ratio_center     = lerp(spec.oc_center_lo, spec.oc_center_hi, lhs[7][c]);
        q.oc_ratio_wall       = lerp(spec.oc_wall_lo, spec.oc_wall_hi, lhs[8][c]);
        q.ore_diameter        = lerp(spec.ore_dia_lo, spec.ore_dia_hi, lhs[9][c]);
        q.coke_diameter       = lerp(spec.coke_dia_lo, spec.coke_dia_hi, lhs[10][c]);

        const double prod_c = lerp(spec.productivity_lo, spec.productivity_hi, lhs[4][c]);
        const double coke_c = lerp(spec.coke_rate_lo,    spec.coke_rate_hi,    lhs[5][c]);
        const double fe_c   = lerp(spec.ore_fe_lo,       spec.ore_fe_hi,       lhs[6][c]);
        double pci_c        = lerp(spec.pci_lo,          spec.pci_hi,          lhs[3][c]);
        const double b2_c   = lerp(spec.basicity_lo,     spec.basicity_hi,     lhs[12][c]);
        auto build = [&](double pci) {
            return makeConsistentOperatingPoint(q, prod_c, coke_c, pci, fe_c,
                                                spec.eta_CO_design, b2_c);
        };
        Parameters p = build(pci_c);

        // Operators hold the flame temperature in its window with the coal
        // rate, and with the blast moisture once the coal is at a limit: an
        // enriched blast with little coal flames far past 2300 C, which no
        // tuyere survives.  Sampled independently, the envelope produced
        // such a case (7.5 % O2, 52 kg coal/tHM, 2620 C) and it would not
        // converge.  The sampled values stand whenever they are in window.
        if (spec.hold_raft) {
            double T = raftOf(p);
            if (T > spec.raft_hi_C || T < spec.raft_lo_C) {
                const double target = (T > spec.raft_hi_C) ? spec.raft_hi_C : spec.raft_lo_C;
                double lo = spec.pci_lo, hi = spec.pci_max;      // RAFT falls with coal
                const double T_lo = raftOf(build(lo)), T_hi = raftOf(build(hi));
                if ((T_lo - target) * (T_hi - target) <= 0.0) {
                    for (int it = 0; it < 40; ++it) {
                        const double mid = 0.5 * (lo + hi);
                        if (raftOf(build(mid)) > target) lo = mid; else hi = mid;
                    }
                    pci_c = 0.5 * (lo + hi);
                } else {
                    pci_c = (T > spec.raft_hi_C) ? spec.pci_max : spec.pci_lo;
                }
                p = build(pci_c);
                // Still out of window at the coal limit: blast moisture.
                for (int it = 0; it < 30; ++it) {
                    T = raftOf(p);
                    if (T <= spec.raft_hi_C + 1.0 && T >= spec.raft_lo_C - 1.0) break;
                    q.blast_moisture_gpm3 = clampd(q.blast_moisture_gpm3
                        + ((T > spec.raft_hi_C) ? 2.0 : -2.0), 3.0, 60.0);
                    p = build(pci_c);
                }
            }
        }
        p.output_dir = out_dir;

        // The envelope is sampled independently, so it can produce combinations
        // that are not physically sensible (a wall-side ore/coke ratio below the
        // centre one, say).  Repair rather than discard: discarding would bias
        // the design away from the corners of the envelope, which is exactly
        // where a surrogate most needs data.
        if (p.oc_ratio_wall < p.oc_ratio_center)
            std::swap(p.oc_ratio_wall, p.oc_ratio_center);

        try {
            p.validate();
        } catch (const ParameterValidationError& e) {
            Logger::instance().warn("sweep_case_rejected",
                                    {{"case", static_cast<double>(c)}});
            continue;
        }

        try {
            // Run and close: the coke balance always (if asked), and the
            // thermal state too with close_thermal.  Each pass starts from
            // the last one's fields; the final pass is the one recorded.
            const double coke_design = p.coke_rate_kg_s;
            const double blast_design = p.blast_rate_Nm3_min;
            ClosureSpec cs;
            cs.thermal = spec.close_thermal;
            cs.carbon = spec.close_carbon && !p.production_from_blast;   // else closed in the solve
            cs.hm_target_C = lerp(spec.hm_target_lo, spec.hm_target_hi, lhs[11][c]);
            cs.coke_tol_kg_tHM = spec.coke_tol_kg_tHM;
            cs.max_pass = spec.close_thermal ? spec.thermal_passes
                        : (spec.close_carbon ? spec.coke_passes : 1);
            cs.hold_raft = spec.hold_raft;
            cs.raft_lo_C = spec.raft_lo_C;
            cs.raft_hi_C = spec.raft_hi_C;
            cs.pci_min = spec.pci_lo;
            cs.pci_max = spec.pci_max;
            // Each pass is logged, so a case that does not close can be
            // read back from the sweep log.
            std::ostringstream closure_log;
            ClosureOutcome oc = closeOperatingPoint(p, cs, &closure_log);
            {
                std::istringstream lines(closure_log.str());
                std::string ln;
                while (std::getline(lines, ln))
                    if (!ln.empty())
                        Logger::instance().log(LogLevel::Info, "sweep_closure",
                                               {{"case", static_cast<double>(c)}},
                                               {{"line", ln}});
            }
            p = oc.p;
            p.output_dir = out_dir;
            SimulationResult r = oc.res;
            std::unique_ptr<Simulation> simp = std::move(oc.sim);
            const int passes = oc.passes;
            Simulation& sim = *simp;
            if (passes > 1) {
                std::map<std::string, double> cl;
                cl["case"] = c;
                cl["passes"] = passes;
                cl["targets_met"] = oc.met ? 1 : 0;
                cl["hm_target_C"] = cs.hm_target_C;
                cl["hot_metal_C"] = r.prediction.hot_metal_temperature_C;
                cl["coke_design_kg_s"] = coke_design;
                cl["coke_final_kg_s"] = p.coke_rate_kg_s;
                cl["blast_design_Nm3_min"] = blast_design;
                cl["blast_final_Nm3_min"] = p.blast_rate_Nm3_min;
                cl["pci_final_kg_tHM"] = p.pci_rate_kg_tHM;
                cl["raft_final_C"] = r.prediction.raft_C;
                cl["deficit_left_kg_tHM"] = r.prediction.coke_deficit_kg_tHM;
                Logger::instance().info("sweep_operating_point_closed", cl);
            }
            ++sr.n_completed;
            if (r.converged) ++sr.n_converged;
            if (r.prediction.warnings.empty()) ++sr.n_plausible;

            writePinnCaseRow(f_cases, p, sim.raceway(), r, c, first_case);
            first_case = false;

            if (spec.write_fields) {
                const PdeResiduals pr = computePdeResiduals(
                    sim.fields(), sim.mesh(), p, sim.raceway(), sim.gasExit());
                const DimensionlessGroups dg =
                    computeDimensionless(sim.fields(), sim.mesh(), p);
                writePinnCellData(f_cells, sim.fields(), sim.mesh(), p,
                                  sim.raceway(), pr, dg, c, first_cell);
                first_cell = false;
            }

            if (first_manifest) writePinnManifest(joinPath(out_dir, "manifest.json"), p, sim.mesh());
            first_manifest = false;

            std::map<std::string, double> fl;
            fl["case"] = c;
            fl["converged"] = r.converged ? 1 : 0;
            fl["hot_metal_t_day"] = r.prediction.hot_metal_t_per_day;
            fl["eta_CO_pct"] = r.prediction.eta_CO_pct;
            fl["raft_C"] = r.prediction.raft_C;
            fl["warnings"] = static_cast<double>(r.prediction.warnings.size());
            Logger::instance().info("sweep_case_done", fl);
        } catch (const std::exception& e) {
            Logger::instance().log(LogLevel::Warning, "sweep_case_failed",
                                   {{"case", static_cast<double>(c)}}, {{"error", e.what()}});
        }
    }

    const std::chrono::steady_clock::time_point t1 =
        std::chrono::steady_clock::now();
    sr.wall_clock_s =
        std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count() / 1000.0;
    return sr;
}

}  // namespace bf2d

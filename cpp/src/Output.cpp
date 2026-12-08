#include "bf2d/Output.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cstdio>

#include "bf2d/SolverSpecies.hpp"

#if defined(_WIN32)
#  include <direct.h>
#else
#  include <sys/stat.h>
#  include <sys/types.h>
#endif

namespace bf2d {

namespace {

std::string num(double v, int prec = 6) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os << std::setprecision(prec) << v;
    return os.str();
}

std::string fixed(double v, int prec) {
    std::ostringstream os;
    if (!std::isfinite(v)) return "n/a";
    os << std::fixed << std::setprecision(prec) << v;
    return os.str();
}

std::string jsonStr(const std::string& s) {
    std::string out = "\"";
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (c == '\n') out += "\\n";
        else out += c;
    }
    out += "\"";
    return out;
}

std::string padRight(const std::string& s, std::size_t w) {
    std::string out = s;
    while (out.size() < w) out += ' ';
    return out;
}

std::string padLeft(const std::string& s, std::size_t w) {
    std::string out = s;
    while (out.size() < w) out = " " + out;
    return out;
}

void row(std::ostringstream& os, const std::string& label,
         const std::string& value, const std::string& unit,
         const std::string& typical = "") {
    os << "  " << padRight(label, 34)
       << padLeft(value, 12) << "  "
       << padRight(unit, 12);
    if (!typical.empty()) os << " (plant typical " << typical << ")";
    os << "\n";
}

}  // namespace

// ===========================================================================
bool ensureDirectory(const std::string& path) {
    if (path.empty()) return true;

    // Create parents as needed, then VERIFY the directory is actually usable.
    // Reporting success unconditionally means a bad --output path fails
    // silently: the run completes, prints its report, and writes nothing.
    std::string acc;
    for (std::size_t i = 0; i <= path.size(); ++i) {
        const bool at_end = (i == path.size());
        const char c = at_end ? '\0' : path[i];
        if (at_end || c == '/' || c == '\\') {
            if (!acc.empty() && acc != "." && acc != ".." &&
                !(acc.size() == 2 && acc[1] == ':')) {
#if defined(_WIN32)
                _mkdir(acc.c_str());
#else
                mkdir(acc.c_str(), 0775);
#endif
            }
            if (!at_end) acc += c;
        } else {
            acc += c;
        }
    }

    // Probe: if we cannot open a file for writing, the caller must be told.
    const std::string probe = path + "/.bf2d_write_test";
    std::ofstream t(probe.c_str());
    if (!t) return false;
    t << "ok";
    t.close();
    std::remove(probe.c_str());
    return true;
}

// ===========================================================================
void writeResultsJson(const std::string& path, const Parameters& p,
                      const SimulationResult& res, const Raceway& rw,
                      const Mesh& mesh) {
    std::ofstream os(path.c_str());
    if (!os) return;
    os << "{\n";

    // ---- Inputs ------------------------------------------------------------
    os << "  \"inputs\": {\n";
    os << "    \"furnace_height_m\": "        << num(p.furnace_height) << ",\n";
    os << "    \"hearth_radius_m\": "         << num(p.hearth_radius) << ",\n";
    os << "    \"bosh_radius_m\": "           << num(p.bosh_radius) << ",\n";
    os << "    \"working_volume_m3\": "       << num(p.workingVolume_m3()) << ",\n";
    os << "    \"nr\": " << mesh.nr << ", \"nz\": " << mesh.nz << ",\n";
    os << "    \"blast_rate_Nm3_min\": "      << num(p.blast_rate_Nm3_min) << ",\n";
    os << "    \"blast_temperature_C\": "     << num(p.blast_temperature - 273.15) << ",\n";
    os << "    \"oxygen_enrichment\": "       << num(p.oxygen_enrichment) << ",\n";
    os << "    \"blast_moisture_gpm3\": "     << num(p.blast_moisture_gpm3) << ",\n";
    os << "    \"pci_rate_kg_tHM\": "         << num(p.pci_rate_kg_tHM) << ",\n";
    os << "    \"coke_rate_kg_s\": "          << num(p.coke_rate_kg_s) << ",\n";
    os << "    \"ore_rate_kg_s\": "           << num(p.ore_rate_kg_s) << ",\n";
    os << "    \"flux_rate_kg_s\": "          << num(p.flux_rate_kg_s) << ",\n";
    os << "    \"ore_fe_content_mass\": "     << num(p.ore_fe_content_mass) << ",\n";
    os << "    \"top_pressure_bar\": "        << num(p.top_pressure / 1e5) << ",\n";
    os << "    \"oc_ratio_center\": "         << num(p.oc_ratio_center) << ",\n";
    os << "    \"oc_ratio_wall\": "           << num(p.oc_ratio_wall) << ",\n";
    os << "    \"void_fraction\": "           << num(p.void_fraction) << ",\n";
    os << "    \"coke_diameter_m\": "         << num(p.coke_diameter) << ",\n";
    os << "    \"ore_diameter_m\": "          << num(p.ore_diameter) << "\n";
    os << "  },\n";

    // ---- Convergence -------------------------------------------------------
    os << "  \"convergence\": {\n";
    os << "    \"converged\": " << (res.converged ? "true" : "false") << ",\n";
    os << "    \"paused\": " << (res.paused ? "true" : "false") << ",\n";
    os << "    \"iterations\": " << res.iterations << ",\n";
    os << "    \"worst_residual\": " << num(res.worst_residual) << ",\n";
    os << "    \"wall_clock_s\": " << num(res.wall_clock_s) << "\n";
    os << "  },\n";

    // ---- Raceway -----------------------------------------------------------
    os << "  \"raceway\": {\n";
    os << "    \"flame_temperature_C\": " << num(rw.T_flame - 273.15) << ",\n";
    os << "    \"depth_m\": "             << num(rw.depth) << ",\n";
    os << "    \"height_m\": "            << num(rw.height) << ",\n";
    os << "    \"volume_m3\": "           << num(rw.volume) << ",\n";
    os << "    \"blast_kg_s\": "          << num(rw.total_blast_kg_s) << ",\n";
    os << "    \"tuyere_velocity_m_s\": " << num(rw.v_tuyere) << ",\n";
    os << "    \"pci_kg_s\": "            << num(rw.pci_kg_s) << ",\n";
    os << "    \"bosh_gas_CO_pct\": "     << num(rw.x_bosh[CO] * 100.0) << ",\n";
    os << "    \"bosh_gas_H2_pct\": "     << num(rw.x_bosh[H2] * 100.0) << ",\n";
    os << "    \"bosh_gas_N2_pct\": "     << num(rw.x_bosh[N2] * 100.0) << "\n";
    os << "  },\n";

    // ---- Predicted output --------------------------------------------------
    os << "  \"prediction\": {\n";
    const std::map<std::string, double> m = res.prediction.asMap();
    std::size_t k = 0;
    for (std::map<std::string, double>::const_iterator it = m.begin();
         it != m.end(); ++it, ++k) {
        os << "    " << jsonStr(it->first) << ": " << num(it->second);
        if (k + 1 < m.size()) os << ",";
        os << "\n";
    }
    os << "  },\n";

    // ---- Warnings ----------------------------------------------------------
    os << "  \"warnings\": [";
    for (std::size_t i = 0; i < res.prediction.warnings.size(); ++i) {
        if (i) os << ", ";
        os << jsonStr(res.prediction.warnings[i]);
    }
    os << "],\n";

    // ---- History -----------------------------------------------------------
    os << "  \"history\": [\n";
    const std::vector<ResidualSnapshot>& h = res.history.all();
    for (std::size_t i = 0; i < h.size(); ++i) {
        os << "    {\"it\": " << h[i].iteration
           << ", \"worst\": "       << num(h[i].worst())
           << ", \"continuity\": "  << num(h[i].continuity)
           << ", \"gas_energy\": "  << num(h[i].gas_energy)
           << ", \"solid_energy\": "<< num(h[i].solid_energy)
           << ", \"species\": "     << num(h[i].species_max)
           << ", \"solid\": "       << num(h[i].solid_max)
           << ", \"energy_transient\": " << num(h[i].energy_transient)
           << ", \"T_g_max_C\": "   << num(h[i].T_g_max)
           << ", \"T_top_gas_C\": " << num(h[i].T_top_gas)
           << ", \"metallization_pct\": " << num(h[i].metallization)
           << ", \"eta_CO_pct\": "  << num(h[i].eta_CO)
           << "}";
        if (i + 1 < h.size()) os << ",";
        os << "\n";
    }
    os << "  ]\n";
    os << "}\n";
}

// ===========================================================================
void writeFieldsCsv(const std::string& path, const Fields& f, const Mesh& mesh) {
    std::ofstream os(path.c_str());
    if (!os) return;
    os << "i,j,r_m,z_m,active,T_gas_C,T_solid_C,P_bar,u_r,u_z,rho_gas,"
       << "eps,dp_eff,rho_solid_bulk,u_solid_mm_s,liquid_holdup,softening,"
       << "metallization";
    for (int k = 0; k < NGAS_TRANSPORT; ++k) os << ",x_" << gasName(k);
    for (int ph = 0; ph < NSOLID; ++ph)      os << ",f_" << solidName(ph);
    for (int r = 0; r < NRXN; ++r)           os << ",rate_" << rxnName(r);
    os << ",Q_gas_W_m3,Q_solid_W_m3,T_liquid_C\n";

    os << std::setprecision(8);
    for (int j = 0; j < mesh.nz; ++j) {
        for (int i = 0; i < mesh.nr; ++i) {
            const double ur = 0.5 * (f.u_r(i, j) + f.u_r(i + 1, j));
            const double uz = 0.5 * (f.u_z(i, j) + f.u_z(i, j + 1));
            os << i << ',' << j << ','
               << mesh.r_c[i] << ',' << mesh.z_c[j] << ','
               << static_cast<int>(mesh.active(i, j)) << ','
               << (f.T_g(i, j) - 273.15) << ','
               << (f.T_s(i, j) - 273.15) << ','
               << (f.P(i, j) / 1e5) << ','
               << ur << ',' << uz << ','
               << f.rho_g(i, j) << ','
               << f.eps(i, j) << ','
               << f.dp_eff(i, j) << ','
               << f.rho_s_bulk(i, j) << ','
               << (f.u_s(i, j) * 1000.0) << ','
               << f.liquid_holdup(i, j) << ','
               << f.softening(i, j) << ','
               << f.metallization(i, j);
            for (int k = 0; k < NGAS_TRANSPORT; ++k) os << ',' << f.x_gas[k](i, j);
            for (int ph = 0; ph < NSOLID; ++ph)      os << ',' << f.f_solid[ph](i, j);
            for (int r = 0; r < NRXN; ++r)           os << ',' << f.rate[r](i, j);
            os << ',' << f.Q_gas(i, j) << ',' << f.Q_solid(i, j)
               << ',' << (f.T_l(i, j) - 273.15) << '\n';
        }
    }
}

// ===========================================================================
void writeFieldsVtk(const std::string& path, const Fields& f, const Mesh& mesh) {
    // Legacy VTK structured grid.  ParaView and VisIt both read this directly,
    // and the r-z plane can be revolved there to recover the 3D view.
    std::ofstream os(path.c_str());
    if (!os) return;
    const int nr = mesh.nr, nz = mesh.nz;

    os << "# vtk DataFile Version 3.0\n";
    os << "bf2d axisymmetric blast furnace field\n";
    os << "ASCII\n";
    os << "DATASET STRUCTURED_GRID\n";
    os << "DIMENSIONS " << nr << " " << nz << " 1\n";
    os << "POINTS " << (nr * nz) << " float\n";
    for (int j = 0; j < nz; ++j)
        for (int i = 0; i < nr; ++i)
            os << mesh.r_c[i] << " " << mesh.z_c[j] << " 0\n";

    os << "POINT_DATA " << (nr * nz) << "\n";

    struct Named { const char* name; const Array2D* fld; double scale; double off; };
    std::vector<Named> scalars;
    Named tmp;
    tmp.name = "T_gas_C";       tmp.fld = &f.T_g;   tmp.scale = 1.0; tmp.off = -273.15; scalars.push_back(tmp);
    tmp.name = "T_solid_C";     tmp.fld = &f.T_s;   tmp.scale = 1.0; tmp.off = -273.15; scalars.push_back(tmp);
    tmp.name = "T_liquid_C";    tmp.fld = &f.T_l;   tmp.scale = 1.0; tmp.off = -273.15; scalars.push_back(tmp);
    tmp.name = "P_bar";         tmp.fld = &f.P;     tmp.scale = 1e-5; tmp.off = 0.0;    scalars.push_back(tmp);
    tmp.name = "rho_gas";       tmp.fld = &f.rho_g; tmp.scale = 1.0; tmp.off = 0.0;     scalars.push_back(tmp);
    tmp.name = "porosity";      tmp.fld = &f.eps;   tmp.scale = 1.0; tmp.off = 0.0;     scalars.push_back(tmp);
    tmp.name = "dp_eff";        tmp.fld = &f.dp_eff;tmp.scale = 1.0; tmp.off = 0.0;     scalars.push_back(tmp);
    tmp.name = "softening";     tmp.fld = &f.softening; tmp.scale = 1.0; tmp.off = 0.0; scalars.push_back(tmp);
    tmp.name = "metallization"; tmp.fld = &f.metallization; tmp.scale = 1.0; tmp.off = 0.0; scalars.push_back(tmp);
    tmp.name = "liquid_holdup"; tmp.fld = &f.liquid_holdup; tmp.scale = 1.0; tmp.off = 0.0; scalars.push_back(tmp);
    tmp.name = "u_solid_mm_s";  tmp.fld = &f.u_s;   tmp.scale = 1000.0; tmp.off = 0.0;  scalars.push_back(tmp);
    tmp.name = "Q_gas_W_m3";    tmp.fld = &f.Q_gas; tmp.scale = 1.0; tmp.off = 0.0;     scalars.push_back(tmp);
    tmp.name = "Q_solid_W_m3";  tmp.fld = &f.Q_solid; tmp.scale = 1.0; tmp.off = 0.0;   scalars.push_back(tmp);

    for (std::size_t s = 0; s < scalars.size(); ++s) {
        os << "SCALARS " << scalars[s].name << " float 1\nLOOKUP_TABLE default\n";
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i)
                os << ((*scalars[s].fld)(i, j) * scalars[s].scale
                       + scalars[s].off) << "\n";
    }
    for (int k = 0; k < NGAS_TRANSPORT; ++k) {
        os << "SCALARS x_" << gasName(k) << " float 1\nLOOKUP_TABLE default\n";
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) os << f.x_gas[k](i, j) << "\n";
    }
    for (int ph = 0; ph < NSOLID; ++ph) {
        os << "SCALARS f_" << solidName(ph) << " float 1\nLOOKUP_TABLE default\n";
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) os << f.f_solid[ph](i, j) << "\n";
    }
    os << "SCALARS active float 1\nLOOKUP_TABLE default\n";
    for (int j = 0; j < nz; ++j)
        for (int i = 0; i < nr; ++i) os << static_cast<int>(mesh.active(i, j)) << "\n";

    os << "VECTORS velocity_gas float\n";
    for (int j = 0; j < nz; ++j)
        for (int i = 0; i < nr; ++i) {
            const double ur = 0.5 * (f.u_r(i, j) + f.u_r(i + 1, j));
            const double uz = 0.5 * (f.u_z(i, j) + f.u_z(i, j + 1));
            os << ur << " " << uz << " 0\n";
        }
}

// ===========================================================================
void writeProfilesCsv(const std::string& path, const Fields& f, const Mesh& mesh,
                      const Parameters& p) {
    std::ofstream os(path.c_str());
    if (!os) return;

    // ---- Axial profiles (area-weighted across the radius) -----------------
    os << "# Axial profiles, area-weighted across each horizontal section\n";
    os << "z_m,T_gas_C,T_solid_C,P_bar,x_CO,x_CO2,x_H2,eta_CO_pct,"
       << "metallization,porosity,u_gas_m_s,u_solid_mm_s\n";
    os << std::setprecision(7);
    for (int j = 0; j < mesh.nz; ++j) {
        double A = 0.0, Tg = 0.0, Ts = 0.0, P = 0.0;
        double co = 0.0, co2 = 0.0, h2 = 0.0, met = 0.0, eps = 0.0;
        double ug = 0.0, us = 0.0;
        for (int i = 0; i < mesh.nr; ++i) {
            if (!mesh.active(i, j)) continue;
            const double a = mesh.area_z(i, j);
            A += a;
            Tg  += a * f.T_g(i, j);
            Ts  += a * f.T_s(i, j);
            P   += a * f.P(i, j);
            co  += a * f.x_gas[CO](i, j);
            co2 += a * f.x_gas[CO2](i, j);
            h2  += a * f.x_gas[H2](i, j);
            met += a * f.metallization(i, j);
            eps += a * f.eps(i, j);
            ug  += a * 0.5 * (f.u_z(i, j) + f.u_z(i, j + 1));
            us  += a * f.u_s(i, j);
        }
        if (A < 1e-12) continue;
        const double xco = co / A, xco2 = co2 / A;
        os << mesh.z_c[j] << ','
           << (Tg / A - 273.15) << ',' << (Ts / A - 273.15) << ','
           << (P / A / 1e5) << ','
           << xco << ',' << xco2 << ',' << (h2 / A) << ','
           << (xco2 / std::max(xco + xco2, 1e-12) * 100.0) << ','
           << (met / A) << ',' << (eps / A) << ','
           << (ug / A) << ',' << (us / A * 1000.0) << '\n';
    }

    // ---- Radial profiles at three elevations ------------------------------
    os << "\n# Radial profiles\n";
    os << "section,r_m,T_gas_C,T_solid_C,x_CO,metallization,porosity,u_gas_m_s\n";
    const double z_targets[3] = {p.tuyere_elevation + p.bosh_height,
                                 0.5 * p.furnace_height,
                                 0.9 * p.furnace_height};
    const char* names[3] = {"bosh", "belly", "throat"};
    for (int s = 0; s < 3; ++s) {
        int jt = 0;
        for (int j = 0; j < mesh.nz; ++j)
            if (mesh.z_c[j] >= z_targets[s]) { jt = j; break; }
        for (int i = 0; i < mesh.nr; ++i) {
            if (!mesh.active(i, jt)) continue;
            os << names[s] << ',' << mesh.r_c[i] << ','
               << (f.T_g(i, jt) - 273.15) << ',' << (f.T_s(i, jt) - 273.15) << ','
               << f.x_gas[CO](i, jt) << ',' << f.metallization(i, jt) << ','
               << f.eps(i, jt) << ','
               << 0.5 * (f.u_z(i, jt) + f.u_z(i, jt + 1)) << '\n';
        }
    }
}

// ===========================================================================
void writeHistoryCsv(const std::string& path, const SimulationResult& res) {
    std::ofstream os(path.c_str());
    if (!os) return;
    os << "iteration,worst,continuity,gas_energy,solid_energy,species,solid,"
       << "T_g_max_C,T_top_gas_C,metallization_pct,eta_CO_pct,dP_bar,"
       << "energy_transient\n";
    const std::vector<ResidualSnapshot>& h = res.history.all();
    os << std::setprecision(8);
    for (std::size_t i = 0; i < h.size(); ++i) {
        os << h[i].iteration << ',' << h[i].worst() << ','
           << h[i].continuity << ',' << h[i].gas_energy << ','
           << h[i].solid_energy << ',' << h[i].species_max << ','
           << h[i].solid_max << ',' << h[i].T_g_max << ','
           << h[i].T_top_gas << ',' << h[i].metallization << ','
           << h[i].eta_CO << ',' << h[i].dP_bar << ','
           << h[i].energy_transient << '\n';
    }
}

// ===========================================================================
std::string formatReport(const Parameters& p, const SimulationResult& res,
                         const Raceway& rw, const Mesh& mesh) {
    const PlantPrediction& q = res.prediction;
    const double mesh_volume = mesh.activeVolume();
    std::ostringstream os;

    os << "\n";
    os << "================================================================================\n";
    os << "  BLAST FURNACE OPERATING PREDICTION  --  case: " << p.case_name << "\n";
    os << "================================================================================\n\n";

    os << "CONVERGENCE\n";
    row(os, "status", res.converged ? "CONVERGED"
                      : (res.paused ? "PAUSED" : "NOT CONVERGED"), "");
    row(os, "outer iterations", fixed(res.iterations, 0), "-");
    row(os, "worst residual", num(res.worst_residual, 3), "-");
    row(os, "wall clock", fixed(res.wall_clock_s, 1), "s");
    os << "\n";

    os << "INPUTS\n";
    row(os, "blast rate", fixed(p.blast_rate_Nm3_min, 0), "Nm3/min");
    row(os, "blast temperature", fixed(p.blast_temperature - 273.15, 0), "deg C");
    row(os, "oxygen enrichment", fixed(p.oxygen_enrichment * 100.0, 2), "% abs");
    row(os, "blast moisture", fixed(p.blast_moisture_gpm3, 1), "g/Nm3");
    row(os, "coke charged", fixed(p.coke_rate_kg_s, 2), "kg/s");
    row(os, "ore charged", fixed(p.ore_rate_kg_s, 2), "kg/s");
    row(os, "flux charged", fixed(p.flux_rate_kg_s, 2), "kg/s");
    row(os, "ore Fe content", fixed(p.ore_fe_content_mass * 100.0, 1), "%");
    row(os, "top pressure", fixed(p.top_pressure / 1e5, 2), "bar");
    row(os, "working volume", fixed(p.workingVolume_m3(), 0), "m3");
    if (p.production_from_blast) row(os, "charge rate", "scaled to the coke balance", "");
    row(os, "meshed volume", fixed(mesh_volume, 0), "m3");
    row(os, "tuyere velocity", fixed(rw.v_tuyere, 0), "m/s", "180-260");
    os << "\n";

    os << "PRODUCTION\n";
    row(os, "hot metal", fixed(q.hot_metal_t_per_day, 0), "t/day");
    row(os, "productivity", fixed(q.productivity_t_m3_day, 2), "t/m3/day", "1.8-2.6");
    row(os, "slag rate", fixed(q.slag_rate_kg_tHM, 0), "kg/tHM", "250-350");
    os << "\n";

    os << "HOT METAL QUALITY\n";
    row(os, "temperature", fixed(q.hot_metal_temperature_C, 0), "deg C", "1470-1530");
    row(os, "  entering the hearth (floor)", fixed(q.hearth_inlet_temperature_C, 0), "deg C");
    row(os, "  hearth pool, volume mean", fixed(q.hearth_pool_temperature_C, 0), "deg C");
    row(os, "carbon [C]", fixed(q.hm_carbon_pct, 2), "wt %", "4.4-4.9");
    row(os, "silicon [Si]", fixed(q.hm_silicon_pct, 3), "wt %", "0.3-0.8");
    row(os, "sulphur [S]", fixed(q.hm_sulphur_pct, 4), "wt %", "0.02-0.05");
    row(os, "manganese [Mn]", fixed(q.hm_manganese_pct, 3), "wt %", "0.2-0.6");
    row(os, "phosphorus [P]", fixed(q.hm_phosphorus_pct, 3), "wt %", "0.06-0.15");
    row(os, "metallization at CZ", fixed(q.metallization_pct, 1), "%", ">90");
    os << "\n";

    os << "SLAG\n";
    row(os, "basicity B2 (CaO/SiO2)", fixed(q.slag_basicity_B2, 3), "-", "1.0-1.3");
    row(os, "basicity B4", fixed(q.slag_basicity_B4, 3), "-", "0.9-1.1");
    row(os, "temperature", fixed(q.slag_temperature_C, 0), "deg C");
    row(os, "sulphur partition Ls", fixed(q.sulphur_partition_Ls, 1), "-", "20-80");
    os << "\n";

    os << "FUEL\n";
    row(os, "coke rate", fixed(q.coke_rate_kg_tHM, 0), "kg/tHM", "300-400");
    row(os, "PCI rate", fixed(q.pci_rate_kg_tHM, 0), "kg/tHM", "120-200");
    row(os, "total fuel rate", fixed(q.total_fuel_kg_tHM, 0), "kg/tHM", "480-540");
    row(os, "coal replacement ratio", fixed(q.replacement_ratio, 3), "kg/kg", "0.8-1.0");
    row(os, "solution-loss carbon", fixed(q.solution_loss_C_kg_tHM, 0), "kg/tHM", "80-150");
    os << "\nCARBON SPLIT (kg C/tHM)\n";
    const char* cn[6] = {"burnt at tuyeres: coke", "burnt at tuyeres: coal", "gasified by CO2 / H2O", "direct reduction (molten FeO)", "SiO2 reduction", "dissolved in the metal"};
    const double cv[6] = {q.c_raceway_coke_kg_tHM, q.c_raceway_coal_kg_tHM, q.c_gasified_kg_tHM, q.c_direct_reduction_kg_tHM, q.c_silicon_kg_tHM, q.c_carburisation_kg_tHM};
    for (int k = 0; k < 6; ++k) row(os, cn[k], fixed(cv[k], 1), "kg/tHM");
    os << "\n";

    os << "TOP GAS\n";
    row(os, "temperature", fixed(q.top_gas_temperature_C, 0), "deg C", "100-250");
    row(os, "CO", fixed(q.x_top_CO, 2), "mol %", "20-25");
    row(os, "CO2", fixed(q.x_top_CO2, 2), "mol %", "18-24");
    row(os, "H2", fixed(q.x_top_H2, 2), "mol %", "2-6");
    row(os, "N2", fixed(q.x_top_N2, 2), "mol %", "48-55");
    row(os, "gas utilisation eta_CO", fixed(q.eta_CO_pct, 2), "%", "45-52");
    row(os, "eta_H2", fixed(q.eta_H2_pct, 2), "%", "35-45");
    row(os, "specific volume", fixed(q.top_gas_Nm3_tHM, 0), "Nm3/tHM", "1400-1700");
    row(os, "calorific value", fixed(q.top_gas_CV_kJ_Nm3, 0), "kJ/Nm3", "2800-3400");
    os << "\n";

    os << "PROCESS STATE\n";
    row(os, "RAFT", fixed(q.raft_C, 0), "deg C", "2000-2300");
    row(os, "raceway depth", fixed(q.raceway_depth_m, 2), "m", "1.0-2.0");
    row(os, "max gas temperature", fixed(q.T_max_gas_C, 0), "deg C");
    row(os, "max solid temperature", fixed(q.T_max_solid_C, 0), "deg C");
    row(os, "thermal reserve zone", fixed(q.thermal_reserve_T_C, 0), "deg C", "900-1000");
    row(os, "  height of that plateau", fixed(q.thermal_reserve_height_m, 1), "m");
    row(os, "direct reduction degree", fixed(q.direct_reduction_degree, 3), "-", "0.25-0.45");
    row(os, "cohesive zone root", fixed(q.cz_bottom_m, 2), "m");
    row(os, "cohesive zone apex", fixed(q.cz_top_m, 2), "m");
    row(os, "blast pressure", fixed(q.blast_pressure_bar, 2), "bar");
    row(os, "pressure drop", fixed(q.pressure_drop_bar, 3), "bar", "1.0-1.8");
    row(os, "gas residence time", fixed(q.gas_residence_time_s, 1), "s", "6-10");
    row(os, "burden residence time", fixed(q.solid_residence_time_h, 2), "h", "6-8");
    row(os, "heat loss through lining", fixed(q.heat_loss_MW, 2), "MW");
    os << "\n";

    os << "BALANCE CLOSURE  (percent error; small is good)\n";
    row(os, "iron", fixed(q.fe_balance_error_pct, 3), "%");
    row(os, "carbon", fixed(q.carbon_balance_error_pct, 3), "%");
    row(os, "oxygen", fixed(q.oxygen_balance_error_pct, 3), "%");
    row(os, "total mass", fixed(q.mass_balance_error_pct, 3), "%");
    row(os, "energy", fixed(q.energy_balance_error_pct, 3), "%");
    row(os, "energy in", fixed(q.energy_in_MW, 2), "MW");
    row(os, "energy out", fixed(q.energy_out_MW, 2), "MW");
    row(os, "net reaction heat", fixed(q.net_reaction_heat_MW, 2), "MW");
    row(os, "surplus coke to hearth", fixed(q.surplus_coke_kg_tHM, 1), "kg/tHM", "<20");
    row(os, "coke deficit", fixed(q.coke_deficit_kg_tHM, 1), "kg/tHM", "<5");
    row(os, "solid inventory transient", fixed(q.solid_transient_pct, 2), "% of charge");
    row(os, "energy transient", fixed(q.energy_transient_pct, 3), "% of tuyere H", "<1");
    row(os, "iron leaving unreduced", fixed(q.unreduced_iron_pct, 2), "%", "<1");
    row(os, "slag FeO, tapped", fixed(q.slag_FeO_pct, 2), "wt %", "<1");
    row(os, "  entering the hearth (floor)", fixed(q.slag_FeO_hearth_inlet_pct, 2), "wt %", "1-3");
    row(os, "unburnt PCI char", fixed(q.unburnt_char_kg_tHM, 1), "kg/tHM", "<25");
    os << "\n";

    if (!q.warnings.empty()) {
        os << "PLAUSIBILITY WARNINGS\n";
        for (std::size_t i = 0; i < q.warnings.size(); ++i)
            os << "  ! " << q.warnings[i] << "\n";
        os << "\n";
    }

    os << "================================================================================\n";
    return os.str();
}

void writeReport(const std::string& path, const std::string& text) {
    std::ofstream os(path.c_str());
    if (!os) return;
    os << text;
}

}  // namespace bf2d

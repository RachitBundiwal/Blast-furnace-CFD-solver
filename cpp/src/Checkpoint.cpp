#include "bf2d/Checkpoint.hpp"

#include <sys/stat.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "bf2d/Constants.hpp"

namespace bf2d {

namespace {

const char          MAGIC[9]     = "BF2DCKPT";
const char          END_MAGIC[9] = "END-BF2D";
const std::uint32_t FORMAT_VERSION = 1;

// ---------------------------------------------------------------------------
// Every parameter, once.  Used for writing, reading and comparing, so the
// three can never disagree about what a case is.
// ---------------------------------------------------------------------------
template <class P, class V>
void visitParameters(P& p, V&& v) {
    // Geometry
    v("furnace_height", p.furnace_height);
    v("hearth_radius", p.hearth_radius);
    v("bosh_radius", p.bosh_radius);
    v("belly_radius", p.belly_radius);
    v("stack_top_radius", p.stack_top_radius);
    v("hearth_height", p.hearth_height);
    v("bosh_height", p.bosh_height);
    v("belly_height", p.belly_height);
    v("hearth_volume", p.hearth_volume);
    // Mesh
    v("nr", p.nr);
    v("nz", p.nz);
    v("mesh_stretch_r", p.mesh_stretch_r);
    v("mesh_stretch_z", p.mesh_stretch_z);
    // Blast
    v("blast_rate_Nm3_min", p.blast_rate_Nm3_min);
    v("blast_temperature", p.blast_temperature);
    v("oxygen_enrichment", p.oxygen_enrichment);
    v("blast_moisture_gpm3", p.blast_moisture_gpm3);
    v("n_tuyeres", p.n_tuyeres);
    v("tuyere_elevation", p.tuyere_elevation);
    v("tuyere_penetration_fraction", p.tuyere_penetration_fraction);
    v("tuyere_diameter", p.tuyere_diameter);
    // Coal injection
    v("pci_rate_kg_tHM", p.pci_rate_kg_tHM);
    v("pci_carbon_mass_frac", p.pci_carbon_mass_frac);
    v("pci_hydrogen_mass_frac", p.pci_hydrogen_mass_frac);
    v("pci_ash_mass_frac", p.pci_ash_mass_frac);
    v("pci_moisture_frac", p.pci_moisture_frac);
    v("pci_temperature", p.pci_temperature);
    v("pci_burnout", p.pci_burnout);
    v("pci_hf_per_molC", p.pci_hf_per_molC);
    // Charge
    v("coke_rate_kg_s", p.coke_rate_kg_s);
    v("ore_rate_kg_s", p.ore_rate_kg_s);
    v("flux_rate_kg_s", p.flux_rate_kg_s);
    v("burden_inlet_temperature", p.burden_inlet_temperature);
    v("top_pressure", p.top_pressure);
    // Burden chemistry
    v("ore_fe_content_mass", p.ore_fe_content_mass);
    v("ore_feo_fraction", p.ore_feo_fraction);
    v("coke_fixed_carbon", p.coke_fixed_carbon);
    v("coke_ash_fraction", p.coke_ash_fraction);
    v("flux_cao_fraction", p.flux_cao_fraction);
    v("flux_mgo_fraction", p.flux_mgo_fraction);
    v("flux_co2_fraction", p.flux_co2_fraction);
    v("ore_moisture_fraction", p.ore_moisture_fraction);
    v("gangue_sio2_fraction", p.gangue_sio2_fraction);
    v("gangue_al2o3_fraction", p.gangue_al2o3_fraction);
    v("ore_sulphur_ppm", p.ore_sulphur_ppm);
    v("ore_manganese_fraction", p.ore_manganese_fraction); v("manganese_yield", p.manganese_yield); v("ore_phosphorus_fraction", p.ore_phosphorus_fraction);
    v("coke_sulphur_mass", p.coke_sulphur_mass);
    // Burden distribution
    v("oc_ratio_center", p.oc_ratio_center);
    v("oc_ratio_wall", p.oc_ratio_wall);
    v("oc_profile_power", p.oc_profile_power);
    v("central_coke_fraction", p.central_coke_fraction);
    // Bed
    v("coke_diameter", p.coke_diameter);
    v("ore_diameter", p.ore_diameter);
    v("void_fraction", p.void_fraction);
    v("ore_particle_porosity", p.ore_particle_porosity);
    v("layered_burden", p.layered_burden);
    v("ore_shape_factor", p.ore_shape_factor);
    v("coke_shape_factor", p.coke_shape_factor);
    v("ore_size_harmonic_ratio", p.ore_size_harmonic_ratio);
    v("ore_layer_voidage", p.ore_layer_voidage);
    v("coke_layer_voidage", p.coke_layer_voidage);
    v("coke_size_at_tuyere", p.coke_size_at_tuyere);
    v("ore_particle_tortuosity", p.ore_particle_tortuosity);
    v("coke_internal_surface_m2_g", p.coke_internal_surface_m2_g);
    v("wustite_dense_shell_factor", p.wustite_dense_shell_factor);
    // Wall
    v("lining_thickness", p.lining_thickness);
    v("lining_conductivity", p.lining_conductivity);
    v("stave_water_temperature", p.stave_water_temperature);
    v("stave_h_water", p.stave_h_water);
    v("bed_wall_h_contact", p.bed_wall_h_contact);
    v("wall_heat_loss_W_m2", p.wall_heat_loss_W_m2);
    v("use_series_wall_model", p.use_series_wall_model);
    // Cohesive zone
    v("softening_temperature", p.softening_temperature);
    v("melting_temperature", p.melting_temperature);
    v("liquidus_metallization_shift", p.liquidus_metallization_shift);
    v("solidus_metallization_shift", p.solidus_metallization_shift);
    v("cz_porosity_min", p.cz_porosity_min);
    v("cz_porosity_coke_window", p.cz_porosity_coke_window);
    // Hearth and deadman
    v("deadman_voidage", p.deadman_voidage);
    v("deadman_static_holdup", p.deadman_static_holdup);
    v("deadman_radius_fraction", p.deadman_radius_fraction);
    v("deadman_top_fraction", p.deadman_top_fraction);
    v("deadman_height_m", p.deadman_height_m);
    v("hot_metal_target_temperature", p.hot_metal_target_temperature);
    v("hearth_feo_reduction", p.hearth_feo_reduction);
    v("hearth_heat_loss_W", p.hearth_heat_loss_W);
    // Gas exit
    v("gas_exit_r_min", p.gas_exit_r_min);
    v("gas_exit_r_max", p.gas_exit_r_max);
    // Numerics
    v("dt", p.dt);
    v("max_outer_iter", p.max_outer_iter);
    v("momentum_relaxation", p.momentum_relaxation);
    v("pressure_relaxation", p.pressure_relaxation);
    v("energy_relaxation", p.energy_relaxation);
    v("species_relaxation", p.species_relaxation);
    v("solid_relaxation", p.solid_relaxation);
    v("convergence_rms", p.convergence_rms);
    v("energy_transient_tol", p.energy_transient_tol);
    v("energy_drift_tol_K", p.energy_drift_tol_K);
    v("liquid_drift_tol_K", p.liquid_drift_tol_K);
    v("energy_balance_tol_pct", p.energy_balance_tol_pct);
    v("pressure_drift_pct", p.pressure_drift_pct);
    v("energy_pseudo_dt", p.energy_pseudo_dt);
    v("n_darcy_inner", p.n_darcy_inner);
    v("tvd_blend", p.tvd_blend);
    v("use_tvd", p.use_tvd);
    v("persist_solid_inventory", p.persist_solid_inventory);
    v("persist_coke_inventory", p.persist_coke_inventory);
    v("deadman_velocity_factor", p.deadman_velocity_factor);
    v("descent_flux_energy", p.descent_flux_energy);
    v("hearth_structure", p.hearth_structure);
    v("burden_follows_wall", p.burden_follows_wall);
    v("liquid_stream", p.liquid_stream);
    v("liquid_bed_htc", p.liquid_bed_htc);
    v("liquid_hearth_htc", p.liquid_hearth_htc);
    v("solid_velocity_relaxation", p.solid_velocity_relaxation);
    v("production_from_blast", p.production_from_blast);
    // Diagnostics and output
    v("log_every", p.log_every);
    v("output_dir", p.output_dir);
    v("case_name", p.case_name);
    v("write_vtk", p.write_vtk);
    v("write_csv", p.write_csv);
}

// Keys that steer the run but do not change the operating point.
const char* const RUN_CONTROL_KEYS[] = {
    "max_outer_iter", "convergence_rms", "energy_transient_tol",
    "energy_drift_tol_K", "liquid_drift_tol_K", "energy_balance_tol_pct", "pressure_drift_pct", "log_every", "output_dir",
    "case_name", "write_vtk", "write_csv", "hot_metal_target_temperature"
};

struct TextWriter {
    std::vector<std::pair<std::string, std::string> > kv;
    void operator()(const char* k, const double& x) {
        char b[40];
        std::snprintf(b, sizeof(b), "%.17g", x);
        kv.push_back(std::make_pair(std::string(k), std::string(b)));
    }
    void operator()(const char* k, const int& x) {
        kv.push_back(std::make_pair(std::string(k), std::to_string(x)));
    }
    void operator()(const char* k, const bool& x) {
        kv.push_back(std::make_pair(std::string(k), std::string(x ? "true" : "false")));
    }
    void operator()(const char* k, const std::string& x) {
        kv.push_back(std::make_pair(std::string(k), x));
    }
};

std::string trim(const std::string& s) {
    std::size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

struct TextReader {
    std::map<std::string, std::string> kv;
    std::set<std::string> used;
    std::string error;

    bool take(const char* k, std::string& out) {
        std::map<std::string, std::string>::const_iterator it = kv.find(k);
        if (it == kv.end()) return false;
        used.insert(k);
        out = it->second;
        return true;
    }
    void bad(const char* k, const std::string& s) {
        if (error.empty()) error = std::string("cannot read ") + k + " = '" + s + "'";
    }
    void operator()(const char* k, double& x) {
        std::string s;
        if (!take(k, s)) return;
        char* end = 0;
        const double v = std::strtod(s.c_str(), &end);
        if (end == s.c_str() || *end != '\0') { bad(k, s); return; }
        x = v;
    }
    void operator()(const char* k, int& x) {
        std::string s;
        if (!take(k, s)) return;
        char* end = 0;
        const long v = std::strtol(s.c_str(), &end, 10);
        if (end == s.c_str() || *end != '\0') { bad(k, s); return; }
        x = static_cast<int>(v);
    }
    void operator()(const char* k, bool& x) {
        std::string s;
        if (!take(k, s)) return;
        if (s == "true" || s == "1") x = true;
        else if (s == "false" || s == "0") x = false;
        else bad(k, s);
    }
    void operator()(const char* k, std::string& x) {
        std::string s;
        if (take(k, s)) x = s;
    }
};

// ---------------------------------------------------------------------------
// Every array of Fields, once, by name.  The order is the file order.
// ---------------------------------------------------------------------------
template <class F, class V>
void visitFieldArrays(F& f, V&& v) {
    v("T_g", f.T_g);
    v("T_s", f.T_s);
    v("P", f.P);
    v("T_l", f.T_l);
    v("rho_g", f.rho_g);
    v("mu_g", f.mu_g);
    v("k_g", f.k_g);
    v("cp_g", f.cp_g);
    v("cp_s", f.cp_s);
    v("eps", f.eps);
    v("eps_flow", f.eps_flow);
    v("dp_eff", f.dp_eff);
    v("rho_s_bulk", f.rho_s_bulk);
    v("liquid_holdup", f.liquid_holdup);
    v("lay_phi_o", f.lay_phi_o);
    v("lay_eps_o", f.lay_eps_o);
    v("lay_eps_c", f.lay_eps_c);
    v("lay_d_o", f.lay_d_o);
    v("lay_d_c", f.lay_d_c);
    v("softening", f.softening);
    v("metallization", f.metallization);
    v("u_s", f.u_s);
    v("u_liq", f.u_liq);
    v("m_desc", f.m_desc);
    for (int ph = 0; ph < NSOLID; ++ph)
        v(std::string("m_desc_ph.") + solidName(ph), f.m_desc_ph[ph]);
    for (int ph = 0; ph < NSOLID; ++ph)
        v(std::string("m_lat_ph.") + solidName(ph), f.m_lat_ph[ph]);
    v("u_r", f.u_r);
    v("u_z", f.u_z);
    for (int k = 0; k < NGAS; ++k)
        v(std::string("x_gas.") + gasName(k), f.x_gas[k]);
    for (int ph = 0; ph < NSOLID; ++ph)
        v(std::string("f_solid.") + solidName(ph), f.f_solid[ph]);
    for (int ph = 0; ph < NSOLID; ++ph)
        v(std::string("c_solid.") + solidName(ph), f.c_solid[ph]);
    for (int r = 0; r < NRXN; ++r)
        v(std::string("rate.") + rxnName(r), f.rate[r]);
    for (int k = 0; k < NGAS; ++k)
        v(std::string("src_gas.") + gasName(k), f.src_gas[k]);
    for (int ph = 0; ph < NSOLID; ++ph)
        v(std::string("src_solid.") + solidName(ph), f.src_solid[ph]);
    v("Q_gas", f.Q_gas);
    v("Q_solid", f.Q_solid);
    v("src_mass", f.src_mass);
    v("sio_gen", f.sio_gen);
    v("carbon_sink", f.carbon_sink);
    v("volatile_sink", f.volatile_sink);
    v("in_cz", f.in_cz);
    v("in_dripping", f.in_dripping);
}

// Every member of a residual snapshot, once.
template <class S, class V>
void visitSnapshot(S& s, V&& v) {
    v(s.iteration);
    v(s.continuity);
    v(s.gas_energy);
    v(s.solid_energy);
    v(s.species_max);
    v(s.solid_max);
    v(s.energy_transient);
    v(s.T_g_max);
    v(s.T_top_gas);
    v(s.metallization);
    v(s.eta_CO);
    v(s.dP_bar);
    v(s.mean_T_s);
    v(s.T_floor_liq);
    v(s.omega);
}

// ---------------------------------------------------------------------------
// Binary streams
// ---------------------------------------------------------------------------
class BinWriter {
public:
    explicit BinWriter(std::ostream& os) : os_(os) {}
    template <class T> void pod(const T& x) {
        os_.write(reinterpret_cast<const char*>(&x), sizeof(T));
    }
    void str(const std::string& s) {
        pod(static_cast<std::uint64_t>(s.size()));
        if (!s.empty()) os_.write(s.data(), static_cast<std::streamsize>(s.size()));
    }
    template <class T> void operator()(const std::string& name, const Grid2D<T>& g) {
        str(name);
        pod(static_cast<std::int32_t>(g.nr()));
        pod(static_cast<std::int32_t>(g.nz()));
        if (g.size() > 0)
            os_.write(reinterpret_cast<const char*>(g.data()),
                      static_cast<std::streamsize>(g.size() * sizeof(T)));
    }
private:
    std::ostream& os_;
};

class BinReader {
public:
    BinReader(std::istream& is, const std::string& path) : is_(is), path_(path) {}
    [[noreturn]] void fail(const std::string& why) const {
        throw std::runtime_error("checkpoint '" + path_ + "': " + why);
    }
    template <class T> void pod(T& x) {
        is_.read(reinterpret_cast<char*>(&x), sizeof(T));
        if (!is_) fail("the file ends early (truncated or not a checkpoint)");
    }
    std::string str() {
        std::uint64_t n = 0;
        pod(n);
        if (n > (1ull << 26)) fail("corrupt record length");
        std::string s(static_cast<std::size_t>(n), '\0');
        if (n > 0) {
            is_.read(&s[0], static_cast<std::streamsize>(n));
            if (!is_) fail("the file ends early (truncated)");
        }
        return s;
    }
    template <class T> void operator()(const std::string& name, Grid2D<T>& g) {
        const std::string got = str();
        if (got != name)
            fail("expected array '" + name + "', found '" + got
                 + "' (written by a different build of bf2d?)");
        std::int32_t nr = 0, nz = 0;
        pod(nr);
        pod(nz);
        if (nr < 0 || nz < 0 || static_cast<long long>(nr) * nz > 100000000LL)
            fail("corrupt size for array '" + name + "'");
        g.resize(nr, nz);
        if (g.size() > 0) {
            is_.read(reinterpret_cast<char*>(g.data()),
                     static_cast<std::streamsize>(g.size() * sizeof(T)));
            if (!is_) fail("the file ends early in array '" + name + "'");
        }
    }
private:
    std::istream& is_;
    std::string path_;
};

std::map<std::string, std::string> parameterMap(const Parameters& p) {
    TextWriter w;
    visitParameters(p, w);
    return std::map<std::string, std::string>(w.kv.begin(), w.kv.end());
}

bool isDirectory(const std::string& path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) return false;
    return (st.st_mode & S_IFMT) == S_IFDIR;
}

}  // namespace

// ===========================================================================
std::string parametersToText(const Parameters& p) {
    TextWriter w;
    visitParameters(p, w);
    std::ostringstream os;
    os << "# bf2d parameters, one per line: key = value.  SI units (K, Pa, m, kg/s)\n"
          "# unless the key names its own (_C, _Nm3_min, _kg_tHM, _gpm3, _ppm, _fraction).\n";
    for (std::size_t q = 0; q < w.kv.size(); ++q)
        os << w.kv[q].first << " = " << w.kv[q].second << "\n";
    return os.str();
}

bool parametersFromText(const std::string& text, Parameters& p,
                        std::vector<std::string>* unknown, std::string* error) {
    TextReader r;
    std::istringstream is(text);
    std::string line;
    int ln = 0;
    while (std::getline(is, line)) {
        ++ln;
        const std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        const std::size_t eq = t.find('=');
        if (eq == std::string::npos) {
            if (error) *error = "parameter line " + std::to_string(ln) + " has no '='";
            return false;
        }
        r.kv[trim(t.substr(0, eq))] = trim(t.substr(eq + 1));
    }
    visitParameters(p, r);
    if (!r.error.empty()) {
        if (error) *error = r.error;
        return false;
    }
    if (unknown) {
        unknown->clear();
        for (std::map<std::string, std::string>::const_iterator it = r.kv.begin();
             it != r.kv.end(); ++it)
            if (!r.used.count(it->first)) unknown->push_back(it->first);
    }
    return true;
}

std::vector<std::string> changedOperatingKeys(const Parameters& a,
                                              const Parameters& b) {
    const std::map<std::string, std::string> ma = parameterMap(a);
    const std::map<std::string, std::string> mb = parameterMap(b);
    std::set<std::string> skip;
    for (std::size_t q = 0; q < sizeof(RUN_CONTROL_KEYS) / sizeof(RUN_CONTROL_KEYS[0]); ++q)
        skip.insert(RUN_CONTROL_KEYS[q]);
    std::vector<std::string> out;
    for (std::map<std::string, std::string>::const_iterator it = ma.begin();
         it != ma.end(); ++it) {
        if (skip.count(it->first)) continue;
        std::map<std::string, std::string>::const_iterator jt = mb.find(it->first);
        if (jt == mb.end() || jt->second != it->second) out.push_back(it->first);
    }
    return out;
}

// ---------------------------------------------------------------------------
void remapFields(const Fields& f, const Mesh& from, const Mesh& to, Fields& g) {
    std::vector<int> src(to.nr * to.nz, 0);   // nearest active saved cell, a + nr b
    for (int q = 0; q < to.nr * to.nz; ++q) { double best = 1e300;
        for (int b = 0; b < from.nz; ++b) for (int a = 0; a < from.nr; ++a) {
            const double dr = to.r_c[q % to.nr] - from.r_c[a], dz = to.z_c[q / to.nr] - from.z_c[b];
            if (from.active(a, b) && dr * dr + dz * dz < best) { best = dr * dr + dz * dz; src[q] = a + from.nr * b; } } }
    std::vector<const Array2D*> in; std::size_t k = 0;   // cell arrays only: the solver rebuilds face arrays and masks
    visitFieldArrays(f, [&](const auto&, const auto& x) { if constexpr (std::is_same<std::decay_t<decltype(x)>, Array2D>::value) in.push_back(&x); });
    visitFieldArrays(g, [&](const auto&, auto& x) { if constexpr (std::is_same<std::decay_t<decltype(x)>, Array2D>::value) { const Array2D& y = *in[k++];
        if (y.nr() == from.nr && y.nz() == from.nz) for (int q = 0; q < to.nr * to.nz; ++q) x(q % to.nr, q / to.nr) = y(src[q] % from.nr, src[q] / from.nr); } });
    g.c_solid_valid = f.c_solid_valid;
}

// ---------------------------------------------------------------------------
void saveCheckpoint(const std::string& path, const Parameters& p,
                    const SimulationState& s) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream os(tmp.c_str(), std::ios::binary | std::ios::trunc);
        if (!os) throw std::runtime_error("cannot write checkpoint '" + tmp + "'");
        BinWriter w(os);
        os.write(MAGIC, 8);
        w.pod(FORMAT_VERSION);
        w.str(parametersToText(p));

        w.pod(static_cast<std::int32_t>(s.nr));
        w.pod(static_cast<std::int32_t>(s.nz));
        w("active", s.active);

        const double scalars[12] = {
            s.omega_momentum, s.omega_energy, s.omega_species, s.omega_solid,
            s.hot_metal_estimate_kg_s, s.wall_loss_W, s.T_coke_tuyere,
            s.comb_T_num, s.comb_T_den, s.wall_clock_s, s.hm_carbon_frac, static_cast<double>(s.last_rescale)};
        for (int q = 0; q < 12; ++q) w.pod(scalars[q]);
        w("comb_applied", s.comb_applied);

        visitFieldArrays(s.fields, w);
        w.pod(static_cast<std::uint8_t>(s.fields.c_solid_valid ? 1 : 0));

        const std::vector<ResidualSnapshot>& h = s.history.all();
        w.pod(static_cast<std::uint64_t>(h.size()));
        for (std::size_t q = 0; q < h.size(); ++q)
            visitSnapshot(h[q], [&](const auto& x) { w.pod(x); });

        os.write(END_MAGIC, 8);
        os.flush();
        if (!os) throw std::runtime_error("cannot write checkpoint '" + tmp
                                          + "' (disk full?)");
    }
    // Replace the old file only once the new one is complete, so an
    // interrupted save never destroys the last good checkpoint.
    std::remove(path.c_str());
    if (std::rename(tmp.c_str(), path.c_str()) != 0)
        throw std::runtime_error("cannot rename '" + tmp + "' to '" + path + "'");
}

void saveCheckpoint(const std::string& path, const Simulation& sim) {
    saveCheckpoint(path, sim.params(), sim.exportState());
}

// ---------------------------------------------------------------------------
Checkpoint loadCheckpoint(const std::string& path) {
    std::ifstream is(path.c_str(), std::ios::binary);
    if (!is) throw std::runtime_error("cannot open checkpoint '" + path + "'");
    BinReader r(is, path);

    char magic[8];
    is.read(magic, 8);
    if (!is || std::memcmp(magic, MAGIC, 8) != 0)
        r.fail("not a bf2d checkpoint file");
    std::uint32_t version = 0;
    r.pod(version);
    if (version != FORMAT_VERSION)
        r.fail("format version " + std::to_string(version) + ", this build reads "
               + std::to_string(FORMAT_VERSION));

    Checkpoint ck;
    std::string err;
    if (!parametersFromText(r.str(), ck.params, &ck.unknown_keys, &err))
        r.fail(err);

    SimulationState& s = ck.state;
    std::int32_t nr = 0, nz = 0;
    r.pod(nr);
    r.pod(nz);
    if (nr <= 0 || nz <= 0 || nr > 100000 || nz > 100000) r.fail("corrupt mesh size");
    s.nr = nr;
    s.nz = nz;
    r("active", s.active);
    if (s.active.nr() != nr || s.active.nz() != nz) r.fail("mesh mask size mismatch");

    double scalars[12];
    for (int q = 0; q < 12; ++q) r.pod(scalars[q]);
    s.omega_momentum = scalars[0];
    s.omega_energy   = scalars[1];
    s.omega_species  = scalars[2];
    s.omega_solid    = scalars[3];
    s.hot_metal_estimate_kg_s = scalars[4];
    s.wall_loss_W   = scalars[5];
    s.T_coke_tuyere = scalars[6];
    s.comb_T_num    = scalars[7];
    s.comb_T_den    = scalars[8];
    s.wall_clock_s  = scalars[9];
    s.hm_carbon_frac = scalars[10] > 0.0 ? scalars[10] : 0.047;   // 0 in files from before it was kept
    s.last_rescale = static_cast<int>(scalars[11]);
    r("comb_applied", s.comb_applied);

    s.fields.allocate(nr, nz);
    visitFieldArrays(s.fields, r);
    std::uint8_t valid = 0;
    r.pod(valid);
    s.fields.c_solid_valid = valid != 0;
    if (s.fields.T_g.nr() != nr || s.fields.T_g.nz() != nz)
        r.fail("field size does not match the mesh");

    std::uint64_t n = 0;
    r.pod(n);
    if (n > 100000000ull) r.fail("corrupt history length");
    for (std::uint64_t q = 0; q < n; ++q) {
        ResidualSnapshot snap;
        visitSnapshot(snap, [&](auto& x) { r.pod(x); });
        s.history.add(snap);
    }

    char end[8];
    is.read(end, 8);
    if (!is || std::memcmp(end, END_MAGIC, 8) != 0)
        r.fail("missing end marker (truncated or corrupt)");
    return ck;
}

std::string checkpointPath(const std::string& file_or_folder) {
    if (!isDirectory(file_or_folder)) return file_or_folder;
    const char last = file_or_folder.empty() ? '/' : file_or_folder[file_or_folder.size() - 1];
    if (last == '/' || last == '\\') return file_or_folder + CHECKPOINT_FILE;
    return file_or_folder + "/" + CHECKPOINT_FILE;
}

}  // namespace bf2d

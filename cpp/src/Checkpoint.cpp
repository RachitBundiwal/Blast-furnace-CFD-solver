#include "bf2d/Checkpoint.hpp"

#include <sys/stat.h>

#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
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
        std::string y = x;   // a line break would start a new key = value line
        for (char& c : y) if (c == '\n' || c == '\r') c = ' ';
        kv.push_back(std::make_pair(std::string(k), y));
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
        if (end == s.c_str() || *end != '\0' || !std::isfinite(v)) { bad(k, s); return; }
        x = v;
    }
    void operator()(const char* k, int& x) {
        std::string s;
        if (!take(k, s)) return;
        char* end = 0;
        const long long v = std::strtoll(s.c_str(), &end, 10);
        if (end == s.c_str() || *end != '\0' || v < INT_MIN || v > INT_MAX) { bad(k, s); return; }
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
        if (nr < 0 || nz < 0 || static_cast<long long>(nr) * nz > 100000000LL
            || (g.size() > 0 && (nr != g.nr() || nz != g.nz())))   // pre-sized: must match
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

// The loop scalars, in file order (last_rescale follows them as a double).
template <class S> auto scalarSlots(S& s) {
    return std::array<decltype(&s.wall_loss_W), 11>{&s.omega_momentum, &s.omega_energy, &s.omega_species,
        &s.omega_solid, &s.hot_metal_estimate_kg_s, &s.wall_loss_W, &s.T_coke_tuyere, &s.comb_T_num,
        &s.comb_T_den, &s.wall_clock_s, &s.hm_carbon_frac};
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

        for (const double* x : scalarSlots(s)) w.pod(*x);
        w.pod(static_cast<double>(s.last_rescale));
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
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    if (ec) throw std::runtime_error("cannot rename '" + tmp + "' to '" + path + "': " + ec.message());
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
    s.active.resize(nr, nz);
    r("active", s.active);

    for (double* x : scalarSlots(s)) r.pod(*x);
    if (!(s.hm_carbon_frac > 0.0)) s.hm_carbon_frac = 0.047;   // 0 in files from before it was kept
    double last = 0.0;
    r.pod(last);
    s.last_rescale = std::fabs(last) < 1e9 ? static_cast<int>(last) : 0;
    r("comb_applied", s.comb_applied);
    if (s.comb_applied.size() > 0 && (s.comb_applied.nr() != nr || s.comb_applied.nz() != nz))
        r.fail("comb_applied does not match the mesh");

    s.fields.allocate(nr, nz);
    visitFieldArrays(s.fields, r);
    std::uint8_t valid = 0;
    r.pod(valid);
    s.fields.c_solid_valid = valid != 0;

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

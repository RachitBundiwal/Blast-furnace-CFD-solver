// -----------------------------------------------------------------------------
//  main.cpp -- command-line entry point for the 2D blast-furnace solver.
//
//  Usage
//  -----
//    bf2d_run [options]
//    bf2d_run --help
//
//  Every operating parameter that a plant would actually change is exposed as a
//  flag.  Running with no flags reproduces the reference industrial case.
// -----------------------------------------------------------------------------
#include <algorithm>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "bf2d/Checkpoint.hpp"
#include "bf2d/Closure.hpp"
#include "bf2d/CokeClosure.hpp"
#include "bf2d/Logging.hpp"
#include "bf2d/Output.hpp"
#include "bf2d/Parameters.hpp"
#include "bf2d/PinnExport.hpp"
#include "bf2d/Simulation.hpp"

using namespace bf2d;

namespace {

void printUsage() {
    std::cout <<
"bf2d_run -- 2D axisymmetric blast-furnace solver\n"
"\n"
"GEOMETRY\n"
"  --height <m>            furnace height, tuyere to stockline   [28.0]\n"
"  --hearth-radius <m>     hearth radius                         [4.5]\n"
"  --bosh-radius <m>       bosh radius (widest section)          [5.6]\n"
"  --top-radius <m>        throat radius                         [4.2]\n"
"\n"
"MESH\n"
"  --nr <n>                radial cells (24 x 60 is validated)   [40]\n"
"  --nz <n>                axial cells                           [120]\n"
"\n"
"BLAST\n"
"  --blast-rate <Nm3/min>  blast volume rate                     [3204]\n"
"  --blast-temp-C <C>      hot blast temperature                 [1200]\n"
"  --o2-enrich <frac>      oxygen enrichment beyond 0.21         [0.04]\n"
"  --moisture <g/Nm3>      blast moisture                        [15]\n"
"  --tuyere-elev <m>       tuyere centreline above hearth floor  [0.50]\n"
"  --n-tuyeres <n>         number of tuyeres                     [32]\n"
"  --tuyere-dia <m>        tuyere bore diameter                  [0.13]\n"
"\n"
"FUEL AND BURDEN\n"
"  --pci <kg/tHM>          pulverised coal injection rate        [150]\n"
"  --coke-rate <kg/s>      coke charged                          [18.27]\n"
"  --ore-rate <kg/s>       ferrous burden charged                [74.0]\n"
"  --flux-rate <kg/s>      flux charged                          [4.405]\n"
"  --flux-cao / --flux-mgo / --flux-co2 <frac>\n"
"                          flux CaO, MgO and carbonate CO2 shares [0.85 / 0.13 / 0.02]\n"
"  --ore-fe <frac>         Fe mass fraction of the ferrous burden[0.62]\n"
"  --top-pressure <bar>    top pressure, absolute                [2.5]\n"
"\n"
"BURDEN DISTRIBUTION\n"
"  --oc-center <ratio>     ore/coke mass ratio at the axis       [2.6]\n"
"  --oc-wall <ratio>       ore/coke mass ratio at the wall       [4.6]\n"
"  --coke-dia <m>          coke mean diameter                    [0.045]\n"
"  --ore-dia <m>           ore mean diameter                     [0.018]\n"
"  --ore-harmonic <f>      harmonic mean / mean ore size, for the gas\n"
"                          flow resistance (the fines set it)    [0.65]\n"
"  --solidus-shift <K>     softening-onset rise, unreduced to metallized [100]\n"
"  --voidage <frac>        bulk voidage of the granular bed      [0.42]\n"
"\n"
"NUMERICS\n"
"  --max-iter <n>          outer iterations                      [15000]\n"
"  --dt <s>                pseudo-time step                      [0.25]\n"
"  --tol <r>               convergence tolerance on all residuals[1e-3]\n"
"  --transient-tol <f>     convergence on the energy transient      [0.03]\n"
"  --no-tvd                first-order upwind instead of TVD\n"
"  --deadman-factor <f>    packed-bed velocity factor in the deadman [0.06]\n"
"  --persist-solids        carry every solid inventory between iterations\n"
"  --persist-coke          carry the coke inventory only\n"
"  --legacy-flux           pre-round-6 condensed energy flux (rho_s_bulk x u)\n"
"  --no-hearth-structure   pre-round-6 hearth (combustion spread over the hearth)\n"
"  --axial-descent         pre-round-7 descent: burden falls straight down the\n"
"                          columns it was charged into (the belly annulus\n"
"                          outside the throat radius then holds no burden)\n"
"  --no-liquid-stream      pre-round-7 hearth liquid: draining iron and slag\n"
"                          share the coke temperature instead of their own\n"
"  --liquid-htc <W/m3K>    liquid-to-coke heat transfer of the liquid stream\n"
"  --deadman-voidage <f>   voidage of the deadman coke bed           [0.30]\n"
"  --deadman-top <f>       deadman top radius / base radius (0 = cone) [0]\n"
"  --deadman-height <m>    deadman height above the grid base   [hearth + bosh/2]\n"
"  --close-carbon          move the coke rate until the charge supplies exactly\n"
"                          the coke the furnace burns (deficit = surplus = 0)\n"
"  --close-thermal         also move the blast rate (the fuel rate) until the\n"
"                          hot metal is at --hm-target, as a furnace crew does\n"
"  --hm-target <C>         hot-metal temperature target            [1500]\n"
"  --production-from-blast (default) scale ore, coke and flux together until\n"
"                          the coke balance closes: production is predicted,\n"
"                          coke per tonne kept; --close-thermal moves the fuel rate\n"
"  --fixed-charge          ore, coke and flux rates are fixed inputs (old mode)\n"
"\n"
"INPUT FILE\n"
"  --params <file>         read key = value parameters (SI units: K, Pa, kg/s, m);\n"
"                          flags given on the command line override the file\n"
"  --write-params <file>   write every parameter, as set, to <file> and exit\n"
"\n"
"PINN / DATASET GENERATION\n"
"  --pinn                  also write cells.csv, cases.csv and manifest.json\n"
"                          for the single case (PDE residuals, dimensionless\n"
"                          groups, per-cell quality flags)\n"
"  --sweep <n>             run n operating points over the envelope by Latin\n"
"                          hypercube and write a combined dataset\n"
"  --sweep-seed <s>        RNG seed for the sweep design            [12345]\n"
"  --sweep-no-fields       case rows only, skip the per-cell table\n"
"  --sweep-open            run each case at its sampled fuel rate instead of\n"
"                          closing it to a sampled hot-metal target\n"
"\n"
"PAUSE AND RESUME\n"
"  Ctrl+C, or a file named PAUSE put in the output folder, pauses a run at the\n"
"  end of its current iteration: the results so far and a checkpoint are\n"
"  written and the exit status is 5.  A second Ctrl+C stops at once.\n"
"  --resume <dir|file>     continue a saved run (<dir>/checkpoint.bf2d).  Its\n"
"                          inputs are the base; flags given change them.  Same\n"
"                          operating point: continues exactly where it stopped.\n"
"                          A changed input (e.g. --blast-temp-C): warm start\n"
"                          from the saved fields, convergence tracked afresh;\n"
"                          a new --nr/--nz or profile remaps them to the new mesh\n"
"  --extra-iter <n>        with --resume: run up to n more iterations\n"
"  --checkpoint-every <n>  save a checkpoint every n iterations       [500]\n"
"  --no-checkpoint         write no checkpoint\n"
"\n"
"OUTPUT\n"
"  --output <dir>          output directory                      [output]\n"
"                          (its plots.html: residuals, profiles and maps; any browser)\n"
"  --case <name>           case name                             [bf2d_run]\n"
"  --log-level <lvl>       DEBUG|INFO|WARNING|ERROR|SILENT       [INFO]\n"
"  --plain-log             human-readable log instead of JSON\n"
"  --no-vtk                skip the VTK field file\n"
"  --no-csv                skip the CSV field file\n"
"  --quiet                 suppress the console report\n"
"  -h, --help              show this message\n"
"\n"
"EXIT STATUS\n"
"  0 converged, 4 ran but did not converge, 5 paused, 2 bad input,\n"
"  3 output folder not writable, 1 solver failure\n";
}

// Ctrl+C asks the solve to pause at the end of its current iteration; the
// handler then reverts to the default, so a second Ctrl+C stops at once.
void onInterrupt(int sig) {
    requestPause();
    std::signal(sig, SIG_DFL);
}

bool needValue(int argc, int i, const char* flag) {
    if (i + 1 >= argc) {
        std::cerr << "ERROR: " << flag << " requires a value\n";
        return false;
    }
    return true;
}

double toDouble(const char* s, bool& ok) {
    char* end = 0;
    const double v = std::strtod(s, &end);
    ok = (end != s && *end == '\0' && std::isfinite(v));
    return v;
}

int toInt(const char* s, bool& ok) {
    char* end = 0;
    const long long v = std::strtoll(s, &end, 10);
    ok = (end != s && *end == '\0' && v >= INT_MIN && v <= INT_MAX);
    return ok ? static_cast<int>(v) : 0;
}

std::string joinPath(const std::string& dir, const std::string& file) {
    if (dir.empty()) return file;
    const char last = dir[dir.size() - 1];
    if (last == '/' || last == '\\') return dir + file;
    return dir + "/" + file;
}

}  // namespace

int main(int argc, char** argv) {
    Parameters p;
    p.production_from_blast = true;   // the CLI predicts production (Jiao et al. 2020); --fixed-charge for the old mode
    std::string write_params;
    std::string log_level = "INFO";
    bool json_log = true;
    bool quiet = false;
    bool pinn_export = false;
    bool close_carbon = false;
    bool close_thermal = false;
    double hm_target_C = -1.0;
    int  sweep_n = 0;
    unsigned sweep_seed = 12345;
    bool sweep_fields = true;
    bool sweep_thermal = true;
    bool write_checkpoint = true;
    int  checkpoint_every = 500;
    int  extra_iter = -1;

    // ---- --resume first: the saved case is the base the other flags change -
    std::string resume_arg;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--resume") == 0) {
            if (!needValue(argc, i, "--resume")) return 2;
            resume_arg = argv[i + 1];
        }
    const bool resuming = !resume_arg.empty();
    Checkpoint ck;
    if (resuming) {
        try {
            ck = loadCheckpoint(checkpointPath(resume_arg));
        } catch (const std::exception& e) {
            std::cerr << "ERROR: " << e.what() << "\n";
            return 2;
        }
        p = ck.params;
        const std::string cp = checkpointPath(resume_arg);   // not the folder name stored inside the file
        const std::size_t sl = cp.find_last_of("/\\");
        p.output_dir = (sl == std::string::npos) ? "." : cp.substr(0, sl);
        for (std::size_t q = 0; q < ck.unknown_keys.size(); ++q)
            std::cerr << "WARNING: the checkpoint carries a parameter this build "
                         "does not know, ignored: " << ck.unknown_keys[q] << "\n";
    }
    // ---- --params: a key = value file (template: --write-params), then the flags on top
    for (int i = 1; i + 1 < argc; ++i) if (std::strcmp(argv[i], "--params") == 0) {
        std::ifstream in(argv[i + 1]); std::stringstream ss; ss << in.rdbuf(); std::vector<std::string> unk; std::string err;
        if (!in || !parametersFromText(ss.str(), p, &unk, &err)) { std::cerr << "ERROR: --params " << argv[i + 1] << ": " << (in ? err : "cannot read the file") << "\n"; return 2; }
        for (const std::string& k : unk) std::cerr << "WARNING: unknown parameter ignored: " << k << "\n";
    }

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        bool ok = true;

        if (a == "-h" || a == "--help") { printUsage(); return 0; }

        else if (a == "--height")        { if (!needValue(argc, i, "--height")) return 2; p.furnace_height = toDouble(argv[++i], ok); }
        else if (a == "--hearth-radius") { if (!needValue(argc, i, "--hearth-radius")) return 2; p.hearth_radius = toDouble(argv[++i], ok); }
        else if (a == "--bosh-radius")   { if (!needValue(argc, i, "--bosh-radius")) return 2; p.bosh_radius = toDouble(argv[++i], ok); }
        else if (a == "--top-radius")    { if (!needValue(argc, i, "--top-radius")) return 2; p.stack_top_radius = toDouble(argv[++i], ok); p.gas_exit_r_max = p.stack_top_radius; }
        else if (a == "--nr")            { if (!needValue(argc, i, "--nr")) return 2; p.nr = toInt(argv[++i], ok); }
        else if (a == "--nz")            { if (!needValue(argc, i, "--nz")) return 2; p.nz = toInt(argv[++i], ok); }
        else if (a == "--blast-rate")    { if (!needValue(argc, i, "--blast-rate")) return 2; p.blast_rate_Nm3_min = toDouble(argv[++i], ok); }
        else if (a == "--blast-temp-C")  { if (!needValue(argc, i, "--blast-temp-C")) return 2; p.blast_temperature = toDouble(argv[++i], ok) + 273.15; }
        else if (a == "--o2-enrich")     { if (!needValue(argc, i, "--o2-enrich")) return 2; p.oxygen_enrichment = toDouble(argv[++i], ok); }
        else if (a == "--moisture")      { if (!needValue(argc, i, "--moisture")) return 2; p.blast_moisture_gpm3 = toDouble(argv[++i], ok); }
        else if (a == "--tuyere-elev")   { if (!needValue(argc, i, "--tuyere-elev")) return 2; p.tuyere_elevation = toDouble(argv[++i], ok); }
        else if (a == "--n-tuyeres")     { if (!needValue(argc, i, "--n-tuyeres")) return 2; p.n_tuyeres = toInt(argv[++i], ok); }
        else if (a == "--tuyere-dia")    { if (!needValue(argc, i, "--tuyere-dia")) return 2; p.tuyere_diameter = toDouble(argv[++i], ok); }
        else if (a == "--pci")           { if (!needValue(argc, i, "--pci")) return 2; p.pci_rate_kg_tHM = toDouble(argv[++i], ok); }
        else if (a == "--coke-rate")     { if (!needValue(argc, i, "--coke-rate")) return 2; p.coke_rate_kg_s = toDouble(argv[++i], ok); }
        else if (a == "--ore-rate")      { if (!needValue(argc, i, "--ore-rate")) return 2; p.ore_rate_kg_s = toDouble(argv[++i], ok); }
        else if (a == "--flux-cao")      { if (!needValue(argc, i, "--flux-cao")) return 2; p.flux_cao_fraction = toDouble(argv[++i], ok); }
        else if (a == "--flux-mgo")      { if (!needValue(argc, i, "--flux-mgo")) return 2; p.flux_mgo_fraction = toDouble(argv[++i], ok); }
        else if (a == "--flux-co2")      { if (!needValue(argc, i, "--flux-co2")) return 2; p.flux_co2_fraction = toDouble(argv[++i], ok); }
        else if (a == "--flux-rate")     { if (!needValue(argc, i, "--flux-rate")) return 2; p.flux_rate_kg_s = toDouble(argv[++i], ok); }
        else if (a == "--ore-fe")        { if (!needValue(argc, i, "--ore-fe")) return 2; p.ore_fe_content_mass = toDouble(argv[++i], ok); }
        else if (a == "--top-pressure")  { if (!needValue(argc, i, "--top-pressure")) return 2; p.top_pressure = toDouble(argv[++i], ok) * 1e5; }
        else if (a == "--oc-center")     { if (!needValue(argc, i, "--oc-center")) return 2; p.oc_ratio_center = toDouble(argv[++i], ok); }
        else if (a == "--oc-wall")       { if (!needValue(argc, i, "--oc-wall")) return 2; p.oc_ratio_wall = toDouble(argv[++i], ok); }
        else if (a == "--coke-dia")      { if (!needValue(argc, i, "--coke-dia")) return 2; p.coke_diameter = toDouble(argv[++i], ok); }
        else if (a == "--ore-dia")       { if (!needValue(argc, i, "--ore-dia")) return 2; p.ore_diameter = toDouble(argv[++i], ok); }
        else if (a == "--voidage")       { if (!needValue(argc, i, "--voidage")) return 2; p.void_fraction = toDouble(argv[++i], ok); }
        else if (a == "--max-iter")      { if (!needValue(argc, i, "--max-iter")) return 2; p.max_outer_iter = toInt(argv[++i], ok); }
        else if (a == "--dt")            { if (!needValue(argc, i, "--dt")) return 2; p.dt = toDouble(argv[++i], ok); }
        else if (a == "--tol")           { if (!needValue(argc, i, "--tol")) return 2; p.convergence_rms = toDouble(argv[++i], ok); }
        else if (a == "--drift-tol")     { if (!needValue(argc, i, "--drift-tol")) return 2; p.energy_drift_tol_K = toDouble(argv[++i], ok); }
        else if (a == "--energy-dt")     { if (!needValue(argc, i, "--energy-dt")) return 2; p.energy_pseudo_dt = toDouble(argv[++i], ok); }
        else if (a == "--transient-tol") { if (!needValue(argc, i, "--transient-tol")) return 2; p.energy_transient_tol = toDouble(argv[++i], ok); }
        else if (a == "--no-tvd")        { p.use_tvd = false; }
        else if (a == "--deadman-factor") { if (!needValue(argc, i, "--deadman-factor")) return 2; p.deadman_velocity_factor = toDouble(argv[++i], ok); }
        else if (a == "--persist-solids") { p.persist_solid_inventory = true; }
        else if (a == "--persist-coke")   { p.persist_coke_inventory = true; }
        else if (a == "--close-carbon")   { close_carbon = true; }
        else if (a == "--close-thermal")  { close_thermal = true; }
        else if (a == "--hm-target")     { if (!needValue(argc, i, "--hm-target")) return 2; hm_target_C = toDouble(argv[++i], ok); }
        else if (a == "--descent-flux")   { p.descent_flux_energy = true; }
        else if (a == "--hearth-structure") { p.hearth_structure = true; }
        else if (a == "--legacy-flux")    { p.descent_flux_energy = false; }
        else if (a == "--no-hearth-structure") { p.hearth_structure = false; }
        else if (a == "--axial-descent")  { p.burden_follows_wall = false; }
        else if (a == "--no-liquid-stream") { p.liquid_stream = false; }
        else if (a == "--mixed-bed")      { p.layered_burden = false; }
        else if (a == "--layered-burden") { p.layered_burden = true; }
        else if (a == "--liquid-stream")  { p.liquid_stream = true; }
        else if (a == "--liquid-htc")     { if (!needValue(argc, i, "--liquid-htc")) return 2; p.liquid_bed_htc = toDouble(argv[++i], ok); }
        else if (a == "--liquid-hearth-htc") { if (!needValue(argc, i, "--liquid-hearth-htc")) return 2; p.liquid_hearth_htc = toDouble(argv[++i], ok); }
        else if (a == "--burden-follows-wall") { p.burden_follows_wall = true; }
        else if (a == "--deadman-top") { if (!needValue(argc, i, "--deadman-top")) return 2; p.deadman_top_fraction = toDouble(argv[++i], ok); }
        else if (a == "--deadman-height") { if (!needValue(argc, i, "--deadman-height")) return 2; p.deadman_height_m = toDouble(argv[++i], ok); }
        else if (a == "--deadman-voidage") { if (!needValue(argc, i, "--deadman-voidage")) return 2; p.deadman_voidage = toDouble(argv[++i], ok); }
        else if (a == "--hearth-loss")   { if (!needValue(argc, i, "--hearth-loss")) return 2; p.hearth_heat_loss_W = toDouble(argv[++i], ok) * 1e6; }
        else if (a == "--ore-harmonic") { if (!needValue(argc, i, "--ore-harmonic")) return 2; p.ore_size_harmonic_ratio = toDouble(argv[++i], ok); }
        else if (a == "--solidus-shift") { if (!needValue(argc, i, "--solidus-shift")) return 2; p.solidus_metallization_shift = toDouble(argv[++i], ok); }
        else if (a == "--liquidus-shift") { if (!needValue(argc, i, "--liquidus-shift")) return 2; p.liquidus_metallization_shift = toDouble(argv[++i], ok); }
        else if (a == "--wustite-shell") { if (!needValue(argc, i, "--wustite-shell")) return 2; p.wustite_dense_shell_factor = toDouble(argv[++i], ok); }
        else if (a == "--deadman-holdup") { if (!needValue(argc, i, "--deadman-holdup")) return 2; p.deadman_static_holdup = toDouble(argv[++i], ok); }
        else if (a == "--resume")        { if (!needValue(argc, i, "--resume")) return 2; ++i; }   // loaded above
        else if (a == "--extra-iter")    { if (!needValue(argc, i, "--extra-iter")) return 2; extra_iter = toInt(argv[++i], ok); ok = ok && extra_iter > 0; }
        else if (a == "--checkpoint-every") { if (!needValue(argc, i, "--checkpoint-every")) return 2; checkpoint_every = toInt(argv[++i], ok); ok = ok && checkpoint_every >= 0; }
        else if (a == "--no-checkpoint") { write_checkpoint = false; }
        else if (a == "--production-from-blast") { p.production_from_blast = true; }
        else if (a == "--fixed-charge")  { p.production_from_blast = false; }
        else if (a == "--params")        { if (!needValue(argc, i, "--params")) return 2; ++i; }   // applied above
        else if (a == "--write-params")  { if (!needValue(argc, i, "--write-params")) return 2; write_params = argv[++i]; }
        else if (a == "--output")        { if (!needValue(argc, i, "--output")) return 2; p.output_dir = argv[++i]; }
        else if (a == "--case")          { if (!needValue(argc, i, "--case")) return 2; p.case_name = argv[++i]; }
        else if (a == "--log-level")     { if (!needValue(argc, i, "--log-level")) return 2; log_level = argv[++i]; }
        else if (a == "--plain-log")     { json_log = false; }
        else if (a == "--no-vtk")        { p.write_vtk = false; }
        else if (a == "--no-csv")        { p.write_csv = false; }
        else if (a == "--quiet")         { quiet = true; }
        else if (a == "--pinn")          { pinn_export = true; }
        else if (a == "--sweep")         { if (!needValue(argc, i, "--sweep")) return 2; sweep_n = toInt(argv[++i], ok); }
        else if (a == "--sweep-seed")    { if (!needValue(argc, i, "--sweep-seed")) return 2; sweep_seed = static_cast<unsigned>(toInt(argv[++i], ok)); }
        else if (a == "--sweep-no-fields") { sweep_fields = false; }
        else if (a == "--sweep-open")    { sweep_thermal = false; }
        else {
            std::cerr << "ERROR: unknown option '" << a << "'  (try --help)\n";
            return 2;
        }

        if (!ok) {
            std::cerr << "ERROR: could not parse the value given to " << a << "\n";
            return 2;
        }
    }

    Logger::instance().setLevel(parseLogLevel(log_level));
    Logger::instance().setJson(json_log);

    // ---- Validate before allocating anything ------------------------------
    try {
        p.validate();
    } catch (const ParameterValidationError& e) {
        std::cerr << "ERROR: invalid parameters -- " << e.what() << "\n";
        return 2;
    }
    if (!write_params.empty()) {   // a complete, editable input file for --params
        std::ofstream o(write_params); o << parametersToText(p);
        std::cout << (o ? "Parameters written to " : "ERROR: cannot write ") << write_params << "\n"; return o ? 0 : 3;
    }

    if (!ensureDirectory(p.output_dir)) {
        std::cerr << "ERROR: cannot create output directory '"
                  << p.output_dir << "'\n";
        return 3;
    }

    if (extra_iter > 0 && !resuming) {
        std::cerr << "ERROR: --extra-iter continues a saved run; give --resume too "
                     "(or use --max-iter)\n";
        return 2;
    }

    // ---- Sweep mode ---------------------------------------------------------
    if (sweep_n > 0) {
        if (resuming) {
            std::cerr << "ERROR: --resume continues one case; it cannot be "
                         "combined with --sweep\n";
            return 2;
        }
        SweepSpec spec;
        spec.n_cases = sweep_n;
        spec.seed = sweep_seed;
        spec.write_fields = sweep_fields;
        spec.close_thermal = sweep_thermal;
        try {
            const SweepResult sw = runSweep(p, spec, p.output_dir);
            if (!quiet) {
                std::cout << "\n=== sweep complete ===\n"
                          << "  requested : " << sw.n_requested << "\n"
                          << "  completed : " << sw.n_completed << "\n"
                          << "  converged : " << sw.n_converged << "\n"
                          << "  plausible : " << sw.n_plausible
                          << "   (completed with no plausibility warnings)\n"
                          << "  wall clock: " << sw.wall_clock_s << " s\n"
                          << "  dataset   : " << p.output_dir
                          << "  (cases.csv, cells.csv, manifest.json)\n";
            }
            return (sw.n_completed > 0) ? 0 : 1;
        } catch (const std::exception& e) {
            std::cerr << "ERROR: sweep failed -- " << e.what() << "\n";
            return 1;
        }
    }

    // ---- Resume: exact continuation or warm start ----------------------------
    // The same operating point continues exactly: residual history, relaxation
    // and iteration count carry on.  A changed operating input, or a closure
    // (whose passes are separate runs), warm-starts from the saved fields
    // with convergence tracked afresh.
    std::unique_ptr<Simulation> start;
    bool continue_run = false;
    if (resuming) {
        const std::vector<std::string> changed = changedOperatingKeys(ck.params, p);
        continue_run = changed.empty() && !close_carbon && !close_thermal;
        const int done = static_cast<int>(ck.state.history.size());
        if (continue_run) {
            if (extra_iter > 0) p.max_outer_iter = done + std::min(extra_iter, INT_MAX - done);
            if (p.max_outer_iter <= done) {
                std::cerr << "ERROR: the saved run has already done " << done
                          << " iterations, its limit; continue it with "
                             "--extra-iter <n> or a larger --max-iter\n";
                return 2;
            }
        } else if (extra_iter > 0) {
            p.max_outer_iter = extra_iter;
        }
        try {
            ck.params.validate();
            const Mesh saved_mesh = buildMesh(ck.params);   // another mesh: remapped (warm start)
            start.reset(new Simulation(p, ck.state, continue_run, &saved_mesh));
        } catch (const std::exception& e) {
            std::cerr << "ERROR: cannot continue the saved run -- " << e.what() << "\n";
            return 2;
        }
        ck.state = SimulationState();      // the copy in start is the one used
        if (!quiet) {
            if (continue_run) {
                std::cout << "Continuing the saved run from iteration " << done
                          << " (limit " << p.max_outer_iter << ")\n";
            } else {
                std::cout << "Warm start from the saved run (" << done
                          << " iterations), convergence tracked afresh; ";
                if (changed.empty()) {
                    std::cout << "closure requested";
                } else {
                    std::cout << "changed:";
                    for (std::size_t q = 0; q < changed.size(); ++q)
                        std::cout << (q ? ", " : " ") << changed[q];
                }
                std::cout << "\n";
            }
        }
    }

    // ---- Checkpoints and pausing --------------------------------------------
    const std::string ck_path    = joinPath(p.output_dir, CHECKPOINT_FILE);
    const std::string pause_path = joinPath(p.output_dir, PAUSE_FILE);
    RunControl rc;
    rc.allow_pause = true;
    rc.pause_file = pause_path;
    if (write_checkpoint && checkpoint_every > 0) {
        rc.checkpoint_every = checkpoint_every;
        rc.on_checkpoint = [&ck_path](const Simulation& s) {
            try {
                saveCheckpoint(ck_path, s);
            } catch (const std::exception& e) {
                std::cerr << "WARNING: " << e.what() << "\n";
            }
        };
    }
    // A PAUSE file left over from an earlier run would stop this one at once.
    if (std::remove(pause_path.c_str()) == 0 && !quiet)
        std::cout << "Removed a leftover " << PAUSE_FILE << " file from "
                  << p.output_dir << "\n";
    std::signal(SIGINT, onInterrupt);
#ifdef SIGBREAK
    std::signal(SIGBREAK, onInterrupt);
#endif
    if (!quiet)
        std::cout << "Ctrl+C, or a file named " << PAUSE_FILE << " in "
                  << p.output_dir << ", pauses the run; continue it with --resume "
                  << p.output_dir << "\n";

    // ---- Run ---------------------------------------------------------------
    SimulationResult res;
    try {
        // --close-carbon: raise the coke rate by the measured coke deficit and
        // re-run, until the charge actually supplies the coke this blast and
        // burden consume.  An infeasible charge otherwise solves "fine" with the
        // missing coke manufactured, visible only as a carbon-balance error.
        //
        // With --descent-flux the correction is two-sided: coke still reaching
        // the hearth floor once the raceway and dissolution are satisfied is a
        // surplus, which a real hearth cannot discharge, so the coke rate comes
        // down by it.
        //
        // --close-thermal (round 7): also move the blast rate, so the fuel
        // rate, until the hot metal is at its target temperature -- the way a
        // furnace crew holds the thermal state.  The coke balance is closed
        // at the same time.  See Closure.hpp.
        //
        // Each pass starts from the previous pass's fields, and the last pass
        // is kept and written out, rather than run once more.
        std::unique_ptr<Simulation> simp;
        if (p.production_from_blast) close_carbon = false;   // the coke balance closes inside the solve
        if (close_carbon || close_thermal) {
            ClosureSpec spec;
            spec.thermal = close_thermal;
            spec.carbon = !p.production_from_blast;   // else thermal closure moves the fuel rate
            spec.hm_target_C = (hm_target_C > 0.0)
                             ? hm_target_C : p.hot_metal_target_temperature - 273.15;
            const bool two_sided = p.descent_flux_energy && !p.persist_solid_inventory;
            spec.max_pass = close_thermal ? 8 : (two_sided ? 6 : 4);
            ClosureOutcome oc = closeOperatingPoint(p, spec, quiet ? nullptr : &std::cout,
                                                    start.get(), &rc);
            p = oc.p;
            res = oc.res;
            simp = std::move(oc.sim);
            if (!quiet)
                std::cout << "closure "
                          << (res.paused ? "paused" : (oc.met ? "met its targets"
                                                               : "did NOT meet its targets"))
                          << " after " << oc.passes << " passes: blast "
                          << p.blast_rate_Nm3_min << " Nm3/min, coke "
                          << p.coke_rate_kg_s << " kg/s" << std::endl;
        }
        if (!simp) {
            if (start) simp = std::move(start);
            else       simp.reset(new Simulation(p));
            res = simp->run(rc);
        }
        Simulation& sim = *simp;
        p = sim.params();   // outputs carry the charge the run ended on

        // The final state, whatever ended the run: a paused run continues
        // from it, and a finished one can be taken further or warm-start a
        // neighbouring operating point.
        if (write_checkpoint && !res.failed) {   // never over the last good state
            try {
                saveCheckpoint(ck_path, sim);
            } catch (const std::exception& e) {
                std::cerr << "WARNING: " << e.what() << "\n";
            }
        }

        writeResultsJson(joinPath(p.output_dir, "results.json"), p, res,
                         sim.raceway(), sim.mesh());
        writeHistoryCsv(joinPath(p.output_dir, "history.csv"), res);
        writeProfilesCsv(joinPath(p.output_dir, "profiles.csv"),
                         sim.fields(), sim.mesh(), p);
        writePlotsHtml(joinPath(p.output_dir, "plots.html"), p, res, sim.fields(), sim.mesh());
        if (p.write_csv)
            writeFieldsCsv(joinPath(p.output_dir, "fields.csv"),
                           sim.fields(), sim.mesh());
        if (p.write_vtk)
            writeFieldsVtk(joinPath(p.output_dir, "fields.vtk"),
                           sim.fields(), sim.mesh());

        if (pinn_export) {
            const PdeResiduals pr = computePdeResiduals(
                sim.fields(), sim.mesh(), p, sim.raceway(), sim.gasExit());
            const DimensionlessGroups dg =
                computeDimensionless(sim.fields(), sim.mesh(), p);
            writePinnCellData(joinPath(p.output_dir, "cells.csv"), sim.fields(),
                              sim.mesh(), p, sim.raceway(), pr, dg, 0, true);
            writePinnCaseRow(joinPath(p.output_dir, "cases.csv"), p,
                             sim.raceway(), res, 0, true);
            writePinnManifest(joinPath(p.output_dir, "manifest.json"), p,
                              sim.mesh());
        }

        const std::string report = formatReport(p, res, sim.raceway(), sim.mesh());
        writeReport(joinPath(p.output_dir, "report.txt"), report);
        if (!quiet) std::cout << report;

    } catch (const std::exception& e) {
        std::cerr << "ERROR: simulation failed -- " << e.what() << "\n";
        return 1;
    }

    if (!quiet) {
        std::cout << "Results written to: " << p.output_dir << "\n";
        if (write_checkpoint)
            std::cout << "Checkpoint: " << ck_path << "\n";
        if (res.paused)
            std::cout << "PAUSED after " << res.iterations << " iterations. "
                         "Continue with:  bf2d_run --resume " << p.output_dir << "\n";
    }

    // A non-converged run is reported as such in the exit status so that a
    // batch of cases can be screened without parsing the output; a paused one
    // has its own status.
    if (res.failed) { std::cerr << "ERROR: the solve failed (see the log); the checkpoint was not overwritten\n"; return 1; }
    if (res.paused) return 5;
    return res.converged ? 0 : 4;
}

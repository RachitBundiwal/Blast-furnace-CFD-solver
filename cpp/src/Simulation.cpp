#include "bf2d/Simulation.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <iostream>
#include <stdexcept>

#include "bf2d/Checkpoint.hpp"
#include "bf2d/CohesiveZone.hpp"
#include "bf2d/Kinetics.hpp"
#include "bf2d/LiquidStream.hpp"
#include "bf2d/Logging.hpp"
#include "bf2d/Properties.hpp"
#include "bf2d/SolverEnergy.hpp"
#include "bf2d/SolverMomentum.hpp"
#include "bf2d/SolverSpecies.hpp"
#include "bf2d/Thermo.hpp"

namespace bf2d {

// ---------------------------------------------------------------------------
// Pause requests.  Set from a signal handler (Ctrl+C), read by the outer loop
// at the end of each iteration; a lock-free atomic is safe in both places.
namespace {
std::atomic<bool> g_pause_requested(false);

// True, and the file removed, if the pause file exists.
bool takePauseFile(const std::string& path) {
    if (path.empty()) return false;
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    std::fclose(fp);
    std::remove(path.c_str());
    return true;
}
}  // namespace

void requestPause()      { g_pause_requested.store(true); }
bool pauseRequested()    { return g_pause_requested.load(); }
void clearPauseRequest() { g_pause_requested.store(false); }

void Fields::allocate(int nr, int nz) {
    T_g.resize(nr, nz, 300.0);
    T_s.resize(nr, nz, 300.0);
    T_l.resize(nr, nz, 300.0);
    P.resize(nr, nz, 2.5e5);
    rho_g.resize(nr, nz, 1.0);
    mu_g.resize(nr, nz, 2.0e-5);
    k_g.resize(nr, nz, 0.03);
    cp_g.resize(nr, nz, 1100.0);
    cp_s.resize(nr, nz, 800.0);
    eps.resize(nr, nz, 0.42);
    eps_flow.resize(nr, nz, 0.42);
    lay_phi_o.resize(nr, nz, 0.5);
    lay_eps_o.resize(nr, nz, 0.40);
    lay_eps_c.resize(nr, nz, 0.50);
    lay_d_o.resize(nr, nz, 0.012);
    lay_d_c.resize(nr, nz, 0.032);
    dp_eff.resize(nr, nz, 0.03);
    rho_s_bulk.resize(nr, nz, 1800.0);
    liquid_holdup.resize(nr, nz, 0.0);
    softening.resize(nr, nz, 0.0);
    metallization.resize(nr, nz, 0.0);
    u_s.resize(nr, nz, 1e-4);
    u_liq.resize(nr, nz, 1e-4);
    m_desc.resize(nr, nz, 0.0);
    for (int ph = 0; ph < NSOLID; ++ph) m_desc_ph[ph].resize(nr, nz, 0.0);
    for (int ph = 0; ph < NSOLID; ++ph) m_lat_ph[ph].resize(nr + 1, nz, 0.0);
    u_r.resize(nr + 1, nz, 0.0);
    u_z.resize(nr, nz + 1, 0.0);
    for (int k = 0; k < NGAS; ++k)   x_gas[k].resize(nr, nz, 0.0);
    for (int ph = 0; ph < NSOLID; ++ph) f_solid[ph].resize(nr, nz, 0.0);
    for (int ph = 0; ph < NSOLID; ++ph) c_solid[ph].resize(nr, nz, 0.0);
    c_solid_valid = false;
    for (int r = 0; r < NRXN; ++r)   rate[r].resize(nr, nz, 0.0);
    for (int k = 0; k < NGAS; ++k)   src_gas[k].resize(nr, nz, 0.0);
    for (int ph = 0; ph < NSOLID; ++ph) src_solid[ph].resize(nr, nz, 0.0);
    Q_gas.resize(nr, nz, 0.0);
    Q_solid.resize(nr, nz, 0.0);
    src_mass.resize(nr, nz, 0.0);
    sio_gen.resize(nr, nz, 0.0);
    carbon_sink.resize(nr, nz, 0.0);
    volatile_sink.resize(nr, nz, 0.0);
    in_cz.resize(nr, nz, 0);
    in_dripping.resize(nr, nz, 0);
}

// ===========================================================================
Simulation::Simulation(const Parameters& p) : p_(p) {
    p_.validate();
    mesh_ = buildMesh(p_);

    // First estimate of production, needed because PCI is quoted per tonne of
    // hot metal.  Refined every outer iteration.
    hot_metal_estimate_kg_s_ = p_.ore_rate_kg_s * p_.ore_fe_content_mass / 0.945;

    rw_ = buildRaceway(mesh_, p_, hot_metal_estimate_kg_s_, T_coke_tuyere_);

    f_.allocate(mesh_.nr, mesh_.nz);
    buildGasExitMask();
    initialiseFields();

    omega_energy_   = p_.energy_relaxation;
    omega_species_  = p_.species_relaxation;
    omega_solid_    = p_.solid_relaxation;

    std::map<std::string, double> fl;
    fl["nr"] = mesh_.nr;
    fl["nz"] = mesh_.nz;
    long n_active = 0;
    for (std::size_t k = 0; k < mesh_.active.size(); ++k)
        if (mesh_.active.flat()[k]) ++n_active;
    fl["active_cells"]   = static_cast<double>(n_active);
    fl["working_volume_m3"] = p_.workingVolume_m3();
    fl["mesh_volume_m3"] = mesh_.activeVolume();
    fl["tuyere_faces"]   = static_cast<double>(rw_.face_indices.size());
    fl["v_tuyere_m_s"]   = rw_.v_tuyere;
    fl["blast_kg_s"]     = rw_.total_blast_kg_s;
    fl["raft_C"]         = rw_.T_flame - 273.15;
    fl["raceway_depth_m"]= rw_.depth;
    Logger::instance().info("simulation_initialised", fl);
}

// ---------------------------------------------------------------------------
Simulation::Simulation(const Parameters& p, const Simulation& warm)
    : Simulation(p) {
    if (warm.mesh_.nr != mesh_.nr || warm.mesh_.nz != mesh_.nz) return;
    for (std::size_t k = 0; k < mesh_.active.size(); ++k)
        if (warm.mesh_.active.flat()[k] != mesh_.active.flat()[k]) return;
    f_ = warm.f_;
    T_coke_tuyere_ = warm.T_coke_tuyere_;
    hot_metal_estimate_kg_s_ = warm.hot_metal_estimate_kg_s_;
    hm_carbon_frac_ = warm.hm_carbon_frac_;
    comb_applied_ = warm.comb_applied_;
    rw_ = buildRaceway(mesh_, p_, hot_metal_estimate_kg_s_, T_coke_tuyere_);
}

// ---------------------------------------------------------------------------
Simulation::Simulation(const Parameters& p, const SimulationState& s,
                       bool continue_run, const Mesh* saved_mesh)
    : Simulation(p) {
    bool same = s.nr == mesh_.nr && s.nz == mesh_.nz
             && s.active.size() == mesh_.active.size()
             && s.fields.T_g.nr() == mesh_.nr && s.fields.T_g.nz() == mesh_.nz;
    for (std::size_t k = 0; same && k < mesh_.active.size(); ++k)
        if (s.active.flat()[k] != mesh_.active.flat()[k]) same = false;
    if (!same && saved_mesh && !continue_run && saved_mesh->nr == s.nr && saved_mesh->nz == s.nz) {
        remapFields(s.fields, *saved_mesh, mesh_, f_);   // warm start on another mesh
        hot_metal_estimate_kg_s_ = s.hot_metal_estimate_kg_s; T_coke_tuyere_ = s.T_coke_tuyere; hm_carbon_frac_ = s.hm_carbon_frac;
        rw_ = buildRaceway(mesh_, p_, hot_metal_estimate_kg_s_, T_coke_tuyere_);
        computeSolidDescent(f_, mesh_, p_, rw_);   // the flows, which scale with the cells
        return;
    }
    if (!same)
        throw std::runtime_error(
            "the saved state belongs to a different mesh or furnace profile ("
            + std::to_string(s.nr) + " x " + std::to_string(s.nz)
            + " cells saved, " + std::to_string(mesh_.nr) + " x "
            + std::to_string(mesh_.nz) + " here); a state can only be "
              "continued on the mesh and furnace lines it was computed on");

    f_ = s.fields;
    hot_metal_estimate_kg_s_ = s.hot_metal_estimate_kg_s;
    T_coke_tuyere_ = s.T_coke_tuyere;
    wall_loss_W_ = s.wall_loss_W;
    comb_applied_ = s.comb_applied;
    hm_carbon_frac_ = s.hm_carbon_frac;
    if (continue_run) {
        history_ = s.history;
        omega_energy_   = s.omega_energy;
        omega_species_  = s.omega_species;
        omega_solid_    = s.omega_solid;
        comb_T_num_ = s.comb_T_num;
        comb_T_den_ = s.comb_T_den;
        last_rescale_ = s.last_rescale;
        wall_clock_s_ = s.wall_clock_s;
    }
    // The raceway as the loop left it: its geometry follows from p, and its
    // flame and bosh gas from the production estimate and the coke
    // temperature, exactly as step 9 of the loop last set them.
    rw_ = buildRaceway(mesh_, p_, hot_metal_estimate_kg_s_, T_coke_tuyere_);
}

// ---------------------------------------------------------------------------
SimulationState Simulation::exportState() const {
    SimulationState s;
    s.nr = mesh_.nr;
    s.nz = mesh_.nz;
    s.active = mesh_.active;
    s.fields = f_;
    s.history = history_;
    s.omega_energy   = omega_energy_;
    s.omega_species  = omega_species_;
    s.omega_solid    = omega_solid_;
    s.hot_metal_estimate_kg_s = hot_metal_estimate_kg_s_;
    s.wall_loss_W   = wall_loss_W_;
    s.T_coke_tuyere = T_coke_tuyere_;
    s.comb_T_num = comb_T_num_;
    s.comb_T_den = comb_T_den_;
    s.comb_applied = comb_applied_;
    s.wall_clock_s = wall_clock_s_;
    s.hm_carbon_frac = hm_carbon_frac_;
    s.last_rescale = last_rescale_;
    return s;
}

// ---------------------------------------------------------------------------
void Simulation::buildGasExitMask() {
    gas_exit_.resize(mesh_.nr, mesh_.nz, 0);
    const int j = mesh_.nz - 1;
    for (int i = 0; i < mesh_.nr; ++i) {
        if (!mesh_.active(i, j)) continue;
        const double r = mesh_.r_c[i];
        if (r >= p_.gas_exit_r_min && r <= p_.gas_exit_r_max)
            gas_exit_(i, j) = 1;
    }
    if (std::count(gas_exit_.flat().begin(), gas_exit_.flat().end(), 1) == 0)
        throw ParameterValidationError("no throat cell lies between gas_exit_r_min and gas_exit_r_max");
}

// ---------------------------------------------------------------------------
void Simulation::initialiseFields() {
    // A new initial condition invalidates any transported inventory; the
    // first solid solve rebuilds it from the fractions set below.
    f_.c_solid_valid = false;

    const int nr = mesh_.nr, nz = mesh_.nz;
    const double z_top = mesh_.z_c[nz - 1];

    // Temperature: the classic three-zone blast-furnace profile.
    //
    // This is not cosmetic.  A blast furnace is genuinely bistable: the same
    // charge and blast admit both a working hot state and a "chilled" state in
    // which the burden never reaches reduction temperature, the chemistry stops
    // generating gas, the bosh gas volume collapses and the weakened flow can
    // no longer carry heat up the shaft.  Chilling is a real and feared
    // operating failure, not a numerical artefact -- and a solver started from
    // a cold field will find that second solution and sit in it.
    //
    // The decisive quantity is the ratio of heat-capacity flow rates.  Counter-
    // current exchange only heats the burden if W_gas > W_solid, and the gas
    // only reaches that once reduction and solution loss have added their own
    // volume to the blast.  Below the threshold the furnace cannot bootstrap.
    //
    // So the field is seeded with the profile a working furnace actually holds:
    // a steep preheating zone at the top, a thermal reserve plateau near 950 C
    // through the middle third where gas and solid run within a few tens of
    // kelvin of each other, and the bosh climb to tapping temperature.  The
    // earlier exponential decay put mid-height gas at 408 C, well inside the
    // chilled basin.
    {
        // Control points in normalised height s (0 at the tuyeres, 1 at the
        // stockline), given as (s, T_gas, T_solid) in kelvin.
        const double T_res_g = 1250.0;   // thermal reserve, gas
        const double T_res_s = 1200.0;   // thermal reserve, solid
        const double sp[5]   = {0.00, 0.12, 0.35, 0.68, 1.00};
        const double Tg_p[5] = {rw_.T_flame, 1750.0, T_res_g, T_res_g, 430.0};
        const double Ts_p[5] = {0.93 * rw_.T_flame, 1700.0, T_res_s, T_res_s,
                                p_.burden_inlet_temperature};

        for (int j = 0; j < nz; ++j) {
            const double s = clampd(mesh_.z_c[j] / std::max(z_top, 1.0), 0.0, 1.0);
            int k = 0;
            while (k < 3 && s > sp[k + 1]) ++k;
            const double w = (s - sp[k]) / std::max(sp[k + 1] - sp[k], 1e-9);
            const double Tg = Tg_p[k] + w * (Tg_p[k + 1] - Tg_p[k]);
            const double Ts = Ts_p[k] + w * (Ts_p[k + 1] - Ts_p[k]);
            for (int i = 0; i < nr; ++i) {
                f_.T_g(i, j) = clampd(Tg, 320.0, rw_.T_flame);
                f_.T_s(i, j) = clampd(Ts, p_.burden_inlet_temperature, 2200.0);
            }
        }
    }

    f_.T_l = f_.T_s;

    // Pressure: top pressure plus an estimated shaft drop, linear in height.
    for (int j = 0; j < nz; ++j) {
        const double s = clampd(mesh_.z_c[j] / std::max(z_top, 1.0), 0.0, 1.0);
        for (int i = 0; i < nr; ++i)
            f_.P(i, j) = p_.top_pressure + 1.2e5 * (1.0 - s);
    }
    for (int i = 0; i < nr; ++i)
        if (gas_exit_(i, nz - 1)) f_.P(i, nz - 1) = p_.top_pressure;

    // Gas composition: bosh gas at the bottom relaxing towards a typical top
    // gas at the throat.
    for (int j = 0; j < nz; ++j) {
        const double s = clampd(mesh_.z_c[j] / std::max(z_top, 1.0), 0.0, 1.0);
        double x[NGAS];
        for (int k = 0; k < NGAS; ++k) x[k] = 0.0;
        // Seeded consistently with the temperature profile: the shaft gas is
        // already part-way converted, so CO2 is present from low down.  Seeding
        // a nearly CO2-free shaft would stall the reduction that has to supply
        // the extra gas volume the thermal balance depends on.
        x[N2]  = rw_.x_bosh[N2]  * (1.0 - s) + 0.50 * s;
        x[CO]  = rw_.x_bosh[CO]  * (1.0 - s) + 0.23 * s;
        x[CO2] = 0.04 * (1.0 - s) + 0.21 * s;
        x[H2]  = rw_.x_bosh[H2]  * (1.0 - s) + 0.035 * s;
        x[H2O] = 0.005 * (1.0 - s) + 0.025 * s;
        x[O2]  = 1.0e-6;
        props::normalizeMoleFractions(x, NGAS_TRANSPORT);
        for (int i = 0; i < nr; ++i)
            for (int k = 0; k < NGAS_TRANSPORT; ++k) f_.x_gas[k](i, j) = x[k];
    }

    // Solid composition: the charging composition everywhere, resolved radially,
    // progressively reduced towards the bottom so the initial guess already has
    // the right topology.
    const double R_top = mesh_.r_wall[nz - 1];
    for (int j = 0; j < nz; ++j) {
        const double s = clampd(mesh_.z_c[j] / std::max(z_top, 1.0), 0.0, 1.0);
        // Reduction is essentially finished by the time the burden reaches
        // the cohesive zone, roughly a fifth of the way up, not merely at
        // the tuyeres.
        const double progress = clampd(std::pow(1.0 - s, 1.5) * 1.35, 0.0, 1.0);
        for (int i = 0; i < nr; ++i) {
            const double rr = (R_top > 1e-9) ? mesh_.r_c[i] / R_top : 0.0;
            std::array<double, NSOLID> fin = burdenInletCompositionAt(p_, rr);

            // Shift iron down the reduction chain in proportion to depth, to
            // the degree a WORKING furnace achieves: essentially complete
            // metallization by the time the burden reaches the cohesive zone.
            //
            // Seeding a half-reduced bottom is not neutral.  Unreduced burden
            // is dense and oxygen-rich, so it descends slowly, carries more
            // thermal mass and keeps generating the CO2 that oxidises the gas;
            // the shaft gas then sits above the wustite equilibrium and cannot
            // finish the reduction, which is self-sustaining.  Starting from the
            // reduction profile of a working furnace lets the solver relax
            // around the operating state rather than having to find it.
            const double n_hem = fin[Fe2O3] / MW_SOLID[Fe2O3];
            const double Fe_from_hem = 2.0 * n_hem;
            const double moved = Fe_from_hem * progress;
            fin[Fe2O3] = std::max(fin[Fe2O3]
                       - moved * 0.5 * MW_SOLID[Fe2O3], 0.0);
            fin[Fe_met] += moved * MW_SOLID[Fe_met] * 0.90;
            fin[FeO]    += moved * MW_SOLID[FeO] * 0.07;
            fin[Fe3O4]  += moved / 3.0 * MW_SOLID[Fe3O4] * 0.03;

            double tot = 0.0;
            for (int ph = 0; ph < NSOLID; ++ph) tot += fin[ph];
            for (int ph = 0; ph < NSOLID; ++ph)
                f_.f_solid[ph](i, j) = fin[ph] / std::max(tot, 1e-9);
        }
    }

    // Voidage: the granular value, opened up inside the raceway cavity.
    for (int j = 0; j < nz; ++j)
        for (int i = 0; i < nr; ++i) {
            double e = p_.void_fraction;
            if (rw_.cavity(i, j))
                e = clampd(p_.void_fraction
                         + (0.97 - p_.void_fraction) * rw_.cavity_fraction(i, j),
                           p_.void_fraction, 0.97);
            if (mesh_.is_deadman(i, j)) e = p_.deadman_voidage;
            f_.eps(i, j) = e;
            f_.eps_flow(i, j) = e;
            f_.dp_eff(i, j) = 0.5 * (p_.coke_diameter + p_.ore_diameter);
        }

    updateProperties();

    // Initial axial velocity: the value that carries the blast through the
    // mid-shaft cross-section.  A stagnant start can leave the Darcy solve at a
    // fixed point with zero flow.
    {
        const int jm = nz / 2;
        double A = 0.0, rho_sum = 0.0; int n = 0;
        for (int i = 0; i < nr; ++i) {
            if (!mesh_.active(i, jm)) continue;
            A += mesh_.area_z(i, jm);
            rho_sum += f_.rho_g(i, jm);
            ++n;
        }
        const double rho_avg = (n > 0) ? rho_sum / n : 1.0;
        const double u0 = rw_.total_blast_kg_s / std::max(rho_avg * A, 1.0);
        for (int j = 0; j <= nz; ++j)
            for (int i = 0; i < nr; ++i) {
                const int jc = std::min(j, nz - 1);
                if (mesh_.active(i, jc)) f_.u_z(i, j) = u0;
            }
        for (int i = 0; i < nr; ++i) f_.u_z(i, 0) = 0.0;
    }

    computeSolidDescent(f_, mesh_, p_, rw_);
}

// ---------------------------------------------------------------------------
void Simulation::updateProperties(bool bulk_only) {
    const int nr = mesh_.nr, nz = mesh_.nz;
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nr; ++i) {
            if (bulk_only) {   // only the voidage changed since the full update
                std::array<double, NSOLID> fs;
                for (int ph = 0; ph < NSOLID; ++ph) fs[ph] = std::max(f_.f_solid[ph](i, j), 0.0);
                f_.rho_s_bulk(i, j) = props::bedBulkDensity(fs.data(), f_.eps(i, j), p_.ore_particle_porosity);
                continue;
            }
            double x[NGAS];
            for (int k = 0; k < NGAS_TRANSPORT; ++k)
                x[k] = std::max(f_.x_gas[k](i, j), 0.0);
            for (int k = NGAS_TRANSPORT; k < NGAS; ++k) x[k] = 0.0;
            props::normalizeMoleFractions(x, NGAS_TRANSPORT);

            const double Tg = f_.T_g(i, j);
            f_.rho_g(i, j) = props::gasDensity(f_.P(i, j), Tg, x);
            f_.mu_g(i, j)  = props::gasViscosity(x, Tg);
            f_.k_g(i, j)   = props::gasConductivity(x, Tg);
            f_.cp_g(i, j)  = thermo::mixCpMass(x, Tg);

            std::array<double, NSOLID> fs;
            for (int ph = 0; ph < NSOLID; ++ph)
                fs[ph] = std::max(f_.f_solid[ph](i, j), 0.0);
            f_.cp_s(i, j) = thermo::solidCpMass(fs.data(), f_.T_s(i, j));
            f_.rho_s_bulk(i, j) = props::bedBulkDensity(fs.data(), f_.eps(i, j),
                                                  p_.ore_particle_porosity);

            const ReductionState rs = reductionState(fs);
            f_.metallization(i, j) = rs.metallization;
        }
    }
}

// ---------------------------------------------------------------------------
void Simulation::updateCohesiveZone() {
    const int nr = mesh_.nr, nz = mesh_.nz;
    // Bounded update: the bed permeability must not be allowed to collapse in a
    // single iteration, or the pressure solve oscillates.
    const double blend = 0.30;

    #pragma omp parallel for schedule(static)
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nr; ++i) {
            if (!mesh_.active(i, j)) continue;

            std::array<double, NSOLID> fs;
            for (int ph = 0; ph < NSOLID; ++ph)
                fs[ph] = std::max(f_.f_solid[ph](i, j), 0.0);

            const double dp_base = props::sauterDiameter(fs.data(),
                                                         p_.coke_diameter,
                                                         p_.ore_diameter);
            const CohesiveResult cz = evaluateCohesiveZone(
                f_.T_s(i, j), fs, p_.void_fraction, dp_base,
                f_.metallization(i, j), p_);

            double eps_target = cz.eps_eff;
            double dp_target  = cz.dp_eff;
            double hl_target  = cz.liquid_holdup;

            // The raceway cavity is a void, not a bed: no drag, no hold-up.
            if (rw_.cavity(i, j)) {
                const double w = rw_.cavity_fraction(i, j);
                eps_target = clampd(eps_target + (0.97 - eps_target) * w,
                                    eps_target, 0.97);
                dp_target  = std::max(dp_target, p_.coke_diameter * (1.0 + 3.0 * w));
                hl_target  = 0.0;
            }
            if (mesh_.is_deadman(i, j))
                eps_target = std::min(eps_target, p_.deadman_voidage);

            double eps_flow_target = cz.eps_flow;
            if (rw_.cavity(i, j)) eps_flow_target = eps_target;
            if (mesh_.is_deadman(i, j))
                eps_flow_target = std::min(eps_flow_target, p_.deadman_voidage);

            f_.eps(i, j)    = (1.0 - blend) * f_.eps(i, j)    + blend * eps_target;
            f_.eps_flow(i, j) = (1.0 - blend) * f_.eps_flow(i, j)
                              + blend * eps_flow_target;
            f_.dp_eff(i, j) = (1.0 - blend) * f_.dp_eff(i, j) + blend * dp_target;
            f_.liquid_holdup(i, j) =
                (1.0 - blend) * f_.liquid_holdup(i, j) + blend * hl_target;

            f_.softening(i, j)   = cz.softening_degree;
            f_.in_cz(i, j)       = cz.in_cz ? 1 : 0;
            f_.in_dripping(i, j) = cz.in_dripping ? 1 : 0;

            // ---- Layered burden: the two layers the gas crosses ----------
            {
                const double sig = clampd(cz.softening_degree, 0.0, 1.0);
                // Coke shrinks between the reserve zone and the tuyeres.
                const double s_deg = clampd((f_.T_s(i, j) - 1273.15) / 500.0, 0.0, 1.0);
                const double d_c = p_.coke_shape_factor * p_.coke_diameter
                                 * (1.0 - (1.0 - p_.coke_size_at_tuyere) * s_deg);
                // Softened ore coalesces and its flow channels narrow, as in
                // the cohesive-zone particle size.
                const double d_o = std::max(p_.ore_shape_factor * p_.ore_diameter
                                            * p_.ore_size_harmonic_ratio
                                            * (1.0 - 0.60 * sig), 3.0e-3);
                const double e_o = (1.0 - sig) * p_.ore_layer_voidage + sig * p_.cz_porosity_min;
                double e_c = p_.coke_layer_voidage;
                // Share of the bed height in ore layers: bulk volumes, each
                // phase at its particle density and its layer's voidage.
                double vs_o = 0.0, vs_c = 0.0;   // particle volumes
                {
                    const double php = clampd(p_.ore_particle_porosity, 0.0, 0.6);
                    for (int ph = 0; ph < NSOLID; ++ph) {
                        const double rho = IS_POROUS_PARTICLE[ph]
                                         ? RHO_TRUE_SOLID[ph] * (1.0 - php)
                                         : RHO_TRUE_SOLID[ph];
                        if (ph == C_coke) vs_c += fs[ph] / rho;
                        else              vs_o += fs[ph] / rho;
                    }
                }
                const double v_o = vs_o / std::max(1.0 - p_.ore_layer_voidage, 0.05);
                const double v_c = vs_c / std::max(1.0 - p_.coke_layer_voidage, 0.05);
                // Molten ore drains away: below the cohesive zone only the
                // coke bed is left, its voidage cut by the residual fines
                // and slag on it (as in the cohesive-zone model).
                double phi_o = (v_o + v_c > 1e-12) ? v_o / (v_o + v_c) : 0.0;
                phi_o *= (1.0 - drainingShare(sig));
                if (cz.in_dripping) {
                    const double phi_cv = (vs_o + vs_c > 1e-12) ? vs_c / (vs_o + vs_c) : 1.0;
                    phi_o = 0.0;
                    e_c = clampd(0.45 - 0.10 * (1.0 - phi_cv), 0.25, 0.55);
                }
                if (mesh_.is_deadman(i, j)) {
                    // Stagnant slag and coke fines fill part of the deadman's
                    // voids: dissections find it far less permeable than the
                    // active coke around it, and little gas crosses it.
                    phi_o = 0.0;
                    e_c = std::max(std::min(e_c, p_.deadman_voidage)
                                   - p_.deadman_static_holdup, 0.08);
                }
                double d_cc = d_c;
                if (rw_.cavity(i, j)) {
                    const double w = rw_.cavity_fraction(i, j);
                    phi_o = 0.0;
                    e_c = clampd(e_c + (0.97 - e_c) * w, e_c, 0.97);
                    d_cc = std::max(d_c, p_.coke_diameter * (1.0 + 3.0 * w));
                }
                f_.lay_phi_o(i, j) = (1.0 - blend) * f_.lay_phi_o(i, j) + blend * phi_o;
                f_.lay_eps_o(i, j) = (1.0 - blend) * f_.lay_eps_o(i, j) + blend * e_o;
                f_.lay_eps_c(i, j) = (1.0 - blend) * f_.lay_eps_c(i, j) + blend * e_c;
                f_.lay_d_o(i, j)   = (1.0 - blend) * f_.lay_d_o(i, j)   + blend * d_o;
                f_.lay_d_c(i, j)   = (1.0 - blend) * f_.lay_d_c(i, j)   + blend * d_cc;
            }
        }
    }
}

// ---------------------------------------------------------------------------
void Simulation::updateKinetics() {
    comb_T_num_ = 0.0;
    comb_T_den_ = 0.0;
    HearthSinkStats hstats;
    const int nr = mesh_.nr, nz = mesh_.nz;
    const double slag_B2 = p_.chargeBasicityB2();

    for (int r = 0; r < NRXN; ++r)   f_.rate[r].fill(0.0);
    for (int k = 0; k < NGAS; ++k)   f_.src_gas[k].fill(0.0);
    for (int ph = 0; ph < NSOLID; ++ph) f_.src_solid[ph].fill(0.0);
    f_.Q_gas.fill(0.0);
    f_.Q_solid.fill(0.0);
    f_.src_mass.fill(0.0);
    f_.sio_gen.fill(0.0);
    f_.carbon_sink.fill(0.0);
    f_.volatile_sink.fill(0.0);

    // ---- Carbon sinks in the hearth region --------------------------------
    //
    // Two ways coke leaves the bed, neither of which is a cell reaction:
    //
    //  1. Combustion at the tuyeres.  The oxygen is already spent by the time
    //     the gas crosses into the domain (the inlet carries bosh-gas
    //     composition), so the carbon that made that CO has to be removed here
    //     or it leaves the bottom as coke that was in fact burnt hours ago.
    //
    //  2. Dissolution into the hot metal.  Every tonne of iron leaves carrying
    //     about 4.7% carbon, and that carbon comes from the coke it drains
    //     past.  This is a real consumption path of order 50 kg/tHM and it was
    //     absent entirely.
    //
    // Both are spread over the whole hearth band rather than only the raceway
    // cavity.  In an axisymmetric model the cavity is a thin annulus near the
    // wall, so coke descending the centre would otherwise have no consumption
    // path at all and would drain out of the bottom untouched -- which is what
    // put 128 kg/tHM of surplus coke in the balance.  Real furnaces consume
    // their deadman coke too; it simply takes days rather than hours, and the
    // steady state is the same.
    // Weighted by the coke actually present, not spread evenly.  A uniform
    // sink asks coke-poor cells to give up carbon they do not have, so the
    // per-cell availability limiter clips it there and the total removed falls
    // short of the raceway demand -- leaving surplus coke in the balance that
    // looks like a modelling error but is really a distribution error.
    const double z_hearth_top = p_.tuyere_elevation + std::max(rw_.height, 1.0);

    // With a carried inventory, the coke a cell can give up is what it holds,
    // capped at what physically packs; otherwise the fraction stands in for it.
    // Coke inventory is carried in either persistent mode; the other phases
    // only when everything is.
    const bool use_inv_all = p_.persist_solid_inventory && f_.c_solid_valid;
    const bool use_inv = (p_.persist_solid_inventory || p_.persist_coke_inventory)
                       && f_.c_solid_valid;
    auto cokeAmount = [&](int i, int j) {
        const double packed = std::max(f_.f_solid[C_coke](i, j), 0.0)
                            * f_.rho_s_bulk(i, j);
        return use_inv ? std::min(packed, std::max(f_.c_solid[C_coke](i, j), 0.0))
                       : packed;
    };

    // Descent-flux mode: the solid flow arriving in each cell from above, from
    // the previous descent, routed exactly as the descent routes it (along the
    // wall's streamtubes, then around the deadman).  It bounds both the
    // kinetics and the hearth sink, so that nothing consumes material the
    // flow did not bring.
    const bool flow_bound = p_.descent_flux_energy && !p_.persist_solid_inventory;
    std::vector<std::array<double, NSOLID> > m_in(nr * nz);
    bool have_flow = false;
    if (flow_bound) {
        double tot = 0.0;
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) tot += f_.m_desc(i, j);
        have_flow = tot > 0.0;
        if (have_flow) {
            const std::vector<std::array<double, NSOLID> > charge = columnCharge(mesh_, p_);
            for (int j = nz - 1; j >= 0; --j)
                for (int i = 0; i < nr; ++i) {
                    if (!mesh_.active(i, j)) continue;
                    // From above, plus burden deflected in from the west, less
                    // burden deflected on out to the east (around the deadman).
                    std::array<double, NSOLID> in = arrivingFromAbove(f_, mesh_, charge, i, j);
                    for (int ph = 0; ph < NSOLID; ++ph)
                        in[ph] = std::max(in[ph] + f_.m_lat_ph[ph](i, j)
                                          - f_.m_lat_ph[ph](i + 1, j), 0.0);
                    m_in[i + nr * j] = in;
                }
        }
    }

    double sink_weight = 0.0;
    for (int j = 0; j < nz; ++j) {
        if (mesh_.z_c[j] > z_hearth_top) continue;
        for (int i = 0; i < nr; ++i)
            if (mesh_.active(i, j))
                sink_weight += mesh_.vol(i, j)
                             * (use_inv ? cokeAmount(i, j)
                                        : std::max(f_.f_solid[C_coke](i, j), 0.0));
    }

    // Structured hearth: where combustion may draw coke from.  The raceway
    // CAVITY, which the coke falls into and burns at -- not every cell of the
    // raceway band: spread over the band, each row of an outer column gave up
    // a share of its coke and the compounded loss stripped the bed below the
    // tuyeres bare, so FeO dripping through had no coke left to react with.
    // Plus the topmost deadman cell of each column: the coke that in a real
    // furnace flows around the stagnant deadman into the raceway, which an
    // axial-only descent cannot route.  Dissolution keeps the whole-hearth
    // weighting above.
    const bool hs = p_.hearth_structure;
    // Feed tiers, in the order the raceway draws on them:
    //   1. the hearth FLOOR.  A real hearth floor is closed to coke: whatever
    //      reaches the bottom is deadman coke, and at a steady state it can
    //      only leave by burning in the raceway (or dissolving).  Letting it
    //      out of the floor discharged 5-7 kg/s of coke at 1500-2000 C -- a
    //      heat sink of up to 35 MW no furnace has -- while the raceway, fed
    //      from elsewhere, went short of the same coke.
    //   2. the raceway cavity, from the coke descending onto it;
    //   3. the topmost deadman cell of each column -- coke flowing around the
    //      stagnant deadman into the raceway, which an axial-only descent
    //      cannot route.
    // Each tier gives in proportion to the coke FLOWING INTO its cells (from
    // the previous descent), never to the coke they hold.  Demand no tier can
    // meet is a real coke deficit; coke beyond the whole demand that still
    // reaches the floor is a real surplus -- the charge then carries more coke
    // than this blast can burn.
    auto feedTier = [&](int i, int j) {
        if (!mesh_.active(i, j)) return 0;
        if (mesh_.floor_out(i, j)) return 1;
        if (mesh_.is_deadman(i, j))
            return (j + 1 < nz && mesh_.is_deadman(i, j + 1)) ? 0 : 3;
        return rw_.cavity(i, j) != 0 ? 2 : 0;
    };
    auto combustionFeed = [&](int i, int j) { return feedTier(i, j) > 0; };
    auto cokeArriving = [&](int i, int j) {
        if (have_flow) return std::max(m_in[i + nr * j][C_coke], 0.0);
        if (j + 1 < nz && mesh_.active(i, j + 1))
            return std::max(f_.m_desc_ph[C_coke](i, j + 1), 0.0);
        return 0.0;
    };
    Array2D comb_give(nr, nz, 0.0);          // combustion share, kg/s per cell
    Array2D diss_give(nr, nz, -1.0);         // floor dissolution override, kg/s (<0: none)
    double comb_weight = 0.0;                // coke arriving at all feed cells
    double tier_S[4] = {0.0, 0.0, 0.0, 0.0}, tier_f[4] = {0.0, 0.0, 0.0, 0.0};
    // Drawn in the order 3 (deadman top), 2 (cavity), 1 (floor).  The
    // deadman top passes central coke around the deadman to the raceway but
    // keeps back, column by column, exactly what that deadman column consumes
    // itself (dissolution, direct reduction), measured at the previous
    // iteration -- so the deadman is renewed as fast as it is used, no
    // faster.  Drawing on the floor FIRST instead pulled every central
    // column's coke straight down through the deadman to be burnt at the
    // floor: a conveyor belt of cold shaft coke that held the deadman at
    // 500-700 C.  The floor now takes only what neither of the others could
    // use, which is what closes it.
    if (comb_applied_.nr() != nr || comb_applied_.nz() != nz)
        comb_applied_.resize(nr, nz, 0.0);
    std::vector<double> need(nr, 0.0);
    if (hs) {
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) {
                if (!mesh_.active(i, j) || !mesh_.is_deadman(i, j)) continue;
                if (feedTier(i, j) == 3) continue;          // the top itself
                need[i] += std::max(-f_.src_solid[C_coke](i, j)
                                    - comb_applied_(i, j), 0.0) * mesh_.vol(i, j);
            }
        auto supply = [&](int i, int j) {
            const double a = cokeArriving(i, j);
            return feedTier(i, j) == 3 ? std::max(a - need[i], 0.0) : a;
        };
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) {
                const int t = feedTier(i, j);
                if (t > 0) tier_S[t] += supply(i, j);
            }
        double left = rw_.carbon_burnt_kg_s;
        const int order[3] = {3, 2, 1};
        for (int q = 0; q < 3; ++q) {
            const int t = order[q];
            const double take = std::min(left, tier_S[t]);
            tier_f[t] = (tier_S[t] > 1e-12) ? take / tier_S[t] : 0.0;
            left -= take;
            comb_weight += tier_S[t];
        }
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) {
                const int t = feedTier(i, j);
                if (t > 0) comb_give(i, j) = tier_f[t] * supply(i, j);
            }
    }
    comb_applied_.fill(0.0);    // read above; rewritten by this iteration's sink

    // ---- Burden volatiles --------------------------------------------------
    //
    // Two loads that are charged with the burden and released on the way down,
    // each in its own temperature band, each taking heat with it:
    //
    //   moisture   H2O(l) -> H2O(g)        +2.45 MJ/kg, driven off 370-500 K
    //   calcination CaCO3 -> CaO + CO2     +178 kJ/mol, 1050-1250 K
    //
    // Calcination in particular sits squarely in the middle of the shaft, right
    // where the thermal reserve zone forms, so leaving it out does not merely
    // lose heat -- it loses heat from the one place the furnace is least able
    // to spare it.
    const double moisture_kg_s = p_.ore_rate_kg_s * p_.ore_moisture_fraction;
    const double calcine_kg_s  = p_.flux_rate_kg_s * p_.flux_co2_fraction;

    const double T_DRY_LO = 370.0, T_DRY_HI = 500.0;
    const double T_CAL_LO = 1050.0, T_CAL_HI = 1250.0;

    // Distribute each over the cells whose solid temperature lies in its band,
    // weighted by volume, so the integral is exactly the charged amount.
    double w_dry = 0.0, w_cal = 0.0;
    for (int j = 0; j < nz; ++j) {
        for (int i = 0; i < nr; ++i) {
            if (!mesh_.active(i, j)) continue;
            const double Ts = f_.T_s(i, j);
            if (Ts > T_DRY_LO && Ts < T_DRY_HI) w_dry += mesh_.vol(i, j);
            if (Ts > T_CAL_LO && Ts < T_CAL_HI) w_cal += mesh_.vol(i, j);
        }
    }
    const double dry_density = (w_dry > 1e-9) ? moisture_kg_s / w_dry : 0.0;
    const double cal_density = (w_cal > 1e-9) ? calcine_kg_s  / w_cal : 0.0;

    const double carbon_dissolved_kg_s = hot_metal_estimate_kg_s_ * hm_carbon_frac_;
    const double carbon_sink_total =
        rw_.carbon_burnt_kg_s + carbon_dissolved_kg_s;
    double carbon_sink_per_weight =
        (sink_weight > 1e-9) ? carbon_sink_total / sink_weight : 0.0;
    // Structured hearth: two separately weighted sinks.
    const double diss_per_weight = (hs && sink_weight > 1e-9)
        ? carbon_dissolved_kg_s / sink_weight : 0.0;
    if (hs) carbon_sink_per_weight = diss_per_weight
                                   + (rw_.carbon_burnt_kg_s > 0.0 ? 1.0 : 0.0);
    // With the descent flows, dissolution is shared out by the coke FLOWING
    // through each hearth cell too: weighted by the rebuilt inventory it asked
    // coke-free cells for carbon the flow did not bring, so the flow bound cut
    // it to 0.95 kg/s against the 2.3 the metal takes up.
    double diss_frac = 0.0;
    if (hs && have_flow) {
        double s_flow = 0.0;
        for (int j = 0; j < nz; ++j) {
            if (mesh_.z_c[j] > z_hearth_top) continue;
            for (int i = 0; i < nr; ++i)
                if (mesh_.active(i, j)) s_flow += std::max(m_in[i + nr * j][C_coke], 0.0);
        }
        diss_frac = (s_flow > 1e-12) ? std::min(carbon_dissolved_kg_s / s_flow, 1.0) : 0.0;
    }
    if (hs && std::getenv("BF2D_HEARTH_DEBUG"))
        std::fprintf(stderr, "HEARTH feed: raceway C demand %.3f kg/s; coke arriving floor %.3f (f %.3f)  cavity %.3f (f %.3f)  deadman top %.3f (f %.3f); total %.3f kg/s\n",
                     rw_.carbon_burnt_kg_s, tier_S[1], tier_f[1], tier_S[2], tier_f[2],
                     tier_S[3], tier_f[3], comb_weight);

    // Descent-flux mode: the solid sources are computed in ONE top-down sweep,
    // the same one the descent makes, carrying each column's flow down from
    // the stockline.  Every cell's reactions and sinks see the flow that
    // actually arrives in it in this sweep -- after the same deflection around
    // the deadman the descent applies -- and pass what they leave straight on
    // to the cell below.  Bounding each cell by the flow of the PREVIOUS
    // descent instead let every cell ask for all of an old, larger flow: the
    // asks summed to more FeO than the furnace was charged, the descent had
    // to scale the lower cells to nothing, and the gas kept everything asked.
    const bool sweep = have_flow;
    std::vector<std::array<double, NSOLID> > sw;
    if (sweep) sw = columnCharge(mesh_, p_);

    // In the sweep, each column carries its own carbonate CO2 and moisture --
    // as fixed shares of the gangue it is charged with -- and releases them
    // as ITS burden heats through the drying and calcination bands.  Spread
    // over every cell in the temperature band by volume instead, much of the
    // calcination fell in the coke-rich centre and the deadman, where little
    // flux-bearing gangue flows: the gas received CO2 the bed could not give,
    // the mass stayed in the slag, and the energy balance lost ~488 kJ per mole
    // so released -- about 20 MW, the whole of a -7 % energy error at the
    // reference case (it closed to +0.15 % with the flux charged CO2-free).
    std::vector<double> rem_co2, rem_h2o, done_cal, done_dry;
    if (sweep) {
        double g_tot = 0.0;
        for (int i = 0; i < nr; ++i) g_tot += sw[i][Gangue];
        const double fr_co2 = (g_tot > 1e-12) ? calcine_kg_s / g_tot : 0.0;
        const double fr_h2o = (g_tot > 1e-12) ? moisture_kg_s / g_tot : 0.0;
        rem_co2.assign(nr, 0.0);
        rem_h2o.assign(nr, 0.0);
        done_cal.assign(nr, 0.0);
        done_dry.assign(nr, 0.0);
        for (int i = 0; i < nr; ++i) {
            rem_co2[i] = fr_co2 * sw[i][Gangue];
            rem_h2o[i] = fr_h2o * sw[i][Gangue];
        }
    }
    auto bandProgress = [](double T, double lo, double hi) {
        const double t = clampd((T - lo) / std::max(hi - lo, 1.0), 0.0, 1.0);
        return t * t * (3.0 - 2.0 * t);
    };

    for (int jj = 0; jj < nz; ++jj) {
        const int j = sweep ? nz - 1 - jj : jj;
        if (sweep && j < nz - 1) {
            // What row j+1 passed on, spread over this row along the wall's
            // streamtubes (the same routing as computeSolidDescent).  The
            // carbonate and moisture still held travel with the gangue, and
            // each cell's release progress is the gangue-weighted mean of
            // the cells it draws on.
            std::vector<std::array<double, NSOLID> > arr;
            remapIntoRow(mesh_, j, sw, arr);
            std::vector<double> rc(nr, 0.0), rh(nr, 0.0), dc(nr, 0.0), dd(nr, 0.0);
            for (int i = 0; i < nr; ++i) {
                if (!mesh_.active(i, j)) continue;
                const std::vector<std::pair<int, double> >& src = mesh_.desc_src[i + nr * j];
                double gw = 0.0, ac = 0.0, ad = 0.0;
                for (std::size_t q = 0; q < src.size(); ++q) {
                    const int s = src[q].first;
                    const double w = src[q].second;
                    rc[i] += w * rem_co2[s];
                    rh[i] += w * rem_h2o[s];
                    const double g = w * std::max(sw[s][Gangue], 0.0);
                    gw += g; ac += g * done_cal[s]; ad += g * done_dry[s];
                }
                dc[i] = (gw > 1e-15) ? ac / gw : 0.0;
                dd[i] = (gw > 1e-15) ? ad / gw : 0.0;
            }
            sw.swap(arr);
            rem_co2.swap(rc); rem_h2o.swap(rh);
            done_cal.swap(dc); done_dry.swap(dd);
        }
        if (sweep && hs) {
            // Unmelted burden cannot enter the deadman: deflect it outward
            // along the row (the same rule as computeSolidDescent).  The
            // carbonate and moisture still held go with the gangue.
            std::vector<double> share;
            deflectAroundDeadman(f_, mesh_, j, sw, nullptr, &share);
            for (int i = 0; i + 1 < nr; ++i) {
                if (share[i] <= 0.0) continue;
                if (rem_co2[i] + rem_h2o[i] <= 0.0) continue;
                const int k = i + 1;
                const double dco = share[i] * rem_co2[i], dho = share[i] * rem_h2o[i];
                rem_co2[i] -= dco; rem_co2[k] += dco;
                rem_h2o[i] -= dho; rem_h2o[k] += dho;
                done_cal[k] = std::max(done_cal[k], done_cal[i]);
                done_dry[k] = std::max(done_dry[k], done_dry[i]);
            }
        }
        // The floor tier is sized in the sweep itself.  The deadman top and the
        // cavity were given their shares from the previous iteration's flows,
        // and are capped by this sweep's: whatever they did not deliver, the
        // floor makes up from the coke that actually reaches it.  Sized in
        // advance, the floor burnt too little whenever the others fell short,
        // and the furnace showed a raceway deficit and coke leaving the floor
        // at the same time.
        if (sweep && hs) {
            double S_floor = 0.0;
            for (int i = 0; i < nr; ++i)
                if (feedTier(i, j) == 1) S_floor += std::max(sw[i][C_coke], 0.0);
            if (S_floor > 1e-12) {
                const double R = std::max(rw_.carbon_burnt_kg_s - hstats.comb_applied, 0.0);
                const double fl = std::min(1.0, R / S_floor);
                if (std::getenv("BF2D_HEARTH_DEBUG"))
                    std::fprintf(stderr, "FLOOR-TIER row %d: coke reaching floor %.3f, combustion still owed %.3f (applied so far %.3f), fraction %.3f\n",
                                 j, S_floor, R, hstats.comb_applied, fl);
                double S_left = 0.0;
                for (int i = 0; i < nr; ++i)
                    if (feedTier(i, j) == 1) {
                        comb_give(i, j) = fl * std::max(sw[i][C_coke], 0.0);
                        S_left += std::max(sw[i][C_coke], 0.0) - comb_give(i, j);
                    }
                // Dissolution likewise takes what it is still owed from the
                // floor coke left after combustion.
                if (S_left > 1e-12) {
                    const double Rd = std::max(carbon_dissolved_kg_s - hstats.diss_applied, 0.0);
                    const double fd = std::min(1.0, Rd / S_left);
                    for (int i = 0; i < nr; ++i)
                        if (feedTier(i, j) == 1)
                            diss_give(i, j) = fd * (std::max(sw[i][C_coke], 0.0) - comb_give(i, j));
                }
            }
        }
        for (int i = 0; i < nr; ++i) {
            if (!mesh_.active(i, j)) continue;

            CellState st;
            st.T_g   = f_.T_g(i, j);
            st.T_s   = f_.T_s(i, j);
            st.P     = f_.P(i, j);
            st.rho_g = f_.rho_g(i, j);
            st.mu_g  = f_.mu_g(i, j);
            st.k_g   = f_.k_g(i, j);
            st.cp_g  = f_.cp_g(i, j);
            st.eps   = f_.eps(i, j);
            st.dp    = f_.dp_eff(i, j);
            st.dp_ore  = p_.ore_diameter;
            st.dp_coke = p_.coke_diameter;
            st.rho_s_bulk = f_.rho_s_bulk(i, j);
            st.in_raceway = rw_.cavity(i, j) != 0;
            st.in_deadman = mesh_.is_deadman(i, j) != 0;
            st.softening  = f_.softening(i, j);
            st.in_dripping = f_.in_dripping(i, j) != 0;
            st.liquid_holdup = f_.liquid_holdup(i, j);
            st.T_liq   = f_.T_l(i, j);
            st.slag_B2 = slag_B2;

            // Residence time of each phase in this cell.  The condensed phase
            // uses whichever stream actually carries the reacting material:
            // coke travels with the bed, the ore with the draining liquid.
            const double dz_cell = mesh_.dz[j];
            const double u_bed = std::max(f_.u_s(i, j), 1e-9);
            const double u_liq = std::max(f_.u_liq(i, j), 1e-9);
            const double fc = clampd(f_.f_solid[C_coke](i, j), 0.0, 1.0);
            const double u_cond = fc * u_bed + (1.0 - fc) * u_liq;
            st.tau_solid = dz_cell / std::max(u_cond, 1e-9);
            const double uz_c = 0.5 * (f_.u_z(i, j) + f_.u_z(i, j + 1));
            st.tau_gas = dz_cell / std::max(std::fabs(uz_c), 1e-3);

            const double ur = 0.5 * (f_.u_r(i, j) + f_.u_r(i + 1, j));
            const double uz = 0.5 * (f_.u_z(i, j) + f_.u_z(i, j + 1));
            st.u_mag = std::sqrt(ur * ur + uz * uz);

            for (int k = 0; k < NGAS_TRANSPORT; ++k)
                st.x[k] = std::max(f_.x_gas[k](i, j), 0.0);
            for (int ph = 0; ph < NSOLID; ++ph)
                st.f[ph] = std::max(f_.f_solid[ph](i, j), 0.0);
            if (use_inv) {
                st.has_inv = true;
                for (int ph = 0; ph < NSOLID; ++ph)
                    st.inv[ph] = (use_inv_all || ph == C_coke)
                               ? std::max(f_.c_solid[ph](i, j), 0.0)
                               : 1.0e30;      // not carried: no extra bound
            }

            std::array<double, NSOLID> arriving;
            arriving.fill(0.0);
            if (sweep) {
                arriving = sw[i];
                st.has_flow = true;
                const double Vc = std::max(mesh_.vol(i, j), 1e-12);
                for (int ph = 0; ph < NSOLID; ++ph)
                    st.flow_in[ph] = arriving[ph] / Vc;

                // The kinetics see the inventory this flow implies, c = m/(u A)
                // -- coke at the bed speed, the rest at the liquid speed -- not
                // the rebuilt transport inventory, which knows nothing of the
                // burden deflected around the deadman (it read f_FeO = 0.02 in
                // the column the deflected burden drains through, while 8 kg/s
                // of FeO did).  Only the kinetics take this composition.
                // Capped at the packed bed: a slow deadman column carries coke
                // above packing as a velocity artefact.
                const double A = std::max(mesh_.area_z(i, j), 1e-9);
                std::array<double, NSOLID> c;
                double sum = 0.0;
                for (int ph = 0; ph < NSOLID; ++ph) {
                    const double u = (ph == C_coke) ? f_.u_s(i, j) : f_.u_liq(i, j);
                    c[ph] = std::max(arriving[ph], 0.0) / (std::max(u, 1e-7) * A);
                    sum += c[ph];
                }
                if (sum > 1e-6) {
                    const double cap = std::max(f_.rho_s_bulk(i, j), 1.0);
                    for (int ph = 0; ph < NSOLID; ++ph) st.f[ph] = c[ph] / sum;
                    st.rho_s_bulk = std::min(sum, cap);
                }
            }

            const CellRates cr = computeCellRates(st, p_, p_.dt);

            for (int r = 0; r < NRXN; ++r)   f_.rate[r](i, j)   = cr.r[r];
            for (int k = 0; k < NGAS; ++k)   f_.src_gas[k](i, j) = cr.S_gas[k];
            for (int ph = 0; ph < NSOLID; ++ph) f_.src_solid[ph](i, j) = cr.S_solid[ph];
            f_.Q_gas(i, j)    = cr.Q_gas;
            f_.Q_solid(i, j)  = cr.Q_solid;
            f_.src_mass(i, j) = cr.S_mass_gas;
            f_.sio_gen(i, j)  = cr.sio_generation;

            // ---- Volatile release ------------------------------------------
            if (sweep) {
                const double Ts = f_.T_s(i, j);
                const double Vc = std::max(mesh_.vol(i, j), 1e-12);
                // Moisture: released as this column's burden passes the
                // drying band; whatever is left goes in the remaining part.
                {
                    const double pg = bandProgress(Ts, T_DRY_LO, T_DRY_HI);
                    if (pg > done_dry[i] && rem_h2o[i] > 0.0) {
                        const double rel = rem_h2o[i] * (pg - done_dry[i])
                                         / std::max(1.0 - done_dry[i], 1e-9);
                        const double m = rel / Vc;                 // kg/(m^3 s)
                        f_.src_solid[Gangue](i, j) -= m;
                        f_.src_gas[H2O](i, j)      += m / MW_GAS[H2O];
                        f_.src_mass(i, j)          += m;
                        f_.Q_solid(i, j)           -= m * 2.45e6;
                        f_.volatile_sink(i, j)     += m;
                        rem_h2o[i] -= rel;
                        done_dry[i] = pg;
                    }
                }
                // Carbonate CO2, the same way through the calcination band.
                {
                    const double pg = bandProgress(Ts, T_CAL_LO, T_CAL_HI);
                    if (pg > done_cal[i] && rem_co2[i] > 0.0) {
                        const double rel = rem_co2[i] * (pg - done_cal[i])
                                         / std::max(1.0 - done_cal[i], 1e-9);
                        const double m = rel / Vc;
                        const double n = m / MW_GAS[CO2];
                        f_.src_solid[Gangue](i, j) -= m;
                        f_.src_gas[CO2](i, j)      += n;
                        f_.src_mass(i, j)          += m;
                        f_.Q_solid(i, j)           -= n * 178000.0;
                        f_.volatile_sink(i, j)     += m;
                        rem_co2[i] -= rel;
                        done_cal[i] = pg;
                    }
                }
            } else {
                const double Ts = f_.T_s(i, j);
                if (Ts > T_DRY_LO && Ts < T_DRY_HI && dry_density > 0.0) {
                    // Evaporation, then heating the vapour to local temperature.
                    const double m = dry_density;                    // kg/(m^3 s)
                    f_.src_solid[Gangue](i, j) -= m;
                    f_.src_gas[H2O](i, j)      += m / MW_GAS[H2O];
                    f_.src_mass(i, j)          += m;
                    f_.Q_solid(i, j)           -= m * 2.45e6;        // W/m^3
                    f_.volatile_sink(i, j)     += m;
                }
                if (Ts > T_CAL_LO && Ts < T_CAL_HI && cal_density > 0.0) {
                    const double m = cal_density;                    // kg CO2/(m^3 s)
                    const double n = m / MW_GAS[CO2];                // mol/(m^3 s)
                    f_.src_solid[Gangue](i, j) -= m;
                    f_.src_gas[CO2](i, j)      += n;
                    f_.src_mass(i, j)          += m;
                    f_.Q_solid(i, j)           -= n * 178000.0;      // W/m^3
                    f_.volatile_sink(i, j)     += m;
                }
            }

            // Hearth carbon sink.  No matching gas source is added: the
            // combustion part already entered through the tuyere face as part
            // of the bosh gas, and the dissolved part leaves with the metal,
            // so adding it to the gas here would create it twice.
            //
            // Limited to the carbon actually present, so the sink can never
            // drive a cell to negative coke.
            const bool in_hearth = mesh_.z_c[j] <= z_hearth_top;
            if ((in_hearth || (hs && combustionFeed(i, j)))
                && carbon_sink_per_weight > 0.0) {
                const double fc = std::max(f_.f_solid[C_coke](i, j), 0.0);
                const double weight = use_inv ? cokeAmount(i, j) : fc;
                double avail = (use_inv ? cokeAmount(i, j)
                                        : fc * f_.rho_s_bulk(i, j))
                             / std::max(p_.dt, 1e-3);
                // With the descent flows: exactly the coke that flows in, less
                // what the kinetics here already took.  The rebuilt inventory
                // is no bound in this mode -- at the hearth floor it read
                // almost no coke while 8.5 kg/s flowed in, so the floor could
                // not burn the coke reaching it and discharged it instead.
                if (sweep)
                    avail = std::max(
                        arriving[C_coke] / std::max(mesh_.vol(i, j), 1e-12)
                        + f_.src_solid[C_coke](i, j), 0.0);
                double want_diss = (hs && in_hearth)
                    ? (have_flow ? diss_frac * std::max(m_in[i + nr * j][C_coke], 0.0)
                                   / std::max(mesh_.vol(i, j), 1e-12)
                                 : diss_per_weight * weight)
                    : 0.0;
                if (diss_give(i, j) >= 0.0)
                    want_diss = diss_give(i, j) / std::max(mesh_.vol(i, j), 1e-12);
                // Combustion share per cell [kg/(m3 s)]: a fraction of the
                // coke arriving, spread over the cell volume.
                const double want_comb = hs ? comb_give(i, j) / mesh_.vol(i, j)
                                            : 0.0;
                const double want = hs ? want_diss + want_comb
                                       : carbon_sink_per_weight * weight;
                const double sink = std::min(want, avail);
                f_.src_solid[C_coke](i, j) -= sink;
                f_.carbon_sink(i, j) = sink;
                if (want > 1e-30) {
                    const double Vc = mesh_.vol(i, j);
                    const double dshare = hs ? want_diss / want
                        : ((carbon_sink_total > 1e-9)
                           ? carbon_dissolved_kg_s / carbon_sink_total : 0.0);
                    hstats.diss_applied += sink * dshare * Vc;
                    hstats.comb_applied += sink * (1.0 - dshare) * Vc;
                }
                if (hs && want > 1e-30) {
                    comb_applied_(i, j) = sink * want_comb / want;
                    const double comb = comb_applied_(i, j) * mesh_.vol(i, j);
                    comb_T_num_ += comb * f_.T_s(i, j);
                    comb_T_den_ += comb;
                }

                // Carbon dissolving into the metal absorbs about 22 kJ/mol as
                // it goes from graphite into solution.  Previously this was a
                // mass sink with no heat attached, so the furnace got its
                // 4.7% carbon for free.  Only the dissolved share carries the
                // enthalpy; the combustion share released its heat in the
                // raceway balance instead.
                const double diss_share = hs
                    ? (want > 1e-30 ? want_diss / want : 0.0)
                    : ((carbon_sink_total > 1e-9)
                       ? carbon_dissolved_kg_s / carbon_sink_total : 0.0);
                f_.Q_solid(i, j) -= sink * diss_share
                                  / MW_SOLID[C_coke] * 22000.0;
            }

            // Pass on what this cell leaves.
            if (sweep) {
                const double Vc = mesh_.vol(i, j);
                for (int ph = 0; ph < NSOLID; ++ph)
                    sw[i][ph] = std::max(arriving[ph] + f_.src_solid[ph](i, j) * Vc, 0.0);
            }
        }
    }
    hstats.comb_demand = rw_.carbon_burnt_kg_s;
    hstats.diss_demand = carbon_dissolved_kg_s;
    hearthSinkStats() = hstats;
}

// ---------------------------------------------------------------------------
ResidualSnapshot Simulation::step(int iteration) {
    ResidualSnapshot snap;
    snap.iteration = iteration;

    // ---- 1-3. Properties, cohesive zone, kinetics -------------------------
    updateProperties();
    updateCohesiveZone();
    updateProperties(true);     // voidage changed -> bulk density changed
    updateKinetics();

    // ---- 4. Flow -----------------------------------------------------------
    const MomentumResult mr = solveMomentum(f_, mesh_, p_, rw_, gas_exit_,
                                            p_.pressure_relaxation);
    snap.continuity = mr.mass_imbalance;
    snap.dP_bar = mr.dP_total / 1e5;

    // ---- 5. Burden descent -------------------------------------------------
    computeSolidDescent(f_, mesh_, p_, rw_);

    // ---- 6-7. Transport ----------------------------------------------------
    // Pseudo-time continuation, per equation.  Each phase is marched at the
    // step its own physics needs rather than at one global dt: the gas
    // crosses the furnace in about 8 s, the burden takes 5-6 hours, and a
    // single step cannot serve both.  While the flow is still moving every
    // equation is held at the small step for stability; once continuity has
    // settled the anchors are released so each equation can reach its own
    // steady state in tens of iterations instead of tens of thousands.
    const bool flow_settled = (mr.mass_imbalance < 5.0e-3) && (iteration > 5);
    const double dt_gas   = flow_settled ? std::max(p_.dt, 50.0)    : p_.dt;
    const double dt_solid = flow_settled ? std::max(p_.dt, 20000.0) : p_.dt;

    const SpeciesResult sg = solveGasSpecies(f_, mesh_, p_, rw_, gas_exit_,
                                             omega_species_, dt_gas);
    snap.species_max = sg.res_max;

    // With a carried inventory the solid solve goes to its quasi-steady
    // solution every iteration (omega = 1).  The pseudo-step is some thirty
    // times a cell's residence time, so that solution is cheap and exact; and
    // under-relaxing it is actively harmful.  The inventory then lags the
    // velocity field, the face flux is a lagging inventory times a CURRENT
    // velocity, and when a cell's velocity jumps -- its softening crossing
    // into the drip blend -- it releases its old packed inventory as a burst
    // onto the slower cell below: 39 kg/s of iron into one hearth cell, 85% of
    // the whole iron charge.  No mass is created, but the slosh feeds back
    // through the composition into the velocities and does not settle.
    const double omega_s = p_.persist_solid_inventory ? 1.0 : omega_solid_;
    const SpeciesResult ss = solveSolidPhases(f_, mesh_, p_, omega_s,
                                             dt_solid);
    snap.solid_max = ss.res_max;


    // ---- 8. Energy ---------------------------------------------------------
    // Energy continuation, on the same footing as the transport equations
    // above.
    const double dt_energy = flow_settled ? std::max(p_.dt, p_.energy_pseudo_dt) : p_.dt;

    const EnergyResult er = solveEnergy(f_, mesh_, p_, rw_, gas_exit_,
                                        omega_energy_, dt_energy);
    snap.gas_energy   = er.res_gas;
    snap.solid_energy = er.res_solid;
    snap.energy_transient = er.transient;
    wall_loss_W_ = er.wall_loss_W;

    // ---- 9. Close the raceway / production loop ---------------------------
    if (p_.production_from_blast) {   // charge follows the coke balance (Jiao et al. 2020)
        const HearthSinkStats& h = hearthSinkStats(); const DescentStats& d = lastDescentStats();
        carbon_imbalance_ = h.comb_demand - h.comb_applied + h.diss_demand - h.diss_applied + d.sink_asked - d.sink_applied - d.floor_out[C_coke];
        if (!std::isfinite(carbon_imbalance_)) carbon_imbalance_ = 0.0;
        carbon_closed_ = std::fabs(carbon_imbalance_) <= 5e-4 * hot_metal_estimate_kg_s_ * p_.coke_fixed_carbon;   // 0.5 kg coke/tHM
        const double s = 1.0 + clampd(0.5 * carbon_imbalance_ / (p_.coke_rate_kg_s * p_.coke_fixed_carbon), -0.02, 0.02);
        if (!carbon_closed_ && er.transient < 0.1 && iteration % 50 == 0) { p_.ore_rate_kg_s *= s; p_.coke_rate_kg_s *= s; p_.flux_rate_kg_s *= s; last_rescale_ = iteration;
            Logger::instance().info("charge_scaled", {{"scale", s}, {"ore_kg_s", p_.ore_rate_kg_s}, {"imbalance_kgC_s", carbon_imbalance_}}); }
    }
    {
        // Hot metal rate follows the iron charged and how far it is reduced;
        // PCI rate follows the hot metal rate; the flame temperature follows
        // PCI.  One relaxed update per outer iteration is enough.
        const double Fe_in = p_.ore_rate_kg_s * p_.ore_fe_content_mass;
        const double hm_new = Fe_in / 0.945;
        hot_metal_estimate_kg_s_ =
            0.7 * hot_metal_estimate_kg_s_ + 0.3 * hm_new;
        if (iteration > 0 && iteration % 50 == 0)   // the sink dissolves the [C] the metal analysis predicts
            hm_carbon_frac_ = 0.5 * hm_carbon_frac_ + 0.005 * predict().hm_carbon_pct;

        // Coke temperature at the tuyere, taken from the solid field.
        int j_tuy = 0;
        for (int j = 0; j < mesh_.nz; ++j)
            if (mesh_.z_c[j] >= p_.tuyere_elevation) { j_tuy = j; break; }
        double num = 0.0, den = 0.0;
        for (int i = 0; i < mesh_.nr; ++i) {
            if (!mesh_.active(i, j_tuy)) continue;
            const double w = mesh_.area_z(i, j_tuy);
            num += w * f_.T_s(i, j_tuy);
            den += w;
        }
        // Structured hearth: the coke the raceway burns is taken where the
        // feed takes it (floor, cavity, deadman top), at those cells' own
        // temperature, so the flame calculation credits it at that
        // temperature too -- not at the tuyere-row average.
        // The 1200-2200 K clamp protects the flame calculation against a cold
        // or overheated tuyere row early in a run; with the structured hearth
        // the coke is taken from real cells at known temperatures (the raceway
        // cavity sits at 2300-2400 K), and clamping it credited the flame with
        // less sensible heat than the bed gave up -- a few MW destroyed.
        double T_lo = 1200.0, T_hi = 2200.0;
        if (p_.hearth_structure && comb_T_den_ > 1e-9) {
            num = comb_T_num_;
            den = comb_T_den_;
            T_lo = 700.0;
            T_hi = 2700.0;
        }
        if (den > 1e-9)
            T_coke_tuyere_ = 0.7 * T_coke_tuyere_ + 0.3 * clampd(num / den, T_lo, T_hi);
        updateRacewayThermal(rw_, p_, hot_metal_estimate_kg_s_, T_coke_tuyere_);
    }

    // ---- 10. Diagnostics ---------------------------------------------------
    snap.T_g_max = er.T_g_max - 273.15;
    snap.T_top_gas = er.T_top_gas - 273.15;
    snap.mean_T_s = volumeWeightedMean(f_.T_s, mesh_.vol, mesh_.active) - 273.15;
    if (p_.descent_flux_energy && !p_.persist_solid_inventory) {
        const double Tf = floorLiquidTemperature(f_, mesh_, p_);
        snap.T_floor_liq = (Tf > 0.0) ? Tf - 273.15 : 0.0;
    }
    snap.metallization = volumeWeightedMean(f_.metallization, mesh_.vol,
                                            mesh_.active) * 100.0;
    {
        double co = 0.0, co2 = 0.0, den = 0.0;
        const int jt = mesh_.nz - 1;
        for (int i = 0; i < mesh_.nr; ++i) {
            if (!mesh_.active(i, jt)) continue;
            const double m = f_.rho_g(i, jt) * std::max(f_.u_z(i, jt + 1), 0.0)
                           * mesh_.area_z(i, jt + 1);
            co  += m * f_.x_gas[CO](i, jt);
            co2 += m * f_.x_gas[CO2](i, jt);
            den += m;
        }
        snap.eta_CO = (den > 1e-9 && (co + co2) > 1e-12)
                    ? co2 / (co + co2) * 100.0 : 0.0;
    }
    snap.omega = omega_energy_;

    return snap;
}

// ---------------------------------------------------------------------------
void Simulation::adaptRelaxation() {
    if (history_.size() < 4) return;

    const std::vector<ResidualSnapshot>& s = history_.all();
    // With the descent flux the energy equation has no limit cycle to damp,
    // and the continuity jitter that drives the adaptation below would pin
    // its relaxation at the 0.1 floor, where the thermal field takes tens of
    // thousands of iterations to settle.  It keeps a floor of 0.5 instead.
    struct EnergyFloor {
        double& w; bool on;
        ~EnergyFloor() { if (on) w = std::max(w, 0.5); }
    } energy_floor{omega_energy_,
                   p_.descent_flux_energy && !p_.persist_solid_inventory};

    const double cur  = s[s.size() - 1].equationWorst();
    const double prev = s[s.size() - 2].equationWorst();
    if (prev < 1e-14) return;

    const double lo = 0.10, hi = 0.92;
    const double ratio = cur / prev;

    if (history_.isDiverging() || ratio > 1.05) {
        // Back off hard: a diverging Picard loop rarely recovers on its own.
        omega_energy_   = std::max(lo, omega_energy_   * 0.6);
        omega_species_  = std::max(lo, omega_species_  * 0.7);
        omega_solid_    = std::max(lo, omega_solid_    * 0.7);
    } else if (history_.isStalled()) {
        // A stall usually means the relaxation is too tight, not too loose.
        omega_energy_   = std::min(hi, omega_energy_   * 1.12);
        omega_species_  = std::min(hi, omega_species_  * 1.08);
        omega_solid_    = std::min(hi, omega_solid_    * 1.08);
    } else if (ratio < 0.98) {
        omega_energy_   = std::min(hi, omega_energy_   * 1.04);
        omega_species_  = std::min(hi, omega_species_  * 1.03);
        omega_solid_    = std::min(hi, omega_solid_    * 1.03);
    }
}

// ---------------------------------------------------------------------------
void Simulation::logIteration(const ResidualSnapshot& s) const {
    std::map<std::string, double> fl;
    fl["it"]            = s.iteration;
    fl["res_worst"]     = s.worst();
    fl["res_continuity"]= s.continuity;
    fl["res_T_gas"]     = s.gas_energy;
    fl["res_T_solid"]   = s.solid_energy;
    fl["res_species"]   = s.species_max;
    fl["res_solid"]     = s.solid_max;
    fl["energy_transient"] = s.energy_transient;
    fl["T_g_max_C"]     = s.T_g_max;
    fl["T_top_gas_C"]   = s.T_top_gas;
    fl["metallization_pct"] = s.metallization;
    fl["eta_CO_pct"]    = s.eta_CO;
    fl["dP_bar"]        = s.dP_bar;
    fl["omega"]         = s.omega;
    if (s.T_floor_liq > 0.0) fl["T_floor_liq_C"] = s.T_floor_liq;
    Logger::instance().info("iteration", fl);
}

// ---------------------------------------------------------------------------
PlantPrediction Simulation::predict() const {
    return predictPlantOutput(f_, mesh_, p_, rw_, wall_loss_W_);
}

// ---------------------------------------------------------------------------
SimulationResult Simulation::run(const RunControl& rc) {
    SimulationResult result;
    const std::chrono::steady_clock::time_point t0 =
        std::chrono::steady_clock::now();
    const double clock_before = wall_clock_s_;
    auto clockNow = [&]() {
        const std::chrono::steady_clock::time_point t =
            std::chrono::steady_clock::now();
        return clock_before
             + std::chrono::duration_cast<std::chrono::milliseconds>(t - t0).count() / 1000.0;
    };

    // A converged answer needs at least enough iterations for information to
    // traverse the column once in each direction.
    const int min_iter = std::max(25, mesh_.nz / 2);

    // A continued run picks up its iteration count where it stopped, so the
    // pseudo-time continuation, the relaxation and the convergence windows
    // all see the same sequence as an uninterrupted run.
    int it = static_cast<int>(history_.size());
    for (; it < p_.max_outer_iter; ++it) {
        ResidualSnapshot snap;
        try {
            snap = step(it);
        } catch (const std::exception& e) {
            std::map<std::string, double> fl;
            fl["iteration"] = it;
            std::map<std::string, std::string> tx;
            tx["error"] = Logger::instance().debug() ? e.what() : "solver_exception";
            Logger::instance().log(LogLevel::Error, "outer_iteration_failed", fl, tx);
            result.failed = true;
            break;
        }

        history_.add(snap);
        if (it % p_.log_every == 0) logIteration(snap);
        adaptRelaxation();

        if (!allFinite(f_.T_g) || !allFinite(f_.T_s) || !allFinite(f_.P)) {
            Logger::instance().error("field_became_non_finite",
                                     {{"iteration", static_cast<double>(it)}});
            result.failed = true;
            break;
        }

        if (it > min_iter && carbon_closed_ && it - last_rescale_ > 500 && history_.converged(p_.convergence_rms, 5,
                                                p_.energy_transient_tol,
                                                p_.energy_drift_tol_K, 1000,
                                                p_.liquid_drift_tol_K, p_.pressure_drift_pct)
            && std::fabs(predict().energy_balance_error_pct) <= p_.energy_balance_tol_pct) {   // not a slow transient
            std::map<std::string, double> fl;
            fl["iteration"] = it;
            fl["worst_residual"] = snap.worst();
            Logger::instance().info("converged", fl);
            result.converged = true;
            break;
        }

        // Pause and checkpoint only between complete iterations, so a saved
        // state is always one the loop itself would have continued from.
        // The pause file is looked for every tenth iteration.
        const int done = it + 1;
        if (rc.allow_pause
            && (pauseRequested()
                || (done % 10 == 0 && takePauseFile(rc.pause_file)))) {
            clearPauseRequest();
            result.paused = true;
            Logger::instance().info("paused", {{"iteration", static_cast<double>(it)}});
            break;
        }
        if (rc.checkpoint_every > 0 && rc.on_checkpoint
            && done % rc.checkpoint_every == 0 && done < p_.max_outer_iter) {
            wall_clock_s_ = clockNow();
            rc.on_checkpoint(*this);
        }
    }

    wall_clock_s_ = clockNow();
    result.wall_clock_s = wall_clock_s_;
    result.iterations = static_cast<int>(history_.size());
    result.worst_residual = history_.empty() ? 0.0 : history_.latest().worst();
    result.history = history_;
    result.prediction = predict();

    if (!result.converged && !result.paused
        && result.iterations >= p_.max_outer_iter) {
        Logger::instance().warn("max_iterations_reached_without_convergence",
                                {{"worst_residual", result.worst_residual}});
    }
    return result;
}

}  // namespace bf2d

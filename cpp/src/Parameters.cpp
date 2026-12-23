#include "bf2d/Parameters.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <type_traits>

#include "bf2d/Constants.hpp"
#include "bf2d/Thermo.hpp"

namespace bf2d {

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) throw ParameterValidationError(msg);
}


}  // namespace

void Parameters::validate() const {
    // ---- Reject NaN / Inf on every numeric field (fuzzing defence) --------
    visitParameters(*this, [](const char* k, const auto& v) {
        if constexpr (std::is_same<std::decay_t<decltype(v)>, double>::value)
            check(std::isfinite(v), std::string(k) + " must be finite");
    });

    // ---- Geometry ---------------------------------------------------------
    check(furnace_height > 5.0, "furnace_height must be > 5 m");
    check(stack_top_radius > 0.5 && bosh_height >= 0.0 && belly_height >= 0.0,
          "stack_top_radius must be > 0.5 m, bosh and belly heights >= 0");
    check(hearth_radius > 0.5, "hearth_radius must be > 0.5 m");
    check(bosh_radius >= hearth_radius,
          "bosh_radius must be >= hearth_radius");
    check(bosh_radius >= stack_top_radius,
          "bosh_radius must be >= stack_top_radius");
    check(belly_radius > 0.5 && belly_radius <= bosh_radius + 1e-9,
          "belly_radius must be positive and <= bosh_radius");
    check(hearth_height + bosh_height + belly_height < furnace_height,
          "hearth + bosh + belly heights must leave room for the stack");

    // ---- Mesh -------------------------------------------------------------
    check(nr >= 8 && nz >= 20, "mesh too coarse: need nr>=8, nz>=20");
    check(nr <= 500 && nz <= 2000,
          "mesh too fine: guard against runaway allocation");
    check(mesh_stretch_r >= 1.0 && mesh_stretch_r <= 1.5,
          "mesh_stretch_r must be in [1.0, 1.5]");
    check(mesh_stretch_z >= 1.0 && mesh_stretch_z <= 1.5,
          "mesh_stretch_z must be in [1.0, 1.5]");

    // ---- Operating conditions ---------------------------------------------
    check(blast_temperature >= T_MIN_PHYSICAL &&
          blast_temperature <= T_MAX_PHYSICAL,
          "blast_temperature out of physical range");
    check(oxygen_enrichment >= 0.0 && oxygen_enrichment <= 0.5,
          "oxygen_enrichment must be in [0, 0.5]");
    check(blast_rate_Nm3_min > 0.0, "blast_rate must be positive");
    check(blast_moisture_gpm3 >= 0.0 && blast_moisture_gpm3 <= 60.0,
          "blast_moisture_gpm3 must be in [0, 60]");
    check(top_pressure >= P_MIN_PHYSICAL && top_pressure <= P_MAX_PHYSICAL,
          "top_pressure out of physical range");
    check(coke_rate_kg_s > 0.0 && ore_rate_kg_s > 0.0,
          "feed rates must be positive");
    check(flux_rate_kg_s >= 0.0, "flux_rate must be non-negative");
    check(tuyere_penetration_fraction > 0.0 && tuyere_penetration_fraction < 1.0,
          "tuyere_penetration_fraction must be in (0,1)");
    check(n_tuyeres >= 1 && n_tuyeres <= 80, "n_tuyeres implausible");
    check(tuyere_diameter >= 0.05 && tuyere_diameter <= 0.5,
          "tuyere_diameter must be 0.05-0.5 m (typical 0.10-0.20 m)");
    check(tuyere_elevation >= 0.0 && tuyere_elevation < hearth_height,
          "tuyere_elevation must sit inside the hearth band");

    // ---- Burden chemistry -------------------------------------------------
    check(ore_fe_content_mass > 0.3 && ore_fe_content_mass < 0.72,
          "ore_fe_content_mass must be in (0.30, 0.72); 0.72 is pure Fe2O3");
    check(ore_feo_fraction >= 0.0 && ore_feo_fraction <= 0.6,
          "ore_feo_fraction must be in [0, 0.6]");
    check(coke_fixed_carbon > 0.5 && coke_fixed_carbon <= 1.0,
          "coke_fixed_carbon must be in (0.5, 1.0]");
    check(coke_ash_fraction >= 0.0 && coke_ash_fraction < 0.4,
          "coke_ash_fraction must be in [0, 0.4)");
    check(coke_fixed_carbon + coke_ash_fraction <= 1.0 + 1e-9,
          "coke fixed carbon + ash cannot exceed unity");

    // ---- PCI ---------------------------------------------------------------
    check(pci_rate_kg_tHM >= 0.0 && pci_rate_kg_tHM <= 300.0,
          "pci_rate_kg_tHM must be in [0, 300]");
    check(pci_carbon_mass_frac > 0.0 && pci_carbon_mass_frac <= 1.0,
          "pci_carbon_mass_frac must be in (0, 1]");
    check(pci_burnout > 0.0 && pci_burnout <= 1.0,
          "pci_burnout must be in (0, 1]");
    check(pci_moisture_frac >= 0.0 && pci_moisture_frac < 0.3,
          "pci_moisture_frac must be in [0, 0.3)");
    check(pci_carbon_mass_frac + pci_hydrogen_mass_frac + pci_ash_mass_frac
              + pci_moisture_frac <= 1.0 + 1e-9,
          "PCI coal analysis (C + H + ash + moisture) exceeds unity");

    // ---- Bed ---------------------------------------------------------------
    check(void_fraction > 0.0 && void_fraction < 0.9,
          "void_fraction must be in (0, 0.9)");
    check(coke_diameter > 0.005 && coke_diameter < 0.2,
          "coke_diameter must be 5-200 mm");
    check(ore_diameter > 0.002 && ore_diameter < 0.1,
          "ore_diameter must be 2-100 mm");
    check(flux_cao_fraction >= 0.0 && flux_mgo_fraction >= 0.0
          && flux_co2_fraction >= 0.0
          && flux_cao_fraction + flux_mgo_fraction + flux_co2_fraction <= 1.0 + 1e-9,
          "flux CaO + MgO + CO2 fractions must be non-negative and sum to at most 1");
    check(deadman_top_fraction >= 0.0 && deadman_top_fraction <= 1.0,
          "deadman_top_fraction must be in [0, 1]");
    check(deadman_height_m <= 0.0 || (deadman_height_m > 0.5 && deadman_height_m < furnace_height),
          "deadman_height_m must be above the tuyere band and below the stock line");
    check(hearth_feo_reduction >= 0.0 && hearth_feo_reduction <= 1.0,
          "hearth_feo_reduction must be in [0, 1]");
    check(ore_manganese_fraction >= 0.0 && ore_phosphorus_fraction >= 0.0 && manganese_yield >= 0.0 && manganese_yield <= 1.0,
          "ore Mn and P fractions must be non-negative and manganese_yield in [0, 1]");
    check(ore_size_harmonic_ratio > 0.2 && ore_size_harmonic_ratio <= 1.0,
          "ore_size_harmonic_ratio must be in (0.2, 1]");
    check(ore_particle_porosity > 0.0 && ore_particle_porosity < 0.8,
          "ore_particle_porosity must be in (0, 0.8)");
    check(ore_particle_tortuosity >= 1.0 && ore_particle_tortuosity <= 10.0,
          "ore_particle_tortuosity must be in [1, 10]");

    // ---- Burden distribution ----------------------------------------------
    check(oc_ratio_center > 0.0 && oc_ratio_center < 12.0,
          "oc_ratio_center must be in (0, 12)");
    check(oc_ratio_wall > 0.0 && oc_ratio_wall < 12.0,
          "oc_ratio_wall must be in (0, 12)");
    check(oc_profile_power > 0.0 && oc_profile_power <= 8.0,
          "oc_profile_power must be in (0, 8]");
    check(central_coke_fraction >= 0.0 && central_coke_fraction < 0.5,
          "central_coke_fraction must be in [0, 0.5)");

    // ---- Cohesive zone -----------------------------------------------------
    check(melting_temperature > softening_temperature + 20.0,
          "melting_temperature must exceed softening_temperature by >20 K");
    check(cz_porosity_min > 0.0 && cz_porosity_min < void_fraction,
          "cz_porosity_min must be positive and below the bulk voidage");

    // ---- Gas exit ----------------------------------------------------------
    check(gas_exit_r_max > gas_exit_r_min,
          "gas_exit_r_max must exceed gas_exit_r_min");
    check(gas_exit_r_min >= 0.0, "gas_exit_r_min must be non-negative");

    // ---- Numerics ----------------------------------------------------------
    check(dt > 0.0, "dt must be positive");
    check(max_outer_iter >= 1, "max_outer_iter must be >= 1");
    check(n_darcy_inner >= 1 && n_darcy_inner <= 50,
          "n_darcy_inner must be in [1, 50]");
    const double rels[4] = {pressure_relaxation, energy_relaxation,
                            species_relaxation, solid_relaxation};
    for (double rel : rels)
        check(rel >= 0.05 && rel <= 1.0,
              "relaxation factor out of range [0.05, 1.0]");
    check(convergence_rms > 0.0, "convergence_rms must be positive");
    check(tvd_blend >= 0.0 && tvd_blend <= 1.0,
          "tvd_blend must be in [0, 1]");
    check(log_every >= 1, "log_every must be >= 1");
    check(std::min({ore_layer_voidage, coke_layer_voidage, deadman_voidage}) > 0.05
          && std::max({ore_layer_voidage, coke_layer_voidage, deadman_voidage}) < 0.9,
          "layer and deadman voidages must be in (0.05, 0.9)");
    check(std::min({ore_shape_factor, coke_shape_factor, coke_size_at_tuyere}) > 0.1
          && std::max({ore_shape_factor, coke_shape_factor, coke_size_at_tuyere}) <= 1.0,
          "shape factors and coke_size_at_tuyere must be in (0.1, 1]");
    check(deadman_radius_fraction > 0.0 && deadman_radius_fraction < 1.0,
          "deadman_radius_fraction must be in (0, 1)");
    check(std::min({gangue_sio2_fraction, gangue_al2o3_fraction, ore_moisture_fraction,
                    pci_hydrogen_mass_frac, pci_ash_mass_frac}) >= 0.0
          && gangue_sio2_fraction + gangue_al2o3_fraction <= 1.0,
          "analysis shares must be >= 0, with SiO2 + Al2O3 <= 1");
    check(lining_thickness > 0.0 && lining_conductivity > 0.0 && stave_h_water > 0.0
          && bed_wall_h_contact > 0.0, "wall construction values must be > 0");
    check(burden_inlet_temperature > 250.0 && burden_inlet_temperature < 800.0,
          "burden_inlet_temperature must be in (250, 800) K");
    check(energy_balance_tol_pct > 0.0 && energy_transient_tol > 0.0,
          "energy_balance_tol_pct and energy_transient_tol must be > 0");
    check(gas_exit_r_max > gas_exit_r_min, "gas_exit_r_max must exceed gas_exit_r_min");
    check(std::isfinite(liquid_hearth_htc) && liquid_hearth_htc >= 0.0,
          "liquid_hearth_htc must be finite and non-negative");
    check(std::isfinite(liquid_bed_htc) && liquid_bed_htc >= 0.0,
          "liquid_bed_htc must be finite and non-negative");
}

// ---------------------------------------------------------------------------
double Parameters::blastMassFlow_kg_s() const {
    // Composition of the humidified, oxygen-enriched blast.
    const double x_o2_dry = 0.21 + oxygen_enrichment;
    const double x_n2_dry = 1.0 - x_o2_dry;
    const double n_h2o_per_Nm3 = blast_moisture_gpm3 / (MW_GAS[H2O] * 1000.0);
    const double n_dry_per_Nm3 = 1.0 / MOL_VOL_NTP;
    const double x_h2o = n_h2o_per_Nm3 / (n_h2o_per_Nm3 + n_dry_per_Nm3);
    const double x_dry = 1.0 - x_h2o;

    const double mw_mix = x_n2_dry * x_dry * MW_GAS[N2]
                        + x_o2_dry * x_dry * MW_GAS[O2]
                        + x_h2o * MW_GAS[H2O];
    const double mol_s = blast_rate_Nm3_min / 60.0 / MOL_VOL_NTP;
    return mol_s * mw_mix;
}

double Parameters::totalBurden_kg_s() const {
    return coke_rate_kg_s + ore_rate_kg_s + flux_rate_kg_s;
}

// The slag's CaO/SiO2 as the charge supplies it, before any silica is
// reduced -- the same sources and shares PlantOutput uses for the slag.
double Parameters::chargeBasicityB2() const {
    const double Fe_in   = ore_rate_kg_s * ore_fe_content_mass;
    const double n_Fe    = Fe_in / 0.055845;
    const double n_FeO   = n_Fe * ore_feo_fraction;
    const double m_FeO   = n_FeO * 0.0718444;
    const double m_Fe2O3 = 0.5 * (n_Fe - n_FeO) * 0.1596882;
    const double ore_gangue = std::max(ore_rate_kg_s - m_Fe2O3 - m_FeO, 0.0);
    const double hm_t_s  = Fe_in / 0.945 / 1000.0;
    const double ash     = coke_rate_kg_s * coke_ash_fraction
                         + pci_rate_kg_tHM * hm_t_s * pci_ash_mass_frac;
    const double sio2 = ore_gangue * gangue_sio2_fraction + ash * 0.50;
    const double cao  = ore_gangue * std::max(1.0 - gangue_sio2_fraction
                                              - gangue_al2o3_fraction, 0.0) * 0.65
                      + flux_rate_kg_s * flux_cao_fraction;
    return cao / std::max(sio2, 1e-6);
}

double Parameters::workingVolume_m3() const {
    // Volume of revolution of the four-zone wall profile, integrated
    // analytically band by band.  A truncated cone of radii r0 -> r1 over a
    // height h has volume  pi h (r0^2 + r0 r1 + r1^2) / 3.
    auto frustum = [](double r0, double r1, double h) {
        return PI * h * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0;
    };
    const double h_stack = furnace_height - hearth_height - bosh_height
                         - belly_height;
    double V = 0.0;
    V += PI * hearth_radius * hearth_radius * hearth_height;     // hearth: straight
    V += frustum(hearth_radius, bosh_radius, bosh_height);       // bosh
    V += frustum(bosh_radius, belly_radius, belly_height);       // belly
    V += frustum(belly_radius, stack_top_radius, h_stack);       // stack
    return V;
}

double Parameters::oreToCokeAt(double r_over_R) const {
    // Smooth radial blend between the axis and wall ore/coke ratios.
    //
    // Real charging produces a monotone O/C profile that rises from the centre
    // (where coke is deliberately concentrated to keep the deadman gas-permeable)
    // towards the wall.  A power law in normalised radius captures the shape
    // with one intuitive parameter: power 1 is linear, higher powers push the
    // ore-rich band closer to the wall.
    const double s = r_over_R < 0.0 ? 0.0 : (r_over_R > 1.0 ? 1.0 : r_over_R);
    const double blend = std::pow(s, oc_profile_power);
    double oc = oc_ratio_center + blend * (oc_ratio_wall - oc_ratio_center);

    // Central coke chimney: inside the innermost band the charge is nearly
    // pure coke, which is what keeps the centre of a modern furnace open.
    if (central_coke_fraction > 0.0) {
        const double r_core = std::sqrt(central_coke_fraction);
        if (s < r_core) {
            const double w = s / std::max(r_core, 1e-9);
            oc *= (0.15 + 0.85 * w * w);
        }
    }
    return std::max(oc, 0.05);
}

}  // namespace bf2d

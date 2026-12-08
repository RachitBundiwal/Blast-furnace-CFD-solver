// -----------------------------------------------------------------------------
//  PlantOutput.hpp -- predicted furnace output from the converged field.
//
//  The Python postprocessor reported nine numbers, of which several were not
//  what their name claimed ("raceway_flame_T_C" was the blast temperature; the
//  gas utilisation was pinned at 99.99% by the irreversible kinetics).  None of
//  them described the product.
//
//  A blast furnace exists to produce hot metal of a given temperature and
//  analysis, at a given rate, for a given fuel input.  Those are the numbers an
//  operator sets targets against, so those are the numbers this module
//  predicts:
//
//    PRODUCTION    hot metal rate, productivity, slag rate
//    QUALITY       hot metal temperature, [C], [Si], [S]; slag basicity
//    FUEL          coke rate, PCI rate, total fuel rate, replacement ratio
//    GAS           top-gas composition, temperature, volume, calorific value,
//                  eta_CO and eta_H2
//    PROCESS       direct-reduction degree, solution-loss carbon, RAFT,
//                  cohesive-zone position, pressure drop, permeability
//    BALANCES      Fe, C, O and energy closure, each with an explicit error
//
//  The balance errors are reported, not hidden.  A model whose carbon balance
//  closes to 0.3% is telling you something quite different from one that closes
//  to 30%, and the difference must be visible.
//
//  References
//  ----------
//  * Rist, A. & Meysson, N., JOM 19 (1967) 50-59 -- the operating diagram whose
//    coordinates this module reproduces.
//  * Geerdes, M. et al., "Modern Blast Furnace Ironmaking", 3rd ed. (2015).
//  * Sosinsky, D.J. & Sommerville, I.D., "The composition and temperature
//    dependence of the sulfide capacity of metallurgical slags",
//    Metall. Trans. B 17 (1986) 331-337.
//  * Turkdogan, E.T., "Fundamentals of Steelmaking", IOM (1996), Ch. 5 --
//    carbon saturation and silicon transfer.
// -----------------------------------------------------------------------------
#pragma once

#include <map>
#include <string>
#include <vector>

#include "bf2d/Fields.hpp"
#include "bf2d/Mesh.hpp"
#include "bf2d/Parameters.hpp"
#include "bf2d/Raceway.hpp"

namespace bf2d {

struct PlantPrediction {
    // ---- Production --------------------------------------------------------
    double hot_metal_kg_s        = 0.0;
    double hot_metal_t_per_day   = 0.0;
    double productivity_t_m3_day = 0.0;   // per m^3 of working volume
    double slag_kg_s             = 0.0;
    double slag_rate_kg_tHM      = 0.0;

    // ---- Hot metal quality -------------------------------------------------
    // Descent flux: the mixing-cup temperature of the iron and slag leaving
    // the hearth floor of the domain (what runs into the hearth).  Otherwise
    // the pool average below.
    double hot_metal_temperature_C = 0.0;    // as tapped (after the sump)
    double hearth_inlet_temperature_C = 0.0; // iron + slag leaving the domain floor
    double hearth_pool_temperature_C = 0.0;  // volume mean of the pool cells
    double hm_carbon_pct         = 0.0;
    double hm_silicon_pct        = 0.0;
    double hm_sulphur_pct        = 0.0;
    double hm_manganese_pct = 0.0, hm_phosphorus_pct = 0.0;   // from the charge
    double metallization_pct     = 0.0;   // at the bottom of the shaft

    // ---- Slag --------------------------------------------------------------
    double slag_basicity_B2      = 0.0;   // CaO / SiO2
    double slag_basicity_B4      = 0.0;   // (CaO+MgO) / (SiO2+Al2O3)
    double slag_temperature_C    = 0.0;
    double sulphur_partition_Ls  = 0.0;

    // ---- Fuel --------------------------------------------------------------
    double coke_rate_kg_tHM      = 0.0;
    double pci_rate_kg_tHM       = 0.0;
    double total_fuel_kg_tHM     = 0.0;
    double replacement_ratio     = 0.0;   // kg coke saved per kg coal
    double solution_loss_C_kg_tHM = 0.0;
    // Where the carbon goes [kg C/tHM] (Jiao et al. 2025, Fig. 9): burnt at the
    // tuyeres (coke, coal), gasified by CO2/H2O, direct reduction of molten
    // FeO, SiO2 reduction, dissolved in the metal.  The middle three make
    // the solution loss above.
    double c_raceway_coke_kg_tHM = 0.0, c_raceway_coal_kg_tHM = 0.0, c_gasified_kg_tHM = 0.0;
    double c_direct_reduction_kg_tHM = 0.0, c_silicon_kg_tHM = 0.0, c_carburisation_kg_tHM = 0.0;

    // ---- Top gas -----------------------------------------------------------
    double top_gas_temperature_C = 0.0;
    double top_gas_Nm3_s         = 0.0;
    double top_gas_Nm3_tHM       = 0.0;
    double top_gas_CV_kJ_Nm3     = 0.0;   // lower heating value
    double eta_CO_pct            = 0.0;   // CO2 / (CO + CO2)
    double eta_H2_pct            = 0.0;   // H2O / (H2 + H2O)
    double x_top_CO = 0.0, x_top_CO2 = 0.0, x_top_H2 = 0.0;
    double x_top_N2 = 0.0, x_top_H2O = 0.0;

    // ---- Process state -----------------------------------------------------
    double raft_C                = 0.0;
    double direct_reduction_degree = 0.0;  // fraction of O removed by carbon
    double cz_bottom_m           = 0.0;    // elevation of the cohesive-zone root
    double cz_top_m              = 0.0;    // elevation of its apex
    double cz_thickness_m        = 0.0;
    double pressure_drop_bar     = 0.0;
    double blast_pressure_bar    = 0.0;
    double permeability_index    = 0.0;    // blast volume / pressure drop
    double raceway_depth_m       = 0.0;
    double gas_residence_time_s  = 0.0;
    double solid_residence_time_h = 0.0;
    double T_max_gas_C           = 0.0;
    double T_max_solid_C         = 0.0;
    double thermal_reserve_T_C   = 0.0;    // plateau temperature in the shaft
    double thermal_reserve_height_m = 0.0; // height the plateau (100 K band) spans
    double heat_loss_MW          = 0.0;

    // ---- Balance closure (percent error; small is good) --------------------
    double fe_balance_error_pct     = 0.0;
    double carbon_balance_error_pct = 0.0;
    double oxygen_balance_error_pct = 0.0;
    double mass_balance_error_pct   = 0.0;
    double energy_balance_error_pct = 0.0;
    double energy_in_MW             = 0.0;
    double energy_out_MW            = 0.0;
    double net_reaction_heat_MW     = 0.0;   // +ve = chemistry is a net source

    // ---- Explicitly named residual streams --------------------------------
    // Both should be small.  A large value is a statement about the operating
    // point, not about the numerics: surplus coke means more is charged than
    // the blast can consume, and unburnt char means the coal is not getting
    // enough residence time in the raceway.
    double surplus_coke_kg_tHM      = 0.0;   // coke reaching the hearth unconsumed
    // Iron leaving the bottom of the domain still bound as oxide, as a share of
    // the iron charged.  Only measurable with a carried solid inventory; with
    // the per-iteration rebuild there is no conserved floor flux to measure.
    double unreduced_iron_pct       = 0.0;
    // FeO in the slag stream implied by that, wt %.  Plant tapped slag is
    // typically under 1 %.  Both are as TAPPED: after the hearth sump has
    // reduced Parameters::hearth_feo_reduction of what enters it.
    double slag_FeO_pct             = 0.0;
    // ... and as it enters the hearth (the domain floor, ~ tuyere level).
    double slag_FeO_hearth_inlet_pct = 0.0;
    // Coke the charge does NOT supply but the furnace consumes [kg coke/tHM]:
    // raceway combustion + solution loss + direct reduction + dissolution,
    // less what the coke rate delivers.  With the per-iteration inventory
    // rebuild the solver silently manufactures this coke; with a carried
    // inventory it shows up as a raceway sink the bed cannot meet.  Either way
    // the carbon balance is out by about this amount, and the operating point
    // is not a feasible steady state as specified -- it needs this much more
    // coke (or correspondingly less blast).
    double coke_deficit_kg_tHM      = 0.0;
    // Largest per-phase rate of solid-inventory change at the final iteration,
    // as % of the charge rate, summed over cells in absolute value.  With a
    // carried inventory (--persist-solids / --persist-coke) it must vanish at
    // a steady state and is part of convergence.  Under the default
    // per-iteration rebuild it measures how far the rebuild disagrees with the
    // transport cell by cell -- large (~280 % at the reference case) and NOT a
    // convergence measure in that mode.
    double solid_transient_pct      = 0.0;
    // Heat still entering or leaving pseudo-time storage at the final
    // iteration, all cells, absolute, as % of the enthalpy entering through
    // the tuyeres.  Zero only at a true steady state.  A row with this above
    // ~1 % is a snapshot of a field still moving, whatever the residuals say.
    double energy_transient_pct     = 0.0;
    double unburnt_char_kg_tHM      = 0.0;   // PCI carbon not burnt in the raceway

    // ---- Warnings raised by plausibility checks ---------------------------
    std::vector<std::string> warnings;

    std::map<std::string, double> asMap() const;
};

// Compute the full prediction from a converged field.
PlantPrediction predictPlantOutput(const Fields& f, const Mesh& mesh,
                                   const Parameters& p, const Raceway& rw,
                                   double wall_loss_W);

}  // namespace bf2d

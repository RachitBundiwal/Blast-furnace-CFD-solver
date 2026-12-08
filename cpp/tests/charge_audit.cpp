// ---------------------------------------------------------------------------
//  charge_audit -- is the default operating point self-consistent?
//
//  Gas utilisation is not a kinetic outcome.  Given the carbon and oxygen that
//  reach the gas phase, it is fixed by an atom balance:
//
//      n_CO + n_CO2  = C_gas
//      n_CO + 2n_CO2 = O_gas      =>  eta_CO = O_gas/C_gas - 1
//
//  So if the model's eta_CO sits below plant range, the charge's oxygen-to-
//  carbon ratio is the thing to look at, not the reaction rates.  This prints
//  the blast the raceway actually needs against the blast the defaults supply.
//
//  Build:  g++ -std=c++17 -O2 -Iinclude tests/charge_audit.cpp \
//              build/Parameters.o build/Thermo.o -o build/charge_audit
// ---------------------------------------------------------------------------
#include <cstdio>

#include "bf2d/Parameters.hpp"
#include "bf2d/Constants.hpp"

using namespace bf2d;

int main() {
    Parameters p;                      // the shipped defaults

    const double hm_kg_s = p.ore_rate_kg_s * p.ore_fe_content_mass / 0.945;
    const double hm_t_day = hm_kg_s * 86.4;
    const double pci_kg_s = p.pci_rate_kg_tHM * hm_kg_s / 1000.0;

    std::printf("=== Default charge ===\n");
    std::printf("  ore            %8.2f kg/s   Fe %.3f\n",
                p.ore_rate_kg_s, p.ore_fe_content_mass);
    std::printf("  coke           %8.2f kg/s   fixed C %.3f\n",
                p.coke_rate_kg_s, p.coke_fixed_carbon);
    std::printf("  PCI            %8.2f kg/s   C %.3f  burnout %.3f\n",
                pci_kg_s, p.pci_carbon_mass_frac, p.pci_burnout);
    std::printf("  flux           %8.2f kg/s   CO2 frac %.3f\n",
                p.flux_rate_kg_s, p.flux_co2_fraction);
    std::printf("  hot metal      %8.2f kg/s = %.0f t/day\n", hm_kg_s, hm_t_day);
    std::printf("  coke rate      %8.0f kg/tHM\n", p.coke_rate_kg_s / hm_kg_s * 1000.0);
    std::printf("  total fuel     %8.0f kg/tHM\n",
                (p.coke_rate_kg_s + pci_kg_s) / hm_kg_s * 1000.0);

    // ---- Carbon reaching the raceway -----------------------------------
    const double C_in = p.coke_rate_kg_s * p.coke_fixed_carbon
                      + pci_kg_s * p.pci_carbon_mass_frac * p.pci_burnout;
    const double C_dissolved = hm_kg_s * 0.047;

    std::printf("\n=== Blast sizing, from tuyere carbon ===\n");
    std::printf("  carbon charged        %7.3f kg/s = %.0f kg/tHM\n",
                C_in, C_in / hm_kg_s * 1000.0);
    std::printf("  dissolved in metal    %7.3f kg/s\n", C_dissolved);

    const double x_o2     = 0.21 + p.oxygen_enrichment;
    const double n_h2o_pm = p.blast_moisture_gpm3 / (MW_GAS[H2O] * 1000.0);
    const double n_dry_pm = 1.0 / MOL_VOL_NTP;
    const double x_h2o    = n_h2o_pm / (n_h2o_pm + n_dry_pm);
    const double x_o2_wet = x_o2 * (1.0 - x_h2o);

    // Sweep the solution-loss assumption: it is the one term in the sizing
    // that the solver predicts rather than the charge fixing, and the answer
    // is sensitive to it.
    std::printf("\n  %-18s %10s %12s %12s\n",
                "solution loss", "C_tuyere", "blast", "blast");
    std::printf("  %-18s %10s %12s %12s\n",
                "[kg/tHM]", "[kg/s]", "[Nm3/min]", "[Nm3/tHM]");
    for (double sl : {40.0, 58.0, 80.0, 110.0, 150.0}) {
        const double C_sl = sl * hm_kg_s / 1000.0;
        const double C_tuy = C_in - C_dissolved - C_sl;
        const double n_O2 = 0.5 * C_tuy / MW_SOLID[C_coke];
        const double n_bl = n_O2 / x_o2_wet;
        const double Nm3_min = n_bl * MOL_VOL_NTP * 60.0;
        std::printf("  %-18.0f %10.3f %12.0f %12.0f\n",
                    sl, C_tuy, Nm3_min, Nm3_min * 1440.0 / hm_t_day);
    }

    const double supplied = p.blast_rate_Nm3_min;
    std::printf("\n  DEFAULT SUPPLIED       %21.0f %12.0f\n",
                supplied, supplied * 1440.0 / hm_t_day);
    std::printf("  plant practice         %21s %12s\n", "-", "1100-1400");

    // ---- What eta_CO does that O/C imply? ------------------------------
    std::printf("\n=== Implied gas utilisation ===\n");
    const double n_blast = supplied / 60.0 / MOL_VOL_NTP;
    const double n_O_blast = 2.0 * n_blast * x_o2_wet;

    const double n_Fe = p.ore_rate_kg_s * p.ore_fe_content_mass / MW_SOLID[Fe_met];
    const double n_Fe_as_FeO = n_Fe * p.ore_feo_fraction;
    // O removed from the ore: one per FeO, 1.5 per Fe in hematite.
    const double n_O_ore = n_Fe_as_FeO + 1.5 * (n_Fe - n_Fe_as_FeO);
    const double n_O_flux = 2.0 * p.flux_rate_kg_s * p.flux_co2_fraction / MW_GAS[CO2];

    const double C_gas = C_in - C_dissolved;
    const double n_C_gas = C_gas / MW_SOLID[C_coke]
                         + p.flux_rate_kg_s * p.flux_co2_fraction / MW_GAS[CO2];
    const double n_O_gas = n_O_blast + n_O_ore + n_O_flux;

    std::printf("  O to gas   %8.1f mol/s  (blast %.1f + ore %.1f + flux %.1f)\n",
                n_O_gas, n_O_blast, n_O_ore, n_O_flux);
    std::printf("  C to gas   %8.1f mol/s\n", n_C_gas);
    std::printf("  O/C        %8.4f\n", n_O_gas / n_C_gas);
    std::printf("  => eta_CO  %8.1f %%   (plant 45-52)\n",
                (n_O_gas / n_C_gas - 1.0) * 100.0);
    std::printf("\n  NOTE: this ignores oxygen leaving as H2O, which lowers the\n");
    std::printf("        figure somewhat -- it is an upper bound on eta_CO.\n");
    return 0;
}

// ---------------------------------------------------------------------------
//  thermo_audit -- print the thermodynamic data the balance is built on, so it
//  can be checked against JANAF / Barin by eye.
//
//  Not a unit test: it asserts nothing.  It exists because the energy balance
//  closes to only ~30% and every aggregate check (top gas, slag, oxygen,
//  carbon) came back clean, which points at a per-species enthalpy rather than
//  a flow.  Reference values are in the comments beside each line.
//
//  Build:  g++ -std=c++17 -O2 -Iinclude tests/thermo_audit.cpp build/Thermo.o \
//              -o build/thermo_audit
// ---------------------------------------------------------------------------
#include <cstdio>

#include "bf2d/Thermo.hpp"
#include "bf2d/Constants.hpp"

using namespace bf2d;

int main() {
    std::printf("=== GAS: Hf at 298.15 K [kJ/mol] (reference in comment) ===\n");
    const char* gname[NGAS] = {"N2", "O2", "CO", "CO2", "H2", "H2O", "CH4"};
    const double gref[NGAS] = {0.0, 0.0, -110.53, -393.51, 0.0, -241.83, -74.87};
    for (int k = 0; k < NGAS; ++k) {
        const double h = thermo::gasHMolar(k, 298.15) / 1000.0;
        std::printf("  %-4s  model %10.2f   ref %10.2f   diff %8.2f\n",
                    gname[k], h, gref[k], h - gref[k]);
    }

    std::printf("\n=== GAS: sensible H(T)-H(298) [kJ/mol] ===\n");
    const double Tg[] = {500.0, 1000.0, 1500.0, 2000.0};
    std::printf("  %-4s %10s %10s %10s %10s\n", "sp", "500K", "1000K", "1500K", "2000K");
    for (int k = 0; k < NGAS; ++k) {
        std::printf("  %-4s", gname[k]);
        for (double T : Tg)
            std::printf(" %10.2f",
                        (thermo::gasHMolar(k, T) - thermo::gasHMolar(k, 298.15)) / 1000.0);
        std::printf("\n");
    }
    std::printf("  ref N2 : 5.91 / 21.46 / 38.41 / 56.14\n");
    std::printf("  ref CO2: 8.31 / 33.40 / 61.71 / 91.45\n");
    std::printf("  ref H2O: 6.92 / 26.00 / 48.15 / 72.79\n");

    std::printf("\n=== SOLID: Hf at 298.15 K [kJ/mol] ===\n");
    const char* sname[NSOLID] = {"Fe2O3", "Fe3O4", "FeO", "Fe_met", "C_coke", "Gangue"};
    const double sref[NSOLID] = {-824.2, -1118.4, -272.0, 0.0, 0.0, -910.7};
    for (int ph = 0; ph < NSOLID; ++ph) {
        const double h = thermo::solidHMolar(ph, 298.15) / 1000.0;
        std::printf("  %-7s  model %10.2f   ref %10.2f   diff %8.2f\n",
                    sname[ph], h, sref[ph], h - sref[ph]);
    }

    std::printf("\n=== SOLID: sensible H(T)-H(298) [kJ/mol] ===\n");
    const double Ts[] = {800.0, 1200.0, 1600.0, 1800.0};
    std::printf("  %-7s %10s %10s %10s %10s\n", "sp", "800K", "1200K", "1600K", "1800K");
    for (int ph = 0; ph < NSOLID; ++ph) {
        std::printf("  %-7s", sname[ph]);
        for (double T : Ts)
            std::printf(" %10.2f",
                        (thermo::solidHMolar(ph, T) - thermo::solidHMolar(ph, 298.15)) / 1000.0);
        std::printf("\n");
    }
    std::printf("  ref Fe_met: 14.4 / 27.0 / 41.3 / 47.4  (incl. alpha-gamma-delta)\n");
    std::printf("  ref C_coke:  6.6 / 14.2 / 22.8 / 27.1\n");
    std::printf("  ref Fe2O3 : 62.8 / 122.0 / 181.4 / 211.0\n");
    std::printf("  ref Gangue(SiO2): 36.0 / 66.9 / 99.6 / 116.2\n");

    std::printf("\n=== Molecular weights [kg/mol] ===\n");
    for (int k = 0; k < NGAS; ++k)
        std::printf("  gas   %-4s %10.6f\n", gname[k], MW_GAS[k]);
    for (int ph = 0; ph < NSOLID; ++ph)
        std::printf("  solid %-7s %10.6f\n", sname[ph], MW_SOLID[ph]);

    std::printf("\n=== Key reaction enthalpies [kJ/mol] at 298 K and 1200 K ===\n");
    for (int r = 0; r < NRXN; ++r) {
        std::printf("  rxn %2d   dH(298) %10.2f   dH(1200) %10.2f\n", r,
                    thermo::reactionDeltaH(r, 298.15) / 1000.0,
                    thermo::reactionDeltaH(r, 1200.0) / 1000.0);
    }
    std::printf("  ref: 3Fe2O3+CO->2Fe3O4+CO2  -47 ; Fe3O4+CO->3FeO+CO2  +19 ;\n");
    std::printf("       FeO+CO->Fe+CO2  -17 ; C+CO2->2CO  +172 ; FeO+C->Fe+CO  +156\n");
    return 0;
}

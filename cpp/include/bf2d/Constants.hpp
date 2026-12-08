// -----------------------------------------------------------------------------
//  Constants.hpp -- physical constants, species indexing and molar masses.
//
//  References
//  ----------
//  * IUPAC 2021 atomic weights
//  * NIST-JANAF Thermochemical Tables (4th ed.)
//  * Turkdogan, E.T. "Physical Chemistry of High Temperature Technology" (1980)
//  * Biswas, A.K. "Principles of Blast Furnace Ironmaking" (1981)
// -----------------------------------------------------------------------------
#pragma once

#include <array>
#include <cstddef>
#include <string>

namespace bf2d {

// ---------------------------------------------------------------------------
// Universal constants (SI)
// ---------------------------------------------------------------------------
constexpr double R_GAS       = 8.31446261815324;   // J/(mol K)
constexpr double SIGMA_SB    = 5.670374419e-8;     // W/(m^2 K^4)
constexpr double G_ACC       = 9.80665;            // m/s^2
constexpr double P_ATM       = 101325.0;           // Pa
constexpr double T_STD       = 273.15;             // K
constexpr double T_REF_THERMO= 298.15;             // K  reference for Hf, S
constexpr double MOL_VOL_NTP = 22.414e-3;          // m^3/mol at 0 C, 1 atm
constexpr double PI          = 3.14159265358979323846;

// ---------------------------------------------------------------------------
// Gas species.  Order is fixed: every per-species array in the solver is
// indexed by these enumerators, so do not reorder without updating the
// NASA-7 tables in Thermo.cpp.
// ---------------------------------------------------------------------------
enum GasSp : int { N2 = 0, O2, CO, CO2, H2, H2O, CH4, NGAS };

// Species actually transported by the PDE solver.  CH4 exists only as a
// raceway/PCI intermediate -- it cracks completely at raceway temperature and
// never survives into the shaft, so transporting it would waste an equation.
constexpr int NGAS_TRANSPORT = 6;

inline const char* gasName(int k) {
    static const char* names[NGAS] = {"N2", "O2", "CO", "CO2", "H2", "H2O", "CH4"};
    return names[k];
}

// Molar masses [kg/mol]
constexpr std::array<double, NGAS> MW_GAS = {
    0.0280134,   // N2
    0.0319988,   // O2
    0.0280101,   // CO
    0.0440095,   // CO2
    0.0020159,   // H2
    0.0180153,   // H2O
    0.0160425    // CH4
};

// ---------------------------------------------------------------------------
// Condensed (burden) phases
// ---------------------------------------------------------------------------
enum SolidPh : int { Fe2O3 = 0, Fe3O4, FeO, Fe_met, C_coke, Gangue, NSOLID };

inline const char* solidName(int k) {
    static const char* names[NSOLID] =
        {"Fe2O3", "Fe3O4", "FeO", "Fe", "C_coke", "gangue"};
    return names[k];
}

// Molar masses [kg/mol].  "gangue" is a lumped SiO2-CaO-Al2O3-MgO mineral
// phase; SiO2 is used as its representative formula unit.
constexpr std::array<double, NSOLID> MW_SOLID = {
    0.1596882,   // Fe2O3
    0.2315326,   // Fe3O4
    0.0718444,   // FeO   (stoichiometric; wustite Fe(0.947)O is handled in Thermo)
    0.0558450,   // Fe
    0.0120107,   // C
    0.0600843    // SiO2 (lumped gangue)
};

// True (skeletal, crystal) densities [kg/m^3].  The original Python code used a
// single hard-coded 1800 kg/m^3 bulk density for every phase, which made solid
// descent velocity and solid thermal inertia independent of composition.  Real
// ore is ~4.5x denser than coke, so a coke-rich centre descends far faster
// than an ore-rich periphery at equal mass flow.
//
// NOTE these are CRYSTAL densities and must not be used directly for a packed
// bed: sinter and pellets carry 25-35% internal pore volume, so their particle
// density is well below the crystal value.  Properties::bedBulkDensity applies
// that correction.  Skipping it makes the burden about 40% too heavy, which
// shows up as a burden residence time near 12 hours against a plant 6-8, and
// as reduction that always runs to completion because it has half again as
// long to do it in.
constexpr std::array<double, NSOLID> RHO_TRUE_SOLID = {
    5240.0,   // Fe2O3 hematite
    5170.0,   // Fe3O4 magnetite
    5700.0,   // FeO   wustite
    7870.0,   // Fe    metallic
    1050.0,   // coke  (ALREADY an apparent density incl. internal porosity)
    2650.0    // gangue / slag-forming minerals
};

// Which phases are porous mineral particles whose crystal density has to be
// corrected to a particle density.  Coke is already entered as apparent.
constexpr std::array<bool, NSOLID> IS_POROUS_PARTICLE =
    {true, true, true, false, false, true};

// Fe atoms per formula unit -- used by the iron balance in PlantOutput.
constexpr std::array<double, NSOLID> FE_PER_FORMULA = {2.0, 3.0, 1.0, 1.0, 0.0, 0.0};
// O atoms bound to iron per formula unit -- used for the oxygen/Rist balance.
constexpr std::array<double, NSOLID> O_PER_FORMULA  = {3.0, 4.0, 1.0, 0.0, 0.0, 0.0};

// ---------------------------------------------------------------------------
// Reaction set.  Every rate in Kinetics is indexed by these enumerators.
// ---------------------------------------------------------------------------
enum RxnId : int {
    RX_C_O2 = 0,     // C  + O2      -> CO2          full combustion
    RX_C_HALF_O2,    // C  + 1/2 O2  -> CO           partial combustion (raceway)
    RX_HEM_CO,       // 3Fe2O3 + CO  -> 2Fe3O4 + CO2
    RX_MAG_CO,       //  Fe3O4 + CO  -> 3FeO   + CO2
    RX_WUS_CO,       //  FeO   + CO  ->  Fe    + CO2
    RX_HEM_H2,       // 3Fe2O3 + H2  -> 2Fe3O4 + H2O
    RX_MAG_H2,       //  Fe3O4 + H2  -> 3FeO   + H2O
    RX_WUS_H2,       //  FeO   + H2  ->  Fe    + H2O
    RX_BOUDOUARD,    //  C + CO2     -> 2CO          solution loss
    RX_WATER_GAS,    //  C + H2O     -> CO + H2
    RX_WGS,          //  CO + H2O   <-> CO2 + H2     (signed)
    RX_DIRECT_RED,   //  FeO + C     -> Fe + CO      direct reduction
    RX_SIO2_RED,     //  SiO2 + 2C   -> [Si] + 2CO   silicon transfer (net)
    NRXN
};

inline const char* rxnName(int k) {
    static const char* names[NRXN] = {
        "C_O2", "C_halfO2", "Fe2O3_CO", "Fe3O4_CO", "FeO_CO",
        "Fe2O3_H2", "Fe3O4_H2", "FeO_H2", "Boudouard", "WaterGas",
        "WGS", "DirectReduction", "SiO2_reduction"
    };
    return names[k];
}

// ---------------------------------------------------------------------------
// Numerical floors and physical clamps
// ---------------------------------------------------------------------------
constexpr double T_MIN_PHYSICAL = 250.0;    // K
constexpr double T_MAX_PHYSICAL = 2800.0;   // K  (raceway flame ceiling)
constexpr double P_MIN_PHYSICAL = 5.0e4;    // Pa
constexpr double P_MAX_PHYSICAL = 1.0e6;    // Pa
constexpr double EPS_MASS       = 1.0e-12;
constexpr double EPS_MOLE       = 1.0e-12;
constexpr double TINY           = 1.0e-30;

}  // namespace bf2d

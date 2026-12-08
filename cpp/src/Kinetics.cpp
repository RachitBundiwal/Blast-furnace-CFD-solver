#include "bf2d/Kinetics.hpp"

#include <algorithm>
#include <cmath>

#include "bf2d/Array2D.hpp"
#include "bf2d/Properties.hpp"
#include "bf2d/Thermo.hpp"

namespace bf2d {

namespace {

// ---------------------------------------------------------------------------
// Interfacial chemical rate constants for the three reduction stages [m/s].
//   k = A exp(-Ea / R T)
// Values from the Muchi/Hara set as reproduced by Yagi (1993) and Austin et
// al. (1997).  These are surface rate constants referenced to the reaction
// interface area, which is what the shrinking-core expression below expects.
// ---------------------------------------------------------------------------
struct ArrheniusPair { double A; double Ea; };

//
// The wustite stage (both gases) now follows Takenaka, Kimura, Narita &
// Kaneko, Comput. Chem. Eng. 10 (1986) 67, whose magnetite stage this set
// already matches to within 3 %.  It used to carry an activation energy of
// 114 kJ/mol for CO (102 for H2) -- the HEMATITE stage's value in that set --
// which made gas reduction of wustite 5-25x too slow across 900-1200 K, the
// very range of the shaft, and made it collapse as the shaft cooled: at a
// steady state the wustite then reached the bosh, direct reduction took
// 0.41 of the load, and the furnace chilled with a third of its iron
// unreduced.  60-75 kJ/mol is the usual finding for chemically controlled
// reduction of wustite.
const ArrheniusPair K_RED_CO[3] = {
    {2.57e2, 6.53e4},   // Fe2O3 -> Fe3O4
    {2.57e1, 7.30e4},   // Fe3O4 -> FeO
    {1.70e1, 6.95e4}    // FeO   -> Fe      (Takenaka et al. 1986)
};

// Hydrogen reduction is intrinsically faster than CO reduction (smaller
// molecule, faster pore diffusion) by roughly a factor of two to three at
// blast-furnace temperature.
const ArrheniusPair K_RED_H2[3] = {
    {1.60e2, 5.30e4},
    {4.00e1, 6.60e4},
    {3.00e1, 6.36e4}    // FeO -> Fe      (Takenaka et al. 1986)
};

// Coke gasification.  A in mol/(m^2 s bar), Ea in J/mol.
//
// Reported pre-exponentials for coke gasification span orders of magnitude
// between coke types and test methods, so this one is fixed by the duty it has
// to perform: the solution-loss carbon of a working furnace, 80-150 kg/tHM.
// That figure is not a detail.  Solution loss is the furnace's main endothermic
// load below the cohesive zone, and it is what holds the bosh at tapping
// temperature instead of letting it run away; it also supplies the CO that
// finishes reducing wustite once the shaft gas has been spent.
const ArrheniusPair K_BOUDOUARD = {1.40e10, 2.40e5};
const ArrheniusPair K_WATER_GAS = {3.00e10, 2.30e5};

// Langmuir-Hinshelwood adsorption constants for solution loss [1/bar].
//
// CO chemisorbs on the carbon surface and blocks the sites CO2 needs, which is
// why solution loss is far slower in a CO-rich gas than its bare Arrhenius rate
// suggests.  Adsorption is exothermic, so the coverage -- and with it the
// inhibition -- falls as temperature rises:
//
//     K_ads(T) = K_ads(T_ref) * exp( -dH_ads/R * (1/T - 1/T_ref) )
//
// with dH_ads about -60 kJ/mol for CO on carbon.  Holding K constant, as a
// single tabulated number does, gets the temperature selectivity of solution
// loss exactly backwards in both directions at once: it over-inhibits the bosh,
// where the reaction should run hard and absorb heat, and under-inhibits the
// shaft, where gasifying coke wastes it.  The consequence downstream is a
// direct-reduction degree around 0.15 instead of 0.3, a bosh that runs hot
// because its main endothermic load is missing, and CO2 surviving up out of the
// bosh when a real furnace sends nearly none.
const double K_ADS_CO_REF  = 20.0;    // at T_REF_ADS
const double K_ADS_CO2_REF =  2.0;
const double T_REF_ADS     = 1200.0;  // K
const double DH_ADS_CO     = -60000.0;  // J/mol, exothermic
const double DH_ADS_CO2    = -45000.0;

inline double adsorptionK(double K_ref, double dH_ads, double T) {
    const double Ts = std::max(T, 400.0);
    const double e = -dH_ads / R_GAS * (1.0 / Ts - 1.0 / T_REF_ADS);
    // Bound the exponent: at shaft temperatures the raw expression is large and
    // the inhibition saturates physically long before the maths does.
    const double ee = (e > 4.0) ? 4.0 : ((e < -4.0) ? -4.0 : e);
    return K_ref * std::exp(ee);
}

// Coke combustion surface kinetics [m/s].  At raceway temperature this is
// enormous compared with the gas-film coefficient, so combustion ends up
// transport-controlled -- which is the physical reality and the reason oxygen
// disappears within about a metre of the tuyere nose.
const ArrheniusPair K_COMBUSTION = {2.00e3, 1.10e5};

// Homogeneous water-gas shift [1/s at reference concentration].
const ArrheniusPair K_WGS_HOM = {5.00e6, 1.10e5};

// FeO(l) + C -> Fe + CO in the dripping zone.  Interfacial rate constant
// [m/s]; the activation energy is high because the process needs both a molten
// slag-metal film and carbon dissolution at the coke surface.
//
// Measured, not assumed: raising this pre-exponential by 2.5x moves the
// direct-reduction degree by less than 0.001.  The reaction is limited by how
// much wustite reaches the dripping zone, not by how fast it can react there,
// so calibrating it is pointless until the burden stops arriving fully
// metallized.  Left at the literature-order value.
const ArrheniusPair K_DIRECT_RED = {6.00e6, 2.30e5};

// SiO2 + C -> SiO + CO.  Only meaningful above ~1750 K, in and around the
// raceway and the deadman coke.
//
// The pre-exponential is CALIBRATED, not measured: it is set so that a
// reference furnace transfers enough SiO to give roughly 0.5 wt% Si in hot
// metal, which is the target most plants run to.  Silicon transfer involves
// SiO generation, gas-phase transport and absorption by falling droplets,
// and no single rate constant captures all three from first principles.
// This is the least certain number in the model and the first thing to
// recalibrate against tap analyses.
const ArrheniusPair K_SIO2 = {8.00e5, 3.60e5};
// Silicon carried into the metal; it travels with the metallic iron phase.
constexpr double MW_SI = 0.0280855;   // kg/mol

inline double arrhenius(const ArrheniusPair& k, double T) {
    return k.A * std::exp(-k.Ea / (R_GAS * std::max(T, 250.0)));
}

// Volume fraction of the solids that is ore (iron-bearing plus its gangue)
// versus coke.  Needed to split the bed interfacial area between the two.
void solidVolumeSplit(const std::array<double, NSOLID>& f,
                      double& phi_ore, double& phi_coke) {
    double v_ore = 0.0, v_coke = 0.0;
    const int ore_ph[5] = {Fe2O3, Fe3O4, FeO, Fe_met, Gangue};
    for (int q = 0; q < 5; ++q) {
        const int ph = ore_ph[q];
        v_ore += std::max(f[ph], 0.0) / RHO_TRUE_SOLID[ph];
    }
    v_coke = std::max(f[C_coke], 0.0) / RHO_TRUE_SOLID[C_coke];
    const double v_tot = v_ore + v_coke;
    if (v_tot < 1e-12) { phi_ore = 0.5; phi_coke = 0.5; return; }
    phi_ore  = v_ore / v_tot;
    phi_coke = v_coke / v_tot;
}

// Smooth availability ramp: 1 when the phase is plentiful, 0 when exhausted.
// Keeps the rate continuous, which matters because a discontinuous source term
// stalls the outer Picard loop.
inline double availability(double f_phase, double floor_val) {
    if (f_phase <= 0.0) return 0.0;
    const double s = f_phase / floor_val;
    return s >= 1.0 ? 1.0 : s * s * (3.0 - 2.0 * s);   // smoothstep
}

}  // namespace

// ===========================================================================
ReductionState reductionState(const std::array<double, NSOLID>& f) {
    ReductionState rs;
    const double n_hem = std::max(f[Fe2O3],  0.0) / MW_SOLID[Fe2O3];
    const double n_mag = std::max(f[Fe3O4],  0.0) / MW_SOLID[Fe3O4];
    const double n_wus = std::max(f[FeO],    0.0) / MW_SOLID[FeO];
    const double n_met = std::max(f[Fe_met], 0.0) / MW_SOLID[Fe_met];

    const double nFe_hem = 2.0 * n_hem;
    const double nFe_mag = 3.0 * n_mag;
    const double nFe_wus = 1.0 * n_wus;
    const double nFe_met = 1.0 * n_met;
    const double Fe_tot = nFe_hem + nFe_mag + nFe_wus + nFe_met;

    rs.n_Fe_total = Fe_tot;
    if (Fe_tot < 1e-12) return rs;

    // Fraction of the iron inventory that has progressed past each stage.
    rs.X_hematite  = (nFe_mag + nFe_wus + nFe_met) / Fe_tot;
    rs.X_magnetite = (nFe_wus + nFe_met) / Fe_tot;
    rs.X_wustite   = nFe_met / Fe_tot;
    rs.metallization = nFe_met / Fe_tot;
    return rs;
}

// ===========================================================================
CellRates computeCellRates(const CellState& st, const Parameters& p, double dt) {
    CellRates out;

    const double T_g = clampd(st.T_g, T_MIN_PHYSICAL, T_MAX_PHYSICAL);
    const double T_s = clampd(st.T_s, T_MIN_PHYSICAL, T_MAX_PHYSICAL);
    const double P   = clampd(st.P, P_MIN_PHYSICAL, P_MAX_PHYSICAL);
    const double P_bar = P / 1.0e5;

    // ---- Gas concentrations [mol/m^3] and partial pressures [bar] ---------
    const double C_tot = P / (R_GAS * T_g);
    double C[NGAS], pp[NGAS];
    for (int k = 0; k < NGAS; ++k) {
        const double xk = std::max(st.x[k], 0.0);
        C[k]  = C_tot * xk;
        pp[k] = P_bar * xk;
    }

    // ---- Bed geometry -----------------------------------------------------
    const double eps = clampd(st.eps, 0.03, 0.95);
    double phi_ore = 0.0, phi_coke = 0.0;
    solidVolumeSplit(st.f, phi_ore, phi_coke);

    const double d_ore  = std::max(st.dp_ore, 3.0e-3);
    const double d_coke = std::max(st.dp_coke, 5.0e-3);
    // External interfacial area per unit bed volume [m^2/m^3]
    double       a_ore  = 6.0 * (1.0 - eps) * phi_ore  / d_ore;
    const double a_coke = 6.0 * (1.0 - eps) * phi_coke / d_coke;

    // ---- Softening seals the ore against the gas --------------------------
    //
    // As ore layers soften they fuse into an impermeable mass and the gas is
    // forced through the coke slits beside them.  The gas-solid contact area
    // for reduction collapses long before the ore is fully molten -- which is
    // precisely why a real burden arrives at the cohesive zone only 30-60%
    // metallized, and why roughly a third of the oxygen has to be removed
    // below it by carbon instead of by gas.
    //
    // Holding the area at its granular value lets the gas keep reducing ore
    // that should already be sealed off.  Everything downstream then follows:
    // the burden is fully metallic before it melts, so it softens late and the
    // cohesive zone never tightens (pressure drop stays a third of plant); no
    // FeO survives, so direct reduction has nothing to work on; and the bosh
    // loses its main endothermic load, so the hearth runs hot.
    const double seal = clampd(1.0 - st.softening, 0.0, 1.0);
    a_ore *= seal * seal;

    const ReductionState rs = reductionState(st.f);

    // ---- Transport coefficients shared by all heterogeneous steps ---------
    const double D_CO  = thermo::binaryDiffusivity(CO,  T_g, P);
    const double D_H2  = thermo::binaryDiffusivity(H2,  T_g, P);

    const double kf_CO  = props::filmMassTransfer(CO,  T_g, P, st.rho_g, st.mu_g,
                                                  st.u_mag, d_ore, eps);
    const double kf_H2  = props::filmMassTransfer(H2,  T_g, P, st.rho_g, st.mu_g,
                                                  st.u_mag, d_ore, eps);
    const double kf_O2  = props::filmMassTransfer(O2,  T_g, P, st.rho_g, st.mu_g,
                                                  st.u_mag, d_coke, eps);

    // Effective pore diffusivity inside the reduced product layer.
    const double tau = std::max(p.ore_particle_tortuosity, 1.0);
    const double De_CO = p.ore_particle_porosity / tau * D_CO;
    const double De_H2 = p.ore_particle_porosity / tau * D_H2;

    // =======================================================================
    //  1.  Three-stage ore reduction by CO and by H2
    //
    //  Shrinking core, resistances in series, referenced to the external
    //  particle surface:
    //
    //      r = a_ore * (C_A - C_B / Keq)
    //          / [ 1/k_film  +  (d_p / 2 D_eff) (1-y)/y  +  1/(k_chem (1+1/Keq) y^2) ]
    //
    //  with y = (1 - X)^(1/3) the dimensionless unreacted-core radius.  The
    //  numerator is the distance from equilibrium: it changes sign and the
    //  reaction stops exactly at the Baur-Glaessner boundary.
    // =======================================================================
    const int   stage_rxn_CO[3] = {RX_HEM_CO, RX_MAG_CO, RX_WUS_CO};
    const int   stage_rxn_H2[3] = {RX_HEM_H2, RX_MAG_H2, RX_WUS_H2};
    const int   stage_phase[3]  = {Fe2O3, Fe3O4, FeO};
    const double stage_X[3] = {rs.X_hematite, rs.X_magnetite, rs.X_wustite};

    // Reduction is a topochemical process: it only proceeds once the oxide is
    // hot enough for the lattice to rearrange.  These onsets follow the
    // classic thresholds and are ramped rather than stepped so the source term
    // stays differentiable.
    const double T_onset[3] = {523.0, 843.0, 923.0};

    for (int s = 0; s < 3; ++s) {
        if (rs.n_Fe_total < 1e-10) break;
        const double X = clampd(stage_X[s], 0.0, 0.999999);
        const double y = clampd(std::pow(std::max(1.0 - X, 1e-9), 1.0 / 3.0),
                                0.02, 1.0);
        const double avail = availability(st.f[stage_phase[s]], 1.0e-3);
        if (avail <= 0.0) continue;

        const double onset = clampd((T_g - T_onset[s]) / 60.0, 0.0, 1.0);
        if (onset <= 0.0) continue;

        // Wustite below ~900 C: the iron it forms grows as a DENSE shell
        // that the reducing gas cannot get through, so the inner wustite
        // waits; above ~1000 C the iron is porous and reduction runs
        // topochemically (Noguchi, Ohno, Maeda, Nishioka & Shimizu, ISIJ Int.
        // 53 (2013) 1350).  The Takenaka constants describe the porous regime.
        // Without the shell, the model metallized a third of its iron by
        // 800 C, the gas reached the wustite equilibrium high in the shaft
        // at 650-700 C, and the chemical and thermal reserve zones formed
        // there instead of at 900-1000 C.  The factor scales the interface
        // and the product-layer conductances alike, rising smoothly from
        // wustite_dense_shell_factor at 800 C to 1 at 1000 C.
        double shell = 1.0;
        if (s == 2) {
            const double t = clampd((T_s - 1073.15) / 200.0, 0.0, 1.0);
            const double g0 = clampd(p.wustite_dense_shell_factor, 1e-3, 1.0);
            shell = g0 + (1.0 - g0) * t * t * (3.0 - 2.0 * t);
        }

        // ---- CO branch ----
        {
            const double Keq = std::max(thermo::equilibriumK(stage_rxn_CO[s], T_g),
                                        1e-12);
            const double driving = C[CO] - C[CO2] / Keq;
            if (driving > 0.0) {
                const double k_chem = arrhenius(K_RED_CO[s], T_g);
                // Reversibility factor -- on the TRANSPORT resistances, not the
                // chemical one.  See the derivation note above the H2 branch.
                const double rev = 1.0 + 1.0 / Keq;
                const double R_film = rev / std::max(kf_CO, 1e-9);
                const double R_diff = rev
                                    * (d_ore / (2.0 * std::max(De_CO * shell, 1e-12)))
                                    * (1.0 - y) / y;
                const double R_chem = 1.0 / std::max(k_chem * shell * y * y, 1e-12);
                const double R_tot = R_film + R_diff + R_chem;
                out.r[stage_rxn_CO[s]] = a_ore * driving / R_tot * avail * onset;
            }
        }
        // ---- H2 branch ----
        {
            const double Keq = std::max(thermo::equilibriumK(stage_rxn_H2[s], T_g),
                                        1e-12);
            const double driving = C[H2] - C[H2O] / Keq;
            if (driving > 0.0) {
                const double k_chem = arrhenius(K_RED_H2[s], T_g);
                // ---- Where the reversibility factor belongs ----------------
                //
                // These reductions are EQUIMOLAR counter-diffusion: one CO in
                // for one CO2 out, one H2 in for one H2O out.  So C_A + C_B is
                // constant along the whole path from bulk gas to reaction
                // interface, and with S = C_A + C_B:
                //
                //   interface driving force = C_Ac - C_Bc/K = C_Ac(1+1/K) - S/K
                //   bulk driving force      = C_Ab - C_Bb/K = C_Ab(1+1/K) - S/K
                //   subtracting:  bulk - interface = (1+1/K)(C_Ab - C_Ac)
                //                                  = (1+1/K) N (R_film + R_diff)
                //   and           interface DF     = N / (k y^2)
                //   therefore     bulk DF = N [ 1/(k y^2) + (1+1/K)(R_film + R_diff) ]
                //
                // The (1+1/K) is the price of pushing the product gas back out
                // through the same film and pores the reactant came in through.
                // It multiplies TRANSPORT, not chemistry -- the equilibrium
                // constant in the driving force already carries the reverse
                // reaction at the interface.
                //
                // Putting it on the chemical term instead, as this did, makes
                // every rate exactly (1+1/K) times too fast: algebraically
                // (1+1/K) * D_wrong == D_right, at every temperature and every
                // conversion.  The damage is stage-selective because it scales
                // with 1/K -- hematite (K ~ 4e4) is untouched, magnetite
                // (K ~ 2.6) runs 1.4x fast, and wustite (K ~ 0.65 at 1100 K
                // falling to 0.34 at 1500 K) runs 2.5-3.9x fast.  That is the
                // one stage whose over-running drives the burden to full
                // metallization before it reaches the cohesive zone, which then
                // starves direct reduction of wustite and leaves the bosh
                // without its main heat sink.
                //
                // It does not move the equilibrium point -- both forms vanish
                // together at C_A = C_B/K -- which is why the Baur-Glaessner
                // regression tests still passed while this was wrong.
                const double rev = 1.0 + 1.0 / Keq;
                const double R_film = rev / std::max(kf_H2, 1e-9);
                const double R_diff = rev
                                    * (d_ore / (2.0 * std::max(De_H2 * shell, 1e-12)))
                                    * (1.0 - y) / y;
                const double R_chem = 1.0 / std::max(k_chem * shell * y * y, 1e-12);
                const double R_tot = R_film + R_diff + R_chem;
                out.r[stage_rxn_H2[s]] = a_ore * driving / R_tot * avail * onset;
            }
        }
    }

    // =======================================================================
    //  2.  Coke combustion in the raceway (transport-limited)
    // =======================================================================
    const double avail_coke = availability(st.f[C_coke], 5.0e-3);
    if (C[O2] > 1e-9 && avail_coke > 0.0) {
        const double k_s = arrhenius(K_COMBUSTION, T_s);
        const double R_tot = 1.0 / std::max(kf_O2, 1e-9) + 1.0 / std::max(k_s, 1e-12);
        const double r_O2 = a_coke * C[O2] / R_tot * avail_coke;   // mol O2/(m^3 s)

        // Product split.  With carbon in large excess and above ~1000 K the
        // Boudouard equilibrium overwhelmingly favours CO, so essentially all
        // the oxygen leaves as CO.  Below that, CO2 is the product.  The
        // blend is centred on the Boudouard turnover temperature rather than
        // the arbitrary 1200-2000 K ramp used before.
        const double f_CO = clampd((T_s - 973.0) / 300.0, 0.0, 1.0);
        // r for RX_C_HALF_O2 is expressed per mole of CO produced, so one mole
        // consumes half a mole of O2 -- hence the factor two.
        out.r[RX_C_HALF_O2] = 2.0 * r_O2 * f_CO;
        out.r[RX_C_O2]      = r_O2 * (1.0 - f_CO);
    }

    // =======================================================================
    //  3.  Solution loss (Boudouard) with Langmuir-Hinshelwood CO inhibition
    // =======================================================================
    if (avail_coke > 0.0 && T_s > 1000.0) {
        const double Kp = thermo::equilibriumK(RX_BOUDOUARD, T_s);   // bar
        const double driving = pp[CO2] - pp[CO] * pp[CO] / std::max(Kp, 1e-12);
        if (driving > 0.0) {
            const double k_b = arrhenius(K_BOUDOUARD, T_s);
            const double K_co  = adsorptionK(K_ADS_CO_REF,  DH_ADS_CO,  T_s);
            const double K_co2 = adsorptionK(K_ADS_CO2_REF, DH_ADS_CO2, T_s);
            const double inhib = 1.0 + K_co * pp[CO] + K_co2 * pp[CO2];
            out.r[RX_BOUDOUARD] = a_coke * k_b * driving / inhib * avail_coke;
        }
    }

    // =======================================================================
    //  4.  Heterogeneous water-gas reaction  C + H2O -> CO + H2
    // =======================================================================
    if (avail_coke > 0.0 && T_s > 950.0) {
        const double Kp = thermo::equilibriumK(RX_WATER_GAS, T_s);
        const double driving = pp[H2O] - pp[CO] * pp[H2] / std::max(Kp, 1e-12);
        if (driving > 0.0) {
            const double k_w = arrhenius(K_WATER_GAS, T_s);
            const double K_co = adsorptionK(K_ADS_CO_REF, DH_ADS_CO, T_s);
            // Hydrogen inhibits the water-gas reaction the same way CO does,
            // and weakens with temperature for the same reason.
            const double K_h2 = adsorptionK(5.0, -40000.0, T_s);
            const double inhib = 1.0 + K_co * pp[CO] + K_h2 * pp[H2];
            out.r[RX_WATER_GAS] = a_coke * k_w * driving / inhib * avail_coke;
        }
    }

    // =======================================================================
    //  5.  Homogeneous water-gas shift  CO + H2O <-> CO2 + H2  (signed)
    // =======================================================================
    {
        const double Keq = std::max(thermo::equilibriumK(RX_WGS, T_g), 1e-12);
        const double k_f = arrhenius(K_WGS_HOM, T_g);
        // Forward minus reverse, written so the rate vanishes at equilibrium
        // and can legitimately run backwards in the cold upper stack.
        out.r[RX_WGS] = k_f * (C[CO] * C[H2O] - C[CO2] * C[H2] / Keq)
                      / std::max(C_tot, 1e-6);
    }

    // =======================================================================
    //  5b.  Direct reduction below the cohesive zone
    //
    //      FeO(l) + C(s) -> Fe(l) + CO(g)      dH = +152 kJ/mol
    //
    //  Once the ore has melted, gas can no longer reach it and the indirect
    //  route above is shut off by the seal factor.  What remains is contact
    //  between the liquid FeO and the coke it drains over.  This is the real
    //  direct-reduction path, it accounts for a quarter to a half of all the
    //  oxygen removed in an operating furnace, and it is the largest single
    //  heat sink in the bosh.
    //
    //  This does NOT double count against the Boudouard-coupled route.  The
    //  two are separated in space by construction: the indirect pair operates
    //  where the ore is still granular and the gas can reach it, this one only
    //  where the ore has melted and the gas cannot.
    // =======================================================================
    // Gated on the SOFTENING degree, the same variable that closes the gas
    // route above -- so the two hand off continuously.
    //
    // Gating this on in_dripping instead (fully past the liquidus) left a
    // 337 K dead band: the ore was already sealed against the gas at the
    // solidus, but direct reduction did not open until the liquidus, so the
    // wustite in between had no reduction path at all and simply descended.
    // Physically there is no such gap -- FeO-rich primary slag forms as soon
    // as softening begins and immediately starts reacting with the coke it is
    // resting on.
    //
    // Opened by a smooth ramp, not a step.  With a rate constant this large,
    // a cell that crossed sigma = 0.10 went from no direct reduction to nearly
    // complete reduction at once, and cells sitting on the threshold switched
    // between the two every iteration: their temperature barely moved but
    // their endotherm (-7.5e5 W/m3) did, which kept ~17 MW sloshing through
    // the pseudo-time storage and the run from ever converging.  The softening
    // ramp spans sigma 0.05-0.35: primary slag forms progressively through
    // the softening range, and over the narrower 0.05-0.15 a cell at its foot
    // still flip-flopped -- a 2.7 K move shifted sigma by 0.01 and the
    // endotherm by a factor of four.
    {
        auto smooth = [](double t) {
            const double c = clampd(t, 0.0, 1.0);
            return c * c * (3.0 - 2.0 * c);
        };
        const double g_soft = smooth((st.softening - 0.05) / 0.30);
        const double g_T    = smooth((T_s - 1150.0) / 100.0);
        const double gate   = g_soft * g_T;
        const double f_wus = std::max(st.f[FeO], 0.0);
        const double avail_wus = availability(f_wus, 2.0e-3);
        if (gate > 0.0 && avail_wus > 0.0 && avail_coke > 0.0) {
            // Fraction of the ore that has melted and is wetting the coke.
            // Below the liquidus that is the softening degree; once fully
            // draining, the hold-up sets it instead.
            const double wet = clampd(std::max(st.softening,
                                               st.liquid_holdup / 0.10),
                                      0.0, 1.0);
            const double k_dr = arrhenius(K_DIRECT_RED, T_s);
            out.r[RX_DIRECT_RED] = gate * a_coke * wet * k_dr
                                 * (f_wus * st.rho_s_bulk / MW_SOLID[FeO])
                                 * avail_wus * avail_coke;
        }
    }

    // =======================================================================
    //  6.  Silicon transfer, net:  SiO2 + 2C -> [Si] + 2CO
    //
    //  SiO2 + C -> SiO(g) + CO in the hot coke bed; the dripping metal
    //  absorbs part of the SiO (SiO + [C] -> [Si] + CO), and the rest is
    //  re-oxidised higher up and returns to the slag.  SiO is not a
    //  transported species, so the reaction is carried net, for the share
    //  that reaches the metal: hotter metal takes up more, a more basic slag
    //  holds its silica back.
    //
    //  It used to be carried as the whole generation, SiO2 + C -> SiO + CO,
    //  with the SiO's mass put into the gas and no SiO anywhere; and the
    //  generation was recorded for the hot-metal silicon BEFORE the depletion
    //  limiter cut it.  [Si] read 0.62 % off 29 mol/s of SiO while the field
    //  made 11, and the slag lost the silica of all 29: B2 1.43 for 1.2.
    // =======================================================================
    if (T_s > 1700.0 && avail_coke > 0.0) {
        const double f_sio2 = std::max(st.f[Gangue], 0.0) * p.gangue_sio2_fraction;
        if (f_sio2 > 1e-6) {
            const double k_si = arrhenius(K_SIO2, T_s);
            // First order in SiO2 activity, inhibited by the CO already present.
            const double rate = k_si * f_sio2 * st.rho_s_bulk / MW_SOLID[Gangue]
                              / (1.0 + 3.0 * pp[CO]);
            const double T_m = (st.T_liq > 0.0) ? st.T_liq : T_s;
            const double eta_si = clampd(0.35 + 0.0009 * (T_m - 1673.15)
                                         - 0.16 * (st.slag_B2 - 1.0), 0.05, 0.85);
            out.r[RX_SIO2_RED] = eta_si * std::min(rate, 1.0);
        }
    }

    // =======================================================================
    //  7.  Depletion limiter -- JOINT across every reaction sharing a reactant
    //
    //  Capping each reaction separately against the full inventory is wrong
    //  whenever more than one of them consumes the same thing.  Three
    //  reactions consume wustite -- reduction by CO, by H2, and direct
    //  reduction by carbon -- and if each may independently take the whole
    //  pool, together they take it three times.  The model then strips more
    //  oxygen than the burden carries (11% more, in the case that exposed
    //  this), and the carbon and oxygen balances open up by a similar margin
    //  with nothing local to point at.
    //
    //  So demand is summed per reactant first, and every reaction competing
    //  for a reactant in short supply is scaled by the same factor.  Scaling
    //  whole reactions rather than clipping individual reactants is what keeps
    //  the stoichiometry -- and therefore the mass balance -- exact.
    //
    //  In a converged solution this is inactive; it exists to keep early
    //  transients bounded.
    // =======================================================================
    {
        (void)dt;
        const double rho_s = std::max(st.rho_s_bulk, 1.0);

        // Molar availability per unit volume per second: the inventory present
        // divided by how long it stays.  Tying this to a pseudo-time step
        // instead is not merely arbitrary, it is inconsistent, because the
        // solver marches the gas and the solids at steps four orders of
        // magnitude apart.  Sized on the gas step, the cap let the solid phases
        // be consumed roughly a third faster than the burden could deliver
        // them, and the model stripped more oxygen than it charged.
        const double tau_s = clampd(st.tau_solid, 1.0, 1.0e6);
        const double tau_g = clampd(st.tau_gas,   1.0e-3, 1.0e3);

        // Amount present: never more than the transported inventory, and never
        // more than physically packs into the bed (a slow deadman column
        // carries an inventory well above packing as a velocity artefact,
        // and must not react as if it held it).
        double avail_solid[NSOLID];
        for (int ph = 0; ph < NSOLID; ++ph) {
            double amount = std::max(st.f[ph], 0.0) * rho_s;
            if (st.has_inv) amount = std::min(amount, std::max(st.inv[ph], 0.0));
            avail_solid[ph] = amount / MW_SOLID[ph] / tau_s;
            if (st.has_flow)
                avail_solid[ph] = std::min(avail_solid[ph],
                                           std::max(st.flow_in[ph], 0.0) / MW_SOLID[ph]);
        }
        double avail_gas[NGAS];
        for (int k = 0; k < NGAS; ++k)
            avail_gas[k] = std::max(C[k], 0.0) * eps / tau_g;

        // Stoichiometric demand of each reaction, per mole of reaction extent.
        struct Need { int rxn; int idx; double nu; };
        const Need solid_needs[] = {
            {RX_HEM_CO,      Fe2O3,  3.0}, {RX_HEM_H2,      Fe2O3,  3.0},
            {RX_MAG_CO,      Fe3O4,  1.0}, {RX_MAG_H2,      Fe3O4,  1.0},
            {RX_WUS_CO,      FeO,    1.0}, {RX_WUS_H2,      FeO,    1.0},
            {RX_DIRECT_RED,  FeO,    1.0},
            {RX_C_O2,        C_coke, 1.0}, {RX_C_HALF_O2,   C_coke, 1.0},
            {RX_BOUDOUARD,   C_coke, 1.0}, {RX_WATER_GAS,   C_coke, 1.0},
            {RX_DIRECT_RED,  C_coke, 1.0}, {RX_SIO2_RED,    C_coke, 2.0},
            {RX_SIO2_RED,    Gangue, 1.0}
        };
        const Need gas_needs[] = {
            {RX_C_O2,      O2,  1.0}, {RX_C_HALF_O2, O2,  0.5},
            {RX_HEM_CO,    CO,  1.0}, {RX_MAG_CO,    CO,  1.0},
            {RX_WUS_CO,    CO,  1.0},
            {RX_HEM_H2,    H2,  1.0}, {RX_MAG_H2,    H2,  1.0},
            {RX_WUS_H2,    H2,  1.0},
            {RX_BOUDOUARD, CO2, 1.0}, {RX_WATER_GAS, H2O, 1.0}
        };
        const int n_sn = static_cast<int>(sizeof(solid_needs) / sizeof(Need));
        const int n_gn = static_cast<int>(sizeof(gas_needs) / sizeof(Need));

        // Two passes: the first scaling can only reduce demand, so a single
        // repeat is enough to settle any reactant freed up by another's cut.
        for (int pass = 0; pass < 2; ++pass) {
            double scale[NRXN];
            for (int k = 0; k < NRXN; ++k) scale[k] = 1.0;

            double demand_solid[NSOLID];
            for (int ph = 0; ph < NSOLID; ++ph) demand_solid[ph] = 0.0;
            for (int q = 0; q < n_sn; ++q)
                demand_solid[solid_needs[q].idx] +=
                    solid_needs[q].nu * std::max(out.r[solid_needs[q].rxn], 0.0);

            double demand_gas[NGAS];
            for (int k = 0; k < NGAS; ++k) demand_gas[k] = 0.0;
            for (int q = 0; q < n_gn; ++q)
                demand_gas[gas_needs[q].idx] +=
                    gas_needs[q].nu * std::max(out.r[gas_needs[q].rxn], 0.0);

            for (int q = 0; q < n_sn; ++q) {
                const int ph = solid_needs[q].idx;
                if (demand_solid[ph] <= avail_solid[ph] || demand_solid[ph] <= 0.0)
                    continue;
                const double fac = avail_solid[ph] / demand_solid[ph];
                const int rx = solid_needs[q].rxn;
                if (fac < scale[rx]) scale[rx] = fac;
            }
            for (int q = 0; q < n_gn; ++q) {
                const int sp = gas_needs[q].idx;
                if (demand_gas[sp] <= avail_gas[sp] || demand_gas[sp] <= 0.0)
                    continue;
                const double fac = avail_gas[sp] / demand_gas[sp];
                const int rx = gas_needs[q].rxn;
                if (fac < scale[rx]) scale[rx] = fac;
            }

            bool any = false;
            for (int k = 0; k < NRXN; ++k) {
                if (scale[k] < 1.0) { out.r[k] *= scale[k]; any = true; }
            }
            if (!any) break;
        }

        // The shift is signed and homogeneous, so it is bounded on its own.
        double& rw = out.r[RX_WGS];
        if (rw > 0.0) rw = std::min(rw, std::min(avail_gas[CO], avail_gas[H2O]));
        else          rw = -std::min(-rw, std::min(avail_gas[CO2], avail_gas[H2]));
    }

    // =======================================================================
    //  8.  Assemble species sources
    //
    //  Stoichiometry (per mole of reaction extent as written):
    //    RX_C_O2        C + O2        -> CO2
    //    RX_C_HALF_O2   C + 1/2 O2    -> CO
    //    RX_HEM_CO     3Fe2O3 + CO    -> 2Fe3O4 + CO2
    //    RX_MAG_CO      Fe3O4 + CO    -> 3FeO   + CO2
    //    RX_WUS_CO      FeO   + CO    ->  Fe    + CO2
    //    (H2 analogues identical on the iron side)
    //    RX_BOUDOUARD   C + CO2       -> 2CO         <-- one carbon, not two
    //    RX_WATER_GAS   C + H2O       -> CO + H2
    //    RX_WGS         CO + H2O     <-> CO2 + H2
    //    RX_SIO2_RED    SiO2 + 2C     -> [Si] + 2CO   (Si joins the metal)
    // =======================================================================
    const double r_c_o2   = out.r[RX_C_O2];
    const double r_c_ho2  = out.r[RX_C_HALF_O2];
    const double r_hem_co = out.r[RX_HEM_CO];
    const double r_mag_co = out.r[RX_MAG_CO];
    const double r_wus_co = out.r[RX_WUS_CO];
    const double r_hem_h2 = out.r[RX_HEM_H2];
    const double r_mag_h2 = out.r[RX_MAG_H2];
    const double r_wus_h2 = out.r[RX_WUS_H2];
    const double r_boud   = out.r[RX_BOUDOUARD];
    const double r_wg     = out.r[RX_WATER_GAS];
    const double r_wgs    = out.r[RX_WGS];
    const double r_sio2   = out.r[RX_SIO2_RED];
    const double r_dr     = out.r[RX_DIRECT_RED];

    out.S_gas[O2]  = -(r_c_o2 + 0.5 * r_c_ho2);
    out.S_gas[CO]  = r_c_ho2 + 2.0 * r_boud + r_wg + 2.0 * r_sio2 + r_dr
                   - (r_hem_co + r_mag_co + r_wus_co) - r_wgs;
    out.S_gas[CO2] = r_c_o2 + (r_hem_co + r_mag_co + r_wus_co) + r_wgs - r_boud;
    out.S_gas[H2]  = r_wg + r_wgs - (r_hem_h2 + r_mag_h2 + r_wus_h2);
    out.S_gas[H2O] = (r_hem_h2 + r_mag_h2 + r_wus_h2) - r_wg - r_wgs;
    out.S_gas[N2]  = 0.0;
    out.S_gas[CH4] = 0.0;

    // Carbon consumed: combustion + solution loss + water-gas + silicon transfer.
    // The Boudouard term is 1 * r, not 2 * r -- C + CO2 -> 2CO destroys a
    // single carbon atom.  The Python model used 2 and therefore burned coke
    // at twice the true rate.
    const double c_consumed = r_c_o2 + r_c_ho2 + r_boud + r_wg + 2.0 * r_sio2 + r_dr;

    out.S_solid[Fe2O3]  = -3.0 * MW_SOLID[Fe2O3] * (r_hem_co + r_hem_h2);
    out.S_solid[Fe3O4]  =  2.0 * MW_SOLID[Fe3O4] * (r_hem_co + r_hem_h2)
                         -       MW_SOLID[Fe3O4] * (r_mag_co + r_mag_h2);
    out.S_solid[FeO]    =  3.0 * MW_SOLID[FeO]   * (r_mag_co + r_mag_h2)
                         -       MW_SOLID[FeO]   * (r_wus_co + r_wus_h2 + r_dr);
    out.S_solid[Fe_met] =        MW_SOLID[Fe_met]* (r_wus_co + r_wus_h2 + r_dr)
                         +       MW_SI           * r_sio2;
    out.S_solid[C_coke] = -      MW_SOLID[C_coke]* c_consumed;
    out.S_solid[Gangue] = -      MW_SOLID[Gangue]* r_sio2;

    // Net mass leaving the solid for the gas [kg/(m^3 s)].  By construction
    // this equals the sum of the gas mass sources, so the coupled system
    // conserves total mass exactly.
    double s_gas_mass = 0.0;
    for (int k = 0; k < NGAS; ++k) s_gas_mass += out.S_gas[k] * MW_GAS[k];
    out.S_mass_gas = s_gas_mass;
    out.sio_generation = r_sio2;     // after the depletion limiter

    // =======================================================================
    //  9.  Heat release, Kirchhoff-corrected and split between the phases
    // =======================================================================
    for (int rxn = 0; rxn < NRXN; ++rxn) {
        const double rate = out.r[rxn];
        if (rate == 0.0) continue;
        // Heterogeneous reactions are evaluated at the solid temperature,
        // homogeneous ones at the gas temperature.
        const double T_rxn = (rxn == RX_WGS) ? T_g
                           : ((rxn == RX_HEM_CO || rxn == RX_MAG_CO ||
                               rxn == RX_WUS_CO || rxn == RX_HEM_H2 ||
                               rxn == RX_MAG_H2 || rxn == RX_WUS_H2) ? T_g : T_s);
        const double dH = thermo::reactionDeltaH(rxn, T_rxn);   // J/mol
        const double q  = -dH * rate;                            // W/m^3, +ve = exothermic
        const double to_solid = thermo::heatToSolidFraction(rxn);
        out.Q_solid += q * to_solid;
        out.Q_gas   += q * (1.0 - to_solid);
    }

    // Guard against any non-finite leaking downstream.
    if (!std::isfinite(out.Q_gas))   out.Q_gas = 0.0;
    if (!std::isfinite(out.Q_solid)) out.Q_solid = 0.0;
    if (!std::isfinite(out.S_mass_gas)) out.S_mass_gas = 0.0;
    for (int k = 0; k < NGAS; ++k)
        if (!std::isfinite(out.S_gas[k])) out.S_gas[k] = 0.0;
    for (int ph = 0; ph < NSOLID; ++ph)
        if (!std::isfinite(out.S_solid[ph])) out.S_solid[ph] = 0.0;

    return out;
}

}  // namespace bf2d

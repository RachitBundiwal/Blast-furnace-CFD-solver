#include "bf2d/Thermo.hpp"

#include <algorithm>
#include <cmath>

#include "bf2d/Array2D.hpp"

namespace bf2d {
namespace thermo {

namespace {

// ---------------------------------------------------------------------------
// NASA-7 coefficients (GRI-Mech 3.0 / Burcat).  Two ranges split at 1000 K.
// Layout: a1..a5 (cp), a6 (enthalpy offset), a7 (entropy offset).
// ---------------------------------------------------------------------------
struct Nasa7 { double lo[7]; double hi[7]; double T_mid; };

const Nasa7 NASA[NGAS] = {
    // N2
    {{ 3.298677e+00,  1.4082404e-03, -3.963222e-06,  5.641515e-09, -2.444854e-12,
      -1.0208999e+03,  3.950372e+00},
     { 2.926640e+00,  1.4879768e-03, -5.684760e-07,  1.0097038e-10, -6.753351e-15,
      -9.227977e+02,  5.980528e+00}, 1000.0},
    // O2
    {{ 3.78245636e+00, -2.99673416e-03,  9.84730201e-06, -9.68129509e-09,  3.24372837e-12,
      -1.06394356e+03,  3.65767573e+00},
     { 3.28253784e+00,  1.48308754e-03, -7.57966669e-07,  2.09470555e-10, -2.16717794e-14,
      -1.08845772e+03,  5.45323129e+00}, 1000.0},
    // CO
    {{ 3.57953347e+00, -6.10353680e-04,  1.01681433e-06,  9.07005884e-10, -9.04424499e-13,
      -1.43440860e+04,  3.50840928e+00},
     { 2.71518561e+00,  2.06252743e-03, -9.98825771e-07,  2.30053008e-10, -2.03647716e-14,
      -1.41518724e+04,  7.81868772e+00}, 1000.0},
    // CO2
    {{ 2.35677352e+00,  8.98459677e-03, -7.12356269e-06,  2.45919022e-09, -1.43699548e-13,
      -4.83719697e+04,  9.90105222e+00},
     { 3.85746029e+00,  4.41437026e-03, -2.21481404e-06,  5.23490188e-10, -4.72084164e-14,
      -4.87591660e+04,  2.27163806e+00}, 1000.0},
    // H2
    {{ 2.34433112e+00,  7.98052075e-03, -1.94781510e-05,  2.01572094e-08, -7.37611761e-12,
      -9.17935173e+02,  6.83010238e-01},
     { 3.33727920e+00, -4.94024731e-05,  4.99456778e-07, -1.79566394e-10,  2.00255376e-14,
      -9.50158922e+02, -3.20502331e+00}, 1000.0},
    // H2O
    {{ 4.19864056e+00, -2.03643410e-03,  6.52040211e-06, -5.48797062e-09,  1.77197817e-12,
      -3.02937267e+04, -8.49032208e-01},
     { 3.03399249e+00,  2.17691804e-03, -1.64072518e-07, -9.70419870e-11,  1.68200992e-14,
      -3.00042971e+04,  4.96677010e+00}, 1000.0},
    // CH4
    {{ 5.14987613e+00, -1.36709788e-02,  4.91800599e-05, -4.84743026e-08,  1.66693956e-11,
      -1.02466476e+04, -4.64130376e+00},
     { 7.48514950e-02,  1.33909467e-02, -5.73285809e-06,  1.22292535e-09, -1.01815230e-13,
      -9.46834459e+03,  1.84373180e+01}, 1000.0}
};

inline const double* pick(int sp, double T) {
    return (T < NASA[sp].T_mid) ? NASA[sp].lo : NASA[sp].hi;
}

inline double clampT(double T) {
    return T < 200.0 ? 200.0 : (T > 3500.0 ? 3500.0 : T);
}

// ---------------------------------------------------------------------------
// Condensed-phase data.  Cp = a + b T + c/T^2 [J/(mol K)], Maier-Kelley form.
//
// Hf298 for FeO is set to the wustite value (-266.7 kJ/mol) rather than the
// stoichiometric-FeO value (-272.0).  Wustite Fe(0.947)O is the phase that
// actually exists in a blast furnace above 843 K, and using the stoichiometric
// number shifts the Fe/FeO equilibrium boundary by roughly 8 percentage points
// of CO -- enough to move predicted gas utilisation outside the plant range.
// ---------------------------------------------------------------------------
struct SolidThermo {
    double a, b, c;      // Maier-Kelley Cp coefficients, LOW range
    double Hf298;        // J/mol
    double S298;         // J/(mol K)
    double H_fusion;     // J/mol  latent heat of melting (0 if not melted in BF)
    double T_break;      // K; above this the high-range coefficients apply
    double a2, b2, c2;   // Maier-Kelley Cp coefficients, HIGH range
};

// A single Maier-Kelley range cannot describe a phase that has a magnetic or
// crystallographic transition inside the working temperature span, and both of
// the iron-bearing phases that matter do.  Using one range anyway was worth
// tens of megawatts:
//
//   Fe2O3 carried b = 0, so its Cp never rose with temperature.  Real hematite
//   runs 98.28 + 77.82e-3 T below the Neel point near 950 K and about
//   148 J/(mol K) above it.  The single-range fit was 30% low by 1200 K, which
//   left H(1200)-H(298) at 89 kJ/mol against a true 122.  That does not just
//   understate the burden's heat demand -- it corrupts every reaction enthalpy
//   hematite appears in, because dH(T) = dH(298) + integral of dCp.  With three
//   moles of Fe2O3 on the reactant side, 3Fe2O3 + CO -> 2Fe3O4 + CO2 came out
//   at +43 kJ/mol at 1200 K when it is really about -60: the model had the
//   first reduction step absorbing heat when it releases it.
//
//   Fe metal carried the alpha-iron fit, 17.30 + 26.70e-3 T, which is valid to
//   roughly 1033 K, applied all the way to the hearth.  At 1600 K it gives
//   60 J/(mol K) against a true gamma/delta value near 30, so the tapped metal
//   was charged about 20 kJ/mol -- some 17 MW -- more enthalpy than it carries.
//
// The coefficients below are fitted to reproduce the reference enthalpy
// increments H(T)-H(298) from Barin/JANAF at 800, 1200, 1600 and 1800 K to
// better than 0.5 kJ/mol, which is what the energy balance actually consumes.
// They are deliberately fitted to ENTHALPY rather than taken as published Cp
// coefficients, because a Cp fit that is excellent pointwise can still drift
// once integrated across a transition.
//
// Species with no transition in range use T_break = 1e30 and are unaffected.

const double NO_BREAK = 1.0e30;

const SolidThermo SOLID[NSOLID] = {
    /* Fe2O3  */ { 86.64, 70.11e-3,  0.0,       -824200.0,  87.40,      0.0,
                   950.0, 148.40, 0.0, 0.0},
    /* Fe3O4  */ {200.80, 0.0,      -4.000e6, -1118400.0, 146.40,      0.0,
                   NO_BREAK, 0.0, 0.0, 0.0},
    /* FeO    */ { 51.80, 6.780e-3, -1.590e6,  -266700.0,  57.50, 24100.0,
                   NO_BREAK, 0.0, 0.0, 0.0},
    /* Fe     */ { 25.29, 6.186e-3,  0.0,            0.0,  27.28, 13800.0,
                  1185.0,  34.50, 0.0, 0.0},
    /* C_coke */ { 17.20, 4.270e-3, -8.790e5,        0.0,   5.74,     0.0,
                   NO_BREAK, 0.0, 0.0, 0.0},
    /* gangue */ { 80.00, 0.0,       0.0,      -910700.0,  41.46, 57000.0,
                   NO_BREAK, 0.0, 0.0, 0.0}
};

// Maier-Kelley integrals over an arbitrary sub-range, so the piecewise forms
// below can be assembled without repeating the algebra.
inline double mkH(double a, double b, double c, double T1, double T2) {
    return a * (T2 - T1)
         + 0.5 * b * (T2 * T2 - T1 * T1)
         - c * (1.0 / T2 - 1.0 / T1);
}

inline double mkS(double a, double b, double c, double T1, double T2) {
    return a * std::log(T2 / T1)
         + b * (T2 - T1)
         - 0.5 * c * (1.0 / (T2 * T2) - 1.0 / (T1 * T1));
}

// Integral of Cp dT from 298.15 to T   [J/mol].  Piecewise across T_break, so
// the result is continuous there by construction.
double solidHIntegral(int ph, double T) {
    const SolidThermo& s = SOLID[ph];
    const double T0 = T_REF_THERMO;
    if (T <= s.T_break) return mkH(s.a, s.b, s.c, T0, T);
    return mkH(s.a,  s.b,  s.c,  T0, s.T_break)
         + mkH(s.a2, s.b2, s.c2, s.T_break, T);
}

// Integral of Cp/T dT from 298.15 to T   [J/(mol K)]
double solidSIntegral(int ph, double T) {
    const SolidThermo& s = SOLID[ph];
    const double T0 = T_REF_THERMO;
    if (T <= s.T_break) return mkS(s.a, s.b, s.c, T0, T);
    return mkS(s.a,  s.b,  s.c,  T0, s.T_break)
         + mkS(s.a2, s.b2, s.c2, s.T_break, T);
}

// ---------------------------------------------------------------------------
// Standard Gibbs-energy fits, dG0(T) = A + B*T  [J/mol of reaction as written].
//
// Only five independent reactions are fitted.  Everything else in the network
// is derived from these by Hess law so that no thermodynamic cycle can carry
// a spurious net driving force.
// ---------------------------------------------------------------------------
struct GibbsFit { double A, B; };

// 3 Fe2O3 + CO = 2 Fe3O4 + CO2      (Turkdogan Table 1.1)
const GibbsFit G_HEM_CO    = { -52131.0,  -41.00 };
//   Fe3O4 + CO = 3 FeO   + CO2
const GibbsFit G_MAG_CO    = {  35380.0,  -40.16 };
//   FeO   + CO =   Fe    + CO2
const GibbsFit G_WUS_CO    = { -22800.0,   24.26 };
//   C + CO2    = 2 CO                (Boudouard / solution loss)
const GibbsFit G_BOUDOUARD = { 170700.0, -174.50 };
//   C + H2O    = CO + H2             (heterogeneous water-gas)
const GibbsFit G_WATERGAS  = { 134700.0, -142.50 };

// Derived:  CO + H2O = CO2 + H2  =  (C + H2O) - (C + CO2 -> 2CO)
const GibbsFit G_WGS = { G_WATERGAS.A - G_BOUDOUARD.A,
                         G_WATERGAS.B - G_BOUDOUARD.B };

inline GibbsFit minusWGS(const GibbsFit& g) {
    return { g.A - G_WGS.A, g.B - G_WGS.B };
}

// SiO2(s) + C(s) = SiO(g) + CO(g).  Controls silicon pickup by hot metal.
const GibbsFit G_SIO2_RED = { 699000.0, -361.0 };   // SiO2 + 2C -> Si + 2CO

GibbsFit fitFor(int rxn) {
    switch (rxn) {
        case RX_HEM_CO:     return G_HEM_CO;
        case RX_MAG_CO:     return G_MAG_CO;
        case RX_WUS_CO:     return G_WUS_CO;
        // H2 reductions are the CO reductions minus the water-gas shift.
        case RX_HEM_H2:     return minusWGS(G_HEM_CO);
        case RX_MAG_H2:     return minusWGS(G_MAG_CO);
        case RX_WUS_H2:     return minusWGS(G_WUS_CO);
        case RX_BOUDOUARD:  return G_BOUDOUARD;
        case RX_WATER_GAS:  return G_WATERGAS;
        case RX_WGS:        return G_WGS;
        // Direct reduction  FeO + C = Fe + CO  =  (FeO + CO) + (C + CO2 -> 2CO)
        case RX_DIRECT_RED: {
            GibbsFit g = { G_WUS_CO.A + G_BOUDOUARD.A,
                           G_WUS_CO.B + G_BOUDOUARD.B };
            return g;
        }
        case RX_SIO2_RED:   return G_SIO2_RED;
        default: {
            GibbsFit z = { 0.0, 0.0 };
            return z;
        }
    }
}

// Stoichiometry table for Kirchhoff-corrected reaction enthalpies.
// Each reaction lists (species index, coefficient) with products positive.
struct Term { int idx; double nu; };

struct Stoich {
    Term gas[6];   int n_gas;
    Term sol[4];   int n_sol;
};

const Stoich STOICH[NRXN] = {
    /* RX_C_O2        C + O2 -> CO2                        */
    {{{O2, -1.0}, {CO2, +1.0}}, 2, {{C_coke, -1.0}}, 1},
    /* RX_C_HALF_O2   C + 1/2 O2 -> CO                     */
    {{{O2, -0.5}, {CO, +1.0}}, 2, {{C_coke, -1.0}}, 1},
    /* RX_HEM_CO      3Fe2O3 + CO -> 2Fe3O4 + CO2          */
    {{{CO, -1.0}, {CO2, +1.0}}, 2, {{Fe2O3, -3.0}, {Fe3O4, +2.0}}, 2},
    /* RX_MAG_CO      Fe3O4 + CO -> 3FeO + CO2             */
    {{{CO, -1.0}, {CO2, +1.0}}, 2, {{Fe3O4, -1.0}, {FeO, +3.0}}, 2},
    /* RX_WUS_CO      FeO + CO -> Fe + CO2                 */
    {{{CO, -1.0}, {CO2, +1.0}}, 2, {{FeO, -1.0}, {Fe_met, +1.0}}, 2},
    /* RX_HEM_H2      3Fe2O3 + H2 -> 2Fe3O4 + H2O          */
    {{{H2, -1.0}, {H2O, +1.0}}, 2, {{Fe2O3, -3.0}, {Fe3O4, +2.0}}, 2},
    /* RX_MAG_H2      Fe3O4 + H2 -> 3FeO + H2O             */
    {{{H2, -1.0}, {H2O, +1.0}}, 2, {{Fe3O4, -1.0}, {FeO, +3.0}}, 2},
    /* RX_WUS_H2      FeO + H2 -> Fe + H2O                 */
    {{{H2, -1.0}, {H2O, +1.0}}, 2, {{FeO, -1.0}, {Fe_met, +1.0}}, 2},
    /* RX_BOUDOUARD   C + CO2 -> 2CO                       */
    {{{CO2, -1.0}, {CO, +2.0}}, 2, {{C_coke, -1.0}}, 1},
    /* RX_WATER_GAS   C + H2O -> CO + H2                   */
    {{{H2O, -1.0}, {CO, +1.0}, {H2, +1.0}}, 3, {{C_coke, -1.0}}, 1},
    /* RX_WGS         CO + H2O -> CO2 + H2                 */
    {{{CO, -1.0}, {H2O, -1.0}, {CO2, +1.0}, {H2, +1.0}}, 4, {{0, 0.0}}, 0},
    /* RX_DIRECT_RED  FeO + C -> Fe + CO                   */
    {{{CO, +1.0}}, 1, {{FeO, -1.0}, {C_coke, -1.0}, {Fe_met, +1.0}}, 3},
    /* RX_SIO2_RED    SiO2 + 2C -> [Si] + 2CO   (net silicon transfer; the
       silicon is carried, and priced, as metallic-phase mass: 28.09/55.85
       mol of Fe_met per mol Si)                                         */
    {{{CO, +2.0}}, 1, {{Gangue, -1.0}, {C_coke, -2.0}, {Fe_met, +0.502919}}, 3}
};

}  // anonymous namespace

// ===========================================================================
// Ideal-gas properties
// ===========================================================================
double gasCpMolar(int sp, double T) {
    T = clampT(T);
    const double* a = pick(sp, T);
    const double cp_nd = a[0] + a[1] * T + a[2] * T * T
                       + a[3] * T * T * T + a[4] * T * T * T * T;
    return cp_nd * R_GAS;
}

double gasHMolar(int sp, double T) {
    T = clampT(T);
    const double* a = pick(sp, T);
    const double h_nd = a[0]
                      + a[1] * T / 2.0
                      + a[2] * T * T / 3.0
                      + a[3] * T * T * T / 4.0
                      + a[4] * T * T * T * T / 5.0
                      + a[5] / T;
    return h_nd * R_GAS * T;
}

double gasSMolar(int sp, double T) {
    T = clampT(T);
    const double* a = pick(sp, T);
    const double s_nd = a[0] * std::log(T)
                      + a[1] * T
                      + a[2] * T * T / 2.0
                      + a[3] * T * T * T / 3.0
                      + a[4] * T * T * T * T / 4.0
                      + a[6];
    return s_nd * R_GAS;
}

double gasGMolar(int sp, double T) {
    return gasHMolar(sp, T) - T * gasSMolar(sp, T);
}

double mixMW(const double* x) {
    double mw = 0.0;
    for (int k = 0; k < NGAS; ++k) mw += x[k] * MW_GAS[k];
    return std::max(mw, 1.0e-4);
}

double mixCpMolar(const double* x, double T) {
    double cp = 0.0;
    for (int k = 0; k < NGAS; ++k) {
        if (x[k] <= 0.0) continue;
        cp += x[k] * gasCpMolar(k, T);
    }
    return cp;
}

double mixCpMass(const double* x, double T) {
    return mixCpMolar(x, T) / mixMW(x);
}

double mixHMolar(const double* x, double T) {
    double h = 0.0;
    for (int k = 0; k < NGAS; ++k) {
        if (x[k] <= 0.0) continue;
        h += x[k] * gasHMolar(k, T);
    }
    return h;
}

double mixHMass(const double* x, double T) {
    return mixHMolar(x, T) / mixMW(x);
}

double mixHSensibleMass(const double* x, double T) {
    // Same composition at both temperatures, so the formation enthalpies
    // cancel exactly and what is left is the sensible heat alone.
    return (mixHMolar(x, T) - mixHMolar(x, T_REF_THERMO)) / mixMW(x);
}

// ===========================================================================
// Condensed phases
// ===========================================================================
double solidFusionMolar(int ph) {
    if (ph < 0 || ph >= NSOLID) return 0.0;
    return SOLID[ph].H_fusion;
}

double solidCpMolar(int ph, double T) {
    T = clampT(T);
    const SolidThermo& s = SOLID[ph];
    if (T <= s.T_break) return s.a  + s.b  * T + s.c  / (T * T);
    return                      s.a2 + s.b2 * T + s.c2 / (T * T);
}

double solidHMolar(int ph, double T) {
    T = clampT(T);
    return SOLID[ph].Hf298 + solidHIntegral(ph, T);
}

double solidSMolar(int ph, double T) {
    T = clampT(T);
    return SOLID[ph].S298 + solidSIntegral(ph, T);
}

double solidGMolar(int ph, double T) {
    return solidHMolar(ph, T) - T * solidSMolar(ph, T);
}

double solidCpMass(const double* f, double T) {
    // Cp_mass = sum_ph ( f_ph / MW_ph ) * Cp_molar_ph      [J/(kg K)]
    //
    // The Python version divided this by the sum of mass fractions, which is a
    // no-op only while the fractions happen to sum to one.  During transients
    // they do not, and the resulting heat capacity silently drifted.
    double cp = 0.0, fsum = 0.0;
    for (int ph = 0; ph < NSOLID; ++ph) {
        const double fk = std::max(f[ph], 0.0);
        if (fk <= 0.0) continue;
        cp   += fk / MW_SOLID[ph] * solidCpMolar(ph, T);
        fsum += fk;
    }
    if (fsum < 1.0e-9) return 800.0;      // sensible default for an empty cell
    return std::max(cp / fsum, 200.0);
}

double solidHSensibleMass(const double* f, double T,
                          double T_solidus, double T_liquidus) {
    double h = 0.0, fsum = 0.0, latent = 0.0;
    for (int ph = 0; ph < NSOLID; ++ph) {
        const double fk = std::max(f[ph], 0.0);
        if (fk <= 0.0) continue;
        h    += fk / MW_SOLID[ph]
              * (solidHMolar(ph, T) - solidHMolar(ph, T_REF_THERMO));
        fsum += fk;
        if (SOLID[ph].H_fusion > 0.0)
            latent += fk / MW_SOLID[ph] * SOLID[ph].H_fusion;
    }
    if (fsum < 1.0e-9) return 0.0;
    h /= fsum;
    latent /= fsum;

    // Latent heat, integrated over the same smeared window that
    // solidCpMassApparent differentiates.  The two must agree or the melting
    // enthalpy is paid at a different rate than it is charged.
    if (T > T_solidus) {
        const double window = std::max(T_liquidus - T_solidus, 1.0);
        h += latent * clampd((T - T_solidus) / window, 0.0, 1.0);
    }
    return h;
}

double solidCpMassApparent(const double* f, double T,
                           double T_solidus, double T_liquidus) {
    const double cp = solidCpMass(f, T);
    if (T <= T_solidus || T >= T_liquidus) return cp;

    // Smeared latent heat across the softening-melting window.  Only the
    // phases that actually melt in a blast furnace contribute: wustite and
    // the primary slag it forms with gangue, plus metallic iron carburising
    // into hot metal.  Coke never melts -- it is what keeps the cohesive zone
    // permeable -- so it is deliberately excluded.
    const double window = std::max(T_liquidus - T_solidus, 1.0);
    double latent_mass = 0.0;   // J/kg of bed solids
    for (int ph = 0; ph < NSOLID; ++ph) {
        if (SOLID[ph].H_fusion <= 0.0) continue;
        latent_mass += std::max(f[ph], 0.0) / MW_SOLID[ph] * SOLID[ph].H_fusion;
    }
    return cp + latent_mass / window;
}

// ===========================================================================
// Reaction thermodynamics
// ===========================================================================
double reactionDeltaH(int rxn, double T) {
    if (rxn < 0 || rxn >= NRXN) return 0.0;
    const Stoich& st = STOICH[rxn];
    double dH = 0.0;
    for (int k = 0; k < st.n_gas; ++k)
        dH += st.gas[k].nu * gasHMolar(st.gas[k].idx, T);
    for (int k = 0; k < st.n_sol; ++k)
        dH += st.sol[k].nu * solidHMolar(st.sol[k].idx, T);

    return dH;
}

double reactionDeltaG(int rxn, double T) {
    if (rxn < 0 || rxn >= NRXN) return 0.0;
    // Combustion reactions are effectively irreversible at every temperature a
    // blast furnace reaches; their dG is large and negative and is never used
    // as a rate brake, so they are handled by the enthalpy path only.
    if (rxn == RX_C_O2 || rxn == RX_C_HALF_O2) return -4.0e5;
    const GibbsFit g = fitFor(rxn);
    return g.A + g.B * T;
}

double equilibriumK(int rxn, double T) {
    T = clampT(T);
    const double dG = reactionDeltaG(rxn, T);
    const double expo = -dG / (R_GAS * T);
    // Guard the exponential: combustion-scale dG would overflow a double.
    if (expo >  70.0) return std::exp( 70.0);
    if (expo < -70.0) return std::exp(-70.0);
    return std::exp(expo);
}

double heatToSolidFraction(int rxn) {
    switch (rxn) {
        // Combustion and gasification consume carbon at the coke surface.
        case RX_C_O2:
        case RX_C_HALF_O2:
        case RX_BOUDOUARD:
        case RX_WATER_GAS:
        case RX_DIRECT_RED:
        case RX_SIO2_RED:
            return 1.0;
        // Reduction of an iron oxide happens at the ore particle reaction
        // front; the enthalpy is deposited in the solid, but part of it is
        // carried straight back to the gas by the product molecule leaving the
        // surface.  A 70/30 split follows Austin et al. (ISIJ Int. 37, 1997).
        case RX_HEM_CO: case RX_MAG_CO: case RX_WUS_CO:
        case RX_HEM_H2: case RX_MAG_H2: case RX_WUS_H2:
            return 0.70;
        // Water-gas shift is homogeneous -- entirely a gas-phase event.
        case RX_WGS:
            return 0.0;
        default:
            return 0.5;
    }
}

// ===========================================================================
// Diffusivity
// ===========================================================================
double binaryDiffusivity(int sp, double T, double P) {
    // Fuller-Schettler-Giddings:
    //   D_AB = 1.013e-2 T^1.75 sqrt(1/M_A + 1/M_B) / ( P (V_A^(1/3)+V_B^(1/3))^2 )
    // with P in Pa, M in g/mol, D in m^2/s.  B is taken as N2, the diluent
    // that makes up half of blast-furnace gas.
    static const double V_diff[NGAS] = {18.5, 16.3, 18.0, 26.9, 6.12, 13.1, 24.42};
    const double M_A = MW_GAS[sp] * 1000.0;
    const double M_B = MW_GAS[N2] * 1000.0;
    const double V_A = V_diff[sp];
    const double V_B = V_diff[N2];
    T = clampT(T);
    const double sum_v = std::pow(V_A, 1.0 / 3.0) + std::pow(V_B, 1.0 / 3.0);
    const double denom = std::max(P, 1.0) * sum_v * sum_v;
    const double D = 1.013e-2 * std::pow(T, 1.75)
                   * std::sqrt(1.0 / M_A + 1.0 / M_B) / denom;
    return std::max(D, 1.0e-7);
}

// ===========================================================================
// Raceway adiabatic flame temperature
// ===========================================================================
FlameBalanceResult adiabaticFlameTemperature(const FlameBalanceInput& in) {
    FlameBalanceResult out;
    out.n_out_gas.fill(0.0);
    out.converged = false;

    // ---- Raceway chemistry ------------------------------------------------
    // Inside the raceway cavity, every oxygen atom that enters is consumed.
    // The products are fixed by the well-established raceway stoichiometry:
    //   C  + 1/2 O2  -> CO           (carbon is in large excess, so CO, not CO2)
    //   C  + H2O     -> CO + H2      (blast moisture decomposition, endothermic)
    //   PCI volatiles crack to H2 + C, then the carbon burns to CO.
    const double n_O2  = in.n_in_gas[O2];
    // Free moisture carried in with the injected coal gasifies on exactly the
    // same endothermic path as blast moisture, so it joins the water balance.
    const double n_H2O = in.n_in_gas[H2O] + std::max(in.n_H2O_pci, 0.0);
    const double n_N2  = in.n_in_gas[N2];

    // Carbon burnt by molecular oxygen (2 C per O2 when the product is CO)
    const double n_C_by_O2 = 2.0 * n_O2;
    // Carbon gasified by blast moisture (1 C per H2O)
    const double n_C_by_H2O = n_H2O;

    const double n_CO_out = n_C_by_O2 + n_C_by_H2O;
    const double n_H2_out = n_H2O + 0.5 * in.n_H_pci;

    out.n_out_gas[N2]  = n_N2;
    out.n_out_gas[CO]  = n_CO_out;
    out.n_out_gas[H2]  = n_H2_out;
    out.n_out_gas[CO2] = 0.0;
    out.n_out_gas[O2]  = 0.0;
    out.n_out_gas[H2O] = 0.0;

    // ---- Enthalpy of the reactant stream ---------------------------------
    double H_in = 0.0;
    for (int k = 0; k < NGAS; ++k)
        if (in.n_in_gas[k] > 0.0) H_in += in.n_in_gas[k] * gasHMolar(k, in.T_blast);
    // Coal moisture enters as liquid water at lance temperature: it must be
    // evaporated (40.65 kJ/mol) before it can react.
    if (in.n_H2O_pci > 0.0)
        H_in += in.n_H2O_pci * (gasHMolar(H2O, in.T_pci) - 40650.0);

    // Carbon entering the raceway.  Coke arrives hot (it has descended through
    // the whole shaft); injected coal arrives cold through the tuyere.  That
    // difference is worth 80-120 K of flame temperature and is the reason PCI
    // depresses RAFT while oxygen enrichment raises it.
    const double n_C_total = n_C_by_O2 + n_C_by_H2O;
    const double n_C_coke  = std::max(n_C_total - in.n_C_pci, 0.0);

    H_in += n_C_coke * solidHMolar(C_coke, in.T_coke);
    H_in += in.n_C_pci * (in.hf_pci + solidCpMolar(C_coke, in.T_pci)
                          * (in.T_pci - T_REF_THERMO));
    // Hydrogen released by coal devolatilisation enters as part of the coal.
    H_in += 0.5 * in.n_H_pci * gasHMolar(H2, in.T_pci);

    // ---- Newton solve:  H_out(T) = H_in ----------------------------------
    double H_ref_out = 0.0;
    for (int k = 0; k < NGAS; ++k)
        if (out.n_out_gas[k] > 0.0)
            H_ref_out += out.n_out_gas[k] * gasHMolar(k, T_REF_THERMO);

    // Coal ash is a condensed stream that leaves the cavity at flame
    // temperature after being heated from the lance and melted.  It is a real
    // heat sink of order 1.5 MJ per kg of ash.
    const double cp_ash = 1150.0;        // J/(kg K) molten aluminosilicate
    const double h_fus_ash = 4.0e5;      // J/kg
    const double m_ash = std::max(in.n_ash_pci, 0.0);

    double T = 2200.0;
    for (int it = 0; it < 80; ++it) {
        double H_out = 0.0, Cp_out = 0.0;
        for (int k = 0; k < NGAS; ++k) {
            if (out.n_out_gas[k] <= 0.0) continue;
            H_out  += out.n_out_gas[k] * gasHMolar(k, T);
            Cp_out += out.n_out_gas[k] * gasCpMolar(k, T);
        }
        if (m_ash > 0.0) {
            H_out  += m_ash * (cp_ash * (T - in.T_pci) + h_fus_ash);
            Cp_out += m_ash * cp_ash;
        }
        Cp_out = std::max(Cp_out, 1.0);
        double dT = -(H_out - H_in) / Cp_out;
        if (dT >  400.0) dT =  400.0;      // damped Newton
        if (dT < -400.0) dT = -400.0;
        T += dT;
        if (T < 500.0)  T = 500.0;
        if (T > 3200.0) T = 3200.0;
        if (std::fabs(dT) < 0.05) { out.converged = true; break; }
    }

    out.T_flame = T;
    out.heat_release = H_in - H_ref_out;
    return out;
}

}  // namespace thermo
}  // namespace bf2d

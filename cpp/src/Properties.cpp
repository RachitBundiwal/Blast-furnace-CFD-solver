#include "bf2d/Properties.hpp"

#include <algorithm>
#include <cmath>

#include "bf2d/Array2D.hpp"
#include "bf2d/Thermo.hpp"

namespace bf2d {
namespace props {

namespace {

inline double clampT(double T) { return clampd(T, T_MIN_PHYSICAL, T_MAX_PHYSICAL); }

// Sutherland constants per species: mu = mu_ref (T/T_ref)^1.5 (T_ref+S)/(T+S)
struct Sutherland { double mu_ref, T_ref, S; };

const Sutherland SUTH[NGAS] = {
    /* N2  */ {1.663e-5, 273.0, 107.0},
    /* O2  */ {1.919e-5, 273.0, 139.0},
    /* CO  */ {1.657e-5, 273.0, 136.0},
    /* CO2 */ {1.370e-5, 273.0, 222.0},
    /* H2  */ {8.411e-6, 273.0,  97.0},
    /* H2O */ {1.120e-5, 350.0, 1064.0},
    /* CH4 */ {1.024e-5, 273.0, 164.0}
};

}  // namespace

// ===========================================================================
// Gas phase
// ===========================================================================
double gasDensity(double P, double T, const double* x) {
    const double Ts = clampT(T);
    const double Ps = clampd(P, P_MIN_PHYSICAL, P_MAX_PHYSICAL);
    return Ps * thermo::mixMW(x) / (R_GAS * Ts);
}

double speciesViscosity(int sp, double T) {
    const double Ts = clampT(T);
    const Sutherland& s = SUTH[sp];
    return s.mu_ref * std::pow(Ts / s.T_ref, 1.5)
         * (s.T_ref + s.S) / (Ts + s.S);
}

double gasViscosity(const double* x, double T) {
    // Wilke's semi-empirical mixing rule:
    //   mu_mix = sum_i  x_i mu_i / sum_j x_j phi_ij
    //   phi_ij = [1 + sqrt(mu_i/mu_j) (M_j/M_i)^(1/4)]^2 / sqrt(8 (1 + M_i/M_j))
    double mu_sp[NGAS];
    for (int k = 0; k < NGAS; ++k) mu_sp[k] = speciesViscosity(k, T);

    double mu_mix = 0.0;
    for (int i = 0; i < NGAS; ++i) {
        if (x[i] <= EPS_MOLE) continue;
        double denom = 0.0;
        for (int j = 0; j < NGAS; ++j) {
            if (x[j] <= EPS_MOLE) continue;
            if (i == j) { denom += x[j]; continue; }
            const double Mr = MW_GAS[j] / MW_GAS[i];
            const double num = 1.0 + std::sqrt(mu_sp[i] / mu_sp[j])
                             * std::pow(Mr, 0.25);
            const double phi = num * num
                             / std::sqrt(8.0 * (1.0 + MW_GAS[i] / MW_GAS[j]));
            denom += x[j] * phi;
        }
        if (denom > TINY) mu_mix += x[i] * mu_sp[i] / denom;
    }
    return clampd(mu_mix, 5.0e-6, 2.0e-4);
}

double speciesConductivity(int sp, double T) {
    // Modified Eucken relation: k = mu (cp + 1.25 R) / M.  Accurate to a few
    // percent for the diatomics and CO2 that dominate blast-furnace gas, and
    // it keeps k consistent with the viscosity model above.
    const double Ts = clampT(T);
    const double mu = speciesViscosity(sp, Ts);
    const double cp = thermo::gasCpMolar(sp, Ts);
    return mu * (cp + 1.25 * R_GAS) / MW_GAS[sp];
}

double gasConductivity(const double* x, double T) {
    // Mason-Saxena / Wassiljewa mixing, using the same phi_ij as Wilke.
    double k_sp[NGAS], mu_sp[NGAS];
    for (int k = 0; k < NGAS; ++k) {
        mu_sp[k] = speciesViscosity(k, T);
        k_sp[k]  = speciesConductivity(k, T);
    }
    double k_mix = 0.0;
    for (int i = 0; i < NGAS; ++i) {
        if (x[i] <= EPS_MOLE) continue;
        double denom = 0.0;
        for (int j = 0; j < NGAS; ++j) {
            if (x[j] <= EPS_MOLE) continue;
            if (i == j) { denom += x[j]; continue; }
            const double Mr = MW_GAS[j] / MW_GAS[i];
            const double num = 1.0 + std::sqrt(mu_sp[i] / mu_sp[j])
                             * std::pow(Mr, 0.25);
            const double phi = num * num
                             / std::sqrt(8.0 * (1.0 + MW_GAS[i] / MW_GAS[j]));
            denom += x[j] * phi;
        }
        if (denom > TINY) k_mix += x[i] * k_sp[i] / denom;
    }
    return clampd(k_mix, 0.005, 1.0);
}

// ===========================================================================
// Packed bed
// ===========================================================================
double sauterDiameter(const double* f_solid, double dp_coke, double dp_ore) {
    double f_ore = 0.0;
    f_ore += std::max(f_solid[Fe2O3], 0.0);
    f_ore += std::max(f_solid[Fe3O4], 0.0);
    f_ore += std::max(f_solid[FeO],   0.0);
    f_ore += std::max(f_solid[Fe_met],0.0);
    const double f_coke = std::max(f_solid[C_coke], 0.0);
    const double f_gang = std::max(f_solid[Gangue], 0.0);

    // Gangue travels with the ore, so it shares the ore particle size.
    const double f_o = f_ore + f_gang;
    const double denom = f_o / std::max(dp_ore, 1e-4)
                       + f_coke / std::max(dp_coke, 1e-4);
    if (denom < 1e-6) return 0.5 * (dp_coke + dp_ore);
    return clampd((f_o + f_coke) / denom, 4.0e-3, 0.15);
}

double bedBulkDensity(const double* f_solid, double eps,
                      double particle_porosity) {
    // Harmonic (volume-additive) mixing of the true phase densities, then
    // scaled by the solid volume fraction.  Coke at 1050 kg/m^3 and hematite
    // at 5240 differ by a factor of five, so an ore-rich layer weighs far more
    // per unit volume than a coke slit -- which is exactly what sets the
    // relative descent rates the single fixed 1800 kg/m^3 could not represent.
    const double phi_p = clampd(particle_porosity, 0.0, 0.6);
    double v_over_m = 0.0, f_tot = 0.0;
    for (int ph = 0; ph < NSOLID; ++ph) {
        const double fk = std::max(f_solid[ph], 0.0);
        if (fk <= 0.0) continue;
        // Crystal density -> particle density for the porous mineral phases.
        const double rho_particle = IS_POROUS_PARTICLE[ph]
                                  ? RHO_TRUE_SOLID[ph] * (1.0 - phi_p)
                                  : RHO_TRUE_SOLID[ph];
        v_over_m += fk / rho_particle;
        f_tot    += fk;
    }
    if (f_tot < 1e-9 || v_over_m < TINY) return 1800.0 * (1.0 - eps);
    const double rho_true = f_tot / v_over_m;
    return clampd(rho_true * (1.0 - clampd(eps, 0.02, 0.95)), 200.0, 6000.0);
}

double bedConductivityStagnant(double T_s, double eps, double dp,
                               double k_gas, double emissivity) {
    // Zehner-Bauer-Schluender (VDI Heat Atlas, Ch. D6.3).
    //
    //   k_bed/k_g = (1 - sqrt(1-eps)) * (1 + eps * k_rad/k_g)
    //             + sqrt(1-eps) * [ phi * kappa + (1-phi) * k_c/k_g ]
    //
    // The sqrt(1-eps) split is what encodes the series contact resistance
    // between touching particles.  A parallel average, as used before, omits
    // that resistance entirely and returns a bed conductivity roughly 10x too
    // high, which smears every gradient in the furnace.
    const double T = clampT(T_s);
    const double e = clampd(eps, 0.05, 0.95);
    const double kg = std::max(k_gas, 1e-4);

    // Solid conductivity of the coke/ore mix
    const double k_solid = clampd(2.0 + 0.008 * (T - 300.0), 1.0, 25.0);

    // Radiative conductivity through the voids (Damkohler)
    const double e_r = clampd(emissivity, 0.1, 1.0);
    const double k_rad = 4.0 * SIGMA_SB * T * T * T * std::max(dp, 3e-3)
                       * e_r / (2.0 - e_r);

    const double kr = k_solid / kg;
    const double B  = 1.25 * std::pow((1.0 - e) / e, 10.0 / 9.0);

    // Deformation-parameter form of the particle-chain conductivity
    double kappa;
    const double denom = (1.0 - B / kr);
    if (std::fabs(denom) < 1e-6 || kr <= 1.0 + 1e-9) {
        kappa = 1.0 + 0.5 * B;
    } else {
        const double t1 = 2.0 / denom;
        const double t2 = (kr - 1.0) / (denom * denom) * (B / kr)
                        * std::log(std::max(kr / B, 1.0 + 1e-9));
        const double t3 = -(B + 1.0) / 2.0;
        const double t4 = -(B - 1.0) / denom;
        kappa = t1 * (t2 + t3 + t4);
    }
    if (!std::isfinite(kappa) || kappa < 0.0) kappa = 1.0 + 0.5 * B;

    const double s = std::sqrt(1.0 - e);
    const double k_bed = kg * ((1.0 - s) * (1.0 + e * k_rad / kg)
                             + s * (kappa + k_rad / kg));
    return clampd(k_bed, 0.02, 60.0);
}

void bedConductivityEffective(double T_s, double eps, double dp,
                              double k_gas, double rho_g, double cp_g,
                              double u_superficial,
                              double& k_axial, double& k_radial) {
    const double k0 = bedConductivityStagnant(T_s, eps, dp, k_gas);

    // Thermal dispersion.  In a packed bed the flowing gas carries heat
    // sideways by repeatedly splitting around particles.  The standard result
    // (Vortmeyer; Wakao & Kaguei) is a Peclet-linear addition:
    //     k_disp = rho cp u dp / Pe
    // with Pe_axial ~ 2 and Pe_radial ~ 8-12.  Lateral spreading of raceway
    // heat towards the axis happens almost entirely through this term, so a
    // model without it (as before) leaves an unphysically cold centre.
    const double flux = rho_g * cp_g * std::fabs(u_superficial) * std::max(dp, 3e-3);
    const double Pe_axial  = 2.0;
    const double Pe_radial = 10.0;
    k_axial  = k0 + flux / Pe_axial;
    k_radial = k0 + flux / Pe_radial;
    k_axial  = clampd(k_axial,  0.02, 5000.0);
    k_radial = clampd(k_radial, 0.02, 5000.0);
}

double ergunK(double rho, double mu, double u_mag, double eps, double dp,
              double d_column, double liquid_holdup) {
    const double e  = clampd(eps, 0.02, 0.95);
    const double d  = std::max(dp, 4.0e-3);
    const double e3 = e * e * e;

    // Reichelt wall correction.  Near a wall the packing is looser, so the
    // classical Ergun constants over-predict the drop.  M = 1 + 2 d / (3 D (1-eps)).
    double Aw = 150.0, Bw = 1.75;
    if (d_column > 0.0) {
        const double M = 1.0 + 2.0 * d / (3.0 * std::max(d_column, 1e-3) * (1.0 - e));
        Aw = 150.0 * M * M;
        Bw = 1.75 * M;
    }

    const double visc  = Aw * mu * (1.0 - e) * (1.0 - e) / (e3 * d * d);
    const double inert = Bw * rho * std::fabs(u_mag) * (1.0 - e) / (e3 * d);
    double K = visc + inert;

    // Dripping-zone penalty.  Below the cohesive zone, liquid iron and slag
    // occupy part of the void and the gas must squeeze past.  The standard
    // treatment scales resistance by (eps/(eps - h_l))^n with n ~ 2.
    if (liquid_holdup > 1e-6) {
        const double h = clampd(liquid_holdup, 0.0, 0.8 * e);
        const double ratio = e / std::max(e - h, 0.02);
        K *= ratio * ratio;
    }
    return std::max(K, 1.0);
}

double volumetricHeatTransfer(double T_g, double T_s, double rho_g,
                              double cp_g, double mu_g, double k_g,
                              double u_mag, double dp, double eps) {
    const double Tg = clampT(T_g);
    const double Ts = clampT(T_s);
    const double d  = std::max(dp, 4.0e-3);
    const double e  = clampd(eps, 0.02, 0.95);

    const double Re = clampd(rho_g * std::fabs(u_mag) * d / std::max(mu_g, 1e-8),
                             0.01, 1.0e5);
    const double Pr = clampd(cp_g * mu_g / std::max(k_g, 1e-4), 0.3, 1.5);

    // Ranz-Marshall with the Gunn voidage correction, which is the form
    // validated for packed beds (the bare Nu = 2 + 0.6 Re^0.5 Pr^(1/3) is a
    // single-sphere result and under-predicts in a dense bed).
    const double Nu = (7.0 - 10.0 * e + 5.0 * e * e)
                        * (1.0 + 0.7 * std::pow(Re, 0.2) * std::pow(Pr, 1.0 / 3.0))
                    + (1.33 - 2.4 * e + 1.2 * e * e)
                        * std::pow(Re, 0.7) * std::pow(Pr, 1.0 / 3.0);
    const double h_conv = std::max(Nu, 2.0) * k_g / d;

    // Radiative exchange between particle surfaces and the gas/void.  Above
    // ~1300 K this is comparable to convection, and it is the path by which
    // the raceway heats the coke bed around it.
    const double emis = 0.85;
    const double Tm = 0.5 * (Tg + Ts);
    const double h_rad = 4.0 * SIGMA_SB * emis * Tm * Tm * Tm;

    // Specific interfacial area of a packed bed of spheres
    const double a_sf = 6.0 * (1.0 - e) / d;

    return clampd((h_conv + h_rad) * a_sf, 1.0, 5.0e7);
}

double filmMassTransfer(int sp, double T_g, double P, double rho_g,
                        double mu_g, double u_mag, double dp, double eps) {
    const double D_AB = thermo::binaryDiffusivity(sp, T_g, P);
    const double d = std::max(dp, 4.0e-3);
    const double e = clampd(eps, 0.02, 0.95);
    const double Re = clampd(rho_g * std::fabs(u_mag) * d / std::max(mu_g, 1e-8),
                             0.01, 1.0e5);
    const double Sc = clampd(mu_g / std::max(rho_g * D_AB, 1e-12), 0.1, 10.0);
    // Ranz-Marshall Sherwood with the same voidage correction as above.
    const double Sh = 2.0 + 1.1 * std::pow(Re, 0.6) * std::pow(Sc, 1.0 / 3.0)
                    / std::max(e, 0.1);
    return std::max(Sh * D_AB / d, 1.0e-6);
}

void normalizeMoleFractions(double* x, int n) {
    double total = 0.0;
    for (int k = 0; k < n; ++k) {
        if (!(x[k] > EPS_MOLE)) x[k] = EPS_MOLE;
        total += x[k];
    }
    if (total < TINY) {
        for (int k = 0; k < n; ++k) x[k] = 1.0 / static_cast<double>(n);
        return;
    }
    for (int k = 0; k < n; ++k) x[k] /= total;
}

}  // namespace props
}  // namespace bf2d

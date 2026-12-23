#include "bf2d/PlantOutput.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

#include "bf2d/CohesiveZone.hpp"
#include "bf2d/Kinetics.hpp"
#include "bf2d/LiquidStream.hpp"
#include "bf2d/Properties.hpp"
#include "bf2d/SolverEnergy.hpp"
#include "bf2d/SolverSpecies.hpp"
#include "bf2d/Thermo.hpp"

namespace bf2d {

namespace {

// Flow-weighted average of a cell-centred field over the top outflow.
double topGasAverage(const Array2D& q, const Fields& f, const Mesh& mesh) {
    double num = 0.0, den = 0.0;
    const int nz = mesh.nz;
    for (int i = 0; i < mesh.nr; ++i) {
        if (!mesh.active(i, nz - 1)) continue;
        const double m = f.rho_g(i, nz - 1) * std::max(f.u_z(i, nz), 0.0)
                       * mesh.area_z(i, nz);
        num += m * q(i, nz - 1);
        den += m;
    }
    if (den > 1e-9) return num / den;
    // Fall back to an unweighted mean if the outflow has not developed yet.
    double s = 0.0; int n = 0;
    for (int i = 0; i < mesh.nr; ++i)
        if (mesh.active(i, nz - 1)) { s += q(i, nz - 1); ++n; }
    return n ? s / n : 0.0;
}

// Share of a floor cell's iron and slag that leaves as liquid stream (at
// T_l), the rest leaving with the bed (at T_s).
double liquidShareOut(const Fields& f, const Parameters& p, int i, int j) {
    return liquidStreamOn(p) ? drainingShare(clampd(f.softening(i, j), 0.0, 1.0)) : 0.0;
}

// Mixing-cup temperature numerator of the non-coke flow a cell sends down
// [kg K/s], and that flow [kg/s].
void nonCokeExit(const Fields& f, const Parameters& p, int i, int j,
                 double& mT, double& m) {
    double ml = 0.0;
    for (int ph = 0; ph < NSOLID; ++ph)
        if (ph != C_coke) ml += std::max(f.m_desc_ph[ph](i, j), 0.0);
    const double lam = liquidShareOut(f, p, i, j);
    mT = ml * (lam * f.T_l(i, j) + (1.0 - lam) * f.T_s(i, j));
    m = ml;
}

// Total enthalpy (formation + sensible) [W] of what a floor cell
// discharges, phase by phase, each part at the temperature it leaves at.
double floorDischargeEnthalpy(const Fields& f, const Parameters& p, int i, int j) {
    std::array<double, NSOLID> fs;
    for (int ph = 0; ph < NSOLID; ++ph) fs[ph] = std::max(f.f_solid[ph](i, j), 0.0);
    double T_sol = 0.0, T_liq = 0.0;
    localMeltingRange(fs, f.metallization(i, j), p, T_sol, T_liq);
    const double lam = liquidShareOut(f, p, i, j);
    const double Ts = f.T_s(i, j), Tl = f.T_l(i, j);
    double H = 0.0;
    for (int ph = 0; ph < NSOLID; ++ph) {
        const double mph = std::max(f.m_desc_ph[ph](i, j), 0.0);
        if (mph <= 0.0) continue;
        std::array<double, NSOLID> unit; unit.fill(0.0); unit[ph] = 1.0;
        const double hf = thermo::solidHMolar(ph, T_REF_THERMO) / MW_SOLID[ph];
        const double ml = (ph == C_coke) ? 0.0 : lam * mph;
        H += (mph - ml) * (hf + thermo::solidHSensibleMass(unit.data(), Ts, T_sol, T_liq))
           + ml * (hf + thermo::solidHSensibleMass(unit.data(), Tl, T_sol, T_liq));
    }
    return H;
}

// Volume integral of a volumetric rate over the active domain.
double volumeIntegral(const Array2D& q, const Mesh& mesh) {
    double s = 0.0;
    for (int j = 0; j < mesh.nz; ++j)
        for (int i = 0; i < mesh.nr; ++i)
            if (mesh.active(i, j)) s += q(i, j) * mesh.vol(i, j);
    return s;
}

}  // namespace

// ===========================================================================
PlantPrediction predictPlantOutput(const Fields& f, const Mesh& mesh,
                                   const Parameters& p, const Raceway& rw,
                                   double wall_loss_W) {
    PlantPrediction o;
    const int nr = mesh.nr, nz = mesh.nz;

    // =======================================================================
    //  1.  Iron balance and production rate
    // =======================================================================
    // Iron entering with the ferrous burden.  Iron is conserved: every atom
    // charged leaves as hot metal, so production follows from the charge, and
    // the field solution tells us how completely it was reduced.
    const double Fe_in_kg_s = p.ore_rate_kg_s * p.ore_fe_content_mass;

    // Metallization achieved at the bottom of the shaft, area-weighted.
    double met_num = 0.0, met_den = 0.0;
    {
        // Read the product where it actually leaves: the lowest active row.
        // Sampling part-way up the bosh instead reports burden that is still
        // descending and still reducing, and understates the final degree of
        // metallization by tens of percent.
        int j_ref = 0;
        for (int j = 0; j < nz; ++j) {
            bool any = false;
            for (int i = 0; i < nr; ++i) if (mesh.active(i, j)) { any = true; break; }
            if (any) { j_ref = j; break; }
        }
        for (int i = 0; i < nr; ++i) {
            if (!mesh.active(i, j_ref)) continue;
            std::array<double, NSOLID> fs;
            for (int ph = 0; ph < NSOLID; ++ph) fs[ph] = f.f_solid[ph](i, j_ref);
            const ReductionState rs = reductionState(fs);
            const double w = mesh.area_z(i, j_ref) * f.rho_s_bulk(i, j_ref)
                           * f.u_s(i, j_ref);
            met_num += w * rs.metallization;
            met_den += w;
        }
    }
    o.metallization_pct = (met_den > 1e-12 ? met_num / met_den : 0.0) * 100.0;

    // Hot metal is iron plus dissolved carbon, silicon, manganese and sulphur.
    // Carbon and silicon are computed below and the rate is then iterated once,
    // which converges immediately because the corrections are a few percent.
    double hm_kg_s = Fe_in_kg_s / 0.945;
    o.hot_metal_kg_s = hm_kg_s;

    // =======================================================================
    //  2.  Hot metal temperature
    // =======================================================================
    // What is tapped is the liquid that has finished descending and collected
    // in the hearth pool BELOW the tuyeres -- so that is what is sampled, and
    // it is weighted by liquid MASS, because the pool is well mixed over the
    // hours between casts.
    //
    // Two things were wrong with sampling a flux-weighted band that reached up
    // to the top of the raceway instead.
    //
    // The band.  It extended a full metre ABOVE the tuyeres, which is metal
    // still in mid-fall through the raceway zone, at peak superheat, on its way
    // down.  That metal has not been tapped and has not yet given its
    // superheat back to the deadman coke.  Averaging it in reads the furnace
    // during superheat rather than after it settles: the cells it picks up sit
    // at 1700-1800 C against a pool at 1500.
    //
    // The weight.  Summing vol * rho * u * T over a VOLUME is neither of the
    // two things it could sensibly be.  A mixing-cup (stream) temperature is a
    // flux integral over a PLANE, dA not dV; an inventory temperature is a mass
    // integral over a volume, with no velocity in it at all.  The volume form
    // has an extra length factor and biases hard toward wherever the liquid
    // moves fastest -- the narrow, hot dripping channels -- which is precisely
    // the material that is least representative of the pool.
    //
    // The practical test is robustness to the arbitrary part of the choice.
    // Over the pool the answer moves by about 20 C as the band is widened over
    // a tenfold range; flux-weighted over a volume it swings 1565 -> 1626 C
    // over the same range and lands outside the tapping band.  A KPI that
    // depends that strongly on a modelling convention is measuring the
    // convention.
    //
    // One further subtlety, and it is the one that decides whether the number
    // responds to anything.  The weight must NOT include rho_s_bulk.  In a real
    // hearth the pool is a continuous bath -- liquid fraction of order one --
    // but this model has no free-bath formulation and carries the hearth as a
    // packed bed with liquid trickling through it, so rho_s_bulk there is the
    // dripping-zone HOLDUP correlation, 0.03-0.05, not a bath density.  That
    // correlation is anti-correlated with temperature: hotter cells hold less.
    // Weighting by it therefore cancels the very signal the KPI exists to show
    // -- raising blast temperature 1100 -> 1280 C moves the mass-weighted
    // answer by +0.8 C and the volume-weighted answer by +19.7 C, on identical
    // fields.  Volume weighting is also the physically correct limit, because
    // it is what a well-mixed bath of uniform liquid density gives.
    {
        // The pool: everything at or below the tuyere elevation.  On a very
        // coarse mesh no cell centre may fall below it, so the bottom row is
        // always included -- an empty sample is worse than a shallow one.
        const double z_pool_top = p.tuyere_elevation;
        double num = 0.0, den = 0.0;
        for (int j = 0; j < nz; ++j) {
            if (j > 0 && mesh.z_c[j] > z_pool_top) continue;
            for (int i = 0; i < nr; ++i) {
                if (!mesh.active(i, j)) continue;
                if (rw.cavity(i, j)) continue;      // liquid does not sit in the void
                // Liquid VOLUME held in the cell: the non-coke share of the
                // condensed phase, at uniform liquid density.  Coke is excluded
                // because it is drained past, not tapped.
                const double f_liq = std::max(1.0 - f.f_solid[C_coke](i, j), 0.0);
                const double v = mesh.vol(i, j) * f_liq;
                num += v * f.T_s(i, j);
                den += v;
            }
        }
        const double T_pool = (den > 1e-12) ? num / den
                                            : maskedMean(f.T_s, mesh.active);
        o.hot_metal_temperature_C = T_pool - 273.15;
        o.hearth_pool_temperature_C = o.hot_metal_temperature_C;

        // With the descent flux the liquid leaving the domain is a defined
        // stream -- the per-phase floor flows -- so the hot metal is that
        // stream's mixing-cup temperature: what actually runs into the hearth
        // and what the energy balance prices.  The pool average above stays
        // as a diagnostic.  It read 1567 C while the liquid leaving the floor
        // averaged 1821 C, a 250 K gap the balance carried and the report hid.
        //
        // The domain stops half a metre below the tuyeres, at the top of the
        // hearth sump.  What is TAPPED has first lain in the sump, whose
        // walls and bottom are cooled: plants measure 0.1 GJ/tHM or so of
        // hearth heat load, about 5 MW here, which takes ~90 K off the iron
        // and slag.  So the tapping temperature is the floor stream less
        // Parameters::hearth_heat_loss_W, and the floor stream is reported
        // as the temperature entering the hearth.
        //
        // The sump also finishes reducing the slag: the FeO it still carries
        // at the floor -- tuyere-level slag -- is reduced by the metal's
        // carbon and the deadman coke, FeO(l) + [C] -> Fe(l) + CO, taking its
        // heat from the liquid (Parameters::hearth_feo_reduction).
        if (p.descent_flux_energy && !p.persist_solid_inventory) {
            double m_liq = 0.0;
            const double T_floor = floorLiquidTemperature(f, mesh, p, &m_liq);
            if (m_liq > 1e-9 && T_floor > 0.0) {
                double mcp = 0.0;    // W/K of the liquid leaving the floor
                double m_feo = 0.0;  // kg/s FeO leaving the floor
                for (int j = 0; j < nz; ++j)
                    for (int i = 0; i < nr; ++i) {
                        if (!mesh.active(i, j) || !mesh.floor_out(i, j)) continue;
                        m_feo += std::max(f.m_desc_ph[FeO](i, j), 0.0);
                        for (int ph = 0; ph < NSOLID; ++ph) {
                            if (ph == C_coke) continue;
                            const double cpl = (ph == Fe_met) ? 820.0
                                             : (ph == Gangue) ? 1250.0 : 950.0;
                            mcp += std::max(f.m_desc_ph[ph](i, j), 0.0) * cpl;
                        }
                    }
                // FeO(l) + C(dissolved) -> Fe(l) + CO: the solid-phase
                // reaction enthalpy, corrected for both melts and for the
                // carbon coming from solution (22 kJ/mol above graphite).
                const double n_red = clampd(p.hearth_feo_reduction, 0.0, 1.0)
                                   * m_feo / MW_SOLID[FeO];
                const double dH_red = thermo::reactionDeltaH(RX_DIRECT_RED, T_floor)
                                    - thermo::solidFusionMolar(FeO)
                                    + thermo::solidFusionMolar(Fe_met) - 22000.0;
                const double Q_sump_red = n_red * std::max(dH_red, 0.0);
                o.hearth_inlet_temperature_C = T_floor - 273.15;
                o.hot_metal_temperature_C = T_floor - 273.15
                    - (std::max(p.hearth_heat_loss_W, 0.0) + Q_sump_red)
                      / std::max(mcp, 1.0);
            }
        }
    }

    // =======================================================================
    //  3.  Slag rate and chemistry
    // =======================================================================
    {
        // Gangue charged from all sources.
        const double m_Fe = Fe_in_kg_s;
        const double n_Fe = m_Fe / MW_SOLID[Fe_met];
        const double n_Fe_as_FeO = n_Fe * p.ore_feo_fraction;
        const double m_FeO   = n_Fe_as_FeO * MW_SOLID[FeO];
        const double m_Fe2O3 = 0.5 * (n_Fe - n_Fe_as_FeO) * MW_SOLID[Fe2O3];
        const double ore_gangue = std::max(p.ore_rate_kg_s - m_Fe2O3 - m_FeO, 0.0);
        const double coke_ash   = p.coke_rate_kg_s * p.coke_ash_fraction;
        const double pci_ash    = rw.pci_kg_s * p.pci_ash_mass_frac;
        const double flux_oxide = p.flux_rate_kg_s
                                * (p.flux_cao_fraction + p.flux_mgo_fraction);

        // Silica reduced to silicon leaves the slag -- the silicon the metal
        // took up, which is what the kinetics carry (net transfer; the SiO
        // the metal does not absorb returns to the slag).  However fast the
        // kinetics run, no more silica can be reduced than the burden
        // carries: a plant recovers at most a few percent of charged SiO2 as
        // dissolved silicon.  Capping here keeps the slag rate physical even
        // if the silicon sub-model is mis-calibrated for an unusual case.
        const double sio2_charged =
            (ore_gangue * p.gangue_sio2_fraction
           + (coke_ash + pci_ash) * 0.50);
        const double n_SiO_raw = volumeIntegral(f.sio_gen, mesh);   // mol/s
        const double n_SiO_max = 0.25 * sio2_charged / MW_SOLID[Gangue];
        const double n_SiO = std::min(n_SiO_raw, n_SiO_max);
        const double m_SiO2_lost = n_SiO * MW_SOLID[Gangue];

        o.slag_kg_s = std::max(ore_gangue + coke_ash + pci_ash + flux_oxide - m_SiO2_lost
            - p.ore_rate_kg_s * (p.ore_manganese_fraction * p.manganese_yield + p.ore_phosphorus_fraction), 0.0);
        o.slag_rate_kg_tHM = o.slag_kg_s / std::max(hm_kg_s, 1e-9) * 1000.0;

        // Basicity.  The gangue analysis supplies the SiO2 and Al2O3 shares;
        // the balance is CaO + MgO, to which the flux adds directly.
        const double sio2_ore = ore_gangue * p.gangue_sio2_fraction;
        const double al2o3    = ore_gangue * p.gangue_al2o3_fraction
                              + coke_ash * 0.28 + pci_ash * 0.25;
        const double sio2_ash = (coke_ash + pci_ash) * 0.50;
        const double sio2 = std::max(sio2_ore + sio2_ash - m_SiO2_lost, 1e-6);
        const double cao  = ore_gangue * std::max(1.0 - p.gangue_sio2_fraction
                                                - p.gangue_al2o3_fraction, 0.0) * 0.65
                          + p.flux_rate_kg_s * p.flux_cao_fraction;
        const double mgo  = p.flux_rate_kg_s * p.flux_mgo_fraction
                          + ore_gangue * 0.04;

        o.slag_basicity_B2 = cao / sio2;
        o.slag_basicity_B4 = (cao + mgo) / (sio2 + al2o3);
        o.slag_temperature_C = o.hot_metal_temperature_C + 35.0;
    }

    // =======================================================================
    //  4.  Hot metal analysis
    // =======================================================================
    {
        const double T_hm = o.hot_metal_temperature_C;

        // ---- Silicon ------------------------------------------------------
        // The silicon the dripping metal took up in the hot coke bed: the
        // kinetics carry the net transfer, the absorbed share rising with the
        // metal's temperature and falling with slag basicity (Kinetics.cpp).
        const double n_Si = volumeIntegral(f.sio_gen, mesh);         // mol/s
        const double m_Si = n_Si * 0.0280855;                        // kg/s
        o.hm_silicon_pct = clampd(m_Si / std::max(hm_kg_s, 1e-9) * 100.0, 0.05, 3.0);

        // ---- Sulphur ------------------------------------------------------
        // Sulphur input from coke, coal and ore, distributed between metal and
        // slag by the partition ratio Ls.  The sulphide-capacity correlation
        // of Sosinsky & Sommerville is used, in its practical Ls form.
        const double S_in = p.coke_rate_kg_s * p.coke_sulphur_mass
                          + rw.pci_kg_s * 0.005
                          + p.ore_rate_kg_s * p.ore_sulphur_ppm * 1e-6;
        const double T_K = T_hm + 273.15;
        // log Ls rises with basicity, with temperature, and with how reducing
        // the hearth is (high [Si] means low oxygen potential, good for sulphur
        // removal -- the classic hot-furnace / low-sulphur link).
        //
        // Anchored so that B4 = 1.0 at 1500 C with 0.5% Si gives Ls ~ 40,
        // which is mid-range for a well-run furnace.  The temperature term is
        // worth about +0.45 decades per 100 K, again matching plant practice;
        // note that it must RAISE Ls as the hearth gets hotter.
        const double logLs = -0.10 + 1.82 * o.slag_basicity_B4
                           + 15000.0 * (1.0 / 1773.0 - 1.0 / std::max(T_K, 1200.0))
                           + 0.45 * std::log10(std::max(o.hm_silicon_pct, 0.05));
        o.sulphur_partition_Ls = clampd(std::pow(10.0, logLs), 2.0, 200.0);

        const double slag_per_hm = o.slag_kg_s / std::max(hm_kg_s, 1e-9);
        // S_in = [S]*m_HM + (S)*m_slag,  (S) = Ls*[S]
        const double denom = hm_kg_s * (1.0 + o.sulphur_partition_Ls * slag_per_hm);
        o.hm_sulphur_pct = clampd(S_in / std::max(denom, 1e-9) * 100.0,
                                  0.001, 0.20);

        // ---- Manganese and phosphorus: from the charge ---------------------
        const double ore_pct = p.ore_rate_kg_s / std::max(hm_kg_s, 1e-9) * 100.0;
        o.hm_manganese_pct  = clampd(ore_pct * p.ore_manganese_fraction * p.manganese_yield, 0.0, 3.0);
        o.hm_phosphorus_pct = clampd(ore_pct * p.ore_phosphorus_fraction, 0.0, 2.0);

        // ---- Carbon -------------------------------------------------------
        // Hot metal leaves the hearth close to carbon saturation.  Silicon,
        // sulphur and phosphorus depress the solubility; manganese raises it.
        const double C_sat = 4.30 + 0.0031 * (T_hm - 1450.0)
                           - 0.27 * o.hm_silicon_pct
                           - 0.40 * o.hm_sulphur_pct
                           - 0.35 * o.hm_phosphorus_pct
                           + 0.03 * o.hm_manganese_pct;
        o.hm_carbon_pct = clampd(C_sat, 3.0, 5.2);

        // Refine the hot-metal rate now that the analysis is known.
        const double non_Fe = (o.hm_carbon_pct + o.hm_silicon_pct + o.hm_sulphur_pct
                             + o.hm_manganese_pct + o.hm_phosphorus_pct) / 100.0;
        hm_kg_s = Fe_in_kg_s / std::max(1.0 - non_Fe, 0.8);
        o.hot_metal_kg_s = hm_kg_s;
    }

    o.hot_metal_t_per_day = o.hot_metal_kg_s * 86.4;      // kg/s -> t/day
    {
        const double V_work = p.workingVolume_m3();
        o.productivity_t_m3_day = o.hot_metal_t_per_day / std::max(V_work, 1.0);
    }
    o.slag_rate_kg_tHM = o.slag_kg_s / std::max(o.hot_metal_kg_s, 1e-9) * 1000.0;

    // =======================================================================
    //  5.  Fuel rates
    // =======================================================================
    {
        const double hm_t_s = o.hot_metal_kg_s / 1000.0;
        o.coke_rate_kg_tHM = p.coke_rate_kg_s / std::max(hm_t_s, 1e-9);
        o.pci_rate_kg_tHM  = rw.pci_kg_s / std::max(hm_t_s, 1e-9);
        o.total_fuel_kg_tHM = o.coke_rate_kg_tHM + o.pci_rate_kg_tHM;

        // Replacement ratio: how much coke a kilogram of coal displaces, on a
        // carbon-equivalent basis corrected for the coal's lower burnout.
        if (o.pci_rate_kg_tHM > 1e-6) {
            o.replacement_ratio =
                (p.pci_carbon_mass_frac * p.pci_burnout) / std::max(p.coke_fixed_carbon, 0.1);
        }

        // Solution-loss carbon: all the coke carbon gasified outside the
        // raceway -- by CO2 and H2O, and by the oxides it reduces directly
        // (FeO in the primary slag, SiO2).  That is the plant quantity: the
        // carbon balance's total gasification less the tuyere carbon.  It
        // used to count the Boudouard and water-gas reactions only, which
        // left out the explicit FeO + C route that carries most of this
        // model's direct reduction and reported 13 kg/tHM for ~65.
        const double per_t = 1.0 / std::max(hm_t_s, 1e-9), kgC = MW_SOLID[C_coke] * per_t;   // mol C/s -> kg/tHM
        o.c_gasified_kg_tHM = (volumeIntegral(f.rate[RX_BOUDOUARD], mesh) + volumeIntegral(f.rate[RX_WATER_GAS], mesh)) * kgC;
        o.c_direct_reduction_kg_tHM = volumeIntegral(f.rate[RX_DIRECT_RED], mesh) * kgC;
        o.c_silicon_kg_tHM = 2.0 * volumeIntegral(f.rate[RX_SIO2_RED], mesh) * kgC;
        o.solution_loss_C_kg_tHM = o.c_gasified_kg_tHM + o.c_direct_reduction_kg_tHM + o.c_silicon_kg_tHM;
        o.c_raceway_coke_kg_tHM = rw.carbon_burnt_kg_s * per_t;
        o.c_raceway_coal_kg_tHM = rw.pci_carbon_kg_s * per_t;
    }

    // =======================================================================
    //  6.  Top gas
    // =======================================================================
    {
        double x_top[NGAS];
        for (int k = 0; k < NGAS_TRANSPORT; ++k)
            x_top[k] = topGasAverage(f.x_gas[k], f, mesh);
        for (int k = NGAS_TRANSPORT; k < NGAS; ++k) x_top[k] = 0.0;
        props::normalizeMoleFractions(x_top, NGAS_TRANSPORT);

        o.x_top_CO  = x_top[CO]  * 100.0;
        o.x_top_CO2 = x_top[CO2] * 100.0;
        o.x_top_H2  = x_top[H2]  * 100.0;
        o.x_top_H2O = x_top[H2O] * 100.0;
        o.x_top_N2  = x_top[N2]  * 100.0;

        o.eta_CO_pct = x_top[CO2] / std::max(x_top[CO] + x_top[CO2], 1e-12) * 100.0;
        o.eta_H2_pct = x_top[H2O] / std::max(x_top[H2] + x_top[H2O], 1e-12) * 100.0;

        o.top_gas_temperature_C = topGasAverage(f.T_g, f, mesh) - 273.15;

        // Top-gas volume from the mass flow leaving the uptakes.
        double m_out = 0.0;
        for (int i = 0; i < nr; ++i) {
            if (!mesh.active(i, nz - 1)) continue;
            m_out += f.rho_g(i, nz - 1) * std::max(f.u_z(i, nz), 0.0)
                   * mesh.area_z(i, nz);
        }
        double mw_top = 0.0;
        for (int k = 0; k < NGAS_TRANSPORT; ++k) mw_top += x_top[k] * MW_GAS[k];
        mw_top = std::max(mw_top, 1e-6);
        o.top_gas_Nm3_s = m_out / mw_top * MOL_VOL_NTP;
        o.top_gas_Nm3_tHM = o.top_gas_Nm3_s
                          / std::max(o.hot_metal_kg_s / 1000.0, 1e-9);

        // eta_H2 as plants define it, from the hydrogen balance: the share of
        // the hydrogen that left as water because it reduced ore.  The
        // burden's own moisture, driven off in the throat, is top-gas water
        // too but reduced nothing; counted in, it added ~8 points (round 8).
        {
            const double n_top = o.top_gas_Nm3_s / MOL_VOL_NTP;
            const double n_moist = p.ore_rate_kg_s * p.ore_moisture_fraction
                                 / MW_GAS[H2O];
            const double n_h2o_red = std::max(n_top * x_top[H2O] - n_moist, 0.0);
            const double n_h2      = n_top * x_top[H2];
            if (n_h2 + n_h2o_red > 1e-12)
                o.eta_H2_pct = n_h2o_red / (n_h2 + n_h2o_red) * 100.0;
        }

        // Lower heating value: CO 12.63 MJ/Nm3, H2 10.79 MJ/Nm3.
        o.top_gas_CV_kJ_Nm3 = x_top[CO] * 12630.0 + x_top[H2] * 10790.0;
    }

    // =======================================================================
    //  7.  Process state
    // =======================================================================
    o.raft_C = rw.T_flame - 273.15;
    o.raceway_depth_m = rw.depth;
    o.T_max_gas_C   = maskedMax(f.T_g, mesh.active) - 273.15;
    o.T_max_solid_C = maskedMax(f.T_s, mesh.active) - 273.15;
    o.heat_loss_MW  = wall_loss_W / 1.0e6;

    // Direct reduction degree, as Rist defines it and plants quote it: of the
    // oxygen removed from wustite (FeO -> Fe), the fraction removed by
    // carbon.  Carbon takes it two ways, and both count: explicitly, liquid
    // FeO on coke below the cohesive zone, and through the gas, where the
    // CO2 (H2O) a reduction makes is turned straight back into CO (H2) by
    // solution loss (water gas) -- net, FeO + C -> Fe + CO.
    //
    // It used to divide by the oxygen removed from ALL three stages.  The
    // hematite and magnetite stages are reduced by gas alone, so that diluted
    // the figure by about a third (0.20 for a Rist degree of 0.30).
    {
        const double n_O_wus =
              volumeIntegral(f.rate[RX_WUS_CO], mesh)
            + volumeIntegral(f.rate[RX_WUS_H2], mesh)
            + volumeIntegral(f.rate[RX_DIRECT_RED], mesh);
        const double n_C_red =
              volumeIntegral(f.rate[RX_BOUDOUARD], mesh)
            + volumeIntegral(f.rate[RX_WATER_GAS], mesh)
            + volumeIntegral(f.rate[RX_DIRECT_RED], mesh);
        o.direct_reduction_degree =
            clampd(n_C_red / std::max(n_O_wus, 1e-12), 0.0, 1.0);
    }

    // Cohesive-zone extent
    {
        double z_lo = 1e30, z_hi = -1e30;
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) {
                if (!mesh.active(i, j) || !f.in_cz(i, j)) continue;
                z_lo = std::min(z_lo, mesh.z_c[j]);
                z_hi = std::max(z_hi, mesh.z_c[j]);
            }
        if (z_hi >= z_lo) {
            o.cz_bottom_m = z_lo;
            o.cz_top_m = z_hi;
            o.cz_thickness_m = z_hi - z_lo;
        }
    }

    // Pressure drop and permeability
    {
        double p_bot = 0.0, a_bot = 0.0;   // area-weighted over the floor row
        for (int i = 0; i < nr; ++i)
            if (mesh.active(i, 0)) { p_bot += f.P(i, 0) * mesh.area_z(i, 0); a_bot += mesh.area_z(i, 0); }
        if (a_bot > 0.0) p_bot /= a_bot;
        o.blast_pressure_bar = p_bot / 1e5;
        o.pressure_drop_bar = (p_bot - p.top_pressure) / 1e5;
        // Permeability index in the form plants use: blast volume divided by
        // pressure drop.  Higher is a more open furnace.
        o.permeability_index = (o.pressure_drop_bar > 0.0)
            ? p.blast_rate_Nm3_min / (o.pressure_drop_bar * 1000.0) : 0.0;
    }

    // Residence times
    {
        // From the gas and burden each cell holds (a plain mean over cells
        // weighted small cells like large ones: 5.9 s and 7.2 h for 8.2 and 8.8).
        double m_out = 0.0, inv_g = 0.0, inv_s = 0.0;
        for (int i = 0; i < nr; ++i)
            if (mesh.active(i, nz - 1))
                m_out += f.rho_g(i, nz - 1) * std::max(f.u_z(i, nz), 0.0) * mesh.area_z(i, nz);
        for (int j = 0; j < nz; ++j) for (int i = 0; i < nr; ++i) if (mesh.active(i, j)) {
            inv_g += f.eps(i, j) * f.rho_g(i, j) * mesh.vol(i, j);
            inv_s += f.rho_s_bulk(i, j) * mesh.vol(i, j);
        }
        o.gas_residence_time_s   = inv_g / std::max(m_out, 1e-9);
        o.solid_residence_time_h = inv_s / std::max(p.totalBurden_kg_s(), 1e-9) / 3600.0;
    }

    // Thermal reserve zone: the temperature plateau in the middle of the shaft,
    // where gas and solid run within ~50 K of each other.  Its existence and
    // its level (around 950-1000 C) is the classic signature of a correctly
    // operating furnace, and a model that does not reproduce it has its heat
    // balance wrong somewhere.
    //
    // Found as the plateau it is, the way a vertical probe finds it: on the
    // axial profile of the solid temperature at each radius, the 100 K
    // window (600-1150 C) that the profile stays inside over the greatest
    // HEIGHT.  The plateau temperatures and heights of the radii that have
    // one (at least 1 m) are averaged over the cross-section.
    //
    // The old figure averaged every row between 527 and 1127 C whose gas and
    // solid ran within 120 K: a shaft heating steadily from 550 to 1100 C
    // with no plateau at all scored ~800 C, so the number said nothing about
    // whether a reserve zone existed or where it sat.  The round-7 figure
    // looked for the plateau on the cross-section mean profile instead; but
    // the plateau sits higher at mid-radius than near the wall, and the mean
    // of profiles whose plateaus are at different heights has none: 695 C
    // over the mean where every radius had its own at 820-860 C.
    {
        double sT = 0.0, sH = 0.0, sA = 0.0;
        for (int i = 0; i < nr; ++i) {
            std::vector<double> Tz, hz;
            for (int j = 0; j < nz; ++j) {
                if (!mesh.active(i, j)) continue;
                Tz.push_back(f.T_s(i, j) - 273.15);
                hz.push_back(mesh.dz[j]);
            }
            double best_H = 0.0, best_T = 0.0;
            for (double T0 = 600.0; T0 <= 1050.0 + 1e-9; T0 += 5.0) {
                double H = 0.0, HT = 0.0;
                for (std::size_t k = 0; k < Tz.size(); ++k)
                    if (Tz[k] >= T0 && Tz[k] < T0 + 100.0) { H += hz[k]; HT += hz[k] * Tz[k]; }
                if (H > best_H + 1e-9) { best_H = H; best_T = HT / H; }
            }
            if (best_H < 1.0) continue;
            const double A = mesh.area_z(i, 0);    // the annulus
            sT += A * best_T; sH += A * best_H; sA += A;
        }
        if (sA > 0.0) {
            o.thermal_reserve_T_C = sT / sA;
            o.thermal_reserve_height_m = sH / sA;
        }
    }

    // =======================================================================
    //  8.  Balance closure -- reported honestly, not patched
    // =======================================================================
    const double hm_t_s_local = o.hot_metal_kg_s / 1000.0;

    // Oxygen leaving through the floor in unreduced oxide [mol/s]; set below.
    // The iron balance from what actually leaves the floor: the metal stream
    // carries the dissolved silicon as metal, so it is taken off.
    const double m_Si_metal = volumeIntegral(f.sio_gen, mesh) * 0.0280855;   // kg/s
    double n_O_floor_oxide = 0.0;

    // ---- Carbon ------------------------------------------------------------
    {
        // Carbonate carbon is charged with the flux and leaves as top-gas CO2
        // once the limestone calcines, so it belongs on the input side.
        const double C_in = p.coke_rate_kg_s * p.coke_fixed_carbon
                          + rw.pci_kg_s * p.pci_carbon_mass_frac
                          + p.flux_rate_kg_s * p.flux_co2_fraction
                            * MW_SOLID[C_coke] / MW_GAS[CO2];

        // Surplus coke: carbon still in the bed as it leaves the bottom of the
        // modelled domain.  At a true steady state a furnace consumes exactly
        // what it charges, so a non-zero value here says the coke rate and the
        // blast rate do not match -- a real and useful finding, but only if it
        // is reported rather than absorbed into the closure error.
        double coke_out = 0.0;
        {
            int j_out = 0;
            for (int j = 0; j < nz; ++j) {
                bool any = false;
                for (int i = 0; i < nr; ++i) if (mesh.active(i, j)) { any = true; break; }
                if (any) { j_out = j; break; }
            }
            for (int i = 0; i < nr; ++i) {
                if (!mesh.active(i, j_out)) continue;
                // Coke travels with the packed bed, not with the draining
                // liquid, so it is fluxed at the bed velocity -- and as the
                // transported inventory, exactly as the transport removes it
                // through this face.
                const double c_coke = f.c_solid_valid
                    ? f.c_solid[C_coke](i, j_out)
                    : f.f_solid[C_coke](i, j_out) * f.rho_s_bulk(i, j_out);
                coke_out += c_coke * std::fabs(f.u_s(i, j_out))
                          * mesh.area_z(i, j_out);
            }
            // With the descent flux the per-phase floor flows ARE the
            // discharge (every cell with no active cell below releases its
            // flow); the inventory at the bottom row is not what leaves.
            if (p.descent_flux_energy && !p.persist_solid_inventory) {
                coke_out = 0.0;
                for (int j = 0; j < nz; ++j)
                    for (int i = 0; i < nr; ++i) {
                        if (!mesh.active(i, j)) continue;
                        if (!mesh.floor_out(i, j)) continue;
                        coke_out += f.m_desc_ph[C_coke](i, j);
                    }
            }
        }
        // Oxide leaving through the floor, unreduced.  With a carried inventory
        // the transport conserves every phase, so what reaches the bottom is
        // what the furnace actually discharges -- and any iron still bound as
        // oxide there carries its oxygen out with it.  The oxygen balance used
        // to count only the top gas, on the assumption that this was
        // negligible; with conservation enforced it was 13% of the iron.
        if (f.c_solid_valid && p.persist_solid_inventory) {
            int j_floor = 0;
            for (int j = 0; j < nz; ++j) {
                bool any = false;
                for (int i = 0; i < nr; ++i) if (mesh.active(i, j)) { any = true; break; }
                if (any) { j_floor = j; break; }
            }
            double Fe_ox = 0.0, Fe_tot = 0.0, m_feo = 0.0;
            n_O_floor_oxide = 0.0;
            for (int ph = 0; ph < NSOLID; ++ph) {
                double q = 0.0;
                for (int i = 0; i < nr; ++i) {
                    if (!mesh.active(i, j_floor)) continue;
                    const double u = (ph == C_coke) ? f.u_s(i, j_floor)
                                                    : f.u_liq(i, j_floor);
                    q += f.c_solid[ph](i, j_floor) * std::fabs(u)
                       * mesh.area_z(i, j_floor);
                }
                const double n_Fe = q / MW_SOLID[ph] * FE_PER_FORMULA[ph];
                Fe_tot += n_Fe;
                if (ph != Fe_met) Fe_ox += n_Fe;
                if (ph == FeO) m_feo += q;
                n_O_floor_oxide += q / MW_SOLID[ph] * O_PER_FORMULA[ph];
            }
            o.fe_balance_error_pct = (Fe_tot * MW_SOLID[Fe_met] - m_Si_metal - Fe_in_kg_s)
                                   / std::max(Fe_in_kg_s, 1e-9) * 100.0;
            o.unreduced_iron_pct = (Fe_tot > 1e-12) ? Fe_ox / Fe_tot * 100.0 : 0.0;
            o.slag_FeO_pct = m_feo / std::max(m_feo + o.slag_kg_s, 1e-9) * 100.0;
        } else if (p.descent_flux_energy) {
            // The descent's per-phase flows ARE the discharge in this mode:
            // every cell with no active cell below it releases its flow.
            double Fe_ox = 0.0, Fe_tot = 0.0, m_feo = 0.0;
            n_O_floor_oxide = 0.0;
            for (int j = 0; j < nz; ++j)
                for (int i = 0; i < nr; ++i) {
                    if (!mesh.active(i, j)) continue;
                    if (!mesh.floor_out(i, j)) continue;
                    for (int ph = 0; ph < NSOLID; ++ph) {
                        const double q = f.m_desc_ph[ph](i, j);
                        const double n_Fe = q / MW_SOLID[ph] * FE_PER_FORMULA[ph];
                        Fe_tot += n_Fe;
                        if (ph != Fe_met) Fe_ox += n_Fe;
                        if (ph == FeO) m_feo += q;
                        n_O_floor_oxide += q / MW_SOLID[ph] * O_PER_FORMULA[ph];
                    }
                }
            o.fe_balance_error_pct = (Fe_tot * MW_SOLID[Fe_met] - m_Si_metal - Fe_in_kg_s)
                                   / std::max(Fe_in_kg_s, 1e-9) * 100.0;
            o.slag_FeO_hearth_inlet_pct =
                m_feo / std::max(m_feo + o.slag_kg_s, 1e-9) * 100.0;
            // Tapped: after the sump has reduced its share (see the hot-metal
            // temperature above).  Its oxygen leaves as CO, its carbon came
            // out of the metal's: the carbon and oxygen balances, which count
            // the dissolved carbon and the oxygen in floor oxide, are unchanged.
            const double red = clampd(p.hearth_feo_reduction, 0.0, 1.0);
            const double n_red = red * m_feo / MW_SOLID[FeO];
            o.unreduced_iron_pct = (Fe_tot > 1e-12)
                ? std::max(Fe_ox - n_red, 0.0) / Fe_tot * 100.0 : 0.0;
            const double m_feo_tap = (1.0 - red) * m_feo;
            o.slag_FeO_pct = m_feo_tap / std::max(m_feo_tap + o.slag_kg_s, 1e-9) * 100.0;
        }

        // Coal char that never burnt: it leaves with the top-gas dust.
        const double char_out = rw.pci_kg_s * p.pci_carbon_mass_frac
                              * (1.0 - p.pci_burnout);

        o.surplus_coke_kg_tHM = coke_out / std::max(hm_t_s_local, 1e-9);
        o.unburnt_char_kg_tHM = char_out / std::max(hm_t_s_local, 1e-9);

        // Carbon leaves as top-gas CO + CO2, as dissolved carbon in the metal,
        // as surplus coke and as unburnt char.
        const double n_C_gas = o.top_gas_Nm3_s / MOL_VOL_NTP
                             * (o.x_top_CO + o.x_top_CO2) / 100.0;
        // With the descent flux the metal carries the carbon the PDE actually
        // dissolved into it, not the saturation correlation's figure (which
        // stays the prediction of the metal analysis): otherwise the balance
        // reports carbon the model never moved.
        const bool desc_c = p.descent_flux_energy && !p.persist_solid_inventory;
        const double C_metal = desc_c ? hearthSinkStats().diss_applied
                                      : o.hot_metal_kg_s * o.hm_carbon_pct / 100.0;
        o.c_carburisation_kg_tHM = C_metal / std::max(hm_t_s_local, 1e-9);
        const double C_out = n_C_gas * MW_SOLID[C_coke]
                           + C_metal
                           + coke_out + char_out;
        o.carbon_balance_error_pct =
            (C_out - C_in) / std::max(C_in, 1e-9) * 100.0;

        {
            const CokeBudget& cb = lastCokeBudget();
            double deficit_C = std::max(cb.phantom, 0.0)
                             + std::max(cb.sink_demand - cb.sink_actual, 0.0);
            // With the descent flux the solid sources follow the flow exactly,
            // so the deficit is simply the raceway and dissolution demand the
            // coke flow could not meet.
            if (p.descent_flux_energy && !p.persist_solid_inventory) {
                const HearthSinkStats& h = hearthSinkStats();
                deficit_C = std::max(h.comb_demand - h.comb_applied, 0.0)
                          + std::max(h.diss_demand - h.diss_applied, 0.0);
            }
            o.coke_deficit_kg_tHM = deficit_C / std::max(p.coke_fixed_carbon, 0.1)
                                  / std::max(hm_t_s_local, 1e-9);
            o.solid_transient_pct = 100.0 * lastSolidTransient();
            o.energy_transient_pct = 100.0 * lastEnergyTransient();
        }

        if (std::getenv("BF2D_CARBON_DEBUG")) {
            const CokeBudget& cb = lastCokeBudget();
            const double intended = p.coke_rate_kg_s * p.coke_fixed_carbon;
            std::fprintf(stderr,
                "  C-BUDGET solid (kg C/s, + = into bed)\n"
                "    intended coke C    %9.3f\n"
                "    charged by transp. %9.3f   (diff %+.3f)\n"
                "    reactions total    %9.3f\n"
                "      of which sink    %9.3f\n"
                "      of which rxns    %9.3f   (Boudouard, DR, ...)\n"
                "    bottom outflow     %9.3f   (report says %.3f)\n"
                "    PHANTOM source     %9.3f\n"
                "    clipped (forgiven) %9.3f\n"
                "    closure            %9.3f   (charge+rxn-out+phantom)\n",
                intended, cb.charge_in, cb.charge_in - intended,
                cb.reactions, cb.hearth_sink, cb.reactions - cb.hearth_sink,
                cb.bottom_out, coke_out, cb.phantom, cb.clipped,
                cb.charge_in + cb.reactions - cb.bottom_out + cb.phantom);
            // Where is the inventory largest?  A cell whose outflow velocity
            // has collapsed while material still arrives accumulates without
            // bound, and only a persisted inventory can show it.
            if (f.c_solid_valid) {
                static const char* nm[NSOLID] = {"Fe2O3","Fe3O4","FeO","Fe","C","gangue"};
                for (int ph = 0; ph < NSOLID; ++ph) {
                    double cmax = -1.0; int bi = 0, bj = 0;
                    for (int j = 0; j < nz; ++j)
                        for (int i = 0; i < nr; ++i)
                            if (mesh.active(i, j) && f.c_solid[ph](i, j) > cmax) {
                                cmax = f.c_solid[ph](i, j); bi = i; bj = j; }
                    std::fprintf(stderr,
                        "    max c[%-6s] %11.4g kg/m3 at (%2d,%2d) z=%5.2f  "
                        "rho_bulk %7.1f  u_s %9.3g  u_liq %9.3g  dm %d dead %d\n",
                        nm[ph], cmax, bi, bj, mesh.z_c[bj], f.rho_s_bulk(bi, bj),
                        f.u_s(bi, bj), f.u_liq(bi, bj), (int)mesh.is_deadman(bi, bj),
                        (int)(bj > 0 && !mesh.active(bi, bj - 1)));
                }
            }
            if (f.c_solid_valid) {
                // What each condensed phase carries out through the floor.
                static const char* nm2[NSOLID] = {"Fe2O3","Fe3O4","FeO","Fe","C","gangue"};
                double n_O_floor = 0.0;
                std::fprintf(stderr, "  FLOOR outflow by phase (kg/s):");
                for (int ph = 0; ph < NSOLID; ++ph) {
                    double q = 0.0;
                    for (int i = 0; i < nr; ++i) {
                        if (!mesh.active(i, 0)) continue;
                        const double u = (ph == C_coke) ? f.u_s(i, 0) : f.u_liq(i, 0);
                        q += f.c_solid[ph](i, 0) * std::fabs(u) * mesh.area_z(i, 0);
                    }
                    n_O_floor += q / MW_SOLID[ph] * O_PER_FORMULA[ph];
                    std::fprintf(stderr, "  %s %.3f", nm2[ph], q);
                }
                std::fprintf(stderr, "\n  FLOOR oxygen in oxides %.2f mol/s\n", n_O_floor);
                std::fprintf(stderr, "  FLOOR by column: i  r_m  FeO_kg_s  Fe_kg_s  coke_kg_s  fc  T_C  deadman\n");
                for (int i = 0; i < nr; ++i) {
                    if (!mesh.active(i, 0)) continue;
                    const double qa = f.c_solid[FeO](i, 0) * std::fabs(f.u_liq(i, 0)) * mesh.area_z(i, 0);
                    const double qb = f.c_solid[Fe_met](i, 0) * std::fabs(f.u_liq(i, 0)) * mesh.area_z(i, 0);
                    const double qc = f.c_solid[C_coke](i, 0) * std::fabs(f.u_s(i, 0)) * mesh.area_z(i, 0);
                    std::fprintf(stderr, "     %2d %5.2f %8.3f %8.3f %8.3f %6.3f %6.0f %d\n",
                        i, mesh.r_c[i], qa, qb, qc, f.f_solid[C_coke](i, 0),
                        f.T_s(i, 0) - 273.15, (int)mesh.is_deadman(i, 0));
                }
            }
            std::fprintf(stderr,
                "  C-BUDGET where the phantom / clipping lives\n"
                "    dead-end cells (%3d) phantom %8.3f  clip %8.3f  inflow %8.3f\n"
                "    deadman              phantom %8.3f  clip %8.3f\n"
                "    hearth band          phantom %8.3f  clip %8.3f\n"
                "    everywhere else      phantom %8.3f  clip %8.3f\n",
                cb.n_deadend, cb.ph_deadend, cb.cl_deadend, cb.into_deadend,
                cb.ph_deadman, cb.cl_deadman,
                cb.ph_hearth, cb.cl_hearth, cb.ph_other, cb.cl_other);
            std::fprintf(stderr,
                "  C-BUDGET gas side\n"
                "    raceway C from coke into gas %9.3f\n"
                "    PCI C burnt into gas         %9.3f\n"
                "    sink target (rw + dissolved) %9.3f\n"
                "    sink actually removed        %9.3f\n"
                "    C in   %9.3f   C out %9.3f   (gas %.3f, metal %.3f, coke %.3f, char %.3f)\n",
                rw.carbon_burnt_kg_s, rw.pci_carbon_kg_s,
                rw.carbon_burnt_kg_s + C_metal,
                -cb.hearth_sink, C_in, C_out,
                n_C_gas * MW_SOLID[C_coke],
                o.hot_metal_kg_s * o.hm_carbon_pct / 100.0, coke_out, char_out);
        }
    }

    // ---- Oxygen ------------------------------------------------------------
    {
        // In: blast oxygen (as O atoms) + oxygen bound to the iron oxides.
        const double n_blast = p.blast_rate_Nm3_min / 60.0 / MOL_VOL_NTP;
        const double n_O_blast = n_blast * (2.0 * rw.x_blast[O2] + rw.x_blast[H2O]);
        const std::array<double, NSOLID> f_in = burdenInletComposition(p);
        double n_O_ore = 0.0;
        {
            const double m_solid = burdenSolidMass_kg_s(p);
            for (int ph = 0; ph < NSOLID; ++ph)
                n_O_ore += m_solid * f_in[ph] / MW_SOLID[ph] * O_PER_FORMULA[ph];
        }
        // Flux carbonate brings two oxygen atoms per CO2, burden moisture one
        // per H2O.  Both leave in the top gas, so both must be counted in.
        const double n_O_flux =
            2.0 * p.flux_rate_kg_s * p.flux_co2_fraction / MW_GAS[CO2];
        const double n_O_moist =
            p.ore_rate_kg_s * p.ore_moisture_fraction / MW_GAS[H2O];
        const double n_O_pci = rw.pci_kg_s * p.pci_moisture_frac / MW_GAS[H2O];
        const double n_O_si  = 2.0 * volumeIntegral(f.rate[RX_SIO2_RED], mesh);
        const double O_in = n_O_blast + n_O_ore + n_O_flux + n_O_moist + n_O_pci + n_O_si;

        // Out: oxygen in the top gas (CO + 2 CO2 + H2O) plus what leaves bound
        // in unreduced oxide with the hot metal (normally negligible).
        const double n_top = o.top_gas_Nm3_s / MOL_VOL_NTP;
        const double O_out = n_top * (o.x_top_CO / 100.0
                                    + 2.0 * o.x_top_CO2 / 100.0
                                    + o.x_top_H2O / 100.0);
        o.oxygen_balance_error_pct =
            (O_out + n_O_floor_oxide - O_in) / std::max(O_in, 1e-9) * 100.0;
    }

    // ---- Total mass --------------------------------------------------------
    {
        const double m_in = rw.total_blast_kg_s + rw.pci_kg_s + p.flux_rate_kg_s
            + p.ore_rate_kg_s * (1.0 + p.ore_moisture_fraction)
            + p.coke_rate_kg_s * (p.coke_fixed_carbon + p.coke_ash_fraction);
        double m_gas_out = 0.0;
        for (int i = 0; i < nr; ++i)
            if (mesh.active(i, nz - 1))
                m_gas_out += f.rho_g(i, nz - 1) * std::max(f.u_z(i, nz), 0.0)
                           * mesh.area_z(i, nz);
        const double m_out = m_gas_out + o.hot_metal_kg_s + o.slag_kg_s
                           + (o.surplus_coke_kg_tHM + o.unburnt_char_kg_tHM)
                             * hm_t_s_local;
        o.mass_balance_error_pct = (m_out - m_in) / std::max(m_in, 1e-9) * 100.0;
    }

    // ---- Energy ------------------------------------------------------------
    {
        // IN: sensible heat of the blast, chemical energy of the fuel carbon
        //     oxidised to CO, sensible heat of the charge.
        // An ABSOLUTE enthalpy balance is used, not a "sensible heat plus heat
        // of reaction" one.  Every stream is valued at its own temperature with
        // its enthalpy of formation included, so Hess's law accounts for all the
        // chemistry automatically and no separate reaction term is needed.  A
        // mixed formulation -- sensible heat in, plus a hand-picked combustion
        // enthalpy, plus a reduction endotherm -- is very easy to double count,
        // because the reduction endotherm is already implicit in the difference
        // between the oxide enthalpy charged and the CO2 enthalpy discharged.

        // ---- IN ------------------------------------------------------------
        const double n_blast = p.blast_rate_Nm3_min / 60.0 / MOL_VOL_NTP;
        double H_in = 0.0;
        double dbg_H_blast = 0.0, dbg_H_burden = 0.0, dbg_H_pci = 0.0;
        double dbg_H_topgas = 0.0, dbg_H_metal = 0.0, dbg_H_slag = 0.0;
        double dbg_H_resid = 0.0;
        for (int k = 0; k < NGAS; ++k)
            if (rw.x_blast[k] > 0.0)
                H_in += n_blast * rw.x_blast[k]
                      * thermo::gasHMolar(k, p.blast_temperature);
        dbg_H_blast = H_in;

        // Burden charged at its charging temperature, formation enthalpies
        // included: this is where the chemical energy stored in the iron oxides
        // enters the balance.
        {
            const std::array<double, NSOLID> f_in = burdenInletComposition(p);
            // The mass the composition represents, not the raw charged tonnage.
            const double m_solid = burdenSolidMass_kg_s(p);

            // The lumped mineral phase now carries the flux carbonate CO2 and
            // the burden moisture as well as the true oxides, because both are
            // charged and both leave as gas.  They must NOT be valued at the
            // gangue (SiO2) formation enthalpy: SiO2 sits at -15.2 MJ/kg and
            // CO2 gas at -8.9, so releasing carbonate CO2 priced as silica
            // manufactures about 6 MJ for every kilogram released -- roughly
            // 17 MW at plant scale, which is larger than the calcination
            // endotherm it was meant to represent.
            //
            // Priced correctly, Hess's law delivers the endotherm on its own:
            //   CO2 bound in CaCO3   -572 kJ/mol   (Hf CaCO3 minus Hf CaO)
            //   CO2 released as gas  -393.5 kJ/mol
            //   difference           +178.5 kJ/mol   <- the calcination heat
            const double m_flux_co2 = p.flux_rate_kg_s * p.flux_co2_fraction;
            const double m_moisture = p.ore_rate_kg_s * p.ore_moisture_fraction;
            const double m_volatile = m_flux_co2 + m_moisture;

            for (int ph = 0; ph < NSOLID; ++ph) {
                double m_ph = m_solid * f_in[ph];
                if (ph == Gangue) m_ph = std::max(m_ph - m_volatile, 0.0);
                H_in += m_ph / MW_SOLID[ph]
                      * thermo::solidHMolar(ph, p.burden_inlet_temperature);
            }
            // CO2 held in the carbonate, and moisture as liquid water.
            H_in += m_flux_co2 / MW_GAS[CO2] * (-572000.0);
            H_in += m_moisture / MW_GAS[H2O]
                  * (thermo::gasHMolar(H2O, p.burden_inlet_temperature) - 40650.0);
            dbg_H_burden = H_in - dbg_H_blast;
        }

        // Injected coal: carbon substance, its hydrogen, its free moisture and
        // its ash, all at lance temperature.
        {
            const double n_C_pci = rw.pci_kg_s * p.pci_carbon_mass_frac
                                 / MW_SOLID[C_coke];
            const double n_H_pci = rw.pci_kg_s * p.pci_hydrogen_mass_frac / 0.00100794;
            const double n_W_pci = rw.pci_kg_s * p.pci_moisture_frac / MW_GAS[H2O];
            H_in += n_C_pci * (p.pci_hf_per_molC
                             + thermo::solidCpMolar(C_coke, p.pci_temperature)
                               * (p.pci_temperature - T_REF_THERMO));
            H_in += 0.5 * n_H_pci * thermo::gasHMolar(H2, p.pci_temperature);
            H_in += n_W_pci * (thermo::gasHMolar(H2O, p.pci_temperature) - 40650.0);
            H_in += rw.pci_kg_s * p.pci_ash_mass_frac
                  / MW_SOLID[Gangue]
                  * thermo::solidHMolar(Gangue, p.pci_temperature);
            dbg_H_pci = H_in - dbg_H_blast - dbg_H_burden;
        }

        // ---- OUT -----------------------------------------------------------
        const double n_top = o.top_gas_Nm3_s / MOL_VOL_NTP;
        double H_out = 0.0;
        {
            const double T_top = o.top_gas_temperature_C + 273.15;
            const double x_t[NGAS] = {o.x_top_N2 / 100.0, 0.0, o.x_top_CO / 100.0,
                                      o.x_top_CO2 / 100.0, o.x_top_H2 / 100.0,
                                      o.x_top_H2O / 100.0, 0.0};
            for (int k = 0; k < NGAS; ++k)
                if (x_t[k] > 0.0)
                    H_out += n_top * x_t[k] * thermo::gasHMolar(k, T_top);
            dbg_H_topgas = H_out;
        }

        // Hot metal: liquid iron plus dissolved carbon at tapping temperature.
        // 13.8 kJ/mol fusion for iron, and carbon dissolving into iron sits
        // about 22 kJ/mol above graphite.
        {
            const double T_hm = o.hot_metal_temperature_C + 273.15;
            const double m_C_hm = o.hot_metal_kg_s * o.hm_carbon_pct / 100.0;
            const double m_Fe_hm = std::max(o.hot_metal_kg_s - m_C_hm, 0.0);
            H_out += m_Fe_hm / MW_SOLID[Fe_met]
                   * (thermo::solidHMolar(Fe_met, T_hm) + 13800.0);
            H_out += m_C_hm / MW_SOLID[C_coke]
                   * (thermo::solidHMolar(C_coke, T_hm) + 22000.0);

            // Dissolved silicon is in m_Fe_hm: the field carries it as
            // metallic-phase mass and prices it so (Thermo, RX_SIO2_RED), and
            // its formation enthalpy is zero as the element.  It used to be
            // added a second time here, at 50 kJ/mol over sensible.
            dbg_H_metal = H_out - dbg_H_topgas;
        }

        // Slag: the gangue oxides, melted, at slag temperature.
        {
            const double T_sl = o.slag_temperature_C + 273.15;
            H_out += o.slag_kg_s / MW_SOLID[Gangue]
                   * (thermo::solidHMolar(Gangue, T_sl) + 57000.0);
            dbg_H_slag = H_out - dbg_H_topgas - dbg_H_metal;
        }

        // Surplus coke and unburnt char leave carrying their own enthalpy.
        {
            const double T_hm = o.hot_metal_temperature_C + 273.15;
            const double m_coke_out = o.surplus_coke_kg_tHM * hm_t_s_local;
            const double m_char_out = o.unburnt_char_kg_tHM * hm_t_s_local;
            H_out += m_coke_out / MW_SOLID[C_coke]
                   * thermo::solidHMolar(C_coke, T_hm);
            H_out += m_char_out / MW_SOLID[C_coke]
                   * thermo::solidHMolar(C_coke,
                                         o.top_gas_temperature_C + 273.15);
            dbg_H_resid = H_out - dbg_H_topgas - dbg_H_metal - dbg_H_slag;
        }

        H_out += wall_loss_W;

        o.energy_in_MW  = H_in  / 1.0e6;
        o.energy_out_MW = H_out / 1.0e6;

        if (std::getenv("BF2D_ENERGY_DEBUG")) {
            std::fprintf(stderr,
                "  E-IN   blast=%9.2f  burden=%9.2f  pci=%9.2f  TOTAL=%9.2f MW\n",
                dbg_H_blast / 1e6, dbg_H_burden / 1e6, dbg_H_pci / 1e6, H_in / 1e6);
            std::fprintf(stderr,
                "  E-OUT  topgas=%9.2f  metal=%9.2f  slag=%9.2f  resid=%9.2f "
                "wall=%9.2f  TOTAL=%9.2f MW\n",
                dbg_H_topgas / 1e6, dbg_H_metal / 1e6, dbg_H_slag / 1e6,
                dbg_H_resid / 1e6, wall_loss_W / 1e6, H_out / 1e6);
            std::fprintf(stderr,
                "  gap = %9.2f MW    n_top=%9.1f mol/s   Fe=%7.2f kg/s\n",
                (H_out - H_in) / 1e6, n_top, Fe_in_kg_s);
            const EnergyBudget& e = lastEnergyBudget();
            const double M = 1e-6;
            std::fprintf(stderr,
                "  PDE-GAS   rw_in=%8.2f (at hs(Tf) %8.2f)  inactive_in=%7.2f  top_out=%8.2f\n"
                "            cp_resid=%7.2f  tvd=%7.2f  Q=%8.2f  exch=%8.2f  wall=%7.2f  masstr=%7.2f  RESID=%7.3f MW\n"
                "            m_rw=%7.2f  m_top=%7.2f  m_created=%7.2f kg/s  created_mass_hs=%7.2f MW\n",
                e.g_rw_in * M, e.g_rw_in_hs * M, e.g_inactive_in * M, e.g_top_out * M,
                e.g_cp_resid * M, e.g_tvd * M, e.g_Q * M, e.g_exch * M, e.g_wall * M,
                e.g_masstr * M, e.g_resid * M,
                e.m_rw_in, e.m_top_out, e.m_created, e.g_created_hs * M);
            std::fprintf(stderr,
                "  PDE-SOLID stock_in=%8.2f (true %8.2f)  bottom_out=%8.2f  face_noncons=%8.2f  cp_resid=%7.2f  consumed=%8.2f\n"
                "            Q=%8.2f  exch=%8.2f  wall=%7.2f  csink=%7.2f  vsink=%7.2f  RESID=%7.3f MW\n"
                "            m_stock=%7.2f (true %7.2f)  m_bottom=%7.2f  m_consumed=%7.2f kg/s\n",
                e.s_stock_in * M, e.s_stock_hs_true * M, e.s_bottom_out * M,
                e.s_face_noncons * M, e.s_cp_resid * M, e.s_consumed * M,
                e.s_Q * M, e.s_exch * M, e.s_wall * M, e.s_csink * M, e.s_vsink * M,
                e.s_resid * M,
                e.m_stock_scheme, e.m_stock_true, e.m_bottom, e.m_solid_consumed);
            std::fprintf(stderr,
                "  PDE-LIQUID to_bed=%8.2f MW  floor_out=%8.2f MW (of which formed in floor cells %7.2f)  m_floor=%7.2f kg/s\n",
                e.s_liq_in * M, e.l_floor_out * M, e.l_floor_fresh * M, e.m_l_floor);
            std::fprintf(stderr,
                "  PDE-UNSTEADY gas=%8.2f MW (max dT %.3g K)  solid=%8.2f MW (max dT %.3g K)  clamped cells=%d\n",
                e.g_unsteady * M, e.g_dT_max, e.s_unsteady * M, e.s_dT_max, e.n_clamped);

            // Total enthalpy (formation + sensible) of what ACTUALLY leaves the
            // PDE domain, for comparison with the plant balance's predicted
            // streams above.
            double Ht = 0.0, Hb = 0.0, Hd = 0.0, mt = 0.0, mb = 0.0;
            double Tb_num = 0.0;
            std::array<double, NSOLID> mb_ph; mb_ph.fill(0.0);
            for (int i = 0; i < nr; ++i) {
                const int jt = nz - 1;
                if (!mesh.active(i, jt) || f.u_z(i, nz) <= 0.0) continue;
                const double m = f.rho_g(i, jt) * f.u_z(i, nz) * mesh.area_z(i, nz);
                double mw = 0.0, hm = 0.0;
                for (int k = 0; k < NGAS_TRANSPORT; ++k) {
                    const double x = std::max(f.x_gas[k](i, jt), 0.0);
                    mw += x * MW_GAS[k];
                    hm += x * thermo::gasHMolar(k, f.T_g(i, jt));
                }
                Ht += m / std::max(mw, 1e-9) * hm;
                mt += m;
            }
            double sink_total = 0.0;
            for (int j = 0; j < nz; ++j)
                for (int i = 0; i < nr; ++i)
                    if (mesh.active(i, j)) sink_total += f.carbon_sink(i, j) * mesh.vol(i, j);
            const double comb_share = (sink_total > 1e-9)
                ? std::min(rw.carbon_burnt_kg_s / sink_total, 1.0) : 0.0;
            for (int j = 0; j < nz; ++j) {
                for (int i = 0; i < nr; ++i) {
                    if (!mesh.active(i, j)) continue;
                    const double Ts = f.T_s(i, j);
                    const double cs = f.carbon_sink(i, j) * mesh.vol(i, j);
                    if (cs > 0.0)
                        Hd += cs * (1.0 - comb_share) / MW_SOLID[C_coke]
                            * (thermo::solidHMolar(C_coke, Ts) + 22000.0);
                    if (!mesh.floor_out(i, j)) continue;
                    const double Mx = f.m_desc(i, j);
                    if (Mx <= 0.0) continue;
                    std::array<double, NSOLID> fs;
                    double fsum = 0.0;
                    for (int ph = 0; ph < NSOLID; ++ph) {
                        fs[ph] = std::max(f.f_solid[ph](i, j), 0.0); fsum += fs[ph];
                    }
                    if (fsum < 1e-12) continue;
                    double T_sol = 0.0, T_liq = 0.0;
                    localMeltingRange(fs, f.metallization(i, j), p, T_sol, T_liq);
                    (void)T_sol; (void)T_liq;
                    for (int ph = 0; ph < NSOLID; ++ph) mb_ph[ph] += f.m_desc_ph[ph](i, j);
                    Hb += floorDischargeEnthalpy(f, p, i, j);
                    {
                        double cT = 0.0, cm = 0.0;
                        nonCokeExit(f, p, i, j, cT, cm);
                        const double mc = std::max(f.m_desc_ph[C_coke](i, j), 0.0);
                        Tb_num += cT + mc * Ts;
                    }
                    mb += Mx;
                }
            }
            std::fprintf(stderr,
                "  PDE-EXIT  top=%9.2f MW (%6.2f kg/s)  bottom=%9.2f MW (%6.2f kg/s, %.0f C)  dissolvedC=%7.2f  wall=%6.2f\n"
                "            total=%9.2f  vs IN %9.2f  -> PDE-exit gap %8.2f MW\n"
                "            bottom kg/s: Fe2O3 %.2f Fe3O4 %.2f FeO %.2f Fe %.2f coke %.2f gangue %.2f\n",
                Ht * M, mt, Hb * M, mb, mb > 0 ? Tb_num / mb - 273.15 : 0.0, Hd * M,
                wall_loss_W * M,
                (Ht + Hb + Hd + wall_loss_W) * M, H_in * M,
                (Ht + Hb + Hd + wall_loss_W - H_in) * M,
                mb_ph[Fe2O3], mb_ph[Fe3O4], mb_ph[FeO], mb_ph[Fe_met], mb_ph[C_coke], mb_ph[Gangue]);
            {
                {
                    double xb[NGAS];
                    for (int k = 0; k < NGAS; ++k) xb[k] = rw.x_bosh[k];
                    const EnergyBudget& eb2 = lastEnergyBudget();
                    std::fprintf(stderr, "  RACEWAY-IN as the PDE prices it %.2f MW; at the bosh-gas composition %.2f MW (%.2f kg/s at %.0f K; RAFT bosh gas %.2f kg/s)\n",
                                 eb2.g_rw_in * 1e-6,
                                 eb2.m_rw_in * thermo::mixHSensibleMass(xb, rw.T_flame) * 1e-6,
                                 eb2.m_rw_in, rw.T_flame, rw.bosh_gas_kg_s);
                }
                const HearthSinkStats& hst = hearthSinkStats();
                std::fprintf(stderr, "  HEARTH-SINK combustion demand %.3f applied %.3f | dissolution demand %.3f applied %.3f kg C/s\n",
                             hst.comb_demand, hst.comb_applied, hst.diss_demand, hst.diss_applied);
                const DescentStats& d = lastDescentStats();
                static const char* nmd[NSOLID] = {"Fe2O3","Fe3O4","FeO","Fe","coke","gangue"};
                std::fprintf(stderr, "  DESCENT cells scaled %d; carbon sink asked %.3f applied %.3f kg/s\n",
                             d.n_scaled, d.sink_asked, d.sink_applied);
                for (int ph = 0; ph < NSOLID; ++ph)
                    std::fprintf(stderr, "  DESCENT %-7s consumption asked %8.3f applied %8.3f kg/s   floor out %8.3f kg/s\n",
                                 nmd[ph], d.asked[ph], d.applied[ph], d.floor_out[ph]);
            }
            {
                // Reaction by reaction: mol/s, mol per tonne HM, and heat [MW]
                // at the local solid temperature (+ve = heat released).
                const double hm_t = std::max(o.hot_metal_kg_s / 1000.0, 1e-9);
                for (int r = 0; r < NRXN; ++r) {
                    double n = 0.0, q = 0.0;
                    for (int j = 0; j < nz; ++j)
                        for (int i = 0; i < nr; ++i) {
                            if (!mesh.active(i, j)) continue;
                            const double rv = f.rate[r](i, j) * mesh.vol(i, j);
                            n += rv;
                            q -= rv * thermo::reactionDeltaH(r, f.T_s(i, j));
                        }
                    std::fprintf(stderr, "  RXN %-16s %10.2f mol/s %9.1f mol/tHM %9.2f MW\n",
                                 rxnName(r), n, n / hm_t, q * 1e-6);
                }
            }
            for (int j = 0; j < nz; ++j)
                for (int i = 0; i < nr; ++i) {
                    if (!mesh.active(i, j) || !mesh.floor_out(i, j)) continue;
                    if (f.m_desc(i, j) < 0.05) continue;
                    std::fprintf(stderr,
                        "  FLOOR-FLOW i=%2d j=%2d r=%5.2f  FeO %6.3f  Fe %6.3f  coke %6.3f kg/s  T_s %5.0f C  dm %d\n",
                        i, j, mesh.r_c[i], f.m_desc_ph[FeO](i, j), f.m_desc_ph[Fe_met](i, j),
                        f.m_desc_ph[C_coke](i, j), f.T_s(i, j) - 273.15, (int)mesh.is_deadman(i, j));
                }
        }
        // Normalised by the gross energy throughput rather than by H_in itself:
        // absolute enthalpies are large negative numbers dominated by the oxide
        // formation enthalpies, so dividing by H_in would flatter the error.
        // The blast sensible heat plus the fuel chemical energy is the right
        // scale, because that is the energy the process actually has to work
        // with.
        double H_scale = 0.0;
        for (int k = 0; k < NGAS; ++k)
            if (rw.x_blast[k] > 0.0)
                H_scale += n_blast * rw.x_blast[k]
                         * (thermo::gasHMolar(k, p.blast_temperature)
                          - thermo::gasHMolar(k, T_REF_THERMO));
        H_scale += (p.coke_rate_kg_s * p.coke_fixed_carbon
                  + rw.pci_kg_s * p.pci_carbon_mass_frac)
                 / MW_SOLID[C_coke] * 110530.0;

        o.energy_balance_error_pct =
            (H_out - H_in) / std::max(std::fabs(H_scale), 1e-9) * 100.0;

        // With the descent flux, the balance is taken on what the PDE ACTUALLY
        // discharges -- the top-gas flux, the per-phase floor flows at their own
        // temperature, the dissolved carbon -- rather than on idealised
        // streams: all iron as hot metal at the reported temperature, which
        // prices unreduced FeO as metal and was worth tens of MW whenever iron
        // left as oxide.  The PCI ash and unburnt char are not PDE streams; the
        // ash leaves at the enthalpy the flame calculation gave it, the char
        // as in the plant balance above.
        if (p.descent_flux_energy && !p.persist_solid_inventory) {
            double Ht = 0.0, Hb = 0.0, Hd = 0.0;
            for (int i = 0; i < nr; ++i) {
                const int jt = nz - 1;
                if (!mesh.active(i, jt) || f.u_z(i, nz) <= 0.0) continue;
                const double m = f.rho_g(i, jt) * f.u_z(i, nz) * mesh.area_z(i, nz);
                double mw = 0.0, hm = 0.0;
                for (int k = 0; k < NGAS_TRANSPORT; ++k) {
                    const double x = std::max(f.x_gas[k](i, jt), 0.0);
                    mw += x * MW_GAS[k];
                    hm += x * thermo::gasHMolar(k, f.T_g(i, jt));
                }
                Ht += m / std::max(mw, 1e-9) * hm;
            }
            double sink_total = 0.0;
            for (int j = 0; j < nz; ++j)
                for (int i = 0; i < nr; ++i)
                    if (mesh.active(i, j)) sink_total += f.carbon_sink(i, j) * mesh.vol(i, j);
            // The dissolved share from what the sink actually applied.
            const HearthSinkStats& hsk = hearthSinkStats();
            const double applied_tot = hsk.comb_applied + hsk.diss_applied;
            const double comb_share = (applied_tot > 1e-9)
                ? hsk.comb_applied / applied_tot
                : ((sink_total > 1e-9) ? std::min(rw.carbon_burnt_kg_s / sink_total, 1.0) : 0.0);
            for (int j = 0; j < nz; ++j)
                for (int i = 0; i < nr; ++i) {
                    if (!mesh.active(i, j)) continue;
                    const double Ts = f.T_s(i, j);
                    const double cs = f.carbon_sink(i, j) * mesh.vol(i, j);
                    if (cs > 0.0)
                        Hd += cs * (1.0 - comb_share) / MW_SOLID[C_coke]
                            * (thermo::solidHMolar(C_coke, Ts) + 22000.0);
                    if (!mesh.floor_out(i, j)) continue;
                    Hb += floorDischargeEnthalpy(f, p, i, j);
                }
            const double m_ash = rw.pci_kg_s * p.pci_ash_mass_frac;
            const double H_ash = m_ash * (thermo::solidHMolar(Gangue, p.pci_temperature)
                                          / MW_SOLID[Gangue]
                                          + 1150.0 * (rw.T_flame - p.pci_temperature)
                                          + 4.0e5);
            const double m_char = o.unburnt_char_kg_tHM * hm_t_s_local;
            const double H_char = m_char / MW_SOLID[C_coke]
                                * thermo::solidHMolar(C_coke, o.top_gas_temperature_C + 273.15);
            const double H_out_pde = Ht + Hb + Hd + H_ash + H_char + wall_loss_W;
            o.energy_out_MW = H_out_pde / 1.0e6;
            o.energy_balance_error_pct =
                (H_out_pde - H_in) / std::max(std::fabs(H_scale), 1e-9) * 100.0;
        }

        // Net reaction enthalpy across the domain, reported as a diagnostic.
        // Negative means the chemistry is a net heat source.
        double H_rxn = 0.0;
        for (int j = 0; j < nz; ++j)
            for (int i = 0; i < nr; ++i) {
                if (!mesh.active(i, j)) continue;
                H_rxn -= (f.Q_gas(i, j) + f.Q_solid(i, j)) * mesh.vol(i, j);
            }
        o.net_reaction_heat_MW = -H_rxn / 1.0e6;
    }

    // =======================================================================
    //  9.  Plausibility checks -- surface anything outside plant experience
    // =======================================================================
    {
        std::ostringstream os;
        auto warn = [&](const std::string& s) { o.warnings.push_back(s); };

        if (o.eta_CO_pct > 60.0 || o.eta_CO_pct < 35.0) {
            os.str(""); os << "gas utilisation eta_CO = " << o.eta_CO_pct
               << "% is outside the plant range 40-55%";
            warn(os.str());
        }
        if (o.raft_C < 1900.0 || o.raft_C > 2450.0) {
            os.str(""); os << "RAFT = " << o.raft_C
               << " C is outside the workable range 1950-2350 C";
            warn(os.str());
        }
        if (o.hot_metal_temperature_C < 1400.0 || o.hot_metal_temperature_C > 1600.0) {
            os.str(""); os << "hot metal temperature = " << o.hot_metal_temperature_C
               << " C is outside the tapping range 1450-1550 C";
            warn(os.str());
        }
        if (o.top_gas_temperature_C < 80.0 || o.top_gas_temperature_C > 300.0) {
            os.str(""); os << "top gas temperature = " << o.top_gas_temperature_C
               << " C is outside the normal range 100-250 C";
            warn(os.str());
        }
        if (o.energy_transient_pct > 1.0) {
            std::ostringstream w;
            w << "energy transient = " << o.energy_transient_pct
              << " % of the tuyere enthalpy: the temperature field is still "
                 "moving, so this is not a steady state and the balances and "
                 "outputs are a snapshot";
            o.warnings.push_back(w.str());
        }
        if (o.coke_deficit_kg_tHM > 5.0) {
            std::ostringstream w;
            w << "coke deficit = " << o.coke_deficit_kg_tHM
              << " kg/tHM: the charge does not supply the coke this blast and "
                 "burden consume, so this is not a feasible steady state -- "
                 "raise the coke rate by about this much (or run --close-carbon)";
            o.warnings.push_back(w.str());
        }
        if (o.unreduced_iron_pct > 2.0) {
            std::ostringstream w;
            w << "iron leaving unreduced = " << o.unreduced_iron_pct
              << "% (slag FeO " << o.slag_FeO_pct
              << "%); plant tapped slag carries under ~1% FeO";
            o.warnings.push_back(w.str());
        }
        if (o.metallization_pct < 85.0) {
            os.str(""); os << "metallization at the cohesive zone is only "
               << o.metallization_pct << "%; a working furnace exceeds 90%";
            warn(os.str());
        }
        if (std::fabs(o.carbon_balance_error_pct) > 5.0) {
            os.str(""); os << "carbon balance closes to only "
               << o.carbon_balance_error_pct << "%";
            warn(os.str());
        }
        if (std::fabs(o.energy_balance_error_pct) > 10.0) {
            os.str(""); os << "energy balance closes to only "
               << o.energy_balance_error_pct << "%";
            warn(os.str());
        }
        if (o.pressure_drop_bar > 2.2) {
            os.str(""); os << "pressure drop = " << o.pressure_drop_bar
               << " bar exceeds what a furnace can run against (typ. 1.0-1.8)";
            warn(os.str());
        }
    }

    return o;
}

// ===========================================================================
std::map<std::string, double> PlantPrediction::asMap() const {
    std::map<std::string, double> m;
    m["hot_metal_t_per_day"]        = hot_metal_t_per_day;
    m["hot_metal_kg_s"]             = hot_metal_kg_s;
    m["productivity_t_m3_day"]      = productivity_t_m3_day;
    m["slag_rate_kg_tHM"]           = slag_rate_kg_tHM;
    m["hot_metal_temperature_C"]    = hot_metal_temperature_C;
    m["hearth_pool_temperature_C"]  = hearth_pool_temperature_C;
    m["hearth_inlet_temperature_C"] = hearth_inlet_temperature_C;
    m["hm_carbon_pct"]              = hm_carbon_pct;
    m["hm_silicon_pct"]             = hm_silicon_pct;
    m["hm_sulphur_pct"]             = hm_sulphur_pct;
    m["hm_manganese_pct"] = hm_manganese_pct; m["hm_phosphorus_pct"] = hm_phosphorus_pct;
    m["c_raceway_coke_kg_tHM"] = c_raceway_coke_kg_tHM; m["c_raceway_coal_kg_tHM"] = c_raceway_coal_kg_tHM;
    m["c_gasified_kg_tHM"] = c_gasified_kg_tHM; m["c_direct_reduction_kg_tHM"] = c_direct_reduction_kg_tHM;
    m["c_silicon_kg_tHM"] = c_silicon_kg_tHM; m["c_carburisation_kg_tHM"] = c_carburisation_kg_tHM;
    m["metallization_pct"]          = metallization_pct;
    m["slag_basicity_B2"]           = slag_basicity_B2;
    m["slag_basicity_B4"]           = slag_basicity_B4;
    m["slag_temperature_C"]         = slag_temperature_C;
    m["sulphur_partition_Ls"]       = sulphur_partition_Ls;
    m["coke_rate_kg_tHM"]           = coke_rate_kg_tHM;
    m["pci_rate_kg_tHM"]            = pci_rate_kg_tHM;
    m["total_fuel_kg_tHM"]          = total_fuel_kg_tHM;
    m["replacement_ratio"]          = replacement_ratio;
    m["solution_loss_C_kg_tHM"]     = solution_loss_C_kg_tHM;
    m["top_gas_temperature_C"]      = top_gas_temperature_C;
    m["top_gas_Nm3_tHM"]            = top_gas_Nm3_tHM;
    m["top_gas_CV_kJ_Nm3"]          = top_gas_CV_kJ_Nm3;
    m["eta_CO_pct"]                 = eta_CO_pct;
    m["eta_H2_pct"]                 = eta_H2_pct;
    m["x_top_CO_pct"]               = x_top_CO;
    m["x_top_CO2_pct"]              = x_top_CO2;
    m["x_top_H2_pct"]               = x_top_H2;
    m["x_top_N2_pct"]               = x_top_N2;
    m["x_top_H2O_pct"]              = x_top_H2O;
    m["raft_C"]                     = raft_C;
    m["direct_reduction_degree"]    = direct_reduction_degree;
    m["cz_bottom_m"]                = cz_bottom_m;
    m["cz_top_m"]                   = cz_top_m;
    m["cz_thickness_m"]             = cz_thickness_m;
    m["pressure_drop_bar"]          = pressure_drop_bar;
    m["blast_pressure_bar"]         = blast_pressure_bar;
    m["permeability_index"]         = permeability_index;
    m["raceway_depth_m"]            = raceway_depth_m;
    m["gas_residence_time_s"]       = gas_residence_time_s;
    m["solid_residence_time_h"]     = solid_residence_time_h;
    m["T_max_gas_C"]                = T_max_gas_C;
    m["T_max_solid_C"]              = T_max_solid_C;
    m["thermal_reserve_T_C"]        = thermal_reserve_T_C;
    m["thermal_reserve_height_m"]   = thermal_reserve_height_m;
    m["heat_loss_MW"]               = heat_loss_MW;
    m["fe_balance_error_pct"]       = fe_balance_error_pct;
    m["carbon_balance_error_pct"]   = carbon_balance_error_pct;
    m["oxygen_balance_error_pct"]   = oxygen_balance_error_pct;
    m["mass_balance_error_pct"]     = mass_balance_error_pct;
    m["energy_balance_error_pct"]   = energy_balance_error_pct;
    m["energy_in_MW"]               = energy_in_MW;
    m["energy_out_MW"]              = energy_out_MW;
    m["net_reaction_heat_MW"]       = net_reaction_heat_MW;
    m["surplus_coke_kg_tHM"]        = surplus_coke_kg_tHM;
    m["unreduced_iron_pct"]         = unreduced_iron_pct;
    m["slag_FeO_pct"]               = slag_FeO_pct;
    m["slag_FeO_hearth_inlet_pct"]  = slag_FeO_hearth_inlet_pct;
    m["coke_deficit_kg_tHM"]        = coke_deficit_kg_tHM;
    m["solid_transient_pct"]        = solid_transient_pct;
    m["energy_transient_pct"]       = energy_transient_pct;
    m["unburnt_char_kg_tHM"]        = unburnt_char_kg_tHM;
    return m;
}

}  // namespace bf2d

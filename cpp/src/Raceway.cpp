#include "bf2d/Raceway.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bf2d/Thermo.hpp"

namespace bf2d {

namespace {

// Mole-fraction composition of humidified, oxygen-enriched blast.
std::array<double, NGAS> blastComposition(const Parameters& p) {
    std::array<double, NGAS> x;
    x.fill(0.0);
    const double x_o2_dry = 0.21 + p.oxygen_enrichment;
    const double x_n2_dry = 1.0 - x_o2_dry;
    const double n_h2o_per_Nm3 = p.blast_moisture_gpm3 / (MW_GAS[H2O] * 1000.0);
    const double n_dry_per_Nm3 = 1.0 / MOL_VOL_NTP;
    const double x_h2o = n_h2o_per_Nm3 / (n_h2o_per_Nm3 + n_dry_per_Nm3);
    const double x_dry = 1.0 - x_h2o;
    x[N2]  = x_n2_dry * x_dry;
    x[O2]  = x_o2_dry * x_dry;
    x[H2O] = x_h2o;
    return x;
}

}  // namespace

bool Raceway::isTuyereFace(int i_face, int j) const {
    for (std::size_t k = 0; k < face_indices.size(); ++k)
        if (face_indices[k].first == i_face && face_indices[k].second == j)
            return true;
    return false;
}

// ===========================================================================
void updateRacewayThermal(Raceway& rw, const Parameters& p,
                          double hot_metal_kg_s, double T_coke_at_tuyere) {
    // ---- Molar inflow through the tuyeres ---------------------------------
    const double mol_s_total = p.blast_rate_Nm3_min / 60.0 / MOL_VOL_NTP;

    thermo::FlameBalanceInput in;
    in.n_in_gas.fill(0.0);
    for (int k = 0; k < NGAS; ++k) in.n_in_gas[k] = mol_s_total * rw.x_blast[k];
    in.T_blast = p.blast_temperature;
    in.T_coke  = p.hearth_structure ? clampd(T_coke_at_tuyere, 700.0, 2700.0)
                                    : clampd(T_coke_at_tuyere, 1200.0, 2200.0);
    in.T_pci   = p.pci_temperature;
    in.hf_pci  = p.pci_hf_per_molC;

    // ---- Injected coal ----------------------------------------------------
    // PCI is specified per tonne of hot metal, so it scales with production.
    const double hm_t_s = std::max(hot_metal_kg_s, 1e-6) / 1000.0;
    const double pci_kg_s = p.pci_rate_kg_tHM * hm_t_s;
    rw.pci_kg_s = pci_kg_s;

    const double coal_burnt = pci_kg_s * p.pci_burnout;
    in.n_C_pci = coal_burnt * p.pci_carbon_mass_frac / MW_SOLID[C_coke];
    // Hydrogen is quoted as H atoms; coal hydrogen leaves as H2.
    in.n_H_pci = coal_burnt * p.pci_hydrogen_mass_frac / 0.00100794;
    // Free moisture and ash ride in with the whole injected stream, burnt or
    // not, so they are charged against the full PCI rate.
    in.n_H2O_pci = pci_kg_s * p.pci_moisture_frac / MW_GAS[H2O];
    in.n_ash_pci = pci_kg_s * p.pci_ash_mass_frac;

    // Carbon actually available from the coke stream is unconstrained here --
    // the raceway takes whatever it needs, which is the physical situation
    // (coke is always in large excess in front of a tuyere).
    in.n_C_coke = 0.0;

    const thermo::FlameBalanceResult res = thermo::adiabaticFlameTemperature(in);
    rw.T_flame = res.T_flame;
    rw.heat_release_W = res.heat_release;

    // ---- Bosh-gas composition leaving the cavity --------------------------
    double n_out_total = 0.0;
    for (int k = 0; k < NGAS; ++k) n_out_total += res.n_out_gas[k];
    rw.x_bosh.fill(0.0);
    if (n_out_total > 1e-12) {
        for (int k = 0; k < NGAS; ++k) rw.x_bosh[k] = res.n_out_gas[k] / n_out_total;
    }

    double mw_bosh = 0.0;
    for (int k = 0; k < NGAS; ++k) mw_bosh += rw.x_bosh[k] * MW_GAS[k];
    rw.bosh_gas_kg_s = n_out_total * mw_bosh;

    // Keep the imposed boundary flux in step with the bosh-gas flow it carries.
    if (rw.inlet_area > 1e-12)
        rw.G_tuyere = rw.bosh_gas_kg_s / rw.inlet_area;

    // Coke carbon burnt at the tuyere = total raceway carbon minus PCI carbon.
    const double n_C_total = 2.0 * in.n_in_gas[O2] + in.n_in_gas[H2O]
                           + in.n_H2O_pci;
    const double n_C_coke  = std::max(n_C_total - in.n_C_pci, 0.0);

    // Carbon mass is what leaves the bed and shows up in the gas; the coke mass
    // is larger because it carries ash, but the ash was already charged into
    // the gangue phase, so only the carbon is removed from the solid field.
    rw.carbon_burnt_kg_s = n_C_coke * MW_SOLID[C_coke];
    rw.coke_burnt_kg_s   = rw.carbon_burnt_kg_s
                         / std::max(p.coke_fixed_carbon, 0.1);
    rw.pci_carbon_kg_s   = in.n_C_pci * MW_SOLID[C_coke];
    rw.pci_hydrogen_kg_s = in.n_H_pci * 0.00100794;
}

// ===========================================================================
Raceway buildRaceway(const Mesh& mesh, const Parameters& p,
                     double hot_metal_kg_s, double T_coke_at_tuyere) {
    Raceway rw;
    rw.x_blast = blastComposition(p);
    rw.T_blast = p.blast_temperature;

    // ---- Blast density at tuyere conditions -------------------------------
    double mw_mix = 0.0;
    for (int k = 0; k < NGAS; ++k) mw_mix += rw.x_blast[k] * MW_GAS[k];
    // Tuyere pressure: top pressure plus the shaft pressure drop.  Using a
    // representative 0.55 bar keeps the inlet density consistent with the
    // pressure the solver will converge to.
    const double P_tuyere = p.top_pressure + 0.55e5;
    rw.rho_blast = P_tuyere * mw_mix / (R_GAS * p.blast_temperature);

    const double mol_s = p.blast_rate_Nm3_min / 60.0 / MOL_VOL_NTP;
    rw.total_blast_kg_s = mol_s * mw_mix;

    // ---- Physical tuyere area (mesh-independent) --------------------------
    const double A_phys = p.n_tuyeres * PI * (p.tuyere_diameter / 2.0)
                        * (p.tuyere_diameter / 2.0);

    // Candidate faces: the outermost active cell's wall face at each
    // elevation, ranked by distance from the tuyere centreline.
    struct Cand { double dist; int i_face; int j; double area; };
    std::vector<Cand> cands;
    for (int j = 0; j < mesh.nz; ++j) {
        int i_outer = -1;
        for (int i = mesh.nr - 1; i >= 0; --i)
            if (mesh.active(i, j)) { i_outer = i; break; }
        if (i_outer < 0) continue;
        const int i_face = i_outer + 1;
        if (i_face > mesh.nr) continue;
        Cand c;
        c.dist   = std::fabs(mesh.z_c[j] - p.tuyere_elevation);
        c.i_face = i_face;
        c.j      = j;
        c.area   = mesh.area_r(i_face, j);
        cands.push_back(c);
    }
    if (cands.empty())
        throw ParameterValidationError("no candidate tuyere faces; check geometry");

    std::sort(cands.begin(), cands.end(),
              [](const Cand& a, const Cand& b) { return a.dist < b.dist; });

    double total_area = 0.0;
    for (std::size_t k = 0; k < cands.size(); ++k) {
        if (total_area >= A_phys) break;
        rw.face_indices.push_back(std::make_pair(cands[k].i_face, cands[k].j));
        total_area += cands[k].area;
    }
    if (rw.face_indices.empty()) {
        rw.face_indices.push_back(std::make_pair(cands[0].i_face, cands[0].j));
        total_area = cands[0].area;
    }
    if (total_area < 1e-9)
        throw ParameterValidationError("tuyere area is zero; check geometry/mesh");

    rw.inlet_area = total_area;
    // G is recomputed from the accepted discrete area so that the total mass
    // flow is exactly preserved regardless of mesh resolution.  It carries the
    // BOSH-GAS mass flow (blast + raceway carbon + coal hydrogen), which is
    // what actually crosses the cavity boundary into the bed.
    rw.G_tuyere = rw.bosh_gas_kg_s / total_area;
    // The reported tuyere velocity is the PHYSICAL nose velocity through the
    // real bore area, not the velocity smeared over whatever discrete face
    // area the mesh happened to accept.  The discrete value is a numerical
    // artefact that shrinks as the mesh coarsens, so quoting it against the
    // plant range of 180-260 m/s was meaningless.
    rw.v_tuyere = rw.total_blast_kg_s
                / std::max(rw.rho_blast * A_phys, 1e-6);

    // ---- Raceway cavity geometry ------------------------------------------
    // Flint & Burgess: raceway depth scales with the blast momentum flux.
    //   D_rw = C * ( rho_b v_b^2 d_t )^0.5 / ( rho_c g d_c )^0.5 ... in
    // practice the correlation is used in the reduced form below, which is
    // dimensionally consistent and reproduces the 1.0-2.0 m depths measured on
    // plant furnaces at 200-250 m/s blast velocity.
    {
        // True tuyere-nose velocity through the physical bore area.
        const double v_nose = rw.total_blast_kg_s
                            / std::max(rw.rho_blast * A_phys, 1e-6);
        const double rho_coke_bulk = RHO_TRUE_SOLID[C_coke] * (1.0 - p.void_fraction);
        const double momentum = rw.rho_blast * v_nose * v_nose;      // Pa
        const double gravity  = rho_coke_bulk * G_ACC * p.coke_diameter;  // Pa
        const double Fr = momentum / std::max(gravity, 1e-6);
        // Coefficient set so that a plant-typical 210-230 m/s nose velocity
        // on a 130 mm tuyere gives the 1.4-1.8 m raceway depth measured by
        // probe on operating furnaces.
        rw.depth  = clampd(0.80 * std::pow(Fr, 0.47) * p.tuyere_diameter,
                           0.30, 0.55 * p.hearth_radius);
        rw.height = clampd(1.35 * rw.depth, 0.25, 3.0);
        // Volume of one ellipsoidal cavity, times the number of tuyeres.
        const double a = rw.depth, b = 0.5 * rw.height, c = 0.5 * rw.height;
        rw.volume = p.n_tuyeres * (4.0 / 3.0) * PI * a * b * c;
    }

    // ---- Mark cavity cells -------------------------------------------------
    rw.cavity.resize(mesh.nr, mesh.nz, 0);
    rw.cavity_fraction.resize(mesh.nr, mesh.nz, 0.0);
    {
        // The cavity rises from the tuyere: the jet runs in horizontally and
        // the gas turns up, so the void reaches a little below the tuyere
        // axis and most of its height above it.  Centred ON the axis, as it
        // was, half the cavity hung below the tuyere row, in the liquid pool
        // the momentum solver keeps gas-free -- coke was "burnt" half a metre
        // under the tuyeres and the iron and slag draining past it were
        // heated to flame temperature there.  Rows below the lowest tuyere
        // row are pool and hold no cavity.
        const double z0 = p.tuyere_elevation + 0.25 * rw.height;
        const double a  = std::max(rw.depth, 1e-3);          // radial semi-axis
        const double b  = std::max(0.5 * rw.height, 1e-3);   // axial semi-axis
        int j_low = mesh.nz;
        for (std::size_t k = 0; k < rw.face_indices.size(); ++k)
            j_low = std::min(j_low, rw.face_indices[k].second);
        for (int j = 0; j < mesh.nz; ++j) {
            if (p.hearth_structure && j < j_low) continue;
            const double dz = (mesh.z_c[j] - z0) / b;
            if (std::fabs(dz) > 1.0) continue;
            const double r_wall_j = mesh.r_wall[j];
            for (int i = 0; i < mesh.nr; ++i) {
                if (!mesh.active(i, j)) continue;
                const double dr = (r_wall_j - mesh.r_c[i]) / a;   // 0 at the wall
                if (dr < 0.0 || dr > 1.0) continue;
                const double s = dr * dr + dz * dz;
                if (s <= 1.0) {
                    rw.cavity(i, j) = 1;
                    // Smooth partial-volume weight so the cavity edge does not
                    // introduce a step change in porosity.
                    rw.cavity_fraction(i, j) = clampd(1.0 - s, 0.0, 1.0);
                }
            }
        }
        // The cavity must contain at least the cells adjacent to the inlet
        // faces, otherwise the blast would be injected into packed bed.
        for (std::size_t k = 0; k < rw.face_indices.size(); ++k) {
            const int i_cell = rw.face_indices[k].first - 1;
            const int j = rw.face_indices[k].second;
            if (i_cell >= 0 && i_cell < mesh.nr && mesh.active(i_cell, j)) {
                rw.cavity(i_cell, j) = 1;
                rw.cavity_fraction(i_cell, j) =
                    std::max(rw.cavity_fraction(i_cell, j), 1.0);
            }
        }
    }

    // ---- Thermal balance ---------------------------------------------------
    updateRacewayThermal(rw, p, hot_metal_kg_s, T_coke_at_tuyere);

    return rw;
}

}  // namespace bf2d

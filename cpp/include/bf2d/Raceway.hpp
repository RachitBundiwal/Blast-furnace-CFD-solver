// -----------------------------------------------------------------------------
//  Raceway.hpp -- tuyere inlet and raceway cavity model.
//
//  The Python module treated the tuyere purely as a mass-flux boundary and
//  reported "raceway_flame_T_C" as nothing more than the blast temperature
//  echoed back (1200 C in every reference run).  That is not a flame
//  temperature, and its absence is the single largest reason the old model
//  peaked at 1370-1710 C instead of the 2000-2300 C every operating furnace
//  measures.
//
//  Here the raceway is given the physics it needs:
//
//   * Raceway adiabatic flame temperature (RAFT) from a full enthalpy balance
//     over the cavity, using NASA-7 polynomials, and accounting for blast
//     temperature, oxygen enrichment, blast moisture and PCI rate.  These are
//     exactly the four levers an operator pulls, and RAFT is what they are
//     pulling them against.
//
//   * Raceway depth from the Flint-Burgess momentum correlation, so the cavity
//     grows with blast kinetic energy instead of being a fixed fraction of the
//     hearth radius.
//
//   * An elliptical cavity shape whose cells are treated as a gas-filled void:
//     high porosity, no burden descent, combustion completed.
//
//  References
//  ----------
//  * Flint, P.J. & Burgess, J.M., "A fundamental study of raceway size in two
//    dimensions", Metall. Trans. B 23 (1992) 267-283.
//  * Nogami, H., Yamaoka, H., Takatani, K., "Raceway design for the innovative
//    blast furnace", ISIJ Int. 44 (2004) 2150-2158.
//  * Geerdes, M., Chaigneau, R., Kurunov, I., "Modern Blast Furnace
//    Ironmaking", 3rd ed., IOS Press (2015), Ch. 3 -- RAFT practice.
// -----------------------------------------------------------------------------
#pragma once

#include <array>
#include <utility>
#include <vector>

#include "bf2d/Array2D.hpp"
#include "bf2d/Constants.hpp"
#include "bf2d/Mesh.hpp"
#include "bf2d/Parameters.hpp"

namespace bf2d {

struct Raceway {
    // ---- Inlet boundary ---------------------------------------------------
    // Radial faces on which the blast mass flux is imposed, as (i_face, j).
    std::vector<std::pair<int, int>> face_indices;
    // Mass flux imposed on the cavity boundary.  This is BOSH GAS, not blast:
    // the blast has already burnt the coke in front of the tuyere by the time
    // it crosses into the modelled domain, so it arrives heavier than it left
    // the blowpipe by the mass of carbon consumed.  Injecting blast mass with
    // bosh composition instead loses that carbon from every balance.
    double G_tuyere        = 0.0;   // kg/(m^2 s) -- the boundary specification
    double v_tuyere        = 0.0;   // m/s at blast density (diagnostic)
    double total_blast_kg_s = 0.0;  // kg/s across all tuyeres
    double rho_blast       = 0.0;   // kg/m^3 at tuyere conditions
    double T_blast         = 0.0;   // K
    double inlet_area      = 0.0;   // m^2 discrete area actually used
    std::array<double, NGAS> x_blast;   // inlet mole fractions

    // ---- Raceway cavity ---------------------------------------------------
    Mask2D  cavity;            // cells inside the raceway void
    Array2D cavity_fraction;   // partial-volume weight, 0..1
    double  depth        = 0.0;   // m penetration from the wall
    double  height       = 0.0;   // m vertical extent
    double  volume       = 0.0;   // m^3 per furnace (all tuyeres)
    double  T_flame      = 0.0;   // K  RAFT
    double  bosh_gas_kg_s = 0.0;  // kg/s leaving the raceway
    std::array<double, NGAS> x_bosh;    // bosh-gas composition leaving the cavity

    // ---- Raceway carbon and energy budget ---------------------------------
    double coke_burnt_kg_s   = 0.0; // kg/s of coke consumed at the tuyere (incl. ash)
    double carbon_burnt_kg_s = 0.0; // kg/s of that which is carbon and leaves as CO
    double pci_carbon_kg_s   = 0.0; // kg/s of injected coal carbon burnt
    double pci_hydrogen_kg_s = 0.0; // kg/s of injected coal hydrogen
    double pci_kg_s        = 0.0;   // kg/s of injected coal
    double heat_release_W  = 0.0;   // W released inside the cavity

    bool isTuyereFace(int i_face, int j) const;
};

// Build the tuyere boundary and solve the raceway energy balance.
//   hot_metal_kg_s is needed because PCI rate is quoted per tonne of hot metal;
//   pass the current estimate (the simulation refines it as it converges).
Raceway buildRaceway(const Mesh& mesh, const Parameters& p,
                     double hot_metal_kg_s, double T_coke_at_tuyere);

// Recompute only the flame temperature and bosh-gas composition, e.g. after
// the hot-metal rate estimate has been updated.  Cheap; the geometry is kept.
void updateRacewayThermal(Raceway& rw, const Parameters& p,
                          double hot_metal_kg_s, double T_coke_at_tuyere);

}  // namespace bf2d

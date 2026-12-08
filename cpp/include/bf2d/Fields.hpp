// -----------------------------------------------------------------------------
//  Fields.hpp -- the mutable state carried between outer iterations.
// -----------------------------------------------------------------------------
#pragma once

#include <array>
#include <vector>

#include "bf2d/Array2D.hpp"
#include "bf2d/Constants.hpp"

namespace bf2d {

struct Fields {
    // Scalars at cell centres, shape (nr, nz)
    Array2D T_g, T_s, P;
    // Temperature of the iron and slag DRAINING out of each cell (the
    // liquid stream, LiquidStream.hpp); equal to T_s where none drains or
    // when the stream is off.
    Array2D T_l;
    Array2D rho_g, mu_g, k_g, cp_g, cp_s;
    // eps       volumetric voidage: gas hold-up, reaction rates, density
    // eps_flow  voidage that reproduces the true flow resistance of the
    //           layered cohesive zone; used ONLY by the momentum solver
    Array2D eps, eps_flow, dp_eff, rho_s_bulk, liquid_holdup;
    // Layered burden (Parameters::layered_burden): the gas crosses ore and
    // coke LAYERS, so the flow resistance is built from the two layers'
    // own voidage and Ergun diameter (shape factor included) -- in series
    // vertically, in parallel sideways.  lay_phi_o is the share of the bed
    // height the ore layers take (0 below the cohesive zone, in the
    // deadman and in the raceway, where only coke is left).
    Array2D lay_phi_o, lay_eps_o, lay_eps_c, lay_d_o, lay_d_c;
    Array2D softening;          // 0..1 cohesive-zone progress variable
    Array2D metallization;      // Fe_metal / Fe_total
    // Condensed-phase descent speeds (magnitudes, downward).
    //   u_s    packed bed: coke everywhere, and all solids above the cohesive zone
    //   u_liq  liquid iron and slag trickling through the coke below it
    // They are equal until the burden melts.
    Array2D u_s;
    Array2D u_liq;
    // Condensed-phase mass flow leaving each cell through its south face
    // [kg/s], from the descent integration: the column charge less everything
    // consumed above and in the cell.  Exactly mass-consistent by construction,
    // and independent of the velocities and bulk densities that the softening
    // state switches.
    Array2D m_desc;
    // The same flow phase by phase [kg/s].  What crosses a face is NOT the
    // inventory composition f_solid: coke moves with the slow bed while metal
    // and slag drain fast, so the cell holds a coke-rich mix while the flow
    // through it is metal-rich.  Pricing the total flow at the inventory
    // composition sent 53 kg/s of iron through the hearth floor against
    // 45.9 kg/s charged.
    std::array<Array2D, NSOLID> m_desc_ph;
    // Radial condensed-phase flow through each radial face [kg/s], outward
    // positive, sized (nr+1, nz): unmelted burden deflected around the deadman
    // (--hearth-structure).  Face i lies between cells i-1 and i.
    std::array<Array2D, NSOLID> m_lat_ph;

    // Staggered velocities
    Array2D u_r;   // (nr+1, nz)
    Array2D u_z;   // (nr, nz+1)

    // Per-species / per-phase fields
    std::array<Array2D, NGAS>   x_gas;   // mole fractions
    std::array<Array2D, NSOLID> f_solid; // mass fractions

    // Transported bulk concentration of each solid phase [kg per m^3 of bed].
    //
    // This IS the solid inventory, and it is carried from one outer iteration
    // to the next.  It used to be rebuilt every iteration as f_solid times
    // rho_s_bulk, but rho_s_bulk comes from a voidage correlation, not from
    // the transport -- so wherever the two disagreed, the pseudo-time term
    // (V/dt)(c_old - c) stayed non-zero at convergence and acted as a source
    // or sink of mass that no balance could see.  For coke it destroyed about
    // 3 kg C/s, roughly 17% of everything charged.
    std::array<Array2D, NSOLID> c_solid;
    bool c_solid_valid = false;

    // Reaction bookkeeping, refreshed every outer iteration
    std::array<Array2D, NRXN>   rate;      // mol/(m^3 s)
    std::array<Array2D, NGAS>   src_gas;   // mol/(m^3 s)
    std::array<Array2D, NSOLID> src_solid; // kg/(m^3 s)
    Array2D Q_gas, Q_solid, src_mass, sio_gen;

    // Carbon leaving the bed in the hearth without a cell reaction: raceway
    // combustion and dissolution into the metal.  Held separately because the
    // energy equation must remove its enthalpy as well as its mass, and there
    // is no reaction enthalpy to do that for it.
    Array2D carbon_sink;        // kg/(m^3 s), positive = carbon removed
    // Volatiles leaving the bed without a cell reaction: burden moisture and
    // flux carbonate CO2.  Held for the same reason as carbon_sink -- the
    // energy equation has to remove their sensible enthalpy too.
    Array2D volatile_sink;      // kg/(m^3 s)

    // Masks
    Mask2D in_cz, in_dripping;

    void allocate(int nr, int nz);
};

}  // namespace bf2d

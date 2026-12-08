// -----------------------------------------------------------------------------
//  LiquidStream.hpp -- the dripping iron and slag as a stream of their own.
//
//  The condensed phase has one temperature, T_s, for everything in a cell:
//  coke, unmelted burden, and the iron and slag draining through it.  Below
//  the cohesive zone that ties the liquid to the coke, and the coke there is
//  heated by the bosh gas to within a few tens of kelvin of it -- past 2000 C
//  around the raceway.  So the liquid left the domain at 1820-2050 C, against
//  the 1500 C at which plants tap it, and every kilogram carried 250-500 K of
//  superheat (15-30 MW) that a real furnace keeps in its gas and spends on the
//  cohesive zone and the shaft.
//
//  Multi-fluid furnace models carry the liquid with its own temperature and
//  find the same thing: with ordinary heat-transfer coefficients the liquid
//  comes out far too hot, and a contact factor of 0.02 in the bosh (Hatano &
//  Kurita, Tetsu-to-Hagane 66 (1980) 1898; used by Austin, Nogami & Yagi,
//  ISIJ Int. 37 (1997) 458) is needed to match furnace liquid temperatures.
//  Liquid trickles in rivulets over a small part of the coke surface, much
//  of the bosh gas reaches the cohesive zone through channels the liquid does
//  not wet, and in three dimensions most of the liquid passes between the
//  raceways rather than through them.
//
//  Here, each cell's non-coke outflow is split by drainingShare(sigma): the
//  draining share leaves as LIQUID at T_l, the rest with the bed at T_s.  The
//  liquid is marched down the descent's own routing (Mesh::desc_src, and the
//  deflection around the deadman), which a liquid can only follow downward,
//  so T_l is an explicit function of T_s and the flows.  In each cell:
//
//    arriving liquid that leaves again as liquid ("pass") exchanges heat
//        with the bed, Q = G (T_s - T_in), G = (1 - exp(-NTU)) m cp,
//        NTU = U_l V / (m cp), U_l = Parameters::liquid_bed_htc;
//    liquid formed here ("fresh": melt, reaction products) leaves the bed at
//        its melting point, min(T_s, T_liquidus) -- a row of the mesh can be
//        a few hundred kelvin hotter than the liquidus where the burden in it
//        melted -- and joins the stream;
//    arriving liquid consumed here ("spent": FeO reduced) enters the bed at
//        the liquid's temperature.
//
//  Every transfer is priced once and used on both sides, so bed + liquid is
//  exactly conservative.  The energy equation solves T_s with the liquid
//  terms of the previous T_s (G implicit), then the stream is re-marched with
//  the new T_s.
// -----------------------------------------------------------------------------
#pragma once

#include <array>

#include "bf2d/Array2D.hpp"
#include "bf2d/Constants.hpp"
#include "bf2d/Fields.hpp"
#include "bf2d/Mesh.hpp"
#include "bf2d/Parameters.hpp"

namespace bf2d {

struct LiquidStream {
    bool on = false;
    std::array<Array2D, NSOLID> out;     // liquid leaving each cell, per phase [kg/s]
    std::array<Array2D, NSOLID> pass;    // arriving liquid that leaves again as liquid
    std::array<Array2D, NSOLID> fresh;   // liquid formed in the cell
    std::array<Array2D, NSOLID> spent;   // arriving liquid consumed in the cell
    // Liquid moved sideways by the deadman deflection, per radial face
    // (nr+1, nz; face i between cells i-1 and i, outward), and its enthalpy.
    std::array<Array2D, NSOLID> lat;
    Array2D H_lat;
    Array2D T_in;      // temperature of the arriving liquid that stays [K]
    Array2D H_pass;    // enthalpy of 'pass' as it arrives [W]
    Array2D H_spent;   // enthalpy of 'spent' as it arrives [W]
    Array2D H_fresh;   // enthalpy 'fresh' leaves the bed with [W]
    Array2D G;         // liquid-bed exchange conductance [W/K]
    Array2D H_out;     // enthalpy of the liquid leaving [W]
    Array2D T_l;       // its temperature [K]
};

// Whether the liquid stream is in use for this parameter set.
bool liquidStreamOn(const Parameters& p);

// March the liquid stream through the current flows at the solid
// temperatures in f.T_s.  The melting range of each cell is taken from its
// composition and metallization, as in the energy equation.
void evaluateLiquidStream(const Fields& f, const Mesh& mesh, const Parameters& p,
                          LiquidStream& L);

// Sensible enthalpy [W] of a set of per-phase flows [kg/s] at T, on a cell's
// melting range, and the temperature at which a set of flows carries H.
double flowEnthalpy(const std::array<double, NSOLID>& m, double T,
                    double T_sol, double T_liq);
double flowTemperature(const std::array<double, NSOLID>& m, double H,
                       double T_sol, double T_liq, double T_guess);

// Mixing-cup temperature [K] of the iron and slag the domain discharges
// through its floor (the draining share at T_l, the rest at T_s), and their
// mass flow [kg/s].  Descent flux only; returns 0 when nothing drains.
double floorLiquidTemperature(const Fields& f, const Mesh& mesh,
                              const Parameters& p, double* m_out = nullptr);

}  // namespace bf2d

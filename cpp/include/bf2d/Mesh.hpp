// -----------------------------------------------------------------------------
//  Mesh.hpp -- axisymmetric staggered mesh (Patankar arrangement).
//
//  Coordinates
//  -----------
//    r : radial, 0 at the axis, increasing outward
//    z : axial,  0 at the tuyere-band base, increasing upward
//
//  Staggering
//  ----------
//    scalars (T, P, x, f, rho)   at cell centres      (i,   j)      (nr,   nz)
//    u_r  (radial velocity)      on east cell faces   (i+1/2, j)    (nr+1, nz)
//    u_z  (axial velocity)       on north cell faces  (i, j+1/2)    (nr, nz+1)
//
//  Cells whose centroid falls outside the four-zone wall profile are flagged
//  inactive and skipped by every solver.
//
//  Improvement over the Python mesh
//  --------------------------------
//  The Python version computed annular cell volumes as 2*pi*r_c*dr*dz, which is
//  only exact when dr is small compared with r.  In the innermost cell -- where
//  r_c = dr/2 -- that formula is in error by a fixed factor, and the axis cell
//  is precisely where the central gas flow is decided.  Here the exact
//  ring volume pi*(r_e^2 - r_w^2)*dz is used instead, so the discrete volume
//  sum equals the analytic working volume to machine precision.
// -----------------------------------------------------------------------------
#pragma once

#include <utility>
#include <vector>

#include "bf2d/Array2D.hpp"
#include "bf2d/Parameters.hpp"

namespace bf2d {

struct Mesh {
    // Cell centres and faces
    std::vector<double> r_c, z_c;     // (nr), (nz)
    std::vector<double> r_f, z_f;     // (nr+1), (nz+1)
    std::vector<double> dr, dz;       // (nr), (nz)

    // Geometry
    Array2D vol;        // (nr, nz)    exact annular ring volume [m^3]
    Array2D area_r;     // (nr+1, nz)  radial (east/west) face areas [m^2]
    Array2D area_z;     // (nr, nz+1)  axial (north/south) face areas [m^2]
    std::vector<double> r_wall;   // (nz) furnace wall radius at each elevation

    // Masks
    Mask2D active;      // inside the wall profile
    Mask2D is_wall;     // active cell whose east neighbour is outside
    Mask2D is_axis;     // i == 0
    Mask2D is_top;      // j == nz-1
    Mask2D is_tuyere;   // inside the tuyere injection band
    Mask2D is_deadman;  // stagnant coke zone in the hearth

    // Fraction of each wall cell face that actually touches the lining.  Used
    // by the energy solver so that heat loss scales with real contact area
    // rather than the full 2*pi*r_wall*dz assumed previously.
    Array2D wall_area;  // (nr, nz) [m^2]

    // Burden descent from one row to the next.  desc_src[i + nr*j] lists the
    // cells (s, j+1) whose outflow feeds cell (i, j), each with the FRACTION
    // of its outflow it sends there.  Empty for the top row (fed by the
    // charge) and for inactive cells.
    //
    // With Parameters::burden_follows_wall the burden keeps its share of the
    // cross-section as the wall moves: it spreads out to fill the belly below
    // the throat and converges again through the bosh, every column's flow
    // landing on the same fraction of the area one row down.  Sent straight
    // down instead -- the descent before round 7 -- the burden charged inside
    // the 4.2 m throat never reached the 4.2-5.6 m annulus of the belly and
    // bosh: 40 % of the cross-section held no moving burden at all, and the
    // gas rising through it heated nothing.
    std::vector<std::vector<std::pair<int, double> > > desc_src;
    // Active cells whose outflow no cell below takes in: they discharge
    // through the hearth floor.  With the burden following the wall, only the
    // bottom row.
    Mask2D floor_out;

    int nr = 0, nz = 0;

    // Volume of every active cell summed -- should match
    // Parameters::workingVolume_m3() to within the mesh discretisation of the
    // sloping wall.
    double activeVolume() const;
};

Mesh buildMesh(const Parameters& p);

// Piecewise-linear wall radius at an arbitrary elevation.
double wallRadiusAt(double z, const Parameters& p);

}  // namespace bf2d

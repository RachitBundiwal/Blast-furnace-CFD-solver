// -----------------------------------------------------------------------------
//  Array2D.hpp -- lightweight 2D field containers for the axisymmetric solver.
//
//  Storage convention mirrors the original NumPy code: a scalar field has
//  shape (nr, nz) and is stored flat with  index = i + nr * j  so that a
//  radial sweep is contiguous.  Staggered velocity fields use the same
//  convention with one extra row (u_r: nr+1) or one extra column (u_z: nz+1).
// -----------------------------------------------------------------------------
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace bf2d {

template <typename T>
class Grid2D {
public:
    Grid2D() : nr_(0), nz_(0) {}
    Grid2D(int nr, int nz, T value = T())
        : nr_(nr), nz_(nz), d_(static_cast<std::size_t>(nr) * nz, value) {}

    void resize(int nr, int nz, T value = T()) {
        nr_ = nr; nz_ = nz;
        d_.assign(static_cast<std::size_t>(nr) * nz, value);
    }

    inline T&       operator()(int i, int j)       { return d_[idx(i, j)]; }
    inline const T& operator()(int i, int j) const { return d_[idx(i, j)]; }

    inline std::size_t idx(int i, int j) const {
#ifdef BF2D_BOUNDS_CHECK
        if (i < 0 || j < 0 || i >= nr_ || j >= nz_) throw std::out_of_range("Grid2D index");
#endif
        return static_cast<std::size_t>(i) + static_cast<std::size_t>(nr_) * j;
    }

    int nr() const { return nr_; }
    int nz() const { return nz_; }
    std::size_t size() const { return d_.size(); }
    bool empty() const { return d_.empty(); }

    T*       data()       { return d_.data(); }
    const T* data() const { return d_.data(); }

    std::vector<T>&       flat()       { return d_; }
    const std::vector<T>& flat() const { return d_; }

    void fill(T v) { std::fill(d_.begin(), d_.end(), v); }

private:
    int nr_, nz_;
    std::vector<T> d_;
};

using Array2D = Grid2D<double>;
using Mask2D  = Grid2D<char>;   // std::vector<bool> is a bitfield; char is saner

// ---------------------------------------------------------------------------
// Reductions restricted to an active-cell mask.  Every diagnostic in the solver
// ignores cells outside the furnace profile, so these are the workhorses.
// ---------------------------------------------------------------------------
inline double maskedMax(const Array2D& f, const Mask2D& m) {
    double best = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < f.size(); ++k)
        if (m.flat()[k]) best = std::max(best, f.flat()[k]);
    return std::isfinite(best) ? best : 0.0;
}

inline double maskedMin(const Array2D& f, const Mask2D& m) {
    double best = std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < f.size(); ++k)
        if (m.flat()[k]) best = std::min(best, f.flat()[k]);
    return std::isfinite(best) ? best : 0.0;
}

inline double maskedMean(const Array2D& f, const Mask2D& m) {
    double sum = 0.0; long n = 0;
    for (std::size_t k = 0; k < f.size(); ++k)
        if (m.flat()[k]) { sum += f.flat()[k]; ++n; }
    return n > 0 ? sum / static_cast<double>(n) : 0.0;
}

// Volume-weighted mean -- the physically meaningful average on a mesh whose
// annular cells grow linearly with radius.  A plain arithmetic mean over cells
// systematically over-weights the axis, which is how the original Python
// "Fe_mean_%" metric under-reported wall-side reduction.
inline double volumeWeightedMean(const Array2D& f, const Array2D& vol,
                                 const Mask2D& m) {
    double num = 0.0, den = 0.0;
    for (std::size_t k = 0; k < f.size(); ++k) {
        if (!m.flat()[k]) continue;
        num += f.flat()[k] * vol.flat()[k];
        den += vol.flat()[k];
    }
    return den > 0.0 ? num / den : 0.0;
}

inline double l2Norm(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x * x;
    return std::sqrt(s);
}

inline bool allFinite(const Array2D& f) {
    for (double x : f.flat()) if (!std::isfinite(x)) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Face averaging that respects the active-cell mask.
//
// A face between an active cell and an inactive one must take the active
// cell's value, not the mean of the two.  Cells outside the furnace profile are
// never updated by any solver, so they still hold their allocation defaults
// (density 1.0, cp 1100, T 300 K).  Averaging those into a wall-adjacent face
// corrupts every flux there -- and because the tuyere sits on exactly such a
// face, the mass actually injected differs from the mass the pressure equation
// was assembled to deliver.  That inconsistency does not decay with iteration:
// it is what holds the continuity residual on a floor around 2e-3 while every
// other equation converges to machine precision.
// ---------------------------------------------------------------------------
inline double faceAvgRMask(const Array2D& f, const Mask2D& act,
                           int i_face, int j, int nr) {
    const int iw = i_face - 1, ie = i_face;
    const bool w_ok = (iw >= 0) && (iw < nr) && act(iw, j);
    const bool e_ok = (ie >= 0) && (ie < nr) && act(ie, j);
    if (w_ok && e_ok) return 0.5 * (f(iw, j) + f(ie, j));
    if (w_ok) return f(iw, j);
    if (e_ok) return f(ie, j);
    return 0.0;
}

inline double faceAvgZMask(const Array2D& f, const Mask2D& act,
                           int i, int j_face, int nz) {
    const int js = j_face - 1, jn = j_face;
    const bool s_ok = (js >= 0) && (js < nz) && act(i, js);
    const bool n_ok = (jn >= 0) && (jn < nz) && act(i, jn);
    if (s_ok && n_ok) return 0.5 * (f(i, js) + f(i, jn));
    if (s_ok) return f(i, js);
    if (n_ok) return f(i, jn);
    return 0.0;
}

inline double clampd(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

}  // namespace bf2d

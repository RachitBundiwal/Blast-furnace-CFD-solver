#include "bf2d/LinearSolver.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace bf2d {

namespace {

inline double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (std::size_t k = 0; k < a.size(); ++k) s += a[k] * b[k];
    return s;
}

inline double norm2(const std::vector<double>& a) {
    return std::sqrt(dot(a, a));
}

inline bool finiteVec(const std::vector<double>& a) {
    for (double v : a) if (!std::isfinite(v)) return false;
    return true;
}

}  // namespace

// ===========================================================================
// CsrMatrix
// ===========================================================================
void CsrMatrix::assemble(const SparseBuilder& b) {
    n_ = b.n_;
    const std::size_t nnz = b.vals_.size();

    // Count entries per row
    std::vector<int> counts(n_ + 1, 0);
    for (std::size_t k = 0; k < nnz; ++k) ++counts[b.rows_[k] + 1];
    row_ptr_.assign(n_ + 1, 0);
    for (int r = 0; r < n_; ++r) row_ptr_[r + 1] = row_ptr_[r] + counts[r + 1];

    // Scatter
    std::vector<int> cursor(row_ptr_.begin(), row_ptr_.end() - 1);
    std::vector<int>    tmp_col(nnz);
    std::vector<double> tmp_val(nnz);
    for (std::size_t k = 0; k < nnz; ++k) {
        const int r = b.rows_[k];
        const int pos = cursor[r]++;
        tmp_col[pos] = b.cols_[k];
        tmp_val[pos] = b.vals_[k];
    }

    // Sort each row by column and sum duplicates
    col_idx_.clear(); val_.clear();
    col_idx_.reserve(nnz); val_.reserve(nnz);
    std::vector<int> new_ptr(n_ + 1, 0);
    std::vector<int> order;
    for (int r = 0; r < n_; ++r) {
        const int beg = row_ptr_[r], end = row_ptr_[r + 1];
        order.resize(end - beg);
        std::iota(order.begin(), order.end(), beg);
        std::sort(order.begin(), order.end(),
                  [&](int a, int c) { return tmp_col[a] < tmp_col[c]; });
        int last_col = -1;
        for (int idx : order) {
            const int c = tmp_col[idx];
            const double v = tmp_val[idx];
            if (c == last_col) {
                val_.back() += v;
            } else {
                col_idx_.push_back(c);
                val_.push_back(v);
                last_col = c;
            }
        }
        new_ptr[r + 1] = static_cast<int>(col_idx_.size());
    }
    row_ptr_.swap(new_ptr);
}

void CsrMatrix::multiply(const std::vector<double>& x,
                         std::vector<double>& y) const {
    y.resize(n_);
    for (int r = 0; r < n_; ++r) {
        double s = 0.0;
        for (int k = row_ptr_[r]; k < row_ptr_[r + 1]; ++k)
            s += val_[k] * x[col_idx_[k]];
        y[r] = s;
    }
}

void CsrMatrix::setDirichletRow(int r) {
    for (int k = row_ptr_[r]; k < row_ptr_[r + 1]; ++k)
        val_[k] = (col_idx_[k] == r) ? 1.0 : 0.0;
}

double CsrMatrix::residualNorm(const std::vector<double>& x,
                               const std::vector<double>& b) const {
    double s = 0.0;
    for (int r = 0; r < n_; ++r) {
        double ax = 0.0;
        for (int k = row_ptr_[r]; k < row_ptr_[r + 1]; ++k)
            ax += val_[k] * x[col_idx_[k]];
        const double d = ax - b[r];
        s += d * d;
    }
    return std::sqrt(s);
}

double CsrMatrix::diagonalDominance() const {
    double worst = 0.0;
    for (int r = 0; r < n_; ++r) {
        double diag = 0.0, off = 0.0;
        for (int k = row_ptr_[r]; k < row_ptr_[r + 1]; ++k) {
            if (col_idx_[k] == r) diag += val_[k];
            else                  off  += std::fabs(val_[k]);
        }
        if (std::fabs(diag) > 1e-300) worst = std::max(worst, off / std::fabs(diag));
    }
    return worst;
}

// ===========================================================================
// ILU(0)
// ===========================================================================
bool Ilu0::factorize(const CsrMatrix& A) {
    valid_ = false;
    n_ = A.n();
    row_ptr_ = A.rowPtr();
    col_idx_ = A.colIdx();
    lu_      = A.values();
    diag_.assign(n_, -1);

    // Locate the diagonal entry in every row
    for (int r = 0; r < n_; ++r) {
        for (int k = row_ptr_[r]; k < row_ptr_[r + 1]; ++k) {
            if (col_idx_[k] == r) { diag_[r] = k; break; }
        }
        if (diag_[r] < 0) return false;   // structurally singular row
    }

    // Standard IKJ ILU(0)
    std::vector<int> pos(n_, -1);
    for (int i = 0; i < n_; ++i) {
        for (int k = row_ptr_[i]; k < row_ptr_[i + 1]; ++k)
            pos[col_idx_[k]] = k;

        for (int k = row_ptr_[i]; k < row_ptr_[i + 1]; ++k) {
            const int j = col_idx_[k];
            if (j >= i) break;
            const double d = lu_[diag_[j]];
            if (std::fabs(d) < 1e-300) {
                for (int t = row_ptr_[i]; t < row_ptr_[i + 1]; ++t)
                    pos[col_idx_[t]] = -1;
                return false;
            }
            const double mult = lu_[k] / d;
            lu_[k] = mult;
            for (int m = diag_[j] + 1; m < row_ptr_[j + 1]; ++m) {
                const int c = col_idx_[m];
                if (pos[c] >= 0) lu_[pos[c]] -= mult * lu_[m];
            }
        }
        // Guard a vanishing pivot rather than dividing by it later.
        if (std::fabs(lu_[diag_[i]]) < 1e-300) lu_[diag_[i]] = 1e-300;

        for (int k = row_ptr_[i]; k < row_ptr_[i + 1]; ++k)
            pos[col_idx_[k]] = -1;
    }

    for (double v : lu_) if (!std::isfinite(v)) return false;
    valid_ = true;
    return true;
}

void Ilu0::apply(const std::vector<double>& r, std::vector<double>& z) const {
    if (!valid_) { z = r; return; }
    z.assign(n_, 0.0);

    // Forward substitution: L y = r  (L has unit diagonal)
    for (int i = 0; i < n_; ++i) {
        double s = r[i];
        for (int k = row_ptr_[i]; k < diag_[i]; ++k) s -= lu_[k] * z[col_idx_[k]];
        z[i] = s;
    }
    // Backward substitution: U z = y
    for (int i = n_ - 1; i >= 0; --i) {
        double s = z[i];
        for (int k = diag_[i] + 1; k < row_ptr_[i + 1]; ++k)
            s -= lu_[k] * z[col_idx_[k]];
        z[i] = s / lu_[diag_[i]];
    }
}

// ===========================================================================
// Krylov drivers
// ===========================================================================
namespace {

// ILU(0)-preconditioned BiCGSTAB.
int bicgstab(const CsrMatrix& A, const std::vector<double>& b,
             std::vector<double>& x, const Ilu0& M,
             double tol, int max_iter, double b_norm, double& final_res) {
    const int n = A.n();
    std::vector<double> r(n), r0(n), p(n), v(n), s(n), t(n), ph(n), sh(n), tmp(n);

    A.multiply(x, tmp);
    for (int i = 0; i < n; ++i) r[i] = b[i] - tmp[i];
    r0 = r;

    double rho_old = 1.0, alpha = 1.0, omega = 1.0;
    std::fill(v.begin(), v.end(), 0.0);
    std::fill(p.begin(), p.end(), 0.0);

    double res = norm2(r) / b_norm;
    final_res = res;
    if (res < tol) return 0;

    std::vector<double> x_best = x;
    double res_best = res;

    for (int it = 1; it <= max_iter; ++it) {
        const double rho = dot(r0, r);
        if (std::fabs(rho) < 1e-300) break;          // breakdown

        if (it == 1) {
            p = r;
        } else {
            const double beta = (rho / rho_old) * (alpha / omega);
            for (int i = 0; i < n; ++i)
                p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }

        M.apply(p, ph);
        A.multiply(ph, v);
        const double r0v = dot(r0, v);
        if (std::fabs(r0v) < 1e-300) break;
        alpha = rho / r0v;

        for (int i = 0; i < n; ++i) s[i] = r[i] - alpha * v[i];

        // Early exit if the half-step already converged
        if (norm2(s) / b_norm < tol) {
            for (int i = 0; i < n; ++i) x[i] += alpha * ph[i];
            final_res = A.residualNorm(x, b) / b_norm;
            return it;
        }

        M.apply(s, sh);
        A.multiply(sh, t);
        const double tt = dot(t, t);
        omega = (tt > 1e-300) ? dot(t, s) / tt : 0.0;

        for (int i = 0; i < n; ++i) x[i] += alpha * ph[i] + omega * sh[i];
        for (int i = 0; i < n; ++i) r[i] = s[i] - omega * t[i];

        if (!finiteVec(x)) { x = x_best; final_res = res_best; return -it; }

        res = norm2(r) / b_norm;
        if (res < res_best) { res_best = res; x_best = x; }
        final_res = res;
        if (res < tol) return it;
        if (std::fabs(omega) < 1e-300) break;
        rho_old = rho;
    }

    x = x_best;
    final_res = res_best;
    return -max_iter;
}

// ILU(0)-preconditioned conjugate gradient, for symmetric positive definite A
// (ILU(0) of a symmetric matrix is IC(0)): half the work of BiCGSTAB per
// iteration.  Returns < 0 if A turns out not to be SPD or it does not converge.
int pcg(const CsrMatrix& A, const std::vector<double>& b, std::vector<double>& x,
        const Ilu0& M, double tol, int max_iter, double b_norm, double& final_res) {
    const int n = A.n();
    std::vector<double> r(n), z(n), p(n), q(n);
    A.multiply(x, q);
    for (int i = 0; i < n; ++i) r[i] = b[i] - q[i];
    final_res = norm2(r) / b_norm;
    if (final_res < tol) return 0;
    M.apply(r, z); p = z;
    double rz = dot(r, z);
    for (int it = 1; it <= max_iter; ++it) {
        A.multiply(p, q);
        const double pq = dot(p, q);
        if (!(pq > 0.0)) return -it;                     // not SPD
        const double a = rz / pq;
        for (int i = 0; i < n; ++i) { x[i] += a * p[i]; r[i] -= a * q[i]; }
        final_res = norm2(r) / b_norm;
        if (final_res < tol) return it;
        M.apply(r, z);
        const double rz1 = dot(r, z), beta = rz1 / rz;
        rz = rz1;
        for (int i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
    }
    return -max_iter;
}

// ILU(0)-preconditioned restarted GMRES.
int gmres(const CsrMatrix& A, const std::vector<double>& b,
          std::vector<double>& x, const Ilu0& M,
          double tol, int max_iter, int restart,
          double b_norm, double& final_res) {
    const int n = A.n();
    const int m = std::max(5, std::min(restart, 100));

    std::vector<std::vector<double>> V(m + 1, std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> H(m + 1, std::vector<double>(m, 0.0));
    std::vector<double> cs(m, 0.0), sn(m, 0.0), g(m + 1, 0.0);
    std::vector<double> w(n), tmp(n), z(n);

    int total_it = 0;
    for (int outer = 0; outer * m < max_iter; ++outer) {
        A.multiply(x, tmp);
        for (int i = 0; i < n; ++i) tmp[i] = b[i] - tmp[i];
        M.apply(tmp, z);

        double beta = norm2(z);
        if (beta < 1e-300) break;
        for (int i = 0; i < n; ++i) V[0][i] = z[i] / beta;
        std::fill(g.begin(), g.end(), 0.0);
        g[0] = beta;

        int k_used = 0;
        for (int k = 0; k < m; ++k) {
            ++total_it;
            A.multiply(V[k], tmp);
            M.apply(tmp, w);

            for (int i = 0; i <= k; ++i) {
                H[i][k] = dot(w, V[i]);
                for (int q = 0; q < n; ++q) w[q] -= H[i][k] * V[i][q];
            }
            H[k + 1][k] = norm2(w);
            if (H[k + 1][k] > 1e-300)
                for (int q = 0; q < n; ++q) V[k + 1][q] = w[q] / H[k + 1][k];

            // Apply previous Givens rotations
            for (int i = 0; i < k; ++i) {
                const double h1 = H[i][k], h2 = H[i + 1][k];
                H[i][k]     =  cs[i] * h1 + sn[i] * h2;
                H[i + 1][k] = -sn[i] * h1 + cs[i] * h2;
            }
            const double denom = std::sqrt(H[k][k] * H[k][k]
                                         + H[k + 1][k] * H[k + 1][k]);
            if (denom < 1e-300) { k_used = k; break; }
            cs[k] = H[k][k] / denom;
            sn[k] = H[k + 1][k] / denom;
            H[k][k] = denom;
            H[k + 1][k] = 0.0;
            g[k + 1] = -sn[k] * g[k];
            g[k]     =  cs[k] * g[k];

            k_used = k + 1;
            if (std::fabs(g[k + 1]) / b_norm < tol) break;
        }

        // Back-substitute for y, then update x
        std::vector<double> y(k_used, 0.0);
        for (int i = k_used - 1; i >= 0; --i) {
            double s = g[i];
            for (int j = i + 1; j < k_used; ++j) s -= H[i][j] * y[j];
            y[i] = (std::fabs(H[i][i]) > 1e-300) ? s / H[i][i] : 0.0;
        }
        for (int i = 0; i < k_used; ++i)
            for (int q = 0; q < n; ++q) x[q] += y[i] * V[i][q];

        if (!finiteVec(x)) { final_res = 1e30; return -total_it; }
        final_res = A.residualNorm(x, b) / b_norm;
        if (final_res < tol) return total_it;
    }
    return -total_it;
}

// Damped Jacobi -- guaranteed to make some progress on a diagonally dominant
// system even when both Krylov methods have broken down.
void jacobiSmooth(const CsrMatrix& A, const std::vector<double>& b,
                  std::vector<double>& x, int sweeps, double omega = 0.7) {
    const int n = A.n();
    const auto& rp = A.rowPtr();
    const auto& ci = A.colIdx();
    const auto& va = A.values();
    std::vector<double> xn(n);
    for (int s = 0; s < sweeps; ++s) {
        for (int r = 0; r < n; ++r) {
            double diag = 0.0, sum = 0.0;
            for (int k = rp[r]; k < rp[r + 1]; ++k) {
                if (ci[k] == r) diag += va[k];
                else            sum  += va[k] * x[ci[k]];
            }
            if (std::fabs(diag) < 1e-300) { xn[r] = x[r]; continue; }
            xn[r] = (1.0 - omega) * x[r] + omega * (b[r] - sum) / diag;
        }
        x.swap(xn);
    }
}

}  // namespace

// ===========================================================================
LinearSolveStats solveLinearSystem(const CsrMatrix& A,
                                   const std::vector<double>& b,
                                   std::vector<double>& x,
                                   const LinearSolveOptions& opt) {
    LinearSolveStats st;
    const int n = A.n();
    if (static_cast<int>(x.size()) != n) x.assign(n, 0.0);

    double b_norm = norm2(b);
    if (b_norm < 1e-30) {
        std::fill(x.begin(), x.end(), 0.0);
        st.method = "trivial"; st.ok = true; st.residual = 0.0;
        return st;
    }
    if (!finiteVec(b)) { st.method = "rhs_not_finite"; st.ok = false; return st; }
    if (!finiteVec(x)) std::fill(x.begin(), x.end(), 0.0);

    Ilu0 M;
    const bool have_ilu = M.factorize(A);

    double res = 0.0;
    if (opt.spd) {   // CG first; BiCGSTAB takes over if the system is not SPD after all
        const int ic = pcg(A, b, x, M, opt.tol, opt.max_iter, b_norm, res);
        if (ic >= 0 && finiteVec(x)) { st.method = "pcg_ilu0"; st.iterations = ic; st.residual = res; st.ok = true; return st; }
        if (!finiteVec(x)) std::fill(x.begin(), x.end(), 0.0);
    }
    int it = bicgstab(A, b, x, M, opt.tol, opt.max_iter, b_norm, res);
    if (it >= 0 && res < opt.tol * 10.0) {
        st.method = have_ilu ? "bicgstab_ilu0" : "bicgstab";
        st.iterations = it; st.residual = res; st.ok = true;
        return st;
    }

    // BiCGSTAB stagnated or broke down -- retry with GMRES, which is far more
    // robust on the mildly indefinite systems the Darcy pressure equation can
    // produce when a cell is nearly isolated by a collapsed cohesive zone.
    std::vector<double> x_gm = x;
    double res_gm = 0.0;
    int it_gm = gmres(A, b, x_gm, M, opt.tol, opt.max_iter,
                      opt.gmres_restart, b_norm, res_gm);
    if (res_gm < res && finiteVec(x_gm)) { x = x_gm; res = res_gm; it = std::abs(it_gm); }

    if (res < opt.tol * 100.0) {
        st.method = "gmres_ilu0";
        st.iterations = std::abs(it); st.residual = res; st.ok = true;
        return st;
    }

    // Last resort.  Never leave the caller with garbage: smooth what we have.
    jacobiSmooth(A, b, x, 200);
    res = A.residualNorm(x, b) / b_norm;
    st.method = "jacobi_fallback";
    st.iterations = 200;
    st.residual = res;
    st.ok = (res < 1.0e-3);
    return st;
}

}  // namespace bf2d

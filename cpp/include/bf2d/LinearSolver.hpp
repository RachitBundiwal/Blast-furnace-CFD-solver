// -----------------------------------------------------------------------------
//  LinearSolver.hpp -- sparse matrix assembly and iterative solution.
//
//  The Python version leaned on SciPy (direct sparse LU, optionally GMRES with
//  a pyamg multigrid preconditioner).  This C++ build carries no third-party
//  dependency, so it supplies its own:
//
//    * COO -> CSR assembly with duplicate summation
//    * ILU(0) incomplete factorisation
//    * ILU(0)-preconditioned BiCGSTAB   (primary)
//    * ILU(0)-preconditioned GMRES(m)   (fallback for stiff/indefinite cases)
//    * damped Jacobi smoothing          (last resort, always makes progress)
//
//  The discretisations in this solver are first/second-order upwind finite
//  volume, which produce diagonally dominant M-matrices.  ILU(0)-BiCGSTAB is
//  close to optimal on those and converges in tens of iterations, so the loss
//  of algebraic multigrid costs little at plant mesh sizes.
// -----------------------------------------------------------------------------
#pragma once

#include <string>
#include <vector>

namespace bf2d {

// ---------------------------------------------------------------------------
// Builder: accumulate (row, col, value) triplets, then compress.
// ---------------------------------------------------------------------------
class SparseBuilder {
public:
    explicit SparseBuilder(int n, int nnz_hint = 0) : n_(n) {
        if (nnz_hint > 0) {
            rows_.reserve(nnz_hint);
            cols_.reserve(nnz_hint);
            vals_.reserve(nnz_hint);
        }
    }
    inline void add(int r, int c, double v) {
        if (v == 0.0) return;
        rows_.push_back(r); cols_.push_back(c); vals_.push_back(v);
    }
    int n() const { return n_; }
    std::size_t nnz() const { return vals_.size(); }

    friend class CsrMatrix;

private:
    int n_;
    std::vector<int> rows_, cols_;
    std::vector<double> vals_;
};

// ---------------------------------------------------------------------------
// Compressed sparse row matrix.
// ---------------------------------------------------------------------------
class CsrMatrix {
public:
    CsrMatrix() : n_(0) {}
    explicit CsrMatrix(const SparseBuilder& b) { assemble(b); }

    void assemble(const SparseBuilder& b);

    // y = A x
    void multiply(const std::vector<double>& x, std::vector<double>& y) const;

    // Replace row r with the identity row (diagonal 1, everything else 0).
    // Used to impose Dirichlet conditions without the huge-diagonal trick,
    // which would otherwise dominate and mask the true residual.
    void setDirichletRow(int r);

    // ||A x - b||_2
    double residualNorm(const std::vector<double>& x,
                        const std::vector<double>& b) const;

    int n() const { return n_; }
    const std::vector<int>&    rowPtr() const { return row_ptr_; }
    const std::vector<int>&    colIdx() const { return col_idx_; }
    const std::vector<double>& values() const { return val_; }
    std::vector<double>&       values()       { return val_; }

    // Largest |off-diagonal sum| / |diagonal| over all rows.  A value below 1
    // certifies strict diagonal dominance, which is what makes ILU(0) safe.
    double diagonalDominance() const;

private:
    int n_;
    std::vector<int> row_ptr_, col_idx_;
    std::vector<double> val_;
};

// ---------------------------------------------------------------------------
// ILU(0): incomplete LU with the sparsity pattern of A.
// ---------------------------------------------------------------------------
class Ilu0 {
public:
    bool factorize(const CsrMatrix& A);
    void apply(const std::vector<double>& r, std::vector<double>& z) const;
    bool valid() const { return valid_; }

private:
    bool valid_ = false;
    int n_ = 0;
    std::vector<int> row_ptr_, col_idx_, diag_;
    std::vector<double> lu_;
};

// ---------------------------------------------------------------------------
// Solver driver
// ---------------------------------------------------------------------------
struct LinearSolveStats {
    std::string method = "none";
    int    iterations  = 0;
    double residual    = 0.0;   // ||Ax-b|| / ||b||
    bool   ok          = false;
};

struct LinearSolveOptions {
    double tol         = 1.0e-10;   // relative residual target
    bool   spd         = false;     // symmetric positive definite: try CG first
    int    max_iter    = 1000;
    int    gmres_restart = 40;
    bool   verbose     = false;
};

// Solves A x = b.  x is used as the initial guess on entry and holds the
// solution on exit.  Never throws: on total failure it returns the best
// iterate found and reports ok == false.
LinearSolveStats solveLinearSystem(const CsrMatrix& A,
                                   const std::vector<double>& b,
                                   std::vector<double>& x,
                                   const LinearSolveOptions& opt = {});

}  // namespace bf2d

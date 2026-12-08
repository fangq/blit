/**
 * @file blit_blqmr.hpp
 * @brief Header-only block quasi-minimal-residual (BLQMR) solver for sparse
 *        complex-symmetric (and real symmetric) systems with multiple right-hand sides
 *
 * Blit - An open-source library for block iterative sparse linear solvers
 *
 * @copyright Copyright 2011,2026 Qianqian Fang <q.fang at neu.edu>
 * @license BSD or GPL, see LICENSE_*.txt for more details
 *
 * @details This header solves A*X = B, A an n x n sparse matrix with A.' == A
 *          (complex symmetric; real symmetric matrices are a special case), B an
 *          n x m block of right-hand sides solved together. It follows Blit's
 *          Fortran solver (src/blit_blqmr*.f90) and its MATLAB/Octave version
 *          (matlab/blqmr.m): the same recurrences, defaults, stopping rules and
 *          flags, so the iterates agree with those up to rounding.
 *
 *          The solver recurrence solve<T, Ops>() is written once over a small set
 *          of block operations (Ops). The host backend (HostOps, in this file)
 *          runs on the CPU; defining BLIT_OPENCL before including this header adds
 *          an OpenCL device backend (blit_blqmr_ocl.hpp), selected at run time by
 *          Options::gpu, with a fallback to the host when no OpenCL device with
 *          double precision is present.
 *          Defining BLIT_CUDA adds a CUDA backend (blit_blqmr_cuda.hpp, cuSPARSE, cuBLAS
 *          and NVRTC), selected by Options::gpuapi when both are compiled in.
 *
 *          T is double, float or their std::complex. Options::mixed solves a double
 *          system by single-precision solves of the residual equation, refined in
 *          double (see drive_mixed).
 *
 *          Usage:
 * @code
 *   #include "blit_blqmr.hpp"
 *   blit::SparseMatrix<std::complex<double>> A = blit::csc(n, colptr, rowidx, vals);
 *   blit::Options<std::complex<double>> opt;
 *   opt.tol = 1e-8;
 *   opt.maxit = 500;
 *   auto res = blit::blqmr(A, B, nrhs, opt);   // res.x: n x nrhs, column-major
 * @endcode
 *
 * References:
 *   - W. E. Boyse and A. A. Seidl, "A block QMR method for computing multiple
 *     simultaneous solutions to complex symmetric systems," SIAM J. Sci. Comput.
 *     17 (1996) 263-274.
 *   - Q. Fang, P. M. Meaney, S. D. Geimer, A. V. Streltsov, K. D. Paulsen,
 *     "Microwave image reconstruction from 3-D fields coupled to 2-D parameter
 *     estimation," IEEE Trans. Med. Imaging 23 (2004) 475-484.
 *   - T. Fukaya, Y. Nakatsukasa, Y. Yanagisawa, Y. Yamamoto, "CholeskyQR2: a simple
 *     and communication-avoiding algorithm for computing a tall-skinny QR
 *     factorization on a large-scale parallel system," ScalA 2014 (device quasi-QR).
 *   - N. Bell and M. Garland, "Efficient sparse matrix-vector multiplication on
 *     CUDA," NVIDIA Technical Report NVR-2008-004, 2008 (device CSR products).
 */

#ifndef BLIT_BLQMR_HPP
#define BLIT_BLQMR_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
    #include <omp.h>
#endif

/*
 * Define BLIT_USE_BLAS (and link a BLAS, e.g. -lopenblas) to run the n x m block products
 * of the host solver through dgemm/zgemm, dgemv/zgemv and dger/zgeru; without it the
 * header uses its own blocked, OpenMP-parallel loops and needs no library.
 */
#ifdef BLIT_USE_BLAS
extern "C" {
    void dgemm_(const char*, const char*, const int*, const int*, const int*, const double*, const double*, const int*,
                const double*, const int*, const double*, double*, const int*);
    void zgemm_(const char*, const char*, const int*, const int*, const int*, const std::complex<double>*,
                const std::complex<double>*, const int*, const std::complex<double>*, const int*, const std::complex<double>*,
                std::complex<double>*, const int*);
    void dgemv_(const char*, const int*, const int*, const double*, const double*, const int*, const double*, const int*,
                const double*, double*, const int*);
    void zgemv_(const char*, const int*, const int*, const std::complex<double>*, const std::complex<double>*, const int*,
                const std::complex<double>*, const int*, const std::complex<double>*, std::complex<double>*, const int*);
    void dger_(const int*, const int*, const double*, const double*, const int*, const double*, const int*, double*,
               const int*);
    void zgeru_(const int*, const int*, const std::complex<double>*, const std::complex<double>*, const int*,
                const std::complex<double>*, const int*, std::complex<double>*, const int*);
    void sgemm_(const char*, const char*, const int*, const int*, const int*, const float*, const float*, const int*,
                const float*, const int*, const float*, float*, const int*);
    void cgemm_(const char*, const char*, const int*, const int*, const int*, const std::complex<float>*,
                const std::complex<float>*, const int*, const std::complex<float>*, const int*, const std::complex<float>*,
                std::complex<float>*, const int*);
    void sgemv_(const char*, const int*, const int*, const float*, const float*, const int*, const float*, const int*,
                const float*, float*, const int*);
    void cgemv_(const char*, const int*, const int*, const std::complex<float>*, const std::complex<float>*, const int*,
                const std::complex<float>*, const int*, const std::complex<float>*, std::complex<float>*, const int*);
    void sger_(const int*, const int*, const float*, const float*, const int*, const float*, const int*, float*,
               const int*);
    void cgeru_(const int*, const int*, const std::complex<float>*, const std::complex<float>*, const int*,
                const std::complex<float>*, const int*, std::complex<float>*, const int*);
}
#endif

namespace blit {

/*===========================================================================*/
/*  Public types                                                             */
/*===========================================================================*/

/** @brief Layout of a compressed sparse matrix */
enum class Storage { CSC, CSR };

/**
 * @brief A view of a square n x n compressed sparse matrix (not owned)
 *
 * ptr has n + 1 entries, idx and val ptr[n] - base entries. With CSC, ptr are the
 * column offsets and idx the row of each value; with CSR the reverse. base is 0
 * for C-style indices or 1 for Fortran/MATLAB-style indices (both ptr and idx).
 */
template<class T, class I = int>
struct SparseMatrix {
    std::size_t n = 0;
    const I* ptr = nullptr;
    const I* idx = nullptr;
    const T* val = nullptr;
    Storage storage = Storage::CSC;
    int base = 0;

    SparseMatrix() {}
    // (a constructor: C++11 has no aggregate initialization of a struct with member defaults)
    SparseMatrix(std::size_t n_, const I* ptr_, const I* idx_, const T* val_, Storage storage_ = Storage::CSC, int base_ = 0)
        : n(n_), ptr(ptr_), idx(idx_), val(val_), storage(storage_), base(base_) {}
};

/** @brief A compressed-column matrix view (alias of SparseMatrix with Storage::CSC) */
template<class T, class I = int>
using CscMatrix = SparseMatrix<T, I>;

/** @brief Make a compressed-column view */
template<class T, class I>
SparseMatrix<T, I> csc(std::size_t n, const I* colptr, const I* rowidx, const T* val, int base = 0) {
    return SparseMatrix<T, I> {n, colptr, rowidx, val, Storage::CSC, base};
}

/** @brief Make a compressed-row view */
template<class T, class I>
SparseMatrix<T, I> csr(std::size_t n, const I* rowptr, const I* colidx, const T* val, int base = 0) {
    return SparseMatrix<T, I> {n, rowptr, colidx, val, Storage::CSR, base};
}

/** @brief A square matrix in compressed rows with 0-based indices, owning its data */
template<class T>
struct CsrMatrix {
    std::size_t n = 0;
    std::vector<std::int64_t> ptr, idx;
    std::vector<T> val;

    std::size_t nnz() const {
        return idx.size();
    }
};

/** @brief Copy any SparseMatrix view into a 0-based CsrMatrix (transposing a CSC input) */
template<class T, class I>
CsrMatrix<T> to_csr(const SparseMatrix<T, I>& A) {
    CsrMatrix<T> c;
    const std::size_t n = A.n;
    c.n = n;

    if (n && (!A.ptr || ((!A.idx || !A.val) && A.ptr[n] != A.ptr[0]))) {
        throw std::invalid_argument("blit::blqmr: a sparse matrix has null arrays");
    }

    const std::int64_t b = A.base;
    const std::int64_t nz = n ? static_cast<std::int64_t>(A.ptr[n]) - static_cast<std::int64_t>(A.ptr[0]) : 0;

    if (n && static_cast<std::int64_t>(A.ptr[0]) != b) {
        throw std::invalid_argument("blit::blqmr: ptr[0] must equal the index base");
    }

    for (std::size_t j = 0; j < n; ++j) {
        if (A.ptr[j + 1] < A.ptr[j]) {
            throw std::invalid_argument("blit::blqmr: the sparse pointers are not ascending");
        }
    }

    for (std::int64_t q = 0; q < nz; ++q) {
        const std::int64_t i = static_cast<std::int64_t>(A.idx[q]) - b;

        if (i < 0 || i >= static_cast<std::int64_t>(n)) {
            throw std::invalid_argument("blit::blqmr: a sparse index is out of range (check the base)");
        }
    }

    c.idx.resize(nz);
    c.val.resize(nz);
    c.ptr.assign(n + 1, 0);

    if (A.storage == Storage::CSR) {
        for (std::size_t r = 0; r <= n; ++r) {
            c.ptr[r] = static_cast<std::int64_t>(A.ptr[r]) - b;
        }

        for (std::int64_t q = 0; q < nz; ++q) {
            c.idx[q] = static_cast<std::int64_t>(A.idx[q]) - b;
            c.val[q] = A.val[q];
        }

        return c;
    }

    // compressed columns to compressed rows (columns stay ascending within a row)
    for (std::int64_t q = 0; q < nz; ++q) {
        ++c.ptr[static_cast<std::int64_t>(A.idx[q]) - b + 1];
    }

    for (std::size_t r = 0; r < n; ++r) {
        c.ptr[r + 1] += c.ptr[r];
    }

    std::vector<std::int64_t> next(c.ptr.begin(), c.ptr.end() - 1);

    for (std::size_t j = 0; j < n; ++j) {
        for (std::int64_t q = static_cast<std::int64_t>(A.ptr[j]) - b; q < static_cast<std::int64_t>(A.ptr[j + 1]) - b; ++q) {
            const std::int64_t d = next[static_cast<std::int64_t>(A.idx[q]) - b]++;
            c.idx[d] = static_cast<std::int64_t>(j);
            c.val[d] = A.val[q];
        }
    }

    return c;
}

/**
 * @brief A preconditioner M (the solver iterates on M \ A, or M1 \ A / M2 when split)
 *
 * - none:     no preconditioning
 * - diagonal: M1 = diag(d1) alone (left), or M1 = diag(d1), M2 = diag(d2) (split)
 * - factors:  sparse triangular (or diagonal) M1 alone (left), or M1 and M2 (split),
 *             e.g. the L and U factors of an incomplete LU, or L and L.' of an
 *             incomplete Cholesky factorization
 * - callback: apply(X, Y, n, m) writes Y = M \ X for an n x m column-major X (left)
 *
 * With a split preconditioner the iteration solves M1 \ A / M2 y = M1 \ B and returns
 * x = M2 \ y, as matlab/blqmr.m does.
 */
template<class T>
struct Preconditioner {
    enum Kind { none, diagonal, factors, callback };
    Kind kind = none;
    std::vector<T> d1, d2;
    CsrMatrix<T> M1, M2;
    std::function<void(const T*, T*, std::size_t, std::size_t)> apply;

    bool split() const {
        return (kind == diagonal && !d2.empty()) || (kind == factors && M2.n > 0);
    }

    /** @brief Diagonal M1 = diag(d1) (and M2 = diag(d2) when d2 is not empty) */
    static Preconditioner make_diagonal(std::vector<T> d1, std::vector<T> d2 = {}) {
        Preconditioner p;
        p.kind = diagonal;
        p.d1 = std::move(d1);
        p.d2 = std::move(d2);
        return p;
    }

    /** @brief Triangular factors M1 (and M2 when M2.n > 0), copied */
    template<class I>
    static Preconditioner make_factors(const SparseMatrix<T, I>& M1, const SparseMatrix<T, I>& M2 = SparseMatrix<T, I>()) {
        Preconditioner p;
        p.kind = factors;
        p.M1 = to_csr(M1);

        if (M2.n) {
            p.M2 = to_csr(M2);
        }

        return p;
    }

    static Preconditioner make_factors(CsrMatrix<T> M1, CsrMatrix<T> M2 = CsrMatrix<T>()) {
        Preconditioner p;
        p.kind = factors;
        p.M1 = std::move(M1);
        p.M2 = std::move(M2);
        return p;
    }

    /** @brief A user function applying Y = M \ X (n x m, column-major) */
    static Preconditioner make_callback(std::function<void(const T*, T*, std::size_t, std::size_t)> f) {
        Preconditioner p;
        p.kind = callback;
        p.apply = std::move(f);
        return p;
    }
};

/** @brief Options of blqmr(); the defaults are those of matlab/blqmr.m */
template<class T>
struct Options {
    double tol = 1e-6;          /**< tolerance on the relative (quasi-)residual */
    int maxit = -1;             /**< iteration limit; negative: min(n, 20) */
    Preconditioner<T> precond;  /**< the preconditioner (none by default) */
    bool residual = false;      /**< true: stop on the true residual B - A x instead of the quasi-residual */
    bool verbose = false;       /**< print the convergence message and warnings (stderr) */
    std::size_t blocksize = 0;  /**< solve the right-hand sides in batches of this size (0: all at once; the device takes up to 64) */
    bool together = true;       /**< on a device, run the batches of blocksize side by side, sharing each product with A
                                     (independent block solves; false: one batch after another) */
    bool rankcheck = true;      /**< check the true residual after convergence (flag 4 on a lost-rank block) */
    bool gpu = false;           /**< run on a GPU (needs BLIT_OPENCL or BLIT_CUDA; falls back to the host) */
    int gpuapi = 0;             /**< with gpu: 0 any compiled-in API (CUDA first), 1 OpenCL, 2 CUDA */
    int device = 0;             /**< index among the OpenCL devices with double precision */
    bool mixed = false;         /**< double or complex<double> only: iterate in single precision and refine x in
                                     double (x += A \ (B - A x) until the true relative residual |B - A x| / |B|
                                     of every column is below tol) */
    double mixed_tol = 0;       /**< with mixed: the tightest tolerance of a single-precision solve (0: max(tol, 1e-4));
                                     a solve that needs less (the last one) stops sooner */
    int mixed_steps = 10;       /**< with mixed: the most single-precision solves per column */
};

/**
 * @brief The result of blqmr()
 *
 * flag: 0 converged; 1 not converged within maxit; 2 a rank-deficient preconditioner
 * (NaN in the first preconditioned residual); 3 stagnated (two successive residuals
 * closer than one rounding unit); 4 converged in the (quasi-)residual but the block
 * lost rank and the true relative residual (in relres) is still large.
 * relres: the last relative residual; iter: the last iteration; resv: the residual
 * of every iteration (empty when solved in several batches).
 */
template<class T>
struct Result {
    std::vector<T> x;           /**< the solution, n x m, column-major */
    int flag = 1;
    double relres = 1;
    int iter = 0;
    std::vector<double> resv;
    bool device = false;        /**< true when the device computed it */
    int launches = 0, syncs = 0, host_qr = 0;   /**< device statistics (kernel launches, waits, host quasi-QRs) */
    int refine = 0;             /**< with Options::mixed: the single-precision solves (iter adds up their iterations) */
    int fallback = 0;           /**< with Options::mixed: columns finished in double after single precision stalled */
};

namespace detail {

/*===========================================================================*/
/*  Scalars and m x m blocks                                                 */
/*===========================================================================*/

using cd = std::complex<double>;

/** @brief The real type of T (float or double) */
template<class T> struct real_of {
    typedef T type;
};
template<class R> struct real_of<std::complex<R>> {
    typedef R type;
};

/** @brief True for std::complex */
template<class T> struct is_cplx : std::false_type {};
template<class R> struct is_cplx<std::complex<R>> : std::true_type {};

/** @brief The single-precision type of T (float or std::complex<float>) */
template<class T> struct single_of {
    typedef float type;
};
template<class R> struct single_of<std::complex<R>> {
    typedef std::complex<float> type;
};

/** @brief The rounding unit of T */
template<class T>
constexpr double eps_of() {
    return static_cast<double>(std::numeric_limits<typename real_of<T>::type>::epsilon());
}

/** @brief The size below which a quasi-norm or pivot counts as zero (1e-14 in double) */
template<class T>
inline double tiny_of() {
    return 1e-14 * (eps_of<T>() / eps_of<double>());
}

/** @brief Relative cancellation that CholeskyQR tolerates in one pass (1e-8 in double) */
template<class T>
inline double chol_loss_of() {
    return 1e-8 * std::sqrt(eps_of<T>() / eps_of<double>());
}

inline double mag2(double x) {
    return x * x;
}

inline double mag2(float x) {
    return static_cast<double>(x) * x;
}

inline double mag2(const cd& x) {
    return std::norm(x);
}

inline double mag2(const std::complex<float>& x) {
    return std::norm(std::complex<double>(x));
}

inline double conj_of(double x) {
    return x;
}

inline float conj_of(float x) {
    return x;
}

inline cd conj_of(const cd& x) {
    return std::conj(x);
}

inline std::complex<float> conj_of(const std::complex<float>& x) {
    return std::conj(x);
}

/** @brief A dense column-major block, rows x cols */
template<class T>
struct Blk {
    std::size_t r = 0, c = 0;
    std::vector<T> a;

    Blk() = default;
    Blk(std::size_t rows, std::size_t cols) : r(rows), c(cols), a(rows * cols, T(0)) {}

    T& operator()(std::size_t i, std::size_t j) {
        return a[i + j * r];
    }

    const T& operator()(std::size_t i, std::size_t j) const {
        return a[i + j * r];
    }

    static Blk eye(std::size_t m) {
        Blk e(m, m);

        for (std::size_t i = 0; i < m; ++i) {
            e(i, i) = T(1);
        }

        return e;
    }
};

/** @brief x * y (x: r x k, y: k x c) */
template<class T>
Blk<T> mul(const Blk<T>& x, const Blk<T>& y) {
    Blk<T> z(x.r, y.c);

    for (std::size_t j = 0; j < y.c; ++j) {
        for (std::size_t k = 0; k < x.c; ++k) {
            const T b = y(k, j);

            if (b == T(0)) {
                continue;
            }

            const T* xc = &x.a[k * x.r];
            T* zc = &z.a[j * z.r];

            for (std::size_t i = 0; i < x.r; ++i) {
                zc[i] += xc[i] * b;
            }
        }
    }

    return z;
}

/** @brief -x */
template<class T>
Blk<T> neg(Blk<T> x) {
    for (T& t : x.a) {
        t = -t;
    }

    return x;
}

/** @brief x.' (plain transpose) */
template<class T>
Blk<T> tr(const Blk<T>& x) {
    Blk<T> z(x.c, x.r);

    for (std::size_t j = 0; j < x.c; ++j) {
        for (std::size_t i = 0; i < x.r; ++i) {
            z(j, i) = x(i, j);
        }
    }

    return z;
}

/** @brief x' (conjugate transpose) */
template<class T>
Blk<T> ctr(const Blk<T>& x) {
    Blk<T> z(x.c, x.r);

    for (std::size_t j = 0; j < x.c; ++j) {
        for (std::size_t i = 0; i < x.r; ++i) {
            z(j, i) = conj_of(x(i, j));
        }
    }

    return z;
}

#ifdef BLIT_USE_BLAS
inline void blas_gemm(const char* ta, int m, int n, int k, double alpha, const double* a, int lda, const double* b, int ldb,
                      double beta, double* c, int ldc) {
    dgemm_(ta, "N", &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}
inline void blas_gemm(const char* ta, int m, int n, int k, std::complex<double> alpha, const std::complex<double>* a, int lda,
                      const std::complex<double>* b, int ldb, std::complex<double> beta, std::complex<double>* c, int ldc) {
    zgemm_(ta, "N", &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}
inline void blas_gemv_t(int m, int n, const double* a, int lda, const double* x, double* y) {
    const double one = 1, zero = 0;
    const int inc = 1;
    dgemv_("T", &m, &n, &one, a, &lda, x, &inc, &zero, y, &inc);
}
inline void blas_gemv_t(int m, int n, const std::complex<double>* a, int lda, const std::complex<double>* x, std::complex<double>* y) {
    const std::complex<double> one(1), zero(0);
    const int inc = 1;
    zgemv_("T", &m, &n, &one, a, &lda, x, &inc, &zero, y, &inc);   // plain transpose: the bilinear form
}
inline void blas_ger(int m, int n, double alpha, const double* x, const double* y, double* a, int lda) {
    const int inc = 1;
    dger_(&m, &n, &alpha, x, &inc, y, &inc, a, &lda);
}
inline void blas_ger(int m, int n, std::complex<double> alpha, const std::complex<double>* x, const std::complex<double>* y,
                     std::complex<double>* a, int lda) {
    const int inc = 1;
    zgeru_(&m, &n, &alpha, x, &inc, y, &inc, a, &lda);
}
inline void blas_gemm(const char* ta, int m, int n, int k, float alpha, const float* a, int lda, const float* b, int ldb,
                      float beta, float* c, int ldc) {
    sgemm_(ta, "N", &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}
inline void blas_gemm(const char* ta, int m, int n, int k, std::complex<float> alpha, const std::complex<float>* a, int lda,
                      const std::complex<float>* b, int ldb, std::complex<float> beta, std::complex<float>* c, int ldc) {
    cgemm_(ta, "N", &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}
inline void blas_gemv_t(int m, int n, const float* a, int lda, const float* x, float* y) {
    const float one = 1, zero = 0;
    const int inc = 1;
    sgemv_("T", &m, &n, &one, a, &lda, x, &inc, &zero, y, &inc);
}
inline void blas_gemv_t(int m, int n, const std::complex<float>* a, int lda, const std::complex<float>* x, std::complex<float>* y) {
    const std::complex<float> one(1), zero(0);
    const int inc = 1;
    cgemv_("T", &m, &n, &one, a, &lda, x, &inc, &zero, y, &inc);
}
inline void blas_ger(int m, int n, float alpha, const float* x, const float* y, float* a, int lda) {
    const int inc = 1;
    sger_(&m, &n, &alpha, x, &inc, y, &inc, a, &lda);
}
inline void blas_ger(int m, int n, std::complex<float> alpha, const std::complex<float>* x, const std::complex<float>* y,
                     std::complex<float>* a, int lda) {
    const int inc = 1;
    cgeru_(&m, &n, &alpha, x, &inc, y, &inc, a, &lda);
}
#endif

/** @brief Asks the compiler to vectorize the next loop (with OpenMP; -O3 vectorizes it anyway) */
#ifdef _OPENMP
    #define BLIT_SIMD _Pragma("omp simd")
#else
    #define BLIT_SIMD
#endif

/** @brief x.' y (no conjugate) with four partial sums, which the compiler can vectorize */
template<class T>
T dot4(const T* x, const T* y, std::size_t n) {
    T s0(0), s1(0), s2(0), s3(0);
    std::size_t i = 0;

    for (; i + 4 <= n; i += 4) {
        s0 += x[i] * y[i];
        s1 += x[i + 1] * y[i + 1];
        s2 += x[i + 2] * y[i + 2];
        s3 += x[i + 3] * y[i + 3];
    }

    for (; i < n; ++i) {
        s0 += x[i] * y[i];
    }

    return (s0 + s1) + (s2 + s3);
}

/** @brief Rows per block of the host's n x m kernels (a block of x and y stays in cache) */
static const std::size_t kRowBlock = 512;

/**
 * @brief x.' * y over the long dimension (no conjugate: the quasi inner product). Without
 * BLAS: the rows are split in fixed blocks, each block's partial m x m sums are formed in
 * parallel and added in block order, so the result does not depend on the thread count
 */
template<class T>
Blk<T> tdot(const Blk<T>& x, const Blk<T>& y) {
    Blk<T> z(x.c, y.c);

    if (x.r == 0 || x.c == 0 || y.c == 0) {
        return z;
    }

#ifdef BLIT_USE_BLAS
    blas_gemm("T", static_cast<int>(x.c), static_cast<int>(y.c), static_cast<int>(x.r), T(1), x.a.data(), static_cast<int>(x.r),
              y.a.data(), static_cast<int>(y.r), T(0), z.a.data(), static_cast<int>(z.r));
#else
    const std::size_t nb = (x.r + kRowBlock - 1) / kRowBlock, mm = x.c * y.c;
    std::vector<T> part(nb * mm, T(0));
    const std::int64_t nbi = static_cast<std::int64_t>(nb);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (nb > 1 && x.r * mm > 100000)
#endif

    for (std::int64_t b = 0; b < nbi; ++b) {
        const std::size_t r0 = static_cast<std::size_t>(b) * kRowBlock, r1 = std::min(x.r, r0 + kRowBlock), mx = x.c;
        T* pz = &part[static_cast<std::size_t>(b) * mm];
        // this block of x by rows, so that z(:, j) += x(k, :).' y(k, j) is a contiguous update
        std::vector<T> xt((r1 - r0) * mx);

        for (std::size_t i = 0; i < mx; ++i) {
            const T* xc = &x.a[i * x.r];

            for (std::size_t k = r0; k < r1; ++k) {
                xt[(k - r0) * mx + i] = xc[k];
            }
        }

        for (std::size_t j = 0; j < y.c; ++j) {
            const T* yc = &y.a[j * y.r];
            T* zc = pz + j * mx;

            for (std::size_t k = r0; k < r1; ++k) {
                const T yv = yc[k];
                const T* xr = &xt[(k - r0) * mx];

                BLIT_SIMD

                for (std::size_t i = 0; i < mx; ++i) {
                    zc[i] += xr[i] * yv;
                }
            }
        }
    }

    for (std::size_t b = 0; b < nb; ++b) {
        for (std::size_t e = 0; e < mm; ++e) {
            z.a[e] += part[b * mm + e];
        }
    }

#endif
    return z;
}

/** @brief y += x * s (x: n x k, s: k x c, y: n x c); without BLAS, parallel over row blocks */
template<class T>
void gemm_acc(Blk<T>& y, const Blk<T>& x, const Blk<T>& s) {
    if (y.r == 0 || y.c == 0 || x.c == 0) {
        return;
    }

#ifdef BLIT_USE_BLAS
    blas_gemm("N", static_cast<int>(y.r), static_cast<int>(y.c), static_cast<int>(x.c), T(1), x.a.data(), static_cast<int>(x.r),
              s.a.data(), static_cast<int>(s.r), T(1), y.a.data(), static_cast<int>(y.r));
#else
    const std::size_t n = y.r, nb = (n + kRowBlock - 1) / kRowBlock;
    const std::int64_t nbi = static_cast<std::int64_t>(nb);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (nb > 1 && n * y.c * x.c > 100000)
#endif

    for (std::int64_t b = 0; b < nbi; ++b) {
        const std::size_t r0 = static_cast<std::size_t>(b) * kRowBlock, r1 = std::min(n, r0 + kRowBlock);

        for (std::size_t c = 0; c < y.c; ++c) {
            T* yc = &y.a[c * n];

            for (std::size_t j = 0; j < x.c; ++j) {
                const T sv = s(j, c);

                if (sv == T(0)) {
                    continue;
                }

                const T* xc = &x.a[j * n];

                BLIT_SIMD

                for (std::size_t i = r0; i < r1; ++i) {
                    yc[i] += xc[i] * sv;
                }
            }
        }
    }

#endif
}

/** @brief The largest column 2-norm (NaN if any column is NaN) */
template<class T>
double max_colnorm(const Blk<T>& x) {
    double best = 0;

    for (std::size_t j = 0; j < x.c; ++j) {
        double s = 0;

        for (std::size_t i = 0; i < x.r; ++i) {
            s += mag2(x(i, j));
        }

        if (std::isnan(s)) {
            return NAN;
        }

        best = std::max(best, std::sqrt(s));
    }

    return best;
}

/** @brief The largest of a list of norms (NaN if any is NaN) */
inline double max_of(const std::vector<double>& v) {
    double best = 0;

    for (double t : v) {
        if (std::isnan(t)) {
            return NAN;
        }

        best = std::max(best, t);
    }

    return best;
}

/**
 * @brief The economy quasi-QR a = q r with q.' q = I: modified Gram-Schmidt in the
 * bilinear form x.' y (matlab/qqr.m); a column whose quasi-norm is below 1e-14 is zeroed
 */
template<class T>
void qqr(const Blk<T>& a, Blk<T>& q, Blk<T>& r) {
    const std::size_t n = a.c;
    q = a;
    r = Blk<T>(n, n);

    for (std::size_t k = 0; k < n; ++k) {
        T* qk = &q.a[k * q.r];
        const T rk = std::sqrt(dot4(qk, qk, q.r));
        r(k, k) = rk;

        if (std::abs(rk) > tiny_of<T>()) {
            const T inv = T(1) / rk;

            for (std::size_t i = 0; i < q.r; ++i) {
                qk[i] *= inv;
            }

            if (k + 1 == n) {
                continue;
            }

            // the later columns: r(k, j) = qk.' qj, qj -= r(k, j) qk (independent of each other)
#ifdef BLIT_USE_BLAS
            const int rows = static_cast<int>(q.r), rest = static_cast<int>(n - k - 1);
            std::vector<T> d(rest);
            blas_gemv_t(rows, rest, &q.a[(k + 1) * q.r], rows, qk, d.data());
            blas_ger(rows, rest, T(-1), qk, d.data(), &q.a[(k + 1) * q.r], rows);

            for (std::size_t j = k + 1; j < n; ++j) {
                r(k, j) = d[j - k - 1];
            }

#else
            const std::int64_t j0 = static_cast<std::int64_t>(k + 1), j1 = static_cast<std::int64_t>(n);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if ((n - k - 1) * q.r > 100000)
#endif

            for (std::int64_t jj = j0; jj < j1; ++jj) {
                const std::size_t j = static_cast<std::size_t>(jj);
                T* qj = &q.a[j * q.r];
                const T d = dot4(qk, qj, q.r);
                r(k, j) = d;

                BLIT_SIMD

                for (std::size_t i = 0; i < q.r; ++i) {
                    qj[i] -= d * qk[i];
                }
            }

#endif
        } else {
            std::fill(qk, qk + q.r, T(0));
        }
    }
}

/**
 * @brief qqr() on each group of gw columns (independent block solves side by side; gw 0 or
 * >= a.c: the whole block): q column group by column group, r block-diagonal
 */
template<class T>
void qqr_groups(const Blk<T>& a, Blk<T>& q, Blk<T>& r, std::size_t gw) {
    const std::size_t m = a.c, w = gw && gw < m ? gw : m;

    if (w == m) {
        qqr(a, q, r);
        return;
    }

    q = Blk<T>(a.r, m);
    r = Blk<T>(m, m);

    for (std::size_t c0 = 0; c0 < m; c0 += w) {
        const std::size_t cw = std::min(w, m - c0);
        Blk<T> ag(a.r, cw), qg, rg;
        std::copy(a.a.begin() + c0 * a.r, a.a.begin() + (c0 + cw) * a.r, ag.a.begin());
        qqr(ag, qg, rg);
        std::copy(qg.a.begin(), qg.a.end(), q.a.begin() + c0 * a.r);

        for (std::size_t j = 0; j < cw; ++j) {
            for (std::size_t i = 0; i < cw; ++i) {
                r(c0 + i, c0 + j) = rg(i, j);
            }
        }
    }
}

/** @brief The full Householder QR of a (rows >= cols): q (rows x rows, unitary), r (rows x cols) */
template<class T>
void householder_qr_in(const Blk<T>& a, Blk<T>& q, Blk<T>& r) {
    const std::size_t m = a.r, n = a.c;
    r = a;
    q = Blk<T>::eye(m);
    std::vector<T> v;

    for (std::size_t k = 0; k < n && k + 1 <= m; ++k) {
        double norm2 = 0;

        for (std::size_t i = k; i < m; ++i) {
            norm2 += mag2(r(i, k));
        }

        const double norm = std::sqrt(norm2);

        if (norm == 0) {
            continue;
        }

        // v = x + e^{i arg x0} |x| e1, the reflection maps x to -e^{i arg x0} |x| e1
        const T x0 = r(k, k);
        const double ax0 = std::abs(x0);
        typedef typename real_of<T>::type R;
        const T phase = ax0 == 0 ? T(1) : x0 / static_cast<R>(ax0);
        v.assign(m - k, T(0));

        for (std::size_t i = k; i < m; ++i) {
            v[i - k] = r(i, k);
        }

        v[0] += phase * static_cast<R>(norm);
        double vn2 = 0;

        for (const T& t : v) {
            vn2 += mag2(t);
        }

        if (vn2 == 0) {
            continue;
        }

        // r = (I - 2 v v' / v'v) r, q = q (I - 2 v v' / v'v)
        for (std::size_t j = 0; j < n; ++j) {
            T s(0);

            for (std::size_t i = k; i < m; ++i) {
                s += conj_of(v[i - k]) * r(i, j);
            }

            s *= static_cast<R>(2.0 / vn2);

            for (std::size_t i = k; i < m; ++i) {
                r(i, j) -= v[i - k] * s;
            }
        }

        for (std::size_t i = 0; i < m; ++i) {
            T s(0);

            for (std::size_t j = k; j < m; ++j) {
                s += q(i, j) * v[j - k];
            }

            s *= static_cast<R>(2.0 / vn2);

            for (std::size_t j = k; j < m; ++j) {
                q(i, j) -= s * conj_of(v[j - k]);
            }
        }

        for (std::size_t i = k + 1; i < m; ++i) {
            r(i, k) = T(0);
        }
    }
}

/**
 * @brief inv(a) by Gauss-Jordan elimination with partial pivoting; a zero matrix when a
 * pivot is below 1e-14 or an entry is not finite (as Blit's MatrixInversion and inv_safe
 * in matlab/blqmr.m), so that the update of that iteration is skipped
 */
template<class T>
Blk<T> inv_safe_in(const Blk<T>& a) {
    const std::size_t n = a.r;
    Blk<T> w = a, z = Blk<T>::eye(n);

    for (const T& t : a.a) {
        if (!std::isfinite(std::abs(t))) {
            return Blk<T>(n, n);
        }
    }

    for (std::size_t k = 0; k < n; ++k) {
        std::size_t piv = k;

        for (std::size_t i = k + 1; i < n; ++i) {
            if (std::abs(w(i, k)) > std::abs(w(piv, k))) {
                piv = i;
            }
        }

        if (std::abs(w(piv, k)) < tiny_of<T>()) {
            return Blk<T>(n, n);
        }

        if (piv != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(w(k, j), w(piv, j));
                std::swap(z(k, j), z(piv, j));
            }
        }

        const T d = T(1) / w(k, k);

        for (std::size_t j = 0; j < n; ++j) {
            w(k, j) *= d;
            z(k, j) *= d;
        }

        for (std::size_t i = 0; i < n; ++i) {
            if (i != k && w(i, k) != T(0)) {
                const T f = w(i, k);

                for (std::size_t j = 0; j < n; ++j) {
                    w(i, j) -= f * w(k, j);
                    z(i, j) -= f * z(k, j);
                }
            }
        }
    }

    return z;
}

/** @brief The double-precision type of T */
template<class T> struct double_of {
    typedef double type;
};
template<class R> struct double_of<std::complex<R>> {
    typedef std::complex<double> type;
};

/** @brief x in another precision */
template<class W, class T>
Blk<W> cast_blk(const Blk<T>& x) {
    Blk<W> o;
    o.r = x.r;
    o.c = x.c;
    o.a.assign(x.a.begin(), x.a.end());
    return o;
}

/**
 * @brief householder_qr_in in double precision: in a single-precision solve the 2m x m
 * blocks of eq. (48) can reach 1e19 near a breakdown, where float products overflow
 */
template<class T>
void householder_qr(const Blk<T>& a, Blk<T>& q, Blk<T>& r) {
    typedef typename double_of<T>::type W;
    Blk<W> qw, rw;
    householder_qr_in(cast_blk<W>(a), qw, rw);
    q = cast_blk<T>(qw);
    r = cast_blk<T>(rw);
}

/** @brief inv_safe_in in double precision */
template<class T>
Blk<T> inv_safe(const Blk<T>& a) {
    typedef typename double_of<T>::type W;
    return cast_blk<T>(inv_safe_in(cast_blk<W>(a)));
}

/*===========================================================================*/
/*  Sparse kernels on the host                                               */
/*===========================================================================*/

/**
 * @brief Y = A X, A in compressed rows (a fixed summation order per row), X: n x m. One parallel
 * region for all columns, without a barrier between them (each column split by rows)
 */
template<class T>
void csr_mul(const CsrMatrix<T>& A, const T* X, T* Y, std::size_t m) {
    const std::int64_t n = static_cast<std::int64_t>(A.n);
#ifdef _OPENMP
    #pragma omp parallel
#endif

    for (std::size_t c = 0; c < m; ++c) {
        const T* x = X + c * A.n;
        T* y = Y + c * A.n;
#ifdef _OPENMP
        #pragma omp for schedule(static) nowait
#endif

        for (std::int64_t r = 0; r < n; ++r) {
            T acc(0);

            for (std::int64_t q = A.ptr[r]; q < A.ptr[r + 1]; ++q) {
                acc += A.val[q] * x[A.idx[q]];
            }

            y[r] = acc;
        }
    }
}

/** @brief 1 a diagonal matrix, 2 lower triangular, 3 upper triangular; 0 otherwise or a missing diagonal entry */
template<class T>
int tri_kind(const CsrMatrix<T>& M) {
    bool diag = true, lower = true, upper = true;

    for (std::size_t r = 0; r < M.n; ++r) {
        bool has_diag = false;

        for (std::int64_t q = M.ptr[r]; q < M.ptr[r + 1]; ++q) {
            const std::size_t c = static_cast<std::size_t>(M.idx[q]);
            lower = lower && c <= r;
            upper = upper && c >= r;
            diag = diag && c == r;
            has_diag = has_diag || c == r;
        }

        if (!has_diag) {
            return 0;
        }
    }

    return diag ? 1 : lower ? 2 : upper ? 3 : 0;
}

/**
 * @brief X = M \ B for a triangular M (kind 2 lower, 3 upper; 1 diagonal as either), one
 * column at a time, the row sums in the stored order (as the device kernel)
 */
template<class T>
void tri_solve(const CsrMatrix<T>& M, int kind, const T* B, T* X, std::size_t m) {
    const std::size_t n = M.n;

    for (std::size_t c = 0; c < m; ++c) {
        const T* b = B + c * n;
        T* x = X + c * n;

        for (std::size_t t = 0; t < n; ++t) {
            const std::size_t r = kind == 3 ? n - 1 - t : t;
            T s = b[r], d(0);

            for (std::int64_t q = M.ptr[r]; q < M.ptr[r + 1]; ++q) {
                const std::size_t j = static_cast<std::size_t>(M.idx[q]);

                if (j == r) {
                    d = M.val[q];
                } else {
                    s -= M.val[q] * x[j];
                }
            }

            x[r] = s / d;
        }
    }
}

/** @brief The system operator: a sparse A in compressed rows, or a dense column-major A */
template<class T>
struct Operator {
    std::size_t n = 0;
    const CsrMatrix<T>* sp = nullptr;
    const T* dense = nullptr;

    void apply(const T* X, T* Y, std::size_t m) const {
        if (sp) {
            csr_mul(*sp, X, Y, m);
            return;
        }

        const std::int64_t nn = static_cast<std::int64_t>(n);
#ifdef _OPENMP
        #pragma omp parallel
#endif

        for (std::size_t c = 0; c < m; ++c) {
            const T* x = X + c * n;
            T* y = Y + c * n;
#ifdef _OPENMP
            #pragma omp for schedule(static) nowait
#endif

            for (std::int64_t r = 0; r < nn; ++r) {
                T acc(0);

                for (std::size_t j = 0; j < n; ++j) {
                    acc += dense[r + j * n] * x[j];
                }

                y[r] = acc;
            }
        }
    }
};

/** @brief The prepared preconditioner: kind per factor (0 none/callback, 1 diag, 2/3 triangular) */
template<class T>
struct PrecondSetup {
    const Preconditioner<T>* p = nullptr;
    int isprecond = 0;      // as blqmr.m: 0 none, 1 M, 2 split M1, M2, 3 a function
    int k1 = 0, k2 = 0;     // tri_kind of M1, M2 (factors)

    /** @brief Y = M1 \ X (which 1), M2 \ X (which 2) or the callback (which 3) */
    void apply(int which, const T* X, T* Y, std::size_t n, std::size_t m) const {
        if (which == 3) {
            p->apply(X, Y, n, m);
            return;
        }

        if (p->kind == Preconditioner<T>::diagonal) {
            const std::vector<T>& d = which == 2 ? p->d2 : p->d1;

            for (std::size_t c = 0; c < m; ++c) {
                for (std::size_t i = 0; i < n; ++i) {
                    Y[i + c * n] = X[i + c * n] / d[i];
                }
            }

            return;
        }

        tri_solve(which == 2 ? p->M2 : p->M1, which == 2 ? k2 : k1, X, Y, m);
    }

    /** @brief Y = M2 X (to start a split iteration from y0 = M2 x0) */
    void mul2(const T* X, T* Y, std::size_t n, std::size_t m) const {
        if (p->kind == Preconditioner<T>::diagonal) {
            for (std::size_t c = 0; c < m; ++c) {
                for (std::size_t i = 0; i < n; ++i) {
                    Y[i + c * n] = X[i + c * n] * p->d2[i];
                }
            }
        } else {
            csr_mul(p->M2, X, Y, m);
        }
    }
};

/*===========================================================================*/
/*  The host backend                                                         */
/*===========================================================================*/

/**
 * @brief The n x m block operations of the solver on the host: products with A, the
 * preconditioner, combinations with m x m matrices, quasi inner products and the
 * quasi-QR. The device backend (DevOps, blit_blqmr_ocl.hpp) has the same members.
 */
template<class T>
struct HostOps {
    using M = Blk<T>;
    const Operator<T>* A = nullptr;
    const PrecondSetup<T>* P = nullptr;
    std::size_t n = 0, m = 0;
    std::size_t gw = 0;             ///< the width of independent column groups (0: one group)

    M apply(const M& x) {
        M y(x.r, x.c);
        A->apply(x.a.data(), y.a.data(), x.c);
        return y;
    }

    M pre(int which, const M& x) {
        M y(x.r, x.c);
        P->apply(which, x.a.data(), y.a.data(), x.r, x.c);
        return y;
    }

    M upload(const Blk<T>& b) {
        return b;
    }

    Blk<T> download(const M& x) {
        return x;
    }

    M minus(const M& x, const M& y) {
        M z = x;

        for (std::size_t q = 0; q < z.a.size(); ++q) {
            z.a[q] -= y.a[q];
        }

        return z;
    }

    /** @brief y = y + sum of x_t s_t (one block product per term, in order) */
    void acc(M& y, std::initializer_list<std::pair<const M*, const Blk<T>*>> terms) {
        for (const auto& t : terms) {
            gemm_acc(y, *t.first, *t.second);
        }
    }

    M comb(std::initializer_list<std::pair<const M*, const Blk<T>*>> terms) {
        M y(terms.begin()->first->r, terms.begin()->second->c);
        acc(y, terms);
        return y;
    }

    Blk<T> tdot(const M& x, const M& y) {
        return detail::tdot(x, y);
    }

    void qqr(const M& a, M& q, Blk<T>& r) {
        detail::qqr_groups(a, q, r, gw);
    }

    /** @brief alpha = v.' av, av -= v alpha, av = q r (eqs 41-43) */
    void lanczos_qr(const M& v, M& av, Blk<T>& alpha, M& q, Blk<T>& r) {
        alpha = tdot(v, av);
        const Blk<T> na = neg(alpha);
        acc(av, {{&v, &na}});
        qqr(av, q, r);
    }

    std::vector<double> colnorms(const M& x) {
        std::vector<double> o(x.c);

        for (std::size_t j = 0; j < x.c; ++j) {
            double s = 0;

            for (std::size_t i = 0; i < x.r; ++i) {
                s += mag2(x(i, j));
            }

            o[j] = std::sqrt(s);
        }

        return o;
    }

    /** @brief The column norms of x * s */
    std::vector<double> colnorms_of(const M& x, const Blk<T>& s) {
        M y(x.r, s.c);
        gemm_acc(y, x, s);
        return colnorms(y);
    }
};

/*===========================================================================*/
/*  The block QMR recurrence                                                 */
/*===========================================================================*/

/**
 * @brief One block solve (Boyse and Seidl 1996, equations as numbered in matlab/blqmr.m).
 * ops.pre(which, X): 1 applies M \ X (or M1 \ X), 2 applies M2 \ X, 3 the callback;
 * isprecond: 0 none, 1 left M, 2 split M1, M2, 3 a callback. x0h is the starting
 * iterate of the iteration (y0 = M2 x0 for a split preconditioner).
 */
template<class T, class Ops>
Result<T> solve(Ops& ops, const Blk<T>& Bh, const Blk<T>& x0h, bool x0_zero, double qtol, int maxit, int isprecond,
                bool quasires, bool rankcheck, bool talk) {
    using M = typename Ops::M;
    const std::size_t m = Bh.c;
    Result<T> res;
    const M B = ops.upload(Bh);
    M x = ops.upload(x0h);
    M v[3], p[3];
    const Blk<T> zmm(m, m);
    Blk<T> beta[3] = {zmm, zmm, zmm}, omega[3] = {zmm, zmm, zmm};
    Blk<T> Qa[3] = {zmm, zmm, zmm}, Qb[3] = {zmm, zmm, zmm}, Qc[3] = {zmm, zmm, zmm}, Qd[3] = {zmm, zmm, zmm};
    auto idx = [](long t) {
        return static_cast<std::size_t>(((t % 3) + 3) % 3);
    };
    {
        const std::size_t t3 = idx(0), t3n = idx(-1);
        Qa[t3] = Blk<T>::eye(m);    // eq (35)
        Qd[t3n] = Blk<T>::eye(m);
        Qd[t3] = Blk<T>::eye(m);
        const M z = ops.upload(Blk<T>(Bh.r, m));

        for (int k = 0; k < 3; ++k) {
            v[k] = z;
            p[k] = z;
        }
    }
    auto finish = [&]() {
        if (isprecond == 2) {
            x = ops.pre(2, x);      // split: x = M2 \ y
        }

        res.x = ops.download(x).a;
    };
    auto diag_of = [m](const std::vector<double>& d) {
        Blk<T> o(m, m);

        for (std::size_t j = 0; j < m; ++j) {
            o(j, j) = T(d[j]);
        }

        return o;
    };
    auto inv_diag = [m](const Blk<T>& w) {
        // 1 / diag(w), a zero norm counted as 1
        Blk<T> o(m, m);

        for (std::size_t j = 0; j < m; ++j) {
            const T d = w(j, j);
            o(j, j) = std::abs(d) < 1e-300 ? T(1) : T(1) / d;
        }

        return o;
    };

    // the initial residual, preconditioned; with a split preconditioner x holds y0 = M2 x0
    // and the residual is that of x0 itself
    M vt = ops.minus(B, ops.apply(isprecond == 2 && !x0_zero ? ops.pre(2, x) : x));

    if (isprecond) {
        vt = ops.pre(isprecond == 3 ? 3 : 1, vt);

        if (std::isnan(max_of(ops.colnorms(vt)))) {
            if (talk) {
                std::fprintf(stderr, "the preconditioner is rank-deficient, blqmr stops\n");
            }

            res.flag = 2;
            res.x = ops.download(x).a;
            return res;
        }
    }

    // Independent column groups of width gw (the last may be narrower), side by side: every
    // m x m coefficient is block-diagonal, so each group is its own block solve and the
    // groups share each product with A. A group that finishes is retired: its vectors are
    // zeroed (no further work or breakdown) and x keeps its columns
    const std::size_t gw = ops.gw && ops.gw < m ? ops.gw : m, ng = (m + gw - 1) / gw;
    auto gbeg = [gw](std::size_t g) {
        return g * gw;
    };
    auto gend = [gw, m](std::size_t g) {
        return std::min(m, (g + 1) * gw);
    };
    auto gmax = [&](const std::vector<double>& v, std::size_t g) {
        double best = 0;

        for (std::size_t j = gbeg(g); j < gend(g); ++j) {
            if (std::isnan(v[j])) {
                return static_cast<double>(NAN);
            }

            best = std::max(best, v[j]);
        }

        return best;
    };
    auto blk_colnorms = [](const Blk<T>& s) {
        std::vector<double> o(s.c);

        for (std::size_t j = 0; j < s.c; ++j) {
            double t = 0;

            for (std::size_t i = 0; i < s.r; ++i) {
                t += mag2(s(i, j));
            }

            o[j] = std::sqrt(t);
        }

        return o;
    };
    std::vector<int> gflag(ng, 1), giter(ng, 0);
    std::vector<double> grel(ng, 1), gq0(ng, 0), gq1(ng, -1);
    std::vector<char> live(ng, 1);
    auto summarize = [&]() {
        res.flag = 0;
        res.relres = 0;
        res.iter = 0;

        for (std::size_t g = 0; g < ng; ++g) {
            res.flag = std::max(res.flag, gflag[g]);
            res.relres = std::max(res.relres, grel[g]);
            res.iter = std::max(res.iter, giter[g]);
        }
    };

    M Q;
    Blk<T> R;
    ops.qqr(vt, Q, R);              // eq (37)
    {
        const std::size_t t3p = idx(1);
        v[t3p] = Q;
        beta[t3p] = R;
        omega[t3p] = diag_of(ops.colnorms(Q));     // eq (38)
    }

    Blk<T> taot = mul(omega[idx(1)], beta[idx(1)]);    // eq (39)
    M omegat;
    auto retire = [&]() {
        Blk<T> keep(m, m);

        for (std::size_t g = 0; g < ng; ++g) {
            for (std::size_t j = gbeg(g); live[g] && j < gend(g); ++j) {
                keep(j, j) = T(1);
            }
        }

        for (int k = 0; k < 3; ++k) {
            v[k] = ops.comb({{&v[k], &keep}});
            p[k] = ops.comb({{&p[k], &keep}});
        }

        if (!quasires) {
            omegat = ops.comb({{&omegat, &keep}});
        }

        taot = mul(taot, keep);
    };
    {
        std::vector<double> q0;

        if (quasires) {
            q0 = blk_colnorms(taot);                // eq (31)
        } else {
            const Blk<T> w = inv_diag(omega[idx(1)]);
            omegat = ops.comb({{&Q, &w}});
            q0 = ops.colnorms(vt);                  // eq (32)
        }

        bool some = false, all = true;

        for (std::size_t g = 0; g < ng; ++g) {
            gq0[g] = gmax(q0, g);

            if (gq0[g] < qtol || gq0[g] < 1e-14) {
                live[g] = 0;
                gflag[g] = 0;
                grel[g] = 0;
                some = true;
            } else {
                all = false;
            }
        }

        if (all) {
            summarize();
            finish();
            return res;
        }

        if (some) {
            retire();
        }
    }

    for (int k = 1; k <= maxit; ++k) {
        const std::size_t t3 = idx(k), t3n = idx(k - 1), t3p = idx(k + 1), t3nn = idx(k - 2);
        M av;

        if (isprecond == 3) {
            av = ops.pre(3, ops.apply(v[t3]));
        } else if (isprecond == 2) {
            av = ops.pre(1, ops.apply(ops.pre(2, v[t3])));
        } else if (isprecond == 1) {
            av = ops.pre(1, ops.apply(v[t3]));
        } else {
            av = ops.apply(v[t3]);
        }

        // vt = A v - v(k-1) beta.', then the block Lanczos step
        {
            const Blk<T> nb = neg(tr(beta[t3]));
            ops.acc(av, {{&v[t3n], &nb}});
        }

        Blk<T> alpha;
        ops.lanczos_qr(v[t3], av, alpha, Q, R);    // eqs (41)-(43)
        v[t3p] = Q;
        beta[t3p] = R;
        omega[t3p] = diag_of(ops.colnorms(Q));     // eq (44)

        const Blk<T> tmp0 = mul(omega[t3n], tr(beta[t3]));
        const Blk<T> theta = mul(Qb[t3nn], tmp0);   // eq (45)
        const Blk<T> tmp1 = mul(Qd[t3nn], tmp0);
        const Blk<T> tmp2 = mul(omega[t3], alpha);
        Blk<T> eta = mul(Qa[t3n], tmp1);            // eq (46)
        Blk<T> zetat = mul(Qc[t3n], tmp1);          // eq (47)
        {
            const Blk<T> e2 = mul(Qb[t3n], tmp2), z2 = mul(Qd[t3n], tmp2);

            for (std::size_t q = 0; q < eta.a.size(); ++q) {
                eta.a[q] += e2.a[q];
                zetat.a[q] += z2.a[q];
            }
        }

        // eq (48): per group, the QR of [zetat; omega(k+1) beta(k+1)] (2w x w); a retired
        // group keeps identities (its vectors are zero)
        const Blk<T> ob = mul(omega[t3p], beta[t3p]);
        Blk<T> zinv(m, m);
        Qa[t3] = zmm;
        Qb[t3] = zmm;
        Qc[t3] = zmm;
        Qd[t3] = zmm;

        for (std::size_t g = 0; g < ng; ++g) {
            const std::size_t c0 = gbeg(g), w = gend(g) - c0;

            if (!live[g]) {
                for (std::size_t j = c0; j < c0 + w; ++j) {
                    Qa[t3](j, j) = Qd[t3](j, j) = zinv(j, j) = T(1);
                }

                continue;
            }

            Blk<T> stack(2 * w, w), QQ, RR;

            for (std::size_t j = 0; j < w; ++j) {
                for (std::size_t i = 0; i < w; ++i) {
                    stack(i, j) = zetat(c0 + i, c0 + j);
                    stack(i + w, j) = ob(c0 + i, c0 + j);
                }
            }

            householder_qr(stack, QQ, RR);
            QQ = ctr(QQ);
            Blk<T> zeta(w, w);

            for (std::size_t j = 0; j < w; ++j) {
                for (std::size_t i = 0; i < w; ++i) {
                    zeta(i, j) = RR(i, j);
                    Qa[t3](c0 + i, c0 + j) = QQ(i, j);
                    Qb[t3](c0 + i, c0 + j) = QQ(i, j + w);
                    Qc[t3](c0 + i, c0 + j) = QQ(i + w, j);
                    Qd[t3](c0 + i, c0 + j) = QQ(i + w, j + w);
                }
            }

            const Blk<T> zi = inv_safe(zeta);

            for (std::size_t j = 0; j < w; ++j) {
                for (std::size_t i = 0; i < w; ++i) {
                    zinv(c0 + i, c0 + j) = zi(i, j);
                }
            }
        }

        const Blk<T> tau = mul(Qa[t3], taot);      // eq (50)

        // a breakdown (an overflow or NaN in the recurrence) stops before it reaches x
        {
            bool fin = true;

            for (const Blk<T>* b : std::initializer_list<const Blk<T>*> {&tau, &zinv}) {
                for (const T& t : b->a) {
                    fin = fin && std::isfinite(std::abs(t));
                }
            }

            if (!fin) {
                if (ng > 1) {
                    res.flag = -1;      // the caller solves these columns one group at a time
                    return res;
                }

                res.resv.push_back(NAN);
                giter[0] = k;
                grel[0] = std::fabs(gq1[0]) / std::max(std::fabs(gq0[0]), 1e-300);

                if (gq1[0] >= 0 && gq1[0] < qtol * gq0[0]) {
                    gflag[0] = 0;
                }

                live[0] = 0;
                break;
            }
        }

        // eq (49): p(k) = (v(k) - p(k-1) eta - p(k-2) theta) / zeta
        {
            const Blk<T> ez = neg(mul(eta, zinv)), tz = neg(mul(theta, zinv));
            p[t3] = ops.comb({{&v[t3], &zinv}, {&p[t3n], &ez}, {&p[t3nn], &tz}});
        }

        ops.acc(x, {{&p[t3], &tau}});              // eq (51)
        taot = mul(Qc[t3], taot);                  // eq (52)
        std::vector<double> qc;

        if (quasires) {
            qc = blk_colnorms(taot);
        } else {
            // omegat = omegat Qc' + v(k+1) (Qd / omega(k+1))'; the residual is omegat * taot
            const Blk<T> qct = ctr(Qc[t3]), qdw = ctr(mul(Qd[t3], inv_diag(omega[t3p])));
            omegat = ops.comb({{&omegat, &qct}, {&v[t3p], &qdw}});
            qc = ops.colnorms_of(omegat, taot);
        }

        double qmax = 0;

        for (std::size_t g = 0; g < ng; ++g) {
            if (live[g]) {
                const double q = gmax(qc, g);
                qmax = std::isnan(q) || std::isnan(qmax) ? NAN : std::max(qmax, q);
            }
        }

        res.resv.push_back(qmax);
        bool retired = false, left = false;

        for (std::size_t g = 0; g < ng; ++g) {
            if (!live[g]) {
                continue;
            }

            const double Qres = gmax(qc, g);
            giter[g] = k;

            if (std::isnan(Qres)) {
                if (ng > 1) {
                    // a NaN in one group reaches the others through the block products:
                    // the caller solves these columns again, one group at a time
                    res.flag = -1;
                    return res;
                }

                // report the last good state
                grel[g] = std::fabs(gq1[g]) / std::max(std::fabs(gq0[g]), 1e-300);

                if (gq1[g] >= 0 && gq1[g] < qtol * gq0[g]) {
                    gflag[g] = 0;
                }

                live[g] = 0;
                continue;
            }

            grel[g] = std::fabs(Qres) / std::max(std::fabs(gq0[g]), 1e-300);
            const double big = std::max(std::fabs(Qres), std::fabs(gq1[g]));

            // (one rounding unit of T)
            typedef typename real_of<T>::type R;
            const R bigr = static_cast<R>(big);

            if (k > 1 && std::fabs(Qres - gq1[g]) < static_cast<double>(std::nextafter(bigr, static_cast<R>(INFINITY)) - bigr)) {
                gflag[g] = 3;       // stagnated
                live[g] = 0;
                retired = true;
                continue;
            }

            gq1[g] = Qres;

            if (Qres < 1e-14 || grel[g] <= qtol) {
                gflag[g] = 0;
                live[g] = 0;
                retired = true;
                continue;
            }

            left = true;
        }

        if (!left) {
            break;
        }

        if (retired) {
            retire();
        }
    }

    summarize();

    if ((res.flag == 1 || res.flag == 3) && talk) {
        std::fprintf(stderr, "blqmr failed to converge within %d iterations,\nthe final %sresidual was %e\n", res.iter,
                     quasires ? "quasi-" : "", res.relres);
    }

    finish();

    // No deflation: a block that (nearly) lost rank can drive the quasi-residual down
    // while the true residual stays large; one extra product checks the final x (flag 4)
    bool check = false;

    for (std::size_t g = 0; g < ng; ++g) {
        check = check || (gflag[g] == 0 && giter[g] > 0);
    }

    if (rankcheck && check) {
        const std::vector<double> bn = ops.colnorms(B), rn = ops.colnorms(ops.minus(B, ops.apply(x)));

        for (std::size_t g = 0; g < ng; ++g) {
            const double tr0 = gmax(rn, g) / std::max(gmax(bn, g), 1e-300);

            if (gflag[g] == 0 && giter[g] > 0 && tr0 > std::max(10 * std::sqrt(qtol), 1e-5)) {
                gflag[g] = 4;
                grel[g] = tr0;

                if (talk) {
                    std::fprintf(stderr, "blqmr: the block lost rank at iteration %d; the true relative residual is %e\n",
                                 giter[g], tr0);
                }
            }
        }

        summarize();
    }

    if (res.flag == 0 && res.iter > 0 && talk) {
        std::fprintf(stderr, "blqmr converged at iteration %d with a relative %sresidual %e\n", res.iter,
                     quasires ? "quasi-" : "", res.relres);
    }

    return res;
}

/** @brief Check a preconditioner against n and classify it as blqmr.m does (isprecond) */
template<class T>
PrecondSetup<T> setup_precond(const Preconditioner<T>& p, std::size_t n) {
    PrecondSetup<T> s;
    s.p = &p;

    switch (p.kind) {
        case Preconditioner<T>::none:
            break;

        case Preconditioner<T>::diagonal:
            if (p.d1.size() != n || (!p.d2.empty() && p.d2.size() != n)) {
                throw std::invalid_argument("blit::blqmr: a diagonal preconditioner needs n entries");
            }

            s.isprecond = p.d2.empty() ? 1 : 2;
            break;

        case Preconditioner<T>::factors:
            if (p.M1.n != n || (p.M2.n && p.M2.n != n)) {
                throw std::invalid_argument("blit::blqmr: a preconditioner factor must be n x n");
            }

            s.k1 = tri_kind(p.M1);
            s.k2 = p.M2.n ? tri_kind(p.M2) : 0;

            if (!s.k1 || (p.M2.n && !s.k2)) {
                throw std::invalid_argument("blit::blqmr: a preconditioner factor must be triangular with a full diagonal");
            }

            s.isprecond = p.M2.n ? 2 : 1;
            break;

        case Preconditioner<T>::callback:
            if (!p.apply) {
                throw std::invalid_argument("blit::blqmr: the preconditioner callback is empty");
            }

            s.isprecond = 3;
            break;
    }

    return s;
}

/** @brief Solve one batch of columns on the host */
template<class T>
Result<T> host_solve(const Operator<T>& op, const PrecondSetup<T>& P, const Blk<T>& B, const Blk<T>& x0, bool x0_zero,
                     double tol, int maxit, bool quasires, bool rankcheck, bool talk) {
    HostOps<T> ops;
    ops.A = &op;
    ops.P = &P;
    ops.n = B.r;
    ops.m = B.c;
    return solve<T>(ops, B, x0, x0_zero, tol, maxit, P.isprecond, quasires, rankcheck, talk);
}

} // namespace detail

/*===========================================================================*/
/*  Preconditioner builders                                                  */
/*===========================================================================*/

/**
 * @brief Incomplete LU factorization without fill-in, ILU(0), of a square sparse matrix:
 * L (unit lower triangular, its unit diagonal stored) and U (upper triangular) with the
 * sparsity of A; throws std::runtime_error on a zero or missing pivot
 */
template<class T, class I>
std::pair<CsrMatrix<T>, CsrMatrix<T>> ilu0(const SparseMatrix<T, I>& A) {
    CsrMatrix<T> a = to_csr(A);
    const std::size_t n = a.n;

    // columns sorted within rows (to_csr of a CSC input already is)
    for (std::size_t r = 0; r < n; ++r) {
        std::vector<std::pair<std::int64_t, T>> row;

        for (std::int64_t q = a.ptr[r]; q < a.ptr[r + 1]; ++q) {
            row.emplace_back(a.idx[q], a.val[q]);
        }

        std::sort(row.begin(), row.end(), [](const std::pair<std::int64_t, T>& x, const std::pair<std::int64_t, T>& y) {
            return x.first < y.first;
        });

        for (std::size_t k = 0; k < row.size(); ++k) {
            a.idx[a.ptr[r] + k] = row[k].first;
            a.val[a.ptr[r] + k] = row[k].second;
        }
    }

    std::vector<std::int64_t> diag(n, -1), where(n, -1);

    for (std::size_t r = 0; r < n; ++r) {
        for (std::int64_t q = a.ptr[r]; q < a.ptr[r + 1]; ++q) {
            if (a.idx[q] == static_cast<std::int64_t>(r)) {
                diag[r] = q;
            }
        }

        if (diag[r] < 0) {
            throw std::runtime_error("blit::ilu0: a diagonal entry is missing");
        }
    }

    // the IKJ variant: row i is updated by the rows k < i in its pattern
    for (std::size_t i = 0; i < n; ++i) {
        for (std::int64_t q = a.ptr[i]; q < a.ptr[i + 1]; ++q) {
            where[a.idx[q]] = q;
        }

        for (std::int64_t q = a.ptr[i]; q < a.ptr[i + 1] && a.idx[q] < static_cast<std::int64_t>(i); ++q) {
            const std::int64_t k = a.idx[q];
            const T piv = a.val[diag[k]];

            if (piv == T(0)) {
                throw std::runtime_error("blit::ilu0: a zero pivot");
            }

            const T f = a.val[q] / piv;
            a.val[q] = f;

            for (std::int64_t s = diag[k] + 1; s < a.ptr[k + 1]; ++s) {
                const std::int64_t w = where[a.idx[s]];

                if (w >= 0) {
                    a.val[w] -= f * a.val[s];
                }
            }
        }

        for (std::int64_t q = a.ptr[i]; q < a.ptr[i + 1]; ++q) {
            where[a.idx[q]] = -1;
        }

        if (a.val[diag[i]] == T(0)) {
            throw std::runtime_error("blit::ilu0: a zero pivot");
        }
    }

    CsrMatrix<T> L, U;
    L.n = U.n = n;
    L.ptr.assign(n + 1, 0);
    U.ptr.assign(n + 1, 0);

    for (std::size_t r = 0; r < n; ++r) {
        for (std::int64_t q = a.ptr[r]; q < a.ptr[r + 1]; ++q) {
            if (a.idx[q] < static_cast<std::int64_t>(r)) {
                L.idx.push_back(a.idx[q]);
                L.val.push_back(a.val[q]);
            } else {
                U.idx.push_back(a.idx[q]);
                U.val.push_back(a.val[q]);
            }
        }

        L.idx.push_back(static_cast<std::int64_t>(r));
        L.val.push_back(T(1));
        L.ptr[r + 1] = static_cast<std::int64_t>(L.idx.size());
        U.ptr[r + 1] = static_cast<std::int64_t>(U.idx.size());
    }

    return {L, U};
}

/**
 * @brief Incomplete Cholesky factorization without fill-in in the bilinear form, for a
 * (complex) symmetric A: A ~ C C.' with C = L sqrt(D), L and D = diag(U) from ilu0(A)
 * (for a symmetric A, ILU(0) gives U = D L.'). Returns {C, C.'}, the factors of a
 * split preconditioner that keeps C^-1 A C^-.' symmetric, as the block QMR method
 * assumes; for a real SPD A this is the usual IC(0)
 */
template<class T, class I>
std::pair<CsrMatrix<T>, CsrMatrix<T>> ic0(const SparseMatrix<T, I>& A) {
    std::pair<CsrMatrix<T>, CsrMatrix<T>> lu = ilu0(A);
    CsrMatrix<T>& C = lu.first;
    const CsrMatrix<T>& U = lu.second;
    const std::size_t n = C.n;
    std::vector<T> sd(n);

    for (std::size_t r = 0; r < n; ++r) {
        sd[r] = std::sqrt(U.val[U.ptr[r]]);   // the diagonal entry leads its row of U
    }

    for (std::size_t r = 0; r < n; ++r) {
        for (std::int64_t q = C.ptr[r]; q < C.ptr[r + 1]; ++q) {
            C.val[q] *= sd[C.idx[q]];
        }
    }

    // C.' in compressed rows
    CsrMatrix<T> Ct;
    Ct.n = n;
    Ct.ptr.assign(n + 1, 0);
    Ct.idx.resize(C.nnz());
    Ct.val.resize(C.nnz());

    for (std::int64_t c : C.idx) {
        ++Ct.ptr[c + 1];
    }

    for (std::size_t r = 0; r < n; ++r) {
        Ct.ptr[r + 1] += Ct.ptr[r];
    }

    std::vector<std::int64_t> next(Ct.ptr.begin(), Ct.ptr.end() - 1);

    for (std::size_t r = 0; r < n; ++r) {
        for (std::int64_t q = C.ptr[r]; q < C.ptr[r + 1]; ++q) {
            const std::int64_t d = next[C.idx[q]]++;
            Ct.idx[d] = static_cast<std::int64_t>(r);
            Ct.val[d] = C.val[q];
        }
    }

    lu.second = std::move(Ct);
    return lu;
}

/**
 * @brief Automatic preconditioners: diag and ilu0 as opt.precond 'diag' and 'ilu' of
 * matlab/blqmr.m; ic0 a symmetric split incomplete Cholesky (see ic0())
 */
enum class PrecondType { none, diag, ilu0, ic0 };

/**
 * @brief Build a preconditioner as matlab/blqmr.m's create_preconditioner:
 * diag: split M1 = M2 = sqrt(diag(A)), entries below 1e-14 of the largest taken as 1;
 * ilu0: split M1 = L, M2 = U of ILU(0) for a real A (a complex A gets the diagonal
 * one, as in blqmr.m; call ilu0() directly to factor a complex A);
 * ic0: split M1 = C, M2 = C.' of ic0(), real or complex;
 * a failed factorization warns and falls back to the diagonal one
 */
template<class T, class I>
Preconditioner<T> make_preconditioner(const SparseMatrix<T, I>& A, PrecondType type) {
    auto diag_precond = [&]() {
        const CsrMatrix<T> a = to_csr(A);
        std::vector<T> d(a.n, T(0));
        double big = 0;

        for (std::size_t r = 0; r < a.n; ++r) {
            for (std::int64_t q = a.ptr[r]; q < a.ptr[r + 1]; ++q) {
                if (a.idx[q] == static_cast<std::int64_t>(r)) {
                    d[r] += a.val[q];
                }
            }

            big = std::max(big, static_cast<double>(std::abs(d[r])));
        }

        const double small = big * 1e-14 > 0 ? big * 1e-14 : 1e-14;

        for (T& t : d) {
            if (std::abs(t) < small) {
                t = T(1);
            }

            t = std::sqrt(t);   // a negative real diagonal entry gives NaN, as sqrt does in blqmr.m for a real d
        }

        return Preconditioner<T>::make_diagonal(d, d);
    };

    if (type == PrecondType::diag) {
        return diag_precond();
    }

    if (type == PrecondType::ilu0 || type == PrecondType::ic0) {
        if (type == PrecondType::ilu0 && detail::is_cplx<T>::value) {
            return diag_precond();
        }

        try {
            auto lu = type == PrecondType::ic0 ? ic0(A) : ilu0(A);
            return Preconditioner<T>::make_factors(std::move(lu.first), std::move(lu.second));
        } catch (const std::exception& e) {
            std::fprintf(stderr, "blit::blqmr warning: preconditioner creation failed: %s; falling back to diagonal\n", e.what());
            return diag_precond();
        }
    }

    return Preconditioner<T>();
}

} // namespace blit

namespace blit {
namespace detail {

/*===========================================================================*/
/*  The device-independent part of the GPU backends                          */
/*===========================================================================*/

/**
 * @brief Kernel sources shared by the GPU backends, in OpenCL C; the CUDA backend compiles
 * them with NVRTC after a prelude that maps the OpenCL built-ins (get_local_id, barrier,
 * __local, ...) onto CUDA's. The backend prepends T, MUL, CONJ, DIV, ZERO and MM (the block width)
 */
namespace kern {

/** @brief The Gram kernel of the GPU backends and its launch size (see DevOps::gram) */
struct GramPlan {
    std::size_t parts = 0, groups = 0;
    std::string src;
};

/**
 * @brief The products a Gram kernel forms, each m x m, stored one after another: x.' y,
 * x' x, y.' y, y' y, x' y, x.' x
 */
enum class Prod { xty, xhx, yty, yhy, xhy, xtx };

/** @brief The operand expressions of a product (u: the left, conjugated if needed; w: the right) */
inline void prod_terms(Prod p, const std::string& a, const std::string& b, std::string& u, std::string& w) {
    const std::string xa = "xs[r + " + a + " * CH]", ya = "ys[r + " + a + " * CH]";
    const std::string xb = "xs[r + " + b + " * CH]", yb = "ys[r + " + b + " * CH]";
    switch (p) {
        case Prod::xty: u = xa; w = yb; break;
        case Prod::xhx: u = "CONJ(" + xa + ")"; w = xb; break;
        case Prod::yty: u = ya; w = yb; break;
        case Prod::yhy: u = "CONJ(" + ya + ")"; w = yb; break;
        case Prod::xhy: u = "CONJ(" + xa + ")"; w = yb; break;
        case Prod::xtx: u = xa; w = xb; break;
    }
}

inline GramPlan gram_plan(std::size_t n, std::size_t m, std::size_t tsize, const std::vector<Prod>& prods, std::size_t ncg = 1) {
    const std::size_t H = prods.size(), mm = m * m, parts = H * mm, R = std::max<std::size_t>(1, 256 / parts);
    const std::size_t K = parts <= 256 ? 1 : 2;   // 1: items per entry; 2: entries (tiles) per item
    const std::size_t ch = std::min<std::size_t>(256, 32768 / (2 * m * tsize));
    // work groups per column group: enough for the device, fewer when many groups share a launch
    const std::size_t cap = std::max<std::size_t>(16, 896 / std::max<std::size_t>(ncg, 1));
    const std::size_t groups = std::min<std::size_t>(std::max<std::size_t>((n + ch - 1) / ch, 1), std::min<std::size_t>(cap, 224));
    bool bil = false;   // whether y is read

    for (Prod p : prods) {
        bil = bil || p == Prod::xty || p == Prod::yty || p == Prod::yhy || p == Prod::xhy;
    }

    // entry e of the K == 1 kernel: product e / (MM * MM), row a, column b
    std::string term;

    for (std::size_t h = H; h-- > 0;) {
        std::string u, w;
        prod_terms(prods[h], "a", "b", u, w);
        const std::string t = "MUL(" + u + ", " + w + ")";
        term = h + 1 == H ? t : "e < " + std::string(h ? std::to_string(h + 1) + " * " : "") + "MM * MM ? " + t + " : " + term;
    }

    // the operands of a tile item of product h (K == 2)
    std::string tile;

    for (std::size_t h = 0; h < H; ++h) {
        std::string u, w;
        prod_terms(prods[h], "a", "b", u, w);
        const std::string set = "u[i] = " + u + "; w[i] = " + w + ";";
        tile += H == 1 ? "        " + set + "\n" :
                "        " + std::string(h ? "else " : "") + (h + 1 < H ? "if (h == " + std::to_string(h) + ") " : "") + "{ " + set + " }\n";
    }

    const std::string load = std::string("  const ulong G = GR, gi = get_group_id(0) % GR;\n") +
                             "  for (ulong c0 = gi * CH; c0 < n; c0 += G * CH) {\n"
                             "    const int rows = (int)min((ulong)CH, n - c0);\n"
                             "    for (int q = lid; q < rows * MM; q += 256) {\n"
                             "      const int r = q % rows, c = q / rows;\n"
                             "      xs[r + c * CH] = X[c0 + r + c * n];\n" +
                             std::string(bil ? "      ys[r + c * CH] = Y[c0 + r + c * n];\n" : "") +
                             "    }\n"
                             "    barrier(CLK_LOCAL_MEM_FENCE);\n";
    std::string body = "#define CH " + std::to_string(ch) + "\n#define R " + std::to_string(R) +
                       "\n#define K " + std::to_string(K) + "\n#define PARTS " + std::to_string(parts) +
                       "\n#define GR " + std::to_string(groups) + "UL\n"
                       "__kernel __attribute__((reqd_work_group_size(256, 1, 1)))\n"
                       "void blit_k(const ulong n, const ulong off, __global const T* X, __global const T* Y, __global T* P,\n"
                       "            const ulong poff) {\n"
                       "  __local T xs[CH * MM], ys[CH * MM];\n"
                       "  const ulong cg = get_group_id(0) / GR;   // the column group (GR work groups each)\n"
                       "  X += (off + cg * MM) * n; Y += (off + cg * MM) * n; P += poff + cg * GR * PARTS;\n";

    if (K == 1) {
        body += "  __local T sh[256];\n"
                "  const int lid = get_local_id(0), e = lid / R, sub = lid % R;\n"
                "  const int a = e % MM, b = (e / MM) % MM;\n"
                "  T acc = ZERO;\n" + load +
                "    if (e < PARTS) {\n"
                "      for (int r = sub; r < rows; r += R) acc += " + term + ";\n"
                "    }\n"
                "    barrier(CLK_LOCAL_MEM_FENCE);\n"
                "  }\n"
                "  sh[lid] = acc;\n"
                "  barrier(CLK_LOCAL_MEM_FENCE);\n"
                "  if (sub == 0 && e < PARTS) {\n"
                "    T t = ZERO;\n"
                "    for (int k = 0; k < R; ++k) t += sh[lid + k];\n"
                "    P[gi * PARTS + e] = t;\n"
                "  }\n"
                "}\n";
    } else {
        // more entries than items: each item forms a TL x TL tile of one of the H result
        // matrices, reusing every value it loads TL times
        std::size_t tl = 1;

        while (H * ((m + tl - 1) / tl) * ((m + tl - 1) / tl) > 256) {
            ++tl;
        }

        const std::size_t nt = (m + tl - 1) / tl;
        body += "#define TL " + std::to_string(tl) + "\n#define NT " + std::to_string(nt) + "\n"
                "  const int lid = get_local_id(0), h = lid / (NT * NT), a0 = (lid % NT) * TL, b0 = ((lid / NT) % NT) * TL;\n"
                "  const bool live = lid < " + std::to_string(H) + " * NT * NT;\n"
                "  T acc[TL][TL];\n"
                "  for (int i = 0; i < TL; ++i) for (int j = 0; j < TL; ++j) acc[i][j] = ZERO;\n" + load +
                "    if (live) for (int r = 0; r < rows; ++r) {\n"
                "      T u[TL], w[TL];\n"
                "      for (int i = 0; i < TL; ++i) {\n"
                "        const int a = a0 + i < MM ? a0 + i : MM - 1, b = b0 + i < MM ? b0 + i : MM - 1;\n" + tile +
                "      }\n"
                "      for (int i = 0; i < TL; ++i) for (int j = 0; j < TL; ++j) acc[i][j] += MUL(u[i], w[j]);\n"
                "    }\n"
                "    barrier(CLK_LOCAL_MEM_FENCE);\n"
                "  }\n"
                "  if (live) for (int i = 0; i < TL; ++i) for (int j = 0; j < TL; ++j) {\n"
                "    const int a = a0 + i, b = b0 + j;\n"
                "    if (a < MM && b < MM) P[gi * PARTS + h * MM * MM + a + b * MM] = acc[i][j];\n"
                "  }\n"
                "}\n";
    }

    GramPlan gp;
    gp.parts = parts;
    gp.groups = groups;
    gp.src = body;
    return gp;
}

/** @brief x.' y (bil) or x' x, and with herm x' x after it */
inline GramPlan gram_plan(std::size_t n, std::size_t m, std::size_t tsize, bool bil, bool herm) {
    std::vector<Prod> p(1, bil ? Prod::xty : Prod::xhx);

    if (herm) {
        p.push_back(Prod::xhx);
    }

    return gram_plan(n, m, tsize, p);
}

/**
 * @brief The second stage of the Gram product: S[e] = sum over the work groups of P[q * parts + e],
 * one work item per entry (of each of ncg column groups, one after another), added in work-group order (the same order as a host sum, so the
 * result does not depend on where it is added); only the parts sums then leave the device
 */
inline std::string gram_reduce_src(std::size_t groups, std::size_t parts, std::size_t ncg = 1) {
    const std::string G = std::to_string(groups) + "UL", Pn = std::to_string(parts) + "UL";
    return "__kernel void blit_k(__global const T* P, __global T* S, const ulong poff, const ulong soff) {\n"
           "  const ulong g = get_global_id(0), e = g % " + Pn + ";\n"
           "  if (g >= " + std::to_string(ncg * parts) + "UL) return;\n"
           "  P += poff + (g / " + Pn + ") * " + G + " * " + Pn + "; S += soff;\n"
           "  T s = ZERO;\n"
           "  for (ulong q = 0; q < " + G + "; ++q) s += P[q * " + Pn + " + e];\n"
           "  S[g] = s;\n"
           "}\n";
}

/** @brief Xt (n x MM, row-major) = X (n x MM, column-major), one work item per entry */
inline std::string transpose_src() {
    return "__kernel void blit_k(__global const T* X, __global T* Xt, const ulong n) {\n"
           "  const ulong g = get_global_id(0); if (g >= n * MM) return;\n"
           "  const ulong i = g / MM, c = g % MM;\n"
           "  Xt[g] = X[i + c * n];\n}\n";
}

/** @brief The items per row of the sparse product: the largest power of two up to the mean row length, at most 32 */
inline std::size_t spmm_lanes(std::size_t nnz, std::size_t rows) {
    const std::size_t avg = rows ? (nnz + rows - 1) / rows : 1;
    std::size_t L = 1;

    while (L < 32 && 2 * L <= avg) {
        L *= 2;
    }

    return L;
}

/**
 * @brief Y (column-major) = A X for compressed rows A and a row-major X (transpose_src), 256
 * items per group: L items share a row (coalesced loads of its values and column indices)
 * and each accumulates a chunk of CB columns, so A is read once per chunk rather than once
 * per column; the L partial sums are added in local memory
 */
inline std::string spmm_src(std::size_t L, std::size_t m, std::size_t tsize, bool i32) {
    const std::size_t CB = std::min<std::size_t>(m, 32768 / (256 * tsize));
    const std::string I = i32 ? "uint" : "ulong";
    return "#define L " + std::to_string(L) + "\n#define CB " + std::to_string(CB) + "\n"
           "__kernel __attribute__((reqd_work_group_size(256, 1, 1)))\n"
           "void blit_k(__global const " + I + "* ptr, __global const " + I + "* idx, __global const T* val,\n"
           "    __global const T* X, __global T* Y, const ulong rows) {\n"
           "  __local T part[256 * CB];\n"
           "  const uint lid = get_local_id(0), lane = lid % L, slot = lid / L;\n"
           "  for (ulong r0 = get_group_id(0) * (256 / L); r0 < rows; r0 += get_num_groups(0) * (256 / L)) {\n"
           "    const ulong r = r0 + slot;\n"
           "    const bool live = r < rows;\n"
           "    const ulong q0 = live ? (ulong)ptr[r] : 0, q1 = live ? (ulong)ptr[r + 1] : 0;\n"
           "    for (int c0 = 0; c0 < MM; c0 += CB) {\n"
           "      T acc[CB];\n"
           "      for (int c = 0; c < CB; ++c) acc[c] = ZERO;\n"
           "      for (ulong q = q0 + lane; q < q1; q += L) {\n"
           "        const T v = val[q];\n"
           "        __global const T* xj = X + (ulong)idx[q] * MM + c0;\n"
           "        for (int c = 0; c < CB; ++c) if (c0 + c < MM) acc[c] += MUL(v, xj[c]);\n"
           "      }\n"
           "      for (int c = 0; c < CB; ++c) part[c * 256 + lid] = acc[c];\n"
           "      barrier(CLK_LOCAL_MEM_FENCE);\n"
           "      for (uint w = L / 2; w > 0; w >>= 1) {\n"
           "        if (lane < w) for (int c = 0; c < CB; ++c) part[c * 256 + lid] += part[c * 256 + lid + w];\n"
           "        barrier(CLK_LOCAL_MEM_FENCE);\n"
           "      }\n"
           "      if (live && lane == 0) for (int c = 0; c < CB; ++c) if (c0 + c < MM) Y[r + (ulong)(c0 + c) * rows] = part[c * 256 + lid];\n"
           "      barrier(CLK_LOCAL_MEM_FENCE);\n"
           "    }\n"
           "  }\n"
           "}\n";
}

/**
 * @brief y = [y +] sum of x_t s_t (K terms, the m x m s_t one after another in S), one work
 * item per row. With column groups of width gw (block-diagonal s_t) a column takes terms
 * from its own group only; one group at a time, so a result may overwrite an input, and
 * fixed gw-long loops keep the group's results in registers
 */
inline std::string comb_src(std::size_t K, std::size_t gw, bool accumulate) {
    std::string body = "#define GW " + std::to_string(gw) + "\n__kernel void blit_k(const ulong n, __global const T* S, __global T* Y";

    for (std::size_t t = 0; t < K; ++t) {
        body += ", __global const T* X" + std::to_string(t);
    }

    body += ") {\n  const ulong i = get_global_id(0); if (i >= n) return;\n"
            "  for (int g0 = 0; g0 < MM; g0 += GW) {\n    T o[GW];\n"
            "    for (int c = 0; c < GW; ++c) o[c] = " +
            std::string(accumulate ? "g0 + c < MM ? Y[i + (ulong)(g0 + c) * n] : ZERO" : "ZERO") + ";\n";

    for (std::size_t t = 0; t < K; ++t) {
        body += "    for (int j = 0; j < GW; ++j) if (g0 + j < MM) { const T x = X" + std::to_string(t) + "[i + (ulong)(g0 + j) * n];\n"
                "      for (int c = 0; c < GW; ++c) o[c] += MUL(x, S[" + std::to_string(t) +
                " * MM * MM + g0 + j + min(g0 + c, MM - 1) * MM]); }\n";
    }

    return body + "    for (int c = 0; c < GW; ++c) if (g0 + c < MM) Y[i + (ulong)(g0 + c) * n] = o[c];\n  }\n}\n";
}

} // namespace kern

/**
 * @brief Block operations shared by the GPU backends (OpenCL: DevOps, CUDA: CudaOps), written
 * over the backend's primitives (CRTP): D supplies fresh(), upload(), download(), apply(),
 * pre(), comb_into(), gram(), herm_in_gram(m), and the members P, m, launches, syncs,
 * host_qr, qnorm and qnorm_of; M is the backend's n x m device block (with a buf member)
 */
template<class D, class T, class M>
struct GpuOpsBase {
    D& self() {
        return static_cast<D&>(*this);
    }

    Result<T> run(const Blk<T>& B, const Blk<T>& x0, bool x0_zero, double tol, int maxit, bool quasires, bool rankcheck,
                  bool talk, std::size_t gw = 0) {
        self().m = B.c;
        self().gw = gw;
        self().launches = self().syncs = self().host_qr = 0;
        self().qnorm_of.reset();
        Result<T> r = solve<T>(self(), B, x0, x0_zero, tol, maxit, self().P.isprecond, quasires, rankcheck, talk);
        r.device = true;
        r.launches = self().launches;
        r.syncs = self().syncs;
        r.host_qr = self().host_qr;
        return r;
    }

    void acc(M& y, std::initializer_list<std::pair<const M*, const Blk<T>*>> terms) {
        self().comb_into(y, true, terms);
    }

    M comb(std::initializer_list<std::pair<const M*, const Blk<T>*>> terms) {
        M y = self().fresh();
        self().comb_into(y, false, terms);
        return y;
    }

    M minus(const M& x, const M& y) {
        const Blk<T> I = Blk<T>::eye(self().m), nI = neg(I);
        return comb({{&x, &I}, {&y, &nI}});
    }

    Blk<T> tdot(const M& x, const M& y) {
        return self().gram(x, y, true);
    }

    std::vector<double> colnorms(const M& x) {
        if (x.buf == self().qnorm_of) {
            return self().qnorm;           // computed with the quasi-QR that made x
        }

        const Blk<T> h = self().gram(x, x, false);
        std::vector<double> o(self().m);

        for (std::size_t j = 0; j < self().m; ++j) {
            o[j] = std::isnan(std::real(h(j, j))) ? NAN : std::sqrt(std::max(0.0, static_cast<double>(std::real(h(j, j)))));
        }

        return o;
    }

    /** @brief The column norms of x s, from the Hermitian Gram matrix of x */
    std::vector<double> colnorms_of(const M& x, const Blk<T>& s) {
        const Blk<T> h = self().gram(x, x, false);
        const Blk<T> hs = mul(h, s);
        std::vector<double> o(s.c);

        for (std::size_t j = 0; j < s.c; ++j) {
            T t(0);

            for (std::size_t i = 0; i < self().m; ++i) {
                t += conj_of(s(i, j)) * hs(i, j);
            }

            const double v = std::real(t);
            o[j] = std::isnan(v) ? NAN : std::sqrt(std::max(0.0, v));
        }

        return o;
    }

    /**
     * @brief From the quasi Gram matrix G = a.' a: R (upper, G = R.' R) and W with a W = q;
     * a column whose quasi-norm is below 1e-14 gets q = 0, as in qqr(). False when a live
     * column lost more than 8 digits to cancellation (or became NaN): the block is too
     * close to rank-deficient for Cholesky QR
     */
    static bool quasi_chol(const Blk<T>& G, std::size_t m, Blk<T>& R, Blk<T>& W, std::vector<bool>& dead) {
        R = Blk<T>(m, m);
        W = Blk<T>(m, m);
        dead.assign(m, false);
        bool ok = true;

        for (std::size_t k = 0; k < m; ++k) {
            T s = G(k, k);

            for (std::size_t i = 0; i < k; ++i) {
                s -= R(i, k) * R(i, k);
            }

            const T rk = std::sqrt(s);
            R(k, k) = rk;
            dead[k] = !(std::abs(rk) > tiny_of<T>());

            // (a column that is zero to begin with is the only vanishing one trusted here)
            if (std::isnan(std::abs(rk)) || (std::abs(G(k, k)) > 1e-28 && std::abs(s) < chol_loss_of<T>() * std::abs(G(k, k)))) {
                ok = false;
            }

            if (!dead[k]) {
                for (std::size_t j = k + 1; j < m; ++j) {
                    T t = G(k, j);

                    for (std::size_t i = 0; i < k; ++i) {
                        t -= R(i, k) * R(i, j);
                    }

                    R(k, j) = t / rk;
                }
            }
        }

        // q_j = (a_j - sum_{i<j} q_i r_ij) / r_jj, so W = R^-1 over the live columns
        for (std::size_t j = 0; j < m; ++j) {
            if (dead[j]) {
                continue;
            }

            W(j, j) = T(1);

            for (std::size_t i = 0; i < j; ++i) {
                if (dead[i] || R(i, j) == T(0)) {
                    continue;
                }

                for (std::size_t r = 0; r < m; ++r) {
                    W(r, j) -= W(r, i) * R(i, j);
                }
            }

            for (std::size_t r = 0; r < m; ++r) {
                W(r, j) /= R(j, j);
            }
        }

        return ok;
    }

    /** @brief The quasi-QR by CholeskyQR2 in the bilinear form, or on the host when ill-conditioned */
    void qqr(const M& a, M& q, Blk<T>& r) {
        qqr_from(a, self().gram(a, a, true), q, r, nullptr);
    }

    /**
     * @brief One block Lanczos step and its quasi-QR: alpha = v.' av, av -= v alpha, then
     * av = q r (eqs 41-43). One reduction gives alpha and the first Cholesky QR pass's
     * Gram matrix, (av - v alpha).' (av - v alpha) = av.' av - 2 alpha.' alpha +
     * alpha.' (v.' v) alpha; the second pass then restores what the subtraction
     * cancelled. Columns in groups of one need no second pass unless the subtraction
     * cancelled more than a few digits; their v.' v is then formed too, so that an error
     * in v's normalization does not carry over to the next step (with a second pass,
     * v.' v = I to rounding)
     */
    void lanczos_qr(const M& v, M& av, Blk<T>& alpha, M& q, Blk<T>& r) {
        const std::size_t m = self().m, w = self().gw && self().gw < m ? self().gw : m;
        const bool one = w == 1, cx = is_cplx<T>::value;
        std::vector<kern::Prod> p = {kern::Prod::xty, kern::Prod::yty};
        Blk<T> AA, VT, YH, VH, VV;
        std::vector<Blk<T>*> out = {&alpha, &AA};

        if (one) {
            p.push_back(kern::Prod::xtx);
            out.push_back(&VT);
        }

        if (one && cx) {
            // for the column norms of av - v alpha (eq. 44)
            p.insert(p.end(), {kern::Prod::yhy, kern::Prod::xhy, kern::Prod::xhx});
            out.insert(out.end(), {&YH, &VH, &VV});
        }

        self().gram_multi(v, av, p, out);
        {
            const Blk<T> na = neg(alpha);
            acc(av, {{&v, &na}});
        }
        const Blk<T> at = tr(alpha), aa = mul(at, alpha), ava = one ? mul(at, mul(VT, alpha)) : aa;
        Blk<T> G = AA;

        for (std::size_t i = 0; i < G.a.size(); ++i) {
            G.a[i] = (AA.a[i] - aa.a[i]) - (aa.a[i] - ava.a[i]);
        }

        if (!one) {
            qqr_from(av, G, q, r, nullptr);
            return;
        }

        // the squared norms of the columns of av, and the digits the subtraction cancelled
        std::vector<double> hn(m);
        bool keep = true;

        for (std::size_t k = 0; k < m; ++k) {
            const double g = std::abs(G(k, k));
            double h = static_cast<double>(std::real(G(k, k))), full = std::abs(AA(k, k));

            if (cx) {
                const T a = alpha(k, k);
                h = static_cast<double>(std::real(YH(k, k)) - 2 * std::real(conj_of(a) * VH(k, k)) + mag2(a) * std::real(VV(k, k)));
                full = static_cast<double>(std::real(YH(k, k)));
            }

            hn[k] = std::max(0.0, h);

            if (full > 0 && !(full <= one_pass_loss() * g)) {
                keep = false;
            }
        }

        qqr_from(av, G, q, r, keep ? &hn : nullptr);
    }

    /** @brief The largest loss (|a|^2 / |a.' a|) at which a one-column group keeps its first pass */
    static double one_pass_loss() {
        return sizeof(typename real_of<T>::type) == 4 ? 10.0 : 1e3;
    }

    /**
     * @brief The quasi-QR of a from its quasi Gram matrix G (CholeskyQR2); with hn (the squared
     * column norms of a; groups of one column only) the first pass is the result
     */
    void qqr_from(const M& a, const Blk<T>& G, M& q, Blk<T>& r, const std::vector<double>* hn) {
        Blk<T> R1, W1, R2, W2;
        std::vector<bool> d1, d2;
        auto on_host = [&]() {
            Blk<T> qh;
            detail::qqr_groups(self().download(a), qh, r, self().gw);
            q = self().upload(qh);
            ++self().host_qr;
        };

        if (!quasi_chol(G, self().m, R1, W1, d1)) {
            on_host();
            return;
        }

        const M q1 = comb({{&a, &W1}});

        if (hn) {
            q = q1;
            r = R1;
            self().qnorm.assign(self().m, 0.0);

            for (std::size_t k = 0; k < self().m; ++k) {
                if (!d1[k]) {
                    self().qnorm[k] = std::sqrt((*hn)[k]) / std::abs(R1(k, k));
                }
            }

            self().qnorm_of = q.buf;
            return;
        }

        const bool both = D::herm_in_gram(self().gw && self().gw < self().m ? self().gw : self().m);
        Blk<T> H;
        const Blk<T> G2 = self().gram(q1, q1, true, both ? &H : nullptr);

        // the first pass is good enough when q1 is nearly orthonormal in the bilinear form
        // (the second pass then gives full accuracy); otherwise the host's Gram-Schmidt
        double dev = 0;

        for (std::size_t j = 0; j < self().m; ++j) {
            for (std::size_t i = 0; i < self().m; ++i) {
                if (!d1[i] && !d1[j]) {
                    dev = std::max(dev, static_cast<double>(std::abs(G2(i, j) - (i == j ? T(1) : T(0)))));
                }
            }
        }

        if (!(dev < 100 * chol_loss_of<T>()) || !quasi_chol(G2, self().m, R2, W2, d2)) {
            on_host();
            return;
        }

        for (std::size_t k = 0; k < self().m; ++k) {
            if (d1[k] || d2[k]) {
                // a vanished column: q_k = 0 and R keeps the first pass's diagonal, as qqr() does
                for (std::size_t j = 0; j < self().m; ++j) {
                    R2(k, j) = T(0);
                    R2(j, k) = T(0);
                    W2(j, k) = T(0);
                }

                R2(k, k) = T(1);
            }
        }

        q = comb({{&q1, &W2}});
        r = mul(R2, R1);

        if (both) {
            // |q_k|^2 = w_k' (q1' q1) w_k, w_k the k-th column of W2
            const Blk<T> hw = mul(H, W2);
            self().qnorm.assign(self().m, 0.0);

            for (std::size_t k = 0; k < self().m; ++k) {
                T t(0);

                for (std::size_t i = 0; i < self().m; ++i) {
                    t += conj_of(W2(i, k)) * hw(i, k);
                }

                self().qnorm[k] = std::sqrt(std::max(0.0, static_cast<double>(std::real(t))));
            }

            self().qnorm_of = q.buf;
        }
    }
};

} // namespace detail
} // namespace blit

/*===========================================================================*/
/*  The OpenCL device backend (optional)                                     */
/*===========================================================================*/

#define BLIT_BLQMR_CORE_DEFINED

#ifdef BLIT_OPENCL
    #include "blit_blqmr_ocl.hpp"
#endif

#ifdef BLIT_CUDA
    #include "blit_blqmr_cuda.hpp"
#endif

namespace blit {
namespace detail {

/** @brief A GPU backend behind one interface (the driver picks OpenCL or CUDA at run time) */
template<class T>
struct DeviceSolver {
    virtual ~DeviceSolver() {}
    virtual Result<T> run(const Blk<T>& B, const Blk<T>& x0, bool x0_zero, double tol, int maxit, bool quasires, bool rankcheck,
                          bool talk, std::size_t gw) = 0;
    virtual std::size_t max_cols() const = 0;
};

template<class T, class Ops>
struct DeviceSolverOf : DeviceSolver<T> {
    Ops ops;
    DeviceSolverOf(const Operator<T>& op, const PrecondSetup<T>& P, int device) : ops(op, P, device) {}
    Result<T> run(const Blk<T>& B, const Blk<T>& x0, bool x0_zero, double tol, int maxit, bool quasires, bool rankcheck,
                  bool talk, std::size_t gw) override {
        return ops.run(B, x0, x0_zero, tol, maxit, quasires, rankcheck, talk, gw);
    }
    std::size_t max_cols() const override {
        return Ops::max_cols;
    }
};

/** @brief The GPU backend for opt (nullptr, with a warning, when none is usable) */
template<class T>
std::unique_ptr<DeviceSolver<T>> make_device(const Operator<T>& op, const PrecondSetup<T>& P, const Options<T>& opt) {
    std::string why;
#ifdef BLIT_CUDA

    if (opt.gpuapi == 0 || opt.gpuapi == 2) {
        try {
            if (cuda::Context::get(opt.device).ok()) {
                return std::unique_ptr<DeviceSolver<T>>(new DeviceSolverOf<T, CudaOps<T>>(op, P, opt.device));
            }

            why = cuda::Context::get(opt.device).why();
        } catch (const std::exception& e) {
            why = std::string("CUDA setup failed (") + e.what() + ")";
        }
    }

#endif
#ifdef BLIT_OPENCL

    if (opt.gpuapi == 0 || opt.gpuapi == 1) {
        try {
            if (ocl::Context::get(opt.device).ok()) {
                return std::unique_ptr<DeviceSolver<T>>(new DeviceSolverOf<T, DevOps<T>>(op, P, opt.device));
            }

            why = ocl::Context::get(opt.device).why();
        } catch (const std::exception& e) {
            why = std::string("OpenCL setup failed (") + e.what() + ")";
        }
    }

#endif

    if (why.empty()) {
        why = "built without the requested GPU API (BLIT_OPENCL, BLIT_CUDA)";
    }

    std::fprintf(stderr, "blit::blqmr warning: %s; solving on the host\n", why.c_str());
    return nullptr;
}

} // namespace detail
} // namespace blit

namespace blit {

namespace detail {

/**
 * @brief Solve in batches with a prepared preconditioner, on dev (made for op and P) or on the
 * host when dev is null; dev is dropped on a device error
 */
template<class T>
Result<T> drive_core(const Operator<T>& op, const PrecondSetup<T>& P, std::unique_ptr<DeviceSolver<T>>& dev, const T* B,
                     std::size_t nrhs, const Options<T>& opt, const T* x0) {
    const std::size_t n = op.n;
    Result<T> out;
    out.flag = 0;
    out.relres = 0;
    out.x.assign(n * nrhs, T(0));

    if (nrhs == 0 || n == 0) {
        out.relres = 0;
        return out;
    }

    if (!B) {
        throw std::invalid_argument("blit::blqmr: B is null");
    }

    const int maxit = opt.maxit < 0 ? static_cast<int>(std::min<std::size_t>(n, 20)) : opt.maxit;
    std::size_t bs = opt.blocksize ? opt.blocksize : nrhs;
    bool device = dev != nullptr;

    if (device && bs > dev->max_cols()) {
        bs = dev->max_cols();       // the widest block of one device solve (64 with OpenCL)
    }

    // on a device, the batches run side by side as column groups of one solve (up to the
    // widest device block at a time), sharing each product with A
    const bool together = device && opt.together && bs < nrhs;
    const std::size_t step = together ? std::max(bs, (dev->max_cols() / bs) * bs) : bs;
    out.device = device;
    const bool whole = step >= nrhs;

    // solve columns c0 .. c1 - 1 in groups of gw (0: one block); false on a breakdown of grouped columns
    auto run = [&](std::size_t c0, std::size_t c1, std::size_t gw) {
        const std::size_t m = c1 - c0;
        Blk<T> Bb(n, m), x0b(n, m);
        std::copy(B + c0 * n, B + c1 * n, Bb.a.begin());
        bool x0_zero = true;

        if (x0) {
            std::copy(x0 + c0 * n, x0 + c1 * n, x0b.a.begin());
            x0_zero = std::all_of(x0b.a.begin(), x0b.a.end(), [](const T & t) {
                return t == T(0);
            });

            if (P.isprecond == 2 && !x0_zero) {
                // the split iteration works on y = M2 x
                Blk<T> y(n, m);
                P.mul2(x0b.a.data(), y.a.data(), n, m);
                x0b = y;
            }
        }

        const bool talk = opt.verbose && whole;
        Result<T> r;
        bool done = false;

        if (device) {
            try {
                r = dev->run(Bb, x0b, x0_zero, opt.tol, maxit, !opt.residual, opt.rankcheck, talk, gw);
                done = true;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "blit::blqmr warning: GPU error (%s); solving on the host\n", e.what());
                device = false;
                out.device = false;
                dev.reset();
            }
        }

        if (!done) {
            if (gw && gw < m) {
                return false;       // on the host, one batch after another
            }

            r = host_solve(op, P, Bb, x0b, x0_zero, opt.tol, maxit, !opt.residual, opt.rankcheck, talk);
        }

        if (r.flag < 0) {
            return false;
        }

        std::copy(r.x.begin(), r.x.end(), out.x.begin() + c0 * n);
        out.flag = std::max(out.flag, r.flag);
        out.relres = std::max(out.relres, r.relres);
        out.iter = std::max(out.iter, r.iter);
        out.launches += r.launches;
        out.syncs += r.syncs;
        out.host_qr += r.host_qr;

        if (whole) {
            out.resv = r.resv;
        }

        return true;
    };

    for (std::size_t c0 = 0; c0 < nrhs; c0 += step) {
        const std::size_t c1 = std::min(nrhs, c0 + step);

        if (!run(c0, c1, together ? bs : 0)) {
            // a breakdown in one group (or no device any more): these batches one at a time
            for (std::size_t b0 = c0; b0 < c1; b0 += bs) {
                run(b0, std::min(c1, b0 + bs), 0);
            }
        }
    }

    return out;
}

/** @brief A single-precision copy of a compressed-row matrix */
template<class S, class T>
CsrMatrix<S> csr_single(const CsrMatrix<T>& A) {
    CsrMatrix<S> c;
    c.n = A.n;
    c.ptr = A.ptr;
    c.idx = A.idx;
    c.val.assign(A.val.begin(), A.val.end());
    return c;
}

/** @brief A single-precision copy of a preconditioner (a callback runs in T on converted blocks) */
template<class S, class T>
Preconditioner<S> precond_single(const Preconditioner<T>& p) {
    Preconditioner<S> q;
    q.kind = static_cast<typename Preconditioner<S>::Kind>(p.kind);
    q.d1.assign(p.d1.begin(), p.d1.end());
    q.d2.assign(p.d2.begin(), p.d2.end());

    if (p.M1.n) {
        q.M1 = csr_single<S>(p.M1);
    }

    if (p.M2.n) {
        q.M2 = csr_single<S>(p.M2);
    }

    if (p.kind == Preconditioner<T>::callback) {
        const auto f = p.apply;
        q.apply = [f](const S * X, S * Y, std::size_t n, std::size_t m) {
            std::vector<T> x(X, X + n * m), y(n * m);
            f(x.data(), y.data(), n, m);
            std::copy(y.begin(), y.end(), Y);
        };
    }

    return q;
}

/**
 * @brief Options::mixed: single-precision block QMR solves of the residual equation
 * A d = B - A x, with x and the residual in T (iterative refinement)
 */
template<class T>
Result<T> drive_mixed(const Operator<T>& op, const T* B, std::size_t nrhs, const Options<T>& opt, const T* x0) {
    typedef typename single_of<T>::type S;
    const std::size_t n = op.n;
    Result<T> out;
    out.x.assign(n * nrhs, T(0));
    out.flag = 0;
    out.relres = 0;

    // the single-precision system and preconditioner (kept for every step, with its device)
    CsrMatrix<S> spf;
    std::vector<S> denf;
    Operator<S> opf;
    opf.n = n;

    if (op.sp) {
        spf = csr_single<S>(*op.sp);
        opf.sp = &spf;
    } else {
        denf.assign(op.dense, op.dense + n * n);
        opf.dense = denf.data();
    }

    Options<S> fo;
    const double inner = opt.mixed_tol > 0 ? opt.mixed_tol : std::max(opt.tol, 1e-4);
    fo.maxit = opt.maxit;
    fo.precond = precond_single<S>(opt.precond);
    fo.residual = opt.residual;
    fo.verbose = false;
    fo.blocksize = opt.blocksize;
    fo.together = opt.together;
    fo.rankcheck = false;       // the refinement checks the true residual
    fo.gpu = opt.gpu;
    fo.gpuapi = opt.gpuapi;
    fo.device = opt.device;
    const PrecondSetup<S> Pf = setup_precond(fo.precond, n);
    std::unique_ptr<DeviceSolver<S>> dev;

    if (fo.gpu) {
        dev = make_device(opf, Pf, fo);
    }

    out.device = dev != nullptr;

    if (x0) {
        std::copy(x0, x0 + n * nrhs, out.x.begin());
    }

    auto colnorm = [n](const T* v) {
        double t = 0;

        for (std::size_t i = 0; i < n; ++i) {
            t += mag2(v[i]);
        }

        return std::sqrt(t);
    };
    std::vector<double> bn(nrhs), rel(nrhs), last(nrhs, INFINITY);
    std::vector<int> cflag(nrhs, 1);
    std::vector<T> r(n * nrhs);

    for (std::size_t j = 0; j < nrhs; ++j) {
        bn[j] = colnorm(B + j * n);
    }

    for (int step = 0;; ++step) {
        // r = B - A x in T
        if (step == 0 && !x0) {
            std::copy(B, B + n * nrhs, r.begin());
        } else {
            op.apply(out.x.data(), r.data(), nrhs);

            for (std::size_t i = 0; i < n * nrhs; ++i) {
                r[i] = B[i] - r[i];
            }
        }

        std::vector<std::size_t> act;

        for (std::size_t j = 0; j < nrhs; ++j) {
            if (cflag[j] != 1) {
                continue;
            }

            const double rn = colnorm(&r[j * n]);
            rel[j] = bn[j] > 0 ? rn / bn[j] : 0;

            if (!(rel[j] > opt.tol)) {
                cflag[j] = std::isnan(rel[j]) ? 2 : 0;
            } else if (step >= opt.mixed_steps) {
                cflag[j] = 1;
            } else if (rel[j] > 0.5 * last[j]) {
                cflag[j] = 3;   // stagnated: a step gained less than a factor of 2
            } else {
                act.push_back(j);
            }

            last[j] = rel[j];
        }

        if (act.empty() || step >= opt.mixed_steps) {
            break;
        }

        // this step's tolerance: no tighter than the most demanding column needs (half of
        // tol / its residual), and no tighter than inner
        double need = 0.5;

        for (std::size_t j : act) {
            need = std::min(need, 0.5 * opt.tol / rel[j]);
        }

        fo.tol = std::max(inner, need);

        // the active residuals, each scaled to unit norm, in single precision
        std::vector<S> rs(n * act.size());

        for (std::size_t k = 0; k < act.size(); ++k) {
            const T* rc = &r[act[k] * n];
            const double sc = 1 / (rel[act[k]] * bn[act[k]]);

            for (std::size_t i = 0; i < n; ++i) {
                rs[k * n + i] = static_cast<S>(rc[i] * static_cast<typename real_of<T>::type>(sc));
            }
        }

        const Result<S> d = drive_core(opf, Pf, dev, rs.data(), act.size(), fo, static_cast<const S*>(nullptr));

        if (!dev) {
            out.device = false;
        }

        ++out.refine;
        out.iter += d.iter;
        out.launches += d.launches;
        out.syncs += d.syncs;
        out.host_qr += d.host_qr;

        if (d.flag == 2) {
            out.flag = 2;
            out.relres = 1;
            return out;
        }

        for (std::size_t k = 0; k < act.size(); ++k) {
            const typename real_of<T>::type sc = static_cast<typename real_of<T>::type>(rel[act[k]] * bn[act[k]]);
            T* xc = &out.x[act[k] * n];
            const S* dc = &d.x[k * n];

            for (std::size_t i = 0; i < n; ++i) {
                xc[i] += T(dc[i]) * sc;
            }
        }
    }

    // columns where single precision stalled (a breakdown, or a residual below its reach):
    // finish them in T from the current x
    std::vector<std::size_t> rest;
    double worst = 0;

    for (std::size_t j = 0; j < nrhs; ++j) {
        if (cflag[j] == 3 || cflag[j] == 1) {
            rest.push_back(j);
            worst = std::max(worst, rel[j]);
        }
    }

    if (!rest.empty() && worst > 0) {
        // the correction equation A d = r / |r| in T (r is the residual of the current x), as
        // the single-precision steps solve it: its tolerance is relative to that residual
        dev.reset();
        std::vector<T> rr(n * rest.size()), ax(n * rest.size());

        for (std::size_t k = 0; k < rest.size(); ++k) {
            const typename real_of<T>::type sc = static_cast<typename real_of<T>::type>(1 / (rel[rest[k]] * bn[rest[k]]));

            for (std::size_t i = 0; i < n; ++i) {
                rr[k * n + i] = r[rest[k] * n + i] * sc;
            }
        }

        Options<T> o2 = opt;
        o2.mixed = false;
        o2.verbose = false;
        o2.tol = std::min(0.5, 0.5 * opt.tol / worst);  // with a margin for the recurrence residual drifting
        o2.residual = true;                              // (early on, the quasi-residual overstates the progress)
        const PrecondSetup<T> P = setup_precond(o2.precond, n);
        std::unique_ptr<DeviceSolver<T>> dd;

        if (o2.gpu) {
            dd = make_device(op, P, o2);
        }

        const Result<T> d = drive_core(op, P, dd, rr.data(), rest.size(), o2, static_cast<const T*>(nullptr));
        out.iter += d.iter;
        out.launches += d.launches;
        out.syncs += d.syncs;
        out.host_qr += d.host_qr;
        out.fallback = static_cast<int>(rest.size());

        for (std::size_t k = 0; k < rest.size(); ++k) {
            const typename real_of<T>::type sc = static_cast<typename real_of<T>::type>(rel[rest[k]] * bn[rest[k]]);

            for (std::size_t i = 0; i < n; ++i) {
                out.x[rest[k] * n + i] += d.x[k * n + i] * sc;
                rr[k * n + i] = out.x[rest[k] * n + i];
            }
        }

        op.apply(rr.data(), ax.data(), rest.size());

        for (std::size_t k = 0; k < rest.size(); ++k) {
            const std::size_t j = rest[k];
            double t = 0;

            for (std::size_t i = 0; i < n; ++i) {
                t += mag2(B[j * n + i] - ax[k * n + i]);
            }

            rel[j] = bn[j] > 0 ? std::sqrt(t) / bn[j] : 0;
            cflag[j] = rel[j] <= opt.tol ? 0 : std::max(1, d.flag);
        }
    }

    for (std::size_t j = 0; j < nrhs; ++j) {
        out.flag = std::max(out.flag, cflag[j]);
        out.relres = std::max(out.relres, rel[j]);
    }

    if (opt.verbose) {
        std::fprintf(stderr, "blqmr (mixed) %s after %d single-precision solves (%d iterations, %d columns finished in double), "
                     "true relative residual %e\n", out.flag == 0 ? "converged" : "stopped", out.refine, out.iter, out.fallback,
                     out.relres);
    }

    return out;
}

/** @brief The driver shared by the sparse and dense entry points: batches, device or host */
template<class T>
Result<T> drive(const Operator<T>& op, const T* B, std::size_t nrhs, const Options<T>& opt, const T* x0) {
    if (opt.mixed && sizeof(typename real_of<T>::type) == 8 && op.n && nrhs) {
        if (!B) {
            throw std::invalid_argument("blit::blqmr: B is null");
        }

        return drive_mixed(op, B, nrhs, opt, x0);
    }

    const PrecondSetup<T> P = setup_precond(opt.precond, op.n);
    std::unique_ptr<DeviceSolver<T>> dev;

    if (opt.gpu && op.n && nrhs) {
        dev = make_device(op, P, opt);
    }

    return drive_core(op, P, dev, B, nrhs, opt, x0);
}

} // namespace detail

/*===========================================================================*/
/*  Public entry points                                                      */
/*===========================================================================*/

/**
 * @brief Solve A X = B by the block QMR method (as matlab/blqmr.m)
 *
 * @param A     a square sparse matrix with A.' == A (CSC or CSR, 0- or 1-based)
 * @param B     the right-hand sides, n x nrhs, column-major
 * @param nrhs  the number of right-hand sides (columns of B)
 * @param opt   tolerance, iteration limit, preconditioner, device and other options
 * @param x0    an initial guess (n x nrhs) or nullptr for zeros
 * @return      x, flag, relres, iter and the residual history (see Result)
 *
 * T is double, float or their std::complex. Throws std::invalid_argument on malformed input;
 * a device problem falls back to the host with a warning on stderr.
 */
template<class T, class I>
Result<T> blqmr(const SparseMatrix<T, I>& A, const T* B, std::size_t nrhs, const Options<T>& opt = Options<T>(),
                const T* x0 = nullptr) {
    static_assert(std::is_floating_point<typename detail::real_of<T>::type>::value,
                  "blit::blqmr supports double, float and their std::complex");
    const CsrMatrix<T> a = to_csr(A);
    detail::Operator<T> op;
    op.n = a.n;
    op.sp = &a;
    return detail::drive(op, B, nrhs, opt, x0);
}

/** @brief The same for an already converted 0-based compressed-row matrix */
template<class T>
Result<T> blqmr(const CsrMatrix<T>& A, const T* B, std::size_t nrhs, const Options<T>& opt = Options<T>(),
                const T* x0 = nullptr) {
    detail::Operator<T> op;
    op.n = A.n;
    op.sp = &A;
    return detail::drive(op, B, nrhs, opt, x0);
}

/** @brief The same for a dense, column-major n x n A (device products by a tiled gemm) */
template<class T>
Result<T> blqmr_dense(const T* A, std::size_t n, const T* B, std::size_t nrhs, const Options<T>& opt = Options<T>(),
                      const T* x0 = nullptr) {
    if (!A && n) {
        throw std::invalid_argument("blit::blqmr: A is null");
    }

    detail::Operator<T> op;
    op.n = n;
    op.dense = A;
    return detail::drive(op, B, nrhs, opt, x0);
}

} // namespace blit

#endif // BLIT_BLQMR_HPP

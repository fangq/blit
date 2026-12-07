/**
 * @file blqmr_test.cpp
 * @brief Tests of the header-only block QMR solver (include/blit_blqmr.hpp): residuals,
 *        flags, preconditioners, index bases, host vs OpenCL device, and a cross-check
 *        against Blit's MATLAB/Octave blqmr.m and the Fortran library when available
 *
 * Blit - An open-source library for block iterative sparse linear solvers
 *
 * @copyright Copyright 2011,2026 Qianqian Fang <q.fang at neu.edu>
 * @license BSD or GPL, see LICENSE_*.txt for more details
 *
 * Usage: blqmr_test [--quick] [--no-octave] [--no-fortran]
 */

#include "blit_blqmr.hpp"
#include "systems.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

#ifdef BLIT_FORTRAN_CHECK
// the plain subroutines of src/blit_blqmr_f2py.f90 (all arguments by reference)
extern "C" {
    void blqmr_solve_real_multi_(const int* n, const int* nnz, const int* nrhs, const int* Ap, const int* Ai, const double* Ax,
                                 const double* B, double* X, const int* maxit, const double* qtol, const double* droptol,
                                 const int* pcond_type, int* flag, int* iter, double* relres);
    void blqmr_solve_complex_multi_(const int* n, const int* nnz, const int* nrhs, const int* Ap, const int* Ai, const cplx* Ax,
                                    const cplx* B, cplx* X, const int* maxit, const double* qtol, const double* droptol,
                                    const int* pcond_type, int* flag, int* iter, double* relres);
}

inline void fortran_solve(const int* n, const int* nnz, const int* nrhs, const int* Ap, const int* Ai, const double* Ax,
                          const double* B, double* X, const int* maxit, const double* qtol, const double* droptol, const int* pc,
                          int* flag, int* iter, double* relres) {
    blqmr_solve_real_multi_(n, nnz, nrhs, Ap, Ai, Ax, B, X, maxit, qtol, droptol, pc, flag, iter, relres);
}

inline void fortran_solve(const int* n, const int* nnz, const int* nrhs, const int* Ap, const int* Ai, const cplx* Ax,
                          const cplx* B, cplx* X, const int* maxit, const double* qtol, const double* droptol, const int* pc,
                          int* flag, int* iter, double* relres) {
    blqmr_solve_complex_multi_(n, nnz, nrhs, Ap, Ai, Ax, B, X, maxit, qtol, droptol, pc, flag, iter, relres);
}
#endif

static int g_fail = 0, g_pass = 0;

#define CHECK(cond, ...) do { if (cond) { ++g_pass; } else { ++g_fail; std::printf("  FAIL: "); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

template<class T>
blit::SparseMatrix<T> view(const System<T>& s) {
    return blit::csc(s.n, s.colptr.data(), s.rowidx.data(), s.val.data());
}

/** @brief max_j |A x_j - b_j| / max_j |b_j| */
template<class T>
double true_relres(const System<T>& s, const std::vector<T>& x, const std::vector<T>& b, std::size_t m) {
    double rmax = 0, bmax = 0;

    for (std::size_t c = 0; c < m; ++c) {
        std::vector<T> r(b.begin() + c * s.n, b.begin() + (c + 1) * s.n);

        for (std::size_t j = 0; j < s.n; ++j) {
            for (int q = s.colptr[j]; q < s.colptr[j + 1]; ++q) {
                r[s.rowidx[q]] -= s.val[q] * x[j + c * s.n];
            }
        }

        double rn = 0, bn = 0;

        for (std::size_t i = 0; i < s.n; ++i) {
            rn += std::norm(r[i]);
            bn += std::norm(b[i + c * s.n]);
        }

        rmax = std::max(rmax, std::sqrt(rn));
        bmax = std::max(bmax, std::sqrt(bn));
    }

    return rmax / bmax;
}

template<class T>
double reldiff(const std::vector<T>& x, const std::vector<T>& y) {
    double d = 0, s = 0;

    for (std::size_t i = 0; i < x.size(); ++i) {
        d += std::norm(x[i] - y[i]);
        s += std::norm(y[i]);
    }

    return std::sqrt(d / std::max(s, 1e-300));
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static bool g_device = false;

/**
 * @brief On the device, batches of bs side by side (column groups of one solve) against
 * the same batches one after another; zero_group zeroes the second batch's right-hand sides
 */
template<class T>
void together_case(const System<T>& s, std::size_t m, std::size_t bs, blit::Options<T> opt, const char* what, bool zero_group);

/** @brief Solve on the host (and on the device when present); check residual and agreement */
template<class T>
void solve_case(const System<T>& s, std::size_t m, blit::Options<T> opt, const char* what, double rtol_true = -1,
                bool hard = false) {
    const std::vector<T> B = rhs<T>(s.n, m);
    opt.gpu = false;
    double t0 = now();
    const blit::Result<T> h = blit::blqmr(view(s), B.data(), m, opt);
    const double th = now() - t0;
    const double rr = true_relres(s, h.x, B, m);
    // the quasi-residual is not a bound of the true residual: allow a factor of 100 in that mode
    const double lim = rtol_true > 0 ? rtol_true : 100 * opt.tol;
    std::printf("  %-34s n=%6zu m=%zu%s host: flag %d iter %4d relres %.2e true %.2e (%.3fs)", what, s.n, m, hard ? "*" : " ", h.flag,
                h.iter, h.relres, rr, th);
    CHECK(h.flag == 0, "%s: host flag %d", what, h.flag);
    CHECK(rr <= lim, "%s: host true residual %.3e > %.1e", what, rr, lim);
    CHECK(h.resv.size() == static_cast<std::size_t>(h.iter), "%s: resv length", what);

    if (g_device) {
        opt.gpu = true;
        t0 = now();
        const blit::Result<T> d = blit::blqmr(view(s), B.data(), m, opt);
        const double td = now() - t0;
        const double diff = reldiff(d.x, h.x);
        std::printf("\n  %-34s %22s device: flag %d iter %4d relres %.2e |xd-xh|/|xh| %.1e (%.3fs, %d host QR)", "", "", d.flag,
                    d.iter, d.relres, diff, td, d.host_qr);
        CHECK(d.device, "%s: device not used", what);
        CHECK(d.flag == h.flag, "%s: device flag %d vs host %d", what, d.flag, h.flag);
        CHECK(rtol_true <= 0 || true_relres(s, d.x, B, m) <= lim, "%s: device true residual", what);

        if (hard) {
            // a sensitive Lanczos process (indefinite, or a long run with a large block): the
            // different rounding (CholeskyQR2, summation orders) grows over the iterations
            // (it may also converge sooner on one of them: only a much slower device run is an error)
            CHECK(d.iter <= h.iter + h.iter / 4 + 1, "%s: device iter %d vs host %d", what, d.iter, h.iter);
            CHECK(diff <= 1e3 * opt.tol, "%s: device/host difference %.2e", what, diff);
        } else {
            CHECK(std::abs(d.iter - h.iter) <= 1, "%s: device iter %d vs host %d", what, d.iter, h.iter);
            CHECK(diff <= 10 * opt.tol, "%s: device/host difference %.2e", what, diff);
        }
    }

    std::printf("\n");
}

/** @brief A copy of a system in another precision */
template<class S, class T>
System<S> convert(const System<T>& s) {
    System<S> o;
    o.name = s.name;
    o.n = s.n;
    o.colptr = s.colptr;
    o.rowidx = s.rowidx;
    o.val.assign(s.val.begin(), s.val.end());
    return o;
}

/**
 * @brief A single-precision system (S float or complex<float>) on the host and the device;
 * the true residual is measured in double against the double system sd
 */
template<class S, class T>
void single_case(const System<T>& sd, std::size_t m, blit::Options<S> opt, const char* what, double lim) {
    const System<S> s = convert<S>(sd);
    const std::vector<T> Bd = rhs<T>(s.n, m);
    const std::vector<S> B(Bd.begin(), Bd.end());

    for (int dev = 0; dev < (g_device ? 2 : 1); ++dev) {
        opt.gpu = dev == 1;
        const double t0 = now();
        const blit::Result<S> r = blit::blqmr(view(s), B.data(), m, opt);
        const double t = now() - t0;
        const double rr = true_relres(sd, std::vector<T>(r.x.begin(), r.x.end()), Bd, m);
        std::printf("  %-34s n=%6zu m=%zu %s: flag %d iter %4d relres %.2e true %.2e (%.3fs)\n", what, s.n, m,
                    dev ? "device" : "host  ", r.flag, r.iter, r.relres, rr, t);
        CHECK(r.flag == 0 || r.flag == 3, "%s: flag %d", what, r.flag);
        CHECK(rr <= lim, "%s: true residual %.3e > %.1e", what, rr, lim);
        CHECK(!dev || r.device, "%s: device not used", what);
    }
}

/** @brief Options::mixed: single-precision solves refined to tol in the true residual */
template<class T>
void mixed_case(const System<T>& s, std::size_t m, blit::Options<T> opt, const char* what, bool fallback = false) {
    const std::vector<T> B = rhs<T>(s.n, m);
    opt.mixed = true;

    for (int dev = 0; dev < (g_device ? 2 : 1); ++dev) {
        opt.gpu = dev == 1;
        const double t0 = now();
        const blit::Result<T> r = blit::blqmr(view(s), B.data(), m, opt);
        const double t = now() - t0;
        const double rr = true_relres(s, r.x, B, m);
        std::printf("  %-34s n=%6zu m=%zu %s: flag %d %d solves (%d in double), %4d iter relres %.2e true %.2e (%.3fs)\n", what,
                    s.n, m, dev ? "device" : "host  ", r.flag, r.refine, r.fallback, r.iter, r.relres, rr, t);
        CHECK(r.flag == 0, "%s: flag %d", what, r.flag);
        CHECK(r.relres <= opt.tol && rr <= opt.tol * 1.0001, "%s: true residual %.3e > %.1e", what, rr, opt.tol);
        CHECK(r.refine >= (fallback ? 1 : 2), "%s: %d single-precision solves", what, r.refine);
        CHECK(!fallback || r.fallback > 0, "%s: %d columns finished in double", what, r.fallback);
        CHECK(!dev || r.device, "%s: device not used", what);
    }
}

/** @brief Write a system and B for octave (1-based triplets), run blqmr.m there, compare */
template<class T>
void octave_check(const System<T>& s, std::size_t m, double tol, int maxit, const char* precond) {
    const std::string dir = "build";

    if (std::system("mkdir -p build") != 0) {
        return;
    }

    const std::vector<T> B = rhs<T>(s.n, m, 11);
    {
        std::ofstream fa(dir + "/A.txt"), fb(dir + "/B.txt");
        fa.precision(17);
        fb.precision(17);

        for (std::size_t j = 0; j < s.n; ++j) {
            for (int q = s.colptr[j]; q < s.colptr[j + 1]; ++q) {
                fa << s.rowidx[q] + 1 << " " << j + 1 << " " << std::real(s.val[q]) << " " << std::imag(s.val[q]) << "\n";
            }
        }

        for (std::size_t i = 0; i < s.n; ++i) {
            for (std::size_t c = 0; c < m; ++c) {
                fb << std::real(B[i + c * s.n]) << " " << std::imag(B[i + c * s.n]) << " ";
            }

            fb << "\n";
        }
    }
    std::ostringstream cmd;
    cmd << "cd build && octave --no-gui --quiet --no-window-system --eval \""
        "addpath('../../../matlab'); t=load('A.txt'); A=sparse(t(:,1),t(:,2),t(:,3)+1i*t(:,4)); "
        "if " << (std::is_same<T, double>::value ? "1" : "0") << ", A=real(A); end; "
        "b=load('B.txt'); B=b(:,1:2:end)+1i*b(:,2:2:end); if isreal(A), B=real(B); end; "
        "opt=struct('usefortran',0" << (precond ? std::string(",'precond','") + precond + "'" : std::string()) << "); "
        "[x,flag,relres,iter,resv]=blqmr(A,B," << tol << "," << maxit << ",[],[],[],opt); "
        "f=fopen('X.txt','w'); fprintf(f,'%d %d %.17g\\n',flag,iter,relres); "
        "for i=1:size(x,1), fprintf(f,'%.17g %.17g ',[real(x(i,:));imag(x(i,:))]); fprintf(f,'\\n'); end; "
        "fprintf(f,'%.17g\\n',resv); fclose(f);\" > octave.log 2>&1";

    if (std::system(cmd.str().c_str()) != 0) {
        std::printf("  octave run failed (see cpp/test/build/octave.log), skipped\n");
        return;
    }

    std::ifstream fx(dir + "/X.txt");
    int oflag = -1, oiter = -1;
    double orel = -1;
    fx >> oflag >> oiter >> orel;
    std::vector<T> ox(s.n * m);

    for (std::size_t i = 0; i < s.n; ++i) {
        for (std::size_t c = 0; c < m; ++c) {
            double re = 0, im = 0;
            fx >> re >> im;
            set_value(ox[i + c * s.n], re, im);
        }
    }

    std::vector<double> oresv(oiter);

    for (double& t : oresv) {
        fx >> t;
    }

    blit::Options<T> opt;
    opt.tol = tol;
    opt.maxit = maxit;

    if (precond) {
        opt.precond = blit::make_preconditioner(view(s), blit::PrecondType::diag);
    }

    for (int dev = 0; dev <= (g_device ? 1 : 0); ++dev) {
        opt.gpu = dev != 0;
        const blit::Result<T> r = blit::blqmr(view(s), B.data(), m, opt);
        double dres = 0;
        std::size_t kmax = 0, kdiv = 0;

        for (std::size_t k = 0; k < std::min<std::size_t>(r.resv.size(), oresv.size()); ++k) {
            if (std::fabs(r.resv[k] - oresv[k]) > 1e-8 * oresv[k]) {
                break;
            }

            kdiv = k + 1;
        }

        if (getenv("BLIT_TEST_DUMP")) {
            for (std::size_t k = 0; k < std::min<std::size_t>(r.resv.size(), oresv.size()); ++k) {
                std::printf("    %3zu %.10e %.10e\n", k + 1, r.resv[k] / r.resv[0], oresv[k] / oresv[0]);
            }
        }

        for (std::size_t k = 0; k < std::min<std::size_t>(r.resv.size(), oresv.size()); ++k) {
            const double t = std::fabs(r.resv[k] - oresv[k]) / std::max(oresv[k], 1e-300);

            if (t > dres) {
                dres = t;
                kmax = k;
            }
        }

        const double dx = reldiff(r.x, ox);
        std::printf("  vs octave blqmr.m (%s%s, %s): n=%zu m=%zu flag %d/%d iter %d/%d relres %.3e/%.3e |x-xo|/|xo| %.1e,"
                    " max rel. diff of resv %.1e (at k=%zu), resv agree to 1e-8 for k<=%zu\n", s.name.c_str(), precond ? ", diag precond" : "",
                    dev ? "device" : "host", s.n, m, r.flag, oflag, r.iter, oiter, r.relres, orel, dx, dres, kmax + 1, kdiv);
        // the histories agree to rounding until the Lanczos process amplifies the different
        // rounding (other QR and summation orders): at least over the first half of the run
        CHECK(r.flag == oflag, "octave flag %d vs %d", r.flag, oflag);
        CHECK(std::abs(r.iter - oiter) <= std::max(1, oiter * 15 / 100), "octave iter %d vs %d", r.iter, oiter);
        CHECK(dx < 1e3 * tol, "octave solution difference %.2e", dx);
        CHECK(kdiv >= static_cast<std::size_t>(oiter) / 2, "octave residual histories differ from k=%zu", kdiv + 1);
    }
}

#ifdef BLIT_FORTRAN_CHECK
/** @brief Compare with Blit's Fortran solver (1-based CSC, no preconditioner, true residual as its wrapper uses) */
template<class T>
void fortran_check(const System<T>& s, std::size_t m, double tol, int maxit) {
    const std::vector<T> B = rhs<T>(s.n, m, 5);
    std::vector<int> Ap(s.colptr), Ai(s.rowidx);

    for (int& t : Ap) {
        ++t;
    }

    for (int& t : Ai) {
        ++t;
    }

    std::vector<T> x(s.n * m, T(0));
    const int n = static_cast<int>(s.n), nz = static_cast<int>(s.val.size()), nrhs = static_cast<int>(m), pc = 0;
    const double droptol = 1e-3;
    int fflag = -1, fiter = -1;
    double frel = -1;
    fortran_solve(&n, &nz, &nrhs, Ap.data(), Ai.data(), s.val.data(), B.data(), x.data(), &maxit, &tol, &droptol, &pc, &fflag,
                  &fiter, &frel);

    blit::Options<T> opt;
    opt.tol = tol;
    opt.maxit = maxit;
    opt.residual = true;

    for (int dev = 0; dev <= (g_device ? 1 : 0); ++dev) {
        opt.gpu = dev != 0;
        // the same 1-based arrays
        const blit::Result<T> r = blit::blqmr(blit::csc(s.n, Ap.data(), Ai.data(), s.val.data(), 1), B.data(), m, opt);
        const double dx = reldiff(r.x, x);
        std::printf("  vs Fortran blit (%s, %s): n=%zu m=%zu flag %d/%d iter %d/%d relres %.3e/%.3e |x-xf|/|xf| %.1e\n",
                    s.name.c_str(), dev ? "device" : "host", s.n, m, r.flag, fflag, r.iter, fiter, r.relres, frel, dx);
        CHECK(r.flag == fflag, "fortran flag %d vs %d", r.flag, fflag);
        CHECK(std::abs(r.iter - fiter) <= std::max(1, fiter * 15 / 100), "fortran iter %d vs %d", r.iter, fiter);
        CHECK(dx < 1e3 * tol, "fortran solution difference %.2e", dx);
    }
}
#endif

template<class T>
void together_case(const System<T>& s, std::size_t m, std::size_t bs, blit::Options<T> opt, const char* what, bool zero_group) {
    std::vector<T> B = rhs<T>(s.n, m);

    if (zero_group) {
        std::fill(B.begin() + bs * s.n, B.begin() + 2 * bs * s.n, T(0));
    }

    opt.gpu = true;
    opt.blocksize = bs;
    opt.together = true;
    const blit::Result<T> a = blit::blqmr(view(s), B.data(), m, opt);
    opt.together = false;
    const blit::Result<T> b = blit::blqmr(view(s), B.data(), m, opt);
    const double ta = true_relres(s, a.x, B, m), dx = reldiff(a.x, b.x);
    std::printf("  %s, m=%zu in groups of %zu: together flag %d iter %d true %.2e; one by one flag %d iter %d;"
                " |xa-xb|/|xb| %.1e\n", what, m, bs, a.flag, a.iter, ta, b.flag, b.iter, dx);
    CHECK(a.device && a.flag == 0 && b.flag == 0 && ta <= 100 * opt.tol && dx <= 100 * opt.tol &&
          std::abs(a.iter - b.iter) <= 1 + b.iter / 20, "%s: batches together", what);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    bool quick = false, use_octave = true;

    for (int i = 1; i < argc; ++i) {
        quick = quick || !std::strcmp(argv[i], "--quick");
        use_octave = use_octave && std::strcmp(argv[i], "--no-octave");
    }

#if defined(BLIT_CUDA)
    {
        blit::cuda::Context& c = blit::cuda::Context::get(0);
        g_device = c.ok();
        std::printf("CUDA device: %s\n", g_device ? c.name().c_str() : c.why().c_str());
    }
#elif defined(BLIT_OPENCL)
    {
        blit::ocl::Context& c = blit::ocl::Context::get(0);
        g_device = c.ok();
        std::printf("OpenCL device: %s\n", g_device ? c.name().c_str() : c.why().c_str());
    }
#else
    std::printf("built without BLIT_OPENCL or BLIT_CUDA: host tests only\n");
#endif

    const std::size_t s2 = quick ? 60 : 100, s3 = quick ? 16 : 30;
    const System<cplx> fem = fem2d<cplx>(s2, s2, cplx(10.0, 25.0), "complex FEM diffusion 2D");
    const System<cplx> helm = fem2d<cplx>(s2, s2, cplx(-40.0, 25.0), "complex FEM Helmholtz 2D");
    const System<cplx> g27 = grid27<cplx>(s3, cplx(0.5, 2.0), "complex 27-point 3D");
    const System<double> spd = laplace2d(quick ? 80 : 200, quick ? 80 : 200, -0.01, "real SPD 2D");
    const System<double> ind = laplace2d(quick ? 50 : 100, quick ? 50 : 100, 0.3, "real indefinite 2D");

    std::printf("\n[1] residuals (tol 1e-8, quasi-residual), host and device\n"
                "    (* a sensitive case: device and host may differ by up to 25%% in iterations and 1e3 tol in x)\n");

    for (std::size_t m : {
                1, 4, 8
            }) {
        blit::Options<cplx> oc;
        oc.tol = 1e-8;
        oc.maxit = 5000;
        solve_case(fem, m, oc, fem.name.c_str(), -1, m > 1);
        solve_case(g27, m, oc, g27.name.c_str());
        solve_case(helm, m, oc, "complex FEM Helmholtz (indef.)", -1, true);
        blit::Options<double> od;
        od.tol = 1e-8;
        od.maxit = 5000;
        solve_case(spd, m, od, spd.name.c_str());
        solve_case(ind, m, od, "real indefinite 2D", -1, true);
    }

    std::printf("\n[2] true-residual mode (opt.residual): ||AX-B||/||B|| <= tol\n");
    {
        blit::Options<cplx> oc;
        oc.tol = 1e-8;
        oc.maxit = 5000;
        oc.residual = true;
        solve_case(fem, 4, oc, "complex FEM diffusion, true res.", oc.tol * 1.0001, true);
        solve_case(g27, 8, oc, "complex 27-point, true res.", oc.tol * 1.0001);
        blit::Options<double> od;
        od.tol = 1e-8;
        od.maxit = 5000;
        od.residual = true;
        solve_case(spd, 4, od, "real SPD, true residual", od.tol * 1.0001);
        solve_case(ind, 4, od, "real indefinite, true residual", od.tol * 1.0001, true);
    }

    std::printf("\n[3] preconditioners\n");
    {
        blit::Options<cplx> oc;
        oc.tol = 1e-8;
        oc.maxit = 5000;
        oc.precond = blit::make_preconditioner(view(fem), blit::PrecondType::diag);
        solve_case(fem, 4, oc, "complex FEM, diag (split)", -1, true);
        oc.precond = blit::make_preconditioner(view(helm), blit::PrecondType::diag);
        solve_case(helm, 4, oc, "complex Helmholtz, diag (split)", -1, true);
        // a complex-symmetric split from the ILU(0) factors: C = L sqrt(D), M2 = C.'
        auto ic = blit::ic0(view(fem));
        oc.precond = blit::Preconditioner<cplx>::make_factors(ic.first, ic.second);
        solve_case(fem, 4, oc, "complex FEM, IC(0) split (ILU)", -1, true);
        oc.precond = blit::make_preconditioner(view(helm), blit::PrecondType::ic0);
        solve_case(helm, 4, oc, "complex Helmholtz, IC(0) split", -1, true);
        oc.precond = blit::make_preconditioner(view(g27), blit::PrecondType::ic0);
        solve_case(g27, 8, oc, "complex 27-pt, IC(0) split");
        oc.precond = blit::make_preconditioner(view(g27), blit::PrecondType::ilu0);   // complex: diag, as blqmr.m
        CHECK(oc.precond.kind == blit::Preconditioner<cplx>::diagonal, "complex ilu0 request should give diag");
        solve_case(g27, 8, oc, "complex 27-pt, 'ilu' -> diag");

        blit::Options<double> od;
        od.tol = 1e-8;
        od.maxit = 5000;
        od.precond = blit::make_preconditioner(view(spd), blit::PrecondType::ilu0);
        CHECK(od.precond.kind == blit::Preconditioner<double>::factors, "real ilu0 should give factors");
        solve_case(spd, 4, od, "real SPD, ILU(0) split");
        // left preconditioning by the product: M = L U applied as a callback
        auto lur = blit::ilu0(view(spd));
        od.precond = blit::Preconditioner<double>::make_callback([&lur](const double * X, double * Y, std::size_t n, std::size_t m) {
            std::vector<double> t(n * m);
            blit::detail::tri_solve(lur.first, 2, X, t.data(), m);
            blit::detail::tri_solve(lur.second, 3, t.data(), Y, m);
        });
        solve_case(spd, 4, od, "real SPD, callback (LU)\\x");
        // left diagonal
        std::vector<double> d(spd.n);

        for (std::size_t j = 0; j < spd.n; ++j) {
            for (int q = spd.colptr[j]; q < spd.colptr[j + 1]; ++q) {
                if (static_cast<std::size_t>(spd.rowidx[q]) == j) {
                    d[j] = spd.val[q];
                }
            }
        }

        od.precond = blit::Preconditioner<double>::make_diagonal(d);
        solve_case(spd, 4, od, "real SPD, left diag");
        // a lower factor alone (left)
        // the same diagonal as a sparse (CSC) factor
        std::vector<int> dp(spd.n + 1), di(spd.n);

        for (std::size_t j = 0; j < spd.n; ++j) {
            dp[j + 1] = static_cast<int>(j + 1);
            di[j] = static_cast<int>(j);
        }

        od.precond = blit::Preconditioner<double>::make_factors(blit::csc(spd.n, dp.data(), di.data(), d.data()));
        solve_case(spd, 4, od, "real SPD, left diag as a factor");
        od.precond = blit::make_preconditioner(view(ind), blit::PrecondType::ic0);
        solve_case(ind, 4, od, "real indefinite, IC(0) split", -1, true);
    }

    std::printf("\n[4] flags\n");
    {
        blit::Options<cplx> oc;
        oc.tol = 1e-8;
        oc.maxit = 5;
        const std::vector<cplx> B = rhs<cplx>(fem.n, 4);

        for (int dev = 0; dev <= (g_device ? 1 : 0); ++dev) {
            oc.gpu = dev != 0;
            const blit::Result<cplx> r = blit::blqmr(view(fem), B.data(), 4, oc);
            std::printf("  maxit=5 (%s): flag %d iter %d relres %.3e\n", dev ? "device" : "host", r.flag, r.iter, r.relres);
            CHECK(r.flag == 1 && r.iter == 5 && r.relres > oc.tol, "maxit too small: flag %d iter %d", r.flag, r.iter);
        }

        // a device that does not exist (or no OpenCL): a warning and the host result
        {
            blit::Options<cplx> og;
            og.tol = 1e-8;
            og.maxit = 5000;
            og.gpu = true;
            og.device = 99;
            const blit::Result<cplx> rg = blit::blqmr(view(fem), B.data(), 4, og);
            og.gpu = false;
            const blit::Result<cplx> rh = blit::blqmr(view(fem), B.data(), 4, og);
            std::printf("  gpu with a missing device: computed on the %s, flag %d, same as host: %s\n", rg.device ? "device" : "host",
                        rg.flag, reldiff(rg.x, rh.x) == 0 ? "yes" : "no");
            CHECK(!rg.device && rg.flag == 0 && reldiff(rg.x, rh.x) == 0, "fallback to the host");
        }

        blit::Options<double> od;
        od.maxit = 30;
        const blit::Result<double> r0 = blit::blqmr(view(spd), std::vector<double>(spd.n * 2, 0.0).data(), 2, od);
        CHECK(r0.flag == 0 && r0.iter == 0 && r0.relres == 0, "zero B: flag %d iter %d", r0.flag, r0.iter);
        od.maxit = -1;
        const std::vector<double> Bs = rhs<double>(spd.n, 2);
        const blit::Result<double> r1 = blit::blqmr(view(spd), Bs.data(), 2, od);
        CHECK(r1.flag == 1 && r1.iter == 20, "default maxit min(n,20): iter %d", r1.iter);
        // a NaN preconditioner: flag 2
        // a zero in the preconditioner where B is zero: 0/0 = NaN in the first residual
        std::vector<double> dz(spd.n, 1.0), Bz(Bs);
        dz[3] = 0;
        Bz[3] = Bz[3 + spd.n] = 0;
        od.precond = blit::Preconditioner<double>::make_diagonal(dz);
        const blit::Result<double> r2 = blit::blqmr(view(spd), Bz.data(), 2, od);
        std::printf("  NaN from the preconditioner: flag %d; zero B: flag %d; default maxit: iter %d flag %d\n", r2.flag, r0.flag,
                    r1.iter, r1.flag);
        CHECK(r2.flag == 2, "rank-deficient preconditioner: flag %d", r2.flag);
        // lost rank (no deflation): flag 4
        System<double> tri = laplace2d(200, 1, -0.5, "tridiagonal");
        const std::size_t n = tri.n;
        std::vector<double> Bt(n * 4);

        for (std::size_t i = 0; i < n; ++i) {
            Bt[i] = 1;
            Bt[i + n] = double(i + 1) / n;
            Bt[i + 2 * n] = std::sin(double(i + 1));
            Bt[i + 3 * n] = std::cos(double(i + 1));
        }

        blit::Options<double> o4;
        o4.maxit = 200;
        const blit::Result<double> r4 = blit::blqmr(view(tri), Bt.data(), 4, o4);
        std::printf("  rank-losing block (tridiagonal Toeplitz): flag %d iter %d relres %.3e\n", r4.flag, r4.iter, r4.relres);
        CHECK(r4.flag == 4 || (r4.flag == 0 && true_relres(tri, r4.x, Bt, 4) < 1e-4), "rank loss: flag %d", r4.flag);
    }

    std::printf("\n[5] input layouts: 1-based CSC, CSR, initial guess, batches, dense\n");
    {
        const std::size_t m = 4;
        const std::vector<cplx> B = rhs<cplx>(fem.n, m);
        blit::Options<cplx> oc;
        oc.tol = 1e-8;
        oc.maxit = 5000;
        std::vector<int> p1(fem.colptr), i1(fem.rowidx);

        for (int& t : p1) {
            ++t;
        }

        for (int& t : i1) {
            ++t;
        }

        for (int dev = 0; dev <= (g_device ? 1 : 0); ++dev) {
            oc.gpu = dev != 0;
            const blit::Result<cplx> r0 = blit::blqmr(view(fem), B.data(), m, oc);
            const blit::Result<cplx> r1 = blit::blqmr(blit::csc(fem.n, p1.data(), i1.data(), fem.val.data(), 1), B.data(), m, oc);
            const double d1 = reldiff(r1.x, r0.x);
            // A.' == A: the same arrays read as compressed rows
            const blit::Result<cplx> r2 = blit::blqmr(blit::csr(fem.n, fem.colptr.data(), fem.rowidx.data(), fem.val.data()), B.data(),
                                          m, oc);
            const double d2 = reldiff(r2.x, r0.x);
            std::printf("  %s: 1-based vs 0-based |dx| %.1e (iter %d/%d), CSR vs CSC |dx| %.1e\n", dev ? "device" : "host", d1, r1.iter,
                        r0.iter, d2);
            CHECK(d1 == 0 && r1.iter == r0.iter, "1-based input differs: %.2e", d1);
            CHECK(d2 == 0, "CSR input: %.2e", d2);
        }

        oc.gpu = false;
        const blit::Result<cplx> r0 = blit::blqmr(view(fem), B.data(), m, oc);
        // 64-bit indices
        std::vector<long long> p64(fem.colptr.begin(), fem.colptr.end()), i64(fem.rowidx.begin(), fem.rowidx.end());
        const blit::Result<cplx> r64 = blit::blqmr(blit::csc(fem.n, p64.data(), i64.data(), fem.val.data()), B.data(), m, oc);
        CHECK(reldiff(r64.x, r0.x) == 0, "64-bit indices differ");

        // initial guess with a split preconditioner
        blit::Options<cplx> op = oc;
        op.precond = blit::make_preconditioner(view(fem), blit::PrecondType::diag);
        std::vector<cplx> x0(r0.x);

        for (cplx& t : x0) {
            t *= 0.9;
        }

        for (int dev = 0; dev <= (g_device ? 1 : 0); ++dev) {
            op.gpu = dev != 0;
            const blit::Result<cplx> rx = blit::blqmr(view(fem), B.data(), m, op, x0.data());
            const double tr = true_relres(fem, rx.x, B, m);
            std::printf("  %s: x0 = 0.9 x with split diag: flag %d iter %d true residual %.2e\n", dev ? "device" : "host", rx.flag,
                        rx.iter, tr);
            CHECK(rx.flag == 0 && tr < 1e-6, "x0 with split preconditioner: flag %d true %.2e", rx.flag, tr);
        }

        // batches
        oc.blocksize = 2;
        const blit::Result<cplx> rb = blit::blqmr(view(fem), B.data(), m, oc);
        std::printf("  blocksize 2: flag %d iter %d true residual %.2e, resv %s\n", rb.flag, rb.iter, true_relres(fem, rb.x, B, m),
                    rb.resv.empty() ? "empty" : "set");
        CHECK(rb.flag == 0 && rb.resv.empty() && true_relres(fem, rb.x, B, m) < 1e-7, "blocksize batches");
        oc.blocksize = 0;

        // dense A
        const System<cplx> sm = fem2d<cplx>(14, 14, cplx(10.0, 25.0), "small");
        std::vector<cplx> Ad(sm.n * sm.n);

        for (std::size_t j = 0; j < sm.n; ++j) {
            for (int q = sm.colptr[j]; q < sm.colptr[j + 1]; ++q) {
                Ad[sm.rowidx[q] + j * sm.n] = sm.val[q];
            }
        }

        const std::vector<cplx> Bm = rhs<cplx>(sm.n, 3);
        const blit::Result<cplx> rs = blit::blqmr(view(sm), Bm.data(), 3, oc);

        for (int dev = 0; dev <= (g_device ? 1 : 0); ++dev) {
            oc.gpu = dev != 0;
            const blit::Result<cplx> rd = blit::blqmr_dense(Ad.data(), sm.n, Bm.data(), 3, oc);
            const double dd = reldiff(rd.x, rs.x);
            std::printf("  dense A (%s): flag %d iter %d/%d vs sparse |dx| %.1e\n", dev ? "device gemm" : "host", rd.flag, rd.iter, rs.iter,
                        dd);
            CHECK(rd.flag == 0 && dd < 10 * oc.tol, "dense A: flag %d diff %.2e", rd.flag, dd);
        }

        // malformed input
        bool threw = false;

        try {
            std::vector<int> bp(p1);
            blit::blqmr(blit::csc(fem.n, bp.data(), i1.data(), fem.val.data(), 0), B.data(), m, oc);
        } catch (const std::invalid_argument&) {
            threw = true;
        }

        CHECK(threw, "a 1-based matrix declared 0-based must throw");
    }

    if (g_device) {
        std::printf("\n[6] device with 16 < m: one block up to 64 columns (Gram kernel with several entries per item)\n");
        blit::Options<cplx> oc;
        oc.tol = 1e-8;
        oc.maxit = 5000;
        solve_case(fem, 20, oc, "complex FEM, m=20 (one block)", -1, true);
        blit::Options<double> od;
        od.tol = 1e-8;
        od.maxit = 5000;
        solve_case(spd, 17, od, "real SPD, m=17 (one block)");
        // wider than the device takes: batches of 64 on the device, compared with the host's
        const std::size_t mw = 70;
        const std::vector<double> B = rhs<double>(spd.n, mw);
        od.gpu = true;
#ifdef BLIT_CUDA
        od.blocksize = 64;      // CUDA takes wider blocks; compare the same batches
#endif
        const blit::Result<double> r = blit::blqmr(view(spd), B.data(), mw, od);
        od.gpu = false;
        od.blocksize = 64;
        const blit::Result<double> h = blit::blqmr(view(spd), B.data(), mw, od);
        const double tr = true_relres(spd, r.x, B, mw), dx = reldiff(r.x, h.x);
        std::printf("  real SPD, m=70: device (batches of 64) flag %d iter %d true %.2e, host (batches of 64) iter %d,"
                    " |xd-xh|/|xh| %.1e\n", r.flag, r.iter, tr, h.iter, dx);
        CHECK(r.device && r.flag == 0 && h.flag == 0 && tr <= 100 * od.tol && dx <= 10 * od.tol && std::abs(r.iter - h.iter) <= 1,
              "m=70 device batches");
    }

    if (g_device) {
        std::printf("\n[6b] device batches side by side (column groups of one solve) vs one after another\n");
        blit::Options<double> od;
        od.tol = 1e-8;
        od.maxit = 5000;
        together_case(spd, 50, 8, od, "real SPD", false);
        together_case(spd, 12, 4, od, "real SPD, a zero group", true);
        blit::Options<cplx> oc;
        oc.tol = 1e-8;
        oc.maxit = 5000;
        together_case(fem, 20, 6, oc, "complex FEM", false);
        oc.residual = true;
        together_case(fem, 9, 2, oc, "complex FEM, true residual", false);
        oc.residual = false;
        oc.precond = blit::make_preconditioner(view(fem), blit::PrecondType::diag);
        together_case(fem, 10, 3, oc, "complex FEM, diag", false);
        oc.precond = blit::make_preconditioner(view(fem), blit::PrecondType::ilu0);
        together_case(fem, 10, 4, oc, "complex FEM, ILU(0)", false);
    }

    std::printf("\n[6c] single precision (float, complex<float>), and mixed: single-precision solves refined in double\n");
    {
        typedef std::complex<float> cf;
        blit::Options<float> of;
        of.tol = 1e-5;
        of.maxit = 5000;
        single_case(spd, 4, of, "real SPD, float", 1e-4);
        of.blocksize = 2;
        single_case(spd, 8, of, "real SPD, float, batches of 2", 1e-4);
        of.blocksize = 0;
        of.precond = blit::make_preconditioner(view(convert<float>(spd)), blit::PrecondType::ic0);
        single_case(spd, 4, of, "real SPD, float, IC(0)", 1e-4);
        blit::Options<cf> oc;
        oc.tol = 1e-5;
        oc.maxit = 5000;
        // (complex symmetric: Lanczos vectors of unit quasi-norm x.' x reach |x| ~ 1e2, so the
        // bilinear products cancel ~4 of float's 7 digits; only single columns of a
        // well-conditioned system are reliable)
        single_case(g27, 1, oc, "complex 27-point, complex<float>", 1e-4);
        oc.precond = blit::make_preconditioner(view(convert<cf>(g27)), blit::PrecondType::diag);
        single_case(g27, 1, oc, "complex 27-point, complex<float>, diag", 1e-4);

        blit::Options<double> od;
        od.tol = 1e-10;
        od.maxit = 5000;
        mixed_case(spd, 4, od, "real SPD, mixed");
        od.blocksize = 3;
        mixed_case(spd, 10, od, "real SPD, mixed, batches of 3");
        od.blocksize = 0;
        od.precond = blit::make_preconditioner(view(spd), blit::PrecondType::ic0);
        mixed_case(spd, 4, od, "real SPD, mixed, IC(0)");
        blit::Options<cplx> ox;
        ox.tol = 1e-10;
        ox.maxit = 5000;
        mixed_case(fem, 1, ox, "complex FEM, mixed");
        mixed_case(g27, 1, ox, "complex 27-point, mixed");
        ox.precond = blit::make_preconditioner(view(fem), blit::PrecondType::ilu0);
        mixed_case(fem, 1, ox, "complex FEM, mixed, ILU(0)");
        // a float block solve that breaks down: those columns are finished in double
        ox.precond = blit::Preconditioner<cplx>();
        ox.tol = 1e-8;
        mixed_case(fem, 4, ox, "complex FEM, mixed, double fallback", true);
        od.precond = blit::Preconditioner<double>();
        od.mixed_tol = 1e-3;
        mixed_case(spd, 8, od, "real SPD, mixed, inner 1e-3");
    }

    if (use_octave && std::system("command -v octave > /dev/null 2>&1") == 0) {
        std::printf("\n[7] cross-check with Blit's matlab/blqmr.m in octave\n");
        octave_check(fem2d<cplx>(20, 20, cplx(10.0, 25.0), "complex FEM diffusion 21x21"), 4, 1e-10, 1000, nullptr);
        octave_check(fem2d<cplx>(20, 20, cplx(-30.0, 15.0), "complex FEM Helmholtz 21x21"), 4, 1e-10, 1000, nullptr);
        octave_check(grid27<cplx>(10, cplx(0.5, 2.0), "complex 27-point 10^3"), 8, 1e-10, 1000, "diag");
        octave_check(laplace2d(25, 25, -0.05, "real SPD 25x25"), 3, 1e-10, 1000, "diag");
        octave_check(laplace2d(20, 20, 0.4, "real indefinite 20x20"), 2, 1e-10, 1000, nullptr);
    } else {
        std::printf("\n[7] the blqmr.m cross-check is skipped (no octave, or --no-octave)\n");
    }

#ifdef BLIT_FORTRAN_CHECK
    std::printf("\n[8] cross-check with Blit's Fortran library\n");
    fortran_check(fem2d<cplx>(40, 40, cplx(10.0, 25.0), "complex FEM diffusion 41x41"), 4, 1e-10, 2000);
    fortran_check(fem2d<cplx>(40, 40, cplx(-30.0, 15.0), "complex FEM Helmholtz 41x41"), 4, 1e-10, 2000);
    fortran_check(grid27<cplx>(16, cplx(0.5, 2.0), "complex 27-point 16^3"), 8, 1e-10, 2000);
    fortran_check(laplace2d(60, 60, -0.05, "real SPD 60x60"), 2, 1e-10, 2000);
    fortran_check(laplace2d(40, 40, 0.3, "real indefinite 40x40"), 4, 1e-10, 2000);
#endif

    std::printf("\n%d checks passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}

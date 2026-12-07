/**
 * @file blqmr_bench.cpp
 * @brief Timing of the header-only block QMR solver: host (one thread and OpenMP) vs
 *        the OpenCL device
 *
 * Blit - An open-source library for block iterative sparse linear solvers
 *
 * @copyright Copyright 2011,2026 Qianqian Fang <q.fang at neu.edu>
 * @license BSD or GPL, see LICENSE_*.txt for more details
 *
 * Build with -DBLIT_OPENCL (and -fopenmp for the threaded host column), see Makefile.
 */

#include "blit_blqmr.hpp"
#include "systems.hpp"

#include <chrono>
#include <cstdio>

#ifdef _OPENMP
    #include <omp.h>
#endif

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template<class T>
void bench(const System<T>& s, std::size_t m, blit::Options<T> opt, const char* pre = "") {
    const std::vector<T> B = rhs<T>(s.n, m);
    const blit::SparseMatrix<T> A = blit::csc(s.n, s.colptr.data(), s.rowidx.data(), s.val.data());
    double th1 = 0, thn = 0, td = 0;
    int ih = 0, id = 0;
    opt.gpu = false;
#ifdef _OPENMP
    const int nt = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    double t0 = now();
    ih = blit::blqmr(A, B.data(), m, opt).iter;
    th1 = now() - t0;
#ifdef _OPENMP
    omp_set_num_threads(nt);
    t0 = now();
    blit::blqmr(A, B.data(), m, opt);
    thn = now() - t0;
#endif
#ifdef BLIT_OPENCL
    opt.gpu = true;
    blit::blqmr(A, B.data(), m, opt);    // warm-up: builds the kernels
    t0 = now();
    const blit::Result<T> d = blit::blqmr(A, B.data(), m, opt);
    td = now() - t0;
    id = d.iter;
#endif
    std::printf("| %-28s%-6s | %8zu | %9zu | %2zu | %5d | %8.3f | %8.3f | %5d | %8.3f | %6.1fx |\n", s.name.c_str(), pre, s.n,
                s.val.size(), m, ih, th1, thn, id, td, td > 0 ? th1 / td : 0.0);
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef BLIT_OPENCL
    const blit::ocl::Context& c = blit::ocl::Context::get(0);
    std::printf("device: %s\n", c.ok() ? c.name().c_str() : c.why().c_str());
#endif
#ifdef _OPENMP
    std::printf("host threads: %d\n", omp_get_max_threads());
#endif
    std::printf("\n| system                            |        n |       nnz |  m | iter  | host 1T  | host MT  | iter  |  device  | 1T/dev  |\n"
                "|-----------------------------------|----------|-----------|----|-------|----------|----------|-------|----------|---------|\n");
    blit::Options<cplx> oc;
    oc.tol = 1e-8;
    oc.maxit = 3000;
    const System<cplx> fem = fem2d<cplx>(300, 300, cplx(10.0, 25.0), "complex FEM 2D 301^2");

    for (std::size_t m : {
                1, 4, 8
            }) {
        bench(fem, m, oc);
    }

    oc.precond = blit::make_preconditioner(blit::csc(fem.n, fem.colptr.data(), fem.rowidx.data(), fem.val.data()),
                                           blit::PrecondType::ic0);
    bench(fem, 4, oc, " IC(0)");
    oc.precond = blit::Preconditioner<cplx>();
    const System<cplx> g27 = grid27<cplx>(50, cplx(0.5, 2.0), "complex 27-pt 3D 50^3");
    bench(g27, 4, oc);
    const System<cplx> g7 = grid7<cplx>(100, cplx(0.05, 0.2), "complex 7-pt 3D 100^3");
    bench(g7, 1, oc);
    bench(g7, 4, oc);
    blit::Options<double> od;
    od.tol = 1e-8;
    od.maxit = 3000;
    const System<double> spd = laplace2d(500, 500, -0.001, "real SPD 2D 500^2");
    bench(spd, 4, od);
    return 0;
}

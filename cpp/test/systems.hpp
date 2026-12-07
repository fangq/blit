/**
 * @file systems.hpp
 * @brief Test systems for the header-only block QMR solver: FEM-like complex-symmetric
 *        Helmholtz/diffusion matrices, a real SPD and a real indefinite symmetric matrix
 *
 * Blit - An open-source library for block iterative sparse linear solvers
 *
 * @copyright Copyright 2011,2026 Qianqian Fang <q.fang at neu.edu>
 * @license BSD or GPL, see LICENSE_*.txt for more details
 */

#ifndef BLIT_TEST_SYSTEMS_HPP
#define BLIT_TEST_SYSTEMS_HPP

#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <random>
#include <string>
#include <utility>
#include <vector>

typedef std::complex<double> cplx;

/** \brief A square sparse matrix in 0-based compressed columns (int indices) */
template<class T>
struct System {
    std::string name;
    std::size_t n = 0;
    std::vector<int> colptr, rowidx;
    std::vector<T> val;
};

/** \brief Assemble (row, col, value) triplets, duplicates summed */
template<class T>
struct Assembler {
    std::size_t n;
    std::vector<std::map<int, T>> cols;

    explicit Assembler(std::size_t size) : n(size), cols(size) {}

    void add(std::size_t r, std::size_t c, T v) {
        cols[c][static_cast<int>(r)] += v;
    }

    System<T> finish(const std::string& name) const {
        System<T> s;
        s.name = name;
        s.n = n;
        s.colptr.push_back(0);

        for (const auto& col : cols) {
            for (const auto& e : col) {
                s.rowidx.push_back(e.first);
                s.val.push_back(e.second);
            }

            s.colptr.push_back(static_cast<int>(s.rowidx.size()));
        }

        return s;
    }
};

/**
 * @brief Linear (P1) finite elements on an nx x ny grid of the unit square, each cell split
 * in two triangles: A = K + shift * M (stiffness K, consistent mass M, natural boundary
 * conditions); a complex shift gives a complex-symmetric Helmholtz/diffusion matrix
 */
template<class T>
System<T> fem2d(std::size_t nx, std::size_t ny, T shift, const std::string& name) {
    const std::size_t px = nx + 1, py = ny + 1;
    Assembler<T> a(px * py);
    const double h = 1.0 / nx;
    const double area = 0.5 * h * h;

    auto tri = [&](std::size_t n0, std::size_t n1, std::size_t n2, const double (&xy)[3][2]) {
        // gradients of the barycentric functions
        const double det = (xy[1][0] - xy[0][0]) * (xy[2][1] - xy[0][1]) - (xy[2][0] - xy[0][0]) * (xy[1][1] - xy[0][1]);
        const double b[3] = {xy[1][1] - xy[2][1], xy[2][1] - xy[0][1], xy[0][1] - xy[1][1]};
        const double c[3] = {xy[2][0] - xy[1][0], xy[0][0] - xy[2][0], xy[1][0] - xy[0][0]};
        const std::size_t id[3] = {n0, n1, n2};

        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double k = (b[i] * b[j] + c[i] * c[j]) / (2.0 * std::fabs(det));
                const double m = area / 12.0 * (i == j ? 2.0 : 1.0);
                a.add(id[i], id[j], T(k) + shift * m);
            }
        }
    };

    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t p0 = i + j * px, p1 = p0 + 1, p2 = p0 + px, p3 = p2 + 1;
            const double x0 = i * h, y0 = j * h;
            const double t1[3][2] = {{x0, y0}, {x0 + h, y0}, {x0 + h, y0 + h}};
            const double t2[3][2] = {{x0, y0}, {x0 + h, y0 + h}, {x0, y0 + h}};
            tri(p0, p1, p3, t1);
            tri(p0, p3, p2, t2);
        }
    }

    return a.finish(name);
}

/**
 * @brief A 27-point stencil on an n^3 grid (26 on the diagonal, -1 to every neighbor)
 * plus a diagonal shift: rows have up to 27 entries (the device's vector CSR kernel)
 */
template<class T>
System<T> grid27(std::size_t g, T shift, const std::string& name) {
    Assembler<T> a(g * g * g);

    for (std::size_t z = 0; z < g; ++z) {
        for (std::size_t y = 0; y < g; ++y) {
            for (std::size_t x = 0; x < g; ++x) {
                const std::size_t r = x + g * (y + g * z);
                a.add(r, r, T(26.0) + shift);

                for (int dz = -1; dz <= 1; ++dz) {
                    for (int dy = -1; dy <= 1; ++dy) {
                        for (int dx = -1; dx <= 1; ++dx) {
                            const long xx = long(x) + dx, yy = long(y) + dy, zz = long(z) + dz;

                            if ((dx || dy || dz) && xx >= 0 && yy >= 0 && zz >= 0 && xx < long(g) && yy < long(g) && zz < long(g)) {
                                a.add(r, std::size_t(xx) + g * (std::size_t(yy) + g * std::size_t(zz)), T(-1.0));
                            }
                        }
                    }
                }
            }
        }
    }

    return a.finish(name);
}

/** @brief The 7-point Laplacian on a g^3 grid (Dirichlet) plus a diagonal shift, built directly */
template<class T>
System<T> grid7(std::size_t g, T shift, const std::string& name) {
    System<T> s;
    s.name = name;
    s.n = g * g * g;
    s.colptr.reserve(s.n + 1);
    s.rowidx.reserve(7 * s.n);
    s.val.reserve(7 * s.n);
    s.colptr.push_back(0);
    const long G = static_cast<long>(g);

    for (long z = 0; z < G; ++z) {
        for (long y = 0; y < G; ++y) {
            for (long x = 0; x < G; ++x) {
                const long c = x + G * (y + G * z);
                // rows in ascending order: -z, -y, -x, diagonal, +x, +y, +z
                const long nb[7] = {z > 0 ? c - G* G : -1, y > 0 ? c - G : -1, x > 0 ? c - 1 : -1, c,
                                    x + 1 < G ? c + 1 : -1, y + 1 < G ? c + G : -1, z + 1 < G ? c + G* G : -1
                                   };

                for (int k = 0; k < 7; ++k) {
                    if (nb[k] >= 0) {
                        s.rowidx.push_back(static_cast<int>(nb[k]));
                        s.val.push_back(k == 3 ? T(6.0) + shift : T(-1.0));
                    }
                }

                s.colptr.push_back(static_cast<int>(s.rowidx.size()));
            }
        }
    }

    return s;
}

/** @brief The 5-point Laplacian on an nx x ny grid (Dirichlet), 4 - sigma on the diagonal */
inline System<double> laplace2d(std::size_t nx, std::size_t ny, double sigma, const std::string& name) {
    Assembler<double> a(nx * ny);

    for (std::size_t j = 0; j < ny; ++j) {
        for (std::size_t i = 0; i < nx; ++i) {
            const std::size_t r = i + j * nx;
            a.add(r, r, 4.0 - sigma);

            if (i > 0) {
                a.add(r, r - 1, -1.0);
            }

            if (i + 1 < nx) {
                a.add(r, r + 1, -1.0);
            }

            if (j > 0) {
                a.add(r, r - nx, -1.0);
            }

            if (j + 1 < ny) {
                a.add(r, r + nx, -1.0);
            }
        }
    }

    return a.finish(name);
}

/** @brief A value from real and imaginary parts (the imaginary part dropped for double) */
inline void set_value(double& t, double re, double) {
    t = re;
}

inline void set_value(cplx& t, double re, double im) {
    t = cplx(re, im);
}

/** @brief n x m random right-hand sides (fixed seed) */
template<class T>
std::vector<T> rhs(std::size_t n, std::size_t m, unsigned seed = 7) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> u(-1, 1);
    std::vector<T> b(n * m);

    for (T& t : b) {
        const double re = u(gen), im = u(gen);
        set_value(t, re, im);
    }

    return b;
}

#endif // BLIT_TEST_SYSTEMS_HPP

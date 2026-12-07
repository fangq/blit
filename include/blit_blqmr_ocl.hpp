/**
 * @file blit_blqmr_ocl.hpp
 * @brief OpenCL device backend of the header-only block QMR solver (blit_blqmr.hpp)
 *
 * Blit - An open-source library for block iterative sparse linear solvers
 *
 * @copyright Copyright 2011,2026 Qianqian Fang <q.fang at neu.edu>
 * @license BSD or GPL, see LICENSE_*.txt for more details
 *
 * @details Do not include this file directly: define BLIT_OPENCL and include
 *          blit_blqmr.hpp, which includes this file and selects the device with
 *          Options::gpu. No OpenCL header or library is needed at build time: the
 *          OpenCL ICD loader (libOpenCL.so.1, OpenCL.dll or the macOS framework) is
 *          opened at run time; without it, or without a device supporting
 *          cl_khr_fp64, blqmr() warns and solves on the host.
 *
 *          The n x m blocks (x, v, p, the residual block) stay on the device; the m x m
 *          matrices of the recurrences are computed on the host by the same code as the
 *          host backend and travel as small buffers. Kernels:
 *          - A X: a sparse A in compressed rows, one work item per row for short rows
 *            and a 32-wide group per row for rows with 16 or more entries on average
 *            (the scalar and vector CSR kernels of Bell and Garland 2008); a dense A by
 *            a 64 x 64-tiled gemm;
 *          - sum of X_t S_t (m x m S_t): one work item per row, so a result may
 *            overwrite an input;
 *          - quasi inner products x.' y and Hermitian x' x: a work group stages a chunk
 *            of rows in local memory, the groups' partial sums are added on the host
 *            in a fixed order (the result does not depend on timing);
 *          - preconditioners: a diagonal divide, and a level-scheduled sparse
 *            triangular solve (all rows of a level at once);
 *          - the quasi-QR: Cholesky QR done twice (CholeskyQR2, Fukaya et al. 2014)
 *            with the bilinear form x.' y in place of x' y; when a pass loses more
 *            than 8 digits to cancellation (a nearly rank-deficient block), that QR is
 *            done on the host by modified Gram-Schmidt instead.
 *          A callback preconditioner is applied on the host. Complex values are
 *          double2 on the device. The context is process-wide; solves are not meant to
 *          run concurrently from several threads.
 */

#ifndef BLIT_BLQMR_OCL_HPP
#define BLIT_BLQMR_OCL_HPP

#ifndef BLIT_BLQMR_CORE_DEFINED
    #error "define BLIT_OPENCL and include blit_blqmr.hpp instead of blit_blqmr_ocl.hpp"
#endif

#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(_WIN32)
    #include <windows.h>
    #define BLIT_CL_CALL __stdcall
#else
    #include <dlfcn.h>
    #define BLIT_CL_CALL
#endif

namespace blit {
namespace ocl {

/*===========================================================================*/
/*  The OpenCL 1.2 entry points, loaded at run time                          */
/*===========================================================================*/

typedef std::int32_t cl_int;
typedef std::uint32_t cl_uint;
typedef std::uint64_t cl_ulong;
typedef struct _cl_platform_id* cl_platform_id;
typedef struct _cl_device_id* cl_device_id;
typedef struct _cl_context* cl_context;
typedef struct _cl_command_queue* cl_command_queue;
typedef struct _cl_mem* cl_mem;
typedef struct _cl_program* cl_program;
typedef struct _cl_kernel* cl_kernel;
typedef struct _cl_event* cl_event;

enum : cl_uint {
    PLATFORM_NAME = 0x0902, DEVICE_MAX_COMPUTE_UNITS = 0x1002, DEVICE_LOCAL_MEM_SIZE = 0x1023,
    DEVICE_NAME = 0x102B, DEVICE_EXTENSIONS = 0x1030, CONTEXT_PLATFORM = 0x1084, PROGRAM_BUILD_LOG = 0x1183
};
const cl_ulong DEVICE_TYPE_ALL = 0xFFFFFFFF, MEM_READ_WRITE = 1;

/** \brief Function pointers resolved from the ICD loader */
struct Api {
    cl_int (BLIT_CL_CALL* GetPlatformIDs)(cl_uint, cl_platform_id*, cl_uint*) = nullptr;
    cl_int (BLIT_CL_CALL* GetPlatformInfo)(cl_platform_id, cl_uint, std::size_t, void*, std::size_t*) = nullptr;
    cl_int (BLIT_CL_CALL* GetDeviceIDs)(cl_platform_id, cl_ulong, cl_uint, cl_device_id*, cl_uint*) = nullptr;
    cl_int (BLIT_CL_CALL* GetDeviceInfo)(cl_device_id, cl_uint, std::size_t, void*, std::size_t*) = nullptr;
    cl_context (BLIT_CL_CALL* CreateContext)(const std::intptr_t*, cl_uint, const cl_device_id*, void*, void*, cl_int*) = nullptr;
    cl_command_queue (BLIT_CL_CALL* CreateCommandQueue)(cl_context, cl_device_id, cl_ulong, cl_int*) = nullptr;
    cl_mem (BLIT_CL_CALL* CreateBuffer)(cl_context, cl_ulong, std::size_t, void*, cl_int*) = nullptr;
    cl_int (BLIT_CL_CALL* EnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, std::size_t, std::size_t, void*, cl_uint,
            const cl_event*, cl_event*) = nullptr;
    cl_int (BLIT_CL_CALL* EnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, std::size_t, std::size_t, const void*, cl_uint,
            const cl_event*, cl_event*) = nullptr;
    cl_program (BLIT_CL_CALL* CreateProgramWithSource)(cl_context, cl_uint, const char**, const std::size_t*, cl_int*) = nullptr;
    cl_int (BLIT_CL_CALL* BuildProgram)(cl_program, cl_uint, const cl_device_id*, const char*, void*, void*) = nullptr;
    cl_int (BLIT_CL_CALL* GetProgramBuildInfo)(cl_program, cl_device_id, cl_uint, std::size_t, void*, std::size_t*) = nullptr;
    cl_kernel (BLIT_CL_CALL* CreateKernel)(cl_program, const char*, cl_int*) = nullptr;
    cl_int (BLIT_CL_CALL* SetKernelArg)(cl_kernel, cl_uint, std::size_t, const void*) = nullptr;
    cl_int (BLIT_CL_CALL* EnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const std::size_t*, const std::size_t*,
            const std::size_t*, cl_uint, const cl_event*, cl_event*) = nullptr;
    cl_int (BLIT_CL_CALL* Finish)(cl_command_queue) = nullptr;
    cl_int (BLIT_CL_CALL* ReleaseMemObject)(cl_mem) = nullptr;
    cl_int (BLIT_CL_CALL* ReleaseKernel)(cl_kernel) = nullptr;
    cl_int (BLIT_CL_CALL* ReleaseProgram)(cl_program) = nullptr;
    cl_int (BLIT_CL_CALL* ReleaseCommandQueue)(cl_command_queue) = nullptr;
    cl_int (BLIT_CL_CALL* ReleaseContext)(cl_context) = nullptr;

    /** @brief Open the ICD loader and resolve the entry points; false if anything is missing */
    bool load() {
#if defined(_WIN32)
        void* lib = reinterpret_cast<void*>(LoadLibraryA("OpenCL.dll"));
        auto sym = [lib](const char* s) {
            return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), s));
        };
#else
#if defined(__APPLE__)
        void* lib = dlopen("/System/Library/Frameworks/OpenCL.framework/OpenCL", RTLD_LAZY | RTLD_LOCAL);
#else
        void* lib = dlopen("libOpenCL.so.1", RTLD_LAZY | RTLD_LOCAL);
        lib = lib ? lib : dlopen("libOpenCL.so", RTLD_LAZY | RTLD_LOCAL);
#endif
        auto sym = [lib](const char* s) {
            return dlsym(lib, s);
        };
#endif

        if (!lib) {
            return false;
        }

        bool ok = true;
        auto get = [&](auto & f, const char* name) {
            void* p = sym(name);
            ok = ok && p;
            std::memcpy(&f, &p, sizeof(p));
        };
        get(GetPlatformIDs, "clGetPlatformIDs");
        get(GetPlatformInfo, "clGetPlatformInfo");
        get(GetDeviceIDs, "clGetDeviceIDs");
        get(GetDeviceInfo, "clGetDeviceInfo");
        get(CreateContext, "clCreateContext");
        get(CreateCommandQueue, "clCreateCommandQueue");
        get(CreateBuffer, "clCreateBuffer");
        get(EnqueueReadBuffer, "clEnqueueReadBuffer");
        get(EnqueueWriteBuffer, "clEnqueueWriteBuffer");
        get(CreateProgramWithSource, "clCreateProgramWithSource");
        get(BuildProgram, "clBuildProgram");
        get(GetProgramBuildInfo, "clGetProgramBuildInfo");
        get(CreateKernel, "clCreateKernel");
        get(SetKernelArg, "clSetKernelArg");
        get(EnqueueNDRangeKernel, "clEnqueueNDRangeKernel");
        get(Finish, "clFinish");
        get(ReleaseMemObject, "clReleaseMemObject");
        get(ReleaseKernel, "clReleaseKernel");
        get(ReleaseProgram, "clReleaseProgram");
        get(ReleaseCommandQueue, "clReleaseCommandQueue");
        get(ReleaseContext, "clReleaseContext");
        return ok;
    }
};

inline void check(cl_int status, const char* what) {
    if (status != 0) {
        throw std::runtime_error(std::string(what) + " failed with OpenCL error " + std::to_string(status));
    }
}

/*===========================================================================*/
/*  Context, programs and buffers                                            */
/*===========================================================================*/

/**
 * \brief The process-wide OpenCL state for one device: the selected device (the
 * index-th device with cl_khr_fp64 over all platforms), a context, an in-order queue
 * and a cache of built kernels keyed by their source
 */
class Context {
  public:
    static Context& get(int index = 0) {
        static std::mutex mu;
        static std::map<int, Context*> all;     // kept until exit (not released at static destruction)
        std::lock_guard<std::mutex> lock(mu);
        Context*& c = all[index];

        if (!c) {
            c = new Context(index);
        }

        return *c;
    }

    bool ok() const {
        return queue_ != nullptr;
    }

    const std::string& why() const {
        return why_;
    }

    const std::string& name() const {
        return name_;
    }

    const Api& api() const {
        return api_;
    }

    cl_context context() const {
        return ctx_;
    }

    cl_command_queue queue() const {
        return queue_;
    }

    cl_uint compute_units() const {
        return cu_;
    }

    /** @brief The kernel "blit_k" of a program source, built once */
    cl_kernel kernel(const std::string& src) {
        auto it = kernels_.find(src);

        if (it != kernels_.end()) {
            return it->second;
        }

        cl_int st = 0;
        const char* s = src.c_str();
        const std::size_t len = src.size();
        cl_program prog = api_.CreateProgramWithSource(ctx_, 1, &s, &len, &st);
        check(st, "clCreateProgramWithSource");

        if (api_.BuildProgram(prog, 1, &dev_, "", nullptr, nullptr) != 0) {
            std::size_t n = 0;
            api_.GetProgramBuildInfo(prog, dev_, PROGRAM_BUILD_LOG, 0, nullptr, &n);
            std::string log(n, '\0');
            api_.GetProgramBuildInfo(prog, dev_, PROGRAM_BUILD_LOG, n, &log[0], nullptr);
            api_.ReleaseProgram(prog);
            throw std::runtime_error("OpenCL kernel build failed: " + log);
        }

        cl_kernel k = api_.CreateKernel(prog, "blit_k", &st);
        api_.ReleaseProgram(prog);      // the kernel keeps the program alive
        check(st, "clCreateKernel");
        kernels_[src] = k;
        return k;
    }

  private:
    explicit Context(int index) {
        if (!api_.load()) {
            why_ = "no OpenCL runtime (ICD loader) found";
            return;
        }

        cl_uint np = 0;

        if (api_.GetPlatformIDs(0, nullptr, &np) != 0 || np == 0) {
            why_ = "no OpenCL platform found";
            return;
        }

        std::vector<cl_platform_id> plats(np);
        api_.GetPlatformIDs(np, plats.data(), nullptr);
        int seen = 0;

        for (cl_platform_id p : plats) {
            cl_uint nd = 0;

            if (api_.GetDeviceIDs(p, DEVICE_TYPE_ALL, 0, nullptr, &nd) != 0 || nd == 0) {
                continue;
            }

            std::vector<cl_device_id> devs(nd);
            api_.GetDeviceIDs(p, DEVICE_TYPE_ALL, nd, devs.data(), nullptr);

            for (cl_device_id d : devs) {
                const std::string ext = info(d, DEVICE_EXTENSIONS);

                if (ext.find("cl_khr_fp64") == std::string::npos || seen++ != index) {
                    continue;
                }

                dev_ = d;
                name_ = info(d, DEVICE_NAME);
                api_.GetDeviceInfo(d, DEVICE_MAX_COMPUTE_UNITS, sizeof(cu_), &cu_, nullptr);
                const std::intptr_t props[] = {CONTEXT_PLATFORM, reinterpret_cast<std::intptr_t>(p), 0};
                cl_int st = 0;
                ctx_ = api_.CreateContext(props, 1, &dev_, nullptr, nullptr, &st);

                if (st != 0 || !ctx_) {
                    why_ = "clCreateContext failed (" + std::to_string(st) + ")";
                    ctx_ = nullptr;
                    return;
                }

                queue_ = api_.CreateCommandQueue(ctx_, dev_, 0, &st);

                if (st != 0) {
                    why_ = "clCreateCommandQueue failed (" + std::to_string(st) + ")";
                    queue_ = nullptr;
                }

                return;
            }
        }

        why_ = seen ? "OpenCL device index " + std::to_string(index) + " not found (" + std::to_string(seen) +
               " devices with double precision)" : "no OpenCL device with double precision (cl_khr_fp64)";
    }

    std::string info(cl_device_id d, cl_uint what) const {
        std::size_t n = 0;
        api_.GetDeviceInfo(d, what, 0, nullptr, &n);
        std::string s(n, '\0');

        if (n) {
            api_.GetDeviceInfo(d, what, n, &s[0], nullptr);
        }

        while (!s.empty() && s.back() == '\0') {
            s.pop_back();
        }

        return s;
    }

    Api api_;
    cl_device_id dev_ = nullptr;
    cl_context ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
    cl_uint cu_ = 0;
    std::string name_, why_;
    std::map<std::string, cl_kernel> kernels_;
};

/** \brief A device buffer (RAII) with blocking upload and download */
class Buffer {
  public:
    Buffer(Context& c, std::size_t bytes, const void* src = nullptr) : c_(&c), bytes_(std::max<std::size_t>(bytes, 8)) {
        cl_int st = 0;
        mem_ = c.api().CreateBuffer(c.context(), MEM_READ_WRITE, bytes_, nullptr, &st);
        check(st, "clCreateBuffer");

        if (src && bytes) {
            upload(src, bytes);
        }
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    ~Buffer() {
        c_->api().ReleaseMemObject(mem_);
    }

    void upload(const void* src, std::size_t bytes) {
        check(c_->api().EnqueueWriteBuffer(c_->queue(), mem_, 1, 0, bytes, src, 0, nullptr, nullptr), "clEnqueueWriteBuffer");
    }

    void download(void* dst, std::size_t bytes) const {
        check(c_->api().EnqueueReadBuffer(c_->queue(), mem_, 1, 0, bytes, dst, 0, nullptr, nullptr), "clEnqueueReadBuffer");
    }

    cl_mem mem() const {
        return mem_;
    }

  private:
    Context* c_;
    std::size_t bytes_;
    cl_mem mem_ = nullptr;
};

typedef std::shared_ptr<Buffer> BufPtr;

/** @brief Set kernel arguments in order: cl_mem, BufPtr, or a cl_ulong value */
struct Args {
    const Api& api;
    cl_kernel k;
    cl_uint slot = 0;

    Args& operator<<(cl_mem m) {
        check(api.SetKernelArg(k, slot++, sizeof(cl_mem), &m), "clSetKernelArg");
        return *this;
    }

    Args& operator<<(const BufPtr& b) {
        return *this << b->mem();
    }

    Args& operator<<(cl_ulong v) {
        check(api.SetKernelArg(k, slot++, sizeof(v), &v), "clSetKernelArg");
        return *this;
    }
};

/** @brief The type definitions and arithmetic every kernel starts with (T double or double2) */
inline std::string prelude(bool cplx) {
    std::string s = "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n";

    if (cplx) {
        s += "typedef double2 T;\n"
             "inline T MUL(T a, T b) { return (T)(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }\n"
             "inline T CONJ(T a) { return (T)(a.x, -a.y); }\n"
             "inline T DIV(T a, T b) {\n"
             "  if (fabs(b.x) >= fabs(b.y)) { const T r = (T)(b.y / b.x, b.x + b.y * (b.y / b.x));\n"
             "    return (T)((a.x + a.y * r.x) / r.y, (a.y - a.x * r.x) / r.y); }\n"
             "  const T r = (T)(b.x / b.y, b.x * (b.x / b.y) + b.y);\n"
             "  return (T)((a.x * r.x + a.y) / r.y, (a.y * r.x - a.x) / r.y);\n"
             "}\n"
             "#define ZERO ((T)(0, 0))\n";
    } else {
        s += "typedef double T;\n#define MUL(a, b) ((a) * (b))\n#define CONJ(a) (a)\n#define DIV(a, b) ((a) / (b))\n"
             "#define ZERO ((T)0)\n";
    }

    return s;
}

/** \brief A sparse matrix in compressed rows on the device */
struct CsrDev {
    BufPtr ptr, idx, val;
    BufPtr ptr32, idx32;                    // 32-bit copies for the products (when nnz < 2^32)
    std::uint64_t rows = 0, nnz = 0;
};

template<class T>
CsrDev csr_upload(Context& c, const CsrMatrix<T>& A) {
    CsrDev d;
    d.rows = A.n;
    d.nnz = A.nnz();
    d.ptr = std::make_shared<Buffer>(c, A.ptr.size() * 8, A.ptr.data());
    d.idx = std::make_shared<Buffer>(c, A.idx.size() * 8, A.idx.data());
    d.val = std::make_shared<Buffer>(c, A.val.size() * sizeof(T), A.val.data());

    if (d.nnz < (1ULL << 32) && d.rows < (1ULL << 32)) {
        const std::vector<std::uint32_t> p32(A.ptr.begin(), A.ptr.end()), i32(A.idx.begin(), A.idx.end());
        d.ptr32 = std::make_shared<Buffer>(c, std::max<std::size_t>(p32.size(), 1) * 4, p32.data());
        d.idx32 = std::make_shared<Buffer>(c, std::max<std::size_t>(i32.size(), 1) * 4, i32.data());
    }

    return d;
}

/**
 * \brief A sparse triangular matrix grouped by levels: a row's level is one more than
 * the highest level of the rows its unknown depends on, so all rows of a level are
 * solved at once
 */
struct TriDev {
    CsrDev a;
    BufPtr order;                           // the rows, level by level
    std::vector<std::uint64_t> level_off;   // where each level starts in order
};

template<class T>
TriDev tri_upload(Context& c, const CsrMatrix<T>& M, bool lower) {
    TriDev t;
    const std::uint64_t n = M.n;
    t.a = csr_upload(c, M);
    std::vector<std::uint64_t> level(n, 0);
    std::uint64_t top = 0;

    for (std::uint64_t q = 0; q < n; ++q) {
        const std::uint64_t r = lower ? q : n - 1 - q;
        std::uint64_t lv = 0;

        for (std::int64_t k = M.ptr[r]; k < M.ptr[r + 1]; ++k) {
            const std::uint64_t col = static_cast<std::uint64_t>(M.idx[k]);

            if (col != r) {
                lv = std::max(lv, level[col] + 1);
            }
        }

        level[r] = lv;
        top = std::max(top, lv);
    }

    t.level_off.assign(n ? top + 2 : 1, 0);

    for (std::uint64_t r = 0; r < n; ++r) {
        ++t.level_off[level[r] + 1];
    }

    for (std::size_t l = 1; l < t.level_off.size(); ++l) {
        t.level_off[l] += t.level_off[l - 1];
    }

    std::vector<std::uint64_t> order(std::max<std::uint64_t>(1, n)), next(t.level_off.begin(), t.level_off.end() - 1);

    for (std::uint64_t r = 0; r < n; ++r) {
        order[next[level[r]]++] = r;
    }

    t.order = std::make_shared<Buffer>(c, order.size() * 8, order.data());
    return t;
}

} // namespace ocl

namespace detail {

/*===========================================================================*/
/*  The device backend                                                       */
/*===========================================================================*/

/** \brief The block operations of solve() on the OpenCL device (see the file header) */
template<class T>
struct DevOps {
    static constexpr std::size_t max_cols = 64;   ///< the widest block of one device solve (private arrays of MM)
    static constexpr bool cplx = !std::is_same<T, double>::value;
    typedef ocl::cl_kernel cl_kernel_t;
    typedef ocl::cl_ulong cl_ulong;

    struct M {
        ocl::BufPtr buf;
    };

    /** \brief A preconditioner factor: 0 on the host, 1 a diagonal, 2 a triangular matrix */
    struct Factor {
        int type = 0;
        ocl::BufPtr d;
        ocl::TriDev tri;
    };

    ocl::Context& ctx;
    ocl::BufPtr xt;   ///< scratch: the row-major copy of a block for the sparse products
    const PrecondSetup<T>& P;
    std::size_t n = 0, m = 0;
    bool dense = false;
    ocl::CsrDev csr;
    ocl::BufPtr Ad;
    Factor f1, f2;
    int launches = 0, syncs = 0, host_qr = 0;
    ocl::BufPtr qnorm_of;                   // the last quasi-QR's q, and its column norms
    std::vector<double> qnorm;

    DevOps(const Operator<T>& op, const PrecondSetup<T>& pre, int device) : ctx(ocl::Context::get(device)), P(pre), n(op.n) {
        if (op.sp) {
            csr = ocl::csr_upload(ctx, *op.sp);
        } else {
            dense = true;
            Ad = std::make_shared<ocl::Buffer>(ctx, n * n * sizeof(T), op.dense);
        }

        if (P.isprecond == 1 || P.isprecond == 2) {
            set_factor(f1, 1, P.k1);
        }

        if (P.isprecond == 2) {
            set_factor(f2, 2, P.k2);
        }
    }

    void set_factor(Factor& f, int which, int kind) {
        const Preconditioner<T>& p = *P.p;

        if (p.kind == Preconditioner<T>::diagonal) {
            const std::vector<T>& d = which == 2 ? p.d2 : p.d1;
            f.type = 1;
            f.d = std::make_shared<ocl::Buffer>(ctx, n * sizeof(T), d.data());
        } else if (p.kind == Preconditioner<T>::factors) {
            f.type = 2;     // a diagonal factor is solved as a (one-level) triangular one
            f.tri = ocl::tri_upload(ctx, which == 2 ? p.M2 : p.M1, kind != 3);
        }
    }

    Result<T> run(const Blk<T>& B, const Blk<T>& x0, bool x0_zero, double tol, int maxit, bool quasires, bool rankcheck,
                  bool talk) {
        m = B.c;
        launches = syncs = host_qr = 0;
        qnorm_of.reset();
        Result<T> r = solve<T>(*this, B, x0, x0_zero, tol, maxit, P.isprecond, quasires, rankcheck, talk);
        r.device = true;
        r.launches = launches;
        r.syncs = syncs;
        r.host_qr = host_qr;
        return r;
    }

    std::size_t bytes() const {
        return std::max<std::size_t>(1, n * m) * sizeof(T);
    }

    M fresh() {
        return M{std::make_shared<ocl::Buffer>(ctx, bytes())};
    }

    ocl::BufPtr put(const void* src, std::size_t nb) {
        return std::make_shared<ocl::Buffer>(ctx, nb, src);
    }

    M upload(const Blk<T>& b) {
        return M{put(b.a.data(), b.a.size() * sizeof(T))};
    }

    Blk<T> download(const M& x) {
        Blk<T> b(n, m);
        x.buf->download(b.a.data(), b.a.size() * sizeof(T));
        ++syncs;
        return b;
    }

    std::string prelude() const {
        return ocl::prelude(cplx) + "#define MM " + std::to_string(m) + "\n";
    }

    ocl::Args args(cl_kernel_t k) {
        return ocl::Args{ctx.api(), k};
    }

    void launch(cl_kernel_t k, std::size_t items, std::size_t local = 64) {
        items = std::max<std::size_t>(items, 1);
        const std::size_t global = ((items + local - 1) / local) * local;
        ocl::check(ctx.api().EnqueueNDRangeKernel(ctx.queue(), k, 1, nullptr, &global, &local, 0, nullptr, nullptr),
                   "clEnqueueNDRangeKernel");
        ++launches;
    }

    /**
     * @brief Y = A X: compressed rows, or the tiled gemm for a dense A. L work items share a
     * row (coalesced loads of its values and column indices) and each accumulates a chunk of
     * CB columns, so A is read once per chunk rather than once per column; the L partial
     * sums are added in local memory
     */
    M apply(const M& x) {
        M y = fresh();

        if (dense) {
            gemm(x, y);
            return y;
        }

        const bool i32 = csr.idx32 != nullptr;
        const std::uint64_t avg = csr.rows ? (csr.nnz + csr.rows - 1) / csr.rows : 1;
        std::size_t L = 1;

        // as many items per row as the largest power of two not above the mean row length (up to 32)
        while (L < 32 && 2 * L <= avg) {
            L *= 2;
        }

        const std::size_t CB = std::min<std::size_t>(m, 32768 / (256 * sizeof(T)));
        const std::string I = i32 ? "uint" : "ulong";
        const std::string s = prelude() + "#define L " + std::to_string(L) + "\n#define CB " + std::to_string(CB) + "\n"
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

        // the block by rows (n x m, row-major), so that a row's m values share cache lines
        if (!xt) {
            xt = fresh().buf;
        }

        cl_kernel_t kt = ctx.kernel(prelude() + "__kernel void blit_k(__global const T* X, __global T* Xt, const ulong n) {\n"
                                    "  const ulong g = get_global_id(0); if (g >= n * MM) return;\n"
                                    "  const ulong i = g / MM, c = g % MM;\n"
                                    "  Xt[g] = X[i + c * n];\n}\n");
        args(kt) << x.buf->mem() << xt->mem() << cl_ulong(csr.rows);
        launch(kt, csr.rows * m, 256);
        cl_kernel_t k = ctx.kernel(s);
        args(k) << (i32 ? csr.ptr32 : csr.ptr) << (i32 ? csr.idx32 : csr.idx) << csr.val << xt->mem() << y.buf->mem()
                << cl_ulong(csr.rows);
        const std::size_t rpg = 256 / L;
        std::size_t groups = static_cast<std::size_t>((csr.rows + rpg - 1) / rpg);
        const std::size_t cap = static_cast<std::size_t>(ctx.compute_units()) * 64;

        if (cap && groups > cap) {
            groups = cap;
        }

        launch(k, groups * 256, 256);
        return y;
    }

    /** @brief Y (n x m) = A (n x n) X (n x m): 64 x 64 tiles, 16 x 16 items with 4 x 4 results each */
    void gemm(const M& x, M& y) {
        const std::string s = prelude() +
                              "__kernel __attribute__((reqd_work_group_size(16, 16, 1)))\n"
                              "void blit_k(const ulong m, const ulong n, const ulong k, __global const T* A, __global const T* B,\n"
                              "            __global T* C) {\n"
                              "  __local T As[16][65];\n"
                              "  __local T Bs[16][65];\n"
                              "  const int tx = get_local_id(0), ty = get_local_id(1), lid = ty * 16 + tx;\n"
                              "  const ulong i0 = get_group_id(0) * 64, j0 = get_group_id(1) * 64;\n"
                              "  T acc[4][4];\n"
                              "  for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) acc[r][c] = ZERO;\n"
                              "  for (ulong k0 = 0; k0 < k; k0 += 16) {\n"
                              "    for (int l = 0; l < 4; ++l) {\n"
                              "      const int id = lid + 256 * l;\n"
                              "      { const int ii = id % 64, kk = id / 64; const ulong gi = i0 + ii, gk = k0 + kk;\n"
                              "        As[kk][ii] = (gi < m && gk < k) ? A[gi + gk * m] : ZERO; }\n"
                              "      { const int kk = id % 16, jj = id / 16; const ulong gk = k0 + kk, gj = j0 + jj;\n"
                              "        Bs[kk][jj] = (gk < k && gj < n) ? B[gk + gj * k] : ZERO; }\n"
                              "    }\n"
                              "    barrier(CLK_LOCAL_MEM_FENCE);\n"
                              "    for (int kk = 0; kk < 16; ++kk) {\n"
                              "      T a[4], b[4];\n"
                              "      for (int r = 0; r < 4; ++r) a[r] = As[kk][tx + 16 * r];\n"
                              "      for (int c = 0; c < 4; ++c) b[c] = Bs[kk][ty + 16 * c];\n"
                              "      for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) acc[r][c] += MUL(a[r], b[c]);\n"
                              "    }\n"
                              "    barrier(CLK_LOCAL_MEM_FENCE);\n"
                              "  }\n"
                              "  for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) {\n"
                              "    const ulong gi = i0 + tx + 16 * r, gj = j0 + ty + 16 * c;\n"
                              "    if (gi < m && gj < n) C[gi + gj * m] = acc[r][c];\n"
                              "  }\n"
                              "}\n";
        cl_kernel_t k = ctx.kernel(s);
        args(k) << cl_ulong(n) << cl_ulong(m) << cl_ulong(n) << Ad << x.buf << y.buf;
        const std::size_t global[2] = {((n + 63) / 64) * 16, ((m + 63) / 64) * 16}, local[2] = {16, 16};
        ocl::check(ctx.api().EnqueueNDRangeKernel(ctx.queue(), k, 2, nullptr, global, local, 0, nullptr, nullptr),
                   "clEnqueueNDRangeKernel");
        ++launches;
    }

    /** @brief M1 \ X (which 1), M2 \ X (which 2), or the callback (which 3, on the host) */
    M pre(int which, const M& x) {
        const Factor& f = which == 2 ? f2 : f1;

        if (which == 3 || f.type == 0) {
            const Blk<T> xh = download(x);
            Blk<T> yh(n, m);
            P.apply(which, xh.a.data(), yh.a.data(), n, m);
            return upload(yh);
        }

        M y = fresh();

        if (f.type == 1) {
            cl_kernel_t k = ctx.kernel(prelude() +
                                       "__kernel void blit_k(const ulong n, __global const T* d, __global const T* X, __global T* Y) {\n"
                                       "  const ulong i = get_global_id(0); if (i >= n) return;\n"
                                       "  const T di = d[i];\n"
                                       "  for (int c = 0; c < MM; ++c) Y[i + c * n] = DIV(X[i + c * n], di);\n"
                                       "}\n");
            args(k) << cl_ulong(n) << f.d << x.buf << y.buf;
            launch(k, n);
            return y;
        }

        // level-scheduled triangular solve, all m columns of a level in one launch
        cl_kernel_t k = ctx.kernel(prelude() +
                                   "__kernel void blit_k(__global const ulong* ptr, __global const ulong* idx, __global const T* val,\n"
                                   "    __global const ulong* order, const ulong first, const ulong count, const ulong n,\n"
                                   "    __global const T* B, __global T* X) {\n"
                                   "  const ulong g = get_global_id(0);\n"
                                   "  if (g >= count * MM) return;\n"
                                   "  const ulong r = order[first + g % count], c = g / count;\n"
                                   "  __global const T* b = B + c * n;\n"
                                   "  __global T* x = X + c * n;\n"
                                   "  T s = b[r], d = ZERO;\n"
                                   "  for (ulong q = ptr[r]; q < ptr[r + 1]; ++q) {\n"
                                   "    const ulong j = idx[q];\n"
                                   "    if (j == r) d = val[q]; else s -= MUL(val[q], x[j]);\n"
                                   "  }\n"
                                   "  x[r] = DIV(s, d);\n"
                                   "}\n");

        for (std::size_t l = 0; l + 1 < f.tri.level_off.size(); ++l) {
            const cl_ulong first = f.tri.level_off[l], count = f.tri.level_off[l + 1] - f.tri.level_off[l];

            if (count == 0) {
                continue;
            }

            args(k) << f.tri.a.ptr << f.tri.a.idx << f.tri.a.val << f.tri.order << first << count << cl_ulong(n) << x.buf << y.buf;
            launch(k, count * m);
        }

        return y;
    }

    /** @brief y (fresh, or y itself when accumulating) = [y +] sum of x_t s_t, one work item per row */
    void comb_into(M& y, bool accumulate, std::initializer_list<std::pair<const M*, const Blk<T>*>> terms) {
        const std::size_t K = terms.size(), mm = m * m;
        std::vector<T> S(K * mm);
        std::string body = prelude() + "__kernel void blit_k(const ulong n, __global const T* S, __global T* Y";

        for (std::size_t t = 0; t < K; ++t) {
            body += ", __global const T* X" + std::to_string(t);
        }

        body += ") {\n  const ulong i = get_global_id(0); if (i >= n) return;\n  T o[MM];\n"
                "  for (int c = 0; c < MM; ++c) o[c] = " + std::string(accumulate ? "Y[i + c * n]" : "ZERO") + ";\n";

        for (std::size_t t = 0; t < K; ++t) {
            const std::string ts = std::to_string(t);
            body += "  for (int j = 0; j < MM; ++j) { const T x = X" + ts + "[i + j * n];\n"
                    "    for (int c = 0; c < MM; ++c) o[c] += MUL(x, S[" + std::to_string(t * mm) + " + j + c * MM]); }\n";
        }

        body += "  for (int c = 0; c < MM; ++c) Y[i + c * n] = o[c];\n}\n";
        std::size_t t = 0;

        for (const auto& term : terms) {
            std::copy(term.second->a.begin(), term.second->a.end(), S.begin() + t * mm);
            ++t;
        }

        const ocl::BufPtr sb = put(S.data(), S.size() * sizeof(T));
        cl_kernel_t k = ctx.kernel(body);
        ocl::Args a = args(k);
        a << cl_ulong(n) << sb << y.buf;

        for (const auto& term : terms) {
            a << term.first->buf;
        }

        launch(k, n);
    }

    void acc(M& y, std::initializer_list<std::pair<const M*, const Blk<T>*>> terms) {
        comb_into(y, true, terms);
    }

    M comb(std::initializer_list<std::pair<const M*, const Blk<T>*>> terms) {
        M y = fresh();
        comb_into(y, false, terms);
        return y;
    }

    M minus(const M& x, const M& y) {
        const Blk<T> I = Blk<T>::eye(m), nI = neg(I);
        return comb({{&x, &I}, {&y, &nI}});
    }

    /**
     * @brief x.' y (bil) or x' x (otherwise), m x m; with herm, x' x as well. A work group
     * stages a chunk of rows of x and y in local memory. With up to 256 entries (parts), each
     * entry has R = 256 / parts items which split the chunk's rows; with more (m > 16, or
     * m > 11 with herm), each item accumulates K = ceil(parts / 256) entries over all rows.
     * The groups' partial sums are added on the host in a fixed order
     */
    Blk<T> gram(const M& x, const M& y, bool bil, Blk<T>* herm = nullptr) {
        const std::size_t mm = m * m, parts = herm ? 2 * mm : mm, R = std::max<std::size_t>(1, 256 / parts);
        const std::size_t K = (parts + 255) / 256;
        const std::size_t ch = std::min<std::size_t>(256, 32768 / (2 * m * sizeof(T)));
        const std::size_t groups = std::min<std::size_t>(std::max<std::size_t>((n + ch - 1) / ch, 1), 224);
        const std::string term = herm ? "e < MM * MM ? MUL(xs[r + a * CH], ys[r + b * CH]) : MUL(CONJ(xs[r + a * CH]), xs[r + b * CH])" :
                                 bil ? "MUL(xs[r + a * CH], ys[r + b * CH])" : "MUL(CONJ(xs[r + a * CH]), xs[r + b * CH])";
        const std::string load = std::string("  const ulong G = get_num_groups(0);\n") +
                                 "  for (ulong c0 = get_group_id(0) * CH; c0 < n; c0 += G * CH) {\n"
                                 "    const int rows = (int)min((ulong)CH, n - c0);\n"
                                 "    for (int q = lid; q < rows * MM; q += 256) {\n"
                                 "      const int r = q % rows, c = q / rows;\n"
                                 "      xs[r + c * CH] = X[c0 + r + c * n];\n" +
                                 std::string(bil ? "      ys[r + c * CH] = Y[c0 + r + c * n];\n" : "") +
                                 "    }\n"
                                 "    barrier(CLK_LOCAL_MEM_FENCE);\n";
        std::string body = prelude() + "#define CH " + std::to_string(ch) + "\n#define R " + std::to_string(R) +
                           "\n#define K " + std::to_string(K) + "\n#define PARTS " + std::to_string(parts) + "\n"
                           "__kernel __attribute__((reqd_work_group_size(256, 1, 1)))\n"
                           "void blit_k(const ulong n, __global const T* X, __global const T* Y, __global T* P) {\n"
                           "  __local T xs[CH * MM], ys[CH * MM];\n";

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
                    "    P[get_group_id(0) * PARTS + e] = t;\n"
                    "  }\n"
                    "}\n";
        } else {
            body += "  const int lid = get_local_id(0);\n"
                    "  T acc[K];\n"
                    "  for (int k = 0; k < K; ++k) acc[k] = ZERO;\n" + load +
                    "    for (int k = 0; k < K; ++k) {\n"
                    "      const int e = lid + 256 * k, a = e % MM, b = (e / MM) % MM;\n"
                    "      if (e < PARTS) for (int r = 0; r < rows; ++r) acc[k] += " + term + ";\n"
                    "    }\n"
                    "    barrier(CLK_LOCAL_MEM_FENCE);\n"
                    "  }\n"
                    "  for (int k = 0; k < K; ++k) {\n"
                    "    const int e = lid + 256 * k;\n"
                    "    if (e < PARTS) P[get_group_id(0) * PARTS + e] = acc[k];\n"
                    "  }\n"
                    "}\n";
        }

        const ocl::BufPtr Pb = std::make_shared<ocl::Buffer>(ctx, groups * parts * sizeof(T));
        cl_kernel_t k = ctx.kernel(body);
        args(k) << cl_ulong(n) << x.buf << (bil ? y.buf : x.buf) << Pb;
        launch(k, groups * 256, 256);
        std::vector<T> ps(groups * parts);
        Pb->download(ps.data(), ps.size() * sizeof(T));
        ++syncs;
        Blk<T> g(m, m);

        if (herm) {
            *herm = Blk<T>(m, m);
        }

        for (std::size_t q = 0; q < groups; ++q) {
            for (std::size_t e = 0; e < mm; ++e) {
                g.a[e] += ps[q * parts + e];

                if (herm) {
                    herm->a[e] += ps[q * parts + mm + e];
                }
            }
        }

        return g;
    }

    Blk<T> tdot(const M& x, const M& y) {
        return gram(x, y, true);
    }

    std::vector<double> colnorms(const M& x) {
        if (x.buf == qnorm_of) {
            return qnorm;           // computed with the quasi-QR that made x
        }

        const Blk<T> h = gram(x, x, false);
        std::vector<double> o(m);

        for (std::size_t j = 0; j < m; ++j) {
            o[j] = std::isnan(std::real(h(j, j))) ? NAN : std::sqrt(std::max(0.0, std::real(h(j, j))));
        }

        return o;
    }

    /** @brief The largest column norm of x s, from the Hermitian Gram matrix of x */
    double max_colnorm_of(const M& x, const Blk<T>& s) {
        const Blk<T> h = gram(x, x, false);
        const Blk<T> hs = mul(h, s);
        double best = 0;

        for (std::size_t j = 0; j < s.c; ++j) {
            T t(0);

            for (std::size_t i = 0; i < m; ++i) {
                t += conj_of(s(i, j)) * hs(i, j);
            }

            const double v = std::real(t);

            if (std::isnan(v)) {
                return NAN;
            }

            best = std::max(best, std::sqrt(std::max(0.0, v)));
        }

        return best;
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
            dead[k] = !(std::abs(rk) > 1e-14);

            // (a column that is zero to begin with is the only vanishing one trusted here)
            if (std::isnan(std::abs(rk)) || (std::abs(G(k, k)) > 1e-28 && std::abs(s) < 1e-8 * std::abs(G(k, k)))) {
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
        Blk<T> G, R1, W1, R2, W2;
        std::vector<bool> d1, d2;
        auto on_host = [&]() {
            Blk<T> qh;
            detail::qqr(download(a), qh, r);
            q = upload(qh);
            ++host_qr;
        };
        G = gram(a, a, true);

        if (!quasi_chol(G, m, R1, W1, d1)) {
            on_host();
            return;
        }

        const M q1 = comb({{&a, &W1}});
        const bool both = 2 * m * m <= 256;
        Blk<T> H;
        G = gram(q1, q1, true, both ? &H : nullptr);

        // the first pass is good enough when q1 is nearly orthonormal in the bilinear form
        // (the second pass then gives full accuracy); otherwise the host's Gram-Schmidt
        double dev = 0;

        for (std::size_t j = 0; j < m; ++j) {
            for (std::size_t i = 0; i < m; ++i) {
                if (!d1[i] && !d1[j]) {
                    dev = std::max(dev, static_cast<double>(std::abs(G(i, j) - (i == j ? T(1) : T(0)))));
                }
            }
        }

        if (!(dev < 1e-6) || !quasi_chol(G, m, R2, W2, d2)) {
            on_host();
            return;
        }

        for (std::size_t k = 0; k < m; ++k) {
            if (d1[k] || d2[k]) {
                // a vanished column: q_k = 0 and R keeps the first pass's diagonal, as qqr() does
                for (std::size_t j = 0; j < m; ++j) {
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
            qnorm.assign(m, 0.0);

            for (std::size_t k = 0; k < m; ++k) {
                T t(0);

                for (std::size_t i = 0; i < m; ++i) {
                    t += conj_of(W2(i, k)) * hw(i, k);
                }

                qnorm[k] = std::sqrt(std::max(0.0, std::real(t)));
            }

            qnorm_of = q.buf;
        }
    }
};

} // namespace detail
} // namespace blit

#endif // BLIT_BLQMR_OCL_HPP

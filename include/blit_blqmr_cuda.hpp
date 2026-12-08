/**
 * @file blit_blqmr_cuda.hpp
 * @brief CUDA backend of the header-only block QMR solver (blit_blqmr.hpp)
 *
 * Blit - An open-source library for block iterative sparse linear solvers
 *
 * @copyright Copyright 2011,2026 Qianqian Fang <q.fang at neu.edu>
 * @license BSD or GPL, see LICENSE_*.txt for more details
 *
 * @details Defining BLIT_CUDA before including blit_blqmr.hpp adds this backend; link
 *          with -lcudart -lcublas -lcusparse (no CUDA compiler is needed: every device
 *          operation is a CUDA library call). The recurrence and the quasi-QR are those of
 *          the OpenCL backend (GpuOpsBase); the n x m blocks stay on the device:
 *          - A * X: cusparseSpMM on compressed rows (32-bit indices when they fit; a wide
 *            block over many rows by rows, with cublas transposes), or cublas gemm for a
 *            dense A;
 *          - combinations X1 S1 + X2 S2 + X3 S3: with column groups up to 8 wide, the
 *            backends' shared one-pass kernel (kern::comb_src); otherwise cublas gemm per
 *            term (with column groups, a strided batched gemm over the groups' diagonal
 *            blocks); the m x m matrices travel through a pinned staging ring, so an upload
 *            does not wait for the work queued before it;
 *          - preconditioners: a diagonal by cublas dgmm, triangular factors by cusparseSpSM;
 *            a callback on the host.
 *          - the Gram products X.' Y, X' X by the backends' shared reduction kernel
 *            (kern::gram_plan) and a second kernel that adds its partial sums, compiled at
 *            run time with NVRTC (also link -lnvrtc -lcuda); cublas gemm for wide blocks
 *            over very long columns. Column groups get their diagonal blocks only, all
 *            groups of full width from one launch.
 *          Select it with Options::gpu = true and Options::gpuapi = 2 (or 0 when OpenCL is
 *          not compiled in; with both, 0 prefers CUDA).
 */

#ifndef BLIT_BLQMR_CUDA_HPP
#define BLIT_BLQMR_CUDA_HPP

#ifndef BLIT_BLQMR_CORE_DEFINED
    #error "define BLIT_CUDA and include blit_blqmr.hpp instead of blit_blqmr_cuda.hpp"
#endif

#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <nvrtc.h>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace blit {
namespace cuda {

inline void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

inline void check(cublasStatus_t e, const char* what) {
    if (e != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string(static_cast<int>(e)));
    }
}

inline void check(CUresult e, const char* what) {
    if (e != CUDA_SUCCESS) {
        const char* msg = nullptr;
        cuGetErrorString(e, &msg);
        throw std::runtime_error(std::string(what) + ": " + (msg ? msg : "CUDA driver error"));
    }
}

inline void check(nvrtcResult e, const char* what) {
    if (e != NVRTC_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": " + nvrtcGetErrorString(e));
    }
}

/**
 * @brief The CUDA spelling of the OpenCL C the shared kernels are written in (kern::), and
 * T, MUL, CONJ, DIV, ZERO for double, float or their complex (double2, float2)
 */
inline std::string prelude(bool cplx, bool single = false) {
    std::string s = "typedef unsigned long long ulong;\ntypedef unsigned int uint;\n"
                    "#define __kernel extern \"C\" __global__\n#define __global\n#define __local __shared__\n"
                    "#define get_local_id(d) threadIdx.x\n#define get_group_id(d) ((ulong)blockIdx.x)\n"
                    "#define get_num_groups(d) ((ulong)gridDim.x)\n#define get_local_size(d) blockDim.x\n"
                    "#define get_global_id(d) ((ulong)blockIdx.x * blockDim.x + threadIdx.x)\n"
                    "#define get_global_size(d) ((ulong)gridDim.x * blockDim.x)\n"
                    "#define barrier(f) __syncthreads()\n";
    s += single ? "typedef float REAL;\n#define MK2 make_float2\n" : "typedef double REAL;\n#define MK2 make_double2\n";

    if (cplx) {
        s += single ? "typedef float2 T;\n" : "typedef double2 T;\n";
        s += "__device__ inline T operator+(T a, T b) { return MK2(a.x + b.x, a.y + b.y); }\n"
             "__device__ inline T operator-(T a, T b) { return MK2(a.x - b.x, a.y - b.y); }\n"
             "__device__ inline T& operator+=(T& a, T b) { a.x += b.x; a.y += b.y; return a; }\n"
             "__device__ inline T& operator-=(T& a, T b) { a.x -= b.x; a.y -= b.y; return a; }\n"
             "__device__ inline T MUL(T a, T b) { return MK2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }\n"
             "__device__ inline T CONJ(T a) { return MK2(a.x, -a.y); }\n"
             "__device__ inline T DIV(T a, T b) {\n"
             "  if (fabs(b.x) >= fabs(b.y)) { const REAL r = b.y / b.x, d = b.x + b.y * r;\n"
             "    return MK2((a.x + a.y * r) / d, (a.y - a.x * r) / d); }\n"
             "  const REAL r = b.x / b.y, d = b.x * r + b.y;\n"
             "  return MK2((a.x * r + a.y) / d, (a.y * r - a.x) / d);\n"
             "}\n"
             "#define ZERO MK2(0, 0)\n";
    } else {
        s += "typedef REAL T;\n#define MUL(a, b) ((a) * (b))\n#define CONJ(a) (a)\n#define DIV(a, b) ((a) / (b))\n"
             "#define ZERO ((T)0)\n";
    }

    return s;
}

inline void check(cusparseStatus_t e, const char* what) {
    if (e != CUSPARSE_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": " + cusparseGetErrorString(e));
    }
}

/**
 * @brief Released device allocations by device and size, reused by the next Buffer of that
 * size: cudaFree waits for the whole device. All work of a device runs on one stream, so a
 * block released while queued kernels still read it is only rewritten after them
 */
inline std::map<std::pair<int, std::size_t>, std::vector<void*>>& pool() {
    static std::map<std::pair<int, std::size_t>, std::vector<void*>> p;
    return p;
}

/** \brief A device allocation (RAII; returned to the pool) */
struct Buffer {
    void* p = nullptr;
    std::size_t bytes = 0;
    int dev = 0;

    explicit Buffer(std::size_t nb, const void* src = nullptr) : bytes(std::max<std::size_t>(nb, 8)) {
        check(cudaGetDevice(&dev), "cudaGetDevice");
        std::vector<void*>& freelist = pool()[ {dev, bytes}];

        if (!freelist.empty()) {
            p = freelist.back();
            freelist.pop_back();
        } else {
            check(cudaMalloc(&p, bytes), "cudaMalloc");
        }

        if (src && nb) {
            check(cudaMemcpy(p, src, nb, cudaMemcpyHostToDevice), "cudaMemcpy");
        }
    }

    ~Buffer() {
        if (p) {
            pool()[ {dev, bytes}].push_back(p);
        }
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void download(void* dst, std::size_t nb) const {
        check(cudaMemcpy(dst, p, nb, cudaMemcpyDeviceToHost), "cudaMemcpy");
    }
};

typedef std::shared_ptr<Buffer> BufPtr;

/**
 * \brief One CUDA device: a stream, the cuBLAS and cuSPARSE handles, and a ring of pinned
 * staging slots for the small matrices of the recurrence
 */
class Context {
  public:
    static Context& get(int device) {
        static std::map<int, std::unique_ptr<Context>> all;
        std::unique_ptr<Context>& c = all[device];

        if (!c) {
            c.reset(new Context(device));
        }

        return *c;
    }

    bool ok() const {
        return ok_;
    }
    const std::string& why() const {
        return why_;
    }
    const std::string& name() const {
        return name_;
    }
    int device() const {
        return dev_;
    }
    int sms() const {
        return sms_;
    }
    cudaStream_t stream() const {
        return stream_;
    }
    cublasHandle_t blas() const {
        return blas_;
    }
    cusparseHandle_t sparse() const {
        return sparse_;
    }

    void use() const {
        check(cudaSetDevice(dev_), "cudaSetDevice");
    }

    /** @brief The kernel blit_k of an OpenCL-dialect source (prelude added), compiled once with NVRTC */
    CUfunction kernel(const std::string& src) {
        CUfunction& f = kernels_[src];

        if (f) {
            return f;
        }

        std::string code = src;
        const std::string attr = "__attribute__((reqd_work_group_size(256, 1, 1)))";

        for (std::size_t at = code.find(attr); at != std::string::npos; at = code.find(attr)) {
            code.replace(at, attr.size(), "__launch_bounds__(256)");
        }

        // the device's own architecture when NVRTC knows it: machine code (no driver JIT, so a
        // driver older than NVRTC works); else PTX for the newest architecture NVRTC knows
        int narch = 0, best = 0;
        bool exact = false;
        check(nvrtcGetNumSupportedArchs(&narch), "nvrtcGetNumSupportedArchs");
        std::vector<int> archs(static_cast<std::size_t>(std::max(narch, 1)));
        check(nvrtcGetSupportedArchs(archs.data()), "nvrtcGetSupportedArchs");

        for (int a : archs) {
            exact = exact || a == cc_;
            best = a <= cc_ ? std::max(best, a) : best;
        }

        nvrtcProgram prog;
        check(nvrtcCreateProgram(&prog, code.c_str(), "blit_k.cu", 0, nullptr, nullptr), "nvrtcCreateProgram");
        const std::string arch = exact ? "--gpu-architecture=sm_" + std::to_string(cc_) :
                                 "--gpu-architecture=compute_" + std::to_string(best ? best : cc_);
        const char* opts[] = {arch.c_str(), "--fmad=false"};
        const nvrtcResult r = nvrtcCompileProgram(prog, 2, opts);

        if (r != NVRTC_SUCCESS) {
            std::size_t nlog = 0;
            nvrtcGetProgramLogSize(prog, &nlog);
            std::string log(nlog, ' ');
            nvrtcGetProgramLog(prog, &log[0]);
            nvrtcDestroyProgram(&prog);
            throw std::runtime_error("NVRTC: " + log);
        }

        std::size_t nbin = 0;
        std::string bin;

        if (exact) {
            check(nvrtcGetCUBINSize(prog, &nbin), "nvrtcGetCUBINSize");
            bin.assign(nbin, ' ');
            check(nvrtcGetCUBIN(prog, &bin[0]), "nvrtcGetCUBIN");
        } else {
            check(nvrtcGetPTXSize(prog, &nbin), "nvrtcGetPTXSize");
            bin.assign(nbin, ' ');
            check(nvrtcGetPTX(prog, &bin[0]), "nvrtcGetPTX");
        }

        nvrtcDestroyProgram(&prog);
        CUmodule mod;
        check(cuModuleLoadData(&mod, bin.data()), "cuModuleLoadData");
        modules_.push_back(mod);
        check(cuModuleGetFunction(&f, mod, "blit_k"), "cuModuleGetFunction");
        return f;
    }

    /** @brief Launch a kernel on the stream: groups x 256 threads */
    void launch(CUfunction f, std::size_t groups, void** args) {
        check(cuLaunchKernel(f, static_cast<unsigned>(std::max<std::size_t>(groups, 1)), 1, 1, 256, 1, 1, 0,
                             reinterpret_cast<CUstream>(stream_), args, nullptr), "cuLaunchKernel");
    }

    /**
     * @brief Copy nb bytes of host data to the device (stream-ordered, asynchronous) and
     * return the device copy; valid until the ring wraps around (kSlots later uploads)
     */
    const void* stage(const void* src, std::size_t nb) {
        if (nb > kSlotBytes) {
            throw std::runtime_error("blit::blqmr (CUDA): a staged matrix is too large");
        }

        Slot& s = slots_[next_];
        next_ = (next_ + 1) % kSlots;
        check(cudaEventSynchronize(s.done), "cudaEventSynchronize");   // its last copy has left the pinned memory
        std::memcpy(s.host, src, nb);
        check(cudaMemcpyAsync(s.dev, s.host, nb, cudaMemcpyHostToDevice, stream_), "cudaMemcpyAsync");
        check(cudaEventRecord(s.done, stream_), "cudaEventRecord");
        return s.dev;
    }

    ~Context() {
        for (CUmodule mod : modules_) {
            cuModuleUnload(mod);
        }

        for (Slot& s : slots_) {
            if (s.host) {
                cudaFreeHost(s.host);
            }

            if (s.dev) {
                cudaFree(s.dev);
            }

            if (s.done) {
                cudaEventDestroy(s.done);
            }
        }

        if (sparse_) {
            cusparseDestroy(sparse_);
        }

        if (blas_) {
            cublasDestroy(blas_);
        }

        if (stream_) {
            cudaStreamDestroy(stream_);
        }
    }

  private:
    static constexpr std::size_t kSlots = 64;
    static constexpr std::size_t kSlotBytes = 3 * 1024 * 1024;   // up to 3 terms of 256 x 256 complex

    struct Slot {
        void* host = nullptr;
        void* dev = nullptr;
        cudaEvent_t done = nullptr;
    };

    explicit Context(int device) : dev_(device) {
        int count = 0;

        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
            why_ = "no CUDA device";
            cudaGetLastError();
            return;
        }

        if (device < 0 || device >= count) {
            why_ = "CUDA device index " + std::to_string(device) + " not found (" + std::to_string(count) + " devices)";
            return;
        }

        try {
            use();
            cudaDeviceProp prop;
            check(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");
            name_ = prop.name;
            cc_ = prop.major * 10 + prop.minor;
            sms_ = prop.multiProcessorCount;
            check(cudaFree(nullptr), "cudaFree");    // the primary context, current for the driver API
            check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate");
            check(cublasCreate(&blas_), "cublasCreate");
            check(cublasSetStream(blas_, stream_), "cublasSetStream");
            check(cusparseCreate(&sparse_), "cusparseCreate");
            check(cusparseSetStream(sparse_, stream_), "cusparseSetStream");
            slots_.resize(kSlots);

            for (Slot& s : slots_) {
                check(cudaMallocHost(&s.host, kSlotBytes), "cudaMallocHost");
                check(cudaMalloc(&s.dev, kSlotBytes), "cudaMalloc");
                check(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming), "cudaEventCreate");
                check(cudaEventRecord(s.done, stream_), "cudaEventRecord");
            }

            ok_ = true;
        } catch (const std::exception& e) {
            why_ = e.what();
        }
    }

    int dev_ = 0;
    bool ok_ = false;
    std::string why_, name_;
    cudaStream_t stream_ = nullptr;
    cublasHandle_t blas_ = nullptr;
    cusparseHandle_t sparse_ = nullptr;
    std::vector<Slot> slots_;
    std::size_t next_ = 0;
    int cc_ = 70;
    int sms_ = 1;
    std::map<std::string, CUfunction> kernels_;
    std::vector<CUmodule> modules_;
};

/** @brief The CUDA library types of double, float and their complex */
template<class T> struct Types;

template<> struct Types<double> {
    typedef double dev;
    static constexpr cudaDataType data = CUDA_R_64F;
    static cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const double* a,
                               const double* A, int lda, const double* B, int ldb, const double* b, double* C, int ldc) {
        return cublasDgemm(h, ta, tb, m, n, k, a, A, lda, B, ldb, b, C, ldc);
    }
    /** @brief C (c x r) = A.' for an r x c A, without conjugation */
    static cublasStatus_t transpose(cublasHandle_t h, int r, int c, const double* A, int lda, double* C, int ldc) {
        const double one = 1, zero = 0;
        return cublasDgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, c, r, &one, A, lda, &zero, C, ldc, C, ldc);
    }
    static cublasStatus_t dgmm(cublasHandle_t h, int m, int n, const double* A, const double* x, double* C) {
        return cublasDdgmm(h, CUBLAS_SIDE_LEFT, m, n, A, m, x, 1, C, m);
    }
    static cublasStatus_t gemm_batched(cublasHandle_t h, int m, int n, int k, const double* a, const double* A, int lda, long long sa,
                                       const double* B, int ldb, long long sb, const double* b, double* C, int ldc, long long sc, int count) {
        return cublasDgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, a, A, lda, sa, B, ldb, sb, b, C, ldc, sc, count);
    }
};

template<> struct Types<float> {
    typedef float dev;
    static constexpr cudaDataType data = CUDA_R_32F;
    static cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const float* a,
                               const float* A, int lda, const float* B, int ldb, const float* b, float* C, int ldc) {
        return cublasSgemm(h, ta, tb, m, n, k, a, A, lda, B, ldb, b, C, ldc);
    }
    /** @brief C (c x r) = A.' for an r x c A, without conjugation */
    static cublasStatus_t transpose(cublasHandle_t h, int r, int c, const float* A, int lda, float* C, int ldc) {
        const float one = 1, zero = 0;
        return cublasSgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, c, r, &one, A, lda, &zero, C, ldc, C, ldc);
    }
    static cublasStatus_t dgmm(cublasHandle_t h, int m, int n, const float* A, const float* x, float* C) {
        return cublasSdgmm(h, CUBLAS_SIDE_LEFT, m, n, A, m, x, 1, C, m);
    }
    static cublasStatus_t gemm_batched(cublasHandle_t h, int m, int n, int k, const float* a, const float* A, int lda, long long sa,
                                       const float* B, int ldb, long long sb, const float* b, float* C, int ldc, long long sc, int count) {
        return cublasSgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, a, A, lda, sa, B, ldb, sb, b, C, ldc, sc, count);
    }
};

template<> struct Types<std::complex<float>> {
    typedef cuComplex dev;
    static constexpr cudaDataType data = CUDA_C_32F;
    static cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const dev* a,
                               const dev* A, int lda, const dev* B, int ldb, const dev* b, dev* C, int ldc) {
        return cublasCgemm(h, ta, tb, m, n, k, a, A, lda, B, ldb, b, C, ldc);
    }
    /** @brief C (c x r) = A.' for an r x c A, without conjugation */
    static cublasStatus_t transpose(cublasHandle_t h, int r, int c, const dev* A, int lda, dev* C, int ldc) {
        const dev one = make_cuFloatComplex(1, 0), zero = make_cuFloatComplex(0, 0);
        return cublasCgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, c, r, &one, A, lda, &zero, C, ldc, C, ldc);
    }
    static cublasStatus_t dgmm(cublasHandle_t h, int m, int n, const dev* A, const dev* x, dev* C) {
        return cublasCdgmm(h, CUBLAS_SIDE_LEFT, m, n, A, m, x, 1, C, m);
    }
    static cublasStatus_t gemm_batched(cublasHandle_t h, int m, int n, int k, const dev* a, const dev* A, int lda, long long sa,
                                       const dev* B, int ldb, long long sb, const dev* b, dev* C, int ldc, long long sc, int count) {
        return cublasCgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, a, A, lda, sa, B, ldb, sb, b, C, ldc, sc, count);
    }
};

template<> struct Types<std::complex<double>> {
    typedef cuDoubleComplex dev;
    static constexpr cudaDataType data = CUDA_C_64F;
    static cublasStatus_t gemm(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k, const dev* a,
                               const dev* A, int lda, const dev* B, int ldb, const dev* b, dev* C, int ldc) {
        return cublasZgemm(h, ta, tb, m, n, k, a, A, lda, B, ldb, b, C, ldc);
    }
    /** @brief C (c x r) = A.' for an r x c A, without conjugation */
    static cublasStatus_t transpose(cublasHandle_t h, int r, int c, const dev* A, int lda, dev* C, int ldc) {
        const dev one = make_cuDoubleComplex(1, 0), zero = make_cuDoubleComplex(0, 0);
        return cublasZgeam(h, CUBLAS_OP_T, CUBLAS_OP_N, c, r, &one, A, lda, &zero, C, ldc, C, ldc);
    }
    static cublasStatus_t dgmm(cublasHandle_t h, int m, int n, const dev* A, const dev* x, dev* C) {
        return cublasZdgmm(h, CUBLAS_SIDE_LEFT, m, n, A, m, x, 1, C, m);
    }
    static cublasStatus_t gemm_batched(cublasHandle_t h, int m, int n, int k, const dev* a, const dev* A, int lda, long long sa,
                                       const dev* B, int ldb, long long sb, const dev* b, dev* C, int ldc, long long sc, int count) {
        return cublasZgemmStridedBatched(h, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, a, A, lda, sa, B, ldb, sb, b, C, ldc, sc, count);
    }
};

} // namespace cuda

namespace detail {

/** \brief An n x m block on the CUDA device */
struct CudaBlock {
    cuda::BufPtr buf;
};

/** \brief The block operations of solve() on a CUDA device (see the file header) */
template<class T>
struct CudaOps : GpuOpsBase<CudaOps<T>, T, CudaBlock> {
    using M = CudaBlock;
    using Base = GpuOpsBase<CudaOps<T>, T, CudaBlock>;
    using Base::comb;
    using Base::acc;
    using Base::minus;
    typedef typename cuda::Types<T>::dev D;
    static constexpr std::size_t max_cols = 256;   ///< the widest block of one device solve (the staging slots)
    static constexpr cudaDataType dtype = cuda::Types<T>::data;
    static constexpr bool cplx = is_cplx<T>::value;
    static constexpr bool single = sizeof(typename real_of<T>::type) == 4;

    /** @brief gram() may always form the Hermitian Gram matrix too (in the kernel or a second gemm) */
    static bool herm_in_gram(std::size_t) {
        return true;
    }

    /** \brief A compressed-row matrix for cuSPARSE */
    struct Csr {
        cuda::BufPtr ptr, idx, val;
        cusparseSpMatDescr_t mat = nullptr;
        std::size_t nnz = 0;
        bool i32 = true;

        ~Csr() {
            if (mat) {
                cusparseDestroySpMat(mat);
            }
        }
    };

    /** \brief A preconditioner factor: 0 on the host, 1 a diagonal (stored inverted), 2 triangular */
    struct Factor {
        int type = 0;
        cuda::BufPtr dinv;
        std::unique_ptr<Csr> tri;
        bool lower = true;
        std::size_t mcols = 0;                  // the block width the SpSM analysis was made for
        cusparseSpSMDescr_t spsm = nullptr;
        cuda::BufPtr work;

        ~Factor() {
            if (spsm) {
                cusparseSpSM_destroyDescr(spsm);
            }
        }
    };

    cuda::Context& ctx;
    const PrecondSetup<T>& P;
    std::size_t n = 0, m = 0;
    std::size_t gw = 0;                     // the width of independent column groups (0: one group)
    bool dense = false;
    Csr csr;
    cuda::BufPtr Ad;
    Factor f1, f2;
    cuda::BufPtr spmm_work;
    std::size_t spmm_bytes = 0, spmm_m = 0;
    bool spmm_row = false;
    cuda::BufPtr xt;                        // scratch: x and A x by rows, for the sparse products
    cuda::BufPtr gbuf;                      // the Gram products' sums, one block per column group
    cuda::BufPtr rbuf;                      // the Gram kernel's partial sums (one column group at a time)
    int launches = 0, syncs = 0, host_qr = 0;
    cuda::BufPtr qnorm_of;                  // the last quasi-QR's q, and its column norms
    std::vector<double> qnorm;

    CudaOps(const Operator<T>& op, const PrecondSetup<T>& pre, int device) : ctx(cuda::Context::get(device)), P(pre), n(op.n) {
        ctx.use();

        if (op.sp) {
            upload_csr(csr, *op.sp);
        } else {
            dense = true;
            Ad = std::make_shared<cuda::Buffer>(n * n * sizeof(T), op.dense);
        }

        if (P.isprecond == 1 || P.isprecond == 2) {
            set_factor(f1, 1, P.k1);
        }

        if (P.isprecond == 2) {
            set_factor(f2, 2, P.k2);
        }
    }

    void upload_csr(Csr& c, const CsrMatrix<T>& A) {
        c.nnz = A.nnz();
        c.i32 = c.nnz < (1ULL << 31) && A.n < (1ULL << 31);
        c.val = std::make_shared<cuda::Buffer>(c.nnz * sizeof(T), A.val.data());

        if (c.i32) {
            const std::vector<std::int32_t> p32(A.ptr.begin(), A.ptr.end()), i32(A.idx.begin(), A.idx.end());
            c.ptr = std::make_shared<cuda::Buffer>(p32.size() * 4, p32.data());
            c.idx = std::make_shared<cuda::Buffer>(i32.size() * 4, i32.data());
        } else {
            c.ptr = std::make_shared<cuda::Buffer>(A.ptr.size() * 8, A.ptr.data());
            c.idx = std::make_shared<cuda::Buffer>(A.idx.size() * 8, A.idx.data());
        }

        const cusparseIndexType_t it = c.i32 ? CUSPARSE_INDEX_32I : CUSPARSE_INDEX_64I;
        cuda::check(cusparseCreateCsr(&c.mat, static_cast<std::int64_t>(A.n), static_cast<std::int64_t>(A.n),
                                      static_cast<std::int64_t>(c.nnz), c.ptr->p, c.idx->p, c.val->p, it, it,
                                      CUSPARSE_INDEX_BASE_ZERO, dtype), "cusparseCreateCsr");
    }

    void set_factor(Factor& f, int which, int kind) {
        const Preconditioner<T>& p = *P.p;

        if (p.kind == Preconditioner<T>::diagonal) {
            const std::vector<T>& d = which == 2 ? p.d2 : p.d1;
            std::vector<T> inv(d.size());

            for (std::size_t i = 0; i < d.size(); ++i) {
                inv[i] = T(1) / d[i];
            }

            f.type = 1;
            f.dinv = std::make_shared<cuda::Buffer>(n * sizeof(T), inv.data());
        } else if (p.kind == Preconditioner<T>::factors) {
            f.type = 2;     // a diagonal factor is solved as a triangular one
            f.lower = kind != 3;
            f.tri.reset(new Csr());
            upload_csr(*f.tri, which == 2 ? p.M2 : p.M1);
            cusparseFillMode_t fill = f.lower ? CUSPARSE_FILL_MODE_LOWER : CUSPARSE_FILL_MODE_UPPER;
            cusparseDiagType_t diag = CUSPARSE_DIAG_TYPE_NON_UNIT;
            cuda::check(cusparseSpMatSetAttribute(f.tri->mat, CUSPARSE_SPMAT_FILL_MODE, &fill, sizeof(fill)), "cusparseSpMatSetAttribute");
            cuda::check(cusparseSpMatSetAttribute(f.tri->mat, CUSPARSE_SPMAT_DIAG_TYPE, &diag, sizeof(diag)), "cusparseSpMatSetAttribute");
        }
    }

    Result<T> run(const Blk<T>& B, const Blk<T>& x0, bool x0_zero, double tol, int maxit, bool quasires, bool rankcheck,
                  bool talk, std::size_t gw = 0) {
        ctx.use();
        return Base::run(B, x0, x0_zero, tol, maxit, quasires, rankcheck, talk, gw);
    }

    std::size_t bytes() const {
        return std::max<std::size_t>(1, n * m) * sizeof(T);
    }

    M fresh() {
        return M{std::make_shared<cuda::Buffer>(bytes())};
    }

    M upload(const Blk<T>& b) {
        M x = fresh();
        cuda::check(cudaMemcpyAsync(x.buf->p, b.a.data(), b.a.size() * sizeof(T), cudaMemcpyHostToDevice, ctx.stream()),
                    "cudaMemcpyAsync");
        cuda::check(cudaStreamSynchronize(ctx.stream()), "cudaStreamSynchronize");   // b may go away
        return x;
    }

    Blk<T> download(const M& x) {
        Blk<T> b(n, m);
        cuda::check(cudaMemcpyAsync(b.a.data(), x.buf->p, b.a.size() * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()),
                    "cudaMemcpyAsync");
        cuda::check(cudaStreamSynchronize(ctx.stream()), "cudaStreamSynchronize");
        ++syncs;
        return b;
    }

    /**
     * @brief Whether comb_into() uses the one-pass kernel, for column groups up to 8 wide (else
     * cublas gemm, faster for wider groups; BLIT_CUDA_COMB=w sets the widest)
     */
    static bool fused_comb(std::size_t w) {
        static const char* e = std::getenv("BLIT_CUDA_COMB");
        static const long lim = e ? std::atol(e) : 8;
        return static_cast<long>(w) <= lim;
    }

    /**
     * @brief Whether A X takes x by rows: for 16 or more columns and 200000 or more rows, where
     * cuSPARSE's row-major product (2x faster at 16-32 columns, 1.4x at 50) gains more than the
     * two transposes cost (measured on a TITAN V; BLIT_CUDA_SPMM=row or col overrides)
     */
    bool spmm_rows() const {
        static const char* e = std::getenv("BLIT_CUDA_SPMM");
        return e && std::string(e) == "row" ? true : e && std::string(e) == "col" ? false : m >= 16 && n >= 200000;
    }

    D* ptr(const M& x) const {
        return static_cast<D*>(x.buf->p);
    }

    cusparseDnMatDescr_t dn(const M& x) const {
        cusparseDnMatDescr_t d;
        cuda::check(cusparseCreateDnMat(&d, static_cast<std::int64_t>(n), static_cast<std::int64_t>(m), static_cast<std::int64_t>(n),
                                        x.buf->p, dtype, CUSPARSE_ORDER_COL), "cusparseCreateDnMat");
        return d;
    }

    /** @brief Y = A X (cusparseSpMM, or gemm for a dense A) */
    M apply(const M& x) {
        M y = fresh();
        const T one(1), zero(0);

        if (dense) {
            cuda::check(cuda::Types<T>::gemm(ctx.blas(), CUBLAS_OP_N, CUBLAS_OP_N, static_cast<int>(n), static_cast<int>(m),
                                             static_cast<int>(n), reinterpret_cast<const D*>(&one), static_cast<const D*>(Ad->p),
                                             static_cast<int>(n), ptr(x), static_cast<int>(n), reinterpret_cast<const D*>(&zero),
                                             ptr(y), static_cast<int>(n)), "gemm");
            ++launches;
            return y;
        }

        // wide blocks by rows (cuSPARSE reads a row's m values together), with cuBLAS transposes
        const bool row = spmm_rows();
        const int ni = static_cast<int>(n), mi = static_cast<int>(m);
        const std::int64_t n64 = static_cast<std::int64_t>(n), m64 = static_cast<std::int64_t>(m);
        cusparseDnMatDescr_t X, Y;

        if (row) {
            if (!xt || xt->bytes < 2 * bytes()) {
                xt = std::make_shared<cuda::Buffer>(2 * bytes());
            }

            D* xr = static_cast<D*>(xt->p), *yr = xr + n * m;
            cuda::check(cuda::Types<T>::transpose(ctx.blas(), ni, mi, ptr(x), ni, xr, mi), "geam");
            cuda::check(cusparseCreateDnMat(&X, n64, m64, m64, xr, dtype, CUSPARSE_ORDER_ROW), "cusparseCreateDnMat");
            cuda::check(cusparseCreateDnMat(&Y, n64, m64, m64, yr, dtype, CUSPARSE_ORDER_ROW), "cusparseCreateDnMat");
            ++launches;
        } else {
            X = dn(x);
            Y = dn(y);
        }

        const cusparseSpMMAlg_t alg = CUSPARSE_SPMM_ALG_DEFAULT;

        if (spmm_m != m || spmm_row != row) {
            std::size_t nb = 0;
            cuda::check(cusparseSpMM_bufferSize(ctx.sparse(), CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                                                csr.mat, X, &zero, Y, dtype, alg, &nb), "cusparseSpMM_bufferSize");

            if (!spmm_work || nb > spmm_bytes) {
                spmm_work = std::make_shared<cuda::Buffer>(nb);
                spmm_bytes = nb;
            }

            spmm_m = m;
            spmm_row = row;
        }

        cuda::check(cusparseSpMM(ctx.sparse(), CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one, csr.mat, X,
                                 &zero, Y, dtype, alg, spmm_work->p), "cusparseSpMM");
        cusparseDestroyDnMat(X);
        cusparseDestroyDnMat(Y);

        if (row) {
            cuda::check(cuda::Types<T>::transpose(ctx.blas(), mi, ni, static_cast<const D*>(xt->p) + n * m, mi, ptr(y), ni), "geam");
            ++launches;
        }

        ++launches;
        return y;
    }

    /** @brief M1 \ X (which 1), M2 \ X (which 2), or the callback (which 3, on the host) */
    M pre(int which, const M& x) {
        Factor& f = which == 2 ? f2 : f1;

        if (which == 3 || f.type == 0) {
            const Blk<T> xh = download(x);
            Blk<T> yh(n, m);
            P.apply(which, xh.a.data(), yh.a.data(), n, m);
            return upload(yh);
        }

        M y = fresh();

        if (f.type == 1) {
            cuda::check(cuda::Types<T>::dgmm(ctx.blas(), static_cast<int>(n), static_cast<int>(m), ptr(x),
                                             static_cast<const D*>(f.dinv->p), ptr(y)), "dgmm");
            ++launches;
            return y;
        }

        const T one(1);
        cusparseDnMatDescr_t X = dn(x), Y = dn(y);

        if (f.mcols != m) {
            // the analysis depends on the block width
            if (f.spsm) {
                cusparseSpSM_destroyDescr(f.spsm);
            }

            cuda::check(cusparseSpSM_createDescr(&f.spsm), "cusparseSpSM_createDescr");
            std::size_t nb = 0;
            cuda::check(cusparseSpSM_bufferSize(ctx.sparse(), CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                                                f.tri->mat, X, Y, dtype, CUSPARSE_SPSM_ALG_DEFAULT, f.spsm, &nb), "cusparseSpSM_bufferSize");
            f.work = std::make_shared<cuda::Buffer>(nb);
            cuda::check(cusparseSpSM_analysis(ctx.sparse(), CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                                              f.tri->mat, X, Y, dtype, CUSPARSE_SPSM_ALG_DEFAULT, f.spsm, f.work->p),
                        "cusparseSpSM_analysis");
            f.mcols = m;
        }

        cuda::check(cusparseSpSM_solve(ctx.sparse(), CUSPARSE_OPERATION_NON_TRANSPOSE, CUSPARSE_OPERATION_NON_TRANSPOSE, &one,
                                       f.tri->mat, X, Y, dtype, CUSPARSE_SPSM_ALG_DEFAULT, f.spsm), "cusparseSpSM_solve");
        cusparseDestroyDnMat(X);
        cusparseDestroyDnMat(Y);
        ++launches;
        return y;
    }

    /** @brief The width of the column groups (gw, or m when the block is not grouped) */
    std::size_t group_width() const {
        return gw && gw < m ? gw : m;
    }

    /**
     * @brief y (fresh, or y itself when accumulating) = [y +] sum of x_t s_t: for narrow
     * column groups one pass of the shared kernel; else one gemm per term, or with column
     * groups (block-diagonal s_t) a strided batched gemm over the groups of full width and
     * one gemm for a narrower last group
     */
    void comb_into(M& y, bool accumulate, std::initializer_list<std::pair<const M*, const Blk<T>*>> terms) {
        const std::size_t K = terms.size(), mm = m * m, w = group_width(), full = m / w, rest = m - full * w;
        std::vector<T> S(K * mm);
        std::size_t t = 0;

        for (const auto& term : terms) {
            std::copy(term.second->a.begin(), term.second->a.end(), S.begin() + t * mm);
            ++t;
        }

        const D* sd = static_cast<const D*>(ctx.stage(S.data(), S.size() * sizeof(T)));

        if (fused_comb(w)) {
            // one pass over the rows: every input read once, y written once
            CUfunction k = ctx.kernel(cuda::prelude(cplx, single) + "#define MM " + std::to_string(m) + "\n" +
                                      kern::comb_src(K, w, accumulate));
            unsigned long long nn = n;
            void* sp = const_cast<D*>(sd), *yp = y.buf->p;
            std::vector<void*> xs;
            xs.reserve(K);

            for (const auto& term : terms) {
                xs.push_back(term.first->buf->p);
            }

            std::vector<void*> args = {&nn, &sp, &yp};

            for (void*& xp : xs) {
                args.push_back(&xp);
            }

            ctx.launch(k, (n + 255) / 256, args.data());
            ++launches;
            return;
        }

        const T one(1), zero(0);
        const int ni = static_cast<int>(n), mi = static_cast<int>(m);
        t = 0;

        for (const auto& term : terms) {
            const T& beta = (t == 0 && !accumulate) ? zero : one;
            const D* s = sd + t * mm;
            const D* ap = reinterpret_cast<const D*>(&one), *bp = reinterpret_cast<const D*>(&beta);

            if (w == m) {
                cuda::check(cuda::Types<T>::gemm(ctx.blas(), CUBLAS_OP_N, CUBLAS_OP_N, ni, mi, mi, ap, ptr(*term.first), ni, s, mi, bp,
                                                 ptr(y), ni), "gemm");
                ++launches;
            } else {
                const int wi = static_cast<int>(w);

                if (full) {
                    cuda::check(cuda::Types<T>::gemm_batched(ctx.blas(), ni, wi, wi, ap, ptr(*term.first), ni, static_cast<long long>(w * n),
                                                             s, mi, static_cast<long long>(w * m + w), bp, ptr(y), ni,
                                                             static_cast<long long>(w * n), static_cast<int>(full)), "gemm batched");
                    ++launches;
                }

                if (rest) {
                    const std::size_t c0 = full * w;
                    const int ri = static_cast<int>(rest);
                    cuda::check(cuda::Types<T>::gemm(ctx.blas(), CUBLAS_OP_N, CUBLAS_OP_N, ni, ri, ri, ap, ptr(*term.first) + c0 * n, ni,
                                                     s + c0 * m + c0, mi, bp, ptr(y) + c0 * n, ni), "gemm");
                    ++launches;
                }
            }

            ++t;
        }
    }

    /**
     * @brief x.' y (bil) or x' x (otherwise), m x m; with herm, x' x as well. With column
     * groups only the diagonal blocks are formed (the rest is zero). A group gets cublas gemm
     * when it is wide and long (gemm is slow for small results over long columns), otherwise
     * the shared reduction kernel, whose partial sums a second kernel adds in a fixed order;
     * all groups' sums come back in one copy
     */
    Blk<T> gram(const M& x, const M& y, bool bil, Blk<T>* herm = nullptr) {
        std::vector<kern::Prod> p(1, bil ? kern::Prod::xty : kern::Prod::xhx);
        Blk<T> r;
        std::vector<Blk<T>*> out(1, &r);

        if (herm) {
            p.push_back(kern::Prod::xhx);
            out.push_back(herm);
        }

        gram_multi(x, bil ? y : x, p, out);
        return r;
    }

    /**
     * @brief Several products of x and y (kern::Prod), m x m each, from one pass and one copy;
     * the column groups of full width share one kernel launch (and the narrower last one has
     * its own)
     */
    void gram_multi(const M& x, const M& y, const std::vector<kern::Prod>& prods, const std::vector<Blk<T>*>& out) {
        const std::size_t w = group_width(), ng = (m + w - 1) / w, H = prods.size(), full = m / w;
        struct Part {
            std::size_t c0, w, soff;
        };
        struct Batch {
            std::size_t c0, w, count, soff;
        };
        std::vector<Part> gs(ng);
        std::vector<Batch> bs;
        std::size_t stotal = 0, ptotal = 0;

        for (std::size_t g = 0; g < ng; ++g) {
            gs[g].c0 = g * w;
            gs[g].w = std::min(w, m - g * w);
            gs[g].soff = stotal;
            stotal += H * gs[g].w * gs[g].w;
        }

        if (full) {
            bs.push_back({0, w, full, 0});
        }

        if (full < ng) {
            bs.push_back({full * w, m - full * w, 1, gs[full].soff});
        }

        for (const Batch& b : bs) {
            ptotal = std::max(ptotal, b.count * H * b.w * b.w * kern::gram_plan(n, b.w, sizeof(T), prods, b.count).groups);
        }

        if (!gbuf || gbuf->bytes < stotal * sizeof(T)) {
            gbuf = std::make_shared<cuda::Buffer>(stotal * sizeof(T));
        }

        const T one(1), zero(0);
        const int ni = static_cast<int>(n);

        for (const Batch& b : bs) {
            const std::size_t ww = b.w * b.w;

            if (H * ww > 256 && n * b.w >= 4000000) {
                const int wi = static_cast<int>(b.w);

                for (std::size_t q = 0; q < b.count; ++q) {
                    const std::size_t c0 = b.c0 + q * b.w;
                    D* out0 = static_cast<D*>(gbuf->p) + b.soff + q * H * ww;

                    for (std::size_t h = 0; h < H; ++h) {
                        const kern::Prod p = prods[h];
                        const bool xl = p == kern::Prod::xty || p == kern::Prod::xhx || p == kern::Prod::xhy || p == kern::Prod::xtx;
                        const bool xr = p == kern::Prod::xhx || p == kern::Prod::xtx;
                        const bool cj = p == kern::Prod::xhx || p == kern::Prod::yhy || p == kern::Prod::xhy;
                        const D* lg = ptr(xl ? x : y) + c0 * n, *rg = ptr(xr ? x : y) + c0 * n;
                        cuda::check(cuda::Types<T>::gemm(ctx.blas(), cj ? CUBLAS_OP_C : CUBLAS_OP_T, CUBLAS_OP_N, wi, wi, ni,
                                                         reinterpret_cast<const D*>(&one), lg, ni, rg, ni, reinterpret_cast<const D*>(&zero),
                                                         out0 + h * ww, wi), "gemm");
                        ++launches;
                    }
                }

                continue;
            }

            const kern::GramPlan gp = kern::gram_plan(n, b.w, sizeof(T), prods, b.count);

            if (!rbuf || rbuf->bytes < ptotal * sizeof(T)) {
                rbuf = std::make_shared<cuda::Buffer>(ptotal * sizeof(T));
            }

            // the partial sums of this batch go to rbuf (stream order: the previous batch's
            // reduction has read them before this kernel runs), the sums to gbuf
            CUfunction k = ctx.kernel(cuda::prelude(cplx, single) + "#define MM " + std::to_string(b.w) + "\n" + gp.src);
            unsigned long long nn = n, off = b.c0, zoff = 0, soff = b.soff;
            void* xp = x.buf->p, *yp = y.buf->p, *pp = rbuf->p, *sp = gbuf->p;
            void* args[] = {&nn, &off, &xp, &yp, &pp, &zoff};
            ctx.launch(k, b.count * gp.groups, args);
            CUfunction kr = ctx.kernel(cuda::prelude(cplx, single) + kern::gram_reduce_src(gp.groups, gp.parts, b.count));
            void* rargs[] = {&pp, &sp, &zoff, &soff};
            ctx.launch(kr, (b.count * gp.parts + 255) / 256, rargs);
            launches += 2;
        }

        std::vector<T> ps(stotal);
        cuda::check(cudaMemcpyAsync(ps.data(), gbuf->p, ps.size() * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream()), "cudaMemcpyAsync");
        cuda::check(cudaStreamSynchronize(ctx.stream()), "cudaStreamSynchronize");
        ++syncs;

        for (std::size_t h = 0; h < H; ++h) {
            *out[h] = Blk<T>(m, m);
        }

        for (const Part& g : gs) {
            const std::size_t ww = g.w * g.w;

            for (std::size_t h = 0; h < H; ++h) {
                for (std::size_t j = 0; j < g.w; ++j) {
                    for (std::size_t i = 0; i < g.w; ++i) {
                        (*out[h])(g.c0 + i, g.c0 + j) = ps[g.soff + h * ww + i + j * g.w];
                    }
                }
            }
        }
    }
};

} // namespace detail
} // namespace blit

#endif

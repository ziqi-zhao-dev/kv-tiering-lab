// w02_warp_coalescing.cu
// W2-DIAG: CUDA Execution Model Microbenchmarks for RTX 4060 Ti (AD106, sm_89)
//
// Zero external dependencies (standard C++17 + CUDA Runtime API).
// Covers three diagnostic experiments:
//   1. Global Memory Coalescing vs Strided Access (stride = 1, 2, 4, 8, 16, 32)
//      Working set: 16M floats read + 16M floats written = 128 MiB logical
//      (> 4x RTX 4060 Ti 32 MB L2 cache, exposing real GDDR6 degradation).
//   2. Intra-Warp Divergence vs Warp-Aligned Branching
//      Compute-bound FP32 workload (~640-700 FLOP/Byte) comparing (tid & 1)
//      against ((tid >> 5) & 1) with identical total grid arithmetic work.
//   3. Parallel Reduction: Naive Divergent Interleaved Tree vs
//      Coalesced Grid-Stride + Warp Shuffle (__shfl_down_sync).
//
// Build (CUDA 13.0 / Ada Lovelace sm_89):
//   nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo w02_warp_coalescing.cu -o w02_warp_coalescing
//
// Run examples:
//   ./w02_warp_coalescing
//   ./w02_warp_coalescing --mode coalesce --warmup 0 --iters 1
//   ./w02_warp_coalescing --mode coalesce --stride 8 --warmup 0 --iters 1
//   ./w02_warp_coalescing --mode diverge  --warmup 0 --iters 1
//   ./w02_warp_coalescing --mode reduce   --warmup 0 --iters 1

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// ============================================================================
// Error Checking Macros
// ============================================================================

#define CUDA_CHECK(call)                                                                      \
    do {                                                                                      \
        cudaError_t err = (call);                                                             \
        if (err != cudaSuccess) {                                                             \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", __FILE__, __LINE__, #call, \
                         cudaGetErrorString(err));                                            \
            std::exit(EXIT_FAILURE);                                                          \
        }                                                                                     \
    } while (0)

#define CUDA_CHECK_KERNEL()                                                                     \
    do {                                                                                        \
        cudaError_t err = cudaGetLastError();                                                   \
        if (err != cudaSuccess) {                                                               \
            std::fprintf(stderr, "CUDA kernel launch error at %s:%d: %s\n", __FILE__, __LINE__, \
                         cudaGetErrorString(err));                                              \
            std::exit(EXIT_FAILURE);                                                            \
        }                                                                                       \
    } while (0)

// ============================================================================
// Configuration
// ============================================================================

enum class RunMode {
    All,
    Coalesce,
    Diverge,
    Reduce,
};

struct Config {
    RunMode mode = RunMode::All;
    int warmup = 5;
    int iters = 20;
    int target_stride = 0;                    // 0 = run all {1, 2, 4, 8, 16, 32}
    size_t n_coalesce = 16ULL * 1024 * 1024;  // 16M floats -> 128 MiB R+W
    size_t n_diverge = 4ULL * 1024 * 1024;    // 4M floats
    int div_iters = 512;                      // FP32 loop iterations per thread
    size_t n_reduce = 32ULL * 1024 * 1024;    // 32M floats -> 128 MiB read
};

static void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --mode <all|coalesce|diverge|reduce>  Select experiment (default: all)\n"
        "  --warmup <int>                        Warmup launches (default: 5)\n"
        "  --iters <int>                         Timed launches (default: 20)\n"
        "  --stride <0|1|2|4|8|16|32>            Exp1 stride, 0=all (default: 0)\n"
        "  --n-coalesce <size>                   Exp1 active floats (default: 16777216)\n"
        "  --n-diverge <size>                    Exp2 floats (default: 4194304)\n"
        "  --div-iters <int>                     Exp2 compute iters (default: 512)\n"
        "  --n-reduce <size>                     Exp3 floats (default: 33554432)\n"
        "  --help                                Show this help\n",
        prog);
}

static Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            std::exit(EXIT_SUCCESS);
        } else if (std::strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char* m = argv[++i];
            if (std::strcmp(m, "all") == 0) {
                cfg.mode = RunMode::All;
            } else if (std::strcmp(m, "coalesce") == 0) {
                cfg.mode = RunMode::Coalesce;
            } else if (std::strcmp(m, "diverge") == 0) {
                cfg.mode = RunMode::Diverge;
            } else if (std::strcmp(m, "reduce") == 0) {
                cfg.mode = RunMode::Reduce;
            } else {
                std::fprintf(stderr, "Unknown --mode: %s\n", m);
                std::exit(EXIT_FAILURE);
            }
        } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            cfg.warmup = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            cfg.iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--stride") == 0 && i + 1 < argc) {
            cfg.target_stride = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--n-coalesce") == 0 && i + 1 < argc) {
            cfg.n_coalesce = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--n-diverge") == 0 && i + 1 < argc) {
            cfg.n_diverge = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--div-iters") == 0 && i + 1 < argc) {
            cfg.div_iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--n-reduce") == 0 && i + 1 < argc) {
            cfg.n_reduce = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else {
            std::fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            print_usage(argv[0]);
            std::exit(EXIT_FAILURE);
        }
    }
    if (cfg.warmup < 0) cfg.warmup = 0;
    if (cfg.iters < 1) cfg.iters = 1;
    if (cfg.div_iters < 1) cfg.div_iters = 1;
    return cfg;
}

// ============================================================================
// Device Info Banner (CUDA 13.0 safe: uses cudaDeviceGetAttribute for clocks)
// ============================================================================

static void print_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    int sm_count = 0;
    int warp_size = 0;
    int l2_bytes = 0;
    int mem_clock_khz = 0;
    int bus_width_bits = 0;
    int max_threads_per_sm = 0;

    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&warp_size, cudaDevAttrWarpSize, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
    CUDA_CHECK(
        cudaDeviceGetAttribute(&max_threads_per_sm, cudaDevAttrMaxThreadsPerMultiProcessor, dev));

    // Theoretical DRAM bandwidth in SI GB/s (DDR factor 2.0)
    const double peak_bw_gbps = 2.0 * (static_cast<double>(mem_clock_khz) * 1e3) *
                                (static_cast<double>(bus_width_bits) / 8.0) / 1e9;

    std::printf("========================================================================\n");
    std::printf("W2-DIAG CUDA Execution Model Microbenchmark\n");
    std::printf("Device           : %s (CC %d.%d)\n", prop.name, prop.major, prop.minor);
    std::printf("SMs / Warp / Thr : %d SMs | warpSize=%d | maxThreadsPerSM=%d (%d warps/SM)\n",
                sm_count, warp_size, max_threads_per_sm, max_threads_per_sm / warp_size);
    std::printf("VRAM / L2 Cache  : %.2f GiB | L2 = %.2f MiB\n",
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(l2_bytes) / (1024.0 * 1024.0));
    std::printf("Memory Bus / BW  : %d-bit @ %.3f GHz (DDR) -> Peak %.1f GB/s (SI)\n",
                bus_width_bits, static_cast<double>(mem_clock_khz) / 1e6, peak_bw_gbps);
    std::printf("========================================================================\n\n");
}

// ============================================================================
// Helper Device Initialization Kernels
// ============================================================================

__global__ void init_coalesce_input_kernel(float* __restrict__ data, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        data[i] = static_cast<float>(i & 1023ULL) * 0.001f + 1.0f;
    }
}

// Constant within every 64-element pair of warps so Exp2 intra-warp and
// warp-aligned kernels process the exact same multiset of inputs per branch.
__global__ void init_diverge_input_kernel(float* __restrict__ data, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        const size_t group64 = (i >> 6) % 17ULL;
        data[i] = 0.25f + 0.5f * static_cast<float>(group64) / 17.0f;
    }
}

// Exact dyadic fractions {1/16, 2/16, 3/16, 4/16} -> mean = 5/32 = 0.15625.
// For N = 33,554,432 (2^25), exact sum = 5,242,880.0 (< 2^23), bit-exact in FP32.
__global__ void init_reduce_input_kernel(float* __restrict__ data, size_t n) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        data[i] = 0.0625f * static_cast<float>((i & 3ULL) + 1ULL);
    }
}

// ============================================================================
// Experiment 1: Coalesced vs Strided Global Memory Access
// ============================================================================
// Templated on STRIDE so each stride has a distinct symbol name in `ncu`
// (e.g., strided_copy_kernel<1>, strided_copy_kernel<8>, strided_copy_kernel<32>).
// Each thread reads 1 float and writes 1 float at index (tid * STRIDE).
// A 32-byte L2/DRAM sector holds 8 floats:
//   STRIDE=1 ->  4 sectors/warp (100% sector utilization)
//   STRIDE=2 ->  8 sectors/warp ( 50% sector utilization)
//   STRIDE=4 -> 16 sectors/warp ( 25% sector utilization)
//   STRIDE=8 -> 32 sectors/warp (12.5% sector utilization, 1 float/sector)
//   STRIDE=16,32 -> still 32 sectors/warp, but more 128B cache lines & TLB span.

template <int STRIDE>
__global__ void strided_copy_kernel(const float* __restrict__ in, float* __restrict__ out,
                                    size_t n_active) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n_active) {
        const size_t idx = tid * static_cast<size_t>(STRIDE);
        out[idx] = in[idx] * 1.0001f + 0.5f;
    }
}

template <int STRIDE>
static double benchmark_strided_copy(const float* d_in, float* d_out, size_t n_active, int warmup,
                                     int iters, double baseline_bw_gbps) {
    constexpr int BLOCK = 256;
    const unsigned int grid = static_cast<unsigned int>((n_active + BLOCK - 1) / BLOCK);

    for (int w = 0; w < warmup; ++w) {
        strided_copy_kernel<STRIDE><<<grid, BLOCK>>>(d_in, d_out, n_active);
        CUDA_CHECK_KERNEL();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start{}, stop{};
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));
    for (int it = 0; it < iters; ++it) {
        strided_copy_kernel<STRIDE><<<grid, BLOCK>>>(d_in, d_out, n_active);
        CUDA_CHECK_KERNEL();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    // Spot-check first, middle, and last active elements for correctness.
    const size_t check_tids[3] = {0, n_active / 2, n_active - 1};
    bool ok = true;
    for (size_t t : check_tids) {
        const size_t idx = t * static_cast<size_t>(STRIDE);
        float h_out = 0.0f;
        CUDA_CHECK(cudaMemcpy(&h_out, d_out + idx, sizeof(float), cudaMemcpyDeviceToHost));
        const float expected_in = static_cast<float>(idx & 1023ULL) * 0.001f + 1.0f;
        const float expected_out = expected_in * 1.0001f + 0.5f;
        if (std::fabs(h_out - expected_out) > 1e-4f) {
            ok = false;
        }
    }

    const double avg_ms = static_cast<double>(total_ms) / static_cast<double>(iters);
    const double logical_bytes = 2.0 * static_cast<double>(n_active) * sizeof(float);
    const double eff_bw_gbps = (logical_bytes / 1e9) / (avg_ms / 1e3);
    const int theory_sectors = (STRIDE < 8) ? (4 * STRIDE) : 32;
    const double ratio = (baseline_bw_gbps > 0.0) ? (eff_bw_gbps / baseline_bw_gbps) : 1.0;

    std::printf(
        "  stride=%2d | avg=%8.3f ms | eff_BW=%7.2f GB/s | vs_s1=%5.2fx | "
        "theory_sectors/req=%2d | check=%s\n",
        STRIDE, avg_ms, eff_bw_gbps, ratio, theory_sectors, ok ? "PASS" : "FAIL");
    return eff_bw_gbps;
}

static void run_exp1_coalescing(const Config& cfg) {
    std::printf("[Exp 1] Global Memory Coalescing vs Strided Access\n");
    std::printf("  n_active = %zu floats | logical R+W = %.2f MiB (%.2f MB) | warmup=%d iters=%d\n",
                cfg.n_coalesce,
                2.0 * static_cast<double>(cfg.n_coalesce) * sizeof(float) / (1024.0 * 1024.0),
                2.0 * static_cast<double>(cfg.n_coalesce) * sizeof(float) / 1e6, cfg.warmup,
                cfg.iters);

    const int max_stride = (cfg.target_stride > 0) ? cfg.target_stride : 32;
    const size_t total_elems = cfg.n_coalesce * static_cast<size_t>(max_stride);
    const size_t buf_bytes = total_elems * sizeof(float);

    std::printf("  allocating 2 buffers x %.2f GiB (max_stride=%d)\n",
                static_cast<double>(buf_bytes) / (1024.0 * 1024.0 * 1024.0), max_stride);

    float* d_in = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, buf_bytes));
    CUDA_CHECK(cudaMalloc(&d_out, buf_bytes));

    init_coalesce_input_kernel<<<1024, 256>>>(d_in, total_elems);
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaMemset(d_out, 0, buf_bytes));
    CUDA_CHECK(cudaDeviceSynchronize());

    double bw_s1 = 0.0;
    auto should_run = [&](int s) { return cfg.target_stride == 0 || cfg.target_stride == s; };

    if (should_run(1))
        bw_s1 = benchmark_strided_copy<1>(d_in, d_out, cfg.n_coalesce, cfg.warmup, cfg.iters, 0.0);
    if (should_run(2))
        benchmark_strided_copy<2>(d_in, d_out, cfg.n_coalesce, cfg.warmup, cfg.iters, bw_s1);
    if (should_run(4))
        benchmark_strided_copy<4>(d_in, d_out, cfg.n_coalesce, cfg.warmup, cfg.iters, bw_s1);
    if (should_run(8))
        benchmark_strided_copy<8>(d_in, d_out, cfg.n_coalesce, cfg.warmup, cfg.iters, bw_s1);
    if (should_run(16))
        benchmark_strided_copy<16>(d_in, d_out, cfg.n_coalesce, cfg.warmup, cfg.iters, bw_s1);
    if (should_run(32))
        benchmark_strided_copy<32>(d_in, d_out, cfg.n_coalesce, cfg.warmup, cfg.iters, bw_s1);

    if (cfg.target_stride != 0 && cfg.target_stride != 1 && cfg.target_stride != 2 &&
        cfg.target_stride != 4 && cfg.target_stride != 8 && cfg.target_stride != 16 &&
        cfg.target_stride != 32) {
        std::fprintf(stderr, "Unsupported --stride=%d (must be one of 0,1,2,4,8,16,32)\n",
                     cfg.target_stride);
    }

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    std::printf("\n");
}

// ============================================================================
// Experiment 2: Warp Divergence (Intra-Warp Split vs Warp-Aligned Branch)
// ============================================================================
// Both branches execute ~6 FP32 instructions per loop iteration with strictly
// contracting dynamics (no NaN/Inf) and structurally distinct dataflow plus
// `#pragma unroll 1` so nvcc -O3 emits two real branch paths instead of
// merging or predicating away the branch.

__device__ __forceinline__ float branch_path_a(float x, int iters) {
    float a = x;
    float b = 0.5f * x;
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        a = fmaf(a, 0.9991f, 0.0005f);
        b = fmaf(b, 0.9989f, 0.0007f);
        a = fmaf(a, 0.9993f, 0.0004f * b);
        b = fmaf(b, 0.9992f, 0.0003f * a);
    }
    return a + b;
}

__device__ __forceinline__ float branch_path_b(float x, int iters) {
    float a = x;
    float b = 0.5f * x;
#pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        float diff = a - b;
        float t1 = fmaf(0.0002f, diff, 0.0009f);
        a = fmaf(b, 0.9985f, t1);
        float t2 = fmaf(-0.0002f, diff, 0.0008f);
        b = fmaf(a, 0.9987f, t2);
        a = fmaf(a, 0.9994f, 0.0003f);
    }
    return a + b;
}

// Even lanes (0,2,...,30) take Path A; odd lanes (1,3,...,31) take Path B.
// Every warp diverges 16/16 and must serialize both paths.
__global__ void diverge_intra_warp_kernel(const float* __restrict__ in, float* __restrict__ out,
                                          size_t n, int iters) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) {
        const float x = in[tid];
        float res = 0.0f;
        if ((tid & 1ULL) == 0ULL) {
            res = branch_path_a(x, iters);
        } else {
            res = branch_path_b(x, iters);
        }
        out[tid] = res;
    }
}

// Even warps ((tid / 32) % 2 == 0) take Path A; odd warps take Path B.
// Identical total grid work (50% Path A, 50% Path B), zero intra-warp divergence.
__global__ void diverge_warp_aligned_kernel(const float* __restrict__ in, float* __restrict__ out,
                                            size_t n, int iters) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid < n) {
        const float x = in[tid];
        float res = 0.0f;
        if (((tid >> 5) & 1ULL) == 0ULL) {
            res = branch_path_a(x, iters);
        } else {
            res = branch_path_b(x, iters);
        }
        out[tid] = res;
    }
}

static void run_exp2_divergence(const Config& cfg) {
    // Round down to a multiple of 64 so both kernels cover exact 64-thread pairs.
    const size_t n = (cfg.n_diverge / 64ULL) * 64ULL;
    const size_t bytes = n * sizeof(float);
    constexpr int BLOCK = 256;
    const unsigned int grid = static_cast<unsigned int>((n + BLOCK - 1) / BLOCK);

    std::printf("[Exp 2] Warp Divergence (Intra-Warp Even/Odd vs Warp-Aligned)\n");
    std::printf("  n = %zu floats | compute_iters = %d | warmup=%d iters=%d\n", n, cfg.div_iters,
                cfg.warmup, cfg.iters);

    float* d_in = nullptr;
    float* d_out_div = nullptr;
    float* d_out_aln = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_out_div, bytes));
    CUDA_CHECK(cudaMalloc(&d_out_aln, bytes));

    init_diverge_input_kernel<<<1024, 256>>>(d_in, n);
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaDeviceSynchronize());

    auto time_kernel = [&](bool intra_warp, float* d_out) -> double {
        for (int w = 0; w < cfg.warmup; ++w) {
            if (intra_warp) {
                diverge_intra_warp_kernel<<<grid, BLOCK>>>(d_in, d_out, n, cfg.div_iters);
            } else {
                diverge_warp_aligned_kernel<<<grid, BLOCK>>>(d_in, d_out, n, cfg.div_iters);
            }
            CUDA_CHECK_KERNEL();
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t start{}, stop{};
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        CUDA_CHECK(cudaEventRecord(start));
        for (int it = 0; it < cfg.iters; ++it) {
            if (intra_warp) {
                diverge_intra_warp_kernel<<<grid, BLOCK>>>(d_in, d_out, n, cfg.div_iters);
            } else {
                diverge_warp_aligned_kernel<<<grid, BLOCK>>>(d_in, d_out, n, cfg.div_iters);
            }
            CUDA_CHECK_KERNEL();
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        return static_cast<double>(total_ms) / static_cast<double>(cfg.iters);
    };

    const double ms_div = time_kernel(true, d_out_div);
    const double ms_aln = time_kernel(false, d_out_aln);

    // Verify mathematical equivalence of total output sum across both kernels.
    std::vector<float> h_div(n);
    std::vector<float> h_aln(n);
    CUDA_CHECK(cudaMemcpy(h_div.data(), d_out_div, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_aln.data(), d_out_aln, bytes, cudaMemcpyDeviceToHost));

    double sum_div = 0.0;
    double sum_aln = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum_div += static_cast<double>(h_div[i]);
        sum_aln += static_cast<double>(h_aln[i]);
    }
    const double rel_diff = std::fabs(sum_div - sum_aln) / std::fmax(1.0, std::fabs(sum_aln));
    const bool ok = std::isfinite(sum_div) && std::isfinite(sum_aln) && (rel_diff < 1e-5);

    std::printf("  intra_warp   ((tid & 1) == 0)      | avg=%8.3f ms | checksum=%.2f\n", ms_div,
                sum_div);
    std::printf("  warp_aligned (((tid >> 5) & 1)==0) | avg=%8.3f ms | checksum=%.2f\n", ms_aln,
                sum_aln);
    std::printf(
        "  divergence_slowdown = %.2fx (aligned speedup = %.2fx) | "
        "rel_diff=%.2e | check=%s\n\n",
        ms_div / ms_aln, ms_div / ms_aln, rel_diff, ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out_div));
    CUDA_CHECK(cudaFree(d_out_aln));
}

// ============================================================================
// Experiment 3: Parallel Reduction (Naive Divergent vs Warp Shuffle)
// ============================================================================

// Kernel 3A: Textbook divergent interleaved tree reduction (Harris Reduction #1).
// Suffers from:
//   1. Severe intra-warp branch divergence via `tid % (2 * s) == 0`
//   2. Expensive runtime integer modulo instructions
//   3. Redundant multi-stage shared-memory traffic (note: Harris #1 is actually
//      bank-conflict-free because active `tid % 32` and `(tid + s) % 32` are
//      distinct within a warp; Harris #2 `index = 2 * s * tid` is what causes
//      bank conflicts — verify with ncu shared-load bank-conflict counter)
//   4. Unnecessary __syncthreads() barriers even inside the last warp
__global__ void reduce_naive_divergent_kernel(const float* __restrict__ in, float* __restrict__ out,
                                              size_t n) {
    __shared__ float sdata[256];
    const unsigned int tid = threadIdx.x;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;

    sdata[tid] = (idx < n) ? in[idx] : 0.0f;
    __syncthreads();

    for (unsigned int s = 1; s < blockDim.x; s *= 2) {
        if ((tid % (2 * s)) == 0) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[blockIdx.x] = sdata[0];
    }
}

// Warp-level register reduction using __shfl_down_sync (CUDA 9+ ITS safe).
// All 32 lanes in the warp MUST participate (FULL_MASK = 0xffffffffu).
__device__ __forceinline__ float warp_reduce_sum(float val) {
    constexpr unsigned int FULL_MASK = 0xffffffffu;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(FULL_MASK, val, offset);
    }
    return val;
}

// Kernel 3B: Sequential coalesced grid-stride accumulation + Warp Shuffle.
// Eliminates modulo divergence and multi-stage shared-memory tree/barrier
// overhead (replaces shared-memory tree reduction with register warp shuffles:
// only 1 __syncthreads() and 128 bytes of shared memory).
__global__ void reduce_warp_shuffle_kernel(const float* __restrict__ in, float* __restrict__ out,
                                           size_t n) {
    float sum = 0.0f;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
         i += stride) {
        sum += in[i];
    }

    // Intra-warp reduction in registers
    sum = warp_reduce_sum(sum);

    // One partial sum per warp into compact shared memory (max 32 warps/block)
    __shared__ float warp_sums[32];
    const int lane = static_cast<int>(threadIdx.x & 31U);
    const int wid = static_cast<int>(threadIdx.x >> 5);
    if (lane == 0) {
        warp_sums[wid] = sum;
    }
    __syncthreads();

    // First warp reduces the sequential warp_sums[0..num_warps-1]
    const int num_warps = static_cast<int>((blockDim.x + 31U) >> 5);
    if (wid == 0) {
        float block_sum = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        block_sum = warp_reduce_sum(block_sum);
        if (lane == 0) {
            out[blockIdx.x] = block_sum;
        }
    }
}

static float* launch_reduce_naive_full(const float* d_in, float* d_tmp0, float* d_tmp1, size_t n) {
    constexpr int BLOCK = 256;
    const float* cur_in = d_in;
    float* cur_out = d_tmp0;
    size_t cur_n = n;

    while (true) {
        const unsigned int grid = static_cast<unsigned int>((cur_n + BLOCK - 1) / BLOCK);
        reduce_naive_divergent_kernel<<<grid, BLOCK>>>(cur_in, cur_out, cur_n);
        CUDA_CHECK_KERNEL();
        if (grid == 1) {
            return cur_out;
        }
        cur_n = grid;
        cur_in = cur_out;
        cur_out = (cur_out == d_tmp0) ? d_tmp1 : d_tmp0;
    }
}

static float* launch_reduce_shuffle_full(const float* d_in, float* d_tmp0, float* d_tmp1,
                                         size_t n) {
    constexpr int BLOCK = 256;
    const unsigned int max_blocks = 1024;
    const unsigned int needed = static_cast<unsigned int>((n + BLOCK - 1) / BLOCK);
    const unsigned int grid1 = (needed < max_blocks) ? needed : max_blocks;

    reduce_warp_shuffle_kernel<<<grid1, BLOCK>>>(d_in, d_tmp0, n);
    CUDA_CHECK_KERNEL();
    if (grid1 == 1) {
        return d_tmp0;
    }
    reduce_warp_shuffle_kernel<<<1, BLOCK>>>(d_tmp0, d_tmp1, grid1);
    CUDA_CHECK_KERNEL();
    return d_tmp1;
}

static void run_exp3_reduction(const Config& cfg) {
    const size_t n = cfg.n_reduce;
    const size_t bytes = n * sizeof(float);
    constexpr int BLOCK = 256;
    const size_t tmp0_elems = (n + BLOCK - 1) / BLOCK;
    const size_t tmp1_elems = (tmp0_elems + BLOCK - 1) / BLOCK + 1;

    std::printf("[Exp 3] Parallel Reduction (Naive Divergent Tree vs Warp Shuffle)\n");
    std::printf("  n = %zu floats | input read = %.2f MiB (%.2f MB) | warmup=%d iters=%d\n", n,
                static_cast<double>(bytes) / (1024.0 * 1024.0), static_cast<double>(bytes) / 1e6,
                cfg.warmup, cfg.iters);

    // Exact host reference in double precision
    double cpu_ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        cpu_ref += 0.0625 * static_cast<double>((i & 3ULL) + 1ULL);
    }

    float* d_in = nullptr;
    float* d_tmp0 = nullptr;
    float* d_tmp1 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, bytes));
    CUDA_CHECK(cudaMalloc(&d_tmp0, tmp0_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tmp1, tmp1_elems * sizeof(float)));

    init_reduce_input_kernel<<<1024, 256>>>(d_in, n);
    CUDA_CHECK_KERNEL();
    CUDA_CHECK(cudaDeviceSynchronize());

    auto bench_reduce = [&](bool use_shuffle, float& h_result) -> double {
        float* res_ptr = nullptr;
        for (int w = 0; w < cfg.warmup; ++w) {
            res_ptr = use_shuffle ? launch_reduce_shuffle_full(d_in, d_tmp0, d_tmp1, n)
                                  : launch_reduce_naive_full(d_in, d_tmp0, d_tmp1, n);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        cudaEvent_t start{}, stop{};
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        CUDA_CHECK(cudaEventRecord(start));
        for (int it = 0; it < cfg.iters; ++it) {
            res_ptr = use_shuffle ? launch_reduce_shuffle_full(d_in, d_tmp0, d_tmp1, n)
                                  : launch_reduce_naive_full(d_in, d_tmp0, d_tmp1, n);
        }
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));

        CUDA_CHECK(cudaMemcpy(&h_result, res_ptr, sizeof(float), cudaMemcpyDeviceToHost));
        return static_cast<double>(total_ms) / static_cast<double>(cfg.iters);
    };

    float naive_sum = 0.0f;
    float shfl_sum = 0.0f;
    const double ms_naive = bench_reduce(false, naive_sum);
    const double ms_shfl = bench_reduce(true, shfl_sum);

    const double bw_naive = (static_cast<double>(bytes) / 1e9) / (ms_naive / 1e3);
    const double bw_shfl = (static_cast<double>(bytes) / 1e9) / (ms_shfl / 1e3);

    const double err_naive =
        std::fabs(static_cast<double>(naive_sum) - cpu_ref) / std::fmax(1.0, std::fabs(cpu_ref));
    const double err_shfl =
        std::fabs(static_cast<double>(shfl_sum) - cpu_ref) / std::fmax(1.0, std::fabs(cpu_ref));

    std::printf("  cpu_reference    | sum = %.2f\n", cpu_ref);
    std::printf(
        "  naive_divergent  | avg=%8.3f ms | eff_BW=%7.2f GB/s | sum=%.2f | "
        "rel_err=%.2e | check=%s\n",
        ms_naive, bw_naive, static_cast<double>(naive_sum), err_naive,
        (err_naive < 1e-5) ? "PASS" : "FAIL");
    std::printf(
        "  warp_shuffle     | avg=%8.3f ms | eff_BW=%7.2f GB/s | sum=%.2f | "
        "rel_err=%.2e | check=%s\n",
        ms_shfl, bw_shfl, static_cast<double>(shfl_sum), err_shfl,
        (err_shfl < 1e-5) ? "PASS" : "FAIL");
    std::printf("  shuffle_speedup  = %.2fx\n\n", ms_naive / ms_shfl);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_tmp0));
    CUDA_CHECK(cudaFree(d_tmp1));
}

// ============================================================================
// Entry Point
// ============================================================================

int main(int argc, char** argv) {
    const Config cfg = parse_args(argc, argv);
    print_device_info();

    if (cfg.mode == RunMode::All || cfg.mode == RunMode::Coalesce) {
        run_exp1_coalescing(cfg);
    }
    if (cfg.mode == RunMode::All || cfg.mode == RunMode::Diverge) {
        run_exp2_divergence(cfg);
    }
    if (cfg.mode == RunMode::All || cfg.mode == RunMode::Reduce) {
        run_exp3_reduction(cfg);
    }

    return EXIT_SUCCESS;
}

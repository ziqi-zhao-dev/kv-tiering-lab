// W3-DIAG: PCIe Host-Device Transfer Bandwidth Microbenchmark (copybw.cu)
//
// Target Hardware : RTX 4060 Ti 16 GB (AD106, SM 8.9, PCIe 4.0 x8 @ 16 GT/s)
// Toolchain       : CUDA 13.0 (nvidia/cuda:13.0.2-devel-ubuntu24.04)
// Build           : nvcc -O3 -arch=sm_89 -o copybw copybw.cu
// Run (Docker)    : docker run --rm --gpus all --ulimit memlock=-1:-1 ... ./copybw
// Optional flags  : --no-bidir | --target-mb <N> | --help

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      std::fprintf(stderr, "CUDA error at %s:%d: %s (%d)\n", __FILE__,         \
                   __LINE__, cudaGetErrorString(err), static_cast<int>(err));  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

namespace {

constexpr std::size_t kKiB = 1024ULL;
constexpr std::size_t kMiB = 1024ULL * 1024ULL;
constexpr double kBytesPerGB = 1e9;                          // SI decimal GB
constexpr double kBytesPerGiB = 1073741824.0;                // IEC binary 2^30
constexpr double kPcie4x8LinkCeilingGBs = 16.0 * 128.0 / 130.0;  // ~15.7538 GB/s

struct SizeSpec {
  const char* label;
  std::size_t bytes;
  const char* note;
};

// Transfer sweep anchored to Qwen2.5-7B-Instruct-AWQ (64-token KV block):
//   - 64 KiB  = 1 layer, 1 side (K or V): 64 * 4 KV-heads * 128 dim * 2 B
//   - 128 KiB = 1 layer, K+V
//   - 3.5 MiB = all 28 layers, K+V (3,584 KiB = 3,670,016 B)
//   - 64 MiB  = steady-state PCIe saturation anchor
const SizeSpec kSizes[] = {
    {"64 KiB",  64ULL * kKiB,   "1-layer 1-side 64-tok KV"},
    {"128 KiB", 128ULL * kKiB,  "1-layer K+V 64-tok KV"},
    {"256 KiB", 256ULL * kKiB,  ""},
    {"512 KiB", 512ULL * kKiB,  ""},
    {"1 MiB",   1ULL * kMiB,    ""},
    {"2 MiB",   2ULL * kMiB,    ""},
    {"3.5 MiB", 3584ULL * kKiB, "all-28-layer 64-tok KV"},
    {"4 MiB",   4ULL * kMiB,    ""},
    {"8 MiB",   8ULL * kMiB,    ""},
    {"16 MiB",  16ULL * kMiB,   ""},
    {"32 MiB",  32ULL * kMiB,   ""},
    {"64 MiB",  64ULL * kMiB,   "saturation anchor"},
};

struct BenchResult {
  double gb_s;        // SI decimal GB/s (1 GB = 10^9 B)
  double gib_s;       // IEC binary GiB/s (1 GiB = 2^30 B)
  double latency_us;  // Mean time per single transfer (or per bidir pair) in us
};

struct RowResult {
  const SizeSpec* spec;
  int iters;
  BenchResult page_h2d;
  BenchResult page_d2h;
  BenchResult pin_h2d;
  BenchResult pin_d2h;
  BenchResult pin_bidir;
};

int compute_iters(std::size_t bytes, std::size_t target_bytes) {
  const std::size_t raw = (target_bytes + bytes - 1ULL) / bytes;
  const std::size_t kMinIters = 20ULL;
  const std::size_t kMaxIters = 4000ULL;
  const std::size_t clamped = std::max(kMinIters, std::min(kMaxIters, raw));
  return static_cast<int>(clamped);
}

int compute_warmup(int iters) {
  return std::max(5, std::min(50, iters / 10));
}

BenchResult make_result(double total_bytes, float elapsed_ms, int iters) {
  const double elapsed_s = static_cast<double>(elapsed_ms) * 1e-3;
  BenchResult r;
  r.gb_s = (elapsed_s > 0.0) ? (total_bytes / (elapsed_s * kBytesPerGB)) : 0.0;
  r.gib_s =
      (elapsed_s > 0.0) ? (total_bytes / (elapsed_s * kBytesPerGiB)) : 0.0;
  r.latency_us =
      (iters > 0) ? ((static_cast<double>(elapsed_ms) * 1e3) / iters) : 0.0;
  return r;
}

// Pageable memory transfer: uses synchronous cudaMemcpy on stream 0 so the
// GPU-timeline event bracket captures both CPU staging copy and PCIe DMA.
BenchResult bench_unidir_pageable(void* dst, const void* src, std::size_t bytes,
                                  cudaMemcpyKind kind, int warmup, int iters,
                                  cudaEvent_t ev_start, cudaEvent_t ev_stop) {
  for (int i = 0; i < warmup; ++i) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, kind));
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  CUDA_CHECK(cudaEventRecord(ev_start, 0));
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, kind));
  }
  CUDA_CHECK(cudaEventRecord(ev_stop, 0));
  CUDA_CHECK(cudaEventSynchronize(ev_stop));

  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
  return make_result(static_cast<double>(bytes) * static_cast<double>(iters),
                     ms, iters);
}

// Pinned memory unidirectional transfer: pipelines asynchronous DMA operations
// back-to-back on a dedicated non-blocking stream without inter-iter host sync.
BenchResult bench_unidir_pinned(void* dst, const void* src, std::size_t bytes,
                                cudaMemcpyKind kind, int warmup, int iters,
                                cudaStream_t stream, cudaEvent_t ev_start,
                                cudaEvent_t ev_stop) {
  for (int i = 0; i < warmup; ++i) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, stream));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));

  CUDA_CHECK(cudaEventRecord(ev_start, stream));
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, stream));
  }
  CUDA_CHECK(cudaEventRecord(ev_stop, stream));
  CUDA_CHECK(cudaEventSynchronize(ev_stop));

  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
  return make_result(static_cast<double>(bytes) * static_cast<double>(iters),
                     ms, iters);
}

// Pinned memory dual-stream bidirectional transfer (H2D + D2H):
// Uses disjoint host/device buffers and explicit cross-stream event fencing so
// ev_start..ev_stop measures the exact joint makespan max(T_h2d, T_d2h).
// Reported bandwidth is aggregate (2 * bytes * iters) / makespan.
BenchResult bench_bidir_pinned(void* d_dst, const void* h_src_pin,
                               void* h_dst_pin, const void* d_src,
                               std::size_t bytes, int warmup, int iters,
                               cudaStream_t s_h2d, cudaStream_t s_d2h,
                               cudaEvent_t ev_start, cudaEvent_t ev_done_d2h,
                               cudaEvent_t ev_stop) {
  for (int i = 0; i < warmup; ++i) {
    CUDA_CHECK(
        cudaMemcpyAsync(d_dst, h_src_pin, bytes, cudaMemcpyHostToDevice, s_h2d));
    CUDA_CHECK(
        cudaMemcpyAsync(h_dst_pin, d_src, bytes, cudaMemcpyDeviceToHost, s_d2h));
  }
  CUDA_CHECK(cudaStreamSynchronize(s_h2d));
  CUDA_CHECK(cudaStreamSynchronize(s_d2h));

  CUDA_CHECK(cudaEventRecord(ev_start, s_h2d));
  CUDA_CHECK(cudaStreamWaitEvent(s_d2h, ev_start, 0));
  for (int i = 0; i < iters; ++i) {
    CUDA_CHECK(
        cudaMemcpyAsync(d_dst, h_src_pin, bytes, cudaMemcpyHostToDevice, s_h2d));
    CUDA_CHECK(
        cudaMemcpyAsync(h_dst_pin, d_src, bytes, cudaMemcpyDeviceToHost, s_d2h));
  }
  CUDA_CHECK(cudaEventRecord(ev_done_d2h, s_d2h));
  CUDA_CHECK(cudaStreamWaitEvent(s_h2d, ev_done_d2h, 0));
  CUDA_CHECK(cudaEventRecord(ev_stop, s_h2d));
  CUDA_CHECK(cudaEventSynchronize(ev_stop));

  float ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
  return make_result(
      2.0 * static_cast<double>(bytes) * static_cast<double>(iters), ms, iters);
}

void* alloc_pinned_or_die(std::size_t bytes) {
  void* ptr = nullptr;
  cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
  if (err != cudaSuccess) {
    std::fprintf(stderr, "cudaHostAlloc(%zu bytes) failed: %s (%d)\n", bytes,
                 cudaGetErrorString(err), static_cast<int>(err));
    if (err == cudaErrorMemoryAllocation) {
      std::fprintf(stderr,
                   "Hint: Inside Docker, pass '--ulimit memlock=-1:-1' so "
                   "RLIMIT_MEMLOCK does not block page-locked memory.\n");
    }
    std::exit(EXIT_FAILURE);
  }
  return ptr;
}

void print_usage(const char* prog) {
  std::printf("Usage: %s [--no-bidir] [--target-mb <N>] [--help]\n", prog);
  std::printf("  --no-bidir       Skip dual-stream Pinned H2D+D2H test\n");
  std::printf(
      "  --target-mb <N>  Target volume per timed point in MiB (default 512)\n");
}

}  // namespace

int main(int argc, char** argv) {
  bool run_bidir = true;
  std::size_t target_mb = 512ULL;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--no-bidir") == 0) {
      run_bidir = false;
    } else if (std::strcmp(argv[i], "--target-mb") == 0) {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for --target-mb\n");
        return EXIT_FAILURE;
      }
      long v = std::strtol(argv[++i], nullptr, 10);
      if (v <= 0 || v > 16384) {
        std::fprintf(stderr, "Invalid --target-mb value (expected 1..16384)\n");
        return EXIT_FAILURE;
      }
      target_mb = static_cast<std::size_t>(v);
    } else if (std::strcmp(argv[i], "--help") == 0 ||
               std::strcmp(argv[i], "-h") == 0) {
      print_usage(argv[0]);
      return EXIT_SUCCESS;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      print_usage(argv[0]);
      return EXIT_FAILURE;
    }
  }

  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count <= 0) {
    std::fprintf(stderr, "No CUDA-capable GPU detected.\n");
    return EXIT_FAILURE;
  }

  const int dev = 0;
  CUDA_CHECK(cudaSetDevice(dev));

  // Query device metadata using CUDA 13.0-safe APIs (cudaDeviceGetAttribute).
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  int cc_major = 0;
  int cc_minor = 0;
  int async_engines = 0;
  int drv_ver = 0;
  int rt_ver = 0;
  char pci_bus_id[32] = {0};
  CUDA_CHECK(
      cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
  CUDA_CHECK(
      cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev));
  CUDA_CHECK(
      cudaDeviceGetAttribute(&async_engines, cudaDevAttrAsyncEngineCount, dev));
  CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), dev));
  CUDA_CHECK(cudaDriverGetVersion(&drv_ver));
  CUDA_CHECK(cudaRuntimeGetVersion(&rt_ver));

  constexpr std::size_t kNumSizes = sizeof(kSizes) / sizeof(kSizes[0]);
  const std::size_t max_bytes = kSizes[kNumSizes - 1].bytes;
  const std::size_t target_bytes = target_mb * kMiB;

  // Allocate host (pageable + 2x pinned) and device (2x VRAM) buffers.
  uint8_t* h_page = static_cast<uint8_t*>(std::malloc(max_bytes));
  if (!h_page) {
    std::fprintf(stderr, "malloc(%zu bytes) failed.\n", max_bytes);
    return EXIT_FAILURE;
  }
  uint8_t* h_pin_src = static_cast<uint8_t*>(alloc_pinned_or_die(max_bytes));
  uint8_t* h_pin_dst = static_cast<uint8_t*>(alloc_pinned_or_die(max_bytes));

  void* d_src = nullptr;
  void* d_dst = nullptr;
  CUDA_CHECK(cudaMalloc(&d_src, max_bytes));
  CUDA_CHECK(cudaMalloc(&d_dst, max_bytes));

  // First-touch every physical page on host & initialize device memory to avoid
  // demand-paging / zero-page faults during timed transfers.
  std::memset(h_page, 0xA5, max_bytes);
  std::memset(h_pin_src, 0x5A, max_bytes);
  std::memset(h_pin_dst, 0x00, max_bytes);
  CUDA_CHECK(cudaMemset(d_src, 0x3C, max_bytes));
  CUDA_CHECK(cudaMemset(d_dst, 0x00, max_bytes));
  CUDA_CHECK(cudaDeviceSynchronize());

  cudaStream_t s_h2d = nullptr;
  cudaStream_t s_d2h = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&s_h2d, cudaStreamNonBlocking));
  CUDA_CHECK(cudaStreamCreateWithFlags(&s_d2h, cudaStreamNonBlocking));

  cudaEvent_t ev_start = nullptr;
  cudaEvent_t ev_done_d2h = nullptr;
  cudaEvent_t ev_stop = nullptr;
  CUDA_CHECK(cudaEventCreate(&ev_start));
  CUDA_CHECK(cudaEventCreate(&ev_done_d2h));
  CUDA_CHECK(cudaEventCreate(&ev_stop));

  // Sanity round-trip check (64 KiB) + PCIe ASPM L1 wake-up (16 MiB bursts).
  // W1-DIAG showed idle LnkSta drops to 2.5 GT/s (ASPM L1); waking the link
  // before the first timed point keeps 64 KiB at Gen4 16 GT/s.
  CUDA_CHECK(cudaMemcpy(d_dst, h_pin_src, 64ULL * kKiB, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(h_pin_dst, d_dst, 64ULL * kKiB, cudaMemcpyDeviceToHost));
  if (h_pin_dst[0] != 0x5A || h_pin_dst[64ULL * kKiB - 1] != 0x5A) {
    std::fprintf(stderr, "Sanity round-trip integrity check failed.\n");
    return EXIT_FAILURE;
  }
  const std::size_t wake_bytes = 16ULL * kMiB;
  for (int i = 0; i < 10; ++i) {
    CUDA_CHECK(cudaMemcpyAsync(d_dst, h_pin_src, wake_bytes,
                               cudaMemcpyHostToDevice, s_h2d));
    CUDA_CHECK(cudaMemcpyAsync(h_pin_dst, d_src, wake_bytes,
                               cudaMemcpyDeviceToHost, s_d2h));
  }
  CUDA_CHECK(cudaDeviceSynchronize());

  // Print header banner.
  std::printf(
      "========================================================================="
      "======\n");
  std::printf("W3-DIAG: PCIe Host-Device Transfer Microbenchmark (copybw.cu)\n");
  std::printf(
      "========================================================================="
      "======\n");
  std::printf("Device          : %s (SM %d.%d, PCI %s)\n", prop.name, cc_major,
              cc_minor, pci_bus_id);
  std::printf("VRAM            : %.2f GiB\n",
              static_cast<double>(prop.totalGlobalMem) / kBytesPerGiB);
  std::printf("Async Copy Engs : %d (%s)\n", async_engines,
              async_engines >= 2
                  ? "dual H2D/D2H copy engines"
                  : "single shared copy engine; bidir H2D+D2H serializes");
  std::printf("CUDA Driver/RT  : %d.%d / %d.%d\n", drv_ver / 1000,
              (drv_ver % 1000) / 10, rt_ver / 1000, (rt_ver % 1000) / 10);
  std::printf("Target Volume   : %zu MiB/point (iters clamped to [20, 4000])\n",
              target_mb);
  std::printf(
      "Bandwidth Unit  : SI GB/s (1 GB = 10^9 B); GiB/s = GB/s / 1.073742\n");
  std::printf(
      "Ref Ceiling     : PCIe 4.0 x8 link %.3f GB/s (%.3f GiB/s); "
      "expected pinned ~12-13 GB/s\n",
      kPcie4x8LinkCeilingGBs,
      kPcie4x8LinkCeilingGBs * kBytesPerGB / kBytesPerGiB);
  std::printf(
      "-------------------------------------------------------------------------"
      "------\n");

  if (run_bidir) {
    std::printf(
        "%-8s | %10s | %5s | %8s | %8s | %8s | %8s | %10s\n", "Size", "Bytes",
        "Iters", "Page H2D", "Page D2H", "Pin H2D", "Pin D2H", "Pin Bidir*");
    std::printf(
        "---------+------------+-------+----------+----------+----------+-------"
        "---+-----------\n");
  } else {
    std::printf("%-8s | %10s | %5s | %8s | %8s | %8s | %8s\n", "Size", "Bytes",
                "Iters", "Page H2D", "Page D2H", "Pin H2D", "Pin D2H");
    std::printf(
        "---------+------------+-------+----------+----------+----------+-------"
        "---\n");
  }

  RowResult rows[kNumSizes];
  for (std::size_t idx = 0; idx < kNumSizes; ++idx) {
    const SizeSpec& spec = kSizes[idx];
    const int iters = compute_iters(spec.bytes, target_bytes);
    const int warmup = compute_warmup(iters);

    RowResult row;
    row.spec = &spec;
    row.iters = iters;
    row.page_h2d = bench_unidir_pageable(
        d_dst, h_page, spec.bytes, cudaMemcpyHostToDevice, warmup, iters,
        ev_start, ev_stop);
    row.page_d2h = bench_unidir_pageable(
        h_page, d_src, spec.bytes, cudaMemcpyDeviceToHost, warmup, iters,
        ev_start, ev_stop);
    row.pin_h2d = bench_unidir_pinned(
        d_dst, h_pin_src, spec.bytes, cudaMemcpyHostToDevice, warmup, iters,
        s_h2d, ev_start, ev_stop);
    row.pin_d2h = bench_unidir_pinned(
        h_pin_dst, d_src, spec.bytes, cudaMemcpyDeviceToHost, warmup, iters,
        s_d2h, ev_start, ev_stop);
    if (run_bidir) {
      row.pin_bidir = bench_bidir_pinned(
          d_dst, h_pin_src, h_pin_dst, d_src, spec.bytes, warmup, iters, s_h2d,
          s_d2h, ev_start, ev_done_d2h, ev_stop);
    } else {
      row.pin_bidir = {0.0, 0.0, 0.0};
    }
    rows[idx] = row;

    if (run_bidir) {
      std::printf("%-8s | %10zu | %5d | %8.2f | %8.2f | %8.2f | %8.2f | %10.2f\n",
                  spec.label, spec.bytes, iters, row.page_h2d.gb_s,
                  row.page_d2h.gb_s, row.pin_h2d.gb_s, row.pin_d2h.gb_s,
                  row.pin_bidir.gb_s);
    } else {
      std::printf("%-8s | %10zu | %5d | %8.2f | %8.2f | %8.2f | %8.2f\n",
                  spec.label, spec.bytes, iters, row.page_h2d.gb_s,
                  row.page_d2h.gb_s, row.pin_h2d.gb_s, row.pin_d2h.gb_s);
    }
    std::fflush(stdout);
  }

  if (run_bidir) {
    std::printf(
        "* Pin Bidir = aggregate (H2D + D2H) bytes / joint makespan across 2 "
        "non-blocking streams.\n");
  }

  // Compact KV-offload anchor summary (64 KiB, 128 KiB, 3.5 MiB, 64 MiB).
  const std::size_t kAnchors[] = {0, 1, 6, 11};
  std::printf(
      "\n-----------------------------------------------------------------------"
      "--------\n");
  std::printf(
      "KV-Offload Anchor Summary (SI GB/s | IEC GiB/s | Single-Transfer Latency "
      "us)\n");
  std::printf(
      "-------------------------------------------------------------------------"
      "------\n");
  std::printf("%-8s | %7s %7s %8s | %7s %7s %8s | %6s | %s\n", "Size",
              "H2D GB", "H2D GiB", "H2D us", "D2H GB", "D2H GiB", "D2H us",
              "%Link", "Anchor Role");
  std::printf(
      "---------+--------------------------+--------------------------+--------+"
      "--------------------------\n");
  for (std::size_t a : kAnchors) {
    const RowResult& r = rows[a];
    const double eff_pct =
        100.0 * std::max(r.pin_h2d.gb_s, r.pin_d2h.gb_s) / kPcie4x8LinkCeilingGBs;
    std::printf("%-8s | %7.2f %7.2f %8.2f | %7.2f %7.2f %8.2f | %5.1f%% | %s\n",
                r.spec->label, r.pin_h2d.gb_s, r.pin_h2d.gib_s,
                r.pin_h2d.latency_us, r.pin_d2h.gb_s, r.pin_d2h.gib_s,
                r.pin_d2h.latency_us, eff_pct, r.spec->note);
  }

  const RowResult& r64k = rows[0];
  const RowResult& r3_5m = rows[6];
  const RowResult& r64m = rows[11];
  const double uncoalesced_h2d_us = 56.0 * r64k.pin_h2d.latency_us;
  const double coalesced_h2d_us = r3_5m.pin_h2d.latency_us;
  const double uncoalesced_d2h_us = 56.0 * r64k.pin_d2h.latency_us;
  const double coalesced_d2h_us = r3_5m.pin_d2h.latency_us;

  std::printf("\nKey Diagnostic Ratios (Qwen2.5-7B 64-tok KV Block):\n");
  std::printf(
      "  - Fragmentation cliff (3.5 MiB / 64 KiB Pin BW) : H2D %.2fx | D2H "
      "%.2fx\n",
      r64k.pin_h2d.gb_s > 0.0 ? (r3_5m.pin_h2d.gb_s / r64k.pin_h2d.gb_s) : 0.0,
      r64k.pin_d2h.gb_s > 0.0 ? (r3_5m.pin_d2h.gb_s / r64k.pin_d2h.gb_s) : 0.0);
  std::printf(
      "  - Pinned / Pageable speedup @ 3.5 MiB           : H2D %.2fx | D2H "
      "%.2fx\n",
      r3_5m.page_h2d.gb_s > 0.0 ? (r3_5m.pin_h2d.gb_s / r3_5m.page_h2d.gb_s)
                                : 0.0,
      r3_5m.page_d2h.gb_s > 0.0 ? (r3_5m.pin_d2h.gb_s / r3_5m.page_d2h.gb_s)
                                : 0.0);
  std::printf(
      "  - Pinned / Pageable speedup @ 64 MiB            : H2D %.2fx | D2H "
      "%.2fx\n",
      r64m.page_h2d.gb_s > 0.0 ? (r64m.pin_h2d.gb_s / r64m.page_h2d.gb_s) : 0.0,
      r64m.page_d2h.gb_s > 0.0 ? (r64m.pin_d2h.gb_s / r64m.page_d2h.gb_s) : 0.0);
  std::printf(
      "  - 1 KV Block (3.5 MiB) H2D time                 : 56x64KiB %.1f us vs "
      "1x3.5MiB %.1f us\n",
      uncoalesced_h2d_us, coalesced_h2d_us);
  std::printf(
      "  - 1 KV Block (3.5 MiB) D2H time                 : 56x64KiB %.1f us vs "
      "1x3.5MiB %.1f us\n",
      uncoalesced_d2h_us, coalesced_d2h_us);
  std::printf(
      "========================================================================="
      "======\n");

  CUDA_CHECK(cudaEventDestroy(ev_start));
  CUDA_CHECK(cudaEventDestroy(ev_done_d2h));
  CUDA_CHECK(cudaEventDestroy(ev_stop));
  CUDA_CHECK(cudaStreamDestroy(s_h2d));
  CUDA_CHECK(cudaStreamDestroy(s_d2h));
  CUDA_CHECK(cudaFree(d_src));
  CUDA_CHECK(cudaFree(d_dst));
  CUDA_CHECK(cudaFreeHost(h_pin_src));
  CUDA_CHECK(cudaFreeHost(h_pin_dst));
  std::free(h_page);
  return EXIT_SUCCESS;
}

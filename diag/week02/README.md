# W2-DIAG: CUDA Execution Model & Microarchitecture Quantitative Verification (RTX 4060 Ti / AD106)

- **Date**: 2026-12-19
- **Hardware**: Intel i7-12700K + 64 GB DDR5 + NVIDIA GeForce RTX 4060 Ti 16 GB (AD106, CC 8.9, 34 SMs, 48 warps/SM, L2 = `32.00 MiB`, 128-bit GDDR6 @ `9.001 GHz` DDR -> `288.0 GB/s` SI peak)
- **Container Toolchain**: `nvidia/cuda:13.0.2-devel-ubuntu24.04` (`nvcc 13.0.88`, `ncu 2025.3.1.0`) with `--gpus all --cap-add=SYS_ADMIN`
- **Build Command**: `nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo w02_warp_coalescing.cu -o /tmp/w02_warp_coalescing`
- **Artifacts**:
  - CUDA microbenchmark source (3 experiments, zero external deps): [`w02_warp_coalescing.cu`](./w02_warp_coalescing.cu)
  - Pure timing raw log (`warmup=5, iters=20`, no `ncu` overhead): [`bench_raw.txt`](./bench_raw.txt)
  - Nsight Compute (`ncu`) hardware counter log (`warmup=0, iters=1`): [`ncu_summary.txt`](./ncu_summary.txt)

---

## 1. Exp 1: Global Memory Coalescing vs Strided Access

- **Config**: `n_active = 16,777,216` floats, logical R+W = `128.00 MiB` (`134.22 MB`, exact `4x` `32.00 MiB` L2 cache), `BLOCK = 256`, all `check = PASS`.
- **Timing** from `bench_raw.txt` (`warmup=5, iters=20`); **Counters** from `ncu_summary.txt` (`warmup=0, iters=1`).

| `STRIDE` | Theory `sectors/req` | `avg (ms)` | `eff_BW (GB/s)` | `vs_s1` | `dram__throughput (%)` | `dram_read / write` | `l1tex sectors/req (ld/st)` | `gld / gst eff (%)` | `L2 hit (%)` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `4` | `0.553` | `242.61` | `1.00x` | `89.19` | `68.27 MB / 46.71 MB` | `4 / 4` | `100 / 100` | `49.90` |
| `2` | `8` | `1.613` | `83.22` | `0.34x` | `89.66` | `263.12 MB / 129.78 MB` | `8 / 8` | `50 / 50` | `33.41` |
| `4` | `16` | `3.282` | `40.89` | `0.17x` | `89.04` | `533.09 MB / 263.93 MB` | `16 / 16` | `25 / 25` | `33.25` |
| `8` | `32` | `6.605` | `20.32` | `0.08x` | `86.98` | `1.08 GB / 531.59 MB` | `32 / 32` | `12.50 / 12.50` | `33.08` |
| `16` | `32` | `6.428` | `20.88` | `0.09x` | `90.31` | `1.09 GB / 535.00 MB` | `32 / 32` | `12.50 / 12.50` | `32.93` |
| `32` | `32` | `6.528` | `20.56` | `0.08x` | `89.16` | `1.08 GB / 536.56 MB` | `32 / 32` | `12.50 / 12.50` | `33.04` |

---

## 2. Exp 2: Warp Divergence (Intra-Warp Split vs Warp-Aligned)

- **Config**: `n = 4,194,304` floats, `compute_iters = 512` (~`640–700 FLOP/B` compute-bound), identical total grid arithmetic work (`checksum = 3857205.74`, `rel_diff = 0.00e+00`, `check = PASS`).

| Kernel | Branch Condition | `avg (ms)` | Slowdown | `ncu` Duration | `sm__throughput (%)` | `dram__throughput (%)` | `branch_uniform (%)` | `active_threads / inst` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `diverge_intra_warp_kernel` | `(tid & 1) == 0` | `3.180` | `1.98x` | `3.88 ms` | `99.68` | `2.04` | `99.90` | `16.04` |
| `diverge_warp_aligned_kernel` | `((tid >> 5) & 1) == 0` | `1.605` | `1.00x` | `1.96 ms` | `99.52` | `5.22` | `100` | `32` |

---

## 3. Exp 3: Parallel Reduction (Naive Divergent Tree vs Warp Shuffle)

- **Config**: `n = 33,554,432` floats (`128.00 MiB` / `134.22 MB` input read), exact dyadic sum `cpu_ref = 5242880.00`, `rel_err = 0.00e+00`, `check = PASS`. `ncu` counters reflect Pass 1 (`131,072` blocks for naive; `1,024` blocks for shuffle).

| Kernel | Launches | Full `avg (ms)` | Full `eff_BW (GB/s)` | Speedup | Pass 1 `ncu` Duration | Pass 1 `dram (%)` | Pass 1 `sm (%)` | Pass 1 `L2 hit (%)` | Pass 1 `branch_uniform (%)` | Pass 1 `active_threads` | Pass 1 `smem_bc (ld / st)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `reduce_naive_divergent_kernel` | `4` | `1.026` | `130.83` | `1.00x` | `1.21 ms` | `40.78` | `68.97` | `3.10` | `100` | `31.92` | `764 / 75,521` |
| `reduce_warp_shuffle_kernel` | `2` | `0.523` | `256.65` | `1.96x` | `526.75 us` | `92.25` | `7.70` | `0.10` | `100` | `31.98` | `0 / 73` |

---

## Conclusions (<= 5 Lines)

1. **Coalescing, 32 B Sector Saturation & Partial-Store Read Amplification (`128 MiB = 4x L2`)**: Logical `eff_BW` falls from `242.61 GB/s` (`stride=1`, `4 sectors/req`, `100%` efficiency) to `83.22 GB/s` (`0.34x`, `stride=2`) and flattens at `20.32–20.88 GB/s` (`0.08–0.09x`, `stride=8/16/32`, `32 sectors/req`, `12.5%` efficiency) while `dram__throughput` stays saturated at `87–90%`. Beyond the `2x–8x` read sector amplification, `dram__bytes_read` doubles further (`263.12 MB` [`~4x`] at `stride=2`, `1.08 GB` [`~16x`] at `stride=8`, vs `68.27 MB` at `stride=1`) — post-hoc hypothesis: partial-sector writes to `out[idx]` trigger L2 write-allocate / read-for-ownership (falsifiable via coalesced `out[tid]`).
2. **Warp Divergence Serialization Penalty (`1.98x` Compute-Bound)**: Under identical grid arithmetic work (`rel_diff = 0`, `sm__throughput > 99.5%`), intra-warp even/odd branching (`3.180 ms`, `16.04` active threads/inst) runs `1.98x` slower than warp-aligned branching (`1.605 ms`, `32` active threads/inst). Because only the outer `if` diverges while 1,024 inner loop branches remain uniform, `branch_uniform` reads `99.90%`, confirming `thread_inst_executed_per_inst_executed` is the decisive divergence counter.
3. **Parallel Reduction (`1.96x` Speedup, Pass 1 `92.25%` GDDR6 Peak)**: Replacing the 4-pass shared-memory tree (`1.026 ms`, full `130.83 GB/s`, Pass 1 `dram = 40.78%`, `sm = 68.97%`) with 2-pass coalesced grid-stride register accumulation + `__shfl_down_sync(0xffffffffu, ...)` + `warp_sums[32]` (`128 B` allocated / `32 B` active for 8 warps, `1` barrier) reduces runtime to `0.523 ms` (full `256.65 GB/s` = `89.1%` peak; Pass 1 `526.75 us`, `dram = 92.25%`, `sm = 7.70%`).
4. **Counter-First Verification (Compiler Predication & Negligible Shared Bank Conflicts)**: `reduce_naive_divergent_kernel` reports `branch_uniform = 100%` and `active_threads = 31.92` despite `sm__throughput = 68.97%` — post-hoc hypothesis: `nvcc 13.0 -O3` lowers the 1-line `if` body to predicated instructions rather than `BRA` (falsifiable via `cuobjdump -sass`); meanwhile shared-load bank conflicts total only `764` across `131,072` blocks (`0.006/block`), and shared-store counts (`75,521` = `~0.06/block-stage`) match single-lane-store shuffle's `73 / 1,024` (`0.07/block`) residual `l1tex` cross-warp arbitration baseline (falsifiable via `L1 Wavefronts Shared Excessive`).
5. **Direct Implication for LLM Inference Kernels**: PagedAttention KV loads must map contiguous warp lanes along `head_dim` to hold `4 sectors/req` (preventing up to `8x` FP32 / `16x` unvectorized FP16 read-sector bandwidth collapse at `~90%` DRAM busy, and `~12x` on strided R+W kernels with partial-store RFO), while Decode RMSNorm and Online Softmax reductions rely on register thread-stride accumulation + warp-shuffle to remain cleanly DRAM-bandwidth-bound.

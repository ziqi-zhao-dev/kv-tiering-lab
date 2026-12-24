# W4-2 End-to-End SGLang `nsys` Profiling & Quantified Bottleneck Report

- **Date**: 2026-12-21
- **Hardware**: Intel Core i7-12700K + 64 GB DDR5 + NVIDIA GeForce RTX 4060 Ti 16 GB (AD106, SM 8.9, PCIe 4.0 x8 `16 GT/s`, GDDR6 `288.0 GB/s` SI peak, L2 `32 MiB`)
- **Host / Driver**: Ubuntu 24.04.1 LTS (Kernel `7.0.0-44-generic`, minor update from `7.0.0-43` in `results/env.md`), NVIDIA Driver `580.178.04` (CUDA `13.0`), `RmProfilingAdminOnly = 0`, `kernel.perf_event_paranoid = 2`
- **Locked Container & Profiler**: `lmsysorg/sglang:v1.0.0-cu130` (`sha256:02dea624d027...`, `sglang 1.0.0`, `PyTorch 2.14.1+cu130`, `FlashInfer 0.7.4`, built-in `nsys 2026.4.1.191-264138605071v0`)
- **Model & Locked KV Pool**: `Qwen/Qwen2.5-7B-Instruct-AWQ` (28 layers, `awq_marlin`, `HF_HUB_OFFLINE=1`, effective Decode weights `4.48 GB` = `3.39 GB` INT4 layers + `1.090 GB` FP16 `lm_head`, single-token KV `56 KiB`), `--max-total-tokens 32768`, `--context-length 4096`, `--mem-fraction-static 0.75`, `page_size=1`, `--disable-radix-cache` (ensures full Prefill + Decode lifecycle is captured without prefix skipping)
- **Physical Lower Bound Reference**: Pure Decode weight read floor = `4.48 GB / 288.0 GB/s = 15.56 ms/step` (`17.57 ms/step` at the Week 1 / Week 2 Load A effective GDDR6 baseline `~255 GB/s`, see [`results/week01/`](../../week01/) and [`results/week02/`](../../week02/)).
- **Evidence Artifacts**:
  - Capture & SQLite analysis scripts: [`diag/week04/run_nsys_profile.sh`](../../../diag/week04/run_nsys_profile.sh) · [`diag/week04/analyze_nsys.py`](../../../diag/week04/analyze_nsys.py)
  - Canonical SQLite JSON & raw `nsys stats` CSVs: [`diag/week04/nsys_sqlite_summary.json`](../../../diag/week04/nsys_sqlite_summary.json) · [`diag/week04/stats/`](../../../diag/week04/stats/) · [`diag/week05/stats/`](../../../diag/week05/stats/)
  - Unbiased Track 1 (no-`nsys`) 3-run benchmarks: [`diag/week05/clean_bench/`](../../../diag/week05/clean_bench/) · [`diag/week05/README.md`](../../../diag/week05/README.md)

---

## 1. End-to-End Prefill vs Decode Timeline Breakdown

All `nsys 2026.4.1` traces use `--trace=cuda,nvtx,osrt --trace-fork-before-exec=true --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop` triggered via SGLang's `POST /start_profile` (`{"activities":["CUDA_PROFILER"]}`) and `POST /stop_profile` after 2 warmup waves. To eliminate `nsys` observer-effect distortion, **unbiased end-to-end TPOT/TTFT** is reported from Track 1 (no `nsys`, 3-run medians) alongside Track 2 SQLite step-level timelines.

> **Profiler Caveats Verified on `nsys 2026.4.1`**:
> 1. Under `--cuda-graph-trace=graph --capture-range=cudaProfilerApi`, `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` retains pre-capture warmup graph replays with negative timestamps (`start < 0`). `analyze_nsys.py` filters `start >= 0` and joins `correlationId` against `CUPTI_ACTIVITY_KIND_RUNTIME` to isolate the exact 23 captured Decode steps.
> 2. Under `--cuda-graph-trace=node`, eager kernels carry `graphId IS NULL` (normalized via `COALESCE(k.graphId, 0)`), and `analyze_nsys.py` anchors Decode steps by grouping `graphId > 0` kernels per `correlationId` so post-`lm_head` graph kernels (`softcap_inplace_logits_kernel`) never straddle step boundaries.

### 1.1 Stage & Configuration Breakdown (Canonical `nsys_sqlite_summary.json` + Track 1 Clean TPOT)

To preserve exact additive row arithmetic (`T_gpu + T_idle = T_step` and `T_gpu / T_step = GPU Active %`), the primary Track 2 breakdown reports the **23-step Decode mean (`decode_all_mean`)** alongside the **22-step steady median (`steady_decode_median`)** `T_step` and `g2g` gap (`9-step mean / 8-step med` for the 10-token NVTX trace).

| Slice / Config | Track 1 Clean `TPOT P50` (ms) | `nsys` Mean `T_step = T_gpu + T_idle` (ms) | Mean `GPU Active` | Steady Med `T_step` `[min–max]` / `g2g` or `idle` (ms) | Decode Launches / Step (`Graph`) | Queue Time `P50` (us) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prefill (`B=1, in=369`, Eager)** (`w4_cg_off_b1`) | — (`TTFT 81.70*`) | `129.670 = 127.910 + 1.760` | `98.64%` | `n=1` (`1` batch) | `468` (`0`) | `53,573.5` |
| **Prefill (`B=1, in=323`, Breakable CG)** (`w4_full_default_graph_b1`) | — (`TTFT 72.50*`) | `123.149 = 121.444 + 1.705` | `98.62%` | `n=1` (`1` batch) | `29` graph frags + `155` eager kerns | `57,347.6` |
| **Decode (`B=1`, Graph OFF, Overlap ON)** (`w4_cg_off_b1`) | `18.82` | `19.042 = 18.258 + 0.784` | `95.88%` | `19.271` `[18.17–19.70]` / idle `0.728` (`intra 0.562`) | `356.3` (`0`) | `1,524.1` |
| **Decode (`B=1`, Graph OFF + Layerwise NVTX)** (`w4_cg_off_nvtx_b1`) | — | `21.298 = 18.510 + 2.788` | `86.92%` | `21.336` `[20.59–22.12]` / idle `2.635` (`intra 1.831`) | `356.9` (`0`) | `448.9` |
| **Decode (`B=1`, Graph ON `graph`, Overlap ON)** (`w5_cg_on_graph_b1`) | **`18.39`** | `18.992 = 18.980 + 0.012` | **`99.94%`** | `19.099` `[17.46–20.03]` / `g2g 0.030` (`idle 0.013`) | `15.6` (`1`, `77.8 us`) | **`18,469.0`** |
| **Decode (`B=1`, Graph ON `node`, Overlap ON)** (`w5_cg_on_node_b1`) | **`18.39`** | `18.439 = 18.373 + 0.066` | `99.66%` (`med 99.89%`) | `18.535` `[17.49–20.22]` / `g2g 0.029` (`in-graph 0.008`) | `15.6` (`1`, `215.6 us`) | **`24,303.2`** |
| **Decode (`B=1`, Graph ON `graph`, Overlap OFF)** (`w4_overlap_off_b1`) | **`19.09`** | `19.131 = 18.367 + 0.764` | **`96.00%`** | `19.618` `[18.20–19.78]` / **`g2g 0.804`** (`idle 0.784`) | `13.6` (`1`, `72.6 us`) | **`1.25`** |
| **Decode (`B=4`, Graph OFF, Overlap ON)** (`w5_cg_off_b4`) | `19.48` | `19.544 = 18.667 + 0.876` | `95.52%` | `19.886` `[18.75–20.18]` / idle `0.751` (`intra 0.585`) | `384.7` (`0`) | `1,512.2` |
| **Decode (`B=4`, Graph ON `graph`, Overlap ON)** (`w5_cg_on_graph_b4`) | **`18.87`** | `19.328 = 19.316 + 0.012` | **`99.94%`** | `19.448` `[17.76–20.93]` / `g2g 0.031` (`idle 0.013`) | `15.6` (`1`, `81.9 us`) | **`18,777.5`** |
| **Decode (`B=4`, Graph ON `node`, Overlap ON)** (`w5_cg_on_node_b4`) | **`18.87`** | `18.779 = 18.759 + 0.020` | **`99.89%`** | `18.919` `[17.78–20.69]` / `g2g 0.030` (`in-graph 0.009`) | `15.6` (`1`, `240.7 us`) | **`24,807.2`** |

> `*` Track 1 `TTFT P50` corresponds to `in = 181–217` tokens (`target=256`); Track 2 `B=1` traces use `in = 323–425` tokens (`target=512`), explaining the proportional Prefill duration (`123–144 ms`). Short `0.5 s` `nsys` bursts also exhibit `17.45–20.93 ms` step-to-step variance (`[post-hoc hypothesis]`: consumer RTX 4060 Ti dynamic GPU/memory clock or thermal boost stepping, falsifiable via `nvidia-smi dmon -s pc` + `--lock-gpu-clocks` / `--lock-memory-clocks`), reinforcing why absolute TPOT deltas are anchored strictly to Track 1 3-run clean medians while `nsys` supplies exact ratios, launch counts, gaps, and queue depth.

### 1.2 Host CUDA Runtime API Summary (Full 24-Step Capture = 1 Prefill + 23 Decode)

| Host API (`nsys_sqlite_summary.json` `api_summary` & `d2h_detail`) | `w4_cg_off_b1` (Eager + Overlap ON) | `w5_cg_on_graph_b1` (Graph ON `graph` + Overlap ON) | `w5_cg_on_node_b1` (Graph ON `node` + Overlap ON) | `w4_overlap_off_b1` (Graph ON `graph` + Overlap OFF) |
| :--- | :--- | :--- | :--- | :--- |
| **`cudaLaunchKernelExC`** | `6,255` calls · `3.03 us` avg (`18.97 ms`) | `436` calls · `3.22 us` avg (`1.40 ms`) | `436` calls · `3.16 us` avg (`1.38 ms`) | `436` calls · `3.24 us` avg (`1.41 ms`) |
| **`cudaLaunchKernel`** | `2,359` calls · `2.91 us` avg (`6.87 ms`) | `358` calls · `3.61 us` avg (`1.29 ms`) | `358` calls · `3.45 us` avg (`1.24 ms`) | `310` calls · `3.70 us` avg (`1.15 ms`) |
| **`cuLaunchKernelEx` (Triton)** | `50` calls · `4.36 us` avg (`0.22 ms`) | `50` calls · `4.64 us` avg (`0.23 ms`) | `50` calls · `4.54 us` avg (`0.23 ms`) | `50` calls · `4.63 us` avg (`0.23 ms`) |
| **`cudaGraphLaunch`** | `0` calls | **`23` calls · `77.78 us` avg (`76.99 us` med)** | **`23` calls · `215.65 us` avg (`2.77x` CUPTI tax)** | **`23` calls · `72.59 us` avg (`72.19 us` med)** |
| **`cudaEventSynchronize`** | `24` calls · `1.89 us` med (`7.52 ms` tot) | **`24` calls · `17.88 ms` med (`524.00 ms` tot)** | **`24` calls · `17.26 ms` med (`522.62 ms` tot)** | `0` calls |
| **`cudaMemcpyAsync`** | **`163` calls · `259.45 ms` tot (`max 114.6 ms`)** | `94` calls · `8.35 us` med (`0.82 ms` tot) | `94` calls · `8.48 us` med (`0.79 ms` tot) | **`94` calls · `547.63 ms` tot (`max 128.3 ms`)** |
| **`D2H dstKind` (`0=Page / 1=Pin`)** | `51` Pageable / `24` Pinned (`8B` GPU `0.736 us` med) | `5` Pageable / **`24` Pinned** (`8B` Host `0.007 ms` med) | `5` Pageable / **`24` Pinned** (`8B` Host `0.007 ms` med) | **`29` Pageable / `0` Pinned** (`8B` Host **`18.57 ms`** med) |
| **`cudaStreamSynchronize`** | `51` calls · `0.82 us` med (`0.06 ms` tot) | `5` calls · `0.66 us` med (`0.01 ms` tot) | `5` calls · `0.65 us` med (`0.01 ms` tot) | `29` calls · `2.13 us` med (`0.07 ms` tot) |

### 1.3 Five-Bucket GPU Kernel Breakdown (`decode_all_mean` 23-Step Mean & Prefill Single Batch)

> Every bucket keeps **both kernel count and kernel duration** strictly aligned (`store_kvcache_kernel` + residual sampling/copy ops are both in Bucket 5 across all columns). Because two minor streams overlap briefly (`~0.026 ms`), sum-of-kernel-durations (`18.399` / `18.785 ms`) exceeds interval-merged `gpu_active_ms` (`18.373` / `18.759 ms`) by `< 0.15%`.

| Kernel Bucket (`nsys_sqlite_summary.json`) | Prefill `B=1` (`369 tok`, `w4_cg_off_b1`) | Decode `B=1` (`w5_cg_on_node_b1`, 23-step mean) | Decode `B=4` (`w5_cg_on_node_b4`, 23-step mean) | Representative Real Kernel Symbols |
| :--- | :---: | :---: | :---: | :--- |
| **1. AWQ Marlin Linear (INT4)** | `117.500 ms` (`91.86%`, `224` kerns) | **`13.568 ms` (`73.74%`, `112.0` kerns)** | **`13.685 ms` (`72.85%`, `112.0` kerns)** | `sglang::device::marlin::Marlin<__half, ...>` (`4 × 28` layers) |
| **2. FP16 `lm_head` GEMV / GEMM** | `4.146 ms` (`3.24%`, `1` kern) | **`4.235 ms` (`23.02%`, `1.0` kern; med `4.017`)** | **`4.310 ms` (`22.94%`, `1.0` kern; med `4.070`)** | `B=1`: `cublasGemv` (`internal::gemvx::kernel`); `B=4`: `cutlass_80_wmma_tensorop_f16_...` |
| **3. FlashInfer Attention (+Merge)** | `1.243 ms` (`0.97%`, `28` kerns) | `0.305 ms` (`1.66%`, `56.0` kerns) | `0.425 ms` (`2.26%`, `56.0` kerns) | `BatchPrefillWithRagged/PagedKVCacheKernel` + `PersistentVariableLengthMergeStatesKernel` |
| **4. Elementwise / Norm / RoPE / Act** | `4.735 ms` (`3.70%`, `143` kerns) | `0.233 ms` (`1.27%`, `143.9` kerns) | `0.261 ms` (`1.39%`, `143.9` kerns) | `FusedAddRMSNormKernel`, `act_and_mul_kernel`, `fused_rope_kernel`, `vectorized_elementwise_kernel` |
| **5. KV Store / Sampling / Copy / Misc** | `0.286 ms` (`0.22%`, `72` kerns) | `0.058 ms` (`0.31%`, `42.4` kerns) | `0.104 ms` (`0.56%`, `70.4` kerns) | `store_kvcache_kernel` (`28`), `argmax_kernel`, `create_flashinfer_kv_indices_triton`, `cub::DeviceScan`, `B=4` extra `direct_copy_kernel_cuda` (`+28`) |
| **Sum of Kernel Durations / Step** | **`127.910 ms`** (`468` kerns) | **`18.399 ms`** (`355.3` kerns) | **`18.785 ms`** (`383.3` kerns) | Decode `Marlin + lm_head` = **`96.76%` (`B=1`) / `95.79%` (`B=4`)** |

---

## 2. Four Quantified System Bottlenecks

### Bottleneck 1: GDDR6 Bandwidth Saturation & Unquantized FP16 `lm_head` Single-Kernel Tax (`96.8%` of Decode GPU Time)
- **Evidence**: Table 1.3 (`w5_cg_on_node_b1` & `w5_cg_on_node_b4` in `nsys_sqlite_summary.json`).
- **Quantified Numbers**:
  - Across `18.399 ms` of `B=1` Decode kernel time (23-step mean), **AWQ INT4 Marlin (`112` kernels, `3.39 GB` weights) takes `13.568 ms` (`73.74%`)** and **a single unquantized FP16 `lm_head` kernel (`[1, 3584] × [3584, 152064]`, `1.090 GB` weights) takes `4.235 ms` mean (`23.02%`; steady median `4.017 ms`)**.
  - Against RTX 4060 Ti's `288.0 GB/s` GDDR6 peak (reported consistently on both bases):
    - **23-step mean basis**: `lm_head` achieves `1.090 GB / 4.235 ms = 257.4 GB/s` (`89.4%` peak), Marlin achieves `3.39 GB / 13.568 ms = 249.9 GB/s` (`86.8%`), and combined `4.48 GB` reaches **`251.6 GB/s` (`87.4%` peak)**.
    - **22-step steady median basis** (`Marlin 13.624 ms`, `lm_head 4.017 ms`): `lm_head` hits **`271.3 GB/s` (`94.2%` peak)**, Marlin hits `248.8 GB/s` (`86.4%`), and combined `4.48 GB` hits **`254.0 GB/s` (`88.2%` peak)** — closely matching the Week 1 / Week 2 Load A `~255 GB/s` (`88.6%`) baseline.
  - Scaling `B=1 → B=4` keeps `Marlin + lm_head` nearly flat (`17.803 → 17.995 ms`, `+1.1%`) while scaling Decode throughput `3.60x` (`54.34 → 195.43 dec tok/s`), confirming small-batch Decode is strictly weight-bandwidth bound (`lm_head` switches from `cublasGemv` at `B=1` to `cutlass_80_wmma_tensorop_f16` GEMM at `B=4`, `4.310 ms` mean / `4.070 ms` med).
- **Root Cause**: Qwen2.5-7B's `152,064` vocabulary leaves `lm_head` in FP16 (`1.090 GB` = **`24.3%` of total `4.48 GB` Decode weights**), creating a `4.0+ ms` single-kernel bandwidth floor per token even though all 28 Transformer blocks are AWQ INT4 quantized.
- **Engineering Levers**: Increase concurrent batch size (amortizing weight reads until hitting the `32,768`-token KV pool wall or TPOT SLO), quantize `lm_head` to FP8/INT8 where accuracy permits, or use speculative decoding (`M > 1` draft tokens verified per weight read) to raise arithmetic intensity toward the Ada Roofline ridge point (next verified in Week 6 cuBLAS Roofline calibration).

### Bottleneck 2: Synchronous Inter-Step CPU Scheduling & Pageable D2H Barrier (`+0.70 ms` TPOT / `0.804 ms` GPU Gap Without Overlap)
- **Evidence**: Tables 1.1 & 1.2 (`w5_cg_on_graph_b1` vs `w4_overlap_off_b1` + Track 1 `cg_decode_on` vs `cg_decode_on_overlap_off` + `d2h_detail` in `nsys_sqlite_summary.json`).
- **Quantified Numbers**:
  - With **Overlap OFF (`--disable-overlap-schedule`)**, `Queue Time P50` collapses from **`18,469 us` → `1.25 us`**. All `29/29` D2H copies use pageable host memory (`dstKind=0`, `8 B` GPU DMA `0.736 us` med), causing `cudaMemcpyAsync` itself to block the host thread (`18.57 ms` med, `547.63 ms` total) until Step `N` completes, exposing a **`0.804 ms` median (`0.760–0.940 ms`)** dead GPU graph-to-graph gap every step (`GPU Active` drops **`99.94% → 96.00%`** mean / `99.93% → 95.86%` med).
  - In unbiased Track 1 benchmarks, Overlap OFF degrades `TPOT P50` by **`+0.70 ms` (`18.39 → 19.09 ms`, `+3.81%`) at `B=1`** and **`+0.62 ms` (`18.87 → 19.49 ms`, `+3.29%`) at `B=4`** — exceeding Decode CUDA Graph's `0.43 ms` gain at `B=1`.
  - With **Overlap ON (default)**, SGLang switches the 24 per-step token D2H copies to pinned host memory (`dstKind=1`, `cudaMemcpyAsync` drops `547.63 → 0.82 ms`, `0.007 ms` med) and synchronizes asynchronously on Step `N-1`'s completion via `cudaEventSynchronize` (`17.88 ms` med on CPU) while Step `N` is already queued (`Queue Time P50 = 18.47 ms`). Graph-to-graph GPU gap shrinks to **`0.030 ms` (`30 us`)** (`GPU Active = 99.94%`).
  - **Measured Trade-Off**: Overlap ON defers prefill result emission by one scheduler iteration (`should_process_last_batch_early()` returns `False` unless `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=1` or grammar sync is required), and the real TTFT cost depends on what iteration 1 dispatches before popping the prefill result (raw Track 1 per-wave JSON, `cg_decode_on.json` vs `cg_decode_on_overlap_off.json`):
    - At `B=1` (Decode Graph ON), Decode Step #1's `< 1 ms` CPU launch is hidden behind `~71 ms` Prefill GPU time, so `6/9` paired waves differ by only `-0.84..+0.45 ms`; the aggregate 3-run median delta (`+3.82 ms`, `71.54 → 75.36 ms`) is driven by `3/9` waves stepping `~3.8–4.2 ms` (matching bimodal clock/run variance `[post-hoc hypothesis]`).
    - At `B=4`, the aggregate `TTFT P50` delta (`+4.73 ms`, `290.12 → 294.85 ms`) is confounded by `1+3` arrival micro-stagger (`2/3` runs are actually faster under Overlap ON: `-0.38 ms` and `-6.87 ms`, and `TTFT P99` median is `-15.80 ms` lower), whereas the **lone Request #1** in each `1+3` wave shows a consistent **`~+10–11 ms` TTFT tax** on matched `170–187`-tok prompts (`78.64 vs 68.66`, `82.41 vs 72.01`, `82.93 vs 71.87 ms`) because iteration 1 schedules and launches **Requests #2–4's eager `B=3` Prefill** before popping Request #1's result (`[post-hoc hypothesis]`, falsifiable via `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL=1`; see [`docs/sglang-source.md`](../../../docs/sglang-source.md)).
- **Root Cause**: The decisive bottleneck under Overlap OFF is the **algorithmic Step `N → N+1` CPU dependency** (CPU must read Step `N`'s sampled token before scheduling Step `N+1`, updating FlashInfer metadata, and calling `cudaGraphLaunch` [`72.6 us`]). Merely switching `dstKind=0 → dstKind=1` without Overlap would only shift the host wait from `cudaMemcpyAsync` to `cudaEventSynchronize` without removing the `~0.80 ms` GPU bubble; breaking the inter-step dependency via `event_loop_overlap` + `FutureMap` (`output_tokens_buf`) is what hides CPU scheduling behind GPU execution.
- **Engineering Levers**: Keep Overlap Scheduling enabled for decode-heavy serving; pair with multi-step decode (`--num-continuous-decode-steps`) on faster datacenter GPUs where single-step GPU duration approaches host scheduling latency.

### Bottleneck 3: Eager Per-Kernel Launch Bubbles & Tiny Kernel Fragmentation (`356–385` Launches/Step → `16` + `1` Graph)
- **Evidence**: Tables 1.1–1.3 (`w4_cg_off_b1` / `w5_cg_off_b4` vs `w5_cg_on_graph/node` + Track 1 `cg_off` vs `cg_decode_on`).
- **Quantified Numbers**:
  - In Eager mode (`--disable-decode-cuda-graph`), Decode emits **`356.3` kernel launches/step at `B=1`** (`12.7/layer`) and **`384.7` launches/step at `B=4`** (`13.7/layer`, `+28` extra per-layer `at::native::direct_copy_kernel_cuda` PyTorch copy kernels). Decode-only weighted Host API latency is **`3.017 us` avg / `2.749 us` med (`B=1`)** and **`2.985 us` avg / `2.711 us` med (`B=4`)** (full-capture split: `72.2%` `cudaLaunchKernelExC` / `27.2%` `cudaLaunchKernel` / `0.6%` `cuLaunchKernelEx` at `B=1`; `67.6%` / `31.6%` / `0.8%` at `B=4` due to `+28/step` `direct_copy_kernel_cuda`), totaling **`T_launch_step = 1.075 ms` (`B=1`) / `1.148 ms` (`B=4`)** (`38.4–41.0 us/layer`).
  - Approximately `144` elementwise/norm/RoPE/add kernels (`~40%` of launches) run in only `1.0–2.3 us` each (`1.27%` of GPU time), exposing **`0.562–0.585 ms` of intra-kernel GPU gap** (`0.728–0.751 ms` median idle, `GPU Active = 95.5%–95.9%` mean / `96.1%–96.2%` med).
  - Enabling Decode CUDA Graph captures **`340` (`B=1`, `graphId=11`) / `368` (`B=4`, `graphId=5`) kernels** (`95.7%–96.0%` of 23-step mean launches; `95.5%–95.8%` steady-step median; `99.82%–99.83%` of GPU time) into `1` `cudaGraphLaunch` (`77.8–81.9 us` in `graph` mode), shrinking median GPU idle `35x+` (`0.728 → 0.020 ms` / `in-graph node gap 0.008–0.009 ms`) and cutting unbiased Track 1 `TPOT P50` by **`-0.43 ms` (`-2.28%`) at `B=1`** and **`-0.61 ms` (`-3.13%`) at `B=4`**.
  - **Analytical Scaling Note (RTX 4060 Ti vs H100 / Multi-GPU TP)**: On RTX 4060 Ti (`288 GB/s`), `4.48 GB` of weights stretch GPU time to `~18.4 ms` (`Queue Time P50 = 1.52 ms` even in Eager!), asynchronously hiding `~60%` (`B=1`) / `~47%` (`B=4`) of Host launch overhead behind long Marlin kernels. By first-principles bandwidth scaling (analytical estimate, unmeasured on H100/TP8 and excluding NVLink AllReduce / host-CPU differences), on an H100 (`3,350 GB/s`, `11.6x` DRAM bandwidth) or TP=8 where per-GPU weight-read time shrinks to `~0.5–1.5 ms`, that same `~1.1 ms` Host API + Python dispatch path becomes a dominant share of TPOT.
- **Root Cause**: 28 layers × `~12.7–13.7` discrete kernels/layer exceed CPU feed rate during consecutive `1–2 us` elementwise bursts.
- **Engineering Levers**: Always keep Decode CUDA Graph enabled (`0.06–0.10 GiB` VRAM, `0.46–1.31 s` capture for `bs=[1,2,4,8]`); fuse residual/norm/RoPE ops to reduce graph node count and residual `graphId IS NULL` eager ops (`15.3–16` kernels, `0.032–0.033 ms`).

### Bottleneck 4: Prefill-Preempting-Decode Head-of-Line Stall (`+1.67 ms` TPOT P99) & `breakable` Prefill Graph ROI Boundary
- **Evidence**: Track 1 `B=4` per-request JSON (`diag/week05/clean_bench/cg_decode_on.json`) + `w4_full_default_graph_b1` (`graph_phase_summary` in `nsys_sqlite_summary.json` + `cg_full_on_startup.txt`).
- **Quantified Numbers**:
  - In Track 1 `B=4` synchronized waves, microsecond arrival skew splits the 4 requests into **`1 + 3` continuous-batching Prefills**: Request #1 finishes Prefill in `~83 ms`, then stalls for **`~212 ms`** while Requests #2–4 run their `B=3` Prefill (`TTFT ≈ 295 ms`), inflating Request #1's client `TPOT` from `18.77 ms` to **`20.44–20.68 ms` (`+1.67 ms`, driving `TPOT P99 = 20.55 ms` vs `P50 = 18.87 ms`)**.
  - Meanwhile, SGLang v1.0.0's default **Prefill `breakable` CUDA Graph** splits 28-layer Prefill into **`29` piecewise graph fragments** (`avg 3.998 ms`, `total 115.952 ms`, `cudaGraphLaunch = 8.97 us`) interleaved with `155` eager kernels (`112` across `28` `_eager_attention()` breaks [`28` FlashInfer ragged attention + `28` `store_kvcache_kernel` + `28` `output[:n].copy_` `direct_copy_kernel_cuda<Half>` + `28` `_zero_padded_tokens` `FillFunctor<Half>`] + `1` `lm_head` + `3` softcap/sampling + `39` metadata/copy/scan ops; `0` RMSNorm kernels, since all layer/final norms stay captured inside `seg[0..28]`, see [`docs/sglang-source.md`](../../../docs/sglang-source.md)). In Track 1, it saves `-2.86 ms` (`75.36 → 72.50 ms`, `-3.8%`) on `B=1` `TTFT P50`, shows **zero/negative gain at `B=4`** (`298.37` vs `294.85 ms`), and consumes **`0.53 GiB` static VRAM** (logged as `0.53 GB` by PyTorch/SGLang, equivalent to **`~9,924` Qwen2.5-7B KV tokens** at `56 KiB/tok`) plus **`13.88 s` warm-JIT** startup (`148.97 s` cold-JIT in [`results/week02/sglang-baseline/sglang-load-a/run1/server.log`](../../week02/sglang-baseline/sglang-load-a/run1/server.log)).
- **Root Cause**: Colocated Prefill and Decode share one GPU stream (non-preemptive Prefill HoL blocking), while compute-bound Prefill (`91.9%` Marlin GEMM, `Queue Time P50 = 53.6–57.3 ms`) already hides CPU launch overhead.
- **Engineering Levers**: On 16 GB GPUs, pass `--disable-prefill-cuda-graph` to reclaim `0.53 GiB` VRAM (`~9,924` KV tokens) and cut startup latency with zero Decode regression; eliminate Prefill-on-Decode HoL tail spikes via Chunked Prefill tuning or **Prefill-Decode (PD) Disaggregation**.

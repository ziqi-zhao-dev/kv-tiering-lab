# W5-DIAG: Quantifying SGLang CUDA Graph ON vs OFF (Two-Track `nsys 2026.4.1` + Clean Benchmark)

- **Date**: 2026-12-21
- **Hardware**: Intel Core i7-12700K + 64 GB DDR5 + NVIDIA GeForce RTX 4060 Ti 16 GB (AD106, SM 8.9, GDDR6 `288.0 GB/s`, L2 `32 MiB`)
- **Locked Container**: `lmsysorg/sglang:v1.0.0-cu130` (`sha256:02dea624d027...`, `sglang 1.0.0`, `PyTorch 2.14.1+cu130`, `FlashInfer 0.7.4`, built-in `nsys 2026.4.1`)
- **Model & Controlled Flags**: `Qwen/Qwen2.5-7B-Instruct-AWQ` (`awq_marlin`, `max_total_tokens=32768`, `context_length=4096`, `mem_fraction_static=0.75`, `page_size=1`, `--disable-radix-cache`, `temperature=0`, `ignore_eos=true`, `seed=42`). Note: SGLang v1.0.0 replaced legacy `--disable-cuda-graph` / `--cuda-graph-max-bs` with phase-specific `--disable-decode-cuda-graph`, `--disable-prefill-cuda-graph`, `--cuda-graph-bs-decode`, and `--cuda-graph-max-bs-decode`.
- **Two-Track Anti-Observer-Effect Design**:
  - **Track 1 (Zero `nsys`)**: Pure client-side synchronized-wave benchmark (`nvda_10k_public.txt`, `target_in=256` [actual run mean `181–217` tok], `out=128`, 3 runs × 3 waves after 1 warmup wave) measuring unbiased `TTFT`, `TPOT`, and `output_tok/s`.
  - **Track 2 (`nsys 2026.4.1`)**: Tightly windowed `cudaProfilerApi` capture (`1` Prefill + `23` Decode steps) comparing Eager (`OFF`) vs `--cuda-graph-trace=graph` vs `--cuda-graph-trace=node` to isolate launch latency, GPU gaps, `graphId > 0` vs `graphId IS NULL` breakdown, and `node`-mode CUPTI overhead.
- **Artifacts**:
  - Track 1 benchmark & runner: [`bench_cuda_graph_clean.py`](./bench_cuda_graph_clean.py) · [`run_clean_bench.sh`](./run_clean_bench.sh) · [`clean_bench/`](./clean_bench/)
  - Track 2 `nsys` CSVs & shared canonical SQLite summary: [`stats/`](./stats/) · [`../week04/analyze_nsys.py`](../week04/analyze_nsys.py) · [`../week04/nsys_sqlite_summary.json`](../week04/nsys_sqlite_summary.json)

---

## 1. Track 1: Pure No-`nsys` Benchmark (`B=1` & `B=4` · 3-Run Medians `[min–max]`)

| Batch | Config | `TTFT P50` (ms) | `TPOT P50` (ms) `[min–max]` | `TPOT P99` (ms) | `output_tok/s` | `decode_tok/s` | `Delta_TPOT` vs `cg_off` | `TPOT` Change | `out_tok/s` Change |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B=1`** | **`cg_off`** (All Eager) | `81.70` | `18.82` `[18.81–19.00]` | `19.01` | `51.54` | `52.95` | — | — | — |
| **`B=1`** | **`cg_decode_on`** (Decode CG ON, Prefill Eager) | `75.36` | **`18.39`** `[18.33–18.45]` | `18.52` | **`53.04`** | **`54.34`** | **`-0.43 ms`** | **`-2.28%`** | **`+2.91%`** |
| **`B=1`** | **`cg_full_on`** (v1.0.0 Default: PF+DEC CG ON) | `72.50` | **`18.32`** `[18.32–18.52]` | `18.52` | **`53.07`** | **`54.38`** | `-0.50 ms` | `-2.66%` | `+2.97%` |
| **`B=1`** | **`cg_decode_on_overlap_off`** (DEC CG ON, **Overlap OFF**) | `71.54` | **`19.09`** `[18.94–19.11]` | `19.14` | `51.37` | `52.48` | `+0.70 ms` vs `cg_decode_on` | `+3.81%` vs ON | `-3.15%` vs ON |
| **`B=4`** | **`cg_off`** (All Eager) | `305.52` | `19.48` `[19.39–19.53]` | `21.12` | `184.36` | `190.54` | — | — | — |
| **`B=4`** | **`cg_decode_on`** (Decode CG ON, Prefill Eager) | `294.85` | **`18.87`** `[18.87–18.96]` | `20.55` | **`190.14`** | **`195.43`** | **`-0.61 ms`** | **`-3.13%`** | **`+3.14%`** |
| **`B=4`** | **`cg_full_on`** (v1.0.0 Default: PF+DEC CG ON) | `298.37` | **`18.89`** `[18.87–18.96]` | `20.72` | `189.19` | `194.48` | `-0.59 ms` | `-3.03%` | `+2.62%` |
| **`B=4`** | **`cg_decode_on_overlap_off`** (DEC CG ON, **Overlap OFF**) | `290.12` | **`19.49`** `[19.48–19.57]` | `21.30` | `184.14` | `188.25` | `+0.62 ms` vs `cg_decode_on` | `+3.29%` vs ON | `-3.16%` vs ON |

> **Per-Request `B=4` Micro-Stagger Audit**: In every `B=4` synchronized wave, microsecond arrival jitter caused SGLang to execute a `1 + 3` Prefill split: Request #1 completed Prefill in `~83 ms`, then waited `~212 ms` while Requests #2–4 ran their `B=3` Prefill (`TTFT ≈ 295 ms`), adding `+1.67 ms` to Request #1's client `TPOT` (`20.32–20.68 ms` across waves, driving 3-run `TPOT P99 = 20.44–20.68 ms`, median `20.55 ms`). Requests #2–4 entered pure `B=4` Decode immediately (`18.75–18.98 ms` = `TPOT P50`).

---

## 2. Track 2: `nsys 2026.4.1` Launch Overhead & GPU Gap Comparison (Canonical `nsys_sqlite_summary.json`)

All launch-count and single-launch-latency rows below use the **exact same Decode-only scope (`decode_only_launch_api`, `23` Decode steps)** across all 6 columns; step timing rows explicitly distinguish **22-step steady median** from **23-step mean**.

| Metric (Decode-Only Scope · `nsys_sqlite_summary.json`) | `B=1` Graph OFF (`w4_cg_off_b1`) | `B=1` Graph ON (`graph`) | `B=1` Graph ON (`node`) | `B=4` Graph OFF (`w5_cg_off_b4`) | `B=4` Graph ON (`graph`) | `B=4` Graph ON (`node`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decode-Only Host Kernel Launches / Step (23-step mean)** | **`356.35`** (`12.7/layer`) | `15.57` (`16` med) | `15.57` (`16` med) | **`384.70`** (`13.7/layer`) | `15.61` (`16` med) | `15.61` (`16` med) |
| **`cudaGraphLaunch` Calls / Step** | `0` | **`1`** | **`1`** | `0` | **`1`** | **`1`** |
| **Decode-Only Single Kernel Launch Avg / Med (us)** | **`3.017 / 2.749`** | `4.051 / 3.397` | `3.856 / 3.273` | **`2.985 / 2.711`** | `4.060 / 3.294` | `3.941 / 3.159` |
| **Single `cudaGraphLaunch` Avg / Med (us, 23 calls)** | — | **`77.78 / 76.99`** | **`215.65 / 212.54`** (`2.77x`) | — | **`81.95 / 79.27`** | **`240.70 / 236.17`** (`2.94x`) |
| **Cumulative Host Launch `T_launch_step` (ms, 23-step mean)** | **`1.075`** | `0.141`* | `0.276`* | **`1.148`** | `0.145`* | `0.302`* |
| **Per-Layer Launch `T_launch_layer` (ms, `/28`)** | **`0.0384`** (`38.4 us`) | — | — | **`0.0410`** (`41.0 us`) | — | — |
| **Steady Med Step Wall `T_step` `[min–max]` (ms)** | `19.271` `[18.17–19.70]` | `19.099` `[17.46–20.03]` | `18.535` `[17.49–20.22]` | `19.886` `[18.75–20.18]` | `19.448` `[17.76–20.93]` | `18.919` `[17.78–20.69]` |
| **Steady Med GPU Idle / Gap (ms)** | `0.728` (`intra 0.562`) | `0.013` (`g2g 0.030`) | `0.020` (`in-graph 0.008`, `g2g 0.029`) | `0.751` (`intra 0.585`) | `0.013` (`g2g 0.031`) | `0.021` (`in-graph 0.009`, `g2g 0.030`) |
| **GPU Active Utilization (23-step mean / 22-step med)** | `95.88% / 96.15%` | **`99.94% / 99.93%`** | `99.66% / 99.89%` | `95.52% / 96.11%` | **`99.94% / 99.94%`** | **`99.89% / 99.89%`** |
| **Queue Time `P50` (us)** | `1,524.1` | `18,469.0` | `24,303.2` | `1,512.2` | `18,777.5` | `24,807.2` |

> `*` For Graph ON, `T_launch_step` = unrounded sum of `decode_only_launch_api.per_step_ms` (`0.060–0.063 ms` for `~15.6` residual eager kernels) + `1 × cudaGraphLaunch` mean (`0.078–0.241 ms`).
> **Observer-Effect Calibration (`node` vs `graph`)**: `--cuda-graph-trace=node` nearly triples Host `cudaGraphLaunch` latency (`77.8 -> 215.6 us`, `+137.9 us` at `B=1`; `81.9 -> 240.7 us`, `+158.8 us` at `B=4`) due to per-node CUPTI callback registration across `340–368` nodes. Under Overlap ON (`Queue Time P50 = 18.5–24.8 ms`), this `+138–159 us` Host tax is hidden asynchronously on the CPU thread, while short `0.5 s` burst step-time variance (`17.46–20.93 ms`; `[post-hoc hypothesis]`: consumer RTX 4060 Ti dynamic clock/thermal stepping, falsifiable via `nvidia-smi dmon -s pc` + `--lock-gpu-clocks` / `--lock-memory-clocks`) outweighs `node` overhead (`graph_b1` med `19.099 ms` vs `node_b1` med `18.535 ms`; `graph_b4` `19.448 ms` vs `node_b4` `18.919 ms`). By contrast, Python-side `--enable-layerwise-nvtx-marker` (`W4-DIAG`) adds a true **`+2.07 ms` med (`+10.7%`)** GPU-exposed stall.

---

## 3. `--cuda-graph-trace=node` Breakdown: Graph Launch vs In-Graph Nodes vs Residual Eager (`23-Step Mean`)

| Component (`w5_cg_on_node_b1` & `w5_cg_on_node_b4` · `decode_all_mean`) | Verified SQLite Filter (`nsys 2026.4.1`) | `B=1` Count / Step | `B=1` Time / Step | `B=1` GPU Share | `B=4` Count / Step | `B=4` Time / Step | `B=4` GPU Share | Key Kernels |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Host Graph Launch** | `RUNTIME: cudaGraphLaunch%` | `1.0` | `0.216 ms` (`0.078 ms` in `graph` mode) | Host API | `1.0` | `0.241 ms` (`0.082 ms` in `graph` mode) | Host API | Single whole-step graph replay submission |
| **In-Graph GPU Nodes** | `KERNEL: COALESCE(graphId,0) > 0` | **`340.0`** (`graphId=11`) | **`18.356 ms`** | **`99.83%`** | **`368.0`** (`graphId=5`) | **`18.741 ms`** | **`99.82%`** | `112` AWQ Marlin (`13.57–13.69 ms`), `1` FP16 `lm_head` (`4.24–4.31 ms`), `56` FlashInfer Attn/Merge, `141` Norm/RoPE/Act, `28` StoreKV + `2` `softcap`/`indexSelect` (`= 340`; `+28` `direct_copy_kernel_cuda` `= 368` at `B=4`) |
| **Residual Eager Kernels** | `KERNEL: graphId IS NULL` | **`15.3`** (`16.0` med) | **`0.032 ms`** | **`0.17%`** | **`15.3`** (`16.0` med) | **`0.033 ms`** | **`0.18%`** | `2.87` (`3` med) `CUDAFunctorOnSelf_add` + `12.43` (`13` med) `argmax_kernel`/`argmax_finalize`, `create_flashinfer_kv_indices_triton`, `cub::DeviceScan`, `clamp_position_kernel`, `_small_copy_kernel`, index/copy prep |

---

## Conclusions (<= 5 Lines)

1. **Per-Launch & Per-Step Host API Cost**: In Eager Decode (`CUDA 13.0` / `PyTorch 2.14`), Decode-only weighted single-kernel launch latency is **`3.017 us` avg / `2.749 us` med** (`B=1`, `72%` via `cudaLaunchKernelExC`, `27%` `cudaLaunchKernel`, `<1%` `cuLaunchKernelEx`); across 28 layers, `B=1` fires **`356.35` launches/step (`1.075 ms/step`, `38.4 us/layer`)** and `B=4` fires **`384.70` launches/step (`1.148 ms/step`, `41.0 us/layer`)**.
2. **Unbiased Track 1 Gains & Why `B=4` Exceeded `B=1`**: Pure no-`nsys` 3-run medians show Decode CUDA Graph cuts `TPOT P50` by **`-0.43 ms` (`-2.28%`, `18.82 -> 18.39 ms`, `+2.91%` `out_tok/s`) at `B=1`** and **`-0.61 ms` (`-3.13%`, `19.48 -> 18.87 ms`, `+3.14%` `out_tok/s`) at `B=4`**. Counter to textbook intuition that `B=4` gains shrink, SQLite proves `B=4` adds **`+28` extra per-layer `at::native::direct_copy_kernel_cuda` kernels/step** (`368` vs `340` graph nodes) while GPU time stays weight-bandwidth-pinned (`18.78` vs `18.40 ms`), widening the launch-saving margin.
3. **Hidden Launch vs Exposed Critical-Path Bubble**: On RTX 4060 Ti (`288 GB/s`), `4.48 GB` of Decode weights stretch GPU execution to `~18.4 ms`, letting the async CUDA stream (`Queue Time P50 = 1.52 ms` even in Eager) hide `~60%` (`B=1`) / `~47%` (`B=4`) of the `1.08–1.15 ms` Host API cost so only `0.43–0.61 ms` reaches TPOT; by analytical first-principles bandwidth scaling (unmeasured on H100/TP8), shrinking per-GPU weight-read time `~10x` on `3,350 GB/s` H100 or TP=8 makes this same `~1.1 ms` Host path a primary TPOT bottleneck.
4. **`--cuda-graph-trace=node` Anatomy & CUPTI Tax**: Decode CUDA Graph captures **`340 / 368` kernels (`95.7%–96.0%` of 23-step mean launches; `95.5%–95.8%` steady-step med; `99.82%–99.83%` of GPU time)** into 1 `cudaGraphLaunch`, leaving `15.3–16` dynamic metadata/sampling kernels (`graphId IS NULL`, `0.032–0.033 ms = 0.17%–0.18%`) eager and lifting GPU utilization from `96.1%` to **`99.9%`**. `node` mode inflates Host `cudaGraphLaunch` **`2.77x–2.94x`** (`77.8 -> 215.6 us` at `B=1`; `81.9 -> 240.7 us` at `B=4`), hidden by Overlap on CPU while short-burst GPU variance (`[post-hoc hypothesis]`: clock stepping) confirms Track 1 must remain the sole throughput oracle.
5. **Engineering Boundary (Overlap > Graph on `288 GB/s` `B=1`; Drop Prefill Graph on 16 GB)**: At `B=1`, Overlap Scheduling saves **`0.70 ms/step`** (`19.09 -> 18.39 ms`) — beating Decode CUDA Graph (`0.43 ms`) — while Decode CUDA Graph costs only `0.06–0.10 GiB` VRAM / `0.46–1.31 s` capture and should always stay ON; by contrast, SGLang v1.0.0's `breakable` Prefill CUDA Graph (`29` fragments) costs `0.53 GiB` VRAM (`~9,924` KV tokens) for `-2.86 ms` at `B=1` `TTFT` and zero/negative gain at `B=4` (`294.85 -> 298.37 ms`), making `--disable-prefill-cuda-graph` a clean VRAM win on 16 GB cards.

# W4-DIAG: SGLang `nsys 2026.4.1` End-to-End Timeline Profiling (RTX 4060 Ti / AD106)

- **Date**: 2026-12-21
- **Hardware**: Intel Core i7-12700K + 64 GB DDR5 + NVIDIA GeForce RTX 4060 Ti 16 GB (AD106, SM 8.9, PCIe 4.0 x8, GDDR6 `288.0 GB/s`, L2 `32 MiB`)
- **Host / Permissions**: Ubuntu 24.04.1 LTS (Kernel `7.0.0-44-generic`), Driver `580.178.04` (CUDA `13.0`), `RmProfilingAdminOnly = 0`, `kernel.perf_event_paranoid = 2`
- **Locked Container & Built-in Profiler**: `lmsysorg/sglang:v1.0.0-cu130` (`sha256:02dea624d027...`, built-in `/usr/local/bin/nsys` `2026.4.1.191-264138605071v0`, `nsys status --environment` all `OK` with `--gpus all --ipc=host --cap-add=SYS_ADMIN --security-opt seccomp=unconfined`)
- **Model & Locked Config**: `Qwen/Qwen2.5-7B-Instruct-AWQ` (`awq_marlin`, `max_total_tokens=32768`, `context_length=4096`, `mem_fraction_static=0.75`, `page_size=1`, `flashinfer`, `--disable-radix-cache`, `--admin-api-key`)
- **Artifacts**:
  - Reproducible 9-case `nsys` capture script: [`run_nsys_profile.sh`](./run_nsys_profile.sh)
  - Zero-dependency SQLite timeline analyzer: [`analyze_nsys.py`](./analyze_nsys.py)
  - Canonical structured SQLite JSON (all 9 cases): [`nsys_sqlite_summary.json`](./nsys_sqlite_summary.json)
  - Raw `nsys stats` CSV exports (`cuda_api_sum`, `cuda_gpu_kern_sum`, `nvtx_sum`, `osrt_sum`): [`stats/`](./stats/)
  - Full W4-2 bottleneck analysis report: [`../../results/week04/profile/bottlenecks.md`](../../results/week04/profile/bottlenecks.md)

---

## 1. Captured W4 Cases & Canonical SQLite Metrics (`B=1`, `out=24` / `out=10`)

| Case | SGLang Config | `nsys` Mode | Prefill Wall / GPU (ms) | Decode 23-Step Mean `T_step = T_gpu + T_idle` (ms) | Steady Med `T_step` / `g2g` or `idle` (ms) | Decode GPU Active (mean / med) | Decode Launches / Step (`Graph`) | Queue Time `P50` (us) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`w4_cg_off_b1`** | All Eager, Overlap ON | default | `129.67 / 127.91` (`369 tok`) | `19.042 = 18.258 + 0.784` | `19.271` / idle `0.728` (`intra 0.562`) | `95.88% / 96.15%` | `356.3` (`0`) | `1,524.1` |
| **`w4_cg_off_nvtx_b1`** | All Eager + `--enable-layerwise-nvtx-marker` | default | `132.33 / 130.36` (`360 tok`) | `21.298 = 18.510 + 2.788` (`9`-step) | `21.336` / idle `2.635` (`intra 1.831`) | `86.92% / 87.45%` | `356.9` (`0`) | `448.9` |
| **`w5_cg_on_graph_b1`** | Decode CG ON, Prefill Eager, Overlap ON | `graph` | `130.50 / 128.74` (`375 tok`) | `18.992 = 18.980 + 0.012` | `19.099` / `g2g 0.030` (`idle 0.013`) | `99.94% / 99.93%` | `15.6` (`1`, `77.8 us`) | `18,469.0` |
| **`w4_overlap_off_b1`** | Decode CG ON, Prefill Eager, **Overlap OFF** | `graph` | `143.82 / 141.09` (`401 tok`) | `19.131 = 18.367 + 0.764` | `19.618` / **`g2g 0.804`** (`idle 0.784`) | `96.00% / 95.86%` | `13.6` (`1`, `72.6 us`) | **`1.25`** |
| **`w4_full_default_graph_b1`** | v1.0.0 Default (Prefill `breakable` + Decode `full`) | `graph` | `123.15 / 121.44` (`323 tok`) | `18.352 = 18.339 + 0.013` | `18.739` / `g2g 0.030` (`idle 0.013`) | `99.93% / 99.93%` | `29` PF frags / `1` DEC | `17,862.8` |

> **Layerwise NVTX Observation (`w4_cg_off_nvtx_b1`)**: Per-layer Python dispatch spans `535–589 us/layer` across layers 1–27 (`688 us` on layer 0; `16.11 ms` total for `model.model`, see [`stats/w4_cg_off_nvtx_b1_nvtx_sum.csv`](./stats/w4_cg_off_nvtx_b1_nvtx_sum.csv)), adding **`+2.07 ms` med (`+10.7%`, `19.271 -> 21.336 ms`) / `+2.26 ms` mean** of Python NVTX hook observer overhead that cuts `Queue Time P50` from `1,524 us` to `449 us` and drops GPU active rate to `87.45%` med (`86.92%` mean).

---

## 2. Reproducibility Notes (Verified on `nsys 2026.4.1`)

1. **Zero Host Install Needed**: `lmsysorg/sglang:v1.0.0-cu130` ships `/usr/local/bin/nsys` `2026.4.1` natively; mount a persistent host JIT cache (`-v /tmp/kvlab_sglang_cache:/root/.cache/sglang`) so repeated container runs skip cold `nvcc`/`ptxas` `sm_89` kernel compilation (`~186 s` cold first run vs `~31–45 s` warm cached startup).
2. **Mandatory Flags for Multi-Process SGLang**: `--trace=cuda,nvtx,osrt --trace-fork-before-exec=true --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop`, triggered via `POST /start_profile` (`Authorization: Bearer <admin_key>`, `{"activities":["CUDA_PROFILER"]}`) and `POST /stop_profile`. Each 24-step trace stays compact (`504–993 KB` `.nsys-rep`, `740 KB–2.0 MB` `.sqlite`).
3. **SQLite Schema Quirks Verified**: Filter `CUPTI_ACTIVITY_KIND_GRAPH_TRACE` with `start >= 0` + `correlationId` join to exclude pre-capture warmup graph replays; normalize eager kernels via `COALESCE(k.graphId, 0)` (`graphId IS NULL` in SQLite); aggregate `cudaLaunchKernelExC` + `cudaLaunchKernel` + `cuLaunchKernelEx` together so CUDA 13.0 / PyTorch 2.14 launch counts match `CUPTI_ACTIVITY_KIND_KERNEL` 1:1.

---

## Conclusions (<= 5 Lines)

1. **Container-Native `nsys 2026.4.1` Pipeline Verified**: Using `lmsysorg/sglang:v1.0.0-cu130`'s built-in `nsys 2026.4.1` (`SYS_ADMIN` + `seccomp=unconfined` + `--trace-fork-before-exec=true` + `/start_profile` `CUDA_PROFILER`), all 9 controlled traces captured `100%` of `sglang::scheduler` GPU activity in `< 1 MB` `.nsys-rep` files with zero cold-start noise.
2. **Decode Is `96.8%` Weight-Bandwidth Bound, With `23.0%` Eaten by One Unquantized `lm_head` Kernel**: Across `18.40 ms` of `B=1` Decode kernel time (23-step mean), 112 AWQ INT4 Marlin kernels take `13.57 ms` (`73.7%`, `249.9 GB/s`) and 1 FP16 `lm_head` `cublasGemv` (`1.090 GB` weight for `152,064` vocab) takes `4.24 ms` mean (`23.0%`, `257.4 GB/s`) / `4.02 ms` med (`271.3 GB/s = 94.2%` of `288 GB/s` peak), while all 28 layers of Attention (`1.66%`) + Norm/RoPE/Act (`1.27%`) total `< 3%`.
3. **Overlap Scheduler Eliminates a `0.804 ms` Synchronous Inter-Step CPU Gap**: Turning `--disable-overlap-schedule` collapses `Queue Time P50` from `18,469 us` to `1.25 us` (with `29/29` D2H copies on pageable `dstKind=0`, `0.736 us` DMA, blocking host `18.57 ms` med), exposing `0.804 ms` med graph-to-graph GPU idle (`GPU Active 99.93% -> 95.86%` med, matching clean Track 1 `+0.70 ms` TPOT); Overlap ON switches token D2H to pinned `dstKind=1` + `cudaEventSynchronize` and holds GPU active at `99.94%`.
4. **Eager Launch Bubbles (`0.562 ms` Intra-Kernel Gap) Are Mostly Hidden on `288 GB/s` Hardware**: Eager `B=1` emits `356.3` launches/step (`3.017 us` avg, `1.075 ms` host API total), yet `Queue Time P50 = 1,524 us` hides `~60%` behind long Marlin kernels, leaving `0.728 ms` med GPU idle (`GPU Active 96.15%`); Decode CUDA Graph collapses this to `0.013–0.020 ms` (`99.89–99.93%` GPU active).
5. **v1.0.0 `breakable` Prefill Graph & Observer-Tax Hygiene**: SGLang v1.0.0 splits 28-layer Prefill into `29` piecewise CUDA Graph fragments (`3.998 ms` avg) + `155` eager kernels (`0.53 GiB` VRAM, `-2.86 ms` at `B=1` `TTFT`, neutral/negative at `B=4`), while `--enable-layerwise-nvtx-marker` injects `+2.07 ms` med (`+10.7%`) observer overhead — proving `nsys` traces must always pair with clean no-`nsys` Track 1 benchmarks.

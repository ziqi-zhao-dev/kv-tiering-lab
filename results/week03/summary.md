# W3-3 SGLang Load B RadixCache ON vs OFF Ablation (`results/week03/summary.md`)

- **Date**: 2026-12-06 (back-to-back same-day runs: ON `11:39–11:51 UTC`, OFF `11:59–12:12 UTC`; idle GPU temp `39–42 °C`)
- **Host**: Ubuntu 24.04.1 LTS (i7-12700K, 64 GB DDR5, RTX 4060 Ti 16 GB, Driver `580.178.04` / CUDA `13.0`)
- **Pinned Image**: `lmsysorg/sglang:v1.0.0-cu130` (`sha256:02dea624d027bf1ecd8bbab4638b7c8481f8bb90a882c5b187e609c6b7110c97`, `sglang 1.0.0`, `PyTorch 2.14.1+cu130`, `FlashInfer 0.7.4`)
- **Model & Pool Cap**: `Qwen/Qwen2.5-7B-Instruct-AWQ` (`HF_HUB_OFFLINE=1`, `awq_marlin`, `context_length=4096`, `--max-total-tokens 32768 --mem-fraction-static 0.75` → exact `32,768` KV tokens / `1.750 GiB`, `page_size=1`)
- **Workload**: Load B (`B=20`, `48` independent 2-turn sessions = `96` requests, `128` completion tokens/req, `seed=42`, public NVIDIA 10-K corpus `nvda_10k_public.txt`)
- **Protocol**: Strict 3-run cold-start per configuration (`docker rm -f` before every run; readiness gated on `/v1/models` 200 OK + `The server is fired up`; all `run1..3` 4-artifact sets + `summary.json` + `aggregate.json` verified non-empty with `0` NUL bytes)

---

## 1. Controlled Ablation Matrix

Only one flag changes between the two arms:

| Parameter | RadixCache ON (W2-3 Baseline) | RadixCache OFF (W3-3 Ablation) |
| :--- | :--- | :--- |
| **CLI Delta** | Default (`disable_radix_cache=False`) | Append `--disable-radix-cache` (`disable_radix_cache=True`) |
| **Tree Runtime (`server.log`)** | `UnifiedRadixCache` (`RustUnifiedTreeCore`) | `UnifiedRadixCache` instantiated with caching disabled |
| **Scheduler / Admission Policy** | `schedule_policy=fcfs`, `schedule_conservativeness=1.0`, `enable_mixed_chunk=False`, `loadgen ignore_eos=True` (pins admission `ratio=1.0`) | `schedule_policy=fcfs`, `schedule_conservativeness=1.0`, `enable_mixed_chunk=False`, `loadgen ignore_eos=True` (pins admission `ratio=1.0`) |
| **KV Pool / Page / Chunk Budget** | `32,768` tokens, `page_size=1`, `chunked_prefill_size=2048` | `32,768` tokens, `page_size=1`, `chunked_prefill_size=2048` |
| **Overlap & CUDA Graphs** | Overlap ON; Prefill (42 shapes) + Decode (`bs=[1,2,4,8]`) ON | Overlap ON; Prefill (42 shapes) + Decode (`bs=[1,2,4,8]`) ON |

---

## 2. End-to-End 3-Run Median Comparison (Load B, `B=20`, `seed=42`)

| Metric | SGLang Radix ON (Median) | SGLang Radix OFF (Median) | Delta (ON vs OFF) | vLLM V1 Ref (W1-6) |
| :--- | :---: | :---: | :---: | :---: |
| **`output_tok/s`** | `175.01` | `174.40` | `+0.61` (`+0.35%`) | `171.95` |
| **`wall_time_s`** | `70.212` | `70.459` | `-0.247 s` (`-0.35%`) | `71.461` |
| **`TTFT P50 (ms)`** | `6247.97` | `6251.40` | `-3.43 ms` (`-0.05%`) | `3108.22` |
| **`TTFT P99 (ms)`** | `14831.73` | `14471.17` | **`+360.56 ms` (`+2.49%`)** | `10451.48` |
| **`TPOT P50 (ms)`** | `54.08` | `56.45` | `-2.37 ms` (`-4.20%`) | `88.81` |
| **`TPOT P99 (ms)`** | `96.23` | `96.93` | `-0.70 ms` (`-0.72%`) | `119.87` |
| **`E2E P50 / P99 (ms)`** | `12835.11 / 25779.88` | `12848.73 / 26039.97` | `-0.11% / -1.00%` | `14163.97 / 25749.65` |
| **Total Prompt Tokens** | `158,926` | `158,926` | `0` | `158,926` |
| **Cached Tokens (API / `device_hit`)** | `1,012` (`0.64%`) | `0` (`0.00%`) | `+1,012` (`+0.64 pp`) | `0` (`0.00%`) |
| **Actual Computed Prefill Tokens** | `157,914` | `158,926` | **`-1,012` (`-0.64%`)** | `158,926+` (7 preempts) |
| **`kv_peak` (`sglang:token_usage`)** | `0.9800` | `0.9900` | `-0.0100` | `0.9980` |
| **`preemptions / retractions`** | `0` | `0` | `0` | `7` |
| **Evidence** | [`week02/.../aggregate.json`](../week02/sglang-baseline/sglang-load-b/aggregate.json) | [`radix-off/.../aggregate.json`](radix-off/sglang-load-b/aggregate.json) | [`on_vs_off_table.md`](radix-off/on_vs_off_table.md) | [`week01/.../aggregate.json`](../week01/vllm-load-b/aggregate.json) |

### 3-Run Spread (Min / Median / Max)

- **Radix ON**: `output_tok/s` `174.95 / 175.01 / 175.03` (`0.05%` spread), `TTFT P50` `6225.17 / 6247.97 / 6367.10 ms`, `TTFT P99` `14399.03 / 14831.73 / 14839.71 ms`, `TPOT P50` `53.79 / 54.08 / 55.79 ms`, `kv_peak` `0.9800` (all 3 runs), `actual_computed_prefill_tokens` `157,914 / 157,914 / 157,915`.
- **Radix OFF**: `output_tok/s` `174.15 / 174.40 / 174.65` (`0.29%` spread), `TTFT P50` `6146.98 / 6251.40 / 6289.69 ms`, `TTFT P99` `14460.16 / 14471.17 / 14604.80 ms`, `TPOT P50` `55.97 / 56.45 / 57.52 ms`, `kv_peak` `0.9800 / 0.9900 / 0.9900`, `actual_computed_prefill_tokens` `158,926` (all 3 runs).

**Headline Finding (Honest Null / Slight Negative Result on Tail TTFT)**: Under 3x KV pool over-subscription (Load B), enabling RadixCache produces **virtually zero end-to-end gain** (`+0.35%` throughput, `-0.05%` `TTFT P50`, only `-0.64%` fewer computed prefill tokens) and degrades `TTFT P99` by **`+360.56 ms` (`+2.49%`)**.

---

## 3. Dual-Source Prefill Token Accounting Cross-Check

All `run1..3` logs report `0` retractions (`sglang:num_retracted_reqs=0`), confirming zero hidden recomputation inflation. Cross-checking OpenAI API `usage` against server-side Prometheus counters reconciles down to a single token:

| Accounting Source (3-Run Range / Median) | RadixCache ON | RadixCache OFF | Consistency Notes |
| :--- | :---: | :---: | :--- |
| **API `usage.prompt_tokens` sum** | `158,926` (all 3 runs) | `158,926` (all 3 runs) | Identical `96`-request workload (`78,311` Turn 1 + `80,615` Turn 2) |
| **API `cached_tokens` / Actual Prefill** | `1,011–1,012` (`1,012`) / `157,914` | `0` / `158,926` | Effective hit rate: `0.64%` (ON) vs `0.00%` (OFF) |
| **Prom `prefill_effective_tokens_total{mode="input"}` delta** | `157,914–157,915` (`157,914`) | `158,926` (all 3 runs) | Subtracting 6-token warmup matches API actual prefill **100.00%** |
| **Prom `prefill_effective_tokens_total{mode="device_hit"}` delta** | `1,011–1,012` (`1,012`) | `0` (all 3 runs) | `input + device_hit = 158,926` exact; zero retraction recompute |
| **Prom `sglang:cached_tokens_total` final value** | `1,011–1,012` (`1,012`) | Not emitted (`0` hits) | Matches API `cached_tokens` & `device_hit` to the exact integer |
| **`summarize.py` `prefix_cache_hits_delta`** | `836–848` (`0.53%`, `prom_counter`) | `null` → `0.00%` (`api_usage`) | Scrape artifact explained below |

> **Instrumentation Note (`0.53%` vs `0.64%`)**: SGLang registers the `sglang:cached_tokens_total` Prometheus series lazily on the first non-zero cache hit. In Radix ON runs, the series is absent from snapshots 0–7 and first appears at `164–175` tokens on snapshot 8 (after Wave 1 hits accumulate), so `summarize.py`'s `last - first` delta subtracts Wave 1's initial `164–175` cached tokens (`1,012 - 175 = 837`, yielding `0.53%`). Using either `sglang:prefill_effective_tokens_total{mode="device_hit"}` or API `usage.prompt_tokens_details.cached_tokens` confirms the exact cumulative total is `1,012 / 158,926 = 0.64%`. In Radix OFF runs, `cached_tokens_total` is never emitted (`0` hits), so `summarize.py` falls back cleanly to `api_usage` (`0.00%`).

---

## 4. Physical Attribution: KV Cache Thrashing & Tree Maintenance Overhead

### 4.1 3x Over-Subscription Causes Wave-by-Wave KV Cache Thrashing

1. **Working-Set Capacity Deficit**: Load B issues `48` independent 2-turn sessions (`96` requests) at concurrency `B=20`. Turn 1 alone requires `78,311` prompt tokens + `48 × 128 = 6,144` completion tokens = **`84,455` tokens (`2.58x` the `32,768`-token KV pool)**, and full 2-turn trajectories exceed `3x` pool capacity.
2. **6 Discrete Execution Waves under Conservative Admission**: With `schedule_policy=fcfs` and `loadgen.py` `ignore_eos=True` pinning admission `ratio=1.0` (bypassing `schedule_conservativeness=1.0`), SGLang caps each active decode wave at `17–19` requests (`~29,400–32,454` live KV tokens, `kv_peak = 0.98–0.99`, `0` retractions), packing the `96` requests into **6 discrete waves** (`19 + 17 + 19 + 17 + 18 + 6` in ON; `18 + 18 + 19 + 17 + 18 + 6` in OFF).
3. **Direct Sawtooth Proof from `sglang:kv_evictable_tokens`**:
   - In **Radix ON**, every time a wave completes decoding, `kv_evictable_tokens` spikes to **`24,127–28,544`** as finished requests' KV sequences are inserted into `UnifiedRadixCache` and unlocked (`lock_ref = 0`). Immediately afterward, the next wave enters chunked prefill (`2,048` tok/step at `~3,100 tok/s`) and drains `kv_evictable_tokens` down to **`0–1,794`** within `~10 s` — evicting the entire prior wave's document prefixes by LRU before those sessions' Turn-2 requests reach the front of the FCFS waiting queue.
   - In **Radix OFF**, `kv_evictable_tokens` remains strictly `0` across all `37` scrape snapshots because finished requests immediately return KV slots to the free pool without tree retention.
4. **Per-Request Confirmation (`requests.jsonl`)**:
   - In **Radix ON**, `93 / 96` requests hit strictly `10` or `11` cached tokens (`82 × 11 + 11 × 10 = 1,012` tokens; the initial `3` requests hit `0`). That `10–11` token span is solely the shared prompt template header pinned continuously at the Radix root (`lock_ref > 0` by active requests). **Zero of 48 Turn-2 document prefixes survived eviction** (Turn-2 cached sum is `522` tokens = `48` headers, zero document bodies).

### 4.2 Tree Maintenance Overhead Cancels the Marginal Compute Savings

| Scheduler / Execution Counter (3-Run Median Delta) | RadixCache ON | RadixCache OFF | Delta (ON vs OFF) |
| :--- | :---: | :---: | :---: |
| **`prefill_cuda_graph` passes** | `82` | `83` | `-1` pass (`-1,012` header tokens) |
| **`decode_cuda_graph` / `decode_none` passes** | `127` / `589` | `127` / `590` | `0` / `-1` pass |
| **`scheduler_stage_seconds{category="run_batch"}`** | `66.590 s` | `66.454 s` | `+0.136 s` (`+0.20%`) |
| **`scheduler_stage_seconds{category="process_batch_result"}`** | **`3.292 s`** | **`2.931 s`** | **`+0.362 s` (`+12.3%`)** |
| **`scheduler_stage_seconds{category="get_next_batch_to_run"}`** | `0.342 s` | `0.745 s` | `-0.403 s` |
| **`scheduler_process_cpu_seconds_total`** | `72.423 s` | `72.365 s` | `+0.058 s` (`+0.08%`) |

- **Negligible GPU Compute Saved**: Skipping `1,012` header tokens out of `158,926` (`-0.64%`) eliminates exactly **1 chunked prefill pass** (`82` vs `83` `prefill_cuda_graph` passes, worth `~0.33 s` at `~3,100 tok/s`).
- **Measured Tree Bookkeeping Tax**: Even with `UnifiedRadixCache` backed by `RustUnifiedTreeCore`, inserting every finished `~1,700`-token sequence into the tree and managing lock/eviction state adds **`+362 ms` (`+12.3%`)** of cumulative CPU time in `process_batch_result` (`3.292 s` ON vs `2.931 s` OFF) — offsetting the `~330 ms` GPU prefill savings and contributing to the slight `TTFT P99` regression (`+360.56 ms`, `+2.49%`).
- **Admission Boundary & Eager-Decode Wave Effect on `TPOT P50` (`-2.37 ms`)**: Per-turn `requests.jsonl` breakdown shows nearly identical decode latency in both turns — Turn 1 `TPOT P50` is `62.72 ms` (ON) vs `63.17 ms` (OFF, `-0.7%`), and Turn 2 `TPOT P50` is `48.50 ms` (ON) vs `47.32 ms` (OFF, `+2.5%`). Because active decode concurrency (`17–19`) exceeds the default decode CUDA Graph cap (`max_bs=8`, forcing `589/716` decode passes onto eager `decode_none`), per-request `TPOT` is bimodal depending on how many `2,048`-token prefill chunks interleave during a request's wave. Sharing the `11`-token header freed `~200` KV slots in Wave 1, allowing ON to admit `19` requests in Wave 1 (`kv_peak = 0.98`) versus `18` in OFF (`kv_peak = 0.99`, keeping `1` extra request spinning in `get_next_batch_to_run`), which shifts the global 50th percentile across the bimodal Turn-1/Turn-2 boundary without improving true decode throughput (`output_tok/s` delta is only `+0.35%`, `TPOT P99` delta is `-0.72%`).

---

## 5. Stage 2 Architectural Takeaway

Together with W1-6 vLLM V1 (`prefix_hit = 0.00%`, `7` preemptions), this ablation establishes an empirical boundary condition for single-GPU VRAM prefix caching: **when multi-turn working sets exceed VRAM KV capacity by `~3x`, neither block hashing nor token-level RadixAttention retains cross-turn document prefixes (`< 1%` hit rate), and tree maintenance provides zero net throughput gain.**

On this RTX 4060 Ti host (`56 KiB/token` for `Qwen2.5-7B-Instruct-AWQ`, `64 GB` DDR5, PCIe 4.0 x8 `~10–12 GB/s` effective H2D), preserving an evicted `~1,600`-token Turn-1 document prefix (`~87.5 MiB`) in host DRAM and restoring it on Turn 2 costs **`~7–9 ms` of PCIe DMA** versus **`~516 ms` of GPU prefill recomputation** at `~3,100 tok/s` (`~60x` transfer-vs-recompute asymmetry). This directly motivates Stage 2 multi-tier KV offloading (CPU DRAM / NVMe SSD via HiCache / LMCache / Mooncake) combined with prefix-aware LPM scheduling.

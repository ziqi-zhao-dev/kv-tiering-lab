# W2-3 SGLang v1.0.0 Equal-Token Baseline vs vLLM V1

- **Date**: 2026-12-06 *(Attribution & Parameter-Disclosure Revision: 2026-12-21 — raw 3-run numbers unchanged; §1 parameters and §3 causal attributions refined after W4/W5 `nsys` + Track 1 profiling and W5-2 `sglang:v1.0.0-cu130` source verification)*
- **Host**: Ubuntu 24.04.1 LTS (i7-12700K, 64 GB DDR5, RTX 4060 Ti 16 GB, Driver `580.178.04` / CUDA `13.0`)
- **Model**: `Qwen/Qwen2.5-7B-Instruct-AWQ` (`HF_HUB_OFFLINE=1`, `context_len=4096`, `awq_marlin`)
- **Workload**: Public NVIDIA 10-K corpus (`nvda_10k_public.txt`, `seed=42`, identical `prompt_manifest_sha256` to W1-6 vLLM V1)
- **Protocol**: Strict 3-run cold-start per workload (`docker rm -f` before every run; wait until `/v1/models` 200 OK AND `The server is fired up` startup warmup completion; 4-artifact non-empty gate + zero-NUL verification)

---

## 1. Equal-Capacity Configuration & Page-Granularity Alignment

| Engine | Pinned Image Tag | Quantization | KV Pool Cap (`tokens`) | Page / Block Granularity | Attention Backend | Chunked Prefill / Mixed Chunk | Scheduler, `ignore_eos` & CUDA Graph |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| **vLLM V1** | `vllm/vllm-openai:v0.34.0` | `MarlinLinearKernel` (`awq_marlin`) | `32,768` (`1.75 GiB`, `--kv-cache-memory-bytes=1879048192`) | `block_size=64` (`512` blocks) | W1-6 default | Mixed chunked prefill ON (V1 default) | V1 default; `loadgen.py` `ignore_eos=True` (`max_tokens=128`) |
| **SGLang v1.0.0** | `lmsysorg/sglang:v1.0.0-cu130` (`sha256:02dea624d027...`) | `awq_marlin` | `32,768` (`1.750 GiB`, `--max-total-tokens 32768 --mem-fraction-static 0.75`) | `page_size=1` (`32,768` pages) | `flashinfer` (`0.7.4`) | `chunked_prefill_size=2048` (`max_prefill_tokens=16384`); **`enable_mixed_chunk=False`** (v1.0.0 default) | `schedule_policy=fcfs`, `schedule_conservativeness=1.0`, `loadgen.py` **`ignore_eos=True`** (pins admission `ratio=1.0`); Overlap ON; Prefill (42 shapes) + Decode (`bs=[1,2,4,8]`) Graph ON; `UnifiedRadixCache` (`RustUnifiedTreeCore`) |

> **Explicit Default-Control Note**: Both engines are locked to identical `32,768`-token KV pool capacity, `4096` max context length, `awq_marlin` weight kernels, and identical `loadgen.py` payloads (`seed=42`, `ignore_eos=True`, `max_tokens=128`). Two out-of-the-box architectural/scheduler deltas are intentionally retained in this baseline: (1) **vLLM `block_size=64` block hashing** vs **SGLang `page_size=1` token-level RadixAttention**, and (2) **vLLM V1 mixed chunked prefill ON** vs **SGLang v1.0.0 `enable_mixed_chunk=False` + conservative decode-headroom admission (`ratio=1.0` under `ignore_eos=True`)**. A dedicated single-variable `--enable-mixed-chunk` ablation arm on Load B is scheduled for Report 1 (W8) to isolate the mixed-chunk contribution cleanly.

---

## 2. End-to-End 3-Run Median Comparison (vLLM V1 vs SGLang v1.0.0)

| Workload & Engine | `output_tok/s` | `TTFT P50 / P99 (ms)` | `TPOT P50 / P99 (ms)` | `kv_peak` | `prefix_hit` | `preemptions / retractions` | Evidence |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Load A (`B=4`) · vLLM V1 | `171.49` | `149.36 / 1614.78` | `18.65 / 27.33` | `0.1761` | `63.87%` | `0` | [`results/week01/vllm-load-a/aggregate.json`](../../week01/vllm-load-a/aggregate.json) |
| Load A (`B=4`) · SGLang | `170.63` | `94.63 / 1796.38` | `18.64 / 28.62` | `0.1700` | `65.40%` | `0` | [`sglang-load-a/aggregate.json`](sglang-load-a/aggregate.json) |
| Load B (`B=20`) · vLLM V1 | `171.95` | `3108.22 / 10451.48` | `88.81 / 119.87` | `0.9980` | `0.00%` | `7` | [`results/week01/vllm-load-b/aggregate.json`](../../week01/vllm-load-b/aggregate.json) |
| Load B (`B=20`) · SGLang | `175.01` | `6247.97 / 14831.73` | `54.08 / 96.23` | `0.9800` | `0.53%` | `0` | [`sglang-load-b/aggregate.json`](sglang-load-b/aggregate.json) |

### Run-to-Run Stability (SGLang 3-Run Spread: Min / Median / Max)

- **Load A (`B=4`)**: `output_tok/s` `170.00 / 170.63 / 171.45`, `TPOT P50` `18.64 / 18.64 / 18.65 ms`, `kv_peak` `0.1700` (all 3 runs), `prefix_hit` `65.40%` (`prom_counter`: `20,248 / 30,962`; cross-checked by API usage `20,259 / 30,962 = 65.43%`).
- **Load B (`B=20`)**: `output_tok/s` `174.95 / 175.01 / 175.03` (0.05% spread), `TPOT P50` `53.79 / 54.08 / 55.79 ms`, `kv_peak` `0.9800` (all 3 runs), `prefix_hit` `0.53%` (`prom_counter`: `836–848 / 158,926`), `actual_computed_prefill_tokens` `157,914–157,915`.

---

## 3. Quantitative Systems Attribution

1. **Load A (`B=4`) — Identical GDDR6 Bandwidth Ceiling + Token-Granularity Prefix Gain**:
   - **Memory-Bandwidth Roofline Parity**: Decode `TPOT P50` is practically identical (`18.64 ms` SGLang vs `18.65 ms` vLLM V1; `output_tok/s` `170.63` vs `171.49`), confirming both engines saturate the same ~88.6% effective bandwidth ceiling (`~255 / 288 GB/s`) on RTX 4060 Ti when running `awq_marlin` weights at `B=4`.
   - **Eliminating 64-Token Tail Alignment Loss**: SGLang `page_size=1` (via `UnifiedRadixCache.match_prefix()`) cuts uncached Turn-2/3 prompt tails from `51–113` tokens (median `76`) under vLLM's 64-token block hashing down to `51–52` tokens, raising `prefix_hit` from `63.87%` to `65.40%` (`+1.53` percentage points) and trimming `kv_peak` from `0.1761` to `0.1700` (`-3.5%` fewer allocated KV slots by removing internal block-tail fragmentation).
   - **Hit-Path TTFT Speedup *(Revised 2026-12-22)***: Median `TTFT P50` (dominated by Turn 2/3 cache-hit requests) drops by **`-36.6%`** (`94.63 ms` vs `149.36 ms`), driven by `page_size=1` uncached-tail reduction plus FlashInfer / SGLang prefill stack overhead differences. W4/W5 Track 1 clean-bench profiling ([`bottlenecks.md`](../../week04/profile/bottlenecks.md)) and source verification ([`sglang-source.md`](../../../docs/sglang-source.md)) disproved our initial W2-3 assumption that Prefill CUDA Graph or Overlap helped Load A TTFT: Prefill `breakable` CUDA Graph yields zero/negative TTFT gain at `B=4` (`298.37` vs `294.85 ms`), and Overlap defers prefill result emission by one scheduler iteration (in Track 1 `B=4`, the `+4.73 ms` aggregate delta is confounded by `1+3` arrival micro-stagger—`2/3` runs are faster under Overlap ON—while lone Request #1 sees `~+10–11 ms` when iteration 1 dispatches `B=3` Prefill before popping Request #1 `[post-hoc hypothesis]`).

2. **Load B (`B=20`) — KV Cache Thrashing & Dual-Cause Scheduler Divergence *(Revised 2026-12-21)***:
   - **Both Engines Hit KV Cache Thrashing at 3x Pool Over-Subscription**: With 48 sessions competing for a `32,768`-token KV pool, SGLang's effective prefix reuse collapses to **`0.53%`** (`prom_counter`: `836–848 / 158,926`, median `837`; exact API/device_hit total `1,012 / 158,926 = 0.64%` — essentially only the shared 10–11-token prompt template header; zero Turn-2 document prefixes survive eviction), mirroring vLLM V1's `0.00%`. This directly motivates Stage 2 multi-tier KV offloading (CPU DRAM + NVMe SSD) to preserve evicted prefixes across turns.
   - **Dual-Cause Scheduler Divergence (TTFT vs TPOT — see [`docs/sglang-source.md`](../../../docs/sglang-source.md) §3.2–§3.3)**:
     - **vLLM V1** admits aggressively with mixed chunked prefill ON up to `kv_peak=0.9980`, staggering completions (`TTFT P50 = 3,108 ms`) but encountering continuous prefill-on-decode interference plus `7` LIFO preemptions (`TPOT P50 = 88.81 ms`, `P99 = 119.87 ms`).
     - **SGLang v1.0.0** separates two distinct mechanisms in `sglang-load-b/run1/server.log`:
       1. **Conservative Admission (`ignore_eos=True` pins `ratio=1.0`)**: Because `loadgen.py` sends `ignore_eos=True` by default, SGLang bypasses `NewTokenRatioTracker` decay (`0.7 -> 0.098`) and permanently reserves `1.0x` remaining `max_new_tokens` per running request. At decode entry this holds back only **`1–3` of `20` requests per wave** (`#running-req=17..19`, `#queue-req=1..3`; transient `waiting_peak=17` occurs while wave prefill chunks drain), which directly explains **`0` decode retractions**, `kv_peak=0.9800`, and the deferred-wave **`TTFT P99 = 14,831.73 ms`** tail.
       2. **Pure-`EXTEND` Wave Convoying (`enable_mixed_chunk=False` under uniform `max_tokens=128`)**: Across the 5 full waves (`17–19` admitted requests/wave), SGLang executes **`15–16` consecutive pure-`EXTEND` chunks (`~9.5 s`, `0` decode steps)** followed by **`127` uninterrupted decode steps (`~3.3 s`)**, finishing each wave synchronously. This wave convoying — rather than waiting-queue rejection alone — is the primary driver of the median **`TTFT P50 = 6,248 ms` (`2.0x` vLLM)** and **`-39.1%` lower `TPOT P50` (`54.08 ms` vs `88.81 ms`)** with slightly higher aggregate throughput (`175.01` vs `171.95 tok/s`). A single-variable `--enable-mixed-chunk` ablation arm is scheduled in Report 1 (W8) to isolate the mixed-chunk delta directly.

3. **Benchmark Harness Hygiene Fixes Verified During W2-3**:
   - **Startup Readiness Gate**: SGLang v1.0.0 binds `/v1/models` ~10 s before completing its internal `/generate` warmup and `_freeze_gc_after_server_warmup`. Gating `wait_for_server` on both `/v1/models` HTTP 200 and the `The server is fired up` log line eliminated an artificial `~6.1 s` Wave-1 stall.
   - **Atomic Prometheus Metric Staging**: Staging `scrape_metrics.sh` output on local `/tmp` before a single sequential copy into `results/` eliminates repeated-append page-zeroing on network/CIFS mounts (all 33 output files verified 0 NUL bytes).

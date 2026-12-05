# vLLM V1 (`v0.34.0`) 接口与 `/metrics` 核心指标核验记录 (W1-2)

- **核验日期**：2026-11-27
- **锁定镜像**：`vllm/vllm-openai:v0.34.0`（`PyTorch 2.14.0+cu130`、`CUDA 13.0`、Model Runner V2）
- **目标模型**：`Qwen/Qwen2.5-7B-Instruct-AWQ`
- **核验目的**：在编写 `bench/loadgen.py`（W1-4）与 `bench/scrape_metrics.sh` / `summarize.py`（W1-5）前，锁定 `/v1/models` 字段与 `/metrics` 真实指标名称及语义，规避旧版 V0 改名坑。
- **状态**：【 已核验闭环 】

---

## 1. 启动日志核心确认（`--kv-cache-memory-bytes=1879048192`）

- **锁容机制验证**：向 `v0.34.0` 显式传入 `--kv-cache-memory-bytes=1879048192`（对应 32,768 tokens × 57,344 B/token ≈ 1.88 GB）后，引擎正常互斥关闭 `extensible_kv_cache`，转为静态确定性 KV 块池；Prefix Caching 默认启用。
- **量化内核验证**：日志确认 `Using MarlinLinearKernel for AutoAWQMarlinLinearMethod`（`auto_awq.py:457`），走 Marlin W4A16 融合加速核，无慢核退化。
- **锁容后实测 KV 上限日志行**（取自 `results/week01/vllm-load-a/run1/server.log`）：
  ```text
  (EngineCore pid=100) INFO 11-30 12:29:07 [gpu_worker.py:708] Initial free memory 15.11 GiB, reserved 1.75 GiB memory for KV Cache as specified by kv_cache_memory_bytes config and skipped memory profiling.
  (EngineCore pid=100) INFO 11-30 12:29:07 [kv_cache_utils.py:1168] GPU KV cache size: 32,768 tokens, Maximum concurrency for 4,096 tokens per request: 8.00x
  ```
  - *(参考基线：W0 传 `--gpu-memory-utilization 0.7` 时实测 `1104 blocks × 64 = 70,656 tokens`、`3.77 GiB`。)*

---

## 2. `/v1/models` 接口核验

已确认核心字段（供 `bench/loadgen.py` 锁定请求体）：
- **`data[0].id`**：`Qwen/Qwen2.5-7B-Instruct-AWQ`
- **`data[0].max_model_len`**：`4096`

---

## 3. `/metrics` 核心指标字典（供 `W1-5` 抓取脚本使用）

已对照 `vllm/vllm-openai:v0.34.0` 的 `/metrics` 确认以下核心指标（注意与旧版 V0 的命名差异）：

| 指标名称（V1 真实全名） | Prometheus 类型 | 监控语义与抓取注意事项 |
| :--- | :---: | :--- |
| `vllm:kv_cache_usage_perc` | **Gauge** | 活跃不可驱逐块（`ref_cnt > 0`）占总块数比例（`0.0–1.0`）；替代 V0 `gpu_cache_usage_perc`。**瞬时值，必须压测期间后台定时抓取！** |
| `vllm:prefix_cache_queries_total` | **Counter** | 累计参与前缀缓存查询的 token 总数（按 `block_size=64` 粒度对齐）。 |
| `vllm:prefix_cache_hits_total` | **Counter** | 累计前缀缓存命中的 token 总数；窗口命中率 = `Δhits / Δqueries`。 |
| `vllm:num_requests_running` | **Gauge** | 当前正在 GPU Running 队列执行的请求数。 |
| `vllm:num_requests_waiting` | **Gauge** | 当前在 Waiting 队列排队的请求数（负载 B 过载信号）。 |
| `vllm:num_preemptions_total` | **Counter** | 累计因 KV 块不足触发抢占重算的次数（负载 B 关键观测点）。 |
| `vllm:time_to_first_token_seconds` | **Histogram** | 首字延迟（TTFT）分布，含 `_bucket` / `_sum` / `_count`。 |
| `vllm:inter_token_latency_seconds` | **Histogram** | 字间延迟（ITL / TPOT）分布；替代 V0 `time_per_output_token_seconds`。 |
| `vllm:e2e_request_latency_seconds` | **Histogram** | 端到端总延迟分布。 |

---

## 4. 动态验证与 Gauge 语义实证记录

### 4.1 同步串行测试实测片段

```text
=== Metrics Side-by-Side Comparison ===
Metric                                               | BEFORE | RUN #1 | RUN #2 | Delta (Last-Prev)
-----------------------------------------------------+--------+--------+--------+------------------
vllm:kv_cache_usage_perc                             |    0.0 |    0.0 |    0.0 |                +0
vllm:prefix_cache_hits_total                         | 2112.0 | 2304.0 | 2496.0 |              +192
vllm:prefix_cache_queries_total                      | 2796.0 | 3029.0 | 3262.0 |              +233
```

### 4.2 关键工程结论（直接指导 `W1-5`）

1. **为何同步请求结束后 `vllm:kv_cache_usage_perc` 全程为 `0.0`**：请求完成的瞬间，引擎将占用块的引用计数 `ref_cnt` 归零并移入可驱逐 LRU Free Queue（惰性淘汰，显存中的 KV 数据与哈希索引并未清除，仍可被下一次同前缀请求命中）。因为 `kv_cache_usage_perc` 属于统计 `ref_cnt > 0` 活跃压力的 **Gauge**，事后抓取必然为 `0.0`。
2. **`W1-5` 抓取纪律**：`bench/scrape_metrics.sh` 必须在 `loadgen.py` 并发施压期间**后台异步每 1–5 秒轮询抓取 `/metrics`**，才能记录到负载 B 将 `vllm:kv_cache_usage_perc` 推至 `1.0` 的真实峰值。

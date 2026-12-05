# KV Cache 容量核算、跨架构对照与等 Token 锁容规范 (W1-3)

- **核验日期**：2026-11-27
- **硬件底座**：NVIDIA GeForce RTX 4060 Ti 16 GB（PyTorch 可见总显存 `15.54 GiB`，`nvidia-smi` `16,380 MiB`）
- **主测引擎与模型**：`vllm/vllm-openai:v0.34.0`（Model Runner V2，`block_size = 64`）+ `Qwen/Qwen2.5-7B-Instruct-AWQ`
- **核验目标**：① 用 `config.json` 理论公式交叉核验 `v0.34.0` 实测 KV Token 上限（误差要求 `< 10%`）；② 对照 DeepSeek-V3 MLA 潜变量公式；③ 锁定双引擎等 Token 实验 KV 池（`32,768 tokens`）与负载 A/B 压测参数。

---

## 1. 单 Token KV Cache 理论公式（GQA vs DeepSeek MLA 对照）

### 1.1 标准 MHA / GQA 模型（`Qwen2.5-7B-Instruct-AWQ`）

$$
\text{KV Bytes / Token (GQA)} = 2 \times N_{\text{layers}} \times N_{\text{kv\_heads}} \times \left(\frac{d_{\text{model}}}{N_{\text{q\_heads}}}\right) \times \text{Bytes}_{\text{dtype}}
$$

代入 `Qwen2.5-7B` `config.json` 参数（`N_layers = 28`，`d_model = 3584`，`N_q_heads = 28`，`N_kv_heads = 4`，`d_head = 128`，FP16 KV `Bytes_dtype = 2`）：

$$
\text{KV Bytes / Token} = 2 \times 28 \times 4 \times 128 \times 2 = 57,344\text{ Bytes} = 56.00\text{ KiB / Token}
$$

在 `vllm/vllm-openai:v0.34.0` 默认 **`block_size = 64`** 粒度下，单个物理 KV Block 占显存：

$$
\text{Bytes / Block} = 64 \times 57,344\text{ Bytes} = 3,670,016\text{ Bytes} = 3.50\text{ MiB / Block}
$$

### 1.2 附注对照：DeepSeek-V3 MLA（Multi-head Latent Attention）潜变量 KV 公式

$$
\text{KV Bytes / Token (MLA)} = N_{\text{layers}} \times (d_c + d_{\text{rope}}) \times \text{Bytes}_{\text{dtype}}
$$

代入 `DeepSeek-V3`（671B 总参）官方 `config.json` 参数（`N_layers = 61`，`kv_lora_rank` `d_c = 512`，`qk_rope_head_dim` `d_rope = 64`，BF16 `Bytes_dtype = 2`）：

$$
\text{KV Bytes / Token (MLA)} = 61 \times (512 + 64) \times 2 = 70,272\text{ Bytes} \approx 68.63\text{ KiB / Token}
$$

> **架构级对比洞察**：MLA 将 K 与 V 压缩为单一共享低秩潜向量 `c_KV`（公式中**无因子 `2`**，且与头数脱钩），使 671B 参数模型的单 Token KV 显存（`68.6 KiB`）仅比 7B GQA 模型（`56.0 KiB`）高约 `22.5%`。

---

## 2. 理论与实测交叉核验（`v0.34.0` 基线日志对拍）

依据 `results/env.md` 中 W0-2 启动日志（`--gpu-memory-utilization 0.7`，`--max-model-len 4096`）：

| 核算项 | 实测日志 / 理论推算值 | 说明 |
| :--- | :---: | :--- |
| PyTorch 可见设备总显存 | `15.54 GiB` | 启动时可用 `15.19 GiB` |
| 0.7 利用率目标显存上限 | `10.88 GiB` | `15.54 × 0.7` |
| 非 KV 静态与运行开销合计 | `7.06 GiB` | 权重与非 Torch `5.53 GiB` + 峰值激活 `1.03 GiB` + CUDA Graph `0.50 GiB` |
| **理论剩余 KV 可用显存** | **`3.82 GiB`** | `10.88 - 7.06`（`4,101,693,767 Bytes`） |
| **理论最大 KV Token 上限** | **`71,528 tokens`** | `3.82 × 1024³ / 57,344`（约 `1,117 blocks`） |
| **vLLM `v0.34.0` 实测分配** | **`70,656 tokens`** | 日志实测 `1,104 blocks × 64`（占用 `1,104 × 3.50 MiB = 3.773 GiB`，与日志 `3.77 GiB` 吻合） |
| **理论 vs 实测相对误差** | **`1.22%`** | `|70,656 - 71,528| / 71,528`，**远小于 `< 10%` 验收红线（通过）** |

*(微小 `1.22%` 差值来源：`block_size = 64` = `3.50 MiB` 整块向下对齐 + PyTorch 显存池保留与碎片余量。)*

---

## 3. 双引擎等 Token 精确锁容规范（vLLM V1 vs SGLang）

### 3.1 为什么必须缩小并精确锁定 KV 池？

1. **控制单轮实验耗时（防 40 分钟长跑）**：若不锁容（满池 `70,656` 乃至 `0.9` 利用率下 `~13 万` tokens），按负载 B 要求 `>= 3 倍容量` 需塞入 `21 万–40 万` tokens 独立会话，在 4060 Ti 上单轮耗时极长；将实验 KV 池锁在精确 **`32,768 tokens`（`512 blocks × 64`）**，可让单轮负载 B 严格控制在 **2–3 分钟内**，便于 3 轮重复验证。
2. **杜绝跨引擎不公平对比**：`--gpu-memory-utilization` 在 vLLM V1 与 SGLang 下的激活预留、CUDA Graph 缓冲和碎片开销不同，相同比例下两引擎分到的实际 KV Token 数不等；且 **`--max-num-seqs` 只限制并发请求数，不会缩小 KV 池**。因此双引擎必须按 **等 Token 容量** 硬锁：

| 引擎 | 等 Token 锁容参数（目标 `32,768 tokens`） | 块/页粒度说明 | 实测日志验证值 |
| :--- | :--- | :--- | :--- |
| **vLLM V1 (`v0.34.0`)** | `--kv-cache-memory-bytes 1879048192`<br>（`32,768 × 57,344 B = 1.75 GiB`；自动互斥关闭 `extensible_kv_cache`） | `--block-size 64`（默认） | **`32,768 tokens`（`512 blocks × 64`，0% 误差精确锁死）** |
| **SGLang (`cu130`，W2-3 启用)** | `--max-total-tokens 32768` | 默认 `page_size = 1`（W8-3 增补 `--page-size 64` 对齐对照） | `[待 W2-3 实测填入]` |

---

## 4. 负载 A 与负载 B 精确压测参数定稿（供 `W1-4` `bench/loadgen.py`）

基于锁定容量 **`C_kv = 32,768 tokens`** 与模型上下文上限 **`max_model_len = 4096`**，结合公开上市公司年报语料（固定随机种子，同参同种 prompt 哈希 100% 一致）设计如下参数：

| 参数项 | 负载 A（轻载平稳复用 · 无淘汰） | 负载 B（超容轮询驱逐 · 触顶压力） | 设计依据与物理验证目标 |
| :--- | :---: | :---: | :--- |
| **容量占比目标** | `<= 50% C_kv`（`<= 16,384 tok`） | `>= 300% C_kv`（`>= 98,304 tok`） | 严格遵循阶段一统一负载矩阵铁律 |
| **独立会话数 (`num_sessions`)** | `8` 个独立年报章节 | `48` 个独立年报章节 | 每会话含固定长年报前缀（`64` 的整数倍对齐） |
| **单会话公共前缀 (`prefix_tokens`)** | `~1,536 tokens`（`24 blocks`） | `~2,048 tokens`（`32 blocks`） | 对齐 `block_size = 64`，最大化单块命中清晰度 |
| **每会话轮数 (`turns_per_session`)** | `3` 轮多轮抽取问答 | `2` 轮多轮抽取问答（**跨会话轮询 Round-Robin**） | A 在同会话多轮复访；B 轮询确保再访前缓存已被洗空 |
| **每轮输出长度 (`max_tokens`)** | `128 tokens` | `128 tokens` | 单会话峰值长：A `~1,920 tok`；B `~2,304 tok` |
| **总独立活跃上下文** | **`~15,360 tokens`（`46.9%`）** | **`~110,592 tokens`（`337.5%`）** | 稳稳落在 `<= 50%` 与 `>= 300%` 安全区间内 |
| **总请求数 (`total_requests`)** | `24`（或连跑 2 轮 `48` 条） | `96` 条 | 控制单轮耗时：A `~20–40s`，B `~1.5–2.5 min` |
| **客户端并发度 (`concurrency`)** | `4` | **`20`** | **关键 Gauge 约束**：B 需 `20 × 2,304 ≈ 46K > 32,768`，确保在途活跃块将 `vllm:kv_cache_usage_perc` 顶至 `1.0` |
| **预期可观测指标信号** | `kv_cache_usage_perc < 0.5`<br>`num_preemptions = 0`<br>高 `prefix_cache` 命中率（Turn 2/3） | `kv_cache_usage_perc` 峰值触顶 **`1.0`**<br>`num_requests_waiting > 0` / 抢占可见<br>`prefix_cache` 命中率显著低于 A | W1-6 三轮中位数验收铁证 |

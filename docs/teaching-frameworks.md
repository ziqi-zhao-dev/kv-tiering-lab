# 教学推理框架精读与架构对照：`nano-vllm` vs `mini-sglang`

> **任务锚点**：W2-1（Stage 1 第 2 周前置源码精读，直接支撑 W2-2 `mini-serve` M1 抽象设计与 W2-4 SGLang 代码地图）
> **状态**：已精读核验闭环（2026-12-06 · 覆盖 `nano-vllm@bb823b3` 与 `mini-sglang@9a91cfa` 核心源码对照及 `mini-serve` M1 抽象定稿）

---

## 1. 锁定源码基线与精读范围

| 框架 | 上游仓库 | 锁定 Commit | 核心精读范围（调度 / KV 管理 / 执行主循环） | 约计行数 |
| :--- | :--- | :--- | :--- | :---: |
| **`nano-vllm`** | `GeeeekExplorer/nano-vllm` | `bb823b3` | `config.py`、`engine/{sequence,block_manager,scheduler,llm_engine,model_runner}.py`、`utils/context.py`、`layers/attention.py` | ~670 行（全仓 ~1,200 行） |
| **`mini-sglang`** | `sgl-project/mini-sglang` | `9a91cfa` | `core.py`、`kvcache/{base,mha_pool,radix_cache}.py`、`scheduler/{table,cache,prefill,decode,scheduler}.py`、`engine/{config,engine}.py` | ~1,300 行（全仓 ~5,100 行） |

> **源码实时核验注记**：`mini-sglang@9a91cfa` 中原 Radix 缓存管理已拆分为两层——树形前缀索引层 `kvcache/radix_cache.py::RadixPrefixCache` 与物理页池/页表编排层 `scheduler/cache.py::CacheManager`；`scheduler/table.py::TableManager` 专责管理 GPU 常驻二维表 `page_table` / `token_pool` 的请求行槽位分配。

### 黑盒边界声明（本轮只核对接口契约，不展开内部细节）
- **RadixAttention 复用率与淘汰理论深度对比**：本轮吃透 `RadixPrefixCache` 数据结构与 I/O 契约，完整理论建模归入 `TH-03` 拆箱。
- **FlashAttention / FlashInfer Kernel 内部 Tiling**：仅核对 `slot_mapping` / `block_table` / `out_loc` 传入契约。
- **CUDA Graph 捕获重放与多卡 Tensor Parallelism**：当前硬件基线锁定单卡 RTX 4060 Ti（`tp_size = 1`），仅记录 padding / dummy page 与通信边界。

---

## 2. `nano-vllm` 核心链路精读笔记

### 2.1 模块职责与数据流

- `nanovllm/engine/sequence.py`（`SequenceStatus`、`Sequence`）：请求生命周期状态机（`WAITING -> RUNNING -> FINISHED`）与 `num_tokens` / `num_cached_tokens` / `num_scheduled_tokens` / `block_table` 不变量。
- `nanovllm/engine/block_manager.py`（`Block`、`BlockManager`）：固定块长（默认 `256`，强约束 `% 256 == 0`）物理块池、滚动 `xxh64` 块哈希前缀复用、引用计数与 `free_block_ids` 惰性淘汰队列。
- `nanovllm/engine/scheduler.py`（`Scheduler`）：Prefill 优先、单步纯 Prefill 或纯 Decode；首个 waiting 请求支持 Chunked Prefill；Decode 阶段显存不足触发 LIFO 抢占重算（`preempt`）。
- `nanovllm/engine/llm_engine.py` & `model_runner.py` & `layers/attention.py`：同步单流 `step()` 闭环、6D KV 物理张量 `[2, L, num_blocks, block_size, num_kv_heads, head_dim]`、Triton `store_kvcache_kernel`（`slot == -1` 跳过）与 FlashAttention 调用分支。

### 2.2 `nano-vllm` 源码追踪核验（已精读核验闭环）

1. **`can_allocate` 为何只扫描 `range(seq.num_blocks - 1)`，以及 `used_block_ids` 命中与 `free_block_ids` 复活在扣减 `num_new_blocks` 上为何不同？**（锚点：`nanovllm/engine/block_manager.py:L58-L92`, `layers/embed_head.py:L56-L61`）
   - **为何只扫 `num_blocks - 1`**：① **硬底线（保 logits）**：KV Cache 仅存各层 K/V 而不存 logits，`ParallelLMHead.forward` 按 `cu_seqlens_q[1:] - 1` 切取每条请求最后一个输入 token 的隐状态算首 token logits；若允许整条 prompt 全命中缓存导致 `seqlen_q == 0`，会触发空张量越界崩溃或窃取前一条请求隐状态；因此按整块粒度必须至少留最后 1 块重算。② **副收益**：尾块多半未满且后续 Decode 要原地追加写，独占可避免共享写污染与 COW 复杂度。
   - **为何 `used` 减 1 而 `free` 不减 1**：`num_new_blocks` 在 `L71` 中的真实语义是“本次 `allocate()` 必须从 `free_block_ids` 净抽走的块数”。命中 `used_block_ids` 时仅做 `ref_count += 1`、零消耗 `free_block_ids`，故 `-= 1`；命中 `free_block_ids` 复活时虽免重算 Prefill，但 `L87` 仍要将其从 `free_block_ids` 中 `remove` 抽走（净消耗 1 个空闲名额），故不可减 1。
2. **`can_append` / `may_append` 为何判断 `len(seq) % self.block_size == 1` 而非 `== 0`？`hash_blocks` 放在 `postprocess` 而非 `schedule` 的原因是什么？**（锚点：`nanovllm/engine/block_manager.py:L103-L120`, `scheduler.py:L81-L92`）
   - **为何判断 `== 1`**：上一步结尾的 `postprocess`（`L88`）已先执行 `seq.append_token(token_id)` 推高 `len(seq)`。`% block_size == 0` 时表示旧块刚好装满、尚未越界；直到下一轮追加新 token 变成 `% block_size == 1` 时，才说明刚超出已持有块容量，需在 `schedule` 中申请 1 个新块承载该新 token 的 KV。
   - **为何 `hash_blocks` 在 `postprocess`**：遵守 **Publish-After-Write（写完再发布）** 不变式。`schedule` 阶段仅做 CPU 记账、GPU 尚未把真实 KV 写入物理块；若提前注册哈希，既会导致同一 `schedule()` 循环中后续同前缀请求命中空块产生脏读，也会在 Chunked Prefill 下把“已分块但尚未算到的后续整块”错误发布。放在 `postprocess` 且按 `[num_cached_tokens // B, (num_cached_tokens + num_scheduled_tokens) // B)` 计算，保证只有刚算完落盘且填满的整块（含 Decode 刚填满的整块）才写入 `hash_to_block_id`。
3. **`preempt` 释放物理块后，`seq.token_ids` 与 `seq.num_cached_tokens` 分别处于什么状态？重新调度回 Prefill 时会发生什么（结合 `free_block_ids` 惰性淘汰分析）？**（锚点：`nanovllm/engine/scheduler.py:L58-L79`, `block_manager.py:L94-L101`）
   - **状态变化**：`seq.token_ids` **保持不变**（完整保留 Prompt + 已生成的全部 Completion tokens）；`seq.block_table` 清空、`seq.num_cached_tokens` 归零；请求以 `WAITING` 重插回 `waiting` 队头（`appendleft`），保证恢复时优先调度、避免饥饿。
   - **惰性淘汰与逆序归还效应**：`deallocate` 按 `reversed(seq.block_table)` 将块逆序追加到 `free_block_ids` 队尾（不删哈希），使**尾部块靠前先被覆写、前缀满块更靠队尾最晚被覆写**。下次重新进 Prefill 重算时，若前缀满块尚未被队头弹出覆写，可被 `can_allocate` 直接从 `free_block_ids` 复活复用，仅重算被覆写的后段；若已被全部覆写，则退化为全量重算。

---

## 3. `mini-sglang` 核心链路精读笔记

### 3.1 模块职责与数据流

- `python/minisgl/core.py`（`Req`、`Batch`、`Context`）：请求双指针 `cached_len` / `device_len` / `max_device_len` 与 `extend_len` / `remain_len` 派生不变量。
- `python/minisgl/kvcache/mha_pool.py` & `radix_cache.py`：6D KV 池（`num_pages + 1` 预留安全哑页）与 `RadixPrefixCache`（`RadixTreeNode`、`split_at` 页对齐分裂、`lock_handle` 保护/可淘汰双计数器、最小堆叶子 LRU `evict`）。
- `python/minisgl/scheduler/table.py` & `cache.py`：`TableManager` 维护 GPU 常驻二维表 `page_table`（存 token 级 raw slot）与 `token_pool`；`CacheManager` 负责按需淘汰分配、批量写 `page_table`、`cache_req` 并发重复前缀去重释放与 `lazy_free_region` 合并释放。
- `python/minisgl/scheduler/prefill.py` & `decode.py`：`PrefillAdder` 保守容量预留（含 `output_len` 与在途 `inflight_tokens`）+ 锁后二次校验、`ChunkedReq` 分块机制。
- `python/minisgl/scheduler/scheduler.py` & `engine/engine.py`：双 CUDA Stream（`scheduler.stream` vs `engine.stream`）1-step 超前 Overlap Scheduling、GPU 侧 `token_pool` 写回闭环与 `finished_reqs` 防二次释放。

### 3.2 `mini-sglang` 源码追踪核验（已精读核验闭环）

4. **`PrefillAdder._try_allocate_one` 为何在 `cache_manager.lock(handle)` 前后要做两次完全相同的容量判断？这种保守准入策略与 `nano-vllm` 抢占策略的代价权衡是什么？**（锚点：`scheduler/prefill.py:L39-L63`, `scheduler/decode.py:L27-L30`, `kvcache/radix_cache.py:L113-L130`, `scheduler/cache.py:L33-L34`）
   - **为何必须做锁前/锁后双检**：`CacheManager.available_size` 定义为 `prefix_cache.evictable_size + len(free_slots) * page_size`。
     - **锁前初检（`L50`）**：快速剪枝；若未锁状态下剩余可淘汰缓存 + 空闲槽已小于 `estimated_len + reserved_size`，直接拒绝，省去无意义的树路径上锁/解锁遍历。
     - **锁后复核（`L53–L54`）**：执行 `L52 cache_manager.lock(handle)` 时，命中路径上原本 `ref_count == 0` 的闲置节点会从 `evictable_size` 迁入 `protected_size`，导致全局 **`available_size` 瞬间缩水**（缩水量等于本次新锁定的前缀长度）。若省略锁后复核，就会把“自己即将锁死复用的前缀”错误当成“待会儿可淘汰腾空间的余粮”重复计账；锁后超限时立即 `unlock(handle)` 原子回滚，防止放行后 `allocate_paged` 缺页触发 `cache.py:L110` 断言崩溃。
   - **保守准入 vs `nano-vllm` 抢占的代价权衡**：
     - **`mini-sglang` 悲观保守预留**：删掉 `preempt`，在 `DecodeManager.inflight_tokens` 中为所有在途请求按最坏 `sum(req.remain_len) + (page_size - 1) * len(running_reqs)` 全额预留（其中 `page_size - 1` 为整页向上取整导致的单请求页内碎片数学紧上界，默认 `page_size = 1` 时严格为 `0`），并叠加新请求完整 `output_len`。**收益**：零抢占、零重算浪费、无 TPOT 抢占尖峰、调度逻辑简洁；**代价**：强依赖用户声明的 `max_tokens`，当用户虚标过大输出上限时会锁死大量未使用的“空气槽位”，**反而压低实时显存利用率与最大并发度**。
     - **`nano-vllm` 乐观准入 + LIFO 抢占**：进门仅核对当前 Prompt 所需物理块、不预留未来输出。**收益**：实时显存利用率与最大并发度更高，不受虚标 `max_tokens` 拖累；**代价**：高载撑爆 KV 池时会触发 LIFO 抢占与重算，导致尾延迟急剧劣化（如 W1-6 Load B `kv_peak=0.998` 下触发 `7` 次抢占、TPOT 劣化 `4.8×`）。
5. **`CacheManager.cache_req` 中 `[old_handle.cached_len, cached_len)` 这一段物理页为何可能产生“已被他人缓存”的重复分配，不释放会导致什么后果？**（锚点：`scheduler/cache.py:L55-L80`, `kvcache/radix_cache.py:L136-L146`）
   - **重复分配成因**：当多条共享公共前缀 `P` 的请求（如 `R1`、`R2`）在 `P` 尚未入树时并发进入同一 Prefill Batch（或前一条请求尚未执行 `cache_req` 插树时后一条已通过 `match_req`），两者进门时拿到的 `old_handle.cached_len` 均小于 `|P|`，于是 `CacheManager.allocate_paged` 会为它们**各自新分配独立物理页**来存放相同前缀 `P` 的 KV。
   - 当 `R1` 先算完并通过 `insert_prefix` 把 `P` 与自身物理页挂入 Radix 树后，轮到 `R2` 执行 `cache_req` 调用 `L70 insert_prefix`：`_tree_walk` 发现 `P` 已存在于树中，遂返回插树前树中已有长度 `cached_len`（满足 `cached_len > old_handle.cached_len`），仅把 `[cached_len, insert_len)` 的增量后缀挂树，**不再接纳 `R2` 持有的 `[old_handle.cached_len, cached_len)` 物理页**。
   - **不释放的后果**：`[old_handle.cached_len, cached_len)` 对应的物理页既未挂载到 Radix 树中（无法被 `evict` 回收），也未归还 `free_slots`，形成**永久显存泄漏**（最终在 `CacheManager.check_integrity()` 触发 `free_pages + cache_pages != num_pages` 完整性校验失败）；因此 `L74` 必须显式执行 `self._free(page_indices[old_handle.cached_len : cached_len])` 回收（并在 `L70 -> L72` 遵循先插树后解锁旧句柄的租约顺序）。
   - *源码审读注记*：`mini-sglang@9a91cfa` 中 `cache_req(finished=False)` 在释放该段冗余页后未将 `page_table[req.table_idx, old_handle.cached_len : cached_len]` 重定向至 `new_handle` 指向的树内页，并发同前缀请求继续 Decode 时存在潜在 Use-After-Free 隐患，后续自研实现中需显式补齐页表重定向与多线程 Lock Coupling（先锁新再解旧）。
6. **请画出 `overlap_loop` 连续 3 步（t-1, t, t+1）在 CPU、`scheduler.stream`、`engine.stream` 三条时间线上的时序关系，并解释：**
   - **三线时序关系（1-step 超前重叠流水线）**：

| 轮次 | CPU 主线程 | `scheduler.stream`（辅流） | `engine.stream`（主流） |
| :--- | :--- | :--- | :--- |
| **`t-1`** | ① `_schedule(t-1)` → 切主流发射 `_forward(t-1)` + 乐观 `complete_one()`<br>② `_process_last_data(t-2)`（与 GPU 算 `t-1` 重叠） | 准备 `t-1` 增量分页与元数据 H2D | `wait_stream(sched)` → 读 `token_pool` → 前向/采样 `t-1` → 写回 `token_pool` → 异步 D2H + `record(ev_{t-1})` |
| **`t`** | ① `_schedule(t)`（**尚不知 `t-1` 是否 EOS**）→ 发射 `_forward(t)` + 乐观 `complete_one()`<br>② 趁 GPU 忙算 `t`，`ev_{t-1}.sync()` **收割 `t-1`**（回包、插树、判 EOS 并写入 `finished_reqs`） | 准备 `t` 增量分页与元数据 H2D（**不阻塞主流跑 `t-1`**） | `wait_stream(sched)` → **紧接 `t-1` 写回后**读 `token_pool` → 前向/采样 `t` → 写回 `token_pool` → 异步 D2H + `record(ev_t)` |
| **`t+1`** | ① `_schedule(t+1)`（已剔除 `t-1` 结束的请求）→ 发射 `_forward(t+1)`<br>② 趁 GPU 忙算 `t+1`，`ev_t.sync()` **收割 `t`**（凭 `finished_reqs` 跳过已释放请求，防 Double Free） | 准备 `t+1` 增量分页与元数据 H2D | `wait_stream(sched)` → 前向/采样 `t+1` → 写回 `token_pool` → 异步 D2H + `record(ev_{t+1})` |

   - **（a）拿不到 `t-1` `next_tokens_cpu` 仍能开算第 `t` 步的双面解耦**（锚点：`scheduler.py:L101-L103, L227-L233`, `engine.py:L199-L206`）：
     - **数据面（GPU 单流自闭环）**：第 `t-1` 步在 `engine.stream` 末尾执行 `L231: self.token_pool[output_mapping] = forward_output.next_tokens_gpu`；第 `t` 步在**同一条 `engine.stream`** 开头直接读取 `L229: batch.input_ids = self.token_pool[input_mapping]`。CUDA 单流严格 FIFO 保序，新采样 token 全程在 GPU 显存内接力，无需回传 CPU 再拷回 GPU。
     - **控制面（CPU 乐观推进 + 异步 D2H）**：发射第 `t-1` 步时，CPU 在 `engine.py:L199-L205` 不等 GPU 算完即调用 `req.complete_one()` 乐观推进 `cached_len/device_len`（只依赖长度加 1，不依赖 token 具体值），并异步发起 `non_blocking=True` D2H 与 `copy_done_event.record(engine.stream)`；下一拍在辅流备好第 `t` 步页表后，用纯 GPU 侧异步 `engine.stream.wait_stream(scheduler.stream)` 建依赖即可立即发射第 `t` 步。
   - **（b）第 `t-1` 步命中 EOS 时 `finished_reqs` 防 Double Free 机理**（锚点：`scheduler.py:L138-L167`）：
     - 若请求 `R` 在第 `t-1` 步恰好采样出 `<eos>`，由于轮次 `t` 调度发射时 CPU 尚未同步 `ev_{t-1}`、不知道 `R` 已结束，会乐观把 `R` 多放进第 `t` 步白跑 1 拍；
     - 随后在轮次 `t` 结尾调用 `_process_last_data(t-1)` 同步 `ev_{t-1}` 发现 `R` 命中 `<eos>`（`finished == True`），立刻从 `decode_manager` 移除、调用 `_free_req_resources(R)` 释放 `table_idx` 与 KV 资源，并将 `R` 加入 `new_finished_reqs`（覆盖更新为 `self.finished_reqs`）；
     - 到了轮次 `t+1` 调用 `_process_last_data(t)` 收割多跑的那一拍时，`R` 再次出现在 `batch.reqs` 中并判定 `finished == True`，此时 `L159: if finished and req not in self.finished_reqs:` 精准拦截跳过第二次释放，彻底杜绝 `TableManager` 行号与 `CacheManager` 物理页的 Double Free（滞后窗口严格为 1 步，下轮即被全新 `new_finished_reqs` 清空覆盖）。

---

## 4. `nano-vllm` vs `mini-sglang` 七维架构横向对照

| 对比维度 | `nano-vllm@bb823b3` | `mini-sglang@9a91cfa` | 工程权衡与对本实验 / `mini-serve` 的启示 |
| :--- | :--- | :--- | :--- |
| **KV 物理布局与页粒度** | 6D 连续池 `[2, L, num_blocks, 256, H_kv, D]`（单层 4D NHD），强约束 `block_size % 256 == 0`；遍历 `model.modules()` 隐式自增 `layer_id` 绑定零拷贝视图；经 `warmup_model` 按 `total*util - used - (peak - current)` 估算块数（`config.py:L17`, `model_runner.py:L103-L121`） | 6D 连续池 `[2, L, num_pages + 1, page_size, local_kv_heads, head_dim]`，默认 `page_size = 1`（亦支持 `> 1` 页对齐）；全局 `Context.kv_cache` 显式传 `layer_id` 读写；不跑 `warmup_model`，按 `int(memory_ratio * old_free) - model_memory` 除以单页字节数算 `num_pages`（`engine/config.py:L25`, `mha_pool.py:L28-L56`, `engine/engine.py:L55-L63, L148-L163`） | 用更小页长换零页内碎片与零前缀对齐损失，但放大页表宽度与控制面元数据开销；省去 warmup 缩短启动时间，但激活与 CUDA Graph 全靠 `1 - memory_ratio` 静态余量兜底。`mini-serve` M2 启示：在 32K 池子与 `B=20` 并发下 `block_size = 16` 平均页内碎片仅 `< 0.5%` 却将页表缩小 `16×` 且友好对接块级 DMA/PCIe，采用可配置块长（默认 `16`，对拍实验锁 `64`）+ 全局池显式传 `layer_id`。 |
| **页表存储位置与更新方式** | `seq.block_table` 为 CPU Python `list[int]`；每步 pad `-1` 后新建 `pin_memory=True` 张量经 `.cuda(non_blocking=True)` 整表 H2D（`model_runner.py:L123-L127`） | 开机在 GPU 常驻同形二维表 `page_table` 与 `token_pool`，形状 `(max_running_req + 1, align_up_32(max_seq_len))`（行宽 128B 对齐，存 token 级 raw slot）；`Req` 仅持行号 `table_idx`；每步 `_write_page_table` 仅增量异步 H2D 写入新分配页坐标，切 `out_loc` 全在 GPU 内部完成（`engine.py:L66-L73`, `scheduler/table.py:L4-L21`, `scheduler/cache.py:L119-L146`, `scheduler/scheduler.py:L210`） | 用开机静态预占一块固定二维表显存，换取彻底消灭每步 CPU 拼表与整表 H2D 拷贝（在 `page_size = 1` 行宽放大 `256×` 时几乎是刚需）。`mini-serve` 启示：采用预分配扁平数组表 + 行号句柄与增量追加更新，避免每步重建容器，并为未来异步 GPU/主机元数据同步保留“只写增量”契约。 |
| **前缀复用与淘汰数据结构** | 整块链式 `xxh64` 滚动哈希 + `dict[hash, block_id]`；释放不删哈希、逆序压入 `free_block_ids` `deque` 队尾懒驱逐，队头覆写才删旧哈希，未覆写前可复活（`block_manager.py:L30-L99`） | 压缩前缀树 `RadixPrefixCache`（变长 token 边 + 物理槽位），页对齐部分匹配触发 `split_at`（继承 `ref_count`）并刷新 `timestamp`；`lock_handle` 维护 `evictable_size` / `protected_size` 双计数器；缺页时 DFS 仅收集 `is_leaf() and ref_count == 0` 建最小堆按 LRU 淘汰，删叶后父节点变新叶级联入堆（根节点恒 `ref_count = 1`）（`radix_cache.py:L69-L175, L205-L231`） | 用树分裂与 DFS 建堆的额外 CPU 维护开销，换取 `page_size=1` 零前缀对齐浪费、拓扑级保公共父前缀与正式版 LPM 调度能力；块哈希 + 侵入式双向链表则把查表/复活/淘汰全压至 `O(1)`。`mini-serve` M3 启示：先以 C++17 链式块哈希 + 侵入式双向链表实现 `O(1)` 复活与淘汰（低复杂度、易过 ASan/TSan），同时抽离 `PrefixCache` 接口预留后续切 Radix 树扩展。 |
| **准入控制与 OOM 处理（抢占 vs 预留）** | 乐观准入（仅查当前 prompt 所需块，不预留未来输出）；Decode 跨块缺显存时 LIFO 从 `running` 队尾抢占、清空块表并 `appendleft` 回 `waiting` 队头重算（`scheduler.py:L58-L79`） | 无抢占、严格悲观保守预留：`DecodeManager.inflight_tokens` 按 `sum(remain_len) + (page_size - 1) * len(running_reqs)` 全额预留，`PrefillAdder` 叠加新请求完整 `output_len` 并在 `lock(handle)` 前后做两次容量判断（缩水超限即 `unlock` 回滚），在途 Decode 缺页直接 `assert` 失败（`prefill.py:L39-L63`, `decode.py:L27-L30`, `cache.py:L110`） | 保守预留换来零抢占、零重算浪费与稳定尾延迟，但受用户虚标 `max_tokens` 拖累**反而会拉低实时显存利用率与最大并发度**；乐观准入 + 抢占在常态下显存利用率更高，但过载时会引爆抢占重算与尾延迟劣化（W1-6 Load B 实证）。`mini-serve` M4 启示：调度器将准入策略抽离为可切换配置（乐观+LIFO 抢占 vs 保守预留），便于压测对比两条吞吐/P99 曲线。 |
| **Chunked Prefill 实现方式** | 仅允许 `waiting` 队首第 1 条请求切块防队头死锁，首次即分配全长物理块，中间段停在 `waiting` 且 `postprocess` 跳过采样；与 Prefix Cache 统一由 `num_cached_tokens > 0` 触发 `block_tables` 回看（`scheduler.py:L35-L52`, `model_runner.py:L162`） | 按 `token_budget` 顺序填满，不限队首，最后撞上预算上限的请求切为 `ChunkedReq`（`can_decode=False`、禁 `append_host`、`write_mapping` 列填 `-1` 防污染 `token_pool`）挂回 `pending_req.chunked_req` 并重插 `pending_list` 队头；首次仅记全长预留账，物理 KV 页与 `token_pool` 均按 chunk 按需增量分配，末片转回普通 `Req` 才进 Decode 与插树；单步仍纯 Prefill 不与 Decode 混跑（`prefill.py:L23-L151`, `scheduler.py:L148-L149, L232, L265`） | 按需增量分页避免长 Prompt 首片即占死全长物理块、提高显存周转率，任意尾请求切块最大化吃满每步 `token_budget`；但两教学版均未与 Decode 混跑（无法借 Prefill 摊薄 Decode 权重带宽）。`mini-serve` 启示：统一以 `token_budget` 驱动每步待算长度 `extend_len` 与按需分页，后续可无痛演进至 Prefill/Decode 混跑。 |
| **执行流水线（同步 vs Overlap）** | 纯 Prefill 或纯 Decode 单流同步步进，`model_runner.run()` 结尾 `sampler().tolist()` 强阻塞 CPU-GPU 同步，CPU 调度与后处理形成 GPU 气泡（`llm_engine.py:L49-L55`, `model_runner.py:L214-L220`） | 双 CUDA Stream（`scheduler.stream` 备页表/元数据、`engine.stream` 跑前向/采样）1-step 超前 Overlap；`wait_stream` 异步建跨流依赖，GPU `token_pool` 单流 FIFO 自闭环喂数，CPU 乐观 `complete_one()` + 异步 D2H，趁 GPU 算第 `t` 步收割第 `t-1` 步，并用 `finished_reqs` 兜底 EOS 多跑 1 步导致的 Double Free（`scheduler.py:L83-L106, L138-L167, L227-L233`, `engine.py:L191-L206`） | 用“EOS 多跑 1 步极小算力 + 双流同步/防 Double Free 状态机复杂度”，换取将整段 CPU 调度、后处理与 IPC 延迟藏进 GPU 执行时间、消灭轻载/小模型气泡。`mini-serve` 启示：M1 纯 CPU 阶段坚持同步 3 步闭环确保确定性对拍，M4 异步压测阶段再解耦控制面与 `MockLatencyBackend` 验证 Overlap 收益。 |
| **Padding / 无效槽位安全策略** | CUDA Graph 侧将 padding 槽 `slot_mapping.fill_(-1)`，Triton `store_kvcache_kernel` 内判断 `if slot == -1: return` 跳过写入（`model_runner.py:L206`, `attention.py:L23`） | KV 池多申 1 页安全哑页（`num_pages + 1`，起点槽位号 `num_tokens`），`page_table` 多留第 `max_running_req` 行专供 `dummy_req` 并整行填死 `num_tokens`；CUDA Graph 重放时假人照常读写落入垃圾桶哑页、零越界不污染真请求，采样前在 GPU 侧切片 `logits[:batch.size]` 丢弃假人输出（`engine.py:L59, L88-L98, L202`） | 用极小固定显存代价（`+1` 页，如 `Qwen2.5-7B` `page_size=1` 仅 `56 KiB`、`page_size=64` 仅 `3.5 MiB`），换取全链路 Attention / `store_cache` Kernel 零条件分支与实现极简；对比 `nano-vllm` 零额外显存但每个写入 kernel 均需防御 `-1`。`mini-serve` 启示：M2 物理块池可预留 1 个哨兵哑页/哑槽，简化批处理越界防护。 |

---

## 5. 提炼给 W2-2 `mini-serve`（C++17）的最小工业抽象

> 目标：指导 W2-2 M1（纯 CPU 多请求 + 双后端 `Llama2CBackend` / `MockLatencyBackend`），并为 M2（Paged KV Pool）、M3（Prefix Cache）与 M4（抢占与压测）预留无痛演进接口。

1. **请求状态机与长度不变量**（对比 `Sequence` vs `Req`）：
   - `nano-vllm` 启示：`Sequence` 本质是“数据与控制分离”的 PCB 式状态载体（非 OOP 基类），自身只暴露只读派生属性，避免与 `Scheduler`/`BlockManager` 循环依赖；但其 `num_cached_tokens` 裸露为 public 被两处交叉修改，C++17 `mini-serve` 应保留轻量请求描述符定位，同时将状态迁移收口为带 `assert` 不变量校验的成员方法（避免清表忘清计数等失同步 Bug）。
   - `mini-sglang` `Req` 对照与最终字段定稿：`Req` 用三指针（`cached_len` / `device_len` / `max_device_len`）配严格断言 `0 <= cached_len < device_len <= max_device_len` 从类型不变量层面兜住“至少留 1 token 算 logits”，且剥离物理页表仅持 `table_idx` 句柄。**M1 C++17 `Request` 定稿**：保留轻量结构体字段（`uint64_t req_id`、`RequestStatus status`、`std::vector<int32_t> token_ids`、`size_t prompt_len`、`size_t cached_len`、`size_t max_new_tokens`、`SamplingParams sampling`、`int32_t slot_id`），并将长度推进、追加采样 token、抢占清空与终态切换统一收口为带 `assert` 校验的成员方法（`advance_cached(n)`、`append_token(tok)`、`reset_for_preempt()`），禁止外部散乱修改计数器。
2. **调度器与计算后端解耦边界（`ComputeBackend` 接口：`prefill` / `decode_step`）**：
   - 对齐 `nano-vllm::ModelRunner` 与 `mini-sglang::Engine` 的职责切割：`Scheduler` 仅负责队列管理、准入与批次组装，不感知模型权重、前向算子或硬件耗时模型。
   - **M1 `ComputeBackend` 最小虚接口定稿**：
     - `virtual int32_t prefill(Request& req) = 0;`（计算请求待处理 Prompt 区间，更新后端侧该 `req_id` 的 KV 状态并返回首个采样 token）；
     - `virtual std::vector<int32_t> decode_step(std::vector<Request*>& batch) = 0;`（对本批活跃请求各推进 1 步 Decode 并返回与输入同序的下一 token 列表）；
     - `virtual void release_request(uint64_t req_id) = 0;`（请求结束或被抢占时回收后端侧独占状态）。
   - **双后端实现**：`Llama2CBackend`（封装 `llama2.c` TinyStories 15M/42M 权重与按 `req_id` 隔离的 KV 缓冲，温度 `0` 下与原版 `run.c` 逐 token 确定性对拍）与 `MockLatencyBackend`（按可配置延迟模型与确定性 token 序列模拟前向，支撑 M4 高并发调度、抢占混沌压测及 `TSan` 并发验证）。
3. **KV 池与前缀索引抽象边界（为 M2/M3 预留）**：
   - `nano-vllm` 源码 Review 启示：`can_allocate` 与 `allocate` 分离时只传回 `num_cached_blocks` 导致二次 `xxh64` 与哈希表查找，`mini-serve` M3 前缀匹配可直接返回命中 `block_id` 列表消除重复开销；且 `free_block_ids` 复活移除在 Python `deque.remove` 为 `O(N)`，C++17 侧可用双向链表 + 哈希/句柄表做到 `O(1)` 复活与回收。
   - `mini-sglang` `BaseKVCachePool` / `BasePrefixCache` 对照与接口定稿：采纳 `mini-sglang` 将“物理存储池”与“前缀索引策略”正交拆分的分层思路——
     - **物理存储层（`KVCachePool` · M2）**：统一连续内存池 + 可配置 `block_size`（默认 `16`，实验对拍支持 `64`）+ 显式 `layer_id` 读写 + `+1` 哨兵哑块。
     - **前缀索引层（`PrefixCache` · M3）**：定义 `match_prefix(span<const int32_t>) -> MatchResult`（一次返回句柄与命中 `block_id` 列表）、`lock(handle)` / `unlock(handle)`（并发场景采用先锁新再解旧的 Lock Coupling）、`insert_prefix(...)`（显式回收并发重复页并重定向页表）与 `evict(num_blocks)`；M3 优先实现“链式块哈希 + 侵入式双向链表 `O(1)` 复活/淘汰”，借该抽象层保留后续切换 Radix 树的无痛扩展位。
4. **M1 明确裁剪范围（先不做的内容与理由）**：
   - **不做 GPU / CUDA 与 CUDA Graph**：M1 聚焦纯 CPU C++17，先跑通多请求调度主循环、`Llama2CBackend` 温度 0 逐 token 确定性对拍与 GitHub Actions 双 Job（`ASan+UBSan` 与 `TSan` 互斥隔离）。
   - **不做 PagedAttention 物理块池与 Prefix Cache（留待 M2/M3）**：M1 由 `Llama2CBackend` 按 `req_id` 维护独立 KV 槽位即可，避免在后端对拍前叠加页表与引用计数变量。
   - **不做 1-step Overlap Scheduling、Chunked Prefill 与抢占（留待 M4）**：先以同步单循环（`schedule -> prefill/decode_step -> postprocess`）锁死行为确定性；待 M2/M3 引入硬容量池后再在 M4 叠加可切换抢占/预留策略与高并发混沌压测。

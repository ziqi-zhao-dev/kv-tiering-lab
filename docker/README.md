# Parameterized Container Environment (`docker/`)

This directory provides parameterized Docker Compose v2 definitions for reproducible LLM inference benchmarking and hardware profiling across local (`cu130`) and cloud (`cu130` / `cu128`) GPU hosts.

## 1. Key Container Parameters (Engineering Rationale)

| Parameter | Purpose |
| :--- | :--- |
| `ipc: host` | Shares host `/dev/shm` IPC namespace; prevents PyTorch / NCCL / CUDA IPC crashes caused by Docker's default 64 MB `/dev/shm` limit. Mandatory for multi-process KV sharing and PD disaggregation. |
| `ulimits.memlock: -1` | Removes Linux `RLIMIT_MEMLOCK` cap so CUDA pinned host memory (`cudaHostAlloc`) and RDMA/Mooncake/NIXL DMA buffers can be locked in physical RAM. |
| `deploy.resources.reservations.devices` | Modern Docker Compose v2 NVIDIA GPU passthrough (`driver: nvidia`, `capabilities: [gpu]`), replacing legacy `runtime: nvidia`. |
| `security_opt: [seccomp:unconfined]` | Required when benchmarking `io_uring` (e.g., Mooncake `UringFile` SSD offloading in W6/W12/Project C), as Docker's default seccomp profile blocks `io_uring_setup`. |
| `cap_add: [SYS_ADMIN]` | Required on the `diag` profiling container for Nsight Compute (`ncu`) GPU Performance Counter access (used strictly on offline single-operator microbenchmarks with `-k` kernel filtering). |
| `--kv-cache-memory-bytes` | Deterministic byte-level KV pool cap for vLLM V1 (overrides `--gpu-memory-utilization`), enabling exact equal-token pool comparison (`32,768 tokens`) against SGLang `--max-total-tokens`. |

## 2. Dual-Track CUDA Compatibility (`cu130` Local vs `cu128` Cloud)

1. **Check host driver first** (`nvidia-smi`):
   - **Driver >= 580** (local Ubuntu host `580.178.04`): use the default `cu130` image tags (`vllm/vllm-openai:v0.34.0`, `lmsysorg/sglang:*-cu130`), and explicitly install `mooncake-transfer-engine-cuda13` / `nixl-cu13` when adding transfer libraries.
   - **Driver 550–575** (older cloud VM nodes): override `VLLM_IMAGE` / `SGLANG_IMAGE` in `docker/.env` with matching verified `-cu128` tags.
2. **Same-ABI IPC Rule**: Never mix `cu130` and `cu128` containers within the same cross-process CUDA IPC / KV sharing experiment.

## 3. Usage

```bash
cd docker
cp .env.example .env
# Edit .env as needed (never commit .env)

# Validate merged compose configuration before launching
docker compose --profile vllm config

# Start vLLM V1 with pinned 32,768-token KV cache pool
docker compose --profile vllm up -d
docker logs -f kvlab-vllm

# Stop and remove container
docker compose --profile vllm down
```

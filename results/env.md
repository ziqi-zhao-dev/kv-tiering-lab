# Environment & Container Baseline (Stage 1)

- **Recorded Date**: 2026-11-22 (verified W0-2 smoke test)
- **Host Machine**: Ubuntu 24.04.1 LTS (i7-12700K, 64 GB DDR5, RTX 4060 Ti 16 GB)
- **Status**: Smoke test PASSED

---

## 1. Host Hardware & Driver Baseline

```text
Kernel:  Linux 7.0.0-43-generic #43~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC x86_64 GNU/Linux
Driver:  NVIDIA-SMI 580.178.04 | Driver Version: 580.178.04 | CUDA Version: 13.0
GPU:     NVIDIA GeForce RTX 4060 Ti 16 GB (Ada Lovelace, Architecture 8.9, 16380 MiB VRAM, TDP 165W)
Docker:  Docker version 29.1.3, build 29.1.3-0ubuntu3~24.04.2
Toolkit: nvidia-container-cli NVRM 580.178.04 / CUDA 13.0 (PCI Bus 00000000:01:00.0)
```

---

## 2. Pinned Container Image Baseline (Immutable for Stage 1)

> **Compatibility Track**: Host driver `580.178.04` natively supports CUDA 13.0 (`cu130`). Stage 1 locks official `cu130` images by digest and does not upgrade mid-stage.

- **vLLM Image Tag**: `vllm/vllm-openai:v0.34.0`
- **Image ID / Digest**: `20fdb089454a` / `sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1`
- **Container PyTorch**: `2.14.0+cu130`
- **Container CUDA Runtime**: `13.0`
- **SGLang Image Tag**: `[TBD in W2-3: lmsysorg/sglang:*-cu130]`

---

## 3. W0-2 Smoke Test Evidence

### 3.1 Launch Command

```bash
docker run -d --name vllm-smoke \
    --gpus all \
    -v ~/.cache/huggingface:/root/.cache/huggingface \
    -p 8000:8000 \
    --ipc=host \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    vllm/vllm-openai:v0.34.0 \
    --model Qwen/Qwen2.5-7B-Instruct-AWQ \
    --gpu-memory-utilization 0.7 \
    --max-model-len 4096
```

### 3.2 Key Engine Startup Logs

```text
quantization=awq_marlin
(EngineCore pid=100) INFO 11-23 02:31:17 [gpu_worker.py:1175] Free memory on device (15.19/15.54 GiB) on startup. Desired GPU memory utilization is (0.7, 10.88 GiB). Actual usage is 5.53 GiB for consumed memory (weights + non-torch), 1.03 GiB for peak activation, and 0.5 GiB for CUDAGraph memory. Replace gpu_memory_utilization config with `--kv-cache-memory=3937304269` (3.67 GiB) to fit into requested memory, or `--kv-cache-memory=8564290048` (7.98 GiB) to fully utilize gpu memory. Current kv cache memory in use is 4.31 GiB.
(EngineCore pid=100) INFO 11-23 02:31:20 [extensible_kv_cache.py:693] Memory after warmup: 9.08 GiB free, 0.05 GiB committed to the KV cache, 1.03 GiB kept for transient activations (1.03 GiB allocated at peak, 0.64 GiB of torch reservation growth); 1104 KV cache blocks (3.77 GiB) fit within the requested 10.88 GiB. Torch may reserve up to 10.52 GiB.
(EngineCore pid=100) INFO 11-23 02:31:20 [kv_cache_utils.py:1168] GPU KV cache size: 70,656 tokens, Maximum concurrency for 4,096 tokens per request: 17.25x
(EngineCore pid=100) INFO 11-23 02:31:20 [extensible_kv_cache.py:536] Extended KV cache to 1104 blocks (3.77 GiB).
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

### 3.3 Single-Request Completion Verification (`curl`)

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
        "prompt": "Sanity check: Explain Roofline model in one sentence.",
        "max_tokens": 50,
        "temperature": 0
    }'
```

**Raw Response**:

```json
{
    "id": "cmpl-89f83d6ca76e5817",
    "object": "text_completion",
    "created": 1795401665,
    "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "choices": [
        {
            "index": 0,
            "text": " The Roofline model is a performance analysis tool that illustrates the relationship between an application's computational intensity and its memory bandwidth, showing the maximum achievable performance on a given architecture.",
            "logprobs": null,
            "finish_reason": "stop",
            "stop_reason": 151643
        }
    ],
    "system_fingerprint": "vllm-0.34.0-4aeb7f80",
    "usage": {
        "prompt_tokens": 12,
        "total_tokens": 47,
        "completion_tokens": 35
    }
}
```

---

## 4. Verification Checklist

- [x] GPU passthrough verified (`--gpus all`, `awq_marlin` / `MarlinLinearKernel` active)
- [x] Offline weight loading verified (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`)
- [x] OpenAI-compatible API returned valid completion
- [x] Immutable image tag & digest locked for Stage 1

---

## 5. Setup & Troubleshooting Notes

1. **Image Mirror & Tag Normalization**: When pulling large images via a public mirror, re-tag back to the canonical tag immediately so Compose files remain portable:
   ```bash
   docker pull docker.m.daocloud.io/vllm/vllm-openai:v0.34.0
   docker tag docker.m.daocloud.io/vllm/vllm-openai:v0.34.0 vllm/vllm-openai:v0.34.0
   ```
2. **Native GPU Passthrough**: Modern Docker + NVIDIA Container Toolkit uses `--gpus all` (or Compose `deploy.resources.reservations.devices`), without legacy `--runtime nvidia`.
3. **Offline Weight Loading**: vLLM queries Hugging Face Hub metadata by default even when weights are cached locally; inject `-e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1` to force strictly local snapshot loading.

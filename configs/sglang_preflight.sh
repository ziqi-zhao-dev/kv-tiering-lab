#!/usr/bin/env bash
# ==============================================================================
# kv-tiering-lab: W2-3 / W2-4 SGLang Locked-Image Preflight & Anchor Extractor
#
# Run on home Ubuntu host (non-working hours) BEFORE launching W2-3 benchmarks
# or writing W2-4 docs/sglang-map.md.
#
# What it verifies automatically:
#   1. Immutable Docker Image ID & RepoDigests + container sglang/torch/CUDA/
#      FlashInfer/nvcc/nsys versions (ready to paste into results/env.md).
#   2. `python3 -m sglang.launch_server --help` filtered for all W2-W4 CLI flags
#      (clears [未核实] flags, including SGLang v1.0 strict conflict rules).
#   3. Locked container `sglang/srt/` Python file tree & exact `path:line`
#      anchors for W2-4 (`docs/sglang-map.md`) and W3-2 (`docs/sglang-kv.md`).
#
# Usage:
#   ./configs/sglang_preflight.sh <locked_sglang_image> [output_dir]
# Example:
#   ./configs/sglang_preflight.sh lmsysorg/sglang:v1.0.0-cu130 /tmp/sglang-preflight
# ==============================================================================
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <locked_sglang_image> [output_dir]" >&2
    echo "Example: $0 lmsysorg/sglang:v1.0.0-cu130 /tmp/sglang-preflight" >&2
    exit 1
fi

IMAGE="$1"
OUT_DIR="${2:-/tmp/sglang-preflight}"
mkdir -p "${OUT_DIR}"

echo "=== [1/3] Docker Image Digest & Container Toolchain Versions ==="
{
    echo "IMAGE=${IMAGE}"
    echo "TIMESTAMP_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    docker inspect --format='ImageID={{.Id}}
RepoDigests={{.RepoDigests}}' "${IMAGE}"
    docker run --rm --gpus all "${IMAGE}" bash -lc '
        python3 -c "import torch, sglang; print(\"sglang:\", getattr(sglang, \"__version__\", \"unknown\"), \"torch:\", torch.__version__, \"cuda:\", torch.version.cuda)"
        python3 -c "import flashinfer; print(\"flashinfer:\", getattr(flashinfer, \"__version__\", \"unknown\"))" 2>&1 || echo "flashinfer: not_installed"
        for tool in nvcc nsys ncu; do
            p="$(command -v "${tool}" 2>/dev/null || true)"
            echo "tool_${tool}=${p:-MISSING}"
        done
        nsys --version 2>&1 || true
    '
} | tee "${OUT_DIR}/env_versions.txt"

echo
echo "=== [2/3] SGLang launch_server --help CLI Flag Audit ==="
docker run --rm "${IMAGE}" python3 -m sglang.launch_server --help > "${OUT_DIR}/launch_server_help.txt"
grep -nE "model-path|served-model-name|host|port|quantization|max-total-tokens|mem-fraction-static|context-length|page-size|attention-backend|chunked-prefill-size|disable-radix-cache|disable-cuda-graph|cuda-graph-max-bs|disable-overlap-schedule|enable-metrics|enable-cache-report|nvtx|admin-api-key" \
    "${OUT_DIR}/launch_server_help.txt" | tee "${OUT_DIR}/verified_flags.txt" || true

echo
echo "=== [3/3] SGLang Locked Source Tree & Symbol Anchors (W2-4 / W3-2) ==="
docker run --rm "${IMAGE}" bash -lc '
    SGL_ROOT=$(python3 -c "import sglang, pathlib; print(pathlib.Path(sglang.__file__).parent)")
    echo "SGL_ROOT=${SGL_ROOT}"
    echo "--- SRT FILE TREE (maxdepth 3) ---"
    find "${SGL_ROOT}/srt" -maxdepth 3 -name "*.py" | sort
' > "${OUT_DIR}/srt_file_tree.txt"

docker run --rm "${IMAGE}" bash -lc '
    SGL_ROOT=$(python3 -c "import sglang, pathlib; print(pathlib.Path(sglang.__file__).parent)")
    grep -rnE "class (TokenizerManager|Scheduler|DetokenizerManager|TpModelWorker|TpModelWorkerClient|ModelRunner|CudaGraphRunner|ReqToTokenPool|MHATokenToKVPool|TokenToKVPoolAllocator|PagedTokenToKVPoolAllocator|RadixCache|UnifiedRadixCache|ScheduleBatch|PrefillAdder|ForwardBatch)|def (_launch_subprocesses|get_zmq_socket|event_loop_normal|event_loop_overlap|match_prefix|cache_unfinished_req|cache_finished_req|retract_decode|check_decode_mem|resolve_future_token_ids)" \
        "${SGL_ROOT}/srt"
' > "${OUT_DIR}/srt_symbol_anchors.txt" || true

echo "Saved preflight artifacts under ${OUT_DIR}:"
ls -lh "${OUT_DIR}"
echo
echo "Next step: review ${OUT_DIR}/verified_flags.txt, pin tag+digest in results/env.md,"
echo "then run ./configs/run_sglang_baseline.sh --image ${IMAGE} --corpus data/raw/<annual_report>.txt"

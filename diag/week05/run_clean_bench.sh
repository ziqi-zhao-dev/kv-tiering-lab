#!/usr/bin/env bash
# ==============================================================================
# kv-tiering-lab: W5-DIAG Track 1 Pure No-nsys CUDA Graph & Overlap Runner
#
# Runs unbiased client-side streaming benchmarks (B=1 and B=4, 3 runs x 3
# synchronized waves each, seed=42, --disable-radix-cache) across four
# controlled SGLang v1.0.0 configurations without nsys observer overhead:
#   1) cg_off                   : --disable-prefill-cuda-graph --disable-decode-cuda-graph
#   2) cg_decode_on             : --disable-prefill-cuda-graph (Decode full CUDA Graph bs=[1,2,4,8])
#   3) cg_full_on               : SGLang v1.0.0 default (Prefill breakable + Decode full CUDA Graph)
#   4) cg_decode_on_overlap_off : --disable-prefill-cuda-graph --disable-overlap-schedule
#
# Usage:
#   ./diag/week05/run_clean_bench.sh --corpus /path/to/nvda_10k_public.txt
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:v1.0.0-cu130}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${HOME}/.cache/huggingface}"
PORT="${SGLANG_PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-kvlab-sglang-w5-clean}"
CORPUS=""
OUT_DIR="diag/week05/clean_bench"
PROMPT_TOKENS=256
MAX_TOKENS=128
RUNS=3
WAVES_PER_RUN=3
SEED=42
READY_TIMEOUT_SEC=360
CONFIGS="cg_off cg_decode_on cg_decode_on_overlap_off cg_full_on"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --image) IMAGE="$2"; shift 2 ;;
        --corpus) CORPUS="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --prompt-tokens) PROMPT_TOKENS="$2"; shift 2 ;;
        --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
        --runs) RUNS="$2"; shift 2 ;;
        --waves-per-run) WAVES_PER_RUN="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --configs) CONFIGS="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "${CORPUS}" || ! -f "${CORPUS}" ]]; then
    echo "Error: --corpus <path_to_public_annual_report.txt> is required." >&2
    exit 1
fi

mkdir -p "${OUT_DIR}" /tmp/kvlab_sglang_cache /tmp/kvlab_flashinfer_cache
TMP_STAGE="$(mktemp -d /tmp/kvlab_w5_clean.XXXXXX)"
cleanup() {
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    rm -rf "${TMP_STAGE}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

BASE_URL="http://127.0.0.1:${PORT}"

wait_for_server() {
    local start_ts elapsed
    start_ts="$(date +%s)"
    while true; do
        if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
            echo "[w5-clean] ERROR: container exited early! Last 60 lines:" >&2
            docker logs --tail 60 "${CONTAINER_NAME}" >&2 || true
            return 1
        fi
        if curl -fsS --max-time 3 "${BASE_URL}/v1/models" >/dev/null 2>&1 && \
           docker logs "${CONTAINER_NAME}" 2>&1 | grep -q "The server is fired up"; then
            echo "[w5-clean] Server ready in $(( $(date +%s) - start_ts ))s."
            return 0
        fi
        elapsed=$(( $(date +%s) - start_ts ))
        if (( elapsed >= READY_TIMEOUT_SEC )); then
            echo "[w5-clean] ERROR: startup timeout (${READY_TIMEOUT_SEC}s)." >&2
            docker logs --tail 60 "${CONTAINER_NAME}" >&2 || true
            return 1
        fi
        sleep 2
    done
}

run_one_config() {
    local label="$1"
    shift
    local extra_args=("$@")

    echo
    echo "======================================================================"
    echo "[w5-clean] Config=${label} | Extra=${extra_args[*]:-<default>}"
    echo "======================================================================"

    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

    docker run -d --name "${CONTAINER_NAME}" \
        --gpus all \
        --ipc=host \
        --ulimit memlock=-1:-1 \
        --ulimit stack=67108864:67108864 \
        -p "${PORT}:${PORT}" \
        -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
        -v /tmp/kvlab_sglang_cache:/root/.cache/sglang \
        -v /tmp/kvlab_flashinfer_cache:/root/.cache/flashinfer \
        -e HF_HUB_OFFLINE=1 \
        -e TRANSFORMERS_OFFLINE=1 \
        "${IMAGE}" \
        python3 -m sglang.launch_server \
            --model-path "${MODEL_ID}" \
            --served-model-name "${MODEL_ID}" \
            --host 0.0.0.0 \
            --port "${PORT}" \
            --quantization awq_marlin \
            --context-length 4096 \
            --max-total-tokens 32768 \
            --mem-fraction-static 0.75 \
            --disable-radix-cache \
            "${extra_args[@]}" >/dev/null

    wait_for_server

    python3 "${SCRIPT_DIR}/bench_cuda_graph_clean.py" \
        --label "${label}" \
        --base-url "${BASE_URL}" \
        --model "${MODEL_ID}" \
        --corpus "${CORPUS}" \
        --batch-sizes 1 4 \
        --prompt-tokens "${PROMPT_TOKENS}" \
        --max-tokens "${MAX_TOKENS}" \
        --warmup-waves 1 \
        --runs "${RUNS}" \
        --waves-per-run "${WAVES_PER_RUN}" \
        --seed "${SEED}" \
        --output "${TMP_STAGE}/${label}.json"

    docker logs "${CONTAINER_NAME}" 2>&1 | grep -E "Capture target|Engine startup timings|max_total_num_tokens|Using awq_marlin|attention_backend" \
        > "${TMP_STAGE}/${label}_startup.txt" || true

    cp "${TMP_STAGE}/${label}.json" "${OUT_DIR}/${label}.json"
    cp "${TMP_STAGE}/${label}_startup.txt" "${OUT_DIR}/${label}_startup.txt"

    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
}

for cfg in ${CONFIGS}; do
    case "${cfg}" in
        cg_off)
            run_one_config "cg_off" --disable-prefill-cuda-graph --disable-decode-cuda-graph
            ;;
        cg_decode_on)
            run_one_config "cg_decode_on" --disable-prefill-cuda-graph --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8
            ;;
        cg_decode_on_overlap_off)
            run_one_config "cg_decode_on_overlap_off" --disable-prefill-cuda-graph --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8 --disable-overlap-schedule
            ;;
        cg_full_on)
            run_one_config "cg_full_on" --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8
            ;;
        *)
            echo "Unknown config: ${cfg}" >&2
            exit 1
            ;;
    esac
done

echo
echo "[w5-clean] All clean benchmark runs completed cleanly under ${OUT_DIR}/."

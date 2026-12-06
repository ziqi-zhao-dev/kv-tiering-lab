#!/usr/bin/env bash
# ==============================================================================
# kv-tiering-lab: W2-3 / W3-3 SGLang Cold-Start 3-Run Baseline Runner
#
# Run on home Ubuntu host (non-working hours) from kv-tiering-lab/ repo root.
# Strictly enforces Stage-1 experimental rigor:
#   - Equal-token KV pool cap (--max-total-tokens 32768) matching vLLM V1
#   - Full container restart before EVERY run (cold RadixCache + clean counters)
#   - Complete artifact capture per run: requests.jsonl, metrics.prom,
#     server.log, env.txt, summary.json -> aggregate.json
#   - Automatic side-by-side Markdown comparison against W1 vLLM V1 baselines
#
# Usage:
#   ./configs/run_sglang_baseline.sh \
#       --image lmsysorg/sglang:v1.0.0-cu130 \
#       --corpus data/raw/public_annual_report.txt
#
# W3-3 RadixCache OFF ablation reuse example:
#   ./configs/run_sglang_baseline.sh \
#       --image lmsysorg/sglang:v1.0.0-cu130 \
#       --corpus data/raw/public_annual_report.txt \
#       --workloads "B" \
#       --out-root results/week03/radix-off \
#       --extra-args "--disable-radix-cache"
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

# Defaults aligned with Stage-1 locked baseline (STATUS.md & results/env.md)
IMAGE="${SGLANG_IMAGE:-}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${HOME}/.cache/huggingface}"
PORT="${SGLANG_PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-kvlab-sglang-bench}"
QUANTIZATION="${SGLANG_QUANTIZATION:-awq_marlin}"
CONTEXT_LEN="${SGLANG_CONTEXT_LENGTH:-4096}"
MAX_TOTAL_TOKENS="${SGLANG_MAX_TOTAL_TOKENS:-32768}"
MEM_FRACTION="${SGLANG_MEM_FRACTION_STATIC:-0.75}"
WORKLOADS="A B"
RUNS=3
SEED=42
CORPUS=""
CHARS_PER_TOKEN="3.8"
OUT_ROOT="results/week02/sglang-baseline"
EXTRA_ARGS=""
READY_TIMEOUT_SEC=300
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: ./configs/run_sglang_baseline.sh --image <tag> --corpus <txt_path> [options]

Required:
  --image <tag>             Pinned SGLang cu130 image tag (e.g. lmsysorg/sglang:v1.0.0-cu130)
  --corpus <path>           Public annual report .txt path (or directory)

Options:
  --workloads "<list>"      Space-separated workloads to run (default: "A B")
  --runs <N>                Number of cold-start runs per workload (default: 3)
  --seed <int>              Fixed loadgen seed (default: 42)
  --chars-per-token <f>     Approx chars/token (English ~3.8, Chinese ~1.4; default: 3.8)
  --out-root <dir>          Output directory root (default: results/week02/sglang-baseline)
  --quantization <q>        Quantization arg (default: awq_marlin; pass "" to omit)
  --mem-fraction <f>        --mem-fraction-static value (default: 0.75)
  --max-total-tokens <n>    KV pool token cap (default: 32768)
  --context-length <n>      Max model context length (default: 4096)
  --port <p>                Host/container port (default: 8000)
  --extra-args "<flags>"    Extra flags appended to sglang.launch_server (e.g. "--disable-radix-cache")
  --ready-timeout <sec>     Seconds to wait for server startup (default: 300)
  --dry-run                 Print resolved commands without launching Docker
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --image) IMAGE="$2"; shift 2 ;;
        --corpus) CORPUS="$2"; shift 2 ;;
        --workloads) WORKLOADS="$2"; shift 2 ;;
        --runs) RUNS="$2"; shift 2 ;;
        --seed) SEED="$2"; shift 2 ;;
        --chars-per-token) CHARS_PER_TOKEN="$2"; shift 2 ;;
        --out-root) OUT_ROOT="$2"; shift 2 ;;
        --quantization) QUANTIZATION="$2"; shift 2 ;;
        --mem-fraction) MEM_FRACTION="$2"; shift 2 ;;
        --max-total-tokens) MAX_TOTAL_TOKENS="$2"; shift 2 ;;
        --context-length) CONTEXT_LEN="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --extra-args) EXTRA_ARGS="$2"; shift 2 ;;
        --ready-timeout) READY_TIMEOUT_SEC="$2"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ -z "${IMAGE}" ]]; then
    echo "Error: --image is required (lock a specific v*-cu130 tag; do not use latest)." >&2
    exit 1
fi
if [[ "${DRY_RUN}" -eq 0 && -z "${CORPUS}" ]]; then
    echo "Error: --corpus pointing to a public annual report .txt is required." >&2
    exit 1
fi
if [[ "${DRY_RUN}" -eq 0 && ! -e "${CORPUS}" ]]; then
    echo "Error: corpus path does not exist: ${CORPUS}" >&2
    exit 1
fi

BASE_URL="http://localhost:${PORT}"
SCRAPER_PID=""; TMP_PROM=""

cleanup_all() {
    if [[ -n "${SCRAPER_PID}" ]] && kill -0 "${SCRAPER_PID}" 2>/dev/null; then
        kill -TERM "${SCRAPER_PID}" 2>/dev/null || true
        wait "${SCRAPER_PID}" 2>/dev/null || true
    fi; [[ -n "${TMP_PROM}" ]] && rm -f "${TMP_PROM}" 2>/dev/null || true
}
trap cleanup_all EXIT

build_sglang_cmd() {
    SGLANG_CMD=(
        python3 -m sglang.launch_server
        --model-path "${MODEL_ID}"
        --served-model-name "${MODEL_ID}"
        --host 0.0.0.0
        --port "${PORT}"
        --context-length "${CONTEXT_LEN}"
        --max-total-tokens "${MAX_TOTAL_TOKENS}"
        --mem-fraction-static "${MEM_FRACTION}"
        --enable-metrics
        --enable-cache-report
    )
    if [[ -n "${QUANTIZATION}" ]]; then
        SGLANG_CMD+=(--quantization "${QUANTIZATION}")
    fi
    if [[ -n "${EXTRA_ARGS}" ]]; then
        # Intentionally split extra CLI flags on whitespace
        # shellcheck disable=SC2206
        local extra_arr=(${EXTRA_ARGS})
        SGLANG_CMD+=("${extra_arr[@]}")
    fi
}

wait_for_server() {
    local start_ts now_ts elapsed
    start_ts="$(date +%s)"
    echo "[runner] Waiting for SGLang at ${BASE_URL}/v1/models (timeout ${READY_TIMEOUT_SEC}s)..."
    while true; do
        if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
            echo "[runner] ERROR: Container ${CONTAINER_NAME} exited prematurely! Last 80 log lines:" >&2
            docker logs --tail 80 "${CONTAINER_NAME}" >&2 || true
            return 1
        fi
        if curl -fsS --max-time 3 "${BASE_URL}/v1/models" >/dev/null 2>&1 && docker logs "${CONTAINER_NAME}" 2>&1 | grep -q "The server is fired up"; then
            echo "[runner] Server ready in $(( $(date +%s) - start_ts ))s."
            return 0
        fi
        now_ts="$(date +%s)"
        elapsed=$(( now_ts - start_ts ))
        if (( elapsed >= READY_TIMEOUT_SEC )); then
            echo "[runner] ERROR: Timed out after ${READY_TIMEOUT_SEC}s waiting for SGLang. Last 80 log lines:" >&2
            docker logs --tail 80 "${CONTAINER_NAME}" >&2 || true
            return 1
        fi
        sleep 2
    done
}

build_sglang_cmd

echo "=== SGLang Cold-Start Benchmark Plan ==="
echo "  IMAGE            : ${IMAGE}"
echo "  MODEL_ID         : ${MODEL_ID}"
echo "  MAX_TOTAL_TOKENS : ${MAX_TOTAL_TOKENS}"
echo "  WORKLOADS        : ${WORKLOADS} (x${RUNS} cold-start runs each, seed=${SEED})"
echo "  CORPUS           : ${CORPUS:-<dry-run>}"
echo "  OUT_ROOT         : ${OUT_ROOT}"
echo "  LAUNCH_CMD       : ${SGLANG_CMD[*]}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
    echo "[runner] Dry-run mode enabled; exiting without launching containers."
    exit 0
fi

IMAGE_DIGEST="$(docker inspect --format='{{.Id}} {{.RepoDigests}}' "${IMAGE}" 2>/dev/null || echo 'unknown')"

for WL in ${WORKLOADS}; do
    WL_LOWER="$(echo "${WL}" | tr '[:upper:]' '[:lower:]')"
    EXP_DIR="${OUT_ROOT}/sglang-load-${WL_LOWER}"
    mkdir -p "${EXP_DIR}"

    for RUN_IDX in $(seq 1 "${RUNS}"); do
        RUN_DIR="${EXP_DIR}/run${RUN_IDX}"
        mkdir -p "${RUN_DIR}"
        echo
        echo "======================================================================"
        echo "[runner] Workload ${WL} | Run ${RUN_IDX}/${RUNS} -> ${RUN_DIR}"
        echo "======================================================================"

        # 1. Cold-start container reset (clears RadixCache + Prometheus counters)
        docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

        docker run -d --name "${CONTAINER_NAME}" \
            --gpus all \
            --ipc=host \
            --ulimit memlock=-1:-1 \
            --ulimit stack=67108864:67108864 \
            -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
            -p "${PORT}:${PORT}" \
            -e HF_HUB_OFFLINE=1 \
            -e TRANSFORMERS_OFFLINE=1 \
            "${IMAGE}" \
            "${SGLANG_CMD[@]}" >/dev/null

        wait_for_server

        # 2. Record run metadata (env.txt) & verify /metrics prefix
        {
            echo "TIMESTAMP_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
            echo "WORKLOAD=${WL}"
            echo "RUN=${RUN_IDX}"
            echo "SEED=${SEED}"
            echo "IMAGE=${IMAGE}"
            echo "IMAGE_DIGEST=${IMAGE_DIGEST}"
            echo "CORPUS=${CORPUS}"
            echo "LAUNCH_CMD=${SGLANG_CMD[*]}"
            echo "--- GPU ---"
            nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu --format=csv,noheader || true
            echo "--- SAMPLE METRICS NAMES ---"
            curl -sS --max-time 5 "${BASE_URL}/metrics" | grep -E '^# TYPE sglang[:_]' | head -n 40 || true
        } > "${RUN_DIR}/env.txt"

        # 3. Start background Prometheus scraper (stage on local /tmp to avoid CIFS append corruption)
        TMP_PROM="$(mktemp /tmp/kvlab_metrics.XXXXXX.prom)"
        BASE_URL="${BASE_URL}" INTERVAL=2 ./bench/scrape_metrics.sh "${TMP_PROM}" &
        SCRAPER_PID="$!"
        sleep 1

        # 4. Run deterministic multi-turn loadgen
        python3 ./bench/loadgen.py \
            --workload "${WL}" \
            --base-url "${BASE_URL}" \
            --model "${MODEL_ID}" \
            --corpus "${CORPUS}" \
            --chars-per-token "${CHARS_PER_TOKEN}" \
            --seed "${SEED}" \
            --output "${RUN_DIR}/requests.jsonl"

        # 5. Stop scraper cleanly (triggers final counter snapshot)
        kill -TERM "${SCRAPER_PID}" 2>/dev/null || true
        wait "${SCRAPER_PID}" 2>/dev/null || true
        SCRAPER_PID=""; cp "${TMP_PROM}" "${RUN_DIR}/metrics.prom" && rm -f "${TMP_PROM}"; TMP_PROM=""

        # 6. Capture full server.log BEFORE tearing down container
        docker logs "${CONTAINER_NAME}" > "${RUN_DIR}/server.log" 2>&1
        docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

        # 7. Evidence completeness gate (never repeat W1 missing-file lesson)
        for req_file in requests.jsonl metrics.prom server.log env.txt; do
            if [[ ! -s "${RUN_DIR}/${req_file}" ]]; then
                echo "[runner] ERROR: Missing or empty artifact ${RUN_DIR}/${req_file}!" >&2
                exit 2
            fi
        done

        # 8. Summarize single run
        python3 ./bench/summarize.py --run-dir "${RUN_DIR}"
    done

    # Aggregate 3 runs into aggregate.json
    python3 ./bench/summarize.py --aggregate "${EXP_DIR}"
done

# Auto-generate side-by-side comparison table if W1 vLLM baselines exist
COMPARE_ARGS=()
if [[ -f "results/week01/vllm-load-a/aggregate.json" ]]; then
    COMPARE_ARGS+=("Load A (B=4) · vLLM V1=results/week01/vllm-load-a/aggregate.json")
fi
if [[ -f "${OUT_ROOT}/sglang-load-a/aggregate.json" ]]; then
    COMPARE_ARGS+=("Load A (B=4) · SGLang=${OUT_ROOT}/sglang-load-a/aggregate.json")
fi
if [[ -f "results/week01/vllm-load-b/aggregate.json" ]]; then
    COMPARE_ARGS+=("Load B (B=20) · vLLM V1=results/week01/vllm-load-b/aggregate.json")
fi
if [[ -f "${OUT_ROOT}/sglang-load-b/aggregate.json" ]]; then
    COMPARE_ARGS+=("Load B (B=20) · SGLang=${OUT_ROOT}/sglang-load-b/aggregate.json")
fi

if [[ "${#COMPARE_ARGS[@]}" -ge 2 ]]; then
    echo
    echo "=== Side-by-Side Comparison (vLLM V1 vs SGLang) ==="
    python3 ./bench/summarize.py --compare "${COMPARE_ARGS[@]}" \
        --markdown-out "${OUT_ROOT}/comparison_table.md"
fi

echo
echo "[runner] All requested SGLang runs completed cleanly."

#!/usr/bin/env bash
# ==============================================================================
# kv-tiering-lab: W4-2 / W4-DIAG & W5-DIAG SGLang nsys 2026.4.1 Capture Runner
#
# Captures tightly windowed steady-state nsys traces using the locked
# lmsysorg/sglang:v1.0.0-cu130 container's built-in nsys 2026.4.1 and SGLang's
# /start_profile + /stop_profile CUDA_PROFILER trigger (skipping model load,
# JIT compilation, and CUDA Graph capture warmup noise).
#
# Staging rule: writes raw .nsys-rep and .sqlite to local /tmp to avoid CIFS
# I/O distortion; exports compact CSV summaries + JSON analysis into repo paths.
#
# Usage:
#   ./diag/week04/run_nsys_profile.sh --corpus /path/to/nvda_10k_public.txt
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:v1.0.0-cu130}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct-AWQ}"
HF_CACHE_DIR="${HF_CACHE_DIR:-${HOME}/.cache/huggingface}"
PORT="${SGLANG_PORT:-8000}"
CONTAINER_NAME="${CONTAINER_NAME:-kvlab-sglang-nsys}"
ADMIN_KEY="${SGLANG_ADMIN_API_KEY:-kvlab-prof}"
CORPUS=""
TRACE_STAGE="/tmp/kvlab_w4_w5_traces"
OUT_W4="diag/week04/stats"
OUT_W5="diag/week05/stats"
READY_TIMEOUT_SEC=360
CASES="w4_cg_off_b1 w4_cg_off_nvtx_b1 w5_cg_off_b4 w5_cg_on_graph_b1 w5_cg_on_node_b1 w5_cg_on_graph_b4 w5_cg_on_node_b4 w4_overlap_off_b1 w4_full_default_graph_b1"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --image) IMAGE="$2"; shift 2 ;;
        --corpus) CORPUS="$2"; shift 2 ;;
        --trace-stage) TRACE_STAGE="$2"; shift 2 ;;
        --cases) CASES="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "${CORPUS}" || ! -f "${CORPUS}" ]]; then
    echo "Error: --corpus <path_to_public_annual_report.txt> is required." >&2
    exit 1
fi

mkdir -p "${TRACE_STAGE}" "${OUT_W4}" "${OUT_W5}" /tmp/kvlab_sglang_cache /tmp/kvlab_flashinfer_cache
BASE_URL="http://127.0.0.1:${PORT}"

cleanup() {
    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

wait_for_server() {
    local start_ts elapsed
    start_ts="$(date +%s)"
    while true; do
        if ! docker ps --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
            echo "[nsys-runner] ERROR: container exited prematurely! Last 60 lines:" >&2
            docker logs --tail 60 "${CONTAINER_NAME}" >&2 || true
            return 1
        fi
        if curl -fsS --max-time 3 "${BASE_URL}/v1/models" >/dev/null 2>&1 && \
           docker logs "${CONTAINER_NAME}" 2>&1 | grep -q "The server is fired up"; then
            echo "[nsys-runner] Server ready in $(( $(date +%s) - start_ts ))s."
            return 0
        fi
        elapsed=$(( $(date +%s) - start_ts ))
        if (( elapsed >= READY_TIMEOUT_SEC )); then
            echo "[nsys-runner] ERROR: startup timeout (${READY_TIMEOUT_SEC}s)." >&2
            docker logs --tail 60 "${CONTAINER_NAME}" >&2 || true
            return 1
        fi
        sleep 2
    done
}

send_wave() {
    local bs="$1"
    local prompt_tokens="$2"
    local max_tokens="$3"
    local tag="$4"
    python3 - "${BASE_URL}" "${MODEL_ID}" "${CORPUS}" "${bs}" "${prompt_tokens}" "${max_tokens}" "${tag}" <<'PY'
import concurrent.futures, hashlib, http.client, json, pathlib, random, sys, threading, time, urllib.parse

base_url, model_id, corpus_path = sys.argv[1], sys.argv[2], sys.argv[3]
bs, target_toks, max_toks = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
tag = sys.argv[7]

text = pathlib.Path(corpus_path).read_text(encoding="utf-8", errors="ignore").strip()
tag_seed = int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)
rng = random.Random(42 + (tag_seed % 100000))

def make_prompt(idx: int) -> str:
    target_chars = max(128, int(round(target_toks * 3.8)))
    header = f"[ProfileTag={tag} Req={idx} TargetTokens={target_toks}]\n"
    suffix = "\n\nSummarize the operational highlights above concisely:\n"
    need = max(64, target_chars - len(header) - len(suffix))
    n = len(text)
    start = rng.randrange(0, n)
    snap = text.find(" ", start, min(n, start + 128))
    if snap != -1:
        start = snap + 1
    out, rem, pos = [], need, start
    while rem > 0:
        take = min(rem, n - pos)
        out.append(text[pos : pos + take])
        rem -= take
        pos = 0
    return header + "".join(out) + suffix

prompts = [make_prompt(i) for i in range(bs)]
barrier = threading.Barrier(bs) if bs > 1 else None
parsed = urllib.parse.urlparse(base_url)
host, port = parsed.hostname or "127.0.0.1", parsed.port or 8000

def send_one(p: str):
    body = json.dumps({
        "model": model_id,
        "prompt": p,
        "max_tokens": max_toks,
        "temperature": 0.0,
        "ignore_eos": True,
    }).encode("utf-8")
    if barrier is not None:
        barrier.wait()
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(host, port, timeout=180)
    try:
        conn.request("POST", "/v1/completions", body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {raw[:300]}")
        data = json.loads(raw)
        usage = data.get("usage") or {}
        return {
            "e2e_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }
    finally:
        conn.close()

with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as pool:
    results = list(pool.map(send_one, prompts))
print(f"[wave] tag={tag} bs={bs} results={results}")
PY
}

run_case() {
    local name="$1"
    local cg_trace="$2"
    local bs="$3"
    local prompt_tokens="$4"
    local max_tokens="$5"
    local out_dir="$6"
    shift 6
    local sglang_extra=("$@")

    echo
    echo "======================================================================"
    echo "[nsys-runner] Case=${name} | graph-trace=${cg_trace} | B=${bs} in=${prompt_tokens} out=${max_tokens}"
    echo "              SGLang extra: ${sglang_extra[*]:-<default>}"
    echo "======================================================================"

    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    rm -f "${TRACE_STAGE}/${name}.nsys-rep" "${TRACE_STAGE}/${name}.sqlite"

    local nsys_args=(
        nsys profile
        --trace=cuda,nvtx,osrt
        --trace-fork-before-exec=true
        --sample=none
        --cpuctxsw=none
        --capture-range=cudaProfilerApi
        --capture-range-end=stop
        --force-overwrite=true
        --export=sqlite
        -o "/traces/${name}"
    )
    if [[ "${cg_trace}" != "default" ]]; then
        nsys_args+=(--cuda-graph-trace="${cg_trace}")
    fi

    docker run -d --name "${CONTAINER_NAME}" \
        --gpus all \
        --ipc=host \
        --cap-add=SYS_ADMIN \
        --security-opt seccomp=unconfined \
        --ulimit memlock=-1:-1 \
        --ulimit stack=67108864:67108864 \
        -p "${PORT}:${PORT}" \
        -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
        -v /tmp/kvlab_sglang_cache:/root/.cache/sglang \
        -v /tmp/kvlab_flashinfer_cache:/root/.cache/flashinfer \
        -v "${TRACE_STAGE}:/traces" \
        -e HF_HUB_OFFLINE=1 \
        -e TRANSFORMERS_OFFLINE=1 \
        "${IMAGE}" \
        "${nsys_args[@]}" \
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
            --admin-api-key "${ADMIN_KEY}" \
            "${sglang_extra[@]}" >/dev/null

    wait_for_server

    # Warmup same batch size before profiling to eliminate lazy JIT / allocator spikes
    send_wave "${bs}" "${prompt_tokens}" 16 "warm_${name}_1"
    send_wave "${bs}" "${prompt_tokens}" 16 "warm_${name}_2"
    sleep 1

    # Trigger cudaProfilerStart
    curl -fsS -X POST "${BASE_URL}/start_profile" \
        -H "Content-Type: application/json" \
        -H "Authorization: Bearer ${ADMIN_KEY}" \
        -d '{"activities":["CUDA_PROFILER"]}' >/dev/null

    # Run target synchronized wave
    send_wave "${bs}" "${prompt_tokens}" "${max_tokens}" "prof_${name}"

    # Trigger cudaProfilerStop
    curl -fsS -X POST "${BASE_URL}/stop_profile" \
        -H "Authorization: Bearer ${ADMIN_KEY}" >/dev/null

    # Wait for nsys-rep and sqlite export
    for i in $(seq 1 45); do
        if [[ -s "${TRACE_STAGE}/${name}.nsys-rep" && -s "${TRACE_STAGE}/${name}.sqlite" ]]; then
            sleep 1
            break
        fi
        sleep 1
    done

    if [[ ! -s "${TRACE_STAGE}/${name}.sqlite" ]]; then
        echo "[nsys-runner] ERROR: Missing ${TRACE_STAGE}/${name}.sqlite!" >&2
        docker logs --tail 40 "${CONTAINER_NAME}" >&2 || true
        exit 2
    fi

    ls -lh "${TRACE_STAGE}/${name}.nsys-rep" "${TRACE_STAGE}/${name}.sqlite"

    # Export compact CSV summaries inside container using nsys 2026.4.1
    docker exec "${CONTAINER_NAME}" bash -lc "
        set -e
        for rep in cuda_api_sum cuda_gpu_kern_sum nvtx_sum osrt_sum; do
            nsys stats --report=\${rep} --format=csv /traces/${name}.sqlite > /traces/${name}_\${rep}.csv 2>/dev/null || true
        done
    "

    for rep in cuda_api_sum cuda_gpu_kern_sum nvtx_sum osrt_sum; do
        if [[ -s "${TRACE_STAGE}/${name}_${rep}.csv" ]]; then
            cp "${TRACE_STAGE}/${name}_${rep}.csv" "${out_dir}/${name}_${rep}.csv"
        fi
    done

    docker logs "${CONTAINER_NAME}" 2>&1 | grep -E "Capture target|Engine startup timings|max_total_num_tokens|Prefill batch|Decode batch" \
        > "${out_dir}/${name}_server_excerpt.txt" || true

    docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
}

for c in ${CASES}; do
    case "${c}" in
        w4_cg_off_b1)
            run_case "w4_cg_off_b1" "default" 1 512 24 "${OUT_W4}" \
                --disable-prefill-cuda-graph --disable-decode-cuda-graph
            ;;
        w4_cg_off_nvtx_b1)
            run_case "w4_cg_off_nvtx_b1" "default" 1 512 10 "${OUT_W4}" \
                --disable-prefill-cuda-graph --disable-decode-cuda-graph --enable-layerwise-nvtx-marker
            ;;
        w5_cg_off_b4)
            run_case "w5_cg_off_b4" "default" 4 256 24 "${OUT_W5}" \
                --disable-prefill-cuda-graph --disable-decode-cuda-graph
            ;;
        w5_cg_on_graph_b1)
            run_case "w5_cg_on_graph_b1" "graph" 1 512 24 "${OUT_W5}" \
                --disable-prefill-cuda-graph --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8
            ;;
        w5_cg_on_node_b1)
            run_case "w5_cg_on_node_b1" "node" 1 512 24 "${OUT_W5}" \
                --disable-prefill-cuda-graph --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8
            ;;
        w5_cg_on_graph_b4)
            run_case "w5_cg_on_graph_b4" "graph" 4 256 24 "${OUT_W5}" \
                --disable-prefill-cuda-graph --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8
            ;;
        w5_cg_on_node_b4)
            run_case "w5_cg_on_node_b4" "node" 4 256 24 "${OUT_W5}" \
                --disable-prefill-cuda-graph --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8
            ;;
        w4_overlap_off_b1)
            run_case "w4_overlap_off_b1" "graph" 1 512 24 "${OUT_W4}" \
                --disable-prefill-cuda-graph --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8 --disable-overlap-schedule
            ;;
        w4_full_default_graph_b1)
            run_case "w4_full_default_graph_b1" "graph" 1 512 24 "${OUT_W4}" \
                --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-max-bs-decode 8
            ;;
        *)
            echo "Unknown case: ${c}" >&2
            exit 1
            ;;
    esac
done

echo
echo "[nsys-runner] All profiling cases finished. Raw SQLite traces remain in ${TRACE_STAGE}/."

#!/usr/bin/env bash
# ==============================================================================
# kv-tiering-lab: W1-2 vLLM V1 Smoke & Prefix-Cache Verification Helper
# Usage:
#   ./bench/smoke_check.sh models           # 1. Inspect /v1/models
#   ./bench/smoke_check.sh metrics          # 2. List vllm:* types & clean key values
#   ./bench/smoke_check.sh ask "your text"  # 3. Send one quick completion request
#   ./bench/smoke_check.sh prefix           # 4. Run 2x identical >200-tok requests & print side-by-side table
#
# Optional env overrides:
#   BASE_URL=http://localhost:8000 MODEL_ID=<auto from /v1/models> ./bench/smoke_check.sh prefix
# ==============================================================================
set -euo pipefail

BASE_URL="${BASE_URL:-http://localhost:8000}"
MODEL_ID="${MODEL_ID:-}"
MAX_TOKENS="${MAX_TOKENS:-32}"
TMPDIR_WORK=""
cleanup() {
    if [[ -n "${TMPDIR_WORK}" && -d "${TMPDIR_WORK}" ]]; then
        rm -rf "${TMPDIR_WORK}"
    fi
}
trap cleanup EXIT

# Deterministic >200-token technical prompt (crosses multiple block_size=64 blocks)
LONG_PROMPT="$(cat <<'EOF'
In large language model serving systems, inference splits into two distinct phases: Prefill and Decode. During Prefill, all input prompt tokens are processed in parallel via compute-bound matrix-matrix multiplications (GEMM), populating the Key-Value (KV) cache across every Transformer layer. During Decode, tokens are generated autoregressively one step at a time, turning linear projections into memory-bandwidth-bound matrix-vector multiplications (GEMV) where every forward step must stream model weights and historical KV cache blocks from HBM.
In large language model serving systems, inference splits into two distinct phases: Prefill and Decode. During Prefill, all input prompt tokens are processed in parallel via compute-bound matrix-matrix multiplications (GEMM), populating the Key-Value (KV) cache across every Transformer layer. During Decode, tokens are generated autoregressively one step at a time, turning linear projections into memory-bandwidth-bound matrix-vector multiplications (GEMV) where every forward step must stream model weights and historical KV cache blocks from HBM.
Summarize the bottleneck shift between Prefill and Decode in one sentence:
EOF
)"

resolve_model_id() {
    if [[ -n "${MODEL_ID}" ]]; then
        return 0
    fi
    MODEL_ID="$(curl -sS "${BASE_URL}/v1/models" | python3 -c '
import json, sys
data = json.load(sys.stdin).get("data") or []
if not data:
    sys.exit("Error: /v1/models returned empty data")
print(data[0]["id"])
')"
}

check_models() {
    echo "=== GET ${BASE_URL}/v1/models ==="
    curl -sS "${BASE_URL}/v1/models" | python3 -m json.tool
}

check_metrics_types() {
    echo "=== Metric Types (# TYPE vllm:) ==="
    curl -sS "${BASE_URL}/metrics" | grep "^# TYPE vllm:" || true
}

fetch_metrics() {
    curl -sS "${BASE_URL}/metrics"
}

# Format one or multiple Prometheus metric snapshots into a clean side-by-side table
# Usage: format_metrics_table <col1_name>:<file1> [<col2_name>:<file2> ...]
format_metrics_table() {
    python3 - "$@" <<'PY'
import re
import sys

KEY_RE = re.compile(
    r"^vllm:(kv_cache_usage_perc|prefix_cache_|num_requests_|num_preemptions|"
    r"time_to_first_token_seconds_count|inter_token_latency_seconds_count)"
)
LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([^\s]+)")

def parse_snapshot(path):
    values = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = LINE_RE.match(line)
            if not m:
                continue
            name, labels, val = m.group(1), m.group(2) or "", m.group(3)
            if name.endswith("_created") or not KEY_RE.match(name):
                continue
            # Strip noisy engine/model_name labels; keep distinguishing labels if any
            short_labels = []
            if labels:
                for k, v in re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"', labels):
                    if k not in ("engine", "model_name"):
                        short_labels.append(f"{k}={v}")
            key = f"{name}({','.join(short_labels)})" if short_labels else name
            values[key] = val
    return values

cols = []
for arg in sys.argv[1:]:
    label, path = arg.split(":", 1)
    cols.append((label, parse_snapshot(path)))

all_keys = sorted({k for _, d in cols for k in d})
if not all_keys:
    print("(no matching vllm:* metrics found)")
    sys.exit(0)

show_delta = len(cols) >= 2
headers = ["Metric"] + [c[0] for c in cols] + (["Delta (Last-Prev)"] if show_delta else [])

rows = []
for k in all_keys:
    vals = [d.get(k, "-") for _, d in cols]
    row = [k] + vals
    if show_delta:
        try:
            diff = float(vals[-1]) - float(vals[-2])
            row.append(f"{diff:+.4g}")
        except ValueError:
            row.append("-")
    rows.append(row)

widths = [max(len(headers[i]), max(len(r[i]) for r in rows)) for i in range(len(headers))]

def fmt_row(r):
    parts = [r[0].ljust(widths[0])] + [r[i].rjust(widths[i]) for i in range(1, len(r))]
    return " | ".join(parts)

print(fmt_row(headers))
print("-+-".join("-" * w for w in widths))
for r in rows:
    print(fmt_row(r))

# If we have Run #1 and Run #2, summarize Run #2 prefix cache hit rate automatically
if len(cols) >= 2:
    prev_d, last_d = cols[-2][1], cols[-1][1]
    q_key = next((k for k in ("vllm:prefix_cache_queries_total", "vllm:prefix_cache_queries") if k in all_keys), None)
    h_key = next((k for k in ("vllm:prefix_cache_hits_total", "vllm:prefix_cache_hits") if k in all_keys), None)
    if q_key and h_key and q_key in prev_d and h_key in prev_d:
        try:
            dq = float(last_d[q_key]) - float(prev_d[q_key])
            dh = float(last_d[h_key]) - float(prev_d[h_key])
            if dq > 0:
                print(f"\n[Run #2 Prefix Cache] hits={dh:.0f} / queries={dq:.0f} tokens ({dh / dq * 100:.1f}%)")
        except ValueError:
            pass
PY
}

send_completion() {
    local prompt_text="$1"
    local payload
    resolve_model_id
    payload="$(MODEL_ID="$MODEL_ID" MAX_TOKENS="$MAX_TOKENS" PROMPT_TEXT="$prompt_text" python3 -c '
import json, os
print(json.dumps({
    "model": os.environ["MODEL_ID"],
    "prompt": os.environ["PROMPT_TEXT"],
    "max_tokens": int(os.environ["MAX_TOKENS"]),
    "temperature": 0.0,
}))
')"

    curl -sS "${BASE_URL}/v1/completions" \
        -H "Content-Type: application/json" \
        -d "${payload}" | python3 -c '
import json, sys
resp = json.load(sys.stdin)
usage = resp.get("usage", {})
choices = resp.get("choices") or [{}]
text = choices[0].get("text", "").strip()
print("model=" + str(resp.get("model")) + " | usage=" + str(usage))
print("output=" + text)
'
}

run_prefix_check() {
    TMPDIR_WORK="$(mktemp -d)"

    check_models
    echo
    check_metrics_types
    echo

    fetch_metrics > "${TMPDIR_WORK}/before.prom"

    echo "=== Run #1 (Cold Prefix -> populate block_size=64 KV blocks) ==="
    send_completion "${LONG_PROMPT}"
    fetch_metrics > "${TMPDIR_WORK}/run1.prom"
    echo

    echo "=== Run #2 (Identical Prompt -> expect prefix_cache_hits jump by 64*k tokens) ==="
    send_completion "${LONG_PROMPT}"
    fetch_metrics > "${TMPDIR_WORK}/run2.prom"
    echo

    echo "=== Metrics Side-by-Side Comparison ==="
    format_metrics_table \
        "BEFORE:${TMPDIR_WORK}/before.prom" \
        "RUN #1:${TMPDIR_WORK}/run1.prom" \
        "RUN #2:${TMPDIR_WORK}/run2.prom"
}

cmd="${1:-prefix}"
case "${cmd}" in
    models)
        check_models
        ;;
    metrics)
        check_metrics_types
        echo
        TMPDIR_WORK="$(mktemp -d)"
        fetch_metrics > "${TMPDIR_WORK}/cur.prom"
        format_metrics_table "CURRENT:${TMPDIR_WORK}/cur.prom"
        ;;
    ask)
        shift
        if [[ $# -eq 0 ]]; then
            echo "Usage: $0 ask \"<prompt text>\"" >&2
            exit 1
        fi
        send_completion "$*"
        ;;
    prefix)
        run_prefix_check
        ;;
    *)
        echo "Usage: $0 {models|metrics|ask \"<prompt>\"|prefix}" >&2
        exit 1
        ;;
esac

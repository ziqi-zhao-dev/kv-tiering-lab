#!/usr/bin/env bash
# ==============================================================================
# kv-tiering-lab: Background Prometheus /metrics Scraper (W1-5)
#
# Usage:
#   ./bench/scrape_metrics.sh <output_prom_file>
#
# Optional env overrides:
#   BASE_URL=http://localhost:8000
#   INTERVAL=2
#   CURL_TIMEOUT=3
#   METRIC_PREFIX='^(vllm|sglang)[:_]'
#   MAX_DURATION_SEC=1800   # Auto-stop guard in seconds (0 = unlimited)
# ==============================================================================
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <output_prom_file>" >&2
    exit 1
fi

OUT_FILE="$1"
BASE_URL="${BASE_URL:-http://localhost:8000}"
INTERVAL="${INTERVAL:-2}"
CURL_TIMEOUT="${CURL_TIMEOUT:-3}"
# Support both legacy `sglang:` and SGLang v0.5.4+ / v1.0 `sglang_` Prometheus prefixes
METRIC_PREFIX="${METRIC_PREFIX:-^(vllm|sglang)[:_]}"
MAX_DURATION_SEC="${MAX_DURATION_SEC:-1800}"

mkdir -p "$(dirname "${OUT_FILE}")"
: > "${OUT_FILE}"

RUNNING=1
SLEEP_PID=""
START_TS="$(date +%s)"

scrape_once() {
    local raw ts
    ts="$(date +%s)"
    if raw="$(curl -sS --max-time "${CURL_TIMEOUT}" "${BASE_URL}/metrics" 2>/dev/null)"; then
        {
            printf '# SCRAPE_TS=%s\n' "${ts}"
            # Strip Prometheus histogram _bucket and _created lines (~80% of raw size)
            # while retaining all Gauges, Counters, _sum/_count, and cache_config_info.
            printf '%s\n' "${raw}" \
                | grep -E "${METRIC_PREFIX}" \
                | grep -vE '^[^ {]+(_created|_bucket)([ {]|$)' || true
        } >> "${OUT_FILE}"
    else
        printf '# SCRAPE_TS=%s ERROR=curl_failed\n' "${ts}" >> "${OUT_FILE}"
    fi
}

handle_signal() {
    RUNNING=0
    if [[ -n "${SLEEP_PID}" ]]; then
        kill "${SLEEP_PID}" 2>/dev/null || true
    fi
}

trap handle_signal INT TERM

# Main loop: immediate baseline capture before first sleep, instant wake on signal
while [[ "${RUNNING}" -eq 1 ]]; do
    scrape_once
    if [[ "${RUNNING}" -eq 0 ]]; then
        break
    fi
    if [[ "${MAX_DURATION_SEC}" -gt 0 ]]; then
        now_ts="$(date +%s)"
        if (( now_ts - START_TS >= MAX_DURATION_SEC )); then
            printf '# SCRAPE_TS=%s INFO=max_duration_reached_%ss\n' "${now_ts}" "${MAX_DURATION_SEC}" >> "${OUT_FILE}"
            break
        fi
    fi
    sleep "${INTERVAL}" &
    SLEEP_PID="$!"
    wait "${SLEEP_PID}" 2>/dev/null || true
    SLEEP_PID=""
done

# One final capture after signal so last-request Counter deltas are never missed
scrape_once
exit 0

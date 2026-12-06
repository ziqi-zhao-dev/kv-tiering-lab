#!/usr/bin/env python3
"""
kv-tiering-lab: Single-Run & Multi-Run Benchmark Summarizer (W1-5)

Reads `<run_dir>/requests.jsonl` (from bench/loadgen.py) and
`<run_dir>/metrics.prom` (from bench/scrape_metrics.sh), computes latency
percentiles (linear interpolation), aggregate throughput, KV cache peak usage,
and prefix cache hit rate, prints an aligned Markdown table, and writes
`<run_dir>/summary.json`.

Also supports `--aggregate <experiment_dir>` to compute median (min / max)
across `run1..runN/summary.json` per Stage-1 statistical rigor rules.

Standard library only (no numpy/pandas required).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional, Sequence


# Matches Prometheus text lines with optional labels and scientific notation:
#   vllm:kv_cache_usage_perc{engine="0",model_name="..."} 0.42
#   vllm:prefix_cache_hits_total{engine="0"} 1.24e+04
METRIC_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([0-9eE.+\-]+)")


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    """Compute percentile p in [0, 100] via linear interpolation (matches numpy default)."""
    if not values:
        return None
    if p <= 0.0:
        return float(min(values))
    if p >= 100.0:
        return float(max(values))

    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 1:
        return ordered[0]

    rank = (p / 100.0) * (n - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _r(val: Optional[float], ndigits: int = 3) -> Optional[float]:
    return round(val, ndigits) if val is not None else None


def load_requests(jsonl_path: pathlib.Path) -> Dict[str, Any]:
    """Parse requests.jsonl and compute request-level latency and throughput stats."""
    ok_records: List[Dict[str, Any]] = []
    error_count = 0

    with jsonl_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("status") == "ok":
                ok_records.append(rec)
            else:
                error_count += 1

    ttft_vals: List[float] = []
    tpot_vals: List[float] = []
    e2e_vals: List[float] = []
    prompt_toks: List[int] = []
    cached_toks: List[int] = []
    comp_toks: List[int] = []
    starts: List[float] = []
    ends: List[float] = []

    for rec in ok_records:
        if rec.get("ttft_ms") is not None:
            ttft_vals.append(float(rec["ttft_ms"]))
        if rec.get("tpot_ms") is not None:
            tpot_vals.append(float(rec["tpot_ms"]))
        if rec.get("e2e_ms") is not None:
            e2e_ms = float(rec["e2e_ms"])
            e2e_vals.append(e2e_ms)
            if rec.get("t_wall_start") is not None:
                t_start = float(rec["t_wall_start"])
                starts.append(t_start)
                ends.append(t_start + e2e_ms / 1000.0)
        if rec.get("prompt_tokens") is not None:
            prompt_toks.append(int(rec["prompt_tokens"]))
        if rec.get("cached_tokens") is not None:
            cached_toks.append(int(rec["cached_tokens"]))
        if rec.get("completion_tokens") is not None:
            comp_toks.append(int(rec["completion_tokens"]))

    wall_time_s: Optional[float] = None
    if starts and ends:
        wall_time_s = max(0.0, max(ends) - min(starts))

    total_prompt_tokens = sum(prompt_toks)
    total_cached_tokens: Optional[int] = sum(cached_toks) if cached_toks else None
    actual_computed_prefill_tokens: Optional[int] = (
        max(0, total_prompt_tokens - total_cached_tokens)
        if total_cached_tokens is not None and total_prompt_tokens > 0
        else None
    )
    api_prefix_cache_hit_rate: Optional[float] = (
        total_cached_tokens / total_prompt_tokens
        if total_cached_tokens is not None and total_prompt_tokens > 0
        else None
    )
    total_completion_tokens = sum(comp_toks)
    output_tok_per_s = (
        total_completion_tokens / wall_time_s if wall_time_s and wall_time_s > 0 else None
    )
    total_tok_per_s = (
        (total_prompt_tokens + total_completion_tokens) / wall_time_s
        if wall_time_s and wall_time_s > 0
        else None
    )

    return {
        "total_requests": len(ok_records) + error_count,
        "ok_count": len(ok_records),
        "error_count": error_count,
        "wall_time_s": _r(wall_time_s, 3),
        "total_prompt_tokens": total_prompt_tokens,
        "total_cached_tokens": total_cached_tokens,
        "actual_computed_prefill_tokens": actual_computed_prefill_tokens,
        "api_prefix_cache_hit_rate": _r(api_prefix_cache_hit_rate, 4),
        "total_completion_tokens": total_completion_tokens,
        "output_tok_per_s": _r(output_tok_per_s, 2),
        "total_tok_per_s": _r(total_tok_per_s, 2),
        "ttft_p50_ms": _r(percentile(ttft_vals, 50), 2),
        "ttft_p95_ms": _r(percentile(ttft_vals, 95), 2),
        "ttft_p99_ms": _r(percentile(ttft_vals, 99), 2),
        "tpot_p50_ms": _r(percentile(tpot_vals, 50), 2),
        "tpot_p95_ms": _r(percentile(tpot_vals, 95), 2),
        "tpot_p99_ms": _r(percentile(tpot_vals, 99), 2),
        "e2e_p50_ms": _r(percentile(e2e_vals, 50), 2),
        "e2e_p99_ms": _r(percentile(e2e_vals, 99), 2),
        "prompt_tokens_min": min(prompt_toks) if prompt_toks else None,
        "prompt_tokens_p50": _r(percentile([float(x) for x in prompt_toks], 50), 1),
        "prompt_tokens_max": max(prompt_toks) if prompt_toks else None,
    }


def _first_present(snapshot: Dict[str, float], candidates: Sequence[str]) -> Optional[float]:
    for key in candidates:
        if key in snapshot:
            return snapshot[key]
    return None


def _max_over_snapshots(snapshots: Sequence[Dict[str, float]], candidates: Sequence[str]) -> Optional[float]:
    vals = [v for snap in snapshots if (v := _first_present(snap, candidates)) is not None]
    return max(vals) if vals else None


def _counter_delta(snapshots: Sequence[Dict[str, float]], candidates: Sequence[str]) -> Optional[float]:
    vals = [v for snap in snapshots if (v := _first_present(snap, candidates)) is not None]
    if len(vals) < 2:
        return None
    return max(0.0, vals[-1] - vals[0])


def parse_metrics_prom(prom_path: pathlib.Path) -> Dict[str, Any]:
    """Parse timestamped snapshots in metrics.prom into Gauge peaks and Counter deltas."""
    snapshots: List[Dict[str, float]] = []
    failed_scrapes = 0
    current: Optional[Dict[str, float]] = None

    with prom_path.open("r", encoding="utf-8", errors="replace") as fin:
        for raw_line in fin:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("# SCRAPE_TS="):
                if current is not None and current:
                    snapshots.append(current)
                if "ERROR=" in line:
                    failed_scrapes += 1
                    current = None
                else:
                    current = {}
                continue
            if line.startswith("#"):
                continue
            if current is None:
                # Support files missing a leading # SCRAPE_TS= header
                current = {}

            m = METRIC_LINE_RE.match(line)
            if not m:
                continue
            name, val_str = m.group(1), m.group(2)
            try:
                val = float(val_str)
            except ValueError:
                continue
            if math.isnan(val) or math.isinf(val):
                continue
            # If duplicate label series exist for the same metric name, keep max for gauges / sum otherwise
            if name in current:
                if name.endswith("_total") or "queries" in name or "hits" in name or "preemptions" in name or "retracted" in name:
                    current[name] += val
                else:
                    current[name] = max(current[name], val)
            else:
                current[name] = val

    if current is not None and current:
        snapshots.append(current)

    kv_peak = _max_over_snapshots(
        snapshots,
        ("vllm:kv_cache_usage_perc", "sglang:token_usage", "sglang_token_usage"),
    )
    running_peak = _max_over_snapshots(
        snapshots,
        ("vllm:num_requests_running", "sglang:num_running_reqs", "sglang_num_running_reqs"),
    )
    waiting_peak = _max_over_snapshots(
        snapshots,
        ("vllm:num_requests_waiting", "sglang:num_queue_reqs", "sglang_num_queue_reqs"),
    )

    queries_delta = _counter_delta(
        snapshots,
        (
            "vllm:prefix_cache_queries_total",
            "vllm:prefix_cache_queries",
            "sglang:prompt_tokens_total",
            "sglang_prompt_tokens_total",
        ),
    )
    hits_delta = _counter_delta(
        snapshots,
        (
            "vllm:prefix_cache_hits_total",
            "vllm:prefix_cache_hits",
            "sglang:cached_tokens_total",
            "sglang_cached_tokens_total",
        ),
    )
    preemptions_delta = _counter_delta(
        snapshots,
        (
            "vllm:num_preemptions_total",
            "vllm:num_preemptions",
            "sglang:total_retracted_reqs",
            "sglang_total_retracted_reqs",
            "sglang:num_retracted_reqs_total",
            "sglang_num_retracted_reqs_total",
        ),
    )
    retracted_gauge_peak = _max_over_snapshots(
        snapshots,
        ("sglang:num_retracted_reqs", "sglang_num_retracted_reqs"),
    )
    preemptions_source = "prom_counter" if preemptions_delta is not None else None
    if preemptions_delta is None and retracted_gauge_peak is not None:
        preemptions_delta = retracted_gauge_peak
        preemptions_source = "prom_gauge_peak"

    hit_rate: Optional[float] = None
    hit_source: Optional[str] = None
    if queries_delta is not None and hits_delta is not None and queries_delta > 0:
        hit_rate = hits_delta / queries_delta
        hit_source = "prom_counter"
    else:
        # Fallback for SGLang gauge cache hit rate when counter pair is absent
        gauge_hit = _max_over_snapshots(
            snapshots, ("sglang:cache_hit_rate", "sglang_cache_hit_rate")
        )
        if gauge_hit is not None:
            hit_rate = gauge_hit
            hit_source = "prom_gauge_max"

    return {
        "num_snapshots": len(snapshots),
        "failed_scrapes": failed_scrapes,
        "kv_cache_usage_peak": _r(kv_peak, 4),
        "num_requests_running_peak": _r(running_peak, 1),
        "num_requests_waiting_peak": _r(waiting_peak, 1),
        "prefix_cache_queries_delta": _r(queries_delta, 1),
        "prefix_cache_hits_delta": _r(hits_delta, 1),
        "prefix_cache_hit_rate": _r(hit_rate, 4),
        "prefix_cache_hit_source": hit_source,
        "num_preemptions_delta": _r(preemptions_delta, 1),
        "preemptions_source": preemptions_source,
    }


def summarize_run(run_dir: pathlib.Path) -> Dict[str, Any]:
    """Combine request stats and Prometheus stats into one unified summary dict."""
    jsonl_path = run_dir / "requests.jsonl"
    if not jsonl_path.is_file():
        raise SystemExit(f"Error: requests.jsonl not found in {run_dir}")

    req_stats = load_requests(jsonl_path)
    prom_path = run_dir / "metrics.prom"
    prom_stats = parse_metrics_prom(prom_path) if prom_path.is_file() else None

    # Prefer cumulative API usage cached_tokens ratio over volatile batch-gauge hit rate
    api_hit = req_stats.get("api_prefix_cache_hit_rate")
    if prom_stats is not None and api_hit is not None:
        if prom_stats.get("prefix_cache_hit_source") != "prom_counter":
            prom_stats["prefix_cache_hit_rate"] = api_hit
            prom_stats["prefix_cache_hit_source"] = "api_usage"

    return {
        "run_dir": run_dir.as_posix(),
        "requests": req_stats,
        "metrics": prom_stats,
    }


def _fmt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val}{suffix}"


def print_summary_table(summary: Dict[str, Any]) -> None:
    """Pretty-print key metrics to stdout as a clean Markdown summary table."""
    req = summary["requests"]
    met = summary.get("metrics") or {}
    hit_pct = round(met["prefix_cache_hit_rate"] * 100.0, 2) if met.get("prefix_cache_hit_rate") is not None else None

    rows = [
        ("Run Dir", summary["run_dir"]),
        ("Requests (ok / err)", f"{req['ok_count']} / {req['error_count']}"),
        ("Wall Time (s)", _fmt(req["wall_time_s"], " s")),
        ("Output Throughput", _fmt(req["output_tok_per_s"], " tok/s")),
        ("Total Throughput", _fmt(req["total_tok_per_s"], " tok/s")),
        ("Prompt Tokens (min/P50/max)", f"{_fmt(req['prompt_tokens_min'])} / {_fmt(req['prompt_tokens_p50'])} / {_fmt(req['prompt_tokens_max'])}"),
        ("TTFT P50 / P95 / P99 (ms)", f"{_fmt(req['ttft_p50_ms'])} / {_fmt(req['ttft_p95_ms'])} / {_fmt(req['ttft_p99_ms'])}"),
        ("TPOT P50 / P95 / P99 (ms)", f"{_fmt(req['tpot_p50_ms'])} / {_fmt(req['tpot_p95_ms'])} / {_fmt(req['tpot_p99_ms'])}"),
        ("E2E P50 / P99 (ms)", f"{_fmt(req['e2e_p50_ms'])} / {_fmt(req['e2e_p99_ms'])}"),
        ("KV Cache Usage Peak", _fmt(met.get("kv_cache_usage_peak"))),
        ("Running / Waiting Peak", f"{_fmt(met.get('num_requests_running_peak'))} / {_fmt(met.get('num_requests_waiting_peak'))}"),
        ("Prefix Cache Hit Rate", f"{_fmt(hit_pct, ' %')} ({met.get('prefix_cache_hit_source') or 'N/A'})"),
        ("Prefix Hits / Queries Delta", f"{_fmt(met.get('prefix_cache_hits_delta'))} / {_fmt(met.get('prefix_cache_queries_delta'))}"),
        ("API Cached / Actual Prefill", f"{_fmt(req.get('total_cached_tokens'))} / {_fmt(req.get('actual_computed_prefill_tokens'))}"),
        ("Preemptions / Retractions", f"{_fmt(met.get('num_preemptions_delta'))} ({met.get('preemptions_source') or 'N/A'})"),
        ("Metric Snapshots (ok/fail)", f"{_fmt(met.get('num_snapshots'))} / {_fmt(met.get('failed_scrapes'))}"),
    ]

    w0 = max(len("Metric"), max(len(r[0]) for r in rows))
    w1 = max(len("Value"), max(len(str(r[1])) for r in rows))
    print(f"| {'Metric'.ljust(w0)} | {'Value'.ljust(w1)} |")
    print(f"| :{'-' * (w0 - 1)} | :{'-' * (w1 - 1)} |")
    for k, v in rows:
        print(f"| {k.ljust(w0)} | {str(v).ljust(w1)} |")


def aggregate_experiment(exp_dir: pathlib.Path) -> Dict[str, Any]:
    """Compute median (min / max) across run*/summary.json subdirectories."""
    run_dirs = sorted(d for d in exp_dir.glob("run*") if d.is_dir())
    if not run_dirs:
        raise SystemExit(f"Error: no run* directories found under {exp_dir}")

    summaries: List[Dict[str, Any]] = []
    for rd in run_dirs:
        summary_file = rd / "summary.json"
        if summary_file.is_file():
            summaries.append(json.loads(summary_file.read_text(encoding="utf-8")))
        else:
            s = summarize_run(rd)
            summary_file.write_text(json.dumps(s, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            summaries.append(s)

    fields = [
        ("output_tok_per_s", lambda s: s["requests"].get("output_tok_per_s")),
        ("ttft_p50_ms", lambda s: s["requests"].get("ttft_p50_ms")),
        ("ttft_p99_ms", lambda s: s["requests"].get("ttft_p99_ms")),
        ("tpot_p50_ms", lambda s: s["requests"].get("tpot_p50_ms")),
        ("tpot_p99_ms", lambda s: s["requests"].get("tpot_p99_ms")),
        ("kv_cache_usage_peak", lambda s: (s.get("metrics") or {}).get("kv_cache_usage_peak")),
        ("prefix_cache_hit_rate", lambda s: (s.get("metrics") or {}).get("prefix_cache_hit_rate")),
        ("num_preemptions_delta", lambda s: (s.get("metrics") or {}).get("num_preemptions_delta")),
        ("actual_computed_prefill_tokens", lambda s: s["requests"].get("actual_computed_prefill_tokens")),
    ]

    agg: Dict[str, Any] = {"experiment_dir": exp_dir.as_posix(), "num_runs": len(summaries), "stats": {}}
    print(f"\n### Multi-Run Aggregate ({len(summaries)} runs in {exp_dir})\n")
    print("| Metric | Median | Min | Max |")
    print("| :--- | :---: | :---: | :---: |")
    for name, getter in fields:
        vals = [float(v) for s in summaries if (v := getter(s)) is not None]
        if vals:
            med = round(percentile(vals, 50) or 0.0, 4)
            lo = round(min(vals), 4)
            hi = round(max(vals), 4)
            agg["stats"][name] = {"median": med, "min": lo, "max": hi}
            print(f"| {name} | {med} | {lo} | {hi} |")
        else:
            agg["stats"][name] = None
            print(f"| {name} | N/A | N/A | N/A |")

    return agg


def _agg_med(stats: Dict[str, Any], key: str, digits: int = 2) -> str:
    entry = stats.get(key)
    if not isinstance(entry, dict) or entry.get("median") is None:
        return "N/A"
    val = float(entry["median"])
    if digits == 0:
        return f"{int(round(val))}"
    return f"{val:.{digits}f}"


def _agg_pct(stats: Dict[str, Any], key: str) -> str:
    entry = stats.get(key)
    if not isinstance(entry, dict) or entry.get("median") is None:
        return "N/A"
    return f"{float(entry['median']) * 100.0:.2f}%"


def compare_aggregates(specs: Sequence[str]) -> str:
    """Render side-by-side Markdown comparison table across aggregate.json files.

    Each item in `specs` is either `Label=path/to/aggregate.json` or `path/to/aggregate.json`.
    """
    lines = [
        "| Workload & Engine | `output_tok/s` | `TTFT P50 / P99 (ms)` | `TPOT P50 / P99 (ms)` | `kv_peak` | `prefix_hit` | `preemptions / retractions` | Evidence |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for item in specs:
        if "=" in item:
            label, raw_path = item.rsplit("=", 1)
        else:
            raw_path = item
            label = pathlib.Path(raw_path).parent.name
        agg_path = pathlib.Path(raw_path)
        if agg_path.is_dir():
            agg_path = agg_path / "aggregate.json"
        if not agg_path.is_file():
            raise SystemExit(f"Error: aggregate.json not found at {agg_path}")
        data = json.loads(agg_path.read_text(encoding="utf-8"))
        stats = data.get("stats") or {}
        out_tps = _agg_med(stats, "output_tok_per_s", 2)
        ttft = f"{_agg_med(stats, 'ttft_p50_ms', 2)} / {_agg_med(stats, 'ttft_p99_ms', 2)}"
        tpot = f"{_agg_med(stats, 'tpot_p50_ms', 2)} / {_agg_med(stats, 'tpot_p99_ms', 2)}"
        kv_peak = _agg_med(stats, "kv_cache_usage_peak", 4)
        hit = _agg_pct(stats, "prefix_cache_hit_rate")
        preempt = _agg_med(stats, "num_preemptions_delta", 0)
        lines.append(
            f"| {label} | `{out_tps}` | `{ttft}` | `{tpot}` | `{kv_peak}` | `{hit}` | `{preempt}` | `{agg_path.as_posix()}` |"
        )
    return "\n".join(lines)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Summarize kv-tiering-lab benchmark runs.")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-dir", help="Single run directory containing requests.jsonl & metrics.prom")
    group.add_argument("--aggregate", help="Experiment directory containing run1..runN to compute median/min/max")
    group.add_argument(
        "--compare",
        nargs="+",
        metavar="LABEL=AGG_JSON",
        help="Compare two or more aggregate.json files side by side in Markdown",
    )
    p.add_argument("--no-write", action="store_true", help="Do not write summary.json / aggregate.json")
    p.add_argument("--markdown-out", default="", help="Optional output path when using --compare")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    if args.run_dir:
        run_dir = pathlib.Path(args.run_dir)
        summary = summarize_run(run_dir)
        print_summary_table(summary)
        if not args.no_write:
            out_json = run_dir / "summary.json"
            out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"\n[summarize] Wrote {out_json}")
        return 0

    if args.compare:
        table_md = compare_aggregates(args.compare)
        print(table_md)
        if args.markdown_out:
            out_path = pathlib.Path(args.markdown_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(table_md + "\n", encoding="utf-8")
            print(f"\n[summarize] Wrote {out_path}")
        return 0

    exp_dir = pathlib.Path(args.aggregate)
    agg = aggregate_experiment(exp_dir)
    if not args.no_write:
        out_json = exp_dir / "aggregate.json"
        out_json.write_text(json.dumps(agg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n[summarize] Wrote {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

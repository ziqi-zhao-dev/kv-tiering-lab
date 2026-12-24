#!/usr/bin/env python3
"""
kv-tiering-lab: W5-DIAG Track 1 Pure No-nsys CUDA Graph Benchmark.

Measures unbiased TTFT, TPOT, E2E latency, and output throughput for SGLang
under strictly controlled synchronized waves (B=1 and B=4) WITHOUT nsys
instrumentation overhead.

Standard library only (zero third-party pip dependencies).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import pathlib
import random
import sys
import threading
import time
import urllib.parse
from typing import Any, Dict, List, Optional, Sequence


def percentile(values: Sequence[float], p: float) -> Optional[float]:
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
    return ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])


def _r(val: Optional[float], ndigits: int = 3) -> Optional[float]:
    return round(val, ndigits) if val is not None else None


def load_corpus_text(corpus_path: str) -> str:
    p = pathlib.Path(corpus_path)
    if not p.is_file():
        raise SystemExit(f"Error: corpus file not found: {p}")
    text = p.read_text(encoding="utf-8", errors="ignore").strip()
    if len(text) < 4096:
        raise SystemExit(f"Error: corpus too short: {len(text)} chars")
    return text


def build_prompt(
    corpus_text: str,
    target_tokens: int,
    chars_per_token: float,
    tag: str,
    rng: random.Random,
) -> str:
    target_chars = max(128, int(round(target_tokens * chars_per_token)))
    header = f"[BenchTag={tag} TargetTokens={target_tokens}]\n"
    suffix = "\n\nSummarize the key operational points above in plain prose:\n"
    body_need = max(64, target_chars - len(header) - len(suffix))

    n = len(corpus_text)
    start = rng.randrange(0, n)
    snap = corpus_text.find(" ", start, min(n, start + 128))
    if snap != -1:
        start = snap + 1

    parts: List[str] = []
    remaining = body_need
    pos = start
    while remaining > 0:
        take = min(remaining, n - pos)
        parts.append(corpus_text[pos : pos + take])
        remaining -= take
        pos = 0
    return header + "".join(parts) + suffix


def send_streaming_request(
    base_url: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    barrier: Optional[threading.Barrier] = None,
) -> Dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection

    payload = {
        "model": model_id,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }
    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    if barrier is not None:
        barrier.wait()

    t_send = time.perf_counter()
    t_first: Optional[float] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    chunk_tokens = 0
    error_msg: Optional[str] = None
    status_code = 0

    conn = conn_cls(host, port, timeout=timeout)
    try:
        conn.request("POST", "/v1/completions", body=body_bytes, headers=headers)
        resp = conn.getresponse()
        status_code = resp.status
        if status_code != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            error_msg = f"HTTP {status_code}: {err_body[:300]}"
        else:
            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices") or []
                if choices:
                    text_delta = choices[0].get("text")
                    if text_delta:
                        if t_first is None:
                            t_first = time.perf_counter()
                        chunk_tokens += 1
                usage = event.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens") is not None:
                        prompt_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens") is not None:
                        completion_tokens = int(usage["completion_tokens"])
                    details = usage.get("prompt_tokens_details")
                    if isinstance(details, dict) and details.get("cached_tokens") is not None:
                        cached_tokens = int(details["cached_tokens"])
    except Exception as exc:  # noqa: BLE001
        error_msg = f"{type(exc).__name__}: {exc}"
    finally:
        conn.close()

    t_end = time.perf_counter()
    if completion_tokens is None and error_msg is None:
        completion_tokens = chunk_tokens

    e2e_ms = (t_end - t_send) * 1000.0
    ttft_ms = (t_first - t_send) * 1000.0 if t_first is not None else None
    tpot_ms = (
        ((t_end - t_first) * 1000.0) / (completion_tokens - 1)
        if t_first is not None and completion_tokens is not None and completion_tokens > 1
        else None
    )

    return {
        "status": "ok" if error_msg is None else "error",
        "http_status": status_code,
        "error": error_msg,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": _r(ttft_ms, 3),
        "tpot_ms": _r(tpot_ms, 3),
        "e2e_ms": _r(e2e_ms, 3),
        "t_send": t_send,
        "t_first": t_first,
        "t_end": t_end,
    }


def run_wave(
    base_url: str,
    model_id: str,
    prompts: Sequence[str],
    max_tokens: int,
    timeout: float,
) -> Dict[str, Any]:
    bs = len(prompts)
    barrier = threading.Barrier(bs) if bs > 1 else None
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as pool:
        futs = [
            pool.submit(
                send_streaming_request,
                base_url,
                model_id,
                p,
                max_tokens,
                timeout,
                barrier,
            )
            for p in prompts
        ]
        records = [f.result() for f in futs]

    ok_recs = [r for r in records if r["status"] == "ok"]
    if len(ok_recs) != bs:
        raise RuntimeError(f"Wave failed: {records}")

    t_start = min(float(r["t_send"]) for r in ok_recs)
    t_first_min = min(float(r["t_first"]) for r in ok_recs if r["t_first"] is not None)
    t_end_max = max(float(r["t_end"]) for r in ok_recs)

    wall_s = max(1e-9, t_end_max - t_start)
    decode_wall_s = max(1e-9, t_end_max - t_first_min)
    total_out = sum(int(r["completion_tokens"]) for r in ok_recs)
    decode_out = sum(max(0, int(r["completion_tokens"]) - 1) for r in ok_recs)

    for r in ok_recs:
        r.pop("t_send", None)
        r.pop("t_first", None)
        r.pop("t_end", None)

    return {
        "batch_size": bs,
        "wall_s": _r(wall_s, 4),
        "decode_wall_s": _r(decode_wall_s, 4),
        "total_output_tokens": total_out,
        "output_tok_per_s": _r(total_out / wall_s, 2),
        "decode_tok_per_s": _r(decode_out / decode_wall_s, 2),
        "requests": ok_recs,
    }


def summarize_batch(
    base_url: str,
    model_id: str,
    corpus_text: str,
    bs: int,
    prompt_tokens: int,
    max_tokens: int,
    chars_per_token: float,
    warmup_waves: int,
    runs: int,
    waves_per_run: int,
    seed: int,
    timeout: float,
) -> Dict[str, Any]:
    rng = random.Random(seed + bs * 1009)
    for w in range(warmup_waves):
        w_prompts = [
            build_prompt(corpus_text, prompt_tokens, chars_per_token, f"warm-b{bs}-w{w}-r{i}", rng)
            for i in range(bs)
        ]
        run_wave(base_url, model_id, w_prompts, max_tokens, timeout)

    run_summaries: List[Dict[str, Any]] = []
    for run_idx in range(1, runs + 1):
        waves: List[Dict[str, Any]] = []
        ttfts: List[float] = []
        tpots: List[float] = []
        e2es: List[float] = []
        ptoks: List[int] = []
        ctoks: List[int] = []
        total_out = 0
        total_wall_s = 0.0
        total_decode_out = 0
        total_decode_s = 0.0

        for w in range(waves_per_run):
            prompts = [
                build_prompt(
                    corpus_text,
                    prompt_tokens,
                    chars_per_token,
                    f"b{bs}-run{run_idx}-w{w}-r{i}",
                    rng,
                )
                for i in range(bs)
            ]
            wave = run_wave(base_url, model_id, prompts, max_tokens, timeout)
            waves.append(wave)
            total_out += int(wave["total_output_tokens"])
            total_wall_s += float(wave["wall_s"])
            total_decode_out += sum(max(0, int(r["completion_tokens"]) - 1) for r in wave["requests"])
            total_decode_s += float(wave["decode_wall_s"])
            for r in wave["requests"]:
                ttfts.append(float(r["ttft_ms"]))
                tpots.append(float(r["tpot_ms"]))
                e2es.append(float(r["e2e_ms"]))
                if r["prompt_tokens"] is not None:
                    ptoks.append(int(r["prompt_tokens"]))
                if r["cached_tokens"] is not None:
                    ctoks.append(int(r["cached_tokens"]))

        run_summaries.append(
            {
                "run": run_idx,
                "num_waves": waves_per_run,
                "num_requests": bs * waves_per_run,
                "prompt_tokens_mean": _r(sum(ptoks) / len(ptoks), 1) if ptoks else None,
                "cached_tokens_total": sum(ctoks) if ctoks else 0,
                "ttft_p50_ms": _r(percentile(ttfts, 50), 2),
                "ttft_p99_ms": _r(percentile(ttfts, 99), 2),
                "tpot_p50_ms": _r(percentile(tpots, 50), 2),
                "tpot_p99_ms": _r(percentile(tpots, 99), 2),
                "e2e_p50_ms": _r(percentile(e2es, 50), 2),
                "output_tok_per_s": _r(total_out / total_wall_s, 2),
                "decode_tok_per_s": _r(total_decode_out / total_decode_s, 2),
                "waves": waves,
            }
        )

    def _agg(field: str) -> Dict[str, Optional[float]]:
        vals = [float(rs[field]) for rs in run_summaries if rs.get(field) is not None]
        return {
            "median": _r(percentile(vals, 50), 3),
            "min": _r(min(vals), 3) if vals else None,
            "max": _r(max(vals), 3) if vals else None,
        }

    return {
        "batch_size": bs,
        "target_prompt_tokens": prompt_tokens,
        "max_tokens": max_tokens,
        "runs": run_summaries,
        "aggregate": {
            "ttft_p50_ms": _agg("ttft_p50_ms"),
            "ttft_p99_ms": _agg("ttft_p99_ms"),
            "tpot_p50_ms": _agg("tpot_p50_ms"),
            "tpot_p99_ms": _agg("tpot_p99_ms"),
            "e2e_p50_ms": _agg("e2e_p50_ms"),
            "output_tok_per_s": _agg("output_tok_per_s"),
            "decode_tok_per_s": _agg("decode_tok_per_s"),
        },
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="W5-DIAG clean no-nsys CUDA Graph benchmark.")
    p.add_argument("--label", required=True, help="Configuration label (e.g. cg_off, cg_decode_on, cg_full_on)")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    p.add_argument("--corpus", required=True, help="Path to public annual report .txt corpus")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4])
    p.add_argument("--prompt-tokens", type=int, default=256)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--chars-per-token", type=float, default=3.8)
    p.add_argument("--warmup-waves", type=int, default=1)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--waves-per-run", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--output", required=True, help="Output JSON path")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    corpus_text = load_corpus_text(args.corpus)
    corpus_sha = hashlib.sha256(corpus_text.encode("utf-8")).hexdigest()[:16]

    report: Dict[str, Any] = {
        "label": args.label,
        "model": args.model,
        "corpus": pathlib.Path(args.corpus).name,
        "corpus_sha256_16": corpus_sha,
        "seed": args.seed,
        "prompt_tokens_target": args.prompt_tokens,
        "max_tokens": args.max_tokens,
        "runs": args.runs,
        "waves_per_run": args.waves_per_run,
        "results": {},
    }

    for bs in args.batch_sizes:
        res = summarize_batch(
            base_url=args.base_url,
            model_id=args.model,
            corpus_text=corpus_text,
            bs=bs,
            prompt_tokens=args.prompt_tokens,
            max_tokens=args.max_tokens,
            chars_per_token=args.chars_per_token,
            warmup_waves=args.warmup_waves,
            runs=args.runs,
            waves_per_run=args.waves_per_run,
            seed=args.seed,
            timeout=args.timeout,
        )
        report["results"][f"B{bs}"] = res
        agg = res["aggregate"]
        print(
            f"[clean-bench] {args.label} B={bs}: "
            f"TTFT_P50={agg['ttft_p50_ms']['median']} ms | "
            f"TPOT_P50={agg['tpot_p50_ms']['median']} ms (P99={agg['tpot_p99_ms']['median']} ms) | "
            f"out_tok/s={agg['output_tok_per_s']['median']} | "
            f"decode_tok/s={agg['decode_tok_per_s']['median']}"
        )

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[clean-bench] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

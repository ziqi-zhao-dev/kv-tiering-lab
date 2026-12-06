#!/usr/bin/env python3
"""
kv-tiering-lab: Deterministic Multi-Turn LLM Workload Generator (W1-4)

Modular workload generator built strictly on the Python standard library
(zero third-party pip dependencies) for reproducible cross-engine benchmarking
(vLLM V1 vs SGLang).

Implemented workloads (W1-4):
  - Workload A: Active context <= 50% of locked KV pool (8 sessions x 3 turns,
                ~1,536-tok prefix, concurrency=4) -> zero eviction, high prefix hit.
  - Workload B: Active context >= 300% of locked KV pool (48 sessions x 2 turns,
                ~2,048-tok prefix, round-robin, concurrency=20) -> saturates
                kv_cache_usage_perc to 1.0 and forces LRU prefix eviction.

Reserved extension hooks (per v2_4.md):
  - C  (W7):  Zipf 20/80 hot-prefix workload
  - E1 (W7):  Cross-instance alternating KV sharing
  - E2 (W12): Multi-tier HBM->DRAM->NVMe eviction overflow
  - D  (W17): Mixed prefill-heavy / decode-heavy tail-latency preemption
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import hashlib
import http.client
import json
import os
import pathlib
import random
import sys
import threading
import time
import urllib.parse
from typing import Callable, Dict, List, Optional, Tuple


# ==============================================================================
# 1. Data Models & Modular Workload Config
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class WorkloadConfig:
    name: str
    num_sessions: int
    turns_per_session: int
    prefix_tokens: int
    max_tokens: int
    concurrency: int
    schedule_order: str  # "round_robin" (default) or "per_session"


@dataclasses.dataclass(frozen=True)
class RequestSpec:
    request_id: int
    session_id: int
    turn: int
    workload: str
    prompt: str
    prompt_sha256: str
    est_prompt_tokens: int
    max_tokens: int


DEFAULT_WORKLOADS: Dict[str, WorkloadConfig] = {
    # Locked KV pool C_kv = 32,768 tokens (512 blocks x 64)
    # Load A: 8 sessions * ~1,920 tok = ~15,360 tok (46.9% <= 50% C_kv)
    "A": WorkloadConfig(
        name="A",
        num_sessions=8,
        turns_per_session=3,
        prefix_tokens=1536,
        max_tokens=128,
        concurrency=4,
        schedule_order="round_robin",
    ),
    # Load B: 48 sessions * ~2,304 tok = ~110,592 tok (337.5% >= 300% C_kv)
    # Concurrency 20 * 2,304 = ~46,080 > 32,768 -> drives kv_cache_usage_perc -> 1.0
    "B": WorkloadConfig(
        name="B",
        num_sessions=48,
        turns_per_session=2,
        prefix_tokens=2048,
        max_tokens=128,
        concurrency=20,
        schedule_order="round_robin",
    ),
}

EXTRACTION_QUESTIONS: List[str] = [
    "Based solely on the annual report excerpt above, summarize the key revenue drivers and year-over-year operating performance.",
    "Based solely on the annual report excerpt above, list the primary risk factors, capital expenditure priorities, and cash flow trends.",
    "Based solely on the annual report excerpt above, identify management's outlook on R&D investment, margin pressure, and segment growth.",
]


# ==============================================================================
# 2. Deterministic Public Annual Report Corpus Loader
# ==============================================================================

def _build_synthetic_public_corpus(min_chars: int = 400_000) -> Tuple[str, str]:
    """Deterministic offline-only fallback corpus for dry-run / CI verification.

    Real benchmark runs (W1-6+) MUST pass --corpus pointing to publicly
    disclosed listed-company annual report plain-text files (e.g. SEC 10-K
    or CNINFO public filings).
    """
    base_paragraphs = [
        (
            "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations. "
            "During the fiscal year, consolidated revenue grew across cloud infrastructure, enterprise software, "
            "and data center compute platforms as enterprise customers expanded long-term capacity commitments. "
            "Gross margin reflected disciplined supply chain execution partially offset by accelerated depreciation "
            "on newly deployed server clusters and high-speed networking interconnects."
        ),
        (
            "Liquidity and Capital Resources. Cash flows from operating activities remained resilient due to "
            "higher operating income and improved working capital turnover across accounts receivable and inventory. "
            "Capital expenditures focused primarily on expanding hyperscale data center capacity, liquid-cooled "
            "compute racks, NVMe storage tiers, and regional fiber backbones to support sustained workload demand."
        ),
        (
            "Risk Factors and Supply Concentration. Operating results may fluctuate significantly based on "
            "semiconductor wafer availability, advanced packaging throughput, regulatory export controls, and "
            "foreign currency exchange volatility across international reporting segments. Rapid transitions in "
            "model architectures and memory bandwidth utilization require continuous engineering investment."
        ),
        (
            "Research and Development Overview. Engineering teams prioritized runtime scheduling efficiency, "
            "distributed memory pooling, quantization accuracy preservation, and fault-tolerant cluster orchestration "
            "to lower total cost of ownership per generated unit while maintaining strict service-level latency targets."
        ),
    ]
    chunks: List[str] = []
    idx = 0
    total = 0
    while total < min_chars:
        para = f"[Section {idx:04d}] " + base_paragraphs[idx % len(base_paragraphs)]
        chunks.append(para)
        total += len(para) + 2
        idx += 1
    text = "\n\n".join(chunks)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return text, f"synthetic_smoke:{digest}"


def load_corpus(corpus_path: Optional[str], allow_synthetic: bool) -> Tuple[str, str]:
    """Load public annual report text from a file or directory deterministically."""
    if not corpus_path:
        if not allow_synthetic:
            raise SystemExit(
                "Error: --corpus <file_or_dir> is required for benchmark runs "
                "(use publicly disclosed listed-company annual report .txt files). "
                "For offline smoke/hash checks only, pass --allow-synthetic-corpus."
            )
        return _build_synthetic_public_corpus()

    p = pathlib.Path(corpus_path)
    if not p.exists():
        raise SystemExit(f"Error: corpus path does not exist: {p}")

    files: List[pathlib.Path]
    if p.is_file():
        files = [p]
    else:
        files = sorted(f for f in p.rglob("*.txt") if f.is_file())
        if not files:
            raise SystemExit(f"Error: no .txt files found under corpus directory: {p}")

    parts: List[str] = []
    hasher = hashlib.sha256()
    for f in files:
        raw = f.read_text(encoding="utf-8", errors="ignore").strip()
        if raw:
            parts.append(raw)
            hasher.update(f.name.encode("utf-8"))
            hasher.update(raw.encode("utf-8"))

    corpus_text = "\n\n".join(parts)
    if len(corpus_text) < 2000:
        raise SystemExit("Error: corpus text is too short (<2000 chars) to slice unique session prefixes.")

    source_tag = f"file:{p.name}:{hasher.hexdigest()[:16]}"
    return corpus_text, source_tag


def slice_deterministic_prefix(
    corpus_text: str,
    session_id: int,
    target_tokens: int,
    chars_per_token: float,
    rng: random.Random,
) -> str:
    """Slice a deterministic, session-unique long prefix from the public corpus."""
    target_chars = max(256, int(round(target_tokens * chars_per_token)))
    header = (
        f"[Public Annual Report Excerpt | Session {session_id:03d} | "
        f"TargetPrefixTokens={target_tokens}]\n"
    )
    body_need = max(128, target_chars - len(header))

    # Wrap corpus cleanly if needed while starting from a deterministic seeded offset
    n = len(corpus_text)
    start = rng.randrange(0, n)
    # Snap start forward to a whitespace/newline boundary for clean text slicing
    snap = corpus_text.find(" ", start, min(n, start + 128))
    if snap != -1:
        start = snap + 1

    buf: List[str] = []
    remaining = body_need
    pos = start
    while remaining > 0:
        take = min(remaining, n - pos)
        buf.append(corpus_text[pos : pos + take])
        remaining -= take
        pos = 0  # wrap around cleanly if corpus is shorter than slice

    return header + "".join(buf)


# ==============================================================================
# 3. Workload Builders (Registry Pattern for W7/W12/W17 Extensibility)
# ==============================================================================

def build_standard_ab_requests(
    cfg: WorkloadConfig,
    corpus_text: str,
    seed: int,
    chars_per_token: float,
) -> List[RequestSpec]:
    """Build deterministic multi-turn request specs for Workload A or B.

    Design invariant:
      Every turn of session_k shares the exact byte-identical long prefix
      `prefix_k` (plus deterministic cumulative prior turn questions), so:
      1) Two runs with identical args & seed yield 100% identical prompt SHA-256.
      2) Turn 2 / Turn 3 maximize deterministic prefix-cache reuse when blocks
         remain resident (Workload A) and expose eviction misses when pushed out
         by round-robin overflow (Workload B).
    """
    rng = random.Random(seed)
    session_prefixes: List[str] = [
        slice_deterministic_prefix(
            corpus_text=corpus_text,
            session_id=sid,
            target_tokens=cfg.prefix_tokens,
            chars_per_token=chars_per_token,
            rng=rng,
        )
        for sid in range(cfg.num_sessions)
    ]

    specs: List[RequestSpec] = []
    req_id = 0

    if cfg.schedule_order == "round_robin":
        pairs = [
            (turn, sid)
            for turn in range(1, cfg.turns_per_session + 1)
            for sid in range(cfg.num_sessions)
        ]
    elif cfg.schedule_order == "per_session":
        pairs = [
            (turn, sid)
            for sid in range(cfg.num_sessions)
            for turn in range(1, cfg.turns_per_session + 1)
        ]
    else:
        raise ValueError(f"Unsupported schedule_order: {cfg.schedule_order}")

    for turn, sid in pairs:
        prompt_parts = [session_prefixes[sid], "\n\n"]
        # Cumulative deterministic question history so each turn extends the same prefix
        for prev_t in range(1, turn):
            q_prev = EXTRACTION_QUESTIONS[(prev_t - 1) % len(EXTRACTION_QUESTIONS)]
            prompt_parts.append(f"[Turn {prev_t} Question]: {q_prev}\n")
            prompt_parts.append(
                f"[Turn {prev_t} Note]: Completed extraction pass {prev_t} for session {sid:03d}.\n\n"
            )
        q_cur = EXTRACTION_QUESTIONS[(turn - 1) % len(EXTRACTION_QUESTIONS)]
        prompt_parts.append(f"[Turn {turn} Question]: {q_cur}\n[Answer]: ")

        prompt = "".join(prompt_parts)
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        est_tokens = int(round(len(prompt) / chars_per_token))
        specs.append(
            RequestSpec(
                request_id=req_id,
                session_id=sid,
                turn=turn,
                workload=cfg.name,
                prompt=prompt,
                prompt_sha256=prompt_sha,
                est_prompt_tokens=est_tokens,
                max_tokens=cfg.max_tokens,
            )
        )
        req_id += 1

    return specs


def _unimplemented_workload(name: str, target_week: str) -> Callable[..., List[RequestSpec]]:
    def _builder(*_args, **_kwargs) -> List[RequestSpec]:
        raise NotImplementedError(
            f"Workload '{name}' is reserved for {target_week} per v2_4.md (incremental extension)."
        )
    return _builder


WORKLOAD_BUILDERS: Dict[str, Callable[..., List[RequestSpec]]] = {
    "A": build_standard_ab_requests,
    "B": build_standard_ab_requests,
    "C": _unimplemented_workload("C", "W7"),
    "E1": _unimplemented_workload("E1", "W7"),
    "E2": _unimplemented_workload("E2", "W12"),
    "D": _unimplemented_workload("D", "W17"),
}


# ==============================================================================
# 4. OpenAI-Compatible SSE Streaming Client (TTFT / TPOT / E2E Measurement)
# ==============================================================================

def resolve_model_id(base_url: str, timeout: float = 15.0) -> str:
    parsed = urllib.parse.urlparse(base_url)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), timeout=timeout)
    try:
        conn.request("GET", "/v1/models")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"GET /v1/models failed: HTTP {resp.status}: {body[:200]}")
        data = json.loads(body).get("data") or []
        if not data:
            raise RuntimeError("GET /v1/models returned empty data list")
        return str(data[0]["id"])
    finally:
        conn.close()


def send_streaming_completion(
    base_url: str,
    model_id: str,
    spec: RequestSpec,
    ignore_eos: bool,
    timeout: float,
) -> Dict[str, object]:
    """Send one streaming POST /v1/completions request and measure TTFT/TPOT/E2E."""
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection

    payload = {
        "model": model_id,
        "prompt": spec.prompt,
        "max_tokens": spec.max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": ignore_eos,
    }
    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }

    t_wall_start = time.time()
    t_send = time.perf_counter()
    t_first_token: Optional[float] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    chunk_tokens_fallback = 0
    finish_reason: Optional[str] = None
    error_msg: Optional[str] = None
    status_code: int = 0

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
                    choice0 = choices[0]
                    text_delta = choice0.get("text")
                    if text_delta:
                        if t_first_token is None:
                            t_first_token = time.perf_counter()
                        chunk_tokens_fallback += 1
                    if choice0.get("finish_reason") is not None:
                        finish_reason = str(choice0["finish_reason"])

                usage = event.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens") is not None:
                        prompt_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens") is not None:
                        completion_tokens = int(usage["completion_tokens"])
                    details = usage.get("prompt_tokens_details")
                    if isinstance(details, dict) and details.get("cached_tokens") is not None:
                        cached_tokens = int(details["cached_tokens"])
                    elif usage.get("cached_tokens") is not None:
                        cached_tokens = int(usage["cached_tokens"])
    except Exception as exc:  # noqa: BLE001
        error_msg = f"{type(exc).__name__}: {exc}"
    finally:
        conn.close()

    t_end = time.perf_counter()

    # Fallback token count if an engine omits stream usage chunk
    if completion_tokens is None and error_msg is None:
        completion_tokens = chunk_tokens_fallback

    e2e_ms = (t_end - t_send) * 1000.0
    ttft_ms = (t_first_token - t_send) * 1000.0 if t_first_token is not None else None
    tpot_ms: Optional[float] = None
    if t_first_token is not None and completion_tokens is not None and completion_tokens > 1:
        tpot_ms = ((t_end - t_first_token) * 1000.0) / (completion_tokens - 1)

    return {
        "request_id": spec.request_id,
        "session_id": spec.session_id,
        "turn": spec.turn,
        "workload": spec.workload,
        "prompt_sha256": spec.prompt_sha256,
        "est_prompt_tokens": spec.est_prompt_tokens,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "ttft_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
        "tpot_ms": round(tpot_ms, 3) if tpot_ms is not None else None,
        "e2e_ms": round(e2e_ms, 3),
        "finish_reason": finish_reason,
        "status": "ok" if error_msg is None else "error",
        "http_status": status_code,
        "error": error_msg,
        "t_wall_start": round(t_wall_start, 3),
    }


# ==============================================================================
# 5. Concurrent Runner with Per-Session Causal Turn Dependency
# ==============================================================================

def run_workload(
    specs: List[RequestSpec],
    base_url: str,
    model_id: str,
    concurrency: int,
    ignore_eos: bool,
    timeout: float,
    output_path: pathlib.Path,
) -> List[Dict[str, object]]:
    """Execute requests up to `concurrency` in-flight while guaranteeing Turn t+1
    of session_k never starts before Turn t of session_k completes."""
    turn_events: Dict[Tuple[int, int], threading.Event] = {
        (s.session_id, s.turn): threading.Event() for s in specs
    }
    write_lock = threading.Lock()
    results: List[Dict[str, object]] = []

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fout:
        def _worker(spec: RequestSpec) -> Dict[str, object]:
            if spec.turn > 1:
                prev_ev = turn_events.get((spec.session_id, spec.turn - 1))
                if prev_ev is not None:
                    prev_ev.wait()
            try:
                rec = send_streaming_completion(
                    base_url=base_url,
                    model_id=model_id,
                    spec=spec,
                    ignore_eos=ignore_eos,
                    timeout=timeout,
                )
            finally:
                turn_events[(spec.session_id, spec.turn)].set()

            with write_lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            return rec

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(_worker, s) for s in specs]
            for fut in concurrent.futures.as_completed(futures):
                results.append(fut.result())
        elapsed = time.perf_counter() - t0

    results.sort(key=lambda r: int(r["request_id"]))
    ok_cnt = sum(1 for r in results if r["status"] == "ok")
    err_cnt = len(results) - ok_cnt
    print(
        f"[loadgen] Finished {len(results)} requests (ok={ok_cnt}, err={err_cnt}) "
        f"in {elapsed:.2f}s -> {output_path}"
    )
    return results


# ==============================================================================
# 6. CLI Entrypoint
# ==============================================================================

def compute_manifest_sha256(specs: List[RequestSpec]) -> str:
    h = hashlib.sha256()
    for s in specs:
        h.update(f"{s.request_id}:{s.session_id}:{s.turn}:{s.prompt_sha256}\n".encode("utf-8"))
    return h.hexdigest()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Deterministic multi-turn LLM workload generator (W1-4: Workloads A & B)."
    )
    p.add_argument("--workload", choices=sorted(WORKLOAD_BUILDERS.keys()), required=True)
    p.add_argument("--base-url", default="http://localhost:8000", help="OpenAI-compatible server URL")
    p.add_argument("--model", default="", help="Model ID (auto-detected from /v1/models if omitted)")
    p.add_argument("--corpus", default="", help="Path to public annual report .txt file or directory")
    p.add_argument(
        "--allow-synthetic-corpus",
        action="store_true",
        help="Allow deterministic synthetic public-style corpus (for dry-run/CI verification only)",
    )
    p.add_argument("--seed", type=int, default=42, help="Fixed RNG seed for deterministic prompt slicing")
    p.add_argument(
        "--chars-per-token",
        type=float,
        default=3.8,
        help="Approx chars/token for prefix sizing (English ~3.8, Chinese ~1.4)",
    )
    p.add_argument("--num-sessions", type=int, default=None, help="Override workload default num_sessions")
    p.add_argument("--turns", type=int, default=None, help="Override workload default turns_per_session")
    p.add_argument("--prefix-tokens", type=int, default=None, help="Override workload default prefix_tokens")
    p.add_argument("--max-tokens", type=int, default=None, help="Override workload default max_tokens")
    p.add_argument("--concurrency", type=int, default=None, help="Override workload default concurrency")
    p.add_argument(
        "--no-ignore-eos",
        action="store_true",
        help="Allow early EOS stop (default sets ignore_eos=true for uniform decode lengths)",
    )
    p.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds")
    p.add_argument("--output", default="", help="Output path for requests.jsonl")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Build prompt schedule and print deterministic SHA-256 manifest without sending HTTP requests",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    builder = WORKLOAD_BUILDERS[args.workload]

    if args.workload not in DEFAULT_WORKLOADS:
        # Triggers clear NotImplementedError for W7/W12/W17 placeholders
        builder()
        return 1

    base_cfg = DEFAULT_WORKLOADS[args.workload]
    cfg = WorkloadConfig(
        name=base_cfg.name,
        num_sessions=args.num_sessions if args.num_sessions is not None else base_cfg.num_sessions,
        turns_per_session=args.turns if args.turns is not None else base_cfg.turns_per_session,
        prefix_tokens=args.prefix_tokens if args.prefix_tokens is not None else base_cfg.prefix_tokens,
        max_tokens=args.max_tokens if args.max_tokens is not None else base_cfg.max_tokens,
        concurrency=args.concurrency if args.concurrency is not None else base_cfg.concurrency,
        schedule_order=base_cfg.schedule_order,
    )

    corpus_text, corpus_source = load_corpus(args.corpus or None, args.allow_synthetic_corpus)
    specs = builder(cfg, corpus_text, args.seed, args.chars_per_token)
    manifest_sha = compute_manifest_sha256(specs)

    print(
        f"[loadgen] workload={cfg.name} sessions={cfg.num_sessions} turns={cfg.turns_per_session} "
        f"requests={len(specs)} prefix_tok~={cfg.prefix_tokens} max_tok={cfg.max_tokens} "
        f"concurrency={cfg.concurrency} seed={args.seed}"
    )
    print(f"[loadgen] corpus_source={corpus_source}")
    print(f"[loadgen] prompt_manifest_sha256={manifest_sha}")

    if args.dry_run:
        # Print first 3 and last 1 prompt hashes as deterministic spot check
        sample_indices = sorted(set([0, 1, 2, len(specs) - 1]))
        for idx in sample_indices:
            if 0 <= idx < len(specs):
                s = specs[idx]
                print(
                    f"  req#{s.request_id:03d} sess={s.session_id:02d} turn={s.turn} "
                    f"est_tok={s.est_prompt_tokens} sha256={s.prompt_sha256[:16]}"
                )
        return 0

    model_id = args.model or resolve_model_id(args.base_url)
    output_path = pathlib.Path(
        args.output or f"results/week01/workload_{cfg.name.lower()}/requests.jsonl"
    )
    print(f"[loadgen] target={args.base_url} model={model_id} ignore_eos={not args.no_ignore_eos}")

    results = run_workload(
        specs=specs,
        base_url=args.base_url,
        model_id=model_id,
        concurrency=cfg.concurrency,
        ignore_eos=not args.no_ignore_eos,
        timeout=args.timeout,
        output_path=output_path,
    )
    return 0 if all(r["status"] == "ok" for r in results) else 2


if __name__ == "__main__":
    sys.exit(main())

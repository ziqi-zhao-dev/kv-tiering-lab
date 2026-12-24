#!/usr/bin/env python3
"""
kv-tiering-lab: W4-DIAG & W5-DIAG Nsight Systems SQLite Quantitative Analyzer.

Reads nsys 2026.4.1 exported SQLite databases directly (standard library sqlite3)
to produce reproducible, self-consistent per-step timeline metrics:
  - Exact Prefill vs Decode segmentation (separating multi-batch B=4 Prefills
    from the 23 Decode steps; anchoring node-mode steps by graph correlationId
    so post-lm_head graph kernels never straddle step boundaries)
  - Both 23-step decode means AND steady-state decode medians (explicitly separated)
  - Interval-merged GPU active time, inter-kernel gap, and graph-to-graph gap
  - Host Runtime API stats (global + decode-only launch latency across
    cudaLaunchKernelExC, cudaLaunchKernel, cuLaunchKernelEx, and cudaGraphLaunch)
  - D2H memcpy forensic detail (copyKind, dstKind pageable vs pinned, GPU DMA us,
    and host blocking duration via correlationId join)
  - Consistent 5-bucket GPU kernel breakdown (keeping store_kvcache in bucket 5
    for both kernel count and time across B=1 and B=4)

Zero third-party dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sqlite3
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple


def percentile(values: Sequence[float], p: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 1:
        return ordered[0]
    rank = (p / 100.0) * (n - 1)
    lo, hi = int(math.floor(rank)), int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])


def _r(val: Optional[float], ndigits: int = 3) -> Optional[float]:
    return round(val, ndigits) if val is not None else None


def merge_intervals(intervals: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))
    merged: List[Tuple[int, int]] = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def bucket_kernel(name: str) -> str:
    low = name.lower()
    if "marlin" in low:
        return "awq_marlin_linear"
    if (
        "gemv" in low
        or "gemm" in low
        or "cutlass_80_tensorop" in low
        or "cutlass_80_wmma" in low
        or "ampere_fp16" in low
        or "ada_" in low
        or "sm80_xmma" in low
        or "cublas" in low
    ):
        return "fp16_gemm_gemv_lmhead"
    if "flashinfer" in low and (
        "prefill" in low
        or "decode" in low
        or "attention" in low
        or "paged" in low
        or "ragged" in low
        or "cascade" in low
        or "mergestates" in low
        or "merge_states" in low
    ):
        return "attention_flashinfer"
    if (
        "store_kvcache" in low
        or "kv_indices" in low
        or "req_to_token" in low
        or "sampling" in low
        or "topk" in low
        or "topp" in low
        or "argmax" in low
        or "softmax" in low
        or "embedding" in low
        or "index" in low
        or "gather" in low
        or "copy" in low
        or "scan" in low
        or "radix" in low
        or "clamp_position" in low
        or "softcap" in low
        or "compute_position" in low
    ):
        return "kv_sampling_meta_misc"
    if (
        "rmsnorm" in low
        or "rope" in low
        or "rotary" in low
        or "act_and_mul" in low
        or "silu" in low
        or "elementwise" in low
        or "fused_add" in low
    ):
        return "elementwise_norm_rope_act"
    return "kv_sampling_meta_misc"


def analyze_sqlite(sqlite_path: pathlib.Path, label: str) -> Dict[str, Any]:
    con = sqlite3.connect(str(sqlite_path))
    cur = con.cursor()
    tables = {r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    # 1. Load Runtime API records first so GRAPH_TRACE can be filtered to the active
    #    cudaProfilerApi window (nsys 2026.4.1 retains start < 0 pre-capture replays).
    runtime_by_corr: Dict[int, Tuple[int, int, str]] = {}
    api_stats: Dict[str, List[int]] = {}
    runtime_rows: List[Tuple[int, int, str]] = []
    if "CUPTI_ACTIVITY_KIND_RUNTIME" in tables:
        for start, end, corr_id, name in cur.execute(
            """
            SELECT r.start, r.end, r.correlationId, COALESCE(s.value, 'unknown')
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            LEFT JOIN StringIds s ON r.nameId = s.id
            ORDER BY r.start
            """
        ):
            s_i, e_i, c_i = int(start), int(end), int(corr_id)
            norm_name = str(name).split("_v")[0]
            api_stats.setdefault(norm_name, []).append(e_i - s_i)
            runtime_by_corr[c_i] = (s_i, e_i, norm_name)
            runtime_rows.append((s_i, e_i, norm_name))

    # 2. Load GPU kernels (in nsys 2026.4.1, eager kernels store graphId IS NULL -> normalize to 0)
    kernels: List[Dict[str, Any]] = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
        cols = {r[1] for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        graph_sel = "COALESCE(k.graphId, 0)" if "graphId" in cols else "0"
        sql = f"""
            SELECT k.start, k.end, k.streamId, k.correlationId, {graph_sel},
                   COALESCE(sd.value, ss.value, 'unknown') AS name
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            LEFT JOIN StringIds sd ON k.demangledName = sd.id
            LEFT JOIN StringIds ss ON k.shortName = ss.id
            ORDER BY k.start
        """
        for start, end, stream_id, corr_id, graph_id, name in cur.execute(sql):
            s_i, e_i = int(start), int(end)
            nm = str(name)
            kernels.append({
                "kind": "kernel",
                "start": s_i,
                "end": e_i,
                "dur": e_i - s_i,
                "streamId": int(stream_id),
                "correlationId": int(corr_id),
                "graphId": int(graph_id),
                "name": nm,
                "bucket": bucket_kernel(nm),
            })

    # 3. Load GRAPH_TRACE table (--cuda-graph-trace=graph mode), filtering out pre-capture start < 0
    graph_traces: List[Dict[str, Any]] = []
    graph_traces_raw_cnt = 0
    graph_table = next(
        (c for c in ("CUPTI_ACTIVITY_KIND_GRAPH_TRACE", "CUPTI_ACTIVITY_KIND_CUDA_GRAPH_TRACE") if c in tables),
        None,
    )
    if graph_table:
        g_cols = {r[1] for r in cur.execute(f"PRAGMA table_info({graph_table})")}
        if "start" in g_cols and "end" in g_cols:
            sel = [
                "start",
                "end",
                "streamId" if "streamId" in g_cols else "0",
                "correlationId" if "correlationId" in g_cols else "0",
                "COALESCE(graphId, 0)" if "graphId" in g_cols else "0",
            ]
            for start, end, stream_id, corr_id, graph_id in cur.execute(
                f"SELECT {', '.join(sel)} FROM {graph_table} ORDER BY start"
            ):
                graph_traces_raw_cnt += 1
                s_i, e_i, c_i = int(start), int(end), int(corr_id)
                if s_i < 0:
                    continue
                if runtime_by_corr and c_i not in runtime_by_corr:
                    continue
                graph_traces.append({
                    "kind": "graph_trace",
                    "start": s_i,
                    "end": e_i,
                    "dur": e_i - s_i,
                    "streamId": int(stream_id),
                    "correlationId": c_i,
                    "graphId": int(graph_id),
                    "name": f"CUDA_GRAPH_REPLAY(id={int(graph_id)})",
                    "bucket": "cuda_graph_whole_replay",
                })

    # 4. Load memcpy summary + D2H dstKind forensic audit (copyKind=2 -> D2H, dstKind=0 -> Pageable)
    memcpy_summary: Dict[int, Dict[str, Any]] = {}
    d2h_detail: Dict[str, Any] = {}
    if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
        m_cols = {r[1] for r in cur.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_MEMCPY)")}
        for copy_kind, cnt, total_bytes, total_ns in cur.execute(
            "SELECT copyKind, COUNT(*), SUM(bytes), SUM(end - start) FROM CUPTI_ACTIVITY_KIND_MEMCPY GROUP BY copyKind"
        ):
            memcpy_summary[int(copy_kind)] = {
                "calls": int(cnt),
                "total_bytes": int(total_bytes or 0),
                "total_ms": _r((total_ns or 0) / 1e6, 3),
                "avg_gpu_us": _r(((total_ns or 0) / cnt) / 1e3, 3) if cnt else None,
            }
        if "dstKind" in m_cols and "correlationId" in m_cols:
            d2h_rows = list(
                cur.execute(
                    """
                    SELECT m.dstKind, m.bytes, (m.end - m.start) AS gpu_ns, (r.end - r.start) AS host_ns
                    FROM CUPTI_ACTIVITY_KIND_MEMCPY m
                    LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON m.correlationId = r.correlationId
                    WHERE m.copyKind = 2
                    """
                )
            )
            if d2h_rows:
                dst_counts: Dict[str, int] = {}
                gpu_us_list: List[float] = []
                host_us_list: List[float] = []
                small_8b_gpu_us: List[float] = []
                small_8b_host_ms: List[float] = []
                for dst_k, nbytes, g_ns, h_ns in d2h_rows:
                    key = str(dst_k)
                    dst_counts[key] = dst_counts.get(key, 0) + 1
                    gpu_us_list.append(g_ns / 1e3)
                    if h_ns is not None:
                        host_us_list.append(h_ns / 1e3)
                    if int(nbytes) == 8:
                        small_8b_gpu_us.append(g_ns / 1e3)
                        if h_ns is not None:
                            small_8b_host_ms.append(h_ns / 1e6)
                d2h_detail = {
                    "total_d2h_calls": len(d2h_rows),
                    "dstKind_counts": dst_counts,
                    "all_d2h_avg_gpu_us": _r(sum(gpu_us_list) / len(gpu_us_list), 3),
                    "all_d2h_med_gpu_us": _r(percentile(gpu_us_list, 50), 3),
                    "bytes_8_calls": len(small_8b_gpu_us),
                    "bytes_8_med_gpu_us": _r(percentile(small_8b_gpu_us, 50), 3),
                    "bytes_8_avg_gpu_us": _r(sum(small_8b_gpu_us) / len(small_8b_gpu_us), 3) if small_8b_gpu_us else None,
                    "bytes_8_med_host_ms": _r(percentile(small_8b_host_ms, 50), 3),
                    "bytes_8_max_host_ms": _r(max(small_8b_host_ms), 3) if small_8b_host_ms else None,
                }

    # 5. Load OSRT top syscalls & NVTX summary
    osrt_top: List[Dict[str, Any]] = []
    if "OSRT_API" in tables:
        for name, cnt, total_ns, avg_ns in cur.execute(
            """
            SELECT COALESCE(s.value, 'unknown'), COUNT(*), SUM(o.end - o.start), AVG(o.end - o.start)
            FROM OSRT_API o LEFT JOIN StringIds s ON o.nameId = s.id
            GROUP BY o.nameId ORDER BY SUM(o.end - o.start) DESC LIMIT 10
            """
        ):
            osrt_top.append({
                "name": str(name),
                "calls": int(cnt),
                "total_ms": _r(total_ns / 1e6, 3),
                "avg_us": _r(avg_ns / 1e3, 2),
            })

    nvtx_summary: List[Dict[str, Any]] = []
    if "NVTX_EVENTS" in tables:
        for text, cnt, total_ns, avg_ns in cur.execute(
            """
            SELECT COALESCE(n.text, s.value, 'unnamed') AS label,
                   COUNT(*),
                   SUM(CASE WHEN n.end > n.start THEN n.end - n.start ELSE 0 END),
                   AVG(CASE WHEN n.end > n.start THEN n.end - n.start ELSE NULL END)
            FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
            WHERE n.end IS NOT NULL AND n.end > n.start
            GROUP BY label ORDER BY SUM(n.end - n.start) DESC LIMIT 40
            """
        ):
            nvtx_summary.append({
                "label": str(text),
                "instances": int(cnt),
                "total_ms": _r((total_ns or 0) / 1e6, 3),
                "avg_us": _r((avg_ns or 0) / 1e3, 2) if avg_ns is not None else None,
            })

    con.close()

    # 6. Combine timeline items and compute global GPU occupancy
    timeline_items = sorted(kernels + graph_traces, key=lambda x: (x["start"], x["end"]))
    merged_all = merge_intervals([(it["start"], it["end"]) for it in timeline_items])
    total_span_ns = (merged_all[-1][1] - merged_all[0][0]) if merged_all else 0
    total_active_ns = sum(e - s for s, e in merged_all)

    # 7. Exact step boundary segmentation by profiling mode:
    #    - graph mode (has graph_traces with dur >= 10ms): each Decode step is anchored by
    #      a whole-step Decode graph replay [g.start, g.end]; Prefill is everything before decode[0].
    #    - node mode (has graphId > 0 kernels): each Decode step is anchored by grouping
    #      graphId > 0 kernels by correlationId (exact 1:1 with cudaGraphLaunch, avoiding
    #      post-lm_head softcap_inplace_logits_kernel straddling!); Prefill is before decode[0].
    #    - eager mode (no graphs): each forward pass ends at an lm_head kernel (dur >= 2ms);
    #      Prefill batches are identified by having Ragged Prefill Attention kernels inside them
    #      (separates 1+3 B=4 dual Prefills cleanly from the 23 Decode steps!).
    decode_graph_replays = [g for g in graph_traces if g["dur"] >= 10_000_000]
    prefill_graph_frags = [g for g in graph_traces if g["dur"] < 10_000_000]
    node_graph_kernels = [k for k in kernels if k["graphId"] > 0]

    decode_anchors: List[Tuple[int, int, int]] = []  # (anchor_start, anchor_end, graph_id)
    mode_detected = "eager"
    if decode_graph_replays:
        mode_detected = "graph"
        for g in decode_graph_replays:
            decode_anchors.append((g["start"], g["end"], g["graphId"]))
    elif node_graph_kernels:
        mode_detected = "node"
        by_corr: Dict[int, List[Dict[str, Any]]] = {}
        for k in node_graph_kernels:
            by_corr.setdefault(k["correlationId"], []).append(k)
        groups = sorted(
            (min(x["start"] for x in ks), max(x["end"] for x in ks), ks[0]["graphId"])
            for ks in by_corr.values()
        )
        decode_anchors = list(groups)
    else:
        mode_detected = "eager"
        lm_markers = [
            k for k in kernels if k["bucket"] == "fp16_gemm_gemv_lmhead" and k["dur"] >= 2_000_000
        ]
        # Partition into candidate forward windows ending at each lm_head
        # Any window containing a Ragged Prefill Attention kernel is a Prefill batch
        prev_end = timeline_items[0]["start"] if timeline_items else 0
        for lm in lm_markers:
            win_ks = [k for k in kernels if k["start"] >= prev_end and k["end"] <= lm["end"]]
            is_prefill = any("ragged" in k["name"].lower() for k in win_ks)
            if not is_prefill:
                decode_anchors.append((prev_end, lm["end"], 0))
            prev_end = lm["end"]

    first_decode_start = decode_anchors[0][0] if decode_anchors else (timeline_items[-1]["end"] if timeline_items else 0)

    # Graph-to-graph gap stats (for graph & node modes)
    g2g_gaps_ms: List[float] = []
    if mode_detected in ("graph", "node") and len(decode_anchors) >= 2:
        for i in range(1, len(decode_anchors)):
            g2g_gaps_ms.append(max(0.0, (decode_anchors[i][0] - decode_anchors[i - 1][1]) / 1e6))

    # Build contiguous step windows covering all Decode steps without boundary leakage:
    # For step i (0..N-1), window spans [prev_anchor_end, anchor_i.end] (for i==0, starts
    # right after the last prefill kernel before decode_anchors[0], i.e., first_decode_start).
    prefill_items = [it for it in timeline_items if it["end"] <= first_decode_start]
    prefill_lm_count = sum(
        1 for it in prefill_items if it["kind"] == "kernel" and it["bucket"] == "fp16_gemm_gemv_lmhead" and it["dur"] >= 2_000_000
    )

    def summarize_window(t_start: int, t_end: int, step_idx: int, anchor_span: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
        win_items = [it for it in timeline_items if it["start"] >= t_start and it["end"] <= t_end]
        win_kernels = [it for it in win_items if it["kind"] == "kernel"]
        win_graphs = [it for it in win_items if it["kind"] == "graph_trace"]
        win_intervals = merge_intervals([(it["start"], it["end"]) for it in win_items])
        gpu_active_ns = sum(e - s for s, e in win_intervals)
        wall_ns = max(0, t_end - t_start)
        total_idle_ns = max(0, wall_ns - gpu_active_ns)

        gaps_ns: List[int] = []
        if win_intervals and win_intervals[0][0] > t_start:
            gaps_ns.append(win_intervals[0][0] - t_start)
        for j in range(1, len(win_intervals)):
            g = win_intervals[j][0] - win_intervals[j - 1][1]
            if g > 0:
                gaps_ns.append(g)
        if win_intervals and t_end > win_intervals[-1][1]:
            gaps_ns.append(t_end - win_intervals[-1][1])
        max_gap_ns = max(gaps_ns) if gaps_ns else 0
        intra_gap_ns = max(0, sum(gaps_ns) - max_gap_ns)

        # Intra-graph node gap (strictly inside graphId > 0 nodes of this step)
        in_graph_ks = [k for k in win_kernels if k["graphId"] > 0]
        in_graph_intervals = merge_intervals([(k["start"], k["end"]) for k in in_graph_ks])
        in_graph_span_ns = (in_graph_intervals[-1][1] - in_graph_intervals[0][0]) if in_graph_intervals else 0
        in_graph_active_ns = sum(e - s for s, e in in_graph_intervals)
        in_graph_gap_ns = max(0, in_graph_span_ns - in_graph_active_ns)

        bucket_ns: Dict[str, int] = {}
        bucket_cnt: Dict[str, int] = {}
        out_graph_ns = 0
        out_graph_cnt = 0
        queue_times_us: List[float] = []

        for k in win_kernels:
            b = k["bucket"]
            bucket_ns[b] = bucket_ns.get(b, 0) + k["dur"]
            bucket_cnt[b] = bucket_cnt.get(b, 0) + 1
            if k["graphId"] == 0:
                out_graph_ns += k["dur"]
                out_graph_cnt += 1
            rt = runtime_by_corr.get(k["correlationId"])
            if rt is not None:
                q_ns = k["start"] - rt[1]
                if q_ns >= 0:
                    queue_times_us.append(q_ns / 1e3)

        for g in win_graphs:
            rt = runtime_by_corr.get(g["correlationId"])
            if rt is not None:
                q_ns = g["start"] - rt[1]
                if q_ns >= 0:
                    queue_times_us.append(q_ns / 1e3)

        # Attribute launches strictly via correlationId of GPU work in this step
        win_corrs = {it["correlationId"] for it in win_items}
        launch_calls = 0
        launch_ns = 0
        graph_launch_calls = 0
        graph_launch_ns = 0
        for c_id in win_corrs:
            rt = runtime_by_corr.get(c_id)
            if rt is None:
                continue
            d = rt[1] - rt[0]
            rname = rt[2]
            if rname in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx"):
                launch_calls += 1
                launch_ns += d
            elif rname == "cudaGraphLaunch":
                graph_launch_calls += 1
                graph_launch_ns += d

        return {
            "step_idx": step_idx,
            "wall_ms": _r(wall_ns / 1e6, 3),
            "gpu_active_ms": _r(gpu_active_ns / 1e6, 3),
            "gpu_idle_ms": _r(total_idle_ns / 1e6, 3),
            "max_single_gap_ms": _r(max_gap_ns / 1e6, 3),
            "intra_kernel_gap_ms": _r(intra_gap_ns / 1e6, 3),
            "in_graph_span_ms": _r(in_graph_span_ns / 1e6, 3),
            "in_graph_node_gap_ms": _r(in_graph_gap_ns / 1e6, 4),
            "gpu_active_pct": _r(100.0 * gpu_active_ns / wall_ns, 2) if wall_ns > 0 else None,
            "num_kernels": len(win_kernels),
            "num_graph_replays": len(win_graphs),
            "graph_replay_ms": _r(sum(g["dur"] for g in win_graphs) / 1e6, 3),
            "graph_node_kernels": len(in_graph_ks),
            "graph_node_ms": _r(in_graph_active_ns / 1e6, 3),
            "eager_residual_kernels": out_graph_cnt,
            "eager_residual_ms": _r(out_graph_ns / 1e6, 4),
            "launch_calls": launch_calls,
            "launch_total_ms": _r(launch_ns / 1e6, 3),
            "graph_launch_calls": graph_launch_calls,
            "graph_launch_us": _r(graph_launch_ns / 1e3, 2),
            "queue_time_p50_us": _r(percentile(queue_times_us, 50), 2),
            "queue_time_p90_us": _r(percentile(queue_times_us, 90), 2),
            "buckets_ms": {k: _r(v / 1e6, 4) for k, v in sorted(bucket_ns.items())},
            "buckets_cnt": dict(sorted(bucket_cnt.items())),
        }

    prefill_stats: Optional[Dict[str, Any]] = None
    if prefill_items:
        pf_start = prefill_items[0]["start"]
        pf_end = prefill_items[-1]["end"]
        prefill_stats = summarize_window(pf_start, pf_end, 0)
        prefill_stats["num_prefill_batches"] = max(1, prefill_lm_count)

    decode_steps: List[Dict[str, Any]] = []
    for idx, (a_start, a_end, _gid) in enumerate(decode_anchors):
        win_start = decode_anchors[idx - 1][1] if idx > 0 else a_start
        decode_steps.append(summarize_window(win_start, a_end, idx + 1, (a_start, a_end)))

    # Exclude decode_steps[0] (transition from Prefill, lacks preceding inter-step gap) for wall/gap medians
    # while keeping ALL N decode steps for exact 23-step decode means.
    steady_decode = decode_steps[1:] if len(decode_steps) >= 3 else decode_steps

    def agg_list(rows: Sequence[Dict[str, Any]], key: str, mode: str) -> Optional[float]:
        vals = [float(s[key]) for s in rows if s.get(key) is not None]
        if not vals:
            return None
        if mode == "median":
            return _r(percentile(vals, 50), 3)
        if mode == "mean":
            return _r(sum(vals) / len(vals), 3)
        if mode == "min":
            return _r(min(vals), 3)
        if mode == "max":
            return _r(max(vals), 3)
        return None

    def agg_buckets(rows: Sequence[Dict[str, Any]], mode: str) -> Tuple[Dict[str, float], Dict[str, float]]:
        bkeys = sorted({bk for s in rows for bk in s["buckets_ms"]})
        ms_out: Dict[str, float] = {}
        cnt_out: Dict[str, float] = {}
        for bk in bkeys:
            mvals = [float(s["buckets_ms"].get(bk, 0.0)) for s in rows]
            cvals = [float(s["buckets_cnt"].get(bk, 0)) for s in rows]
            if mode == "median":
                ms_out[bk] = _r(percentile(mvals, 50), 4) or 0.0
                cnt_out[bk] = _r(percentile(cvals, 50), 1) or 0.0
            else:
                ms_out[bk] = _r(sum(mvals) / len(mvals), 4) or 0.0
                cnt_out[bk] = _r(sum(cvals) / len(cvals), 2) or 0.0
        return ms_out, cnt_out

    def build_decode_summary(rows: Sequence[Dict[str, Any]], stat_mode: str) -> Dict[str, Any]:
        b_ms, b_cnt = agg_buckets(rows, stat_mode)
        out = {
            "num_steps": len(rows),
            "wall_ms": agg_list(rows, "wall_ms", stat_mode),
            "wall_min_ms": agg_list(rows, "wall_ms", "min"),
            "wall_max_ms": agg_list(rows, "wall_ms", "max"),
            "gpu_active_ms": agg_list(rows, "gpu_active_ms", stat_mode),
            "gpu_idle_ms": agg_list(rows, "gpu_idle_ms", stat_mode),
            "max_single_gap_ms": agg_list(rows, "max_single_gap_ms", stat_mode),
            "intra_kernel_gap_ms": agg_list(rows, "intra_kernel_gap_ms", stat_mode),
            "in_graph_span_ms": agg_list(rows, "in_graph_span_ms", stat_mode),
            "in_graph_node_gap_ms": _r(
                percentile([float(s["in_graph_node_gap_ms"]) for s in rows], 50)
                if stat_mode == "median"
                else sum(float(s["in_graph_node_gap_ms"]) for s in rows) / max(1, len(rows)),
                4,
            ) if rows else None,
            "gpu_active_pct": agg_list(rows, "gpu_active_pct", stat_mode),
            "num_kernels": agg_list(rows, "num_kernels", stat_mode),
            "graph_replay_ms": agg_list(rows, "graph_replay_ms", stat_mode),
            "graph_node_kernels": agg_list(rows, "graph_node_kernels", stat_mode),
            "graph_node_ms": agg_list(rows, "graph_node_ms", stat_mode),
            "eager_residual_kernels": agg_list(rows, "eager_residual_kernels", stat_mode),
            "eager_residual_ms": _r(
                percentile([float(s["eager_residual_ms"]) for s in rows], 50)
                if stat_mode == "median"
                else sum(float(s["eager_residual_ms"]) for s in rows) / max(1, len(rows)),
                4,
            ) if rows else None,
            "launch_calls": agg_list(rows, "launch_calls", stat_mode),
            "launch_total_ms": agg_list(rows, "launch_total_ms", stat_mode),
            "graph_launch_calls": agg_list(rows, "graph_launch_calls", stat_mode),
            "graph_launch_us": agg_list(rows, "graph_launch_us", stat_mode),
            "queue_time_p50_us": agg_list(rows, "queue_time_p50_us", stat_mode),
            "buckets_ms": b_ms,
            "buckets_cnt": b_cnt,
        }
        return out

    # Exact Decode-only Host launch API summary (all kernels after prefill)
    dec_all_corrs = {
        k["correlationId"] for k in kernels if k["start"] >= first_decode_start
    }
    dec_launch_durs_us: List[float] = []
    for c_id in dec_all_corrs:
        rt = runtime_by_corr.get(c_id)
        if rt and rt[2] in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx"):
            dec_launch_durs_us.append((rt[1] - rt[0]) / 1e3)
    n_dec = len(decode_anchors)
    decode_only_launch_api = {
        "decode_steps": n_dec,
        "total_calls": len(dec_launch_durs_us),
        "calls_per_step": _r(len(dec_launch_durs_us) / n_dec, 2) if n_dec else 0.0,
        "avg_us": _r(sum(dec_launch_durs_us) / len(dec_launch_durs_us), 3) if dec_launch_durs_us else 0.0,
        "med_us": _r(percentile(dec_launch_durs_us, 50), 3) if dec_launch_durs_us else 0.0,
        "total_ms": _r(sum(dec_launch_durs_us) / 1e3, 3),
        "per_step_ms": _r((sum(dec_launch_durs_us) / 1e3) / n_dec, 3) if n_dec else 0.0,
        "per_layer_ms": _r((sum(dec_launch_durs_us) / 1e3) / n_dec / 28.0, 4) if n_dec else 0.0,
    }

    # Prefill breakable vs Decode full graph phase summary (when graph_traces exist)
    graph_phase_summary: Dict[str, Any] = {}
    if prefill_graph_frags:
        pf_durs = [g["dur"] / 1e6 for g in prefill_graph_frags]
        pf_launch = [
            (runtime_by_corr[g["correlationId"]][1] - runtime_by_corr[g["correlationId"]][0]) / 1e3
            for g in prefill_graph_frags
            if g["correlationId"] in runtime_by_corr
        ]
        graph_phase_summary["prefill_breakable"] = {
            "count": len(pf_durs),
            "avg_ms": _r(sum(pf_durs) / len(pf_durs), 3),
            "total_ms": _r(sum(pf_durs), 3),
            "avg_launch_us": _r(sum(pf_launch) / len(pf_launch), 2) if pf_launch else None,
        }
    if decode_graph_replays:
        dg_durs = [g["dur"] / 1e6 for g in decode_graph_replays]
        dg_launch = [
            (runtime_by_corr[g["correlationId"]][1] - runtime_by_corr[g["correlationId"]][0]) / 1e3
            for g in decode_graph_replays
            if g["correlationId"] in runtime_by_corr
        ]
        graph_phase_summary["decode_full"] = {
            "count": len(dg_durs),
            "med_ms": _r(percentile(dg_durs, 50), 3),
            "avg_ms": _r(sum(dg_durs) / len(dg_durs), 3),
            "min_ms": _r(min(dg_durs), 3),
            "max_ms": _r(max(dg_durs), 3),
            "total_ms": _r(sum(dg_durs), 3),
            "med_launch_us": _r(percentile(dg_launch, 50), 2) if dg_launch else None,
            "avg_launch_us": _r(sum(dg_launch) / len(dg_launch), 2) if dg_launch else None,
        }

    # Global Runtime API summary
    key_apis = [
        "cudaLaunchKernel",
        "cudaLaunchKernelExC",
        "cuLaunchKernel",
        "cuLaunchKernelEx",
        "cudaGraphLaunch",
        "cudaStreamSynchronize",
        "cudaDeviceSynchronize",
        "cudaEventSynchronize",
        "cudaMemcpyAsync",
        "cudaMemcpy",
    ]
    api_summary: Dict[str, Any] = {}
    for k in key_apis:
        durs = api_stats.get(k)
        if durs:
            api_summary[k] = {
                "calls": len(durs),
                "total_ms": _r(sum(durs) / 1e6, 3),
                "avg_us": _r((sum(durs) / len(durs)) / 1e3, 3),
                "med_us": _r((percentile(durs, 50) or 0.0) / 1e3, 3),
                "max_us": _r(max(durs) / 1e3, 2),
            }

    # Global top-12 kernels
    kern_agg: Dict[str, List[int]] = {}
    for k in kernels:
        kern_agg.setdefault(k["name"], []).append(k["dur"])
    top_kernels = []
    total_kern_ns = sum(k["dur"] for k in kernels) or 1
    for name, durs in sorted(kern_agg.items(), key=lambda kv: sum(kv[1]), reverse=True)[:12]:
        tot = sum(durs)
        top_kernels.append({
            "name": name[:140],
            "bucket": bucket_kernel(name),
            "instances": len(durs),
            "total_ms": _r(tot / 1e6, 3),
            "pct_kernel_time": _r(100.0 * tot / total_kern_ns, 2),
            "avg_us": _r((tot / len(durs)) / 1e3, 2),
            "med_us": _r((percentile(durs, 50) or 0.0) / 1e3, 2),
        })

    gid_gt0 = [k for k in kernels if k["graphId"] > 0]
    gid_eq0 = [k for k in kernels if k["graphId"] == 0]
    distinct_gids = sorted({k["graphId"] for k in gid_gt0} | {g["graphId"] for g in decode_graph_replays})

    return {
        "label": label,
        "mode_detected": mode_detected,
        "sqlite_file": sqlite_path.name,
        "global": {
            "total_kernels": len(kernels),
            "total_graph_traces": len(graph_traces),
            "total_graph_traces_raw_incl_precapture": graph_traces_raw_cnt,
            "gpu_span_ms": _r(total_span_ns / 1e6, 3),
            "gpu_active_ms": _r(total_active_ns / 1e6, 3),
            "gpu_gap_ms": _r(max(0, total_span_ns - total_active_ns) / 1e6, 3),
            "gpu_active_pct": _r(100.0 * total_active_ns / total_span_ns, 2) if total_span_ns > 0 else None,
            "graph_node_kernels": len(gid_gt0),
            "graph_node_total_ms": _r(sum(k["dur"] for k in gid_gt0) / 1e6, 3),
            "distinct_graph_ids": distinct_gids,
            "eager_kernels": len(gid_eq0),
            "eager_total_ms": _r(sum(k["dur"] for k in gid_eq0) / 1e6, 3),
        },
        "graph_phase_summary": graph_phase_summary,
        "graph_to_graph_gap_ms": {
            "count": len(g2g_gaps_ms),
            "median": _r(percentile(g2g_gaps_ms, 50), 4),
            "min": _r(min(g2g_gaps_ms), 4) if g2g_gaps_ms else None,
            "max": _r(max(g2g_gaps_ms), 4) if g2g_gaps_ms else None,
        },
        "prefill_step": prefill_stats,
        "steady_decode_median": build_decode_summary(steady_decode, "median"),
        "decode_all_mean": build_decode_summary(decode_steps, "mean"),
        "decode_only_launch_api": decode_only_launch_api,
        "api_summary": api_summary,
        "memcpy_summary": memcpy_summary,
        "d2h_detail": d2h_detail,
        "osrt_top": osrt_top,
        "top_kernels": top_kernels,
        "nvtx_top": nvtx_summary[:35],
    }


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Analyze nsys 2026.4.1 SQLite traces.")
    p.add_argument("--trace-dir", required=True, help="Directory containing *.sqlite traces")
    p.add_argument("--output", required=True, help="Output JSON summary path")
    p.add_argument("--cases", nargs="*", default=None, help="Optional list of trace stems to analyze")
    args = p.parse_args(argv)

    tdir = pathlib.Path(args.trace_dir)
    if args.cases:
        files = [tdir / f"{c}.sqlite" for c in args.cases if (tdir / f"{c}.sqlite").is_file()]
    else:
        files = sorted(tdir.glob("*.sqlite"))
    if not files:
        raise SystemExit(f"Error: no .sqlite files found in {tdir}")

    results: Dict[str, Any] = {}
    for f in files:
        label = f.stem
        res = analyze_sqlite(f, label)
        results[label] = res
        sd = res["steady_decode_median"]
        dm = res["decode_all_mean"]
        pf = res["prefill_step"] or {}
        g2g = res["graph_to_graph_gap_ms"]["median"]
        print(
            f"[analyze] {label:25s} ({res['mode_detected']:5s}) | PF={pf.get('wall_ms')}ms(k={pf.get('num_kernels')}) | "
            f"DEC_MED(n={sd['num_steps']:2d}): wall={sd['wall_ms']}ms [{sd['wall_min_ms']}-{sd['wall_max_ms']}], "
            f"gpu={sd['gpu_active_ms']}ms, idle={sd['gpu_idle_ms']}ms ({sd['gpu_active_pct']}%), g2g={g2g}ms | "
            f"DEC_MEAN(n={dm['num_steps']:2d}): node={dm['graph_node_kernels']}k/{dm['graph_node_ms']}ms, "
            f"res={dm['eager_residual_kernels']}k/{dm['eager_residual_ms']}ms, cgL={dm['graph_launch_calls']}/{dm['graph_launch_us']}us"
        )

    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[analyze] Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

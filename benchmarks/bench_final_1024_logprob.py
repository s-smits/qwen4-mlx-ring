#!/usr/bin/env python3
"""Final 1024-token goal verification harness:
  1. Sustained conc=8 (and optional conc=1, 4, 12) benchmark at max_tokens=1024 (matched bf16 wire):
       - Whole-request wall tok/s, strict common-window sustained decode tok/s, sum-decode tok/s, p50/p95 TTFT
  2. Teacher-forced 1024-token logprob difference check vs saved untouched K=0 bf16 B=1 reference:
       - mean_abs_logprob_diff (nats), p95_abs_logprob_diff, max_abs_logprob_diff, top1_agreement (%), perplexity delta
       - Compares unrounded mean, p95, top-1 agreement and perplexity delta against the quality floor.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

URL = "http://127.0.0.1:8127"

REF_PROMPT = (
    "Write a comprehensive technical guide and complete, runnable Python implementation of an "
    "in-memory MVCC key-value store with snapshot isolation, write-ahead log framing, range scans, "
    "garbage collection of obsolete versions, and unit tests covering write-skew anomalies."
)

CONC_1024_PROMPTS = [
    "Write a detailed technical design and full Python implementation of a Raft consensus node state machine with log replication, leader election, and snapshot compaction.",
    "Write a comprehensive guide and complete Python implementation of a B+ tree storage engine with page splits, merges, range iterators, and buffer pool LRU eviction.",
    "Write a thorough explanation and full Python implementation of a lock-free-style actor runtime with bounded mailboxes, backpressure, supervision trees, and graceful shutdown.",
    "Write a detailed walkthrough and complete Python implementation of a bytecode virtual machine and compiler for a small typed expression language with closures and tail calls.",
    "Write an in-depth technical essay and Python implementation of an LSM-tree with bloom filters, leveled compaction, write-ahead logging, and crash recovery.",
    "Write a complete guide and Python implementation of a discrete-event network simulator modeling TCP CUBIC congestion control, RED queues, and Wi-Fi CSMA/CA contention.",
    "Write a detailed architectural guide and Python implementation of a streaming SQL query engine supporting filter pushdown, hash joins, windowed aggregations, and spill-to-disk.",
    "Write a comprehensive guide and complete Python implementation of a distributed pipeline-parallel inference scheduler supporting prefix caching, speculative rollback, and micro-batching.",
]


def post(path: str, body: Dict[str, Any], timeout: float = 900.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{URL}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def pct(xs: List[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))]


def run_save_ref(ref_path: Path, n_tok: int) -> None:
    print(f"=== SAVING {n_tok}-TOK UNTOUCHED K=0 BF16 B=1 LOGPROB REFERENCE ===", flush=True)
    r = post("/bench", {
        "prompt": REF_PROMPT,
        "max_tokens": n_tok,
        "temperature": 0.0,
        "draft_k": 0,
        "wire_int8": False,
        "fast_verify": False,
        "collect_logprobs": True,
    })
    if len(r["tokens"]) != n_tok:
        raise ValueError(f"Reference needs {n_tok} tokens, received {len(r['tokens'])}")
    ref_path.write_text(json.dumps({
        "prompt": REF_PROMPT,
        "tokens": r["tokens"],
        "token_logprobs": r["token_logprobs"],
        "top1_tokens": r["top1_tokens"],
        "tok_per_sec": r["tok_per_sec"],
    }))
    mean_lp = statistics.mean(r["token_logprobs"])
    print(f"  Saved {len(r['tokens'])} tokens -> {ref_path} | mean_lp={mean_lp:.4f} (ppl={math.exp(-mean_lp):.3f}) | {r['tok_per_sec']:.2f} tok/s", flush=True)


def run_verify_logprobs(
    ref_path: Path,
    wire_int8: bool,
    draft_k: int,
    max_mean_diff: float,
    min_top1: float,
    logprob_conc: int = 5,
    max_p95_diff: float = 0.220,
    max_ppl_delta: float = 0.0105,
) -> Dict[str, Any]:
    ref = json.loads(ref_path.read_text())
    ref_toks = ref["tokens"]
    ref_lps = ref["token_logprobs"]
    ref_top1 = ref["top1_tokens"]
    n = len(ref_toks)
    wire_mode = post("/config", {})["wire_mode"] if wire_int8 else "bf16"
    print(
        f"\n=== TEACHER-FORCED {n}-TOKEN LOGPROB DIFF "
        f"(wire={wire_mode}, K={draft_k}, conc={logprob_conc}) ===",
        flush=True,
    )

    # Run paired with companion requests (default conc=5 -> target_b=2) so live batched QSA/lm_head path is exercised!
    def eval_ref():
        return post("/bench", {
            "prompt": ref["prompt"],
            "max_tokens": n,
            "temperature": 0.0,
            "draft_k": draft_k,
            "min_cum_prob": 0.0,
            "wire_int8": wire_int8,
            "fast_verify": True,
            "collect_logprobs": True,
            "force_tokens": ref_toks,
        })

    def companion(idx: int):
        return post("/bench", {
            "prompt": CONC_1024_PROMPTS[idx % len(CONC_1024_PROMPTS)],
            "max_tokens": n,
            "temperature": 0.0,
            "draft_k": draft_k,
            "min_cum_prob": 0.0,
            "wire_int8": wire_int8,
            "fast_verify": True,
        })

    n_comp = max(0, int(logprob_conc) - 1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, logprob_conc)) as ex:
        f_ref = ex.submit(eval_ref)
        f_cmps = [ex.submit(companion, i) for i in range(n_comp)]
        r = f_ref.result()
        for fc in f_cmps:
            fc.result()

    cand_lps = r["token_logprobs"]
    cand_top1 = r["top1_tokens"]
    if not n or r["tokens"] != ref_toks or any(
        len(values) != n for values in (ref_lps, ref_top1, cand_lps, cand_top1)
    ):
        raise ValueError("Quality comparison requires aligned tokens, logprobs and top-1 predictions")
    if not all(math.isfinite(lp) for values in (ref_lps, cand_lps) for lp in values):
        raise ValueError("Quality comparison requires finite logprobs")
    diffs = [abs(a - b) for a, b in zip(ref_lps, cand_lps)]
    mean_d = statistics.mean(diffs)
    p95_d = pct(diffs, 95)
    max_d = max(diffs)
    top1_eq = sum(1 for a, b in zip(ref_top1, cand_top1) if a == b) / n * 100.0
    ref_ppl = math.exp(-statistics.mean(ref_lps))
    cand_ppl = math.exp(-statistics.mean(cand_lps))
    print(
        f"  n={n} tokens | mean_abs_lp_diff={mean_d:.5f} nats | p95={p95_d:.5f} | max={max_d:.5f} | "
        f"top1_agree={top1_eq:.2f}% | ppl={ref_ppl:.4f} -> {cand_ppl:.4f} ({cand_ppl-ref_ppl:+.4f})",
        flush=True,
    )
    ppl_delta = cand_ppl - ref_ppl
    ok = (
        mean_d <= max_mean_diff and p95_d <= max_p95_diff
        and top1_eq >= min_top1 and ppl_delta <= max_ppl_delta
    )
    print(f"  [{'PASS' if ok else 'FAIL'}] limits: mean_abs_lp_diff <= {max_mean_diff}, p95 <= {max_p95_diff}, top1_agree >= {min_top1}%, PPL delta <= {max_ppl_delta}", flush=True)
    return {"ok": ok, "n": n, "wire": wire_mode, "ppl_delta": ppl_delta, "mean_abs_lp_diff": mean_d, "p95": p95_d, "max": max_d, "top1_agree_pct": top1_eq, "ref_ppl": ref_ppl, "cand_ppl": cand_ppl}


def make_padded_prompt(base_prompt: str, idx: int, target_tokens: int) -> str:
    if target_tokens <= 0:
        return base_prompt
    # Build unique non-cache-colliding ~target_tokens context (~3.7 chars/tok) around base_prompt
    target_chars = max(0, int(target_tokens * 3.6) - len(base_prompt) - 256)
    lines = [f"Document archive {idx} (unique session seed {idx * 9973 + 17}):"]
    n_chars = len(lines[0])
    block = 0
    while n_chars < target_chars:
        s = (
            f"\n[Section {idx}.{block}] Telemetry snapshot #{block * 13 + idx}: "
            f"partition={block % 64}, shard={idx}, latency_ms={18 + (block * 7 + idx) % 41}, "
            f"checksum={(block * 2654435761 + idx * 97) & 0xFFFFFF:06x}, "
            f"notes=verify invariant ordering and state transitions across distributed pipeline stages."
        )
        lines.append(s)
        n_chars += len(s)
        block += 1
    lines.append("\n\nIgnoring the telemetry archive above, answer the following task thoroughly:\n" + base_prompt)
    return "".join(lines)


def run_sustained_conc(n: int, max_tokens: int, draft_k: int, wire_int8: bool, prompt_tokens: int = 0) -> Dict[str, Any]:
    wire_mode = post("/config", {})["wire_mode"] if wire_int8 else "bf16"

    def call_one(i: int):
        prompt = make_padded_prompt(CONC_1024_PROMPTS[i % len(CONC_1024_PROMPTS)], i, prompt_tokens)
        ts0 = time.perf_counter()
        r = post("/bench", {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "draft_k": draft_k,
            "min_cum_prob": 0.0,
            "enable_prompt_lookup": False,
            "wire_int8": wire_int8,
            "fast_verify": True,
        }, timeout=7200.0)
        ts1 = time.perf_counter()
        return r, ts0, ts1

    tw0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        rows = [f.result() for f in [ex.submit(call_one, i) for i in range(n)]]
    wall = time.perf_counter() - tw0
    res = [x[0] for x in rows]
    tot_tok = sum(r["generated_tokens"] for r in res)
    wall_tps = tot_tok / wall
    sum_dec = sum(r["tok_per_sec"] for r in res)
    ttfts = [r["prefill_ms"] for r in res]
    avg_ptok = statistics.mean(r["prompt_tokens"] for r in res)

    # TRUE common-window emitted-token throughput using exact coordinator token_emit_ts!
    all_ts = [r.get("token_emit_ts") or [] for r in res]
    if all(len(ts) >= 2 for ts in all_ts):
        ws = max(ts[0] for ts in all_ts)
        we = min(ts[-1] for ts in all_ts)
        if we > ws:
            emitted_in_win = sum(1 for ts in all_ts for t in ts if ws < t <= we)
            cwin_s = we - ws
            cwin_tps = emitted_in_win / cwin_s
        else:
            emitted_in_win, cwin_s, cwin_tps = 0, 0.0, 0.0
    else:
        emitted_in_win, cwin_s, cwin_tps = 0, 0.0, 0.0

    r0 = statistics.mean(r["avg_r0_gpu_ms"] for r in res)
    r1 = statistics.mean(r["avg_r1_gpu_ms"] for r in res)
    r2 = statistics.mean(r["avg_r2_gpu_ms"] for r in res)
    r3 = statistics.mean(r["avg_r3_gpu_ms"] for r in res)
    r1q = statistics.mean(r.get("avg_r1_q_ms", 0.0) for r in res)
    r2q = statistics.mean(r.get("avg_r2_q_ms", 0.0) for r in res)
    r3q = statistics.mean(r.get("avg_r3_q_ms", 0.0) for r in res)
    mtp = statistics.mean(r.get("avg_mtp_draft_ms", 0.0) for r in res)
    net = statistics.mean(r["avg_net_ms"] for r in res)
    tpr = statistics.mean(r["tokens_per_round"] for r in res)
    acc = statistics.mean(r["mtp_accept_rate"] for r in res) * 100.0
    print(
        f"  [conc={n:2d} ptok~{avg_ptok:5.0f} gen={max_tokens} K={draft_k} {wire_mode}] "
        f"wall={wall_tps:5.2f} tok/s | true_cwin={cwin_tps:5.2f} tok/s ({emitted_in_win} tok / {cwin_s:5.1f}s) | "
        f"sum_dec={sum_dec:5.2f} | tok/r={tpr:.2f} acc={acc:.1f}% | "
        f"TTFT p50={pct(ttfts,50):5.0f}ms p95={pct(ttfts,95):5.0f}ms | "
        f"r0={r0:.1f} r1={r1:.1f} r2={r2:.1f} r3={r3:.1f} net={net:.1f} | "
        f"q=({r1q:.1f},{r2q:.1f},{r3q:.1f}) mtp={mtp:.1f}",
        flush=True,
    )
    return {
        "conc": n, "avg_prompt_tokens": avg_ptok, "max_tokens": max_tokens, "draft_k": draft_k,
        "wire": wire_mode, "total_tokens": tot_tok, "wall_s": wall,
        "wall_tps": wall_tps, "true_cwin_tps": cwin_tps, "true_cwin_tokens": emitted_in_win,
        "true_cwin_s": cwin_s, "sum_dec_tps": sum_dec, "tok_per_round": tpr, "acc_pct": acc,
        "ttft_p50_ms": pct(ttfts, 50), "ttft_p95_ms": pct(ttfts, 95),
        "r0_ms": r0, "r1_ms": r1, "r2_ms": r2, "r3_ms": r3, "net_ms": net,
        "r1_q_ms": r1q, "r2_q_ms": r2q, "r3_q_ms": r3q, "mtp_ms": mtp,
    }


def run_verify_k1_parity(
    ref_path: Path,
    wire_int8: bool,
    k1_tokens: int = 128,
    max_mean_diff: Optional[float] = None,
    min_top1: float = 97.46,
) -> Dict[str, Any]:
    """Exercise live K=1 accept + reject/rollback paths and compare target logprobs against K=0."""
    if max_mean_diff is None:
        max_mean_diff = 0.0368 if wire_int8 else 0.015
    ref = json.loads(ref_path.read_text())
    prompt = ref["prompt"]
    k1 = post("/bench", {
        "prompt": prompt,
        "max_tokens": k1_tokens,
        "temperature": 0.0,
        "draft_k": 1,
        "min_cum_prob": 0.0,
        "wire_int8": wire_int8,
        "fast_verify": True,
        "collect_logprobs": True,
    })
    toks = k1["tokens"]
    n = len(toks)
    acc_rate = float(k1.get("mtp_accept_rate", 0.0))
    k0 = post("/bench", {
        "prompt": prompt,
        "max_tokens": n,
        "temperature": 0.0,
        "draft_k": 0,
        "min_cum_prob": 0.0,
        "wire_int8": wire_int8,
        "fast_verify": True,
        "collect_logprobs": True,
        "force_tokens": toks,
    })
    k1_lps, k0_lps = k1.get("token_logprobs") or [], k0.get("token_logprobs") or []
    k1_t1, k0_t1 = k1.get("top1_tokens") or [], k0.get("top1_tokens") or []
    if (
        not n
        or k0.get("tokens") != toks
        or any(len(vals) != n for vals in (k1_lps, k0_lps, k1_t1, k0_t1))
    ):
        raise ValueError("K=1 parity check requires aligned non-empty tokens, logprobs, and top-1 predictions")
    if not all(math.isfinite(lp) for vals in (k1_lps, k0_lps) for lp in vals):
        raise ValueError("K=1 parity check requires finite logprobs")
    diffs = [abs(a - b) for a, b in zip(k1_lps, k0_lps)]
    mean_d = statistics.mean(diffs)
    max_d = max(diffs)
    top1_eq = sum(1 for a, b in zip(k1_t1, k0_t1) if a == b) / n * 100.0
    exercised = 0.0 < acc_rate < 1.0
    ok = exercised and mean_d <= max_mean_diff and top1_eq >= min_top1
    print(
        f"\n=== K=1 SPECULATIVE VERIFY PARITY (n={len(toks)}, wire_int8={wire_int8}) ===\n"
        f"  accept_rate={acc_rate*100:.1f}% (exercised_both={exercised}) | mean_abs_lp_diff={mean_d:.5f} | "
        f"max={max_d:.5f} | top1_agree={top1_eq:.2f}% | [{'PASS' if ok else 'FAIL'}]",
        flush=True,
    )
    return {"ok": ok, "n": len(toks), "accept_rate": acc_rate, "exercised_both": exercised, "mean_abs_lp_diff": mean_d, "max_abs_lp_diff": max_d, "top1_agree_pct": top1_eq}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["save-ref", "eval"], required=True)
    ap.add_argument("--ref-file", type=str, default="/tmp/qwen4_1024_k0_bf16_ref.json")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--concs", type=str, default="8")
    ap.add_argument("--prompt-tokens", type=int, default=0)
    ap.add_argument("--logprob-conc", type=int, default=5)
    ap.add_argument("--skip-conc", action="store_true")
    ap.add_argument("--skip-logprob", action="store_true")
    ap.add_argument("--verify-k1", action="store_true", help="Also verify live K=1 accept+reject target logprobs vs K=0")
    ap.add_argument("--k1-tokens", type=int, default=128)
    ap.add_argument("--draft-k", type=int, default=0)
    ap.add_argument("--wire-int8", action="store_true")
    ap.add_argument("--max-mean-lp-diff", type=float, default=0.0368)
    ap.add_argument("--min-top1-pct", type=float, default=97.46)
    ap.add_argument("--max-p95-lp-diff", type=float, default=0.220)
    ap.add_argument("--max-ppl-delta", type=float, default=0.0105)
    ap.add_argument("--min-tps", type=float, default=0.0)
    ap.add_argument("--out-json", type=str, default="/tmp/qwen4_final_1024.json")
    args = ap.parse_args()

    ref_p = Path(args.ref_file)
    if args.mode == "save-ref":
        run_save_ref(ref_p, args.tokens)
        return

    print(f"================ FINAL {args.tokens}-TOKEN GOAL VERIFICATION ================", flush=True)
    lp_res = None
    if not args.skip_logprob:
        lp_res = run_verify_logprobs(
            ref_p, args.wire_int8, 0, args.max_mean_lp_diff, args.min_top1_pct, args.logprob_conc,
            args.max_p95_lp_diff, args.max_ppl_delta,
        )
    k1_res = None
    if args.verify_k1:
        k1_res = run_verify_k1_parity(ref_p, args.wire_int8, k1_tokens=args.k1_tokens)
    conc_res = []
    tps_ok = True
    if not args.skip_conc:
        for c_str in args.concs.split(","):
            if c_str.strip():
                cr = run_sustained_conc(int(c_str.strip()), args.tokens, args.draft_k, args.wire_int8, args.prompt_tokens)
                conc_res.append(cr)
                if args.min_tps > 0.0 and cr["true_cwin_tps"] < args.min_tps:
                    print(f"  [FAIL] true_cwin_tps={cr['true_cwin_tps']:.2f} < min_tps={args.min_tps:.2f}", flush=True)
                    tps_ok = False
    Path(args.out_json).write_text(json.dumps({"logprob": lp_res, "k1_parity": k1_res, "conc": conc_res}, indent=2))
    print(f"Wrote final verification -> {args.out_json}", flush=True)
    if (lp_res is not None and not lp_res["ok"]) or (k1_res is not None and not k1_res["ok"]) or not tps_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

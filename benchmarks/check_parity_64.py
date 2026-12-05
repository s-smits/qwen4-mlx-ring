#!/usr/bin/env python3
"""Verify 64/96-token greedy parity vs untouched K=0 bf16 base-model refs + inspect decoded text + quick conc=8 B=2 L=2 check."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8127"

PROMPTS = [
    ("code", "Implement a clean, well-typed Python LRU cache class using collections.OrderedDict with get(key), put(key, value), and O(1) complexity, followed by a brief explanation."),
    ("reasoning", "A train leaves Station A at 09:00 traveling at 72 km/h toward Station B, 270 km away. Another train leaves Station B at 09:30 toward Station A at 108 km/h. Show each step clearly and find the exact time and distance from Station A when they meet."),
    ("tool_call", "You have a tool `run_sql(query: str)`. Write a valid JSON object specifying the tool name and a SQL query that finds the top 5 customers by total order amount in 2026, then briefly explain the query."),
]


def post(path: str, body: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(
        f"{URL}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    default_refs = str(Path(__file__).resolve().parent / "refs" / "qwen4_k0_bf16_refs.json")
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", default=default_refs)
    ap.add_argument("--wire-int8", action="store_true")
    ap.add_argument("--draft-k", type=int, default=1)
    ap.add_argument("--conc-smoke", type=int, default=8)
    ap.add_argument("--conc-tokens", type=int, default=192)
    args = ap.parse_args()

    refs = json.loads(Path(args.refs).read_text())
    print(f"=== 64/96-TOKEN PARITY & OUTPUT COHERENCE CHECK (K={args.draft_k}, wire={'int8' if args.wire_int8 else 'bf16'}) ===", flush=True)
    for name, prompt in PROMPTS:
        ref_toks = refs[name]
        r = post("/bench", {
            "prompt": prompt,
            "max_tokens": len(ref_toks),
            "temperature": 0.0,
            "draft_k": args.draft_k,
            "min_cum_prob": 0.0,
            "enable_prompt_lookup": False,
            "wire_int8": args.wire_int8,
            "fast_verify": True,
        })
        toks = r["tokens"]
        m64 = sum(1 for a, b in zip(ref_toks[:64], toks[:64]) if a == b)
        first_diff = next((i for i, (a, b) in enumerate(zip(ref_toks, toks)) if a != b), None)
        print(
            f"  [{name:9s}] 64-tok match={m64}/64 | first_diff={first_diff} | {r['tok_per_sec']:.2f} tok/s | "
            f"acc={r['mtp_accept_rate']*100:.1f}% | snippet: {r['text'][:140].replace(chr(10), ' ')!r}",
            flush=True,
        )

    if args.conc_smoke > 0:
        # Also verify parity of prompt 0 INSIDE a live concurrent conc=8 batch!
        print(f"\n=== LIVE CONC={args.conc_smoke} (max_tokens={args.conc_tokens}, K={args.draft_k}, wire={'int8' if args.wire_int8 else 'bf16'}) ===", flush=True)
        extra_prompts = [
            PROMPTS[0][1],
            PROMPTS[1][1],
            PROMPTS[2][1],
            "Explain how a B+ tree handles node splits during sequential insertions and write a short Python sketch.",
            "Write a Python implementation of an LRU cache using a doubly linked list and hash map.",
            "Explain TCP CUBIC congestion control and how its cubic window growth differs from Reno.",
            "Write a concise Python Raft leader election state machine with term checks.",
            "Explain how MVCC snapshot isolation prevents dirty reads but allows write skew, with an example.",
        ]
        def call_one(i: int):
            ts0 = time.perf_counter()
            r = post("/bench", {
                "prompt": extra_prompts[i % len(extra_prompts)],
                "max_tokens": args.conc_tokens,
                "temperature": 0.0,
                "draft_k": args.draft_k,
                "min_cum_prob": 0.0,
                "enable_prompt_lookup": False,
                "wire_int8": args.wire_int8,
                "fast_verify": True,
            })
            ts1 = time.perf_counter()
            return r, ts0, ts0 + r["prefill_ms"] / 1000.0, ts1

        tw0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.conc_smoke) as ex:
            rows = [f.result() for f in [ex.submit(call_one, i) for i in range(args.conc_smoke)]]
        wall = time.perf_counter() - tw0
        res = [x[0] for x in rows]
        tot = sum(r["generated_tokens"] for r in res)
        ws = max(x[2] for x in rows)
        we = min(x[3] for x in rows)
        cwin = (
            sum(max(0, r["generated_tokens"] - 1) * ((we - ws) / max(1e-6, ts1 - td0)) for r, _, td0, ts1 in rows) / (we - ws)
            if we > ws else 0.0
        )
        r0 = statistics.mean(r["avg_r0_gpu_ms"] for r in res)
        r1 = statistics.mean(r["avg_r1_gpu_ms"] for r in res)
        r2 = statistics.mean(r["avg_r2_gpu_ms"] for r in res)
        r3 = statistics.mean(r["avg_r3_gpu_ms"] for r in res)
        net = statistics.mean(r["avg_net_ms"] for r in res)
        acc = statistics.mean(r["mtp_accept_rate"] for r in res) * 100.0
        tpr = statistics.mean(r["tokens_per_round"] for r in res)
        print(
            f"  [conc={args.conc_smoke}] wall={tot/wall:5.2f} tok/s | common_win={cwin:5.2f} tok/s ({we-ws:.1f}s) | "
            f"tok/r={tpr:.2f} acc={acc:.1f}% | r0={r0:.1f} r1={r1:.1f} r2={r2:.1f} r3={r3:.1f} net={net:.1f}",
            flush=True,
        )
        # Check batched 64-tok parity on slots 0, 1, 2!
        for idx, (name, _) in enumerate(PROMPTS):
            ref_toks = refs[name]
            toks = res[idx]["tokens"]
            m64 = sum(1 for a, b in zip(ref_toks[:64], toks[:64]) if a == b)
            fd = next((i for i, (a, b) in enumerate(zip(ref_toks, toks)) if a != b), None)
            print(
                f"  [batched {name:9s}] 64-tok match={m64}/64 | first_diff={fd} | "
                f"snippet: {res[idx]['text'][:140].replace(chr(10), ' ')!r}",
                flush=True,
            )


if __name__ == "__main__":
    main()

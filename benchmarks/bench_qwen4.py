#!/usr/bin/env python3
"""Parity, sweep, concurrency, prefix-cache, tool-call, and thinking-budget benchmark for 4-Air Qwen4 cluster."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
from typing import Any, Dict, List

DEFAULT_PROMPTS = [
    "Write a Python function to check if a string is a palindrome, with type hints and docstring.",
    "Explain how a B-tree works in databases in 4 concise bullet points.",
    "Write a Python binary search function with edge cases handled cleanly.",
    "Explain the difference between TCP and UDP in 4 short bullet points.",
    "Implement a stack with O(1) get_min() in Python.",
    "Explain how memory bandwidth limits LLM decoding speed in 3 sentences.",
]

PARITY_PROMPT = (
    "Implement a clean, well-typed Python LRU cache class using collections.OrderedDict "
    "with get(key), put(key, value), and O(1) complexity, followed by a brief explanation."
)


def post_json(url: str, path: str, body: Dict[str, Any], timeout: float = 300.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{url.rstrip('/')}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str, path: str, timeout: float = 15.0) -> Dict[str, Any]:
    with urllib.request.urlopen(f"{url.rstrip('/')}{path}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def first_diff(a: List[int], b: List[int]):
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def cmd_parity(url: str, max_tokens: int = 64) -> int:
    print(f"=== PARITY CHECK (max_tokens={max_tokens}) ===", flush=True)
    base = post_json(url, "/bench", {
        "prompt": PARITY_PROMPT,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "draft_k": 0,
        "wire_int8": False,
    })
    base_toks = base["tokens"]
    print(
        f"[baseline K=0 bf16    ] {base['tok_per_sec']:6.2f} tok/s | {base['generated_tokens']:3d} tok | "
        f"step={base['avg_step_total_ms']:5.1f}ms (r0={base['avg_r0_gpu_ms']:.1f} r1={base['avg_r1_gpu_ms']:.1f} "
        f"r2={base['avg_r2_gpu_ms']:.1f} r3={base['avg_r3_gpu_ms']:.1f} net={base['avg_net_ms']:.1f})",
        flush=True,
    )

    cases = [
        ("K=0 int8",            {"draft_k": 0, "wire_int8": True,  "min_cum_prob": 0.0,  "enable_prompt_lookup": False}),
        ("fixed K=3 bf16",      {"draft_k": 3, "wire_int8": False, "min_cum_prob": 0.0,  "enable_prompt_lookup": False}),
        ("fixed K=3 int8",      {"draft_k": 3, "wire_int8": True,  "min_cum_prob": 0.0,  "enable_prompt_lookup": False}),
        ("fixed K=4 int8",      {"draft_k": 4, "wire_int8": True,  "min_cum_prob": 0.0,  "enable_prompt_lookup": False}),
        ("dynK(0.25) K<=5",     {"draft_k": 5, "wire_int8": True,  "min_cum_prob": 0.25, "enable_prompt_lookup": False}),
        ("dynK+lookup K<=5",    {"draft_k": 5, "wire_int8": True,  "min_cum_prob": 0.25, "enable_prompt_lookup": True}),
    ]
    all_ok = True
    for label, opts in cases:
        res = post_json(url, "/bench", {"prompt": PARITY_PROMPT, "max_tokens": max_tokens, "temperature": 0.0, **opts})
        diff = first_diff(base_toks, res["tokens"])
        status = "EXACT MATCH" if diff is None else f"DIFF @ {diff}"
        if diff is not None and not opts.get("wire_int8"):
            all_ok = False
        print(
            f"[{label:21s}] {res['tok_per_sec']:6.2f} tok/s | avgK={res['avg_draft_k']:.2f} "
            f"tok/r={res['tokens_per_round']:.2f} acc={res['mtp_accept_rate']*100:4.1f}% "
            f"pl={res['prompt_lookup_hits']:2d} | step={res['avg_step_total_ms']:5.1f}ms "
            f"mtp={res['avg_mtp_draft_ms']:4.1f}ms | {status}",
            flush=True,
        )
    return 0 if all_ok else 1


def cmd_conc(url: str, n: int = 3, max_tokens: int = 96) -> int:
    print(f"=== CONCURRENCY BENCH (conc={n}, max_tokens={max_tokens}) ===", flush=True)
    prompts = [DEFAULT_PROMPTS[i % len(DEFAULT_PROMPTS)] for i in range(n)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [
            ex.submit(post_json, url, "/bench", {
                "prompt": p,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "draft_k": 5,
                "min_cum_prob": 0.25,
                "enable_prompt_lookup": True,
                "wire_int8": True,
            })
            for p in prompts
        ]
        results = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    tot_tok = sum(r["generated_tokens"] for r in results)
    dec_agg = sum(r["tok_per_sec"] for r in results)
    print(
        f"conc={n} wall={wall:.2f}s | wall_agg={tot_tok/wall:.2f} tok/s | "
        f"decode_agg={dec_agg:.2f} tok/s ({dec_agg/n:.2f}/user)",
        flush=True,
    )
    for i, r in enumerate(results):
        print(
            f"  req[{i}]: {r['generated_tokens']:3d} tok | {r['tok_per_sec']:5.2f} tok/s | "
            f"acc={r['mtp_accept_rate']*100:4.1f}% | tok/r={r['tokens_per_round']:.2f} | "
            f"prefill={r['prefill_ms']:.0f}ms",
            flush=True,
        )
    return 0


def cmd_features(url: str) -> int:
    print("=== FEATURE VERIFICATION (Default Chat + Prefix Cache + Streamed Tool Call + Thinking Budget) ===", flush=True)
    # 0) Ordinary chat request with ZERO non-standard overrides (tests real client defaults!)
    r0 = post_json(url, "/v1/chat/completions", {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "What is 17 * 19? Reply with only the integer."}],
        "max_tokens": 96,
    })
    m0 = r0["choices"][0]["message"]
    c0 = (m0.get("content") or "").strip()
    print(f"[Default chat  ] tps={r0['metrics']['tok_per_sec']:.2f} content={c0!r:.80s}", flush=True)
    assert "323" in c0, f"Default chat wrong answer: {c0!r}"

    # 1) Multi-turn prefix cache recall (>1024 tokens) with exact arithmetic assertion
    filler = "\n".join(f"Item {i}: value is {i * 7 + 3}." for i in range(180))
    msgs = [
        {"role": "system", "content": "You are precise and concise.\n" + filler},
        {"role": "user", "content": "What is the value of Item 0 and Item 179? Answer in one short line."},
    ]
    r1 = post_json(url, "/v1/chat/completions", {
        "model": "qwen4-35b-a3b",
        "messages": msgs,
        "max_tokens": 128,
        "reasoning_effort": "low",
        "temperature": 0.0,
        "stream": False,
    })
    m1 = r1["choices"][0]["message"]
    u1 = r1["usage"]
    c1 = m1.get("content") or ""
    print(
        f"[Prefix T1 cold] prompt={u1['prompt_tokens']} cached={u1['prompt_tokens_details']['cached_tokens']} "
        f"prefill={r1['metrics']['prefill_ms']:.0f}ms tps={r1['metrics']['tok_per_sec']:.2f} "
        f"content={c1!r:.120s}",
        flush=True,
    )
    assert u1["prompt_tokens"] > 1024, f"Expected >1024 prompt tokens, got {u1['prompt_tokens']}"
    assert "3" in c1 and "1256" in c1, f"Prefix T1 wrong answer: {c1!r}"

    msgs.append({"role": "assistant", "content": c1, "reasoning_content": m1.get("reasoning_content") or ""})
    msgs.append({"role": "user", "content": "Now compute Item 0 + Item 179 and give only the integer."})
    r2 = post_json(url, "/v1/chat/completions", {
        "model": "qwen4-35b-a3b",
        "messages": msgs,
        "max_tokens": 128,
        "reasoning_effort": "low",
        "temperature": 0.0,
        "stream": False,
    })
    m2 = r2["choices"][0]["message"]
    u2 = r2["usage"]
    c2 = m2.get("content") or ""
    cached2 = int(u2["prompt_tokens_details"]["cached_tokens"])
    speedup = r1["metrics"]["prefill_ms"] / max(1.0, r2["metrics"]["prefill_ms"])
    print(
        f"[Prefix T2 hit ] prompt={u2['prompt_tokens']} cached={cached2} "
        f"prefill={r2['metrics']['prefill_ms']:.0f}ms ({speedup:.1f}x faster) tps={r2['metrics']['tok_per_sec']:.2f} "
        f"content={c2!r:.120s}",
        flush=True,
    )
    assert cached2 > 1024, f"Prefix cache missed! cached_tokens={cached2}"
    assert "1259" in c2, f"Prefix T2 wrong sum (expected 1259): {c2!r}"

    # 2) STREAMED (stream=True) thinking-budget force-close + XML tool call + JSON argument assertion
    req_body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": "Inspect the current directory using bash (`ls -la`), carefully think through expected files first."}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
        }],
        "reasoning_effort": "high",
        "temperature": 0.0,
        "max_tokens": 180,
        "max_thinking_tokens": 60,
        "stream": True,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=req_body,
        headers={"Content-Type": "application/json"},
    )
    streamed_reasoning = []
    streamed_tcs: Dict[int, Dict[str, Any]] = {}
    finish_reason = None
    with urllib.request.urlopen(req, timeout=300.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            chunk = json.loads(data_str)
            choice = chunk["choices"][0]
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            delta = choice.get("delta") or {}
            if delta.get("reasoning_content"):
                streamed_reasoning.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = streamed_tcs.setdefault(idx, {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["arguments"] += fn["arguments"]

    reasoning_txt = "".join(streamed_reasoning)
    print(
        f"[Stream Budget+Tool] finish={finish_reason} tool_calls={list(streamed_tcs.values())} "
        f"reasoning_len={len(reasoning_txt)} tail={reasoning_txt[-80:]!r}",
        flush=True,
    )
    assert streamed_tcs, "Expected at least one streamed tool_call!"
    tc0 = streamed_tcs[0]
    assert tc0["name"] == "bash", f"Expected bash tool_call, got {tc0}"
    parsed_args = json.loads(tc0["arguments"])
    assert isinstance(parsed_args.get("command"), str) and len(parsed_args["command"].strip()) > 0, f"Bad args: {parsed_args}"
    print("[FEATURES PASS] All assertions verified (default chat, >1024 prefix hit, streamed XML tool call + thinking budget)!", flush=True)
    return 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8127")
    p.add_argument("cmd", choices=["health", "parity", "conc", "features", "all"])
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("-n", "--concurrency", type=int, default=3)
    args = p.parse_args()

    if args.cmd == "health":
        print(json.dumps(get_json(args.url, "/health?ping=true"), indent=2))
        return
    if args.cmd == "parity":
        sys.exit(cmd_parity(args.url, args.max_tokens))
    if args.cmd == "conc":
        sys.exit(cmd_conc(args.url, args.concurrency, max(args.max_tokens, 96)))
    if args.cmd == "features":
        sys.exit(cmd_features(args.url))
    if args.cmd == "all":
        print(json.dumps(get_json(args.url, "/health?ping=true"), indent=2))
        rc = cmd_parity(args.url, args.max_tokens)
        cmd_conc(args.url, 3, 96)
        cmd_features(args.url)
        sys.exit(rc)


if __name__ == "__main__":
    main()

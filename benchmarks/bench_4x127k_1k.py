#!/usr/bin/env python3
"""Grounded 4 x 128 Ki (130,044 prompt + 1,028 decode = 131,072 tok/slot) soak benchmark (conc=4).

Targets exact binary 128 Ki (131,072 tokens per slot, 524,288 total across conc=4) so both
linear KV (step=2048) and geometric QSA indexer (power-of-2 ladder) land cleanly at 131,072
with zero wasted buffer and without triggering the 131,073 -> 262,144 indexer doubling cliff.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CLUSTER_DIR = Path.home() / ".qwen4-cluster"
for _p in (REPO_ROOT / "vendor", REPO_ROOT / "src", CLUSTER_DIR / "vendor", CLUSTER_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from coordinator import load_qwen4_tokenizer  # noqa: E402


def _templated_len(tok, user_text: str) -> int:
    if hasattr(tok, "apply_chat_template"):
        try:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return len(tok.encode(rendered, add_special_tokens=False))
        except Exception:
            pass
    return len(tok.encode(user_text, add_special_tokens=False)) + 23


def build_exact_prompt(tok, target_prompt_tokens: int, idx: int) -> tuple[str, str]:
    """Build a prompt whose post-chat-template token count lands at <= target_prompt_tokens (within ~2 tokens)."""
    needle = f"CATALOG-{idx + 1}749-RIVER-{idx * 13 + 42}"
    header = (
        f"Technical document archive #{idx + 1}. Note the catalog identifier listed on the first line below "
        f"and include it on the first line of your response.\n"
        f"[RECORD 0000] CATALOG_ID={needle}\n"
    )
    filler_unit = (
        f"[ENTRY {idx + 1}] Telemetry packet checksum ok; bus latency nominal; memory controller "
        f"bandwidth utilization steady across pipeline stages; hyper-connection residual norm balanced; "
        f"delta-net recurrent state converged without overflow; sparse attention block index synced.\n"
    )
    footer = (
        f"\nEnd of archive #{idx + 1}. First, state CATALOG_ID verbatim. Then write a thorough, "
        f"step-by-step technical manual of at least 1,200 words explaining distributed pipeline-parallel "
        f"LLM inference, KV-cache quantization, speculative decoding verification, and network flow control "
        f"with numbered sections and concrete code examples."
    )
    h_ids = tok.encode(header, add_special_tokens=False)
    f_ids = tok.encode(footer, add_special_tokens=False)
    u_ids = tok.encode(filler_unit, add_special_tokens=False)

    # Measure exact chat-template overhead on a tiny sample once
    sample_raw = header + footer
    tmpl_overhead = _templated_len(tok, sample_raw) - len(tok.encode(sample_raw, add_special_tokens=False))
    raw_target = max(0, target_prompt_tokens - tmpl_overhead)

    need_mid = max(0, raw_target - len(h_ids) - len(f_ids))
    reps = (need_mid // len(u_ids)) + 2
    mid_ids = (u_ids * reps)[:need_mid]

    # Never overshoot target_prompt_tokens (critical so prompt + gen <= 131,072 avoids indexer 2x jump)
    for _ in range(4):
        text = tok.decode(h_ids + mid_ids + f_ids, skip_special_tokens=True)
        actual = _templated_len(tok, text)
        diff = actual - target_prompt_tokens
        if -2 <= diff <= 0:
            return text, needle
        if diff > 0:
            mid_ids = mid_ids[: max(0, len(mid_ids) - diff)]
        else:
            pad = -diff
            mid_ids = mid_ids + (u_ids * ((pad // len(u_ids)) + 1))[:pad]
    return tok.decode(h_ids + mid_ids + f_ids, skip_special_tokens=True), needle


def post_json(url: str, path: str, payload: dict, timeout: float = 7200.0) -> dict:
    req = urllib.request.Request(
        f"{url}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8127")
    ap.add_argument("--conc", type=int, default=4)
    ap.add_argument("--prompt-tokens", type=int, default=130044, help="Default 131,072 - 1,028 = 130,044")
    ap.add_argument("--max-tokens", type=int, default=1028, help="Default 1,028 so prompt + gen = 131,072 exact")
    ap.add_argument("--draft-k", type=int, default=1)
    ap.add_argument("--prefill-chunk", type=int, default=128)
    ap.add_argument("--out-json", default="/tmp/eval_4x128ki.json")
    args = ap.parse_args()

    stage_dir = CLUSTER_DIR / "weights"
    if not (stage_dir / "config.json").is_file():
        stage_dir = CLUSTER_DIR / "weights-9-14-9-8"
    tok = load_qwen4_tokenizer(stage_dir)

    prompts = [build_exact_prompt(tok, args.prompt_tokens, i) for i in range(args.conc)]
    h0 = json.loads(urllib.request.urlopen(f"{args.url}/health", timeout=10).read())
    print(
        f"=== SOAK START: conc={args.conc} x {args.prompt_tokens:,} prefill + {args.max_tokens} decode "
        f"(= {args.prompt_tokens + args.max_tokens:,}/slot) | wire={h0.get('wire_mode')} "
        f"| draft_k={args.draft_k} | chunk={args.prefill_chunk} ===",
        flush=True,
    )

    t0 = time.perf_counter()
    swap_start: dict[str, float] = dict(h0.get("rank_swap_used_mb") or {})
    swap_peak: dict[str, float] = dict(swap_start)

    def run_one(i: int) -> dict:
        prompt_text, needle = prompts[i]
        res = post_json(
            args.url,
            "/bench",
            {
                "prompt": prompt_text,
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "draft_k": args.draft_k,
                "wire_int8": True,
                "prefill_chunk": args.prefill_chunk,
                "use_chat_template": True,
                "reasoning_effort": "off",
            },
            timeout=7200.0,
        )
        res["needle"] = needle
        res["needle_hit"] = needle in (res.get("text") or "")
        res["text_head"] = (res.get("text") or "")[:300]
        print(
            f"  [req#{i+1} DONE] ptok={res['prompt_tokens']:,} gen={res['generated_tokens']} "
            f"prefill={res['prefill_ms']/1000:.1f}s ({res['prompt_tokens']/(res['prefill_ms']/1000):.1f} tok/s) "
            f"dec={res['tok_per_sec']:.2f} tok/s acc={res['mtp_accept_rate']*100:.1f}% "
            f"r0={res['avg_r0_gpu_ms']:.1f} r1={res['avg_r1_gpu_ms']:.1f} r2={res['avg_r2_gpu_ms']:.1f} r3={res['avg_r3_gpu_ms']:.1f} "
            f"needle={'HIT' if res['needle_hit'] else 'MISS'}",
            flush=True,
        )
        return res

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.conc) as ex:
        futs = [ex.submit(run_one, i) for i in range(args.conc)]
        while not all(f.done() for f in futs):
            time.sleep(30.0)
            try:
                h = json.loads(urllib.request.urlopen(f"{args.url}/health", timeout=5).read())
                rss = h.get("rank_peak_rss_gb") or {}
                sw = h.get("rank_swap_used_mb") or {}
                for rk, v in sw.items():
                    if rk not in swap_start:
                        swap_start[rk] = float(v)
                    swap_peak[rk] = max(swap_peak.get(rk, float(v)), float(v))
                print(
                    f"  [+{time.perf_counter()-t0:6.0f}s] active={h.get('active_requests')} "
                    f"active_toks={h.get('active_tokens',0):,} status={h.get('status')} "
                    f"peak_rss={rss} swap_mb={sw}",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [+{time.perf_counter()-t0:6.0f}s] health poll error: {exc}", flush=True)
        results = [f.result() for f in futs]

    wall_s = time.perf_counter() - t0
    tot_ptok = sum(r["prompt_tokens"] for r in results)
    tot_gen = sum(r["generated_tokens"] for r in results)
    sum_dec_tps = sum(r["tok_per_sec"] for r in results)
    all_ts = [r.get("token_emit_ts") or [] for r in results]
    if all(len(ts) >= 2 for ts in all_ts):
        ws = max(ts[0] for ts in all_ts)
        we = min(ts[-1] for ts in all_ts)
        if we > ws:
            cwin_toks = sum(1 for ts in all_ts for t in ts if ws < t <= we)
            cwin_s = we - ws
            cwin_tps = cwin_toks / cwin_s
        else:
            cwin_toks, cwin_s, cwin_tps = 0, 0.0, 0.0
    else:
        cwin_toks, cwin_s, cwin_tps = 0, 0.0, 0.0
    needle_hits = sum(1 for r in results if r["needle_hit"])
    avg_k = lambda k: sum(r[k] for r in results) / len(results)
    h_end = json.loads(urllib.request.urlopen(f"{args.url}/health", timeout=10).read())
    swap_end = dict(h_end.get("rank_swap_used_mb") or {})
    for rk, v in swap_end.items():
        swap_peak[rk] = max(swap_peak.get(rk, float(v)), float(v))
    swap_peak_delta = {rk: round(swap_peak[rk] - swap_start.get(rk, swap_peak[rk]), 1) for rk in sorted(swap_peak)}
    summary = {
        "conc": args.conc,
        "wire_mode": h0.get("wire_mode"),
        "wall_s": round(wall_s, 2),
        "total_prompt_tokens": tot_ptok,
        "total_generated_tokens": tot_gen,
        "agg_prefill_tps": round(tot_ptok / max(1e-3, max(r["prefill_ms"] for r in results) / 1000.0), 2),
        "true_cwin_tps": round(cwin_tps, 2),
        "true_cwin_tokens": cwin_toks,
        "true_cwin_s": round(cwin_s, 2),
        "sum_decode_tps": round(sum_dec_tps, 2),
        "swap_start_mb": swap_start,
        "swap_peak_mb": swap_peak,
        "swap_end_mb": swap_end,
        "swap_peak_delta_mb": swap_peak_delta,
        "needle_hits": f"{needle_hits}/{len(results)}",
        "avg_r0_ms": round(avg_k("avg_r0_gpu_ms"), 2),
        "avg_r1_ms": round(avg_k("avg_r1_gpu_ms"), 2),
        "avg_r2_ms": round(avg_k("avg_r2_gpu_ms"), 2),
        "avg_r3_ms": round(avg_k("avg_r3_gpu_ms"), 2),
        "avg_net_ms": round(avg_k("avg_net_ms"), 2),
        "avg_acc_pct": round(avg_k("mtp_accept_rate") * 100.0, 2),
        "per_req": [
            {k: r[k] for k in ("prompt_tokens", "generated_tokens", "prefill_ms", "decode_ms", "tok_per_sec", "mtp_accept_rate", "needle_hit", "finish_reason", "text_head")}
            for r in results
        ],
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print("\n=== 4 x 128 Ki SOAK SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

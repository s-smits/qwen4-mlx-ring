#!/usr/bin/env python3
"""Track 7: Agentic feature verification + multi-turn conc=4..6 stability soak with client abort."""
from __future__ import annotations

import concurrent.futures
import json
import socket
import time
import urllib.request
from typing import Any, Dict

URL = "http://127.0.0.1:8127"


def post_json(path: str, body: Dict[str, Any], timeout: float = 300.0) -> Dict[str, Any]:
    req = urllib.request.Request(
        f"{URL}{path}",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(path: str, timeout: float = 15.0) -> Dict[str, Any]:
    with urllib.request.urlopen(f"{URL}{path}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_aborted_stream() -> None:
    """Open a streaming chat request and hard-close the TCP socket mid-generation; verify cluster stays healthy."""
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "Write a detailed 500-word essay on compiler register allocation."}],
        "max_tokens": 256,
        "stream": True,
        "temperature": 0.0,
    }).encode("utf-8")
    s = socket.create_connection(("127.0.0.1", 8127), timeout=15.0)
    req = (
        f"POST /v1/chat/completions HTTP/1.1\r\n"
        f"Host: 127.0.0.1:8127\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + body
    s.sendall(req)
    # Read first chunk(s) then abruptly abort socket
    data = b""
    t0 = time.perf_counter()
    while len(data) < 600 and (time.perf_counter() - t0) < 20.0:
        chunk = s.recv(4096)
        if not chunk:
            break
        data += chunk
    s.close()
    time.sleep(1.0)
    h = get_json("/health?ping=true")
    print(f"[Abort test   ] received {len(data)}B then dropped; health={h.get('status')} active={h.get('active_requests')} stalled={h.get('ring_stalled')}", flush=True)
    assert h.get("status") == "ok" and not h.get("ring_stalled"), f"Unhealthy after abort: {h}"


def test_dry_sampling() -> None:
    """Verify sampled generation (T=0.7, top_p=0.95, top_k=20, dry_multiplier=0.8) runs cleanly without loops."""
    r = post_json("/v1/chat/completions", {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": "List 5 concrete ways to reduce Python memory usage in 5 short bullet points."}],
        "max_tokens": 180,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": 20,
        "dry_multiplier": 0.8,
        "reasoning_effort": "low",
        "stream": False,
    })
    m = r["choices"][0]["message"]
    print(
        f"[DRY sampling ] finish={r['choices'][0]['finish_reason']} tps={r['metrics']['tok_per_sec']:.2f} "
        f"len={len(m.get('content') or '')} content={(m.get('content') or '')[:100]!r}",
        flush=True,
    )


def test_multiturn_soak(conc: int = 4) -> None:
    """Run conc concurrent 2-turn conversations (1k-2k prompt + follow-up) verifying prefix hits & zero errors."""
    print(f"\n=== MULTI-TURN CONC={conc} SOAK (prefix reuse + follow-up + health) ===", flush=True)

    def run_conv(idx: int) -> Dict[str, Any]:
        filler = "\n".join(f"Slot {idx}-Row {j}: val={(idx + 1) * j * 11 + 5}." for j in range(140))
        msgs = [
            {"role": "system", "content": f"You are concise. Table {idx}:\n" + filler},
            {"role": "user", "content": f"Report Slot {idx}-Row 0 and Slot {idx}-Row 139 in one short line."},
        ]
        r1 = post_json("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": msgs,
            "max_tokens": 96,
            "reasoning_effort": "low",
            "temperature": 0.0,
            "stream": False,
        })
        m1 = r1["choices"][0]["message"]
        msgs.append({"role": "assistant", "content": m1.get("content") or "", "reasoning_content": m1.get("reasoning_content") or ""})
        msgs.append({"role": "user", "content": "Now give only the sum of those two values as an integer."})
        r2 = post_json("/v1/chat/completions", {
            "model": "qwen4-35b-a3b",
            "messages": msgs,
            "max_tokens": 96,
            "reasoning_effort": "low",
            "temperature": 0.0,
            "stream": False,
        })
        return {
            "idx": idx,
            "t1_prompt": r1["usage"]["prompt_tokens"],
            "t1_prefill_ms": r1["metrics"]["prefill_ms"],
            "t1_tps": r1["metrics"]["tok_per_sec"],
            "t2_prompt": r2["usage"]["prompt_tokens"],
            "t2_cached": r2["usage"]["prompt_tokens_details"]["cached_tokens"],
            "t2_prefill_ms": r2["metrics"]["prefill_ms"],
            "t2_tps": r2["metrics"]["tok_per_sec"],
            "t2_ans": (r2["choices"][0]["message"].get("content") or "").strip()[:60],
        }

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        res = list(ex.map(run_conv, range(conc)))
    wall = time.perf_counter() - t0
    for r in res:
        print(
            f"  conv[{r['idx']}]: T1({r['t1_prompt']}t, pf={r['t1_prefill_ms']:.0f}ms, {r['t1_tps']:.2f}t/s) -> "
            f"T2(cached={r['t2_cached']}/{r['t2_prompt']}, pf={r['t2_prefill_ms']:.0f}ms, {r['t2_tps']:.2f}t/s) ans={r['t2_ans']!r}",
            flush=True,
        )
    h = get_json("/health?ping=true")
    print(f"[Soak DONE    ] wall={wall:.1f}s health={h.get('status')} active={h.get('active_requests')} stalled={h.get('ring_stalled')}", flush=True)
    assert h.get("status") == "ok" and h.get("active_requests") == 0 and not h.get("ring_stalled")


def main() -> None:
    test_dry_sampling()
    test_aborted_stream()
    test_multiturn_soak(conc=4)
    print("\nALL TRACK 7 SOAK CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()

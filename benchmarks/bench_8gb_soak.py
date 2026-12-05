#!/usr/bin/env python3
"""Fail-closed 8 GB Apple Silicon survival soak (8-layer / 2-QSA stage).

Tests:
  1. MLX cache limit sweep: {64, 128, 256} MiB
  2. Single-request long-context climb: N = 256 -> 4k -> 16k -> 32k -> 48k (bf16 vs kv_bits=8)
  3. Concurrent conc=3 active caches + prefix snapshot/restore + speculative commit/abort
  4. Reports RSS, MLX active/peak/cache memory, macOS vm_stat swapouts, and decode latency at each point.
"""
from __future__ import annotations

import argparse
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

_REPO_ROOT = Path(__file__).resolve().parent.parent
_VENDOR_DIR = Path(os.environ.get("QWEN4_VENDOR_DIR", str(_REPO_ROOT / "vendor")))
sys.path.insert(0, str(_REPO_ROOT / "src"))
sys.path.insert(0, str(_VENDOR_DIR))

from stage_model import Qwen4StageModel


def rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**3)


def mlx_mem() -> str:
    act = mx.get_active_memory() / (1024**3)
    peak = mx.get_peak_memory() / (1024**3)
    cache = mx.get_cache_memory() / (1024**2)
    return f"mlx_act={act:.2f}G peak={peak:.2f}G cache={cache:.0f}M"


def swap_used_mb() -> float:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
        for tok in out.split():
            if tok.startswith("used"):
                continue
        # Parse "total = 1024.00M  used = 123.45M  free = ..."
        parts = out.split("used =")[1].strip().split()[0]
        if parts.endswith("G"):
            return float(parts[:-1]) * 1024.0
        if parts.endswith("M"):
            return float(parts[:-1])
    except Exception:
        pass
    return -1.0


def med(xs):
    return statistics.median(xs)


def fill_to(m: Qwen4StageModel, caches, cur_n: int, target_n: int, chunk: int = 512) -> int:
    need = target_n - cur_n
    while need > 0:
        c = min(chunk, need)
        h_in = mx.random.normal((1, c, 4 * m.text.hidden_size)).astype(mx.bfloat16)
        h_out = m.forward_stage(h_in, caches, target_verify=False)
        mx.eval(h_out)
        need -= c
        cur_n += c
    mx.clear_cache()
    return cur_n


def bench_decode(m: Qwen4StageModel, caches, L: int, iters: int = 6) -> float:
    ts = []
    for it in range(iters):
        h_in = mx.random.normal((1, L, 4 * m.text.hidden_size)).astype(mx.bfloat16)
        tx = m.begin_speculative(caches, L)
        t0 = time.perf_counter()
        out = m.forward_stage(h_in, caches, target_verify=(L > 1))
        mx.eval(out)
        dt = (time.perf_counter() - t0) * 1000.0
        m.abort_speculative(caches, tx)
        if it >= 2:
            ts.append(dt)
    return med(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-mb", type=int, default=128)
    ap.add_argument("--kv-bits", type=int, default=0)
    ap.add_argument("--max-n", type=int, default=32768)
    ap.add_argument("--conc", type=int, default=3)
    ap.add_argument("--conc-n", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--rank", type=int, default=3)
    ap.add_argument("--weights-dir", type=str, default=str(_REPO_ROOT / "weights"))
    ap.add_argument("--max-peak-gib", type=float, default=6.2)
    ap.add_argument("--max-swap-delta-mb", type=float, default=100.0)
    ap.add_argument("--skip-climb", action="store_true")
    ap.add_argument("--linear-growth", action="store_true", help="Set geometric_growth=False on QSA caches to prevent 2x doubling past 64k/128k")
    ap.add_argument("--gathered-qkv", action="store_true", help="Install O(1) sparse gathered QSAQuantizedKVCache")
    ap.add_argument("--clone-conc", action="store_true", help="Fill req 0 to conc_n, then deep-copy distinct physical allocations for reqs 1..conc-1 and run live chunk=128 prefill+decode+snap across all conc")
    args = ap.parse_args()

    mx.set_cache_limit(args.cache_mb * 1024 * 1024)
    swap0 = swap_used_mb()
    if swap0 < 0.0:
        print("[FAIL] Could not read initial vm.swapusage (missing measurement)", flush=True)
        sys.exit(1)
    worst_peak_gib = 0.0
    worst_swap_delta_mb = 0.0
    missing_meas = False

    def record_obs() -> tuple[float, float]:
        nonlocal worst_peak_gib, worst_swap_delta_mb, missing_meas
        pk = mx.get_peak_memory() / (1024**3)
        sw = swap_used_mb()
        if sw < 0.0:
            missing_meas = True
            return pk, float("nan")
        sd = sw - swap0
        if pk > worst_peak_gib:
            worst_peak_gib = pk
        if sd > worst_swap_delta_mb:
            worst_swap_delta_mb = sd
        return pk, sd

    print(
        f"=== 8 GB Survival Soak (rank={args.rank} dir={args.weights_dir}) cache_limit={args.cache_mb}MiB "
        f"chunk={args.chunk} kv_bits={args.kv_bits} swap0={swap0:.0f}MiB "
        f"limits=(peak<{args.max_peak_gib:.2f}G, swap_delta<{args.max_swap_delta_mb:.0f}M) ===",
        flush=True,
    )

    m = Qwen4StageModel(args.rank, Path(args.weights_dir).expanduser(), kv_bits=args.kv_bits)
    if args.gathered_qkv and args.kv_bits > 0:
        from gathered_qkv import install_gathered_qkv
        patched = install_gathered_qkv(m)
        print(f"[gathered_qkv] patched {patched} QSA layers for kv_bits={args.kv_bits}", flush=True)
    if args.linear_growth:
        _orig_make = m.make_cache
        def _make_linear():
            cs = _orig_make()
            for c in (list(cs[0]) + list(cs[1]) if isinstance(cs, tuple) else cs):
                if hasattr(c, "geometric_growth"):
                    c.geometric_growth = False
                    c.step = 2048
            return cs
        m.make_cache = _make_linear
    mx.reset_peak_memory()
    _, sd0 = record_obs()
    print(f"[loaded] RSS={rss_gib():.2f}G {mlx_mem()} swap={swap_used_mb():.0f}M ({sd0:+.0f}M)", flush=True)

    # 1. Single-request climb up to max_n
    if not args.skip_climb:
        caches = m.make_cache()
        cur_n = 0
        for target_n in (256, 4096, 16384, 32768, 49152, 65536):
            if target_n > args.max_n:
                break
            cur_n = fill_to(m, caches, cur_n, target_n, chunk=args.chunk)
            l1 = bench_decode(m, caches, 1)
            l4 = bench_decode(m, caches, 4)
            _, sd = record_obs()
            sw = swap_used_mb()
            print(
                f"  [1-req N={cur_n:5d}] L=1:{l1:5.2f}ms | L=4:{l4:5.2f}ms | "
                f"RSS={rss_gib():.2f}G {mlx_mem()} | swap={sw:.0f}M ({sd:+.0f}M)",
                flush=True,
            )
        del caches
        mx.clear_cache()

    # 2. Multi-request concurrency soak (conc simultaneous caches at conc_n + prefix snapshot/restore!)
    print(f"\n--- conc={args.conc} x N={args.conc_n} + prefix snapshot/restore (clone_conc={args.clone_conc}) ---", flush=True)

    def _deep_clone_cache_list(src_list):
        fresh = m.make_cache()
        evals = []
        for dst, src in zip(fresh, src_list):
            if hasattr(src, "cache"):
                dst.cache = [None if x is None else mx.contiguous(x + mx.zeros_like(x)) for x in src.cache]
                evals.extend(x for x in dst.cache if x is not None)
            else:
                if isinstance(src.keys, tuple):
                    dst.keys = tuple(mx.contiguous(x + mx.zeros_like(x)) for x in src.keys)
                    dst.values = tuple(mx.contiguous(x + mx.zeros_like(x)) for x in src.values)
                    evals.extend(dst.keys)
                    evals.extend(dst.values)
                else:
                    dst.keys = None if src.keys is None else mx.contiguous(src.keys + mx.zeros_like(src.keys))
                    dst.values = None if src.values is None else mx.contiguous(src.values + mx.zeros_like(src.values))
                    if dst.keys is not None:
                        evals.extend((dst.keys, dst.values))
                dst.offset = src.offset
                if getattr(src, "index_keys", None) is not None:
                    dst.index_keys = mx.contiguous(src.index_keys + mx.zeros_like(src.index_keys))
                    dst.index_position_ids = mx.contiguous(src.index_position_ids + mx.zeros_like(src.index_position_ids))
                    evals.extend((dst.index_keys, dst.index_position_ids))
        if evals:
            mx.eval(*evals)
        return fresh

    snaps = []
    t_snap_ms = []
    if args.clone_conc and args.conc > 1:
        rc0 = m.make_cache()
        fill_to(m, rc0, 0, args.conc_n - args.chunk, chunk=args.chunk)
        record_obs()
        req_caches = [rc0] + [_deep_clone_cache_list(rc0) for _ in range(args.conc - 1)]
        mx.clear_cache()
        record_obs()
        # Now run REAL live chunk=128 prefill + snapshot + +64 advance on ALL conc distinct live caches!
        for rc in req_caches:
            fill_to(m, rc, args.conc_n - args.chunk, args.conc_n, chunk=args.chunk)
            ts0 = time.perf_counter()
            snaps.append(m.snapshot_prefix(rc))
            t_snap_ms.append((time.perf_counter() - ts0) * 1000.0)
            fill_to(m, rc, args.conc_n, args.conc_n + 64, chunk=64)
            record_obs()
    else:
        req_caches = [m.make_cache() for _ in range(args.conc)]
        for i, rc in enumerate(req_caches):
            fill_to(m, rc, 0, args.conc_n, chunk=args.chunk)
            ts0 = time.perf_counter()
            snaps.append(m.snapshot_prefix(rc))
            t_snap_ms.append((time.perf_counter() - ts0) * 1000.0)
            # Advance 64 tokens past prefix, then restore prefix
            fill_to(m, rc, args.conc_n, args.conc_n + 64, chunk=64)
            record_obs()
    l1_conc = [bench_decode(m, rc, 1, iters=5) for rc in req_caches]
    l4_conc = [bench_decode(m, rc, 4, iters=5) for rc in req_caches]
    record_obs()
    t_rest0 = time.perf_counter()
    for i in range(args.conc):
        req_caches[i] = m.restore_prefix(req_caches[i], snaps[i])
    mx.clear_cache()
    t_rest_ms = (time.perf_counter() - t_rest0) * 1000.0 / args.conc
    _, sd = record_obs()
    sw = swap_used_mb()
    print(
        f"  [conc={args.conc} x {args.conc_n}] L=1_med={med(l1_conc):.2f}ms | L=4_med={med(l4_conc):.2f}ms | "
        f"snap={med(t_snap_ms):.2f}ms | restore={t_rest_ms:.2f}ms | "
        f"RSS={rss_gib():.2f}G {mlx_mem()} | swap={sw:.0f}M ({sd:+.0f}M)",
        flush=True,
    )
    del req_caches, snaps
    mx.clear_cache()

    reasons = []
    if missing_meas:
        reasons.append("missing swap measurement")
    if worst_peak_gib >= args.max_peak_gib:
        reasons.append(f"worst_peak={worst_peak_gib:.2f}G >= {args.max_peak_gib:.2f}G")
    if worst_swap_delta_mb >= args.max_swap_delta_mb:
        reasons.append(f"worst_swap_delta={worst_swap_delta_mb:+.0f}M >= {args.max_swap_delta_mb:.0f}M")
    if reasons:
        print(
            f"[FAIL] worst_peak={worst_peak_gib:.2f}G worst_swap_delta={worst_swap_delta_mb:+.0f}M "
            f"Peak_RSS={rss_gib():.2f}G | reasons: {'; '.join(reasons)}",
            flush=True,
        )
        sys.exit(1)
    print(
        f"[PASS] worst_peak={worst_peak_gib:.2f}G (<{args.max_peak_gib:.2f}G) "
        f"worst_swap_delta={worst_swap_delta_mb:+.0f}M (<{args.max_swap_delta_mb:.0f}M) "
        f"Peak_RSS={rss_gib():.2f}G",
        flush=True,
    )


if __name__ == "__main__":
    main()

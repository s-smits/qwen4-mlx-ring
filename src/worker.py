#!/usr/bin/env python3
"""Deadlock-free, non-blocking 4-node pipeline worker for Qwen4-35B-A3B (Ranks 1, 2, 3).

Supports both topologies transparently:
  - Topology F (default, 10/14/8/8 or 9/14/9/8): Rank 1 (16 GB) receives `tokens` (int32), embeds + runs prelude layers + SSD PLE;
    Ranks 2 & 3 (8 GB each) receive `h` and run middle layers (2 QSA layers each).
  - Topology A: Ranks 1, 2, 3 all receive `h` and run 8 layers each.

Dedicated single MLX GPU thread owns all GPU ops; separate reader/sender threads prevent Wi-Fi I/O stalls.
Enforces 128 MiB MLX idle cache cap on <=9 GiB hosts + mx.clear_cache() on reset & prefix restore.
"""
from __future__ import annotations

import argparse
import os
import queue
import resource
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import mlx.core as mx
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SRC_DIR.parent
_VENDOR_DIR = Path(os.environ.get("QWEN4_VENDOR_DIR", str(_REPO_ROOT / "vendor")))
_DEFAULT_WEIGHTS = Path(os.environ.get("QWEN4_WEIGHTS_DIR", str(_REPO_ROOT / "weights")))
if str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from protocol import (  # noqa: E402
    FLAG_FAST_VERIFY,
    FLAG_SAVE_PREFIX,
    FLAG_VERIFY,
    FLAG_WIRE_ANY,
    wire_mode_from_flags,
    MSG_PING,
    MSG_PONG,
    MSG_RESET,
    MSG_RESTORE_PREFIX,
    MSG_STEP,
    MSG_STEP_BATCH,
    connect_with_retry,
    decode_commit_aux,
    finish_pack,
    materialize_tensors_mx,
    pack_batch_payload,
    pack_h_bf16_cpu,
    prepare_pack,
    recv_msg,
    send_msg,
    tune_socket,
    unpack_batch_payload,
    unpack_batch_payload_np,
    unpack_tensors,
    unpack_tensors_np,
)
from stage_model import Qwen4StageModel  # noqa: E402


class AsyncSender:
    """Dedicated background TCP ring sender pool (1..4 parallel sockets) with automatic reconnect."""

    def __init__(self, name: str, host: str, port: int, n_conns: Optional[int] = None) -> None:
        self.name = name
        self.host = host
        self.port = port
        if n_conns is None:
            n_conns = int(os.environ.get("QWEN4_TCP_CONNS", "1") or "1")
        self._n_conns = max(1, min(8, int(n_conns)))
        self._qs = [queue.Queue() for _ in range(self._n_conns)]
        self._socks: list[Optional[socket.socket]] = [None] * self._n_conns
        for lane in range(self._n_conns):
            threading.Thread(target=self._run_lane, args=(lane,), daemon=True).start()

    def _lane_for(self, req_id: int, step_id: int = 0, batch_items: Any = None) -> int:
        if self._n_conns == 1:
            return 0
        # Decode batches carry unique monotonic step_id -> even spread across all N sockets;
        # single-req prefill chunks hash by req_id to preserve per-request chunk FIFO.
        key = int(step_id) if batch_items else int(req_id)
        return key % self._n_conns

    def send(
        self,
        msg_type: int,
        req_id: int = 0,
        step_id: int = 0,
        aux: int = 0,
        flags: int = 0,
        payload: bytes = b"",
        batch_items: Any = None,
    ) -> None:
        lane = self._lane_for(req_id, step_id, batch_items)
        self._qs[lane].put((msg_type, req_id, step_id, aux, flags, payload, None))

    def send_cpu_h(
        self,
        msg_type: int,
        req_id: int,
        step_id: int,
        aux: int,
        flags: int,
        h_u16: np.ndarray,
        shape: Tuple[int, ...],
        quant_mode: str,
        meta_floats: Dict[str, float],
        batch_items: Any = None,
        keepalive: Any = None,
    ) -> None:
        """Offload NEON/GCD quantization, bit-packing & TCP send to a lane CPU thread (zero-copy Unified Memory)."""
        lane = self._lane_for(req_id, step_id, batch_items)
        self._qs[lane].put((msg_type, req_id, step_id, aux, flags, None, (h_u16, shape, quant_mode, meta_floats, batch_items, keepalive)))

    def _ensure(self, lane: int) -> socket.socket:
        s = self._socks[lane]
        if s is None:
            s = connect_with_retry(self.host, self.port, timeout=180.0)
            self._socks[lane] = s
            print(f"[{self.name}:L{lane}] Connected -> {self.host}:{self.port}", flush=True)
        return s

    def _run_lane(self, lane: int) -> None:
        q = self._qs[lane]
        while True:
            item = q.get()
            if item is None:
                break
            msg_type, req_id, step_id, aux, flags, payload, cpu_pack = item
            if cpu_pack is not None:
                h_u16, shape, qm, meta_f, b_items, _keepalive = cpu_pack
                payload = pack_h_bf16_cpu(h_u16, shape, qm, meta_floats=meta_f, batch_items=b_items)
                del _keepalive
            while True:
                try:
                    s = self._ensure(lane)
                    send_msg(s, msg_type, req_id=req_id, step_id=step_id, aux=aux, flags=flags, payload=payload)
                    break
                except Exception as exc:
                    print(f"[{self.name}:L{lane}] Send error ({exc}); reconnecting...", flush=True)
                    if self._socks[lane] is not None:
                        try:
                            self._socks[lane].close()
                        except Exception:
                            pass
                        self._socks[lane] = None
                    time.sleep(0.25)


def _start_tcp_reader(
    name: str,
    listen_port: int,
    work_q: queue.Queue,
    upstream_host: Optional[str] = None,
    async_unpack: bool = False,
    ple_model: Any = None,
) -> None:
    def loop() -> None:
        srv = None
        if not upstream_host:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", listen_port))
            srv.listen(16)
            print(f"[{name}] Listening on 0.0.0.0:{listen_port}", flush=True)
        else:
            print(f"[{name}] Reverse-dialing {upstream_host}:{listen_port}", flush=True)

        ple_cfg = getattr(ple_model, "_ple_np_cfg", None) if (ple_model is not None and getattr(ple_model, "has_ple", False)) else None
        ple_ctx_len = int(ple_cfg[2]) if ple_cfg is not None else 0
        ple_eos_id = int(ple_cfg[3]) if ple_cfg is not None else 0
        ple_hist: Dict[int, list] = {}
        ple_pending: Dict[int, Tuple[list, list]] = {}
        ple_snaps: Dict[int, list] = {}
        ple_lock = threading.Lock()

        def _maybe_prepare_ple(mtype: int, fl: int, rid: int, aux: int, unpacked_obj: Any) -> Optional[np.ndarray]:
            if ple_cfg is None or unpacked_obj is None:
                return None
            try:
                with ple_lock:
                    if mtype == MSG_RESET:
                        ple_hist.pop(rid, None)
                        ple_pending.pop(rid, None)
                        ple_snaps.pop(rid, None)
                        return None
                    if mtype == MSG_RESTORE_PREFIX:
                        ple_hist.pop(rid, None)
                        ple_pending.pop(rid, None)
                        snap = ple_snaps.pop(rid, None)
                        if snap is not None:
                            ple_hist[aux] = list(snap)
                        return None
                    if mtype == MSG_STEP:
                        np_t, _meta = unpacked_obj
                        tok_entry = np_t.get("tokens")
                        if tok_entry is None:
                            return None
                        tok_arr = tok_entry[2]
                        items_list = [(rid, 0, aux)]
                    elif mtype == MSG_STEP_BATCH:
                        items_list, np_t, _meta = unpacked_obj
                        tok_entry = np_t.get("tokens")
                        if tok_entry is None:
                            return None
                        tok_arr = tok_entry[2]
                    else:
                        return None
                    if tok_arr.ndim != 2 or tok_arr.shape[0] != len(items_list):
                        return None
                    is_ver = bool(fl & FLAG_VERIFY) and int(tok_arr.shape[1]) > 1
                    hist_rows = []
                    for idx_i, (r_id, _sid, i_aux) in enumerate(items_list):
                        pend = ple_pending.pop(r_id, None)
                        if pend is not None:
                            p_hist, p_toks = pend
                            pv, pk = decode_commit_aux(i_aux)
                            cur_h = (p_hist + (p_toks[:pk] if pv > 0 else []))[-ple_ctx_len:]
                        else:
                            cur_h = ple_hist.get(r_id)
                            if cur_h is None:
                                cur_h = [ple_eos_id] * ple_ctx_len
                        hist_rows.append(cur_h)
                        row_toks = tok_arr[idx_i].tolist()
                        if is_ver:
                            ple_pending[r_id] = (cur_h, row_toks)
                        else:
                            new_h = (cur_h + row_toks)[-ple_ctx_len:]
                            ple_hist[r_id] = new_h
                            if mtype == MSG_STEP and (fl & FLAG_SAVE_PREFIX):
                                ple_snaps[r_id] = list(new_h)
                return ple_model.lookup_ple_np_u16(tok_arr, np.asarray(hist_rows, dtype=np.int64))
            except Exception:
                return None

        def _handle_conn(conn: socket.socket) -> None:
            try:
                while True:
                    msg = recv_msg(conn)
                    unpacked = None
                    pre_ple_u16 = None
                    if async_unpack:
                        mtype, fl, rid, _sid, aux, pl = msg
                        if mtype == MSG_STEP and pl:
                            unpacked = unpack_tensors_np(pl)
                            pre_ple_u16 = _maybe_prepare_ple(mtype, fl, rid, aux, unpacked)
                        elif mtype == MSG_STEP_BATCH and pl:
                            unpacked = unpack_batch_payload_np(pl)
                            pre_ple_u16 = _maybe_prepare_ple(mtype, fl, rid, aux, unpacked)
                        elif mtype in (MSG_RESET, MSG_RESTORE_PREFIX):
                            _maybe_prepare_ple(mtype, fl, rid, aux, True)
                    work_q.put((time.perf_counter(), msg, unpacked, pre_ple_u16))
            except Exception as exc:
                print(f"[{name}] Upstream disconnected ({exc}); waiting...", flush=True)
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

        while True:
            if srv is not None:
                conn, addr = srv.accept()
                tune_socket(conn)
                print(f"[{name}] Accepted connection from {addr}", flush=True)
                threading.Thread(target=_handle_conn, args=(conn,), daemon=True).start()
            else:
                conn = connect_with_retry(upstream_host, listen_port, timeout=180.0)
                print(f"[{name}] Connected upstream -> {upstream_host}:{listen_port}", flush=True)
                _handle_conn(conn)
                time.sleep(0.5)

    threading.Thread(target=loop, daemon=True).start()


def _warmup_stage(rank: int, model: Qwen4StageModel) -> None:
    t0 = time.perf_counter()
    width = model.text.hc_count * model.text.hidden_size
    for seq_len in (1, 4):
        c = model.make_cache()
        if model.has_embed:
            toks = mx.zeros((1, seq_len), dtype=mx.int32)
            out, _ = model.forward_tokens(toks, c, target_verify=(seq_len > 1))
            mx.eval(out)
            del c, toks, out
        else:
            h = mx.zeros((1, seq_len, width), dtype=mx.bfloat16)
            out = model.forward_stage(h, c, target_verify=(seq_len > 1))
            mx.eval(out)
            del c, h, out
    mx.clear_cache()
    print(f"[rank{rank}] Metal warmup (L=1,4) complete in {time.perf_counter() - t0:.2f}s", flush=True)


def run_worker(
    rank: int,
    listen_port: int,
    next_host: str,
    next_port: int,
    upstream_host: Optional[str] = None,
    stage_dir: Optional[Path] = None,
    kv_bits: int = 0,
    ple_interleaved: bool = False,
    ple_cache_rows: int = 65536,
    measure_ple: bool = False,
    compile_mlp: bool = False,
    async_unpack: bool = False,
    moe_top_k: int = 0,
    moe_top_k_mid: int = 0,
) -> None:
    stage_dir = stage_dir or _DEFAULT_WEIGHTS
    try:
        total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        cache_cap = 128 * 1024 * 1024 if total_ram <= 9 * (1024 ** 3) else 512 * 1024 * 1024
        mx.set_cache_limit(cache_cap)
        if total_ram <= 9 * (1024 ** 3) and hasattr(mx, "set_wired_limit"):
            try:
                mx.set_wired_limit(6000 * 1024 * 1024)
            except Exception:
                pass
        print(
            f"[rank{rank}] MLX cache limit set to {cache_cap // (1024 * 1024)} MiB "
            f"(RAM={total_ram // (1024 ** 3)} GiB)",
            flush=True,
        )
    except Exception:
        pass

    t0 = time.perf_counter()
    print(f"[rank{rank}] Loading Qwen4 stage weights from {stage_dir} ...", flush=True)
    model = Qwen4StageModel(
        rank,
        stage_dir,
        kv_bits=kv_bits,
        ple_interleaved=ple_interleaved,
        ple_cache_rows=ple_cache_rows,
        compile_mlp=compile_mlp,
        moe_top_k=moe_top_k,
        moe_top_k_mid=moe_top_k_mid,
    )
    print(
        f"[rank{rank}] Loaded layers {model.layer_ids} (has_embed={model.has_embed}, "
        f"ple={model.ple_mode_label}, compile_mlp={compile_mlp}, async_unpack={async_unpack}) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    _warmup_stage(rank, model)

    work_q: queue.Queue = queue.Queue()
    down_sender = AsyncSender(f"rank{rank}->next", next_host, next_port)
    _start_tcp_reader(
        f"rank{rank}-in",
        listen_port,
        work_q,
        upstream_host=upstream_host,
        async_unpack=async_unpack,
        ple_model=model if model.has_ple else None,
    )

    caches_by_req: Dict[int, list] = {}
    pending_tx: Dict[int, Tuple[Any, int]] = {}
    prefix_snaps: Dict[int, list] = {}
    ple_cfg = getattr(model, "_ple_np_cfg", None) if model.has_ple else None
    ple_ctx_len = int(ple_cfg[2]) if ple_cfg is not None else 0
    ple_eos_id = int(ple_cfg[3]) if ple_cfg is not None else 0
    cpu_ple_hist: Dict[int, list] = {}
    cpu_ple_pending: Dict[int, Tuple[list, list]] = {}
    cpu_ple_snaps: Dict[int, list] = {}

    def _ple_commit(rid: int, prev_v: int, prev_k: int) -> None:
        if ple_cfg is None:
            return
        pend = cpu_ple_pending.pop(rid, None)
        if pend is not None:
            p_hist, p_toks = pend
            cpu_ple_hist[rid] = (p_hist + (p_toks[:prev_k] if prev_v > 0 else []))[-ple_ctx_len:]

    def get_cache(rid: int) -> list:
        c = caches_by_req.get(rid)
        if c is None:
            c = model.make_cache()
            caches_by_req[rid] = c
        return c

    def evict_req(rid: int) -> None:
        tx_info = pending_tx.pop(rid, None)
        c = caches_by_req.pop(rid, None)
        if tx_info is not None and c is not None:
            try:
                model.abort_speculative(c, tx_info[0])
            except Exception:
                pass
        prefix_snaps.pop(rid, None)
        cpu_ple_hist.pop(rid, None)
        cpu_ple_pending.pop(rid, None)
        cpu_ple_snaps.pop(rid, None)

    while True:
        _t_recv, msg, pre_unpacked, pre_ple_u16 = work_q.get()
        msg_type, flags, req_id, step_id, aux, payload = msg
        try:
            if msg_type == MSG_PING:
                out_type = MSG_PONG if rank == 3 else MSG_PING
                down_sender.send(out_type, req_id, step_id, aux, flags, payload)
                continue

            if msg_type == MSG_RESET:
                evict_req(req_id)
                mx.clear_cache()
                if rank in (1, 2):
                    down_sender.send(MSG_RESET, req_id, step_id, aux, flags, b"")
                continue

            if msg_type == MSG_RESTORE_PREFIX:
                new_rid = aux
                tx_info = pending_tx.pop(req_id, None)
                old_cache = caches_by_req.pop(req_id, None)
                if tx_info is not None and old_cache is not None:
                    try:
                        model.abort_speculative(old_cache, tx_info[0])
                    except Exception:
                        pass
                snap = prefix_snaps.pop(req_id, None)
                ple_snap = cpu_ple_snaps.pop(req_id, None)
                cpu_ple_hist.pop(req_id, None)
                cpu_ple_pending.pop(req_id, None)
                if old_cache is not None and snap is not None:
                    caches_by_req[new_rid] = model.restore_prefix(old_cache, snap)
                    if ple_snap is not None:
                        cpu_ple_hist[new_rid] = list(ple_snap)
                    mx.clear_cache()
                else:
                    print(f"[rank{rank}] WARNING: missing prefix cache/snap for req={req_id} -> {new_rid}", flush=True)
                if rank in (1, 2):
                    down_sender.send(MSG_RESTORE_PREFIX, req_id, step_id, new_rid, flags, b"")
                continue

            if msg_type == MSG_STEP:
                if pre_unpacked is not None:
                    np_tensors, meta = pre_unpacked
                    tensors = materialize_tensors_mx(np_tensors)
                else:
                    tensors, meta = unpack_tensors(payload)
                cache = get_cache(req_id)

                prev_verify_len, prev_keep_len = decode_commit_aux(aux)
                _ple_commit(req_id, prev_verify_len, prev_keep_len)
                tx_info = pending_tx.pop(req_id, None)
                if tx_info is not None:
                    tx_obj, tx_len = tx_info
                    if prev_verify_len > 0:
                        model.commit_speculative(cache, tx_obj, prev_keep_len, tx_len)
                    else:
                        model.abort_speculative(cache, tx_obj)

                if "tokens" in tensors:
                    tok_in = tensors["tokens"]
                    seq_len = int(tok_in.shape[1])
                    is_verify = bool(flags & FLAG_VERIFY) and seq_len > 1
                    use_tv = is_verify and not bool(flags & FLAG_FAST_VERIFY)
                    use_fast_b1 = is_verify and not use_tv and seq_len <= 8
                    if ple_cfg is not None:
                        tok_row_s = (
                            pre_unpacked[0]["tokens"][2][0].tolist()
                            if (pre_unpacked is not None and "tokens" in pre_unpacked[0])
                            else np.array(tok_in)[0].tolist()
                        )
                        cur_h = cpu_ple_hist.get(req_id, [ple_eos_id] * ple_ctx_len)
                        if is_verify:
                            cpu_ple_pending[req_id] = (cur_h, tok_row_s)
                        else:
                            cpu_ple_hist[req_id] = (cur_h + tok_row_s)[-ple_ctx_len:]
                    if is_verify:
                        tx = model.begin_speculative(cache, seq_len, batched=use_fast_b1)
                        pending_tx[req_id] = (tx, seq_len)
                    t_g0 = time.perf_counter()
                    pre_ple_mx = (
                        mx.array(pre_ple_u16, dtype=mx.uint16).view(mx.bfloat16)
                        if pre_ple_u16 is not None
                        else None
                    )
                    if use_fast_b1:
                        h_out = model.forward_tokens_batch(
                            tok_in, [cache], speculative=True, precomputed_ple=pre_ple_mx
                        )
                        ple_ms = 0.0
                    else:
                        h_out, ple_ms = model.forward_tokens(
                            tok_in,
                            cache,
                            target_verify=use_tv,
                            speculative=is_verify,
                            measure_ple=(measure_ple and model.has_ple),
                            precomputed_ple=pre_ple_mx,
                        )
                    if "next_tokens" in tensors and model.has_ple:
                        model.prefetch_ple(tensors["next_tokens"], tok_in)
                    qm = wire_mode_from_flags(flags, rank) if (flags & FLAG_WIRE_ANY) else "raw"
                    if qm in ("wht5", "wht6", "wht8", "int6", "int8", "wht32_5", "wht32_4a", "wf6654", "wf6554", "raw") and h_out.dtype == mx.bfloat16:
                        mx.eval(h_out)
                        meta[f"r{rank}_gpu_ms"] = (time.perf_counter() - t_g0) * 1000.0
                        if ple_ms > 0.0:
                            meta["ple_ms"] = ple_ms
                        h_u16_mx = h_out.view(mx.uint16)
                        h_u16 = np.asarray(h_u16_mx)
                        if flags & FLAG_SAVE_PREFIX:
                            prefix_snaps[req_id] = model.snapshot_prefix(cache)
                            if req_id in cpu_ple_hist:
                                cpu_ple_snaps[req_id] = list(cpu_ple_hist[req_id])
                        down_sender.send_cpu_h(
                            MSG_STEP, req_id, step_id, aux, flags, h_u16, tuple(h_out.shape), qm, dict(meta), keepalive=h_u16_mx
                        )
                        continue
                    qk = {"h"} if (flags & FLAG_WIRE_ANY) else set()
                    prep, to_eval = prepare_pack({"h": h_out}, quant_keys=qk, quant_mode=qm)
                    mx.eval(*to_eval)
                    meta[f"r{rank}_gpu_ms"] = (time.perf_counter() - t_g0) * 1000.0
                    if ple_ms > 0.0:
                        meta["ple_ms"] = ple_ms
                else:
                    h_in = tensors["h"]
                    seq_len = int(h_in.shape[1])
                    is_verify = bool(flags & FLAG_VERIFY) and seq_len > 1
                    use_tv = is_verify and not bool(flags & FLAG_FAST_VERIFY)
                    use_fast_b1 = is_verify and not use_tv and seq_len <= 8
                    if is_verify:
                        tx = model.begin_speculative(cache, seq_len, batched=use_fast_b1)
                        pending_tx[req_id] = (tx, seq_len)
                    t_g0 = time.perf_counter()
                    if use_fast_b1:
                        h_out = model.forward_stage_batch(h_in, [cache], speculative=True)
                    else:
                        h_out = model.forward_stage(h_in, cache, target_verify=use_tv, speculative=is_verify)
                    qm = wire_mode_from_flags(flags, rank) if (flags & FLAG_WIRE_ANY) else "raw"
                    if qm in ("wht5", "wht6", "wht8", "int6", "int8", "wht32_5", "wht32_4a", "wf6654", "wf6554", "raw") and h_out.dtype == mx.bfloat16:
                        mx.eval(h_out)
                        meta[f"r{rank}_gpu_ms"] = (time.perf_counter() - t_g0) * 1000.0
                        h_u16_mx = h_out.view(mx.uint16)
                        h_u16 = np.asarray(h_u16_mx)
                        if flags & FLAG_SAVE_PREFIX:
                            prefix_snaps[req_id] = model.snapshot_prefix(cache)
                        down_sender.send_cpu_h(
                            MSG_STEP, req_id, step_id, aux, flags, h_u16, tuple(h_out.shape), qm, dict(meta), keepalive=h_u16_mx
                        )
                        continue
                    qk = {"h"} if (flags & FLAG_WIRE_ANY) else set()
                    prep, to_eval = prepare_pack({"h": h_out}, quant_keys=qk, quant_mode=qm)
                    mx.eval(*to_eval)
                    meta[f"r{rank}_gpu_ms"] = (time.perf_counter() - t_g0) * 1000.0

                if flags & FLAG_SAVE_PREFIX:
                    prefix_snaps[req_id] = model.snapshot_prefix(cache)

                out_payload = finish_pack(prep, [], meta_floats=meta)
                down_sender.send(MSG_STEP, req_id, step_id, aux, flags, out_payload)
                continue

            if msg_type == MSG_STEP_BATCH:
                q_wait_ms = (time.perf_counter() - _t_recv) * 1000.0
                if pre_unpacked is not None:
                    items, np_tensors, meta = pre_unpacked
                    tensors = materialize_tensors_mx(np_tensors)
                else:
                    items, tensors, meta = unpack_batch_payload(payload)
                meta[f"r{rank}_q_ms"] = q_wait_ms
                per_req_caches = []
                for rid, _sid, item_aux in items:
                    c = get_cache(rid)
                    prev_v, prev_k = decode_commit_aux(item_aux)
                    _ple_commit(rid, prev_v, prev_k)
                    tx_info = pending_tx.pop(rid, None)
                    if tx_info is not None:
                        tx_obj, tx_len = tx_info
                        if prev_v > 0:
                            model.commit_speculative(c, tx_obj, prev_k, tx_len)
                        else:
                            model.abort_speculative(c, tx_obj)
                    per_req_caches.append(c)

                if "tokens" in tensors:
                    tok_in = tensors["tokens"]
                    seq_len = int(tok_in.shape[1])
                    is_verify = bool(flags & FLAG_VERIFY) and seq_len > 1
                    if is_verify:
                        for (rid, _sid, _aux), c in zip(items, per_req_caches):
                            pending_tx[rid] = (model.begin_speculative(c, seq_len, batched=True), seq_len)
                    t_g0 = time.perf_counter()
                    pre_ple_mx = (
                        mx.array(pre_ple_u16, dtype=mx.uint16).view(mx.bfloat16)
                        if pre_ple_u16 is not None
                        else None
                    )
                    h_out = model.forward_tokens_batch(
                        tok_in, per_req_caches, speculative=is_verify, precomputed_ple=pre_ple_mx
                    )
                else:
                    h_in = tensors["h"]
                    seq_len = int(h_in.shape[1])
                    is_verify = bool(flags & FLAG_VERIFY) and seq_len > 1
                    if is_verify:
                        for (rid, _sid, _aux), c in zip(items, per_req_caches):
                            pending_tx[rid] = (model.begin_speculative(c, seq_len, batched=True), seq_len)
                    t_g0 = time.perf_counter()
                    h_out = model.forward_stage_batch(h_in, per_req_caches, speculative=is_verify)

                qm = wire_mode_from_flags(flags, rank) if (flags & FLAG_WIRE_ANY) else "raw"
                if qm in ("wht5", "wht6", "wht8", "int6", "int8", "wht32_5", "wht32_4a", "wf6654", "wf6554", "raw") and h_out.dtype == mx.bfloat16:
                    mx.eval(h_out)
                    meta[f"r{rank}_gpu_ms"] = (time.perf_counter() - t_g0) * 1000.0
                    meta[f"r{rank}_peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3)
                    if model.has_ple:
                        pstats = model.ple_cache_stats()
                        if "hits" in pstats:
                            meta["ple_hits"] = float(pstats["hits"])
                            meta["ple_misses"] = float(pstats["misses"])
                            meta["ple_hit_rate"] = float(pstats["hit_rate"])
                    h_u16_mx = h_out.view(mx.uint16)
                    h_u16 = np.asarray(h_u16_mx)
                    down_sender.send_cpu_h(
                        MSG_STEP_BATCH, req_id, step_id, aux, flags, h_u16, tuple(h_out.shape), qm, dict(meta), batch_items=items, keepalive=h_u16_mx
                    )
                    continue
                qk = {"h"} if (flags & FLAG_WIRE_ANY) else set()
                prep, to_eval = prepare_pack({"h": h_out}, quant_keys=qk, quant_mode=qm)
                mx.eval(*to_eval)
                meta[f"r{rank}_gpu_ms"] = (time.perf_counter() - t_g0) * 1000.0
                meta[f"r{rank}_peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3)
                out_t = finish_pack(prep, [], meta_floats=meta)
                down_sender.send(MSG_STEP_BATCH, req_id, step_id, aux, flags, pack_batch_payload(items, out_t))
                continue

            print(f"[rank{rank}] Unknown msg_type={msg_type}", flush=True)
        except Exception as exc:
            import traceback
            print(f"[rank{rank}] ERROR handling msg_type={msg_type} req={req_id}: {exc}", flush=True)
            traceback.print_exc()
            evict_req(req_id)
            mx.clear_cache()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--upstream-host", type=str, default=None)
    p.add_argument("--next-host", type=str, required=True)
    p.add_argument("--next-port", type=int, required=True)
    p.add_argument("--stage-dir", type=str, default=str(_DEFAULT_WEIGHTS))
    p.add_argument("--kv-bits", type=int, default=0, choices=[0, 4, 8, 84])
    p.add_argument("--ple-interleaved", action="store_true")
    p.add_argument("--ple-cache-rows", type=int, default=65536)
    p.add_argument("--ple-timing", action="store_true")
    p.add_argument("--no-ple-timing", action="store_true")
    p.add_argument("--compile-mlp", action="store_true")
    p.add_argument("--async-unpack", action="store_true")
    p.add_argument("--moe-top-k", type=int, default=0)
    p.add_argument("--moe-top-k-mid", type=int, default=0)
    args = p.parse_args()
    run_worker(
        rank=args.rank,
        listen_port=args.port,
        next_host=args.next_host,
        next_port=args.next_port,
        upstream_host=args.upstream_host,
        stage_dir=Path(args.stage_dir),
        kv_bits=args.kv_bits,
        ple_interleaved=args.ple_interleaved,
        ple_cache_rows=args.ple_cache_rows,
        measure_ple=bool(args.ple_timing and not args.no_ple_timing),
        compile_mlp=args.compile_mlp,
        async_unpack=args.async_unpack,
        moe_top_k=args.moe_top_k,
        moe_top_k_mid=args.moe_top_k_mid,
    )


if __name__ == "__main__":
    main()

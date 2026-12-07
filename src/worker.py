#!/usr/bin/env python3
"""Deadlock-free, non-blocking 4-node pipeline worker for Qwen4-35B-A3B (Ranks 1, 2, 3 — Topology F).

Dedicated single MLX GPU thread owns all Metal ops; separate reader and 4-socket parallel
AsyncSender threads overlap TCP I/O, ARM64 NEON wire encode/decode, and SSD PLE slab lookup.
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

_CLUSTER_DIR = Path.home() / ".qwen4-cluster"
for _p in (str(_CLUSTER_DIR / "vendor"), str(_CLUSTER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cluster_config import ClusterConfig, env_int, get_cluster_config, load_cluster_config  # noqa: E402
from prefix_disk import DiskPrefixStore  # noqa: E402
from protocol import (  # noqa: E402
    FLAG_FAST_VERIFY, FLAG_RESTORE_OK, FLAG_SAVE_PREFIX, FLAG_VERIFY, FLAG_WIRE_ANY,
    MSG_PING, MSG_PONG, MSG_RESET, MSG_RESTORE_PREFIX, MSG_SPILL_PREFIX, MSG_STEP, MSG_STEP_BATCH,
    connect_with_retry, decode_commit_aux, materialize_tensors_mx, pack_h_bf16_cpu,
    read_swap_used_mb, recv_msg, send_msg, tune_socket, unpack_batch_payload,
    unpack_batch_payload_np, unpack_tensors, unpack_tensors_np, wire_mode_from_flags,
)
from stage_model import Qwen4StageModel  # noqa: E402


class AsyncSender:
    """Dedicated background TCP ring sender pool (1..4 parallel sockets) with automatic reconnect."""

    def __init__(self, name: str, host: str, port: int, n_conns: Optional[int] = None) -> None:
        self.name, self.host, self.port = name, host, port
        default_conns = get_cluster_config().transport.tcp_conns
        n = env_int("QWEN4_TCP_CONNS", default_conns) if n_conns is None else int(n_conns)
        self._n_conns = max(1, min(8, n))
        self._qs = [queue.Queue() for _ in range(self._n_conns)]
        self._socks: list[Optional[socket.socket]] = [None] * self._n_conns
        for lane in range(self._n_conns):
            threading.Thread(target=self._run_lane, args=(lane,), daemon=True).start()

    def _lane_for(self, msg_type: int, req_id: int, step_id: int = 0, aux: int = 0, batch_items: Any = None) -> int:
        # Decode batches spread across all N sockets via monotonic step_id; prefix restores travel on new_rid (aux)
        # so the first MSG_STEP(new_rid) can never overtake MSG_RESTORE_PREFIX across parallel sockets.
        if self._n_conns == 1:
            return 0
        if batch_items:
            return int(step_id) % self._n_conns
        if msg_type == MSG_RESTORE_PREFIX:
            return int(aux) % self._n_conns
        return int(req_id) % self._n_conns

    def send(self, msg_type: int, req_id: int = 0, step_id: int = 0, aux: int = 0, flags: int = 0, payload: bytes = b"", batch_items: Any = None) -> None:
        self._qs[self._lane_for(msg_type, req_id, step_id, aux, batch_items)].put((msg_type, req_id, step_id, aux, flags, payload, None))

    def send_cpu_h(
        self, msg_type: int, req_id: int, step_id: int, aux: int, flags: int, h_u16: np.ndarray,
        shape: Tuple[int, ...], quant_mode: str, meta_floats: Dict[str, float],
        batch_items: Any = None, keepalive: Any = None,
    ) -> None:
        """Offload NEON/GCD wire quantization, bit-packing & TCP send to a lane CPU thread."""
        self._qs[self._lane_for(msg_type, req_id, step_id, aux, batch_items)].put(
            (msg_type, req_id, step_id, aux, flags, None, (h_u16, shape, quant_mode, meta_floats, batch_items, keepalive))
        )

    def _run_lane(self, lane: int) -> None:
        q = self._qs[lane]
        while (item := q.get()) is not None:
            msg_type, req_id, step_id, aux, flags, payload, cpu_pack = item
            if cpu_pack is not None:
                h_u16, shape, qm, meta_f, b_items, _keepalive = cpu_pack
                payload = pack_h_bf16_cpu(h_u16, shape, qm, meta_floats=meta_f, batch_items=b_items)
                del _keepalive
            while True:
                try:
                    if self._socks[lane] is None:
                        self._socks[lane] = connect_with_retry(self.host, self.port, timeout=180.0)
                        print(f"[{self.name}:L{lane}] Connected -> {self.host}:{self.port}", flush=True)
                    send_msg(self._socks[lane], msg_type, req_id=req_id, step_id=step_id, aux=aux, flags=flags, payload=payload)
                    break
                except Exception as exc:
                    print(f"[{self.name}:L{lane}] Send error ({exc}); reconnecting...", flush=True)
                    if self._socks[lane] is not None:
                        try: self._socks[lane].close()
                        except Exception: pass
                        self._socks[lane] = None
                    time.sleep(0.25)


def _start_tcp_reader(
    name: str, listen_port: int, work_q: queue.Queue, upstream_host: Optional[str] = None,
    async_unpack: bool = True, ple_model: Any = None,
) -> None:
    def loop() -> None:
        srv = None
        if not upstream_host:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", listen_port)); srv.listen(16)
            print(f"[{name}] Listening on 0.0.0.0:{listen_port}", flush=True)
        else:
            print(f"[{name}] Reverse-dialing {upstream_host}:{listen_port}", flush=True)

        ple_cfg = getattr(ple_model, "_ple_np_cfg", None) if (ple_model is not None and ple_model.has_ple) else None
        ple_ctx_len = int(ple_cfg[2]) if ple_cfg is not None else 0
        ple_eos_id = int(ple_cfg[3]) if ple_cfg is not None else 0
        ple_hist: Dict[int, list] = {}
        ple_pending: Dict[int, Tuple[list, list]] = {}
        ple_snaps: Dict[int, list] = {}
        ple_lock = threading.Lock()

        def _prepare_ple(mtype: int, fl: int, rid: int, aux: int, unpacked: Any) -> Optional[np.ndarray]:
            if ple_cfg is None or unpacked is None:
                return None
            try:
                with ple_lock:
                    if mtype == MSG_RESET:
                        if rid == 0:
                            ple_hist.clear(); ple_pending.clear(); ple_snaps.clear()
                        else:
                            ple_hist.pop(rid, None); ple_pending.pop(rid, None); ple_snaps.pop(rid, None)
                        return None
                    if mtype == MSG_RESTORE_PREFIX:
                        ple_hist.pop(rid, None); ple_pending.pop(rid, None)
                        if (snap := ple_snaps.get(rid)) is not None: ple_hist[aux] = list(snap)
                        else: ple_hist.pop(aux, None)
                        return None
                    if mtype == MSG_SPILL_PREFIX:
                        ple_hist.pop(rid, None); ple_pending.pop(rid, None)
                        return None
                    if mtype == MSG_STEP:
                        np_t, _ = unpacked; items_list = [(rid, 0, aux)]
                    elif mtype == MSG_STEP_BATCH:
                        items_list, np_t, _ = unpacked
                    else:
                        return None
                    tok_entry = np_t.get("tokens")
                    if tok_entry is None: return None
                    tok_arr = tok_entry[2]
                    if tok_arr.ndim != 2 or tok_arr.shape[0] != len(items_list): return None
                    is_ver = bool(fl & FLAG_VERIFY) and int(tok_arr.shape[1]) > 1
                    hist_rows = []
                    for idx_i, (r_id, _sid, i_aux) in enumerate(items_list):
                        if (pend := ple_pending.pop(r_id, None)) is not None:
                            pv, pk = decode_commit_aux(i_aux)
                            cur_h = (pend[0] + (pend[1][:pk] if pv > 0 else []))[-ple_ctx_len:]
                        else:
                            cur_h = ple_hist.get(r_id) or [ple_eos_id] * ple_ctx_len
                        hist_rows.append(cur_h)
                        row_toks = tok_arr[idx_i].tolist()
                        if is_ver:
                            ple_pending[r_id] = (cur_h, row_toks)
                        else:
                            new_h = (cur_h + row_toks)[-ple_ctx_len:]
                            ple_hist[r_id] = new_h
                            if mtype == MSG_STEP and (fl & FLAG_SAVE_PREFIX): ple_snaps[r_id] = list(new_h)
                return ple_model.lookup_ple_np_u16(tok_arr, np.asarray(hist_rows, dtype=np.int64))
            except Exception:
                return None

        def _handle_conn(conn: socket.socket) -> None:
            try:
                while True:
                    msg = recv_msg(conn)
                    unpacked = pre_ple = None
                    if async_unpack:
                        mtype, fl, rid, _sid, aux, pl = msg
                        if mtype == MSG_STEP and pl:
                            unpacked = unpack_tensors_np(pl); pre_ple = _prepare_ple(mtype, fl, rid, aux, unpacked)
                        elif mtype == MSG_STEP_BATCH and pl:
                            unpacked = unpack_batch_payload_np(pl); pre_ple = _prepare_ple(mtype, fl, rid, aux, unpacked)
                        elif mtype in (MSG_RESET, MSG_RESTORE_PREFIX, MSG_SPILL_PREFIX):
                            _prepare_ple(mtype, fl, rid, aux, True)
                    work_q.put((time.perf_counter(), msg, unpacked, pre_ple))
            except Exception as exc:
                print(f"[{name}] Upstream disconnected ({exc}); waiting...", flush=True)
            finally:
                try: conn.close()
                except Exception: pass

        while True:
            if srv is not None:
                conn, addr = srv.accept(); tune_socket(conn)
                print(f"[{name}] Accepted connection from {addr}", flush=True)
                threading.Thread(target=_handle_conn, args=(conn,), daemon=True).start()
            else:
                conn = connect_with_retry(upstream_host, listen_port, timeout=180.0)
                print(f"[{name}] Connected upstream -> {upstream_host}:{listen_port}", flush=True)
                _handle_conn(conn); time.sleep(0.5)

    threading.Thread(target=loop, daemon=True).start()


def _warmup_stage(rank: int, model: Qwen4StageModel) -> None:
    t0, width = time.perf_counter(), model.text.hc_count * model.text.hidden_size
    for sl in (1, 4):
        c = model.make_cache()
        if model.has_embed:
            out, _ = model.forward_tokens(mx.zeros((1, sl), dtype=mx.int32), c, target_verify=(sl > 1))
        else:
            out = model.forward_stage(mx.zeros((1, sl, width), dtype=mx.bfloat16), c, target_verify=(sl > 1))
        mx.eval(out); del c, out
    mx.clear_cache()
    print(f"[rank{rank}] Metal warmup (L=1,4) complete in {time.perf_counter() - t0:.2f}s", flush=True)


def run_worker(
    rank: int, listen_port: int, next_host: str, next_port: int,
    upstream_host: Optional[str] = None, stage_dir: Optional[Path] = None,
    kv_bits: Optional[int] = None, ple_interleaved: Optional[bool] = None,
    ple_cache_rows: Optional[int] = None, compile_mlp: Optional[bool] = None,
    async_unpack: Optional[bool] = None, cluster_cfg: Optional[ClusterConfig] = None,
) -> None:
    cfg = cluster_cfg if cluster_cfg is not None else get_cluster_config()
    stage_dir = stage_dir or cfg.default_stage_dir(_CLUSTER_DIR, rank)
    kv_bits = cfg.kv_bits_for_rank(rank) if kv_bits is None else int(kv_bits)
    ple_interleaved = cfg.model.ple_interleaved if ple_interleaved is None else bool(ple_interleaved)
    ple_cache_rows = cfg.model.ple_cache_rows if ple_cache_rows is None else int(ple_cache_rows)
    compile_mlp = cfg.model.compile_mlp if compile_mlp is None else bool(compile_mlp)
    async_unpack = cfg.model.async_unpack if async_unpack is None else bool(async_unpack)
    low_ram = False
    try:
        total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        low_ram = total_ram <= 9 * (1024**3)
        cache_cap = (64 if low_ram else 512) * 1024 * 1024
        mx.set_cache_limit(cache_cap)
        os_reserve_mb = env_int("QWEN4_OS_RESERVE_MB", cfg.model.os_reserve_mb)
        wired_cap = max(2048 * 1024 * 1024, total_ram - os_reserve_mb * 1024 * 1024)
        if hasattr(mx, "set_wired_limit"):
            try:
                prev_w = mx.set_wired_limit(wired_cap)
                print(
                    f"[rank{rank}] Profile={cfg.profile} ({cfg.sharding.split_label}, conns={env_int('QWEN4_TCP_CONNS', cfg.transport.tcp_conns)}, qos={cfg.transport.tcp_qos}) "
                    f"MLX cache limit {cache_cap // (1024*1024)} MiB, "
                    f"wired limit {wired_cap // (1024*1024)} MiB (prev={int(prev_w) // (1024*1024)} MiB, "
                    f"RAM={total_ram // (1024**3)} GiB, reserve={os_reserve_mb} MiB)",
                    flush=True,
                )
            except Exception as w_exc:
                print(f"[rank{rank}] WARNING: mx.set_wired_limit({wired_cap // (1024*1024)} MiB) failed: {w_exc}", flush=True)
        else:
            print(f"[rank{rank}] Profile={cfg.profile} MLX cache limit {cache_cap // (1024*1024)} MiB (RAM={total_ram // (1024**3)} GiB)", flush=True)
    except Exception:
        pass

    t0 = time.perf_counter()
    print(f"[rank{rank}] Loading Qwen4 stage weights from {stage_dir} ...", flush=True)
    model = Qwen4StageModel(rank, stage_dir, kv_bits=kv_bits, ple_interleaved=ple_interleaved, ple_cache_rows=ple_cache_rows, compile_mlp=compile_mlp)
    print(f"[rank{rank}] Loaded layers {model.layer_ids} (embed={model.has_embed}, ple={model.ple_mode_label}) in {time.perf_counter()-t0:.2f}s", flush=True)
    _warmup_stage(rank, model)

    work_q: queue.Queue = queue.Queue()
    down_sender = AsyncSender(f"rank{rank}->next", next_host, next_port)
    _start_tcp_reader(f"rank{rank}-in", listen_port, work_q, upstream_host=upstream_host, async_unpack=async_unpack, ple_model=model if model.has_ple else None)

    caches_by_req: Dict[int, list] = {}
    pending_tx: Dict[int, Tuple[Any, int]] = {}
    prefix_snaps: Dict[int, list] = {}
    prefix_disk = DiskPrefixStore(_CLUSTER_DIR / "prefix_disk_cache", rank, kv_bits)
    last_swap_sample = [0.0, -1.0]

    def get_cache(rid: int) -> list:
        if (c := caches_by_req.get(rid)) is None:
            c = model.make_cache(); caches_by_req[rid] = c
        return c

    def commit_prev(rid: int, cache: list, aux_val: int) -> None:
        if (tx_info := pending_tx.pop(rid, None)) is not None:
            pv, pk = decode_commit_aux(aux_val)
            if pv > 0: model.commit_speculative(cache, tx_info[0], pk, tx_info[1])
            else: model.abort_speculative(cache, tx_info[0])

    def evict_req(rid: int) -> None:
        tx_info, c = pending_tx.pop(rid, None), caches_by_req.pop(rid, None)
        if tx_info is not None and c is not None:
            try: model.abort_speculative(c, tx_info[0])
            except Exception: pass
        prefix_snaps.pop(rid, None)

    def send_h(msg_type: int, req_id: int, step_id: int, aux: int, flags: int, h_out: mx.array, t_g0: float, meta: Dict[str, float], batch_items: Any = None) -> None:
        qm = wire_mode_from_flags(flags, rank) if (flags & FLAG_WIRE_ANY) else "raw"
        if h_out.dtype != mx.bfloat16: h_out = h_out.astype(mx.bfloat16)
        mx.eval(h_out)
        meta[f"r{rank}_gpu_ms"] = (time.perf_counter() - t_g0) * 1000.0
        if batch_items is not None or int(h_out.shape[1]) >= 64 or (step_id & 7) == 0:
            meta[f"r{rank}_peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0**3)
            now_s = time.perf_counter()
            if now_s - last_swap_sample[0] >= 2.0 or last_swap_sample[1] < 0.0:
                last_swap_sample[0] = now_s
                last_swap_sample[1] = read_swap_used_mb()
            if last_swap_sample[1] >= 0.0:
                meta[f"r{rank}_swap_used_mb"] = last_swap_sample[1]
            if model.has_ple and "hits" in (pstats := model.ple_cache_stats()):
                meta["ple_hits"], meta["ple_misses"], meta["ple_hit_rate"] = float(pstats["hits"]), float(pstats["misses"]), float(pstats["hit_rate"])
        h_u16_mx = h_out.view(mx.uint16)
        down_sender.send_cpu_h(msg_type, req_id, step_id, aux, flags, np.asarray(h_u16_mx), tuple(h_out.shape), qm, dict(meta), batch_items=batch_items, keepalive=h_u16_mx)

    def _dispatch_msg(t_recv: float, msg: tuple, pre_unpacked: Any, pre_ple_u16: Any) -> None:
        msg_type, flags, req_id, step_id, aux, payload = msg
        active_batch_rids: Optional[List[int]] = None
        try:
            if msg_type == MSG_PING:
                down_sender.send(MSG_PONG if rank == 3 else MSG_PING, req_id, step_id, aux, flags, payload); return
            if msg_type == MSG_RESET:
                if req_id == 0:
                    for rid_k in list(caches_by_req.keys()):
                        evict_req(rid_k)
                    pending_tx.clear(); caches_by_req.clear(); prefix_snaps.clear()
                    prefix_disk.clear()
                else:
                    evict_req(req_id)
                    prefix_disk.evict(req_id)
                mx.clear_cache()
                if rank in (1, 2): down_sender.send(MSG_RESET, req_id, step_id, aux, flags, b"")
                return
            if msg_type == MSG_SPILL_PREFIX:
                tx_info, old_c, snap = pending_tx.pop(req_id, None), caches_by_req.pop(req_id, None), prefix_snaps.pop(req_id, None)
                if tx_info is not None and old_c is not None:
                    try: model.abort_speculative(old_c, tx_info[0])
                    except Exception: pass
                if old_c is not None and snap is not None:
                    prefix_disk.spill_async(req_id, old_c, snap)
                del old_c, snap
                mx.clear_cache()
                if rank in (1, 2): down_sender.send(MSG_SPILL_PREFIX, req_id, step_id, aux, flags, b"")
                return
            if msg_type == MSG_RESTORE_PREFIX:
                tx_info, old_c, snap = pending_tx.pop(req_id, None), caches_by_req.pop(req_id, None), prefix_snaps.pop(req_id, None)
                if tx_info is not None and old_c is not None:
                    try: model.abort_speculative(old_c, tx_info[0])
                    except Exception: pass
                out_flags = flags
                if flags & FLAG_RESTORE_OK:
                    if old_c is not None and snap is not None:
                        caches_by_req[aux] = model.restore_prefix(old_c, snap); mx.clear_cache()
                    else:
                        loaded = prefix_disk.load(req_id, model.make_cache)
                        if loaded is not None:
                            caches_by_req[aux] = loaded["caches"]; mx.clear_cache()
                        else:
                            out_flags &= ~FLAG_RESTORE_OK
                            evict_req(aux)
                            print(f"[rank{rank}] WARNING: missing prefix snap (RAM+NVMe) for req={req_id} -> {aux}", flush=True)
                else:
                    out_flags &= ~FLAG_RESTORE_OK
                    evict_req(aux)
                down_sender.send(MSG_RESTORE_PREFIX, req_id, step_id, aux, out_flags, b"")
                return

            if msg_type == MSG_STEP:
                tensors, meta = (materialize_tensors_mx(pre_unpacked[0]), pre_unpacked[1]) if pre_unpacked is not None else unpack_tensors(payload)
                cache = get_cache(req_id); commit_prev(req_id, cache, aux)
                has_toks = "tokens" in tensors
                inp = tensors["tokens"] if has_toks else tensors["h"]
                seq_len = int(inp.shape[1])
                is_verify = bool(flags & FLAG_VERIFY) and seq_len > 1
                use_tv = is_verify and not bool(flags & FLAG_FAST_VERIFY)
                use_fast_b1 = is_verify and not use_tv and seq_len <= 8
                if is_verify:
                    pending_tx[req_id] = (model.begin_speculative(cache, seq_len, batched=use_fast_b1), seq_len)
                t_g0 = time.perf_counter()
                if has_toks:
                    pre_ple_mx = mx.array(pre_ple_u16, dtype=mx.uint16).view(mx.bfloat16) if pre_ple_u16 is not None else None
                    h_out = model.forward_tokens_batch(inp, [cache], speculative=True, precomputed_ple=pre_ple_mx) if use_fast_b1 else model.forward_tokens(inp, cache, target_verify=use_tv, speculative=is_verify, precomputed_ple=pre_ple_mx)[0]
                    if "next_tokens" in tensors and model.has_ple:
                        model.prefetch_ple(tensors["next_tokens"], inp)
                else:
                    h_out = model.forward_stage_batch(inp, [cache], speculative=True) if use_fast_b1 else model.forward_stage(inp, cache, target_verify=use_tv, speculative=is_verify)
                if flags & FLAG_SAVE_PREFIX:
                    prefix_snaps[req_id] = model.snapshot_prefix(cache)
                send_h(MSG_STEP, req_id, step_id, aux, flags, h_out, t_g0, meta)
                if low_ram and seq_len >= 64:
                    mx.clear_cache()
                return

            if msg_type == MSG_STEP_BATCH:
                q_wait_ms = (time.perf_counter() - t_recv) * 1000.0
                items, tensors, meta = (pre_unpacked[0], materialize_tensors_mx(pre_unpacked[1]), pre_unpacked[2]) if pre_unpacked is not None else unpack_batch_payload(payload)
                active_batch_rids = [rid for rid, _sid, _aux in items]
                meta[f"r{rank}_q_ms"] = q_wait_ms
                per_req_caches = []
                for rid, _sid, item_aux in items:
                    c = get_cache(rid); commit_prev(rid, c, item_aux); per_req_caches.append(c)
                has_toks = "tokens" in tensors
                inp = tensors["tokens"] if has_toks else tensors["h"]
                seq_len = int(inp.shape[1])
                is_verify = bool(flags & FLAG_VERIFY) and seq_len > 1
                if is_verify:
                    for (rid, _sid, _aux), c in zip(items, per_req_caches):
                        pending_tx[rid] = (model.begin_speculative(c, seq_len, batched=True), seq_len)
                t_g0 = time.perf_counter()
                if has_toks:
                    pre_ple_mx = mx.array(pre_ple_u16, dtype=mx.uint16).view(mx.bfloat16) if pre_ple_u16 is not None else None
                    h_out = model.forward_tokens_batch(inp, per_req_caches, speculative=is_verify, precomputed_ple=pre_ple_mx)
                else:
                    h_out = model.forward_stage_batch(inp, per_req_caches, speculative=is_verify)
                send_h(MSG_STEP_BATCH, req_id, step_id, aux, flags, h_out, t_g0, meta, batch_items=items)
                return

            print(f"[rank{rank}] Unknown msg_type={msg_type}", flush=True)
        except Exception as exc:
            import traceback
            print(f"[rank{rank}] ERROR handling msg_type={msg_type} req={req_id}: {exc}", flush=True)
            traceback.print_exc()
            for rid in (active_batch_rids if active_batch_rids is not None else [req_id]):
                evict_req(rid)
            mx.clear_cache()

    while True:
        _dispatch_msg(*work_q.get())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", type=str, default=None, help="Cluster config profile (wifi | ethernet)")
    p.add_argument("--config", type=str, default=None, help="Explicit JSON cluster config path")
    p.add_argument("--rank", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--upstream-host", type=str, default=None)
    p.add_argument("--next-host", type=str, required=True)
    p.add_argument("--next-port", type=int, required=True)
    p.add_argument("--stage-dir", type=str, default=None)
    p.add_argument("--kv-bits", type=int, default=None, choices=[0, 4, 8, 84])
    p.add_argument("--ple-interleaved", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--ple-cache-rows", type=int, default=None)
    p.add_argument("--compile-mlp", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--async-unpack", action=argparse.BooleanOptionalAction, default=None)
    a = p.parse_args()
    cfg = load_cluster_config(profile=a.profile, config_path=a.config, activate=True)
    stage_dir = Path(a.stage_dir) if a.stage_dir else cfg.default_stage_dir(_CLUSTER_DIR, a.rank)
    run_worker(
        a.rank, a.port, a.next_host, a.next_port, a.upstream_host, stage_dir,
        a.kv_bits, a.ple_interleaved, a.ple_cache_rows, a.compile_mlp, a.async_unpack,
        cluster_cfg=cfg,
    )


if __name__ == "__main__":
    main()

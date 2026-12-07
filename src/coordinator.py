#!/usr/bin/env python3
"""Rank 0 continuous-batching pipeline coordinator for 4-node Qwen4-35B-A3B (Topology F)."""
from __future__ import annotations

import argparse
import array
import asyncio
import ctypes
import importlib.util
import json
import math
import os
import queue
import resource
import socket
import sys
import threading
import time
import types
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import uvicorn
from transformers import AutoTokenizer

_CLUSTER_DIR = Path.home() / ".qwen4-cluster"
for _p in (str(_CLUSTER_DIR / "vendor"), str(_CLUSTER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cluster_config import ClusterConfig, env_int, get_cluster_config, load_cluster_config  # noqa: E402
from http_server import create_app  # noqa: E402
from prefix_disk import DiskPrefixStore  # noqa: E402
from protocol import (  # noqa: E402
    FLAG_FAST_VERIFY, FLAG_RESTORE_OK, FLAG_SAVE_PREFIX, FLAG_VERIFY, MSG_PING, MSG_PONG,
    MSG_RESET, MSG_RESTORE_PREFIX, MSG_SPILL_PREFIX, MSG_STEP, MSG_STEP_BATCH, WIRE_MODES,
    connect_with_retry, encode_commit_aux, materialize_tensors_mx, pack_tokens_batch_np,
    pack_tokens_step_np, read_swap_used_mb, recv_msg, send_msg, tune_socket, unpack_batch_payload,
    unpack_batch_payload_np, unpack_tensors, unpack_tensors_np, wire_flag_for_mode,
)
from sampling import Qwen4StreamParser, TokenSampler  # noqa: E402
from stage_model import Qwen4StageModel  # noqa: E402


def _load_prompt_lookup_fn():
    p = Path(__file__).resolve().parent / "libfast_wire.dylib"
    if not p.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(p))
        fn = lib.prompt_lookup_draft
        fn.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int32
        return fn
    except Exception:
        return None


_C_PROMPT_LOOKUP = _load_prompt_lookup_fn()


@dataclass
class InFlightStep:
    req: "ActiveRequest"
    step_id: int
    kind: str  # "prefill" | "decode" | "inject"
    tokens: List[int]
    t_send: float
    is_final_prefill: bool = False
    save_prefix: bool = False
    chunk_start: int = 0


@dataclass
class InFlightBatchStep:
    batch_id: int
    steps: List[InFlightStep]
    t_send: float
    is_verify: bool


@dataclass
class ActiveRequest:
    req_id: int; prompt_tokens: List[int]; max_tokens: int; temperature: float
    draft_k: int; min_cum_prob: float; wire_int8: bool; prefill_chunk: int; fast_verify: bool
    loop: asyncio.AbstractEventLoop; future: asyncio.Future
    stream_q: Optional[asyncio.Queue] = None; parse_channels: bool = False
    stream_parser: Optional[Qwen4StreamParser] = None; emitted_text_len: int = 0; decoded_tok_pos: int = 0
    cache0: Optional[Any] = None; mtp_cache: Optional[list] = None; mtp_hist_offset: int = 0
    mtp_pending_hidden: Optional[mx.array] = None; pending_tx0: Optional[Any] = None
    prev_verify_len: int = 0; prev_keep_len: int = 0; use_mtp: bool = False
    step_id: int = 0; prefill_pos: int = 0; prefill_inflight: int = 0; prefill_done: bool = False
    t_start: float = 0.0; t_prefill_end: float = 0.0; t_dec0: float = 0.0
    generated: List[int] = field(default_factory=list)
    step_stats: List[Dict[str, float]] = field(default_factory=list)
    mtp_draft_ms_total: float = 0.0; total_drafted: int = 0; total_accepted: int = 0; rounds: int = 0
    busy: bool = False; pending_anchor: Optional[int] = None
    pending_drafts: Optional[List[int]] = None; pending_inject: Optional[List[int]] = None
    finished: bool = False; cancelled: bool = False; hit_eos: bool = False
    snap0: Optional[list] = None; mtp_snap_offset: int = 0
    mtp_snap_pending_hidden: Optional[mx.array] = None; cached_prefix_tokens: int = 0
    top_p: float = 1.0; top_k: int = 0; min_p: float = 0.0
    repetition_penalty: float = 1.0; presence_penalty: float = 0.0; frequency_penalty: float = 0.0
    dry_multiplier: float = 0.0; dry_base: float = 1.75; dry_allowed_length: int = 3; dry_penalty_last_n: int = 1024
    loop_breaker: bool = False; max_thinking_tokens: int = 0; loop_breaks: int = 0; last_loop_break_pos: int = 0
    thinking_tokens: int = 0; thinking_soft_nudged: bool = False; thinking_force_closed: bool = False
    collect_logprobs: bool = False; force_tokens: Optional[List[int]] = None
    effective_wire_mode: str = "raw"
    token_logprobs: List[float] = field(default_factory=list)
    top1_tokens: List[int] = field(default_factory=list)
    top2_margins: List[float] = field(default_factory=list)
    token_emit_ts: List[float] = field(default_factory=list)
    pl_buf: Optional[array.array] = None
    pl_hits: int = 0


def load_qwen4_tokenizer(stage_dir: Path):
    if (stage_dir / "tokenization_qwen4.py").is_file():
        pkg_name = "_qwen4_stage_tok"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name); pkg.__path__ = [str(stage_dir)]; sys.modules[pkg_name] = pkg
        for base in ("encoding_qwen4", "tokenization_qwen4"):
            if (mp := stage_dir / f"{base}.py").is_file():
                spec = importlib.util.spec_from_file_location(f"{pkg_name}.{base}", str(mp))
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec); sys.modules[f"{pkg_name}.{base}"] = mod; spec.loader.exec_module(mod)
        return sys.modules[f"{pkg_name}.tokenization_qwen4"].Qwen4Tokenizer.from_pretrained(str(stage_dir))
    return AutoTokenizer.from_pretrained(str(stage_dir), trust_remote_code=True)


class DistributedQwen4Coordinator:
    def __init__(
        self, stage_dir: Optional[Path], rank1_host: str, rank1_port: int, r3_listen_port: int = 19204,
        load_mtp: bool = True, max_concurrency: Optional[int] = None, max_ring_inflight: Optional[int] = None,
        max_active_tokens: Optional[int] = None, default_min_cum_prob: float = 0.0,
        draft_lm_head_bits: Optional[int] = None, kv_bits: Optional[int] = None,
        ple_interleaved: Optional[bool] = None, ple_cache_rows: Optional[int] = None,
        default_fast_verify: Optional[bool] = None, micro_batch_max: Optional[int] = None,
        pipeline_slots: Optional[int] = None, adaptive_k0_at: Optional[int] = None,
        batch_draft_k: Optional[int] = None, compile_mlp: Optional[bool] = None,
        wire_mode: Optional[str] = None, default_prefill_chunk: Optional[int] = None,
        default_draft_k: Optional[int] = None, mtp_prime_tail_tokens: Optional[int] = None,
        cluster_cfg: Optional[ClusterConfig] = None,
    ) -> None:
        cfg = cluster_cfg if cluster_cfg is not None else get_cluster_config()
        self.cluster_config = cfg
        self.profile = cfg.profile
        self.stage_dir = stage_dir if stage_dir is not None else cfg.default_stage_dir(_CLUSTER_DIR, 0)
        self.rank1_host, self.rank1_port = rank1_host, rank1_port
        self.load_mtp = bool(load_mtp)
        self.default_fast_verify = cfg.pipeline.fast_verify if default_fast_verify is None else bool(default_fast_verify)
        self.compile_mlp = cfg.model.compile_mlp if compile_mlp is None else bool(compile_mlp)
        self.micro_batch_max = max(1, min(8, int(cfg.pipeline.micro_batch_max if micro_batch_max is None else micro_batch_max)))
        self.pipeline_slots = max(1, min(8, int(cfg.pipeline.pipeline_slots if pipeline_slots is None else pipeline_slots)))
        self.adaptive_k0_at = max(0, int(cfg.pipeline.adaptive_k0_at if adaptive_k0_at is None else adaptive_k0_at))
        self.batch_draft_k = max(0, min(4, int(cfg.pipeline.batch_draft_k if batch_draft_k is None else batch_draft_k)))
        self.default_prefill_chunk = max(16, min(1024, int(cfg.pipeline.prefill_chunk if default_prefill_chunk is None else default_prefill_chunk)))
        self.default_draft_k = max(0, min(6, int(cfg.pipeline.default_draft_k if default_draft_k is None else default_draft_k)))
        self.mtp_prime_tail_tokens = max(0, int(cfg.pipeline.mtp_prime_tail_tokens if mtp_prime_tail_tokens is None else mtp_prime_tail_tokens))
        self.draft_lm_head_bits = int(cfg.model.draft_lm_head_bits if draft_lm_head_bits is None else draft_lm_head_bits)
        self.kv_bits = int(cfg.kv_bits_for_rank(0) if kv_bits is None else kv_bits)
        self.ple_interleaved = bool(cfg.model.ple_interleaved if ple_interleaved is None else ple_interleaved)
        self.ple_cache_rows = int(cfg.model.ple_cache_rows if ple_cache_rows is None else ple_cache_rows)
        self.max_concurrency = int(cfg.pipeline.max_concurrency if max_concurrency is None else max_concurrency)
        self.max_ring_inflight = int(cfg.pipeline.max_ring_inflight if max_ring_inflight is None else max_ring_inflight)
        self.max_active_tokens = int(cfg.pipeline.max_active_tokens if max_active_tokens is None else max_active_tokens)
        self.default_min_cum_prob = float(default_min_cum_prob)
        wm = cfg.transport.wire_mode if wire_mode is None else str(wire_mode).strip().lower()
        self.wire_mode = wm if wm in WIRE_MODES else cfg.transport.wire_mode
        self.default_wire_int8 = bool(cfg.transport.default_wire_int8 and self.wire_mode != "raw")

        self.default_temperature, self.default_top_p, self.default_top_k, self.default_min_p = 0.7, 0.95, 20, 0.0
        self.default_dry_multiplier, self.default_dry_base, self.default_dry_allowed_length, self.default_dry_penalty_last_n = 0.8, 1.75, 3, 1024
        self.default_loop_breaker, self.default_max_thinking_tokens = True, 4096

        self._submit_q: queue.Queue = queue.Queue()
        self._r3_inbox: Dict[Tuple[int, int], Tuple[Any, float]] = {}
        self._r3_batch_inbox: Dict[int, Tuple[Any, float]] = {}
        self._rank_peak_rss_gb: Dict[str, float] = {}
        self._rank_swap_used_mb: Dict[str, float] = {}
        self._r1_ple_stats: Dict[str, Any] = {}
        self._pong_q: queue.Queue = queue.Queue()
        self._ping_lock = threading.Lock()
        self._ping_seq = 1
        self._restore_ack_q: queue.Queue = queue.Queue()
        self._cond = threading.Condition()
        self._r1_send_lock = threading.Lock()
        self._r1_sock: Optional[socket.socket] = None
        self._r1_needs_session_reset = True
        self._r1_ready, self._engine_ready = threading.Event(), threading.Event()
        self._engine_error: Optional[BaseException] = None
        self._req_counter = self._batch_counter = 1
        self._active_count = self._active_tokens = self._batch_cnt = 0
        self._r0_q_sum = self._wire_sum = 0.0
        self._ring_stalled = False
        self._prefix_cache: Dict[int, Dict[str, Any]] = {}
        self._disk_prefixes: Dict[int, Dict[str, Any]] = {}
        self._max_cached_prefixes, self._max_cached_prefix_tokens = 2, 49152
        self._max_disk_prefixes, self._max_disk_prefix_tokens = 64, 32768
        self._prefix_disk = DiskPrefixStore(_CLUSTER_DIR / "prefix_disk_cache", 0, self.kv_bits)
        self._pl_hits_total = 0
        self._pl_out_buf = array.array("i", [0] * 8)
        self._net_ms_ema: float = 0.0
        self._r0_q_ms_ema: float = 0.0
        self._ane_send_q: queue.Queue = queue.Queue()
        self._ane_send_done = threading.Event()
        self._ane_send_done.set()
        self._ane_last_bstep: Optional[InFlightBatchStep] = None
        self._tap_lock = threading.Lock()
        self._tap_subs: List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []

        self.tokenizer = load_qwen4_tokenizer(stage_dir)
        self.eos_ids = self._extract_eos_ids(stage_dir)
        self.sampler = TokenSampler(self.tokenizer)
        self.model: Optional[Qwen4StageModel] = None

        if rank1_host == "listen":
            self._start_listener(rank1_port, self._accept_r1, "r1 reverse-dial")
        self._start_listener(r3_listen_port, lambda c: threading.Thread(target=self._r3_reader, args=(c,), daemon=True).start(), "r3 return")
        threading.Thread(target=self._ane_send_loop, daemon=True).start()
        threading.Thread(target=self._engine_main, daemon=True).start()
        self._engine_ready.wait()
        if self._engine_error is not None:
            raise self._engine_error

    @staticmethod
    def _extract_eos_ids(stage_dir: Path) -> set[int]:
        ids = {248044, 248046}
        for fn in ("generation_config.json", "config.json"):
            if (p := stage_dir / fn).is_file():
                d = json.loads(p.read_text())
                for src in (d, d.get("text_config") or {}):
                    eos = src.get("eos_token_id")
                    if isinstance(eos, list): ids.update(int(x) for x in eos)
                    elif isinstance(eos, int): ids.add(eos)
        return ids

    # ---------------- Network & Tap I/O ---------------- #

    @staticmethod
    def _start_listener(port: int, on_conn, label: str) -> None:
        def loop() -> None:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", port)); srv.listen(16)
            print(f"[rank0] Listening ({label}) on 0.0.0.0:{port}", flush=True)
            while True:
                conn, addr = srv.accept(); tune_socket(conn)
                print(f"[rank0] Connected ({label}) from {addr}", flush=True)
                on_conn(conn)
        threading.Thread(target=loop, daemon=True).start()

    def _accept_r1(self, conn: socket.socket) -> None:
        conn.settimeout(30.0)
        with self._r1_send_lock:
            if self._r1_sock is not None:
                try: self._r1_sock.close()
                except Exception: pass
            self._r1_sock = conn
            self._r1_needs_session_reset = True
            self._r1_ready.set()

    def _r3_reader(self, conn: socket.socket) -> None:
        try:
            while True:
                mtype, fl, rid, sid, aux, pl = recv_msg(conn)
                t_recv = time.perf_counter()
                if mtype == MSG_PONG:
                    self._pong_q.put((rid, sid, t_recv)); continue
                if mtype == MSG_RESTORE_PREFIX:
                    self._restore_ack_q.put((rid, aux, fl)); continue
                unpacked: Any = unpack_batch_payload_np(pl) if (mtype == MSG_STEP_BATCH and pl) else (unpack_tensors_np(pl) if (mtype == MSG_STEP and pl) else pl)
                with self._cond:
                    if mtype == MSG_STEP_BATCH: self._r3_batch_inbox[sid] = (unpacked, t_recv)
                    else: self._r3_inbox[(rid, sid)] = (unpacked, t_recv)
                    self._cond.notify_all()
        except Exception as exc:
            print(f"[rank0] r3 reader closed: {exc}", flush=True)
        finally:
            try: conn.close()
            except Exception: pass

    def _send_r1(self, msg_type: int, req_id: int = 0, step_id: int = 0, aux: int = 0, flags: int = 0, payload: bytes = b"") -> None:
        with self._r1_send_lock:
            if self._r1_sock is None:
                if self.rank1_host == "listen":
                    self._r1_send_lock.release()
                    try:
                        if not self._r1_ready.wait(timeout=180.0): raise TimeoutError("Timed out waiting for Rank 1 reverse-dial")
                    finally:
                        self._r1_send_lock.acquire()
                else:
                    sock_new = connect_with_retry(self.rank1_host, self.rank1_port, timeout=180.0)
                    sock_new.settimeout(30.0)
                    self._r1_sock = sock_new
                    self._r1_needs_session_reset = True
            sock = self._r1_sock
            if sock is None:
                raise ConnectionError("Rank 1 socket unavailable")
            try:
                if self._r1_needs_session_reset and msg_type != MSG_PING:
                    send_msg(sock, MSG_RESET, req_id=0)
                    self._r1_needs_session_reset = False
                    self._prefix_cache.clear()
                    self._disk_prefixes.clear()
                    if getattr(self, "_prefix_disk", None) is not None:
                        self._prefix_disk.clear()
                send_msg(sock, msg_type, req_id=req_id, step_id=step_id, aux=aux, flags=flags, payload=payload)
            except Exception:
                try: sock.close()
                except Exception: pass
                if self._r1_sock is sock:
                    self._r1_sock = None
                    self._r1_needs_session_reset = True
                    self._r1_ready.clear()
                raise

    def ping_ring(self, rounds: int = 3) -> List[float]:
        with self._ping_lock:
            pid = self._ping_seq
            self._ping_seq += 1
            while True:
                try: self._pong_q.get_nowait()
                except queue.Empty: break
            out = []
            for i in range(rounds):
                t0 = time.perf_counter()
                self._send_r1(MSG_PING, req_id=pid, step_id=i, payload=b"ping")
                deadline = t0 + 15.0
                while True:
                    rem = deadline - time.perf_counter()
                    if rem <= 0:
                        raise TimeoutError(f"Ring ping timed out (ping_id={pid}, round={i})")
                    rid, sid, t_recv = self._pong_q.get(timeout=rem)
                    if rid == pid and sid == i:
                        out.append(max(0.0, (t_recv - t0) * 1000.0))
                        break
            return out

    def _reset_ring(self, req_id: int) -> None:
        if self._r1_sock is None:
            return
        try: self._send_r1(MSG_RESET, req_id=req_id)
        except Exception: pass

    def add_tap_subscriber(self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue) -> None:
        with self._tap_lock: self._tap_subs.append((loop, q))

    def remove_tap_subscriber(self, q: asyncio.Queue) -> None:
        with self._tap_lock: self._tap_subs = [(lp, s) for lp, s in self._tap_subs if s is not q]

    def _tap_emit(self, payload: Dict[str, Any]) -> None:
        with self._tap_lock: subs = list(self._tap_subs)
        for lp, q in subs:
            try: lp.call_soon_threadsafe(lambda _q=q, _p=payload: _q.put_nowait(_p) if not _q.full() else None)
            except Exception: pass

    def cancel_request(self, req: ActiveRequest) -> None:
        with self._cond: req.cancelled = True; self._cond.notify_all()

    def _decode_incremental_delta(self, req: ActiveRequest, skip_special: bool) -> Optional[str]:
        """O(1) incremental BPE token decoder (avoids O(N^2) full-sequence decode per emitted token)."""
        n = len(req.generated)
        if n <= req.decoded_tok_pos:
            return None
        ctx_start = max(0, req.decoded_tok_pos - 2)
        prefix = self.tokenizer.decode(req.generated[ctx_start : req.decoded_tok_pos], skip_special_tokens=skip_special) if req.decoded_tok_pos > ctx_start else ""
        window = self.tokenizer.decode(req.generated[ctx_start:n], skip_special_tokens=skip_special)
        if window.endswith("\ufffd"):
            return None
        if window.startswith(prefix):
            delta = window[len(prefix) :]
            req.decoded_tok_pos = n
            req.emitted_text_len += len(delta)
            return delta or None
        full = self.tokenizer.decode(req.generated, skip_special_tokens=skip_special)
        if full.endswith("\ufffd") or len(full) <= req.emitted_text_len:
            return None
        delta = full[req.emitted_text_len :]
        req.emitted_text_len = len(full)
        req.decoded_tok_pos = n
        return delta

    def _emit_stream_delta(self, req: ActiveRequest) -> None:
        if not req.generated:
            return
        if req.parse_channels and req.stream_parser is not None:
            delta = self._decode_incremental_delta(req, skip_special=False)
            if not delta:
                return
            for ev in req.stream_parser.feed(delta):
                if req.stream_q is not None: req.loop.call_soon_threadsafe(req.stream_q.put_nowait, ev)
                if "reasoning" in ev: self._tap_emit({"type": "reasoning", "req_id": req.req_id, "text": ev["reasoning"], "tokens": len(req.generated)})
                elif "content" in ev: self._tap_emit({"type": "content", "req_id": req.req_id, "text": ev["content"], "tokens": len(req.generated)})
                elif "tool_call" in ev: self._tap_emit({"type": "tool_call", "req_id": req.req_id, "tool_call": ev["tool_call"]})
            return
        if req.stream_q is None and not self._tap_subs:
            return
        delta = self._decode_incremental_delta(req, skip_special=True)
        if not delta:
            return
        if req.stream_q is not None: req.loop.call_soon_threadsafe(req.stream_q.put_nowait, {"delta": delta})
        if self._tap_subs: self._tap_emit({"type": "content", "req_id": req.req_id, "text": delta, "tokens": len(req.generated)})

    def submit_generate(self, prompt_tokens: List[int], **kw: Any) -> Tuple[ActiveRequest, asyncio.Future]:
        loop = asyncio.get_running_loop(); fut = loop.create_future()
        parse_channels = bool(kw.pop("parse_channels", False))
        start_in_thinking = bool(kw.pop("start_in_thinking", True))
        tools = kw.pop("tools", None)
        force_tokens = kw.pop("force_tokens", None)
        with self._cond:
            rid = self._req_counter; self._req_counter += 1
            req = ActiveRequest(
                req_id=rid, prompt_tokens=prompt_tokens,
                max_tokens=int(kw.pop("max_tokens", 4096)), temperature=float(kw.pop("temperature", 0.0)),
                draft_k=int(self.default_draft_k if kw.get("draft_k") is None else kw["draft_k"]),
                min_cum_prob=self.default_min_cum_prob if kw.get("min_cum_prob") is None else float(kw["min_cum_prob"]),
                wire_int8=bool(self.default_wire_int8 if kw.get("wire_int8") is None else kw["wire_int8"]),
                prefill_chunk=int(self.default_prefill_chunk if kw.get("prefill_chunk") is None else kw["prefill_chunk"]),
                fast_verify=self.default_fast_verify if kw.get("fast_verify") is None else bool(kw["fast_verify"]),
                loop=loop, future=fut, stream_q=kw.pop("stream_q", None),
                parse_channels=parse_channels,
                stream_parser=Qwen4StreamParser(start_in_thinking=start_in_thinking, tools=tools) if parse_channels else None,
                force_tokens=list(force_tokens) if force_tokens is not None else None,
                **{k: v for k, v in kw.items() if k not in ("draft_k", "wire_int8", "prefill_chunk", "min_cum_prob", "fast_verify") and hasattr(ActiveRequest, k)},
            )
            self._submit_q.put(req); self._cond.notify_all()
        if self._tap_subs:
            self._tap_emit({"type": "start", "req_id": rid, "prompt_tokens": len(prompt_tokens), "max_tokens": req.max_tokens})
        return req, fut

    # ---------------- Native Lightning MTP Helpers ---------------- #

    @staticmethod
    def _mtp_trim_to_hist(req: ActiveRequest) -> None:
        if req.mtp_cache and (extra := int(req.mtp_cache[0].offset) - req.mtp_hist_offset) > 0:
            for c in req.mtp_cache: c.trim(extra)

    def _mtp_prime_chunk(self, req: ActiveRequest, raw_hidden: mx.array, chunk_ids: List[int]) -> None:
        if not req.use_mtp or not req.mtp_cache:
            return
        if req.mtp_pending_hidden is None:
            if len(chunk_ids) > 1:
                self.model.mtp_prime_cache(raw_hidden[:, :-1, :], mx.array([chunk_ids[1:]], dtype=mx.int32), req.mtp_cache)
                req.mtp_hist_offset += len(chunk_ids) - 1
        else:
            h_in = req.mtp_pending_hidden if len(chunk_ids) == 1 else mx.concatenate([req.mtp_pending_hidden, raw_hidden[:, :-1, :]], axis=1)
            self.model.mtp_prime_cache(h_in, mx.array([chunk_ids], dtype=mx.int32), req.mtp_cache)
            req.mtp_hist_offset += len(chunk_ids)
        req.mtp_pending_hidden = mx.contiguous(raw_hidden[:, -1:, :]); mx.eval(req.mtp_pending_hidden)

    def _prompt_lookup_draft(self, req: ActiveRequest, k: int, min_n: int = 4, max_n: int = 6) -> List[int]:
        if _C_PROMPT_LOOKUP is None or req.pl_buf is None or req.force_tokens is not None or k <= 0:
            return []
        n = len(req.pl_buf)
        if n <= min_n:
            return []
        k_req = min(k, 8)
        src_addr, _ = req.pl_buf.buffer_info()
        dst_addr, _ = self._pl_out_buf.buffer_info()
        got = int(_C_PROMPT_LOOKUP(src_addr, n, min_n, max_n, k_req, dst_addr))
        return [int(self._pl_out_buf[i]) for i in range(got)] if got > 0 else []

    def _mtp_fold_and_draft(self, req: ActiveRequest, acc_h: mx.array, acc_toks: List[int]) -> List[int]:
        td0 = time.perf_counter(); self._mtp_trim_to_hist(req)
        k = max(1, min(int(req.draft_k), 6))
        if req.min_cum_prob <= 0.0:
            pl = self._prompt_lookup_draft(req, k, min_n=4, max_n=6)
            if len(pl) >= min(2, k):
                self.model.mtp_prime_cache(acc_h, mx.array([acc_toks], dtype=mx.int32), req.mtp_cache)
                req.mtp_hist_offset += len(acc_toks)
                req.pl_hits += 1; self._pl_hits_total += 1
                req.mtp_draft_ms_total += (time.perf_counter() - td0) * 1000.0
                return pl
        logits, hc_h = self.model.mtp_forward(acc_h, mx.array([acc_toks], dtype=mx.int32), req.mtp_cache, return_hidden=True, last_only=True)
        req.mtp_hist_offset += len(acc_toks)
        sel = hc_h[:, -1:, :]
        if req.min_cum_prob <= 0.0:
            toks = []
            for idx in range(k):
                tok = mx.argmax(logits[0, -1, :], axis=-1).astype(mx.int32); toks.append(tok)
                if idx + 1 < k:
                    logits, sel = self.model.mtp_forward(sel, tok.reshape(1, 1), req.mtp_cache, return_hidden=True, last_only=True)
            mx.eval(*toks); req.mtp_draft_ms_total += (time.perf_counter() - td0) * 1000.0
            return [int(t.item()) for t in toks]
        out, cum = [], 1.0
        for idx in range(k):
            last_l = logits[0, -1, :]; tok = mx.argmax(last_l, axis=-1); prob = mx.max(mx.softmax(last_l.astype(mx.float32), axis=-1))
            mx.eval(tok, prob, sel); cum *= float(prob.item())
            if idx == 0 or cum >= req.min_cum_prob: out.append(int(tok.item()))
            else: break
            if idx + 1 < k and cum >= req.min_cum_prob:
                logits, sel = self.model.mtp_forward(sel, mx.array([[out[-1]]], dtype=mx.int32), req.mtp_cache, return_hidden=True, last_only=True)
        req.mtp_draft_ms_total += (time.perf_counter() - td0) * 1000.0
        return out

    def _ane_send_loop(self) -> None:
        """Waits off-GIL on ANE LUT4 argmax and fires MSG_STEP_BATCH onto TCP the instant ANE finishes."""
        while True:
            job = self._ane_send_q.get()
            try:
                voc = job["voc"]
                toks = voc.wait()
                dt_ms = (time.perf_counter() - job["t0"]) * 1000.0
                bstep: InFlightBatchStep = job["bstep"]
                items_meta = job["items_meta"]
                anchors = job["anchors"]
                pl5 = job["pl5"]
                reqs = job["reqs"]
                tok_rows: List[List[int]] = []
                t_send = time.perf_counter()
                bstep.t_send = t_send
                for b, req in enumerate(reqs):
                    req.mtp_draft_ms_total += dt_ms
                    bt = anchors[b]
                    if pl5[b]:
                        req.pl_hits += 1
                        self._pl_hits_total += 1
                        draft_t = pl5[b][0]
                    elif toks is not None:
                        draft_t = int(toks[b])
                    else:
                        draft_t = bt
                    row = [bt, draft_t]
                    tok_rows.append(row)
                    bstep.steps[b].tokens = row
                    bstep.steps[b].t_send = t_send
                self._send_r1(
                    MSG_STEP_BATCH, step_id=bstep.batch_id, aux=len(bstep.steps),
                    flags=job["flags"], payload=pack_tokens_batch_np(items_meta, tok_rows),
                )
            except Exception as exc:
                print(f"[rank0] ANE async batch send error: {exc}", flush=True)
            finally:
                self._ane_send_done.set()

    def _mtp_fold_and_draft_batch(
        self,
        items: List[Tuple[ActiveRequest, int, mx.array, List[int]]],
        *,
        active: Optional[Dict[int, ActiveRequest]] = None,
        in_flight: Optional[List[InFlightStep]] = None,
        in_flight_batches: Optional[List[InFlightBatchStep]] = None,
    ) -> None:
        self._ane_send_done.wait()
        td0 = time.perf_counter(); B = len(items); k = max(1, min(int(items[0][0].draft_k), 4))
        for req, *_ in items: self._mtp_trim_to_hist(req)
        # Hybrid CPU prompt-lookup: if every request in the batch has a strong >=4-gram suffix match,
        # skip the full GPU draft_lm_head + MTP MoE pass and only run KV-only mtp_prime_cache!
        pl_all = [self._prompt_lookup_draft(req, k, min_n=4, max_n=6) for req, *_ in items]
        if all(len(pl) >= k for pl in pl_all):
            for b, (req, bt, h, t) in enumerate(items):
                self.model.mtp_prime_cache(h, mx.array([t], dtype=mx.int32), req.mtp_cache)
                req.mtp_hist_offset += len(t)
                req.pl_hits += 1; self._pl_hits_total += 1
                req.pending_anchor = bt; req.pending_drafts = pl_all[b][:k]
            dt_ms = (time.perf_counter() - td0) * 1000.0
            for req, *_ in items: req.mtp_draft_ms_total += dt_ms
            return
        mcs = [req.mtp_cache for req, *_ in items]
        lens = [len(t) for *_, t in items]; max_len = max(lens)

        # Cross-micro-batch Metal || ANE decode overlap (K=1): when another batch is already queued
        # for Rank 0 GPU, run 4-bit LUT4+scale draft_lm_head + CPU argmax asynchronously on M1 ANE
        # and dispatch MSG_STEP_BATCH immediately from _ane_send_loop while Metal GPU runs the next coda!
        voc = getattr(self.model, "_ane_vocab", None)
        use_ane_overlap = False
        if (
            k == 1
            and B >= 2
            and voc is not None
            and active is not None
            and in_flight is not None
            and in_flight_batches is not None
            and len(in_flight) + len(in_flight_batches) < self.max_ring_inflight
        ):
            reqs_only = [r for r, *_ in items]
            gks = {(r.effective_wire_mode, r.fast_verify) for r in reqs_only}
            eligible = len(gks) == 1 and all(
                r.prefill_done and not r.cancelled and not r.finished and r.pending_inject is None and (not r.use_mtp or r.fast_verify)
                for r in reqs_only
            )
            if eligible:
                with self._cond:
                    has_q = bool(self._r3_batch_inbox)
                total_batches = len(in_flight) + len(in_flight_batches) + 1
                use_ane_overlap = voc.should_overlap(has_q, self._net_ms_ema, self._r0_q_ms_ema, total_batches)

        if len(set(lens)) == 1:
            h_cat = mx.concatenate([h for _, _, h, _ in items], axis=0)
            t_cat = mx.array([t for *_, t in items], dtype=mx.int32)
            logits_b, sel_b = self.model.forward_mtp_batch(
                h_cat, t_cat, mcs, skip_head=use_ane_overlap, return_head_in=use_ane_overlap,
            )
            sel_b = sel_b[:, -1:, :]
            for req, _, _, t in items: req.mtp_hist_offset += len(t)
        else:
            h_rows = [h if (p := max_len - len(t)) == 0 else mx.concatenate([h, mx.repeat(h[:, -1:, :], p, axis=1)], axis=1) for _, _, h, t in items]
            t_rows = [t + [t[-1]] * (max_len - len(t)) for *_, t in items]
            logits_b, sel_b = self.model.forward_mtp_batch(
                mx.concatenate(h_rows, axis=0), mx.array(t_rows, dtype=mx.int32), mcs,
                skip_head=use_ane_overlap, last_indices=[l - 1 for l in lens], return_head_in=use_ane_overlap,
            )
            for (req, *_), l in zip(items, lens):
                if (p := max_len - l) > 0:
                    for c in req.mtp_cache: c.trim(p)
                req.mtp_hist_offset += l

        if use_ane_overlap and logits_b is not None:
            head_in_2d = logits_b
            if voc.submit_argmax_async(head_in_2d):
                # Reserve ring batch & speculative cache snapshots on the main MLX thread now;
                # _ane_send_loop fills the 2-token rows and fires TCP the instant ANE finishes (~8-13 ms)!
                bid = self._batch_counter; self._batch_counter += 1
                items_meta, steps, anchors, reqs, pl5 = [], [], [], [], []
                wire_mode = items[0][0].effective_wire_mode
                fast_v = items[0][0].fast_verify
                for b, (req, bt, _, _) in enumerate(items):
                    sid = req.step_id; req.step_id += 1; req.busy = True
                    req.pending_anchor = req.pending_drafts = None
                    aux = encode_commit_aux(req.prev_verify_len, req.prev_keep_len)
                    req.prev_verify_len = req.prev_keep_len = 0
                    req.pending_tx0 = self.model.begin_speculative(req.cache0, 2, batched=True)
                    if req.req_id in active:
                        active[req.req_id] = active.pop(req.req_id)
                    items_meta.append((req.req_id, sid, aux))
                    steps.append(InFlightStep(req, sid, "decode", [bt, bt], 0.0))
                    anchors.append(bt)
                    reqs.append(req)
                    pl5.append(pl_all[b][:1] if (len(pl_all[b]) >= 1 and len(self._prompt_lookup_draft(req, 1, min_n=5, max_n=6)) >= 1) else [])
                flags = FLAG_VERIFY | (wire_flag_for_mode(wire_mode) if wire_mode != "raw" else 0) | (FLAG_FAST_VERIFY if fast_v else 0)
                bstep = InFlightBatchStep(bid, steps, time.perf_counter(), True)
                in_flight_batches.append(bstep)
                self._ane_last_bstep = bstep
                self._ane_send_done.clear()
                self._ane_send_q.put({
                    "voc": voc, "t0": td0, "bstep": bstep, "items_meta": items_meta,
                    "anchors": anchors, "reqs": reqs, "pl5": pl5, "flags": flags,
                })
                return
            head = self.model.draft_lm_head if self.model.draft_lm_head is not None else self.model.lm_head
            logits_b = head(head_in_2d)[:, None, :]

        tok_steps = []
        for idx in range(k):
            tok = mx.argmax(logits_b[:, -1, :], axis=-1).astype(mx.int32); tok_steps.append(tok)
            if idx + 1 < k:
                logits_b, sel_b = self.model.forward_mtp_batch(sel_b, tok.reshape(B, 1), mcs)
        mx.eval(*tok_steps)
        step_lists = [[int(x) for x in arr.tolist()] for arr in tok_steps]
        dt_ms = (time.perf_counter() - td0) * 1000.0
        for b, (req, bt, _, _) in enumerate(items):
            req.mtp_draft_ms_total += dt_ms; req.pending_anchor = bt
            if len(pl_all[b]) >= k and len(self._prompt_lookup_draft(req, k, min_n=5, max_n=6)) >= k:
                req.pl_hits += 1; self._pl_hits_total += 1
                req.pending_drafts = pl_all[b][:k]
            else:
                req.pending_drafts = [step_lists[s][b] for s in range(k)]

    # ---------------- Single-Thread MLX Ring Engine ---------------- #

    def _engine_main(self) -> None:
        try:
            try:
                ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
                cap = (256 if ram <= 9 * (1024**3) else 512) * 1024 * 1024
                mx.set_cache_limit(cap)
                os_reserve_mb = env_int("QWEN4_OS_RESERVE_MB", self.cluster_config.model.os_reserve_mb)
                wired_cap = max(2048 * 1024 * 1024, ram - os_reserve_mb * 1024 * 1024)
                if hasattr(mx, "set_wired_limit"):
                    try:
                        prev_w = mx.set_wired_limit(wired_cap)
                        print(
                            f"[rank0] MLX cache limit {cap // (1024*1024)} MiB, "
                            f"wired limit {wired_cap // (1024*1024)} MiB (prev={int(prev_w) // (1024*1024)} MiB, "
                            f"RAM={ram // (1024**3)} GiB, reserve={os_reserve_mb} MiB)",
                            flush=True,
                        )
                    except Exception as w_exc:
                        print(f"[rank0] WARNING: mx.set_wired_limit({wired_cap // (1024*1024)} MiB) failed: {w_exc}", flush=True)
                else:
                    print(f"[rank0] MLX cache limit {cap // (1024*1024)} MiB (RAM={ram // (1024**3)} GiB)", flush=True)
            except Exception as exc:
                print(f"[rank0] WARNING: failed to configure MLX memory limits: {exc}", flush=True)
            t0 = time.perf_counter()
            self.model = Qwen4StageModel(
                0, self.stage_dir, draft_lm_head_bits=self.draft_lm_head_bits, kv_bits=self.kv_bits,
                ple_interleaved=self.ple_interleaved, ple_cache_rows=self.ple_cache_rows, compile_mlp=self.compile_mlp,
            )
            print(
                f"[rank0] Profile={self.profile} ({self.cluster_config.sharding.split_label}) "
                f"Loaded Topology={self.model.topology} Coda {self.model.coda_ids} + MTP "
                f"(draft={self.draft_lm_head_bits}b, kv={self.kv_bits}b, wire={self.wire_mode}, "
                f"slots={self.pipeline_slots}xB{self.micro_batch_max}, prefill_chunk={self.default_prefill_chunk}, "
                f"mtp_tail={self.mtp_prime_tail_tokens}) in {time.perf_counter()-t0:.2f}s",
                flush=True,
            )
            tw0, width = time.perf_counter(), self.model.text.hc_count * self.model.text.hidden_size
            for sl in (1, 4):
                c0, toks = self.model.make_cache(), mx.zeros((1, sl), dtype=mx.int32)
                logits, raw_h, _, _ = self.model.forward_coda(mx.zeros((1, sl, width), dtype=mx.bfloat16), c0, target_verify=(sl > 1))
                if self.load_mtp:
                    ml, mh = self.model.mtp_forward(raw_h, toks, self.model.make_mtp_cache(), return_hidden=True); mx.eval(ml, mh)
                del c0, toks, logits, raw_h
            mx.clear_cache()
            print(f"[rank0] Metal warmup (L=1,4) complete in {time.perf_counter()-tw0:.2f}s", flush=True)
        except BaseException as exc:
            self._engine_error = exc
            return
        finally:
            self._engine_ready.set()
        self._engine_loop()

    def _send_step(
        self, req: ActiveRequest, token_ids: List[int], kind: str, is_verify: bool = False,
        is_final_prefill: bool = False, save_prefix: bool = False, chunk_start: int = 0,
    ) -> InFlightStep:
        sid = req.step_id; req.step_id += 1; req.busy = True
        aux = encode_commit_aux(req.prev_verify_len, req.prev_keep_len); req.prev_verify_len = req.prev_keep_len = 0
        req.pending_tx0 = self.model.begin_speculative(req.cache0, len(token_ids), batched=(req.fast_verify and 2 <= len(token_ids) <= 8)) if (is_verify and len(token_ids) > 1) else None
        next_toks = (
            req.prompt_tokens[req.prefill_pos : min(req.prefill_pos + req.prefill_chunk, len(req.prompt_tokens))]
            if (kind == "prefill" and not is_final_prefill and req.prefill_pos < len(req.prompt_tokens))
            else None
        )
        wmode = req.effective_wire_mode
        flags = (FLAG_VERIFY if (is_verify and len(token_ids) > 1) else 0) | (wire_flag_for_mode(wmode) if wmode != "raw" else 0) | (FLAG_SAVE_PREFIX if save_prefix else 0) | (FLAG_FAST_VERIFY if req.fast_verify else 0)
        t_send = time.perf_counter()
        self._send_r1(MSG_STEP, req_id=req.req_id, step_id=sid, aux=aux, flags=flags, payload=pack_tokens_step_np(token_ids, next_toks))
        return InFlightStep(req, sid, kind, token_ids, t_send, is_final_prefill, save_prefix, chunk_start=chunk_start)

    def _send_batch_step(self, entries: List[Tuple[ActiveRequest, List[int]]], is_verify: bool, wire_mode: str, fast_verify: bool) -> InFlightBatchStep:
        bid = self._batch_counter; self._batch_counter += 1
        items, steps, tok_rows = [], [], []
        for req, toks in entries:
            sid = req.step_id; req.step_id += 1; req.busy = True
            aux = encode_commit_aux(req.prev_verify_len, req.prev_keep_len); req.prev_verify_len = req.prev_keep_len = 0
            req.pending_tx0 = self.model.begin_speculative(req.cache0, len(toks), batched=True) if (is_verify and len(toks) > 1) else None
            items.append((req.req_id, sid, aux)); tok_rows.append(toks); steps.append(InFlightStep(req, sid, "decode", toks, 0.0))
        flags = (FLAG_VERIFY if is_verify else 0) | (wire_flag_for_mode(wire_mode) if wire_mode != "raw" else 0) | (FLAG_FAST_VERIFY if fast_verify else 0)
        t_send = time.perf_counter()
        for st in steps: st.t_send = t_send
        self._send_r1(MSG_STEP_BATCH, step_id=bid, aux=len(steps), flags=flags, payload=pack_tokens_batch_np(items, tok_rows))
        return InFlightBatchStep(bid, steps, t_send, is_verify)

    def _wait_restore_ack(self, old_rid: int, new_rid: int, timeout: float = 10.0) -> bool:
        deadline = time.perf_counter() + timeout
        while True:
            rem = deadline - time.perf_counter()
            if rem <= 0:
                return False
            try:
                rid, aux, fl = self._restore_ack_q.get(timeout=rem)
            except queue.Empty:
                return False
            if rid == old_rid and aux == new_rid:
                return bool(fl & FLAG_RESTORE_OK)

    def _evict_ram_prefix_to_disk(self, ev_rid: int) -> None:
        entry = self._prefix_cache.pop(ev_rid, None)
        if entry is None:
            return
        ptoks = entry["prompt_tokens"]
        if (
            self._prefix_disk is not None
            and 64 <= len(ptoks) <= self._max_disk_prefix_tokens
            and self._prefix_disk.spill_async(
                ev_rid, entry["cache0"], entry["snap0"],
                mtp_cache=entry.get("mtp_cache"),
                mtp_snap_offset=int(entry.get("mtp_snap_offset", 0)),
                mtp_pending_hidden=entry.get("mtp_snap_pending_hidden"),
            )
        ):
            self._disk_prefixes[ev_rid] = {
                "prompt_tokens": ptoks,
                "wire_mode": entry.get("wire_mode"),
                "has_mtp": entry.get("mtp_cache") is not None and entry.get("mtp_snap_pending_hidden") is not None,
                "tokens": len(ptoks),
            }
            self._send_r1(MSG_SPILL_PREFIX, req_id=ev_rid)
            while len(self._disk_prefixes) > self._max_disk_prefixes:
                old_d = next(iter(self._disk_prefixes))
                self._disk_prefixes.pop(old_d, None)
                self._prefix_disk.evict(old_d)
                self._reset_ring(old_d)
        else:
            self._reset_ring(ev_rid)
        entry.clear()
        mx.clear_cache()

    def _admit_request(self, req: ActiveRequest, active_toks: int, need_toks: int, total_pending: int) -> None:
        if req.force_tokens is not None:
            req.use_mtp = False
        elif self.adaptive_k0_at > 0 and total_pending >= self.adaptive_k0_at:
            req.use_mtp = bool(self.batch_draft_k > 0 and self.load_mtp and req.draft_k > 0)
            if req.use_mtp: req.draft_k = min(req.draft_k, self.batch_draft_k)
        else:
            req.use_mtp = self.load_mtp and req.draft_k > 0
        req.effective_wire_mode = self.wire_mode if req.wire_int8 else "raw"
        req.pl_buf = array.array("i", req.prompt_tokens) if req.force_tokens is None else None
        req.t_start = time.perf_counter()

        ram_best = max(
            (
                (len(e["prompt_tokens"]), cid, "ram")
                for cid, e in self._prefix_cache.items()
                if req.parse_channels
                and e.get("wire_mode") == req.effective_wire_mode
                and (not req.use_mtp or (e.get("mtp_cache") is not None and e.get("mtp_snap_pending_hidden") is not None))
                and len(e["prompt_tokens"]) < len(req.prompt_tokens)
                and req.prompt_tokens[: len(e["prompt_tokens"])] == e["prompt_tokens"]
            ),
            default=(0, None, ""),
        )
        disk_best = max(
            (
                (len(e["prompt_tokens"]), cid, "disk")
                for cid, e in self._disk_prefixes.items()
                if req.parse_channels
                and e.get("wire_mode") == req.effective_wire_mode
                and (not req.use_mtp or e.get("has_mtp"))
                and len(e["prompt_tokens"]) < len(req.prompt_tokens)
                and req.prompt_tokens[: len(e["prompt_tokens"])] == e["prompt_tokens"]
            ),
            default=(0, None, ""),
        )
        matched_len, matched_rid, tier = ram_best if ram_best[0] >= disk_best[0] else disk_best
        if matched_rid is not None:
            try:
                if tier == "ram":
                    entry = self._prefix_cache.pop(matched_rid)
                    req.cache0 = self.model.restore_prefix(entry["cache0"], entry["snap0"])
                    if req.use_mtp:
                        mc = entry["mtp_cache"]; saved_off = int(entry["mtp_snap_offset"])
                        if (delta := int(mc[0].offset) - saved_off) > 0:
                            for c in mc: c.trim(delta)
                        req.mtp_cache, req.mtp_hist_offset, req.mtp_pending_hidden = mc, saved_off, entry.get("mtp_snap_pending_hidden")
                else:
                    loaded = self._prefix_disk.load(
                        matched_rid, self.model.make_cache, self.model.make_mtp_cache if req.use_mtp else None
                    )
                    if loaded is None:
                        self._disk_prefixes.pop(matched_rid, None)
                        raise RuntimeError("Rank 0 NVMe prefix snapshot missing/corrupt")
                    req.cache0 = loaded["caches"]
                    if req.use_mtp:
                        req.mtp_cache = loaded["mtp_cache"]
                        req.mtp_hist_offset = int(loaded["mtp_snap_offset"])
                        req.mtp_pending_hidden = loaded["mtp_pending_hidden"]
                        if req.mtp_cache is None or req.mtp_pending_hidden is None:
                            raise RuntimeError("Rank 0 NVMe prefix missing MTP state")
                self._send_r1(MSG_RESTORE_PREFIX, req_id=matched_rid, aux=req.req_id, flags=FLAG_RESTORE_OK)
                if not self._wait_restore_ack(matched_rid, req.req_id):
                    if tier == "disk":
                        self._disk_prefixes.pop(matched_rid, None)
                        self._prefix_disk.evict(matched_rid)
                    raise RuntimeError("Ring worker missed prefix snapshot")
                req.prefill_pos = req.cached_prefix_tokens = matched_len; mx.clear_cache()
                print(f"[rank0] PREFIX HIT ({tier.upper()}) req={req.req_id} <- req={matched_rid}: reused {matched_len}/{len(req.prompt_tokens)} tok ({req.effective_wire_mode})", flush=True)
                self._tap_emit({"type": "prefix_hit", "tier": tier, "req_id": req.req_id, "cached_tokens": matched_len, "new_tokens": len(req.prompt_tokens) - matched_len})
            except Exception as exc:
                print(f"[rank0] Prefix restore failed ({exc}); cold prefill", flush=True)
                if tier == "ram":
                    self._reset_ring(matched_rid)
                self._reset_ring(req.req_id)
                req.prefill_pos = req.cached_prefix_tokens = req.mtp_hist_offset = 0
                req.mtp_pending_hidden = None
                req.cache0 = self.model.make_cache(); req.mtp_cache = self.model.make_mtp_cache() if req.use_mtp else None
        else:
            req.cache0 = self.model.make_cache(); req.mtp_cache = self.model.make_mtp_cache() if req.use_mtp else None
        while self._prefix_cache and active_toks + need_toks + sum(e["tokens"] for e in self._prefix_cache.values()) > self.max_active_tokens:
            self._evict_ram_prefix_to_disk(next(iter(self._prefix_cache)))

    def _engine_loop(self) -> None:
        waiting: deque[ActiveRequest] = deque()
        active: Dict[int, ActiveRequest] = {}
        in_flight: List[InFlightStep] = []
        in_flight_batches: List[InFlightBatchStep] = []
        pending_emits: List[ActiveRequest] = []
        last_activity = last_inbox_prune = time.perf_counter()

        def _abort_dispatch(reqs: List[ActiveRequest], exc: Exception) -> None:
            for r in reqs:
                r.busy = False; r.prefill_inflight = 0
                self._fail_request(r, exc); active.pop(r.req_id, None)

        while True:
            while True:
                try: waiting.append(self._submit_q.get_nowait())
                except queue.Empty: break
            while waiting and len(active) < self.max_concurrency:
                nxt = waiting[0]
                if nxt.cancelled:
                    waiting.popleft()
                    if not nxt.future.done(): nxt.loop.call_soon_threadsafe(nxt.future.cancel)
                    continue
                act_toks = sum(len(r.prompt_tokens) + r.max_tokens + (r.draft_k if r.use_mtp else 0) for r in active.values())
                need = len(nxt.prompt_tokens) + nxt.max_tokens + (nxt.draft_k if (self.load_mtp and nxt.draft_k > 0 and nxt.force_tokens is None) else 0)
                if len(nxt.prompt_tokens) >= self.max_active_tokens:
                    waiting.popleft()
                    self._fail_request(nxt, ValueError(f"prompt_tokens={len(nxt.prompt_tokens)} exceeds max_active_tokens={self.max_active_tokens}"))
                    continue
                if not active and need > self.max_active_tokens:
                    nxt.max_tokens = max(1, self.max_active_tokens - len(nxt.prompt_tokens) - (nxt.draft_k if (self.load_mtp and nxt.draft_k > 0) else 0))
                    need = len(nxt.prompt_tokens) + nxt.max_tokens
                if active and act_toks + need > self.max_active_tokens:
                    break
                req = waiting.popleft(); self._admit_request(req, act_toks, need, len(active) + 1 + len(waiting)); active[req.req_id] = req

            self._active_count = len(active)
            self._active_tokens = sum(len(r.prompt_tokens) + len(r.generated) for r in active.values())
            for rid in [r for r, req in active.items() if req.cancelled and not req.busy]:
                self._cleanup_cancelled(active.pop(rid))

            dispatched = False; was_empty = not (in_flight or in_flight_batches)

            # 1) Prefill chunks
            pcap = min(self.max_ring_inflight, self.pipeline_slots)
            pinf = sum(1 for st in in_flight if st.kind == "prefill")
            for rid in list(active):
                if len(in_flight) >= self.max_ring_inflight or pinf >= pcap: break
                req = active[rid]
                if req.finished or req.cancelled or req.prefill_done or req.prefill_pos >= len(req.prompt_tokens) or req.prefill_inflight >= pcap: continue
                chunk_start = req.prefill_pos
                end = min(chunk_start + req.prefill_chunk, len(req.prompt_tokens))
                chunk = req.prompt_tokens[chunk_start:end]; req.prefill_pos = end
                if self._tap_subs and len(req.prompt_tokens) >= 256:
                    self._tap_emit({"type": "prefill", "req_id": req.req_id, "done": req.prefill_pos, "total": len(req.prompt_tokens)})
                is_final = end == len(req.prompt_tokens)
                save_pfx = is_final and req.parse_channels and 64 <= len(req.prompt_tokens) <= self._max_cached_prefix_tokens
                try:
                    in_flight.append(self._send_step(req, chunk, "prefill", is_final_prefill=is_final, save_prefix=save_pfx, chunk_start=chunk_start))
                except Exception as exc:
                    print(f"[rank0] Prefill dispatch error req={req.req_id}: {exc}", flush=True)
                    _abort_dispatch([req], exc); break
                req.prefill_inflight += 1; pinf += 1; dispatched = True; active[rid] = active.pop(rid)

            # 2) Pipeline-aware heterogeneous decode micro-batches (B >= 2)
            held: set[int] = set()
            if self.micro_batch_max > 1:
                groups: Dict[tuple, List[Tuple[ActiveRequest, List[int]]]] = {}
                totals: Dict[tuple, int] = {}
                for r in active.values():
                    if not r.prefill_done or r.finished or r.cancelled or r.pending_inject is not None or (r.use_mtp and not r.fast_verify): continue
                    elen = (1 + len(r.pending_drafts or [])) if r.pending_anchor is not None else ((1 + max(1, int(r.draft_k))) if r.use_mtp else 1)
                    gk = (elen, r.use_mtp and elen > 1, r.effective_wire_mode, r.fast_verify)
                    totals[gk] = totals.get(gk, 0) + 1
                for rid in list(active):
                    req = active[rid]
                    if not req.prefill_done or req.finished or req.cancelled or req.busy or req.pending_anchor is None or req.pending_inject is not None or (req.use_mtp and not req.fast_verify): continue
                    toks = [req.pending_anchor] + (req.pending_drafts or [])
                    groups.setdefault((len(toks), req.use_mtp and len(toks) > 1, req.effective_wire_mode, req.fast_verify), []).append((req, toks))
                for gk, members in groups.items():
                    target_b = max(1, min(self.micro_batch_max, math.ceil(max(len(members), totals.get(gk, len(members))) / self.pipeline_slots)))
                    if target_b < 2: continue
                    while members and len(in_flight) + len(in_flight_batches) < self.max_ring_inflight:
                        cur_inf = len(in_flight) + len(in_flight_batches)
                        if len(members) >= target_b: chunk, members = members[:target_b], members[target_b:]
                        elif len(members) >= 2 and cur_inf < self.pipeline_slots: chunk, members = members, []
                        else:
                            if cur_inf >= self.pipeline_slots: held.update(r.req_id for r, _ in members)
                            break
                        for req, _ in chunk:
                            req.pending_anchor = req.pending_drafts = None; active[req.req_id] = active.pop(req.req_id)
                        try:
                            in_flight_batches.append(self._send_batch_step(chunk, is_verify=gk[1], wire_mode=gk[2], fast_verify=gk[3]))
                        except Exception as exc:
                            print(f"[rank0] Batch dispatch error: {exc}", flush=True)
                            _abort_dispatch([r for r, _ in chunk], exc); break
                        dispatched = True

            # 3) Single-request decodes & injects
            for rid in list(active):
                if len(in_flight) + len(in_flight_batches) >= self.max_ring_inflight: break
                if rid in held: continue
                req = active[rid]
                if not req.prefill_done or req.finished or req.cancelled or req.busy or req.pending_anchor is None: continue
                try:
                    if req.pending_inject is not None:
                        toks = [req.pending_anchor] + req.pending_inject; req.pending_anchor = req.pending_drafts = req.pending_inject = None
                        in_flight.append(self._send_step(req, toks, "inject"))
                    else:
                        toks = [req.pending_anchor] + (req.pending_drafts or []); req.pending_anchor = req.pending_drafts = None
                        in_flight.append(self._send_step(req, toks, "decode", is_verify=(req.use_mtp and len(toks) > 1)))
                except Exception as exc:
                    print(f"[rank0] Decode dispatch error req={req.req_id}: {exc}", flush=True)
                    _abort_dispatch([req], exc); break
                dispatched = True; active[rid] = active.pop(rid)

            if was_empty and dispatched: last_activity = time.perf_counter()
            if pending_emits:
                for sr in pending_emits: self._emit_stream_delta(sr)
                pending_emits.clear()

            # 4) Receive completed batch or step (strict per-request FIFO)
            ready_item = ready_batch = None
            with self._cond:
                for bi, bs in enumerate(in_flight_batches):
                    if bs.batch_id in self._r3_batch_inbox:
                        ready_batch = (bs, *self._r3_batch_inbox.pop(bs.batch_id)); del in_flight_batches[bi]; break
                if ready_batch is None:
                    seen: set[int] = set()
                    for idx, st in enumerate(in_flight):
                        if st.req.req_id in seen: continue
                        seen.add(st.req.req_id)
                        if (key := (st.req.req_id, st.step_id)) in self._r3_inbox:
                            ready_item = (st, *self._r3_inbox.pop(key)); del in_flight[idx]; break
                if ready_item is None and ready_batch is None and not dispatched and self._submit_q.empty():
                    self._cond.wait(timeout=0.05)

            if ready_batch is not None:
                last_activity, self._ring_stalled = time.perf_counter(), False
                bstep, r3_p, t_r3 = ready_batch
                for st in bstep.steps: st.req.busy = False
                try:
                    pending_emits.extend(
                        self._handle_completed_batch(bstep, r3_p, t_r3, active=active, in_flight=in_flight, in_flight_batches=in_flight_batches)
                    )
                except Exception as exc:
                    import traceback; traceback.print_exc()
                    for st in bstep.steps: self._fail_request(st.req, exc); active.pop(st.req.req_id, None)
                    continue
                for st in bstep.steps: self._finalize_if_done(st.req, active)
                self._active_count, self._active_tokens = len(active), sum(len(r.prompt_tokens) + len(r.generated) for r in active.values())
                continue

            if ready_item is None:
                now_t = time.perf_counter()
                if (self._r3_inbox or self._r3_batch_inbox) and now_t - last_inbox_prune > 30.0:
                    last_inbox_prune = now_t
                    self._prune_stale_inboxes(now_t, in_flight, in_flight_batches)
                self._check_ring_stalls(last_activity, in_flight, in_flight_batches, active); continue

            last_activity, self._ring_stalled = time.perf_counter(), False
            step, r3_p, _ = ready_item; req = step.req
            if step.kind == "prefill":
                req.prefill_inflight = max(0, req.prefill_inflight - 1)
                if req.prefill_inflight == 0: req.busy = False
            else:
                req.busy = False
            if req.cache0 is None or req.cancelled or req.finished: continue
            try: self._handle_completed_step(step, r3_p)
            except Exception as exc:
                import traceback; traceback.print_exc(); self._fail_request(req, exc); active.pop(req.req_id, None); continue
            self._finalize_if_done(req, active)
            self._active_count, self._active_tokens = len(active), sum(len(r.prompt_tokens) + len(r.generated) for r in active.values())
            if not active and not in_flight and not waiting: mx.clear_cache()

    def _finalize_if_done(self, req: ActiveRequest, active: Dict[int, ActiveRequest]) -> None:
        if req.cancelled and not req.busy: active.pop(req.req_id, None); self._cleanup_cancelled(req)
        elif req.finished and not req.busy: active.pop(req.req_id, None); self._finish_request(req)

    def _prune_stale_inboxes(self, now: float, in_flight: List[InFlightStep], batches: List[InFlightBatchStep]) -> None:
        live_steps = {(s.req.req_id, s.step_id) for s in in_flight}
        live_batches = {b.batch_id for b in batches}
        with self._cond:
            for k in [k for k, (_, t_r) in self._r3_inbox.items() if k not in live_steps and now - t_r > 120.0]:
                self._r3_inbox.pop(k, None)
            for k in [k for k, (_, t_r) in self._r3_batch_inbox.items() if k not in live_batches and now - t_r > 120.0]:
                self._r3_batch_inbox.pop(k, None)

    def _check_ring_stalls(self, last_activity: float, in_flight: List[InFlightStep], batches: List[InFlightBatchStep], active: Dict[int, ActiveRequest]) -> None:
        if not in_flight and not batches: return
        now = time.perf_counter()
        stalled = [s for s in in_flight if now - s.t_send > 120.0]
        stalled_b = [b for b in batches if now - b.t_send > 120.0]
        if not stalled and not stalled_b: return
        self._ring_stalled = True
        failed_rids: set[int] = set()
        for sb in stalled:
            in_flight.remove(sb); sb.req.busy = False; sb.req.prefill_inflight = 0
            if sb.req.req_id not in failed_rids:
                failed_rids.add(sb.req.req_id)
                self._fail_request(sb.req, RuntimeError("Ring stalled (>120s)")); active.pop(sb.req.req_id, None)
        for bs in stalled_b:
            batches.remove(bs)
            for sb in bs.steps:
                sb.req.busy = False; sb.req.prefill_inflight = 0
                if sb.req.req_id not in failed_rids:
                    failed_rids.add(sb.req.req_id)
                    self._fail_request(sb.req, RuntimeError("Ring batch stalled (>120s)")); active.pop(sb.req.req_id, None)

    # ---------------- Completion, Telemetry & Verification ---------------- #

    @staticmethod
    def _record_step_logprob(req: ActiveRequest, logits_1d: mx.array, chosen: int) -> int:
        if not req.collect_logprobs and req.force_tokens is None: return chosen
        pos = len(req.generated)
        target = req.force_tokens[pos] if (req.force_tokens is not None and pos < len(req.force_tokens)) else chosen
        if req.collect_logprobs:
            row = logits_1d.astype(mx.float32); lp = row[target] - mx.logsumexp(row, axis=-1)
            t2i = mx.argpartition(row, kth=-2, axis=-1)[-2:]; t2v = row[t2i]; mx.eval(lp, t2i, t2v)
            v0, v1, i0, i1 = float(t2v[0].item()), float(t2v[1].item()), int(t2i[0].item()), int(t2i[1].item())
            req.token_logprobs.append(round(float(lp.item()), 6)); req.top1_tokens.append(i1 if v1 >= v0 else i0); req.top2_margins.append(round(abs(v1 - v0), 6))
        return int(target)

    def _update_rank_telemetry(self, meta: Dict[str, float]) -> None:
        self._rank_peak_rss_gb["r0"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0**3), 3)
        if (sw0 := read_swap_used_mb()) >= 0.0:
            self._rank_swap_used_mb["r0"] = round(sw0, 1)
        for rk in ("r1", "r2", "r3"):
            if (v := meta.get(f"{rk}_peak_rss_gb")) is not None:
                self._rank_peak_rss_gb[rk] = round(max(self._rank_peak_rss_gb.get(rk, 0.0), float(v)), 3)
            if (sw := meta.get(f"{rk}_swap_used_mb")) is not None:
                self._rank_swap_used_mb[rk] = round(float(sw), 1)
        if "ple_hits" in meta:
            self._r1_ple_stats = {"hits": int(meta["ple_hits"]), "misses": int(meta["ple_misses"]), "hit_rate": round(float(meta.get("ple_hit_rate", 0.0)), 4)}

    @staticmethod
    def _build_stats(total_ms: float, r0_ms: float, meta: Dict[str, float], r0_q_ms: float = 0.0) -> Dict[str, float]:
        r1, r2, r3 = meta.get("r1_gpu_ms", 0.0), meta.get("r2_gpu_ms", 0.0), meta.get("r3_gpu_ms", 0.0)
        q1, q2, q3 = meta.get("r1_q_ms", 0.0), meta.get("r2_q_ms", 0.0), meta.get("r3_q_ms", 0.0)
        gsum = r0_ms + r1 + r2 + r3
        return {
            "total_ms": total_ms, "r0_gpu_ms": r0_ms, "r1_gpu_ms": r1, "r2_gpu_ms": r2, "r3_gpu_ms": r3,
            "r0_q_ms": r0_q_ms, "r1_q_ms": q1, "r2_q_ms": q2, "r3_q_ms": q3, "ple_ms": meta.get("ple_ms", 0.0),
            "net_ms": max(0.0, total_ms - gsum), "wire_ms": max(0.0, total_ms - gsum - r0_q_ms - q1 - q2 - q3),
        }

    def _emit_single_token(self, req: ActiveRequest, logits_1d: mx.array, raw_tok: int, defer_list: Optional[List[ActiveRequest]] = None) -> Tuple[int, bool]:
        tok = self._record_step_logprob(req, logits_1d, raw_tok)
        req.generated.append(tok); req.token_emit_ts.append(time.perf_counter())
        if req.pl_buf is not None: req.pl_buf.append(tok)
        if defer_list is not None and not req.parse_channels and (req.stream_q is not None or self._tap_subs):
            defer_list.append(req)
        else:
            self._emit_stream_delta(req)
        if req.stream_parser is not None and req.stream_parser._channel == "thinking": req.thinking_tokens += 1
        force_done = req.force_tokens is not None and len(req.generated) >= len(req.force_tokens)
        done = (req.force_tokens is None and tok in self.eos_ids) or len(req.generated) >= req.max_tokens or force_done
        if done:
            req.hit_eos = req.force_tokens is None and (tok in self.eos_ids); req.finished = True
        return tok, done

    def _accept_verify_tokens(self, req: ActiveRequest, step: InFlightStep, logits_2d: mx.array, preds: List[int]) -> Tuple[bool, int, int, List[int]]:
        drafts = step.tokens[1:]; k_cur = len(drafts); accepted = 0
        for i in range(k_cur):
            if preds[i] == drafts[i]: accepted += 1
            else: break
        bonus_tok = preds[accepted]; new_tokens = drafts[:accepted] + [bonus_tok]
        req.total_drafted += k_cur; req.total_accepted += accepted
        keep_now, block_size = accepted + 1, len(step.tokens)
        self.model.commit_speculative(req.cache0, req.pending_tx0, keep_now, block_size)
        req.pending_tx0 = None; req.prev_verify_len, req.prev_keep_len = block_size, keep_now

        stopped, added, now_ts = False, 0, time.perf_counter()
        for ti, t in enumerate(new_tokens):
            if req.collect_logprobs: self._record_step_logprob(req, logits_2d[ti], t)
            req.generated.append(t); req.token_emit_ts.append(now_ts); added += 1
            if req.pl_buf is not None: req.pl_buf.append(t)
            if t in self.eos_ids or len(req.generated) >= req.max_tokens:
                if t in self.eos_ids: req.hit_eos = True
                stopped = True; break
        if req.stream_parser is not None and req.stream_parser._channel == "thinking": req.thinking_tokens += added
        return stopped, bonus_tok, keep_now, new_tokens

    def _handle_completed_batch(
        self, bstep: InFlightBatchStep, r3_payload: Any, t_r3: float = 0.0,
        *, active: Optional[Dict[int, ActiveRequest]] = None,
        in_flight: Optional[List[InFlightStep]] = None,
        in_flight_batches: Optional[List[InFlightBatchStep]] = None,
    ) -> List[ActiveRequest]:
        deferred: List[ActiveRequest] = []
        r0_q_ms = max(0.0, (time.perf_counter() - t_r3) * 1000.0) if t_r3 > 0.0 else 0.0
        _, tensors, meta = (r3_payload[0], materialize_tensors_mx(r3_payload[1]), r3_payload[2]) if isinstance(r3_payload, tuple) else unpack_batch_payload(r3_payload)

        if bstep is self._ane_last_bstep:
            self._ane_send_done.wait()
        t_c0 = time.perf_counter()
        all_greedy = all(self.sampler.is_pure_greedy(st.req) and not st.req.collect_logprobs for st in bstep.steps)
        logits_b, raw_h_b = self.model.forward_coda_batch(
            tensors["h"], [st.req.cache0 for st in bstep.steps],
            speculative=bstep.is_verify, eval_output=not all_greedy,
        )
        preds_b = None
        if all_greedy:
            pa = mx.argmax(logits_b, axis=-1); mx.eval(pa, raw_h_b)
            preds_b = [[int(x) for x in row] for row in pa.tolist()]
        elif hasattr(self.sampler, "sample_batch"):
            preds_b = self.sampler.sample_batch(logits_b, bstep.steps)
        self._update_rank_telemetry(meta)
        base_st = self._build_stats((time.perf_counter() - bstep.t_send) * 1000.0, (time.perf_counter() - t_c0) * 1000.0, meta, r0_q_ms=r0_q_ms)
        net_now = float(base_st.get("net_ms", 0.0))
        self._net_ms_ema = net_now if self._net_ms_ema <= 0.0 else (0.8 * self._net_ms_ema + 0.2 * net_now)
        self._r0_q_ms_ema = r0_q_ms if self._batch_cnt == 0 else (0.8 * self._r0_q_ms_ema + 0.2 * r0_q_ms)
        self._r0_q_sum += r0_q_ms; self._wire_sum += base_st["wire_ms"]; self._batch_cnt += 1
        if self._batch_cnt % 100 == 0:
            print(f"[rank0] batch#{self._batch_cnt}: r0_q={self._r0_q_sum/100:.1f}ms pure_wire={self._wire_sum/100:.1f}ms total_net={base_st['net_ms']:.1f}ms", flush=True)
            self._r0_q_sum = self._wire_sum = 0.0

        mtp_ready: List[Tuple[ActiveRequest, int, mx.array, List[int]]] = []
        for b, step in enumerate(bstep.steps):
            req = step.req
            if req.cancelled or req.finished or req.cache0 is None:
                continue
            req.rounds += 1; req.step_stats.append(dict(base_st)); rh = raw_h_b[b : b + 1]
            if not req.use_mtp or len(step.tokens) <= 1:
                raw_nxt = preds_b[b][-1] if preds_b is not None else self.sampler.sample_1d(logits_b[b, -1, :], req, req.generated)
                nxt, done = self._emit_single_token(req, logits_b[b, -1, :], raw_nxt, deferred)
                if not done: self._maybe_intervene_or_continue(req, nxt, rh[:, -1:, :], [nxt])
                continue
            preds = preds_b[b] if preds_b is not None else self.sampler.sample_verify_row(logits_b[b], req, step.tokens[1:])
            stopped, bonus, keep, new_toks = self._accept_verify_tokens(req, step, logits_b[b], preds)
            if not (req.parse_channels and req.max_thinking_tokens > 0) and (req.stream_q is not None or self._tap_subs): deferred.append(req)
            else: self._emit_stream_delta(req)
            if stopped: req.finished = True; continue
            if req.use_mtp and req.mtp_cache and req.min_cum_prob <= 0.0 and self.sampler.plan_thinking_intervention(req) is None and not (self.adaptive_k0_at > 0 and self._active_count >= self.adaptive_k0_at and self.batch_draft_k == 0):
                if self.adaptive_k0_at > 0 and self._active_count >= self.adaptive_k0_at and self.batch_draft_k > 0:
                    req.draft_k = min(req.draft_k, self.batch_draft_k)
                mtp_ready.append((req, bonus, rh[:, :keep, :], new_toks))
            else:
                self._maybe_intervene_or_continue(req, bonus, rh[:, :keep, :], new_toks)
        if len(mtp_ready) >= 2 and len({r.draft_k for r, *_ in mtp_ready}) == 1:
            self._mtp_fold_and_draft_batch(mtp_ready, active=active, in_flight=in_flight, in_flight_batches=in_flight_batches)
        else:
            for req, bonus, acc_h, acc_toks in mtp_ready:
                self._maybe_intervene_or_continue(req, bonus, acc_h, acc_toks)
        return deferred

    def _handle_completed_step(self, step: InFlightStep, r3_payload: Any) -> None:
        req = step.req
        tensors, meta = (materialize_tensors_mx(r3_payload[0]), r3_payload[1]) if isinstance(r3_payload, tuple) else unpack_tensors(r3_payload)
        h_in, is_verify = tensors["h"], (step.kind == "decode" and req.use_mtp and len(step.tokens) > 1)
        t_c0 = time.perf_counter()
        h_mode = ("last" if step.is_final_prefill else "none") if step.kind == "prefill" else "all"
        fuse_greedy = (h_mode != "none") and self.sampler.is_pure_greedy(req) and not req.collect_logprobs
        mtp_prime_off: Optional[int] = None
        if step.kind == "prefill" and req.use_mtp and bool(req.mtp_cache):
            tail = self.mtp_prime_tail_tokens
            plen = len(req.prompt_tokens)
            if tail > 0 and plen > tail:
                tail_start = plen - tail
                chunk_end = step.chunk_start + len(step.tokens)
                if chunk_end > tail_start:
                    mtp_prime_off = max(0, tail_start - step.chunk_start)
            else:
                mtp_prime_off = 0
        fuse_prefill_mtp = (h_mode == "none") and (mtp_prime_off is not None)
        if is_verify and req.fast_verify and 2 <= len(step.tokens) <= 8 and h_mode == "all":
            logits, raw_h = self.model.forward_coda_batch(h_in, [req.cache0], speculative=True, eval_output=not fuse_greedy)
        else:
            logits, raw_h, _, _ = self.model.forward_coda(h_in, req.cache0, target_verify=(is_verify and not req.fast_verify), speculative=is_verify, head_mode=h_mode, eval_output=(not fuse_greedy and not fuse_prefill_mtp))
        fused_preds = None
        if fuse_greedy and logits is not None:
            pa = mx.argmax(logits[0], axis=-1); mx.eval(pa, raw_h); fused_preds = [int(x) for x in pa.tolist()]
        self._update_rank_telemetry(meta)
        st = self._build_stats((time.perf_counter() - step.t_send) * 1000.0, (time.perf_counter() - t_c0) * 1000.0, meta)

        if step.kind == "prefill":
            if mtp_prime_off is not None:
                if mtp_prime_off > 0:
                    self._mtp_prime_chunk(req, raw_h[:, mtp_prime_off:, :], step.tokens[mtp_prime_off:])
                else:
                    self._mtp_prime_chunk(req, raw_h, step.tokens)
            if req.parse_channels and (req.prefill_pos >= len(req.prompt_tokens) or req.prefill_pos % 512 < req.prefill_chunk):
                self._tap_emit({"type": "prefill", "req_id": req.req_id, "done": req.prefill_pos, "total": len(req.prompt_tokens)})
            if not step.is_final_prefill: return
            req.prefill_done, req.t_prefill_end = True, time.perf_counter()
            if step.save_prefix:
                req.snap0, req.mtp_snap_offset = self.model.snapshot_prefix(req.cache0), req.mtp_hist_offset
                req.mtp_snap_pending_hidden = mx.contiguous(req.mtp_pending_hidden) if req.mtp_pending_hidden is not None else None
                if req.mtp_snap_pending_hidden is not None: mx.eval(req.mtp_snap_pending_hidden)
            raw_first = fused_preds[-1] if fused_preds is not None else self.sampler.sample_1d(logits[0, -1, :], req, req.generated)
            first_tok, done = self._emit_single_token(req, logits[0, -1, :], raw_first)
            if done: return
            req.t_dec0, req.pending_anchor = time.perf_counter(), first_tok
            if req.use_mtp:
                req.pending_drafts = self._mtp_fold_and_draft(req, req.mtp_pending_hidden, [first_tok]); req.mtp_pending_hidden = None
            return

        if step.kind == "inject":
            if req.use_mtp and len(step.tokens) > 1:
                self._mtp_trim_to_hist(req)
                self.model.mtp_forward(raw_h[:, :-1, :], mx.array([step.tokens[1:]], dtype=mx.int32), req.mtp_cache, return_hidden=True, skip_head=True)
                req.mtp_hist_offset += len(step.tokens) - 1
            raw_nxt = fused_preds[-1] if fused_preds is not None else self.sampler.sample_1d(logits[0, -1, :], req, req.generated)
            nxt, done = self._emit_single_token(req, logits[0, -1, :], raw_nxt)
            if not done:
                req.pending_anchor = nxt; req.pending_drafts = self._mtp_fold_and_draft(req, raw_h[:, -1:, :], [nxt]) if req.use_mtp else None
            return

        req.rounds += 1; req.step_stats.append(st)
        if not req.use_mtp or len(step.tokens) <= 1:
            raw_nxt = fused_preds[-1] if fused_preds is not None else self.sampler.sample_1d(logits[0, -1, :], req, req.generated)
            nxt, done = self._emit_single_token(req, logits[0, -1, :], raw_nxt)
            if not done: self._maybe_intervene_or_continue(req, nxt, raw_h[:, -1:, :], [nxt])
            return
        preds = fused_preds if fused_preds is not None else self.sampler.sample_verify_row(logits[0], req, step.tokens[1:])
        stopped, bonus, keep, new_toks = self._accept_verify_tokens(req, step, logits[0], preds)
        self._emit_stream_delta(req)
        if stopped: req.finished = True; return
        self._maybe_intervene_or_continue(req, bonus, raw_h[:, :keep, :], new_toks)

    def _maybe_intervene_or_continue(self, req: ActiveRequest, bonus_tok: int, acc_h: mx.array, acc_toks: List[int]) -> None:
        if (plan := self.sampler.plan_thinking_intervention(req)) is not None:
            nudge, reason, force_close = plan
            if nudge and (req.max_tokens - len(req.generated) - 1) >= len(nudge):
                if reason.startswith("thinking-budget-steer"): req.thinking_soft_nudged = True
                elif force_close: req.thinking_force_closed = True
                else: req.loop_breaks += 1
                if req.use_mtp and req.mtp_cache:
                    self._mtp_trim_to_hist(req)
                    self.model.mtp_prime_cache(acc_h, mx.array([acc_toks], dtype=mx.int32), req.mtp_cache)
                    req.mtp_hist_offset += len(acc_toks)
                req.generated.extend(nudge); req.last_loop_break_pos = len(req.generated); self._emit_stream_delta(req)
                if req.pl_buf is not None: req.pl_buf.extend(nudge)
                print(f"[rank0] LOOP BREAKER ({reason}) req={req.req_id} @ gen={len(req.generated)}", flush=True)
                self._tap_emit({"type": "loop_break", "req_id": req.req_id, "reason": reason, "count": req.loop_breaks + int(force_close)})
                req.pending_anchor, req.pending_drafts, req.pending_inject = bonus_tok, None, list(nudge); return
        if req.use_mtp and self.adaptive_k0_at > 0 and self._active_count >= self.adaptive_k0_at:
            if self.batch_draft_k > 0: req.draft_k = min(req.draft_k, self.batch_draft_k)
            else: req.use_mtp = False; req.mtp_cache = req.mtp_pending_hidden = None
        req.pending_anchor = bonus_tok
        req.pending_drafts = self._mtp_fold_and_draft(req, acc_h, acc_toks) if req.use_mtp else None

    def _cleanup_cancelled(self, req: ActiveRequest) -> None:
        try:
            if req.cache0 is not None and req.pending_tx0 is not None:
                self.model.abort_speculative(req.cache0, req.pending_tx0); req.pending_tx0 = None
            self._reset_ring(req.req_id)
        except Exception:
            pass
        req.cache0 = req.mtp_cache = None
        if not req.future.done(): req.loop.call_soon_threadsafe(req.future.cancel)

    def _finish_request(self, req: ActiveRequest) -> None:
        t_end = time.perf_counter()
        prefill_ms = (req.t_prefill_end - req.t_start) * 1000.0 if req.t_prefill_end else 0.0
        decode_ms = (t_end - req.t_dec0) * 1000.0 if req.t_dec0 else 0.0
        gen_after_first = max(0, len(req.generated) - 1)
        tps = (gen_after_first / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0

        if req.parse_channels and req.snap0 is not None and 64 <= len(req.prompt_tokens) <= self._max_cached_prefix_tokens:
            self._prefix_cache[req.req_id] = {
                "prompt_tokens": list(req.prompt_tokens), "wire_mode": req.effective_wire_mode,
                "cache0": req.cache0, "snap0": req.snap0,
                "mtp_cache": req.mtp_cache, "mtp_snap_offset": req.mtp_snap_offset,
                "mtp_snap_pending_hidden": req.mtp_snap_pending_hidden, "tokens": len(req.prompt_tokens) + len(req.generated),
            }
            req.cache0 = req.snap0 = req.mtp_cache = req.mtp_snap_pending_hidden = None
            while self._prefix_cache and (
                len(self._prefix_cache) > self._max_cached_prefixes
                or sum(e["tokens"] for e in self._prefix_cache.values()) > self._max_cached_prefix_tokens
                or self._active_tokens + sum(e["tokens"] for e in self._prefix_cache.values()) > self.max_active_tokens
            ):
                self._evict_ram_prefix_to_disk(next(iter(self._prefix_cache)))
        else:
            req.cache0 = req.mtp_cache = None; self._reset_ring(req.req_id)

        avg = lambda key: sum(x.get(key, 0.0) for x in req.step_stats) / len(req.step_stats) if req.step_stats else 0.0
        extra_events: List[Dict[str, Any]] = []
        reasoning_text, tool_calls = "", []
        if req.parse_channels and req.stream_parser is not None:
            full_raw = self.tokenizer.decode(req.generated, skip_special_tokens=False)
            if len(full_raw) > req.emitted_text_len:
                extra_events.extend(req.stream_parser.feed(full_raw[req.emitted_text_len :])); req.emitted_text_len = len(full_raw)
            extra_events.extend(req.stream_parser.finalize())
            content_text, reasoning_text, tool_calls = "".join(req.stream_parser.content_parts), "".join(req.stream_parser.thinking_parts), list(req.stream_parser.tool_calls)
            finish_reason = "tool_calls" if tool_calls else ("stop" if (req.hit_eos or req.stream_parser.stopped) else "length")
        else:
            content_text, finish_reason = self.tokenizer.decode(req.generated, skip_special_tokens=True), ("stop" if req.hit_eos else "length")

        result = {
            "prompt_tokens": len(req.prompt_tokens), "cached_prefix_tokens": req.cached_prefix_tokens,
            "generated_tokens": len(req.generated), "tokens": list(req.generated), "text": content_text,
            "reasoning_content": reasoning_text, "tool_calls": tool_calls, "finish_reason": finish_reason,
            "prefill_ms": round(prefill_ms, 2), "decode_ms": round(decode_ms, 2), "tok_per_sec": round(tps, 2),
            "rounds": req.rounds, "tokens_per_round": round(gen_after_first / req.rounds, 2) if req.rounds else 0.0,
            "avg_draft_k": round(req.total_drafted / req.rounds, 2) if req.rounds else 0.0,
            "mtp_accept_rate": round(req.total_accepted / req.total_drafted, 4) if req.total_drafted else 0.0,
            "avg_step_total_ms": round(avg("total_ms"), 2), "avg_r0_gpu_ms": round(avg("r0_gpu_ms"), 2),
            "avg_r1_gpu_ms": round(avg("r1_gpu_ms"), 2), "avg_r2_gpu_ms": round(avg("r2_gpu_ms"), 2),
            "avg_r3_gpu_ms": round(avg("r3_gpu_ms"), 2), "avg_r1_q_ms": round(avg("r1_q_ms"), 2),
            "avg_r2_q_ms": round(avg("r2_q_ms"), 2), "avg_r3_q_ms": round(avg("r3_q_ms"), 2),
            "avg_ple_ms": round(avg("ple_ms"), 2), "avg_net_ms": round(avg("net_ms"), 2),
            "avg_mtp_draft_ms": round(req.mtp_draft_ms_total / max(1, req.rounds), 2),
            "prompt_lookup_hits": req.pl_hits,
        }
        if req.collect_logprobs:
            result.update(token_logprobs=list(req.token_logprobs), top1_tokens=list(req.top1_tokens), top2_margins=list(req.top2_margins))
        if not req.parse_channels:
            result["token_emit_ts"] = list(req.token_emit_ts)
        if req.parse_channels:
            for ev in extra_events:
                if "reasoning" in ev: self._tap_emit({"type": "reasoning", "req_id": req.req_id, "text": ev["reasoning"]})
                elif "content" in ev: self._tap_emit({"type": "content", "req_id": req.req_id, "text": ev["content"]})
                elif "tool_call" in ev: self._tap_emit({"type": "tool_call", "req_id": req.req_id, "tool_call": ev["tool_call"]})
        if self._tap_subs:
            self._tap_emit({k: result[k] for k in ("finish_reason", "generated_tokens", "tok_per_sec", "prefill_ms", "mtp_accept_rate", "avg_r0_gpu_ms", "avg_r1_gpu_ms", "avg_r2_gpu_ms", "avg_r3_gpu_ms", "avg_ple_ms", "avg_net_ms")} | {"type": "done", "req_id": req.req_id})
        if req.stream_q is not None:
            for ev in extra_events: req.loop.call_soon_threadsafe(req.stream_q.put_nowait, ev)
            req.loop.call_soon_threadsafe(req.stream_q.put_nowait, {"done": True, "res": result})
        if not req.future.done(): req.loop.call_soon_threadsafe(req.future.set_result, result)

    def _fail_request(self, req: ActiveRequest, exc: Exception) -> None:
        if req.cache0 is not None and req.pending_tx0 is not None:
            try: self.model.abort_speculative(req.cache0, req.pending_tx0)
            except Exception: pass
            req.pending_tx0 = None
        req.cache0 = req.mtp_cache = None; self._reset_ring(req.req_id)
        if req.stream_q is not None: req.loop.call_soon_threadsafe(req.stream_q.put_nowait, {"error": str(exc)})
        if not req.future.done(): req.loop.call_soon_threadsafe(req.future.set_exception, exc)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", type=str, default=None, help="Cluster config profile (wifi | ethernet)")
    p.add_argument("--config", type=str, default=None, help="Explicit JSON cluster config path")
    p.add_argument("--rank1-host", type=str, required=True)
    p.add_argument("--rank1-port", type=int, default=19201)
    p.add_argument("--r3-port", type=int, default=19204)
    p.add_argument("--http-port", type=int, default=8127)
    p.add_argument("--max-concurrency", type=int, default=None)
    p.add_argument("--max-ring-inflight", type=int, default=None)
    p.add_argument("--max-active-tokens", type=int, default=None)
    p.add_argument("--default-min-cum-prob", type=float, default=0.0)
    p.add_argument("--stage-dir", type=str, default=None)
    p.add_argument("--draft-lm-head-bits", type=int, default=None, choices=[0, 2, 3, 4])
    p.add_argument("--kv-bits", type=int, default=None, choices=[0, 4, 8, 84])
    p.add_argument("--ple-interleaved", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--ple-cache-rows", type=int, default=None)
    p.add_argument("--fast-verify", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--no-mtp", action="store_true")
    p.add_argument("--micro-batch-max", type=int, default=None)
    p.add_argument("--pipeline-slots", type=int, default=None)
    p.add_argument("--adaptive-k0-at", type=int, default=None)
    p.add_argument("--batch-draft-k", type=int, default=None)
    p.add_argument("--prefill-chunk", type=int, default=None)
    p.add_argument("--default-draft-k", type=int, default=None)
    p.add_argument("--mtp-prime-tail-tokens", type=int, default=None)
    p.add_argument("--wire-mode", type=str, default=None, choices=sorted(WIRE_MODES.keys()))
    p.add_argument("--compile-mlp", action=argparse.BooleanOptionalAction, default=None)
    a = p.parse_args()
    cfg = load_cluster_config(profile=a.profile, config_path=a.config, activate=True)
    stage_dir = Path(a.stage_dir) if a.stage_dir else cfg.default_stage_dir(_CLUSTER_DIR, 0)
    coord = DistributedQwen4Coordinator(
        stage_dir, a.rank1_host, a.rank1_port, a.r3_port, not a.no_mtp, a.max_concurrency,
        a.max_ring_inflight, a.max_active_tokens, a.default_min_cum_prob, a.draft_lm_head_bits, a.kv_bits,
        a.ple_interleaved, a.ple_cache_rows, a.fast_verify, a.micro_batch_max, a.pipeline_slots,
        a.adaptive_k0_at, a.batch_draft_k, a.compile_mlp, a.wire_mode,
        a.prefill_chunk, a.default_draft_k, a.mtp_prime_tail_tokens, cluster_cfg=cfg,
    )
    uvicorn.run(create_app(coord), host="0.0.0.0", port=a.http_port, log_level="info")


if __name__ == "__main__":
    main()

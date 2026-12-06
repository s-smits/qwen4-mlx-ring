#!/usr/bin/env python3
"""Rank 0 Coordinator for the 4-Node Qwen4-35B-A3B-oQ4e-mtp Distributed MLX Ring.

Key capabilities:
  - Dedicated single MLX engine thread (Metal thread-safe) + 4-socket striped async TCP ring
  - Topology F default (10/14/8/8 or 9/14/9/8 for 16/16/8/8 GB RAM):
      Rank 0 (16 GB): Coda layers + embed copy + mixer + lm_head + MTP (draft head)
      Rank 1 (16 GB): Prelude embed + layers 0..13 + SSD-mmap PLE
      Rank 2 ( 8 GB): Middle layers (2 QSA, kv4)
      Rank 3 ( 8 GB): Middle layers (2 QSA, kv8) -> Rank 0
  - Native Lightning MTP (1-layer QSA head) + batched K=1 verification + Prompt-Lookup hybrid
  - Exact GDN + QSA + PLE speculative verification & rollback across all 4 nodes
  - WHT64 activation wire compression (default wht665) + WMM VO socket QoS + 4-socket TCP striping
  - Distributed KV + GDN + PLE + MTP Prefix Caching
  - Qwen4 sampling (T=0.7, top_p=0.95, top_k=20) + DRY anti-looping + Thinking-Budget (`</think>` close)
  - Streaming `<think>` / `<tool_call>` XML parser + `/v1/chat/completions` + `/tap` SSE + `/health` + 120s watchdog
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import math
import os
import queue
import re
import resource
import socket
import sys
import threading
import time
import types
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mlx.core as mx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict
from transformers import AutoTokenizer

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
    MSG_PING,
    MSG_PONG,
    MSG_RESET,
    MSG_RESTORE_PREFIX,
    MSG_STEP,
    MSG_STEP_BATCH,
    connect_with_retry,
    encode_commit_aux,
    materialize_tensors_mx,
    pack_batch_payload,
    pack_tensors,
    pack_tokens_batch_np,
    recv_msg,
    send_msg,
    tune_socket,
    unpack_batch_payload,
    unpack_batch_payload_np,
    unpack_tensors,
    unpack_tensors_np,
    wire_flag_for_mode,
)
from stage_model import Qwen4StageModel  # noqa: E402

MAX_CONTEXT_TOKENS = 131072


def prompt_lookup_draft(
    history: List[int],
    max_k: int = 5,
    ngram_sizes: Tuple[int, ...] = (4, 3, 2),
    max_scan: int = 2048,
) -> Optional[List[int]]:
    n = len(history)
    if n < 6:
        return None
    start = max(0, n - max_scan)
    for ng in ngram_sizes:
        if n <= ng:
            continue
        needle = history[n - ng : n]
        for pos in range(n - ng - 1, start - 1, -1):
            if history[pos : pos + ng] == needle:
                end = min(n - 1, pos + ng + max_k)
                cand = history[pos + ng : end]
                if cand:
                    return cand
    return None


def choose_dynamic_k(
    cand_toks: List[int],
    cand_probs: List[float],
    min_k: int = 1,
    max_k: int = 5,
    min_cum_prob: float = 0.25,
) -> List[int]:
    if not cand_toks:
        return []
    if min_cum_prob <= 0.0:
        return cand_toks[:max_k]
    chosen: List[int] = []
    cum = 1.0
    for i, (t, p) in enumerate(zip(cand_toks[:max_k], cand_probs[:max_k])):
        cum *= p
        if i < min_k or cum >= min_cum_prob:
            chosen.append(t)
        else:
            break
    return chosen


# ---------------- Qwen4 Streaming Parser (<think> + XML <tool_call>) ---------------- #

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_IM_END = "<|im_end|>"
_ENDOFTEXT = "<|endoftext|>"
_STREAM_MARKERS = (_THINK_OPEN, _THINK_CLOSE, _TOOL_OPEN, _TOOL_CLOSE, _IM_END, _ENDOFTEXT)
_MAX_MARKER_LEN = max(len(m) for m in _STREAM_MARKERS)

_FUNC_RE = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\r?\n?(.*?)\r?\n?</parameter>", re.DOTALL)


def _coerce_param_value(raw: str, prop_schema: Optional[dict]) -> Any:
    text = raw
    stype = None
    if isinstance(prop_schema, dict):
        t = prop_schema.get("type")
        if isinstance(t, str):
            stype = t.lower()
        elif isinstance(t, list):
            stype = next((str(x).lower() for x in t if x != "null"), None)
    if stype == "string":
        return text
    stripped = text.strip()
    if stype in ("integer", "number", "boolean", "object", "array", None):
        if stype == "integer":
            try:
                return int(stripped)
            except ValueError:
                pass
        if stype == "number":
            try:
                return float(stripped)
            except ValueError:
                pass
        if stype == "boolean":
            if stripped.lower() == "true":
                return True
            if stripped.lower() == "false":
                return False
        if stype in ("object", "array") or (
            stype is None and stripped and stripped[0] in ("{", "[")
        ):
            try:
                return json.loads(stripped)
            except Exception:
                pass
    return text


def _parse_qwen4_tool_body(body: str, tool_schemas: Dict[str, dict]) -> Optional[Dict[str, str]]:
    m = _FUNC_RE.search(body)
    if m:
        name = m.group(1).strip()
        inner = m.group(2)
        schema = tool_schemas.get(name) or {}
        props = schema.get("properties") if isinstance(schema, dict) else {}
        if not isinstance(props, dict):
            props = {}
        args: Dict[str, Any] = {}
        for pm in _PARAM_RE.finditer(inner):
            k = pm.group(1).strip()
            v = pm.group(2)
            args[k] = _coerce_param_value(v, props.get(k))
        return {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":")),
        }
    # Fallback: JSON payload inside <tool_call>{...}</tool_call>
    stripped = body.strip()
    if stripped.startswith("{"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                args = obj.get("arguments") if "arguments" in obj else obj.get("args", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                if not isinstance(args, dict):
                    args = {}
                return {
                    "name": obj["name"].strip(),
                    "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":")),
                }
        except Exception:
            pass
    return None


class Qwen4StreamParser:
    """Streaming splitter for Qwen4 `<think>...</think>`, text, and XML `<tool_call>` blocks."""

    def __init__(self, start_in_thinking: bool = True, tools: Optional[List[Dict[str, Any]]] = None) -> None:
        self._buf = ""
        self._channel: str = "thinking" if start_in_thinking else "text"
        self._tool_buf = ""
        self.stopped = False
        self.thinking_parts: List[str] = []
        self.content_parts: List[str] = []
        self.tool_calls: List[Dict[str, Any]] = []
        self._tool_schemas: Dict[str, dict] = {}
        for t in tools or []:
            fn = t.get("function") if isinstance(t, dict) and "function" in t else t
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                params = fn.get("parameters")
                if isinstance(params, dict):
                    self._tool_schemas[fn["name"]] = params

    def _partial_suffix_len(self, text: str) -> int:
        max_len = min(len(text), _MAX_MARKER_LEN - 1)
        for size in range(max_len, 0, -1):
            suffix = text[-size:]
            if any(m.startswith(suffix) for m in _STREAM_MARKERS):
                return size
        return 0

    def _emit_body(self, text: str, events: List[Dict[str, Any]]) -> None:
        if not text:
            return
        if self._channel == "thinking":
            self.thinking_parts.append(text)
            events.append({"reasoning": text})
        elif self._channel == "tool":
            self._tool_buf += text
        else:
            self.content_parts.append(text)
            events.append({"content": text})

    def _flush_tool(self, events: List[Dict[str, Any]]) -> None:
        raw = self._tool_buf.strip()
        self._tool_buf = ""
        if not raw:
            return
        tc = _parse_qwen4_tool_body(raw, self._tool_schemas)
        if tc is None:
            return
        idx = len(self.tool_calls)
        call_obj = {
            "index": idx,
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": tc["name"], "arguments": tc["arguments"]},
        }
        self.tool_calls.append(call_obj)
        events.append({"tool_call": call_obj})

    def _handle_marker(self, marker: str, events: List[Dict[str, Any]]) -> None:
        if marker == _THINK_OPEN:
            self._channel = "thinking"
        elif marker == _THINK_CLOSE:
            if self._channel == "thinking":
                self._channel = "text"
        elif marker == _TOOL_OPEN:
            self._tool_buf = ""
            self._channel = "tool"
        elif marker == _TOOL_CLOSE:
            if self._channel == "tool":
                self._flush_tool(events)
            self._channel = "text"
        elif marker in (_IM_END, _ENDOFTEXT):
            if self._channel == "tool":
                self._flush_tool(events)
            self.stopped = True

    def feed(self, chunk: str) -> List[Dict[str, Any]]:
        if not chunk or self.stopped:
            return []
        self._buf += chunk
        events: List[Dict[str, Any]] = []
        while self._buf and not self.stopped:
            best_pos = -1
            best_marker = ""
            for m in _STREAM_MARKERS:
                p = self._buf.find(m)
                if p != -1 and (best_pos == -1 or p < best_pos):
                    best_pos = p
                    best_marker = m
            if best_pos != -1:
                if best_pos > 0:
                    self._emit_body(self._buf[:best_pos], events)
                self._buf = self._buf[best_pos + len(best_marker) :]
                self._handle_marker(best_marker, events)
                continue
            keep = self._partial_suffix_len(self._buf)
            emit_end = len(self._buf) - keep
            if emit_end > 0:
                self._emit_body(self._buf[:emit_end], events)
                self._buf = self._buf[emit_end:]
            break
        return events

    def finalize(self) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        if self._buf and not self.stopped:
            self._emit_body(self._buf, events)
            self._buf = ""
        if self._channel == "tool":
            self._flush_tool(events)
        return events


def _normalize_messages(raw_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize OpenAI-format messages for Qwen4ChatEncoder (ensures parsed dict tool arguments)."""
    out: List[Dict[str, Any]] = []
    for m in raw_messages:
        nm = dict(m)
        content = nm.get("content")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                    parts.append(str(p.get("text", "")))
            nm["content"] = "\n".join(parts)
        elif content is None:
            nm["content"] = ""
        if nm.get("role") == "assistant" and nm.get("tool_calls"):
            fixed_tcs = []
            for tc in nm["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {}
                    except Exception:
                        fn["arguments"] = {}
                elif args is None:
                    fn["arguments"] = {}
                tc_copy["function"] = fn
                fixed_tcs.append(tc_copy)
            nm["tool_calls"] = fixed_tcs
        out.append(nm)
    return out


# ---------------- Request & In-Flight Pipeline State ---------------- #

@dataclass
class InFlightStep:
    req: "ActiveRequest"
    step_id: int
    kind: str  # "prefill" | "decode" | "inject"
    tokens: List[int]
    t_send: float
    r0_pre_ms: float = 0.0
    r0_ple_ms: float = 0.0
    is_final_prefill: bool = False
    save_prefix: bool = False


@dataclass
class InFlightBatchStep:
    batch_id: int
    steps: List[InFlightStep]
    t_send: float
    is_verify: bool


@dataclass
class ActiveRequest:
    req_id: int
    prompt_tokens: List[int]
    max_tokens: int
    temperature: float
    draft_k: int
    min_cum_prob: float
    enable_prompt_lookup: bool
    wire_int8: bool
    prefill_chunk: int
    fast_verify: bool
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future
    stream_q: Optional[asyncio.Queue] = None
    parse_channels: bool = False
    stream_parser: Optional[Qwen4StreamParser] = None
    emitted_text_len: int = 0

    cache0: Optional[Any] = None
    mtp_cache: Optional[list] = None
    mtp_hist_offset: int = 0
    mtp_pending_hidden: Optional[mx.array] = None
    pending_tx0: Optional[Any] = None
    prev_verify_len: int = 0
    prev_keep_len: int = 0

    use_mtp: bool = False
    step_id: int = 0
    prefill_pos: int = 0
    prefill_inflight: int = 0
    prefill_done: bool = False
    t_start: float = 0.0
    t_prefill_end: float = 0.0
    t_dec0: float = 0.0

    generated: List[int] = field(default_factory=list)
    step_stats: List[Dict[str, float]] = field(default_factory=list)
    mtp_draft_ms_total: float = 0.0
    mtp_layer_ms_total: float = 0.0
    mtp_head_ms_total: float = 0.0
    total_drafted: int = 0
    total_accepted: int = 0
    prompt_lookup_hits: int = 0
    prompt_lookup_cooldown: int = 0
    last_draft_from_lookup: bool = False
    prompt_ngram_idx: Optional[Dict[Tuple[int, int, int, int], int]] = None
    rounds: int = 0

    busy: bool = False
    pending_anchor: Optional[int] = None
    pending_drafts: Optional[List[int]] = None
    pending_inject: Optional[List[int]] = None
    finished: bool = False
    cancelled: bool = False
    hit_eos: bool = False

    snap0: Optional[list] = None
    mtp_snap_offset: int = 0
    mtp_snap_pending_hidden: Optional[mx.array] = None
    cached_prefix_tokens: int = 0

    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    dry_multiplier: float = 0.0
    dry_base: float = 1.75
    dry_allowed_length: int = 3
    dry_penalty_last_n: int = 1024
    loop_breaker: bool = False
    max_thinking_tokens: int = 0
    loop_breaks: int = 0
    last_loop_break_pos: int = 0
    thinking_tokens: int = 0
    thinking_soft_nudged: bool = False
    thinking_force_closed: bool = False
    collect_logprobs: bool = False
    force_tokens: Optional[List[int]] = None
    token_logprobs: List[float] = field(default_factory=list)
    top1_tokens: List[int] = field(default_factory=list)
    top2_margins: List[float] = field(default_factory=list)
    token_emit_ts: List[float] = field(default_factory=list)


def load_qwen4_tokenizer(stage_dir: Path):
    """Load Qwen4Tokenizer directly from stage_dir without transformers' static check_imports
    (which falsely demands optional `xgrammar` from Qwen4Tokenizer.init_xgrammar)."""
    tok_py = stage_dir / "tokenization_qwen4.py"
    if tok_py.is_file():
        pkg_name = "_qwen4_stage_tok"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(stage_dir)]
            sys.modules[pkg_name] = pkg
        for mod_base in ("encoding_qwen4", "tokenization_qwen4"):
            mod_path = stage_dir / f"{mod_base}.py"
            if mod_path.is_file():
                full_name = f"{pkg_name}.{mod_base}"
                spec = importlib.util.spec_from_file_location(full_name, str(mod_path))
                mod = importlib.util.module_from_spec(spec)
                sys.modules[full_name] = mod
                assert spec is not None and spec.loader is not None
                spec.loader.exec_module(mod)
        tok_cls = sys.modules[f"{pkg_name}.tokenization_qwen4"].Qwen4Tokenizer
        return tok_cls.from_pretrained(str(stage_dir))
    return AutoTokenizer.from_pretrained(str(stage_dir), trust_remote_code=True)


class DistributedQwen4Coordinator:
    def __init__(
        self,
        stage_dir: Path,
        rank1_host: str,
        rank1_port: int,
        r3_listen_port: int = 19204,
        load_mtp: bool = True,
        max_concurrency: int = 3,
        max_ring_inflight: int = 8,
        max_active_tokens: int = 540672,
        default_min_cum_prob: float = 0.25,
        default_prompt_lookup: bool = True,
        draft_lm_head_bits: int = 0,
        kv_bits: int = 0,
        ple_interleaved: bool = False,
        ple_cache_rows: int = 65536,
        default_fast_verify: bool = False,
        micro_batch_max: int = 1,
        pipeline_slots: int = 4,
        adaptive_k0_at: int = 0,
        batch_draft_k: int = 0,
        compile_mlp: bool = False,
        moe_top_k: int = 0,
        moe_top_k_mid: int = 0,
    ) -> None:
        self.stage_dir = stage_dir
        self.rank1_host = rank1_host
        self.rank1_port = rank1_port
        self.load_mtp = load_mtp
        self.default_fast_verify = bool(default_fast_verify)
        self.micro_batch_max = max(1, min(8, int(micro_batch_max)))
        self.pipeline_slots = max(2, min(8, int(pipeline_slots)))
        self.adaptive_k0_at = max(0, int(adaptive_k0_at))
        self.batch_draft_k = max(0, min(4, int(batch_draft_k)))
        self.compile_mlp = bool(compile_mlp)
        self.moe_top_k = int(moe_top_k)
        self.moe_top_k_mid = int(moe_top_k_mid)
        self.draft_lm_head_bits = int(draft_lm_head_bits)
        self.kv_bits = int(kv_bits)
        self.ple_interleaved = bool(ple_interleaved)
        self.ple_cache_rows = int(ple_cache_rows)
        self.max_concurrency = max_concurrency
        self.max_ring_inflight = max_ring_inflight
        self.max_active_tokens = max_active_tokens
        self.default_min_cum_prob = default_min_cum_prob
        self.default_prompt_lookup = default_prompt_lookup

        # Qwen4 official + anti-loop defaults (all live-tunable via /config)
        self.default_temperature = 0.7
        self.default_top_p = 0.95
        self.default_top_k = 20
        self.default_min_p = 0.0
        self.default_dry_multiplier = 0.8
        self.default_dry_base = 1.75
        self.default_dry_allowed_length = 3
        self.default_dry_penalty_last_n = 1024
        self.default_loop_breaker = True
        self.default_max_thinking_tokens = 4096

        self._submit_q: queue.Queue = queue.Queue()
        self._r3_inbox: Dict[Tuple[int, int], Tuple[Any, float]] = {}
        self._r3_batch_inbox: Dict[int, Tuple[Any, float]] = {}
        self.wire_mode: str = "wht5"
        self.dynamic_k_tau: float = 0.0
        self.optimistic_mtp: bool = False
        self._opt_mtp_hits: int = 0
        self._opt_mtp_misses: int = 0
        self._dyn_k2_count: int = 0
        self._dyn_k1_count: int = 0
        self._rank_peak_rss_gb: Dict[str, float] = {}
        self._r1_ple_stats: Dict[str, Any] = {}
        self._batch_counter = 1
        self._pong_q: queue.Queue = queue.Queue()
        self._cond = threading.Condition()

        self._r1_sock: Optional[socket.socket] = None
        self._r1_ready = threading.Event()
        self._engine_ready = threading.Event()
        self._req_counter = 1
        self._active_count = 0
        self._active_tokens = 0
        self._ring_stalled = False
        self._prefix_cache: Dict[int, Dict[str, Any]] = {}
        self._max_cached_prefixes = 2
        self._max_cached_prefix_tokens = 49152
        self._breaker_cache: Dict[int, bool] = {}
        self._tap_lock = threading.Lock()
        self._tap_subs: List[Tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []

        self.tokenizer = load_qwen4_tokenizer(stage_dir)
        self.eos_ids: set[int] = self._extract_eos_ids(stage_dir)
        self._tid_think_open = int(self.tokenizer.convert_tokens_to_ids(_THINK_OPEN))
        self._tid_think_close = int(self.tokenizer.convert_tokens_to_ids(_THINK_CLOSE))

        self._loop_nudge_1: List[int] = list(
            self.tokenizer.encode(
                "\n\nWait — I am stalling and repeating myself. Let me rethink concisely and move directly to concrete action.\n\n",
                add_special_tokens=False,
            )
        )
        self._thinking_soft_nudge: List[int] = list(
            self.tokenizer.encode(
                "\n\nI have spent enough time deliberating. Let me finalize my plan concisely and act now.\n\n",
                add_special_tokens=False,
            )
        )
        self._thinking_force_close: List[int] = list(
            self.tokenizer.encode("\nI have thought enough; time to act now.\n", add_special_tokens=False)
        ) + [self._tid_think_close] + list(self.tokenizer.encode("\n", add_special_tokens=False))

        self.model: Optional[Qwen4StageModel] = None

        if rank1_host == "listen":
            self._start_r1_listener(rank1_port)
        self._start_r3_listener(r3_listen_port)

        self._engine_thread = threading.Thread(target=self._engine_main, daemon=True)
        self._engine_thread.start()
        self._engine_ready.wait()

    @staticmethod
    def _extract_eos_ids(stage_dir: Path) -> set[int]:
        ids: set[int] = {248044, 248046}
        for fn in ("generation_config.json", "config.json"):
            p = stage_dir / fn
            if p.is_file():
                d = json.loads(p.read_text())
                for src in (d, d.get("text_config") or {}):
                    eos = src.get("eos_token_id")
                    if isinstance(eos, list):
                        ids.update(int(x) for x in eos)
                    elif isinstance(eos, int):
                        ids.add(eos)
        return ids

    # ---------------- Network I/O ---------------- #

    def _start_r1_listener(self, port: int) -> None:
        def loop() -> None:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", port))
            srv.listen(16)
            print(f"[rank0] Listening (r1 reverse-dial) on 0.0.0.0:{port}", flush=True)
            while True:
                conn, addr = srv.accept()
                tune_socket(conn)
                if self._r1_sock is not None:
                    try:
                        self._r1_sock.close()
                    except Exception:
                        pass
                self._r1_sock = conn
                self._r1_ready.set()
                print(f"[rank0] Connected (r1 reverse-dial) from {addr}", flush=True)

        threading.Thread(target=loop, daemon=True).start()

    def _start_r3_listener(self, port: int) -> None:
        def loop() -> None:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", port))
            srv.listen(16)
            print(f"[rank0] Listening (r3 return) on 0.0.0.0:{port}", flush=True)
            while True:
                conn, addr = srv.accept()
                tune_socket(conn)
                print(f"[rank0] Connected (r3 return) from {addr}", flush=True)
                threading.Thread(target=self._r3_reader, args=(conn,), daemon=True).start()

        threading.Thread(target=loop, daemon=True).start()

    def _r3_reader(self, conn: socket.socket) -> None:
        try:
            while True:
                msg_type, _flags, req_id, step_id, _aux, payload = recv_msg(conn)
                t_recv = time.perf_counter()
                if msg_type == MSG_PONG:
                    self._pong_q.put((req_id, step_id, t_recv))
                    continue
                unpacked: Any = payload
                if msg_type == MSG_STEP_BATCH and payload:
                    unpacked = unpack_batch_payload_np(payload)
                elif msg_type == MSG_STEP and payload:
                    unpacked = unpack_tensors_np(payload)
                with self._cond:
                    if msg_type == MSG_STEP_BATCH:
                        self._r3_batch_inbox[step_id] = (unpacked, t_recv)
                    else:
                        self._r3_inbox[(req_id, step_id)] = (unpacked, t_recv)
                    self._cond.notify_all()
        except Exception as exc:
            print(f"[rank0] r3 reader closed: {exc}", flush=True)
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def _ensure_r1(self) -> socket.socket:
        if self.rank1_host == "listen":
            if self._r1_sock is None:
                if not self._r1_ready.wait(timeout=180.0):
                    raise TimeoutError("Timed out waiting for Rank 1 reverse-dial")
            return self._r1_sock
        if self._r1_sock is None:
            self._r1_sock = connect_with_retry(self.rank1_host, self.rank1_port, timeout=180.0)
            print(f"[rank0] Connected -> Rank 1 ({self.rank1_host}:{self.rank1_port})", flush=True)
        return self._r1_sock

    def _send_r1(
        self,
        msg_type: int,
        req_id: int = 0,
        step_id: int = 0,
        aux: int = 0,
        flags: int = 0,
        payload: bytes = b"",
    ) -> None:
        s = self._ensure_r1()
        send_msg(s, msg_type, req_id=req_id, step_id=step_id, aux=aux, flags=flags, payload=payload)

    def ping_ring(self, rounds: int = 3) -> List[float]:
        rtts = []
        for i in range(rounds):
            t0 = time.perf_counter()
            self._send_r1(MSG_PING, req_id=0, step_id=i, payload=b"ping")
            _rid, _sid, t1 = self._pong_q.get(timeout=15.0)
            rtts.append((t1 - t0) * 1000.0)
        return rtts

    def _reset_ring(self, req_id: int) -> None:
        try:
            self._send_r1(MSG_RESET, req_id=req_id, step_id=0, aux=0, flags=0, payload=b"")
        except Exception:
            pass

    def _restore_ring_prefix(self, old_req_id: int, new_req_id: int) -> None:
        self._send_r1(MSG_RESTORE_PREFIX, req_id=old_req_id, step_id=0, aux=new_req_id, flags=0, payload=b"")

    # ---------------- Tap / Stream Helpers ---------------- #

    def add_tap_subscriber(self, loop: asyncio.AbstractEventLoop, q: asyncio.Queue) -> None:
        with self._tap_lock:
            self._tap_subs.append((loop, q))

    def remove_tap_subscriber(self, q: asyncio.Queue) -> None:
        with self._tap_lock:
            self._tap_subs = [(lp, sub) for (lp, sub) in self._tap_subs if sub is not q]

    def _tap_emit(self, payload: Dict[str, Any]) -> None:
        with self._tap_lock:
            subs = list(self._tap_subs)
        if not subs:
            return
        for lp, q in subs:
            def _push(queue_ref=q, item=payload):
                try:
                    queue_ref.put_nowait(item)
                except asyncio.QueueFull:
                    pass
            try:
                lp.call_soon_threadsafe(_push)
            except Exception:
                pass

    def cancel_request(self, req: ActiveRequest) -> None:
        with self._cond:
            req.cancelled = True
            self._cond.notify_all()

    def _emit_stream_delta(self, req: ActiveRequest) -> None:
        if not req.generated:
            return
        if req.parse_channels and req.stream_parser is not None:
            full_raw = self.tokenizer.decode(req.generated, skip_special_tokens=False)
            if full_raw.endswith("\ufffd"):
                return
            if len(full_raw) > req.emitted_text_len:
                delta = full_raw[req.emitted_text_len :]
                req.emitted_text_len = len(full_raw)
                events = req.stream_parser.feed(delta)
                for ev in events:
                    if req.stream_q is not None:
                        req.loop.call_soon_threadsafe(req.stream_q.put_nowait, ev)
                    if "reasoning" in ev:
                        self._tap_emit({"type": "reasoning", "req_id": req.req_id, "text": ev["reasoning"], "tokens": len(req.generated)})
                    elif "content" in ev:
                        self._tap_emit({"type": "content", "req_id": req.req_id, "text": ev["content"], "tokens": len(req.generated)})
                    elif "tool_call" in ev:
                        self._tap_emit({"type": "tool_call", "req_id": req.req_id, "tool_call": ev["tool_call"]})
            return
        if req.stream_q is None and not self._tap_subs:
            return
        full_text = self.tokenizer.decode(req.generated, skip_special_tokens=True)
        if full_text.endswith("\ufffd"):
            return
        if len(full_text) > req.emitted_text_len:
            delta = full_text[req.emitted_text_len :]
            req.emitted_text_len = len(full_text)
            if req.stream_q is not None:
                req.loop.call_soon_threadsafe(req.stream_q.put_nowait, {"delta": delta})
            if self._tap_subs:
                self._tap_emit({"type": "content", "req_id": req.req_id, "text": delta, "tokens": len(req.generated)})

    def submit_generate(
        self,
        prompt_tokens: List[int],
        max_tokens: int = 4096,
        temperature: float = 0.0,
        draft_k: int = 4,
        min_cum_prob: Optional[float] = None,
        enable_prompt_lookup: Optional[bool] = None,
        wire_int8: bool = True,
        prefill_chunk: int = 128,
        fast_verify: Optional[bool] = None,
        stream_q: Optional[asyncio.Queue] = None,
        parse_channels: bool = False,
        start_in_thinking: bool = True,
        tools: Optional[List[Dict[str, Any]]] = None,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 3,
        dry_penalty_last_n: int = 1024,
        loop_breaker: bool = False,
        max_thinking_tokens: int = 0,
        collect_logprobs: bool = False,
        force_tokens: Optional[List[int]] = None,
    ) -> Tuple[ActiveRequest, asyncio.Future]:
        loop = asyncio.get_running_loop()
        fut = loop.create_future()
        eff_prob = self.default_min_cum_prob if min_cum_prob is None else float(min_cum_prob)
        eff_lookup = self.default_prompt_lookup if enable_prompt_lookup is None else bool(enable_prompt_lookup)
        eff_fast_verify = self.default_fast_verify if fast_verify is None else bool(fast_verify)
        with self._cond:
            req_id = self._req_counter
            self._req_counter += 1
            req = ActiveRequest(
                req_id=req_id,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                draft_k=draft_k,
                min_cum_prob=eff_prob,
                enable_prompt_lookup=eff_lookup,
                wire_int8=wire_int8,
                prefill_chunk=prefill_chunk,
                fast_verify=eff_fast_verify,
                loop=loop,
                future=fut,
                stream_q=stream_q,
                parse_channels=parse_channels,
                stream_parser=(
                    Qwen4StreamParser(start_in_thinking=start_in_thinking, tools=tools)
                    if parse_channels
                    else None
                ),
                top_p=float(top_p),
                top_k=int(top_k),
                min_p=float(min_p),
                repetition_penalty=float(repetition_penalty),
                presence_penalty=float(presence_penalty),
                frequency_penalty=float(frequency_penalty),
                dry_multiplier=float(dry_multiplier),
                dry_base=float(dry_base),
                dry_allowed_length=int(dry_allowed_length),
                dry_penalty_last_n=int(dry_penalty_last_n),
                loop_breaker=bool(loop_breaker),
                max_thinking_tokens=int(max_thinking_tokens),
                collect_logprobs=bool(collect_logprobs),
                force_tokens=list(force_tokens) if force_tokens is not None else None,
            )
            self._submit_q.put(req)
            self._cond.notify_all()
        if self._tap_subs:
            self._tap_emit({
                "type": "start",
                "req_id": req_id,
                "prompt_tokens": len(prompt_tokens),
                "max_tokens": max_tokens,
            })
        return req, fut

    # ---------------- Sampling, DRY & Thinking-Loop Breaker ---------------- #

    def _is_dry_breaker(self, tid: int) -> bool:
        hit = self._breaker_cache.get(tid)
        if hit is not None:
            return hit
        txt = self.tokenizer.decode([tid], skip_special_tokens=False)
        hit = any(ch in txt for ch in ("\n", ":", '"', "*"))
        self._breaker_cache[tid] = hit
        return hit

    def _compute_dry_penalties(
        self,
        history: List[int],
        multiplier: float,
        base: float,
        allowed_length: int,
        last_n: int,
    ) -> Dict[int, float]:
        if multiplier <= 0.0 or len(history) <= allowed_length:
            return {}
        tail = history[-last_n:] if last_n > 0 and len(history) > last_n else history
        m = len(tail)
        if m <= allowed_length:
            return {}
        last_tok = tail[-1]
        penalties: Dict[int, float] = {}

        if not self._is_dry_breaker(last_tok):
            best_std: Dict[int, int] = {}
            for i in range(m - 2, -1, -1):
                if tail[i] != last_tok:
                    continue
                mlen = 1
                while (
                    i - mlen >= 0
                    and tail[i - mlen] == tail[m - 1 - mlen]
                    and not self._is_dry_breaker(tail[m - 1 - mlen])
                ):
                    mlen += 1
                if mlen >= allowed_length:
                    nxt = tail[i + 1]
                    if mlen > best_std.get(nxt, 0):
                        best_std[nxt] = mlen
            for tok, mlen in best_std.items():
                penalties[tok] = min(50.0, multiplier * (base ** min(mlen - allowed_length, 20)))

        long_allowed = max(allowed_length + 5, 8)
        if m > long_allowed:
            best_long: Dict[int, int] = {}
            for i in range(m - 2, -1, -1):
                if tail[i] != last_tok:
                    continue
                mlen = 1
                while i - mlen >= 0 and tail[i - mlen] == tail[m - 1 - mlen]:
                    mlen += 1
                if mlen >= long_allowed:
                    nxt = tail[i + 1]
                    if mlen > best_long.get(nxt, 0):
                        best_long[nxt] = mlen
            for tok, mlen in best_long.items():
                pen = min(50.0, multiplier * (base ** min(mlen - long_allowed, 20)))
                if pen > penalties.get(tok, 0.0):
                    penalties[tok] = pen
        return penalties

    @staticmethod
    def _is_pure_greedy(req: ActiveRequest) -> bool:
        return (
            req.temperature <= 0.0
            and req.dry_multiplier <= 0.0
            and req.repetition_penalty == 1.0
            and req.presence_penalty == 0.0
            and req.frequency_penalty == 0.0
        )

    def _sample_1d(self, logits_1d: mx.array, req: ActiveRequest, history: List[int]) -> int:
        if self._is_pure_greedy(req):
            pred = mx.argmax(logits_1d, axis=-1)
            mx.eval(pred)
            return int(pred.item())

        row = logits_1d.astype(mx.float32)

        if history and (
            req.repetition_penalty != 1.0
            or req.presence_penalty != 0.0
            or req.frequency_penalty != 0.0
        ):
            win = history[-req.dry_penalty_last_n :] if req.dry_penalty_last_n > 0 else history
            counts = Counter(win)
            if counts:
                ids = mx.array(list(counts.keys()), dtype=mx.int32)
                vals = row[ids]
                if req.repetition_penalty != 1.0:
                    rp = float(req.repetition_penalty)
                    vals = mx.where(vals > 0.0, vals / rp, vals * rp)
                if req.presence_penalty != 0.0 or req.frequency_penalty != 0.0:
                    cnt_arr = mx.array(list(counts.values()), dtype=mx.float32)
                    vals = vals - float(req.presence_penalty) - float(req.frequency_penalty) * cnt_arr
                row[ids] = vals

        if req.dry_multiplier > 0.0 and history:
            dry_pen = self._compute_dry_penalties(
                history,
                req.dry_multiplier,
                req.dry_base,
                req.dry_allowed_length,
                req.dry_penalty_last_n,
            )
            if dry_pen:
                pen_ids = mx.array(list(dry_pen.keys()), dtype=mx.int32)
                pen_vals = mx.array(list(dry_pen.values()), dtype=mx.float32)
                row[pen_ids] = row[pen_ids] - pen_vals

        if req.temperature <= 0.0:
            pred = mx.argmax(row, axis=-1)
            mx.eval(pred)
            return int(pred.item())

        scaled = row / float(req.temperature)

        if req.top_k > 0 and req.top_k < int(scaled.shape[0]):
            k = int(req.top_k)
            top_idx = mx.argpartition(scaled, kth=-k)[-k:]
            top_vals = scaled[top_idx]
            if 0.0 < req.min_p < 1.0:
                thresh = mx.max(top_vals) + math.log(req.min_p)
                top_vals = mx.where(top_vals >= thresh, top_vals, mx.array(-1e9, dtype=mx.float32))
            if 0.0 < req.top_p < 1.0:
                probs = mx.softmax(top_vals, axis=-1)
                s_ord = mx.argsort(top_vals)
                s_probs = probs[s_ord]
                cum = mx.cumsum(s_probs, axis=-1)
                s_logits = top_vals[s_ord]
                masked = mx.where(cum > (1.0 - float(req.top_p)), s_logits, mx.array(-1e9, dtype=mx.float32))
                masked[-1] = s_logits[-1]
                pick = mx.random.categorical(masked)
                tok = top_idx[s_ord[pick]]
                mx.eval(tok)
                return int(tok.item())
            pick = mx.random.categorical(top_vals)
            tok = top_idx[pick]
            mx.eval(tok)
            return int(tok.item())

        if 0.0 < req.min_p < 1.0:
            thresh = mx.max(scaled) + math.log(req.min_p)
            scaled = mx.where(scaled >= thresh, scaled, mx.array(-1e9, dtype=mx.float32))

        if 0.0 < req.top_p < 1.0:
            probs = mx.softmax(scaled, axis=-1)
            s_idx = mx.argsort(scaled)
            s_probs = probs[s_idx]
            cum = mx.cumsum(s_probs, axis=-1)
            s_logits = scaled[s_idx]
            masked = mx.where(cum > (1.0 - float(req.top_p)), s_logits, mx.array(-1e9, dtype=mx.float32))
            masked[-1] = s_logits[-1]
            pick = mx.random.categorical(masked)
            tok = s_idx[pick]
            mx.eval(tok)
            return int(tok.item())

        pred = mx.random.categorical(scaled)
        mx.eval(pred)
        return int(pred.item())

    def _sample_verify_row(self, logits_2d: mx.array, req: ActiveRequest, drafts: List[int]) -> List[int]:
        if self._is_pure_greedy(req):
            preds = mx.argmax(logits_2d, axis=-1)
            mx.eval(preds)
            return [int(x) for x in preds.tolist()]
        out: List[int] = []
        hist = list(req.generated)
        for pos in range(int(logits_2d.shape[0])):
            out.append(self._sample_1d(logits_2d[pos], req, hist))
            if pos < len(drafts):
                hist.append(drafts[pos])
        return out

    def _detect_thinking_loop(self, req: ActiveRequest) -> Optional[str]:
        if not req.loop_breaker or not req.parse_channels or req.stream_parser is None:
            return None
        if req.stream_parser._channel != "thinking" or req.loop_breaks >= 3:
            return None
        gen = req.generated
        since_break = len(gen) - req.last_loop_break_pos
        if since_break < 96:
            return None
        tail = gen[-512:] if len(gen) > 512 else gen
        m = len(tail)
        for L in range(8, min(192, m // 2) + 1):
            if tail[m - L :] == tail[m - 2 * L : m - L]:
                return f"exact-cycle(L={L})"
        if m >= 48:
            counts: Dict[Tuple[int, ...], int] = {}
            for i in range(0, m - 11):
                ng = tuple(tail[i : i + 12])
                c = counts.get(ng, 0) + 1
                if c >= 3:
                    return "repeated-12gram(>=3x)"
                counts[ng] = c
        return None

    def _plan_thinking_intervention(self, req: ActiveRequest) -> Optional[Tuple[List[int], str, bool]]:
        if not req.parse_channels or req.stream_parser is None:
            return None
        if req.stream_parser._channel != "thinking":
            return None
        if req.max_thinking_tokens > 0:
            if req.thinking_tokens >= req.max_thinking_tokens and not req.thinking_force_closed:
                return (
                    self._thinking_force_close,
                    f"thinking-budget-close({req.thinking_tokens}tok)",
                    True,
                )
            soft_at = max(64, int(req.max_thinking_tokens * 0.7))
            if req.thinking_tokens >= soft_at and not req.thinking_soft_nudged and not req.thinking_force_closed:
                return (
                    self._thinking_soft_nudge,
                    f"thinking-budget-steer({req.thinking_tokens}tok)",
                    False,
                )
        reason = self._detect_thinking_loop(req)
        if reason is not None:
            if req.loop_breaks == 0:
                return (self._loop_nudge_1, reason, False)
            return (self._thinking_force_close, f"{reason}->force-close", True)
        return None

    # ---------------- Native Lightning MTP Drafting + Prompt Priming ---------------- #

    def _mtp_trim_to_hist(self, req: ActiveRequest) -> None:
        if not req.mtp_cache:
            return
        cur_off = int(req.mtp_cache[0].offset)
        extra = cur_off - req.mtp_hist_offset
        if extra > 0:
            for c in req.mtp_cache:
                c.trim(extra)

    def _mtp_prime_chunk(self, req: ActiveRequest, raw_hidden: mx.array, chunk_ids: List[int]) -> None:
        """Fold prefill chunk `(hidden[t], token[t+1])` pairs into the MTP QSA cache (skipping unused lm_head!)."""
        if not req.use_mtp or not req.mtp_cache:
            return
        c_len = len(chunk_ids)
        if req.mtp_pending_hidden is None:
            if c_len > 1:
                h_in = raw_hidden[:, :-1, :]
                tok_in = mx.array([chunk_ids[1:]], dtype=mx.int32)
                _logits, _hc = self.model.mtp_forward(
                    h_in, tok_in, req.mtp_cache, return_hidden=True, skip_head=True
                )
                req.mtp_hist_offset += c_len - 1
        else:
            if c_len == 1:
                h_in = req.mtp_pending_hidden
            else:
                h_in = mx.concatenate([req.mtp_pending_hidden, raw_hidden[:, :-1, :]], axis=1)
            tok_in = mx.array([chunk_ids], dtype=mx.int32)
            _logits, _hc = self.model.mtp_forward(
                h_in, tok_in, req.mtp_cache, return_hidden=True, skip_head=True
            )
            req.mtp_hist_offset += c_len
        req.mtp_pending_hidden = mx.contiguous(raw_hidden[:, -1:, :])
        mx.eval(req.mtp_pending_hidden)

    def _cpu_prompt_lookup(self, req: ActiveRequest, max_k: int = 3) -> Optional[List[int]]:
        """O(1) idle-CPU n-gram / suffix prompt lookup (works across full 128k prompts + recent generation)."""
        if not (req.enable_prompt_lookup and req.prompt_lookup_cooldown == 0):
            return None
        gen = req.generated
        pt = req.prompt_tokens
        tail_g = gen[-2048:] if len(gen) > 2048 else gen
        need_p = max(0, 2048 - len(tail_g))
        recent_hist = (pt[-need_p:] if need_p and pt else []) + tail_g
        if req.prompt_ngram_idx is not None and len(recent_hist) >= 4:
            key4 = (recent_hist[-4], recent_hist[-3], recent_hist[-2], recent_hist[-1])
            pos = req.prompt_ngram_idx.get(key4)
            if pos is not None and pos < len(pt):
                cand = pt[pos : pos + max_k]
                if cand:
                    return cand
        return prompt_lookup_draft(recent_hist, max_k=max_k)

    def _mtp_fold_and_draft(
        self,
        req: ActiveRequest,
        accepted_hidden: mx.array,
        accepted_next_tokens: List[int],
    ) -> List[int]:
        """Fold accepted `(hidden, next_token)` pairs into MTP cache, then chain K drafts (or prompt-lookup)."""
        td0 = time.perf_counter()
        self._mtp_trim_to_hist(req)
        tok_arr = mx.array([accepted_next_tokens], dtype=mx.int32)

        # Prompt-lookup hybrid: check BEFORE running lm_head so hits skip the head read completely!
        if req.enable_prompt_lookup and req.prompt_lookup_cooldown == 0:
            max_lk = max(3, min(req.draft_k, 6))
            lookup = self._cpu_prompt_lookup(req, max_k=max_lk)
            if lookup is not None:
                _l, _hc, ml_ms, mh_ms = self.model.mtp_forward(
                    accepted_hidden, tok_arr, req.mtp_cache, return_hidden=True, return_timing=True, skip_head=True
                )
                req.mtp_hist_offset += len(accepted_next_tokens)
                req.mtp_layer_ms_total += ml_ms
                req.mtp_head_ms_total += mh_ms
                req.mtp_draft_ms_total += (time.perf_counter() - td0) * 1000.0
                req.prompt_lookup_hits += 1
                req.last_draft_from_lookup = True
                return lookup
        if req.prompt_lookup_cooldown > 0:
            req.prompt_lookup_cooldown -= 1
        req.last_draft_from_lookup = False

        all_logits, hc_hidden = self.model.mtp_forward(
            accepted_hidden,
            tok_arr,
            req.mtp_cache,
            return_hidden=True,
            return_timing=False,
            last_only=True,
        )
        req.mtp_hist_offset += len(accepted_next_tokens)

        # Chain depth-K greedy drafts on the native Lightning MTP head.
        # When min_cum_prob == 0, keep the entire K-step chain lazy and fuse into ONE mx.eval!
        k = max(1, min(int(req.draft_k), 6))
        need_probs = req.min_cum_prob > 0.0
        selected = hc_hidden[:, -1:, :]
        logits = all_logits[:, -1:, :]
        if not need_probs:
            tok_arrs: List[mx.array] = []
            for idx in range(k):
                tok = mx.argmax(logits[0, -1, :], axis=-1).astype(mx.int32)
                tok_arrs.append(tok)
                if idx + 1 < k:
                    logits, selected = self.model.mtp_forward(
                        selected,
                        tok.reshape(1, 1),
                        req.mtp_cache,
                        return_hidden=True,
                        return_timing=False,
                        last_only=True,
                    )
            mx.eval(*tok_arrs)
            cand_toks = [int(t.item()) for t in tok_arrs]
            req.mtp_draft_ms_total += (time.perf_counter() - td0) * 1000.0
            return cand_toks

        cand_toks: List[int] = []
        cum_prob = 1.0
        for idx in range(k):
            last_l = logits[0, -1, :]
            tok = mx.argmax(last_l, axis=-1)
            prob = mx.max(mx.softmax(last_l.astype(mx.float32), axis=-1))
            mx.eval(tok, prob, selected)
            p_val = float(prob.item())
            t_val = int(tok.item())
            cum_prob *= p_val
            if idx == 0 or cum_prob >= req.min_cum_prob:
                cand_toks.append(t_val)
            else:
                break
            if idx + 1 < k and cum_prob >= req.min_cum_prob:
                logits, selected = self.model.mtp_forward(
                    selected,
                    mx.array([[cand_toks[-1]]], dtype=mx.int32),
                    req.mtp_cache,
                    return_hidden=True,
                    return_timing=False,
                    last_only=True,
                )
        req.mtp_draft_ms_total += (time.perf_counter() - td0) * 1000.0
        return cand_toks

    # ---------------- Dedicated Single-Thread MLX Engine ---------------- #

    def _engine_main(self) -> None:
        try:
            total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            cache_cap = 256 * 1024 * 1024 if total_ram <= 9 * (1024 ** 3) else 512 * 1024 * 1024
            mx.set_cache_limit(cache_cap)
            print(
                f"[rank0] MLX cache limit set to {cache_cap // (1024 * 1024)} MiB "
                f"(RAM={total_ram // (1024 ** 3)} GiB)",
                flush=True,
            )
        except Exception:
            pass

        t0 = time.perf_counter()
        print(f"[rank0] Loading Qwen4 Rank 0 weights from {self.stage_dir} ...", flush=True)
        self.model = Qwen4StageModel(
            0,
            self.stage_dir,
            draft_lm_head_bits=self.draft_lm_head_bits,
            kv_bits=self.kv_bits,
            ple_interleaved=self.ple_interleaved,
            ple_cache_rows=self.ple_cache_rows,
            compile_mlp=self.compile_mlp,
            moe_top_k=self.moe_top_k,
            moe_top_k_mid=self.moe_top_k_mid,
        )
        print(
            f"[rank0] Loaded Topology={self.model.topology} Prelude {self.model.prelude_ids} "
            f"+ Coda {self.model.coda_ids} + MTP (draft_head={self.draft_lm_head_bits}b, kv={self.kv_bits}b) "
            f"in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )

        # Warm up Prelude (if present), Coda, and MTP Metal kernels once before accepting requests
        tw0 = time.perf_counter()
        width = self.model.text.hc_count * self.model.text.hidden_size
        for seq_len in (1, 4):
            c0 = self.model.make_cache()
            toks = mx.zeros((1, seq_len), dtype=mx.int32)
            if self.model.has_prelude:
                h_pre, _ = self.model.forward_prelude(toks, c0, target_verify=(seq_len > 1))
            else:
                h_pre = mx.zeros((1, seq_len, width), dtype=mx.bfloat16)
            logits, raw_h, _, _ = self.model.forward_coda(h_pre, c0, target_verify=(seq_len > 1))
            if self.load_mtp:
                mc = self.model.make_mtp_cache()
                ml, mh = self.model.mtp_forward(raw_h, toks, mc, return_hidden=True)
                mx.eval(ml, mh)
                del mc, ml, mh
            del c0, toks, h_pre, logits, raw_h
        mx.clear_cache()
        print(f"[rank0] Metal warmup (L=1,4) complete in {time.perf_counter() - tw0:.2f}s", flush=True)

        self._engine_ready.set()
        self._engine_loop()

    def _send_step(
        self,
        req: ActiveRequest,
        token_ids: List[int],
        kind: str,
        is_verify: bool = False,
        is_final_prefill: bool = False,
        save_prefix: bool = False,
    ) -> InFlightStep:
        step_id = req.step_id
        req.step_id += 1
        req.busy = True

        # Commit previous speculative tx on Rank 0 is already done on Coda completion;
        # send prev_verify_len / prev_keep_len to Workers so they commit before running!
        aux = encode_commit_aux(req.prev_verify_len, req.prev_keep_len)
        req.prev_verify_len = 0
        req.prev_keep_len = 0

        use_fast_b1 = (not self.model.has_prelude) and is_verify and req.fast_verify and 2 <= len(token_ids) <= 8
        if is_verify and len(token_ids) > 1:
            req.pending_tx0 = self.model.begin_speculative(req.cache0, len(token_ids), batched=use_fast_b1)
        else:
            req.pending_tx0 = None

        t_pre0 = time.perf_counter()
        tok_arr = mx.array([token_ids], dtype=mx.int32)
        r0_ple_ms = 0.0
        if self.model.has_prelude:
            spec_now = is_verify and len(token_ids) > 1
            h_pre, r0_ple_ms = self.model.forward_prelude(
                tok_arr,
                req.cache0,
                target_verify=(spec_now and not req.fast_verify),
                speculative=spec_now,
                measure_ple=False,
            )
            qk = {"h"} if req.wire_int8 else set()
            payload = pack_tensors({"h": h_pre}, quant_keys=qk)
            r0_pre_ms = (time.perf_counter() - t_pre0) * 1000.0
            if kind == "prefill" and not is_final_prefill and req.prefill_pos < len(req.prompt_tokens):
                nxt_end = min(req.prefill_pos + req.prefill_chunk, len(req.prompt_tokens))
                nxt_ids = mx.array([req.prompt_tokens[req.prefill_pos : nxt_end]], dtype=mx.int32)
                self.model.prefetch_ple(nxt_ids, tok_arr)
        else:
            # Topology F: Rank 0 sends tiny int32 token IDs (~20 bytes) to Rank 1!
            send_map: Dict[str, mx.array] = {"tokens": tok_arr}
            if kind == "prefill" and not is_final_prefill and req.prefill_pos < len(req.prompt_tokens):
                nxt_end = min(req.prefill_pos + req.prefill_chunk, len(req.prompt_tokens))
                send_map["next_tokens"] = mx.array([req.prompt_tokens[req.prefill_pos : nxt_end]], dtype=mx.int32)
            payload = pack_tensors(send_map, quant_keys=set())
            r0_pre_ms = 0.0

        flags = (
            (FLAG_VERIFY if (is_verify and len(token_ids) > 1) else 0)
            | (wire_flag_for_mode(self.wire_mode) if req.wire_int8 else 0)
            | (FLAG_SAVE_PREFIX if save_prefix else 0)
            | (FLAG_FAST_VERIFY if req.fast_verify else 0)
        )
        t_send = time.perf_counter()
        self._send_r1(MSG_STEP, req_id=req.req_id, step_id=step_id, aux=aux, flags=flags, payload=payload)
        return InFlightStep(
            req=req,
            step_id=step_id,
            kind=kind,
            tokens=token_ids,
            t_send=t_send,
            r0_pre_ms=r0_pre_ms,
            r0_ple_ms=r0_ple_ms,
            is_final_prefill=is_final_prefill,
            save_prefix=save_prefix,
        )

    def _send_batch_step(
        self,
        entries: List[Tuple[ActiveRequest, List[int]]],
        is_verify: bool,
        wire_int8: bool,
        fast_verify: bool,
    ) -> InFlightBatchStep:
        batch_id = self._batch_counter
        self._batch_counter += 1
        items: List[Tuple[int, int, int]] = []
        steps: List[InFlightStep] = []
        tok_rows: List[List[int]] = []
        t_send = time.perf_counter()
        for req, token_ids in entries:
            sid = req.step_id
            req.step_id += 1
            req.busy = True
            aux = encode_commit_aux(req.prev_verify_len, req.prev_keep_len)
            req.prev_verify_len = 0
            req.prev_keep_len = 0
            if is_verify and len(token_ids) > 1:
                req.pending_tx0 = self.model.begin_speculative(req.cache0, len(token_ids), batched=True)
            else:
                req.pending_tx0 = None
            items.append((req.req_id, sid, aux))
            tok_rows.append(token_ids)
            steps.append(InFlightStep(req=req, step_id=sid, kind="decode", tokens=token_ids, t_send=t_send))
        payload = pack_tokens_batch_np(items, tok_rows)
        flags = (
            (FLAG_VERIFY if is_verify else 0)
            | (wire_flag_for_mode(self.wire_mode) if wire_int8 else 0)
            | (FLAG_FAST_VERIFY if fast_verify else 0)
        )
        t_send = time.perf_counter()
        for st in steps:
            st.t_send = t_send
        self._send_r1(MSG_STEP_BATCH, req_id=0, step_id=batch_id, aux=len(steps), flags=flags, payload=payload)
        return InFlightBatchStep(batch_id=batch_id, steps=steps, t_send=t_send, is_verify=is_verify)

    def _engine_loop(self) -> None:
        waiting_reqs: deque[ActiveRequest] = deque()
        active_reqs: Dict[int, ActiveRequest] = {}
        in_flight: List[InFlightStep] = []
        in_flight_batches: List[InFlightBatchStep] = []
        pending_stream_emits: List[ActiveRequest] = []
        last_ring_activity: float = time.perf_counter()

        while True:
            while True:
                try:
                    waiting_reqs.append(self._submit_q.get_nowait())
                except queue.Empty:
                    break

            # Admit waiting requests up to max_concurrency & max_active_tokens
            while waiting_reqs and len(active_reqs) < self.max_concurrency:
                nxt = waiting_reqs[0]
                if nxt.cancelled:
                    waiting_reqs.popleft()
                    if not nxt.future.done():
                        nxt.loop.call_soon_threadsafe(nxt.future.cancel)
                    continue
                active_toks = sum(len(r.prompt_tokens) + len(r.generated) for r in active_reqs.values())
                need_toks = len(nxt.prompt_tokens) + min(nxt.max_tokens, 2048)
                if active_reqs and (active_toks + need_toks > self.max_active_tokens):
                    break
                req = waiting_reqs.popleft()
                if req.force_tokens is not None:
                    req.use_mtp = False
                elif (
                    self.adaptive_k0_at > 0
                    and (len(active_reqs) + 1 + len(waiting_reqs)) >= self.adaptive_k0_at
                ):
                    if self.batch_draft_k > 0 and self.load_mtp and req.draft_k > 0:
                        req.draft_k = min(req.draft_k, self.batch_draft_k)
                        req.use_mtp = True
                    else:
                        req.use_mtp = False
                else:
                    req.use_mtp = self.load_mtp and req.draft_k > 0
                req.t_start = time.perf_counter()

                # Exact longest-prefix cache hit check
                matched_rid = None
                matched_len = 0
                if req.parse_channels and self._prefix_cache:
                    for cid, entry in list(self._prefix_cache.items()):
                        c_toks = entry["prompt_tokens"]
                        clen = len(c_toks)
                        if clen < len(req.prompt_tokens) and clen > matched_len and req.prompt_tokens[:clen] == c_toks:
                            matched_rid = cid
                            matched_len = clen

                if matched_rid is not None:
                    entry = self._prefix_cache.pop(matched_rid)
                    try:
                        req.cache0 = self.model.restore_prefix(entry["cache0"], entry["snap0"])
                        if req.use_mtp and entry.get("mtp_cache") is not None:
                            mc = entry["mtp_cache"]
                            saved_off = int(entry["mtp_snap_offset"])
                            delta = int(mc[0].offset) - saved_off
                            if delta > 0:
                                for c in mc:
                                    c.trim(delta)
                            req.mtp_cache = mc
                            req.mtp_hist_offset = saved_off
                            req.mtp_pending_hidden = entry.get("mtp_snap_pending_hidden")
                        elif req.use_mtp:
                            req.mtp_cache = self.model.make_mtp_cache()
                        self._restore_ring_prefix(matched_rid, req.req_id)
                        req.prefill_pos = matched_len
                        req.cached_prefix_tokens = matched_len
                        mx.clear_cache()
                        print(
                            f"[rank0] PREFIX HIT req={req.req_id} <- req={matched_rid}: "
                            f"reused {matched_len}/{len(req.prompt_tokens)} tok (new={len(req.prompt_tokens) - matched_len})",
                            flush=True,
                        )
                        self._tap_emit({
                            "type": "prefix_hit",
                            "req_id": req.req_id,
                            "cached_tokens": matched_len,
                            "new_tokens": len(req.prompt_tokens) - matched_len,
                        })
                    except Exception as exc:
                        print(f"[rank0] Prefix restore failed ({exc}); cold prefill", flush=True)
                        self._reset_ring(matched_rid)
                        req.cache0 = self.model.make_cache()
                        if req.use_mtp:
                            req.mtp_cache = self.model.make_mtp_cache()
                else:
                    req.cache0 = self.model.make_cache()
                    if req.use_mtp:
                        req.mtp_cache = self.model.make_mtp_cache()

                # Evict oldest cached prefixes if total memory would exceed budget
                while self._prefix_cache and (
                    active_toks + need_toks + sum(e["tokens"] for e in self._prefix_cache.values())
                    > self.max_active_tokens
                ):
                    ev_rid = next(iter(self._prefix_cache))
                    self._prefix_cache.pop(ev_rid)
                    self._reset_ring(ev_rid)

                active_reqs[req.req_id] = req

            self._active_count = len(active_reqs)
            self._active_tokens = sum(len(r.prompt_tokens) + len(r.generated) for r in active_reqs.values())

            # Clean up idle cancelled requests
            for rid in list(active_reqs.keys()):
                req = active_reqs[rid]
                if req.cancelled and not req.busy:
                    self._cleanup_cancelled(req)
                    active_reqs.pop(rid, None)

            # Dispatch ready steps into the 4-Air ring
            dispatched_any = False
            was_ring_empty = (len(in_flight) + len(in_flight_batches)) == 0

            prefill_cap = min(self.max_ring_inflight, self.pipeline_slots)
            prefill_inflight_total = sum(1 for st in in_flight if st.kind == "prefill")
            for rid in list(active_reqs.keys()):
                if len(in_flight) >= self.max_ring_inflight or prefill_inflight_total >= prefill_cap:
                    break
                req = active_reqs[rid]
                if req.finished or req.cancelled or req.prefill_done:
                    continue
                if req.prefill_pos >= len(req.prompt_tokens):
                    continue
                if req.prefill_inflight >= prefill_cap:
                    continue
                end = min(req.prefill_pos + req.prefill_chunk, len(req.prompt_tokens))
                chunk_ids = req.prompt_tokens[req.prefill_pos : end]
                req.prefill_pos = end
                if self._tap_subs and len(req.prompt_tokens) >= 256:
                    self._tap_emit({"type": "prefill", "req_id": req.req_id, "done": req.prefill_pos, "total": len(req.prompt_tokens)})
                is_final = end == len(req.prompt_tokens)
                step = self._send_step(
                    req,
                    chunk_ids,
                    kind="prefill",
                    is_verify=False,
                    is_final_prefill=is_final,
                    save_prefix=(is_final and req.parse_channels),
                )
                req.prefill_inflight += 1
                prefill_inflight_total += 1
                in_flight.append(step)
                dispatched_any = True
                active_reqs[rid] = active_reqs.pop(rid)

            # Dispatch heterogeneous micro-batches (B >= 2) when --micro-batch-max > 1 on Topology F.
            # Pipeline-aware sizing: spread active requests across all 4 stages first (target_b = ceil(N/4)),
            # e.g. conc=8 -> 4x B=2 (not 2x B=4), conc=12 -> 4x B=3, conc=16 -> 4x B=4.
            # When all 4 stages are already saturated (cur_inflight >= 4), hold undersized groups briefly so
            # staggered requests self-coalesce into full target_b micro-batches (deadlock-free since cur_inflight >= 4).
            held_for_coalesce: set[int] = set()
            if self.micro_batch_max > 1 and not self.model.has_prelude:
                groups: Dict[Tuple[int, bool, bool, bool], List[Tuple[ActiveRequest, List[int]]]] = {}
                group_totals: Dict[Tuple[int, bool, bool, bool], int] = {}
                for r in active_reqs.values():
                    if not r.prefill_done or r.finished or r.cancelled or r.pending_inject is not None:
                        continue
                    est_len = (1 + len(r.pending_drafts or [])) if r.pending_anchor is not None else (
                        (1 + max(1, int(r.draft_k))) if r.use_mtp else 1
                    )
                    est_v = r.use_mtp and est_len > 1
                    gk = (est_len, est_v, r.wire_int8, r.fast_verify)
                    group_totals[gk] = group_totals.get(gk, 0) + 1
                for rid in list(active_reqs.keys()):
                    req = active_reqs[rid]
                    if (
                        not req.prefill_done
                        or req.finished
                        or req.cancelled
                        or req.busy
                        or req.pending_anchor is None
                        or req.pending_inject is not None
                    ):
                        continue
                    toks = [req.pending_anchor] + (req.pending_drafts or [])
                    is_v = req.use_mtp and len(toks) > 1
                    gkey = (len(toks), is_v, req.wire_int8, req.fast_verify)
                    groups.setdefault(gkey, []).append((req, toks))
                for gkey, members in groups.items():
                    seq_len, is_v, w_i8, fv = gkey
                    total_in_grp = max(len(members), group_totals.get(gkey, len(members)))
                    target_b = max(1, min(self.micro_batch_max, math.ceil(total_in_grp / self.pipeline_slots)))
                    if target_b < 2:
                        continue
                    while members and (len(in_flight) + len(in_flight_batches)) < self.max_ring_inflight:
                        cur_inf = len(in_flight) + len(in_flight_batches)
                        if len(members) >= target_b:
                            chunk = members[:target_b]
                            members = members[target_b:]
                        elif len(members) >= 2 and cur_inf < self.pipeline_slots:
                            chunk = members
                            members = []
                        else:
                            if cur_inf >= self.pipeline_slots:
                                for r_hold, _ in members:
                                    held_for_coalesce.add(r_hold.req_id)
                            break
                        for req, _ in chunk:
                            req.pending_anchor = None
                            req.pending_drafts = None
                            active_reqs[req.req_id] = active_reqs.pop(req.req_id)
                        bstep = self._send_batch_step(chunk, is_verify=is_v, wire_int8=w_i8, fast_verify=fv)
                        in_flight_batches.append(bstep)
                        dispatched_any = True

            for rid in list(active_reqs.keys()):
                if (len(in_flight) + len(in_flight_batches)) >= self.max_ring_inflight:
                    break
                if rid in held_for_coalesce:
                    continue
                req = active_reqs[rid]
                if not req.prefill_done or req.finished or req.cancelled or req.busy or req.pending_anchor is None:
                    continue
                if req.pending_inject is not None:
                    toks = [req.pending_anchor] + req.pending_inject
                    req.pending_anchor = None
                    req.pending_drafts = None
                    req.pending_inject = None
                    step = self._send_step(req, toks, kind="inject", is_verify=False)
                else:
                    toks = [req.pending_anchor] + (req.pending_drafts or [])
                    req.pending_anchor = None
                    req.pending_drafts = None
                    step = self._send_step(req, toks, kind="decode", is_verify=(req.use_mtp and len(toks) > 1))
                in_flight.append(step)
                dispatched_any = True
                active_reqs[rid] = active_reqs.pop(rid)

            if was_ring_empty and dispatched_any:
                last_ring_activity = time.perf_counter()

            if pending_stream_emits:
                for s_req in pending_stream_emits:
                    self._emit_stream_delta(s_req)
                pending_stream_emits.clear()

            # Check inbox for completed ring steps (enforce strict per-request FIFO order)
            ready_item = None
            ready_batch = None
            with self._cond:
                for bidx, bstep in enumerate(in_flight_batches):
                    if bstep.batch_id in self._r3_batch_inbox:
                        r3_p, t_r3 = self._r3_batch_inbox.pop(bstep.batch_id)
                        del in_flight_batches[bidx]
                        ready_batch = (bstep, r3_p, t_r3)
                        break
                if ready_batch is None:
                    seen_rids: set[int] = set()
                    for idx, step in enumerate(in_flight):
                        rid = step.req.req_id
                        if rid in seen_rids:
                            continue
                        seen_rids.add(rid)
                        key = (rid, step.step_id)
                        if key in self._r3_inbox:
                            r3_p, t_r3 = self._r3_inbox.pop(key)
                            del in_flight[idx]
                            ready_item = (step, r3_p, t_r3)
                            break
                if ready_item is None and ready_batch is None and not dispatched_any and self._submit_q.empty():
                    self._cond.wait(timeout=0.05)

            if ready_batch is not None:
                last_ring_activity = time.perf_counter()
                self._ring_stalled = False
                bstep, r3_p, _t_r3 = ready_batch
                for st in bstep.steps:
                    st.req.busy = False
                try:
                    deferred = self._handle_completed_batch(bstep, r3_p, t_r3=_t_r3)
                    if deferred:
                        pending_stream_emits.extend(deferred)
                except Exception as exc:
                    import traceback
                    traceback.print_exc()
                    for st in bstep.steps:
                        self._fail_request(st.req, exc)
                        active_reqs.pop(st.req.req_id, None)
                    continue
                for st in bstep.steps:
                    req = st.req
                    if req.cancelled and not req.busy:
                        active_reqs.pop(req.req_id, None)
                        self._cleanup_cancelled(req)
                    elif req.finished and not req.busy:
                        active_reqs.pop(req.req_id, None)
                        self._finish_request(req)
                self._active_count = len(active_reqs)
                self._active_tokens = sum(len(r.prompt_tokens) + len(r.generated) for r in active_reqs.values())
                continue

            if ready_item is None:
                now = time.perf_counter()
                ring_silent_s = now - last_ring_activity
                stalled = [st for st in in_flight if ring_silent_s > 120.0 and (now - st.t_send) > 120.0]
                stalled_b = [bs for bs in in_flight_batches if ring_silent_s > 120.0 and (now - bs.t_send) > 120.0]
                if stalled or stalled_b:
                    self._ring_stalled = True
                    for sb in stalled:
                        in_flight.remove(sb)
                        err = RuntimeError("Ring stalled (>120s without rank reply)")
                        print(f"[rank0] ERROR: {err} (req={sb.req.req_id}, kind={sb.kind})", flush=True)
                        sb.req.busy = False
                        self._fail_request(sb.req, err)
                        active_reqs.pop(sb.req.req_id, None)
                    for bs in stalled_b:
                        in_flight_batches.remove(bs)
                        err = RuntimeError("Ring batch stalled (>120s without rank reply)")
                        for sb in bs.steps:
                            sb.req.busy = False
                            self._fail_request(sb.req, err)
                            active_reqs.pop(sb.req.req_id, None)
                    self._active_count = len(active_reqs)
                    self._active_tokens = sum(len(r.prompt_tokens) + len(r.generated) for r in active_reqs.values())
                continue

            last_ring_activity = time.perf_counter()
            self._ring_stalled = False
            step, r3_p, _t_r3 = ready_item
            req = step.req
            if step.kind == "prefill":
                req.prefill_inflight = max(0, req.prefill_inflight - 1)
                if req.prefill_inflight == 0:
                    req.busy = False
            else:
                req.busy = False

            if req.cache0 is None or req.cancelled or req.finished:
                continue

            try:
                self._handle_completed_step(step, r3_p)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self._fail_request(req, exc)
                active_reqs.pop(req.req_id, None)
                continue

            if req.cancelled and not req.busy:
                active_reqs.pop(req.req_id, None)
                self._active_count = len(active_reqs)
                self._active_tokens = sum(len(x.prompt_tokens) + len(x.generated) for x in active_reqs.values())
                self._cleanup_cancelled(req)
            elif req.finished and not req.busy:
                active_reqs.pop(req.req_id, None)
                self._active_count = len(active_reqs)
                self._active_tokens = sum(len(x.prompt_tokens) + len(x.generated) for x in active_reqs.values())
                self._finish_request(req)

            self._active_count = len(active_reqs)
            self._active_tokens = sum(len(r.prompt_tokens) + len(r.generated) for r in active_reqs.values())
            if not active_reqs and not in_flight and not waiting_reqs:
                mx.clear_cache()

    @staticmethod
    def _record_step_logprob(req: ActiveRequest, logits_1d: mx.array, chosen_tok: int) -> int:
        """Record exact float32 log P(target | ctx) & top1 token ID; returns forced token if teacher-forcing."""
        if not req.collect_logprobs and req.force_tokens is None:
            return chosen_tok
        pos = len(req.generated)
        target = req.force_tokens[pos] if (req.force_tokens is not None and pos < len(req.force_tokens)) else chosen_tok
        if req.collect_logprobs:
            row = logits_1d.astype(mx.float32)
            lse = mx.logsumexp(row, axis=-1)
            lp = row[target] - lse
            top2_idx = mx.argpartition(row, kth=-2, axis=-1)[-2:]
            top2_vals = row[top2_idx]
            mx.eval(lp, top2_idx, top2_vals)
            v0, v1 = float(top2_vals[0].item()), float(top2_vals[1].item())
            i0, i1 = int(top2_idx[0].item()), int(top2_idx[1].item())
            top1_id = i1 if v1 >= v0 else i0
            margin = abs(v1 - v0)
            req.token_logprobs.append(round(float(lp.item()), 6))
            req.top1_tokens.append(top1_id)
            req.top2_margins.append(round(margin, 6))
        return int(target)

    def _handle_completed_batch(
        self, bstep: InFlightBatchStep, r3_payload: Any, t_r3: float = 0.0
    ) -> List[ActiveRequest]:
        deferred_emits: List[ActiveRequest] = []
        t_enter = time.perf_counter()
        r0_q_ms = max(0.0, (t_enter - t_r3) * 1000.0) if t_r3 > 0.0 else 0.0
        if isinstance(r3_payload, tuple):
            _items, np_tensors, meta = r3_payload
            tensors = materialize_tensors_mx(np_tensors)
        else:
            _items, tensors, meta = unpack_batch_payload(r3_payload)
        h_in = tensors["h"]
        B = len(bstep.steps)
        t_c0 = time.perf_counter()
        all_greedy = all(self._is_pure_greedy(st.req) and not st.req.collect_logprobs for st in bstep.steps)
        can_opt_mtp = (
            self.optimistic_mtp
            and all_greedy
            and bstep.is_verify
            and len(bstep.steps) >= 2
            and not (self.adaptive_k0_at > 0 and self._active_count >= self.adaptive_k0_at and self.batch_draft_k == 0)
            and all(
                len(st.tokens) == 2
                and st.req.use_mtp
                and bool(st.req.mtp_cache)
                and st.req.min_cum_prob <= 0.0
                and (min(st.req.draft_k, self.batch_draft_k) if (self.adaptive_k0_at > 0 and self._active_count >= self.adaptive_k0_at and self.batch_draft_k > 0) else st.req.draft_k) == 1
                and self._plan_thinking_intervention(st.req) is None
                for st in bstep.steps
            )
        )
        logits_b, raw_hidden_b = self.model.forward_coda_batch(
            h_in,
            [st.req.cache0 for st in bstep.steps],
            speculative=bstep.is_verify,
            eval_output=not all_greedy,
        )
        preds_b_list: Optional[List[List[int]]] = None
        opt_tok1: Any = None
        opt_p1: Any = None
        opt_sel: Any = None
        opt_mcs: Optional[List[Any]] = None
        if all_greedy:
            preds_arr = mx.argmax(logits_b, axis=-1)
            if can_opt_mtp:
                for st in bstep.steps:
                    self._mtp_trim_to_hist(st.req)
                opt_mcs = [st.req.mtp_cache for st in bstep.steps]
                draft0_arr = mx.array([st.tokens[1] for st in bstep.steps], dtype=mx.int32)
                opt_toks = mx.stack([draft0_arr, preds_arr[:, 1].astype(mx.int32)], axis=1)
                opt_logits, opt_sel = self.model.forward_mtp_batch(raw_hidden_b, opt_toks, opt_mcs, skip_head=False)
                opt_l1 = opt_logits[:, -1, :]
                opt_tok1 = mx.argmax(opt_l1, axis=-1).astype(mx.int32)
                if self.dynamic_k_tau > 0.0:
                    opt_p1 = mx.max(mx.softmax(opt_l1.astype(mx.float32), axis=-1), axis=-1)
                    mx.eval(preds_arr, raw_hidden_b, opt_tok1, opt_p1, opt_sel)
                else:
                    mx.eval(preds_arr, raw_hidden_b, opt_tok1)
            else:
                mx.eval(preds_arr, raw_hidden_b)
            preds_b_list = [[int(x) for x in row] for row in preds_arr.tolist()]
        r0_coda_ms = (time.perf_counter() - t_c0) * 1000.0
        total_ms = (time.perf_counter() - bstep.t_send) * 1000.0
        r1_ms = meta.get("r1_gpu_ms", 0.0)
        r2_ms = meta.get("r2_gpu_ms", 0.0)
        r3_ms = meta.get("r3_gpu_ms", 0.0)
        self._rank_peak_rss_gb["r0"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 3), 3)
        for rk in ("r1", "r2", "r3"):
            v = meta.get(f"{rk}_peak_rss_gb")
            if v is not None:
                self._rank_peak_rss_gb[rk] = round(max(self._rank_peak_rss_gb.get(rk, 0.0), float(v)), 3)
        if "ple_hits" in meta:
            self._r1_ple_stats = {
                "hits": int(meta["ple_hits"]),
                "misses": int(meta["ple_misses"]),
                "hit_rate": round(float(meta.get("ple_hit_rate", 0.0)), 4),
            }
        gpu_sum = r0_coda_ms + r1_ms + r2_ms + r3_ms
        base_st = {
            "total_ms": total_ms,
            "r0_pre_ms": 0.0,
            "r0_coda_layers_ms": r0_coda_ms,
            "r0_lm_head_ms": 0.0,
            "r0_gpu_ms": r0_coda_ms,
            "r1_gpu_ms": r1_ms,
            "r2_gpu_ms": r2_ms,
            "r3_gpu_ms": r3_ms,
            "r0_q_ms": r0_q_ms,
            "r1_q_ms": meta.get("r1_q_ms", 0.0),
            "r2_q_ms": meta.get("r2_q_ms", 0.0),
            "r3_q_ms": meta.get("r3_q_ms", 0.0),
            "ple_ms": meta.get("ple_ms", 0.0),
            "gpu_sum_ms": gpu_sum,
            "net_ms": max(0.0, total_ms - gpu_sum),
            "wire_ms": max(0.0, total_ms - gpu_sum - r0_q_ms - meta.get("r1_q_ms", 0.0) - meta.get("r2_q_ms", 0.0) - meta.get("r3_q_ms", 0.0)),
        }
        self._r0_q_sum = getattr(self, "_r0_q_sum", 0.0) + r0_q_ms
        self._wire_sum = getattr(self, "_wire_sum", 0.0) + base_st["wire_ms"]
        self._batch_cnt = getattr(self, "_batch_cnt", 0) + 1
        if self._batch_cnt % 100 == 0:
            print(
                f"[rank0] batch#{self._batch_cnt}: r0_q={self._r0_q_sum/100:.1f}ms "
                f"pure_wire={self._wire_sum/100:.1f}ms total_net={base_st['net_ms']:.1f}ms",
                flush=True,
            )
            self._r0_q_sum = 0.0
            self._wire_sum = 0.0

        batch_mtp_ready: List[Tuple[ActiveRequest, int, mx.array, List[int]]] = []
        for b, step in enumerate(bstep.steps):
            req = step.req
            req.rounds += 1
            req.step_stats.append(dict(base_st))
            drafts = step.tokens[1:]
            k_cur = len(drafts)
            rh = raw_hidden_b[b : b + 1]
            if not req.use_mtp or k_cur == 0:
                raw_nxt = (
                    preds_b_list[b][-1]
                    if preds_b_list is not None
                    else self._sample_1d(logits_b[b, -1, :], req, req.generated)
                )
                nxt = self._record_step_logprob(req, logits_b[b, -1, :], raw_nxt)
                req.generated.append(nxt)
                req.token_emit_ts.append(time.perf_counter())
                if not req.parse_channels and (req.stream_q is not None or self._tap_subs):
                    deferred_emits.append(req)
                else:
                    self._emit_stream_delta(req)
                if req.stream_parser is not None and req.stream_parser._channel == "thinking":
                    req.thinking_tokens += 1
                force_done = req.force_tokens is not None and len(req.generated) >= len(req.force_tokens)
                if (req.force_tokens is None and nxt in self.eos_ids) or len(req.generated) >= req.max_tokens or force_done:
                    req.hit_eos = req.force_tokens is None and (nxt in self.eos_ids)
                    req.finished = True
                    continue
                self._maybe_schedule_intervention_or_continue(req, nxt, rh[:, -1:, :], [nxt])
                continue

            preds = (
                preds_b_list[b]
                if preds_b_list is not None
                else self._sample_verify_row(logits_b[b], req, drafts)
            )
            accepted = 0
            for i in range(k_cur):
                if preds[i] == drafts[i]:
                    accepted += 1
                else:
                    break
            bonus_tok = preds[accepted]
            new_tokens = drafts[:accepted] + [bonus_tok]
            req.total_drafted += k_cur
            req.total_accepted += accepted
            keep_now = accepted + 1
            block_size = len(step.tokens)
            self.model.commit_speculative(req.cache0, req.pending_tx0, keep_now, block_size)
            req.pending_tx0 = None
            req.prev_verify_len = block_size
            req.prev_keep_len = keep_now

            stopped = False
            added = 0
            now_ts = time.perf_counter()
            for ti, t in enumerate(new_tokens):
                if req.collect_logprobs:
                    self._record_step_logprob(req, logits_b[b, ti, :], t)
                req.generated.append(t)
                req.token_emit_ts.append(now_ts)
                added += 1
                if t in self.eos_ids or len(req.generated) >= req.max_tokens:
                    if t in self.eos_ids:
                        req.hit_eos = True
                    stopped = True
                    break
            if not (req.parse_channels and req.thinking_budget > 0) and (req.stream_q is not None or self._tap_subs):
                deferred_emits.append(req)
            else:
                self._emit_stream_delta(req)
            if req.stream_parser is not None and req.stream_parser._channel == "thinking":
                req.thinking_tokens += added
            if stopped:
                req.finished = True
                continue
            if (
                req.use_mtp
                and req.mtp_cache
                and req.min_cum_prob <= 0.0
                and self._plan_thinking_intervention(req) is None
                and not (self.adaptive_k0_at > 0 and self._active_count >= self.adaptive_k0_at and self.batch_draft_k == 0)
            ):
                if self.adaptive_k0_at > 0 and self._active_count >= self.adaptive_k0_at and self.batch_draft_k > 0:
                    req.draft_k = min(req.draft_k, self.batch_draft_k)
                batch_mtp_ready.append((req, bonus_tok, rh[:, :keep_now, :], new_tokens))
            else:
                self._maybe_schedule_intervention_or_continue(req, bonus_tok, rh[:, :keep_now, :], new_tokens)

        if can_opt_mtp and len(batch_mtp_ready) == len(bstep.steps) and all(len(t) == 2 for *_, t in batch_mtp_ready):
            self._opt_mtp_hits += 1
            tok1_list = [int(x) for x in opt_tok1.tolist()]
            tok2_list: Optional[List[int]] = None
            if self.dynamic_k_tau > 0.0 and opt_p1 is not None and opt_mcs is not None:
                p1_list = [float(x) for x in opt_p1.tolist()]
                if min(p1_list) >= self.dynamic_k_tau:
                    self._dyn_k2_count += 1
                    td2 = time.perf_counter()
                    l2, _ = self.model.forward_mtp_batch(
                        opt_sel[:, -1:, :], opt_tok1.reshape(len(bstep.steps), 1), opt_mcs, skip_head=False
                    )
                    t2 = mx.argmax(l2[:, -1, :], axis=-1).astype(mx.int32)
                    mx.eval(t2)
                    tok2_list = [int(x) for x in t2.tolist()]
                    dt2 = (time.perf_counter() - td2) * 1000.0
                    for req, *_ in batch_mtp_ready:
                        req.mtp_draft_ms_total += dt2
                else:
                    self._dyn_k1_count += 1
            for b, (req, bt, _, _) in enumerate(batch_mtp_ready):
                req.mtp_hist_offset += 2
                req.last_draft_from_lookup = False
                req.pending_anchor = bt
                req.pending_drafts = [tok1_list[b], tok2_list[b]] if tok2_list is not None else [tok1_list[b]]
        else:
            if can_opt_mtp:
                self._opt_mtp_misses += 1
                for st in bstep.steps:
                    self._mtp_trim_to_hist(st.req)
            if len(batch_mtp_ready) >= 2 and len({r.draft_k for r, *_ in batch_mtp_ready}) == 1:
                self._mtp_fold_and_draft_batch(batch_mtp_ready)
            else:
                for req, bonus_tok, acc_h, acc_toks in batch_mtp_ready:
                    self._maybe_schedule_intervention_or_continue(req, bonus_tok, acc_h, acc_toks)
        return deferred_emits

    def _mtp_fold_and_draft_batch(
        self,
        items: List[Tuple[ActiveRequest, int, mx.array, List[int]]],
    ) -> None:
        """Fully-batched MTP fold + draft across B>=2 requests in ONE GPU pass on Rank 0."""
        td0 = time.perf_counter()
        B = len(items)
        k = max(1, min(int(items[0][0].draft_k), 4))
        for req, _, _, _ in items:
            self._mtp_trim_to_hist(req)
            req.last_draft_from_lookup = False

        mcs = [req.mtp_cache for req, _, _, _ in items]
        lens = [len(acc_toks) for _, _, _, acc_toks in items]
        max_len = max(lens)

        # Idle-CPU Batched Prompt Lookup: if ALL requests in the batch hit our O(1) n-gram/suffix index,
        # fold MTP with skip_head=True (skips draft_lm_head completely -> -5.5ms on R0!) and draft up to 3 tokens free!
        batch_lks = [self._cpu_prompt_lookup(req, max_k=3) for req, _, _, _ in items]
        all_lookup_hit = all(lk is not None for lk in batch_lks)
        if not all_lookup_hit:
            for req, _, _, _ in items:
                if req.prompt_lookup_cooldown > 0:
                    req.prompt_lookup_cooldown -= 1

        if len(set(lens)) == 1:
            # Fast path (75%+ of K=1 batches!): all requests accepted the same count -> ONE single fused L-token MTP pass!
            h_b = mx.concatenate([acc_h for _, _, acc_h, _ in items], axis=0)
            t_b = mx.array([acc_toks for _, _, _, acc_toks in items], dtype=mx.int32)
            logits_b, selected_b = self.model.forward_mtp_batch(h_b, t_b, mcs, skip_head=all_lookup_hit)
            selected_b = selected_b[:, -1:, :]
            for req, _, _, acc_toks in items:
                req.mtp_hist_offset += len(acc_toks)
        elif max_len <= 4:
            # Single-pass causal-padded MTP for mixed acceptance lengths (100% bit-exact: QSA is causal,
            # so position `l - 1` never attends to right-padded tokens, then we O(1)-trim padded KV slots!).
            h_rows = []
            t_rows = []
            for _req, _bt, acc_h, acc_toks in items:
                pad_n = max_len - len(acc_toks)
                if pad_n > 0:
                    h_rows.append(mx.concatenate([acc_h, mx.repeat(acc_h[:, -1:, :], pad_n, axis=1)], axis=1))
                    t_rows.append(acc_toks + [acc_toks[-1]] * pad_n)
                else:
                    h_rows.append(acc_h)
                    t_rows.append(acc_toks)
            h_b = mx.concatenate(h_rows, axis=0)
            t_b = mx.array(t_rows, dtype=mx.int32)
            logits_b, selected_b = self.model.forward_mtp_batch(
                h_b, t_b, mcs, skip_head=all_lookup_hit, last_indices=[l - 1 for l in lens]
            )
            for (req, _, _, acc_toks), l in zip(items, lens):
                pad_n = max_len - l
                if pad_n > 0:
                    for c in req.mtp_cache:
                        c.trim(pad_n)
                req.mtp_hist_offset += l
        else:
            # Mixed acceptance lengths: fold accepted prefix tokens first, then ONE batched L=1 MTP pass!
            pref_groups: Dict[int, List[Tuple[ActiveRequest, mx.array, List[int]]]] = {}
            for req, _bt, acc_h, acc_toks in items:
                plen = len(acc_toks) - 1
                if plen > 0:
                    pref_groups.setdefault(plen, []).append((req, acc_h[:, :plen, :], acc_toks[:plen]))
            for plen, grp in pref_groups.items():
                if len(grp) >= 2:
                    hb = mx.concatenate([g[1] for g in grp], axis=0)
                    tb = mx.array([g[2] for g in grp], dtype=mx.int32)
                    self.model.forward_mtp_batch(hb, tb, [g[0].mtp_cache for g in grp], skip_head=True)
                else:
                    g0 = grp[0]
                    self.model.mtp_forward(
                        g0[1], mx.array([g0[2]], dtype=mx.int32), g0[0].mtp_cache, return_hidden=True, skip_head=True, eval_skip=False
                    )
                for req, _, _ in grp:
                    req.mtp_hist_offset += plen

            h_b = mx.concatenate([acc_h[:, -1:, :] for _, _, acc_h, _ in items], axis=0)
            t_b = mx.array([[bt] for _, bt, _, _ in items], dtype=mx.int32)
            logits_b, selected_b = self.model.forward_mtp_batch(h_b, t_b, mcs, skip_head=all_lookup_hit)
            for req, _, _, _ in items:
                req.mtp_hist_offset += 1

        if all_lookup_hit:
            mx.eval(selected_b)
            k_lk = min(3, min(len(lk) for lk in batch_lks if lk is not None))
            dt_ms = (time.perf_counter() - td0) * 1000.0
            for b, (req, bt, _, _) in enumerate(items):
                req.mtp_draft_ms_total += dt_ms
                req.prompt_lookup_hits += 1
                req.last_draft_from_lookup = True
                req.pending_anchor = bt
                req.pending_drafts = batch_lks[b][:k_lk]  # type: ignore[index]
            return

        tok_steps: List[mx.array] = []
        if k == 1 and self.dynamic_k_tau > 0.0:
            l1 = logits_b[:, -1, :]
            tok1 = mx.argmax(l1, axis=-1).astype(mx.int32)
            p1 = mx.max(mx.softmax(l1.astype(mx.float32), axis=-1), axis=-1)
            mx.eval(tok1, p1, selected_b)
            tok1_list = [int(x) for x in tok1.tolist()]
            p1_list = [float(x) for x in p1.tolist()]
            if min(p1_list) >= self.dynamic_k_tau:
                self._dyn_k2_count += 1
                l2, _ = self.model.forward_mtp_batch(selected_b, tok1.reshape(B, 1), mcs, skip_head=False)
                tok2 = mx.argmax(l2[:, -1, :], axis=-1).astype(mx.int32)
                mx.eval(tok2)
                tok2_list = [int(x) for x in tok2.tolist()]
                step_lists = [tok1_list, tok2_list]
                k_out = 2
            else:
                self._dyn_k1_count += 1
                step_lists = [tok1_list]
                k_out = 1
        else:
            for idx in range(k):
                tok = mx.argmax(logits_b[:, -1, :], axis=-1).astype(mx.int32)
                tok_steps.append(tok)
                if idx + 1 < k:
                    logits_b, selected_b = self.model.forward_mtp_batch(
                        selected_b, tok.reshape(B, 1), mcs, skip_head=False
                    )
            mx.eval(*tok_steps)
            step_lists = [[int(x) for x in arr.tolist()] for arr in tok_steps]
            k_out = k
        dt_ms = (time.perf_counter() - td0) * 1000.0
        for b, (req, bt, _, _) in enumerate(items):
            req.mtp_draft_ms_total += dt_ms
            req.pending_anchor = bt
            req.pending_drafts = [step_lists[s][b] for s in range(k_out)]

    def _handle_completed_step(self, step: InFlightStep, r3_payload: Any) -> None:
        req = step.req
        if isinstance(r3_payload, tuple):
            np_tensors, meta = r3_payload
            tensors = materialize_tensors_mx(np_tensors)
        else:
            tensors, meta = unpack_tensors(r3_payload)
        h_in = tensors["h"]
        is_verify = step.kind == "decode" and req.use_mtp and len(step.tokens) > 1

        t_c0 = time.perf_counter()
        if step.kind == "prefill":
            h_mode = "last" if step.is_final_prefill else "none"
        else:
            h_mode = "all"
        fuse_greedy = (h_mode != "none") and self._is_pure_greedy(req) and not req.collect_logprobs
        fuse_prefill_mtp = (h_mode == "none") and req.use_mtp and bool(req.mtp_cache)
        use_fast_b1 = (not self.model.has_prelude) and is_verify and req.fast_verify and 2 <= len(step.tokens) <= 8
        if use_fast_b1 and h_mode == "all":
            logits, raw_hidden = self.model.forward_coda_batch(
                h_in, [req.cache0], speculative=True, eval_output=(not fuse_greedy)
            )
            coda_layers_ms, lm_head_ms = 0.0, 0.0
        else:
            logits, raw_hidden, coda_layers_ms, lm_head_ms = self.model.forward_coda(
                h_in,
                req.cache0,
                target_verify=(is_verify and not req.fast_verify),
                speculative=is_verify,
                return_timing=False,
                head_mode=h_mode,
                eval_output=(not fuse_greedy and not fuse_prefill_mtp),
            )
        fused_preds: Optional[List[int]] = None
        if fuse_greedy and logits is not None:
            preds_arr = mx.argmax(logits[0], axis=-1)
            mx.eval(preds_arr, raw_hidden)
            fused_preds = [int(x) for x in preds_arr.tolist()]
        r0_coda_ms = (time.perf_counter() - t_c0) * 1000.0
        total_ms = (time.perf_counter() - step.t_send) * 1000.0 + step.r0_pre_ms
        r0_ms = step.r0_pre_ms + r0_coda_ms
        gpu_sum = r0_ms + meta.get("r1_gpu_ms", 0.0) + meta.get("r2_gpu_ms", 0.0) + meta.get("r3_gpu_ms", 0.0)
        st = {
            "total_ms": total_ms,
            "r0_pre_ms": step.r0_pre_ms,
            "r0_coda_layers_ms": coda_layers_ms,
            "r0_lm_head_ms": lm_head_ms,
            "r0_gpu_ms": r0_ms,
            "r1_gpu_ms": meta.get("r1_gpu_ms", 0.0),
            "r2_gpu_ms": meta.get("r2_gpu_ms", 0.0),
            "r3_gpu_ms": meta.get("r3_gpu_ms", 0.0),
            "r1_q_ms": meta.get("r1_q_ms", 0.0),
            "r2_q_ms": meta.get("r2_q_ms", 0.0),
            "r3_q_ms": meta.get("r3_q_ms", 0.0),
            "ple_ms": meta.get("ple_ms", step.r0_ple_ms),
            "gpu_sum_ms": gpu_sum,
            "net_ms": max(0.0, total_ms - gpu_sum),
        }

        # ---- Prefill chunk ----
        if step.kind == "prefill":
            if req.use_mtp:
                self._mtp_prime_chunk(req, raw_hidden, step.tokens)

            if req.parse_channels and (
                req.prefill_pos >= len(req.prompt_tokens) or req.prefill_pos % 512 < req.prefill_chunk
            ):
                self._tap_emit({
                    "type": "prefill",
                    "req_id": req.req_id,
                    "done": req.prefill_pos,
                    "total": len(req.prompt_tokens),
                })
            if not step.is_final_prefill:
                return

            req.prefill_done = True
            req.t_prefill_end = time.perf_counter()
            if req.enable_prompt_lookup and len(req.prompt_tokens) >= 64 and req.prompt_ngram_idx is None:
                pt = req.prompt_tokens
                n_pt = len(pt)
                idx4: Dict[Tuple[int, int, int, int], int] = {}
                for ii in range(n_pt - 4):
                    idx4[(pt[ii], pt[ii + 1], pt[ii + 2], pt[ii + 3])] = ii + 4
                req.prompt_ngram_idx = idx4
            if step.save_prefix:
                req.snap0 = self.model.snapshot_prefix(req.cache0)
                req.mtp_snap_offset = req.mtp_hist_offset
                req.mtp_snap_pending_hidden = (
                    mx.contiguous(req.mtp_pending_hidden) if req.mtp_pending_hidden is not None else None
                )
                if req.mtp_snap_pending_hidden is not None:
                    mx.eval(req.mtp_snap_pending_hidden)

            raw_first = (
                fused_preds[-1]
                if fused_preds is not None
                else self._sample_1d(logits[0, -1, :], req, req.generated)
            )
            first_tok = self._record_step_logprob(req, logits[0, -1, :], raw_first)
            req.generated.append(first_tok)
            req.token_emit_ts.append(time.perf_counter())
            self._emit_stream_delta(req)
            if req.stream_parser is not None and req.stream_parser._channel == "thinking":
                req.thinking_tokens += 1
            force_done = req.force_tokens is not None and len(req.generated) >= len(req.force_tokens)
            if (req.force_tokens is None and first_tok in self.eos_ids) or req.max_tokens <= 1 or force_done:
                req.hit_eos = req.force_tokens is None and (first_tok in self.eos_ids)
                req.finished = True
                return

            req.t_dec0 = time.perf_counter()
            if not req.use_mtp:
                req.pending_anchor = first_tok
                return
            drafts = self._mtp_fold_and_draft(req, req.mtp_pending_hidden, [first_tok])
            req.mtp_pending_hidden = None
            req.pending_anchor = first_tok
            req.pending_drafts = drafts
            return

        # ---- Mid-stream injection step ----
        if step.kind == "inject":
            if req.use_mtp:
                # step.tokens = [old_bonus_tok] + nudge_ids
                # Fold (raw_hidden[:, :-1, :], nudge_ids) into mtp_cache, then sample next_tok & draft!
                if len(step.tokens) > 1:
                    self._mtp_trim_to_hist(req)
                    _ml, _mh = self.model.mtp_forward(
                        raw_hidden[:, :-1, :],
                        mx.array([step.tokens[1:]], dtype=mx.int32),
                        req.mtp_cache,
                        return_hidden=True,
                        skip_head=True,
                    )
                    req.mtp_hist_offset += len(step.tokens) - 1
            next_tok = (
                fused_preds[-1]
                if fused_preds is not None
                else self._sample_1d(logits[0, -1, :], req, req.generated)
            )
            req.generated.append(next_tok)
            self._emit_stream_delta(req)
            if req.stream_parser is not None and req.stream_parser._channel == "thinking":
                req.thinking_tokens += 1
            if next_tok in self.eos_ids or len(req.generated) >= req.max_tokens:
                req.hit_eos = next_tok in self.eos_ids
                req.finished = True
                return
            if not req.use_mtp:
                req.pending_anchor = next_tok
                return
            drafts = self._mtp_fold_and_draft(req, raw_hidden[:, -1:, :], [next_tok])
            req.pending_anchor = next_tok
            req.pending_drafts = drafts
            return

        # ---- Decode / Speculative Verify step ----
        req.rounds += 1
        req.step_stats.append(st)
        drafts = step.tokens[1:]
        k_cur = len(drafts)

        if not req.use_mtp or k_cur == 0:
            raw_nxt = (
                fused_preds[-1]
                if fused_preds is not None
                else self._sample_1d(logits[0, -1, :], req, req.generated)
            )
            nxt = self._record_step_logprob(req, logits[0, -1, :], raw_nxt)
            req.generated.append(nxt)
            req.token_emit_ts.append(time.perf_counter())
            self._emit_stream_delta(req)
            if req.stream_parser is not None and req.stream_parser._channel == "thinking":
                req.thinking_tokens += 1
            force_done = req.force_tokens is not None and len(req.generated) >= len(req.force_tokens)
            if (req.force_tokens is None and nxt in self.eos_ids) or len(req.generated) >= req.max_tokens or force_done:
                req.hit_eos = req.force_tokens is None and (nxt in self.eos_ids)
                req.finished = True
                return
            self._maybe_schedule_intervention_or_continue(req, nxt, raw_hidden[:, -1:, :], [nxt])
            return

        preds = fused_preds if fused_preds is not None else self._sample_verify_row(logits[0], req, drafts)
        accepted = 0
        for i in range(k_cur):
            if preds[i] == drafts[i]:
                accepted += 1
            else:
                break
        if req.last_draft_from_lookup and accepted == 0:
            req.prompt_lookup_cooldown = 2

        bonus_tok = preds[accepted]
        new_tokens = drafts[:accepted] + [bonus_tok]
        req.total_drafted += k_cur
        req.total_accepted += accepted

        keep_now = accepted + 1
        block_size = len(step.tokens)

        # Commit Rank 0's speculative cache transaction immediately; workers commit on next step
        self.model.commit_speculative(req.cache0, req.pending_tx0, keep_now, block_size)
        req.pending_tx0 = None
        req.prev_verify_len = block_size
        req.prev_keep_len = keep_now

        stopped = False
        added = 0
        now_ts = time.perf_counter()
        for ti, t in enumerate(new_tokens):
            if req.collect_logprobs:
                self._record_step_logprob(req, logits[0, ti, :], t)
            req.generated.append(t)
            req.token_emit_ts.append(now_ts)
            added += 1
            if t in self.eos_ids or len(req.generated) >= req.max_tokens:
                if t in self.eos_ids:
                    req.hit_eos = True
                stopped = True
                break
        self._emit_stream_delta(req)
        if req.stream_parser is not None and req.stream_parser._channel == "thinking":
            req.thinking_tokens += added
        if stopped:
            req.finished = True
            return

        self._maybe_schedule_intervention_or_continue(req, bonus_tok, raw_hidden[:, :keep_now, :], new_tokens)

    def _maybe_schedule_intervention_or_continue(
        self,
        req: ActiveRequest,
        bonus_tok: int,
        accepted_hidden: mx.array,
        accepted_next_tokens: List[int],
    ) -> None:
        plan = self._plan_thinking_intervention(req)
        if plan is not None:
            nudge, reason, force_close = plan
            room = req.max_tokens - len(req.generated) - 1
            if room >= len(nudge) and nudge:
                if reason.startswith("thinking-budget-steer"):
                    req.thinking_soft_nudged = True
                elif force_close:
                    req.thinking_force_closed = True
                else:
                    req.loop_breaks += 1
                # Fold the accepted tokens up to bonus_tok into mtp_cache before inject!
                if req.use_mtp and req.mtp_cache:
                    self._mtp_trim_to_hist(req)
                    _ml, _mh = self.model.mtp_forward(
                        accepted_hidden,
                        mx.array([accepted_next_tokens], dtype=mx.int32),
                        req.mtp_cache,
                        return_hidden=True,
                        skip_head=True,
                    )
                    req.mtp_hist_offset += len(accepted_next_tokens)
                req.generated.extend(nudge)
                req.last_loop_break_pos = len(req.generated)
                self._emit_stream_delta(req)
                print(f"[rank0] LOOP BREAKER ({reason}) req={req.req_id} @ gen={len(req.generated)}", flush=True)
                self._tap_emit({
                    "type": "loop_break",
                    "req_id": req.req_id,
                    "reason": reason,
                    "count": req.loop_breaks + (1 if force_close else 0),
                })
                req.pending_anchor = bonus_tok
                req.pending_drafts = None
                req.pending_inject = list(nudge)
                return

        if req.use_mtp and self.adaptive_k0_at > 0 and self._active_count >= self.adaptive_k0_at:
            if self.batch_draft_k > 0:
                req.draft_k = min(req.draft_k, self.batch_draft_k)
            else:
                req.use_mtp = False
                req.mtp_cache = None
                req.mtp_pending_hidden = None
        if not req.use_mtp:
            req.pending_anchor = bonus_tok
            req.pending_drafts = None
            return
        next_drafts = self._mtp_fold_and_draft(req, accepted_hidden, accepted_next_tokens)
        req.pending_anchor = bonus_tok
        req.pending_drafts = next_drafts

    def _cleanup_cancelled(self, req: ActiveRequest) -> None:
        try:
            if req.cache0 is not None and req.pending_tx0 is not None:
                self.model.abort_speculative(req.cache0, req.pending_tx0)
                req.pending_tx0 = None
            self._reset_ring(req.req_id)
        except Exception:
            pass
        req.cache0 = None
        req.mtp_cache = None
        if not req.future.done():
            req.loop.call_soon_threadsafe(req.future.cancel)

    def _finish_request(self, req: ActiveRequest) -> None:
        t_end = time.perf_counter()
        prefill_ms = (req.t_prefill_end - req.t_start) * 1000.0 if req.t_prefill_end else 0.0
        decode_ms = (t_end - req.t_dec0) * 1000.0 if req.t_dec0 else 0.0
        gen_after_first = max(0, len(req.generated) - 1)
        tps = (gen_after_first / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0

        if req.parse_channels and req.snap0 is not None and len(req.prompt_tokens) >= 64:
            self._prefix_cache[req.req_id] = {
                "prompt_tokens": list(req.prompt_tokens),
                "cache0": req.cache0,
                "snap0": req.snap0,
                "mtp_cache": req.mtp_cache,
                "mtp_snap_offset": req.mtp_snap_offset,
                "mtp_snap_pending_hidden": req.mtp_snap_pending_hidden,
                "tokens": len(req.prompt_tokens) + len(req.generated),
            }
            req.cache0 = None
            req.snap0 = None
            req.mtp_cache = None
            req.mtp_snap_pending_hidden = None
            while len(self._prefix_cache) > self._max_cached_prefixes or (
                len(self._prefix_cache) > 1
                and (
                    sum(e["tokens"] for e in self._prefix_cache.values()) > self._max_cached_prefix_tokens
                    or self._active_tokens + sum(e["tokens"] for e in self._prefix_cache.values())
                    > self.max_active_tokens
                )
            ):
                ev_rid = next(iter(self._prefix_cache))
                self._prefix_cache.pop(ev_rid)
                self._reset_ring(ev_rid)
        else:
            req.cache0 = None
            req.mtp_cache = None
            self._reset_ring(req.req_id)

        def avg(key: str) -> float:
            return sum(x.get(key, 0.0) for x in req.step_stats) / len(req.step_stats) if req.step_stats else 0.0

        extra_events: List[Dict[str, Any]] = []
        content_text = ""
        reasoning_text = ""
        tool_calls: List[Dict[str, Any]] = []
        if req.parse_channels and req.stream_parser is not None:
            full_raw = self.tokenizer.decode(req.generated, skip_special_tokens=False)
            if len(full_raw) > req.emitted_text_len:
                extra_events.extend(req.stream_parser.feed(full_raw[req.emitted_text_len :]))
                req.emitted_text_len = len(full_raw)
            extra_events.extend(req.stream_parser.finalize())
            content_text = "".join(req.stream_parser.content_parts)
            reasoning_text = "".join(req.stream_parser.thinking_parts)
            tool_calls = list(req.stream_parser.tool_calls)
            finish_reason = "tool_calls" if tool_calls else ("stop" if (req.hit_eos or req.stream_parser.stopped) else "length")
        else:
            content_text = self.tokenizer.decode(req.generated, skip_special_tokens=True)
            finish_reason = "stop" if req.hit_eos else "length"

        result = {
            "prompt_tokens": len(req.prompt_tokens),
            "cached_prefix_tokens": req.cached_prefix_tokens,
            "generated_tokens": len(req.generated),
            "tokens": list(req.generated),
            "text": content_text,
            "reasoning_content": reasoning_text,
            "tool_calls": tool_calls,
            "finish_reason": finish_reason,
            "prefill_ms": round(prefill_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "tok_per_sec": round(tps, 2),
            "rounds": req.rounds,
            "tokens_per_round": round(gen_after_first / req.rounds, 2) if req.rounds else 0.0,
            "avg_draft_k": round(req.total_drafted / req.rounds, 2) if req.rounds else 0.0,
            "mtp_accept_rate": round(req.total_accepted / req.total_drafted, 4) if req.total_drafted else 0.0,
            "prompt_lookup_hits": req.prompt_lookup_hits,
            "avg_step_total_ms": round(avg("total_ms"), 2),
            "avg_r0_pre_ms": round(avg("r0_pre_ms"), 2),
            "avg_r0_coda_layers_ms": round(avg("r0_coda_layers_ms"), 2),
            "avg_r0_lm_head_ms": round(avg("r0_lm_head_ms"), 2),
            "avg_r0_gpu_ms": round(avg("r0_gpu_ms"), 2),
            "avg_r1_gpu_ms": round(avg("r1_gpu_ms"), 2),
            "avg_r2_gpu_ms": round(avg("r2_gpu_ms"), 2),
            "avg_r3_gpu_ms": round(avg("r3_gpu_ms"), 2),
            "avg_r1_q_ms": round(avg("r1_q_ms"), 2),
            "avg_r2_q_ms": round(avg("r2_q_ms"), 2),
            "avg_r3_q_ms": round(avg("r3_q_ms"), 2),
            "avg_ple_ms": round(avg("ple_ms"), 2),
            "avg_net_ms": round(avg("net_ms"), 2),
            "avg_mtp_layer_ms": round(req.mtp_layer_ms_total / max(1, req.rounds), 2),
            "avg_mtp_head_ms": round(req.mtp_head_ms_total / max(1, req.rounds), 2),
            "avg_mtp_draft_ms": round(req.mtp_draft_ms_total / max(1, req.rounds), 2),
        }
        if req.collect_logprobs:
            result["token_logprobs"] = list(req.token_logprobs)
            result["top1_tokens"] = list(req.top1_tokens)
            result["top2_margins"] = list(req.top2_margins)
        if not req.parse_channels:
            result["token_emit_ts"] = list(req.token_emit_ts)
        if req.parse_channels:
            for ev in extra_events:
                if "reasoning" in ev:
                    self._tap_emit({"type": "reasoning", "req_id": req.req_id, "text": ev["reasoning"]})
                elif "content" in ev:
                    self._tap_emit({"type": "content", "req_id": req.req_id, "text": ev["content"]})
                elif "tool_call" in ev:
                    self._tap_emit({"type": "tool_call", "req_id": req.req_id, "tool_call": ev["tool_call"]})
        if self._tap_subs:
            self._tap_emit({
                "type": "done",
                "req_id": req.req_id,
                "finish_reason": finish_reason,
                "generated_tokens": result["generated_tokens"],
                "tok_per_sec": result["tok_per_sec"],
                "prefill_ms": result["prefill_ms"],
                "mtp_accept_rate": result["mtp_accept_rate"],
                "avg_r0_gpu_ms": result["avg_r0_gpu_ms"],
                "avg_r0_lm_head_ms": result["avg_r0_lm_head_ms"],
                "avg_r1_gpu_ms": result["avg_r1_gpu_ms"],
                "avg_r2_gpu_ms": result["avg_r2_gpu_ms"],
                "avg_r3_gpu_ms": result["avg_r3_gpu_ms"],
                "avg_ple_ms": result["avg_ple_ms"],
                "avg_net_ms": result["avg_net_ms"],
                "avg_mtp_layer_ms": result["avg_mtp_layer_ms"],
                "avg_mtp_head_ms": result["avg_mtp_head_ms"],
            })
        if req.stream_q is not None:
            for ev in extra_events:
                req.loop.call_soon_threadsafe(req.stream_q.put_nowait, ev)
            req.loop.call_soon_threadsafe(req.stream_q.put_nowait, {"done": True, "res": result})
        if not req.future.done():
            req.loop.call_soon_threadsafe(req.future.set_result, result)

    def _fail_request(self, req: ActiveRequest, exc: Exception) -> None:
        if req.cache0 is not None and req.pending_tx0 is not None:
            try:
                self.model.abort_speculative(req.cache0, req.pending_tx0)
            except Exception:
                pass
            req.pending_tx0 = None
        req.cache0 = None
        req.mtp_cache = None
        self._reset_ring(req.req_id)
        if req.stream_q is not None:
            req.loop.call_soon_threadsafe(req.stream_q.put_nowait, {"error": str(exc)})
        if not req.future.done():
            req.loop.call_soon_threadsafe(req.future.set_exception, exc)


# ---------------- FastAPI Server ---------------- #

class ChatReq(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = "qwen4-35b-a3b"
    messages: List[Dict[str, Any]]
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    top_k: Optional[int] = None
    min_p: Optional[float] = None
    repetition_penalty: Optional[float] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    dry_multiplier: Optional[float] = None
    dry_base: Optional[float] = None
    dry_allowed_length: Optional[int] = None
    dry_penalty_last_n: Optional[int] = None
    loop_breaker: Optional[bool] = None
    max_thinking_tokens: Optional[int] = None
    stream: bool = False
    tools: Optional[List[Dict[str, Any]]] = None
    tool_choice: Optional[Any] = None
    enable_thinking: Optional[bool] = None
    reasoning_effort: Optional[Union[str, float]] = None
    draft_k: int = 4
    min_cum_prob: Optional[float] = None
    enable_prompt_lookup: Optional[bool] = None
    wire_int8: bool = True
    fast_verify: Optional[bool] = True


class BenchReq(BaseModel):
    model_config = ConfigDict(extra="allow")
    prompt: str = "Write a concise Python function implementing quicksort with type annotations and explain its time complexity."
    max_tokens: int = 64
    temperature: float = 0.0
    draft_k: int = 4
    min_cum_prob: Optional[float] = None
    enable_prompt_lookup: Optional[bool] = None
    wire_int8: bool = True
    prefill_chunk: int = 128
    fast_verify: Optional[bool] = True
    use_chat_template: bool = True
    reasoning_effort: Optional[str] = "off"
    collect_logprobs: bool = False
    force_tokens: Optional[List[int]] = None


class ConfigReq(BaseModel):
    max_ring_inflight: Optional[int] = None
    max_concurrency: Optional[int] = None
    max_active_tokens: Optional[int] = None
    default_min_cum_prob: Optional[float] = None
    default_prompt_lookup: Optional[bool] = None
    default_temperature: Optional[float] = None
    default_top_p: Optional[float] = None
    default_top_k: Optional[int] = None
    default_min_p: Optional[float] = None
    default_dry_multiplier: Optional[float] = None
    default_dry_base: Optional[float] = None
    default_dry_allowed_length: Optional[int] = None
    default_dry_penalty_last_n: Optional[int] = None
    default_loop_breaker: Optional[bool] = None
    default_max_thinking_tokens: Optional[int] = None
    micro_batch_max: Optional[int] = None
    pipeline_slots: Optional[int] = None
    batch_draft_k: Optional[int] = None
    wire_wht5: Optional[bool] = None
    wire_mode: Optional[str] = None
    dynamic_k_tau: Optional[float] = None
    optimistic_mtp: Optional[bool] = None


def create_app(coord: DistributedQwen4Coordinator) -> FastAPI:
    app = FastAPI(title="Qwen4-35B-A3B-oQ4e-mtp 4-MacBook-Air Cluster")

    @app.get("/health")
    async def health(ping: bool = False):
        rtts = await asyncio.to_thread(coord.ping_ring, 3) if (ping or coord._active_count == 0) else []
        return {
            "status": "degraded" if coord._ring_stalled else "ok",
            "version": "qwen4-4air-v2",
            "topology": coord.model.topology if coord.model is not None else "unknown",
            "model": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
            "mtp_loaded": coord.load_mtp,
            "draft_lm_head_bits": coord.draft_lm_head_bits,
            "kv_bits": coord.kv_bits,
            "ple_mode": coord.model.ple_mode_label if coord.model is not None else "unknown",
            "ple_cache_stats": (coord.model.ple_cache_stats() if (coord.model is not None and coord.model.has_ple) else dict(coord._r1_ple_stats)),
            "max_concurrency": coord.max_concurrency,
            "max_ring_inflight": coord.max_ring_inflight,
            "max_active_tokens": coord.max_active_tokens,
            "active_requests": coord._active_count,
            "active_tokens": coord._active_tokens,
            "cached_prefixes": len(coord._prefix_cache),
            "default_min_cum_prob": coord.default_min_cum_prob,
            "default_prompt_lookup": coord.default_prompt_lookup,
            "default_temperature": coord.default_temperature,
            "default_top_p": coord.default_top_p,
            "default_top_k": coord.default_top_k,
            "default_dry_multiplier": coord.default_dry_multiplier,
            "default_dry_base": coord.default_dry_base,
            "default_dry_allowed_length": coord.default_dry_allowed_length,
            "default_loop_breaker": coord.default_loop_breaker,
            "default_max_thinking_tokens": coord.default_max_thinking_tokens,
            "streaming": True,
            "rank_peak_rss_gb": dict(coord._rank_peak_rss_gb),
            "ring_ping_ms": [round(x, 2) for x in rtts],
        }

    @app.post("/config")
    async def update_config(req: ConfigReq):
        if req.max_ring_inflight is not None:
            coord.max_ring_inflight = max(1, min(16, int(req.max_ring_inflight)))
        if req.max_concurrency is not None:
            coord.max_concurrency = max(1, min(16, int(req.max_concurrency)))
        if req.max_active_tokens is not None:
            coord.max_active_tokens = max(4096, min(1048576, int(req.max_active_tokens)))
        if req.default_min_cum_prob is not None:
            coord.default_min_cum_prob = max(0.0, min(0.99, float(req.default_min_cum_prob)))
        if req.default_prompt_lookup is not None:
            coord.default_prompt_lookup = bool(req.default_prompt_lookup)
        if req.default_temperature is not None:
            coord.default_temperature = max(0.0, min(2.0, float(req.default_temperature)))
        if req.default_top_p is not None:
            coord.default_top_p = max(0.01, min(1.0, float(req.default_top_p)))
        if req.default_top_k is not None:
            coord.default_top_k = max(0, min(500, int(req.default_top_k)))
        if req.default_min_p is not None:
            coord.default_min_p = max(0.0, min(0.99, float(req.default_min_p)))
        if req.default_dry_multiplier is not None:
            coord.default_dry_multiplier = max(0.0, min(5.0, float(req.default_dry_multiplier)))
        if req.default_dry_base is not None:
            coord.default_dry_base = max(1.0, min(4.0, float(req.default_dry_base)))
        if req.default_dry_allowed_length is not None:
            coord.default_dry_allowed_length = max(1, min(32, int(req.default_dry_allowed_length)))
        if req.default_dry_penalty_last_n is not None:
            coord.default_dry_penalty_last_n = max(0, min(16384, int(req.default_dry_penalty_last_n)))
        if req.default_loop_breaker is not None:
            coord.default_loop_breaker = bool(req.default_loop_breaker)
        if req.default_max_thinking_tokens is not None:
            coord.default_max_thinking_tokens = max(0, min(32768, int(req.default_max_thinking_tokens)))
        if req.micro_batch_max is not None:
            coord.micro_batch_max = max(1, min(8, int(req.micro_batch_max)))
        if req.pipeline_slots is not None:
            coord.pipeline_slots = max(1, min(8, int(req.pipeline_slots)))
        if req.batch_draft_k is not None:
            coord.batch_draft_k = max(0, min(4, int(req.batch_draft_k)))
        if req.wire_wht5 is not None:
            coord.wire_mode = "wht5" if bool(req.wire_wht5) else "int8"
        if req.wire_mode is not None:
            wm = str(req.wire_mode).strip().lower()
            if wm in ("bf16", "int8", "wht5", "wht56", "wht566", "wht558", "wht668", "wht66_i6", "wht665", "wht655", "wht565", "w32_655", "w32_554a", "w32_654a", "w32_444a", "w32_555", "wf_665", "wf_6_65", "wf_555", "wht6", "wht8", "rht2048_5"):
                coord.wire_mode = wm
        if req.dynamic_k_tau is not None:
            coord.dynamic_k_tau = max(0.0, min(1.0, float(req.dynamic_k_tau)))
        if req.optimistic_mtp is not None:
            coord.optimistic_mtp = bool(req.optimistic_mtp)
        return {
            "max_concurrency": coord.max_concurrency,
            "max_ring_inflight": coord.max_ring_inflight,
            "max_active_tokens": coord.max_active_tokens,
            "micro_batch_max": coord.micro_batch_max,
            "pipeline_slots": coord.pipeline_slots,
            "batch_draft_k": coord.batch_draft_k,
            "wire_mode": coord.wire_mode,
            "dynamic_k_tau": coord.dynamic_k_tau,
            "optimistic_mtp": coord.optimistic_mtp,
            "opt_mtp_hits": coord._opt_mtp_hits,
            "opt_mtp_misses": coord._opt_mtp_misses,
            "dyn_k2_count": coord._dyn_k2_count,
            "dyn_k1_count": coord._dyn_k1_count,
            "default_min_cum_prob": coord.default_min_cum_prob,
            "default_prompt_lookup": coord.default_prompt_lookup,
            "default_temperature": coord.default_temperature,
            "default_top_p": coord.default_top_p,
            "default_top_k": coord.default_top_k,
            "default_dry_multiplier": coord.default_dry_multiplier,
            "default_dry_base": coord.default_dry_base,
            "default_dry_allowed_length": coord.default_dry_allowed_length,
            "default_loop_breaker": coord.default_loop_breaker,
            "default_max_thinking_tokens": coord.default_max_thinking_tokens,
        }

    @app.get("/tap")
    async def tap():
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue(maxsize=4096)
        coord.add_tap_subscriber(loop, q)

        async def events():
            try:
                yield f"data: {json.dumps({'type': 'connected'})}\n\n"
                while True:
                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"data: {json.dumps(ev)}\n\n"
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                coord.remove_tap_subscriber(q)

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def _render_chat_tokens(
        msgs: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        enable_thinking: Optional[bool],
        reasoning_effort: Optional[Union[str, float]],
    ) -> Tuple[List[int], bool]:
        kw: Dict[str, Any] = {"add_generation_prompt": True, "tokenize": True, "return_dict": False}
        if tools:
            kw["tools"] = tools
        eff = reasoning_effort
        if eff == "none":
            eff = "off"
        if enable_thinking is not None:
            kw["enable_thinking"] = enable_thinking
        if eff is not None:
            kw["reasoning_effort"] = eff
        elif enable_thinking is None:
            kw["reasoning_effort"] = "high"
        toks = coord.tokenizer.apply_chat_template(msgs, **kw)
        if isinstance(toks, dict):
            toks = toks.get("input_ids", [])
        tok_ids = [int(x) for x in toks]
        # Prompt ends with `<think>` when thinking is on, `<think></think>` when thinking is off
        start_in_thinking = bool(tok_ids and tok_ids[-1] == coord._tid_think_open)
        return tok_ids, start_in_thinking

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatReq):
        msgs = _normalize_messages(req.messages)
        try:
            prompt_ids, start_in_thinking = _render_chat_tokens(
                msgs, req.tools, req.enable_thinking, req.reasoning_effort
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"chat template error: {exc}")

        eff_max_tokens = req.max_completion_tokens or req.max_tokens or 8192
        if len(prompt_ids) >= MAX_CONTEXT_TOKENS:
            raise HTTPException(
                status_code=400,
                detail=f"context_length_exceeded: prompt has {len(prompt_ids)} tokens (max {MAX_CONTEXT_TOKENS})",
            )
        eff_max_tokens = min(int(eff_max_tokens), MAX_CONTEXT_TOKENS - len(prompt_ids))
        eff_temp = coord.default_temperature if req.temperature is None else float(req.temperature)
        sampler_kwargs = {
            "top_p": coord.default_top_p if req.top_p is None else float(req.top_p),
            "top_k": coord.default_top_k if req.top_k is None else int(req.top_k),
            "min_p": coord.default_min_p if req.min_p is None else float(req.min_p),
            "repetition_penalty": 1.0 if req.repetition_penalty is None else float(req.repetition_penalty),
            "presence_penalty": 0.0 if req.presence_penalty is None else float(req.presence_penalty),
            "frequency_penalty": 0.0 if req.frequency_penalty is None else float(req.frequency_penalty),
            "dry_multiplier": coord.default_dry_multiplier if req.dry_multiplier is None else float(req.dry_multiplier),
            "dry_base": coord.default_dry_base if req.dry_base is None else float(req.dry_base),
            "dry_allowed_length": coord.default_dry_allowed_length if req.dry_allowed_length is None else int(req.dry_allowed_length),
            "dry_penalty_last_n": coord.default_dry_penalty_last_n if req.dry_penalty_last_n is None else int(req.dry_penalty_last_n),
            "loop_breaker": coord.default_loop_breaker if req.loop_breaker is None else bool(req.loop_breaker),
            "max_thinking_tokens": coord.default_max_thinking_tokens if req.max_thinking_tokens is None else int(req.max_thinking_tokens),
        }
        cmpl_id = f"chatcmpl-{int(time.time()*1000)}"
        created = int(time.time())

        if req.stream:
            stream_q: asyncio.Queue = asyncio.Queue()
            active_req, _fut = coord.submit_generate(
                prompt_ids,
                max_tokens=eff_max_tokens,
                temperature=eff_temp,
                draft_k=req.draft_k,
                min_cum_prob=req.min_cum_prob,
                enable_prompt_lookup=req.enable_prompt_lookup,
                wire_int8=req.wire_int8,
                fast_verify=req.fast_verify,
                stream_q=stream_q,
                parse_channels=True,
                start_in_thinking=start_in_thinking,
                tools=req.tools,
                **sampler_kwargs,
            )
            coord._tap_emit({
                "type": "start",
                "req_id": active_req.req_id,
                "prompt_tokens": len(prompt_ids),
                "max_tokens": eff_max_tokens,
                "effort": str(req.reasoning_effort or "high"),
                "tools": len(req.tools or []),
            })

            async def sse_events():
                try:
                    yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}, 'finish_reason': None}]})}\n\n"
                    while True:
                        ev = await stream_q.get()
                        if "error" in ev:
                            yield f"data: {json.dumps({'error': {'message': ev['error']}})}\n\n"
                            break
                        if "reasoning" in ev:
                            yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'reasoning_content': ev['reasoning']}, 'finish_reason': None}]})}\n\n"
                        if "content" in ev:
                            yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'content': ev['content']}, 'finish_reason': None}]})}\n\n"
                        if "tool_call" in ev:
                            yield f"data: {json.dumps({'id': cmpl_id, 'object': 'chat.completion.chunk', 'created': created, 'model': req.model, 'choices': [{'index': 0, 'delta': {'tool_calls': [ev['tool_call']]}, 'finish_reason': None}]})}\n\n"
                        if ev.get("done"):
                            res = ev["res"]
                            final_chunk = {
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req.model,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": res["finish_reason"]}],
                                "usage": {
                                    "prompt_tokens": res["prompt_tokens"],
                                    "completion_tokens": res["generated_tokens"],
                                    "total_tokens": res["prompt_tokens"] + res["generated_tokens"],
                                    "prompt_tokens_details": {"cached_tokens": res["cached_prefix_tokens"]},
                                },
                                "metrics": {
                                    k: v
                                    for k, v in res.items()
                                    if k not in ("tokens", "text", "reasoning_content", "tool_calls")
                                },
                            }
                            yield f"data: {json.dumps(final_chunk)}\n\n"
                            yield "data: [DONE]\n\n"
                            break
                finally:
                    if not active_req.finished:
                        coord.cancel_request(active_req)

            return StreamingResponse(
                sse_events(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        active_req, fut = coord.submit_generate(
            prompt_ids,
            max_tokens=eff_max_tokens,
            temperature=eff_temp,
            draft_k=req.draft_k,
            min_cum_prob=req.min_cum_prob,
            enable_prompt_lookup=req.enable_prompt_lookup,
            wire_int8=req.wire_int8,
            fast_verify=req.fast_verify,
            parse_channels=True,
            start_in_thinking=start_in_thinking,
            tools=req.tools,
            **sampler_kwargs,
        )
        try:
            res = await fut
        except asyncio.CancelledError:
            coord.cancel_request(active_req)
            raise
        msg_out: Dict[str, Any] = {"role": "assistant", "content": res["text"]}
        if res.get("reasoning_content"):
            msg_out["reasoning_content"] = res["reasoning_content"]
        if res.get("tool_calls"):
            msg_out["tool_calls"] = [
                {"id": tc["id"], "type": "function", "function": tc["function"]}
                for tc in res["tool_calls"]
            ]
        return {
            "id": cmpl_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "message": msg_out, "finish_reason": res["finish_reason"]}],
            "usage": {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["generated_tokens"],
                "total_tokens": res["prompt_tokens"] + res["generated_tokens"],
                "prompt_tokens_details": {"cached_tokens": res["cached_prefix_tokens"]},
            },
            "metrics": {
                k: v
                for k, v in res.items()
                if k not in ("tokens", "text", "reasoning_content", "tool_calls")
            },
        }

    @app.post("/bench")
    async def bench(req: BenchReq):
        if req.use_chat_template:
            prompt_ids, _ = _render_chat_tokens(
                [{"role": "user", "content": req.prompt}],
                tools=None,
                enable_thinking=False if req.reasoning_effort == "off" else None,
                reasoning_effort=req.reasoning_effort,
            )
        else:
            prompt_ids = [int(x) for x in coord.tokenizer.encode(req.prompt)]
        _active_req, fut = coord.submit_generate(
            prompt_ids,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            draft_k=req.draft_k,
            min_cum_prob=req.min_cum_prob,
            enable_prompt_lookup=req.enable_prompt_lookup,
            wire_int8=req.wire_int8,
            prefill_chunk=req.prefill_chunk,
            fast_verify=req.fast_verify,
            parse_channels=False,
            collect_logprobs=req.collect_logprobs,
            force_tokens=req.force_tokens,
        )
        return await fut

    return app


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rank1-host", type=str, required=True)
    p.add_argument("--rank1-port", type=int, default=19201)
    p.add_argument("--r3-port", type=int, default=19204)
    p.add_argument("--http-port", type=int, default=8127)
    p.add_argument("--max-concurrency", type=int, default=16)
    p.add_argument("--max-ring-inflight", type=int, default=16)
    p.add_argument("--max-active-tokens", type=int, default=540672)
    p.add_argument("--default-min-cum-prob", type=float, default=0.0)
    p.add_argument("--stage-dir", type=str, default=str(_DEFAULT_WEIGHTS))
    p.add_argument("--draft-lm-head-bits", type=int, default=3, choices=[0, 2, 3, 4])
    p.add_argument("--kv-bits", type=int, default=8, choices=[0, 4, 8, 84])
    p.add_argument("--ple-interleaved", action="store_true")
    p.add_argument("--ple-cache-rows", type=int, default=65536)
    p.add_argument("--fast-verify", action="store_true")
    p.add_argument("--no-mtp", action="store_true")
    p.add_argument("--micro-batch-max", type=int, default=4)
    p.add_argument("--pipeline-slots", type=int, default=4)
    p.add_argument("--adaptive-k0-at", type=int, default=5)
    p.add_argument("--batch-draft-k", type=int, default=1)
    p.add_argument("--wire-mode", type=str, default="wht665", choices=["bf16", "int8", "wht5", "wht56", "wht566", "wht558", "wht668", "wht66_i6", "wht665", "wht655", "wht565", "w32_655", "w32_554a", "w32_654a", "w32_444a", "w32_555", "wf_665", "wf_6_65", "wf_555", "wht6", "wht8", "rht2048_5"])
    p.add_argument("--compile-mlp", action="store_true")
    p.add_argument("--moe-top-k", type=int, default=0)
    p.add_argument("--moe-top-k-mid", type=int, default=0)
    args = p.parse_args()

    coord = DistributedQwen4Coordinator(
        stage_dir=Path(args.stage_dir),
        rank1_host=args.rank1_host,
        rank1_port=args.rank1_port,
        r3_listen_port=args.r3_port,
        load_mtp=not args.no_mtp,
        max_concurrency=args.max_concurrency,
        max_ring_inflight=args.max_ring_inflight,
        max_active_tokens=args.max_active_tokens,
        default_min_cum_prob=args.default_min_cum_prob,
        draft_lm_head_bits=args.draft_lm_head_bits,
        kv_bits=args.kv_bits,
        ple_interleaved=args.ple_interleaved,
        ple_cache_rows=args.ple_cache_rows,
        default_fast_verify=args.fast_verify,
        micro_batch_max=args.micro_batch_max,
        pipeline_slots=args.pipeline_slots,
        adaptive_k0_at=args.adaptive_k0_at,
        batch_draft_k=args.batch_draft_k,
        compile_mlp=args.compile_mlp,
        moe_top_k=args.moe_top_k,
        moe_top_k_mid=args.moe_top_k_mid,
    )
    coord.wire_mode = args.wire_mode
    app = create_app(coord)
    uvicorn.run(app, host="0.0.0.0", port=args.http_port, log_level="info")


if __name__ == "__main__":
    main()

"""Token sampling (greedy/top-k/top-p/min-p/rep/DRY), Qwen4 `<think>`/`<tool_call>` parser,
and thinking-loop / thinking-budget intervention planner.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np


class _SampJobC(ctypes.Structure):
    _fields_ = [
        ("logits_bf16", ctypes.c_void_p),
        ("history", ctypes.c_void_p),
        ("hist_len", ctypes.c_size_t),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_int32),
        ("top_p", ctypes.c_float),
        ("min_p", ctypes.c_float),
        ("rep_penalty", ctypes.c_float),
        ("pres_penalty", ctypes.c_float),
        ("freq_penalty", ctypes.c_float),
        ("dry_mult", ctypes.c_float),
        ("dry_base", ctypes.c_float),
        ("dry_allowed_len", ctypes.c_int32),
        ("rng_seed", ctypes.c_uint64),
    ]


_FAST_SAMP_ONE: Any = None
_FAST_SAMP_BATCH: Any = None
_FAST_DETECT_LOOP: Any = None
try:
    _fw_path = Path(__file__).resolve().parent / "libfast_wire.dylib"
    if _fw_path.is_file():
        _fw_lib = ctypes.CDLL(str(_fw_path))
        if hasattr(_fw_lib, "sample_logits_bf16"):
            _FAST_SAMP_ONE = _fw_lib.sample_logits_bf16
            _FAST_SAMP_ONE.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_float, ctypes.c_int32,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_uint64,
            ]
            _FAST_SAMP_ONE.restype = ctypes.c_int32
        if hasattr(_fw_lib, "sample_logits_bf16_batch"):
            _FAST_SAMP_BATCH = _fw_lib.sample_logits_bf16_batch
            _FAST_SAMP_BATCH.argtypes = [
                ctypes.POINTER(_SampJobC), ctypes.c_size_t, ctypes.c_size_t,
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
            ]
            _FAST_SAMP_BATCH.restype = None
        if hasattr(_fw_lib, "detect_thinking_loop"):
            _FAST_DETECT_LOOP = _fw_lib.detect_thinking_loop
            _FAST_DETECT_LOOP.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            _FAST_DETECT_LOOP.restype = ctypes.c_int32
except Exception:
    _FAST_SAMP_ONE = _FAST_SAMP_BATCH = _FAST_DETECT_LOOP = None

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
_TOOL_OPEN, _TOOL_CLOSE = "<tool_call>", "</tool_call>"
_IM_END, _ENDOFTEXT = "<|im_end|>", "<|endoftext|>"
_STREAM_MARKERS = (THINK_OPEN, THINK_CLOSE, _TOOL_OPEN, _TOOL_CLOSE, _IM_END, _ENDOFTEXT)
_MAX_MARKER_LEN = max(len(m) for m in _STREAM_MARKERS)
_FUNC_RE = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\r?\n?(.*?)\r?\n?</parameter>", re.DOTALL)


def _coerce_param_value(raw: str, prop_schema: Optional[dict]) -> Any:
    t = prop_schema.get("type") if isinstance(prop_schema, dict) else None
    stype = t.lower() if isinstance(t, str) else (next((str(x).lower() for x in t if x != "null"), None) if isinstance(t, list) else None)
    if stype == "string":
        return raw
    s = raw.strip()
    if stype == "integer":
        try: return int(s)
        except ValueError: return raw
    if stype == "number":
        try: return float(s)
        except ValueError: return raw
    if stype == "boolean" and s.lower() in ("true", "false"):
        return s.lower() == "true"
    if stype in ("object", "array") or (stype is None and s[:1] in ("{", "[")):
        try: return json.loads(s)
        except Exception: pass
    return raw


def _parse_qwen4_tool_body(body: str, tool_schemas: Dict[str, dict]) -> Optional[Dict[str, str]]:
    if m := _FUNC_RE.search(body):
        name = m.group(1).strip()
        props = (tool_schemas.get(name) or {}).get("properties")
        props = props if isinstance(props, dict) else {}
        args = {pm.group(1).strip(): _coerce_param_value(pm.group(2), props.get(pm.group(1).strip())) for pm in _PARAM_RE.finditer(m.group(2))}
        return {"name": name, "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":"))}
    s = body.strip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                args = obj.get("arguments", obj.get("args", {}))
                if isinstance(args, str):
                    try: args = json.loads(args)
                    except Exception: args = {}
                return {"name": obj["name"].strip(), "arguments": json.dumps(args if isinstance(args, dict) else {}, ensure_ascii=False, separators=(",", ":"))}
        except Exception:
            pass
    return None


class Qwen4StreamParser:
    """Streaming splitter for Qwen4 `<think>...</think>`, text, and XML `<tool_call>` blocks."""

    def __init__(self, start_in_thinking: bool = True, tools: Optional[List[Dict[str, Any]]] = None) -> None:
        self._buf = self._tool_buf = ""
        self._channel = "thinking" if start_in_thinking else "text"
        self.stopped = False
        self.thinking_parts: List[str] = []
        self.content_parts: List[str] = []
        self.tool_calls: List[Dict[str, Any]] = []
        self._tool_schemas: Dict[str, dict] = {}
        for t in tools or []:
            fn = t.get("function") if isinstance(t, dict) and "function" in t else t
            if isinstance(fn, dict) and isinstance(fn.get("name"), str) and isinstance(fn.get("parameters"), dict):
                self._tool_schemas[fn["name"]] = fn["parameters"]

    def _emit_body(self, text: str, events: List[Dict[str, Any]]) -> None:
        if not text:
            return
        if self._channel == "thinking":
            self.thinking_parts.append(text); events.append({"reasoning": text})
        elif self._channel == "tool":
            self._tool_buf += text
        else:
            self.content_parts.append(text); events.append({"content": text})

    def _flush_tool(self, events: List[Dict[str, Any]]) -> None:
        raw, self._tool_buf = self._tool_buf.strip(), ""
        tc = _parse_qwen4_tool_body(raw, self._tool_schemas) if raw else None
        if tc is not None:
            call = {"index": len(self.tool_calls), "id": f"call_{uuid.uuid4().hex[:12]}", "type": "function", "function": tc}
            self.tool_calls.append(call); events.append({"tool_call": call})

    def feed(self, chunk: str) -> List[Dict[str, Any]]:
        if not chunk or self.stopped:
            return []
        self._buf += chunk
        events: List[Dict[str, Any]] = []
        while self._buf and not self.stopped:
            hits = [(p, m) for m in _STREAM_MARKERS if (p := self._buf.find(m)) != -1]
            if hits:
                pos, marker = min(hits, key=lambda x: x[0])
                self._emit_body(self._buf[:pos], events)
                self._buf = self._buf[pos + len(marker) :]
                if marker == THINK_OPEN: self._channel = "thinking"
                elif marker == THINK_CLOSE and self._channel == "thinking": self._channel = "text"
                elif marker == _TOOL_OPEN: self._tool_buf, self._channel = "", "tool"
                elif marker == _TOOL_CLOSE:
                    if self._channel == "tool": self._flush_tool(events)
                    self._channel = "text"
                elif marker in (_IM_END, _ENDOFTEXT):
                    if self._channel == "tool": self._flush_tool(events)
                    self.stopped = True
                continue
            keep = next((sz for sz in range(min(len(self._buf), _MAX_MARKER_LEN - 1), 0, -1) if any(m.startswith(self._buf[-sz:]) for m in _STREAM_MARKERS)), 0)
            if (emit_end := len(self._buf) - keep) > 0:
                self._emit_body(self._buf[:emit_end], events)
                self._buf = self._buf[emit_end:]
            break
        return events

    def finalize(self) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        if self._buf and not self.stopped:
            self._emit_body(self._buf, events); self._buf = ""
        if self._channel == "tool":
            self._flush_tool(events)
        return events


def normalize_messages(raw_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize OpenAI-format messages for Qwen4ChatEncoder (parsed dict tool arguments)."""
    out: List[Dict[str, Any]] = []
    for m in raw_messages:
        nm = dict(m)
        c = nm.get("content")
        if isinstance(c, list):
            nm["content"] = "\n".join(p if isinstance(p, str) else str(p.get("text", "")) for p in c if isinstance(p, str) or (isinstance(p, dict) and p.get("type") in ("text", "input_text")))
        elif c is None:
            nm["content"] = ""
        if nm.get("role") == "assistant" and nm.get("tool_calls"):
            fixed = []
            for tc in nm["tool_calls"]:
                tc_c = dict(tc); fn = dict(tc_c.get("function") or {}); args = fn.get("arguments")
                if isinstance(args, str):
                    try: parsed = json.loads(args); fn["arguments"] = parsed if isinstance(parsed, dict) else {}
                    except Exception: fn["arguments"] = {}
                elif args is None:
                    fn["arguments"] = {}
                tc_c["function"] = fn; fixed.append(tc_c)
            nm["tool_calls"] = fixed
        out.append(nm)
    return out


class TokenSampler:
    """Sampling (greedy / top-k / top-p / min-p / repetition / DRY) and thinking-loop intervention."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer
        self._breaker_cache: Dict[int, bool] = {}
        self._breaker_u8 = np.zeros(262144, dtype=np.uint8)
        self._breaker_seen: set[int] = set()
        self._rng_counter = int.from_bytes(os.urandom(8), "little")
        self.tid_think_open = int(tokenizer.convert_tokens_to_ids(THINK_OPEN))
        self.tid_think_close = int(tokenizer.convert_tokens_to_ids(THINK_CLOSE))
        enc = lambda s: list(tokenizer.encode(s, add_special_tokens=False))
        self._loop_nudge = enc("\n\nWait — I am stalling and repeating myself. Let me rethink concisely and move directly to concrete action.\n\n")
        self._soft_nudge = enc("\n\nI have spent enough time deliberating. Let me finalize my plan concisely and act now.\n\n")
        self._force_close = enc("\nI have thought enough; time to act now.\n") + [self.tid_think_close] + enc("\n")

    @staticmethod
    def is_pure_greedy(req: Any) -> bool:
        return req.temperature <= 0.0 and req.dry_multiplier <= 0.0 and req.repetition_penalty == 1.0 and req.presence_penalty == 0.0 and req.frequency_penalty == 0.0

    def _next_seed(self) -> int:
        self._rng_counter = (self._rng_counter + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        return self._rng_counter

    def _is_dry_breaker(self, tid: int) -> bool:
        if (hit := self._breaker_cache.get(tid)) is None:
            hit = any(ch in self.tokenizer.decode([tid], skip_special_tokens=False) for ch in ("\n", ":", '"', "*"))
            self._breaker_cache[tid] = hit
            if 0 <= tid < len(self._breaker_u8):
                self._breaker_u8[tid] = 1 if hit else 0
                self._breaker_seen.add(tid)
        return hit

    def _ensure_breakers(self, toks: List[int]) -> None:
        unseen = set(toks) - self._breaker_seen
        if unseen:
            for tid in unseen:
                self._is_dry_breaker(tid)

    def _sample_1d_c(self, logits_1d: mx.array, req: Any, history: List[int]) -> int:
        if _FAST_SAMP_ONE is None or logits_1d.dtype != mx.bfloat16 or int(logits_1d.shape[0]) > 262144:
            return -1
        tail = history[-req.dry_penalty_last_n :] if (req.dry_penalty_last_n > 0 and len(history) > req.dry_penalty_last_n) else history
        if len(tail) > 2048:
            return -1
        if req.dry_multiplier > 0.0 and tail:
            self._ensure_breakers(tail)
        mx.eval(logits_1d)
        u16 = np.ascontiguousarray(np.asarray(logits_1d.view(mx.uint16)), dtype=np.uint16)
        h_arr = np.asarray(tail, dtype=np.int32) if tail else None
        return int(_FAST_SAMP_ONE(
            u16.ctypes.data, int(u16.size),
            h_arr.ctypes.data if h_arr is not None else 0, len(tail),
            self._breaker_u8.ctypes.data, len(self._breaker_u8),
            float(req.temperature), int(req.top_k), float(req.top_p), float(req.min_p),
            float(req.repetition_penalty), float(req.presence_penalty), float(req.frequency_penalty),
            float(req.dry_multiplier), float(req.dry_base), int(req.dry_allowed_length), self._next_seed(),
        ))

    def sample_batch(self, logits_b: mx.array, steps: List[Any]) -> Optional[List[List[int]]]:
        """Parallel C NEON+GCD sampling across all B x L rows of a batch (falls back per-row if needed)."""
        if _FAST_SAMP_BATCH is None or logits_b.dtype != mx.bfloat16 or logits_b.ndim != 3:
            return None
        B, L, V = int(logits_b.shape[0]), int(logits_b.shape[1]), int(logits_b.shape[2])
        if B != len(steps) or V > 262144:
            return None
        mx.eval(logits_b)
        u16_b = np.ascontiguousarray(np.asarray(logits_b.view(mx.uint16)), dtype=np.uint16)
        n_jobs = B * L
        jobs = (_SampJobC * n_jobs)()
        hist_keepalive: List[Optional[np.ndarray]] = []
        row_meta: List[Tuple[int, int, Any, List[int]]] = []
        idx = 0
        for b, st in enumerate(steps):
            req = st.req
            drafts = st.tokens[1:] if len(st.tokens) > 1 else []
            base_hist = req.generated
            for pos in range(L):
                hist_full = base_hist if pos == 0 else (base_hist + drafts[:pos])
                last_n = req.dry_penalty_last_n
                tail = hist_full[-last_n:] if (last_n > 0 and len(hist_full) > last_n) else hist_full
                if req.dry_multiplier > 0.0 and tail:
                    self._ensure_breakers(tail)
                if len(tail) > 2048:
                    return None
                h_arr = np.asarray(tail, dtype=np.int32) if tail else None
                hist_keepalive.append(h_arr)
                row_meta.append((b, pos, req, hist_full))
                row_ptr = int(u16_b[b, pos].ctypes.data)
                jobs[idx] = _SampJobC(
                    row_ptr, h_arr.ctypes.data if h_arr is not None else 0, len(tail),
                    float(req.temperature), int(req.top_k), float(req.top_p), float(req.min_p),
                    float(req.repetition_penalty), float(req.presence_penalty), float(req.frequency_penalty),
                    float(req.dry_multiplier), float(req.dry_base), int(req.dry_allowed_length), self._next_seed(),
                )
                idx += 1
        out_arr = np.empty(n_jobs, dtype=np.int32)
        _FAST_SAMP_BATCH(jobs, n_jobs, V, self._breaker_u8.ctypes.data, len(self._breaker_u8), out_arr.ctypes.data)
        preds_b: List[List[int]] = [[0] * L for _ in range(B)]
        for ji, (b, pos, req, hist_full) in enumerate(row_meta):
            tok = int(out_arr[ji])
            preds_b[b][pos] = tok if tok >= 0 else self._sample_1d_py(logits_b[b, pos], req, hist_full)
        return preds_b

    def _dry_scan(self, tail: List[int], allowed: int, mult: float, base: float, stop_on_breaker: bool, out: Dict[int, float]) -> None:
        m = len(tail)
        if m <= allowed or (stop_on_breaker and self._is_dry_breaker(tail[-1])):
            return
        last_tok, best = tail[-1], {}
        for i in range(m - 2, -1, -1):
            if tail[i] != last_tok:
                continue
            mlen = 1
            while i - mlen >= 0 and tail[i - mlen] == tail[m - 1 - mlen] and (not stop_on_breaker or not self._is_dry_breaker(tail[m - 1 - mlen])):
                mlen += 1
            if mlen >= allowed and mlen > best.get(tail[i + 1], 0):
                best[tail[i + 1]] = mlen
        for tok, mlen in best.items():
            pen = min(50.0, mult * (base ** min(mlen - allowed, 20)))
            if pen > out.get(tok, 0.0):
                out[tok] = pen

    def sample_1d(self, logits_1d: mx.array, req: Any, history: List[int]) -> int:
        if self.is_pure_greedy(req):
            pred = mx.argmax(logits_1d, axis=-1); mx.eval(pred); return int(pred.item())
        if (c_tok := self._sample_1d_c(logits_1d, req, history)) >= 0:
            return c_tok
        return self._sample_1d_py(logits_1d, req, history)

    def _sample_1d_py(self, logits_1d: mx.array, req: Any, history: List[int]) -> int:
        row = logits_1d.astype(mx.float32)
        if history and (req.repetition_penalty != 1.0 or req.presence_penalty != 0.0 or req.frequency_penalty != 0.0):
            counts = Counter(history[-req.dry_penalty_last_n :] if req.dry_penalty_last_n > 0 else history)
            ids = mx.array(list(counts.keys()), dtype=mx.int32); vals = row[ids]
            if req.repetition_penalty != 1.0:
                rp = float(req.repetition_penalty); vals = mx.where(vals > 0.0, vals / rp, vals * rp)
            if req.presence_penalty != 0.0 or req.frequency_penalty != 0.0:
                vals = vals - float(req.presence_penalty) - float(req.frequency_penalty) * mx.array(list(counts.values()), dtype=mx.float32)
            row[ids] = vals
        if req.dry_multiplier > 0.0 and history:
            tail = history[-req.dry_penalty_last_n :] if req.dry_penalty_last_n > 0 and len(history) > req.dry_penalty_last_n else history
            dry_pen: Dict[int, float] = {}
            self._dry_scan(tail, req.dry_allowed_length, req.dry_multiplier, req.dry_base, True, dry_pen)
            self._dry_scan(tail, max(req.dry_allowed_length + 5, 8), req.dry_multiplier, req.dry_base, False, dry_pen)
            if dry_pen:
                pids = mx.array(list(dry_pen.keys()), dtype=mx.int32)
                row[pids] = row[pids] - mx.array(list(dry_pen.values()), dtype=mx.float32)
        if req.temperature <= 0.0:
            pred = mx.argmax(row, axis=-1); mx.eval(pred); return int(pred.item())

        scaled = row / float(req.temperature)
        cand_idx: Optional[mx.array] = None
        if 0 < req.top_k < int(scaled.shape[0]):
            cand_idx = mx.argpartition(scaled, kth=-int(req.top_k))[-int(req.top_k) :]; scaled = scaled[cand_idx]
        if 0.0 < req.min_p < 1.0:
            scaled = mx.where(scaled >= mx.max(scaled) + math.log(req.min_p), scaled, mx.array(-1e9, dtype=mx.float32))
        if 0.0 < req.top_p < 1.0:
            s_ord = mx.argsort(scaled); s_logits = scaled[s_ord]
            masked = mx.where(mx.cumsum(mx.softmax(scaled, axis=-1)[s_ord], axis=-1) > (1.0 - float(req.top_p)), s_logits, mx.array(-1e9, dtype=mx.float32))
            masked[-1] = s_logits[-1]
            pick = s_ord[mx.random.categorical(masked)]
        else:
            pick = mx.random.categorical(scaled)
        tok = cand_idx[pick] if cand_idx is not None else pick
        mx.eval(tok); return int(tok.item())

    def sample_verify_row(self, logits_2d: mx.array, req: Any, drafts: List[int]) -> List[int]:
        if self.is_pure_greedy(req):
            preds = mx.argmax(logits_2d, axis=-1); mx.eval(preds); return [int(x) for x in preds.tolist()]
        if _FAST_SAMP_BATCH is not None and logits_2d.dtype == mx.bfloat16:
            st_stub = type("_S", (), {"req": req, "tokens": [0] + list(drafts)})()
            if (pb := self.sample_batch(logits_2d[None, :, :], [st_stub])) is not None:
                return pb[0]
        out, hist = [], list(req.generated)
        for pos in range(int(logits_2d.shape[0])):
            out.append(self.sample_1d(logits_2d[pos], req, hist))
            if pos < len(drafts): hist.append(drafts[pos])
        return out

    def plan_thinking_intervention(self, req: Any) -> Optional[Tuple[List[int], str, bool]]:
        if not req.parse_channels or req.stream_parser is None or req.stream_parser._channel != "thinking":
            return None
        if req.max_thinking_tokens > 0:
            if req.thinking_tokens >= req.max_thinking_tokens and not req.thinking_force_closed:
                return (self._force_close, f"thinking-budget-close({req.thinking_tokens}tok)", True)
            if req.thinking_tokens >= max(64, int(req.max_thinking_tokens * 0.7)) and not req.thinking_soft_nudged and not req.thinking_force_closed:
                return (self._soft_nudge, f"thinking-budget-steer({req.thinking_tokens}tok)", False)
        if not req.loop_breaker or req.loop_breaks >= 3 or (len(req.generated) - req.last_loop_break_pos) < 96:
            return None
        tail = req.generated[-512:]
        m, reason = len(tail), None
        if _FAST_DETECT_LOOP is not None:
            t_arr = np.asarray(tail, dtype=np.int32)
            rc = int(_FAST_DETECT_LOOP(t_arr.ctypes.data, len(t_arr)))
            if rc > 0:
                reason = f"exact-cycle(L={rc})"
            elif rc < 0:
                reason = "repeated-12gram(>=3x)"
        else:
            for length in range(8, min(192, m // 2) + 1):
                if tail[m - length :] == tail[m - 2 * length : m - length]:
                    reason = f"exact-cycle(L={length})"; break
            if reason is None and m >= 48:
                counts: Dict[Tuple[int, ...], int] = {}
                for i in range(m - 11):
                    ng = tuple(tail[i : i + 12])
                    counts[ng] = counts.get(ng, 0) + 1
                    if counts[ng] >= 3:
                        reason = "repeated-12gram(>=3x)"; break
        if reason is None:
            return None
        return (self._loop_nudge, reason, False) if req.loop_breaks == 0 else (self._force_close, f"{reason}->force-close", True)

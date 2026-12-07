"""FastAPI HTTP / OpenAI-compatible SSE server for the 4-node Qwen4 ring coordinator."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional, Tuple, Union

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict

from protocol import WIRE_MODES
from sampling import normalize_messages

MAX_CONTEXT_TOKENS = 131072

_CONFIG_BOUNDS = (
    ("max_ring_inflight", 1, 32, int), ("max_concurrency", 1, 32, int), ("max_active_tokens", 4096, 1048576, int),
    ("default_min_cum_prob", 0.0, 0.99, float), ("default_temperature", 0.0, 2.0, float),
    ("default_top_p", 0.01, 1.0, float), ("default_top_k", 0, 500, int), ("default_min_p", 0.0, 0.99, float),
    ("default_dry_multiplier", 0.0, 5.0, float), ("default_dry_base", 1.0, 4.0, float),
    ("default_dry_allowed_length", 1, 32, int), ("default_dry_penalty_last_n", 0, 16384, int),
    ("default_max_thinking_tokens", 0, 32768, int), ("micro_batch_max", 1, 8, int),
    ("pipeline_slots", 1, 8, int), ("batch_draft_k", 0, 4, int),
    ("default_prefill_chunk", 16, 1024, int), ("default_draft_k", 0, 6, int),
    ("mtp_prime_tail_tokens", 0, 131072, int),
)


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
    draft_k: Optional[int] = None
    min_cum_prob: Optional[float] = None
    wire_int8: Optional[bool] = None
    prefill_chunk: Optional[int] = None
    fast_verify: Optional[bool] = True


class BenchReq(BaseModel):
    model_config = ConfigDict(extra="allow")
    prompt: str = "Write a concise Python function implementing quicksort with type annotations and explain its time complexity."
    max_tokens: int = 64
    temperature: float = 0.0
    draft_k: Optional[int] = None
    min_cum_prob: Optional[float] = None
    wire_int8: Optional[bool] = None
    prefill_chunk: Optional[int] = None
    fast_verify: Optional[bool] = True
    use_chat_template: bool = True
    reasoning_effort: Optional[str] = "off"
    collect_logprobs: bool = False
    force_tokens: Optional[List[int]] = None


class ConfigReq(BaseModel):
    model_config = ConfigDict(extra="allow")
    default_loop_breaker: Optional[bool] = None
    wire_mode: Optional[str] = None


def create_app(coord: Any) -> FastAPI:
    app = FastAPI(title="Qwen4-35B-A3B-oQ4e-mtp 4-Node MLX Ring")

    @app.get("/health")
    async def health(ping: bool = False):
        rtts = await asyncio.to_thread(coord.ping_ring, 3) if (ping or coord._active_count == 0) else []
        return {
            "status": "degraded" if coord._ring_stalled else "ok",
            "ready": not coord._ring_stalled,
            "version": "qwen4-ring-v3",
            "profile": getattr(coord, "profile", "wifi"),
            "layer_split": coord.cluster_config.sharding.split_label if getattr(coord, "cluster_config", None) is not None else "unknown",
            "topology": coord.model.topology if coord.model is not None else "unknown",
            "model": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
            "wire_mode": coord.wire_mode,
            "pipeline_slots": coord.pipeline_slots,
            "micro_batch_max": coord.micro_batch_max,
            "prefill_chunk": getattr(coord, "default_prefill_chunk", 128),
            "default_draft_k": getattr(coord, "default_draft_k", 4),
            "mtp_prime_tail_tokens": getattr(coord, "mtp_prime_tail_tokens", 0),
            "tcp_conns": coord.cluster_config.transport.tcp_conns if getattr(coord, "cluster_config", None) is not None else 4,
            "mtp_loaded": coord.load_mtp,
            "draft_lm_head_bits": coord.draft_lm_head_bits,
            "kv_bits": coord.kv_bits,
            "ple_mode": (
                coord.model.ple_mode_label
                if (coord.model is not None and coord.model.ple_mode_label != "none")
                else (f"interleaved_pread16_lru_{coord.ple_cache_rows}" if coord.ple_interleaved else "mmap")
            ),
            "ple_cache_stats": dict(coord._r1_ple_stats),
            "max_concurrency": coord.max_concurrency,
            "max_ring_inflight": coord.max_ring_inflight,
            "max_active_tokens": coord.max_active_tokens,
            "active_requests": coord._active_count,
            "active_tokens": coord._active_tokens,
            "cached_prefixes": len(coord._prefix_cache),
            "disk_prefixes": len(getattr(coord, "_disk_prefixes", {})),
            "prefix_disk_stats": coord._prefix_disk.stats() if getattr(coord, "_prefix_disk", None) is not None else {},
            "prompt_lookup_hits": int(getattr(coord, "_pl_hits_total", 0)),
            "ane": coord.model.ane_stats() if (coord.model is not None and hasattr(coord.model, "ane_stats")) else {"enabled": False},
            "streaming": True,
            "rank_peak_rss_gb": dict(coord._rank_peak_rss_gb),
            "rank_swap_used_mb": dict(coord._rank_swap_used_mb),
            "ring_ping_ms": [round(x, 2) for x in rtts],
        }

    @app.post("/config")
    async def update_config(req: ConfigReq):
        data = req.model_dump(exclude_none=True)
        for key, lo, hi, cast in _CONFIG_BOUNDS:
            if key in data:
                setattr(coord, key, max(lo, min(hi, cast(data[key]))))
        if req.default_loop_breaker is not None:
            coord.default_loop_breaker = bool(req.default_loop_breaker)
        if req.wire_mode is not None and (wm := str(req.wire_mode).strip().lower()) in WIRE_MODES:
            coord.wire_mode = wm
        return {k: getattr(coord, k) for k, *_ in _CONFIG_BOUNDS} | {"wire_mode": coord.wire_mode, "default_loop_breaker": coord.default_loop_breaker}

    @app.get("/tap")
    async def tap():
        loop, q = asyncio.get_running_loop(), asyncio.Queue(maxsize=4096)
        coord.add_tap_subscriber(loop, q)

        async def events():
            try:
                yield f"data: {json.dumps({'type': 'connected'})}\n\n"
                while True:
                    try: yield f"data: {json.dumps(await asyncio.wait_for(q.get(), timeout=15.0))}\n\n"
                    except asyncio.TimeoutError: yield ": keepalive\n\n"
            finally:
                coord.remove_tap_subscriber(q)

        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def _render_chat_tokens(msgs: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]], enable_thinking: Optional[bool], reasoning_effort: Optional[Union[str, float]]) -> Tuple[List[int], bool]:
        kw: Dict[str, Any] = {"add_generation_prompt": True, "tokenize": True, "return_dict": False}
        if tools: kw["tools"] = tools
        eff = "off" if reasoning_effort == "none" else reasoning_effort
        if enable_thinking is not None: kw["enable_thinking"] = enable_thinking
        if eff is not None: kw["reasoning_effort"] = eff
        elif enable_thinking is None: kw["reasoning_effort"] = "high"
        toks = coord.tokenizer.apply_chat_template(msgs, **kw)
        tok_ids = [int(x) for x in (toks.get("input_ids", []) if isinstance(toks, dict) else toks)]
        return tok_ids, bool(tok_ids and tok_ids[-1] == coord.sampler.tid_think_open)

    def _usage_metrics(res: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        usage = {
            "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["generated_tokens"],
            "total_tokens": res["prompt_tokens"] + res["generated_tokens"],
            "prompt_tokens_details": {"cached_tokens": res["cached_prefix_tokens"]},
        }
        return usage, {k: v for k, v in res.items() if k not in ("tokens", "text", "reasoning_content", "tool_calls")}

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatReq):
        try:
            prompt_ids, start_in_thinking = _render_chat_tokens(normalize_messages(req.messages), req.tools, req.enable_thinking, req.reasoning_effort)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"chat template error: {exc}")
        if len(prompt_ids) >= MAX_CONTEXT_TOKENS:
            raise HTTPException(status_code=400, detail=f"context_length_exceeded: {len(prompt_ids)} >= {MAX_CONTEXT_TOKENS}")

        eff_max = max(1, min(int(req.max_completion_tokens or req.max_tokens or 8192), MAX_CONTEXT_TOKENS - len(prompt_ids)))
        gen_kw = dict(
            max_tokens=eff_max,
            temperature=coord.default_temperature if req.temperature is None else float(req.temperature),
            draft_k=coord.default_draft_k if req.draft_k is None else int(req.draft_k),
            min_cum_prob=req.min_cum_prob,
            wire_int8=coord.default_wire_int8 if req.wire_int8 is None else bool(req.wire_int8),
            prefill_chunk=max(1, min(int(coord.default_prefill_chunk if req.prefill_chunk is None else req.prefill_chunk), 1024)),
            fast_verify=req.fast_verify,
            parse_channels=True, start_in_thinking=start_in_thinking, tools=req.tools,
            top_p=coord.default_top_p if req.top_p is None else float(req.top_p),
            top_k=coord.default_top_k if req.top_k is None else int(req.top_k),
            min_p=coord.default_min_p if req.min_p is None else float(req.min_p),
            repetition_penalty=1.0 if req.repetition_penalty is None else float(req.repetition_penalty),
            presence_penalty=0.0 if req.presence_penalty is None else float(req.presence_penalty),
            frequency_penalty=0.0 if req.frequency_penalty is None else float(req.frequency_penalty),
            dry_multiplier=coord.default_dry_multiplier if req.dry_multiplier is None else float(req.dry_multiplier),
            dry_base=coord.default_dry_base if req.dry_base is None else float(req.dry_base),
            dry_allowed_length=coord.default_dry_allowed_length if req.dry_allowed_length is None else int(req.dry_allowed_length),
            dry_penalty_last_n=coord.default_dry_penalty_last_n if req.dry_penalty_last_n is None else int(req.dry_penalty_last_n),
            loop_breaker=coord.default_loop_breaker if req.loop_breaker is None else bool(req.loop_breaker),
            max_thinking_tokens=coord.default_max_thinking_tokens if req.max_thinking_tokens is None else int(req.max_thinking_tokens),
        )
        cmpl_id, created = f"chatcmpl-{int(time.time() * 1000)}", int(time.time())

        if req.stream:
            stream_q: asyncio.Queue = asyncio.Queue()
            active_req, _fut = coord.submit_generate(prompt_ids, stream_q=stream_q, **gen_kw)

            def _chunk(delta: Dict[str, Any], fin: Optional[str] = None, extra: Optional[Dict[str, Any]] = None) -> str:
                obj = {"id": cmpl_id, "object": "chat.completion.chunk", "created": created, "model": req.model, "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]}
                if extra: obj.update(extra)
                return f"data: {json.dumps(obj)}\n\n"

            async def sse_events():
                try:
                    yield _chunk({"role": "assistant"})
                    while True:
                        ev = await stream_q.get()
                        if "error" in ev: yield f"data: {json.dumps({'error': {'message': ev['error']}})}\n\n"; break
                        if "reasoning" in ev: yield _chunk({"reasoning_content": ev["reasoning"]})
                        if "content" in ev: yield _chunk({"content": ev["content"]})
                        if "tool_call" in ev: yield _chunk({"tool_calls": [ev["tool_call"]]})
                        if ev.get("done"):
                            usage, metrics = _usage_metrics(ev["res"])
                            yield _chunk({}, ev["res"]["finish_reason"], {"usage": usage, "metrics": metrics})
                            yield "data: [DONE]\n\n"; break
                finally:
                    if not active_req.finished: coord.cancel_request(active_req)

            return StreamingResponse(sse_events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

        active_req, fut = coord.submit_generate(prompt_ids, **gen_kw)
        try:
            res = await fut
        except asyncio.CancelledError:
            coord.cancel_request(active_req); raise
        msg_out: Dict[str, Any] = {"role": "assistant", "content": res["text"]}
        if res.get("reasoning_content"): msg_out["reasoning_content"] = res["reasoning_content"]
        if res.get("tool_calls"): msg_out["tool_calls"] = [{"id": tc["id"], "type": "function", "function": tc["function"]} for tc in res["tool_calls"]]
        usage, metrics = _usage_metrics(res)
        return {"id": cmpl_id, "object": "chat.completion", "created": created, "model": req.model, "choices": [{"index": 0, "message": msg_out, "finish_reason": res["finish_reason"]}], "usage": usage, "metrics": metrics}

    @app.post("/bench")
    async def bench(req: BenchReq):
        if req.use_chat_template:
            prompt_ids, _ = _render_chat_tokens([{"role": "user", "content": req.prompt}], None, False if req.reasoning_effort == "off" else None, req.reasoning_effort)
        else:
            prompt_ids = [int(x) for x in coord.tokenizer.encode(req.prompt)]
        if len(prompt_ids) >= MAX_CONTEXT_TOKENS:
            raise HTTPException(status_code=400, detail=f"context_length_exceeded: {len(prompt_ids)} >= {MAX_CONTEXT_TOKENS}")
        eff_max = max(1, min(int(req.max_tokens), MAX_CONTEXT_TOKENS - len(prompt_ids)))
        eff_chunk = coord.default_prefill_chunk if req.prefill_chunk is None else int(req.prefill_chunk)
        active_req, fut = coord.submit_generate(
            prompt_ids, max_tokens=eff_max, temperature=req.temperature,
            draft_k=coord.default_draft_k if req.draft_k is None else int(req.draft_k),
            min_cum_prob=req.min_cum_prob,
            wire_int8=coord.default_wire_int8 if req.wire_int8 is None else bool(req.wire_int8),
            prefill_chunk=max(1, min(eff_chunk, 1024)),
            fast_verify=req.fast_verify, parse_channels=False, collect_logprobs=req.collect_logprobs, force_tokens=req.force_tokens,
        )
        try:
            return await fut
        except asyncio.CancelledError:
            coord.cancel_request(active_req); raise

    return app

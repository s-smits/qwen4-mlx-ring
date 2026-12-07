"""Apple Neural Engine (ANE) prefill & decode offload for Qwen4-35B-A3B.

Prefill (`L >= 256`, SRAM-resident <= 32 MiB `S=256` FP16 MIL graphs across all 40 layers):
  - GDN layers: ANE computes `in_proj_qkv` (2048 -> 8192, 32 MiB) asynchronously in parallel
    with MLX GPU computing `in_proj_z + in_proj_b + in_proj_a` (2048 -> 4160).
  - QSA layers: ANE computes `q_proj` (2048 -> 8192, 32 MiB) asynchronously in parallel with
    MLX GPU computing `k_proj + v_proj + index_qk_proj` (2048 -> 1664).
  - MoE MLP (all layers): ANE computes fused `sigmoid(shared_expert_gate(x)) * shared_expert(x)`
    (6 MiB FP16) asynchronously in parallel with MLX GPU computing the 256-expert routed MoE.
  - Decode (`T < 256`) stays 100% on Metal GPU (Zinc MoE / fused command buffers) with zero
    mid-layer sync overhead.

Environment controls:
  - QWEN4_ANE: "auto" (default: enabled on all Apple Silicon nodes, `min_tokens=256`, +0-3 MiB RSS),
               "1"/"all", or "0"/"off" (disable).
  - QWEN4_ANE_MIN_TOKENS: minimum prefill chunk length to dispatch to ANE (default 256 on all ranks;
                          L=128 stays on Metal GPU where it is ~22-24 ms faster).
  - QWEN4_ANE_DECODE: "auto" (default: compiles Rank-0 full-248,320-vocab 4-bit LUT4+scale
                      draft_lm_head on >=12 GiB nodes; auto-engages cross-micro-batch overlap
                      with 10L coda on macOS 27+ fast single-conv, low-latency Ethernet <35 ms,
                      or saturated pipelines >=5 slots / r0_q >= 45 ms),
                      "1"/"force" (always overlap when queued), or "0"/"off" (disable).
"""
from __future__ import annotations

import atexit
import ctypes
import hashlib
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

from cluster_config import env_int, env_str, get_cluster_config


def _load_ane_lib() -> Optional[ctypes.CDLL]:
    p = Path(__file__).resolve().parent / "libane_bridge.dylib"
    if not p.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(p))
        lib.ane_init.restype = ctypes.c_int
        lib.ane_build_linear.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.ane_build_linear.restype = ctypes.c_void_p
        if hasattr(lib, "ane_build_shared_expert"):
            lib.ane_build_shared_expert.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.ane_build_shared_expert.restype = ctypes.c_void_p
        lib.ane_eval_bf16_sync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.ane_eval_bf16_sync.restype = ctypes.c_int
        lib.ane_eval_bf16_async.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.ane_eval_bf16_async.restype = ctypes.c_int
        lib.ane_wait.argtypes = [ctypes.c_void_p]
        lib.ane_wait.restype = ctypes.c_int
        lib.ane_free.argtypes = [ctypes.c_void_p]
        if hasattr(lib, "ane_build_vocab_lut4"):
            lib.ane_quantize_lut4_f16.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.ane_build_vocab_lut4.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ]
            lib.ane_build_vocab_lut4.restype = ctypes.c_void_p
            lib.ane_vocab_argmax_async.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            lib.ane_vocab_argmax_async.restype = ctypes.c_int
            lib.ane_vocab_poll.argtypes = [ctypes.c_void_p]
            lib.ane_vocab_poll.restype = ctypes.c_int
            lib.ane_vocab_wait.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
            lib.ane_vocab_wait.restype = ctypes.c_int
            lib.ane_vocab_free.argtypes = [ctypes.c_void_p]
        if lib.ane_init() != 1:
            return None
        return lib
    except Exception:
        return None


def _dequant_fused_f16(fused_tuple: tuple) -> np.ndarray:
    w, s, b = fused_tuple[0], fused_tuple[1], fused_tuple[2]
    ints = [v for v in fused_tuple[3:] if isinstance(v, int)]
    wf = mx.dequantize(w, s, b, group_size=ints[0], bits=ints[1])
    w16 = mx.contiguous(wf.astype(mx.float16))
    mx.eval(w16)
    return np.asarray(w16, dtype=np.float16).copy()


def _dequant_linear_f16(mod: Any) -> np.ndarray:
    if hasattr(mod, "scales"):
        wf = mx.dequantize(
            mod.weight, mod.scales, getattr(mod, "biases", None),
            group_size=mod.group_size, bits=mod.bits, mode=getattr(mod, "mode", "affine"),
        )
    else:
        wf = mod.weight
    w16 = mx.contiguous(wf.astype(mx.float16))
    mx.eval(w16)
    return np.asarray(w16, dtype=np.float16).copy()


def _make_routed_only_mlp(raw_mlp: Any):
    def _routed(x: mx.array) -> mx.array:
        gates = mx.softmax(raw_mlp.gate(x), axis=-1, precise=True)
        k = raw_mlp.top_k
        inds = mx.argpartition(gates, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if raw_mlp.norm_topk_prob:
            scores = scores / mx.sum(scores, axis=-1, keepdims=True)
        y = raw_mlp.switch_mlp(x, inds)
        return (y * scores[..., None]).sum(axis=-2).astype(x.dtype)
    return mx.compile(_routed)


class AneStageOffload:
    """Manages compiled S=256 ANE prefill kernels (GDN qkv, QSA q_proj, fused SharedExpert)."""

    def __init__(self, rank: int, min_tokens: int, lib: ctypes.CDLL) -> None:
        self.rank = int(rank)
        self.min_tokens = int(min_tokens)
        self._lib = lib
        self._handles: List[int] = []
        self._buffers: List[np.ndarray] = []
        self.calls = 0
        self.se_kernels = 0
        self.compile_s = 0.0
        self.enabled = False
        atexit.register(self.close)

    def active_for_seq(self, batch: int, seq_len: int) -> bool:
        return self.enabled and batch == 1 and seq_len >= self.min_tokens and (seq_len & 7) == 0

    def _mk_split_proj(
        self, idx: int, handle: int, buf: np.ndarray, qdim: int, sp: List[int],
        gpu_tail: tuple, box: Dict[str, Any], orig: Any,
    ):
        eng = self

        class _AneSplitProjProxy:
            _ane_active = staticmethod(eng.active_for_seq)

            def __call__(self_p, x: mx.array) -> mx.array:
                B, T = int(x.shape[0]), int(x.shape[1])
                if eng.active_for_seq(B, T) and x.dtype == mx.bfloat16:
                    if box["x"] is not x:
                        xc = mx.contiguous(x)
                        mx.eval(xc)
                        xu = np.asarray(xc.view(mx.uint16)).reshape(T, 2048)
                        if T <= 256:
                            eng._lib.ane_eval_bf16_async(handle, xu.ctypes.data, buf.ctypes.data, T)
                            tail = mx.quantized_matmul(
                                xc, gpu_tail[0], gpu_tail[1], gpu_tail[2],
                                transpose=True, group_size=gpu_tail[3], bits=gpu_tail[4], mode=gpu_tail[5],
                            )
                            mx.async_eval(tail)
                            if eng._lib.ane_wait(handle) != 0:
                                return orig(x)
                            head_out = mx.array(buf[:T].copy(), dtype=mx.uint16).view(mx.bfloat16).reshape(1, T, qdim)
                        else:
                            s0 = np.ascontiguousarray(xu[:256])
                            eng._lib.ane_eval_bf16_async(handle, s0.ctypes.data, buf.ctypes.data, 256)
                            tail = mx.quantized_matmul(
                                xc, gpu_tail[0], gpu_tail[1], gpu_tail[2],
                                transpose=True, group_size=gpu_tail[3], bits=gpu_tail[4], mode=gpu_tail[5],
                            )
                            mx.async_eval(tail)
                            if eng._lib.ane_wait(handle) != 0:
                                return orig(x)
                            chunks_q = [mx.array(buf.copy(), dtype=mx.uint16).view(mx.bfloat16).reshape(1, 256, qdim)]
                            for off in range(256, T, 256):
                                n = min(256, T - off)
                                sn = np.ascontiguousarray(xu[off : off + n])
                                if eng._lib.ane_eval_bf16_sync(handle, sn.ctypes.data, buf.ctypes.data, n) != 0:
                                    return orig(x)
                                chunks_q.append(mx.array(buf[:n].copy(), dtype=mx.uint16).view(mx.bfloat16).reshape(1, n, qdim))
                            head_out = mx.concatenate(chunks_q, axis=1)
                        eng.calls += 1
                        s1_i, s2_i = sp[1] - sp[0], sp[2] - sp[0]
                        box["x"] = x
                        box["parts"] = (head_out, tail[..., :s1_i], tail[..., s1_i:s2_i], tail[..., s2_i:])
                        box["rem"] = 4
                    out = box["parts"][idx]
                    box["rem"] -= 1
                    if box["rem"] <= 0:
                        box["x"] = None
                        box["parts"] = None
                    return out
                return orig(x)

        return _AneSplitProjProxy()

    def attach_layers(self, layers: List[Any]) -> int:
        t0 = time.perf_counter()
        n_attached = 0
        has_se_api = hasattr(self._lib, "ane_build_shared_expert")
        for layer in layers:
            if layer.is_linear:
                gdn = layer["linear_attn"]
                fq4 = getattr(gdn, "_fused_qkvzba", None)
                if fq4 is not None:
                    wq = _dequant_fused_f16(fq4)
                    sp = fq4[3]
                    qdim = int(sp[0])
                    w_part = np.ascontiguousarray(wq[:qdim])
                    h = self._lib.ane_build_linear(2048, qdim, 256, w_part.ctypes.data)
                    if h:
                        self._handles.append(h)
                        w_c, s_c, b_c, _, gs, bits, mode = fq4
                        gz = (w_c[qdim:], s_c[qdim:], b_c[qdim:] if b_c is not None else None, gs, bits, mode)
                        b0 = np.empty((256, qdim), dtype=np.uint16)
                        self._buffers.append(b0)
                        box: Dict[str, Any] = {"x": None, "parts": None, "rem": 0}
                        gdn.in_proj_qkv = self._mk_split_proj(0, h, b0, qdim, sp, gz, box, gdn.in_proj_qkv)
                        gdn.in_proj_z = self._mk_split_proj(1, h, b0, qdim, sp, gz, box, gdn.in_proj_z)
                        gdn.in_proj_b = self._mk_split_proj(2, h, b0, qdim, sp, gz, box, gdn.in_proj_b)
                        gdn.in_proj_a = self._mk_split_proj(3, h, b0, qdim, sp, gz, box, gdn.in_proj_a)
                        n_attached += 1
            elif "self_attn" in layer:
                qsa = getattr(layer["self_attn"], "_attn", layer["self_attn"])
                fq4 = getattr(qsa, "_fused_qkvi", None)
                if fq4 is not None:
                    wq = _dequant_fused_f16(fq4)
                    sp = fq4[3]
                    qdim = int(sp[0])
                    w_part = np.ascontiguousarray(wq[:qdim])
                    h = self._lib.ane_build_linear(2048, qdim, 256, w_part.ctypes.data)
                    if h:
                        self._handles.append(h)
                        w_c, s_c, b_c, _, gs, bits, mode = fq4
                        gkvi = (w_c[qdim:], s_c[qdim:], b_c[qdim:] if b_c is not None else None, gs, bits, mode)
                        b0 = np.empty((256, qdim), dtype=np.uint16)
                        self._buffers.append(b0)
                        box_q: Dict[str, Any] = {"x": None, "parts": None, "rem": 0}
                        qsa.q_proj = self._mk_split_proj(0, h, b0, qdim, sp, gkvi, box_q, qsa.q_proj)
                        qsa.k_proj = self._mk_split_proj(1, h, b0, qdim, sp, gkvi, box_q, qsa.k_proj)
                        qsa.v_proj = self._mk_split_proj(2, h, b0, qdim, sp, gkvi, box_q, qsa.v_proj)
                        qsa.indexer.index_qk_proj = self._mk_split_proj(3, h, b0, qdim, sp, gkvi, box_q, qsa.indexer.index_qk_proj)
                        n_attached += 1

            raw_mlp = getattr(layer, "_raw_mlp", None)
            if raw_mlp is None and "mlp" in layer and hasattr(layer["mlp"], "shared_expert"):
                raw_mlp = layer["mlp"]
            if has_se_api and raw_mlp is not None and hasattr(raw_mlp, "shared_expert") and hasattr(raw_mlp, "shared_expert_gate"):
                se = raw_mlp.shared_expert
                wg = _dequant_linear_f16(se.gate_proj)
                wu = _dequant_linear_f16(se.up_proj)
                wd = _dequant_linear_f16(se.down_proj)
                ws = _dequant_linear_f16(raw_mlp.shared_expert_gate)
                cin_se, ch_se = int(wg.shape[1]), int(wg.shape[0])
                h_se = self._lib.ane_build_shared_expert(
                    cin_se, ch_se, 256, wg.ctypes.data, wu.ctypes.data, wd.ctypes.data, ws.ctypes.data,
                )
                if h_se:
                    self._handles.append(h_se)
                    b_se = np.empty((256, cin_se), dtype=np.uint16)
                    self._buffers.append(b_se)
                    orig_mlp = layer["mlp"]
                    routed_fn = _make_routed_only_mlp(raw_mlp)
                    eng = self

                    def _mk_se_mlp(_h: int, _b: np.ndarray, _c: int, _rf: Any, _orig: Any):
                        def _fn(x: mx.array) -> mx.array:
                            B, T = int(x.shape[0]), int(x.shape[1])
                            if eng.active_for_seq(B, T) and x.dtype == mx.bfloat16:
                                xc = mx.contiguous(x)
                                mx.eval(xc)
                                xu = np.asarray(xc.view(mx.uint16)).reshape(T, _c)
                                if T <= 256:
                                    eng._lib.ane_eval_bf16_async(_h, xu.ctypes.data, _b.ctypes.data, T)
                                    rout = _rf(xc)
                                    mx.async_eval(rout)
                                    if eng._lib.ane_wait(_h) != 0:
                                        return _orig(x)
                                    se_y = mx.array(_b[:T].copy(), dtype=mx.uint16).view(mx.bfloat16).reshape(1, T, _c)
                                else:
                                    s0 = np.ascontiguousarray(xu[:256])
                                    eng._lib.ane_eval_bf16_async(_h, s0.ctypes.data, _b.ctypes.data, 256)
                                    rout = _rf(xc)
                                    mx.async_eval(rout)
                                    if eng._lib.ane_wait(_h) != 0:
                                        return _orig(x)
                                    chunks = [mx.array(_b.copy(), dtype=mx.uint16).view(mx.bfloat16).reshape(1, 256, _c)]
                                    for off in range(256, T, 256):
                                        n = min(256, T - off)
                                        sn = np.ascontiguousarray(xu[off : off + n])
                                        if eng._lib.ane_eval_bf16_sync(_h, sn.ctypes.data, _b.ctypes.data, n) != 0:
                                            return _orig(x)
                                        chunks.append(mx.array(_b[:n].copy(), dtype=mx.uint16).view(mx.bfloat16).reshape(1, n, _c))
                                    se_y = mx.concatenate(chunks, axis=1)
                                eng.calls += 1
                                return rout + se_y
                            return _orig(x)
                        return _fn

                    layer["mlp"] = _mk_se_mlp(h_se, b_se, cin_se, routed_fn, orig_mlp)
                    self.se_kernels += 1
                    n_attached += 1

        self.compile_s = time.perf_counter() - t0
        self.enabled = n_attached > 0
        return n_attached

    def stats(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "kernels": len(self._handles),
            "se_kernels": self.se_kernels,
            "min_tokens": self.min_tokens,
            "calls": self.calls,
            "compile_s": round(self.compile_s, 2),
        }

    def close(self) -> None:
        self.enabled = False
        handles, self._handles = self._handles, []
        self._buffers.clear()
        for h in handles:
            try:
                self._lib.ane_free(h)
            except Exception:
                pass


def attach_ane_offload(model: Any) -> Optional[AneStageOffload]:
    """Optionally compile and bind M1+ ANE prefill offload kernels to a Qwen4StageModel."""
    ane_cfg = get_cluster_config().ane
    mode = env_str("QWEN4_ANE", ane_cfg.prefill_mode).lower()
    if mode in ("0", "false", "no", "off"):
        return None

    lib = _load_ane_lib()
    if lib is None:
        return None

    rank = int(getattr(model, "rank", 0))
    min_toks = env_int("QWEN4_ANE_MIN_TOKENS", ane_cfg.prefill_min_tokens)
    layers = model.coda_layers if rank == 0 else model.layers
    eng = AneStageOffload(rank, min_toks, lib)
    n = eng.attach_layers(list(layers))
    if n <= 0:
        eng.close()
        return None
    print(f"[rank{rank}] Enabled Apple Neural Engine offload ({n} S=256 kernels [{eng.se_kernels} SE], min_tokens={min_toks}, compiled in {eng.compile_s:.2f}s)", flush=True)
    return eng


def _fit_kmeans16_1d(vals: np.ndarray, iters: int = 12) -> np.ndarray:
    sub = vals[:: max(1, vals.size // 350000)]
    c = np.quantile(sub, np.linspace(0.002, 0.998, 16)).astype(np.float32)
    for _ in range(iters):
        mids = 0.5 * (c[:-1] + c[1:])
        idx = np.searchsorted(mids, sub)
        for j in range(16):
            m = idx == j
            if m.any():
                c[j] = float(sub[m].mean())
    return np.sort(c).astype(np.float32)


def _dequant_lm_head_chunk_f16(head: Any, r0: int, r1: int) -> np.ndarray:
    if hasattr(head, "scales"):
        wf = mx.dequantize(
            head.weight[r0:r1], head.scales[r0:r1],
            head.biases[r0:r1] if head.biases is not None else None,
            group_size=head.group_size, bits=head.bits, mode=getattr(head, "mode", "affine"),
        )
        w16 = mx.contiguous(wf.astype(mx.float16))
    else:
        w16 = mx.contiguous(head.weight[r0:r1].astype(mx.float16))
    mx.eval(w16)
    return np.asarray(w16, dtype=np.float16).copy()


def _load_or_build_lut4_vocab(
    head: Any, lib: ctypes.CDLL, cache_dir: Path
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int, bool]:
    V = int(head.weight.shape[0])
    C = int(head.scales.shape[1] * head.group_size) if hasattr(head, "scales") else int(head.weight.shape[1])
    # Fingerprint first & last rows for cache safety
    r_first = _dequant_lm_head_chunk_f16(head, 0, min(64, V))
    r_last = _dequant_lm_head_chunk_f16(head, max(0, V - 64), V)
    fp = hashlib.sha256(f"{V}x{C}:".encode() + r_first.tobytes() + r_last.tobytes()).hexdigest()[:12]
    cache_path = cache_dir / f"ane_dlm_km16_{V}x{C}_{fp}.bin"
    lut_bytes = 16 * 2
    sc_bytes = V * 2
    idx_bytes = V * (C // 2)
    expected_sz = lut_bytes + sc_bytes + idx_bytes

    if cache_path.is_file() and cache_path.stat().st_size == expected_sz:
        raw = cache_path.read_bytes()
        lut16_f16 = np.frombuffer(raw[:lut_bytes], dtype=np.float16).copy()
        sc_f16 = np.frombuffer(raw[lut_bytes : lut_bytes + sc_bytes], dtype=np.float16).copy()
        idx_packed = np.frombuffer(raw[lut_bytes + sc_bytes :], dtype=np.uint8).copy()
        return lut16_f16, sc_f16, idx_packed, V, C, True

    # Pass 1: fit global 16-centroid 1D k-means LUT on ~2,048 evenly spaced rows
    step = max(1, V // 2048)
    samples = []
    for r in range(0, V, step * 64):
        ch = _dequant_lm_head_chunk_f16(head, r, min(V, r + 64)).astype(np.float32)
        rms = np.maximum(np.sqrt(np.mean(ch * ch, axis=1, keepdims=True)) * 3.0, 1e-6)
        samples.append((ch / rms).ravel())
    lut16_f32 = _fit_kmeans16_1d(np.concatenate(samples), iters=12)
    lut16_f16 = np.ascontiguousarray(lut16_f32.astype(np.float16))
    lut16_f32_c = np.ascontiguousarray(lut16_f16.astype(np.float32))

    # Pass 2: chunked multi-core C quantization into packed uint4 + per-row fp16 scale
    idx_packed = np.empty((V, C // 2), dtype=np.uint8)
    sc_f16 = np.empty((V,), dtype=np.float16)
    chunk_rows = 16384
    for r0 in range(0, V, chunk_rows):
        r1 = min(V, r0 + chunk_rows)
        w16 = _dequant_lm_head_chunk_f16(head, r0, r1)
        lib.ane_quantize_lut4_f16(
            w16.ctypes.data, r1 - r0, C, lut16_f32_c.ctypes.data,
            idx_packed[r0:r1].ctypes.data, sc_f16[r0:r1].ctypes.data,
        )
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            f.write(lut16_f16.tobytes())
            f.write(sc_f16.tobytes())
            f.write(idx_packed.tobytes())
        os.replace(tmp, cache_path)
    except Exception:
        pass
    return lut16_f16, sc_f16, idx_packed.reshape(-1), V, C, False


class AneVocabDraft:
    """Hardware-native 4-bit LUT4+scale ANE draft_lm_head with async CPU argmax for cross-micro-batch overlap."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        handle: int,
        vocab_rows: int,
        cin: int,
        fast_path: bool,
        compile_s: float,
        force: bool,
        *,
        net_threshold_ms: float = 35.0,
        min_inflight_batches: int = 5,
        r0_q_threshold_ms: float = 45.0,
    ) -> None:
        self._lib = lib
        self._handle = int(handle)
        self.vocab_rows = int(vocab_rows)
        self.cin = int(cin)
        self.is_fast_os = bool(fast_path)
        self.mode_label = "1x248k" if fast_path else "1x16x16k"
        self.compile_s = float(compile_s)
        self.force = bool(force)
        self.net_threshold_ms = float(net_threshold_ms)
        self.min_inflight_batches = max(1, int(min_inflight_batches))
        self.r0_q_threshold_ms = float(r0_q_threshold_ms)
        self.calls = 0
        self._in_flight = False
        self._in_flight_B = 0
        self._out_buf = np.zeros((32,), dtype=np.int32)
        atexit.register(self.close)

    def should_overlap(
        self,
        has_queued_batch: bool,
        net_ms_ema: float,
        r0_q_ms_ema: float = 0.0,
        inflight_batches: int = 0,
    ) -> bool:
        if not self._handle or not has_queued_batch:
            return False
        if self.force or self.is_fast_os:
            return True
        # Thresholds come from configs/<profile>.json (wifi: net<35ms | inf>=5 | r0_q>=45ms;
        # ethernet: net<35ms | inf>=2 | r0_q>=15ms so ANE engages immediately at conc>=8).
        if net_ms_ema > 0.0 and net_ms_ema < self.net_threshold_ms:
            return True
        return inflight_batches >= self.min_inflight_batches or r0_q_ms_ema >= self.r0_q_threshold_ms

    def submit_argmax_async(self, head_in_2d: mx.array) -> bool:
        if not self._handle or self._in_flight:
            return False
        B = int(head_in_2d.shape[0])
        if B <= 0 or B > 32 or head_in_2d.dtype != mx.bfloat16:
            return False
        xc = mx.contiguous(head_in_2d)
        mx.eval(xc)
        xu = np.asarray(xc.view(mx.uint16)).reshape(B, self.cin)
        rc = self._lib.ane_vocab_argmax_async(self._handle, xu.ctypes.data, B)
        if rc != 0:
            return False
        self._in_flight = True
        self._in_flight_B = B
        self.calls += 1
        return True

    def poll(self) -> bool:
        if not self._in_flight or not self._handle:
            return True
        return bool(self._lib.ane_vocab_poll(self._handle))

    def wait(self) -> Optional[List[int]]:
        if not self._in_flight or not self._handle:
            return None
        B = self._in_flight_B
        rc = self._lib.ane_vocab_wait(self._handle, self._out_buf.ctypes.data, B)
        self._in_flight = False
        self._in_flight_B = 0
        if rc != 0:
            return None
        return [int(self._out_buf[i]) for i in range(B)]

    def stats(self) -> Dict[str, Any]:
        return {
            "enabled": bool(self._handle),
            "mode": self.mode_label,
            "fast_os": self.is_fast_os,
            "force": self.force,
            "calls": self.calls,
            "compile_s": round(self.compile_s, 2),
        }

    def close(self) -> None:
        h, self._handle = self._handle, 0
        self._in_flight = False
        if h:
            try:
                self._lib.ane_vocab_free(h)
            except Exception:
                pass


def attach_ane_vocab_draft(model: Any) -> Optional[AneVocabDraft]:
    """Optionally compile the Rank-0 4-bit LUT4+scale ANE draft_lm_head for cross-micro-batch decode overlap."""
    ane_cfg = get_cluster_config().ane
    mode = env_str("QWEN4_ANE_DECODE", ane_cfg.decode_mode).lower()
    if mode in ("0", "false", "no", "off"):
        return None
    if int(getattr(model, "rank", -1)) != 0:
        return None
    orig_head = getattr(model, "lm_head", None)
    if orig_head is None or getattr(model, "draft_lm_head", None) is None:
        return None
    force = mode in ("1", "true", "yes", "on", "force")
    if not force:
        try:
            ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3)
        except Exception:
            ram_gb = 0.0
        if ram_gb < 11.5:
            return None

    lib = _load_ane_lib()
    if lib is None or not hasattr(lib, "ane_build_vocab_lut4"):
        return None

    t0 = time.perf_counter()
    cache_dir = Path.home() / ".qwen4-cluster" / "cache"
    lut16_f16, sc_f16, idx_packed, V, C, from_cache = _load_or_build_lut4_vocab(orig_head, lib, cache_dir)
    fast_flag = ctypes.c_int(0)
    h = lib.ane_build_vocab_lut4(
        C, V, idx_packed.ctypes.data, lut16_f16.ctypes.data, sc_f16.ctypes.data, ctypes.byref(fast_flag),
    )
    del idx_packed, sc_f16, lut16_f16
    if not h:
        return None
    compile_s = time.perf_counter() - t0
    eng = AneVocabDraft(
        lib, h, V, C, bool(fast_flag.value), compile_s, force=force,
        net_threshold_ms=ane_cfg.decode_net_threshold_ms,
        min_inflight_batches=ane_cfg.decode_min_inflight_batches,
        r0_q_threshold_ms=ane_cfg.decode_r0_q_threshold_ms,
    )
    src = "cache" if from_cache else "fresh-km16"
    print(
        f"[rank0] Enabled ANE LUT4+scale draft_lm_head ({eng.mode_label}, V={V}, {src}, force={force}, "
        f"trig=net<{eng.net_threshold_ms:.0f}ms|inf>={eng.min_inflight_batches}|q>={eng.r0_q_threshold_ms:.0f}ms, ready in {compile_s:.2f}s)",
        flush=True,
    )
    return eng

"""Apple Neural Engine (ANE) prefill projection offload for Qwen4-35B-A3B.

Offloads SRAM-resident layer input projections during prefill while overlapping GPU compute:
  - GDN layers: ANE computes `in_proj_qkv` (2048 -> 8192, 32 MiB) asynchronously in parallel
    with MLX GPU computing `in_proj_z + in_proj_b + in_proj_a` (2048 -> 4160).
  - QSA layers: ANE computes fused `q_proj + k_proj + v_proj + index_qk_proj` (2048 -> 9856).
  - Eliminates the redundant end-of-layer `mx.eval` when ANE is active so each layer keeps a
    single GPU sync boundary (matching the GPU-only baseline's Metal command-buffer cadence).

Environment controls:
  - QWEN4_ANE: "auto" (default: enabled on >=12 GiB RAM nodes so 8 GB nodes preserve headroom),
               "1"/"all" (enable on any node), or "0"/"off" (disable).
  - QWEN4_ANE_MIN_TOKENS: minimum prefill chunk length to dispatch to ANE (default 128 on
                          Rank 0 where L=128 won 5/5 paired trials; 256 on other ranks).
"""
from __future__ import annotations

import atexit
import ctypes
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlx.core as mx
import numpy as np


def _load_ane_lib() -> Optional[ctypes.CDLL]:
    p = Path(__file__).resolve().parent / "libane_bridge.dylib"
    if not p.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(p))
        lib.ane_init.restype = ctypes.c_int
        lib.ane_build_linear.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.ane_build_linear.restype = ctypes.c_void_p
        lib.ane_eval_bf16_sync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.ane_eval_bf16_sync.restype = ctypes.c_int
        lib.ane_eval_bf16_async.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.ane_eval_bf16_async.restype = ctypes.c_int
        lib.ane_wait.argtypes = [ctypes.c_void_p]
        lib.ane_wait.restype = ctypes.c_int
        lib.ane_free.argtypes = [ctypes.c_void_p]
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


class AneStageOffload:
    """Manages compiled S=256 ANE linear kernels for a single Qwen4StageModel rank."""

    def __init__(self, rank: int, min_tokens: int, lib: ctypes.CDLL) -> None:
        self.rank = int(rank)
        self.min_tokens = int(min_tokens)
        self._lib = lib
        self._handles: List[int] = []
        self._buffers: List[np.ndarray] = []
        self.calls = 0
        self.compile_s = 0.0
        self.enabled = False
        atexit.register(self.close)

    def active_for_seq(self, batch: int, seq_len: int) -> bool:
        return self.enabled and batch == 1 and seq_len >= self.min_tokens and (seq_len & 7) == 0

    def attach_layers(self, layers: List[Any]) -> int:
        t0 = time.perf_counter()
        n_attached = 0
        for layer in layers:
            if layer.is_linear:
                gdn = layer["linear_attn"]
                fq4 = getattr(gdn, "_fused_qkvzba", None)
                if fq4 is None:
                    continue
                wq = _dequant_fused_f16(fq4)
                sp = fq4[3]
                qdim = int(sp[0])
                w_part = np.ascontiguousarray(wq[:qdim])
                h = self._lib.ane_build_linear(2048, qdim, 256, w_part.ctypes.data)
                if not h:
                    continue
                self._handles.append(h)
                w_c, s_c, b_c, _, gs, bits, mode = fq4
                gz = (w_c[qdim:], s_c[qdim:], b_c[qdim:] if b_c is not None else None, gs, bits, mode)
                b0 = np.empty((256, qdim), dtype=np.uint16)
                self._buffers.append(b0)
                box: Dict[str, Any] = {"id": None, "parts": None}
                eng = self

                def _mk_gdn(_idx: int, _h: int, _b0: np.ndarray, _qd: int, _sp: List[int], _gz: tuple, _bx: Dict[str, Any], _orig: Any):
                    class _AneGDNProxy:
                        def __call__(self_p, x: mx.array) -> mx.array:
                            B, T = int(x.shape[0]), int(x.shape[1])
                            if eng.active_for_seq(B, T) and x.dtype == mx.bfloat16:
                                if _bx["id"] != id(x):
                                    xc = mx.contiguous(x)
                                    mx.eval(xc)
                                    xu = np.asarray(xc.view(mx.uint16)).reshape(T, 2048)
                                    if T <= 256:
                                        eng._lib.ane_eval_bf16_async(_h, xu.ctypes.data, _b0.ctypes.data, T)
                                        zba = mx.quantized_matmul(
                                            xc, _gz[0], _gz[1], _gz[2],
                                            transpose=True, group_size=_gz[3], bits=_gz[4], mode=_gz[5],
                                        )
                                        mx.async_eval(zba)
                                        if eng._lib.ane_wait(_h) != 0:
                                            return _orig(x)
                                        qkv = mx.array(_b0[:T], dtype=mx.uint16).view(mx.bfloat16).reshape(1, T, _qd)
                                    else:
                                        s0 = np.ascontiguousarray(xu[:256])
                                        eng._lib.ane_eval_bf16_async(_h, s0.ctypes.data, _b0.ctypes.data, 256)
                                        zba = mx.quantized_matmul(
                                            xc, _gz[0], _gz[1], _gz[2],
                                            transpose=True, group_size=_gz[3], bits=_gz[4], mode=_gz[5],
                                        )
                                        mx.async_eval(zba)
                                        if eng._lib.ane_wait(_h) != 0:
                                            return _orig(x)
                                        chunks_q = [mx.array(_b0.copy(), dtype=mx.uint16).view(mx.bfloat16).reshape(1, 256, _qd)]
                                        for off in range(256, T, 256):
                                            n = min(256, T - off)
                                            sn = np.ascontiguousarray(xu[off : off + n])
                                            if eng._lib.ane_eval_bf16_sync(_h, sn.ctypes.data, _b0.ctypes.data, n) != 0:
                                                return _orig(x)
                                            chunks_q.append(mx.array(_b0[:n].copy(), dtype=mx.uint16).view(mx.bfloat16).reshape(1, n, _qd))
                                        qkv = mx.concatenate(chunks_q, axis=1)
                                    eng.calls += 1
                                    s1_i, s2_i = _sp[1] - _sp[0], _sp[2] - _sp[0]
                                    _bx["id"] = id(x)
                                    _bx["parts"] = (qkv, zba[..., :s1_i], zba[..., s1_i:s2_i], zba[..., s2_i:])
                                return _bx["parts"][_idx]
                            return _orig(x)
                    return _AneGDNProxy()

                gdn.in_proj_qkv = _mk_gdn(0, h, b0, qdim, sp, gz, box, gdn.in_proj_qkv)
                gdn.in_proj_z = _mk_gdn(1, h, b0, qdim, sp, gz, box, gdn.in_proj_z)
                gdn.in_proj_b = _mk_gdn(2, h, b0, qdim, sp, gz, box, gdn.in_proj_b)
                gdn.in_proj_a = _mk_gdn(3, h, b0, qdim, sp, gz, box, gdn.in_proj_a)
                n_attached += 1
            elif "self_attn" in layer:
                qsa = getattr(layer["self_attn"], "_attn", layer["self_attn"])
                fq4 = getattr(qsa, "_fused_qkvi", None)
                if fq4 is None:
                    continue
                wq = _dequant_fused_f16(fq4)
                sp = fq4[3]
                adim = int(wq.shape[0])
                h = self._lib.ane_build_linear(2048, adim, 256, wq.ctypes.data)
                if not h:
                    continue
                self._handles.append(h)
                b0 = np.empty((256, adim), dtype=np.uint16)
                self._buffers.append(b0)
                box_q: Dict[str, Any] = {"id": None, "parts": None}
                eng = self

                def _mk_qsa(_idx: int, _h: int, _b0: np.ndarray, _ad: int, _sp: List[int], _bx: Dict[str, Any], _orig: Any):
                    class _AneQSAProxy:
                        def __call__(self_p, x: mx.array) -> mx.array:
                            B, T = int(x.shape[0]), int(x.shape[1])
                            if eng.active_for_seq(B, T) and x.dtype == mx.bfloat16:
                                if _bx["id"] != id(x):
                                    xc = mx.contiguous(x)
                                    mx.eval(xc)
                                    xu = np.asarray(xc.view(mx.uint16)).reshape(T, 2048)
                                    if T <= 256:
                                        if eng._lib.ane_eval_bf16_sync(_h, xu.ctypes.data, _b0.ctypes.data, T) != 0:
                                            return _orig(x)
                                        full = mx.array(_b0[:T], dtype=mx.uint16).view(mx.bfloat16).reshape(1, T, _ad)
                                    else:
                                        chunks_a = []
                                        for off in range(0, T, 256):
                                            n = min(256, T - off)
                                            sn = np.ascontiguousarray(xu[off : off + n])
                                            if eng._lib.ane_eval_bf16_sync(_h, sn.ctypes.data, _b0.ctypes.data, n) != 0:
                                                return _orig(x)
                                            chunks_a.append(mx.array(_b0[:n].copy(), dtype=mx.uint16).view(mx.bfloat16).reshape(1, n, _ad))
                                        full = mx.concatenate(chunks_a, axis=1)
                                    eng.calls += 1
                                    _bx["id"] = id(x)
                                    _bx["parts"] = (
                                        full[..., : _sp[0]],
                                        full[..., _sp[0] : _sp[1]],
                                        full[..., _sp[1] : _sp[2]],
                                        full[..., _sp[2] :],
                                    )
                                return _bx["parts"][_idx]
                            return _orig(x)
                    return _AneQSAProxy()

                qsa.q_proj = _mk_qsa(0, h, b0, adim, sp, box_q, qsa.q_proj)
                qsa.k_proj = _mk_qsa(1, h, b0, adim, sp, box_q, qsa.k_proj)
                qsa.v_proj = _mk_qsa(2, h, b0, adim, sp, box_q, qsa.v_proj)
                qsa.indexer.index_qk_proj = _mk_qsa(3, h, b0, adim, sp, box_q, qsa.indexer.index_qk_proj)
                n_attached += 1

        self.compile_s = time.perf_counter() - t0
        self.enabled = n_attached > 0
        return n_attached

    def stats(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "kernels": len(self._handles),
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
    mode = os.environ.get("QWEN4_ANE", "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return None
    if mode == "auto":
        try:
            ram_gb = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3)
        except Exception:
            ram_gb = 0.0
        # Auto-enable on >=12 GiB nodes (the two bottleneck stages R0/R1 in 16/16/8/8),
        # leaving 8 GB nodes with maximum wired headroom for 4x128Ki / 8x64k KV caches.
        if ram_gb < 11.5:
            return None

    lib = _load_ane_lib()
    if lib is None:
        return None

    rank = int(getattr(model, "rank", 0))
    default_min = 128 if rank == 0 else 256
    min_toks = int(os.environ.get("QWEN4_ANE_MIN_TOKENS", str(default_min)) or str(default_min))
    layers = model.coda_layers if rank == 0 else model.layers
    eng = AneStageOffload(rank, min_toks, lib)
    n = eng.attach_layers(list(layers))
    if n <= 0:
        eng.close()
        return None
    print(f"[rank{rank}] Enabled Apple Neural Engine offload ({n} S=256 kernels, min_tokens={min_toks}, compiled in {eng.compile_s:.2f}s)", flush=True)
    return eng

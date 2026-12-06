"""Low-overhead binary TCP transport for 4-Air Qwen4-35B-A3B pipeline inference over Wi-Fi.

Only ONE tensor crosses between stages per step: `h` of shape (B, L, 8192)
(4 hyper-connection streams x hidden_size 2048).
With group-64 symmetric int8 wire quantization: ~8.25 KiB per token per hop.
4 hops total (Rank 0 -> Rank 1 -> Rank 2 -> Rank 3 -> Rank 0).
"""
from __future__ import annotations

import ctypes
import os
import socket
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import numpy as np

_FAST_WIRE_LIB: Any = None
try:
    _fw_path = Path(__file__).resolve().parent / "libfast_wire.dylib"
    if _fw_path.is_file():
        _FAST_WIRE_LIB = ctypes.CDLL(str(_fw_path))
except Exception:
    _FAST_WIRE_LIB = None

# Wire message types
MSG_STEP = 1            # Forward pass (prefill, decode, verify, or inject)
MSG_RESET = 2           # Evict request caches & abort pending speculative tx
MSG_PING = 3            # Ring latency probe
MSG_PONG = 4            # Ring latency reply
MSG_RESTORE_PREFIX = 5  # Restore old req_id's prefix snapshot as aux (new_req_id)
MSG_STEP_BATCH = 6      # Batched heterogeneous-context decode step (B >= 2 requests sharing L)

# Header flags bitmask
FLAG_VERIFY = 1 << 0        # Speculative verify pass (L > 1): start SpeculativeCacheTransaction + gdn_sink
FLAG_WIRE_INT8 = 1 << 1     # Group-64 symmetric int8 wire compression for `h`
FLAG_SAVE_PREFIX = 1 << 2   # Snapshot fixed-size GDN/PLE states + QSA KV offsets after this step
FLAG_FAST_VERIFY = 1 << 3   # Use fused GEMMs (target_verify=False) while keeping exact GDN/QSA rollback
FLAG_WIRE_WHT5 = 1 << 4       # Orthogonal WHT-64 + packed symmetric 5-bit wire (~5.25 KiB/tok, -36% vs int8)
FLAG_WIRE_WHT6 = 1 << 5       # Orthogonal WHT-64 + packed symmetric 6-bit wire (~6.25 KiB/tok, -24% vs int8, 4x lower MSE)
FLAG_WIRE_WHT8 = 1 << 6       # Orthogonal WHT-64 + symmetric 8-bit wire (~8.25 KiB/tok, outlier-free int8)
FLAG_WIRE_RHT2048_5 = 1 << 7  # Full-stream RHT-2048 + packed symmetric 5-bit g128 wire (~5.13 KiB/tok, -38% vs int8)

FLAG_WIRE_ANY = FLAG_WIRE_INT8 | FLAG_WIRE_WHT5 | FLAG_WIRE_WHT6 | FLAG_WIRE_WHT8 | FLAG_WIRE_RHT2048_5

# Tensor wire dtypes
DTYPE_BF16 = 1              # raw uint16 view (2.0 B/elem)
DTYPE_FP32 = 2              # raw float32 (4.0 B/elem)
DTYPE_INT32 = 3             # raw int32 (4.0 B/elem)
DTYPE_INT8G64_BF16 = 4      # group-64 symmetric int8 + fp16 scale -> bf16 (~1.03 B/elem)
DTYPE_WHT5G64_BF16 = 5      # WHT-64 + packed symmetric int5 [-15..15] + fp16 scale -> bf16 (~0.66 B/elem)
DTYPE_WHT6G64_BF16 = 6      # WHT-64 + packed symmetric int6 [-31..31] + fp16 scale -> bf16 (~0.78 B/elem)
DTYPE_WHT8G64_BF16 = 7      # WHT-64 + symmetric int8 [-127..127] + fp16 scale -> bf16 (~1.03 B/elem)
DTYPE_INT6G64_BF16 = 8      # Un-rotated group-64 packed symmetric int6 [-31..31] + fp16 scale -> bf16 (~0.78 B/elem)
DTYPE_RHT2048_5G128_BF16 = 9 # RHT-2048 + packed int5 g128 -> bf16 (~0.64 B/elem)
DTYPE_WHT32_5G32_BF16 = 10  # In-register NEON WHT-32 + packed int5 g32 + fp16 scale (~0.69 B/elem, 22.0 KB/hop)
DTYPE_WHT32_4AG32_BF16 = 11 # In-register NEON WHT-32 + affine uint4 g32 + fp16 (scale,min) (~0.625 B/elem, 20.0 KB/hop)
DTYPE_WF_G64_BF16 = 12      # Dynamic water-filled 4-stream mHC WHT-64 g64 (4B stream-bits hdr + q + s16)

_WHT64_MX: Any = None
_WHT32_MX: Any = None
_WHT64_NP: Any = None
_RHT_SIGNS_MX: Dict[int, mx.array] = {}


def _get_wht64_np() -> np.ndarray:
    global _WHT64_NP
    if _WHT64_NP is None:
        h = np.array([[1.0]], dtype=np.float32)
        for _ in range(6):  # 2^6 = 64
            h = np.block([[h, h], [h, -h]])
        _WHT64_NP = np.ascontiguousarray(h * (1.0 / 8.0), dtype=np.float32)
    return _WHT64_NP


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> bfloat16 stored as uint16 (matches Metal/MLX)."""
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + bias) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def wire_mode_from_flags(flags: int, rank: int) -> str:
    if (flags & FLAG_WIRE_RHT2048_5) and (flags & FLAG_WIRE_WHT5) and (flags & FLAG_WIRE_WHT8):
        return "wf6554" if rank == 3 else "wf6654"
    if (flags & FLAG_WIRE_RHT2048_5) and (flags & FLAG_WIRE_WHT6) and (flags & FLAG_WIRE_WHT8):
        return "wht6" if rank == 1 else ("wf6654" if rank == 2 else "wf6554")
    if (flags & FLAG_WIRE_RHT2048_5) and (flags & FLAG_WIRE_WHT5) and (flags & FLAG_WIRE_INT8):
        return "wf6554"
    if (flags & FLAG_WIRE_RHT2048_5) and (flags & FLAG_WIRE_WHT5) and (flags & FLAG_WIRE_WHT6):
        return "wht6" if rank == 1 else "wht32_5"
    if (flags & FLAG_WIRE_RHT2048_5) and (flags & FLAG_WIRE_WHT5):
        return "wht32_4a" if rank == 3 else "wht32_5"
    if (flags & FLAG_WIRE_RHT2048_5) and (flags & FLAG_WIRE_WHT6):
        return "wht6" if rank == 1 else ("wht32_5" if rank == 2 else "wht32_4a")
    if (flags & FLAG_WIRE_RHT2048_5) and (flags & FLAG_WIRE_WHT8):
        return "wht32_4a"
    if (flags & FLAG_WIRE_RHT2048_5) and (flags & FLAG_WIRE_INT8):
        return "wht32_5"
    if (flags & FLAG_WIRE_WHT5) and (flags & FLAG_WIRE_WHT6) and (flags & FLAG_WIRE_WHT8):
        return "wht6" if rank == 1 else "wht5"
    if (flags & FLAG_WIRE_WHT5) and (flags & FLAG_WIRE_WHT6) and (flags & FLAG_WIRE_INT8):
        return "wht6" if rank == 2 else "wht5"
    if (flags & FLAG_WIRE_WHT5) and (flags & FLAG_WIRE_WHT8):
        return "wht5" if rank == 3 else "wht6"
    if (flags & FLAG_WIRE_WHT8) and (flags & FLAG_WIRE_INT8):
        return "int6" if rank == 3 else "wht6"
    if (flags & FLAG_WIRE_WHT5) and (flags & FLAG_WIRE_INT8):
        return "int8" if rank == 3 else "wht5"
    if (flags & FLAG_WIRE_WHT6) and (flags & FLAG_WIRE_INT8):
        return "int8" if rank == 3 else "wht6"
    if (flags & FLAG_WIRE_WHT5) and (flags & FLAG_WIRE_WHT6):
        return "wht6" if rank == 3 else "wht5"
    if (flags & FLAG_WIRE_WHT6) and (flags & FLAG_WIRE_WHT8):
        return "wht5" if rank == 1 else "wht6"
    if flags & FLAG_WIRE_RHT2048_5:
        return "rht2048_5"
    if flags & FLAG_WIRE_WHT8:
        return "wht8"
    if flags & FLAG_WIRE_WHT6:
        return "wht6"
    if flags & FLAG_WIRE_WHT5:
        return "wht5"
    if flags & FLAG_WIRE_INT8:
        return "int8"
    return "raw"


def wire_flag_for_mode(mode: str) -> int:
    if mode == "wf_665":
        return FLAG_WIRE_RHT2048_5 | FLAG_WIRE_WHT5 | FLAG_WIRE_WHT8
    if mode == "wf_6_65":
        return FLAG_WIRE_RHT2048_5 | FLAG_WIRE_WHT6 | FLAG_WIRE_WHT8
    if mode == "wf_555":
        return FLAG_WIRE_RHT2048_5 | FLAG_WIRE_WHT5 | FLAG_WIRE_INT8
    if mode == "w32_655":
        return FLAG_WIRE_RHT2048_5 | FLAG_WIRE_WHT5 | FLAG_WIRE_WHT6
    if mode == "w32_554a":
        return FLAG_WIRE_RHT2048_5 | FLAG_WIRE_WHT5
    if mode == "w32_654a":
        return FLAG_WIRE_RHT2048_5 | FLAG_WIRE_WHT6
    if mode == "w32_444a":
        return FLAG_WIRE_RHT2048_5 | FLAG_WIRE_WHT8
    if mode == "w32_555":
        return FLAG_WIRE_RHT2048_5 | FLAG_WIRE_INT8
    if mode == "wht655":
        return FLAG_WIRE_WHT5 | FLAG_WIRE_WHT6 | FLAG_WIRE_WHT8
    if mode == "wht565":
        return FLAG_WIRE_WHT5 | FLAG_WIRE_WHT6 | FLAG_WIRE_INT8
    if mode == "wht665":
        return FLAG_WIRE_WHT5 | FLAG_WIRE_WHT8
    if mode == "wht66_i6":
        return FLAG_WIRE_WHT8 | FLAG_WIRE_INT8
    if mode == "wht558":
        return FLAG_WIRE_WHT5 | FLAG_WIRE_INT8
    if mode == "wht668":
        return FLAG_WIRE_WHT6 | FLAG_WIRE_INT8
    if mode == "wht56":
        return FLAG_WIRE_WHT5 | FLAG_WIRE_WHT6
    if mode == "wht566":
        return FLAG_WIRE_WHT6 | FLAG_WIRE_WHT8
    if mode == "wht5":
        return FLAG_WIRE_WHT5
    if mode == "wht6":
        return FLAG_WIRE_WHT6
    if mode == "wht8":
        return FLAG_WIRE_WHT8
    if mode == "rht2048_5":
        return FLAG_WIRE_RHT2048_5
    if mode == "int8":
        return FLAG_WIRE_INT8
    return 0


def _get_rht_signs(dim: int) -> mx.array:
    arr = _RHT_SIGNS_MX.get(dim)
    if arr is None:
        rng = np.random.default_rng(seed=20260412)
        s = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(dim,))
        arr = mx.array(s, dtype=mx.float32)
        mx.eval(arr)
        _RHT_SIGNS_MX[dim] = arr
    return arr


def _get_wht64_mx() -> mx.array:
    global _WHT64_MX
    if _WHT64_MX is None:
        h = np.array([[1.0]], dtype=np.float32)
        for _ in range(6):  # 2^6 = 64
            h = np.block([[h, h], [h, -h]])
        h *= (1.0 / 8.0)
        _WHT64_MX = mx.array(h, dtype=mx.float32)
        mx.eval(_WHT64_MX)
    return _WHT64_MX


def _get_wht32_mx() -> mx.array:
    global _WHT32_MX
    if _WHT32_MX is None:
        h = np.array([[1.0]], dtype=np.float32)
        for _ in range(5):  # 2^5 = 32
            h = np.block([[h, h], [h, -h]])
        h *= (1.0 / np.sqrt(32.0))
        _WHT32_MX = mx.array(h, dtype=mx.float32)
        mx.eval(_WHT32_MX)
    return _WHT32_MX


def _pack_u6(u6: np.ndarray) -> bytes:
    """Pack uint8 array with values in [0..63] (size % 4 == 0) into 3 bytes per 4 values."""
    v = u6.reshape(-1, 4).astype(np.uint32)
    p = v[:, 0] | (v[:, 1] << 6) | (v[:, 2] << 12) | (v[:, 3] << 18)
    out = np.empty((p.shape[0], 3), dtype=np.uint8)
    out[:, 0] = p & 0xFF
    out[:, 1] = (p >> 8) & 0xFF
    out[:, 2] = (p >> 16) & 0xFF
    return out.tobytes()


def _unpack_i6(raw: memoryview, n_elems: int) -> np.ndarray:
    """Unpack 3 bytes per 4 values back to int8 in [-31..31]."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.uint32)
    p = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
    out = np.empty((b.shape[0], 4), dtype=np.int8)
    for k in range(4):
        out[:, k] = (((p >> (6 * k)) & 0x3F).astype(np.int16) - 31).astype(np.int8)
    return out.reshape(n_elems)


def _pack_u5(u5: np.ndarray) -> bytes:
    """Pack uint8 array with values in [0..31] (size % 8 == 0) into 5 bytes per 8 values."""
    v = u5.reshape(-1, 8).astype(np.uint64)
    p = (
        v[:, 0]
        | (v[:, 1] << 5)
        | (v[:, 2] << 10)
        | (v[:, 3] << 15)
        | (v[:, 4] << 20)
        | (v[:, 5] << 25)
        | (v[:, 6] << 30)
        | (v[:, 7] << 35)
    )
    out = np.empty((p.shape[0], 5), dtype=np.uint8)
    out[:, 0] = p & 0xFF
    out[:, 1] = (p >> 8) & 0xFF
    out[:, 2] = (p >> 16) & 0xFF
    out[:, 3] = (p >> 24) & 0xFF
    out[:, 4] = (p >> 32) & 0xFF
    return out.tobytes()


def _unpack_i5(raw: memoryview, n_elems: int) -> np.ndarray:
    """Unpack 5 bytes per 8 values back to int8 in [-15..15]."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 5).astype(np.uint64)
    p = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24) | (b[:, 4] << 32)
    out = np.empty((b.shape[0], 8), dtype=np.int8)
    for k in range(8):
        out[:, k] = (((p >> (5 * k)) & 0x1F).astype(np.int16) - 15).astype(np.int8)
    return out.reshape(n_elems)

# Header: msg_type(1), flags(1), req_id(4), step_id(4), aux(4), payload_len(4)
# For MSG_STEP: aux = ((prev_verify_len & 0xFFFF) << 16) | (prev_keep_len & 0xFFFF)
#   When prev_verify_len > 0, worker commits previous speculative tx keeping prev_keep_len tokens.
_HDR_FMT = "!BBIIII"
_HDR_SIZE = struct.calcsize(_HDR_FMT)


def encode_commit_aux(prev_verify_len: int, prev_keep_len: int) -> int:
    return ((int(prev_verify_len) & 0xFFFF) << 16) | (int(prev_keep_len) & 0xFFFF)


def decode_commit_aux(aux: int) -> Tuple[int, int]:
    return (aux >> 16) & 0xFFFF, aux & 0xFFFF


def tune_socket(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    # WMM Voice/EF Wi-Fi priority (DSCP EF = 0xB8, svc=4): wins live GPU-interleaved 4-Air ring by -42ms/round vs RD.
    qos = os.environ.get("QWEN4_TCP_QOS", "vo").lower()
    tos_val, svc_val = {
        "vo": (0xB8, 4),  # NET_SERVICE_TYPE_VO (WMM AC_VO: lowest Wi-Fi channel arbitration latency)
        "rd": (0x60, 6),  # NET_SERVICE_TYPE_RD
        "vi": (0x88, 3),  # NET_SERVICE_TYPE_VI
        "be": (0x00, 0),  # NET_SERVICE_TYPE_BE
    }.get(qos, (0xB8, 4))
    try:
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, tos_val)
    except OSError:
        pass
    try:
        sock.setsockopt(socket.SOL_SOCKET, 0x1116, svc_val)  # macOS SO_NET_SERVICE_TYPE
    except OSError:
        pass
    try:
        sock.setsockopt(socket.SOL_SOCKET, 0x1022, 1)  # macOS SO_NOSIGPIPE
    except OSError:
        pass
    buf_kb = int(os.environ.get("QWEN4_TCP_BUF_KB", "2048") or "2048")
    sizes = (buf_kb * 1024, 262144) if buf_kb > 0 else (2 * 1024 * 1024, 262144)
    for sz in sizes:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, sz)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, sz)
            break
        except OSError:
            pass


def recv_exact(sock: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            raise ConnectionError("Peer closed socket")
        got += r
    return buf


def _prepare_encode(arr: mx.array, mode: str) -> Tuple[int, Tuple[int, ...], List[mx.array]]:
    shape = arr.shape
    if mode == "rht2048_5" and arr.ndim >= 2 and shape[-1] % 2048 == 0 and arr.dtype in (mx.bfloat16, mx.float32, mx.float16):
        x = (arr.astype(mx.float32) * _get_rht_signs(shape[-1])).reshape(*shape[:-1], shape[-1] // 2048, 32, 64)
        x = mx.matmul(_get_wht32_mx(), x) @ _get_wht64_mx()
        x = x.reshape(*shape[:-1], shape[-1] // 128, 128)
        amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
        scale = mx.maximum(amax / 15.0, 1e-8)
        q = (mx.clip(mx.round(x / scale), -15.0, 15.0) + 15.0).astype(mx.uint8).reshape(shape)
        scale16 = scale.squeeze(-1).astype(mx.float16)
        return DTYPE_RHT2048_5G128_BF16, shape, [q, scale16]
    if mode == "wht6" and arr.ndim >= 2 and shape[-1] % 64 == 0 and arr.dtype in (mx.bfloat16, mx.float32, mx.float16):
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        x = arr.astype(mx.float32).reshape(g_shape) @ _get_wht64_mx()
        amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
        scale = mx.maximum(amax / 31.0, 1e-8)
        q = (mx.clip(mx.round(x / scale), -31.0, 31.0) + 31.0).astype(mx.uint8).reshape(shape)
        scale16 = scale.squeeze(-1).astype(mx.float16)
        return DTYPE_WHT6G64_BF16, shape, [q, scale16]
    if mode == "wht8" and arr.ndim >= 2 and shape[-1] % 64 == 0 and arr.dtype in (mx.bfloat16, mx.float32, mx.float16):
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        x = arr.astype(mx.float32).reshape(g_shape) @ _get_wht64_mx()
        amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
        scale = mx.maximum(amax / 127.0, 1e-8)
        q = mx.round(x / scale).astype(mx.int8).reshape(shape)
        scale16 = scale.squeeze(-1).astype(mx.float16)
        return DTYPE_WHT8G64_BF16, shape, [q, scale16]
    if mode == "wht5" and arr.ndim >= 2 and shape[-1] % 64 == 0 and arr.dtype in (mx.bfloat16, mx.float32, mx.float16):
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        x = arr.astype(mx.float32).reshape(g_shape) @ _get_wht64_mx()
        amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
        scale = mx.maximum(amax / 15.0, 1e-8)
        q = (mx.clip(mx.round(x / scale), -15.0, 15.0) + 15.0).astype(mx.uint8).reshape(shape)
        scale16 = scale.squeeze(-1).astype(mx.float16)
        return DTYPE_WHT5G64_BF16, shape, [q, scale16]
    if mode == "int6" and arr.ndim >= 2 and shape[-1] % 64 == 0 and arr.dtype in (mx.bfloat16, mx.float32, mx.float16):
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        x = arr.astype(mx.float32).reshape(g_shape)
        amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
        scale = mx.maximum(amax / 31.0, 1e-8)
        q = (mx.clip(mx.round(x / scale), -31.0, 31.0) + 31.0).astype(mx.uint8).reshape(shape)
        scale16 = scale.squeeze(-1).astype(mx.float16)
        return DTYPE_INT6G64_BF16, shape, [q, scale16]
    if mode == "int8" and arr.ndim >= 2 and shape[-1] % 64 == 0 and arr.dtype in (mx.bfloat16, mx.float32, mx.float16):
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        x = arr.astype(mx.float32).reshape(g_shape)
        amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
        scale = mx.maximum(amax / 127.0, 1e-8)
        q = mx.round(x / scale).astype(mx.int8).reshape(shape)
        scale16 = scale.squeeze(-1).astype(mx.float16)
        return DTYPE_INT8G64_BF16, shape, [q, scale16]
    if arr.dtype == mx.bfloat16:
        return DTYPE_BF16, shape, [arr.view(mx.uint16)]
    if arr.dtype == mx.float32:
        return DTYPE_FP32, shape, [arr]
    if arr.dtype == mx.int32:
        return DTYPE_INT32, shape, [arr]
    return DTYPE_BF16, shape, [arr.astype(mx.bfloat16).view(mx.uint16)]


def _serialize_prepared(code: int, shape: Tuple[int, ...], arrays: List[mx.array]) -> bytes:
    meta = struct.pack("!BB" + "I" * len(shape), code, len(shape), *shape)
    if code in (DTYPE_WHT6G64_BF16, DTYPE_INT6G64_BF16):
        q_bytes = _pack_u6(np.ascontiguousarray(np.array(arrays[0], copy=False)))
        s_bytes = np.ascontiguousarray(np.array(arrays[1], copy=False)).tobytes()
        return meta + struct.pack("!II", len(q_bytes), len(s_bytes)) + q_bytes + s_bytes
    if code in (DTYPE_WHT5G64_BF16, DTYPE_RHT2048_5G128_BF16):
        q_bytes = _pack_u5(np.ascontiguousarray(np.array(arrays[0], copy=False)))
        s_bytes = np.ascontiguousarray(np.array(arrays[1], copy=False)).tobytes()
        return meta + struct.pack("!II", len(q_bytes), len(s_bytes)) + q_bytes + s_bytes
    if code in (DTYPE_INT8G64_BF16, DTYPE_WHT8G64_BF16):
        q_bytes = np.ascontiguousarray(np.array(arrays[0], copy=False)).tobytes()
        s_bytes = np.ascontiguousarray(np.array(arrays[1], copy=False)).tobytes()
        return meta + struct.pack("!II", len(q_bytes), len(s_bytes)) + q_bytes + s_bytes
    data = np.ascontiguousarray(np.array(arrays[0], copy=False)).tobytes()
    return meta + struct.pack("!I", len(data)) + data


def decode_tensor_np(buf: memoryview, offset: int) -> Tuple[Tuple[int, Tuple[int, ...], Any], int]:
    """Pure-NumPy decode (100% Metal-thread-safe for background TCP reader threads)."""
    code, ndim = struct.unpack_from("!BB", buf, offset)
    offset += 2
    shape = struct.unpack_from("!" + "I" * ndim, buf, offset)
    offset += 4 * ndim

    if code == DTYPE_WHT6G64_BF16:
        q_len, s_len = struct.unpack_from("!II", buf, offset)
        offset += 8
        n_elems = 1
        for d in shape:
            n_elems *= d
        if _FAST_WIRE_LIB is not None:
            q_arr = np.frombuffer(buf[offset : offset + q_len], dtype=np.uint8)
            offset += q_len
            s_arr = np.frombuffer(buf[offset : offset + s_len], dtype=np.uint16)
            offset += s_len
            out_u16 = np.empty(shape, dtype=np.uint16)
            _FAST_WIRE_LIB.decode_wht6_g64(
                q_arr.ctypes.data_as(ctypes.c_void_p),
                s_arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(n_elems // 64),
                out_u16.ctypes.data_as(ctypes.c_void_p),
            )
            return (DTYPE_BF16, shape, out_u16), offset
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        s_shape = (*shape[:-1], shape[-1] // 64, 1)
        q_np = _unpack_i6(buf[offset : offset + q_len], n_elems).reshape(g_shape)
        offset += q_len
        s_np = np.frombuffer(buf[offset : offset + s_len], dtype=np.float16).reshape(s_shape)
        offset += s_len
        y = (q_np.astype(np.float32) * s_np.astype(np.float32)) @ _get_wht64_np()
        return (DTYPE_BF16, shape, _f32_to_bf16_u16(y).reshape(shape)), offset

    if code == DTYPE_WHT5G64_BF16:
        q_len, s_len = struct.unpack_from("!II", buf, offset)
        offset += 8
        n_elems = 1
        for d in shape:
            n_elems *= d
        if _FAST_WIRE_LIB is not None:
            q_arr = np.frombuffer(buf[offset : offset + q_len], dtype=np.uint8)
            offset += q_len
            s_arr = np.frombuffer(buf[offset : offset + s_len], dtype=np.uint16)
            offset += s_len
            out_u16 = np.empty(shape, dtype=np.uint16)
            _FAST_WIRE_LIB.decode_wht5_g64(
                q_arr.ctypes.data_as(ctypes.c_void_p),
                s_arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(n_elems // 64),
                out_u16.ctypes.data_as(ctypes.c_void_p),
            )
            return (DTYPE_BF16, shape, out_u16), offset
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        s_shape = (*shape[:-1], shape[-1] // 64, 1)
        q_np = _unpack_i5(buf[offset : offset + q_len], n_elems).reshape(g_shape)
        offset += q_len
        s_np = np.frombuffer(buf[offset : offset + s_len], dtype=np.float16).reshape(s_shape)
        offset += s_len
        y = (q_np.astype(np.float32) * s_np.astype(np.float32)) @ _get_wht64_np()
        return (DTYPE_BF16, shape, _f32_to_bf16_u16(y).reshape(shape)), offset

    if code == DTYPE_RHT2048_5G128_BF16:
        q_len, s_len = struct.unpack_from("!II", buf, offset)
        offset += 8
        g_shape = (*shape[:-1], shape[-1] // 128, 128)
        s_shape = (*shape[:-1], shape[-1] // 128, 1)
        n_elems = 1
        for d in shape:
            n_elems *= d
        q_np = _unpack_i5(buf[offset : offset + q_len], n_elems).reshape(g_shape)
        offset += q_len
        s_np = np.frombuffer(buf[offset : offset + s_len], dtype=np.float16).reshape(s_shape).copy()
        offset += s_len
        return (code, shape, (q_np, s_np)), offset

    if code == DTYPE_WF_G64_BF16:
        q_len, s_len = struct.unpack_from("!II", buf, offset)
        offset += 8
        n_elems = 1
        for d in shape:
            n_elems *= d
        q_arr = np.frombuffer(buf[offset : offset + q_len], dtype=np.uint8)
        offset += q_len
        s_arr = np.frombuffer(buf[offset : offset + s_len], dtype=np.uint16)
        offset += s_len
        out_u16 = np.empty(shape, dtype=np.uint16)
        _FAST_WIRE_LIB.decode_wf_g64(
            q_arr.ctypes.data_as(ctypes.c_void_p),
            s_arr.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_size_t(n_elems // 8192),
            out_u16.ctypes.data_as(ctypes.c_void_p),
        )
        return (DTYPE_BF16, shape, out_u16), offset

    if code == DTYPE_WHT32_5G32_BF16:
        q_len, s_len = struct.unpack_from("!II", buf, offset)
        offset += 8
        n_elems = 1
        for d in shape:
            n_elems *= d
        q_arr = np.frombuffer(buf[offset : offset + q_len], dtype=np.uint8)
        offset += q_len
        s_arr = np.frombuffer(buf[offset : offset + s_len], dtype=np.uint16)
        offset += s_len
        out_u16 = np.empty(shape, dtype=np.uint16)
        _FAST_WIRE_LIB.decode_wht32_5_g32(
            q_arr.ctypes.data_as(ctypes.c_void_p),
            s_arr.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_size_t(n_elems // 32),
            out_u16.ctypes.data_as(ctypes.c_void_p),
        )
        return (DTYPE_BF16, shape, out_u16), offset

    if code == DTYPE_WHT32_4AG32_BF16:
        q_len, s_len = struct.unpack_from("!II", buf, offset)
        offset += 8
        n_elems = 1
        for d in shape:
            n_elems *= d
        q_arr = np.frombuffer(buf[offset : offset + q_len], dtype=np.uint8)
        offset += q_len
        s_arr = np.frombuffer(buf[offset : offset + s_len], dtype=np.uint16)
        offset += s_len
        out_u16 = np.empty(shape, dtype=np.uint16)
        _FAST_WIRE_LIB.decode_wht32_4a_g32(
            q_arr.ctypes.data_as(ctypes.c_void_p),
            s_arr.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_size_t(n_elems // 32),
            out_u16.ctypes.data_as(ctypes.c_void_p),
        )
        return (DTYPE_BF16, shape, out_u16), offset

    if code == DTYPE_WHT8G64_BF16:
        q_len, s_len = struct.unpack_from("!II", buf, offset)
        offset += 8
        n_elems = 1
        for d in shape:
            n_elems *= d
        if _FAST_WIRE_LIB is not None:
            q_arr = np.frombuffer(buf[offset : offset + q_len], dtype=np.int8)
            offset += q_len
            s_arr = np.frombuffer(buf[offset : offset + s_len], dtype=np.uint16)
            offset += s_len
            out_u16 = np.empty(shape, dtype=np.uint16)
            _FAST_WIRE_LIB.decode_wht8_g64(
                q_arr.ctypes.data_as(ctypes.c_void_p),
                s_arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(n_elems // 64),
                out_u16.ctypes.data_as(ctypes.c_void_p),
            )
            return (DTYPE_BF16, shape, out_u16), offset
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        s_shape = (*shape[:-1], shape[-1] // 64, 1)
        q_np = np.frombuffer(buf[offset : offset + q_len], dtype=np.int8).reshape(g_shape)
        offset += q_len
        s_np = np.frombuffer(buf[offset : offset + s_len], dtype=np.float16).reshape(s_shape)
        offset += s_len
        y = (q_np.astype(np.float32) * s_np.astype(np.float32)) @ _get_wht64_np()
        return (DTYPE_BF16, shape, _f32_to_bf16_u16(y).reshape(shape)), offset

    if code == DTYPE_INT6G64_BF16:
        q_len, s_len = struct.unpack_from("!II", buf, offset)
        offset += 8
        n_elems = 1
        for d in shape:
            n_elems *= d
        if _FAST_WIRE_LIB is not None and hasattr(_FAST_WIRE_LIB, "decode_int6_g64"):
            q_arr = np.frombuffer(buf[offset : offset + q_len], dtype=np.uint8)
            offset += q_len
            s_arr = np.frombuffer(buf[offset : offset + s_len], dtype=np.uint16)
            offset += s_len
            out_u16 = np.empty(shape, dtype=np.uint16)
            _FAST_WIRE_LIB.decode_int6_g64(
                q_arr.ctypes.data_as(ctypes.c_void_p),
                s_arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(n_elems // 64),
                out_u16.ctypes.data_as(ctypes.c_void_p),
            )
            return (DTYPE_BF16, shape, out_u16), offset
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        s_shape = (*shape[:-1], shape[-1] // 64, 1)
        q_np = _unpack_i6(buf[offset : offset + q_len], n_elems).reshape(g_shape)
        offset += q_len
        s_np = np.frombuffer(buf[offset : offset + s_len], dtype=np.float16).reshape(s_shape)
        offset += s_len
        y = q_np.astype(np.float32) * s_np.astype(np.float32)
        return (DTYPE_BF16, shape, _f32_to_bf16_u16(y).reshape(shape)), offset

    if code == DTYPE_INT8G64_BF16:
        q_len, s_len = struct.unpack_from("!II", buf, offset)
        offset += 8
        n_elems = 1
        for d in shape:
            n_elems *= d
        if _FAST_WIRE_LIB is not None:
            q_arr = np.frombuffer(buf[offset : offset + q_len], dtype=np.int8)
            offset += q_len
            s_arr = np.frombuffer(buf[offset : offset + s_len], dtype=np.uint16)
            offset += s_len
            out_u16 = np.empty(shape, dtype=np.uint16)
            _FAST_WIRE_LIB.decode_int8_g64(
                q_arr.ctypes.data_as(ctypes.c_void_p),
                s_arr.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(n_elems // 64),
                out_u16.ctypes.data_as(ctypes.c_void_p),
            )
            return (DTYPE_BF16, shape, out_u16), offset
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        s_shape = (*shape[:-1], shape[-1] // 64, 1)
        q_np = np.frombuffer(buf[offset : offset + q_len], dtype=np.int8).reshape(g_shape)
        offset += q_len
        s_np = np.frombuffer(buf[offset : offset + s_len], dtype=np.float16).reshape(s_shape)
        offset += s_len
        y = q_np.astype(np.float32) * s_np.astype(np.float32)
        return (DTYPE_BF16, shape, _f32_to_bf16_u16(y).reshape(shape)), offset

    (data_len,) = struct.unpack_from("!I", buf, offset)
    offset += 4
    raw = buf[offset : offset + data_len]
    offset += data_len

    if code == DTYPE_BF16:
        return (code, shape, np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()), offset
    if code == DTYPE_FP32:
        return (code, shape, np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()), offset
    if code == DTYPE_INT32:
        return (code, shape, np.frombuffer(raw, dtype=np.int32).reshape(shape).copy()), offset
    raise ValueError(f"Unknown wire dtype code: {code}")


def materialize_tensor_mx(entry: Tuple[int, Tuple[int, ...], Any]) -> mx.array:
    """Convert pure-NumPy decoded tensor into mx.array on the single MLX GPU thread."""
    code, shape, data = entry
    if code == DTYPE_RHT2048_5G128_BF16:
        q_np, s_np = data
        y = (mx.array(q_np).astype(mx.float32) * mx.array(s_np).astype(mx.float32)).reshape(*shape[:-1], shape[-1] // 2048, 32, 64)
        y = (mx.matmul(_get_wht32_mx(), y) @ _get_wht64_mx()).reshape(shape) * _get_rht_signs(shape[-1])
        return y.astype(mx.bfloat16)
    if code in (DTYPE_WHT5G64_BF16, DTYPE_WHT6G64_BF16, DTYPE_WHT8G64_BF16):
        q_np, s_np = data
        y = (mx.array(q_np).astype(mx.float32) * mx.array(s_np).astype(mx.float32)) @ _get_wht64_mx()
        return y.astype(mx.bfloat16).reshape(shape)
    if code in (DTYPE_INT8G64_BF16, DTYPE_INT6G64_BF16):
        q_np, s_np = data
        return (mx.array(q_np).astype(mx.bfloat16) * mx.array(s_np).astype(mx.bfloat16)).reshape(shape)
    if code == DTYPE_BF16:
        return mx.array(data).view(mx.bfloat16)
    return mx.array(data)


def decode_tensor(buf: memoryview, offset: int) -> Tuple[mx.array, int]:
    entry, offset = decode_tensor_np(buf, offset)
    return materialize_tensor_mx(entry), offset


def prepare_pack(
    tensors: Dict[str, mx.array],
    quant_keys: set[str] | None = None,
    quant_mode: str = "int8",
) -> Tuple[List[Tuple[bytes, int, Tuple[int, ...], List[mx.array]]], List[mx.array]]:
    quant_keys = quant_keys or set()
    prepared: List[Tuple[bytes, int, Tuple[int, ...], List[mx.array]]] = []
    to_eval: List[mx.array] = []
    for name, arr in tensors.items():
        mode = quant_mode if name in quant_keys else "raw"
        code, shape, arrays = _prepare_encode(arr, mode)
        prepared.append((name.encode("ascii"), code, shape, arrays))
        to_eval.extend(arrays)
    return prepared, to_eval


def finish_pack(
    prepared: List[Tuple[bytes, int, Tuple[int, ...], List[mx.array]]],
    to_eval: List[mx.array],
    meta_floats: Dict[str, float] | None = None,
) -> bytes:
    meta_floats = meta_floats or {}
    if to_eval:
        mx.eval(*to_eval)
    parts = [struct.pack("!HH", len(prepared), len(meta_floats))]
    for nb, code, shape, arrays in prepared:
        parts.append(struct.pack("!H", len(nb)))
        parts.append(nb)
        parts.append(_serialize_prepared(code, shape, arrays))
    for k, v in meta_floats.items():
        kb = k.encode("ascii")
        parts.append(struct.pack("!H", len(kb)))
        parts.append(kb)
        parts.append(struct.pack("!d", float(v)))
    return b"".join(parts)


def pack_tensors(
    tensors: Dict[str, mx.array],
    quant_keys: set[str] | None = None,
    meta_floats: Dict[str, float] | None = None,
    quant_mode: str = "int8",
) -> bytes:
    prepared, to_eval = prepare_pack(tensors, quant_keys=quant_keys, quant_mode=quant_mode)
    return finish_pack(prepared, to_eval, meta_floats=meta_floats)


def pack_h_bf16_cpu(
    h_u16: np.ndarray,
    shape: Tuple[int, ...],
    quant_mode: str,
    meta_floats: Dict[str, float] | None = None,
    batch_items: List[Tuple[int, int, int]] | None = None,
) -> bytes:
    """Pure-CPU (Metal-thread-free!) WHT64/int8/raw quantization + bit-packing for `h`.

    Designed to run on AsyncSender's background CPU thread so the MLX GPU worker thread
    never launches a WHT GPU kernel or waits on bit-packing / serialization.
    Bit-identical to GPU `_prepare_encode` + `_serialize_prepared`.
    """
    meta_floats = meta_floats or {}
    can_g32 = len(shape) >= 2 and shape[-1] % 32 == 0
    can_g64 = len(shape) >= 2 and shape[-1] % 64 == 0
    can_wf = len(shape) >= 2 and shape[-1] == 8192
    if _FAST_WIRE_LIB is not None and can_wf and quant_mode in ("wf6654", "wf6554"):
        h_c = np.ascontiguousarray(h_u16, dtype=np.uint16)
        ntok = h_c.size // 8192
        tb = (6, 6, 5, 4) if quant_mode == "wf6654" else (6, 5, 5, 4)
        t_arr = (ctypes.c_uint8 * 4)(*tb)
        q_len = 4 + ntok * 32 * sum(b * 8 for b in tb)
        s_len = ntok * 128 * 2
        b_hdr_len = (4 + 12 * len(batch_items)) if batch_items is not None else 0
        meta_enc = [(k.encode("ascii"), float(v)) for k, v in meta_floats.items()]
        meta_bytes = sum(10 + len(kb) for kb, _ in meta_enc)
        ndim = len(shape)
        t_hdr_len = 7 + 2 + 4 * ndim + 8
        total_len = b_hdr_len + t_hdr_len + q_len + s_len + meta_bytes
        buf = bytearray(total_len)
        off = 0
        if batch_items is not None:
            struct.pack_into("!I", buf, off, len(batch_items))
            off += 4
            for rid, sid, aux in batch_items:
                struct.pack_into("!III", buf, off, int(rid), int(sid), int(aux))
                off += 12
        struct.pack_into("!HHH", buf, off, 1, len(meta_enc), 1)
        off += 6
        buf[off] = 104  # ord('h')
        off += 1
        struct.pack_into("!BB" + "I" * ndim + "II", buf, off, DTYPE_WF_G64_BF16, ndim, *shape, q_len, s_len)
        off += 2 + 4 * ndim + 8
        c_buf = (ctypes.c_char * total_len).from_buffer(buf)
        base_addr = ctypes.addressof(c_buf)
        _FAST_WIRE_LIB.encode_wf_g64(
            h_c.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_size_t(ntok),
            t_arr,
            ctypes.c_void_p(base_addr + off),
            ctypes.c_void_p(base_addr + off + q_len),
        )
        off += q_len + s_len
        for kb, v in meta_enc:
            struct.pack_into("!H", buf, off, len(kb))
            off += 2
            buf[off : off + len(kb)] = kb
            off += len(kb)
            struct.pack_into("!d", buf, off, v)
            off += 8
        del c_buf
        return buf
    if _FAST_WIRE_LIB is not None and (
        (can_g64 and quant_mode in ("wht5", "wht6", "wht8", "int6", "int8"))
        or (can_g32 and quant_mode in ("wht32_5", "wht32_4a"))
    ):
        h_c = np.ascontiguousarray(h_u16, dtype=np.uint16)
        if quant_mode == "wht32_5":
            ng = h_c.size // 32
            dtype_code, q_len, s_len, c_fn = DTYPE_WHT32_5G32_BF16, ng * 20, ng * 2, _FAST_WIRE_LIB.encode_wht32_5_g32
        elif quant_mode == "wht32_4a":
            ng = h_c.size // 32
            dtype_code, q_len, s_len, c_fn = DTYPE_WHT32_4AG32_BF16, ng * 16, ng * 4, _FAST_WIRE_LIB.encode_wht32_4a_g32
        else:
            ng = h_c.size // 64
            s_len = ng * 2
            if quant_mode == "wht5":
                dtype_code, q_len, c_fn = DTYPE_WHT5G64_BF16, ng * 40, _FAST_WIRE_LIB.encode_wht5_g64
            elif quant_mode == "wht6":
                dtype_code, q_len, c_fn = DTYPE_WHT6G64_BF16, ng * 48, _FAST_WIRE_LIB.encode_wht6_g64
            elif quant_mode == "int6":
                dtype_code, q_len, c_fn = DTYPE_INT6G64_BF16, ng * 48, _FAST_WIRE_LIB.encode_int6_g64
            elif quant_mode == "wht8":
                dtype_code, q_len, c_fn = DTYPE_WHT8G64_BF16, ng * 64, _FAST_WIRE_LIB.encode_wht8_g64
            else:
                dtype_code, q_len, c_fn = DTYPE_INT8G64_BF16, ng * 64, _FAST_WIRE_LIB.encode_int8_g64
        b_hdr_len = (4 + 12 * len(batch_items)) if batch_items is not None else 0
        meta_enc = [(k.encode("ascii"), float(v)) for k, v in meta_floats.items()]
        meta_bytes = sum(10 + len(kb) for kb, _ in meta_enc)
        ndim = len(shape)
        t_hdr_len = 7 + 2 + 4 * ndim + 8
        total_len = b_hdr_len + t_hdr_len + q_len + s_len + meta_bytes
        buf = bytearray(total_len)
        off = 0
        if batch_items is not None:
            struct.pack_into("!I", buf, off, len(batch_items))
            off += 4
            for rid, sid, aux in batch_items:
                struct.pack_into("!III", buf, off, int(rid), int(sid), int(aux))
                off += 12
        struct.pack_into("!HHH", buf, off, 1, len(meta_enc), 1)
        off += 6
        buf[off] = 104  # ord('h')
        off += 1
        struct.pack_into("!BB" + "I" * ndim + "II", buf, off, dtype_code, ndim, *shape, q_len, s_len)
        off += 2 + 4 * ndim + 8
        c_buf = (ctypes.c_char * total_len).from_buffer(buf)
        base_addr = ctypes.addressof(c_buf)
        c_fn(
            h_c.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_size_t(ng),
            ctypes.c_void_p(base_addr + off),
            ctypes.c_void_p(base_addr + off + q_len),
        )
        off += q_len + s_len
        for kb, v in meta_enc:
            struct.pack_into("!H", buf, off, len(kb))
            off += 2
            buf[off : off + len(kb)] = kb
            off += len(kb)
            struct.pack_into("!d", buf, off, v)
            off += 8
        del c_buf
        return buf

    parts = [struct.pack("!HH", 1, len(meta_floats)), struct.pack("!H", 1), b"h"]
    if quant_mode == "wht5" and can_g64:
        if _FAST_WIRE_LIB is not None:
            h_c = np.ascontiguousarray(h_u16, dtype=np.uint16)
            ng = h_c.size // 64
            q_arr = np.empty(ng * 40, dtype=np.uint8)
            s_arr = np.empty(ng, dtype=np.uint16)
            _FAST_WIRE_LIB.encode_wht5_g64(
                h_c.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(ng),
                q_arr.ctypes.data_as(ctypes.c_void_p),
                s_arr.ctypes.data_as(ctypes.c_void_p),
            )
            q_bytes = q_arr.tobytes()
            s_bytes = s_arr.tobytes()
        else:
            g_shape = (*shape[:-1], shape[-1] // 64, 64)
            x = _bf16_u16_to_f32(h_u16).reshape(g_shape) @ _get_wht64_np()
            amax = np.max(np.abs(x), axis=-1, keepdims=True)
            scale = np.maximum(amax / 15.0, 1e-8).astype(np.float32)
            q = (np.clip(np.rint(x / scale), -15.0, 15.0) + 15.0).astype(np.uint8)
            q_bytes = _pack_u5(q)
            s_bytes = scale.squeeze(-1).astype(np.float16).tobytes()
        t_meta = struct.pack("!BB" + "I" * len(shape), DTYPE_WHT5G64_BF16, len(shape), *shape)
        parts.append(t_meta + struct.pack("!II", len(q_bytes), len(s_bytes)) + q_bytes + s_bytes)
    elif quant_mode == "wht6" and can_g64:
        if _FAST_WIRE_LIB is not None:
            h_c = np.ascontiguousarray(h_u16, dtype=np.uint16)
            ng = h_c.size // 64
            q_arr = np.empty(ng * 48, dtype=np.uint8)
            s_arr = np.empty(ng, dtype=np.uint16)
            _FAST_WIRE_LIB.encode_wht6_g64(
                h_c.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_size_t(ng),
                q_arr.ctypes.data_as(ctypes.c_void_p),
                s_arr.ctypes.data_as(ctypes.c_void_p),
            )
            q_bytes = q_arr.tobytes()
            s_bytes = s_arr.tobytes()
        else:
            g_shape = (*shape[:-1], shape[-1] // 64, 64)
            x = _bf16_u16_to_f32(h_u16).reshape(g_shape) @ _get_wht64_np()
            amax = np.max(np.abs(x), axis=-1, keepdims=True)
            scale = np.maximum(amax / 31.0, 1e-8).astype(np.float32)
            q = (np.clip(np.rint(x / scale), -31.0, 31.0) + 31.0).astype(np.uint8)
            q_bytes = _pack_u6(q)
            s_bytes = scale.squeeze(-1).astype(np.float16).tobytes()
        t_meta = struct.pack("!BB" + "I" * len(shape), DTYPE_WHT6G64_BF16, len(shape), *shape)
        parts.append(t_meta + struct.pack("!II", len(q_bytes), len(s_bytes)) + q_bytes + s_bytes)
    elif quant_mode == "wht8" and can_g64:
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        x = _bf16_u16_to_f32(h_u16).reshape(g_shape) @ _get_wht64_np()
        amax = np.max(np.abs(x), axis=-1, keepdims=True)
        scale = np.maximum(amax / 127.0, 1e-8).astype(np.float32)
        q_bytes = np.rint(x / scale).astype(np.int8).tobytes()
        s_bytes = scale.squeeze(-1).astype(np.float16).tobytes()
        t_meta = struct.pack("!BB" + "I" * len(shape), DTYPE_WHT8G64_BF16, len(shape), *shape)
        parts.append(t_meta + struct.pack("!II", len(q_bytes), len(s_bytes)) + q_bytes + s_bytes)
    elif quant_mode == "int6" and can_g64:
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        x = _bf16_u16_to_f32(h_u16).reshape(g_shape)
        amax = np.max(np.abs(x), axis=-1, keepdims=True)
        scale = np.maximum(amax / 31.0, 1e-8).astype(np.float32)
        q = (np.clip(np.rint(x / scale), -31.0, 31.0) + 31.0).astype(np.uint8)
        q_bytes = _pack_u6(q)
        s_bytes = scale.squeeze(-1).astype(np.float16).tobytes()
        t_meta = struct.pack("!BB" + "I" * len(shape), DTYPE_INT6G64_BF16, len(shape), *shape)
        parts.append(t_meta + struct.pack("!II", len(q_bytes), len(s_bytes)) + q_bytes + s_bytes)
    elif quant_mode == "int8" and can_g64:
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        x = _bf16_u16_to_f32(h_u16).reshape(g_shape)
        amax = np.max(np.abs(x), axis=-1, keepdims=True)
        scale = np.maximum(amax / 127.0, 1e-8).astype(np.float32)
        q_bytes = np.rint(x / scale).astype(np.int8).tobytes()
        s_bytes = scale.squeeze(-1).astype(np.float16).tobytes()
        t_meta = struct.pack("!BB" + "I" * len(shape), DTYPE_INT8G64_BF16, len(shape), *shape)
        parts.append(t_meta + struct.pack("!II", len(q_bytes), len(s_bytes)) + q_bytes + s_bytes)
    else:
        data = np.ascontiguousarray(h_u16, dtype=np.uint16).tobytes()
        t_meta = struct.pack("!BB" + "I" * len(shape), DTYPE_BF16, len(shape), *shape)
        parts.append(t_meta + struct.pack("!I", len(data)) + data)
    for k, v in meta_floats.items():
        kb = k.encode("ascii")
        parts.append(struct.pack("!H", len(kb)))
        parts.append(kb)
        parts.append(struct.pack("!d", float(v)))
    tensor_payload = b"".join(parts)
    if batch_items is not None:
        return pack_batch_payload(batch_items, tensor_payload)
    return tensor_payload


def unpack_tensors_np(payload: bytes) -> Tuple[Dict[str, Tuple[int, Tuple[int, ...], Any]], Dict[str, float]]:
    buf = memoryview(payload)
    n_t, n_m = struct.unpack_from("!HH", buf, 0)
    off = 4
    tensors: Dict[str, Tuple[int, Tuple[int, ...], Any]] = {}
    for _ in range(n_t):
        (nlen,) = struct.unpack_from("!H", buf, off)
        off += 2
        name = bytes(buf[off : off + nlen]).decode("ascii")
        off += nlen
        entry, off = decode_tensor_np(buf, off)
        tensors[name] = entry
    meta: Dict[str, float] = {}
    for _ in range(n_m):
        (klen,) = struct.unpack_from("!H", buf, off)
        off += 2
        key = bytes(buf[off : off + klen]).decode("ascii")
        off += klen
        (val,) = struct.unpack_from("!d", buf, off)
        off += 8
        meta[key] = val
    return tensors, meta


def materialize_tensors_mx(
    np_tensors: Dict[str, Tuple[int, Tuple[int, ...], Any]],
) -> Dict[str, mx.array]:
    return {k: materialize_tensor_mx(v) for k, v in np_tensors.items()}


def unpack_tensors(payload: bytes) -> Tuple[Dict[str, mx.array], Dict[str, float]]:
    np_tensors, meta = unpack_tensors_np(payload)
    return materialize_tensors_mx(np_tensors), meta


def pack_batch_payload(
    items: List[Tuple[int, int, int]],
    tensors_payload: bytes,
) -> bytes:
    """Prefix tensor payload with B x (req_id, step_id, aux) for MSG_STEP_BATCH."""
    hdr = [struct.pack("!I", len(items))]
    for rid, sid, aux in items:
        hdr.append(struct.pack("!III", int(rid), int(sid), int(aux)))
    hdr.append(tensors_payload)
    return b"".join(hdr)


def pack_tokens_batch_np(
    items: List[Tuple[int, int, int]],
    tok_rows: List[List[int]],
) -> bytes:
    """Pure-NumPy MSG_STEP_BATCH packer for int32 `tokens` (zero MLX array allocation on Rank 0)."""
    arr = np.asarray(tok_rows, dtype=np.int32)
    b, seq_len = arr.shape
    raw = arr.tobytes()
    tensor_payload = (
        struct.pack("!HHH", 1, 0, 6)
        + b"tokens"
        + struct.pack("!BBIII", DTYPE_INT32, 2, b, seq_len, len(raw))
        + raw
    )
    return pack_batch_payload(items, tensor_payload)


def unpack_batch_payload_np(
    payload: bytes,
) -> Tuple[List[Tuple[int, int, int]], Dict[str, Tuple[int, Tuple[int, ...], Any]], Dict[str, float]]:
    """Pure-NumPy unpack of MSG_STEP_BATCH (zero MLX calls; Metal-thread-safe)."""
    buf = memoryview(payload)
    (b_cnt,) = struct.unpack_from("!I", buf, 0)
    off = 4
    items: List[Tuple[int, int, int]] = []
    for _ in range(b_cnt):
        rid, sid, aux = struct.unpack_from("!III", buf, off)
        off += 12
        items.append((rid, sid, aux))
    np_tensors, meta = unpack_tensors_np(buf[off:])
    return items, np_tensors, meta


def unpack_batch_payload(payload: bytes) -> Tuple[List[Tuple[int, int, int]], Dict[str, mx.array], Dict[str, float]]:
    """Unpack MSG_STEP_BATCH -> ([(req_id, step_id, aux), ...], tensors, meta)."""
    items, np_tensors, meta = unpack_batch_payload_np(payload)
    return items, materialize_tensors_mx(np_tensors), meta


def send_msg(
    sock: socket.socket,
    msg_type: int,
    req_id: int = 0,
    step_id: int = 0,
    aux: int = 0,
    flags: int = 0,
    payload: bytes = b"",
) -> float:
    hdr = struct.pack(_HDR_FMT, msg_type, flags, req_id, step_id, aux, len(payload))
    t0 = time.perf_counter()
    if payload:
        # Zero-copy scatter send (CPython releases GIL inside sendmsg/send)
        bufs = [memoryview(hdr), memoryview(payload)]
        total = len(hdr) + len(payload)
        sent_tot = 0
        while sent_tot < total:
            if sent_tot < len(hdr):
                n = sock.sendmsg([bufs[0][sent_tot:], bufs[1]])
            else:
                n = sock.send(bufs[1][sent_tot - len(hdr) :])
            if n <= 0:
                raise ConnectionError("Socket send returned 0")
            sent_tot += n
    else:
        sock.sendall(hdr)
    return (time.perf_counter() - t0) * 1000.0


def recv_msg(sock: socket.socket) -> Tuple[int, int, int, int, int, bytes]:
    hdr = recv_exact(sock, _HDR_SIZE)
    msg_type, flags, req_id, step_id, aux, plen = struct.unpack(_HDR_FMT, hdr)
    payload = recv_exact(sock, plen) if plen > 0 else b""
    return msg_type, flags, req_id, step_id, aux, payload


def connect_with_retry(host: str, port: int, timeout: float = 60.0) -> socket.socket:
    deadline = time.perf_counter() + timeout
    last_err = None
    while time.perf_counter() < deadline:
        try:
            s = socket.create_connection((host, port), timeout=5.0)
            s.settimeout(None)
            tune_socket(s)
            return s
        except OSError as e:
            last_err = e
            time.sleep(0.25)
    raise ConnectionError(f"Could not connect to {host}:{port}: {last_err}")

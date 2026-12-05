"""Low-overhead binary TCP transport for 4-Air Qwen4-35B-A3B pipeline inference over Wi-Fi.

Only ONE tensor crosses between stages per step: `h` of shape (B, L, 8192)
(4 hyper-connection streams x hidden_size 2048).
With group-64 symmetric int8 wire quantization: ~8.25 KiB per token per hop.
4 hops total (Rank 0 -> Rank 1 -> Rank 2 -> Rank 3 -> Rank 0).
"""
from __future__ import annotations

import socket
import struct
import time
from typing import Any, Dict, List, Tuple

import mlx.core as mx
import numpy as np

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
DTYPE_RHT2048_5G128_BF16 = 9 # RHT-2048 + packed int5 g128 -> bf16 (~0.64 B/elem)

_WHT64_MX: Any = None
_WHT32_MX: Any = None
_RHT_SIGNS_MX: Dict[int, mx.array] = {}


def wire_mode_from_flags(flags: int, rank: int) -> str:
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
    # Request WMM Voice/EF Wi-Fi priority (DSCP EF = 0xB8): 2.2x lower 33KB hop RTT vs 0x88 VI on 2.4 GHz AP.
    try:
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, 0xB8)
    except OSError:
        pass
    try:
        sock.setsockopt(socket.SOL_SOCKET, 0x1116, 4)  # macOS SO_NET_SERVICE_TYPE = NET_SERVICE_TYPE_VO
    except OSError:
        pass
    for sz in (2 * 1024 * 1024, 262144):
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, sz)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, sz)
            break
        except OSError:
            pass


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            raise ConnectionError("Peer closed socket")
        got += r
    return bytes(buf)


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
    if code == DTYPE_WHT6G64_BF16:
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
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        s_shape = (*shape[:-1], shape[-1] // 64, 1)
        n_elems = 1
        for d in shape:
            n_elems *= d
        q_np = _unpack_i6(buf[offset : offset + q_len], n_elems).reshape(g_shape)
        offset += q_len
        s_np = np.frombuffer(buf[offset : offset + s_len], dtype=np.float16).reshape(s_shape).copy()
        offset += s_len
        return (code, shape, (q_np, s_np)), offset

    if code in (DTYPE_WHT5G64_BF16, DTYPE_RHT2048_5G128_BF16):
        q_len, s_len = struct.unpack_from("!II", buf, offset)
        offset += 8
        gs = 128 if code == DTYPE_RHT2048_5G128_BF16 else 64
        g_shape = (*shape[:-1], shape[-1] // gs, gs)
        s_shape = (*shape[:-1], shape[-1] // gs, 1)
        n_elems = 1
        for d in shape:
            n_elems *= d
        q_np = _unpack_i5(buf[offset : offset + q_len], n_elems).reshape(g_shape)
        offset += q_len
        s_np = np.frombuffer(buf[offset : offset + s_len], dtype=np.float16).reshape(s_shape).copy()
        offset += s_len
        return (code, shape, (q_np, s_np)), offset

    if code in (DTYPE_INT8G64_BF16, DTYPE_WHT8G64_BF16):
        q_len, s_len = struct.unpack_from("!II", buf, offset)
        offset += 8
        g_shape = (*shape[:-1], shape[-1] // 64, 64)
        s_shape = (*shape[:-1], shape[-1] // 64, 1)
        q_np = np.frombuffer(buf[offset : offset + q_len], dtype=np.int8).reshape(g_shape).copy()
        offset += q_len
        s_np = np.frombuffer(buf[offset : offset + s_len], dtype=np.float16).reshape(s_shape).copy()
        offset += s_len
        return (code, shape, (q_np, s_np)), offset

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
    if code == DTYPE_INT8G64_BF16:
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
        # Zero-copy scatter send avoids concatenating hdr + payload into a new buffer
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

"""Low-overhead binary TCP transport for 4-node Qwen4-35B-A3B pipeline inference.

Only one activation tensor crosses between stages per step: `h` of shape `(B, L, 8192)`
(4 hyper-connection streams x hidden_size 2048).
Default wire mode `wht665` (`wht6 -> wht6 -> wht5`, 71.2 KiB per B=2,L=2 loop) runs in
~25-35 us per hop in native ARM64 NEON (`libfast_wire.dylib`) with zero GPU overhead.
"""
from __future__ import annotations

import ctypes
import os
import socket
import struct
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

from cluster_config import env_int, env_str, get_cluster_config

_FAST_WIRE_LIB: Any = None
try:
    _fw_path = Path(__file__).resolve().parent / "libfast_wire.dylib"
    if _fw_path.is_file():
        _FAST_WIRE_LIB = ctypes.CDLL(str(_fw_path))
except Exception:
    _FAST_WIRE_LIB = None

# Wire message types
MSG_STEP = 1            # Single-request forward pass (prefill, decode, verify, or inject)
MSG_RESET = 2           # Evict request caches & abort pending speculative tx
MSG_PING = 3            # Ring latency probe
MSG_PONG = 4            # Ring latency reply
MSG_RESTORE_PREFIX = 5  # Restore old req_id's prefix snapshot as aux (new_req_id)
MSG_STEP_BATCH = 6      # Batched heterogeneous-context decode step (B >= 2 sharing L)
MSG_SPILL_PREFIX = 7    # Spill old req_id's prefix snapshot from RAM to LZ4 NVMe warm tier

# Header flags bitmask: bits 0..3 control flags, bits 4..6 wire mode ID (0..5)
FLAG_VERIFY = 1 << 0
FLAG_RESTORE_OK = 1 << 1
FLAG_SAVE_PREFIX = 1 << 2
FLAG_FAST_VERIFY = 1 << 3
FLAG_WIRE_SHIFT = 4
FLAG_WIRE_ANY = 0x07 << FLAG_WIRE_SHIFT
MAX_FRAME_BYTES = 256 * 1024 * 1024  # Fail-closed outer frame bound (256 MiB)

# Proven wire modes: mode -> (code_id, (hop1_r1, hop2_r2, hop3_r3))
WIRE_MODES: Dict[str, Tuple[int, Tuple[str, str, str]]] = {
    "raw":    (0, ("raw",  "raw",  "raw")),
    "int8":   (1, ("int8", "int8", "int8")),
    "wht6":   (2, ("wht6", "wht6", "wht6")),
    "wht5":   (3, ("wht5", "wht5", "wht5")),
    "wht668": (4, ("wht6", "wht6", "int8")),
    "wht665": (5, ("wht6", "wht6", "wht5")),
}
_ID_TO_HOPS: Dict[int, Tuple[str, str, str]] = {cid: hops for cid, hops in WIRE_MODES.values()}

# Tensor wire dtypes
DTYPE_BF16 = 1          # raw uint16 view (2.0 B/elem)
DTYPE_FP32 = 2          # raw float32 (4.0 B/elem)
DTYPE_INT32 = 3         # raw int32 (4.0 B/elem)
DTYPE_INT8G64_BF16 = 4  # group-64 symmetric int8 + fp16 scale -> bf16
DTYPE_WHT5G64_BF16 = 5  # WHT-64 + packed symmetric int5 [-15..15] + fp16 scale -> bf16
DTYPE_WHT6G64_BF16 = 6  # WHT-64 + packed symmetric int6 [-31..31] + fp16 scale -> bf16

# Codec descriptor table: name -> (dtype_code, q_bytes_per_g64, q_max, use_wht, c_enc_fn, c_dec_fn)
_CODECS: Dict[str, Tuple[int, int, int, bool, Any, Any]] = {
    name: (code, bpg, qmax, use_wht, getattr(_FAST_WIRE_LIB, c_enc, None), getattr(_FAST_WIRE_LIB, c_dec, None))
    for name, (code, bpg, qmax, use_wht, c_enc, c_dec) in {
        "wht6": (DTYPE_WHT6G64_BF16, 48, 31,  True,  "encode_wht6_g64", "decode_wht6_g64"),
        "wht5": (DTYPE_WHT5G64_BF16, 40, 15,  True,  "encode_wht5_g64", "decode_wht5_g64"),
        "int8": (DTYPE_INT8G64_BF16, 64, 127, False, "encode_int8_g64", "decode_int8_g64"),
    }.items()
}
_CODE_TO_CODEC: Dict[int, str] = {spec[0]: name for name, spec in _CODECS.items()}

_HDR_FMT = "!BBIIII"
_HDR_SIZE = struct.calcsize(_HDR_FMT)
_WHT64_NP: Optional[np.ndarray] = None


_LIBC: Any = None


def read_swap_used_mb() -> float:
    """Read macOS vm.swapusage used MiB in ~5 us via sysctlbyname (zero subprocesses)."""
    global _LIBC
    try:
        if _LIBC is None:
            _LIBC = ctypes.CDLL(None)
        buf = ctypes.create_string_buffer(64)
        sz = ctypes.c_size_t(64)
        if _LIBC.sysctlbyname(b"vm.swapusage", buf, ctypes.byref(sz), None, 0) == 0 and sz.value >= 24:
            _tot, _avail, used = struct.unpack_from("QQQ", buf.raw, 0)
            return used / 1048576.0
    except Exception:
        pass
    return -1.0


def wire_flag_for_mode(mode: str) -> int:
    default_mode = get_cluster_config().transport.wire_mode
    cid = WIRE_MODES.get(mode, WIRE_MODES.get(default_mode, WIRE_MODES["wht665"]))[0]
    return cid << FLAG_WIRE_SHIFT


def wire_mode_from_flags(flags: int, rank: int) -> str:
    cid = (flags & FLAG_WIRE_ANY) >> FLAG_WIRE_SHIFT
    hops = _ID_TO_HOPS.get(cid)
    if hops is None or not (1 <= rank <= 3):
        return "raw"
    return hops[rank - 1]


def encode_commit_aux(prev_verify_len: int, prev_keep_len: int) -> int:
    return ((int(prev_verify_len) & 0xFFFF) << 16) | (int(prev_keep_len) & 0xFFFF)


def decode_commit_aux(aux: int) -> Tuple[int, int]:
    return (aux >> 16) & 0xFFFF, aux & 0xFFFF


def _get_wht64_np() -> np.ndarray:
    global _WHT64_NP
    if _WHT64_NP is None:
        h = np.array([[1.0]], dtype=np.float32)
        for _ in range(6):
            h = np.block([[h, h], [h, -h]])
        _WHT64_NP = np.ascontiguousarray(h * 0.125, dtype=np.float32)
    return _WHT64_NP


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    return ((u32 + bias) >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _pack_u6(u8: np.ndarray) -> bytes:
    q = u8.reshape(-1, 4).astype(np.uint8)
    out = np.empty((q.shape[0], 3), dtype=np.uint8)
    out[:, 0] = q[:, 0] | ((q[:, 1] & 0x03) << 6)
    out[:, 1] = (q[:, 1] >> 2) | ((q[:, 2] & 0x0F) << 4)
    out[:, 2] = (q[:, 2] >> 4) | (q[:, 3] << 2)
    return out.tobytes()


def _unpack_i6(raw: memoryview, n_elems: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
    out = np.empty((b.shape[0], 4), dtype=np.int8)
    out[:, 0] = (b[:, 0] & 0x3F).astype(np.int16) - 31
    out[:, 1] = (((b[:, 0] >> 6) | ((b[:, 1] & 0x0F) << 2)) & 0x3F).astype(np.int16) - 31
    out[:, 2] = (((b[:, 1] >> 4) | ((b[:, 2] & 0x03) << 4)) & 0x3F).astype(np.int16) - 31
    out[:, 3] = ((b[:, 2] >> 2) & 0x3F).astype(np.int16) - 31
    return out.reshape(n_elems)


def _pack_u5(u8: np.ndarray) -> bytes:
    q = u8.reshape(-1, 8).astype(np.uint64)
    p = q[:, 0] | (q[:, 1] << 5) | (q[:, 2] << 10) | (q[:, 3] << 15) | (q[:, 4] << 20) | (q[:, 5] << 25) | (q[:, 6] << 30) | (q[:, 7] << 35)
    out = np.empty((p.shape[0], 5), dtype=np.uint8)
    for i in range(5):
        out[:, i] = (p >> (8 * i)) & 0xFF
    return out.tobytes()


def _unpack_i5(raw: memoryview, n_elems: int) -> np.ndarray:
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 5).astype(np.uint64)
    p = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24) | (b[:, 4] << 32)
    out = np.empty((b.shape[0], 8), dtype=np.int8)
    for k in range(8):
        out[:, k] = (((p >> (5 * k)) & 0x1F).astype(np.int16) - 15).astype(np.int8)
    return out.reshape(n_elems)


# ---------------- Socket Tuning & Framing ---------------- #


def tune_socket(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    tr = get_cluster_config().transport
    qos = env_str("QWEN4_TCP_QOS", tr.tcp_qos).lower()
    tos_val, svc_val = {
        "vo": (0xB8, 4),
        "vi": (0x88, 3),
        "rd": (0x60, 6),
        "be": (0x00, 0),
        "default": (0x00, 0),
    }.get(qos, (0x00, 0))
    for level, opt, val in (
        (socket.IPPROTO_IP, socket.IP_TOS, tos_val),
        (socket.SOL_SOCKET, 0x1116, svc_val),   # macOS SO_NET_SERVICE_TYPE
        (socket.SOL_SOCKET, 0x1022, 1),         # macOS SO_NOSIGPIPE
    ):
        try:
            sock.setsockopt(level, opt, val)
        except OSError:
            pass
    buf_kb = env_int("QWEN4_TCP_BUF_KB", tr.tcp_buf_kb)
    for sz in (buf_kb * 1024, 262144) if buf_kb > 0 else (2 * 1024 * 1024, 262144):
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
        h_mv, p_mv = memoryview(hdr), memoryview(payload)
        total = len(hdr) + len(payload)
        sent = 0
        while sent < total:
            n = sock.sendmsg([h_mv[sent:], p_mv]) if sent < len(hdr) else sock.send(p_mv[sent - len(hdr) :])
            if n <= 0:
                raise ConnectionError("Socket send returned 0")
            sent += n
    else:
        sock.sendall(hdr)
    return (time.perf_counter() - t0) * 1000.0


def recv_msg(sock: socket.socket) -> Tuple[int, int, int, int, int, bytes]:
    hdr = recv_exact(sock, _HDR_SIZE)
    msg_type, flags, req_id, step_id, aux, plen = struct.unpack(_HDR_FMT, hdr)
    if plen > MAX_FRAME_BYTES:
        raise ValueError(f"Wire frame length {plen} exceeds MAX_FRAME_BYTES={MAX_FRAME_BYTES}")
    return msg_type, flags, req_id, step_id, aux, recv_exact(sock, plen) if plen > 0 else b""


def connect_with_retry(host: str, port: int, timeout: float = 60.0) -> socket.socket:
    deadline = time.perf_counter() + timeout
    last_err: Optional[Exception] = None
    while time.perf_counter() < deadline:
        try:
            s = socket.create_connection((host, port), timeout=5.0)
            s.settimeout(None)
            tune_socket(s)
            return s
        except OSError as exc:
            last_err = exc
            time.sleep(0.25)
    raise ConnectionError(f"Could not connect to {host}:{port}: {last_err}")


# ---------------- CPU Activation & Token Packing / Unpacking ---------------- #


def _write_meta_into(buf: bytearray, off: int, meta_enc: List[Tuple[bytes, float]]) -> int:
    for kb, v in meta_enc:
        struct.pack_into("!H", buf, off, len(kb))
        off += 2
        buf[off : off + len(kb)] = kb
        off += len(kb)
        struct.pack_into("!d", buf, off, v)
        off += 8
    return off


def pack_h_bf16_cpu(
    h_u16: np.ndarray,
    shape: Tuple[int, ...],
    quant_mode: str,
    meta_floats: Optional[Dict[str, float]] = None,
    batch_items: Optional[List[Tuple[int, int, int]]] = None,
) -> bytearray:
    """Zero-allocation NEON/GCD activation encoder writing directly into a single wire frame."""
    meta_enc = [(k.encode("ascii"), float(v)) for k, v in (meta_floats or {}).items()]
    meta_bytes = sum(10 + len(kb) for kb, _ in meta_enc)
    b_hdr_len = (4 + 12 * len(batch_items)) if batch_items is not None else 0
    ndim = len(shape)
    codec = _CODECS.get(quant_mode) if (len(shape) >= 2 and shape[-1] % 64 == 0) else None

    h_c = np.ascontiguousarray(h_u16, dtype=np.uint16)
    ng = h_c.size // 64
    if codec is not None:
        dtype_code, q_bpg, q_max, use_wht, enc_fn, _ = codec
        q_len, s_len = ng * q_bpg, ng * 2
        body_hdr_len, body_len = 8, q_len + s_len
    else:
        raw = h_c.tobytes()
        dtype_code, body_hdr_len, body_len = DTYPE_BF16, 4, len(raw)

    total = b_hdr_len + 7 + 2 + 4 * ndim + body_hdr_len + body_len + meta_bytes
    buf = bytearray(total)
    off = 0
    if batch_items is not None:
        struct.pack_into("!I", buf, off, len(batch_items))
        off += 4
        for rid, sid, aux in batch_items:
            struct.pack_into("!III", buf, off, int(rid), int(sid), int(aux))
            off += 12
    struct.pack_into("!HHH", buf, off, 1, len(meta_enc), 1)
    buf[off + 6] = 104  # 'h'
    off += 7
    if codec is not None:
        struct.pack_into("!BB" + "I" * ndim + "II", buf, off, dtype_code, ndim, *shape, q_len, s_len)
        off += 2 + 4 * ndim + 8
        if enc_fn is not None:
            c_buf = (ctypes.c_char * total).from_buffer(buf)
            base = ctypes.addressof(c_buf)
            enc_fn(h_c.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(ng), ctypes.c_void_p(base + off), ctypes.c_void_p(base + off + q_len))
            del c_buf
        else:
            x = _bf16_u16_to_f32(h_c).reshape(*shape[:-1], shape[-1] // 64, 64)
            if use_wht:
                x = x @ _get_wht64_np()
            scale = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True) / float(q_max), 1e-8).astype(np.float32)
            qi = np.clip(np.rint(x * (np.float32(1.0) / scale)), -float(q_max), float(q_max))
            q_bytes = _pack_u6((qi + 31.0).astype(np.uint8)) if quant_mode == "wht6" else (_pack_u5((qi + 15.0).astype(np.uint8)) if quant_mode == "wht5" else qi.astype(np.int8).tobytes())
            buf[off : off + q_len] = q_bytes
            buf[off + q_len : off + q_len + s_len] = scale.squeeze(-1).astype(np.float16).tobytes()
    else:
        struct.pack_into("!BB" + "I" * ndim + "I", buf, off, DTYPE_BF16, ndim, *shape, len(raw))
        off += 2 + 4 * ndim + 4
        buf[off : off + len(raw)] = raw
    _write_meta_into(buf, off + body_len, meta_enc)
    return buf


def pack_tensors(
    tensors: Dict[str, mx.array],
    quant_keys: Optional[set] = None,
    meta_floats: Optional[Dict[str, float]] = None,
    quant_mode: str = "raw",
) -> bytes:
    """Pack raw MLX tensors (tokens, next_tokens, or raw h) + optional float metadata."""
    meta_floats = meta_floats or {}
    parts = [struct.pack("!HH", len(tensors), len(meta_floats))]
    for name, arr in tensors.items():
        nb = name.encode("ascii")
        parts.append(struct.pack("!H", len(nb)))
        parts.append(nb)
        if arr.dtype == mx.bfloat16:
            code, raw = DTYPE_BF16, np.ascontiguousarray(np.array(arr.view(mx.uint16), copy=False)).tobytes()
        elif arr.dtype == mx.int32:
            code, raw = DTYPE_INT32, np.ascontiguousarray(np.array(arr, copy=False)).tobytes()
        else:
            code, raw = DTYPE_FP32, np.ascontiguousarray(np.array(arr.astype(mx.float32), copy=False)).tobytes()
        parts.append(struct.pack("!BB" + "I" * len(arr.shape) + "I", code, len(arr.shape), *arr.shape, len(raw)))
        parts.append(raw)
    for k, v in meta_floats.items():
        kb = k.encode("ascii")
        parts.append(struct.pack("!H", len(kb)))
        parts.append(kb)
        parts.append(struct.pack("!d", float(v)))
    return b"".join(parts)


def pack_batch_payload(items: List[Tuple[int, int, int]], tensors_payload: bytes) -> bytes:
    hdr = [struct.pack("!I", len(items))]
    for rid, sid, aux in items:
        hdr.append(struct.pack("!III", int(rid), int(sid), int(aux)))
    hdr.append(tensors_payload)
    return b"".join(hdr)


def pack_tokens_step_np(tokens: List[int], next_tokens: Optional[List[int]] = None) -> bytes:
    """Pure-NumPy MSG_STEP packer for int32 `tokens` (+ optional `next_tokens`), zero MLX allocs."""
    arr = np.asarray([tokens], dtype=np.int32)
    raw = arr.tobytes()
    n_t = 2 if next_tokens is not None else 1
    parts = [
        struct.pack("!HHH", n_t, 0, 6),
        b"tokens",
        struct.pack("!BBIII", DTYPE_INT32, 2, 1, int(arr.shape[1]), len(raw)),
        raw,
    ]
    if next_tokens is not None:
        narr = np.asarray([next_tokens], dtype=np.int32)
        nraw = narr.tobytes()
        parts.extend((
            struct.pack("!H", 11),
            b"next_tokens",
            struct.pack("!BBIII", DTYPE_INT32, 2, 1, int(narr.shape[1]), len(nraw)),
            nraw,
        ))
    return b"".join(parts)


def pack_tokens_batch_np(items: List[Tuple[int, int, int]], tok_rows: List[List[int]]) -> bytes:
    """Pure-NumPy MSG_STEP_BATCH packer for int32 `tokens` (zero MLX allocation on Rank 0)."""
    arr = np.asarray(tok_rows, dtype=np.int32)
    b, seq_len = arr.shape
    raw = arr.tobytes()
    tensor_payload = (
        struct.pack("!HHH", 1, 0, 6) + b"tokens" + struct.pack("!BBIII", DTYPE_INT32, 2, b, seq_len, len(raw)) + raw
    )
    return pack_batch_payload(items, tensor_payload)


def decode_tensor_np(buf: memoryview, offset: int) -> Tuple[Tuple[int, Tuple[int, ...], np.ndarray], int]:
    """Pure-NumPy / C-NEON decode (100% Metal-thread-safe for background TCP reader threads)."""
    buf_len = len(buf)
    if offset + 2 > buf_len:
        raise ValueError("Truncated tensor header")
    code, ndim = struct.unpack_from("!BB", buf, offset)
    offset += 2
    if ndim < 1 or ndim > 6 or offset + 4 * ndim > buf_len:
        raise ValueError(f"Invalid tensor ndim={ndim} or truncated shape")
    shape = struct.unpack_from("!" + "I" * ndim, buf, offset)
    offset += 4 * ndim
    n_elems = 1
    for dim in shape:
        n_elems *= int(dim)
        if n_elems > MAX_FRAME_BYTES:
            raise ValueError(f"Tensor shape {shape} exceeds bounds")

    codec_name = _CODE_TO_CODEC.get(code)
    if codec_name is not None:
        _, q_bpg, _, use_wht, _, dec_fn = _CODECS[codec_name]
        if offset + 8 > buf_len:
            raise ValueError("Truncated compressed tensor header")
        q_len, s_len = struct.unpack_from("!II", buf, offset)
        offset += 8
        if len(shape) < 2 or shape[-1] == 0 or (shape[-1] % 64) != 0:
            raise ValueError(f"Compressed tensor shape {shape} incompatible with group-64 codec")
        ng = n_elems // 64
        exp_q, exp_s = ng * q_bpg, ng * 2
        if q_len != exp_q or s_len != exp_s or offset + q_len + s_len > buf_len:
            raise ValueError(f"Compressed tensor length mismatch: got ({q_len},{s_len}) expected ({exp_q},{exp_s}) buf_rem={buf_len - offset}")
        if dec_fn is not None:
            q_np = np.frombuffer(buf[offset : offset + q_len], dtype=np.uint8)
            s_np = np.frombuffer(buf[offset + q_len : offset + q_len + s_len], dtype=np.uint8)
            out_u16 = np.empty(shape, dtype=np.uint16)
            dec_fn(q_np.ctypes.data_as(ctypes.c_void_p), s_np.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(ng), out_u16.ctypes.data_as(ctypes.c_void_p))
            return (DTYPE_BF16, shape, out_u16), offset + q_len + s_len
        q_raw = buf[offset : offset + q_len]
        s_f32 = np.frombuffer(buf[offset + q_len : offset + q_len + s_len], dtype=np.float16).astype(np.float32)
        if codec_name == "wht6":
            q_vals = _unpack_i6(q_raw, n_elems).astype(np.float32)
        elif codec_name == "wht5":
            q_vals = _unpack_i5(q_raw, n_elems).astype(np.float32)
        else:
            q_vals = np.frombuffer(q_raw, dtype=np.int8).astype(np.float32)
        x = q_vals.reshape(*shape[:-1], shape[-1] // 64, 64) * s_f32.reshape(*shape[:-1], shape[-1] // 64, 1)
        if use_wht:
            x = x @ _get_wht64_np()
        return (DTYPE_BF16, shape, _f32_to_bf16_u16(x.reshape(shape))), offset + q_len + s_len

    if offset + 4 > buf_len:
        raise ValueError("Truncated raw tensor length")
    (dlen,) = struct.unpack_from("!I", buf, offset)
    offset += 4
    if code not in (DTYPE_BF16, DTYPE_INT32, DTYPE_FP32):
        raise ValueError(f"Unsupported wire tensor dtype code={code}")
    np_dt = np.uint16 if code == DTYPE_BF16 else (np.int32 if code == DTYPE_INT32 else np.float32)
    exp_dlen = n_elems * np.dtype(np_dt).itemsize
    if dlen != exp_dlen or offset + dlen > buf_len:
        raise ValueError(f"Raw tensor length mismatch: got {dlen} expected {exp_dlen} buf_rem={buf_len - offset}")
    raw = buf[offset : offset + dlen]
    return (code, shape, np.frombuffer(raw, dtype=np_dt).reshape(shape).copy()), offset + dlen


def materialize_tensors_mx(np_tensors: Dict[str, Tuple[int, Tuple[int, ...], np.ndarray]]) -> Dict[str, mx.array]:
    out: Dict[str, mx.array] = {}
    for k, (code, _shape, arr) in np_tensors.items():
        if code == DTYPE_BF16:
            out[k] = mx.array(arr, dtype=mx.uint16).view(mx.bfloat16)
        elif code == DTYPE_INT32:
            out[k] = mx.array(arr, dtype=mx.int32)
        else:
            out[k] = mx.array(arr, dtype=mx.float32)
    return out


def unpack_tensors_np(payload: bytes) -> Tuple[Dict[str, Tuple[int, Tuple[int, ...], np.ndarray]], Dict[str, float]]:
    buf = memoryview(payload)
    n_t, n_m = struct.unpack_from("!HH", buf, 0)
    off = 4
    tensors: Dict[str, Tuple[int, Tuple[int, ...], np.ndarray]] = {}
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


def unpack_tensors(payload: bytes) -> Tuple[Dict[str, mx.array], Dict[str, float]]:
    np_tensors, meta = unpack_tensors_np(payload)
    return materialize_tensors_mx(np_tensors), meta


def unpack_batch_payload_np(
    payload: bytes,
) -> Tuple[List[Tuple[int, int, int]], Dict[str, Tuple[int, Tuple[int, ...], np.ndarray]], Dict[str, float]]:
    buf = memoryview(payload)
    (b_cnt,) = struct.unpack_from("!I", buf, 0)
    off = 4
    items: List[Tuple[int, int, int]] = []
    for _ in range(b_cnt):
        items.append(struct.unpack_from("!III", buf, off))
        off += 12
    np_tensors, meta = unpack_tensors_np(buf[off:])
    return items, np_tensors, meta


def unpack_batch_payload(payload: bytes) -> Tuple[List[Tuple[int, int, int]], Dict[str, mx.array], Dict[str, float]]:
    items, np_tensors, meta = unpack_batch_payload_np(payload)
    return items, materialize_tensors_mx(np_tensors), meta

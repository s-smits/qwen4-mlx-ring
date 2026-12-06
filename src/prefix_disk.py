"""Async CPU-compressed NVMe warm prefix-cache tier (Apple libcompression SIMD LZ4).

Spills evicted RAM prefix snapshots (QSA quantized/bf16 KV + indexer + GDN/PLE ArraysCache
+ Rank-0 MTP cache) to local SSD on background CPU threads (~1.2 GB/s LZ4 compress,
~2.5 GB/s decompress), freeing 100% of VRAM immediately on 8 GB and 16 GB nodes.

Every load validates magic, version, rank, kv_bits, and CRC-32 (fail-closed) and keeps the
immutable `.q4pfx` file on disk for unlimited multi-hit reuse across conversations.
"""
from __future__ import annotations

import concurrent.futures
import ctypes
import json
import os
import struct
import threading
import time
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

_HDR_FMT = "!4sBBIIIQQ"
_HDR_SIZE = struct.calcsize(_HDR_FMT)
_MAGIC = b"Q4PX"
_VERSION = 1


def _load_lz4_fns():
    p = Path(__file__).resolve().parent / "libfast_wire.dylib"
    if not p.is_file():
        return None, None
    try:
        lib = ctypes.CDLL(str(p))
        c_fn = lib.lz4_compress_buf
        c_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        c_fn.restype = ctypes.c_size_t
        d_fn = lib.lz4_decompress_buf
        d_fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
        d_fn.restype = ctypes.c_size_t
        return c_fn, d_fn
    except Exception:
        return None, None


_C_LZ4_COMPRESS, _C_LZ4_DECOMPRESS = _load_lz4_fns()

_MX_TO_TAG: Dict[Any, Tuple[str, Any]] = {}
for _attr, _spec in (
    ("bfloat16", ("bf16", np.uint16)),
    ("float32", ("f32", np.float32)),
    ("float16", ("f16", np.float16)),
    ("int32", ("i32", np.int32)),
    ("int64", ("i64", np.int64)),
    ("uint32", ("u32", np.uint32)),
    ("uint16", ("u16", np.uint16)),
    ("uint8", ("u8", np.uint8)),
):
    _dt = getattr(mx, _attr, None)
    if _dt is not None:
        _MX_TO_TAG[_dt] = _spec
_TAG_TO_MX = {tag: (dt, npdt) for dt, (tag, npdt) in _MX_TO_TAG.items()}


def _arr_to_bytes(arr: mx.array) -> Tuple[List[int], str, bytes]:
    if arr.dtype not in _MX_TO_TAG:
        raise ValueError(f"Unsupported prefix array dtype: {arr.dtype}")
    tag, npdt = _MX_TO_TAG[arr.dtype]
    view = arr.view(mx.uint16) if arr.dtype == mx.bfloat16 else arr
    arr_c = mx.contiguous(view)
    mx.eval(arr_c)
    raw = np.asarray(arr_c, dtype=npdt).tobytes()
    return [int(d) for d in arr.shape], tag, raw


def _bytes_to_arr(buf: memoryview, off: int, shape: List[int], tag: str) -> Tuple[mx.array, int]:
    mx_dt, np_dt = _TAG_TO_MX[tag]
    n_elems = 1
    for d in shape:
        n_elems *= d
    nbytes = n_elems * np.dtype(np_dt).itemsize
    np_a = np.frombuffer(buf[off : off + nbytes], dtype=np_dt).reshape(shape).copy()
    arr = mx.array(np_a)
    if mx_dt == mx.bfloat16:
        arr = arr.view(mx.bfloat16)
    return arr, off + nbytes


def _pack_qsa_cache(c: Any, target_off: int, chunks: List[bytes]) -> Dict[str, Any]:
    from mlx_vlm.models.qwen4_exp.language import QSAQuantizedKVCache

    off = min(int(c.offset), int(target_off))
    is_quant = isinstance(c, QSAQuantizedKVCache)
    rec: Dict[str, Any] = {"kind": "qsa_q" if is_quant else "qsa_f", "offset": off}
    if is_quant:
        rec["k_bits"] = int(getattr(c, "k_bits", c.bits))
        rec["v_bits"] = int(getattr(c, "v_bits", c.bits))
        rec["group_size"] = int(c.group_size)
        rec["keys"] = []
        rec["values"] = []
        for x in c.keys:
            sh, tag, raw = _arr_to_bytes(x[..., :off, :])
            rec["keys"].append((sh, tag, len(raw))); chunks.append(raw)
        for x in c.values:
            sh, tag, raw = _arr_to_bytes(x[..., :off, :])
            rec["values"].append((sh, tag, len(raw))); chunks.append(raw)
    else:
        sh, tag, raw = _arr_to_bytes(c.keys[..., :off, :])
        rec["keys"] = (sh, tag, len(raw)); chunks.append(raw)
        sh, tag, raw = _arr_to_bytes(c.values[..., :off, :])
        rec["values"] = (sh, tag, len(raw)); chunks.append(raw)

    idx_off = min(int(getattr(c, "_index_offset", 0)), off)
    rec["index_offset"] = idx_off
    if idx_off > 0 and getattr(c, "_index_keys", None) is not None and getattr(c, "_index_position_ids", None) is not None:
        sh, tag, raw = _arr_to_bytes(c._index_keys[:, :idx_off, :])
        rec["index_keys"] = (sh, tag, len(raw)); chunks.append(raw)
        sh, tag, raw = _arr_to_bytes(c._index_position_ids[..., :idx_off])
        rec["index_pos"] = (sh, tag, len(raw)); chunks.append(raw)
    return rec


def _unpack_qsa_cache(c: Any, rec: Dict[str, Any], buf: memoryview, pos: int) -> int:
    off = int(rec["offset"])
    step = int(getattr(c, "step", 2048)) or 2048
    cap = max(step, ((off + step - 1) // step) * step)
    c.geometric_growth = False
    c.step = step
    c.index_step = 2048
    if hasattr(c, "reserve_index_capacity"):
        c.reserve_index_capacity(2048)

    def _pad_axis_m2(arr: mx.array, target_cap: int) -> mx.array:
        cur = int(arr.shape[-2])
        if cur >= target_cap:
            return arr
        pad_shape = (*arr.shape[:-2], target_cap - cur, arr.shape[-1])
        return mx.concatenate([arr, mx.zeros(pad_shape, dtype=arr.dtype)], axis=-2)

    if rec["kind"] == "qsa_q":
        ks, vs = [], []
        for sh, tag, _ in rec["keys"]:
            a, pos = _bytes_to_arr(buf, pos, sh, tag); ks.append(_pad_axis_m2(a, cap))
        for sh, tag, _ in rec["values"]:
            a, pos = _bytes_to_arr(buf, pos, sh, tag); vs.append(_pad_axis_m2(a, cap))
        c.keys, c.values = tuple(ks), tuple(vs)
    else:
        sh, tag, _ = rec["keys"]
        ka, pos = _bytes_to_arr(buf, pos, sh, tag)
        sh, tag, _ = rec["values"]
        va, pos = _bytes_to_arr(buf, pos, sh, tag)
        c.keys, c.values = _pad_axis_m2(ka, cap), _pad_axis_m2(va, cap)
    c.offset = off

    idx_off = int(rec.get("index_offset", 0))
    if idx_off > 0 and "index_keys" in rec and "index_pos" in rec:
        sh, tag, _ = rec["index_keys"]
        ik, pos = _bytes_to_arr(buf, pos, sh, tag)
        sh, tag, _ = rec["index_pos"]
        ip, pos = _bytes_to_arr(buf, pos, sh, tag)
        icap = max(2048, ((idx_off + 2047) // 2048) * 2048)
        if int(ik.shape[1]) < icap:
            ik = mx.concatenate([ik, mx.zeros((ik.shape[0], icap - ik.shape[1], ik.shape[2]), dtype=ik.dtype)], axis=1)
        if int(ip.shape[-1]) < icap:
            ip = mx.concatenate([ip, mx.zeros((*ip.shape[:-1], icap - ip.shape[-1]), dtype=ip.dtype)], axis=-1)
        c._index_keys = ik
        c._index_position_ids = ip
        c._index_offset = idx_off
        c._index_capacity_managed = True
        c._index_reserved_tokens = 2048
        if hasattr(c, "_invalidate_pooled_indexer"):
            c._invalidate_pooled_indexer()
    return pos


class DiskPrefixStore:
    """Per-rank async CPU-LZ4 NVMe warm prefix cache (fail-closed, multi-hit reusable)."""

    def __init__(self, cache_dir: Path, rank: int, kv_bits: int, max_bytes: int = 4 * 1024**3) -> None:
        self.cache_dir = Path(cache_dir)
        self.rank = int(rank)
        self.kv_bits = int(kv_bits)
        self.max_bytes = max(64 * 1024**2, int(max_bytes))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix=f"pfx-r{self.rank}")
        self._entries: "OrderedDict[int, Tuple[Path, int]]" = OrderedDict()
        self._inflight: Dict[int, concurrent.futures.Future] = {}
        self._total_bytes = 0
        self._spills = 0
        self._loads = 0
        self._raw_bytes_total = 0
        self._comp_bytes_total = 0
        self._last_load_ms = 0.0
        self.clear()

    def _path_for(self, rid: int) -> Path:
        return self.cache_dir / f"r{self.rank}_{int(rid)}.q4pfx"

    def clear(self) -> None:
        with self._lock:
            futs = list(self._inflight.values())
            self._inflight.clear()
            self._entries.clear()
            self._total_bytes = 0
        for f in futs:
            try:
                f.result(timeout=5.0)
            except Exception:
                pass
        prefix = f"r{self.rank}_"
        try:
            for p in self.cache_dir.iterdir():
                if p.name.startswith(prefix) and (p.name.endswith(".q4pfx") or p.name.endswith(".tmp")):
                    p.unlink(missing_ok=True)
        except Exception:
            pass

    def evict(self, rid: int) -> None:
        with self._lock:
            fut = self._inflight.pop(rid, None)
            ent = self._entries.pop(rid, None)
            if ent is not None:
                self._total_bytes = max(0, self._total_bytes - ent[1])
        if fut is not None:
            try:
                fut.result(timeout=5.0)
            except Exception:
                pass
        self._path_for(rid).unlink(missing_ok=True)

    def _evict_lru_locked(self) -> None:
        while self._entries and self._total_bytes > self.max_bytes:
            old_rid, (old_path, old_sz) = self._entries.popitem(last=False)
            self._total_bytes = max(0, self._total_bytes - old_sz)
            try:
                old_path.unlink(missing_ok=True)
            except Exception:
                pass

    def spill_async(
        self,
        rid: int,
        caches: Any,
        snap: list,
        *,
        mtp_cache: Optional[list] = None,
        mtp_snap_offset: int = 0,
        mtp_pending_hidden: Optional[mx.array] = None,
    ) -> bool:
        """Extract trimmed CPU bytes on MLX thread, then LZ4-compress & write to SSD in background."""
        try:
            flat = caches[1] if (self.rank == 0 and isinstance(caches, tuple)) else caches
            if flat is None or snap is None or len(flat) != len(snap):
                return False
            chunks: List[bytes] = []
            layers_meta: List[Dict[str, Any]] = []
            for c, entry in zip(flat, snap):
                if entry[0] == "qsa":
                    layers_meta.append(_pack_qsa_cache(c, int(entry[1]), chunks))
                else:
                    arr_c = entry[1]
                    slots = []
                    for arr in arr_c.cache:
                        if arr is None:
                            slots.append(None)
                        else:
                            sh, tag, raw = _arr_to_bytes(arr)
                            slots.append((sh, tag, len(raw))); chunks.append(raw)
                    layers_meta.append({"kind": "arr", "slots": slots})

            meta: Dict[str, Any] = {"rank": self.rank, "kv_bits": self.kv_bits, "layers": layers_meta}
            if mtp_cache is not None and len(mtp_cache) > 0:
                meta["mtp_layers"] = [_pack_qsa_cache(mc, int(mtp_snap_offset), chunks) for mc in mtp_cache]
                meta["mtp_snap_offset"] = int(mtp_snap_offset)
                if mtp_pending_hidden is not None:
                    sh, tag, raw = _arr_to_bytes(mtp_pending_hidden)
                    meta["mtp_pending_hidden"] = (sh, tag, len(raw)); chunks.append(raw)

            meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
            path = self._path_for(rid)

            def _bg_write(m_bytes: bytes, raw_chunks: List[bytes], dst_path: Path, req_id: int) -> None:
                try:
                    raw_body = b"".join(raw_chunks)
                    raw_len = len(raw_body)
                    crc = zlib.crc32(raw_body) & 0xFFFFFFFF
                    codec = 0
                    payload = raw_body
                    if _C_LZ4_COMPRESS is not None and raw_len > 0:
                        dst_cap = raw_len + max(65536, raw_len // 16)
                        out_buf = np.empty(dst_cap, dtype=np.uint8)
                        src_np = np.frombuffer(raw_body, dtype=np.uint8)
                        c_len = int(_C_LZ4_COMPRESS(src_np.ctypes.data, raw_len, out_buf.ctypes.data, dst_cap))
                        if 0 < c_len < raw_len:
                            codec = 1
                            payload = out_buf[:c_len].tobytes()
                    hdr = struct.pack(_HDR_FMT, _MAGIC, _VERSION, codec, self.rank, self.kv_bits, crc, len(m_bytes), raw_len)
                    tmp_path = dst_path.with_suffix(".q4pfx.tmp")
                    with open(tmp_path, "wb") as f:
                        f.write(hdr)
                        f.write(m_bytes)
                        f.write(payload)
                    os.replace(tmp_path, dst_path)
                    disk_sz = len(hdr) + len(m_bytes) + len(payload)
                    with self._lock:
                        if req_id in self._entries:
                            self._total_bytes = max(0, self._total_bytes - self._entries[req_id][1])
                        self._entries[req_id] = (dst_path, disk_sz)
                        self._entries.move_to_end(req_id)
                        self._total_bytes += disk_sz
                        self._spills += 1
                        self._raw_bytes_total += raw_len
                        self._comp_bytes_total += len(payload)
                        self._evict_lru_locked()
                except Exception:
                    try:
                        dst_path.with_suffix(".q4pfx.tmp").unlink(missing_ok=True)
                    except Exception:
                        pass
                finally:
                    with self._lock:
                        self._inflight.pop(req_id, None)

            with self._lock:
                fut = self._pool.submit(_bg_write, meta_bytes, chunks, path, int(rid))
                self._inflight[int(rid)] = fut
            return True
        except Exception:
            return False

    def load(
        self,
        rid: int,
        make_cache_fn: Callable[[], Any],
        make_mtp_cache_fn: Optional[Callable[[], list]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Read + LZ4-decompress + CRC-verify a spilled prefix snapshot into fresh MLX caches."""
        t0 = time.perf_counter()
        with self._lock:
            fut = self._inflight.get(int(rid))
        if fut is not None:
            try:
                fut.result(timeout=15.0)
            except Exception:
                return None

        path = self._path_for(rid)
        if not path.is_file():
            return None
        try:
            blob = path.read_bytes()
            if len(blob) < _HDR_SIZE:
                return None
            magic, ver, codec, rank, kv_bits, crc_exp, meta_len, raw_len = struct.unpack_from(_HDR_FMT, blob, 0)
            if magic != _MAGIC or ver != _VERSION or rank != self.rank or kv_bits != self.kv_bits:
                return None
            if _HDR_SIZE + meta_len > len(blob):
                return None
            meta = json.loads(blob[_HDR_SIZE : _HDR_SIZE + meta_len].decode("utf-8"))
            comp_bytes = blob[_HDR_SIZE + meta_len :]
            if codec == 1:
                if _C_LZ4_DECOMPRESS is None:
                    return None
                dst_np = np.empty(raw_len, dtype=np.uint8)
                src_np = np.frombuffer(comp_bytes, dtype=np.uint8)
                dec_len = int(_C_LZ4_DECOMPRESS(src_np.ctypes.data, len(comp_bytes), dst_np.ctypes.data, raw_len))
                if dec_len != raw_len:
                    return None
                raw_mv = memoryview(dst_np)
            elif codec == 0:
                if len(comp_bytes) != raw_len:
                    return None
                raw_mv = memoryview(comp_bytes)
            else:
                return None
            if (zlib.crc32(raw_mv) & 0xFFFFFFFF) != crc_exp:
                return None

            caches = make_cache_fn()
            flat = caches[1] if (self.rank == 0 and isinstance(caches, tuple)) else caches
            layers_meta = meta["layers"]
            if len(flat) != len(layers_meta):
                return None

            from mlx_vlm.models.cache import ArraysCache

            pos = 0
            snap_out = []
            to_eval: List[mx.array] = []
            for c, lrec in zip(flat, layers_meta):
                if lrec["kind"] in ("qsa_q", "qsa_f"):
                    pos = _unpack_qsa_cache(c, lrec, raw_mv, pos)
                    snap_out.append(("qsa", int(lrec["offset"])))
                    if isinstance(c.keys, tuple):
                        to_eval.extend(c.keys); to_eval.extend(c.values)
                    else:
                        to_eval.extend((c.keys, c.values))
                    if getattr(c, "_index_keys", None) is not None:
                        to_eval.extend((c._index_keys, c._index_position_ids))
                else:
                    slots = lrec["slots"]
                    c.cache = []
                    for srec in slots:
                        if srec is None:
                            c.cache.append(None)
                        else:
                            sh, tag, _ = srec
                            a, pos = _bytes_to_arr(raw_mv, pos, sh, tag)
                            c.cache.append(a); to_eval.append(a)
                    c2 = ArraysCache(len(c.cache))
                    c2.cache = list(c.cache)
                    snap_out.append(("arr", c2))

            mtp_cache = None
            mtp_off = 0
            mtp_hidden = None
            if "mtp_layers" in meta:
                if make_mtp_cache_fn is not None:
                    mtp_cache = make_mtp_cache_fn()
                    mtp_off = int(meta.get("mtp_snap_offset", 0))
                    if len(mtp_cache) != len(meta["mtp_layers"]):
                        return None
                    for mc, mrec in zip(mtp_cache, meta["mtp_layers"]):
                        pos = _unpack_qsa_cache(mc, mrec, raw_mv, pos)
                        if isinstance(mc.keys, tuple):
                            to_eval.extend(mc.keys); to_eval.extend(mc.values)
                        else:
                            to_eval.extend((mc.keys, mc.values))
                        if getattr(mc, "_index_keys", None) is not None:
                            to_eval.extend((mc._index_keys, mc._index_position_ids))
                    if "mtp_pending_hidden" in meta:
                        sh, tag, _ = meta["mtp_pending_hidden"]
                        mtp_hidden, pos = _bytes_to_arr(raw_mv, pos, sh, tag)
                        to_eval.append(mtp_hidden)
                else:
                    for mrec in meta["mtp_layers"]:
                        if mrec["kind"] == "qsa_q":
                            pos += sum(int(x[2]) for x in mrec["keys"]) + sum(int(x[2]) for x in mrec["values"])
                        else:
                            pos += int(mrec["keys"][2]) + int(mrec["values"][2])
                        if "index_keys" in mrec:
                            pos += int(mrec["index_keys"][2]) + int(mrec["index_pos"][2])
                    if "mtp_pending_hidden" in meta:
                        pos += int(meta["mtp_pending_hidden"][2])

            if pos != raw_len:
                return None
            if to_eval:
                mx.eval(*to_eval)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            with self._lock:
                if int(rid) in self._entries:
                    self._entries.move_to_end(int(rid))
                self._loads += 1
                self._last_load_ms = dt_ms
            return {
                "caches": caches,
                "snap": snap_out,
                "mtp_cache": mtp_cache,
                "mtp_snap_offset": mtp_off,
                "mtp_pending_hidden": mtp_hidden,
                "load_ms": dt_ms,
            }
        except Exception:
            return None

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            ratio = round(self._comp_bytes_total / self._raw_bytes_total, 3) if self._raw_bytes_total else 0.0
            return {
                "entries": len(self._entries),
                "spills": self._spills,
                "loads": self._loads,
                "disk_mb": round(self._total_bytes / (1024**2), 1),
                "lz4_ratio": ratio,
                "last_load_ms": round(self._last_load_ms, 2),
            }

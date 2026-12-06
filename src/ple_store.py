"""SSD-backed interleaved 4-bit PLE table with 16-thread os.pread, pre-dequantized bf16 slab LRU,
disk-persisted warm slab cache, and non-blocking background prefetch.

Bit-exact to `mx.dequantize(..., group_size=32, bits=4)` while eliminating GPU dequant and
host->device scale/bias copies on every cache hit.
"""
from __future__ import annotations

import atexit
import concurrent.futures
import ctypes
import json
import os
import struct
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional

import mlx.core as mx
import numpy as np


def _load_ple_c_lib():
    p = Path(__file__).resolve().parent / "libfast_wire.dylib"
    if not p.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(p))
        fn = lib.ple_pread_dequant_q4_bf16
        fn.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_size_t,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint16),
        ]
        fn.restype = ctypes.c_int
        return fn
    except Exception:
        return None


_C_PLE_PREAD_DEQUANT = _load_ple_c_lib()


class ParallelPreadPLEStore:
    def __init__(self, manifest_path: Path, *, cache_rows: int = 262144, workers: int = 16) -> None:
        from mlx_vlm.models.qwen4_exp.ple_storage import LookupStats

        self._LookupStats = LookupStats
        manifest_path = Path(manifest_path).resolve()
        man = json.loads(manifest_path.read_text())
        if man.get("layout") != "interleaved_q4":
            raise ValueError(f"Unsupported PLE layout: {man.get('layout')}")
        self.data_path = manifest_path.parent / man["data_file"]
        self.row_width = int(man["row_width"])
        self.row_count = int(man["row_count"])
        self.row_stride = int(man["row_stride"])
        self.quantization = dict(man["quantization"])
        self._group_size = int(self.quantization["group_size"])
        self._bits = int(self.quantization["bits"])
        self._mode = str(self.quantization.get("mode", "affine"))
        self._packed_bytes = self.row_width // 2
        self._groups = self.row_width // self._group_size
        self._aux_bytes = self._groups * 2
        if self._mode != "affine" or self._bits != 4 or self.row_stride != self._packed_bytes + 2 * self._aux_bytes:
            raise ValueError(f"Unexpected interleaved Q4 layout: mode={self._mode} bits={self._bits} stride={self.row_stride}")

        self.cache_rows = max(0, int(cache_rows))
        self._slab: Optional[np.ndarray] = np.empty((self.cache_rows, self.row_width), dtype=np.uint16) if self.cache_rows > 0 else None
        self._pos_by_id: Dict[int, int] = {}
        self._id_by_pos: List[int] = [-1] * self.cache_rows if self.cache_rows > 0 else []
        self._evict_ptr = 0
        self._fd = os.open(str(self.data_path), os.O_RDONLY)
        self._workers = max(1, int(workers))
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = concurrent.futures.ThreadPoolExecutor(max_workers=self._workers)
        self._lock = threading.Lock()
        self._lookups = self._rows = self._hits = self._misses = self._bytes = 0
        self._elapsed = 0.0
        self._filled = 0
        self._misses_since_save = 0
        self._saving = False
        self._cache_path = self.data_path.parent / f"ple_slab_v1_{self.cache_rows}.bin"
        if self.cache_rows > 0:
            self._load_slab_cache()
            atexit.register(self._save_slab_cache)

    def _load_slab_cache(self) -> None:
        if self._slab is None or not self._cache_path.is_file():
            return
        try:
            t0 = time.perf_counter()
            raw = self._cache_path.read_bytes()
            if len(raw) < 24:
                return
            magic, r_cnt, r_w, c_rows, n_filled, ev_ptr = struct.unpack_from("!4sIIIII", raw, 0)
            if magic != b"PLES" or r_cnt != self.row_count or r_w != self.row_width or c_rows != self.cache_rows or n_filled > self.cache_rows:
                return
            id_bytes = n_filled * 8
            if len(raw) != 24 + id_bytes + n_filled * self.row_width * 2:
                return
            ids_list = np.frombuffer(raw, dtype=np.int64, count=n_filled, offset=24).tolist()
            self._slab[:n_filled] = np.frombuffer(raw, dtype=np.uint16, count=n_filled * self.row_width, offset=24 + id_bytes).reshape(n_filled, self.row_width)
            self._id_by_pos[:n_filled] = ids_list
            self._pos_by_id = {rid: pos for pos, rid in enumerate(ids_list) if rid >= 0}
            self._filled = n_filled
            self._evict_ptr = int(ev_ptr % self.cache_rows)
            print(f"[ple] Loaded {len(self._pos_by_id)} warm slab rows ({len(raw) / (1024**2):.1f} MiB) in {(time.perf_counter() - t0) * 1000.0:.1f} ms", flush=True)
        except Exception as exc:
            print(f"[ple] Warm slab cache skipped ({exc})", flush=True)

    def _save_slab_cache(self) -> None:
        if self._slab is None or self.cache_rows <= 0:
            return
        with self._lock:
            if self._saving or self._filled <= 0 or self._misses_since_save <= 0:
                return
            self._saving = True
            n_filled, ev_ptr = self._filled, self._evict_ptr
            ids_copy = np.asarray(self._id_by_pos[:n_filled], dtype=np.int64)
            slab_copy = np.array(self._slab[:n_filled], copy=True)
            self._misses_since_save = 0
        tmp_path = self._cache_path.with_suffix(".bin.tmp")
        try:
            with open(tmp_path, "wb") as f:
                f.write(struct.pack("!4sIIIII", b"PLES", self.row_count, self.row_width, self.cache_rows, n_filled, ev_ptr))
                f.write(memoryview(ids_copy))
                f.write(memoryview(slab_copy))
            os.replace(tmp_path, self._cache_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
        finally:
            with self._lock:
                self._saving = False

    def _pread_chunk(self, rids: List[int]) -> List[bytes]:
        fd, stride = self._fd, self.row_stride
        return [os.pread(fd, stride, rid * stride) for rid in rids]

    def _dequant_q4_rows_cpu(self, raw_bytes_list: List[bytes]) -> np.ndarray:
        n = len(raw_bytes_list)
        raw = np.frombuffer(b"".join(raw_bytes_list), dtype=np.uint8).reshape(n, self.row_stride)
        p_end, s_end = self._packed_bytes, self._packed_bytes + self._aux_bytes
        packed_u8 = raw[:, :p_end]
        q = np.empty((n, self.row_width), dtype=np.float32)
        q[:, 0::2] = (packed_u8 & np.uint8(0x0F)).astype(np.float32)
        q[:, 1::2] = (packed_u8 >> np.uint8(4)).astype(np.float32)
        scales = (np.ascontiguousarray(raw[:, p_end:s_end]).view(np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(n, self._groups, 1)
        biases = (np.ascontiguousarray(raw[:, s_end : s_end + self._aux_bytes]).view(np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(n, self._groups, 1)
        vals = (q.reshape(n, self._groups, self._group_size) * scales + biases).reshape(n, self.row_width)
        u32 = np.ascontiguousarray(vals, dtype=np.float32).view(np.uint32)
        bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        return ((u32 + bias) >> np.uint32(16)).astype(np.uint16)

    def _fetch_and_dequant(self, missing_ids: List[int], allow_fanout: bool = True) -> np.ndarray:
        n_miss = len(missing_ids)
        if _C_PLE_PREAD_DEQUANT is not None and self._fd is not None and self.row_stride <= 4096 and (self._group_size & 7) == 0:
            rids_arr = np.asarray(missing_ids, dtype=np.int64)
            out = np.empty((n_miss, self.row_width), dtype=np.uint16)
            rc = _C_PLE_PREAD_DEQUANT(
                int(self._fd),
                rids_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                n_miss,
                self.row_stride,
                self.row_width,
                self._group_size,
                1 if (allow_fanout and self._workers > 1) else 0,
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            )
            if rc == 0:
                return out
        if not allow_fanout or n_miss <= 4 or self._workers == 1 or self._pool is None:
            fetched = self._pread_chunk(missing_ids)
        else:
            chunk_sz = max(1, (n_miss + self._workers - 1) // self._workers)
            futs = [self._pool.submit(self._pread_chunk, missing_ids[i : i + chunk_sz]) for i in range(0, n_miss, chunk_sz)]
            fetched = [row for fu in futs for row in fu.result()]
        return self._dequant_q4_rows_cpu(fetched)

    def _insert_locked(self, rid: int, row_u16: np.ndarray) -> None:
        if self._slab is None or rid in self._pos_by_id:
            return
        slot = self._evict_ptr
        old_rid = self._id_by_pos[slot]
        if old_rid != -1:
            self._pos_by_id.pop(old_rid, None)
        self._slab[slot] = row_u16
        self._pos_by_id[rid] = slot
        self._id_by_pos[slot] = rid
        if slot + 1 > self._filled:
            self._filled = slot + 1
        self._evict_ptr = (slot + 1) % self.cache_rows
        self._misses_since_save += 1

    def prefetch(self, row_ids) -> None:
        if self.cache_rows <= 0 or self._pool is None or self._slab is None:
            return
        ids = np.asarray(row_ids).astype(np.int64, copy=False).reshape(-1)
        if not ids.size:
            return
        unique_ids = np.unique(ids)
        with self._lock:
            missing = [int(rid) for rid in unique_ids.tolist() if 0 <= rid < self.row_count and rid not in self._pos_by_id]
        if not missing:
            return

        def _bg_warm(mids: List[int]) -> None:
            try:
                deq = self._fetch_and_dequant(mids, allow_fanout=False)
                with self._lock:
                    for i, rid in enumerate(mids):
                        self._insert_locked(rid, deq[i])
            except Exception:
                pass

        if self._pool is not None:
            try:
                self._pool.submit(_bg_warm, missing)
            except Exception:
                pass

    def _read_deq_rows_u16(self, flat_ids: np.ndarray) -> np.ndarray:
        n_total = int(flat_ids.size)
        out = np.empty((n_total, self.row_width), dtype=np.uint16)
        missing_map: Dict[int, List[int]] = {}
        hit_pos: List[int] = []
        hit_slots: List[int] = []

        with self._lock:
            pos_by_id = self._pos_by_id
            if self._slab is not None:
                for pos, rid in enumerate(flat_ids.tolist()):
                    slot = pos_by_id.get(rid)
                    if slot is None:
                        missing_map.setdefault(rid, []).append(pos)
                    else:
                        self._hits += 1
                        hit_pos.append(pos)
                        hit_slots.append(slot)
                if hit_slots:
                    out[hit_pos] = self._slab[hit_slots]
            else:
                for pos, rid in enumerate(flat_ids.tolist()):
                    missing_map.setdefault(rid, []).append(pos)

        if missing_map:
            missing_ids = list(missing_map.keys())
            deq = self._fetch_and_dequant(missing_ids)
            with self._lock:
                self._misses += len(missing_ids)
                self._bytes += len(missing_ids) * self.row_stride
                for i, rid in enumerate(missing_ids):
                    row_u16 = deq[i]
                    positions = missing_map[rid]
                    if len(positions) > 1:
                        self._hits += len(positions) - 1
                    out[positions] = row_u16
                    self._insert_locked(rid, row_u16)

        with self._lock:
            self._lookups += 1
            self._rows += n_total
            pool = self._pool if (self._misses_since_save >= 16384 and not self._saving) else None
        if pool is not None:
            try:
                pool.submit(self._save_slab_cache)
            except Exception:
                pass
        return out

    def __call__(self, row_ids):
        t0 = time.perf_counter()
        ids = np.asarray(row_ids).astype(np.int64, copy=False)
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self.row_count):
            raise IndexError("n-gram row outside PLE table")
        flat_ids = ids.reshape(-1)
        if not flat_ids.size:
            return mx.zeros((*ids.shape, self.row_width), dtype=mx.bfloat16)
        values = mx.array(self._read_deq_rows_u16(flat_ids), dtype=mx.uint16).view(mx.bfloat16)
        self._elapsed += time.perf_counter() - t0
        return values.reshape(*ids.shape, self.row_width)

    lookup = __call__

    @property
    def stats(self):
        return self._LookupStats(self._lookups, self._rows, self._hits, self._misses, self._bytes, self._elapsed)

    def close(self) -> None:
        self._save_slab_cache()
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None


def compute_ple_row_ids_np(
    cfg: tuple, tok_ids_np: np.ndarray, hist_ids_np: np.ndarray
) -> Optional[np.ndarray]:
    """Pure-NumPy n-gram hash for Qwen4 PLE lookup (100% Metal-thread-safe)."""
    ngram_size, heads_per_ngram, _ctx_len, eos_id, mults, vocab_sizes, offsets = cfg
    toks = np.asarray(tok_ids_np, dtype=np.int64)
    hist = np.asarray(hist_ids_np, dtype=np.int64)
    if toks.ndim != 2 or hist.ndim != 2 or toks.shape[0] != hist.shape[0]:
        return None
    length = int(toks.shape[1])
    token_history = np.concatenate([hist, toks], axis=1)
    batch, seq_len = token_history.shape
    pos = np.arange(seq_len, dtype=np.int64)
    eos_pos = np.where(token_history == eos_id, pos[None, :], -1)
    prev_eos = np.concatenate(
        [np.full((batch, 1), -1, dtype=np.int64), np.maximum.accumulate(eos_pos, axis=1)[:, :-1]], axis=1
    )
    pos_in_seg = pos[None, :] - (prev_eos + 1)

    shifted = [token_history]
    for sh in range(1, ngram_size):
        src_pos = pos - sh
        vals = np.take_along_axis(token_history, np.broadcast_to(np.maximum(src_pos, 0)[None, :], (batch, seq_len)), axis=1)
        shifted.append(np.where((pos_in_seg >= sh) & (src_pos[None, :] >= 0), vals, eos_id))

    blocks = []
    for ng in range(2, ngram_size + 1):
        start, end = (ng - 2) * heads_per_ngram, (ng - 1) * heads_per_ngram
        mixed = shifted[0] * mults[0]
        for p in range(1, ng):
            mixed = np.bitwise_xor(mixed, shifted[p] * mults[p])
        blocks.append((mixed[..., None] % vocab_sizes[start:end][None, None, :]) + offsets[start:end][None, None, :])
    return np.concatenate(blocks, axis=-1)[:, -length:, :]

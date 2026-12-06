"""Per-rank Qwen4-35B-A3B-oQ4e-mtp stage model built directly on oMLX's optimized qwen4_exp kernels.

Supports both Topology A (R0 = Prelude + Coda + PLE + MTP) and Topology F (R0 = Coda + embed + head + MTP,
R1 = Prelude + embed + PLE), driven purely by `stage_manifest.json`.

Ablation levers wired cleanly into construction / forward:
  - `draft_lm_head_bits` (0 | 4 | 3 | 2): Lossless draft-only quantized `lm_head` used ONLY inside `mtp_forward`
    while `forward_coda` keeps the exact original 6-bit `lm_head` (100% bit-exact T=0 parity).
  - `kv_bits` (0 | 8 | 4): Uses upstream `QSAQuantizedKVCache` skipping sensitive layers (`should_quantize_kv_layer`).
  - `ple_interleaved` + `ple_cache_rows`: Optional single-page-fault interleaved PLE store with LRU RAM cache.
  - Per-component timing hooks (`coda_layers_ms`, `lm_head_ms`, `mtp_layer_ms`, `mtp_head_ms`, `ple_ms`).
"""
from __future__ import annotations

import atexit
import collections
import concurrent.futures
import json
import os
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SRC_DIR.parent
_VENDOR_DIR = Path(os.environ.get("QWEN4_VENDOR_DIR", str(_REPO_ROOT / "vendor")))
_ASYNC_EVAL_STRIDE = int(os.environ.get("QWEN4_ASYNC_EVAL_STRIDE", "2") or "2")
if str(_VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(_VENDOR_DIR))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mlx_vlm.models.cache import ArraysCache  # noqa: E402
from mlx_vlm.models.qwen3_5 import language as q35_language  # noqa: E402
from mlx_vlm.models.qwen4_exp import hc_fused  # noqa: E402
from mlx_vlm.models.qwen4_exp.cache import should_quantize_kv_layer  # noqa: E402
from mlx_vlm.models.qwen4_exp.config import ModelConfig, TextConfig  # noqa: E402
from mlx_vlm.models.qwen4_exp.language import (  # noqa: E402
    LanguageModel as _Qwen4LangCls,
    QSAKVCache,
    QSAQuantizedKVCache,
    Qwen4ExpDecoderLayer,
    Qwen4ExpGatedResidual,
    Qwen4ExpMTPModule,
    Qwen4ExpRMSNorm,
    _create_qwen3_5_attention_mask,
    compile_hyper_connections,
    configure_ple_runtime,
)
from mlx_vlm.speculative.cache_state import (  # noqa: E402
    SpeculativeCacheTransaction,
    rollback_speculative_cache as rollback_cache_transaction,
    start_speculative_cache,
)


def _load_text_config(stage_dir: Path) -> Tuple[dict, TextConfig]:
    raw = json.loads((stage_dir / "config.json").read_text())
    mc = ModelConfig.from_dict(raw)
    return raw, mc.text_config


def _quant_for_full_key(quant_cfg: dict, full_path: str, weights: Dict[str, mx.array]) -> Any:
    """Resolve exact oQ4e per-module mixed-precision quantization parameters."""
    if f"{full_path}.scales" not in weights:
        return False
    override = quant_cfg.get(full_path)
    if isinstance(override, dict):
        return {
            "bits": int(override.get("bits", quant_cfg.get("bits", 4))),
            "group_size": int(override.get("group_size", quant_cfg.get("group_size", 64))),
            "mode": str(override.get("mode", quant_cfg.get("mode", "affine"))),
        }
    return {
        "bits": int(quant_cfg.get("bits", 4)),
        "group_size": int(quant_cfg.get("group_size", 64)),
        "mode": str(quant_cfg.get("mode", "affine")),
    }


def _apply_stage_quantize(
    module: nn.Module,
    path_mapper,
    quant_cfg: Optional[dict],
    weights: Dict[str, mx.array],
) -> None:
    if not quant_cfg:
        return

    def predicate(local_path: str, mod: nn.Module):
        if not hasattr(mod, "to_quantized"):
            return False
        full_path = path_mapper(local_path)
        if full_path is None:
            return False
        return _quant_for_full_key(quant_cfg, full_path, weights)

    nn.quantize(
        module,
        group_size=int(quant_cfg.get("group_size", 64)),
        bits=int(quant_cfg.get("bits", 4)),
        mode=str(quant_cfg.get("mode", "affine")),
        class_predicate=predicate,
    )


def _sanitize_stage_weights(
    raw_weights: Dict[str, mx.array],
    prefix_map: List[Tuple[str, str]],
) -> Dict[str, mx.array]:
    out: Dict[str, mx.array] = {}
    for k, v in raw_weights.items():
        if "conv1d.weight" in k and v.ndim == 3 and v.shape[-1] != 1:
            v = v.moveaxis(2, 1)
        for src_p, dst_p in prefix_map:
            if k.startswith(src_p):
                out[dst_p + k[len(src_p) :]] = v
                break
    return out


def _apply_rmsnorm_recenter(module: nn.Module, mapped: Dict[str, mx.array]) -> int:
    """Apply checkpoint-wide ones-centered -> zero-centered RMSNorm shift to Qwen4ExpRMSNorm modules."""
    n = 0
    for path, mod in module.named_modules():
        if isinstance(mod, Qwen4ExpRMSNorm):
            wk = f"{path}.weight"
            if wk in mapped and mx.issubdtype(mapped[wk].dtype, mx.floating):
                mapped[wk] = (mapped[wk].astype(mx.float32) - 1.0).astype(mapped[wk].dtype)
                n += 1
    return n


def _build_draft_lm_head(orig_head: nn.Module, bits: int, group_size: int = 64) -> nn.Module:
    """Create a lossless draft-only quantized copy of lm_head for faster MTP chaining."""
    t0 = time.perf_counter()
    if isinstance(orig_head, nn.QuantizedLinear):
        w = mx.dequantize(
            orig_head.weight,
            orig_head.scales,
            orig_head.biases,
            group_size=orig_head.group_size,
            bits=orig_head.bits,
            mode=orig_head.mode,
        ).astype(mx.bfloat16)
    else:
        w = orig_head.weight.astype(mx.bfloat16)
    out_dim, in_dim = w.shape
    lin = nn.Linear(in_dim, out_dim, bias=False)
    lin.weight = w
    q_head = nn.QuantizedLinear.from_linear(lin, group_size=group_size, bits=bits, mode="affine")
    mx.eval(q_head.parameters())
    del w, lin
    mx.clear_cache()
    nbytes = sum(arr.nbytes for _, arr in nn.utils.tree_flatten(q_head.parameters()))
    print(
        f"[rank0] Built lossless draft-only {bits}-bit lm_head ({nbytes / (1024**2):.1f} MiB) "
        f"in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )
    return q_head


class ParallelPreadPLEStore:
    """Drop-in replacement for QuantizedMMapNGramEmbedding using 16-thread os.pread (NVMe QD=16),
    one-time CPU 4-bit affine dequantization into a pre-dequantized bf16 LRU cache, and
    non-blocking background `prefetch()` so cold SSD reads overlap with Metal GPU compute.

    Bit-exact to `mx.dequantize(..., group_size=32, bits=4)` (0/8192 uint16 mismatches) while
    eliminating GPU `mx.dequantize` + host->device scale/bias copies on every cache hit.
    """

    def __init__(self, manifest_path: Path, *, cache_rows: int = 262144, workers: int = 16) -> None:
        from mlx_vlm.models.qwen4_exp.ple_storage import LookupStats

        self._LookupStats = LookupStats
        manifest_path = Path(manifest_path).resolve()
        man = json.loads(manifest_path.read_text())
        if man.get("layout") != "interleaved_q4":
            raise ValueError(f"Unsupported PLE layout for ParallelPreadPLEStore: {man.get('layout')}")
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
        self._aux_bytes = self._groups * 2  # bfloat16 stored as uint16
        self._deq_bytes = self.row_width * 2  # pre-dequantized bfloat16 row (256 B for row_width=128)
        if self._mode != "affine" or self._bits != 4 or self.row_stride != self._packed_bytes + 2 * self._aux_bytes:
            raise ValueError(
                f"Unexpected interleaved Q4 layout: mode={self._mode} bits={self._bits} stride={self.row_stride}"
            )
        self.cache_rows = max(0, int(cache_rows))
        self._slab: Optional[np.ndarray] = (
            np.empty((self.cache_rows, self.row_width), dtype=np.uint16) if self.cache_rows > 0 else None
        )
        self._pos_by_id: Dict[int, int] = {}
        self._id_by_pos: List[int] = [-1] * self.cache_rows if self.cache_rows > 0 else []
        self._evict_ptr: int = 0
        self._fd = os.open(str(self.data_path), os.O_RDONLY)
        self._workers = max(1, int(workers))
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=self._workers)
        self._lock = threading.Lock()
        self._lookups = 0
        self._rows = 0
        self._hits = 0
        self._misses = 0
        self._bytes = 0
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
            if (
                magic != b"PLES"
                or r_cnt != self.row_count
                or r_w != self.row_width
                or c_rows != self.cache_rows
                or n_filled > self.cache_rows
            ):
                return
            id_bytes = n_filled * 8
            slab_bytes = n_filled * self.row_width * 2
            if len(raw) != 24 + id_bytes + slab_bytes:
                return
            ids_arr = np.frombuffer(raw, dtype=np.int64, count=n_filled, offset=24)
            slab_arr = np.frombuffer(raw, dtype=np.uint16, count=n_filled * self.row_width, offset=24 + id_bytes).reshape(
                n_filled, self.row_width
            )
            self._slab[:n_filled] = slab_arr
            ids_list = ids_arr.tolist()
            self._id_by_pos[:n_filled] = ids_list
            self._pos_by_id = {rid: pos for pos, rid in enumerate(ids_list) if rid >= 0}
            self._filled = n_filled
            self._evict_ptr = int(ev_ptr % self.cache_rows)
            print(
                f"[ple] Loaded {len(self._pos_by_id)} warm slab rows ({len(raw) / (1024**2):.1f} MiB) "
                f"in {(time.perf_counter() - t0) * 1000.0:.1f} ms",
                flush=True,
            )
        except Exception as exc:
            print(f"[ple] Warm slab cache skipped ({exc})", flush=True)

    def _save_slab_cache(self) -> None:
        if self._slab is None or self.cache_rows <= 0:
            return
        with self._lock:
            if self._saving or self._filled <= 0 or self._misses_since_save <= 0:
                return
            self._saving = True
            n_filled = self._filled
            ev_ptr = self._evict_ptr
            ids_copy = np.asarray(self._id_by_pos[:n_filled], dtype=np.int64)
            slab_copy = np.array(self._slab[:n_filled], copy=True)
            self._misses_since_save = 0
        tmp_path = self._cache_path.with_suffix(".bin.tmp")
        try:
            hdr = struct.pack("!4sIIIII", b"PLES", self.row_count, self.row_width, self.cache_rows, n_filled, ev_ptr)
            with open(tmp_path, "wb") as f:
                f.write(hdr)
                f.write(ids_copy.tobytes())
                f.write(slab_copy.tobytes())
            os.replace(tmp_path, self._cache_path)
        except Exception:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass
        finally:
            with self._lock:
                self._saving = False

    def _pread_chunk(self, rids: List[int]) -> List[bytes]:
        fd = self._fd
        stride = self.row_stride
        return [os.pread(fd, stride, rid * stride) for rid in rids]

    def _dequant_q4_rows_cpu(self, raw_bytes_list: List[bytes]) -> np.ndarray:
        """Vectorized CPU affine 4-bit dequantization -> uint16 bfloat16 [N, row_width] (bit-exact)."""
        n = len(raw_bytes_list)
        raw = np.frombuffer(b"".join(raw_bytes_list), dtype=np.uint8).reshape(n, self.row_stride)
        p_end = self._packed_bytes
        s_end = p_end + self._aux_bytes
        packed_u8 = raw[:, :p_end]
        q = np.empty((n, self.row_width), dtype=np.float32)
        q[:, 0::2] = (packed_u8 & np.uint8(0x0F)).astype(np.float32)
        q[:, 1::2] = (packed_u8 >> np.uint8(4)).astype(np.float32)
        scales_u16 = np.ascontiguousarray(raw[:, p_end:s_end]).view(np.uint16)
        biases_u16 = np.ascontiguousarray(raw[:, s_end : s_end + self._aux_bytes]).view(np.uint16)
        scales = (scales_u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(n, self._groups, 1)
        biases = (biases_u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(n, self._groups, 1)
        vals = (q.reshape(n, self._groups, self._group_size) * scales + biases).reshape(n, self.row_width)
        u32 = np.ascontiguousarray(vals, dtype=np.float32).view(np.uint32)
        bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        return ((u32 + bias) >> np.uint32(16)).astype(np.uint16)

    def _fetch_and_dequant(self, missing_ids: List[int]) -> np.ndarray:
        n_miss = len(missing_ids)
        if n_miss <= 4 or self._workers == 1:
            fetched = self._pread_chunk(missing_ids)
        else:
            chunk_sz = max(1, (n_miss + self._workers - 1) // self._workers)
            futs = [
                self._pool.submit(self._pread_chunk, missing_ids[i : i + chunk_sz])
                for i in range(0, n_miss, chunk_sz)
            ]
            fetched = []
            for fu in futs:
                fetched.extend(fu.result())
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
        """Non-blocking background SSD pread + CPU Q4 dequant into the flat bf16 slab cache."""
        if self.cache_rows <= 0 or self._pool is None or self._slab is None:
            return
        ids = np.asarray(row_ids).astype(np.int64, copy=False).reshape(-1)
        if not ids.size:
            return
        unique_ids = np.unique(ids)
        with self._lock:
            pos_by_id = self._pos_by_id
            missing_ids = [int(rid) for rid in unique_ids.tolist() if 0 <= rid < self.row_count and rid not in pos_by_id]
        if not missing_ids:
            return

        def _bg_warm(mids: List[int]) -> None:
            try:
                deq = self._fetch_and_dequant(mids)
                with self._lock:
                    for i, rid in enumerate(mids):
                        self._insert_locked(rid, deq[i])
            except Exception:
                pass

        self._pool.submit(_bg_warm, missing_ids)

    def _read_deq_rows_u16(self, flat_ids: np.ndarray) -> np.ndarray:
        """Return pre-dequantized [M, row_width] uint16 bfloat16 rows via vectorized slab gather."""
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
            should_save = self._misses_since_save >= 16384 and not self._saving and self._pool is not None
        if should_save:
            self._pool.submit(self._save_slab_cache)

        return out

    def __call__(self, row_ids):
        t0 = time.perf_counter()
        ids = np.asarray(row_ids).astype(np.int64, copy=False)
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self.row_count):
            raise IndexError("n-gram row outside PLE table")
        flat_ids = ids.reshape(-1)
        if not flat_ids.size:
            return mx.zeros((*ids.shape, self.row_width), dtype=mx.bfloat16)

        out_u16 = self._read_deq_rows_u16(flat_ids)
        values = mx.array(out_u16, dtype=mx.uint16).view(mx.bfloat16)
        self._elapsed += time.perf_counter() - t0
        return values.reshape(*ids.shape, self.row_width)

    lookup = __call__

    @property
    def stats(self):
        return self._LookupStats(
            self._lookups,
            self._rows,
            self._hits,
            self._misses,
            self._bytes,
            self._elapsed,
        )

    def close(self) -> None:
        self._save_slab_cache()
        pool = getattr(self, "_pool", None)
        if pool is not None:
            pool.shutdown(wait=False)
            self._pool = None
        fd = getattr(self, "_fd", None)
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            self._fd = None


class Qwen4StageModel(nn.Module):
    """Single-rank pipeline stage for Qwen4-35B-A3B-oQ4e-mtp (Topology A or Topology F)."""

    def __init__(
        self,
        rank: int,
        stage_dir: Path,
        *,
        draft_lm_head_bits: int = 0,
        kv_bits: int = 0,
        ple_interleaved: bool = False,
        ple_cache_rows: int = 65536,
        compile_mlp: bool = False,
        moe_top_k: int = 0,
        moe_top_k_mid: int = 0,
    ) -> None:
        super().__init__()
        self.rank = rank
        self.stage_dir = stage_dir
        self.kv_bits = int(kv_bits)
        self.draft_lm_head_bits = int(draft_lm_head_bits)
        raw_cfg, text_cfg = _load_text_config(stage_dir)
        self.raw_cfg = raw_cfg
        self.text = text_cfg
        self.manifest = json.loads((stage_dir / "stage_manifest.json").read_text())
        self.topology: str = str(self.manifest.get("topology", "A")).upper()
        self.has_embed: bool = bool(self.manifest.get("has_embed", rank == 0))
        self.has_ple: bool = bool(self.manifest.get("has_ple", rank == 0))
        self.has_head: bool = bool(self.manifest.get("has_head", rank == 0))
        self.has_mtp: bool = bool(self.manifest.get("has_mtp", rank == 0))
        self.ple_mode_label: str = "none"
        self._ple_emb_ref: Any = None
        quant_cfg = raw_cfg.get("quantization")

        weights_file = stage_dir / f"rank{rank}_weights.safetensors"
        raw_weights = mx.load(str(weights_file))

        # Bind SSD-mmap PLE BEFORE constructing Layer 1 so DiskBackedShardedEmbedding activates!
        if self.has_ple:
            ple_mode = configure_ple_runtime(stage_dir, mode="mmap")
            self.ple_mode_label = f"ssd_{ple_mode}"
            print(
                f"[rank{rank}] PLE runtime mode: {ple_mode} "
                f"(SSD-mmap from {stage_dir / 'ple_ngram.safetensors'})",
                flush=True,
            )

        if rank == 0:
            self.prelude_ids: List[int] = list(self.manifest.get("prelude", []))
            self.coda_ids: List[int] = list(self.manifest.get("coda", []))
            self.has_prelude: bool = len(self.prelude_ids) > 0
            self.embed_tokens = nn.Embedding(text_cfg.vocab_size, text_cfg.hidden_size)
            self.prelude_layers = [Qwen4ExpDecoderLayer(text_cfg, li) for li in self.prelude_ids]
            self.coda_layers = [Qwen4ExpDecoderLayer(text_cfg, li) for li in self.coda_ids]
            self.hyper_connection_mixer = Qwen4ExpGatedResidual(text_cfg, use_combine=False)
            self.lm_head = nn.Linear(text_cfg.hidden_size, text_cfg.vocab_size, bias=False)
            self.mtp = Qwen4ExpMTPModule(text_cfg)

            def map_r0(local_path: str) -> Optional[str]:
                if local_path == "embed_tokens":
                    return "language_model.model.embed_tokens"
                if local_path == "lm_head":
                    return "language_model.lm_head"
                if local_path.startswith("hyper_connection_mixer"):
                    return "language_model.model." + local_path
                if local_path.startswith("mtp."):
                    return local_path
                if local_path.startswith("prelude_layers."):
                    parts = local_path.split(".", 2)
                    li = self.prelude_ids[int(parts[1])]
                    return f"language_model.model.layers.{li}.{parts[2]}" if len(parts) > 2 else None
                if local_path.startswith("coda_layers."):
                    parts = local_path.split(".", 2)
                    li = self.coda_ids[int(parts[1])]
                    return f"language_model.model.layers.{li}.{parts[2]}" if len(parts) > 2 else None
                return None

            _apply_stage_quantize(self, map_r0, quant_cfg, raw_weights)

            prefix_map: List[Tuple[str, str]] = [
                ("language_model.model.embed_tokens.", "embed_tokens."),
                ("language_model.model.hyper_connection_mixer.", "hyper_connection_mixer."),
                ("language_model.lm_head.", "lm_head."),
                ("mtp.", "mtp."),
            ]
            for idx, li in enumerate(self.prelude_ids):
                prefix_map.append((f"language_model.model.layers.{li}.", f"prelude_layers.{idx}."))
            for idx, li in enumerate(self.coda_ids):
                prefix_map.append((f"language_model.model.layers.{li}.", f"coda_layers.{idx}."))

            if self.has_ple:
                for li in getattr(text_cfg, "ple_layer_ids", ()):
                    sk = f"language_model.model.layers.{int(li) - 1}.ple.ple_embedding.ngram_embedding.weight_scale"
                    if sk not in raw_weights:
                        raw_weights[sk] = mx.ones((1,), dtype=mx.bfloat16)

            mapped = _sanitize_stage_weights(raw_weights, prefix_map)
            if self.manifest.get("rmsnorm_ones_centered"):
                recentered = _apply_rmsnorm_recenter(self, mapped)
                print(f"[rank0] Recentered {recentered} ones-centered Qwen4ExpRMSNorm weights", flush=True)
            self.load_weights(list(mapped.items()), strict=True)
            del raw_weights, mapped

            self.pre_ssm_idx = next((i for i, l in enumerate(self.prelude_layers) if l.is_linear), None)
            self.pre_fa_idx = next((i for i, l in enumerate(self.prelude_layers) if not l.is_linear), None)
            self.coda_ssm_idx = next((i for i, l in enumerate(self.coda_layers) if l.is_linear), None)
            self.coda_fa_idx = next((i for i, l in enumerate(self.coda_layers) if not l.is_linear), None)
            self.layer_ids = self.prelude_ids + self.coda_ids

            if self.draft_lm_head_bits in (2, 3, 4):
                self.draft_lm_head = _build_draft_lm_head(self.lm_head, bits=self.draft_lm_head_bits)
            else:
                self.draft_lm_head = None

            if self.has_ple:
                self._bind_ple_layer(self.prelude_layers, ple_interleaved, ple_cache_rows)
        else:
            self.has_prelude = False
            self.layer_ids: List[int] = list(self.manifest["layers"])
            if self.has_embed:
                self.embed_tokens = nn.Embedding(text_cfg.vocab_size, text_cfg.hidden_size)
            self.layers = [Qwen4ExpDecoderLayer(text_cfg, li) for li in self.layer_ids]

            def map_worker(local_path: str) -> Optional[str]:
                if self.has_embed and local_path == "embed_tokens":
                    return "language_model.model.embed_tokens"
                if local_path.startswith("layers."):
                    parts = local_path.split(".", 2)
                    li = self.layer_ids[int(parts[1])]
                    return f"language_model.model.layers.{li}.{parts[2]}" if len(parts) > 2 else None
                return None

            _apply_stage_quantize(self, map_worker, quant_cfg, raw_weights)
            prefix_map = []
            if self.has_embed:
                prefix_map.append(("language_model.model.embed_tokens.", "embed_tokens."))
            for idx, li in enumerate(self.layer_ids):
                prefix_map.append((f"language_model.model.layers.{li}.", f"layers.{idx}."))

            if self.has_ple:
                for li in getattr(text_cfg, "ple_layer_ids", ()):
                    sk = f"language_model.model.layers.{int(li) - 1}.ple.ple_embedding.ngram_embedding.weight_scale"
                    if sk not in raw_weights:
                        raw_weights[sk] = mx.ones((1,), dtype=mx.bfloat16)

            mapped = _sanitize_stage_weights(raw_weights, prefix_map)
            if self.manifest.get("rmsnorm_ones_centered"):
                recentered = _apply_rmsnorm_recenter(self, mapped)
                print(f"[rank{rank}] Recentered {recentered} ones-centered Qwen4ExpRMSNorm weights", flush=True)
            self.load_weights(list(mapped.items()), strict=True)
            del raw_weights, mapped

            self.ssm_idx = next((i for i, l in enumerate(self.layers) if l.is_linear), None)
            self.fa_idx = next((i for i, l in enumerate(self.layers) if not l.is_linear), None)

            if self.has_ple:
                self._bind_ple_layer(self.layers, ple_interleaved, ple_cache_rows)

        compiled = compile_hyper_connections(self)
        pruned_layers = 0
        if moe_top_k > 0 or moe_top_k_mid > 0:
            pairs = (
                list(zip(self.prelude_ids, self.prelude_layers)) + list(zip(self.coda_ids, self.coda_layers))
                if self.rank == 0
                else list(zip(self.layer_ids, self.layers))
            )
            for li, layer in pairs:
                if "mlp" in layer and hasattr(layer["mlp"], "top_k"):
                    if moe_top_k > 0:
                        layer["mlp"].top_k = int(moe_top_k)
                        pruned_layers += 1
                    elif moe_top_k_mid > 0 and 4 <= li <= 35:
                        layer["mlp"].top_k = int(moe_top_k_mid)
                        pruned_layers += 1
            if pruned_layers:
                print(
                    f"[rank{rank}] MoE top_k override applied to {pruned_layers} layers "
                    f"(moe_top_k={moe_top_k}, moe_top_k_mid={moe_top_k_mid})",
                    flush=True,
                )
        omlx_gdn = False
        try:
            from omlx.patches.qwen35_gdn_prework import apply_qwen35_gdn_prework_patch

            omlx_gdn = bool(apply_qwen35_gdn_prework_patch())
        except Exception:
            pass
        compiled_mlps = 0
        zinc_mlps = 0
        use_zinc_moe = os.environ.get("QWEN4_ZINC_MOE", "1").strip().lower() not in ("0", "false", "no", "off")
        if compile_mlp:
            wrap_zinc = None
            if use_zinc_moe:
                try:
                    from zinc_kernels import wrap_zinc_moe as wrap_zinc
                except Exception:
                    wrap_zinc = None
            all_layers = (self.prelude_layers + self.coda_layers) if self.rank == 0 else self.layers
            for layer in all_layers:
                if "mlp" in layer:
                    raw_mlp = layer["mlp"]
                    comp_mlp = mx.compile(raw_mlp)
                    wrapped = wrap_zinc(raw_mlp, comp_mlp) if wrap_zinc is not None else None
                    if wrapped is not None:
                        layer["mlp"] = wrapped
                        zinc_mlps += 1
                    else:
                        layer["mlp"] = comp_mlp
                    compiled_mlps += 1
            if self.rank == 0 and getattr(self, "mtp", None) is not None:
                for layer in self.mtp.layers:
                    if "mlp" in layer:
                        raw_mlp = layer["mlp"]
                        comp_mlp = mx.compile(raw_mlp)
                        wrapped = wrap_zinc(raw_mlp, comp_mlp) if wrap_zinc is not None else None
                        if wrapped is not None:
                            layer["mlp"] = wrapped
                            zinc_mlps += 1
                        else:
                            layer["mlp"] = comp_mlp
                        compiled_mlps += 1
        qkv_patched = 0
        if self.kv_bits > 0:
            from gathered_qkv import install_gathered_qkv
            qkv_patched = install_gathered_qkv(self)
        fused_projs = self._fuse_stage_projections()
        mx.eval(self.parameters())
        print(
            f"[rank{rank}] Topology={self.topology} kv_bits={self.kv_bits} "
            f"compiled={compiled} HC paths, compiled_mlps={compiled_mlps}, "
            f"zinc_mlps={zinc_mlps}, omlx_gdn={omlx_gdn}, gathered_qkv={qkv_patched}, fused_projs={fused_projs}",
            flush=True,
        )

    @staticmethod
    def _fuse_qlinears(mods: List[Any]) -> Optional[Tuple[mx.array, mx.array, Optional[mx.array], List[int], int, int, str]]:
        if len(mods) < 2 or not all(isinstance(m, nn.QuantizedLinear) and getattr(m, "bias", None) is None for m in mods):
            return None
        bits = mods[0].bits
        gs = mods[0].group_size
        mode = getattr(mods[0], "mode", "affine")
        has_b = mods[0].biases is not None
        if not all(m.bits == bits and m.group_size == gs and getattr(m, "mode", "affine") == mode and (m.biases is not None) == has_b for m in mods):
            return None
        w_cat = mx.concatenate([m.weight for m in mods], axis=0)
        s_cat = mx.concatenate([m.scales for m in mods], axis=0)
        b_cat = mx.concatenate([m.biases for m in mods], axis=0) if has_b else None
        mx.eval(w_cat, s_cat, *([b_cat] if b_cat is not None else []))
        splits: List[int] = []
        off = 0
        for m in mods:
            n = int(m.weight.shape[0])
            # Zero-copy contiguous views preserve 0 extra RAM while keeping prefill intact
            m.weight = w_cat[off : off + n]
            m.scales = s_cat[off : off + n]
            if b_cat is not None:
                m.biases = b_cat[off : off + n]
            off += n
            splits.append(off)
        return w_cat, s_cat, b_cat, splits[:-1], gs, bits, mode

    def _fuse_stage_projections(self) -> int:
        count = 0
        all_layers = list((self.prelude_layers + self.coda_layers) if self.rank == 0 else self.layers)
        if self.rank == 0 and getattr(self, "mtp", None) is not None:
            all_layers.extend(self.mtp.layers)
        for layer in all_layers:
            if layer.is_linear and "linear_attn" in layer:
                gdn = layer["linear_attn"]
                fq4 = self._fuse_qlinears([gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a])
                if fq4 is not None:
                    gdn._fused_qkvzba = fq4
                    count += 1
                else:
                    fq = self._fuse_qlinears([gdn.in_proj_qkv, gdn.in_proj_z])
                    if fq is not None:
                        gdn._fused_qkvz = fq
                        count += 1
                    fba = self._fuse_qlinears([gdn.in_proj_b, gdn.in_proj_a])
                    if fba is not None:
                        gdn._fused_ba = ("q", fba)
                        count += 1
                    elif (
                        type(gdn.in_proj_b) is nn.Linear
                        and type(gdn.in_proj_a) is nn.Linear
                        and getattr(gdn.in_proj_b, "bias", None) is None
                        and getattr(gdn.in_proj_a, "bias", None) is None
                    ):
                        nb = int(gdn.in_proj_b.weight.shape[0])
                        w_ba = mx.concatenate([gdn.in_proj_b.weight, gdn.in_proj_a.weight], axis=0)
                        mx.eval(w_ba)
                        gdn.in_proj_b.weight = w_ba[:nb]
                        gdn.in_proj_a.weight = w_ba[nb:]
                        gdn._fused_ba = ("lin", (w_ba, nb))
                        count += 1
                gdn._compiled_norm_out = mx.compile(
                    lambda o, z, _g=gdn: _g.out_proj(_g.norm(o, z).reshape(o.shape[0], o.shape[1], -1))
                )
                gdn._q_scale_cache = {
                    mx.bfloat16: mx.array(gdn.head_k_dim**-0.5, dtype=mx.bfloat16),
                    mx.float16: mx.array(gdn.head_k_dim**-0.5, dtype=mx.float16),
                }
                gdn._k_scale_cache = {
                    mx.bfloat16: mx.array(1.0, dtype=mx.bfloat16),
                    mx.float16: mx.array(1.0, dtype=mx.float16),
                }
                mx.eval(*gdn._q_scale_cache.values(), *gdn._k_scale_cache.values())
            elif (not layer.is_linear) and "self_attn" in layer:
                attn = layer["self_attn"]
                fq4 = self._fuse_qlinears([attn.q_proj, attn.k_proj, attn.v_proj, attn.indexer.index_qk_proj])
                if fq4 is not None:
                    attn._fused_qkvi = fq4
                    count += 1
                else:
                    fq = self._fuse_qlinears([attn.q_proj, attn.k_proj, attn.v_proj])
                    if fq is not None:
                        attn._fused_qkv = fq
                        count += 1
        return count

    def _bind_ple_layer(
        self,
        layers: List[Qwen4ExpDecoderLayer],
        ple_interleaved: bool,
        ple_cache_rows: int,
    ) -> None:
        for layer in layers:
            ple = getattr(layer, "ple", None)
            if ple is None:
                continue
            emb = ple.ple_embedding
            if ple_interleaved:
                inter_rel = self.manifest.get("ple_interleaved_dir", "ple_interleaved")
                inter_manifest = self.stage_dir / inter_rel / "ple_manifest.json"
                if inter_manifest.is_file():
                    old_emb = emb.ngram_embedding
                    try:
                        emb.ngram_embedding = ParallelPreadPLEStore(
                            inter_manifest, cache_rows=ple_cache_rows, workers=16
                        )
                        self.ple_mode_label = f"interleaved_pread16_lru_{ple_cache_rows}"
                    except Exception as exc:
                        from mlx_vlm.models.qwen4_exp.ple_storage import QuantizedMMapNGramEmbedding

                        print(
                            f"[rank{self.rank}] ParallelPreadPLEStore fallback ({exc}); using mmap",
                            flush=True,
                        )
                        emb.ngram_embedding = QuantizedMMapNGramEmbedding(
                            inter_manifest, cache_rows=ple_cache_rows
                        )
                        self.ple_mode_label = f"interleaved_lru_{ple_cache_rows}"
                    if hasattr(old_emb, "close"):
                        old_emb.close()
                    print(
                        f"[rank{self.rank}] Bound interleaved PLE store ({self.ple_mode_label}, {inter_manifest})",
                        flush=True,
                    )
            self._ple_emb_ref = emb.ngram_embedding
            self._precomputed_ple_emb: Optional[mx.array] = None
            orig_emb_call = emb.__call__

            def _zero_sync_emb_call(input_ids: mx.array, cache: Optional[ArraysCache]):
                pre = self._precomputed_ple_emb
                if pre is not None:
                    self._precomputed_ple_emb = None
                    if cache is not None:
                        ids64 = input_ids.astype(mx.int64)
                        prev = emb._previous_context(ids64, cache)
                        cache.update_window(3, mx.concatenate([prev, ids64], axis=-1), emb.context_len)
                    return pre
                return orig_emb_call(input_ids, cache)

            emb.__call__ = _zero_sync_emb_call
            self._ple_np_cfg = (
                int(emb.ngram_size),
                int(emb.heads_per_ngram),
                int(emb.context_len),
                int(emb.eos_token_id),
                [int(x) for x in np.array(emb.layer_multipliers).tolist()],
                np.array(emb.ngram_heads_vocab_sizes, dtype=np.int64),
                np.array(emb.ngram_heads_offsets, dtype=np.int64),
            )
            break

    # ---------------- Cache Lifecycle ---------------- #

    def _make_layer_caches(self, layers: List[Qwen4ExpDecoderLayer], layer_ids: List[int]) -> List[Any]:
        out = []
        n_total = int(self.text.num_hidden_layers)
        for layer, li in zip(layers, layer_ids):
            if layer.is_linear:
                out.append(ArraysCache(size=4 if "ple" in layer else 2))
            elif self.kv_bits in (4, 8, 84) and should_quantize_kv_layer(li, n_total):
                if self.kv_bits == 84:
                    from gathered_qkv import AsymmetricQSAQuantizedKVCache
                    qc = AsymmetricQSAQuantizedKVCache(group_size=64, k_bits=8, v_bits=4)
                else:
                    qc = QSAQuantizedKVCache(group_size=64, bits=self.kv_bits)
                qc.geometric_growth = False
                qc.step = 2048
                out.append(qc)
            else:
                fc = QSAKVCache()
                fc.geometric_growth = False
                fc.step = 2048
                out.append(fc)
        return out

    def make_cache(self) -> Any:
        if self.rank == 0:
            return (
                self._make_layer_caches(self.prelude_layers, self.prelude_ids),
                self._make_layer_caches(self.coda_layers, self.coda_ids),
            )
        return self._make_layer_caches(self.layers, self.layer_ids)

    def make_mtp_cache(self) -> List[QSAKVCache]:
        return [QSAKVCache() for _ in self.mtp.layers]

    # ---------------- Speculative Verification Transactions ---------------- #

    @staticmethod
    def _flat_caches(caches: Any) -> List[Any]:
        if isinstance(caches, tuple):
            return list(caches[0]) + list(caches[1])
        return list(caches)

    def begin_speculative(self, caches: Any, length: int, batched: bool = False) -> Any:
        flat = self._flat_caches(caches)
        if not batched:
            return start_speculative_cache(flat, length)
        qsa_offsets = [(c, int(c.offset)) for c in flat if isinstance(c, (QSAKVCache, QSAQuantizedKVCache))]
        arr_snaps = [
            (c, [None if x is None else x for x in c.cache])
            for c in flat
            if isinstance(c, ArraysCache)
        ]
        return {"batched": True, "length": int(length), "qsa_offsets": qsa_offsets, "arr_snaps": arr_snaps}

    def commit_speculative(
        self,
        caches: Any,
        tx: Optional[Any],
        keep_len: int,
        block_size: int,
    ) -> None:
        if tx is None:
            return
        flat = self._flat_caches(caches)
        accepted = max(0, int(keep_len) - 1)
        if isinstance(tx, dict) and tx.get("batched"):
            trim_n = max(0, int(block_size) - int(keep_len))
            try:
                if trim_n > 0:
                    for c, _orig_off in tx["qsa_offsets"]:
                        c.trim(trim_n)
                for c in flat:
                    rec = getattr(c, "_batch_spec_gdn", None)
                    if rec is not None:
                        delattr(c, "_batch_spec_gdn")
                        if keep_len < block_size:
                            conv_state_b, mixed_qkv_b, bi, stacked_states, ks_m1 = rec
                            # Lazy conv_input rollback: only materialize when a draft is actually rejected!
                            ci = mx.concatenate([conv_state_b[bi : bi + 1], mixed_qkv_b[bi : bi + 1]], axis=1)
                            c.cache[0] = ci[:, keep_len : keep_len + ks_m1, :]
                            c.cache[1] = stacked_states[bi : bi + 1, keep_len - 1, :, :, :]
                            if hasattr(c, "_batch_conv_ref"):
                                delattr(c, "_batch_conv_ref")
                            if keep_len == 1:
                                st0 = stacked_states[:, 0, :, :, :]
                                c._batch_ssm_ref = (c.cache[1], st0, bi, int(st0.shape[0]))
                            elif hasattr(c, "_batch_ssm_ref"):
                                delattr(c, "_batch_ssm_ref")
                    snap = getattr(c, "_qwen4_exp_ple_speculative_state", None)
                    if snap is not None:
                        _Qwen4LangCls._validate_ple_snapshot(snap, [accepted])
                        _Qwen4LangCls._restore_ple_state(c, snap, [accepted])
            finally:
                _Qwen4LangCls._discard_ple_snapshots(flat)
            return
        pending_ple = []
        try:
            for c in flat:
                snap = getattr(c, "_qwen4_exp_ple_speculative_state", None)
                if snap is not None:
                    _Qwen4LangCls._validate_ple_snapshot(snap, [accepted])
                    pending_ple.append((c, snap))
            rollback_cache_transaction(flat, tx, accepted, block_size)
            for c, snap in pending_ple:
                _Qwen4LangCls._restore_ple_state(c, snap, [accepted])
        finally:
            _Qwen4LangCls._discard_ple_snapshots(flat)

    def abort_speculative(self, caches: Any, tx: Optional[Any]) -> None:
        flat = self._flat_caches(caches)
        if isinstance(tx, dict) and tx.get("batched"):
            for c, orig_off in tx["qsa_offsets"]:
                delta = int(c.offset) - orig_off
                if delta > 0:
                    c.trim(delta)
            for c, prev_arrs in tx["arr_snaps"]:
                c.cache = list(prev_arrs)
                for attr in ("_batch_spec_gdn", "_batch_conv_ref", "_batch_ssm_ref"):
                    if hasattr(c, attr):
                        delattr(c, attr)
            _Qwen4LangCls._discard_ple_snapshots(flat)
            return
        if tx is not None and tx.active:
            tx.abort()
        _Qwen4LangCls._discard_ple_snapshots(flat)

    # ---------------- Distributed Prefix Cache Snapshot / Restore ---------------- #

    def snapshot_prefix(self, caches: Any) -> list:
        """Clone fixed-size GDN/PLE ArraysCaches and record QSA KV offsets (zero KV copy)."""
        snap = []
        eval_arrays = []
        for c in self._flat_caches(caches):
            if isinstance(c, (QSAKVCache, QSAQuantizedKVCache)):
                snap.append(("qsa", int(c.offset)))
            else:
                c2 = ArraysCache(len(c.cache))
                c2.cache = [None if x is None else mx.contiguous(x) for x in c.cache]
                snap.append(("arr", c2))
                for arr in c2.cache:
                    if arr is not None:
                        eval_arrays.append(arr)
        if eval_arrays:
            mx.eval(*eval_arrays)
        return snap

    def restore_prefix(self, caches: Any, snap: list) -> Any:
        """Rewind QSA KV caches in-place to saved offsets and swap in cloned GDN/PLE states."""
        flat = self._flat_caches(caches)
        restored = []
        for c, entry in zip(flat, snap):
            if entry[0] == "qsa":
                saved_offset = entry[1]
                delta = int(c.offset) - saved_offset
                if delta < 0:
                    raise RuntimeError(f"Rank {self.rank}: QSA prefix restore {saved_offset} > {c.offset}")
                if delta > 0:
                    trimmed = c.trim(delta)
                    if trimmed != delta:
                        raise RuntimeError(f"Rank {self.rank}: QSA prefix trim failed (delta={delta}, got={trimmed})")
                restored.append(c)
            else:
                restored.append(entry[1])
        if self.rank == 0:
            n_pre = len(self.prelude_layers)
            return (restored[:n_pre], restored[n_pre:])
        return restored

    # ---------------- Forward Passes & Profiler Hooks ---------------- #

    def ple_cache_stats(self) -> Dict[str, Any]:
        emb = self._ple_emb_ref
        if emb is None:
            return {}
        if hasattr(emb, "stats"):
            st = emb.stats() if callable(emb.stats) else emb.stats
            hits = int(getattr(st, "cache_hits", 0))
            misses = int(getattr(st, "cache_misses", 0))
            tot = hits + misses
            return {
                "hits": hits,
                "misses": misses,
                "hit_rate": round(hits / tot, 4) if tot else 0.0,
            }
        return {
            "rows_read": int(getattr(emb, "rows_read", 0)),
            "last_prefetch_hit": bool(getattr(emb, "last_prefetch_hit", False)),
        }

    def _compute_ple_row_ids_np(self, tok_ids_np: np.ndarray, hist_ids_np: np.ndarray) -> Optional[np.ndarray]:
        cfg = getattr(self, "_ple_np_cfg", None)
        if cfg is None:
            return None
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
        prev_eos_inc = np.maximum.accumulate(eos_pos, axis=1)
        prev_eos = np.concatenate([np.full((batch, 1), -1, dtype=np.int64), prev_eos_inc[:, :-1]], axis=1)
        pos_in_seg = pos[None, :] - (prev_eos + 1)

        shifted = [token_history]
        for sh in range(1, ngram_size):
            src_pos = pos - sh
            g_pos = np.broadcast_to(np.maximum(src_pos, 0)[None, :], (batch, seq_len))
            vals = np.take_along_axis(token_history, g_pos, axis=1)
            valid = (pos_in_seg >= sh) & (src_pos[None, :] >= 0)
            shifted.append(np.where(valid, vals, eos_id))

        blocks = []
        for ng in range(2, ngram_size + 1):
            start = (ng - 2) * heads_per_ngram
            end = start + heads_per_ngram
            mixed = shifted[0] * mults[0]
            for p in range(1, ng):
                mixed = np.bitwise_xor(mixed, shifted[p] * mults[p])
            nids = (mixed[..., None] % vocab_sizes[start:end][None, None, :]) + offsets[start:end][None, None, :]
            blocks.append(nids)
        return np.concatenate(blocks, axis=-1)[:, -length:, :]

    def prefetch_ple_np(self, tok_ids_np: np.ndarray, hist_ids_np: np.ndarray) -> None:
        """Pure-NumPy, Metal-thread-safe SSD PLE prefetch for background TCP reader threads."""
        emb_ref = getattr(self, "_ple_emb_ref", None)
        if emb_ref is None or getattr(emb_ref, "prefetch", None) is None:
            return
        row_ids = self._compute_ple_row_ids_np(tok_ids_np, hist_ids_np)
        if row_ids is not None:
            emb_ref.prefetch(row_ids)

    def lookup_ple_np_u16(self, tok_ids_np: np.ndarray, hist_ids_np: np.ndarray) -> Optional[np.ndarray]:
        """Pure-NumPy, Metal-thread-safe PLE slab lookup -> [B, L, ple_embed_dim] uint16 bfloat16."""
        emb_ref = getattr(self, "_ple_emb_ref", None)
        if emb_ref is None or not isinstance(emb_ref, ParallelPreadPLEStore):
            return None
        row_ids = self._compute_ple_row_ids_np(tok_ids_np, hist_ids_np)
        if row_ids is None:
            return None
        flat_ids = row_ids.reshape(-1)
        if not flat_ids.size:
            return None
        out_u16 = emb_ref._read_deq_rows_u16(flat_ids)
        return out_u16.reshape(int(row_ids.shape[0]), int(row_ids.shape[1]), -1)

    def lookup_ple_cpu_batch(self, tok_ids_np: np.ndarray, hist_ids_np: np.ndarray) -> Optional[mx.array]:
        """Pre-assemble [B, L, ple_embed_dim] bf16 PLE embeddings on CPU BEFORE Metal dispatch (zero mid-pass sync!)."""
        emb_ref = getattr(self, "_ple_emb_ref", None)
        if emb_ref is None or not isinstance(emb_ref, ParallelPreadPLEStore):
            return None
        row_ids = self._compute_ple_row_ids_np(tok_ids_np, hist_ids_np)
        if row_ids is None:
            return None
        vals = emb_ref(row_ids)
        return vals.reshape(*vals.shape[:-2], -1)

    def prefetch_ple(self, next_ids: mx.array, prev_ids: mx.array) -> None:
        """Prefetch SSD-mmap PLE rows for the next chunk while current chunk runs."""
        if not self.has_ple:
            return
        search_layers = self.prelude_layers if self.rank == 0 else self.layers
        for layer in search_layers:
            ple = getattr(layer, "ple", None)
            if ple is None:
                continue
            emb = ple.ple_embedding
            if getattr(emb.ngram_embedding, "prefetch", None) is None:
                continue
            fill = mx.full((prev_ids.shape[0], emb.context_len), emb.eos_token_id, dtype=mx.int64)
            hist = mx.concatenate([fill, prev_ids.astype(mx.int64)], axis=-1)
            emb.prefetch(next_ids, hist[:, -emb.context_len :])

    def _run_layers(
        self,
        layers: List[Qwen4ExpDecoderLayer],
        caches: List[Any],
        hidden_states: mx.array,
        input_ids: Optional[mx.array],
        fa_idx: Optional[int],
        ssm_idx: Optional[int],
        target_verify: bool = False,
        speculative: bool = False,
        leave_deferred: bool = False,
        measure_ple: bool = False,
    ) -> Tuple[mx.array, Any, float]:
        fa_mask = _create_qwen3_5_attention_mask(hidden_states, caches[fa_idx]) if fa_idx is not None else None
        ssm_mask = q35_language._create_qwen3_5_ssm_mask(hidden_states, caches[ssm_idx]) if ssm_idx is not None else None
        defer = hc_fused.write_enabled()
        write = None
        last_i = len(layers) - 1
        ple_ms = 0.0
        need_gdn_sink = speculative or target_verify
        for i, (layer, lcache) in enumerate(zip(layers, caches)):
            lmask = ssm_mask if layer.is_linear else fa_mask
            do_defer = defer and (leave_deferred or i < last_i)
            is_ple_layer = measure_ple and ("ple" in layer)
            if is_ple_layer:
                mx.eval(hidden_states)
                t_p0 = time.perf_counter()
            out = layer(
                hidden_states,
                input_ids,
                mask=lmask,
                cache=lcache,
                position_ids=None,
                gdn_sink=[] if need_gdn_sink else None,
                target_verify=target_verify,
                write=write,
                defer_write=do_defer,
            )
            if do_defer:
                hidden_states, write = out[0], out[1:]
            else:
                hidden_states, write = out, None
            if is_ple_layer:
                mx.eval(hidden_states)
                ple_ms = (time.perf_counter() - t_p0) * 1000.0
            elif not layer.is_linear and hidden_states.shape[1] >= 64:
                # Flush QSA prefill temporary score/gather buffers per QSA layer to prevent 8 GB Air peak spikes.
                if write is not None:
                    mx.eval(hidden_states, *write)
                else:
                    mx.eval(hidden_states)
            elif hidden_states.shape[1] <= 8 and ((i + 1) % 2 == 0) and i < last_i:
                # _EAGER_DISPATCH: kick off Metal execution while Python builds subsequent layers (+5-11% bit-exact).
                if write is not None:
                    mx.async_eval(hidden_states, *write)
                else:
                    mx.async_eval(hidden_states)
        return hidden_states, write, ple_ms

    def forward_prelude(
        self,
        tokens: mx.array,
        caches: Tuple[List[Any], List[Any]],
        target_verify: bool = False,
        speculative: bool = False,
        measure_ple: bool = False,
    ) -> Tuple[mx.array, float]:
        """Topology A Rank 0 Prelude: embed -> tile(hc_count) -> prelude_layers."""
        pre_caches, _ = caches
        h = self.embed_tokens(tokens)
        h = mx.tile(h, (1, 1, self.text.hc_count))
        h, _, ple_ms = self._run_layers(
            self.prelude_layers,
            pre_caches,
            h,
            input_ids=tokens,
            fa_idx=self.pre_fa_idx,
            ssm_idx=self.pre_ssm_idx,
            target_verify=target_verify,
            speculative=speculative,
            leave_deferred=False,
            measure_ple=measure_ple,
        )
        return h, ple_ms

    def forward_tokens(
        self,
        tokens: mx.array,
        caches: List[Any],
        target_verify: bool = False,
        speculative: bool = False,
        measure_ple: bool = False,
        precomputed_ple: Optional[mx.array] = None,
    ) -> Tuple[mx.array, float]:
        """Topology F Rank 1 Prelude: embed -> tile(hc_count) -> layers 0..N-1 (with SSD PLE)."""
        self._precomputed_ple_emb = precomputed_ple
        try:
            h = self.embed_tokens(tokens)
            h = mx.tile(h, (1, 1, self.text.hc_count))
            h, _, ple_ms = self._run_layers(
                self.layers,
                caches,
                h,
                input_ids=tokens,
                fa_idx=self.fa_idx,
                ssm_idx=self.ssm_idx,
                target_verify=target_verify,
                speculative=speculative,
                leave_deferred=False,
                measure_ple=measure_ple,
            )
            return h, ple_ms
        finally:
            self._precomputed_ple_emb = None

    def forward_coda(
        self,
        h: mx.array,
        caches: Tuple[List[Any], List[Any]],
        target_verify: bool = False,
        speculative: bool = False,
        return_timing: bool = False,
        head_mode: str = "all",
        eval_output: bool = True,
    ) -> Tuple[Optional[mx.array], mx.array, float, float]:
        """Rank 0 Coda: coda_layers -> hyper_connection_mixer -> lm_head.

        head_mode:
          - "all"  : compute logits for all tokens (decode / verify)
          - "last" : compute logits for only the final token (final prefill chunk — 29x faster!)
          - "none" : skip lm_head completely (non-final prefill chunks)
        Returns `(logits_or_None, raw_hidden, coda_layers_ms, lm_head_ms)`.
        """
        _, coda_caches = caches
        t0 = time.perf_counter()
        h, write, _ = self._run_layers(
            self.coda_layers,
            coda_caches,
            h,
            input_ids=None,
            fa_idx=self.coda_fa_idx,
            ssm_idx=self.coda_ssm_idx,
            target_verify=target_verify,
            speculative=speculative,
            leave_deferred=True,
        )
        if write is not None:
            mixed, raw_hidden = self.hyper_connection_mixer(h, target_verify=target_verify, write=write)
        else:
            raw_hidden = h
            mixed = self.hyper_connection_mixer(h, target_verify=target_verify)
        if head_mode == "none":
            if eval_output:
                mx.eval(raw_hidden)
            return None, raw_hidden, (time.perf_counter() - t0) * 1000.0, 0.0
        head_in = mixed[:, -1:, :] if head_mode == "last" else mixed
        if return_timing:
            mx.eval(head_in, raw_hidden)
            t1 = time.perf_counter()
            logits = self.lm_head(head_in)
            mx.eval(logits)
            t2 = time.perf_counter()
            return logits, raw_hidden, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0
        logits = self.lm_head(head_in)
        if eval_output:
            mx.eval(logits, raw_hidden)
        t2 = time.perf_counter()
        return logits, raw_hidden, (t2 - t0) * 1000.0, 0.0

    def mtp_forward(
        self,
        hidden_states: mx.array,
        next_token_ids: mx.array,
        mtp_cache: List[QSAKVCache],
        return_hidden: bool = False,
        return_timing: bool = False,
        skip_head: bool = False,
        last_only: bool = False,
        eval_skip: bool = True,
    ):
        t0 = time.perf_counter()
        mtp_out, hc_hidden = self.mtp(
            hidden_states,
            next_token_ids,
            self.embed_tokens,
            mtp_cache,
        )
        if skip_head:
            if eval_skip:
                mx.eval(hc_hidden)
            t1 = time.perf_counter()
            if return_timing:
                return None, hc_hidden, (t1 - t0) * 1000.0, 0.0
            return (None, hc_hidden) if return_hidden else None

        head_in = mtp_out[:, -1:, :] if last_only else mtp_out
        if return_timing:
            mx.eval(head_in, hc_hidden)
            t1 = time.perf_counter()
            head = self.draft_lm_head if self.draft_lm_head is not None else self.lm_head
            logits = head(head_in)
            mx.eval(logits)
            t2 = time.perf_counter()
            return logits, hc_hidden, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

        head = self.draft_lm_head if self.draft_lm_head is not None else self.lm_head
        logits = head(head_in)
        if return_hidden:
            return logits, hc_hidden
        return logits

    def forward_stage(
        self,
        h: mx.array,
        caches: List[Any],
        target_verify: bool = False,
        speculative: bool = False,
    ) -> mx.array:
        """Pure decoder stage (Ranks 1, 2, 3 in Topo A; Ranks 2, 3 in Topo F)."""
        h, _, _ = self._run_layers(
            self.layers,
            caches,
            h,
            input_ids=None,
            fa_idx=self.fa_idx,
            ssm_idx=self.ssm_idx,
            target_verify=target_verify,
            speculative=speculative,
            leave_deferred=False,
        )
        return h

    def close(self) -> None:
        if self._ple_emb_ref is not None and hasattr(self._ple_emb_ref, "close"):
            self._ple_emb_ref.close()

    # ---------------- Heterogeneous Micro-Batched Forward (Ablation A2) ---------------- #

    @staticmethod
    def _batched_gdn_spec_forward(gdn: Any, mixed: mx.array, c_list: List[ArraysCache], state_steps: int) -> mx.array:
        """Truly-batched GDN forward for B>=2, L>=2 capturing per-step rollback states in ONE Metal kernel."""
        from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update_with_states

        B, S, _ = mixed.shape
        fq4 = getattr(gdn, "_fused_qkvzba", None)
        if fq4 is not None:
            w_c, s_c, b_c, splits, gs, bits, mode = fq4
            all4 = mx.quantized_matmul(mixed, w_c, s_c, b_c, transpose=True, group_size=gs, bits=bits, mode=mode)
            mixed_qkv = all4[..., : splits[0]]
            z = all4[..., splits[0] : splits[1]].reshape(B, S, -1, gdn.head_v_dim)
            b = all4[..., splits[1] : splits[2]]
            a = all4[..., splits[2] :]
        else:
            fq = getattr(gdn, "_fused_qkvz", None)
            if fq is not None:
                w_c, s_c, b_c, splits, gs, bits, mode = fq
                qkvz = mx.quantized_matmul(mixed, w_c, s_c, b_c, transpose=True, group_size=gs, bits=bits, mode=mode)
                mixed_qkv = qkvz[..., : splits[0]]
                z = qkvz[..., splits[0] :].reshape(B, S, -1, gdn.head_v_dim)
            else:
                mixed_qkv = gdn.in_proj_qkv(mixed)
                z = gdn.in_proj_z(mixed).reshape(B, S, -1, gdn.head_v_dim)
            fba = getattr(gdn, "_fused_ba", None)
            if fba is not None:
                kind, spec = fba
                if kind == "q":
                    w_c, s_c, b_c, splits, gs, bits, mode = spec
                    ba = mx.quantized_matmul(mixed, w_c, s_c, b_c, transpose=True, group_size=gs, bits=bits, mode=mode)
                    b, a = ba[..., : splits[0]], ba[..., splits[0] :]
                else:
                    w_ba, nb = spec
                    ba = mixed @ w_ba.T
                    b, a = ba[..., :nb], ba[..., nb:]
            else:
                b, a = gdn._project_gates(mixed)

        ks_m1 = gdn.conv_kernel_size - 1
        cref0 = getattr(c_list[0], "_batch_conv_ref", None)
        if (
            cref0 is not None
            and cref0[3] == B
            and all(
                (r := getattr(c, "_batch_conv_ref", None)) is not None
                and r[0] is c.cache[0]
                and r[1] is cref0[1]
                and r[2] == bi
                and r[3] == B
                for bi, c in enumerate(c_list)
            )
        ):
            conv_state = cref0[1]
        else:
            conv_states = [
                c.cache[0] if c.cache[0] is not None else mx.zeros((1, ks_m1, gdn.conv_dim), dtype=mixed.dtype)
                for c in c_list
            ]
            conv_state = mx.concatenate(conv_states, axis=0)
        new_conv = None
        if (
            mx.metal.is_available()
            and gdn.conv_kernel_size == 4
            and gdn.head_k_dim == 128
            and gdn.head_v_dim == 128
            and mixed.dtype in (mx.bfloat16, mx.float16)
            and gdn.conv1d.weight.dtype == mixed.dtype
            and getattr(gdn.conv1d, "bias", None) is None
        ):
            try:
                from omlx.patches.qwen35_gdn_prework import gdn_prework_fused

                q_sc_map = getattr(gdn, "_q_scale_cache", None)
                k_sc_map = getattr(gdn, "_k_scale_cache", None)
                q_scale = q_sc_map[mixed.dtype] if (q_sc_map and mixed.dtype in q_sc_map) else mx.array(gdn.head_k_dim**-0.5, dtype=mixed.dtype)
                k_scale = k_sc_map[mixed.dtype] if (k_sc_map and mixed.dtype in k_sc_map) else mx.array(1.0, dtype=mixed.dtype)
                q, k, v, new_conv = gdn_prework_fused(
                    mixed_qkv,
                    conv_state,
                    gdn.conv1d.weight,
                    q_scale,
                    k_scale,
                    gdn.num_k_heads,
                    gdn.num_v_heads,
                    gdn.head_k_dim,
                    gdn.head_v_dim,
                    l2=True,
                )
            except Exception:
                new_conv = None
        if new_conv is None:
            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
            conv_out = nn.silu(gdn.conv1d(conv_input))
            q, k, v = [
                t.reshape(B, S, h, d)
                for t, h, d in zip(
                    mx.split(conv_out, [gdn.key_dim, 2 * gdn.key_dim], -1),
                    [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
                    [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
                )
            ]
            q, k = gdn._normalize_qk(q, k)
            new_conv = conv_input[:, -ks_m1:, :]

        sref0 = getattr(c_list[0], "_batch_ssm_ref", None)
        if (
            sref0 is not None
            and sref0[3] == B
            and all(
                (r := getattr(c, "_batch_ssm_ref", None)) is not None
                and r[0] is c.cache[1]
                and r[1] is sref0[1]
                and r[2] == bi
                and r[3] == B
                for bi, c in enumerate(c_list)
            )
        ):
            state_in = sref0[1]
        else:
            ssm_states = [
                c.cache[1]
                if c.cache[1] is not None
                else mx.zeros((1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim), dtype=mx.float32)
                for c in c_list
            ]
            state_in = mx.concatenate(ssm_states, axis=0)
        out, final_state, stacked_states = gated_delta_update_with_states(
            q, k, v, a, b, gdn.A_log, gdn.dt_bias, state=state_in, mask=None, use_kernel=True, state_steps=state_steps
        )
        for bi, c in enumerate(c_list):
            c.cache[0] = new_conv[bi : bi + 1]
            c.cache[1] = final_state[bi : bi + 1]
            c._batch_conv_ref = (c.cache[0], new_conv, bi, B)
            c._batch_ssm_ref = (c.cache[1], final_state, bi, B)
            c._batch_spec_gdn = (conv_state, mixed_qkv, bi, stacked_states, ks_m1)
        cno = getattr(gdn, "_compiled_norm_out", None)
        if cno is not None:
            return cno(out, z)
        out = gdn.norm(out, z)
        return gdn.out_proj(out.reshape(B, S, -1))

    def _run_layers_batch(
        self,
        layers: List[Qwen4ExpDecoderLayer],
        per_req_caches: List[List[Any]],
        hidden_states: mx.array,
        input_ids: Optional[mx.array],
        fa_idx: Optional[int],
        speculative: bool = False,
        leave_deferred: bool = False,
    ) -> Tuple[mx.array, Any]:
        """Run B heterogeneous-context requests in one batched GPU pass (fast_verify=True).

        Truly batches 100% of MoE (40/40), 100% of GDN (30/40, including speculative L>=2 via
        gated_delta_update_with_states), Layer-0 PLE (batched pread16 + per-req rollback slice),
        QSA projections (10/40), and all Hyper-Connections with _EAGER_DISPATCH (mx.async_eval every 2L).
        """
        from mlx_vlm.models.qwen4_exp.language import _PLESpeculativeState, _hc_write

        B = len(per_req_caches)
        L = int(hidden_states.shape[1])
        defer = hc_fused.write_enabled()
        write = None
        last_i = len(layers) - 1
        h = hidden_states

        for i, layer in enumerate(layers):
            do_defer = defer and (leave_deferred or i < last_i)
            if "ple" in layer:
                if write is not None:
                    h = _hc_write(h, *write)
                    write = None
                c_list = [per_req_caches[b][i] for b in range(B)]
                bcache = ArraysCache(size=len(c_list[0].cache))
                for slot in range(len(c_list[0].cache)):
                    vals = [c.cache[slot] for c in c_list]
                    if vals[0] is not None:
                        bcache.cache[slot] = mx.concatenate(vals, axis=0)
                h = h + layer["ple"](h, input_ids, bcache, None, target_verify=(speculative and L > 1))
                snap_b = getattr(bcache, "_qwen4_exp_ple_speculative_state", None)
                for b in range(B):
                    for slot in range(len(bcache.cache)):
                        if bcache.cache[slot] is not None:
                            c_list[b].cache[slot] = bcache.cache[slot][b : b + 1]
                    if snap_b is not None:
                        c_list[b]._qwen4_exp_ple_speculative_state = _PLESpeculativeState(
                            history=snap_b.history[b : b + 1],
                            input_ids=snap_b.input_ids[b : b + 1],
                            conv_state=None if snap_b.conv_state is None else snap_b.conv_state[b : b + 1],
                            conv_inputs=snap_b.conv_inputs[b : b + 1],
                        )

            mixed, hyper_input, inj = layer["attn_hyper_connection"](h, target_verify=False, write=write)
            if layer.is_linear:
                c_list = [per_req_caches[b][i] for b in range(B)]
                if speculative and L > 1:
                    branch = self._batched_gdn_spec_forward(layer["linear_attn"], mixed, c_list, state_steps=L - 1)
                else:
                    bcache = ArraysCache(size=len(c_list[0].cache))
                    for slot in range(2):
                        vals = [c.cache[slot] for c in c_list]
                        if vals[0] is not None:
                            bcache.cache[slot] = mx.concatenate(vals, axis=0)
                    branch = layer["linear_attn"](mixed, mask=None, cache=bcache)
                    for b in range(B):
                        for slot in range(2):
                            if bcache.cache[slot] is not None:
                                c_list[b].cache[slot] = bcache.cache[slot][b : b + 1]
            else:
                branch = self._batched_qsa_decode_layer(
                    layer["self_attn"], mixed, [per_req_caches[b][i] for b in range(B)]
                )

            mixed, hyper_input, inj = layer["mlp_hyper_connection"](
                hyper_input, target_verify=False, write=(branch, inj)
            )
            branch = layer["mlp"](mixed)
            if do_defer:
                h, write = hyper_input, (branch, inj)
            else:
                h, write = _hc_write(hyper_input, branch, inj), None
            if _ASYNC_EVAL_STRIDE > 0 and ((i + 1) % _ASYNC_EVAL_STRIDE == 0) and i < last_i:
                if write is not None:
                    mx.async_eval(h, *write)
                else:
                    mx.async_eval(h)
        return h, write

    def forward_tokens_batch(
        self,
        tokens_batch: mx.array,
        per_req_caches: List[List[Any]],
        speculative: bool = False,
        precomputed_ple: Optional[mx.array] = None,
    ) -> mx.array:
        self._precomputed_ple_emb = precomputed_ple
        try:
            h = self.embed_tokens(tokens_batch)
            h = mx.tile(h, (1, 1, self.text.hc_count))
            h, _ = self._run_layers_batch(
                self.layers, per_req_caches, h, input_ids=tokens_batch, fa_idx=self.fa_idx, speculative=speculative
            )
            return h
        finally:
            self._precomputed_ple_emb = None

    def forward_stage_batch(
        self,
        h_batch: mx.array,
        per_req_caches: List[List[Any]],
        speculative: bool = False,
    ) -> mx.array:
        h, _ = self._run_layers_batch(
            self.layers, per_req_caches, h_batch, input_ids=None, fa_idx=self.fa_idx, speculative=speculative
        )
        return h

    @staticmethod
    def _batched_qsa_decode_layer(attn: Any, mixed: mx.array, cache_list: List[Any]) -> mx.array:
        """Batch QSA linear projections (q/k/v/indexer/o_proj) across (B, L, D) for L>=1 (decode & verify)."""
        import math
        from mlx_vlm.models.qwen4_exp import qsa_fast
        from mlx_vlm.models.qwen4_exp.language import _split_text_mrope_positions

        B, L, _ = mixed.shape
        indexer = attn.indexer
        fq4 = getattr(attn, "_fused_qkvi", None)
        if fq4 is not None:
            w_c, s_c, b_c, splits, gs, bits, mode = fq4
            qkvi = mx.quantized_matmul(mixed, w_c, s_c, b_c, transpose=True, group_size=gs, bits=bits, mode=mode)
            q_all = qkvi[..., : splits[0]]
            k_all = qkvi[..., splits[0] : splits[1]]
            v_all = qkvi[..., splits[1] : splits[2]]
            idx_all = qkvi[..., splits[2] :].reshape(B, L, indexer.n_heads + indexer.kv_heads, indexer.head_dim)
        else:
            fq = getattr(attn, "_fused_qkv", None)
            if fq is not None:
                w_c, s_c, b_c, splits, gs, bits, mode = fq
                qkv = mx.quantized_matmul(mixed, w_c, s_c, b_c, transpose=True, group_size=gs, bits=bits, mode=mode)
                q_all = qkv[..., : splits[0]]
                k_all = qkv[..., splits[0] : splits[1]]
                v_all = qkv[..., splits[1] :]
            else:
                q_all = attn.q_proj(mixed)
                k_all = attn.k_proj(mixed)
                v_all = attn.v_proj(mixed)
            idx_all = indexer.index_qk_proj(mixed).reshape(
                B, L, indexer.n_heads + indexer.kv_heads, indexer.head_dim
            )
        any_sparse = any(((int(c.offset) + L) // indexer.compress_ratio) > indexer.block_topk for c in cache_list)
        idx_q_all = (
            indexer.q_layernorm(idx_all[:, :, : indexer.n_heads]).transpose(0, 2, 1, 3)
            if any_sparse
            else None
        )
        idx_k_all = idx_all[:, :, indexer.n_heads :].squeeze(2)

        def _sparse_one_row(q1, keys_t, values_t, iq1, pooled, key_tokens_t: int, is_quant: bool, cache_obj):
            ratio = indexer.compress_ratio
            max_blocks = key_tokens_t // ratio
            block_budget = indexer.token_budget // ratio
            if not is_quant:
                return qsa_fast.contiguous_causal_gathered_qsa_decode(
                    q1,
                    keys_t[:, :, :key_tokens_t, :],
                    values_t[:, :, :key_tokens_t, :],
                    iq1,
                    pooled[:, :max_blocks, :],
                    num_query_heads=attn.num_attention_heads,
                    num_key_value_heads=attn.num_key_value_heads,
                    head_dim=attn.head_dim,
                    indexer_head_dim=indexer.head_dim,
                    compress_ratio=ratio,
                    token_budget=indexer.token_budget,
                )
            from gathered_qkv import _gather_and_dequant

            b_scores = qsa_fast._native_indexer_scores(
                iq1, pooled[:, :max_blocks, :], head_dim=indexer.head_dim, compress_ratio=ratio, mask_q_offset=key_tokens_t - 1
            )
            sel_toks = None
            if b_scores is None:
                hs = qsa_fast._portable_indexer_head_scores(iq1, pooled[:, :max_blocks, :], indexer.head_dim)
                if iq1.shape[1] < qsa_fast._NATIVE_TOPK_MIN_ROWS:
                    sel_toks = qsa_fast.decode_block_selection_tokens(
                        hs, head_dim=indexer.head_dim, key_tokens=key_tokens_t, compress_ratio=ratio, block_topk=block_budget
                    )
                if sel_toks is None:
                    b_scores = mx.sum(mx.maximum(hs, 0), axis=-2) / math.sqrt(indexer.head_dim)
            if sel_toks is None:
                sb = qsa_fast._native_topk_indices(b_scores, block_budget)
                if sb is None:
                    sb = mx.argpartition(b_scores, kth=-block_budget, axis=-1)[..., -block_budget:].astype(mx.int32)
                sb = mx.sort(sb, axis=-1)
                sel_toks = (sb[..., None] * ratio + mx.arange(ratio, dtype=mx.int32)).reshape(1, block_budget * ratio)
                ck = max_blocks * ratio
                if ck < key_tokens_t:
                    sel_toks = mx.concatenate((sel_toks, mx.arange(ck, key_tokens_t, dtype=mx.int32)[None]), axis=-1)
            sk = _gather_and_dequant(keys_t, sel_toks, group_size=cache_obj.group_size, bits=getattr(cache_obj, "k_bits", cache_obj.bits), dtype=q1.dtype)
            sv = _gather_and_dequant(values_t, sel_toks, group_size=cache_obj.group_size, bits=getattr(cache_obj, "v_bits", cache_obj.bits), dtype=q1.dtype)
            return qsa_fast._decode_qsa_sdpa(q1, sk, sv, attn.head_dim**-0.5).transpose(0, 2, 1, 3)

        gated_outs: List[mx.array] = []
        for b in range(B):
            cache = cache_list[b]
            past_len = int(cache.offset)
            text_pos, rot_pos = _split_text_mrope_positions(None, 1, L, past_len)
            queries, keys, values, gate, _ = attn._prepare_projected_qkv(
                q_all[b : b + 1], k_all[b : b + 1], v_all[b : b + 1], cache, rot_pos, None, None
            )
            cache.update_indexer(idx_k_all[b : b + 1], text_pos)
            prospective_blocks = (past_len + L) // indexer.compress_ratio
            is_quant = isinstance(cache, QSAQuantizedKVCache)

            if prospective_blocks > indexer.block_topk:
                pooled = cache.pooled_indexer_keys(
                    indexer.compress_ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer
                )
                iq_h = indexer._apply_rope(idx_q_all[b : b + 1], text_pos)
                if ((past_len + 1) // indexer.compress_ratio) > indexer.block_topk:
                    from gathered_qkv import fused_sparse_bf16_qsa_rows, fused_sparse_quantized_qsa_rows

                    if is_quant:
                        fused_gated = fused_sparse_quantized_qsa_rows(
                            attn, queries, keys, values, gate, iq_h, pooled, cache, past_len
                        )
                    else:
                        fused_gated = fused_sparse_bf16_qsa_rows(
                            attn, queries, keys, values, gate, iq_h, pooled, past_len
                        )
                    if fused_gated is not None:
                        gated_outs.append(fused_gated)
                        continue
                if not is_quant and L > 1 and ((past_len + 1) // indexer.compress_ratio) > indexer.block_topk:
                    n_last = past_len + L
                    masks_2d = qsa_fast.decode_block_selection_scores_masks(
                        iq_h,
                        pooled,
                        head_dim=indexer.head_dim,
                        past_len=past_len,
                        compress_ratio=indexer.compress_ratio,
                        block_topk=indexer.block_topk,
                    )
                    if masks_2d is not None:
                        fused_gated = qsa_fast.masked_decode_sdpa_rows(
                            queries,
                            keys[..., :n_last, :],
                            values[..., :n_last, :],
                            masks_2d,
                            mx.sigmoid(gate),
                            attn.scale,
                            past_len,
                        )
                        if fused_gated is not None:
                            gated_outs.append(fused_gated)
                            continue
                iq = iq_h.transpose(0, 2, 1, 3)
                if L == 1:
                    kt = int(keys[0].shape[2]) if is_quant else int(keys.shape[2])
                    out_b = _sparse_one_row(queries, keys, values, iq, pooled, kt, is_quant, cache)
                else:
                    row_outs = []
                    for t in range(L):
                        kt = past_len + t + 1
                        if (kt // indexer.compress_ratio) > indexer.block_topk:
                            row_outs.append(
                                _sparse_one_row(
                                    queries[:, :, t : t + 1, :],
                                    keys,
                                    values,
                                    iq[:, t : t + 1, :, :],
                                    pooled,
                                    kt,
                                    is_quant,
                                    cache,
                                )
                            )
                        else:
                            if is_quant:
                                from gathered_qkv import _dequant_prefix
                                dk = _dequant_prefix(keys, kt, group_size=cache.group_size, bits=getattr(cache, "k_bits", cache.bits), dtype=queries.dtype)
                                dv = _dequant_prefix(values, kt, group_size=cache.group_size, bits=getattr(cache, "v_bits", cache.bits), dtype=queries.dtype)
                                ro = mx.fast.scaled_dot_product_attention(queries[:, :, t : t + 1, :], dk, dv, scale=attn.scale)
                            else:
                                ro = mx.fast.scaled_dot_product_attention(
                                    queries[:, :, t : t + 1, :], keys[:, :, :kt, :], values[:, :, :kt, :], scale=attn.scale
                                )
                            row_outs.append(ro.transpose(0, 2, 1, 3))
                    out_b = mx.concatenate(row_outs, axis=1)
            else:
                sdpa_mask = "causal" if L > 1 else None
                if is_quant:
                    from gathered_qkv import _dequant_prefix
                    k_len = int(keys[0].shape[2])
                    dk = _dequant_prefix(keys, k_len, group_size=cache.group_size, bits=getattr(cache, "k_bits", cache.bits), dtype=queries.dtype)
                    dv = _dequant_prefix(values, k_len, group_size=cache.group_size, bits=getattr(cache, "v_bits", cache.bits), dtype=queries.dtype)
                    out_b = mx.fast.scaled_dot_product_attention(queries, dk, dv, scale=attn.scale, mask=sdpa_mask).transpose(0, 2, 1, 3)
                else:
                    out_b = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=attn.scale, mask=sdpa_mask).transpose(0, 2, 1, 3)
            gated_outs.append(out_b.reshape(1, L, -1) * mx.sigmoid(gate))
        return attn.o_proj(mx.concatenate(gated_outs, axis=0))

    def forward_mtp_batch(
        self,
        hidden_b: mx.array,
        toks_b: mx.array,
        mtp_caches: List[List[QSAKVCache]],
        skip_head: bool = False,
        last_indices: Optional[List[int]] = None,
    ) -> Tuple[Optional[mx.array], mx.array]:
        """Fully-batched B>=2 MTP forward (batches fuse_inputs, HC, QSA projs, MoE, mixer, and 2D draft_lm_head)."""
        from mlx_vlm.models.qwen4_exp.language import _hc_write

        h = self.mtp.fuse_inputs(self.embed_tokens(toks_b), hidden_b)
        defer = hc_fused.write_enabled()
        write = None
        last_i = len(self.mtp.layers) - 1
        for li, layer in enumerate(self.mtp.layers):
            do_defer = defer and (li == last_i or True)
            mixed, hyper_input, inj = layer["attn_hyper_connection"](h, target_verify=False, write=write)
            branch = self._batched_qsa_decode_layer(
                layer["self_attn"], mixed, [mc[li] for mc in mtp_caches]
            )
            mixed, hyper_input, inj = layer["mlp_hyper_connection"](
                hyper_input, target_verify=False, write=(branch, inj)
            )
            branch = layer["mlp"](mixed)
            if do_defer:
                h, write = hyper_input, (branch, inj)
            else:
                h, write = _hc_write(hyper_input, branch, inj), None
        if write is not None:
            mtp_out, hc_hidden = self.mtp.hyper_connection_mixer(h, target_verify=False, write=write)
        else:
            hc_hidden = h
            mtp_out = self.mtp.hyper_connection_mixer(h, target_verify=False)
        if skip_head:
            return None, hc_hidden
        head = self.draft_lm_head if self.draft_lm_head is not None else self.lm_head
        B = int(mtp_out.shape[0])
        if last_indices is not None:
            idx_mx = mx.array(last_indices, dtype=mx.int32)
            head_in_2d = mx.contiguous(mtp_out[mx.arange(B), idx_mx, :])
            hc_hidden = hc_hidden[mx.arange(B), idx_mx, :][:, None, :]
        else:
            # 2D contiguous (B, 2048) triggers MLX's batched multi-row QMM instead of B serial M=1 QMVs!
            head_in_2d = mx.contiguous(mtp_out[:, -1, :])
        if B == 2 and getattr(head, "bits", 6) >= 6:
            pad = mx.zeros((1, head_in_2d.shape[1]), dtype=head_in_2d.dtype)
            logits_2d = head(mx.concatenate([head_in_2d, pad], axis=0))[:2]
        else:
            logits_2d = head(head_in_2d)
        return logits_2d[:, None, :], hc_hidden

    def forward_coda_batch(
        self,
        h_batch: mx.array,
        per_req_caches: List[Tuple[List[Any], List[Any]]],
        speculative: bool = False,
        eval_output: bool = True,
    ) -> Tuple[mx.array, mx.array]:
        coda_caches = [c[1] for c in per_req_caches]
        h, write = self._run_layers_batch(
            self.coda_layers,
            coda_caches,
            h_batch,
            input_ids=None,
            fa_idx=self.coda_fa_idx,
            speculative=speculative,
            leave_deferred=True,
        )
        if write is not None:
            mixed, raw_hidden = self.hyper_connection_mixer(h, target_verify=False, write=write)
        else:
            raw_hidden = h
            mixed = self.hyper_connection_mixer(h, target_verify=False)
        B_c, L_c, D_c = mixed.shape
        if B_c == 2 and L_c == 1:
            pad = mx.zeros((1, D_c), dtype=mixed.dtype)
            logits = self.lm_head(mx.concatenate([mixed.reshape(2, D_c), pad], axis=0))[:2].reshape(2, 1, -1)
        else:
            logits = self.lm_head(mixed.reshape(B_c * L_c, D_c)).reshape(B_c, L_c, -1)
        if eval_output:
            mx.eval(logits, raw_hidden)
        return logits, raw_hidden

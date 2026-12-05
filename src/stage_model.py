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

import collections
import concurrent.futures
import json
import os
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
    """Drop-in replacement for QuantizedMMapNGramEmbedding using 8-thread os.pread (NVMe QD=8).

    Eliminates macOS mmap sequential-readahead waste and QD=1 page-fault serialization:
    cuts 80 cold random rows on 11.92 GiB ple-q4.rows from 10.75ms -> 1.44ms (7.5x faster)
    with zero-copy uint16->bfloat16 view and 100% bit-exact output parity.
    """

    def __init__(self, manifest_path: Path, *, cache_rows: int = 65536, workers: int = 16) -> None:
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
        if self._mode != "affine" or self._bits != 4 or self.row_stride != self._packed_bytes + 2 * self._aux_bytes:
            raise ValueError(
                f"Unexpected interleaved Q4 layout: mode={self._mode} bits={self._bits} stride={self.row_stride}"
            )
        self.cache_rows = max(0, int(cache_rows))
        self._cache: collections.OrderedDict[int, bytes] = collections.OrderedDict()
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

    def _pread_chunk(self, rids: List[int]) -> List[bytes]:
        fd = self._fd
        stride = self.row_stride
        return [os.pread(fd, stride, rid * stride) for rid in rids]

    def _read_rows_bytes(self, unique_ids: np.ndarray) -> np.ndarray:
        n = int(unique_ids.size)
        stride = self.row_stride
        buf = bytearray(n * stride)
        mv = memoryview(buf)
        missing_pos: List[int] = []
        missing_ids: List[int] = []

        if self.cache_rows > 0:
            cache = self._cache
            for pos, rid in enumerate(unique_ids.tolist()):
                raw = cache.get(rid)
                if raw is None:
                    missing_pos.append(pos)
                    missing_ids.append(rid)
                else:
                    self._hits += 1
                    cache.move_to_end(rid)
                    off = pos * stride
                    mv[off : off + stride] = raw
        else:
            missing_ids = unique_ids.tolist()
            missing_pos = list(range(n))

        n_miss = len(missing_ids)
        if n_miss:
            self._misses += n_miss
            self._bytes += n_miss * stride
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
            cache = self._cache
            c_lim = self.cache_rows
            for pos, rid, raw in zip(missing_pos, missing_ids, fetched):
                off = pos * stride
                mv[off : off + stride] = raw
                if c_lim:
                    cache[rid] = raw
                    cache.move_to_end(rid)
                    while len(cache) > c_lim:
                        cache.popitem(last=False)

        return np.frombuffer(buf, dtype=np.uint8).reshape(n, stride)

    def __call__(self, row_ids):
        t0 = time.perf_counter()
        ids = np.asarray(row_ids).astype(np.int64, copy=False)
        if ids.size and (int(ids.min()) < 0 or int(ids.max()) >= self.row_count):
            raise IndexError("n-gram row outside PLE table")
        flat_ids = ids.reshape(-1)
        if not flat_ids.size:
            return mx.zeros((*ids.shape, self.row_width), dtype=mx.bfloat16)

        unique_ids, inverse = np.unique(flat_ids, return_inverse=True)
        with self._lock:
            raw = self._read_rows_bytes(unique_ids)
            self._hits += int(flat_ids.size - unique_ids.size)
            self._lookups += 1
            self._rows += int(ids.size)

        p_end = self._packed_bytes
        s_end = p_end + self._aux_bytes
        packed_np = np.ascontiguousarray(raw[:, :p_end]).view(np.uint32)
        scales_np = np.ascontiguousarray(raw[:, p_end:s_end]).view(np.uint16)
        biases_np = np.ascontiguousarray(raw[:, s_end : s_end + self._aux_bytes]).view(np.uint16)

        packed = mx.array(packed_np, dtype=mx.uint32)
        scales = mx.array(scales_np, dtype=mx.uint16).view(mx.bfloat16)
        biases = mx.array(biases_np, dtype=mx.uint16).view(mx.bfloat16)
        values = mx.dequantize(packed, scales, biases, group_size=self._group_size, bits=4)
        values = values[mx.array(inverse, dtype=mx.int64)]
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
        compiled_mlps = 0
        if compile_mlp:
            all_layers = (self.prelude_layers + self.coda_layers) if self.rank == 0 else self.layers
            for layer in all_layers:
                if "mlp" in layer:
                    layer["mlp"] = mx.compile(layer["mlp"])
                    compiled_mlps += 1
            if self.rank == 0 and getattr(self, "mtp", None) is not None:
                for layer in self.mtp.layers:
                    if "mlp" in layer:
                        layer["mlp"] = mx.compile(layer["mlp"])
                        compiled_mlps += 1
        qkv_patched = 0
        if self.kv_bits > 0:
            from gathered_qkv import install_gathered_qkv
            qkv_patched = install_gathered_qkv(self)
        mx.eval(self.parameters())
        print(
            f"[rank{rank}] Topology={self.topology} kv_bits={self.kv_bits} "
            f"compiled={compiled} HC paths, compiled_mlps={compiled_mlps}, gathered_qkv={qkv_patched}",
            flush=True,
        )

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
                            conv_input, stacked_states, ks_m1 = rec
                            c.cache[0] = conv_input[:, keep_len : keep_len + ks_m1, :]
                            c.cache[1] = stacked_states[:, keep_len - 1, :, :, :]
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
                if hasattr(c, "_batch_spec_gdn"):
                    delattr(c, "_batch_spec_gdn")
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
    ) -> Tuple[mx.array, float]:
        """Topology F Rank 1 Prelude: embed -> tile(hc_count) -> layers 0..N-1 (with SSD PLE)."""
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
        mixed_qkv = gdn.in_proj_qkv(mixed)
        z = gdn.in_proj_z(mixed).reshape(B, S, -1, gdn.head_v_dim)
        b, a = gdn._project_gates(mixed)

        ks_m1 = gdn.conv_kernel_size - 1
        conv_states = [
            c.cache[0] if c.cache[0] is not None else mx.zeros((1, ks_m1, gdn.conv_dim), dtype=mixed.dtype)
            for c in c_list
        ]
        conv_state = mx.concatenate(conv_states, axis=0)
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
        new_conv = conv_input[:, -ks_m1:, :]
        for bi, c in enumerate(c_list):
            c.cache[0] = new_conv[bi : bi + 1]
            c.cache[1] = final_state[bi : bi + 1]
            c._batch_spec_gdn = (conv_input[bi : bi + 1], stacked_states[bi : bi + 1], ks_m1)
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
            if ((i + 1) % 2 == 0) and i < last_i:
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
    ) -> mx.array:
        h = self.embed_tokens(tokens_batch)
        h = mx.tile(h, (1, 1, self.text.hc_count))
        h, _ = self._run_layers_batch(
            self.layers, per_req_caches, h, input_ids=tokens_batch, fa_idx=self.fa_idx, speculative=speculative
        )
        return h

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
        q_all = attn.q_proj(mixed)
        k_all = attn.k_proj(mixed)
        v_all = attn.v_proj(mixed)
        indexer = attn.indexer
        idx_all = indexer.index_qk_proj(mixed).reshape(
            B, L, indexer.n_heads + indexer.kv_heads, indexer.head_dim
        )
        idx_q_all = indexer.q_layernorm(idx_all[:, :, : indexer.n_heads]).transpose(0, 2, 1, 3)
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
                iq = indexer._apply_rope(idx_q_all[b : b + 1], text_pos).transpose(0, 2, 1, 3)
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
    ) -> Tuple[Optional[mx.array], mx.array]:
        """Fully-batched B>=2 MTP forward (batches fuse_inputs, HC, QSA projs, MoE, mixer, and padded draft_lm_head)."""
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
        head_in = mtp_out[:, -1:, :]
        # 6-bit lm_head benefits from 3-row tiled qmm (8.33 vs 9.34ms); 4-bit/2-bit are faster unpadded (6.75 vs 7.46ms)!
        if head_in.shape[0] == 2 and getattr(head, "bits", 6) >= 6:
            pad = mx.zeros((1, 1, head_in.shape[2]), dtype=head_in.dtype)
            logits = head(mx.concatenate([head_in, pad], axis=0))[:2]
        else:
            logits = head(head_in)
        return logits, hc_hidden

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
        # MLX 6-bit lm_head switches from slower 2-row qmv (9.26ms) to faster tiled qmm (8.12ms) at B>=3!
        if mixed.shape[0] == 2 and mixed.shape[1] == 1:
            pad = mx.zeros((1, 1, mixed.shape[2]), dtype=mixed.dtype)
            logits = self.lm_head(mx.concatenate([mixed, pad], axis=0))[:2]
        else:
            logits = self.lm_head(mixed)
        if eval_output:
            mx.eval(logits, raw_hidden)
        return logits, raw_hidden

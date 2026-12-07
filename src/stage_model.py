"""Per-rank Qwen4-35B-A3B-oQ4e-mtp stage model built on oMLX's optimized qwen4_exp kernels (Topology F).

Rank 0 owns Coda layers + lm_head + lossless draft-only quantized lm_head + native Lightning MTP.
Rank 1 owns embed_tokens + Prelude layers + interleaved SSD PLE (`ple_store.py`).
Ranks 2 & 3 own the middle decoder layers.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_CLUSTER_DIR = Path.home() / ".qwen4-cluster"
for _p in (str(_CLUSTER_DIR / "vendor"), str(_CLUSTER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cluster_config import env_bool, env_int, get_cluster_config  # noqa: E402
_ASYNC_EVAL_STRIDE = env_int("QWEN4_ASYNC_EVAL_STRIDE", get_cluster_config().model.async_eval_stride)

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
    _PLESpeculativeState,
    _hc_write,
    _split_text_mrope_positions,
    compile_hyper_connections,
    configure_ple_runtime,
)
from mlx_vlm.speculative.cache_state import (  # noqa: E402
    rollback_speculative_cache as rollback_cache_transaction,
    start_speculative_cache,
)
from ple_store import ParallelPreadPLEStore, compute_ple_row_ids_np  # noqa: E402


def _quant_for_full_key(quant_cfg: dict, full_path: str, weights: Dict[str, mx.array]) -> Any:
    if f"{full_path}.scales" not in weights:
        return False
    ov = quant_cfg.get(full_path)
    src = ov if isinstance(ov, dict) else quant_cfg
    return {
        "bits": int(src.get("bits", quant_cfg.get("bits", 4))),
        "group_size": int(src.get("group_size", quant_cfg.get("group_size", 64))),
        "mode": str(src.get("mode", quant_cfg.get("mode", "affine"))),
    }


def _apply_stage_quantize(module: nn.Module, path_mapper, quant_cfg: Optional[dict], weights: Dict[str, mx.array]) -> None:
    if not quant_cfg:
        return

    def pred(local_path: str, mod: nn.Module):
        if not hasattr(mod, "to_quantized"):
            return False
        fp = path_mapper(local_path)
        return False if fp is None else _quant_for_full_key(quant_cfg, fp, weights)

    nn.quantize(
        module,
        group_size=int(quant_cfg.get("group_size", 64)),
        bits=int(quant_cfg.get("bits", 4)),
        mode=str(quant_cfg.get("mode", "affine")),
        class_predicate=pred,
    )


def _sanitize_stage_weights(raw_weights: Dict[str, mx.array], prefix_map: List[Tuple[str, str]]) -> Dict[str, mx.array]:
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
    n = 0
    for path, mod in module.named_modules():
        if isinstance(mod, Qwen4ExpRMSNorm):
            wk = f"{path}.weight"
            if wk in mapped and mx.issubdtype(mapped[wk].dtype, mx.floating):
                mapped[wk] = (mapped[wk].astype(mx.float32) - 1.0).astype(mapped[wk].dtype)
                n += 1
    return n


def _build_draft_lm_head(orig_head: nn.Module, bits: int, group_size: int = 64) -> nn.Module:
    t0 = time.perf_counter()
    if isinstance(orig_head, nn.QuantizedLinear):
        w = mx.dequantize(
            orig_head.weight, orig_head.scales, orig_head.biases,
            group_size=orig_head.group_size, bits=orig_head.bits, mode=orig_head.mode,
        ).astype(mx.bfloat16)
    else:
        w = orig_head.weight.astype(mx.bfloat16)
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
    lin.weight = w
    q_head = nn.QuantizedLinear.from_linear(lin, group_size=group_size, bits=bits, mode="affine")
    mx.eval(q_head.parameters())
    del w, lin
    mx.clear_cache()
    nbytes = sum(arr.nbytes for _, arr in nn.utils.tree_flatten(q_head.parameters()))
    print(f"[rank0] Built lossless draft-only {bits}-bit lm_head ({nbytes / (1024**2):.1f} MiB) in {time.perf_counter() - t0:.2f}s", flush=True)
    return q_head


def _fuse_qlinears(mods: List[Any]) -> Optional[Tuple[mx.array, mx.array, Optional[mx.array], List[int], int, int, str]]:
    if len(mods) < 2 or not all(isinstance(m, nn.QuantizedLinear) and getattr(m, "bias", None) is None for m in mods):
        return None
    bits, gs, mode, has_b = mods[0].bits, mods[0].group_size, getattr(mods[0], "mode", "affine"), mods[0].biases is not None
    if not all(m.bits == bits and m.group_size == gs and getattr(m, "mode", "affine") == mode and (m.biases is not None) == has_b for m in mods):
        return None
    w_cat = mx.concatenate([m.weight for m in mods], axis=0)
    s_cat = mx.concatenate([m.scales for m in mods], axis=0)
    b_cat = mx.concatenate([m.biases for m in mods], axis=0) if has_b else None
    mx.eval(w_cat, s_cat, *([b_cat] if b_cat is not None else []))
    splits, off = [], 0
    for m in mods:
        n = int(m.weight.shape[0])
        m.weight, m.scales = w_cat[off : off + n], s_cat[off : off + n]
        if b_cat is not None:
            m.biases = b_cat[off : off + n]
        off += n
        splits.append(off)
    return w_cat, s_cat, b_cat, splits[:-1], gs, bits, mode


class Qwen4StageModel(nn.Module):
    """Single-rank pipeline stage for Qwen4-35B-A3B-oQ4e-mtp (Topology F)."""

    def __init__(
        self,
        rank: int,
        stage_dir: Path,
        *,
        draft_lm_head_bits: Optional[int] = None,
        kv_bits: Optional[int] = None,
        ple_interleaved: Optional[bool] = None,
        ple_cache_rows: Optional[int] = None,
        compile_mlp: Optional[bool] = None,
        **_unused: Any,
    ) -> None:
        super().__init__()
        cfg = get_cluster_config()
        global _ASYNC_EVAL_STRIDE
        _ASYNC_EVAL_STRIDE = env_int("QWEN4_ASYNC_EVAL_STRIDE", cfg.model.async_eval_stride)
        self.rank = rank
        self.stage_dir = stage_dir
        self.kv_bits = cfg.kv_bits_for_rank(rank) if kv_bits is None else int(kv_bits)
        self.draft_lm_head_bits = cfg.model.draft_lm_head_bits if draft_lm_head_bits is None else int(draft_lm_head_bits)
        ple_interleaved = cfg.model.ple_interleaved if ple_interleaved is None else bool(ple_interleaved)
        ple_cache_rows = cfg.model.ple_cache_rows if ple_cache_rows is None else int(ple_cache_rows)
        compile_mlp = cfg.model.compile_mlp if compile_mlp is None else bool(compile_mlp)
        raw_cfg = json.loads((stage_dir / "config.json").read_text())
        self.raw_cfg = raw_cfg
        self.text: TextConfig = ModelConfig.from_dict(raw_cfg).text_config
        self.manifest = json.loads((stage_dir / "stage_manifest.json").read_text())
        self.topology: str = str(self.manifest.get("topology", "F")).upper()
        self.has_embed: bool = bool(self.manifest.get("has_embed", rank == 0))
        self.has_ple: bool = bool(self.manifest.get("has_ple", False))
        self.has_head: bool = bool(self.manifest.get("has_head", rank == 0))
        self.has_mtp: bool = bool(self.manifest.get("has_mtp", rank == 0))
        self.ple_mode_label = "none"
        self._ple_emb_ref: Any = None
        self._precomputed_ple_emb: Optional[mx.array] = None

        raw_weights = mx.load(str(stage_dir / f"rank{rank}_weights.safetensors"))
        if self.has_ple:
            ple_mode = configure_ple_runtime(stage_dir, mode="mmap")
            self.ple_mode_label = f"ssd_{ple_mode}"
            print(f"[rank{rank}] PLE runtime mode: {ple_mode} (SSD-mmap from {stage_dir / 'ple_ngram.safetensors'})", flush=True)

        # Build stage modules and map full checkpoint prefixes -> local attributes
        prefix_map: List[Tuple[str, str]] = []
        if rank == 0:
            self.coda_ids: List[int] = list(self.manifest["coda"])
            self.layer_ids = self.coda_ids
            self.embed_tokens = nn.Embedding(self.text.vocab_size, self.text.hidden_size)
            self.coda_layers = [Qwen4ExpDecoderLayer(self.text, li) for li in self.coda_ids]
            self.hyper_connection_mixer = Qwen4ExpGatedResidual(self.text, use_combine=False)
            self.lm_head = nn.Linear(self.text.hidden_size, self.text.vocab_size, bias=False)
            self.mtp = Qwen4ExpMTPModule(self.text)
            prefix_map += [
                ("language_model.model.embed_tokens.", "embed_tokens."),
                ("language_model.model.hyper_connection_mixer.", "hyper_connection_mixer."),
                ("language_model.lm_head.", "lm_head."),
                ("mtp.", "mtp."),
            ]
            for idx, li in enumerate(self.coda_ids):
                prefix_map.append((f"language_model.model.layers.{li}.", f"coda_layers.{idx}."))
            layer_list, attr_name = self.coda_layers, "coda_layers"
        else:
            self.layer_ids = list(self.manifest["layers"])
            if self.has_embed:
                self.embed_tokens = nn.Embedding(self.text.vocab_size, self.text.hidden_size)
                prefix_map.append(("language_model.model.embed_tokens.", "embed_tokens."))
            self.layers = [Qwen4ExpDecoderLayer(self.text, li) for li in self.layer_ids]
            for idx, li in enumerate(self.layer_ids):
                prefix_map.append((f"language_model.model.layers.{li}.", f"layers.{idx}."))
            layer_list, attr_name = self.layers, "layers"

        def map_path(lp: str) -> Optional[str]:
            if lp == "embed_tokens" and (rank == 0 or self.has_embed):
                return "language_model.model.embed_tokens"
            if rank == 0:
                if lp == "lm_head":
                    return "language_model.lm_head"
                if lp.startswith("hyper_connection_mixer"):
                    return "language_model.model." + lp
                if lp.startswith("mtp."):
                    return lp
            if lp.startswith(f"{attr_name}."):
                parts = lp.split(".", 2)
                return f"language_model.model.layers.{self.layer_ids[int(parts[1])]}.{parts[2]}" if len(parts) > 2 else None
            return None

        _apply_stage_quantize(self, map_path, raw_cfg.get("quantization"), raw_weights)
        if self.has_ple:
            for li in getattr(self.text, "ple_layer_ids", ()):
                sk = f"language_model.model.layers.{int(li) - 1}.ple.ple_embedding.ngram_embedding.weight_scale"
                raw_weights.setdefault(sk, mx.ones((1,), dtype=mx.bfloat16))
        mapped = _sanitize_stage_weights(raw_weights, prefix_map)
        if self.manifest.get("rmsnorm_ones_centered"):
            print(f"[rank{rank}] Recentered {_apply_rmsnorm_recenter(self, mapped)} ones-centered RMSNorm weights", flush=True)
        self.load_weights(list(mapped.items()), strict=True)
        del raw_weights, mapped

        ssm_idx = next((i for i, l in enumerate(layer_list) if l.is_linear), None)
        fa_idx = next((i for i, l in enumerate(layer_list) if not l.is_linear), None)
        if rank == 0:
            self.coda_ssm_idx, self.coda_fa_idx = ssm_idx, fa_idx
            self.draft_lm_head = _build_draft_lm_head(self.lm_head, self.draft_lm_head_bits) if self.draft_lm_head_bits in (2, 3, 4) else None
        else:
            self.ssm_idx, self.fa_idx = ssm_idx, fa_idx
            if self.has_ple:
                self._bind_ple_layer(self.layers, ple_interleaved, ple_cache_rows)

        self.eval()
        mx.eval(self.parameters())

        compiled = compile_hyper_connections(self)
        omlx_gdn = False
        try:
            from omlx.patches.qwen35_gdn_prework import apply_qwen35_gdn_prework_patch
            omlx_gdn = bool(apply_qwen35_gdn_prework_patch())
        except Exception:
            pass

        compiled_mlps = zinc_mlps = 0
        if compile_mlp:
            wrap_zinc = None
            if env_bool("QWEN4_ZINC_MOE", cfg.model.zinc_moe):
                try:
                    from zinc_kernels import wrap_zinc_moe as wrap_zinc
                except Exception:
                    wrap_zinc = None
            targets = list(layer_list) + (list(self.mtp.layers) if rank == 0 else [])
            for layer in targets:
                if "mlp" in layer:
                    raw_mlp = layer["mlp"]
                    layer._raw_mlp = raw_mlp
                    comp_mlp = mx.compile(raw_mlp)
                    wrapped = wrap_zinc(raw_mlp, comp_mlp) if wrap_zinc is not None else None
                    layer["mlp"] = wrapped if wrapped is not None else comp_mlp
                    zinc_mlps += int(wrapped is not None)
                    compiled_mlps += 1

        qkv_patched = 0
        if self.kv_bits > 0:
            from gathered_qkv import install_gathered_qkv
            qkv_patched = install_gathered_qkv(self)
        fused_projs = self._fuse_stage_projections(list(layer_list) + (list(self.mtp.layers) if rank == 0 else []))
        mx.eval(self.parameters())
        self._ane_engine = None
        self._ane_vocab = None
        try:
            from ane_offload import attach_ane_offload, attach_ane_vocab_draft
            self._ane_engine = attach_ane_offload(self)
            if rank == 0:
                self._ane_vocab = attach_ane_vocab_draft(self)
        except Exception as ane_exc:
            print(f"[rank{rank}] WARNING: ANE offload init skipped: {ane_exc}", flush=True)
        print(
            f"[rank{rank}] Topology={self.topology} kv_bits={self.kv_bits} compiled={compiled} HC paths, "
            f"compiled_mlps={compiled_mlps}, zinc_mlps={zinc_mlps}, omlx_gdn={omlx_gdn}, "
            f"gathered_qkv={qkv_patched}, fused_projs={fused_projs}, "
            f"ane_kernels={len(self._ane_engine._handles) if self._ane_engine is not None else 0}, "
            f"ane_vocab={self._ane_vocab.mode_label if self._ane_vocab is not None else 'off'}",
            flush=True,
        )

    @staticmethod
    def _fuse_stage_projections(all_layers: List[Any]) -> int:
        count = 0
        for layer in all_layers:
            if layer.is_linear and "linear_attn" in layer:
                gdn = layer["linear_attn"]
                fq4 = _fuse_qlinears([gdn.in_proj_qkv, gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a])
                if fq4 is not None:
                    gdn._fused_qkvzba = fq4
                    count += 1
                gdn._compiled_norm_out = mx.compile(
                    lambda o, z, _g=gdn: _g.out_proj(_g.norm(o, z).reshape(o.shape[0], o.shape[1], -1))
                )
                gdn._q_scale_cache = {dt: mx.array(gdn.head_k_dim**-0.5, dtype=dt) for dt in (mx.bfloat16, mx.float16)}
                gdn._k_scale_cache = {dt: mx.array(1.0, dtype=dt) for dt in (mx.bfloat16, mx.float16)}
                mx.eval(*gdn._q_scale_cache.values(), *gdn._k_scale_cache.values())
            elif (not layer.is_linear) and "self_attn" in layer:
                attn = layer["self_attn"]
                fq4 = _fuse_qlinears([attn.q_proj, attn.k_proj, attn.v_proj, attn.indexer.index_qk_proj])
                if fq4 is not None:
                    attn._fused_qkvi = fq4
                    count += 1
        return count

    def _bind_ple_layer(self, layers: List[Qwen4ExpDecoderLayer], ple_interleaved: bool, ple_cache_rows: int) -> None:
        for layer in layers:
            ple = getattr(layer, "ple", None)
            if ple is None:
                continue
            emb = ple.ple_embedding
            if ple_interleaved:
                inter_manifest = self.stage_dir / self.manifest.get("ple_interleaved_dir", "ple_interleaved") / "ple_manifest.json"
                if inter_manifest.is_file():
                    old_emb = emb.ngram_embedding
                    emb.ngram_embedding = ParallelPreadPLEStore(inter_manifest, cache_rows=ple_cache_rows, workers=16)
                    self.ple_mode_label = f"interleaved_pread16_lru_{ple_cache_rows}"
                    if hasattr(old_emb, "close"):
                        old_emb.close()
                    print(f"[rank{self.rank}] Bound interleaved PLE store ({self.ple_mode_label}, {inter_manifest})", flush=True)
            self._ple_emb_ref = emb.ngram_embedding
            stage_ref = self

            class _ZeroSyncPLEEmbedding(type(emb)):
                def __call__(self_emb, input_ids: mx.array, cache: Optional[ArraysCache]):
                    pre = stage_ref._precomputed_ple_emb
                    if pre is not None:
                        stage_ref._precomputed_ple_emb = None
                        if pre.shape[:2] == input_ids.shape[:2]:
                            if cache is not None:
                                ids64 = input_ids.astype(mx.int64)
                                cache.update_window(
                                    3,
                                    mx.concatenate([self_emb._previous_context(ids64, cache), ids64], axis=-1),
                                    self_emb.context_len,
                                )
                            return pre
                    return super().__call__(input_ids, cache)

            emb.__class__ = _ZeroSyncPLEEmbedding
            self._ple_np_cfg = (
                int(emb.ngram_size), int(emb.heads_per_ngram), int(emb.context_len), int(emb.eos_token_id),
                [int(x) for x in np.array(emb.layer_multipliers).tolist()],
                np.array(emb.ngram_heads_vocab_sizes, dtype=np.int64),
                np.array(emb.ngram_heads_offsets, dtype=np.int64),
            )
            break

    # ---------------- Cache & Speculative Lifecycle ---------------- #

    def _make_layer_caches(self, layers: List[Qwen4ExpDecoderLayer], layer_ids: List[int]) -> List[Any]:
        out, n_total = [], int(self.text.num_hidden_layers)
        for layer, li in zip(layers, layer_ids):
            if layer.is_linear:
                out.append(ArraysCache(size=4 if "ple" in layer else 2))
            elif self.kv_bits in (4, 8, 84) and should_quantize_kv_layer(li, n_total):
                if self.kv_bits == 84:
                    from gathered_qkv import AsymmetricQSAQuantizedKVCache
                    c = AsymmetricQSAQuantizedKVCache(group_size=64, k_bits=8, v_bits=4)
                else:
                    c = QSAQuantizedKVCache(group_size=64, bits=self.kv_bits)
                c.geometric_growth, c.step = False, 2048
                c.index_step = 2048
                if hasattr(c, "reserve_index_capacity"):
                    c.reserve_index_capacity(2048)
                out.append(c)
            else:
                c = QSAKVCache()
                c.geometric_growth, c.step = False, 2048
                c.index_step = 2048
                if hasattr(c, "reserve_index_capacity"):
                    c.reserve_index_capacity(2048)
                out.append(c)
        return out

    def make_cache(self) -> Any:
        if self.rank == 0:
            return ([], self._make_layer_caches(self.coda_layers, self.coda_ids))
        return self._make_layer_caches(self.layers, self.layer_ids)

    def make_mtp_cache(self) -> List[Any]:
        out = []
        for _ in self.mtp.layers:
            c = QSAQuantizedKVCache(group_size=64, bits=8) if self.kv_bits > 0 else QSAKVCache()
            c.geometric_growth, c.step = False, 2048
            c.index_step = 2048
            if hasattr(c, "reserve_index_capacity"):
                c.reserve_index_capacity(2048)
            out.append(c)
        return out

    @staticmethod
    def _flat_caches(caches: Any) -> List[Any]:
        return (list(caches[0]) + list(caches[1])) if isinstance(caches, tuple) else list(caches)

    def begin_speculative(self, caches: Any, length: int, batched: bool = False) -> Any:
        flat = self._flat_caches(caches)
        if not batched:
            return start_speculative_cache(flat, length)
        return {
            "batched": True,
            "length": int(length),
            "qsa_offsets": [(c, int(c.offset)) for c in flat if isinstance(c, (QSAKVCache, QSAQuantizedKVCache))],
            "arr_snaps": [(c, list(c.cache)) for c in flat if isinstance(c, ArraysCache)],
        }

    def commit_speculative(self, caches: Any, tx: Optional[Any], keep_len: int, block_size: int) -> None:
        if tx is None:
            return
        flat = self._flat_caches(caches)
        accepted = max(0, int(keep_len) - 1)
        if isinstance(tx, dict) and tx.get("batched"):
            trim_n = max(0, int(block_size) - int(keep_len))
            try:
                if trim_n > 0:
                    for c, _ in tx["qsa_offsets"]:
                        c.trim(trim_n)
                rolled_eval: List[mx.array] = []
                for c in flat:
                    rec = getattr(c, "_batch_spec_gdn", None)
                    if rec is not None:
                        delattr(c, "_batch_spec_gdn")
                        if keep_len < block_size:
                            if rec[0] == "deferred":
                                _, conv_b, mqkv_b, bi, state_in_b, q_b, k_b, v_b, a_b, b_b, A_log, dt_bias, ks_m1 = rec
                                if keep_len <= 0:
                                    c.cache[0] = conv_b[bi : bi + 1]
                                    c.cache[1] = state_in_b[bi : bi + 1]
                                else:
                                    from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update
                                    ci = mx.concatenate([conv_b[bi : bi + 1], mqkv_b[bi : bi + 1]], axis=1)
                                    c.cache[0] = ci[:, keep_len : keep_len + ks_m1, :]
                                    _, rolled_state = gated_delta_update(
                                        q_b[bi : bi + 1, :keep_len], k_b[bi : bi + 1, :keep_len],
                                        v_b[bi : bi + 1, :keep_len], a_b[bi : bi + 1, :keep_len],
                                        b_b[bi : bi + 1, :keep_len], A_log, dt_bias,
                                        state=state_in_b[bi : bi + 1], mask=None, use_kernel=True,
                                    )
                                    c.cache[1] = rolled_state
                                    rolled_eval.append(c.cache[0])
                                    rolled_eval.append(rolled_state)
                                for a_attr in ("_batch_conv_ref", "_batch_ssm_ref"):
                                    if hasattr(c, a_attr):
                                        delattr(c, a_attr)
                            else:
                                conv_b, mqkv_b, bi, stacked, ks_m1 = rec
                                ci = mx.concatenate([conv_b[bi : bi + 1], mqkv_b[bi : bi + 1]], axis=1)
                                c.cache[0] = ci[:, keep_len : keep_len + ks_m1, :]
                                c.cache[1] = stacked[bi : bi + 1, keep_len - 1, :, :, :]
                                for a_attr in ("_batch_conv_ref", "_batch_ssm_ref"):
                                    if hasattr(c, a_attr):
                                        delattr(c, a_attr)
                                if keep_len == 1:
                                    st0 = stacked[:, 0, :, :, :]
                                    c._batch_ssm_ref = (c.cache[1], st0, bi, int(st0.shape[0]))
                    snap = getattr(c, "_qwen4_exp_ple_speculative_state", None)
                    if snap is not None:
                        _Qwen4LangCls._validate_ple_snapshot(snap, [accepted])
                        _Qwen4LangCls._restore_ple_state(c, snap, [accepted])
                        for a_attr in ("_batch_ple_ref_2", "_batch_ple_ref_3"):
                            if hasattr(c, a_attr):
                                delattr(c, a_attr)
                if rolled_eval:
                    mx.eval(*rolled_eval)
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
                if (delta := int(c.offset) - orig_off) > 0:
                    c.trim(delta)
            for c, prev in tx["arr_snaps"]:
                c.cache = list(prev)
                for a in ("_batch_spec_gdn", "_batch_conv_ref", "_batch_ssm_ref", "_batch_ple_ref_2", "_batch_ple_ref_3"):
                    if hasattr(c, a):
                        delattr(c, a)
        elif tx is not None and tx.active:
            tx.abort()
        _Qwen4LangCls._discard_ple_snapshots(flat)

    def snapshot_prefix(self, caches: Any) -> list:
        snap, to_eval = [], []
        for c in self._flat_caches(caches):
            if isinstance(c, (QSAKVCache, QSAQuantizedKVCache)):
                snap.append(("qsa", int(c.offset)))
            else:
                c2 = ArraysCache(len(c.cache))
                c2.cache = [None if x is None else mx.contiguous(x) for x in c.cache]
                snap.append(("arr", c2))
                to_eval.extend(x for x in c2.cache if x is not None)
        if to_eval:
            mx.eval(*to_eval)
        return snap

    def restore_prefix(self, caches: Any, snap: list) -> Any:
        restored = []
        for c, entry in zip(self._flat_caches(caches), snap):
            if entry[0] == "qsa":
                delta = int(c.offset) - entry[1]
                if delta < 0 or (delta > 0 and c.trim(delta) != delta):
                    raise RuntimeError(f"Rank {self.rank}: QSA prefix restore failed (delta={delta})")
                restored.append(c)
            else:
                restored.append(entry[1])
        return ([], restored) if self.rank == 0 else restored

    # ---------------- PLE Helpers ---------------- #

    def ple_cache_stats(self) -> Dict[str, Any]:
        emb = self._ple_emb_ref
        if emb is None or not hasattr(emb, "stats"):
            return {}
        st = emb.stats() if callable(emb.stats) else emb.stats
        hits, misses = int(getattr(st, "cache_hits", 0)), int(getattr(st, "cache_misses", 0))
        tot = hits + misses
        return {"hits": hits, "misses": misses, "hit_rate": round(hits / tot, 4) if tot else 0.0}

    def lookup_ple_np_u16(self, tok_ids_np: np.ndarray, hist_ids_np: np.ndarray) -> Optional[np.ndarray]:
        emb, cfg = self._ple_emb_ref, getattr(self, "_ple_np_cfg", None)
        if cfg is None or not isinstance(emb, ParallelPreadPLEStore):
            return None
        row_ids = compute_ple_row_ids_np(cfg, tok_ids_np, hist_ids_np)
        if row_ids is None or not row_ids.size:
            return None
        return emb._read_deq_rows_u16(row_ids.reshape(-1)).reshape(int(row_ids.shape[0]), int(row_ids.shape[1]), -1)

    def prefetch_ple(self, next_ids: mx.array, prev_ids: mx.array) -> None:
        if not self.has_ple:
            return
        for layer in self.layers:
            ple = getattr(layer, "ple", None)
            if ple is not None and getattr(ple.ple_embedding.ngram_embedding, "prefetch", None) is not None:
                emb = ple.ple_embedding
                fill = mx.full((prev_ids.shape[0], emb.context_len), emb.eos_token_id, dtype=mx.int64)
                emb.prefetch(next_ids, mx.concatenate([fill, prev_ids.astype(mx.int64)], axis=-1)[:, -emb.context_len :])

    # ---------------- Single-Request & Prefill Forward ---------------- #

    def _run_layers(
        self,
        layers: List[Qwen4ExpDecoderLayer],
        caches: List[Any],
        h: mx.array,
        input_ids: Optional[mx.array],
        fa_idx: Optional[int],
        ssm_idx: Optional[int],
        target_verify: bool = False,
        speculative: bool = False,
        leave_deferred: bool = False,
    ) -> Tuple[mx.array, Any]:
        fa_mask = _create_qwen3_5_attention_mask(h, caches[fa_idx]) if fa_idx is not None else None
        ssm_mask = q35_language._create_qwen3_5_ssm_mask(h, caches[ssm_idx]) if ssm_idx is not None else None
        defer, write, last_i = hc_fused.write_enabled(), None, len(layers) - 1
        need_sink = speculative or target_verify
        ane_eng = getattr(self, "_ane_engine", None)
        ane_active = ane_eng is not None and ane_eng.active_for_seq(int(h.shape[0]), int(h.shape[1]))
        for i, (layer, lcache) in enumerate(zip(layers, caches)):
            do_defer = defer and (leave_deferred or i < last_i)
            out = layer(
                h, input_ids, mask=(ssm_mask if layer.is_linear else fa_mask), cache=lcache,
                position_ids=None, gdn_sink=[] if need_sink else None, target_verify=target_verify,
                write=write, defer_write=do_defer,
            )
            h, write = (out[0], out[1:]) if do_defer else (out, None)
            if h.shape[1] >= 64:
                if not ane_active:
                    mx.eval(h, *write) if write is not None else mx.eval(h)
                if not layer.is_linear:
                    mx.clear_cache()
            elif h.shape[1] <= 8 and _ASYNC_EVAL_STRIDE > 0 and ((i + 1) % _ASYNC_EVAL_STRIDE == 0) and i < last_i:
                mx.async_eval(h, *write) if write is not None else mx.async_eval(h)
        return h, write

    def forward_tokens(
        self, tokens: mx.array, caches: List[Any], target_verify: bool = False, speculative: bool = False,
        measure_ple: bool = False, precomputed_ple: Optional[mx.array] = None,
    ) -> Tuple[mx.array, float]:
        self._precomputed_ple_emb = precomputed_ple
        try:
            h = mx.tile(self.embed_tokens(tokens), (1, 1, self.text.hc_count))
            h, _ = self._run_layers(self.layers, caches, h, tokens, self.fa_idx, self.ssm_idx, target_verify, speculative)
            return h, 0.0
        finally:
            self._precomputed_ple_emb = None

    def forward_stage(self, h: mx.array, caches: List[Any], target_verify: bool = False, speculative: bool = False) -> mx.array:
        h, _ = self._run_layers(self.layers, caches, h, None, self.fa_idx, self.ssm_idx, target_verify, speculative)
        return h

    def forward_coda(
        self, h: mx.array, caches: Tuple[List[Any], List[Any]], target_verify: bool = False,
        speculative: bool = False, return_timing: bool = False, head_mode: str = "all", eval_output: bool = True,
    ) -> Tuple[Optional[mx.array], mx.array, float, float]:
        t0 = time.perf_counter()
        h, write = self._run_layers(self.coda_layers, caches[1], h, None, self.coda_fa_idx, self.coda_ssm_idx, target_verify, speculative, leave_deferred=True)
        mixed, raw_hidden = self.hyper_connection_mixer(h, target_verify=target_verify, write=write) if write is not None else (self.hyper_connection_mixer(h, target_verify=target_verify), h)
        if head_mode == "none":
            if eval_output:
                mx.eval(raw_hidden)
            return None, raw_hidden, (time.perf_counter() - t0) * 1000.0, 0.0
        logits = self.lm_head(mixed[:, -1:, :] if head_mode == "last" else mixed)
        if eval_output:
            mx.eval(logits, raw_hidden)
        return logits, raw_hidden, (time.perf_counter() - t0) * 1000.0, 0.0

    def mtp_prime_cache(self, hidden_states: mx.array, next_token_ids: mx.array, mtp_cache: List[QSAKVCache]) -> None:
        """Prime the single MTP QSA layer's KV + indexer cache without computing attention output or MoE MLP."""
        if len(self.mtp.layers) != 1:
            self.mtp_forward(hidden_states, next_token_ids, mtp_cache, return_hidden=False, skip_head=True)
            return
        h = self.mtp.fuse_inputs(self.embed_tokens(next_token_ids), hidden_states)
        layer, cache = self.mtp.layers[0], mtp_cache[0]
        mixed, _, _ = layer["attn_hyper_connection"](h, target_verify=False)
        attn = layer["self_attn"]
        indexer = attn.indexer
        B, L, _ = mixed.shape
        past_len = int(cache.offset)
        text_pos, rot_pos = _split_text_mrope_positions(None, B, L, past_len)
        keys = attn.k_norm(attn.k_proj(mixed).reshape(B, L, attn.num_key_value_heads, -1)).transpose(0, 2, 1, 3)
        values = attn.v_proj(mixed).reshape(B, L, attn.num_key_value_heads, -1).transpose(0, 2, 1, 3)
        _, keys = attn.rotary_emb.apply_rotary(keys, keys, rot_pos, unsqueeze_dim=1)
        k_upd, v_upd = cache.update_and_fetch(keys, values)
        idx_all = indexer.index_qk_proj(mixed).reshape(B, L, indexer.n_heads + indexer.kv_heads, indexer.head_dim)
        cache.update_indexer(idx_all[:, :, indexer.n_heads :].squeeze(2), text_pos)
        to_eval: List[Any] = [cache._index_keys, cache._index_position_ids]
        if isinstance(k_upd, tuple):
            to_eval.extend(k_upd); to_eval.extend(v_upd)
        else:
            to_eval.extend((k_upd, v_upd))
        mx.eval(*to_eval)

    def mtp_forward(
        self, hidden_states: mx.array, next_token_ids: mx.array, mtp_cache: List[QSAKVCache],
        return_hidden: bool = False, return_timing: bool = False, skip_head: bool = False,
        last_only: bool = False, eval_skip: bool = True,
    ):
        mtp_out, hc_hidden = self.mtp(hidden_states, next_token_ids, self.embed_tokens, mtp_cache)
        if skip_head:
            if eval_skip:
                mx.eval(hc_hidden)
            return (None, hc_hidden) if return_hidden else None
        head = self.draft_lm_head if self.draft_lm_head is not None else self.lm_head
        logits = head(mtp_out[:, -1:, :] if last_only else mtp_out)
        return (logits, hc_hidden) if return_hidden else logits

    def ane_stats(self) -> Dict[str, Any]:
        eng = getattr(self, "_ane_engine", None)
        out = eng.stats() if eng is not None else {"enabled": False, "kernels": 0, "min_tokens": 0, "calls": 0, "compile_s": 0.0}
        voc = getattr(self, "_ane_vocab", None)
        if voc is not None:
            out["decode_vocab"] = voc.stats()
        return out

    def close(self) -> None:
        if getattr(self, "_ane_engine", None) is not None:
            self._ane_engine.close()
        if getattr(self, "_ane_vocab", None) is not None:
            self._ane_vocab.close()
        if self._ple_emb_ref is not None and hasattr(self._ple_emb_ref, "close"):
            self._ple_emb_ref.close()

    # ---------------- Heterogeneous Micro-Batched Decode Forward ---------------- #

    @staticmethod
    def _reuse_paired_state(c_list: List[ArraysCache], attr: str, slot: int, B: int, zero_fn) -> mx.array:
        ref0 = getattr(c_list[0], attr, None)
        if ref0 is not None and ref0[3] == B and all(
            (r := getattr(c, attr, None)) is not None and r[0] is c.cache[slot] and r[1] is ref0[1] and r[2] == bi and r[3] == B
            for bi, c in enumerate(c_list)
        ):
            return ref0[1]
        return mx.concatenate([c.cache[slot] if c.cache[slot] is not None else zero_fn() for c in c_list], axis=0)

    @staticmethod
    def _batched_gdn_forward(gdn: Any, mixed: mx.array, c_list: List[ArraysCache], state_steps: int = 0) -> mx.array:
        from mlx_vlm.models.qwen3_5.gated_delta import gated_delta_update, gated_delta_update_with_states

        B, S, _ = mixed.shape
        fq4 = getattr(gdn, "_fused_qkvzba", None)
        if fq4 is not None:
            w_c, s_c, b_c, sp, gs, bits, mode = fq4
            all4 = mx.quantized_matmul(mixed, w_c, s_c, b_c, transpose=True, group_size=gs, bits=bits, mode=mode)
            mixed_qkv, z, b, a = all4[..., : sp[0]], all4[..., sp[0] : sp[1]].reshape(B, S, -1, gdn.head_v_dim), all4[..., sp[1] : sp[2]], all4[..., sp[2] :]
        else:
            mixed_qkv, z = gdn.in_proj_qkv(mixed), gdn.in_proj_z(mixed).reshape(B, S, -1, gdn.head_v_dim)
            b, a = gdn._project_gates(mixed)

        ks_m1 = gdn.conv_kernel_size - 1
        conv_state = Qwen4StageModel._reuse_paired_state(
            c_list, "_batch_conv_ref", 0, B, lambda: mx.zeros((1, ks_m1, gdn.conv_dim), dtype=mixed.dtype)
        )
        new_conv = None
        if mx.metal.is_available() and gdn.conv_kernel_size == 4 and gdn.head_k_dim == 128 and gdn.head_v_dim == 128 and mixed.dtype in (mx.bfloat16, mx.float16) and gdn.conv1d.weight.dtype == mixed.dtype and getattr(gdn.conv1d, "bias", None) is None:
            try:
                from omlx.patches.qwen35_gdn_prework import gdn_prework_fused
                q, k, v, new_conv = gdn_prework_fused(
                    mixed_qkv, conv_state, gdn.conv1d.weight,
                    gdn._q_scale_cache[mixed.dtype], gdn._k_scale_cache[mixed.dtype],
                    gdn.num_k_heads, gdn.num_v_heads, gdn.head_k_dim, gdn.head_v_dim, l2=True,
                )
            except Exception:
                new_conv = None
        if new_conv is None:
            conv_in = mx.concatenate([conv_state, mixed_qkv], axis=1)
            q, k, v = [
                t.reshape(B, S, h, d)
                for t, h, d in zip(
                    mx.split(nn.silu(gdn.conv1d(conv_in)), [gdn.key_dim, 2 * gdn.key_dim], -1),
                    [gdn.num_k_heads, gdn.num_k_heads, gdn.num_v_heads],
                    [gdn.head_k_dim, gdn.head_k_dim, gdn.head_v_dim],
                )
            ]
            q, k = gdn._normalize_qk(q, k)
            new_conv = conv_in[:, -ks_m1:, :]

        state_in = Qwen4StageModel._reuse_paired_state(
            c_list, "_batch_ssm_ref", 1, B, lambda: mx.zeros((1, gdn.num_v_heads, gdn.head_v_dim, gdn.head_k_dim), dtype=mx.float32)
        )
        # Deferred speculative GDN rollback: always run the fast packed Metal kernel without
        # writing intermediate per-step states (saves 4-8 MiB DRAM/layer/round). On the ~10%
        # of verify steps that partially reject, commit_speculative replays only keep_len steps
        # from state_in (bit-exact to eager stacked_states).
        out, final_state = gated_delta_update(
            q, k, v, a, b, gdn.A_log, gdn.dt_bias, state=state_in, mask=None, use_kernel=True
        )
        for bi, c in enumerate(c_list):
            c.cache[0], c.cache[1] = new_conv[bi : bi + 1], final_state[bi : bi + 1]
            c._batch_conv_ref = (c.cache[0], new_conv, bi, B)
            c._batch_ssm_ref = (c.cache[1], final_state, bi, B)
            if state_steps > 0:
                c._batch_spec_gdn = (
                    "deferred", conv_state, mixed_qkv, bi, state_in, q, k, v, a, b, gdn.A_log, gdn.dt_bias, ks_m1
                )
        cno = getattr(gdn, "_compiled_norm_out", None)
        return cno(out, z) if cno is not None else gdn.out_proj(gdn.norm(out, z).reshape(B, S, -1))

    @staticmethod
    def _batched_qsa_decode_layer(
        attn: Any, mixed: mx.array, cache_list: List[Any], query_indices: Optional[List[int]] = None,
    ) -> mx.array:
        from gathered_qkv import _dequant_prefix, fused_sparse_bf16_qsa_rows, fused_sparse_quantized_qsa_rows

        B, L, _ = mixed.shape
        single_q = query_indices is not None and L > 1
        indexer = attn.indexer
        fq4 = getattr(attn, "_fused_qkvi", None)
        if fq4 is not None:
            w_c, s_c, b_c, sp, gs, bits, mode = fq4
            qkvi = mx.quantized_matmul(mixed, w_c, s_c, b_c, transpose=True, group_size=gs, bits=bits, mode=mode)
            q_all, k_all, v_all = qkvi[..., : sp[0]], qkvi[..., sp[0] : sp[1]], qkvi[..., sp[1] : sp[2]]
            idx_all = qkvi[..., sp[2] :].reshape(B, L, indexer.n_heads + indexer.kv_heads, indexer.head_dim)
        else:
            q_all, k_all, v_all = attn.q_proj(mixed), attn.k_proj(mixed), attn.v_proj(mixed)
            idx_all = indexer.index_qk_proj(mixed).reshape(B, L, indexer.n_heads + indexer.kv_heads, indexer.head_dim)

        any_sparse = any(((int(c.offset) + L) // indexer.compress_ratio) > indexer.block_topk for c in cache_list)
        idx_q_all = indexer.q_layernorm(idx_all[:, :, : indexer.n_heads]).transpose(0, 2, 1, 3) if any_sparse else None
        idx_k_all = idx_all[:, :, indexer.n_heads :].squeeze(2)

        gated_outs: List[mx.array] = []
        for b, cache in enumerate(cache_list):
            past_len = int(cache.offset)
            text_pos, rot_pos = _split_text_mrope_positions(None, 1, L, past_len)
            queries, keys, values, gate, _ = attn._prepare_projected_qkv(
                q_all[b : b + 1], k_all[b : b + 1], v_all[b : b + 1], cache, rot_pos, None, None
            )
            cache.update_indexer(idx_k_all[b : b + 1], text_pos)
            is_quant = isinstance(cache, QSAQuantizedKVCache)

            start_is_sparse = ((past_len + 1) // indexer.compress_ratio) > indexer.block_topk
            end_is_sparse = ((past_len + L) // indexer.compress_ratio) > indexer.block_topk
            if single_q and not end_is_sparse:
                qi = int(query_indices[b])
                k_end = past_len + qi + 1
                q_sel = queries[:, :, qi : qi + 1, :]
                g_sel = gate[:, qi : qi + 1, :]
                if is_quant:
                    dk = _dequant_prefix(keys, k_end, group_size=cache.group_size, bits=getattr(cache, "k_bits", cache.bits), dtype=queries.dtype)
                    dv = _dequant_prefix(values, k_end, group_size=cache.group_size, bits=getattr(cache, "v_bits", cache.bits), dtype=queries.dtype)
                    out_b = mx.fast.scaled_dot_product_attention(q_sel, dk, dv, scale=attn.scale, mask=None)
                else:
                    out_b = mx.fast.scaled_dot_product_attention(q_sel, keys[:, :, :k_end, :], values[:, :, :k_end, :], scale=attn.scale, mask=None)
                gated_outs.append(out_b.transpose(0, 2, 1, 3).reshape(1, 1, -1) * mx.sigmoid(g_sel))
                continue
            sdpa_mask: Any = "causal" if L > 1 else None
            if end_is_sparse:
                pooled = cache.pooled_indexer_keys(indexer.compress_ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer)
                iq_h = indexer._apply_rope(idx_q_all[b : b + 1], text_pos)
                if start_is_sparse:
                    fused = (
                        fused_sparse_quantized_qsa_rows(attn, queries, keys, values, gate, iq_h, pooled, cache, past_len)
                        if is_quant
                        else fused_sparse_bf16_qsa_rows(attn, queries, keys, values, gate, iq_h, pooled, past_len)
                    )
                    if fused is not None:
                        if single_q:
                            qi = int(query_indices[b])
                            fused = fused[:, qi : qi + 1, :]
                        gated_outs.append(fused)
                        continue
                key_len = int(keys[0].shape[2]) if is_quant else int(keys.shape[2])
                sdpa_mask = indexer._pooled_selection_mask(iq_h, pooled, past_len, key_len)

            if is_quant:
                k_len = int(keys[0].shape[2])
                dk = _dequant_prefix(keys, k_len, group_size=cache.group_size, bits=getattr(cache, "k_bits", cache.bits), dtype=queries.dtype)
                dv = _dequant_prefix(values, k_len, group_size=cache.group_size, bits=getattr(cache, "v_bits", cache.bits), dtype=queries.dtype)
                out_b = mx.fast.scaled_dot_product_attention(queries, dk, dv, scale=attn.scale, mask=sdpa_mask)
            else:
                out_b = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=attn.scale, mask=sdpa_mask)
            row_out = out_b.transpose(0, 2, 1, 3).reshape(1, L, -1) * mx.sigmoid(gate)
            if single_q:
                qi = int(query_indices[b])
                row_out = row_out[:, qi : qi + 1, :]
            gated_outs.append(row_out)
        return attn.o_proj(mx.concatenate(gated_outs, axis=0))

    def _run_layers_batch(
        self, layers: List[Qwen4ExpDecoderLayer], per_req_caches: List[List[Any]], h: mx.array,
        input_ids: Optional[mx.array], speculative: bool = False, leave_deferred: bool = False,
    ) -> Tuple[mx.array, Any]:
        B, L = len(per_req_caches), int(h.shape[1])
        defer, write, last_i = hc_fused.write_enabled(), None, len(layers) - 1
        for i, layer in enumerate(layers):
            do_defer = defer and (leave_deferred or i < last_i)
            if "ple" in layer:
                if write is not None:
                    h, write = _hc_write(h, *write), None
                c_list = [per_req_caches[b][i] for b in range(B)]
                bcache = ArraysCache(size=len(c_list[0].cache))
                for slot in (2, 3):
                    tmpl = next((c.cache[slot] for c in c_list if c.cache[slot] is not None), None)
                    if tmpl is not None:
                        if slot == 3:
                            eos_id = layer["ple"].ple_embedding.eos_token_id
                            zero_fn = lambda t=tmpl, e=eos_id: mx.full(t.shape, e, dtype=t.dtype)
                        else:
                            zero_fn = lambda t=tmpl: mx.zeros_like(t)
                        bcache.cache[slot] = self._reuse_paired_state(c_list, f"_batch_ple_ref_{slot}", slot, B, zero_fn)
                h = h + layer["ple"](h, input_ids, bcache, None, target_verify=(speculative and L > 1))
                snap_b = getattr(bcache, "_qwen4_exp_ple_speculative_state", None)
                for b in range(B):
                    for slot in (2, 3):
                        if bcache.cache[slot] is not None:
                            c_list[b].cache[slot] = bcache.cache[slot][b : b + 1]
                            setattr(c_list[b], f"_batch_ple_ref_{slot}", (c_list[b].cache[slot], bcache.cache[slot], b, B))
                    if snap_b is not None:
                        c_list[b]._qwen4_exp_ple_speculative_state = _PLESpeculativeState(
                            history=snap_b.history[b : b + 1], input_ids=snap_b.input_ids[b : b + 1],
                            conv_state=None if snap_b.conv_state is None else snap_b.conv_state[b : b + 1],
                            conv_inputs=snap_b.conv_inputs[b : b + 1],
                        )

            mixed, hyper_in, inj = layer["attn_hyper_connection"](h, target_verify=False, write=write)
            c_list = [per_req_caches[b][i] for b in range(B)]
            if layer.is_linear:
                branch = self._batched_gdn_forward(layer["linear_attn"], mixed, c_list, state_steps=(L - 1) if (speculative and L > 1) else 0)
            else:
                branch = self._batched_qsa_decode_layer(layer["self_attn"], mixed, c_list)

            mixed, hyper_in, inj = layer["mlp_hyper_connection"](hyper_in, target_verify=False, write=(branch, inj))
            branch = layer["mlp"](mixed)
            h, write = (hyper_in, (branch, inj)) if do_defer else (_hc_write(hyper_in, branch, inj), None)
            if _ASYNC_EVAL_STRIDE > 0 and ((i + 1) % _ASYNC_EVAL_STRIDE == 0) and i < last_i:
                mx.async_eval(h, *write) if write is not None else mx.async_eval(h)
        return h, write

    def forward_tokens_batch(
        self, tokens_batch: mx.array, per_req_caches: List[List[Any]], speculative: bool = False, precomputed_ple: Optional[mx.array] = None,
    ) -> mx.array:
        self._precomputed_ple_emb = precomputed_ple
        try:
            h = mx.tile(self.embed_tokens(tokens_batch), (1, 1, self.text.hc_count))
            h, _ = self._run_layers_batch(self.layers, per_req_caches, h, tokens_batch, speculative=speculative)
            return h
        finally:
            self._precomputed_ple_emb = None

    def forward_stage_batch(self, h_batch: mx.array, per_req_caches: List[List[Any]], speculative: bool = False) -> mx.array:
        h, _ = self._run_layers_batch(self.layers, per_req_caches, h_batch, None, speculative=speculative)
        return h

    def forward_mtp_batch(
        self, hidden_b: mx.array, toks_b: mx.array, mtp_caches: List[List[QSAKVCache]],
        skip_head: bool = False, last_indices: Optional[List[int]] = None, return_head_in: bool = False,
    ) -> Tuple[Optional[mx.array], mx.array]:
        h = self.mtp.fuse_inputs(self.embed_tokens(toks_b), hidden_b)
        B_m, L_m = int(h.shape[0]), int(h.shape[1])
        defer, write = hc_fused.write_enabled(), None
        slice_last = (len(self.mtp.layers) == 1) and (L_m > 1)
        q_idxs = ([int(i) for i in last_indices] if last_indices is not None else [L_m - 1] * B_m) if slice_last else None
        for li, layer in enumerate(self.mtp.layers):
            mixed, hyper_in, inj = layer["attn_hyper_connection"](h, target_verify=False, write=write)
            branch = self._batched_qsa_decode_layer(layer["self_attn"], mixed, [mc[li] for mc in mtp_caches], query_indices=q_idxs)
            if slice_last:
                if last_indices is None:
                    hyper_in = hyper_in[:, -1:, :]
                    inj = inj[:, -1:, :]
                else:
                    idx_mx = mx.array(q_idxs, dtype=mx.int32)
                    ar = mx.arange(B_m)
                    hyper_in = hyper_in[ar, idx_mx, :][:, None, :]
                    inj = inj[ar, idx_mx, :][:, None, :]
            mixed, hyper_in, inj = layer["mlp_hyper_connection"](hyper_in, target_verify=False, write=(branch, inj))
            branch = layer["mlp"](mixed)
            h, write = (hyper_in, (branch, inj)) if defer else (_hc_write(hyper_in, branch, inj), None)
        mtp_out, hc_hidden = self.mtp.hyper_connection_mixer(h, target_verify=False, write=write) if write is not None else (self.mtp.hyper_connection_mixer(h, target_verify=False), h)
        B = int(mtp_out.shape[0])
        if slice_last:
            head_in_2d = mx.contiguous(mtp_out[:, 0, :])
            hc_hidden = hc_hidden[:, 0:1, :]
        elif last_indices is not None:
            idx_mx = mx.array(last_indices, dtype=mx.int32)
            head_in_2d = mx.contiguous(mtp_out[mx.arange(B), idx_mx, :])
            hc_hidden = hc_hidden[mx.arange(B), idx_mx, :][:, None, :]
        else:
            head_in_2d = mx.contiguous(mtp_out[:, -1, :])
        if skip_head:
            return (head_in_2d if return_head_in else None), hc_hidden
        head = self.draft_lm_head if self.draft_lm_head is not None else self.lm_head
        if B == 2 and getattr(head, "bits", 6) >= 6:
            logits_2d = head(mx.concatenate([head_in_2d, mx.zeros((1, head_in_2d.shape[1]), dtype=head_in_2d.dtype)], axis=0))[:2]
        else:
            logits_2d = head(head_in_2d)
        return logits_2d[:, None, :], hc_hidden

    def forward_coda_batch(
        self, h_batch: mx.array, per_req_caches: List[Tuple[List[Any], List[Any]]], speculative: bool = False,
        eval_output: bool = True,
    ) -> Tuple[mx.array, mx.array]:
        h, write = self._run_layers_batch(
            self.coda_layers, [c[1] for c in per_req_caches], h_batch, None,
            speculative=speculative, leave_deferred=True,
        )
        mixed, raw_hidden = self.hyper_connection_mixer(h, target_verify=False, write=write) if write is not None else (self.hyper_connection_mixer(h, target_verify=False), h)
        B_c, L_c, D_c = mixed.shape
        if B_c == 2 and L_c == 1:
            logits = self.lm_head(mx.concatenate([mixed.reshape(2, D_c), mx.zeros((1, D_c), dtype=mixed.dtype)], axis=0))[:2].reshape(2, 1, -1)
        else:
            logits = self.lm_head(mixed.reshape(B_c * L_c, D_c)).reshape(B_c, L_c, -1)
        if eval_output:
            mx.eval(logits, raw_hidden)
        return logits, raw_hidden

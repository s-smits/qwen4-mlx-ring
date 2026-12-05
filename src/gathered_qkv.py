"""Zero-vendor-patch O(1) sparse gathered attention for QSAQuantizedKVCache (kv_bits=8 & kv_bits=4).

Upstream Qwen4ExpAttention checks `type(cache) is QSAKVCache`, forcing QSAQuantizedKVCache onto dense O(N)
quantized_scaled_dot_product_attention over all 64k-128k tokens + a huge (L x N) boolean mask.

This module installs a clean wrapper on Qwen4ExpAttention instances so QSAQuantizedKVCache runs the EXACT
same top-K (2,048-token) QSA block selection via the float indexer, gathers ONLY those ~2,048 quantized
(weight, scales, biases) rows (~1.6% of a 128k cache), dequantizes only those rows, and attends via fast SDPA!
"""
from __future__ import annotations

import math
from typing import Any, Optional

import mlx.core as mx

from mlx.utils import tree_map
from mlx_vlm.models.qwen4_exp.language import (
    QSAQuantizedKVCache,
    Qwen4ExpAttention,
    _split_text_mrope_positions,
)
from mlx_vlm.models.qwen4_exp import qsa_fast


class AsymmetricQSAQuantizedKVCache(QSAQuantizedKVCache):
    """Asymmetric K8/V4 QSA quantized KV cache (preserves 8-bit Key routing while halving Value footprint)."""

    def __init__(self, group_size: int = 64, k_bits: int = 8, v_bits: int = 4):
        super().__init__(group_size=group_size, bits=k_bits)
        self.k_bits = int(k_bits)
        self.v_bits = int(v_bits)

    def update_and_fetch(self, keys, values):
        B, n_kv_heads, num_steps, k_head_dim = keys.shape
        v_head_dim = values.shape[-1]
        prev = self.offset
        if self.keys is None or (prev + num_steps) > self.keys[0].shape[-2]:
            new_steps = (self.step + num_steps - 1) // self.step * self.step
            shape = (B, n_kv_heads, new_steps)

            def init_quant(dim, bits):
                return (
                    mx.zeros((*shape, dim * bits // 32), dtype=mx.uint32),
                    mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                    mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                )

            def expand_quant(x):
                new_x = mx.zeros((*shape, x.shape[-1]), dtype=x.dtype)
                return mx.concatenate([x, new_x], axis=-2)

            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys, self.values = tree_map(lambda x: x[..., :prev, :], (self.keys, self.values))
                self.keys, self.values = tree_map(expand_quant, (self.keys, self.values))
            else:
                self.keys = init_quant(k_head_dim, self.k_bits)
                self.values = init_quant(v_head_dim, self.v_bits)

        self.offset += num_steps
        q_keys = mx.quantize(keys, group_size=self.group_size, bits=self.k_bits)
        q_vals = mx.quantize(values, group_size=self.group_size, bits=self.v_bits)
        for i in range(len(self.keys)):
            self.keys[i][..., prev : self.offset, :] = q_keys[i]
            self.values[i][..., prev : self.offset, :] = q_vals[i]
        return (
            tuple(x[..., : self.offset, :] for x in self.keys),
            tuple(x[..., : self.offset, :] for x in self.values),
        )


def _gather_and_dequant(
    q_tuple: tuple[mx.array, mx.array, mx.array],
    indices: mx.array,
    *,
    group_size: int,
    bits: int,
    dtype: mx.Dtype,
) -> mx.array:
    w, s, b = q_tuple
    gw = qsa_fast._gather_kv_rows(w, indices)
    gs = qsa_fast._gather_kv_rows(s, indices)
    gb = qsa_fast._gather_kv_rows(b, indices)
    out = mx.dequantize(gw, gs, gb, group_size=group_size, bits=bits, mode="affine")
    return out.astype(dtype) if out.dtype != dtype else out


def _dequant_prefix(
    q_tuple: tuple[mx.array, mx.array, mx.array],
    stop: int,
    *,
    group_size: int,
    bits: int,
    dtype: mx.Dtype,
) -> mx.array:
    w, s, b = q_tuple
    out = mx.dequantize(
        w[:, :, :stop, :],
        s[:, :, :stop, :],
        b[:, :, :stop, :],
        group_size=group_size,
        bits=bits,
        mode="affine",
    )
    return out.astype(dtype) if out.dtype != dtype else out


def _gathered_qkv_decode(
    attn: Qwen4ExpAttention,
    x: mx.array,
    cache: QSAQuantizedKVCache,
    position_ids: Optional[mx.array],
) -> mx.array:
    batch, length, _ = x.shape
    q_proj_output, new_keys, new_values = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
    past_len = cache.offset
    text_pos, rotary_pos = _split_text_mrope_positions(position_ids, batch, length, past_len)
    queries, keys, values, gate, _ = attn._prepare_projected_qkv(
        q_proj_output, new_keys, new_values, cache, rotary_pos, None, None
    )

    indexer = attn.indexer
    projected = indexer.index_qk_proj(x).reshape(
        batch, length, indexer.n_heads + indexer.kv_heads, indexer.head_dim
    )
    index_queries = indexer.q_layernorm(projected[:, :, : indexer.n_heads]).transpose(0, 2, 1, 3)
    raw_index_keys = projected[:, :, indexer.n_heads :].squeeze(2)
    cache.update_indexer(raw_index_keys, text_pos)
    pooled_index_keys = cache.pooled_indexer_keys(
        indexer.compress_ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer
    )
    index_queries = indexer._apply_rope(index_queries, text_pos).transpose(0, 2, 1, 3)

    key_tokens = int(keys[0].shape[2])
    ratio = indexer.compress_ratio
    max_blocks = key_tokens // ratio
    block_budget = indexer.token_budget // ratio

    # Select top-K blocks using the exact same qsa_fast indexer path as bf16 QSAKVCache
    block_scores = qsa_fast._native_indexer_scores(
        index_queries,
        pooled_index_keys,
        head_dim=indexer.head_dim,
        compress_ratio=ratio,
        mask_q_offset=key_tokens - 1,
    )
    selected_tokens = None
    if block_scores is None:
        head_scores = qsa_fast._portable_indexer_head_scores(
            index_queries, pooled_index_keys, indexer.head_dim
        )
        if index_queries.shape[1] < qsa_fast._NATIVE_TOPK_MIN_ROWS:
            selected_tokens = qsa_fast.decode_block_selection_tokens(
                head_scores,
                head_dim=indexer.head_dim,
                key_tokens=key_tokens,
                compress_ratio=ratio,
                block_topk=block_budget,
            )
        if selected_tokens is None:
            block_scores = mx.sum(mx.maximum(head_scores, 0), axis=-2) / math.sqrt(indexer.head_dim)

    if selected_tokens is None:
        selected_blocks = qsa_fast._native_topk_indices(block_scores, block_budget)
        if selected_blocks is None:
            selected_blocks = mx.argpartition(block_scores, kth=-block_budget, axis=-1)[
                ..., -block_budget:
            ].astype(mx.int32)
        selected_blocks = mx.sort(selected_blocks, axis=-1)
        selected_tokens = (
            selected_blocks[..., None] * ratio + mx.arange(ratio, dtype=mx.int32)
        ).reshape(1, block_budget * ratio)
        complete_key_len = max_blocks * ratio
        if complete_key_len < key_tokens:
            tail = mx.arange(complete_key_len, key_tokens, dtype=mx.int32)[None]
            selected_tokens = mx.concatenate((selected_tokens, tail), axis=-1)

    k_bits = getattr(cache, "k_bits", cache.bits)
    v_bits = getattr(cache, "v_bits", cache.bits)
    sel_k = _gather_and_dequant(
        keys, selected_tokens, group_size=cache.group_size, bits=k_bits, dtype=queries.dtype
    )
    sel_v = _gather_and_dequant(
        values, selected_tokens, group_size=cache.group_size, bits=v_bits, dtype=queries.dtype
    )
    output = qsa_fast._decode_qsa_sdpa(queries, sel_k, sel_v, attn.head_dim**-0.5)
    output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
    return attn.o_proj(output * mx.sigmoid(gate))


def _gathered_qkv_prefill(
    attn: Qwen4ExpAttention,
    x: mx.array,
    cache: QSAQuantizedKVCache,
    position_ids: Optional[mx.array],
    query_chunk: int = 8,
) -> mx.array:
    batch, length, _ = x.shape
    q_proj_output, new_keys, new_values = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
    past_len = cache.offset
    text_pos, rotary_pos = _split_text_mrope_positions(position_ids, batch, length, past_len)
    queries, keys, values, gate, _ = attn._prepare_projected_qkv(
        q_proj_output, new_keys, new_values, cache, rotary_pos, None, None
    )

    indexer = attn.indexer
    projected = indexer.index_qk_proj(x).reshape(
        batch, length, indexer.n_heads + indexer.kv_heads, indexer.head_dim
    )
    index_queries = indexer.q_layernorm(projected[:, :, : indexer.n_heads]).transpose(0, 2, 1, 3)
    raw_index_keys = projected[:, :, indexer.n_heads :].squeeze(2)
    raw_index_keys, full_pos = cache.update_indexer(raw_index_keys, text_pos)
    pooled = cache.pooled_indexer_keys(
        indexer.compress_ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer
    )
    index_queries = indexer._apply_rope(index_queries, text_pos).transpose(0, 2, 1, 3)

    ratio = indexer.compress_ratio
    token_budget = indexer.token_budget
    block_budget = token_budget // ratio
    key_tokens = int(keys[0].shape[2])
    max_blocks = key_tokens // ratio

    dense_rows = min(length, max(0, token_budget + ratio - 1 - past_len))
    outputs = []
    k_bits = getattr(cache, "k_bits", cache.bits)
    v_bits = getattr(cache, "v_bits", cache.bits)
    if dense_rows:
        dk = _dequant_prefix(
            keys, past_len + dense_rows, group_size=cache.group_size, bits=k_bits, dtype=queries.dtype
        )
        dv = _dequant_prefix(
            values, past_len + dense_rows, group_size=cache.group_size, bits=v_bits, dtype=queries.dtype
        )
        outputs.append(
            mx.fast.scaled_dot_product_attention(
                queries[:, :, :dense_rows],
                dk,
                dv,
                scale=attn.scale,
                mask="causal" if dense_rows > 1 else None,
            ).transpose(0, 2, 1, 3)
        )

    if dense_rows < length:
        n_q = length - dense_rows
        q_rem = queries[:, :, dense_rows:]
        iq_rem = index_queries[:, dense_rows:]
        q_start = key_tokens - n_q
        groups = attn.num_attention_heads // attn.num_key_value_heads

        for start in range(0, n_q, query_chunk):
            stop = min(n_q, start + query_chunk)
            c_toks = stop - start
            q_pos = mx.arange(q_start + start, q_start + stop, dtype=mx.int32)[None]
            vis_counts = q_pos + 1
            comp_counts = vis_counts // ratio

            block_scores = qsa_fast._native_indexer_scores(
                iq_rem[:, start:stop],
                pooled,
                head_dim=indexer.head_dim,
                compress_ratio=ratio,
                mask_q_offset=q_start + start,
            )
            if block_scores is None:
                hs = qsa_fast._portable_indexer_head_scores(iq_rem[:, start:stop], pooled, indexer.head_dim)
                block_scores = mx.sum(mx.maximum(hs, 0), axis=-2) / math.sqrt(indexer.head_dim)
                valid_blocks = mx.arange(max_blocks)[None, None, :] < comp_counts[..., None]
                block_scores = mx.where(valid_blocks, block_scores, mx.finfo(block_scores.dtype).min)

            sel_w = min(max_blocks, block_budget)
            canonical = mx.broadcast_to(
                mx.arange(sel_w, dtype=mx.int32)[None, None], (batch, c_toks, sel_w)
            )
            chronological = True
            if max_blocks > block_budget:
                ranked = qsa_fast._native_topk_indices(block_scores, block_budget)
                if ranked is None:
                    chronological = False
                    ranked = mx.argpartition(block_scores, kth=-block_budget, axis=-1)[
                        ..., -block_budget:
                    ].astype(mx.int32)
                sel_blocks = mx.where((comp_counts <= block_budget)[..., None], canonical, ranked)
            else:
                sel_blocks = canonical
            if not chronological:
                sel_blocks = mx.sort(sel_blocks, axis=-1)

            sel_cnt = mx.minimum(comp_counts, block_budget)
            sel_idx = (
                sel_blocks[..., None] * ratio + mx.arange(ratio, dtype=mx.int32)
            ).reshape(batch, c_toks, sel_w * ratio)
            sel_val = mx.broadcast_to(
                mx.arange(sel_w)[None, None, :, None] < sel_cnt[..., None, None],
                (batch, c_toks, sel_w, ratio),
            ).reshape(batch, c_toks, sel_w * ratio)

            tail_w = ratio - 1
            tail = comp_counts[..., None] * ratio + mx.arange(tail_w, dtype=mx.int32)
            tail_val = tail < vis_counts[..., None]
            sel_idx = mx.concatenate((sel_idx, tail), axis=-1)
            sel_val = mx.concatenate((sel_val, tail_val), axis=-1)
            safe_sel = mx.where(sel_val, sel_idx, 0).astype(mx.int32)

            sel_k = _gather_and_dequant(
                keys, safe_sel, group_size=cache.group_size, bits=k_bits, dtype=queries.dtype
            )
            sel_v = _gather_and_dequant(
                values, safe_sel, group_size=cache.group_size, bits=v_bits, dtype=queries.dtype
            )

            cq = q_rem[:, :, start:stop].transpose(0, 2, 1, 3).reshape(
                batch, c_toks, attn.num_key_value_heads, groups, attn.head_dim
            )
            scores = (cq.astype(mx.float32) * attn.scale) @ sel_k.astype(mx.float32).swapaxes(-1, -2)
            scores = mx.where(sel_val[:, :, None, None, :], scores, -mx.inf)
            probs = mx.softmax(scores, axis=-1).astype(sel_v.dtype)
            ctx = (probs @ sel_v).reshape(batch, c_toks, attn.num_attention_heads, attn.head_dim)
            mx.eval(ctx)
            outputs.append(ctx)

    output = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=1)
    output = output.reshape(batch, length, -1)
    return attn.o_proj(output * mx.sigmoid(gate))


def install_gathered_qkv(model: Any) -> int:
    """Install O(1) gathered QSAQuantizedKVCache dispatch cleanly on QSA attention modules."""
    layers = (model.prelude_layers + model.coda_layers) if model.rank == 0 else model.layers
    count = 0
    for layer in layers:
        if layer.is_linear:
            continue
        attn = layer["self_attn"]
        if getattr(attn, "_gathered_qkv_patched", False):
            continue
        base_cls = type(attn)

        class _FastQKVAttn(base_cls):
            def __call__(self, x, mask=None, cache=None, position_ids=None, position_embeddings=None, target_verify=False):
                is_asym = isinstance(cache, AsymmetricQSAQuantizedKVCache)
                if (
                    isinstance(cache, QSAQuantizedKVCache)
                    and x.ndim == 3
                    and x.shape[0] == 1
                    and (mask is None or (isinstance(mask, str) and mask == "causal"))
                    and position_embeddings is None
                    and (not target_verify or is_asym)
                    and isinstance(cache.offset, int)
                    and (cache.offset == 0 or (cache.index_keys is not None and cache.index_keys.shape[1] == cache.offset))
                ):
                    if x.shape[1] == 1:
                        if (cache.offset + 1) // self.indexer.compress_ratio > self.indexer.block_topk:
                            return _gathered_qkv_decode(self, x, cache, position_ids)
                        if is_asym:
                            return _gathered_qkv_prefill(self, x, cache, position_ids)
                    elif is_asym or cache.offset + x.shape[1] > self.indexer.token_budget:
                        return _gathered_qkv_prefill(self, x, cache, position_ids)
                return super().__call__(
                    x, mask=mask, cache=cache, position_ids=position_ids, position_embeddings=position_embeddings, target_verify=target_verify
                )

        attn.__class__ = _FastQKVAttn
        attn._gathered_qkv_patched = True
        count += 1
    return count

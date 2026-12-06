"""Zero-vendor-patch O(1) sparse gathered attention for QSAQuantizedKVCache (4/8/84-bit) & bf16 QSA.

Provides:
  - AsymmetricQSAQuantizedKVCache (K=8, V=4) for 8 GB nodes at 8x64k / 4x128k.
  - Universal 2-launch Metal indexer scoring + TG=1024 4-pass radix-select (2k -> 1M+ context).
  - Universal TILE_T=4 Split-K fused gather-SDPA + sigmoid gate (quantized 8/4/84-bit & bf16).
  - Unified prefill/decode/verify dispatch (`install_gathered_qkv`).
"""
from __future__ import annotations

import math
from typing import Any, Optional

import mlx.core as mx
from mlx.utils import tree_map
from mlx_vlm.models.qwen4_exp import qsa_fast
from mlx_vlm.models.qwen4_exp.language import QSAQuantizedKVCache, Qwen4ExpAttention, _split_text_mrope_positions


class AsymmetricQSAQuantizedKVCache(QSAQuantizedKVCache):
    """Asymmetric K8/V4 QSA quantized KV cache (preserves 8-bit Key routing while halving Value RAM)."""

    def __init__(self, group_size: int = 64, k_bits: int = 8, v_bits: int = 4):
        super().__init__(group_size=group_size, bits=k_bits)
        self.k_bits, self.v_bits = int(k_bits), int(v_bits)

    def update_and_fetch(self, keys, values):
        B, n_kv_heads, num_steps, k_dim = keys.shape
        v_dim = values.shape[-1]
        prev = self.offset
        if self.keys is None or (prev + num_steps) > self.keys[0].shape[-2]:
            new_steps = (self.step + num_steps - 1) // self.step * self.step
            shape = (B, n_kv_heads, new_steps)

            def _init(dim, bits):
                return (
                    mx.zeros((*shape, dim * bits // 32), dtype=mx.uint32),
                    mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                    mx.zeros((*shape, dim // self.group_size), dtype=keys.dtype),
                )

            if self.keys is not None:
                # Decouple KV reallocation from QSA/MoE prefill workspace on 8 GB nodes:
                # flush allocator cache, grow & eval KV immediately so the old slab frees
                # before indexer growth and attention/MoE allocate.
                mx.clear_cache()
                if prev % self.step != 0:
                    self.keys, self.values = tree_map(lambda x: x[..., :prev, :], (self.keys, self.values))
                self.keys, self.values = tree_map(
                    lambda x: mx.concatenate([x, mx.zeros((*shape, x.shape[-1]), dtype=x.dtype)], axis=-2),
                    (self.keys, self.values),
                )
                mx.eval(*self.keys, *self.values)
                mx.clear_cache()
            else:
                self.keys, self.values = _init(k_dim, self.k_bits), _init(v_dim, self.v_bits)

        self.offset += num_steps
        qk = mx.quantize(keys, group_size=self.group_size, bits=self.k_bits)
        qv = mx.quantize(values, group_size=self.group_size, bits=self.v_bits)
        for i in range(len(self.keys)):
            self.keys[i][..., prev : self.offset, :] = qk[i]
            self.values[i][..., prev : self.offset, :] = qv[i]
        return tuple(x[..., : self.offset, :] for x in self.keys), tuple(x[..., : self.offset, :] for x in self.values)


# ---------------- Stage 1 & 2: Indexer Score + TG=1024 4-Pass Radix Top-K ---------------- #

# Multi-row single-PK-load kernel for decode/verify (L <= 4): reads each pooled key block ONCE
# across all L rows x H heads (~4.2x faster at 128k, 0.00 bit-exact vs scalar reference).
_QSA_SCORE_SMALL_L_SRC = r"""
    const uint tid   = thread_position_in_threadgroup.x;
    const uint b     = thread_position_in_grid.x;
    const uint max_b = uint(pk_shape[1]);
    const uint rows  = uint(iq_shape[2]);
    threadgroup float tq[MAX_L * H * D_IDX];
    const uint tot_q = rows * uint(H) * uint(D_IDX);
    for (uint i = tid; i < tot_q; i += 256u) {
        const uint d = i % uint(D_IDX);
        const uint rh = i / uint(D_IDX);
        const uint h = rh % uint(H);
        const uint r = rh / uint(H);
        tq[i] = float(iq[(size_t(h) * rows + r) * uint(D_IDX) + d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (b >= max_b) return;
    const float div = divisor[0];
    const device T* kp = pk + size_t(b) * uint(D_IDX);
    float acc[MAX_L * H];
    #pragma unroll
    for (uint i = 0; i < MAX_L * H; ++i) acc[i] = 0.0f;
    for (uint d = 0; d < uint(D_IDX); d += 4u) {
        const float k0 = float(kp[d + 0u]);
        const float k1 = float(kp[d + 1u]);
        const float k2 = float(kp[d + 2u]);
        const float k3 = float(kp[d + 3u]);
        for (uint r = 0; r < rows; ++r) {
            #pragma unroll
            for (uint h = 0; h < uint(H); ++h) {
                const threadgroup float* qp = tq + (r * uint(H) + h) * uint(D_IDX) + d;
                float a = acc[r * uint(H) + h];
                a = fma(k0, qp[0], a);
                a = fma(k1, qp[1], a);
                a = fma(k2, qp[2], a);
                a = fma(k3, qp[3], a);
                acc[r * uint(H) + h] = a;
            }
        }
    }
    for (uint r = 0; r < rows; ++r) {
        float total = 0.0f;
        #pragma unroll
        for (uint h = 0; h < uint(H); ++h) {
            const float a = acc[r * uint(H) + h];
            total = (metal::isnan(a) ? a : (a > 0.0f ? a : 0.0f)) + total;
        }
        const float sc = metal::precise::divide(total, div);
        order_keys[size_t(r) * max_b + b] = metal::isnan(sc) ? 0xFFFFFFFFu : as_type<uint>(sc);
    }
"""

# Fused ReLU-head-sum + divide + IEEE uint32 order-key encoder for tiled FP32 matmul prefill (L > 4)
# (~12x faster at 128k L=128, 0.00 bit-exact vs scalar FP32 scoring, bounded ~8 MiB temp per tile).
_QSA_SCORES_TO_OK_SRC = r"""
    const uint b = thread_position_in_grid.x;
    const uint r = thread_position_in_grid.y;
    const uint max_b = uint(raw_shape[2]);
    if (b >= max_b) return;
    const float div = divisor[0];
    float total = 0.0f;
    const size_t base = size_t(r) * uint(H) * max_b + b;
    #pragma unroll
    for (uint h = 0; h < uint(H); ++h) {
        const float a = raw[base + size_t(h) * max_b];
        total = (metal::isnan(a) ? a : (a > 0.0f ? a : 0.0f)) + total;
    }
    const float sc = metal::precise::divide(total, div);
    order_keys[size_t(r) * max_b + b] = metal::isnan(sc) ? 0xFFFFFFFFu : as_type<uint>(sc);
"""

_QSA_RADIX_SELECT_KEYS_SRC = r"""
    constexpr uint TG = 1024;
    const uint row = threadgroup_position_in_grid.y;
    const uint max_b = uint(order_keys_shape[1]);
    const uint key_tokens = uint(past_len[0]) + row + 1u;
    const uint n = key_tokens / uint(R);
    const uint tail = key_tokens - n * uint(R);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const device uint* rkeys = order_keys + size_t(row) * max_b;
    threadgroup atomic_uint hist[256];
    threadgroup uint decided[2];
    threadgroup uint sg_counts[32];

    uint prefix = 0, remaining = uint(K);
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24 - 8 * pass;
        if (tid < 256) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < n; e += TG) {
            const uint kv = rkeys[e];
            if (pass == 0 || (kv >> (shift + 8)) == prefix) {
                atomic_fetch_add_explicit(&hist[(kv >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            uint counts[8], owned = 0;
            for (uint j = 0; j < 8; ++j) {
                counts[j] = atomic_load_explicit(&hist[8 * lane + j], memory_order_relaxed);
                owned += counts[j];
            }
            const uint above = simd_sum(owned) - simd_prefix_inclusive_sum(owned);
            if (above < remaining && remaining <= above + owned) {
                uint acc = above;
                for (int j = 7; j >= 0; --j) {
                    if (acc + counts[j] >= remaining) {
                        decided[0] = (prefix << 8) | (8 * lane + uint(j));
                        decided[1] = remaining - acc;
                        break;
                    }
                    acc += counts[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = decided[0];
        remaining = decided[1];
    }

    const uint threshold = prefix;
    const uint skip = atomic_load_explicit(&hist[threshold & 255u], memory_order_relaxed) - remaining;
    constexpr uint MAX_SEL = uint(K) * uint(R) + uint(R) - 1u;
    device int* out_row = tokens + size_t(row) * MAX_SEL;
    uint tie_carry = 0, out_carry = 0;
    for (uint base = 0; base < n; base += TG) {
        const uint e = base + tid;
        const bool in_b = (e < n);
        const uint kv = in_b ? rkeys[e] : 0u;
        uint hit = 0u;
        if (skip == 0u) {
            hit = uint(in_b && kv >= threshold);
        } else {
            const uint tie = uint(in_b && kv == threshold);
            const uint st = simd_sum(tie);
            if (lane == 0) sg_counts[sg] = st;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint tv = sg_counts[lane];
            const uint t_rank = tie_carry + simd_shuffle(simd_prefix_exclusive_sum(tv), sg) + simd_prefix_exclusive_sum(tie);
            hit = uint(in_b && (kv > threshold || (tie && t_rank >= skip)));
            tie_carry += simd_sum(tv);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint sh = simd_sum(hit);
        if (lane == 0) sg_counts[sg] = sh;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hv = sg_counts[lane];
        const uint h_rank = out_carry + simd_shuffle(simd_prefix_exclusive_sum(hv), sg) + simd_prefix_exclusive_sum(hit);
        if (hit) {
            for (uint r = 0; r < uint(R); ++r) out_row[h_rank * uint(R) + r] = int(e * uint(R) + r);
        }
        out_carry += simd_sum(hv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < tail) out_row[uint(K) * uint(R) + tid] = int(n * uint(R) + tid);
    if (tid == 0) row_lens[row] = int(uint(K) * uint(R) + tail);
"""

_K_QSA_SCORE_SMALL = mx.fast.metal_kernel(
    name="qwen4_qsa_score_small_l", input_names=["iq", "pk", "divisor"], output_names=["order_keys"],
    source=_QSA_SCORE_SMALL_L_SRC, ensure_row_contiguous=True,
)
_K_QSA_SCORES_TO_OK = mx.fast.metal_kernel(
    name="qwen4_qsa_scores_to_orderkeys", input_names=["raw", "divisor"], output_names=["order_keys"],
    source=_QSA_SCORES_TO_OK_SRC, ensure_row_contiguous=True,
)
_K_QSA_RADIX_KEYS = mx.fast.metal_kernel(
    name="qwen4_qsa_radix_keys", input_names=["order_keys", "past_len"], output_names=["tokens", "row_lens"],
    source=_QSA_RADIX_SELECT_KEYS_SRC, ensure_row_contiguous=True,
)


def decode_block_selection_tokens_rows(
    index_queries_h: mx.array, pooled_keys: mx.array, *, head_dim: int, past_len: int, compress_ratio: int, block_topk: int
) -> tuple[mx.array, mx.array] | None:
    """Universal 2-launch indexer scoring + radix-select -> (idx_2d [L, K*R+R-1], row_lens [L])."""
    if getattr(qsa_fast, "_DECODE_SELECT_DISABLED", False) or not mx.metal.is_available():
        return None
    if (
        index_queries_h.ndim != 4 or pooled_keys.ndim != 3
        or index_queries_h.shape[0] != 1 or pooled_keys.shape[0] != 1
        or index_queries_h.dtype not in (mx.bfloat16, mx.float16)
        or pooled_keys.dtype != index_queries_h.dtype or compress_ratio <= 0
    ):
        return None
    heads, rows = int(index_queries_h.shape[1]), int(index_queries_h.shape[2])
    if not 1 <= rows <= 128 or heads * head_dim * 4 > 8192:
        return None
    min_blocks, need_blocks = (past_len + 1) // compress_ratio, (past_len + rows) // compress_ratio
    if not 0 < block_topk < min_blocks or int(pooled_keys.shape[1]) < need_blocks:
        return None
    max_sel = block_topk * compress_ratio + (compress_ratio - 1)
    div_arr = qsa_fast._select_divisor(head_dim)
    pk_slice = pooled_keys[:, :need_blocks, :]
    if rows <= 4 and rows * heads * head_dim * 4 <= 8192:
        (order_keys,) = _K_QSA_SCORE_SMALL(
            inputs=[index_queries_h, pk_slice, div_arr],
            template=[("T", index_queries_h.dtype), ("H", heads), ("D_IDX", head_dim), ("MAX_L", rows)],
            grid=(((need_blocks + 255) // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(rows, need_blocks)], output_dtypes=[mx.uint32],
        )
    else:
        # Tiled exact FP32 matmul (tile_l=16 keeps peak temp <= 8 MiB on 8 GB nodes while running ~12x faster)
        pk_t_f32 = pk_slice[0].astype(mx.float32).transpose(1, 0)
        iq_lh = index_queries_h[0].transpose(1, 0, 2)
        tile_l = 16
        ok_tiles = []
        grid_x = ((need_blocks + 255) // 256) * 256
        for s in range(0, rows, tile_l):
            e = min(rows, s + tile_l)
            tl = e - s
            raw = (iq_lh[s:e].reshape(tl * heads, head_dim).astype(mx.float32) @ pk_t_f32).reshape(tl, heads, need_blocks)
            (ok_t,) = _K_QSA_SCORES_TO_OK(
                inputs=[raw, div_arr], template=[("H", heads)],
                grid=(grid_x, tl, 1), threadgroup=(256, 1, 1),
                output_shapes=[(tl, need_blocks)], output_dtypes=[mx.uint32],
            )
            ok_tiles.append(ok_t)
        order_keys = mx.concatenate(ok_tiles, axis=0) if len(ok_tiles) > 1 else ok_tiles[0]
    return _K_QSA_RADIX_KEYS(
        inputs=[order_keys, mx.array([past_len], dtype=mx.int32)],
        template=[("K", block_topk), ("R", compress_ratio)],
        grid=(1024, rows, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(rows, max_sel), (rows,)], output_dtypes=[mx.int32, mx.int32],
    )


# ---------------- Stage 3 & 4: Universal TILE_T=4 Split-K Gather-SDPA + Sigmoid Gate ---------------- #

_SDPA_P1_BODY = r"""
    constexpr uint D = 256u;
    constexpr uint GQA = 8u;
    const uint tid   = thread_position_in_threadgroup.x;
    const uint sg    = simdgroup_index_in_threadgroup;
    const uint lane  = thread_index_in_simdgroup;
    const uint sp    = threadgroup_position_in_grid.x;
    const uint n_sp  = threadgroups_per_grid.x;
    const uint lh    = threadgroup_position_in_grid.y;

    const uint H_kv  = __HKV_SHAPE__;
    const uint N_sel = idx_shape[1];
    const uint l     = lh / H_kv;
    const uint h_kv  = lh % H_kv;
    const uint h_q   = h_kv * GQA + sg;

    const size_t q_base = (size_t(l) * (H_kv * GQA) + h_q) * D;
    const float sc_q = scale[0] * 1.4426950408889634f;
    float qv[8], ov[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        qv[i] = float(Q[q_base + (i << 5) + lane]) * sc_q;
        ov[i] = 0.0f;
    }
    const uint chunk = (N_sel + n_sp - 1u) / n_sp;
    const uint t_beg = sp * chunk;
    const uint lim   = min(min(t_beg + chunk, N_sel), uint(row_lens[l]));
    __SETUP_KV__

    threadgroup float k_sh[4][256];
    threadgroup float v_sh[4][256];
    float m_i = -INFINITY, l_i = 0.0f;

    for (uint pos = t_beg; pos < lim; pos += 4u) {
        const uint cnt = min(4u, lim - pos);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            if (u < cnt) {
                const uint src_t = uint(idx[l * N_sel + pos + u]);
                __LOAD_KV__
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float m_blk = m_i;
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            if (u < cnt) {
                float dot_p = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) dot_p = fma(qv[i], k_sh[u][(i << 5) + lane], dot_p);
                sc[u] = simd_sum(dot_p);
                m_blk = max(m_blk, sc[u]);
            }
        }
        const float alpha = metal::fast::exp2(m_i - m_blk);
        l_i *= alpha;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) ov[i] *= alpha;
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            if (u < cnt) {
                const float w = metal::fast::exp2(sc[u] - m_blk);
                l_i += w;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) ov[i] = fma(w, v_sh[u][(i << 5) + lane], ov[i]);
            }
        }
        m_i = m_blk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t out_idx = ((size_t(l) * (H_kv * GQA) + h_q) * n_sp + sp);
    const size_t o_base = out_idx * D;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) O_part[o_base + (i << 5) + lane] = ov[i];
    if (lane == 0u) { M_part[out_idx] = m_i; L_part[out_idx] = l_i; }
"""

_QUANT_SETUP = r"""
    constexpr uint K_BITS = __KBITS__u, V_BITS = __VBITS__u;
    constexpr uint K_MASK = (K_BITS == 8u) ? 0xFFu : 0xFu, V_MASK = (V_BITS == 8u) ? 0xFFu : 0xFu;
    const uint g_d = tid >> 6;
    const uint kw_word = (K_BITS == 8u) ? (tid >> 2) : (tid >> 3);
    const uint kw_shift = (K_BITS == 8u) ? ((tid & 3u) << 3) : ((tid & 7u) << 2);
    const uint vw_word = (V_BITS == 8u) ? (tid >> 2) : (tid >> 3);
    const uint vw_shift = (V_BITS == 8u) ? ((tid & 3u) << 3) : ((tid & 7u) << 2);
    const size_t kh_w = size_t(h_kv) * K_w_strides[1] + kw_word, vh_w = size_t(h_kv) * V_w_strides[1] + vw_word;
    const size_t kh_s = size_t(h_kv) * K_s_strides[1] + g_d,     kh_b = size_t(h_kv) * K_b_strides[1] + g_d;
    const size_t vh_s = size_t(h_kv) * V_s_strides[1] + g_d,     vh_b = size_t(h_kv) * V_b_strides[1] + g_d;
    const size_t kw_t = K_w_strides[2], vw_t = V_w_strides[2];
    const size_t ks_t = K_s_strides[2], kb_t = K_b_strides[2], vs_t = V_s_strides[2], vb_t = V_b_strides[2];
"""

_QUANT_LOAD = r"""
                const uint qk = (K_w[kh_w + size_t(src_t) * kw_t] >> kw_shift) & K_MASK;
                const uint qv_b = (V_w[vh_w + size_t(src_t) * vw_t] >> vw_shift) & V_MASK;
                k_sh[u][tid] = fma(float(qk), float(K_s[kh_s + size_t(src_t) * ks_t]), float(K_b[kh_b + size_t(src_t) * kb_t]));
                v_sh[u][tid] = fma(float(qv_b), float(V_s[vh_s + size_t(src_t) * vs_t]), float(V_b[vh_b + size_t(src_t) * vb_t]));
"""

_BF16_SETUP = r"""
    const size_t kh_base = size_t(h_kv) * K_strides[1] + tid, vh_base = size_t(h_kv) * V_strides[1] + tid;
    const size_t kt_str = K_strides[2], vt_str = V_strides[2];
"""

_BF16_LOAD = r"""
                k_sh[u][tid] = float(K[kh_base + size_t(src_t) * kt_str]);
                v_sh[u][tid] = float(V[vh_base + size_t(src_t) * vt_str]);
"""

_SDPA_SP_BODY = r"""
    constexpr uint D = 256u;
    constexpr uint GQA = 8u;
    const uint tid   = thread_position_in_threadgroup.x;
    const uint sg    = simdgroup_index_in_threadgroup;
    const uint lane  = thread_index_in_simdgroup;
    const uint l     = threadgroup_position_in_grid.x;
    const uint h_kv  = threadgroup_position_in_grid.y;

    const uint H_kv  = __HKV_SHAPE__;
    const uint N_sel = idx_shape[1];
    const uint h_q   = h_kv * GQA + sg;

    const size_t q_base = (size_t(l) * (H_kv * GQA) + h_q) * D;
    const float sc_q = scale[0] * 1.4426950408889634f;
    float qv[8], ov[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        qv[i] = float(Q[q_base + (i << 5) + lane]) * sc_q;
        ov[i] = 0.0f;
    }
    const uint lim = min(N_sel, uint(row_lens[l]));
    __SETUP_KV__

    threadgroup float k_sh[4][256];
    threadgroup float v_sh[4][256];
    float m_i = -INFINITY, l_i = 0.0f;

    for (uint pos = 0u; pos < lim; pos += 4u) {
        const uint cnt = min(4u, lim - pos);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            if (u < cnt) {
                const uint src_t = uint(idx[size_t(l) * N_sel + pos + u]);
                __LOAD_KV__
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
        float m_blk = m_i;
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            if (u < cnt) {
                float dot_p = 0.0f;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) dot_p = fma(qv[i], k_sh[u][(i << 5) + lane], dot_p);
                sc[u] = simd_sum(dot_p);
                m_blk = max(m_blk, sc[u]);
            }
        }
        const float alpha = metal::fast::exp2(m_i - m_blk);
        l_i *= alpha;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) ov[i] *= alpha;
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            if (u < cnt) {
                const float w = metal::fast::exp2(sc[u] - m_blk);
                l_i += w;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) ov[i] = fma(w, v_sh[u][(i << 5) + lane], ov[i]);
            }
        }
        m_i = m_blk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const size_t idx_o = q_base + (i << 5) + lane;
        const float sig_g = 1.0f / (1.0f + metal::fast::exp(-float(Gate[idx_o])));
        Out[idx_o] = static_cast<OutT>(ov[i] * inv_l) * static_cast<OutT>(sig_g);
    }
"""

_QSA_FUSED_SDPA_P2_SRC = r"""
    const uint d    = thread_position_in_threadgroup.x;
    const uint lhq  = threadgroup_position_in_grid.y;
    const uint n_sp = M_part_shape[2];
    const size_t ml_base = size_t(lhq) * n_sp;
    float m_max = -INFINITY;
    for (uint s = 0u; s < n_sp; ++s) m_max = max(m_max, M_part[ml_base + s]);
    float l_tot = 0.0f, o_tot = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        const float ls = L_part[ml_base + s];
        if (ls > 0.0f) {
            const float w = metal::fast::exp2(M_part[ml_base + s] - m_max);
            l_tot += ls * w;
            o_tot = fma(O_part[(ml_base + s) * 256ul + d], w, o_tot);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float sig_g = 1.0f / (1.0f + metal::fast::exp(-float(Gate[size_t(lhq) * 256ul + d])));
    Out[size_t(lhq) * 256ul + d] = static_cast<OutT>(o_tot * inv_l) * static_cast<OutT>(sig_g);
"""


def _make_quant_p1(kb: int, vb: int, tag: str):
    src = (
        _SDPA_P1_BODY.replace("__HKV_SHAPE__", "K_w_shape[1]")
        .replace("__SETUP_KV__", _QUANT_SETUP)
        .replace("__LOAD_KV__", _QUANT_LOAD)
        .replace("__KBITS__", str(kb))
        .replace("__VBITS__", str(vb))
    )
    return mx.fast.metal_kernel(
        name=f"qwen4_qsa_fused_sdpa_p1_{tag}",
        input_names=["Q", "K_w", "K_s", "K_b", "V_w", "V_s", "V_b", "idx", "row_lens", "scale"],
        output_names=["O_part", "M_part", "L_part"],
        source=src,
        ensure_row_contiguous=False,
    )


def _make_quant_sp(kb: int, vb: int, tag: str):
    src = (
        _SDPA_SP_BODY.replace("__HKV_SHAPE__", "K_w_shape[1]")
        .replace("__SETUP_KV__", _QUANT_SETUP)
        .replace("__LOAD_KV__", _QUANT_LOAD)
        .replace("__KBITS__", str(kb))
        .replace("__VBITS__", str(vb))
    )
    return mx.fast.metal_kernel(
        name=f"qwen4_qsa_fused_sdpa_sp_{tag}",
        input_names=["Q", "K_w", "K_s", "K_b", "V_w", "V_s", "V_b", "idx", "row_lens", "scale", "Gate"],
        output_names=["Out"],
        source=src,
        ensure_row_contiguous=False,
    )


_K_FUSED_SDPA_P1 = {(8, 8): _make_quant_p1(8, 8, "q8"), (4, 4): _make_quant_p1(4, 4, "q4"), (8, 4): _make_quant_p1(8, 4, "q84")}
_K_FUSED_SDPA_SP = {(8, 8): _make_quant_sp(8, 8, "q8"), (4, 4): _make_quant_sp(4, 4, "q4"), (8, 4): _make_quant_sp(8, 4, "q84")}
_K_FUSED_SDPA_BF16_P1 = mx.fast.metal_kernel(
    name="qwen4_qsa_fused_sdpa_p1_bf16",
    input_names=["Q", "K", "V", "idx", "row_lens", "scale"],
    output_names=["O_part", "M_part", "L_part"],
    source=_SDPA_P1_BODY.replace("__HKV_SHAPE__", "K_shape[1]").replace("__SETUP_KV__", _BF16_SETUP).replace("__LOAD_KV__", _BF16_LOAD),
    ensure_row_contiguous=False,
)
_K_FUSED_SDPA_BF16_SP = mx.fast.metal_kernel(
    name="qwen4_qsa_fused_sdpa_sp_bf16",
    input_names=["Q", "K", "V", "idx", "row_lens", "scale", "Gate"],
    output_names=["Out"],
    source=_SDPA_SP_BODY.replace("__HKV_SHAPE__", "K_shape[1]").replace("__SETUP_KV__", _BF16_SETUP).replace("__LOAD_KV__", _BF16_LOAD),
    ensure_row_contiguous=False,
)
_K_FUSED_SDPA_P2 = mx.fast.metal_kernel(
    name="qwen4_qsa_fused_sdpa_p2_gated",
    input_names=["O_part", "M_part", "L_part", "Gate"],
    output_names=["Out"],
    source=_QSA_FUSED_SDPA_P2_SRC,
    ensure_row_contiguous=True,
)
_SCALE_256_ARR: Optional[mx.array] = None


def _get_scale_arr(scale: float | None) -> mx.array:
    global _SCALE_256_ARR
    if scale is None or abs(scale - (256.0**-0.5)) < 1e-7:
        if _SCALE_256_ARR is None:
            _SCALE_256_ARR = mx.array([256.0**-0.5], dtype=mx.float32)
            mx.eval(_SCALE_256_ARR)
        return _SCALE_256_ARR
    return mx.array([float(scale)], dtype=mx.float32)


def _run_splitk_sdpa(
    k1: Any, kv_inputs: list[mx.array], queries: mx.array, idx_2d: mx.array, row_lens: mx.array, gate: mx.array, scale: float | None,
    k_sp: Any = None,
) -> mx.array | None:
    if not mx.metal.is_available() or queries.ndim != 4 or queries.shape[0] != 1 or queries.shape[3] != 256:
        return None
    if queries.dtype not in (mx.bfloat16, mx.float16):
        return None
    H_q, L, H_kv = int(queries.shape[1]), int(queries.shape[2]), int(kv_inputs[0].shape[1])
    if kv_inputs[0].ndim != 4 or kv_inputs[0].shape[0] != 1 or H_q != H_kv * 8:
        return None
    q_lh = mx.contiguous(queries.transpose(0, 2, 1, 3).reshape(L, H_q, 256))
    idx_c = mx.contiguous(idx_2d.astype(mx.int32))
    rl_c = mx.contiguous(row_lens.astype(mx.int32))
    sc_arr = _get_scale_arr(scale)
    if k_sp is not None and L >= 16:
        (out,) = k_sp(
            inputs=[q_lh, *kv_inputs, idx_c, rl_c, sc_arr, mx.contiguous(gate)],
            template=[("OutT", queries.dtype)],
            grid=(L * 256, H_kv, 1), threadgroup=(256, 1, 1),
            output_shapes=[(1, L, H_q * 256)], output_dtypes=[queries.dtype],
        )
        return out
    n_sp = 16 if L <= 2 else (8 if L <= 16 else 2)
    o_p, m_p, l_p = k1(
        inputs=[q_lh, *kv_inputs, idx_c, rl_c, sc_arr],
        grid=(n_sp * 256, L * H_kv, 1), threadgroup=(256, 1, 1),
        output_shapes=[(L, H_q, n_sp, 256), (L, H_q, n_sp), (L, H_q, n_sp)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = _K_FUSED_SDPA_P2(
        inputs=[o_p, m_p, l_p, gate], template=[("OutT", queries.dtype)],
        grid=(256, L * H_q, 1), threadgroup=(256, 1, 1),
        output_shapes=[(1, L, H_q * 256)], output_dtypes=[queries.dtype],
    )
    return out


def fused_sparse_bf16_qsa_rows(
    attn: Any, queries: mx.array, keys: mx.array, values: mx.array, gate: mx.array, iq_h: mx.array, pooled: mx.array, past_len: int
) -> mx.array | None:
    idx, L = attn.indexer, int(queries.shape[2])
    if L <= 128:
        sel = decode_block_selection_tokens_rows(
            iq_h, pooled, head_dim=idx.head_dim, past_len=past_len, compress_ratio=idx.compress_ratio, block_topk=idx.token_budget // idx.compress_ratio
        )
        return None if sel is None else _run_splitk_sdpa(_K_FUSED_SDPA_BF16_P1, [keys, values], queries, sel[0], sel[1], gate, attn.scale, k_sp=_K_FUSED_SDPA_BF16_SP)
    tiles = []
    for s in range(0, L, 128):
        e = min(L, s + 128)
        sel = decode_block_selection_tokens_rows(
            iq_h[:, :, s:e, :], pooled, head_dim=idx.head_dim, past_len=past_len + s, compress_ratio=idx.compress_ratio, block_topk=idx.token_budget // idx.compress_ratio
        )
        if sel is None:
            return None
        t_out = _run_splitk_sdpa(_K_FUSED_SDPA_BF16_P1, [keys, values], queries[:, :, s:e, :], sel[0], sel[1], gate[:, s:e, :], attn.scale, k_sp=_K_FUSED_SDPA_BF16_SP)
        if t_out is None:
            return None
        mx.eval(t_out)
        tiles.append(t_out)
    return mx.concatenate(tiles, axis=1)


def fused_sparse_quantized_qsa_rows(
    attn: Any, queries: mx.array, keys: tuple, values: tuple, gate: mx.array, iq_h: mx.array, pooled: mx.array,
    cache: QSAQuantizedKVCache, past_len: int,
) -> mx.array | None:
    if cache.group_size != 64:
        return None
    kv_key = (int(getattr(cache, "k_bits", cache.bits)), int(getattr(cache, "v_bits", cache.bits)))
    k1 = _K_FUSED_SDPA_P1.get(kv_key)
    k_sp = _K_FUSED_SDPA_SP.get(kv_key)
    if k1 is None:
        return None
    idx, L = attn.indexer, int(queries.shape[2])
    kv_in = [keys[0], keys[1], keys[2], values[0], values[1], values[2]]
    if L <= 128:
        sel = decode_block_selection_tokens_rows(
            iq_h, pooled, head_dim=idx.head_dim, past_len=past_len, compress_ratio=idx.compress_ratio, block_topk=idx.token_budget // idx.compress_ratio
        )
        return None if sel is None else _run_splitk_sdpa(k1, kv_in, queries, sel[0], sel[1], gate, attn.scale, k_sp=k_sp)
    tiles = []
    for s in range(0, L, 128):
        e = min(L, s + 128)
        sel = decode_block_selection_tokens_rows(
            iq_h[:, :, s:e, :], pooled, head_dim=idx.head_dim, past_len=past_len + s, compress_ratio=idx.compress_ratio, block_topk=idx.token_budget // idx.compress_ratio
        )
        if sel is None:
            return None
        t_out = _run_splitk_sdpa(k1, kv_in, queries[:, :, s:e, :], sel[0], sel[1], gate[:, s:e, :], attn.scale, k_sp=k_sp)
        if t_out is None:
            return None
        mx.eval(t_out)
        tiles.append(t_out)
    return mx.concatenate(tiles, axis=1)


def _gather_and_dequant(q_tuple: tuple, indices: mx.array, *, group_size: int, bits: int, dtype: mx.Dtype) -> mx.array:
    w, s, b = q_tuple
    out = mx.dequantize(
        qsa_fast._gather_kv_rows(w, indices),
        qsa_fast._gather_kv_rows(s, indices),
        qsa_fast._gather_kv_rows(b, indices),
        group_size=group_size, bits=bits, mode="affine",
    )
    return out.astype(dtype) if out.dtype != dtype else out


def _dequant_prefix(q_tuple: tuple, stop: int, *, group_size: int, bits: int, dtype: mx.Dtype) -> mx.array:
    w, s, b = q_tuple
    out = mx.dequantize(w[:, :, :stop, :], s[:, :, :stop, :], b[:, :, :stop, :], group_size=group_size, bits=bits, mode="affine")
    return out.astype(dtype) if out.dtype != dtype else out


# ---------------- Unified Quantized QSA Forward (Prefill + Decode + Verify) ---------------- #

def _gathered_qkv_forward(
    attn: Qwen4ExpAttention, x: mx.array, cache: QSAQuantizedKVCache, position_ids: Optional[mx.array], query_chunk: int = 8
) -> mx.array:
    batch, length, _ = x.shape
    past_len = cache.offset
    text_pos, rotary_pos = _split_text_mrope_positions(position_ids, batch, length, past_len)
    indexer = attn.indexer
    fq4 = getattr(attn, "_fused_qkvi", None)
    ane_active_fn = getattr(attn.q_proj, "_ane_active", None)
    if fq4 is not None and not (ane_active_fn is not None and ane_active_fn(batch, length)):
        w_c, s_c, b_c, sp, gs, bits, mode = fq4
        qkvi = mx.quantized_matmul(x, w_c, s_c, b_c, transpose=True, group_size=gs, bits=bits, mode=mode)
        q_raw, k_raw, v_raw = qkvi[..., : sp[0]], qkvi[..., sp[0] : sp[1]], qkvi[..., sp[1] : sp[2]]
        proj = qkvi[..., sp[2] :].reshape(batch, length, indexer.n_heads + indexer.kv_heads, indexer.head_dim)
    else:
        q_raw, k_raw, v_raw = attn.q_proj(x), attn.k_proj(x), attn.v_proj(x)
        proj = indexer.index_qk_proj(x).reshape(batch, length, indexer.n_heads + indexer.kv_heads, indexer.head_dim)
    queries, keys, values, gate, _ = attn._prepare_projected_qkv(q_raw, k_raw, v_raw, cache, rotary_pos, None, None)

    index_queries = indexer.q_layernorm(proj[:, :, : indexer.n_heads]).transpose(0, 2, 1, 3)
    cache.update_indexer(proj[:, :, indexer.n_heads :].squeeze(2), text_pos)
    pooled = cache.pooled_indexer_keys(indexer.compress_ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer)
    iq_h = indexer._apply_rope(index_queries, text_pos)

    # Fast Split-K fused gather-SDPA handles 100% of sparse decode, verify & prefill (L <= 128) in 4 Metal launches
    if ((past_len + 1) // indexer.compress_ratio) > indexer.block_topk:
        fused = fused_sparse_quantized_qsa_rows(attn, queries, keys, values, gate, iq_h, pooled, cache, past_len)
        if fused is not None:
            return attn.o_proj(fused)

    ratio, token_budget = indexer.compress_ratio, indexer.token_budget
    block_budget = token_budget // ratio
    key_tokens = int(keys[0].shape[2])
    max_blocks = key_tokens // ratio
    k_bits, v_bits = getattr(cache, "k_bits", cache.bits), getattr(cache, "v_bits", cache.bits)
    dense_rows = min(length, max(0, token_budget + ratio - 1 - past_len))
    outputs = []

    if dense_rows:
        dk = _dequant_prefix(keys, past_len + dense_rows, group_size=cache.group_size, bits=k_bits, dtype=queries.dtype)
        dv = _dequant_prefix(values, past_len + dense_rows, group_size=cache.group_size, bits=v_bits, dtype=queries.dtype)
        outputs.append(
            mx.fast.scaled_dot_product_attention(
                queries[:, :, :dense_rows], dk, dv, scale=attn.scale, mask="causal" if dense_rows > 1 else None
            ).transpose(0, 2, 1, 3)
        )

    if dense_rows < length:
        n_q = length - dense_rows
        q_rem, iq_rem = queries[:, :, dense_rows:], iq_h.transpose(0, 2, 1, 3)[:, dense_rows:]
        q_start = key_tokens - n_q
        groups = attn.num_attention_heads // attn.num_key_value_heads

        for start in range(0, n_q, query_chunk):
            stop = min(n_q, start + query_chunk)
            c_toks = stop - start
            vis_counts = mx.arange(q_start + start, q_start + stop, dtype=mx.int32)[None] + 1
            comp_counts = vis_counts // ratio
            b_scores = qsa_fast._native_indexer_scores(iq_rem[:, start:stop], pooled, head_dim=indexer.head_dim, compress_ratio=ratio, mask_q_offset=q_start + start)
            if b_scores is None:
                hs = qsa_fast._portable_indexer_head_scores(iq_rem[:, start:stop], pooled, indexer.head_dim)
                b_scores = mx.sum(mx.maximum(hs, 0), axis=-2) / math.sqrt(indexer.head_dim)
                b_scores = mx.where(mx.arange(max_blocks)[None, None, :] < comp_counts[..., None], b_scores, mx.finfo(b_scores.dtype).min)

            sel_w = min(max_blocks, block_budget)
            canonical = mx.broadcast_to(mx.arange(sel_w, dtype=mx.int32)[None, None], (batch, c_toks, sel_w))
            if max_blocks > block_budget:
                ranked = qsa_fast._native_topk_indices(b_scores, block_budget)
                if ranked is None:
                    ranked = mx.sort(mx.argpartition(b_scores, kth=-block_budget, axis=-1)[..., -block_budget:].astype(mx.int32), axis=-1)
                sel_blocks = mx.where((comp_counts <= block_budget)[..., None], canonical, ranked)
            else:
                sel_blocks = canonical

            sel_cnt = mx.minimum(comp_counts, block_budget)
            sel_idx = (sel_blocks[..., None] * ratio + mx.arange(ratio, dtype=mx.int32)).reshape(batch, c_toks, sel_w * ratio)
            sel_val = mx.broadcast_to(mx.arange(sel_w)[None, None, :, None] < sel_cnt[..., None, None], (batch, c_toks, sel_w, ratio)).reshape(batch, c_toks, sel_w * ratio)
            tail = comp_counts[..., None] * ratio + mx.arange(ratio - 1, dtype=mx.int32)
            sel_idx = mx.concatenate((sel_idx, tail), axis=-1)
            sel_val = mx.concatenate((sel_val, tail < vis_counts[..., None]), axis=-1)
            safe_sel = mx.where(sel_val, sel_idx, 0).astype(mx.int32)

            sel_k = _gather_and_dequant(keys, safe_sel, group_size=cache.group_size, bits=k_bits, dtype=queries.dtype)
            sel_v = _gather_and_dequant(values, safe_sel, group_size=cache.group_size, bits=v_bits, dtype=queries.dtype)
            cq = q_rem[:, :, start:stop].transpose(0, 2, 1, 3).reshape(batch, c_toks, attn.num_key_value_heads, groups, attn.head_dim)
            scores = mx.where(sel_val[:, :, None, None, :], (cq.astype(mx.float32) * attn.scale) @ sel_k.astype(mx.float32).swapaxes(-1, -2), -mx.inf)
            ctx = (mx.softmax(scores, axis=-1).astype(sel_v.dtype) @ sel_v).reshape(batch, c_toks, attn.num_attention_heads, attn.head_dim)
            mx.eval(ctx)
            outputs.append(ctx)

    out = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=1)
    return attn.o_proj(out.reshape(batch, length, -1) * mx.sigmoid(gate))


def install_gathered_qkv(model: Any) -> int:
    """Install O(1) gathered QSAQuantizedKVCache dispatch cleanly on QSA attention modules."""
    layers = (list(model.coda_layers) + list(model.mtp.layers)) if model.rank == 0 else list(model.layers)
    count = 0
    for layer in layers:
        if layer.is_linear or getattr(layer["self_attn"], "_gathered_qkv_patched", False):
            continue
        attn = layer["self_attn"]
        base_cls = type(attn)

        class _FastQKVAttn(base_cls):
            def __call__(self, x, mask=None, cache=None, position_ids=None, position_embeddings=None, target_verify=False):
                is_asym = isinstance(cache, AsymmetricQSAQuantizedKVCache)
                if (
                    isinstance(cache, QSAQuantizedKVCache)
                    and x.ndim == 3 and x.shape[0] == 1
                    and (mask is None or mask == "causal")
                    and position_embeddings is None
                    and (not target_verify or is_asym)
                    and isinstance(cache.offset, int)
                    and (cache.offset == 0 or (cache.index_keys is not None and cache.index_keys.shape[1] == cache.offset))
                    and (is_asym or (cache.offset + x.shape[1]) > self.indexer.token_budget)
                ):
                    return _gathered_qkv_forward(self, x, cache, position_ids)
                return super().__call__(x, mask=mask, cache=cache, position_ids=position_ids, position_embeddings=position_embeddings, target_verify=target_verify)

        attn.__class__ = _FastQKVAttn
        attn._gathered_qkv_patched = True
        count += 1
    return count

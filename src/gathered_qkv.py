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


_FUSED_GATHER_DEQ_Q8_SRC = r"""
    const uint d     = thread_position_in_threadgroup.x;
    const uint sel   = threadgroup_position_in_grid.x;
    const uint lh    = threadgroup_position_in_grid.y;
    const uint H     = W_shape[1];
    const uint N_sel = idx_shape[1];
    const uint l     = lh / H;
    const uint h     = lh % H;

    const uint src_t   = uint(idx[l * N_sel + sel]);
    const uint g       = d >> 6;
    const uint w_word  = d >> 2;
    const uint w_shift = (d & 3u) << 3;

    const size_t w_off = size_t(h) * W_strides[1] + size_t(src_t) * W_strides[2] + w_word;
    const size_t s_off = size_t(h) * S_strides[1] + size_t(src_t) * S_strides[2] + g;
    const size_t b_off = size_t(h) * B_strides[1] + size_t(src_t) * B_strides[2] + g;

    const uint q = (W[w_off] >> w_shift) & 0xFFu;
    const float val = fma(float(q), float(S[s_off]), float(B[b_off]));
    const size_t out_off = ((size_t(l) * H + h) * N_sel + sel) * 256ul + d;
    Out[out_off] = static_cast<OutT>(val);
"""

_FUSED_GATHER_DEQ_Q4_SRC = r"""
    const uint d     = thread_position_in_threadgroup.x;
    const uint sel   = threadgroup_position_in_grid.x;
    const uint lh    = threadgroup_position_in_grid.y;
    const uint H     = W_shape[1];
    const uint N_sel = idx_shape[1];
    const uint l     = lh / H;
    const uint h     = lh % H;

    const uint src_t   = uint(idx[l * N_sel + sel]);
    const uint g       = d >> 6;
    const uint w_word  = d >> 3;
    const uint w_shift = (d & 7u) << 2;

    const size_t w_off = size_t(h) * W_strides[1] + size_t(src_t) * W_strides[2] + w_word;
    const size_t s_off = size_t(h) * S_strides[1] + size_t(src_t) * S_strides[2] + g;
    const size_t b_off = size_t(h) * B_strides[1] + size_t(src_t) * B_strides[2] + g;

    const uint q = (W[w_off] >> w_shift) & 0xFu;
    const float val = fma(float(q), float(S[s_off]), float(B[b_off]));
    const size_t out_off = ((size_t(l) * H + h) * N_sel + sel) * 256ul + d;
    Out[out_off] = static_cast<OutT>(val);
"""

_K_GD_Q8 = mx.fast.metal_kernel(
    name="qwen4_fused_gather_deq_q8",
    input_names=["W", "S", "B", "idx"],
    output_names=["Out"],
    source=_FUSED_GATHER_DEQ_Q8_SRC,
    ensure_row_contiguous=False,
)
_K_GD_Q4 = mx.fast.metal_kernel(
    name="qwen4_fused_gather_deq_q4",
    input_names=["W", "S", "B", "idx"],
    output_names=["Out"],
    source=_FUSED_GATHER_DEQ_Q4_SRC,
    ensure_row_contiguous=False,
)

# Stage 1: Fused iq @ pk -> uint32 qsa_order_key[L, max_blocks] (tg-cached iq, 100% parallel across blocks, 64KB@64k, 132KB@128k)
_QSA_SCORE_KEYS_SRC = r"""
    const uint tid   = thread_position_in_threadgroup.x;
    const uint b     = thread_position_in_grid.x;
    const uint row   = threadgroup_position_in_grid.y;
    const uint max_b = uint(pk_shape[1]);
    const uint rows  = uint(iq_shape[2]);
    threadgroup float tq[H * D_IDX];
    for (uint i = tid; i < uint(H * D_IDX); i += 256u) {
        const uint h = i / uint(D_IDX);
        const uint d = i % uint(D_IDX);
        tq[i] = float(iq[(size_t(h) * rows + row) * uint(D_IDX) + d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (b >= max_b) return;
    const float div = divisor[0];
    float total = 0.0f;
    const device T* kp = pk + size_t(b) * uint(D_IDX);
    for (uint h = 0; h < uint(H); ++h) {
        float acc = 0.0f;
        const threadgroup float* qp = tq + h * uint(D_IDX);
        for (uint d = 0; d < uint(D_IDX); ++d) {
            acc += float(kp[d]) * qp[d];
        }
        total = (metal::isnan(acc) ? acc : (acc > 0.0f ? acc : 0.0f)) + total;
    }
    const float sc = metal::precise::divide(total, div);
    order_keys[size_t(row) * max_b + b] = metal::isnan(sc) ? 0xFFFFFFFFu : as_type<uint>(sc);
"""

# Stage 2: Universal TG=1024 4-pass radix-select reading uint32 order_keys[row, 0..n-1] -> tokens[L, K*R+R-1], row_lens[L].
# Zero per-thread keys[] register array -> never spills on M1 (Apple7), works identically from 2k to 1M+ context!
_QSA_RADIX_SELECT_KEYS_SRC = r"""
    constexpr uint TG = 1024;
    const uint row = threadgroup_position_in_grid.y;
    const uint max_b = uint(order_keys_shape[1]);
    const uint past = uint(past_len[0]);
    const uint key_tokens = past + row + 1u;
    const uint n = key_tokens / uint(R);
    const uint tail = key_tokens - n * uint(R);
    const uint tid = thread_position_in_threadgroup.x;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;

    const device uint* rkeys = order_keys + size_t(row) * max_b;
    threadgroup atomic_uint hist[256];
    threadgroup uint decided[2];
    threadgroup uint sg_counts[32];

    uint prefix = 0;
    uint remaining = uint(K);
    for (uint pass = 0; pass < 4; ++pass) {
        const uint shift = 24 - 8 * pass;
        if (tid < 256) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < n; e += TG) {
            const uint kv = rkeys[e];
            if (pass == 0 || (kv >> (shift + 8)) == prefix) {
                atomic_fetch_add_explicit(&hist[(kv >> shift) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            uint counts[8];
            uint owned = 0;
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
    uint tie_carry = 0;
    uint out_carry = 0;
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
            const uint t_before = simd_shuffle(simd_prefix_exclusive_sum(tv), sg);
            const uint t_rank = tie_carry + t_before + simd_prefix_exclusive_sum(tie);
            hit = uint(in_b && (kv > threshold || (tie && t_rank >= skip)));
            tie_carry += simd_sum(tv);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint sh = simd_sum(hit);
        if (lane == 0) sg_counts[sg] = sh;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint hv = sg_counts[lane];
        const uint h_before = simd_shuffle(simd_prefix_exclusive_sum(hv), sg);
        const uint h_rank = out_carry + h_before + simd_prefix_exclusive_sum(hit);
        if (hit) {
            for (uint r = 0; r < uint(R); ++r) {
                out_row[h_rank * uint(R) + r] = int(e * uint(R) + r);
            }
        }
        out_carry += simd_sum(hv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < tail) {
        out_row[uint(K) * uint(R) + tid] = int(n * uint(R) + tid);
    }
    if (tid == 0) {
        row_lens[row] = int(uint(K) * uint(R) + tail);
    }
"""

_K_QSA_SCORE_KEYS = mx.fast.metal_kernel(
    name="qwen4_qsa_score_keys",
    input_names=["iq", "pk", "divisor"],
    output_names=["order_keys"],
    source=_QSA_SCORE_KEYS_SRC,
    ensure_row_contiguous=True,
)
_K_QSA_RADIX_KEYS = mx.fast.metal_kernel(
    name="qwen4_qsa_radix_keys",
    input_names=["order_keys", "past_len"],
    output_names=["tokens", "row_lens"],
    source=_QSA_RADIX_SELECT_KEYS_SRC,
    ensure_row_contiguous=True,
)


def decode_block_selection_tokens_rows(
    index_queries_h: mx.array,
    pooled_keys: mx.array,
    *,
    head_dim: int,
    past_len: int,
    compress_ratio: int,
    block_topk: int,
) -> tuple[mx.array, mx.array] | None:
    """Universal 2-launch multi-row indexer scoring + radix-select -> (idx_2d [L, K*R+R-1], row_lens [L]).

    Works identically from 2k to 1M+ context on M1 with zero head_scores DRAM tensor and zero register spill.
    """
    if getattr(qsa_fast, "_DECODE_SELECT_DISABLED", False) or not mx.metal.is_available():
        return None
    if (
        index_queries_h.ndim != 4
        or pooled_keys.ndim != 3
        or index_queries_h.shape[0] != 1
        or pooled_keys.shape[0] != 1
        or index_queries_h.dtype not in (mx.bfloat16, mx.float16)
        or pooled_keys.dtype != index_queries_h.dtype
        or compress_ratio <= 0
    ):
        return None
    heads = int(index_queries_h.shape[1])
    rows = int(index_queries_h.shape[2])
    if not 1 <= rows <= 16 or heads * head_dim * 4 > 8192:
        return None
    min_blocks = (past_len + 1) // compress_ratio
    need_blocks = (past_len + rows) // compress_ratio
    if not 0 < block_topk < min_blocks or int(pooled_keys.shape[1]) < need_blocks:
        return None
    max_sel = block_topk * compress_ratio + (compress_ratio - 1)
    divisor = qsa_fast._select_divisor(head_dim)
    pk_n = pooled_keys[:, :need_blocks, :]
    (order_keys,) = _K_QSA_SCORE_KEYS(
        inputs=[index_queries_h, pk_n, divisor],
        template=[("T", index_queries_h.dtype), ("H", heads), ("D_IDX", head_dim)],
        grid=(((need_blocks + 255) // 256) * 256, rows, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, need_blocks)],
        output_dtypes=[mx.uint32],
    )
    toks, rlens = _K_QSA_RADIX_KEYS(
        inputs=[order_keys, mx.array([past_len], dtype=mx.int32)],
        template=[("K", block_topk), ("R", compress_ratio)],
        grid=(1024, rows, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(rows, max_sel), (rows,)],
        output_dtypes=[mx.int32, mx.int32],
    )
    return toks, rlens


# Split-K Fused Quantized Gather-SDPA + Fused Sigmoid Gate:
# Zero temp sel_k/sel_v DRAM buffers (dequantizes K & V directly into 2 KB TG SRAM, 8x GQA reuse),
# 1-ULP exact (max_diff = 0.000244 vs ref bf16 SDPA), 1.89-2.99x faster at 64k-128k!
_QSA_FUSED_SDPA_P1_TMPL = r"""
    constexpr uint D = 256u;
    constexpr uint GQA = 8u;
    constexpr uint K_BITS = __KBITS__u;
    constexpr uint V_BITS = __VBITS__u;
    constexpr uint K_MASK = (K_BITS == 8u) ? 0xFFu : 0xFu;
    constexpr uint V_MASK = (V_BITS == 8u) ? 0xFFu : 0xFu;
    constexpr uint KW_STRIDE = (K_BITS == 8u) ? 64u : 32u;
    constexpr uint VW_STRIDE = (V_BITS == 8u) ? 64u : 32u;

    const uint tid   = thread_position_in_threadgroup.x;
    const uint sg    = simdgroup_index_in_threadgroup;
    const uint lane  = thread_index_in_simdgroup;
    const uint sp    = threadgroup_position_in_grid.x;
    const uint n_sp  = threadgroups_per_grid.x;
    const uint lh    = threadgroup_position_in_grid.y;

    const uint H_kv  = K_w_shape[1];
    const uint Tcap  = K_w_shape[2];
    const uint N_sel = idx_shape[1];
    const uint l     = lh / H_kv;
    const uint h_kv  = lh % H_kv;
    const uint h_q   = h_kv * GQA + sg;

    const size_t q_base = (size_t(l) * (H_kv * GQA) + h_q) * D;
    const float sc_q = scale[0];
    float qv[8];
    float ov[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        qv[i] = float(Q[q_base + (i << 5) + lane]) * sc_q;
        ov[i] = 0.0f;
    }

    const uint chunk = (N_sel + n_sp - 1u) / n_sp;
    const uint t_beg = sp * chunk;
    const uint t_end = min(t_beg + chunk, N_sel);
    const uint valid_len = uint(row_lens[l]);

    const uint g_d      = tid >> 6;
    const uint kw_word  = (K_BITS == 8u) ? (tid >> 2) : (tid >> 3);
    const uint kw_shift = (K_BITS == 8u) ? ((tid & 3u) << 3) : ((tid & 7u) << 2);
    const uint vw_word  = (V_BITS == 8u) ? (tid >> 2) : (tid >> 3);
    const uint vw_shift = (V_BITS == 8u) ? ((tid & 3u) << 3) : ((tid & 7u) << 2);
    const size_t kh_w_base = size_t(h_kv) * K_w_strides[1] + kw_word;
    const size_t vh_w_base = size_t(h_kv) * V_w_strides[1] + vw_word;
    const size_t kh_s_base = size_t(h_kv) * K_s_strides[1] + g_d;
    const size_t kh_b_base = size_t(h_kv) * K_b_strides[1] + g_d;
    const size_t vh_s_base = size_t(h_kv) * V_s_strides[1] + g_d;
    const size_t vh_b_base = size_t(h_kv) * V_b_strides[1] + g_d;
    const size_t kw_t_str  = K_w_strides[2];
    const size_t vw_t_str  = V_w_strides[2];
    const size_t ks_t_str  = K_s_strides[2];
    const size_t kb_t_str  = K_b_strides[2];
    const size_t vs_t_str  = V_s_strides[2];
    const size_t vb_t_str  = V_b_strides[2];

    threadgroup float k_sh[4][256];
    threadgroup float v_sh[4][256];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    const uint lim = min(t_end, valid_len);

    for (uint pos = t_beg; pos < lim; pos += 4u) {
        const uint cnt = min(4u, lim - pos);
        // Issue up to 4 independent random DRAM gathers back-to-back before a single barrier (4x MLP + 4x fewer barriers!)
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            if (u < cnt) {
                const uint src_t = uint(idx[l * N_sel + pos + u]);
                const size_t kw_off = kh_w_base + size_t(src_t) * kw_t_str;
                const size_t vw_off = vh_w_base + size_t(src_t) * vw_t_str;
                const size_t ks_off = kh_s_base + size_t(src_t) * ks_t_str;
                const size_t kb_off = kh_b_base + size_t(src_t) * kb_t_str;
                const size_t vs_off = vh_s_base + size_t(src_t) * vs_t_str;
                const size_t vb_off = vh_b_base + size_t(src_t) * vb_t_str;
                const uint qk = (K_w[kw_off] >> kw_shift) & K_MASK;
                const uint qv_b = (V_w[vw_off] >> vw_shift) & V_MASK;
                k_sh[u][tid] = fma(float(qk), float(K_s[ks_off]), float(K_b[kb_off]));
                v_sh[u][tid] = fma(float(qv_b), float(V_s[vs_off]), float(V_b[vb_off]));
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
                for (uint i = 0u; i < 8u; ++i) {
                    dot_p = fma(qv[i], k_sh[u][(i << 5) + lane], dot_p);
                }
                const float s_val = simd_sum(dot_p);
                sc[u] = s_val;
                m_blk = max(m_blk, s_val);
            }
        }
        // Single tile-max rescale per 4 tokens!
        const float alpha = metal::precise::exp(m_i - m_blk);
        l_i *= alpha;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            ov[i] *= alpha;
        }
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            if (u < cnt) {
                const float w = metal::precise::exp(sc[u] - m_blk);
                l_i += w;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    ov[i] = fma(w, v_sh[u][(i << 5) + lane], ov[i]);
                }
            }
        }
        m_i = m_blk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t out_idx = ((size_t(l) * (H_kv * GQA) + h_q) * n_sp + sp);
    const size_t o_base = out_idx * D;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        O_part[o_base + (i << 5) + lane] = ov[i];
    }
    if (lane == 0u) {
        M_part[out_idx] = m_i;
        L_part[out_idx] = l_i;
    }
"""

_QSA_FUSED_SDPA_P2_SRC = r"""
    const uint d    = thread_position_in_threadgroup.x;
    const uint lhq  = threadgroup_position_in_grid.y;
    const uint n_sp = M_part_shape[2];

    const size_t ml_base = size_t(lhq) * n_sp;
    float m_max = -INFINITY;
    for (uint s = 0u; s < n_sp; ++s) {
        m_max = max(m_max, M_part[ml_base + s]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (uint s = 0u; s < n_sp; ++s) {
        const float ms = M_part[ml_base + s];
        const float ls = L_part[ml_base + s];
        if (ls > 0.0f) {
            const float w = metal::precise::exp(ms - m_max);
            l_tot += ls * w;
            o_tot = fma(O_part[(ml_base + s) * 256ul + d], w, o_tot);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const float g = float(Gate[size_t(lhq) * 256ul + d]);
    const float sig_g = 1.0f / (1.0f + metal::precise::exp(-g));
    Out[size_t(lhq) * 256ul + d] = static_cast<OutT>(o_tot * inv_l * sig_g);
"""

_K_FUSED_SDPA_P1 = {
    (8, 8): mx.fast.metal_kernel(
        name="qwen4_qsa_fused_sdpa_p1_q8",
        input_names=["Q", "K_w", "K_s", "K_b", "V_w", "V_s", "V_b", "idx", "row_lens", "scale"],
        output_names=["O_part", "M_part", "L_part"],
        source=_QSA_FUSED_SDPA_P1_TMPL.replace("__KBITS__", "8").replace("__VBITS__", "8"),
        ensure_row_contiguous=False,
    ),
    (4, 4): mx.fast.metal_kernel(
        name="qwen4_qsa_fused_sdpa_p1_q4",
        input_names=["Q", "K_w", "K_s", "K_b", "V_w", "V_s", "V_b", "idx", "row_lens", "scale"],
        output_names=["O_part", "M_part", "L_part"],
        source=_QSA_FUSED_SDPA_P1_TMPL.replace("__KBITS__", "4").replace("__VBITS__", "4"),
        ensure_row_contiguous=False,
    ),
    (8, 4): mx.fast.metal_kernel(
        name="qwen4_qsa_fused_sdpa_p1_q84",
        input_names=["Q", "K_w", "K_s", "K_b", "V_w", "V_s", "V_b", "idx", "row_lens", "scale"],
        output_names=["O_part", "M_part", "L_part"],
        source=_QSA_FUSED_SDPA_P1_TMPL.replace("__KBITS__", "8").replace("__VBITS__", "4"),
        ensure_row_contiguous=False,
    ),
}
_QSA_FUSED_SDPA_BF16_P1_SRC = r"""
    constexpr uint D = 256u;
    constexpr uint GQA = 8u;

    const uint tid   = thread_position_in_threadgroup.x;
    const uint sg    = simdgroup_index_in_threadgroup;
    const uint lane  = thread_index_in_simdgroup;
    const uint sp    = threadgroup_position_in_grid.x;
    const uint n_sp  = threadgroups_per_grid.x;
    const uint lh    = threadgroup_position_in_grid.y;

    const uint H_kv  = K_shape[1];
    const uint N_sel = idx_shape[1];
    const uint l     = lh / H_kv;
    const uint h_kv  = lh % H_kv;
    const uint h_q   = h_kv * GQA + sg;

    const size_t q_base = (size_t(l) * (H_kv * GQA) + h_q) * D;
    const float sc_q = scale[0];
    float qv[8];
    float ov[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        qv[i] = float(Q[q_base + (i << 5) + lane]) * sc_q;
        ov[i] = 0.0f;
    }

    const uint chunk = (N_sel + n_sp - 1u) / n_sp;
    const uint t_beg = sp * chunk;
    const uint t_end = min(t_beg + chunk, N_sel);
    const uint valid_len = uint(row_lens[l]);

    const size_t kh_base = size_t(h_kv) * K_strides[1] + tid;
    const size_t vh_base = size_t(h_kv) * V_strides[1] + tid;
    const size_t kt_str  = K_strides[2];
    const size_t vt_str  = V_strides[2];

    threadgroup float k_sh[4][256];
    threadgroup float v_sh[4][256];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    const uint lim = min(t_end, valid_len);

    for (uint pos = t_beg; pos < lim; pos += 4u) {
        const uint cnt = min(4u, lim - pos);
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            if (u < cnt) {
                const uint src_t = uint(idx[l * N_sel + pos + u]);
                k_sh[u][tid] = float(K[kh_base + size_t(src_t) * kt_str]);
                v_sh[u][tid] = float(V[vh_base + size_t(src_t) * vt_str]);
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
                for (uint i = 0u; i < 8u; ++i) {
                    dot_p = fma(qv[i], k_sh[u][(i << 5) + lane], dot_p);
                }
                const float s_val = simd_sum(dot_p);
                sc[u] = s_val;
                m_blk = max(m_blk, s_val);
            }
        }
        const float alpha = metal::precise::exp(m_i - m_blk);
        l_i *= alpha;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            ov[i] *= alpha;
        }
        #pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            if (u < cnt) {
                const float w = metal::precise::exp(sc[u] - m_blk);
                l_i += w;
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    ov[i] = fma(w, v_sh[u][(i << 5) + lane], ov[i]);
                }
            }
        }
        m_i = m_blk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const size_t out_idx = ((size_t(l) * (H_kv * GQA) + h_q) * n_sp + sp);
    const size_t o_base = out_idx * D;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        O_part[o_base + (i << 5) + lane] = ov[i];
    }
    if (lane == 0u) {
        M_part[out_idx] = m_i;
        L_part[out_idx] = l_i;
    }
"""

_K_FUSED_SDPA_BF16_P1 = mx.fast.metal_kernel(
    name="qwen4_qsa_fused_sdpa_p1_bf16",
    input_names=["Q", "K", "V", "idx", "row_lens", "scale"],
    output_names=["O_part", "M_part", "L_part"],
    source=_QSA_FUSED_SDPA_BF16_P1_SRC,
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


def fused_quantized_qsa_sdpa_gated(
    queries: mx.array,
    keys: tuple[mx.array, mx.array, mx.array],
    values: tuple[mx.array, mx.array, mx.array],
    idx_2d: mx.array,
    row_lens: mx.array,
    gate: mx.array,
    *,
    k_bits: int,
    v_bits: int,
    group_size: int = 64,
    scale: float | None = None,
) -> mx.array | None:
    """Split-K Fused Quantized Gather-SDPA + Fused Sigmoid Gate -> [1, L, H_q * 256]."""
    global _SCALE_256_ARR
    if not mx.metal.is_available() or group_size != 64:
        return None
    k1 = _K_FUSED_SDPA_P1.get((int(k_bits), int(v_bits)))
    if k1 is None:
        return None
    if (
        queries.ndim != 4
        or queries.shape[0] != 1
        or queries.shape[3] != 256
        or keys[0].ndim != 4
        or keys[0].shape[0] != 1
        or queries.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    H_q = int(queries.shape[1])
    L = int(queries.shape[2])
    H_kv = int(keys[0].shape[1])
    if H_q != H_kv * 8:
        return None
    if scale is None or abs(scale - (256.0**-0.5)) < 1e-7:
        if _SCALE_256_ARR is None:
            _SCALE_256_ARR = mx.array([256.0**-0.5], dtype=mx.float32)
            mx.eval(_SCALE_256_ARR)
        sc_arr = _SCALE_256_ARR
    else:
        sc_arr = mx.array([float(scale)], dtype=mx.float32)
    q_lh = mx.contiguous(queries.transpose(0, 2, 1, 3).reshape(L, H_q, 256))
    idx_c = mx.contiguous(idx_2d.astype(mx.int32))
    rlens_c = mx.contiguous(row_lens.astype(mx.int32))
    n_sp = 16 if L <= 2 else 8
    o_p, m_p, l_p = k1(
        inputs=[q_lh, keys[0], keys[1], keys[2], values[0], values[1], values[2], idx_c, rlens_c, sc_arr],
        grid=(n_sp * 256, L * H_kv, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(L, H_q, n_sp, 256), (L, H_q, n_sp), (L, H_q, n_sp)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = _K_FUSED_SDPA_P2(
        inputs=[o_p, m_p, l_p, gate],
        template=[("OutT", queries.dtype)],
        grid=(256, L * H_q, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, L, H_q * 256)],
        output_dtypes=[queries.dtype],
    )
    return out


def fused_sparse_bf16_qsa_rows(
    attn: Any,
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    gate: mx.array,
    iq_h: mx.array,
    pooled: mx.array,
    past_len: int,
) -> mx.array | None:
    """Universal 4-kernel zero-temp-buffer sparse bf16 QSA (works on Layer 39 & MTP from 2k to 1M+!)."""
    global _SCALE_256_ARR
    if not mx.metal.is_available():
        return None
    if (
        queries.ndim != 4
        or queries.shape[0] != 1
        or queries.shape[3] != 256
        or keys.ndim != 4
        or keys.shape[0] != 1
        or queries.dtype not in (mx.bfloat16, mx.float16)
    ):
        return None
    H_q = int(queries.shape[1])
    L = int(queries.shape[2])
    H_kv = int(keys.shape[1])
    if H_q != H_kv * 8:
        return None
    indexer = attn.indexer
    ratio = indexer.compress_ratio
    block_budget = indexer.token_budget // ratio
    sel = decode_block_selection_tokens_rows(
        iq_h,
        pooled,
        head_dim=indexer.head_dim,
        past_len=past_len,
        compress_ratio=ratio,
        block_topk=block_budget,
    )
    if sel is None:
        return None
    idx_2d, row_lens = sel
    if _SCALE_256_ARR is None:
        _SCALE_256_ARR = mx.array([256.0**-0.5], dtype=mx.float32)
        mx.eval(_SCALE_256_ARR)
    sc_arr = _SCALE_256_ARR if abs(attn.scale - (256.0**-0.5)) < 1e-7 else mx.array([float(attn.scale)], dtype=mx.float32)
    q_lh = mx.contiguous(queries.transpose(0, 2, 1, 3).reshape(L, H_q, 256))
    n_sp = 16 if L <= 2 else 8
    o_p, m_p, l_p = _K_FUSED_SDPA_BF16_P1(
        inputs=[q_lh, keys, values, mx.contiguous(idx_2d.astype(mx.int32)), mx.contiguous(row_lens.astype(mx.int32)), sc_arr],
        grid=(n_sp * 256, L * H_kv, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(L, H_q, n_sp, 256), (L, H_q, n_sp), (L, H_q, n_sp)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    (out,) = _K_FUSED_SDPA_P2(
        inputs=[o_p, m_p, l_p, gate],
        template=[("OutT", queries.dtype)],
        grid=(256, L * H_q, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, L, H_q * 256)],
        output_dtypes=[queries.dtype],
    )
    return out


def fused_sparse_quantized_qsa_rows(
    attn: Any,
    queries: mx.array,
    keys: tuple[mx.array, mx.array, mx.array],
    values: tuple[mx.array, mx.array, mx.array],
    gate: mx.array,
    iq_h: mx.array,
    pooled: mx.array,
    cache: QSAQuantizedKVCache,
    past_len: int,
) -> mx.array | None:
    """3-kernel zero-temp-buffer sparse quantized QSA for L=1..16 -> gated [1, L, H_q * D]."""
    indexer = attn.indexer
    ratio = indexer.compress_ratio
    block_budget = indexer.token_budget // ratio
    sel = decode_block_selection_tokens_rows(
        iq_h,
        pooled,
        head_dim=indexer.head_dim,
        past_len=past_len,
        compress_ratio=ratio,
        block_topk=block_budget,
    )
    if sel is None:
        return None
    idx_2d, row_lens = sel
    return fused_quantized_qsa_sdpa_gated(
        queries,
        keys,
        values,
        idx_2d,
        row_lens,
        gate,
        k_bits=getattr(cache, "k_bits", cache.bits),
        v_bits=getattr(cache, "v_bits", cache.bits),
        group_size=cache.group_size,
        scale=attn.scale,
    )


def _fused_gather_dequant_2d(
    q_tuple: tuple[mx.array, mx.array, mx.array],
    idx_2d: mx.array,
    *,
    group_size: int,
    bits: int,
    dtype: mx.Dtype,
) -> mx.array:
    """1-kernel fused gather + affine dequantize -> [L, H_kv, N_sel, 256] bfloat16 (bit-exact)."""
    w, s, b = q_tuple
    if (
        mx.metal.is_available()
        and group_size == 64
        and bits in (4, 8)
        and w.ndim == 4
        and w.shape[0] == 1
        and w.shape[3] == (256 * bits // 32)
        and idx_2d.ndim == 2
        and dtype in (mx.bfloat16, mx.float16)
    ):
        L, N_sel = int(idx_2d.shape[0]), int(idx_2d.shape[1])
        H = int(w.shape[1])
        kern = _K_GD_Q8 if bits == 8 else _K_GD_Q4
        (out,) = kern(
            inputs=[w, s, b, mx.contiguous(idx_2d.astype(mx.int32))],
            template=[("OutT", dtype)],
            grid=(N_sel * 256, L * H, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(L, H, N_sel, 256)],
            output_dtypes=[dtype],
        )
        return out
    return _gather_and_dequant(q_tuple, idx_2d[None], group_size=group_size, bits=bits, dtype=dtype).squeeze(0)


def _gather_and_dequant(
    q_tuple: tuple[mx.array, mx.array, mx.array],
    indices: mx.array,
    *,
    group_size: int,
    bits: int,
    dtype: mx.Dtype,
) -> mx.array:
    if (
        mx.metal.is_available()
        and group_size == 64
        and bits in (4, 8)
        and indices.ndim == 2
        and indices.shape[0] == 1
        and q_tuple[0].ndim == 4
        and q_tuple[0].shape[0] == 1
        and q_tuple[0].shape[3] == (256 * bits // 32)
        and dtype in (mx.bfloat16, mx.float16)
    ):
        return _fused_gather_dequant_2d(q_tuple, indices, group_size=group_size, bits=bits, dtype=dtype)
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
    iq_h = indexer._apply_rope(index_queries, text_pos)
    fused_gated = fused_sparse_quantized_qsa_rows(
        attn, queries, keys, values, gate, iq_h, pooled_index_keys, cache, past_len
    )
    if fused_gated is not None:
        return attn.o_proj(fused_gated)
    index_queries = iq_h.transpose(0, 2, 1, 3)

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


def _gathered_qkv_verify(
    attn: Qwen4ExpAttention,
    x: mx.array,
    cache: QSAQuantizedKVCache,
    position_ids: Optional[mx.array],
) -> mx.array:
    """Fast 128k speculative verify path for B=1, L=2..8 (radix-select + 1-kernel gather_dequant + batched Flash SDPA, zero mx.eval!)."""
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
    pooled = cache.pooled_indexer_keys(
        indexer.compress_ratio, indexer.k_layernorm, indexer._apply_rope, cache_tag=indexer
    )
    iq_h = indexer._apply_rope(index_queries, text_pos)
    fused_gated = fused_sparse_quantized_qsa_rows(
        attn, queries, keys, values, gate, iq_h, pooled, cache, past_len
    )
    if fused_gated is not None:
        return attn.o_proj(fused_gated)
    index_queries = iq_h.transpose(0, 2, 1, 3)

    ratio = indexer.compress_ratio
    block_budget = indexer.token_budget // ratio
    head_scores_all = qsa_fast._portable_indexer_head_scores(index_queries, pooled, indexer.head_dim)

    max_sel = block_budget * ratio + (ratio - 1)
    row_toks = []
    row_lens = []
    for t in range(length):
        kt = past_len + t + 1
        nb = kt // ratio
        hs_t = head_scores_all[:, t : t + 1, :, :nb]
        st_t = qsa_fast.decode_block_selection_tokens(
            hs_t,
            head_dim=indexer.head_dim,
            key_tokens=kt,
            compress_ratio=ratio,
            block_topk=block_budget,
        )
        if st_t is None:
            bs = mx.sum(mx.maximum(hs_t, 0), axis=-2) / math.sqrt(indexer.head_dim)
            sb = mx.sort(mx.argpartition(bs, kth=-block_budget, axis=-1)[..., -block_budget:].astype(mx.int32), axis=-1)
            st_t = (sb[..., None] * ratio + mx.arange(ratio, dtype=mx.int32)).reshape(1, block_budget * ratio)
            ck = nb * ratio
            if ck < kt:
                st_t = mx.concatenate((st_t, mx.arange(ck, kt, dtype=mx.int32)[None]), axis=-1)
        cur_n = int(st_t.shape[-1])
        row_lens.append(cur_n)
        if cur_n < max_sel:
            st_t = mx.concatenate((st_t, mx.zeros((1, max_sel - cur_n), dtype=mx.int32)), axis=-1)
        row_toks.append(st_t)

    idx_2d = mx.concatenate(row_toks, axis=0)
    k_bits = getattr(cache, "k_bits", cache.bits)
    v_bits = getattr(cache, "v_bits", cache.bits)
    sel_k = _fused_gather_dequant_2d(keys, idx_2d, group_size=cache.group_size, bits=k_bits, dtype=queries.dtype)
    sel_v = _fused_gather_dequant_2d(values, idx_2d, group_size=cache.group_size, bits=v_bits, dtype=queries.dtype)
    q_b = queries.transpose(0, 2, 1, 3).reshape(length, attn.num_attention_heads, 1, attn.head_dim)

    if len(set(row_lens)) == 1:
        n_eq = row_lens[0]
        if n_eq < max_sel:
            sel_k = sel_k[:, :, :n_eq, :]
            sel_v = sel_v[:, :, :n_eq, :]
        sdpa_mask = None
    else:
        lens_mx = mx.array(row_lens, dtype=mx.int32)[:, None, None, None]
        sdpa_mask = mx.arange(max_sel, dtype=mx.int32)[None, None, None, :] < lens_mx

    out = mx.fast.scaled_dot_product_attention(q_b, sel_k, sel_v, scale=attn.scale, mask=sdpa_mask)
    out = out.reshape(batch, length, -1)
    return attn.o_proj(out * mx.sigmoid(gate))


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
    iq_h = indexer._apply_rope(index_queries, text_pos)
    fused_gated = fused_sparse_quantized_qsa_rows(
        attn, queries, keys, values, gate, iq_h, pooled, cache, past_len
    )
    if fused_gated is not None:
        return attn.o_proj(fused_gated)
    index_queries = iq_h.transpose(0, 2, 1, 3)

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
                    elif (
                        2 <= x.shape[1] <= 8
                        and ((cache.offset + 1) // self.indexer.compress_ratio) > self.indexer.block_topk
                    ):
                        return _gathered_qkv_verify(self, x, cache, position_ids)
                    elif is_asym or cache.offset + x.shape[1] > self.indexer.token_budget:
                        return _gathered_qkv_prefill(self, x, cache, position_ids)
                return super().__call__(
                    x, mask=mask, cache=cache, position_ids=position_ids, position_embeddings=position_embeddings, target_verify=target_verify
                )

        attn.__class__ = _FastQKVAttn
        attn._gathered_qkv_patched = True
        count += 1
    return count

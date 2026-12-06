"""Zinc-inspired pure-Q4 fused Metal MoE kernels for Qwen4-35B-A3B on Apple Silicon (M1+).

Adapted from zolotukhin/zinc's Qwen hidden=2048 Metal shaders (`router_f32_topk_batched_shared_gate`,
`dmmv_q4k_moe_gate_up_swiglu_k2048`, `moe_weighted_acc_shared_gate_f32_qwen2048`) to MLX's native
affine 4-bit group_size=64 layout, tuned specifically for Apple7 (M1) occupancy & L1/DRAM balance:

  1. `_ZINC_ROUTER_BF16_K`: Native bf16 router [256, 2048] + shared_expert_gate [2048] + bf16-rounded
     softmax + top-8 selection + renormalization in ONE launch (zero extra FP32 weight RAM).
  2. `_ZINC_MOE_GU_R16_K`: Fused Q4 gate_proj + up_proj + SwiGLU with threadgroup `x_sh[2048]`,
     precomputed `grp_sum[32]`, `R=16` rows/simdgroup (`4` threadgroups cover M=512 -> 8x less X reload),
     and MLX 1-expert buffer views (`a[:1]`) to avoid MLX's 50 MB command-buffer flush cap.
  3. `_ZINC_MOE_DOWN_R16_K`: Fused Q4 down_proj across all 8 routed experts (`TG=(32, 8, 1)` = 1 simdgroup
     per expert, `RPS=16` rows/TG -> 128 TGs cover N=2048) + weighted accumulation + `shared_gate * shared_y`
     in ONE launch (eliminating the `[T, 8, 2048]` intermediate buffer write & read).

`shared_expert` (8-bit, gs=128) runs concurrently via `mx.compile(shared_expert)` on MLX's native 8-bit
QMV, keeping the Q4 kernels register-clean and power-of-two `TG=256`.
"""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


def _expert_view(a: mx.array) -> mx.array:
    """Return a 1-expert slice sharing `a`'s Metal buffer at offset 0.

    MLX flushes the active command buffer once bound inputs exceed 50 MB; passing the
    1-expert view while indexing `exp_id` in Metal avoids per-layer command-buffer commits.
    """
    return a[:1] if a.ndim >= 1 and a.shape[0] > 1 else a


_ZINC_ROUTER_BF16_SRC = r"""
    constexpr uint N_EXP = 256u;
    constexpr uint K = 2048u;
    constexpr uint SG_PER_TG = 16u;

    const uint tok  = threadgroup_position_in_grid.x;
    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    threadgroup float4 x_sh[512];
    threadgroup OutT logits[N_EXP];
    threadgroup float sh_part[SG_PER_TG];

    const device ushort4* X4 = reinterpret_cast<const device ushort4*>(X);
    const device ushort4* Wr4 = reinterpret_cast<const device ushort4*>(W_router);

    const ushort4 xh = X4[tok * 512u + tid];
    x_sh[tid] = float4(
        as_type<float>(uint(xh.x) << 16), as_type<float>(uint(xh.y) << 16),
        as_type<float>(uint(xh.z) << 16), as_type<float>(uint(xh.w) << 16));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Vectorized 64-bit bf16x4 router GEMV (1.79x faster on Apple7 M1, bit-exact top-8)
    for (uint rb = 0u; rb < N_EXP; rb += 32u) {
        const uint r0 = rb + sg * 2u;
        const uint r1 = r0 + 1u;
        const uint w_off0 = r0 * 512u;
        const uint w_off1 = r1 * 512u;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            const uint vi = lane + i * 32u;
            const float4 xv = x_sh[vi];
            const ushort4 wh0 = Wr4[w_off0 + vi];
            const ushort4 wh1 = Wr4[w_off1 + vi];
            const float4 w0 = float4(
                as_type<float>(uint(wh0.x) << 16), as_type<float>(uint(wh0.y) << 16),
                as_type<float>(uint(wh0.z) << 16), as_type<float>(uint(wh0.w) << 16));
            const float4 w1 = float4(
                as_type<float>(uint(wh1.x) << 16), as_type<float>(uint(wh1.y) << 16),
                as_type<float>(uint(wh1.z) << 16), as_type<float>(uint(wh1.w) << 16));
            a0 += dot(w0, xv);
            a1 += dot(w1, xv);
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        if (lane == 0u) {
            logits[r0] = static_cast<OutT>(a0);
            logits[r1] = static_cast<OutT>(a1);
        }
    }

    const uint idx4 = tid << 2;
    const float4 wsg = float4(float(W_shgate[idx4]),      float(W_shgate[idx4 + 1u]),
                              float(W_shgate[idx4 + 2u]), float(W_shgate[idx4 + 3u]));
    const float sg_sum = simd_sum(dot(wsg, x_sh[tid]));
    if (lane == 0u) sh_part[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < SG_PER_TG; ++i) tot += sh_part[i];
        const float g_rd = float(static_cast<OutT>(tot));
        const OutT e = static_cast<OutT>(1.0f + float(static_cast<OutT>(metal::precise::exp(metal::abs(g_rd)))));
        const OutT y = static_cast<OutT>(metal::precise::divide(1.0f, float(e)));
        const OutT s = g_rd < 0.0f ? y : static_cast<OutT>(1.0f - float(y));
        out_shgate[tok] = float(s);
    }

    if (sg == 0u) {
        // Exact MLX single-row block softmax (S = 256 / 128 = 2) + packed-key top-8 (1 simd_max/slot)
        float ld[2][4];
        #pragma unroll
        for (uint s = 0u; s < 2u; ++s) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                ld[s][i] = float(logits[(s * 32u + lane) * 4u + i]);
            }
        }
        float lane_max = -INFINITY;
        #pragma unroll
        for (uint s = 0u; s < 2u; ++s) {
            float m = -metal::numeric_limits<float>::max();
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) m = (m < ld[s][i]) ? ld[s][i] : m;
            m = simd_max(m);
            lane_max = (lane == s) ? m : lane_max;
        }
        const float maxval = simd_max(lane_max);
        float lane_sum = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 2u; ++s) {
            float n = 0.0f;
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const float e = metal::fast::exp(ld[s][i] - maxval);
                ld[s][i] = e;
                n += e;
            }
            n = simd_sum(n);
            lane_sum = (lane == s) ? n : lane_sum;
        }
        const float normalizer = 1.0f / simd_sum(lane_sum);

        uint key[8];
        #pragma unroll
        for (uint s = 0u; s < 2u; ++s) {
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) {
                const uint k = s * 4u + i;
                const uint expert = (s * 32u + lane) * 4u + i;
                const float val = float(static_cast<OutT>(ld[s][i] * normalizer));
                key[k] = metal::isnan(val) ? 0u : ((((as_type<uint>(val) >> 16) + 1u) << 16) | expert);
            }
        }
        uint head[3] = {0u, 0u, 0u};
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint v = key[k];
            const bool ga = v > head[0], gb = v > head[1], gc = v > head[2];
            head[2] = gb ? head[1] : (gc ? v : head[2]);
            head[1] = ga ? head[0] : (gb ? v : head[1]);
            head[0] = ga ? v : head[0];
        }
        int left = 3;
        float sel_p[8];
        uint sel_i[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint sel = simd_max(head[0]);
            if (sel != 0u && head[0] == sel) {
                head[0] = head[1];
                head[1] = head[2];
                head[2] = 0u;
                if (--left == 0) {
                    uint a = 0u, b = 0u, c = 0u;
                    #pragma unroll
                    for (uint k = 0u; k < 8u; ++k) {
                        const uint v = key[k] < sel ? key[k] : 0u;
                        const bool ga = v > a, gb = v > b, gc = v > c;
                        c = gb ? b : (gc ? v : c);
                        b = ga ? a : (gb ? v : b);
                        a = ga ? v : a;
                    }
                    head[0] = a; head[1] = b; head[2] = c;
                    left = 3;
                }
            }
            sel_p[j] = (sel == 0u) ? -INFINITY : as_type<float>(((sel >> 16) - 1u) << 16);
            sel_i[j] = (sel == 0u) ? N_EXP : (sel & 0xffffu);
        }
        if (lane == 0u) {
            float total = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) total += sel_p[j];
            const float denom = float(static_cast<OutT>(total));
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                out_inds[tok * 8u + j] = sel_i[j];
                out_scores[tok * 8u + j] = float(static_cast<OutT>(sel_p[j] / denom));
            }
        }
    }
"""
_ZINC_ROUTER_BF16_K = mx.fast.metal_kernel(
    name="qwen4_zinc_router_bf16_top8",
    input_names=["X", "W_router", "W_shgate"],
    output_names=["out_inds", "out_scores", "out_shgate"],
    source=_ZINC_ROUTER_BF16_SRC,
)


_ZINC_MOE_GU_R16_SRC = r"""
    constexpr uint K = 2048u;
    constexpr uint M = 512u;
    constexpr uint GROUPS = 32u;
    constexpr uint R = 16u;

    const uint tid  = thread_position_in_threadgroup.x;
    const uint sg   = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint ts   = threadgroup_position_in_grid.y;
    const uint tok  = ts >> 3;
    const uint exp_id = inds[ts];

    threadgroup float4 x_sh4[512];
    threadgroup float grp_sum[GROUPS];

    const uint x_base = tok * K;
    for (uint i = tid; i < 512u; i += 256u) {
        const uint b = x_base + (i << 2);
        x_sh4[i] = float4(float(X[b]), float(X[b + 1u]), float(X[b + 2u]), float(X[b + 3u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < GROUPS) {
        float4 s4 = float4(0.0f);
        const uint gb = tid * 16u;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) s4 += x_sh4[gb + i];
        grp_sum[tid] = (s4.x + s4.y) + (s4.z + s4.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint r0 = (threadgroup_position_in_grid.x * 8u + sg) * R;
    if (r0 >= M) return;

    const uint g = lane;
    const float sx = grp_sum[g];
    const uint xb4 = g * 16u;

    const device uint2* Wg2 = reinterpret_cast<const device uint2*>(Wg);
    const device uint2* Wu2 = reinterpret_cast<const device uint2*>(Wu);

    for (uint rr = 0u; rr < R; rr += 2u) {
        const uint row = r0 + rr;
        const size_t w2_off0 = (size_t(exp_id) * M + row) * 128ul + g * 4ul;
        const size_t s_off0  = (size_t(exp_id) * M + row) * GROUPS + g;
        const size_t w2_off1 = w2_off0 + 128ul;
        const size_t s_off1  = s_off0 + GROUPS;

        float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint b4 = xb4 + j * 4u;
            const float4 xa0 = x_sh4[b4 + 0u];
            const float4 xb0 = x_sh4[b4 + 1u];
            const float4 xa1 = x_sh4[b4 + 2u];
            const float4 xb1 = x_sh4[b4 + 3u];
            const uint2 pg0 = Wg2[w2_off0 + j];
            const uint2 pu0 = Wu2[w2_off0 + j];
            const uint2 pg1 = Wg2[w2_off1 + j];
            const uint2 pu1 = Wu2[w2_off1 + j];
            g0 += dot(float4(pg0.x & 0xFu, (pg0.x >> 4) & 0xFu, (pg0.x >> 8) & 0xFu, (pg0.x >> 12) & 0xFu), xa0)
                + dot(float4((pg0.x >> 16) & 0xFu, (pg0.x >> 20) & 0xFu, (pg0.x >> 24) & 0xFu, (pg0.x >> 28) & 0xFu), xb0)
                + dot(float4(pg0.y & 0xFu, (pg0.y >> 4) & 0xFu, (pg0.y >> 8) & 0xFu, (pg0.y >> 12) & 0xFu), xa1)
                + dot(float4((pg0.y >> 16) & 0xFu, (pg0.y >> 20) & 0xFu, (pg0.y >> 24) & 0xFu, (pg0.y >> 28) & 0xFu), xb1);
            u0 += dot(float4(pu0.x & 0xFu, (pu0.x >> 4) & 0xFu, (pu0.x >> 8) & 0xFu, (pu0.x >> 12) & 0xFu), xa0)
                + dot(float4((pu0.x >> 16) & 0xFu, (pu0.x >> 20) & 0xFu, (pu0.x >> 24) & 0xFu, (pu0.x >> 28) & 0xFu), xb0)
                + dot(float4(pu0.y & 0xFu, (pu0.y >> 4) & 0xFu, (pu0.y >> 8) & 0xFu, (pu0.y >> 12) & 0xFu), xa1)
                + dot(float4((pu0.y >> 16) & 0xFu, (pu0.y >> 20) & 0xFu, (pu0.y >> 24) & 0xFu, (pu0.y >> 28) & 0xFu), xb1);
            g1 += dot(float4(pg1.x & 0xFu, (pg1.x >> 4) & 0xFu, (pg1.x >> 8) & 0xFu, (pg1.x >> 12) & 0xFu), xa0)
                + dot(float4((pg1.x >> 16) & 0xFu, (pg1.x >> 20) & 0xFu, (pg1.x >> 24) & 0xFu, (pg1.x >> 28) & 0xFu), xb0)
                + dot(float4(pg1.y & 0xFu, (pg1.y >> 4) & 0xFu, (pg1.y >> 8) & 0xFu, (pg1.y >> 12) & 0xFu), xa1)
                + dot(float4((pg1.y >> 16) & 0xFu, (pg1.y >> 20) & 0xFu, (pg1.y >> 24) & 0xFu, (pg1.y >> 28) & 0xFu), xb1);
            u1 += dot(float4(pu1.x & 0xFu, (pu1.x >> 4) & 0xFu, (pu1.x >> 8) & 0xFu, (pu1.x >> 12) & 0xFu), xa0)
                + dot(float4((pu1.x >> 16) & 0xFu, (pu1.x >> 20) & 0xFu, (pu1.x >> 24) & 0xFu, (pu1.x >> 28) & 0xFu), xb0)
                + dot(float4(pu1.y & 0xFu, (pu1.y >> 4) & 0xFu, (pu1.y >> 8) & 0xFu, (pu1.y >> 12) & 0xFu), xa1)
                + dot(float4((pu1.y >> 16) & 0xFu, (pu1.y >> 20) & 0xFu, (pu1.y >> 24) & 0xFu, (pu1.y >> 28) & 0xFu), xb1);
        }
        const float gate0 = simd_sum(fma(float(Sg[s_off0]), g0, float(Bg[s_off0]) * sx));
        const float up0   = simd_sum(fma(float(Su[s_off0]), u0, float(Bu[s_off0]) * sx));
        const float gate1 = simd_sum(fma(float(Sg[s_off1]), g1, float(Bg[s_off1]) * sx));
        const float up1   = simd_sum(fma(float(Su[s_off1]), u1, float(Bu[s_off1]) * sx));

        if (lane == 0u) {
            const uint out_base = ts * M + row;
            const float gr0 = float(static_cast<OutT>(gate0));
            const float ur0 = float(static_cast<OutT>(up0));
            const float gr1 = float(static_cast<OutT>(gate1));
            const float ur1 = float(static_cast<OutT>(up1));
            Y[out_base]      = static_cast<OutT>((gr0 * (1.0f / (1.0f + metal::precise::exp(-gr0)))) * ur0);
            Y[out_base + 1u] = static_cast<OutT>((gr1 * (1.0f / (1.0f + metal::precise::exp(-gr1)))) * ur1);
        }
    }
"""
_ZINC_MOE_GU_R16_K = mx.fast.metal_kernel(
    name="qwen4_zinc_moe_q4_gu_r16",
    input_names=["X", "inds", "Wg", "Sg", "Bg", "Wu", "Su", "Bu"],
    output_names=["Y"],
    source=_ZINC_MOE_GU_R16_SRC,
)


_ZINC_MOE_DOWN_R16_SRC = r"""
    constexpr uint K = 512u;
    constexpr uint N = 2048u;
    constexpr uint GROUPS = 8u;
    constexpr uint RPS = 32u;

    const uint lane = thread_index_in_simdgroup;
    const uint slot = simdgroup_index_in_threadgroup;
    const uint row0 = threadgroup_position_in_grid.x * RPS;
    const uint tok  = threadgroup_position_in_grid.y;

    const uint exp_id = inds[tok * 8u + slot];
    const float sc_w  = scores[tok * 8u + slot];

    const uint g = lane >> 2;
    const uint x_base = (tok * 8u + slot) * K + lane * 16u;
    const float4 xv0 = float4(float(H[x_base]),       float(H[x_base + 1u]),  float(H[x_base + 2u]),  float(H[x_base + 3u]));
    const float4 xv1 = float4(float(H[x_base + 4u]),  float(H[x_base + 5u]),  float(H[x_base + 6u]),  float(H[x_base + 7u]));
    const float4 xv2 = float4(float(H[x_base + 8u]),  float(H[x_base + 9u]),  float(H[x_base + 10u]), float(H[x_base + 11u]));
    const float4 xv3 = float4(float(H[x_base + 12u]), float(H[x_base + 13u]), float(H[x_base + 14u]), float(H[x_base + 15u]));
    const float4 s4 = (xv0 + xv1) + (xv2 + xv3);
    const float sx_lane = (s4.x + s4.y) + (s4.z + s4.w);

    const device uint2* Wd2 = reinterpret_cast<const device uint2*>(Wd);
    threadgroup float part[8][RPS];

    for (uint r = 0u; r < RPS; ++r) {
        const size_t row_idx = size_t(exp_id) * N + (row0 + r);
        const uint2 p = Wd2[row_idx * 32ul + lane];
        const uint p0 = p.x;
        const uint p1 = p.y;
        const size_t s_off = row_idx * GROUPS + g;
        float acc = dot(float4(p0 & 0xFu, (p0 >> 4) & 0xFu, (p0 >> 8) & 0xFu, (p0 >> 12) & 0xFu), xv0)
                  + dot(float4((p0 >> 16) & 0xFu, (p0 >> 20) & 0xFu, (p0 >> 24) & 0xFu, (p0 >> 28) & 0xFu), xv1)
                  + dot(float4(p1 & 0xFu, (p1 >> 4) & 0xFu, (p1 >> 8) & 0xFu, (p1 >> 12) & 0xFu), xv2)
                  + dot(float4((p1 >> 16) & 0xFu, (p1 >> 20) & 0xFu, (p1 >> 24) & 0xFu, (p1 >> 28) & 0xFu), xv3);
        const float dot_r = simd_sum(fma(float(Sd[s_off]), acc, float(Bd[s_off]) * sx_lane));
        if (lane == 0u) part[slot][r] = float(static_cast<OutT>(dot_r)) * sc_w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (slot == 0u && lane < RPS) {
        float tot = (part[0][lane] + part[1][lane]) + (part[2][lane] + part[3][lane])
                  + (part[4][lane] + part[5][lane]) + (part[6][lane] + part[7][lane]);
        tot = fma(float(shgate[tok]), float(shared_y[tok * N + row0 + lane]), tot);
        Y[tok * N + row0 + lane] = static_cast<OutT>(tot);
    }
"""
_ZINC_MOE_DOWN_R16_K = mx.fast.metal_kernel(
    name="qwen4_zinc_moe_q4_down_r16",
    input_names=["H", "inds", "scores", "Wd", "Sd", "Bd", "shared_y", "shgate"],
    output_names=["Y"],
    source=_ZINC_MOE_DOWN_R16_SRC,
)


def _moe_eligible(moe_mod) -> bool:
    if not mx.metal.is_available():
        return False
    if getattr(moe_mod, "top_k", 0) != 8 or getattr(moe_mod, "num_experts", 0) != 256:
        return False
    if "gate" not in moe_mod or "switch_mlp" not in moe_mod or "shared_expert" not in moe_mod or "shared_expert_gate" not in moe_mod:
        return False
    gate = moe_mod["gate"]
    if type(gate) is not nn.Linear or tuple(gate.weight.shape) != (256, 2048):
        return False
    if gate.weight.dtype != mx.bfloat16:
        return False
    sw = moe_mod["switch_mlp"]
    gp, up, dp = sw["gate_proj"], sw["up_proj"], sw["down_proj"]
    for proj, exp_shape in ((gp, (256, 512, 256)), (up, (256, 512, 256)), (dp, (256, 2048, 64))):
        if getattr(proj, "bits", None) != 4 or getattr(proj, "group_size", None) != 64:
            return False
        if getattr(proj, "mode", "affine") != "affine":
            return False
        if tuple(proj.weight.shape) != exp_shape:
            return False
    return True


def wrap_zinc_moe(moe_mod, fallback_compiled, max_tokens: int = 16):
    """Wrap a Qwen4 MoE module with Zinc R16D16 pure-Q4 Metal kernels for decode/verify (`T <= max_tokens`)."""
    if not _moe_eligible(moe_mod):
        return None
    w_r = moe_mod["gate"].weight
    sg_m = moe_mod["shared_expert_gate"]
    w_sg = mx.contiguous(
        mx.dequantize(
            sg_m.weight,
            sg_m.scales,
            sg_m.biases,
            group_size=sg_m.group_size,
            bits=sg_m.bits,
            mode=getattr(sg_m, "mode", "affine"),
        ).astype(mx.float32)
        if hasattr(sg_m, "scales")
        else sg_m.weight.astype(mx.float32)
    )
    sw = moe_mod["switch_mlp"]
    gp, up, dp = sw["gate_proj"], sw["up_proj"], sw["down_proj"]
    wg_v, sg_v, bg_v = _expert_view(gp.weight), _expert_view(gp.scales), _expert_view(gp.biases)
    wu_v, su_v, bu_v = _expert_view(up.weight), _expert_view(up.scales), _expert_view(up.biases)
    wd_v, sd_v, bd_v = _expert_view(dp.weight), _expert_view(dp.scales), _expert_view(dp.biases)
    se_mod = moe_mod["shared_expert"]
    se_g = getattr(se_mod, "gate_proj", None)
    se_u = getattr(se_mod, "up_proj", None)
    se_d = getattr(se_mod, "down_proj", None)
    if (
        isinstance(se_g, nn.QuantizedLinear)
        and isinstance(se_u, nn.QuantizedLinear)
        and se_d is not None
        and getattr(se_g, "bias", None) is None
        and getattr(se_u, "bias", None) is None
        and se_g.bits == se_u.bits
        and se_g.group_size == se_u.group_size
        and getattr(se_g, "mode", "affine") == getattr(se_u, "mode", "affine")
    ):
        n_g = int(se_g.weight.shape[0])
        w_gu = mx.concatenate([se_g.weight, se_u.weight], axis=0)
        s_gu = mx.concatenate([se_g.scales, se_u.scales], axis=0)
        b_gu = mx.concatenate([se_g.biases, se_u.biases], axis=0) if (se_g.biases is not None and se_u.biases is not None) else None
        mx.eval(w_gu, s_gu, *([b_gu] if b_gu is not None else []))
        # Zero-copy contiguous row views keep prefill fallback working with 0 extra RAM!
        se_g.weight, se_g.scales = w_gu[:n_g], s_gu[:n_g]
        se_u.weight, se_u.scales = w_gu[n_g:], s_gu[n_g:]
        if b_gu is not None:
            se_g.biases, se_u.biases = b_gu[:n_g], b_gu[n_g:]
        se_gs, se_bits, se_mode = se_g.group_size, se_g.bits, getattr(se_g, "mode", "affine")

        @mx.compile
        def se_comp(x_in: mx.array) -> mx.array:
            gu = mx.quantized_matmul(x_in, w_gu, s_gu, b_gu, transpose=True, group_size=se_gs, bits=se_bits, mode=se_mode)
            return se_d(nn.silu(gu[..., :n_g]) * gu[..., n_g:])
    else:
        se_comp = mx.compile(se_mod)
    mx.eval(w_sg)

    def zinc_moe_call(x: mx.array) -> mx.array:
        orig_shape = x.shape
        if orig_shape[-1] != 2048 or x.dtype != w_r.dtype:
            return fallback_compiled(x)
        T = int(x.size // 2048)
        if T <= 0 or T > max_tokens:
            return fallback_compiled(x)
        xf = x.reshape(T, 2048)
        inds, scores, shgate = _ZINC_ROUTER_BF16_K(
            inputs=[xf, w_r, w_sg],
            template=[("OutT", xf.dtype)],
            grid=(T * 512, 1, 1),
            threadgroup=(512, 1, 1),
            output_shapes=[(T, 8), (T, 8), (T, 1)],
            output_dtypes=[mx.uint32, mx.float32, mx.float32],
        )
        (h_gu,) = _ZINC_MOE_GU_R16_K(
            inputs=[xf, inds, wg_v, sg_v, bg_v, wu_v, su_v, bu_v],
            template=[("OutT", xf.dtype)],
            grid=(4 * 256, T * 8, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(T, 8, 512)],
            output_dtypes=[xf.dtype],
        )
        shared_y = se_comp(xf)
        (out,) = _ZINC_MOE_DOWN_R16_K(
            inputs=[h_gu, inds, scores, wd_v, sd_v, bd_v, shared_y, shgate],
            template=[("OutT", xf.dtype)],
            grid=(64 * 32, T * 8, 1),
            threadgroup=(32, 8, 1),
            output_shapes=[(T, 2048)],
            output_dtypes=[xf.dtype],
        )
        return out.reshape(orig_shape)

    return zinc_moe_call

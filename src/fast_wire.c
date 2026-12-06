/* Native Apple Silicon (M1+) NEON SIMD + 4-Core GCD wire codecs:
 *   - wht6_g64: WHT-64 + packed symmetric 6-bit [-31..31] + fp16 scale (48 B + 2 B / 64 elems)
 *   - wht5_g64: WHT-64 + packed symmetric 5-bit [-15..15] + fp16 scale (40 B + 2 B / 64 elems)
 *   - int8_g64: Symmetric 8-bit [-127..127] + fp16 scale (64 B + 2 B / 64 elems)
 *
 * Bit-identical to protocol.py's NumPy reference (1/8 WHT scaling, round-to-nearest-even
 * float32 -> bfloat16, float16 group scales), zero heap allocations.
 *
 * Build:
 *   clang -O3 -mcpu=apple-m1 -isysroot "$(xcrun --show-sdk-path)" -shared -fPIC \
 *         -o libfast_wire.dylib fast_wire.c -lm && codesign -s - --force libfast_wire.dylib
 */
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

static inline float fp16_to_f32(uint16_t h) {
    union { uint16_t u; _Float16 f; } v = { .u = h };
    return (float)v.f;
}

static inline uint16_t f32_to_fp16(float x) {
    union { uint16_t u; _Float16 f; } v;
    v.f = (_Float16)x;
    return v.u;
}

static inline void bf16_to_f32_64(const uint16_t *src, float dst[64]) {
    for (int i = 0; i < 64; i += 4) {
        uint32x4_t u = vshll_n_u16(vld1_u16(src + i), 16);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(u));
    }
}

static inline void f32_to_bf16_64(const float src[64], uint16_t *dst) {
    const uint32x4_t c_7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t c_1    = vdupq_n_u32(1u);
    for (int i = 0; i < 64; i += 4) {
        uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(src + i));
        uint32x4_t bias = vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u, 16), c_1));
        vst1_u16(dst + i, vmovn_u32(vshrq_n_u32(vaddq_u32(u, bias), 16)));
    }
}

static inline void fwht64(float a[64]) {
    for (int i = 0; i < 64; i += 4) {
        float x0 = a[i], x1 = a[i + 1], x2 = a[i + 2], x3 = a[i + 3];
        float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
        a[i]     = a0 + a2;
        a[i + 1] = a1 + a3;
        a[i + 2] = a0 - a2;
        a[i + 3] = a1 - a3;
    }
    for (int len = 4; len < 64; len <<= 1) {
        int step = len << 1;
        for (int i = 0; i < 64; i += step) {
            for (int j = 0; j < len; j += 4) {
                float32x4_t u = vld1q_f32(a + i + j);
                float32x4_t v = vld1q_f32(a + i + j + len);
                vst1q_f32(a + i + j,       vaddq_f32(u, v));
                vst1q_f32(a + i + j + len, vsubq_f32(u, v));
            }
        }
    }
    const float32x4_t c_inv8 = vdupq_n_f32(0.125f);
    for (int i = 0; i < 64; i += 4) {
        vst1q_f32(a + i, vmulq_f32(vld1q_f32(a + i), c_inv8));
    }
}

static inline float max_abs_64(const float a[64]) {
    float32x4_t m = vabsq_f32(vld1q_f32(a));
    for (int i = 4; i < 64; i += 4) {
        m = vmaxq_f32(m, vabsq_f32(vld1q_f32(a + i)));
    }
    return vmaxvq_f32(m);
}

static inline void run_wire_chunks(size_t groups, void (^work)(size_t, size_t)) {
    /* Decode batches (512 groups) run inline on 1 P-core (~25-35us) with zero GCD wakeup jitter
     * under 4-socket TCP striping; prefill chunks (>=1024 groups) fan out across 4 P-cores. */
    if (groups < 1024) {
        work(0, groups);
        return;
    }
    const size_t jobs = 4;
    dispatch_apply(jobs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t job) {
        work(groups * job / jobs, groups * (job + 1) / jobs);
    });
}

static inline uint16_t load_u16_unaligned(const void *p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

static inline void store_u16_unaligned(void *p, uint16_t v) {
    memcpy(p, &v, sizeof(v));
}

void encode_wht5_g64(const uint16_t *in_bf16, size_t n_groups, uint8_t *out_q5, uint8_t *out_s16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            bf16_to_f32_64(in_bf16 + g * 64, buf);
            fwht64(buf);
            float sc = max_abs_64(buf) / 15.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            store_u16_unaligned(out_s16 + g * 2, f32_to_fp16(sc));
            float inv_sc = 1.0f / sc;
            uint8_t *dst = out_q5 + g * 40;
            for (int b = 0; b < 8; ++b) {
                uint64_t p = 0;
                for (int k = 0; k < 8; ++k) {
                    int qi = (int)rintf(buf[b * 8 + k] * inv_sc);
                    if (qi < -15) qi = -15;
                    else if (qi > 15) qi = 15;
                    p |= ((uint64_t)(qi + 15)) << (5 * k);
                }
                uint8_t *d = dst + b * 5;
                d[0] = (uint8_t)(p & 0xFFu);
                d[1] = (uint8_t)((p >> 8) & 0xFFu);
                d[2] = (uint8_t)((p >> 16) & 0xFFu);
                d[3] = (uint8_t)((p >> 24) & 0xFFu);
                d[4] = (uint8_t)((p >> 32) & 0xFFu);
            }
        }
    });
}

void decode_wht5_g64(const uint8_t *in_q5, const uint8_t *in_s16, size_t n_groups, uint16_t *out_bf16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            float sc = fp16_to_f32(load_u16_unaligned(in_s16 + g * 2));
            const uint8_t *src = in_q5 + g * 40;
            for (int b = 0; b < 8; ++b) {
                const uint8_t *s = src + b * 5;
                uint64_t p = (uint64_t)s[0] | ((uint64_t)s[1] << 8) | ((uint64_t)s[2] << 16)
                           | ((uint64_t)s[3] << 24) | ((uint64_t)s[4] << 32);
                for (int k = 0; k < 8; ++k) {
                    int qi = (int)((p >> (5 * k)) & 0x1Fu) - 15;
                    buf[b * 8 + k] = (float)qi * sc;
                }
            }
            fwht64(buf);
            f32_to_bf16_64(buf, out_bf16 + g * 64);
        }
    });
}

void encode_wht6_g64(const uint16_t *in_bf16, size_t n_groups, uint8_t *out_q6, uint8_t *out_s16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            bf16_to_f32_64(in_bf16 + g * 64, buf);
            fwht64(buf);
            float sc = max_abs_64(buf) / 31.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            store_u16_unaligned(out_s16 + g * 2, f32_to_fp16(sc));
            float inv_sc = 1.0f / sc;
            uint8_t *dst = out_q6 + g * 48;
            for (int b = 0; b < 16; ++b) {
                uint32_t q[4];
                for (int k = 0; k < 4; ++k) {
                    int qi = (int)rintf(buf[b * 4 + k] * inv_sc);
                    if (qi < -31) qi = -31;
                    else if (qi > 31) qi = 31;
                    q[k] = (uint32_t)(qi + 31);
                }
                uint8_t *d = dst + b * 3;
                d[0] = (uint8_t)(q[0] | ((q[1] & 0x3u) << 6));
                d[1] = (uint8_t)((q[1] >> 2) | ((q[2] & 0xFu) << 4));
                d[2] = (uint8_t)((q[2] >> 4) | (q[3] << 2));
            }
        }
    });
}

void decode_wht6_g64(const uint8_t *in_q6, const uint8_t *in_s16, size_t n_groups, uint16_t *out_bf16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            float sc = fp16_to_f32(load_u16_unaligned(in_s16 + g * 2));
            const uint8_t *src = in_q6 + g * 48;
            for (int b = 0; b < 16; ++b) {
                const uint8_t *s = src + b * 3;
                int q0 = (int)(s[0] & 0x3Fu) - 31;
                int q1 = (int)(((s[0] >> 6) | ((s[1] & 0xFu) << 2)) & 0x3Fu) - 31;
                int q2 = (int)(((s[1] >> 4) | ((s[2] & 0x3u) << 4)) & 0x3Fu) - 31;
                int q3 = (int)((s[2] >> 2) & 0x3Fu) - 31;
                buf[b * 4 + 0] = (float)q0 * sc;
                buf[b * 4 + 1] = (float)q1 * sc;
                buf[b * 4 + 2] = (float)q2 * sc;
                buf[b * 4 + 3] = (float)q3 * sc;
            }
            fwht64(buf);
            f32_to_bf16_64(buf, out_bf16 + g * 64);
        }
    });
}

void encode_int8_g64(const uint16_t *in_bf16, size_t n_groups, int8_t *out_q8, uint8_t *out_s16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            bf16_to_f32_64(in_bf16 + g * 64, buf);
            float sc = max_abs_64(buf) / 127.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            store_u16_unaligned(out_s16 + g * 2, f32_to_fp16(sc));
            float inv_sc = 1.0f / sc;
            int8_t *dst = out_q8 + g * 64;
            for (int i = 0; i < 64; ++i) {
                int qi = (int)rintf(buf[i] * inv_sc);
                if (qi < -127) qi = -127;
                else if (qi > 127) qi = 127;
                dst[i] = (int8_t)qi;
            }
        }
    });
}

void decode_int8_g64(const int8_t *in_q8, const uint8_t *in_s16, size_t n_groups, uint16_t *out_bf16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            float32x4_t vsc = vdupq_n_f32(fp16_to_f32(load_u16_unaligned(in_s16 + g * 2)));
            const int8_t *src = in_q8 + g * 64;
            for (int i = 0; i < 64; i += 8) {
                int16x8_t v16 = vmovl_s8(vld1_s8(src + i));
                vst1q_f32(buf + i,     vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v16))), vsc));
                vst1q_f32(buf + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v16))), vsc));
            }
            f32_to_bf16_64(buf, out_bf16 + g * 64);
        }
    });
}


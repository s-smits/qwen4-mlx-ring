/* Native Apple Silicon (M1+) NEON SIMD + 4-Core GCD Fast Walsh-Hadamard-64
 * and fused wht5 / wht6 / wht8 / int6 / int8 quantize, bit-pack, unpack & dequantize.
 *
 * Bit-identical to protocol.py's NumPy WHT-64 reference (1/8 scaling,
 * round-to-nearest-even float32 -> bfloat16, float16 group scales),
 * running in ~24-35 us per 32 KiB activation tensor with zero allocations.
 *
 * Build: xcrun clang -O3 -mcpu=apple-m1 -shared -fPIC -o libfast_wire.dylib fast_wire.c -lm
 */
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

static inline float bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)h) << 16;
    return v.f;
}

static inline uint16_t f32_to_bf16(float x) {
    union { uint32_t u; float f; } v;
    v.f = x;
    uint32_t bias = 0x7FFFu + ((v.u >> 16) & 1u);
    return (uint16_t)((v.u + bias) >> 16);
}

static inline float fp16_to_f32(uint16_t h) {
    union { uint16_t u; _Float16 f; } v;
    v.u = h;
    return (float)v.f;
}

static inline uint16_t f32_to_fp16(float x) {
    union { uint16_t u; _Float16 f; } v;
    v.f = (_Float16)x;
    return v.u;
}

/* Vectorized bf16[64] -> float32[64] using NEON shifts */
static inline void bf16_to_f32_64(const uint16_t *src, float dst[64]) {
    for (int i = 0; i < 64; i += 4) {
        uint16x4_t h = vld1_u16(src + i);
        uint32x4_t u = vshll_n_u16(h, 16);
        vst1q_f32(dst + i, vreinterpretq_f32_u32(u));
    }
}

/* Vectorized round-to-nearest-even float32[64] -> bf16[64] using NEON */
static inline void f32_to_bf16_64(const float src[64], uint16_t *dst) {
    const uint32x4_t c_7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t c_1    = vdupq_n_u32(1u);
    for (int i = 0; i < 64; i += 4) {
        uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(src + i));
        uint32x4_t bias = vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u, 16), c_1));
        uint32x4_t r = vshrq_n_u32(vaddq_u32(u, bias), 16);
        vst1_u16(dst + i, vmovn_u32(r));
    }
}

/* NEON-vectorized 6-stage in-place Fast Walsh-Hadamard Transform of length 64, scaled by 1/8. */
static inline void fwht64(float a[64]) {
    /* Stages 1 & 2 (len=1, len=2) within each 4-lane NEON vector */
    for (int i = 0; i < 64; i += 4) {
        float x0 = a[i], x1 = a[i + 1], x2 = a[i + 2], x3 = a[i + 3];
        float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
        a[i]     = a0 + a2;
        a[i + 1] = a1 + a3;
        a[i + 2] = a0 - a2;
        a[i + 3] = a1 - a3;
    }
    /* Stages 3..6 (len=4, 8, 16, 32) fully vectorized in float32x4_t */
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
    /* Decode batches (512 groups) run in ~45us on 1 P-core with zero GCD wakeup jitter under CONNS=4;
     * prefill chunks (>=1024 groups) fan out across 4 P-cores via GCD. */
    if (groups < 1024) {
        work(0, groups);
        return;
    }
    const size_t jobs = 4;
    dispatch_apply(jobs, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t job) {
        work(groups * job / jobs, groups * (job + 1) / jobs);
    });
}

/* Encode bf16 [n_groups * 64] -> packed 5-bit WHT64 [n_groups * 40 B] + fp16 scales [n_groups]. */
void encode_wht5_g64(const uint16_t *in_bf16, size_t n_groups, uint8_t *out_q5, uint16_t *out_s16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            bf16_to_f32_64(in_bf16 + g * 64, buf);
            fwht64(buf);
            float sc = max_abs_64(buf) / 15.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            out_s16[g] = f32_to_fp16(sc);
            float inv_sc = 1.0f / sc;
            uint8_t *dst = out_q5 + g * 40;
            for (int b = 0; b < 8; ++b) {
                uint64_t p = 0;
                for (int k = 0; k < 8; ++k) {
                    int qi = (int)rintf(buf[b * 8 + k] * inv_sc);
                    if (qi < -15) qi = -15;
                    if (qi > 15) qi = 15;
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

/* Decode packed 5-bit WHT64 [n_groups * 40 B] + fp16 scales -> bf16 [n_groups * 64]. */
void decode_wht5_g64(const uint8_t *in_q5, const uint16_t *in_s16, size_t n_groups, uint16_t *out_bf16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            float sc = fp16_to_f32(in_s16[g]);
            const uint8_t *src = in_q5 + g * 40;
            for (int b = 0; b < 8; ++b) {
                const uint8_t *s = src + b * 5;
                uint64_t p = (uint64_t)s[0]
                           | ((uint64_t)s[1] << 8)
                           | ((uint64_t)s[2] << 16)
                           | ((uint64_t)s[3] << 24)
                           | ((uint64_t)s[4] << 32);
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

/* Encode bf16 [n_groups * 64] -> packed 6-bit WHT64 [n_groups * 48 B] + fp16 scales [n_groups]. */
void encode_wht6_g64(const uint16_t *in_bf16, size_t n_groups, uint8_t *out_q6, uint16_t *out_s16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            bf16_to_f32_64(in_bf16 + g * 64, buf);
            fwht64(buf);
            float sc = max_abs_64(buf) / 31.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            out_s16[g] = f32_to_fp16(sc);
            uint8_t *dst = out_q6 + g * 48;
            for (int b = 0; b < 16; ++b) {
                uint32_t p = 0;
                for (int k = 0; k < 4; ++k) {
                    int qi = (int)rintf(buf[b * 4 + k] / sc);
                    if (qi < -31) qi = -31;
                    if (qi > 31) qi = 31;
                    p |= ((uint32_t)(qi + 31)) << (6 * k);
                }
                uint8_t *d = dst + b * 3;
                d[0] = (uint8_t)(p & 0xFFu);
                d[1] = (uint8_t)((p >> 8) & 0xFFu);
                d[2] = (uint8_t)((p >> 16) & 0xFFu);
            }
        }
    });
}

/* Decode packed 6-bit WHT64 [n_groups * 48 B] + fp16 scales -> bf16 [n_groups * 64]. */
void decode_wht6_g64(const uint8_t *in_q6, const uint16_t *in_s16, size_t n_groups, uint16_t *out_bf16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            float sc = fp16_to_f32(in_s16[g]);
            const uint8_t *src = in_q6 + g * 48;
            for (int b = 0; b < 16; ++b) {
                const uint8_t *s = src + b * 3;
                uint32_t p = (uint32_t)s[0] | ((uint32_t)s[1] << 8) | ((uint32_t)s[2] << 16);
                for (int k = 0; k < 4; ++k) {
                    int qi = (int)((p >> (6 * k)) & 0x3Fu) - 31;
                    buf[b * 4 + k] = (float)qi * sc;
                }
            }
            fwht64(buf);
            f32_to_bf16_64(buf, out_bf16 + g * 64);
        }
    });
}

/* Encode bf16 [n_groups * 64] -> packed UN-ROTATED 6-bit g64 [n_groups * 48 B] + fp16 scales [n_groups]. */
void encode_int6_g64(const uint16_t *in_bf16, size_t n_groups, uint8_t *out_q6, uint16_t *out_s16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            bf16_to_f32_64(in_bf16 + g * 64, buf);
            float sc = max_abs_64(buf) / 31.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            out_s16[g] = f32_to_fp16(sc);
            uint8_t *dst = out_q6 + g * 48;
            for (int b = 0; b < 16; ++b) {
                uint32_t p = 0;
                for (int k = 0; k < 4; ++k) {
                    int qi = (int)rintf(buf[b * 4 + k] / sc);
                    if (qi < -31) qi = -31;
                    if (qi > 31) qi = 31;
                    p |= ((uint32_t)(qi + 31)) << (6 * k);
                }
                uint8_t *d = dst + b * 3;
                d[0] = (uint8_t)(p & 0xFFu);
                d[1] = (uint8_t)((p >> 8) & 0xFFu);
                d[2] = (uint8_t)((p >> 16) & 0xFFu);
            }
        }
    });
}

/* Decode packed UN-ROTATED 6-bit g64 [n_groups * 48 B] + fp16 scales -> bf16 [n_groups * 64]. */
void decode_int6_g64(const uint8_t *in_q6, const uint16_t *in_s16, size_t n_groups, uint16_t *out_bf16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            float sc = fp16_to_f32(in_s16[g]);
            const uint8_t *src = in_q6 + g * 48;
            for (int b = 0; b < 16; ++b) {
                const uint8_t *s = src + b * 3;
                uint32_t p = (uint32_t)s[0] | ((uint32_t)s[1] << 8) | ((uint32_t)s[2] << 16);
                for (int k = 0; k < 4; ++k) {
                    int qi = (int)((p >> (6 * k)) & 0x3Fu) - 31;
                    buf[b * 4 + k] = (float)qi * sc;
                }
            }
            f32_to_bf16_64(buf, out_bf16 + g * 64);
        }
    });
}

/* Encode bf16 [n_groups * 64] -> int8 WHT64 [n_groups * 64 B] + fp16 scales [n_groups]. */
void encode_wht8_g64(const uint16_t *in_bf16, size_t n_groups, int8_t *out_q8, uint16_t *out_s16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            bf16_to_f32_64(in_bf16 + g * 64, buf);
            fwht64(buf);
            float sc = max_abs_64(buf) / 127.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            out_s16[g] = f32_to_fp16(sc);
            float inv_sc = 1.0f / sc;
            int8_t *dst = out_q8 + g * 64;
            for (int i = 0; i < 64; ++i) {
                int qi = (int)rintf(buf[i] * inv_sc);
                if (qi < -127) qi = -127;
                if (qi > 127) qi = 127;
                dst[i] = (int8_t)qi;
            }
        }
    });
}

/* Decode int8 WHT64 [n_groups * 64 B] + fp16 scales -> bf16 [n_groups * 64]. */
void decode_wht8_g64(const int8_t *in_q8, const uint16_t *in_s16, size_t n_groups, uint16_t *out_bf16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            float sc = fp16_to_f32(in_s16[g]);
            const int8_t *src = in_q8 + g * 64;
            for (int i = 0; i < 64; ++i) buf[i] = (float)src[i] * sc;
            fwht64(buf);
            f32_to_bf16_64(buf, out_bf16 + g * 64);
        }
    });
}

/* Encode bf16 [n_groups * 64] -> int8 g64 [n_groups * 64 B] + fp16 scales [n_groups] (4-core GCD + NEON). */
void encode_int8_g64(const uint16_t *in_bf16, size_t n_groups, int8_t *out_q8, uint16_t *out_s16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            bf16_to_f32_64(in_bf16 + g * 64, buf);
            float sc = max_abs_64(buf) / 127.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            out_s16[g] = f32_to_fp16(sc);
            float inv_sc = 1.0f / sc;
            int8_t *dst = out_q8 + g * 64;
            for (int i = 0; i < 64; ++i) {
                int qi = (int)rintf(buf[i] * inv_sc);
                if (qi < -127) qi = -127;
                if (qi > 127) qi = 127;
                dst[i] = (int8_t)qi;
            }
        }
    });
}

/* Decode int8 g64 [n_groups * 64 B] + fp16 scales -> bf16 [n_groups * 64] (4-core GCD + NEON). */
void decode_int8_g64(const int8_t *in_q8, const uint16_t *in_s16, size_t n_groups, uint16_t *out_bf16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[64];
        for (size_t g = begin; g < end; ++g) {
            float sc = fp16_to_f32(in_s16[g]);
            const int8_t *src = in_q8 + g * 64;
            for (int i = 0; i < 64; ++i) buf[i] = (float)src[i] * sc;
            f32_to_bf16_64(buf, out_bf16 + g * 64);
        }
    });
}

/* 100% in-register 8-vector ARM64 NEON orthonormal FWHT-32 (1/sqrt(32), zero stack spills). */
static inline void fwht32_regs(float32x4_t v[8]) {
    /* Stage 1 (stride 1) via vtrn1q/vtrn2q pairs */
    for (int p = 0; p < 8; p += 2) {
        float32x4_t t0 = vtrn1q_f32(v[p], v[p + 1]);
        float32x4_t t1 = vtrn2q_f32(v[p], v[p + 1]);
        float32x4_t s = vaddq_f32(t0, t1);
        float32x4_t d = vsubq_f32(t0, t1);
        v[p]     = vtrn1q_f32(s, d);
        v[p + 1] = vtrn2q_f32(s, d);
    }
    /* Stage 2 (stride 2) via low/high half combine */
    for (int p = 0; p < 8; p += 2) {
        float32x4_t lo = vcombine_f32(vget_low_f32(v[p]), vget_low_f32(v[p + 1]));
        float32x4_t hi = vcombine_f32(vget_high_f32(v[p]), vget_high_f32(v[p + 1]));
        float32x4_t s = vaddq_f32(lo, hi);
        float32x4_t d = vsubq_f32(lo, hi);
        v[p]     = vcombine_f32(vget_low_f32(s), vget_low_f32(d));
        v[p + 1] = vcombine_f32(vget_high_f32(s), vget_high_f32(d));
    }
    /* Stage 3 (stride 4) */
    for (int i = 0; i < 8; i += 2) {
        float32x4_t a = v[i], b = v[i + 1];
        v[i] = vaddq_f32(a, b);
        v[i + 1] = vsubq_f32(a, b);
    }
    /* Stage 4 (stride 8) */
    for (int i = 0; i < 8; i += 4) {
        for (int j = 0; j < 2; ++j) {
            float32x4_t a = v[i + j], b = v[i + j + 2];
            v[i + j] = vaddq_f32(a, b);
            v[i + j + 2] = vsubq_f32(a, b);
        }
    }
    /* Stage 5 (stride 16) + 1/sqrt(32) scaling */
    const float32x4_t c_inv = vdupq_n_f32(0.1767766952966369f);
    for (int j = 0; j < 4; ++j) {
        float32x4_t a = v[j], b = v[j + 4];
        v[j]     = vmulq_f32(vaddq_f32(a, b), c_inv);
        v[j + 4] = vmulq_f32(vsubq_f32(a, b), c_inv);
    }
}

static inline void bf16_to_regs32(const uint16_t *src, float32x4_t v[8]) {
    for (int i = 0; i < 8; ++i) {
        v[i] = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(src + i * 4), 16));
    }
}

static inline void regs32_to_bf16(const float32x4_t v[8], uint16_t *dst) {
    const uint32x4_t c_7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t c_1    = vdupq_n_u32(1u);
    for (int i = 0; i < 8; ++i) {
        uint32x4_t u = vreinterpretq_u32_f32(v[i]);
        uint32x4_t bias = vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u, 16), c_1));
        vst1_u16(dst + i * 4, vmovn_u32(vshrq_n_u32(vaddq_u32(u, bias), 16)));
    }
}

/* Encode bf16 [n_groups * 32] -> packed 5-bit WHT32 [n_groups * 20 B] + fp16 scales [n_groups]. */
void encode_wht32_5_g32(const uint16_t *in_bf16, size_t n_groups, uint8_t *out_q5, uint16_t *out_s16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[32];
        for (size_t g = begin; g < end; ++g) {
            float32x4_t v[8];
            bf16_to_regs32(in_bf16 + g * 32, v);
            fwht32_regs(v);
            float32x4_t m = vmaxq_f32(vmaxq_f32(vabsq_f32(v[0]), vabsq_f32(v[1])),
                                      vmaxq_f32(vabsq_f32(v[2]), vabsq_f32(v[3])));
            float32x4_t m2 = vmaxq_f32(vmaxq_f32(vabsq_f32(v[4]), vabsq_f32(v[5])),
                                       vmaxq_f32(vabsq_f32(v[6]), vabsq_f32(v[7])));
            float sc = vmaxvq_f32(vmaxq_f32(m, m2)) / 15.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            out_s16[g] = f32_to_fp16(sc);
            const float32x4_t inv_sc = vdupq_n_f32(1.0f / sc);
            for (int i = 0; i < 8; ++i) vst1q_f32(buf + i * 4, vrndnq_f32(vmulq_f32(v[i], inv_sc)));
            uint8_t *dst = out_q5 + g * 20;
            for (int b = 0; b < 4; ++b) {
                uint64_t p = 0;
                for (int k = 0; k < 8; ++k) {
                    int qi = (int)buf[b * 8 + k];
                    if (qi < -15) qi = -15;
                    if (qi > 15) qi = 15;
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

/* Decode packed 5-bit WHT32 [n_groups * 20 B] + fp16 scales -> bf16 [n_groups * 32]. */
void decode_wht32_5_g32(const uint8_t *in_q5, const uint16_t *in_s16, size_t n_groups, uint16_t *out_bf16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[32];
        for (size_t g = begin; g < end; ++g) {
            float sc = fp16_to_f32(in_s16[g]);
            const uint8_t *src = in_q5 + g * 20;
            for (int b = 0; b < 4; ++b) {
                const uint8_t *s = src + b * 5;
                uint64_t p = (uint64_t)s[0] | ((uint64_t)s[1] << 8) | ((uint64_t)s[2] << 16)
                           | ((uint64_t)s[3] << 24) | ((uint64_t)s[4] << 32);
                for (int k = 0; k < 8; ++k) {
                    int qi = (int)((p >> (5 * k)) & 0x1Fu) - 15;
                    buf[b * 8 + k] = (float)qi * sc;
                }
            }
            float32x4_t v[8];
            for (int i = 0; i < 8; ++i) v[i] = vld1q_f32(buf + i * 4);
            fwht32_regs(v);
            regs32_to_bf16(v, out_bf16 + g * 32);
        }
    });
}

/* Encode bf16 [n_groups * 32] -> packed 4-bit affine WHT32 [n_groups * 16 B] + fp16 (scale, min) [n_groups * 2]. */
void encode_wht32_4a_g32(const uint16_t *in_bf16, size_t n_groups, uint8_t *out_q4, uint16_t *out_sm16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        int32_t qbuf[32];
        const float32x4_t c_zero = vdupq_n_f32(0.0f);
        const float32x4_t c_15   = vdupq_n_f32(15.0f);
        for (size_t g = begin; g < end; ++g) {
            float32x4_t v[8];
            bf16_to_regs32(in_bf16 + g * 32, v);
            fwht32_regs(v);
            float32x4_t lo0 = vminq_f32(vminq_f32(v[0], v[1]), vminq_f32(v[2], v[3]));
            float32x4_t lo1 = vminq_f32(vminq_f32(v[4], v[5]), vminq_f32(v[6], v[7]));
            float32x4_t hi0 = vmaxq_f32(vmaxq_f32(v[0], v[1]), vmaxq_f32(v[2], v[3]));
            float32x4_t hi1 = vmaxq_f32(vmaxq_f32(v[4], v[5]), vmaxq_f32(v[6], v[7]));
            float mn = vminvq_f32(vminq_f32(lo0, lo1));
            float mx = vmaxvq_f32(vmaxq_f32(hi0, hi1));
            float sc = (mx - mn) / 15.0f;
            if (sc < 1e-8f) sc = 1e-8f;
            out_sm16[g * 2]     = f32_to_fp16(sc);
            out_sm16[g * 2 + 1] = f32_to_fp16(mn);
            const float32x4_t v_mn = vdupq_n_f32(mn);
            const float32x4_t v_inv = vdupq_n_f32(1.0f / sc);
            for (int i = 0; i < 8; ++i) {
                float32x4_t qf = vrndnq_f32(vmulq_f32(vsubq_f32(v[i], v_mn), v_inv));
                qf = vminq_f32(vmaxq_f32(qf, c_zero), c_15);
                vst1q_s32(qbuf + i * 4, vcvtq_s32_f32(qf));
            }
            uint8_t *dst = out_q4 + g * 16;
            for (int i = 0; i < 16; ++i) {
                dst[i] = (uint8_t)((qbuf[i * 2] & 0xF) | ((qbuf[i * 2 + 1] & 0xF) << 4));
            }
        }
    });
}

/* Decode packed 4-bit affine WHT32 [n_groups * 16 B] + fp16 (scale, min) -> bf16 [n_groups * 32]. */
void decode_wht32_4a_g32(const uint8_t *in_q4, const uint16_t *in_sm16, size_t n_groups, uint16_t *out_bf16) {
    run_wire_chunks(n_groups, ^(size_t begin, size_t end) {
        float buf[32];
        for (size_t g = begin; g < end; ++g) {
            float sc = fp16_to_f32(in_sm16[g * 2]);
            float mn = fp16_to_f32(in_sm16[g * 2 + 1]);
            const uint8_t *src = in_q4 + g * 16;
            for (int i = 0; i < 16; ++i) {
                uint8_t b = src[i];
                buf[i * 2]     = (float)(b & 0xFu) * sc + mn;
                buf[i * 2 + 1] = (float)(b >> 4) * sc + mn;
            }
            float32x4_t v[8];
            for (int i = 0; i < 8; ++i) v[i] = vld1q_f32(buf + i * 4);
            fwht32_regs(v);
            regs32_to_bf16(v, out_bf16 + g * 32);
        }
    });
}

/* Dynamic water-filled 4-stream mHC WHT-64 codec:
 * Assigns sorted bit-widths target_bits[0..3] (highest energy stream gets target_bits[0], etc.)
 * across the 4 Hyper-Connection streams (shape [n_tokens, 4, 2048]) using WHT-64 g64.
 * Writes out_stream_bits[4] (actual bits for stream 0..3), packed quantized data, and fp16 scales.
 */
static inline void encode_one_wht64_group(const uint16_t *src64, int bits, uint8_t *dst_q, uint16_t *dst_s16) {
    float buf[64];
    bf16_to_f32_64(src64, buf);
    fwht64(buf);
    const int qmax = (1 << (bits - 1)) - 1;
    float sc = max_abs_64(buf) / (float)qmax;
    if (sc < 1e-8f) sc = 1e-8f;
    *dst_s16 = f32_to_fp16(sc);
    float inv_sc = 1.0f / sc;
    if (bits == 6) {
        for (int b = 0; b < 16; ++b) {
            uint32_t p = 0;
            for (int k = 0; k < 4; ++k) {
                int qi = (int)rintf(buf[b * 4 + k] * inv_sc);
                if (qi < -31) qi = -31;
                if (qi > 31) qi = 31;
                p |= ((uint32_t)(qi + 31)) << (6 * k);
            }
            dst_q[b * 3 + 0] = (uint8_t)(p & 0xFFu);
            dst_q[b * 3 + 1] = (uint8_t)((p >> 8) & 0xFFu);
            dst_q[b * 3 + 2] = (uint8_t)((p >> 16) & 0xFFu);
        }
    } else if (bits == 5) {
        for (int b = 0; b < 8; ++b) {
            uint64_t p = 0;
            for (int k = 0; k < 8; ++k) {
                int qi = (int)rintf(buf[b * 8 + k] * inv_sc);
                if (qi < -15) qi = -15;
                if (qi > 15) qi = 15;
                p |= ((uint64_t)(qi + 15)) << (5 * k);
            }
            dst_q[b * 5 + 0] = (uint8_t)(p & 0xFFu);
            dst_q[b * 5 + 1] = (uint8_t)((p >> 8) & 0xFFu);
            dst_q[b * 5 + 2] = (uint8_t)((p >> 16) & 0xFFu);
            dst_q[b * 5 + 3] = (uint8_t)((p >> 24) & 0xFFu);
            dst_q[b * 5 + 4] = (uint8_t)((p >> 32) & 0xFFu);
        }
    } else {
        /* 4-bit symmetric [-7..7] shifted by +7 into nibbles */
        for (int i = 0; i < 32; ++i) {
            int q0 = (int)rintf(buf[i * 2] * inv_sc);
            int q1 = (int)rintf(buf[i * 2 + 1] * inv_sc);
            if (q0 < -7) q0 = -7; else if (q0 > 7) q0 = 7;
            if (q1 < -7) q1 = -7; else if (q1 > 7) q1 = 7;
            dst_q[i] = (uint8_t)(((q0 + 7) & 0xFu) | (((q1 + 7) & 0xFu) << 4));
        }
    }
}

static inline void decode_one_wht64_group(const uint8_t *src_q, uint16_t s16, int bits, uint16_t *dst64) {
    float buf[64];
    float sc = fp16_to_f32(s16);
    if (bits == 6) {
        for (int b = 0; b < 16; ++b) {
            const uint8_t *s = src_q + b * 3;
            uint32_t p = (uint32_t)s[0] | ((uint32_t)s[1] << 8) | ((uint32_t)s[2] << 16);
            for (int k = 0; k < 4; ++k) {
                int qi = (int)((p >> (6 * k)) & 0x3Fu) - 31;
                buf[b * 4 + k] = (float)qi * sc;
            }
        }
    } else if (bits == 5) {
        for (int b = 0; b < 8; ++b) {
            const uint8_t *s = src_q + b * 5;
            uint64_t p = (uint64_t)s[0] | ((uint64_t)s[1] << 8) | ((uint64_t)s[2] << 16)
                       | ((uint64_t)s[3] << 24) | ((uint64_t)s[4] << 32);
            for (int k = 0; k < 8; ++k) {
                int qi = (int)((p >> (5 * k)) & 0x1Fu) - 15;
                buf[b * 8 + k] = (float)qi * sc;
            }
        }
    } else {
        for (int i = 0; i < 32; ++i) {
            uint8_t byte = src_q[i];
            buf[i * 2]     = (float)((int)(byte & 0xFu) - 7) * sc;
            buf[i * 2 + 1] = (float)((int)(byte >> 4) - 7) * sc;
        }
    }
    fwht64(buf);
    f32_to_bf16_64(buf, dst64);
}

void encode_wf_g64(const uint16_t *in_bf16, size_t n_tokens, const uint8_t target_bits[4],
                   uint8_t *out_q_with_hdr, uint16_t *out_s16) {
    /* 1. Measure energy per Hyper-Connection stream across first <=16 tokens (fast NEON sum of squares) */
    double energy[4] = {0.0, 0.0, 0.0, 0.0};
    size_t sample_t = n_tokens < 16 ? n_tokens : 16;
    for (size_t t = 0; t < sample_t; ++t) {
        const uint16_t *tok_p = in_bf16 + t * 8192;
        for (int s = 0; s < 4; ++s) {
            const uint16_t *sp = tok_p + s * 2048;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (int i = 0; i < 2048; i += 16) {
                float32x4_t v = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(sp + i), 16));
                acc = vfmaq_f32(acc, v, v);
            }
            energy[s] += (double)vaddvq_f32(acc);
        }
    }
    int order[4] = {0, 1, 2, 3};
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if (energy[order[j]] > energy[order[i]]) {
                int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
        }
    }
    uint8_t sbits[4];
    for (int r = 0; r < 4; ++r) sbits[order[r]] = target_bits[r];
    out_q_with_hdr[0] = sbits[0];
    out_q_with_hdr[1] = sbits[1];
    out_q_with_hdr[2] = sbits[2];
    out_q_with_hdr[3] = sbits[3];

    size_t s_qoff[4];
    size_t tok_qstride = 0;
    for (int s = 0; s < 4; ++s) {
        s_qoff[s] = tok_qstride;
        tok_qstride += 32 * (size_t)(sbits[s] * 8);
    }
    uint8_t *q_body = out_q_with_hdr + 4;
    const uint8_t *sbits_p = sbits;
    const size_t *s_qoff_p = s_qoff;
    size_t total_jobs = n_tokens * 4;
    run_wire_chunks(total_jobs * 32, ^(size_t begin_g, size_t end_g) {
        for (size_t gi = begin_g; gi < end_g; ++gi) {
            size_t t = gi >> 7;          /* / 128 */
            size_t rem = gi & 127u;
            size_t s = rem >> 5;         /* / 32 */
            size_t g = rem & 31u;
            int bits = sbits_p[s];
            size_t gbytes = (size_t)(bits * 8);
            encode_one_wht64_group(
                in_bf16 + t * 8192 + s * 2048 + g * 64,
                bits,
                q_body + t * tok_qstride + s_qoff_p[s] + g * gbytes,
                out_s16 + gi
            );
        }
    });
}

void decode_wf_g64(const uint8_t *in_q_with_hdr, const uint16_t *in_s16, size_t n_tokens, uint16_t *out_bf16) {
    uint8_t sbits[4] = { in_q_with_hdr[0], in_q_with_hdr[1], in_q_with_hdr[2], in_q_with_hdr[3] };
    size_t s_qoff[4];
    size_t tok_qstride = 0;
    for (int s = 0; s < 4; ++s) {
        s_qoff[s] = tok_qstride;
        tok_qstride += 32 * (size_t)(sbits[s] * 8);
    }
    const uint8_t *q_body = in_q_with_hdr + 4;
    const uint8_t *sbits_p = sbits;
    const size_t *s_qoff_p = s_qoff;
    run_wire_chunks(n_tokens * 128, ^(size_t begin_g, size_t end_g) {
        for (size_t gi = begin_g; gi < end_g; ++gi) {
            size_t t = gi >> 7;
            size_t rem = gi & 127u;
            size_t s = rem >> 5;
            size_t g = rem & 31u;
            int bits = sbits_p[s];
            size_t gbytes = (size_t)(bits * 8);
            decode_one_wht64_group(
                q_body + t * tok_qstride + s_qoff_p[s] + g * gbytes,
                in_s16[gi],
                bits,
                out_bf16 + t * 8192 + s * 2048 + g * 64
            );
        }
    });
}

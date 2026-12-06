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
 *         -o libfast_wire.dylib fast_wire.c -lm -lcompression && codesign -s - --force libfast_wire.dylib
 */
#include <arm_neon.h>
#include <compression.h>
#include <dispatch/dispatch.h>
#include <errno.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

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

/* ============================================================================
 * Native ARM64 NEON + GCD Token Sampler (DRY + Rep/Pres/Freq + Top-K/Min-P/Top-P)
 * & Thinking Loop Detector (exact parity with sampling.py, ~250x faster on chat)
 * ============================================================================ */

#define SAMP_MAX_VOCAB_BITS 262144u
#define SAMP_HT_SIZE        4096u
#define SAMP_HT_MASK        (SAMP_HT_SIZE - 1u)
#define SAMP_MAX_PEN        2048u
#define SAMP_MAX_CANDS      2048u

typedef struct {
    float val;
    int32_t id;
} samp_cand_t;

static inline float bf16_to_f32_scalar(uint16_t u) {
    uint32_t w = (uint32_t)u << 16;
    float f;
    memcpy(&f, &w, sizeof(f));
    return f;
}

static inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

static inline double splitmix64_unit(uint64_t seed) {
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

static inline int is_dry_breaker(int32_t tid, const uint8_t *breakers, size_t breaker_len) {
    if (!breakers || tid < 0 || (size_t)tid >= breaker_len) return 0;
    return breakers[tid] != 0;
}

static int pen_ht_get_or_add(
    int32_t tid, int32_t *ht_keys, int16_t *ht_idx,
    int32_t *pen_toks, int32_t *pen_cnt, float *pen_dry, uint32_t *n_pen
) {
    uint32_t slot = hash_u32((uint32_t)tid) & SAMP_HT_MASK;
    for (uint32_t probe = 0; probe < SAMP_HT_SIZE; ++probe) {
        int16_t idx = ht_idx[slot];
        if (idx < 0) {
            if (*n_pen >= SAMP_MAX_PEN) return -1;
            int new_i = (int)(*n_pen);
            (*n_pen)++;
            ht_keys[slot] = tid;
            ht_idx[slot] = (int16_t)new_i;
            pen_toks[new_i] = tid;
            pen_cnt[new_i] = 0;
            pen_dry[new_i] = 0.0f;
            return new_i;
        }
        if (ht_keys[slot] == tid) return (int)idx;
        slot = (slot + 1u) & SAMP_HT_MASK;
    }
    return -1;
}

static void dry_scan_c(
    const int32_t *tail, size_t m, int32_t allowed, float mult, float base,
    int stop_on_breaker, const uint8_t *breakers, size_t breaker_len,
    int32_t *ht_keys, int16_t *ht_idx,
    int32_t *pen_toks, int32_t *pen_cnt, float *pen_dry, uint32_t *n_pen
) {
    if (allowed < 1 || m <= (size_t)allowed) return;
    int32_t last_tok = tail[m - 1];
    if (stop_on_breaker && is_dry_breaker(last_tok, breakers, breaker_len)) return;

    int32_t best_tok[256];
    int32_t best_len[256];
    uint32_t n_best = 0;

    for (size_t ii = m - 1; ii > 0; --ii) {
        size_t i = ii - 1;
        if (tail[i] != last_tok) continue;
        size_t mlen = 1;
        while (i >= mlen && tail[i - mlen] == tail[m - 1 - mlen]) {
            if (stop_on_breaker && is_dry_breaker(tail[m - 1 - mlen], breakers, breaker_len)) break;
            mlen++;
        }
        if ((int32_t)mlen >= allowed) {
            int32_t nxt = tail[i + 1];
            uint32_t k = 0;
            for (; k < n_best; ++k) {
                if (best_tok[k] == nxt) {
                    if ((int32_t)mlen > best_len[k]) best_len[k] = (int32_t)mlen;
                    break;
                }
            }
            if (k == n_best && n_best < 256u) {
                best_tok[n_best] = nxt;
                best_len[n_best] = (int32_t)mlen;
                n_best++;
            }
        }
    }
    for (uint32_t k = 0; k < n_best; ++k) {
        int32_t exp_p = best_len[k] - allowed;
        if (exp_p > 20) exp_p = 20;
        float pen = mult * powf(base, (float)exp_p);
        if (pen > 50.0f) pen = 50.0f;
        int idx = pen_ht_get_or_add(best_tok[k], ht_keys, ht_idx, pen_toks, pen_cnt, pen_dry, n_pen);
        if (idx >= 0 && pen > pen_dry[idx]) pen_dry[idx] = pen;
    }
}

static inline void minheap_sift_down(samp_cand_t *h, uint32_t k, uint32_t i) {
    while (1) {
        uint32_t l = (i << 1) + 1u;
        if (l >= k) break;
        uint32_t r = l + 1u;
        uint32_t m = (r < k && h[r].val < h[l].val) ? r : l;
        if (h[i].val <= h[m].val) break;
        samp_cand_t tmp = h[i]; h[i] = h[m]; h[m] = tmp;
        i = m;
    }
}

static inline void minheap_push(samp_cand_t *h, uint32_t *sz, uint32_t k, float val, int32_t id) {
    if (*sz < k) {
        uint32_t i = (*sz)++;
        h[i].val = val; h[i].id = id;
        while (i > 0u) {
            uint32_t p = (i - 1u) >> 1;
            if (h[p].val <= h[i].val) break;
            samp_cand_t tmp = h[p]; h[p] = h[i]; h[i] = tmp;
            i = p;
        }
    } else if (val > h[0].val) {
        h[0].val = val; h[0].id = id;
        minheap_sift_down(h, k, 0u);
    }
}

static void sort_cands_asc(samp_cand_t *a, uint32_t n) {
    /* Insertion / Shell sort (n <= 2048, usually 20 -> < 0.2 us) */
    static const uint32_t gaps[] = {701, 301, 132, 57, 23, 10, 4, 1};
    for (size_t gi = 0; gi < sizeof(gaps) / sizeof(gaps[0]); ++gi) {
        uint32_t gap = gaps[gi];
        if (gap >= n) continue;
        for (uint32_t i = gap; i < n; ++i) {
            samp_cand_t tmp = a[i];
            uint32_t j = i;
            while (j >= gap && a[j - gap].val > tmp.val) {
                a[j] = a[j - gap];
                j -= gap;
            }
            a[j] = tmp;
        }
    }
}

int32_t sample_logits_bf16(
    const uint16_t *logits_bf16,
    size_t vocab_size,
    const int32_t *history,
    size_t hist_len,
    const uint8_t *dry_breakers,
    size_t breaker_len,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p,
    float rep_penalty,
    float pres_penalty,
    float freq_penalty,
    float dry_mult,
    float dry_base,
    int32_t dry_allowed_len,
    uint64_t rng_seed
) {
    if (!logits_bf16 || vocab_size == 0 || vocab_size > SAMP_MAX_VOCAB_BITS) return -1;
    if (hist_len > SAMP_MAX_PEN) return -1;

    uint64_t pen_bits[SAMP_MAX_VOCAB_BITS / 64u];
    int32_t ht_keys[SAMP_HT_SIZE];
    int16_t ht_idx[SAMP_HT_SIZE];
    int32_t pen_toks[SAMP_MAX_PEN];
    int32_t pen_cnt[SAMP_MAX_PEN];
    float pen_dry[SAMP_MAX_PEN];
    uint32_t n_pen = 0;

    int want_rep = (rep_penalty != 1.0f || pres_penalty != 0.0f || freq_penalty != 0.0f);
    int want_dry = (dry_mult > 0.0f && hist_len > 0);
    if ((want_rep || want_dry) && history && hist_len > 0) {
        memset(ht_idx, -1, sizeof(ht_idx));
        if (want_rep) {
            for (size_t i = 0; i < hist_len; ++i) {
                int32_t tid = history[i];
                if (tid < 0 || (size_t)tid >= vocab_size) continue;
                int idx = pen_ht_get_or_add(tid, ht_keys, ht_idx, pen_toks, pen_cnt, pen_dry, &n_pen);
                if (idx < 0) return -1;
                pen_cnt[idx]++;
            }
        }
        if (want_dry) {
            dry_scan_c(history, hist_len, dry_allowed_len, dry_mult, dry_base, 1,
                       dry_breakers, breaker_len, ht_keys, ht_idx, pen_toks, pen_cnt, pen_dry, &n_pen);
            int32_t long_allow = (dry_allowed_len + 5 > 8) ? (dry_allowed_len + 5) : 8;
            dry_scan_c(history, hist_len, long_allow, dry_mult, dry_base, 0,
                       dry_breakers, breaker_len, ht_keys, ht_idx, pen_toks, pen_cnt, pen_dry, &n_pen);
        }
        if (n_pen > 0) {
            size_t n_words = (vocab_size + 63u) >> 6;
            memset(pen_bits, 0, n_words * sizeof(uint64_t));
            for (uint32_t i = 0; i < n_pen; ++i) {
                uint32_t tid = (uint32_t)pen_toks[i];
                if (tid < vocab_size) pen_bits[tid >> 6] |= (1ULL << (tid & 63u));
            }
        }
    }

    /* Compute penalized values for the small set of touched tokens */
    float pen_val[SAMP_MAX_PEN];
    for (uint32_t i = 0; i < n_pen; ++i) {
        uint32_t tid = (uint32_t)pen_toks[i];
        if (tid >= vocab_size) { pen_val[i] = -INFINITY; continue; }
        float v = bf16_to_f32_scalar(logits_bf16[tid]);
        if (pen_cnt[i] > 0) {
            if (rep_penalty != 1.0f) v = (v > 0.0f) ? (v / rep_penalty) : (v * rep_penalty);
            if (pres_penalty != 0.0f || freq_penalty != 0.0f) v -= pres_penalty + freq_penalty * (float)pen_cnt[i];
        }
        if (pen_dry[i] > 0.0f) v -= pen_dry[i];
        pen_val[i] = v;
    }

    /* Fast path 1: Greedy (temperature <= 0) */
    if (temperature <= 0.0f) {
        float best_v = -INFINITY;
        int32_t best_id = 0;
        size_t v = 0;
        size_t v_vec = vocab_size & ~(size_t)7u;
        for (; v < v_vec; v += 8) {
            uint16x8_t raw = vld1q_u16(logits_bf16 + v);
            float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
            float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
            float vmax = vmaxvq_f32(vmaxnmq_f32(f0, f1));
            if (vmax > best_v) {
                for (size_t j = 0; j < 8; ++j) {
                    size_t tid = v + j;
                    if (n_pen > 0 && (pen_bits[tid >> 6] & (1ULL << (tid & 63u)))) continue;
                    float fv = bf16_to_f32_scalar(logits_bf16[tid]);
                    if (fv > best_v) { best_v = fv; best_id = (int32_t)tid; }
                }
            }
        }
        for (; v < vocab_size; ++v) {
            if (n_pen > 0 && (pen_bits[v >> 6] & (1ULL << (v & 63u)))) continue;
            float fv = bf16_to_f32_scalar(logits_bf16[v]);
            if (fv > best_v) { best_v = fv; best_id = (int32_t)v; }
        }
        for (uint32_t i = 0; i < n_pen; ++i) {
            uint32_t tid = (uint32_t)pen_toks[i];
            if (tid < vocab_size && pen_val[i] > best_v) {
                best_v = pen_val[i];
                best_id = (int32_t)tid;
            }
        }
        return best_id;
    }

    /* Stochastic sampling: collect exact candidate set via top-K heap or threshold window */
    samp_cand_t cands[SAMP_MAX_CANDS];
    uint32_t n_cands = 0;

    if (top_k > 0 && (uint32_t)top_k <= 256u && (size_t)top_k < vocab_size) {
        uint32_t K = (uint32_t)top_k;
        float thresh = -INFINITY;
        size_t v = 0;
        size_t v_vec = vocab_size & ~(size_t)7u;
        for (; v < v_vec; v += 8) {
            uint16x8_t raw = vld1q_u16(logits_bf16 + v);
            float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
            float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
            float vmax = vmaxvq_f32(vmaxnmq_f32(f0, f1));
            if (n_cands < K || vmax > thresh) {
                for (size_t j = 0; j < 8; ++j) {
                    size_t tid = v + j;
                    if (n_pen > 0 && (pen_bits[tid >> 6] & (1ULL << (tid & 63u)))) continue;
                    float fv = bf16_to_f32_scalar(logits_bf16[tid]);
                    if (!isnan(fv) && (n_cands < K || fv > thresh)) {
                        minheap_push(cands, &n_cands, K, fv, (int32_t)tid);
                        if (n_cands == K) thresh = cands[0].val;
                    }
                }
            }
        }
        for (; v < vocab_size; ++v) {
            if (n_pen > 0 && (pen_bits[v >> 6] & (1ULL << (v & 63u)))) continue;
            float fv = bf16_to_f32_scalar(logits_bf16[v]);
            if (!isnan(fv) && (n_cands < K || fv > thresh)) {
                minheap_push(cands, &n_cands, K, fv, (int32_t)v);
                if (n_cands == K) thresh = cands[0].val;
            }
        }
        for (uint32_t i = 0; i < n_pen; ++i) {
            uint32_t tid = (uint32_t)pen_toks[i];
            float fv = pen_val[i];
            if (tid < vocab_size && !isnan(fv) && (n_cands < K || fv > thresh)) {
                minheap_push(cands, &n_cands, K, fv, (int32_t)tid);
                if (n_cands == K) thresh = cands[0].val;
            }
        }
    } else {
        /* Full-vocab stochastic: 2-pass NEON max + threshold window (falls back if >2048 survive) */
        float max_v = -INFINITY;
        size_t v = 0;
        size_t v_vec = vocab_size & ~(size_t)7u;
        for (; v < v_vec; v += 8) {
            uint16x8_t raw = vld1q_u16(logits_bf16 + v);
            float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
            float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
            float vmax = vmaxvq_f32(vmaxnmq_f32(f0, f1));
            if (vmax > max_v) {
                for (size_t j = 0; j < 8; ++j) {
                    size_t tid = v + j;
                    if (n_pen > 0 && (pen_bits[tid >> 6] & (1ULL << (tid & 63u)))) continue;
                    float fv = bf16_to_f32_scalar(logits_bf16[tid]);
                    if (fv > max_v) max_v = fv;
                }
            }
        }
        for (; v < vocab_size; ++v) {
            if (n_pen > 0 && (pen_bits[v >> 6] & (1ULL << (v & 63u)))) continue;
            float fv = bf16_to_f32_scalar(logits_bf16[v]);
            if (fv > max_v) max_v = fv;
        }
        for (uint32_t i = 0; i < n_pen; ++i) {
            if ((uint32_t)pen_toks[i] < vocab_size && pen_val[i] > max_v) max_v = pen_val[i];
        }
        if (!isfinite(max_v)) return 0;
        float cut = max_v - 20.0f * temperature;
        if (min_p > 0.0f && min_p < 1.0f) {
            float mp_cut = max_v + temperature * logf(min_p);
            if (mp_cut > cut) cut = mp_cut;
        }
        v = 0;
        for (; v < v_vec; v += 8) {
            uint16x8_t raw = vld1q_u16(logits_bf16 + v);
            float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
            float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
            if (vmaxvq_f32(vmaxnmq_f32(f0, f1)) >= cut) {
                for (size_t j = 0; j < 8; ++j) {
                    size_t tid = v + j;
                    if (n_pen > 0 && (pen_bits[tid >> 6] & (1ULL << (tid & 63u)))) continue;
                    float fv = bf16_to_f32_scalar(logits_bf16[tid]);
                    if (fv >= cut) {
                        if (n_cands >= SAMP_MAX_CANDS) return -1;
                        cands[n_cands].val = fv; cands[n_cands].id = (int32_t)tid; n_cands++;
                    }
                }
            }
        }
        for (; v < vocab_size; ++v) {
            if (n_pen > 0 && (pen_bits[v >> 6] & (1ULL << (v & 63u)))) continue;
            float fv = bf16_to_f32_scalar(logits_bf16[v]);
            if (fv >= cut) {
                if (n_cands >= SAMP_MAX_CANDS) return -1;
                cands[n_cands].val = fv; cands[n_cands].id = (int32_t)v; n_cands++;
            }
        }
        for (uint32_t i = 0; i < n_pen; ++i) {
            uint32_t tid = (uint32_t)pen_toks[i];
            if (tid < vocab_size && pen_val[i] >= cut) {
                if (n_cands >= SAMP_MAX_CANDS) return -1;
                cands[n_cands].val = pen_val[i]; cands[n_cands].id = (int32_t)tid; n_cands++;
            }
        }
    }

    if (n_cands == 0) return 0;

    /* Scale by temperature, apply min_p + top_p, softmax & categorical draw */
    float inv_t = 1.0f / temperature;
    for (uint32_t i = 0; i < n_cands; ++i) cands[i].val *= inv_t;
    sort_cands_asc(cands, n_cands);
    float max_s = cands[n_cands - 1].val;

    if (min_p > 0.0f && min_p < 1.0f) {
        float mp_thr = max_s + logf(min_p);
        uint32_t keep = 0;
        for (uint32_t i = 0; i < n_cands; ++i) {
            if (cands[i].val >= mp_thr || i + 1u == n_cands) cands[keep++] = cands[i];
        }
        n_cands = keep;
    }

    double probs[SAMP_MAX_CANDS];
    double sum_p = 0.0;
    for (uint32_t i = 0; i < n_cands; ++i) {
        double p = exp((double)(cands[i].val - max_s));
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0) return cands[n_cands - 1].id;

    uint32_t start_i = 0;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cut_p = (1.0 - (double)top_p) * sum_p;
        double cum = 0.0;
        for (uint32_t i = 0; i + 1u < n_cands; ++i) {
            cum += probs[i];
            if (cum <= cut_p) start_i = i + 1u;
            else break;
        }
    }

    double active_sum = 0.0;
    for (uint32_t i = start_i; i < n_cands; ++i) active_sum += probs[i];
    double target = splitmix64_unit(rng_seed) * active_sum;
    double acc = 0.0;
    for (uint32_t i = start_i; i + 1u < n_cands; ++i) {
        acc += probs[i];
        if (target < acc) return cands[i].id;
    }
    return cands[n_cands - 1].id;
}

typedef struct {
    const uint16_t *logits_bf16;
    const int32_t *history;
    size_t hist_len;
    float temperature;
    int32_t top_k;
    float top_p;
    float min_p;
    float rep_penalty;
    float pres_penalty;
    float freq_penalty;
    float dry_mult;
    float dry_base;
    int32_t dry_allowed_len;
    uint64_t rng_seed;
} samp_job_t;

void sample_logits_bf16_batch(
    const samp_job_t *jobs,
    size_t n_jobs,
    size_t vocab_size,
    const uint8_t *dry_breakers,
    size_t breaker_len,
    int32_t *out_tokens
) {
    if (n_jobs == 0) return;
    if (n_jobs == 1) {
        const samp_job_t *j = &jobs[0];
        out_tokens[0] = sample_logits_bf16(
            j->logits_bf16, vocab_size, j->history, j->hist_len, dry_breakers, breaker_len,
            j->temperature, j->top_k, j->top_p, j->min_p, j->rep_penalty, j->pres_penalty,
            j->freq_penalty, j->dry_mult, j->dry_base, j->dry_allowed_len, j->rng_seed
        );
        return;
    }
    dispatch_apply(n_jobs, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t idx) {
        const samp_job_t *j = &jobs[idx];
        out_tokens[idx] = sample_logits_bf16(
            j->logits_bf16, vocab_size, j->history, j->hist_len, dry_breakers, breaker_len,
            j->temperature, j->top_k, j->top_p, j->min_p, j->rep_penalty, j->pres_penalty,
            j->freq_penalty, j->dry_mult, j->dry_base, j->dry_allowed_len, j->rng_seed
        );
    });
}

int32_t detect_thinking_loop(const int32_t *tail, size_t m) {
    if (!tail || m < 16) return 0;
    size_t max_len = m / 2;
    if (max_len > 192) max_len = 192;
    for (size_t length = 8; length <= max_len; ++length) {
        if (memcmp(tail + (m - length), tail + (m - 2 * length), length * sizeof(int32_t)) == 0) {
            return (int32_t)length;
        }
    }
    if (m >= 48) {
        /* 2048-slot open-addressed table for exact 12-gram repeat count >= 3 */
        int16_t slot_pos[2048];
        uint8_t slot_cnt[2048];
        memset(slot_pos, -1, sizeof(slot_pos));
        for (size_t i = 0; i + 12 <= m; ++i) {
            uint64_t h = 1469598103934665603ULL;
            for (size_t k = 0; k < 12; ++k) {
                h ^= (uint64_t)(uint32_t)tail[i + k];
                h *= 1099511628211ULL;
            }
            uint32_t s = (uint32_t)(h ^ (h >> 32)) & 2047u;
            for (uint32_t p = 0; p < 2048u; ++p) {
                int16_t first = slot_pos[s];
                if (first < 0) {
                    slot_pos[s] = (int16_t)i;
                    slot_cnt[s] = 1;
                    break;
                }
                if (memcmp(tail + first, tail + i, 12 * sizeof(int32_t)) == 0) {
                    slot_cnt[s]++;
                    if (slot_cnt[s] >= 3) return -1;
                    break;
                }
                s = (s + 1u) & 2047u;
            }
        }
    }
    return 0;
}

/* ==========================================================================
 * Parallel pread + ARM64 NEON Q4 affine -> BF16 dequant for cold PLE rows.
 * Row layout: [packed_u8: row_width/2 B][scales_bf16: groups*2 B][biases_bf16: groups*2 B]
 * Exact non-FMA float32 mul+add + RNE BF16 rounding (0 ULP vs NumPy reference).
 * ========================================================================== */

static inline int pread_full(int fd, uint8_t *buf, size_t nbytes, off_t off) {
    size_t got = 0;
    while (got < nbytes) {
        ssize_t r = pread(fd, buf + got, nbytes - got, off + (off_t)got);
        if (r > 0) {
            got += (size_t)r;
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            return -1;
        }
    }
    return 0;
}

static inline void dequant_ple_q4_row_bf16(
    const uint8_t *raw,
    uint32_t row_width,
    uint32_t group_size,
    uint16_t *out_bf16
) {
#pragma clang fp contract(off)
    const uint32_t packed_bytes = row_width >> 1;
    const uint32_t groups = row_width / group_size;
    const uint8_t *scales_ptr = raw + packed_bytes;
    const uint8_t *biases_ptr = scales_ptr + groups * 2u;
    const uint8x8_t mask_lo = vdup_n_u8(0x0Fu);
    const uint32x4_t c_7fff = vdupq_n_u32(0x7FFFu);
    const uint32x4_t c_1    = vdupq_n_u32(1u);

    for (uint32_t g = 0; g < groups; ++g) {
        uint16_t s_u16, b_u16;
        memcpy(&s_u16, scales_ptr + g * 2u, 2);
        memcpy(&b_u16, biases_ptr + g * 2u, 2);
        uint32_t s_u32 = (uint32_t)s_u16 << 16;
        uint32_t b_u32 = (uint32_t)b_u16 << 16;
        float s_f32, b_f32;
        memcpy(&s_f32, &s_u32, 4);
        memcpy(&b_f32, &b_u32, 4);
        const float32x4_t sv = vdupq_n_f32(s_f32);
        const float32x4_t bv = vdupq_n_f32(b_f32);

        const uint32_t col_base = g * group_size;
        const uint8_t *p = raw + (col_base >> 1);
        uint16_t *dst = out_bf16 + col_base;
        for (uint32_t i = 0; i < group_size; i += 8) {
            /* 4 packed bytes -> 8 interleaved nibbles [lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3] */
            uint32_t pk4;
            memcpy(&pk4, p + (i >> 1), 4);
            uint8x8_t vpk = vreinterpret_u8_u32(vdup_n_u32(pk4));
            uint8x8_t vlo = vand_u8(vpk, mask_lo);
            uint8x8_t vhi = vshr_n_u8(vpk, 4);
            uint8x8_t vint = vzip1_u8(vlo, vhi);
            uint16x8_t u16 = vmovl_u8(vint);
            float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16)));
            float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16)));
            float32x4_t r0 = vaddq_f32(vmulq_f32(f0, sv), bv);
            float32x4_t r1 = vaddq_f32(vmulq_f32(f1, sv), bv);
            uint32x4_t u0 = vreinterpretq_u32_f32(r0);
            uint32x4_t u1 = vreinterpretq_u32_f32(r1);
            uint32x4_t b0 = vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u0, 16), c_1));
            uint32x4_t b1 = vaddq_u32(c_7fff, vandq_u32(vshrq_n_u32(u1, 16), c_1));
            uint16x4_t h0 = vmovn_u32(vshrq_n_u32(vaddq_u32(u0, b0), 16));
            uint16x4_t h1 = vmovn_u32(vshrq_n_u32(vaddq_u32(u1, b1), 16));
            vst1q_u16(dst + i, vcombine_u16(h0, h1));
        }
    }
}

int ple_pread_dequant_q4_bf16(
    int fd,
    const int64_t *rids,
    size_t n_rows,
    uint32_t row_stride,
    uint32_t row_width,
    uint32_t group_size,
    int allow_parallel,
    uint16_t *out_bf16
) {
    if (n_rows == 0) return 0;
    if (fd < 0 || !rids || !out_bf16) return -1;
    if (row_width == 0 || group_size == 0 || (group_size & 7u) != 0 || (row_width % group_size) != 0) return -1;
    uint32_t expected_stride = (row_width >> 1) + 4u * (row_width / group_size);
    if (row_stride != expected_stride || row_stride > 4096u) return -1;

    if (!allow_parallel || n_rows <= 4) {
        uint8_t buf[4096];
        for (size_t i = 0; i < n_rows; ++i) {
            if (rids[i] < 0) return -1;
            off_t off = (off_t)rids[i] * (off_t)row_stride;
            if (pread_full(fd, buf, row_stride, off) != 0) return -1;
            dequant_ple_q4_row_bf16(buf, row_width, group_size, out_bf16 + i * row_width);
        }
        return 0;
    }

    size_t n_chunks = n_rows < 16 ? n_rows : 16;
    __block atomic_int err_flag = 0;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        uint8_t buf[4096];
        size_t s = (c * n_rows) / n_chunks;
        size_t e = ((c + 1) * n_rows) / n_chunks;
        for (size_t i = s; i < e; ++i) {
            if (atomic_load_explicit(&err_flag, memory_order_relaxed) != 0) return;
            if (rids[i] < 0) {
                atomic_store_explicit(&err_flag, -1, memory_order_relaxed);
                return;
            }
            off_t off = (off_t)rids[i] * (off_t)row_stride;
            if (pread_full(fd, buf, row_stride, off) != 0) {
                atomic_store_explicit(&err_flag, -1, memory_order_relaxed);
                return;
            }
            dequant_ple_q4_row_bf16(buf, row_width, group_size, out_bf16 + i * row_width);
        }
    });
    return atomic_load(&err_flag);
}

/* ==========================================================================
 * CPU Prompt-Lookup Suffix Drafter (< 15 us over 65k+ tokens)
 * Searches backwards from most-recent tokens for longest n-gram match
 * (n = max_n .. min_n) and copies up to k_out following tokens into out_drafts.
 * ========================================================================== */

static inline int32_t scan_suffix_range(
    const int32_t *tokens,
    size_t len,
    size_t start_lo,
    size_t start_hi,
    size_t n,
    int32_t k_out,
    int32_t *out_drafts
) {
    if (start_hi < start_lo || n < 2) return 0;
    const int32_t t_last = tokens[len - 1];
    const int32_t t_prev = tokens[len - 2];
    const int32_t t_first = tokens[len - n];
    const size_t n_m1 = n - 1;
    const size_t n_m2 = n - 2;
    const int32_t *needle = tokens + (len - n);

    for (size_t i = start_hi + 1; i-- > start_lo; ) {
        if (tokens[i + n_m1] == t_last && tokens[i + n_m2] == t_prev && tokens[i] == t_first) {
            if (n <= 3 || memcmp(tokens + i + 1, needle + 1, (n - 3) * sizeof(int32_t)) == 0) {
                size_t avail = len - (i + n);
                if (avail == 0) continue;
                int32_t take = (avail < (size_t)k_out) ? (int32_t)avail : k_out;
                memcpy(out_drafts, tokens + i + n, (size_t)take * sizeof(int32_t));
                return take;
            }
        }
    }
    return 0;
}

int32_t prompt_lookup_draft(
    const int32_t *tokens,
    size_t len,
    int32_t min_n,
    int32_t max_n,
    int32_t k_out,
    int32_t *out_drafts
) {
    if (!tokens || !out_drafts || k_out <= 0 || min_n < 2) return 0;
    if (max_n < min_n) max_n = min_n;
    if (max_n > 16) max_n = 16;
    if (len < (size_t)min_n + 1u) return 0;

    for (int32_t n = max_n; n >= min_n; --n) {
        size_t nu = (size_t)n;
        if (len < nu + 1u) continue;
        size_t hi = len - nu - 1u;
        /* Scan the most recent 65,536 positions first (covers recent code/turns) */
        size_t lo = (hi > 65536u) ? (hi - 65536u) : 0u;
        int32_t got = scan_suffix_range(tokens, len, lo, hi, nu, k_out, out_drafts);
        if (got > 0) return got;
        /* For very long prompts (>65k), also scan the first 8,192 header/document tokens */
        if (lo > 0u) {
            size_t head_hi = lo - 1u;
            if (head_hi > 8192u) head_hi = 8192u;
            got = scan_suffix_range(tokens, len, 0u, head_hi, nu, k_out, out_drafts);
            if (got > 0) return got;
        }
    }
    return 0;
}

/* ==========================================================================
 * Apple libcompression SIMD LZ4 wrappers for NVMe Prefix-Cache Tier
 * Returns compressed/decompressed byte count (>0), or 0 on error/overflow.
 * ========================================================================== */

size_t lz4_compress_buf(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
    if (!src || !dst || src_len == 0 || dst_cap == 0) return 0;
    return compression_encode_buffer(dst, dst_cap, src, src_len, NULL, COMPRESSION_LZ4);
}

size_t lz4_decompress_buf(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
    if (!src || !dst || src_len == 0 || dst_cap == 0) return 0;
    return compression_decode_buffer(dst, dst_cap, src, src_len, NULL, COMPRESSION_LZ4);
}




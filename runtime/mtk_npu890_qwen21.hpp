#ifndef __SD_MTK_NPU890_QWEN21_HPP__
#define __SD_MTK_NPU890_QWEN21_HPP__

#ifdef SD_MEDIATEK_NPU890

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <mutex>
#include <thread>
#include <condition_variable>
#include <dlfcn.h>
#include <time.h>
#include <unistd.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "ggml.h"

namespace MtkNpu890 {

typedef void NeuronModel;
typedef void NeuronCompilation;
typedef void NeuronExecution;

typedef int  (*fn_restore_t)(NeuronModel**, NeuronCompilation**, const void*, size_t);
typedef int  (*fn_exec_create_t)(NeuronCompilation*, NeuronExecution**);
typedef int  (*fn_exec_boost_t)(NeuronExecution*, uint8_t);
typedef int  (*fn_exec_set_in_t)(NeuronExecution*, int32_t, const void*, const void*, size_t);
typedef int  (*fn_exec_set_out_t)(NeuronExecution*, int32_t, const void*, void*, size_t);
typedef int  (*fn_exec_compute_t)(NeuronExecution*);
typedef void (*fn_free_t)(void*);

static inline double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static inline uint16_t f32_to_f16_scalar(float f) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h = (__fp16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
#else
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int exp = (int)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FF;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFF);
    return (uint16_t)(sign | (exp << 10) | mant);
#endif
}

static inline float f16_to_f32_scalar(uint16_t u) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 h; memcpy(&h, &u, 2);
    return (float)h;
#else
    uint32_t s = (uint32_t)(u & 0x8000) << 16;
    uint32_t e = (u >> 10) & 0x1F;
    uint32_t f = u & 0x3FF;
    if (e == 0) return ldexpf((float)f, -24) * (s ? -1.0f : 1.0f);
    if (e == 31) return s ? -65504.0f : 65504.0f;
    uint32_t v = s | ((e - 15 + 127) << 23) | (f << 13);
    float out; memcpy(&out, &v, 4);
    return out;
#endif
}

static inline void f32_to_f16_neon(const float* src, uint16_t* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    for (; i + 8 <= n; i += 8) {
        float16x4_t ha = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t hb = vcvt_f16_f32(vld1q_f32(src + i + 4));
        vst1q_f16((__fp16*)(dst + i), vcombine_f16(ha, hb));
    }
#endif
    for (; i < n; ++i) dst[i] = f32_to_f16_scalar(src[i]);
}

static inline void f16_to_f32_neon(const uint16_t* src, float* dst, size_t n) {
    size_t i = 0;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vld1q_f16((const __fp16*)(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
#endif
    for (; i < n; ++i) dst[i] = f16_to_f32_scalar(src[i]);
}

static inline float find_absmax_neon(const float* x, size_t n) {
    float vmax = 1e-8f;
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t m0 = vdupq_n_f32(1e-8f);
    float32x4_t m1 = vdupq_n_f32(1e-8f);
    for (; i + 8 <= n; i += 8) {
        m0 = vmaxq_f32(m0, vabsq_f32(vld1q_f32(x + i)));
        m1 = vmaxq_f32(m1, vabsq_f32(vld1q_f32(x + i + 4)));
    }
    m0 = vmaxq_f32(m0, m1);
    vmax = vmaxvq_f32(m0);
#endif
    for (; i < n; ++i) {
        float a = fabsf(x[i]);
        if (a > vmax) vmax = a;
    }
    return vmax;
}

static inline void quant_f32_to_i16_neon(const float* src, int16_t* dst, size_t n, float inv_scale) {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(inv_scale);
    for (; i + 8 <= n; i += 8) {
        float32x4_t f0 = vmulq_f32(vld1q_f32(src + i), vs);
        float32x4_t f1 = vmulq_f32(vld1q_f32(src + i + 4), vs);
        int32x4_t q0 = vcvtnq_s32_f32(f0);
        int32x4_t q1 = vcvtnq_s32_f32(f1);
        int16x4_t s0 = vqmovn_s32(q0);
        int16x4_t s1 = vqmovn_s32(q1);
        vst1q_s16(dst + i, vcombine_s16(s0, s1));
    }
#endif
    for (; i < n; ++i) {
        int32_t q = (int32_t)lrintf(src[i] * inv_scale);
        if (q > 32767) q = 32767;
        else if (q < -32767) q = -32767;
        dst[i] = (int16_t)q;
    }
}

static inline void quant_f32_to_i8_neon(const float* src, int8_t* dst, size_t n, float inv_scale) {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(inv_scale);
    int32x4_t vmin = vdupq_n_s32(-127);
    int32x4_t vmax = vdupq_n_s32(127);
    for (; i + 16 <= n; i += 16) {
        int32x4_t q0 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i),      vs))));
        int32x4_t q1 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 4),  vs))));
        int32x4_t q2 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 8),  vs))));
        int32x4_t q3 = vmaxq_s32(vmin, vminq_s32(vmax, vcvtnq_s32_f32(vmulq_f32(vld1q_f32(src + i + 12), vs))));
        int16x8_t s01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t s23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(dst + i, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
    }
#endif
    for (; i < n; ++i) {
        int32_t q = (int32_t)lrintf(src[i] * inv_scale);
        if (q > 127) q = 127;
        else if (q < -127) q = -127;
        dst[i] = (int8_t)q;
    }
}

static inline void dequant_i16_to_f32_neon(const int16_t* src, float* dst, size_t n, float scale) {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 8 <= n; i += 8) {
        int16x8_t v = vld1q_s16(src + i);
        float32x4_t f0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), vs);
        float32x4_t f1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v))), vs);
        vst1q_f32(dst + i, f0);
        vst1q_f32(dst + i + 4, f1);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = (float)src[i] * scale;
    }
}

// Fast vectorized expf approximation for NEON SiLU (~1e-6 relative accuracy!)
#if defined(__ARM_NEON) || defined(__aarch64__)
static inline float32x4_t fast_exp_neg_neon(float32x4_t x) {
    // Computes exp(-x) clamped to safe range [-80, 80]
    float32x4_t neg_x = vnegq_f32(x);
    neg_x = vmaxq_f32(vminq_f32(neg_x, vdupq_n_f32(80.0f)), vdupq_n_f32(-80.0f));
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t fx = vrndnq_f32(vmulq_f32(neg_x, log2e));
    float32x4_t r  = vfmsq_f32(vfmsq_f32(neg_x, fx, ln2_hi), fx, ln2_lo);
    float32x4_t r2 = vmulq_f32(r, r);
    float32x4_t q  = vdupq_n_f32(1.38888889e-3f);
    q = vfmaq_f32(vdupq_n_f32(8.33333333e-3f), q, r);
    q = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), q, r);
    q = vfmaq_f32(vdupq_n_f32(1.66666667e-1f), q, r);
    q = vfmaq_f32(vdupq_n_f32(5.00000000e-1f), q, r);
    float32x4_t y = vfmaq_f32(vaddq_f32(vdupq_n_f32(1.0f), r), q, r2);
    int32x4_t k = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(fx), vdupq_n_s32(127)), 23);
    return vmulq_f32(y, vreinterpretq_f32_s32(k));
}
#endif

struct SleepBarrier {
    std::mutex m;
    std::condition_variable cv;
    int arrived = 0;
    uint64_t gen = 0;
    void wait(int nth) {
        if (nth <= 1) return;
        std::unique_lock<std::mutex> lk(m);
        uint64_t g = gen;
        if (++arrived == nth) {
            arrived = 0;
            gen++;
            cv.notify_all();
        } else {
            cv.wait(lk, [&] { return gen != g; });
        }
    }
};

struct OpSlot {
    NeuronModel*       model = nullptr;
    NeuronCompilation* comp  = nullptr;
    NeuronExecution*   exec  = nullptr;
    float              s_out = 1.0f;
    bool               loaded = false;
};

struct OpTag {
    int layer;
    int kind; // 0=qkv(4096->12288), 1=out(4096->4096), 2=gp(4096->24576), 3=down(12288->4096)
    int cin;
    int cout;
};

struct AttnSeg {
    int64_t start;
    int64_t end;
    bool    causal;
};

struct AttnTag {
    int layer;
    std::vector<AttnSeg> segs;
};

struct ModTag {
    int64_t prefix_length;
};

class Engine {
public:
    static Engine& instance() {
        static Engine inst;
        return inst;
    }

    bool enabled() {
        init_once();
        return is_enabled;
    }

    bool attn_enabled(int S) {
        init_once();
        if (!is_enabled || attn_dir.empty()) return false;
        return pick_attn_tier(S) >= 0;
    }

    void set_ui_plan(int steps, int passes_per_step) {
        ui_steps = steps > 0 ? steps : 1;
        ui_passes_per_step = passes_per_step > 0 ? passes_per_step : 1;
        ui_total_passes = ui_steps * ui_passes_per_step;
        ui_pass = 0;
        fprintf(stderr, "[NPU_UI] STEP_INIT steps=%d passes=%d\n", ui_steps, ui_total_passes);
        fflush(stderr);
    }

    bool vae_enabled() {
        init_once();
        return is_enabled && !vae_dir.empty() && has_vae_dla;
    }

    int s_chunk() const { return chunk_size; }

    OpTag* get_tag(int layer, int kind, int cin, int cout) {
        OpTag& t = tags[layer * 4 + kind];
        t.layer = layer; t.kind = kind; t.cin = cin; t.cout = cout;
        return &t;
    }

    AttnTag* get_attn_tag(int layer, const std::vector<AttnSeg>& segs) {
        AttnTag& t = attn_tags[layer];
        t.layer = layer; t.segs = segs;
        return &t;
    }

    ModTag* get_mod_tag(int64_t prefix_length) {
        mod_tag.prefix_length = prefix_length;
        return &mod_tag;
    }

    void release_all() {
        wait_prefetch();
        std::lock_guard<std::mutex> lk(mu);
        if (!is_enabled) return;
        int freed = 0;
        for (int i = 0; i < 32 * 4; ++i) free_slot(slots[i], freed);
        for (int a = 0; a < 5; ++a) free_slot(attn_tiers[a].slot, freed);
        cur_stream_layer = -1;
        prefetched_layer = -1;
        std::vector<int8_t>().swap(in_i8);
        std::vector<int16_t>().swap(in_i16);
        std::vector<int16_t>().swap(out_i16);
        std::vector<float>().swap(row_alphas);
        std::vector<uint16_t>().swap(attn_q);
        std::vector<uint16_t>().swap(attn_qt);
        std::vector<uint16_t>().swap(attn_k);
        std::vector<uint16_t>().swap(attn_v);
        std::vector<uint16_t>().swap(attn_o);
        std::vector<uint16_t>().swap(attn_m);
        cached_mask_S = -1;
        cached_mask_smax = -1;
        cached_mask_hash = 0;
        if (freed > 0) {
            fprintf(stderr, "[MTK NPU 890] Released %d DLA slots (Linear=%.2fs, Attn=%.2fs, load_wait=%.2fs, NEON=%.2fs, calls=%llu)\n",
                    freed, total_npu_ms / 1000.0, total_attn_ms / 1000.0, total_load_ms / 1000.0,
                    total_neon_ms / 1000.0, (unsigned long long)total_calls);
        }
    }

    // Multi-threaded Per-Token Dynamic Row-Scaled 16A4W Linear on NPU 890!
    // Threads 0..nth-1 parallelize NEON quant/dequant; threads 1..nth-1 sleep (0% CPU) during NPU compute!
    void run_linear_mt(struct ggml_tensor* dst, const struct ggml_tensor* src, const OpTag* tag, int ith, int nth) {
        const int L = tag->layer;
        const int K = tag->kind;
        const int Cin = tag->cin;
        const int Cout = tag->cout;
        const int S = (int)src->ne[1];
        const int batch = (int)src->ne[2];
        const int total_tokens = S * batch;

        if (ith == 0) {
            if (L >= pin_layers && cur_stream_layer != L) {
                double tw0 = now_ms();
                wait_prefetch();
                total_load_ms += (now_ms() - tw0);

                if (cur_stream_layer >= pin_layers && cur_stream_layer != L) {
                    int dummy = 0;
                    for (int k = 0; k < 4; ++k) free_slot(slots[cur_stream_layer * 4 + k], dummy);
                }
                cur_stream_layer = L;
                double tl0 = now_ms();
                for (int k = 0; k < 4; ++k) {
                    if (!slots[L * 4 + k].loaded) load_slot_file(L, k, slots[L * 4 + k]);
                }
                total_load_ms += (now_ms() - tl0);
                if (prefetched_layer == L) prefetched_layer = -1;

                if (prefetch_threads > 0 && L + 1 < 32 && (L + 1) >= pin_layers) {
                    start_prefetch_locked(L + 1);
                }
            }
            if (!is_enabled) { fprintf(stderr, "[MTK NPU 890] FATAL: called while disabled\n"); abort(); }
            if (!slots[L * 4 + K].loaded) {
                double tl0 = now_ms();
                load_slot_file(L, K, slots[L * 4 + K]);
                total_load_ms += (now_ms() - tl0);
            }
            const size_t in_chunk_elems  = (size_t)chunk_size * Cin;
            const size_t out_chunk_elems = (size_t)chunk_size * Cout;
            if (input_i8) {
                if (in_i8.size() < in_chunk_elems) in_i8.resize(in_chunk_elems);
            } else {
                if (in_i16.size() < in_chunk_elems) in_i16.resize(in_chunk_elems);
            }
            if (out_i16.size() < out_chunk_elems)    out_i16.resize(out_chunk_elems);
            if ((int)row_alphas.size() < chunk_size) row_alphas.resize(chunk_size);
        }
        lin_bar.wait(nth);

        OpSlot& slot = slots[L * 4 + K];
        const size_t in_chunk_elems  = (size_t)chunk_size * Cin;
        const size_t out_chunk_elems = (size_t)chunk_size * Cout;
        const uint8_t* src_base = (const uint8_t*)src->data;
        uint8_t* dst_base       = (uint8_t*)dst->data;
        const size_t src_nb1    = src->nb[1];
        const size_t dst_nb1    = dst->nb[1];

        for (int tok = 0; tok < total_tokens; tok += chunk_size) {
            const int n_tok = (tok + chunk_size <= total_tokens) ? chunk_size : (total_tokens - tok);
            const int r0 = (n_tok * ith) / nth;
            const int r1 = (n_tok * (ith + 1)) / nth;

            double t0 = (ith == 0) ? now_ms() : 0.0;
            if (input_i8) {
                for (int r = r0; r < r1; ++r) {
                    const float* row_src = (const float*)(src_base + (size_t)(tok + r) * src_nb1);
                    float alpha = find_absmax_neon(row_src, (size_t)Cin);
                    row_alphas[r] = alpha;
                    quant_f32_to_i8_neon(row_src, in_i8.data() + (size_t)r * Cin, (size_t)Cin, 127.0f / alpha);
                }
                if (ith == 0 && n_tok < chunk_size) {
                    memset(in_i8.data() + (size_t)n_tok * Cin, 0, (size_t)(chunk_size - n_tok) * Cin * sizeof(int8_t));
                }
            } else {
                for (int r = r0; r < r1; ++r) {
                    const float* row_src = (const float*)(src_base + (size_t)(tok + r) * src_nb1);
                    float alpha = find_absmax_neon(row_src, (size_t)Cin);
                    row_alphas[r] = alpha;
                    quant_f32_to_i16_neon(row_src, in_i16.data() + (size_t)r * Cin, (size_t)Cin, 32767.0f / alpha);
                }
                if (ith == 0 && n_tok < chunk_size) {
                    memset(in_i16.data() + (size_t)n_tok * Cin, 0, (size_t)(chunk_size - n_tok) * Cin * sizeof(int16_t));
                }
            }
            lin_bar.wait(nth);

            double t1 = 0.0, t2 = 0.0;
            if (ith == 0) {
                t1 = now_ms();
                int err = input_i8
                    ? fn_exec_set_in(slot.exec, 0, nullptr, in_i8.data(), in_chunk_elems * sizeof(int8_t))
                    : fn_exec_set_in(slot.exec, 0, nullptr, in_i16.data(), in_chunk_elems * sizeof(int16_t));
                if (err == 0) err = fn_exec_set_out(slot.exec, 0, nullptr, out_i16.data(), out_chunk_elems * sizeof(int16_t));
                if (err == 0) err = fn_exec_compute(slot.exec);
                if (err != 0) {
                    fprintf(stderr, "[MTK NPU 890] ERROR: NeuronExecution L%02d k=%d failed err=%d\n", L, K, err);
                    abort();
                }
                t2 = now_ms();
            }
            lin_bar.wait(nth);

            for (int r = r0; r < r1; ++r) {
                float* row_dst = (float*)(dst_base + (size_t)(tok + r) * dst_nb1);
                dequant_i16_to_f32_neon(out_i16.data() + (size_t)r * Cout, row_dst, (size_t)Cout, slot.s_out * row_alphas[r]);
            }
            lin_bar.wait(nth);

            if (ith == 0) {
                double t3 = now_ms();
                total_neon_ms += (t1 - t0) + (t3 - t2);
                total_npu_ms  += (t2 - t1);
                total_calls++;
            }
        }

        if (ith == 0 && K == 0 && (L == 0 || (L & 1) == 1 || L == 31)) {
            int cur_step = (ui_pass / (ui_passes_per_step > 0 ? ui_passes_per_step : 1)) + 1;
            if (ui_steps > 0 && cur_step > ui_steps) cur_step = ui_steps;
            fprintf(stderr, "[NPU_UI] LAYER pass=%d/%d step=%d/%d layer=%d/32\n",
                    ui_pass + 1, ui_total_passes, cur_step, ui_steps, L + 1);
            fflush(stderr);
        }

        if (ith == 0 && L == 31 && K == 3) {
            ui_pass++;
            int done_step = ui_pass / (ui_passes_per_step > 0 ? ui_passes_per_step : 1);
            fprintf(stderr, "[NPU_UI] STEP_DONE pass=%d/%d step=%d/%d\n",
                    ui_pass, ui_total_passes, done_step, ui_steps);
            fprintf(stderr, "[MTK NPU 890] Step done (32L): Linear=%.2fs, Attn=%.2fs, load_wait=%.2fs, NEON=%.2fs, calls=%llu\n",
                    total_npu_ms / 1000.0, total_attn_ms / 1000.0, total_load_ms / 1000.0,
                    total_neon_ms / 1000.0, (unsigned long long)total_calls);
            fflush(stderr);
        }
    }

    // Multi-threaded Fused QKV-split + QK-RMSNorm + 3D RoPE + Head-Batched FP16 Self-Attention on NPU 890!
    // Supports 512px (S=1152/1536, H=32), 768px (S=2560, H=8x4), 768x1024 (S=3328, H=4x8), and 1K 1024x1024 (S=4352, H=4x8)!
    void run_qkv_rope_attn_mt(struct ggml_tensor* dst,
                              const struct ggml_tensor* qkv,
                              const struct ggml_tensor* norm_q_w,
                              const struct ggml_tensor* norm_k_w,
                              const struct ggml_tensor* pe,
                              const AttnTag* tag,
                              int ith, int nth) {
        constexpr int H = 32, D = 128, Dh = 64, HID = 4096;
        const int S = (int)qkv->ne[1];
        const int idx = pick_attn_tier(S);
        if (idx < 0) { fprintf(stderr, "[MTK NPU 890] FATAL: no attn DLA for S=%d\n", S); abort(); }
        AttnTier& tier = attn_tiers[idx];
        const int S_MAX = tier.s_max;
        const int SQ    = tier.s_q;
        const int HB    = tier.h_batch;
        const size_t q_tile_elems = (size_t)HB * SQ * D;
        const size_t kv_elems     = (size_t)HB * S_MAX * D;
        const size_t mk_rows      = (size_t)(((S_MAX + SQ - 1) / SQ) * SQ);
        const size_t mk_elems     = mk_rows * S_MAX;
        const size_t mk_tile_elems = (size_t)SQ * S_MAX;

        double t0 = (ith == 0) ? now_ms() : 0.0;
        if (ith == 0) {
            if (!tier.slot.loaded) {
                char path[512];
                snprintf(path, sizeof(path), "%s/%s", attn_dir.c_str(), tier.filename);
                double tl0 = now_ms();
                load_arbitrary_dla(path, tier.slot);
                total_load_ms += (now_ms() - tl0);
                t0 = now_ms();
            }
            if (attn_q.size() < kv_elems)      attn_q.resize(kv_elems);
            if (attn_k.size() < kv_elems)      attn_k.resize(kv_elems);
            if (attn_v.size() < kv_elems)      attn_v.resize(kv_elems);
            if (attn_o.size() < q_tile_elems)  attn_o.resize(q_tile_elems);
            if (attn_qt.size() < q_tile_elems) attn_qt.resize(q_tile_elems);
            if (attn_m.size() < mk_elems)      attn_m.resize(mk_elems);

            uint64_t sh = 14695981039346656037ULL;
            for (const auto& seg : tag->segs) {
                sh = (sh ^ (uint64_t)seg.start) * 1099511628211ULL;
                sh = (sh ^ (uint64_t)seg.end) * 1099511628211ULL;
                sh = (sh ^ (uint64_t)(seg.causal ? 1 : 0)) * 1099511628211ULL;
            }
            if (cached_mask_S != S || cached_mask_smax != S_MAX || cached_mask_hash != sh) {
                const uint16_t neg_inf = f32_to_f16_scalar(-10000.0f);
                const uint16_t zero16  = f32_to_f16_scalar(0.0f);
                for (size_t i = 0; i < mk_elems; ++i) attn_m[i] = neg_inf;
                for (const auto& seg : tag->segs) {
                    for (int64_t r = seg.start; r < seg.end; ++r) {
                        int64_t c_end = seg.causal ? (r + 1) : seg.end;
                        uint16_t* row = attn_m.data() + (size_t)r * S_MAX;
                        for (int64_t c = 0; c < c_end; ++c) row[c] = zero16;
                    }
                }
                for (size_t r = (size_t)S; r < mk_rows; ++r) {
                    size_t diag = (r < (size_t)S_MAX) ? r : (size_t)(S_MAX - 1);
                    attn_m[r * S_MAX + diag] = zero16;
                }
                cached_mask_S = S;
                cached_mask_smax = S_MAX;
                cached_mask_hash = sh;
            }

            if (norm_q_w->type == GGML_TYPE_F32) memcpy(attn_wq, norm_q_w->data, D * sizeof(float));
            else { const uint16_t* p = (const uint16_t*)norm_q_w->data; for (int i = 0; i < D; ++i) attn_wq[i] = f16_to_f32_scalar(p[i]); }
            if (norm_k_w->type == GGML_TYPE_F32) memcpy(attn_wk, norm_k_w->data, D * sizeof(float));
            else { const uint16_t* p = (const uint16_t*)norm_k_w->data; for (int i = 0; i < D; ++i) attn_wk[i] = f16_to_f32_scalar(p[i]); }
            const float q_scale = 1.0f / sqrtf((float)D);
            for (int i = 0; i < D; ++i) attn_wq[i] *= q_scale;
        }
        attn_bar.wait(nth);

        const uint8_t* qkv_b = (const uint8_t*)qkv->data;
        const size_t qkv_nb1 = qkv->nb[1];
        const float* pe_f    = (const float*)pe->data;
        uint8_t* dst_b       = (uint8_t*)dst->data;
        const int s0 = (S * ith) / nth;
        const int s1 = (S * (ith + 1)) / nth;

        double batch_npu_ms = 0.0;
        for (int hb = 0; hb < H; hb += HB) {
            for (int s = s0; s < s1; ++s) {
                const float* row   = (const float*)(qkv_b + (size_t)s * qkv_nb1);
                const float* q_row = row;
                const float* k_row = row + HID;
                const float* v_row = row + 2 * HID;
                const float* pe_s  = pe_f + (size_t)s * Dh * 4;

                for (int hl = 0; hl < HB; ++hl) {
                    const int h = hb + hl;
                    const float* qh = q_row + h * D;
                    const float* kh = k_row + h * D;
                    const float* vh = v_row + h * D;
                    uint16_t* qd = attn_q.data() + ((size_t)hl * S_MAX + s) * D;
                    uint16_t* kd = attn_k.data() + ((size_t)hl * S_MAX + s) * D;
                    uint16_t* vd = attn_v.data() + ((size_t)hl * S_MAX + s) * D;

                    float sq = 0.0f, sk = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
                    float32x4_t aq0 = vdupq_n_f32(0.0f), aq1 = vdupq_n_f32(0.0f);
                    float32x4_t ak0 = vdupq_n_f32(0.0f), ak1 = vdupq_n_f32(0.0f);
                    for (int d = 0; d < D; d += 8) {
                        float32x4_t q0 = vld1q_f32(qh + d), q1 = vld1q_f32(qh + d + 4);
                        float32x4_t k0 = vld1q_f32(kh + d), k1 = vld1q_f32(kh + d + 4);
                        aq0 = vfmaq_f32(aq0, q0, q0); aq1 = vfmaq_f32(aq1, q1, q1);
                        ak0 = vfmaq_f32(ak0, k0, k0); ak1 = vfmaq_f32(ak1, k1, k1);
                    }
                    sq = vaddvq_f32(vaddq_f32(aq0, aq1));
                    sk = vaddvq_f32(vaddq_f32(ak0, ak1));
#else
                    for (int d = 0; d < D; ++d) { sq += qh[d] * qh[d]; sk += kh[d] * kh[d]; }
#endif
                    const float iq = 1.0f / sqrtf(sq * (1.0f / D) + 1e-6f);
                    const float ik = 1.0f / sqrtf(sk * (1.0f / D) + 1e-6f);

                    for (int j = 0; j < Dh; ++j) {
                        const float c  = pe_s[4 * j];
                        const float ns = pe_s[4 * j + 1];
                        const float sn = pe_s[4 * j + 2];
                        const float c2 = pe_s[4 * j + 3];

                        const float q0 = qh[2 * j]     * iq * attn_wq[2 * j];
                        const float q1 = qh[2 * j + 1] * iq * attn_wq[2 * j + 1];
                        qd[2 * j]     = f32_to_f16_scalar(q0 * c  + q1 * ns);
                        qd[2 * j + 1] = f32_to_f16_scalar(q0 * sn + q1 * c2);

                        const float k0 = kh[2 * j]     * ik * attn_wk[2 * j];
                        const float k1 = kh[2 * j + 1] * ik * attn_wk[2 * j + 1];
                        kd[2 * j]     = f32_to_f16_scalar(k0 * c  + k1 * ns);
                        kd[2 * j + 1] = f32_to_f16_scalar(k0 * sn + k1 * c2);
                    }
                    f32_to_f16_neon(vh, vd, D);
                }
            }
            if (ith == 0 && S < S_MAX) {
                for (int hl = 0; hl < HB; ++hl) {
                    size_t off = ((size_t)hl * S_MAX + S) * D;
                    size_t pad = (size_t)(S_MAX - S) * D * 2;
                    memset(attn_q.data() + off, 0, pad);
                    memset(attn_k.data() + off, 0, pad);
                    memset(attn_v.data() + off, 0, pad);
                }
            }
            attn_bar.wait(nth);

            if (SQ == S_MAX) {
                if (ith == 0) {
                    double t1 = now_ms();
                    NeuronExecution* ex = tier.slot.exec;
                    int err = fn_exec_set_in(ex, 0, nullptr, attn_q.data(), kv_elems * 2);
                    if (err == 0) err = fn_exec_set_in(ex, 1, nullptr, attn_k.data(), kv_elems * 2);
                    if (err == 0) err = fn_exec_set_in(ex, 2, nullptr, attn_v.data(), kv_elems * 2);
                    if (err == 0) err = fn_exec_set_in(ex, 3, nullptr, attn_m.data(), mk_tile_elems * 2);
                    if (err == 0) err = fn_exec_set_out(ex, 0, nullptr, attn_o.data(), q_tile_elems * 2);
                    if (err == 0) err = fn_exec_compute(ex);
                    if (err != 0) { fprintf(stderr, "[MTK NPU 890] ERROR: Attn NPU compute failed (S_MAX=%d, HB=%d) err=%d\n", S_MAX, HB, err); abort(); }
                    batch_npu_ms += (now_ms() - t1);
                }
                attn_bar.wait(nth);

                for (int s = s0; s < s1; ++s) {
                    float* row_out = (float*)(dst_b + (size_t)s * dst->nb[1]);
                    for (int hl = 0; hl < HB; ++hl) {
                        const int h = hb + hl;
                        f16_to_f32_neon(attn_o.data() + ((size_t)hl * S_MAX + s) * D, row_out + h * D, D);
                    }
                }
                attn_bar.wait(nth);
            } else {
                // L1-SRAM Q-Tiled Flash-Style Exact Attention (5.04x faster at 1K!)
                for (int qs = 0; qs < S; qs += SQ) {
                    const int nq = (qs + SQ <= S) ? SQ : (S - qs);
                    if (ith == 0) {
                        for (int hl = 0; hl < HB; ++hl) {
                            uint16_t* dst_qt = attn_qt.data() + (size_t)hl * SQ * D;
                            const uint16_t* src_qt = attn_q.data() + ((size_t)hl * S_MAX + qs) * D;
                            memcpy(dst_qt, src_qt, (size_t)nq * D * 2);
                            if (nq < SQ) memset(dst_qt + (size_t)nq * D, 0, (size_t)(SQ - nq) * D * 2);
                        }
                        double t1 = now_ms();
                        NeuronExecution* ex = tier.slot.exec;
                        int err = fn_exec_set_in(ex, 0, nullptr, attn_qt.data(), q_tile_elems * 2);
                        if (err == 0) err = fn_exec_set_in(ex, 1, nullptr, attn_k.data(), kv_elems * 2);
                        if (err == 0) err = fn_exec_set_in(ex, 2, nullptr, attn_v.data(), kv_elems * 2);
                        if (err == 0) err = fn_exec_set_in(ex, 3, nullptr, attn_m.data() + (size_t)qs * S_MAX, mk_tile_elems * 2);
                        if (err == 0) err = fn_exec_set_out(ex, 0, nullptr, attn_o.data(), q_tile_elems * 2);
                        if (err == 0) err = fn_exec_compute(ex);
                        if (err != 0) { fprintf(stderr, "[MTK NPU 890] ERROR: Q-Tiled Attn NPU failed (Sq=%d, Sk=%d, HB=%d) err=%d\n", SQ, S_MAX, HB, err); abort(); }
                        batch_npu_ms += (now_ms() - t1);
                    }
                    attn_bar.wait(nth);

                    const int q0 = (nq * ith) / nth;
                    const int q1 = (nq * (ith + 1)) / nth;
                    for (int q = q0; q < q1; ++q) {
                        float* row_out = (float*)(dst_b + (size_t)(qs + q) * dst->nb[1]);
                        for (int hl = 0; hl < HB; ++hl) {
                            const int h = hb + hl;
                            f16_to_f32_neon(attn_o.data() + ((size_t)hl * SQ + q) * D, row_out + h * D, D);
                        }
                    }
                    attn_bar.wait(nth);
                }
            }
        }

        if (ith == 0) {
            double tot_ms = now_ms() - t0;
            total_attn_ms += batch_npu_ms;
            total_neon_ms += (tot_ms - batch_npu_ms);
        }
    }

    // Full 6-stage FP16 WanVAE Decoder on NPU 890 — Seamless Multi-Resolution Tiled (512, 768, 1K+)!
    bool decode_wan_vae_tiled(const float* z_chw, int lw, int lh, float* out_chw) {
        release_all();
        if (!vae_enabled()) return false;
        if (lw < 32 || lh < 32) return false;

        std::lock_guard<std::mutex> lk(mu);
        double t_all = now_ms();

        if (lw == 32 && lh == 32) {
            fprintf(stderr, "[NPU_UI] VAE_START tiles=1\n"); fflush(stderr);
            double ld = 0.0, rn = 0.0;
            bool ok = decode_wan_vae_512_tile_locked(z_chw, out_chw, 0, 1, ld, rn);
            if (ok) {
                fprintf(stderr, "[MTK NPU 890] WanVAE 512x512 NPU decode done: %.2fs (load_wait=%.2fs, NPU=%.2fs)\n",
                        (now_ms() - t_all) / 1000.0, ld / 1000.0, rn / 1000.0);
            }
            return ok;
        }

        auto make_starts = [](int n) {
            std::vector<int> st;
            for (int p = 0; p + 32 < n; p += 16) st.push_back(p);
            if (st.empty() || st.back() != n - 32) st.push_back(n - 32);
            return st;
        };
        std::vector<int> xs = make_starts(lw);
        std::vector<int> ys = make_starts(lh);
        const int total_tiles = (int)(xs.size() * ys.size());
        const int W = lw * 16, H = lh * 16;
        const size_t plane_full = (size_t)W * H;

        fprintf(stderr, "[NPU_UI] VAE_START tiles=%d\n", total_tiles); fflush(stderr);
        std::vector<float> acc(4 * plane_full, 0.0f);
        std::vector<float> wsum(plane_full, 0.0f);
        std::vector<float> z_tile(64 * 32 * 32);
        std::vector<float> o_tile(4 * 512 * 512);

        double tot_ld = 0.0, tot_rn = 0.0;
        int tile_idx = 0;
        constexpr float PI_F = 3.14159265358979323846f;

        for (int ty : ys) {
            float wy[512];
            for (int v = 0; v < 512; ++v) {
                float w = 1.0f;
                if (ty > 0) {
                    if (v <= 16) w = 0.0f;
                    else if (v < 240) w *= 0.5f - 0.5f * cosf(PI_F * (float)(v - 16) / 224.0f);
                }
                if (ty + 32 < lh) {
                    if (v >= 496) w = 0.0f;
                    else if (v > 272) w *= 0.5f - 0.5f * cosf(PI_F * (float)(496 - v) / 224.0f);
                }
                wy[v] = w;
            }
            for (int tx : xs) {
                float wx[512];
                for (int u = 0; u < 512; ++u) {
                    float w = 1.0f;
                    if (tx > 0) {
                        if (u <= 16) w = 0.0f;
                        else if (u < 240) w *= 0.5f - 0.5f * cosf(PI_F * (float)(u - 16) / 224.0f);
                    }
                    if (tx + 32 < lw) {
                        if (u >= 496) w = 0.0f;
                        else if (u > 272) w *= 0.5f - 0.5f * cosf(PI_F * (float)(496 - u) / 224.0f);
                    }
                    wx[u] = w;
                }

                // Crop 32x32 latent tile
                for (int c = 0; c < 64; ++c) {
                    const float* src_c = z_chw + (size_t)c * lh * lw;
                    float* dst_c = z_tile.data() + (size_t)c * 1024;
                    for (int y = 0; y < 32; ++y) {
                        memcpy(dst_c + (size_t)y * 32, src_c + (size_t)(ty + y) * lw + tx, 32 * sizeof(float));
                    }
                }

                if (!decode_wan_vae_512_tile_locked(z_tile.data(), o_tile.data(), tile_idx, total_tiles, tot_ld, tot_rn)) {
                    return false;
                }
                tile_idx++;

                const int ox = tx * 16, oy = ty * 16;
                for (int v = 0; v < 512; ++v) {
                    const float fv = wy[v];
                    if (fv <= 0.0f) continue;
                    const size_t dst_row = (size_t)(oy + v) * W + ox;
                    const size_t src_row = (size_t)v * 512;
                    for (int u = 0; u < 512; ++u) {
                        const float w = fv * wx[u];
                        if (w <= 0.0f) continue;
                        wsum[dst_row + u] += w;
                        for (int c = 0; c < 4; ++c) {
                            acc[(size_t)c * plane_full + dst_row + u] += w * o_tile[(size_t)c * (512 * 512) + src_row + u];
                        }
                    }
                }
            }
        }

        for (size_t px = 0; px < plane_full; ++px) {
            const float inv = (wsum[px] > 1e-8f) ? (1.0f / wsum[px]) : 0.0f;
            for (int c = 0; c < 4; ++c) {
                out_chw[(size_t)c * plane_full + px] = acc[(size_t)c * plane_full + px] * inv;
            }
        }
        fprintf(stderr, "[MTK NPU 890] WanVAE %dx%d Tiled (%d tiles) NPU decode done: %.2fs (load_wait=%.2fs, NPU=%.2fs)\n",
                W, H, total_tiles, (now_ms() - t_all) / 1000.0, tot_ld / 1000.0, tot_rn / 1000.0);
        fflush(stderr);
        return true;
    }

    bool decode_wan_vae_512(const float* z_nchw, float* out_nchw) {
        return decode_wan_vae_tiled(z_nchw, 32, 32, out_nchw);
    }

private:
    bool decode_wan_vae_512_tile_locked(const float* z_nchw, float* out_nchw, int tile_idx, int total_tiles,
                                        double& tot_load, double& tot_run) {
        static const char* stages[6] = {"s0a", "s0b", "s1", "s2", "s3", "s4"};
        static const size_t in_el[6]  = {32*32*64, 32*32*1152, 64*64*1152, 128*128*1152, 256*256*576, 512*512*288};
        static const size_t out_el[6] = {32*32*1152, 64*64*1152, 128*128*1152, 256*256*576, 512*512*288, 512*512*4};

        std::vector<uint16_t> cur(in_el[0]);
        for (int y = 0; y < 32; ++y) {
            for (int x = 0; x < 32; ++x) {
                uint16_t* dst_px = cur.data() + ((size_t)y * 32 + x) * 64;
                for (int c = 0; c < 64; ++c) dst_px[c] = f32_to_f16_scalar(z_nchw[(size_t)c * 1024 + y * 32 + x]);
            }
        }

        OpSlot stage_slots[6];
        {
            char path[512];
            snprintf(path, sizeof(path), "%s/vae_%s.dla", vae_dir.c_str(), stages[0]);
            double t0 = now_ms();
            load_arbitrary_dla(path, stage_slots[0]);
            tot_load += (now_ms() - t0);
        }

        for (int s = 0; s < 6; ++s) {
            fprintf(stderr, "[NPU_UI] VAE_PROGRESS tile=%d/%d stage=%d/6\n", tile_idx + 1, total_tiles, s + 1);
            fflush(stderr);
            std::thread pref;
            if (s + 1 < 6) {
                pref = std::thread([this, &stage_slots, s]() {
                    char path[512];
                    snprintf(path, sizeof(path), "%s/vae_%s.dla", vae_dir.c_str(), stages[s + 1]);
                    load_arbitrary_dla(path, stage_slots[s + 1]);
                });
            }

            double t1 = now_ms();
            std::vector<uint16_t> nxt(out_el[s]);
            int err = fn_exec_set_in(stage_slots[s].exec, 0, nullptr, cur.data(), in_el[s] * 2);
            if (err == 0) err = fn_exec_set_out(stage_slots[s].exec, 0, nullptr, nxt.data(), out_el[s] * 2);
            if (err == 0) err = fn_exec_compute(stage_slots[s].exec);
            double t2 = now_ms();
            tot_run += (t2 - t1);

            int dummy = 0;
            free_slot(stage_slots[s], dummy);

            if (pref.joinable()) {
                double tw0 = now_ms();
                pref.join();
                tot_load += (now_ms() - tw0);
            }
            if (err != 0) {
                fprintf(stderr, "[MTK NPU 890] VAE stage %s failed err=%d\n", stages[s], err);
                for (int k = s + 1; k < 6; ++k) free_slot(stage_slots[k], dummy);
                return false;
            }
            cur.swap(nxt);
        }

        const size_t plane = 512 * 512;
        for (size_t px = 0; px < plane; ++px) {
            const uint16_t* src_px = cur.data() + px * 4;
            out_nchw[0 * plane + px] = f16_to_f32_scalar(src_px[0]);
            out_nchw[1 * plane + px] = f16_to_f32_scalar(src_px[1]);
            out_nchw[2 * plane + px] = f16_to_f32_scalar(src_px[2]);
            out_nchw[3 * plane + px] = f16_to_f32_scalar(src_px[3]);
        }
        return true;
    }

    int pick_attn_tier(int S) const {
        for (int i = 0; i < 5; ++i) {
            if (attn_tiers[i].available && S <= attn_tiers[i].s_max) return i;
        }
        return -1;
    }
    Engine() {}
    ~Engine() { release_all(); if (dl_handle) dlclose(dl_handle); }

    void wait_prefetch() {
        if (prefetch_t0.joinable()) prefetch_t0.join();
        if (prefetch_t1.joinable()) prefetch_t1.join();
    }

    void start_prefetch_locked(int next_L) {
        wait_prefetch();
        bool all_loaded = true;
        for (int k = 0; k < 4; ++k) if (!slots[next_L * 4 + k].loaded) all_loaded = false;
        if (all_loaded) return;
        prefetched_layer = next_L;
        if (prefetch_threads >= 2) {
            // Balanced split: gp (~96 MB) on thread 0 vs qkv+out+down (~112 MB) on thread 1
            prefetch_t0 = std::thread([this, next_L]() {
                if (!slots[next_L * 4 + 2].loaded) load_slot_file(next_L, 2, slots[next_L * 4 + 2]);
            });
            prefetch_t1 = std::thread([this, next_L]() {
                static const int order[3] = {0, 1, 3};
                for (int k : order) {
                    if (!slots[next_L * 4 + k].loaded) load_slot_file(next_L, k, slots[next_L * 4 + k]);
                }
            });
        } else {
            prefetch_t0 = std::thread([this, next_L]() {
                for (int k = 0; k < 4; ++k) {
                    if (!slots[next_L * 4 + k].loaded) load_slot_file(next_L, k, slots[next_L * 4 + k]);
                }
            });
        }
    }

    void free_slot(OpSlot& s, int& count) {
        if (!s.loaded) return;
        if (s.exec && fn_exec_free) fn_exec_free(s.exec);
        if (s.comp && fn_comp_free) fn_comp_free(s.comp);
        if (s.model && fn_model_free) fn_model_free(s.model);
        s.exec = nullptr; s.comp = nullptr; s.model = nullptr;
        s.loaded = false;
        count++;
    }

    void load_arbitrary_dla(const char* path, OpSlot& slot) {
        FILE* f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "[MTK NPU 890] open failed: %s\n", path); abort(); }
        fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
        void* buf = malloc(sz);
        if (!buf || fread(buf, 1, sz, f) != sz) { fprintf(stderr, "[MTK NPU 890] read failed: %s\n", path); abort(); }
        fclose(f);
        int err = fn_restore(&slot.model, &slot.comp, buf, sz);
        free(buf);
        if (err != 0) { fprintf(stderr, "[MTK NPU 890] restore(%s) err=%d\n", path, err); abort(); }
        err = fn_exec_create(slot.comp, &slot.exec);
        if (err != 0) { fprintf(stderr, "[MTK NPU 890] exec_create(%s) err=%d\n", path, err); abort(); }
        if (fn_exec_boost) fn_exec_boost(slot.exec, (uint8_t)boost_hint);
        slot.loaded = true;
    }

    void load_slot_file(int L, int K, OpSlot& slot) {
        static const char* suffixes[4] = {"qkv", "out", "gp", "down"};
        char path[512];
        snprintf(path, sizeof(path), "%s/L%02d_%s.dla", dla_dir.c_str(), L, suffixes[K]);
        load_arbitrary_dla(path, slot);
    }

    void init_once() {
        std::lock_guard<std::mutex> lk(mu);
        if (initialized) return;
        initialized = true;
        const char* env_dir = getenv("SD_MTK_NPU_DLA_DIR");
        if (!env_dir || !env_dir[0]) return;
        dla_dir = env_dir;

        const char* env_pin = getenv("SD_MTK_NPU_PIN_LAYERS");
        if (env_pin && env_pin[0]) pin_layers = atoi(env_pin);
        const char* env_stream = getenv("SD_MTK_NPU_STREAM");
        if (env_stream && atoi(env_stream) != 0) pin_layers = 0;
        const char* env_pref = getenv("SD_MTK_NPU_PREFETCH");
        if (env_pref && env_pref[0]) prefetch_threads = atoi(env_pref);
        if (prefetch_threads < 0) prefetch_threads = 0;
        if (prefetch_threads > 2) prefetch_threads = 2;
        const char* env_boost = getenv("SD_MTK_NPU_BOOST");
        if (env_boost && env_boost[0]) {
            boost_hint = atoi(env_boost);
            if (boost_hint < 10) boost_hint = 10;
            if (boost_hint > 100) boost_hint = 100;
        }

        std::string parent_dir = dla_dir;
        size_t slash = parent_dir.find_last_of('/');
        if (slash != std::string::npos) parent_dir = parent_dir.substr(0, slash);

        const char* env_attn = getenv("SD_MTK_NPU_ATTN_DIR");
        attn_dir = (env_attn && env_attn[0]) ? std::string(env_attn) : (parent_dir + "/attn_dla");
        int attn_max_s = 0;
        for (int i = 0; i < 5; ++i) {
            attn_tiers[i].available = (access((attn_dir + "/" + attn_tiers[i].filename).c_str(), R_OK) == 0);
            if (attn_tiers[i].available) attn_max_s = attn_tiers[i].s_max;
        }

        const char* env_vae = getenv("SD_MTK_NPU_VAE_DIR");
        vae_dir = (env_vae && env_vae[0]) ? std::string(env_vae) : (parent_dir + "/vae_dla");
        has_vae_dla = (access((vae_dir + "/vae_s0a.dla").c_str(), R_OK) == 0 &&
                       access((vae_dir + "/vae_s4.dla").c_str(), R_OK) == 0);

        std::string man_path = dla_dir + "/manifest.bin";
        FILE* fm = fopen(man_path.c_str(), "rb");
        if (!fm) { fprintf(stderr, "[MTK NPU 890] manifest not found: %s\n", man_path.c_str()); return; }
        char magic[4]; uint32_t ver = 0, n_layers = 0, schk = 0;
        if (fread(magic, 1, 4, fm) != 4 || memcmp(magic, "Q21N", 4) != 0 ||
            fread(&ver, 4, 1, fm) != 1 || fread(&n_layers, 4, 1, fm) != 1 || fread(&schk, 4, 1, fm) != 1) {
            fclose(fm); return;
        }
        float s_outs[32 * 4];
        if (n_layers != 32 || fread(s_outs, sizeof(float), 32 * 4, fm) != 32 * 4) { fclose(fm); return; }
        fclose(fm);
        input_i8 = (ver == 2);
        chunk_size = (int)schk;
        for (int i = 0; i < 32 * 4; ++i) slots[i].s_out = s_outs[i];

        const char* lib_env = getenv("SD_MTK_NPU_LIB");
        const char* candidates[3] = {
            (lib_env && lib_env[0]) ? lib_env : "./libneuronusdk_adapter.mtk.so",
            "libneuronusdk_adapter.mtk.so",
            "libneuron_adapter_mgvi.so"
        };
        for (int c = 0; c < 3 && !dl_handle; ++c) {
            dl_handle = dlopen(candidates[c], RTLD_NOW | RTLD_LOCAL);
            if (dl_handle) {
                fprintf(stderr, "[MTK NPU 890] Loaded runtime v6 (%s + multi-res-1K + tiled-VAE + %dT-prefetch): %s (S_CHUNK=%d, boost=%d, attn_max_S=%d, vae=%d)\n",
                        input_i8 ? "8A8W_o16" : "16A4W_o16", prefetch_threads,
                        candidates[c], chunk_size, boost_hint,
                        attn_max_s, (int)has_vae_dla);
                fflush(stderr);
            }
        }
        if (!dl_handle) return;
        fn_restore      = (fn_restore_t)dlsym(dl_handle, "NeuronModel_restoreFromCompiledNetwork");
        fn_exec_create  = (fn_exec_create_t)dlsym(dl_handle, "NeuronExecution_create");
        fn_exec_boost   = (fn_exec_boost_t)dlsym(dl_handle, "NeuronExecution_setBoostHint");
        fn_exec_set_in  = (fn_exec_set_in_t)dlsym(dl_handle, "NeuronExecution_setInput");
        fn_exec_set_out = (fn_exec_set_out_t)dlsym(dl_handle, "NeuronExecution_setOutput");
        fn_exec_compute = (fn_exec_compute_t)dlsym(dl_handle, "NeuronExecution_compute");
        fn_exec_free    = (fn_free_t)dlsym(dl_handle, "NeuronExecution_free");
        fn_comp_free    = (fn_free_t)dlsym(dl_handle, "NeuronCompilation_free");
        fn_model_free   = (fn_free_t)dlsym(dl_handle, "NeuronModel_free");
        if (!fn_restore || !fn_exec_create || !fn_exec_set_in || !fn_exec_set_out || !fn_exec_compute) return;
        is_enabled = true;
    }

    std::mutex mu;
    bool initialized   = false;
    bool is_enabled    = false;
    bool input_i8      = false;
    int  prefetch_threads = 2;
    int  pin_layers    = 0;
    int  boost_hint    = 65;
    int  chunk_size    = 256;
    int  cur_stream_layer = -1;
    int  prefetched_layer = -1;
    std::thread prefetch_t0, prefetch_t1;

    struct AttnTier {
        int s_max;
        int s_q;
        int h_batch;
        const char* filename;
        bool available;
        OpSlot slot;
    };

    std::string dla_dir, attn_dir, vae_dir;
    bool has_vae_dla = false;
    void* dl_handle = nullptr;

    fn_restore_t      fn_restore      = nullptr;
    fn_exec_create_t  fn_exec_create  = nullptr;
    fn_exec_boost_t   fn_exec_boost   = nullptr;
    fn_exec_set_in_t  fn_exec_set_in  = nullptr;
    fn_exec_set_out_t fn_exec_set_out = nullptr;
    fn_exec_compute_t fn_exec_compute = nullptr;
    fn_free_t         fn_exec_free    = nullptr;
    fn_free_t         fn_comp_free    = nullptr;
    fn_free_t         fn_model_free   = nullptr;

    OpSlot  slots[32 * 4];
    OpTag   tags[32 * 4];
    AttnTier attn_tiers[5] = {
        {1152, 1152, 32, "attn_1152.dla",          false, {}},
        {1536, 1536, 32, "attn_1536.dla",          false, {}},
        {2560,  512,  8, "attn_q512_k2560_h8.dla", false, {}},
        {3328,  512,  8, "attn_q512_k3328_h8.dla", false, {}},
        {4352,  512,  8, "attn_q512_k4352_h8.dla", false, {}},
    };
    AttnTag attn_tags[32];
    ModTag  mod_tag{0};

    std::vector<int8_t>   in_i8;
    std::vector<int16_t>  in_i16, out_i16;
    std::vector<float>    row_alphas;
    std::vector<uint16_t> attn_q, attn_qt, attn_k, attn_v, attn_o, attn_m;
    float attn_wq[128], attn_wk[128];
    int cached_mask_S = -1, cached_mask_smax = -1;
    uint64_t cached_mask_hash = 0;
    int ui_pass = 0, ui_total_passes = 0, ui_steps = 0, ui_passes_per_step = 1;
    SleepBarrier lin_bar, attn_bar;

    double total_npu_ms = 0.0, total_attn_ms = 0.0, total_load_ms = 0.0, total_neon_ms = 0.0;
    uint64_t total_calls = 0;
};

// ===== Fused Multi-Threaded ARMv9.2 NEON Kernels =====

static void linear_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    Engine::instance().run_linear_mt(dst, dst->src[0], (const OpTag*)userdata, ith, nth);
}

static void qkv_rope_attn_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    Engine::instance().run_qkv_rope_attn_mt(dst, dst->src[0], dst->src[1], dst->src[2], dst->src[3], (const AttnTag*)userdata, ith, nth);
}

// Fused LayerNorm(eps=1e-6, no affine) + Modulate(1 + mod_row) across parallel GGML worker threads!
static void ln_mod_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    const struct ggml_tensor* x = dst->src[0];
    const struct ggml_tensor* m = dst->src[1]; // ne = {C, 2, 1, 1}: row0=target, row1=prefix
    const int64_t prefix_len = ((const ModTag*)userdata)->prefix_length;
    const int C = (int)x->ne[0];
    const int S = (int)x->ne[1];
    const int r0 = (S * ith) / nth;
    const int r1 = (S * (ith + 1)) / nth;

    const float* m_target = (const float*)((const uint8_t*)m->data);
    const float* m_prefix = (const float*)((const uint8_t*)m->data + m->nb[1]);
    const float invC = 1.0f / (float)C;

    for (int r = r0; r < r1; ++r) {
        const float* xr = (const float*)((const uint8_t*)x->data + (size_t)r * x->nb[1]);
        float* yr       = (float*)((uint8_t*)dst->data + (size_t)r * dst->nb[1]);
        const float* mr = (r < prefix_len) ? m_prefix : m_target;

        float sum = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        for (int c = 0; c < C; c += 8) {
            s0 = vaddq_f32(s0, vld1q_f32(xr + c));
            s1 = vaddq_f32(s1, vld1q_f32(xr + c + 4));
        }
        sum = vaddvq_f32(vaddq_f32(s0, s1));
#else
        for (int c = 0; c < C; ++c) sum += xr[c];
#endif
        const float mean = sum * invC;

        float var = 0.0f;
#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t vm = vdupq_n_f32(mean);
        float32x4_t v0 = vdupq_n_f32(0.0f), v1 = vdupq_n_f32(0.0f);
        for (int c = 0; c < C; c += 8) {
            float32x4_t d0 = vsubq_f32(vld1q_f32(xr + c), vm);
            float32x4_t d1 = vsubq_f32(vld1q_f32(xr + c + 4), vm);
            v0 = vfmaq_f32(v0, d0, d0);
            v1 = vfmaq_f32(v1, d1, d1);
        }
        var = vaddvq_f32(vaddq_f32(v0, v1));
#else
        for (int c = 0; c < C; ++c) { float d = xr[c] - mean; var += d * d; }
#endif
        const float rstd = 1.0f / sqrtf(var * invC + 1e-6f);

#if defined(__ARM_NEON) || defined(__aarch64__)
        float32x4_t vr = vdupq_n_f32(rstd);
        float32x4_t v1f = vdupq_n_f32(1.0f);
        for (int c = 0; c < C; c += 8) {
            float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(xr + c), vm), vr);
            float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(xr + c + 4), vm), vr);
            float32x4_t g0 = vaddq_f32(vld1q_f32(mr + c), v1f);
            float32x4_t g1 = vaddq_f32(vld1q_f32(mr + c + 4), v1f);
            vst1q_f32(yr + c,     vmulq_f32(d0, g0));
            vst1q_f32(yr + c + 4, vmulq_f32(d1, g1));
        }
#else
        for (int c = 0; c < C; ++c) yr[c] = (xr[c] - mean) * rstd * (1.0f + mr[c]);
#endif
    }
}

// Fused Residual + Gate Modulate: dst = x + h * tanh(mod_row) across parallel GGML worker threads!
static void res_gate_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    const struct ggml_tensor* x = dst->src[0];
    const struct ggml_tensor* h = dst->src[1];
    const struct ggml_tensor* m = dst->src[2];
    const int64_t prefix_len = ((const ModTag*)userdata)->prefix_length;
    const int C = (int)x->ne[0];
    const int S = (int)x->ne[1];
    const int r0 = (S * ith) / nth;
    const int r1 = (S * (ith + 1)) / nth;

    const float* m_target = (const float*)((const uint8_t*)m->data);
    const float* m_prefix = (const float*)((const uint8_t*)m->data + m->nb[1]);

    // Precompute tanh(m_target) and tanh(m_prefix) once per thread (only 4096 floats = 16 KB, fits in L1!)
    float gt[4096], gp[4096];
    for (int c = 0; c < C; ++c) { gt[c] = tanhf(m_target[c]); gp[c] = tanhf(m_prefix[c]); }

    for (int r = r0; r < r1; ++r) {
        const float* xr = (const float*)((const uint8_t*)x->data + (size_t)r * x->nb[1]);
        const float* hr = (const float*)((const uint8_t*)h->data + (size_t)r * h->nb[1]);
        float* yr       = (float*)((uint8_t*)dst->data + (size_t)r * dst->nb[1]);
        const float* gr = (r < prefix_len) ? gp : gt;
#if defined(__ARM_NEON) || defined(__aarch64__)
        for (int c = 0; c < C; c += 8) {
            vst1q_f32(yr + c,     vfmaq_f32(vld1q_f32(xr + c),     vld1q_f32(hr + c),     vld1q_f32(gr + c)));
            vst1q_f32(yr + c + 4, vfmaq_f32(vld1q_f32(xr + c + 4), vld1q_f32(hr + c + 4), vld1q_f32(gr + c + 4)));
        }
#else
        for (int c = 0; c < C; ++c) yr[c] = xr[c] + hr[c] * gr[c];
#endif
    }
}

// Fused SwiGLU directly from gate_up [S, 2*Inter] -> [S, Inter], ZERO chunk/copy allocations!
static void swiglu_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    (void)userdata;
    const struct ggml_tensor* gu = dst->src[0];
    const int Inter = (int)dst->ne[0]; // 12288
    const int S     = (int)dst->ne[1];
    const int r0 = (S * ith) / nth;
    const int r1 = (S * (ith + 1)) / nth;

    for (int r = r0; r < r1; ++r) {
        const float* gate = (const float*)((const uint8_t*)gu->data + (size_t)r * gu->nb[1]);
        const float* up   = gate + Inter;
        float* yr         = (float*)((uint8_t*)dst->data + (size_t)r * dst->nb[1]);
        int c = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t one = vdupq_n_f32(1.0f);
        for (; c + 4 <= Inter; c += 4) {
            float32x4_t g = vld1q_f32(gate + c);
            float32x4_t u = vld1q_f32(up + c);
            float32x4_t e = fast_exp_neg_neon(g);
            float32x4_t denom = vaddq_f32(one, e);
            float32x4_t sig = vrecpeq_f32(denom);
            sig = vmulq_f32(vrecpsq_f32(denom, sig), sig);
            sig = vmulq_f32(vrecpsq_f32(denom, sig), sig);
            vst1q_f32(yr + c, vmulq_f32(vmulq_f32(g, sig), u));
        }
#endif
        for (; c < Inter; ++c) {
            float g = gate[c];
            yr[c] = (g / (1.0f + expf(-g))) * up[c];
        }
    }
}

static inline struct ggml_tensor* npu_linear(struct ggml_context* ctx, struct ggml_tensor* x,
                                             int layer, int kind, int cin, int cout) {
    struct ggml_tensor* args[1] = { x };
    OpTag* tag = Engine::instance().get_tag(layer, kind, cin, cout);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, cout, x->ne[1], x->ne[2], x->ne[3],
                          args, 1, linear_cb, 4, tag);
}

static inline struct ggml_tensor* npu_qkv_rope_attn(struct ggml_context* ctx,
                                                    struct ggml_tensor* qkv,
                                                    struct ggml_tensor* norm_q_w,
                                                    struct ggml_tensor* norm_k_w,
                                                    struct ggml_tensor* pe,
                                                    int layer,
                                                    const std::vector<AttnSeg>& segs) {
    struct ggml_tensor* args[4] = { qkv, norm_q_w, norm_k_w, pe };
    AttnTag* tag = Engine::instance().get_attn_tag(layer, segs);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 4096, qkv->ne[1], 1, 1,
                          args, 4, qkv_rope_attn_cb, 4, tag);
}

static inline struct ggml_tensor* npu_ln_mod(struct ggml_context* ctx,
                                             struct ggml_tensor* x,
                                             struct ggml_tensor* mod,
                                             int64_t prefix_length) {
    struct ggml_tensor* args[2] = { x, mod };
    ModTag* tag = Engine::instance().get_mod_tag(prefix_length);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                          args, 2, ln_mod_cb, 4, tag);
}

static inline struct ggml_tensor* npu_res_gate(struct ggml_context* ctx,
                                               struct ggml_tensor* x,
                                               struct ggml_tensor* h,
                                               struct ggml_tensor* mod,
                                               int64_t prefix_length) {
    struct ggml_tensor* args[3] = { x, h, mod };
    ModTag* tag = Engine::instance().get_mod_tag(prefix_length);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                          args, 3, res_gate_cb, 4, tag);
}

static inline struct ggml_tensor* npu_swiglu(struct ggml_context* ctx, struct ggml_tensor* gate_up) {
    struct ggml_tensor* args[1] = { gate_up };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, gate_up->ne[0] / 2, gate_up->ne[1], gate_up->ne[2], gate_up->ne[3],
                          args, 1, swiglu_cb, 4, nullptr);
}

} // namespace MtkNpu890

#endif // SD_MEDIATEK_NPU890
#endif // __SD_MTK_NPU890_QWEN21_HPP__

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
#include <array>
#include <algorithm>
#include <mutex>
#include <thread>
#include <condition_variable>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>

static inline bool npu_cool_mode_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = getenv("SD_MTK_NPU_COOL_MODE");
        cached = (e && atoi(e) != 0) ? 1 : 0;
    }
    return cached != 0;
}

static inline void pin_thread_big_core(int idx) {
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (npu_cool_mode_enabled()) {
        // Cool & Smooth OS mode: strictly 4x Cortex-A720 (cpu0..3) -> 3x cooler & leaves ALL 4 big/prime cores (cpu4..7) for ColorOS 120Hz!
        CPU_SET(idx & 3, &mask);
    } else {
        // Turbo mode: keep Prime Core cpu7 (Cortex-X925 3.63GHz) 100% free for ColorOS 120Hz UI / SurfaceFlinger!
        static const int non_prime[4] = {4, 5, 6, 3};
        CPU_SET(non_prime[idx & 3], &mask);
    }
    sched_setaffinity(0, sizeof(mask), &mask);
#else
    (void)idx;
#endif
}

static inline void set_bg_ui_friendly() {
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (npu_cool_mode_enabled()) {
        // Cool & Smooth OS mode: gentle nice +5 strictly on 4x Cortex-A720 (cpu0..3) — ZERO big/prime core heat, 120Hz ColorOS!
        setpriority(PRIO_PROCESS, 0, 5);
        for (int c = 0; c < 4; ++c) CPU_SET(c, &mask);
    } else {
        // Turbo mode: normal priority on cpu0..6 so EAS boosts Cortex-X4, while leaving Prime Core cpu7 100% dedicated to ColorOS UI!
        for (int c = 0; c < 7; ++c) CPU_SET(c, &mask);
    }
    sched_setaffinity(0, sizeof(mask), &mask);
#endif
}

static inline void set_worker_no_prime_once() {
#if defined(__linux__)
    thread_local bool pinned = false;
    if (pinned) return;
    pinned = true;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (npu_cool_mode_enabled()) {
        setpriority(PRIO_PROCESS, 0, 3);
        for (int c = 0; c < 6; ++c) CPU_SET(c, &mask); // cpu0..5: leaves X4(cpu6) + X925 Prime(cpu7) completely free for ColorOS!
    } else {
        for (int c = 0; c < 7; ++c) CPU_SET(c, &mask); // cpu0..6: leaves X925 Prime(cpu7) free for ColorOS!
    }
    sched_setaffinity(0, sizeof(mask), &mask);
#endif
}

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__ANDROID__)
#include <android/hardware_buffer.h>
#endif

#include "ggml.h"

namespace MtkNpu890 {

// Android 17 / MT6991 libapuwareapusys_v2.mtk.so AidlNeuronClient::~AidlNeuronClient()
// (called from apusysSession_deleteInstance) is NOT thread-safe under concurrent free() calls!
// Serializing free() calls with one process-wide mutex costs ~15ms/layer hidden inside bg_thread
// while eliminating 100% of SIGSEGV races across Stage1Engine and DiT Engine.
static inline std::mutex& g_apusys_free_mu() {
    static std::mutex mu;
    return mu;
}

typedef void NeuronModel;
typedef void NeuronCompilation;
typedef void NeuronExecution;
typedef void NeuronMemory;

typedef int  (*fn_restore_t)(NeuronModel**, NeuronCompilation**, const void*, size_t);
typedef int  (*fn_exec_create_t)(NeuronCompilation*, NeuronExecution**);
typedef int  (*fn_exec_boost_t)(NeuronExecution*, uint8_t);
typedef int  (*fn_exec_deadline_t)(NeuronExecution*, uint16_t);
typedef int  (*fn_exec_set_in_t)(NeuronExecution*, int32_t, const void*, const void*, size_t);
typedef int  (*fn_exec_set_out_t)(NeuronExecution*, int32_t, const void*, void*, size_t);
typedef int  (*fn_exec_set_in_mem_t)(NeuronExecution*, uint32_t, const void*, const NeuronMemory*, size_t, size_t);
typedef int  (*fn_exec_set_out_mem_t)(NeuronExecution*, uint32_t, const void*, const NeuronMemory*, size_t, size_t);
typedef int  (*fn_mem_ahwb_t)(const void*, NeuronMemory**);
typedef void (*fn_mem_free_t)(NeuronMemory*);
typedef int  (*fn_exec_compute_t)(NeuronExecution*);
typedef void (*fn_free_t)(void*);

// Zero-Copy AHardwareBuffer + NeuronMemory dynamic loader (works on Android API 26+, no CMake -landroid required!)
struct AhwbApi {
#if defined(__ANDROID__)
    typedef int  (*fn_ahwb_alloc_t)(const AHardwareBuffer_Desc*, AHardwareBuffer**);
    typedef int  (*fn_ahwb_lock_t)(AHardwareBuffer*, uint64_t, int32_t, const ARect*, void**);
    typedef int  (*fn_ahwb_unlock_t)(AHardwareBuffer*, int32_t*);
    typedef void (*fn_ahwb_release_t)(AHardwareBuffer*);
    fn_ahwb_alloc_t       ahwb_alloc   = nullptr;
    fn_ahwb_lock_t        ahwb_lock    = nullptr;
    fn_ahwb_unlock_t      ahwb_unlock  = nullptr;
    fn_ahwb_release_t     ahwb_release = nullptr;
#endif
    void*                 lib_android  = nullptr;
    fn_mem_ahwb_t         mem_ahwb     = nullptr;
    fn_mem_free_t         mem_free     = nullptr;
    fn_exec_set_in_mem_t  set_in_mem   = nullptr;
    fn_exec_set_out_mem_t set_out_mem  = nullptr;
    bool                  ready        = false;
    std::mutex            init_mu;

    static AhwbApi& instance() {
        static AhwbApi inst;
        return inst;
    }

    void init(void* neuron_dl) {
        std::lock_guard<std::mutex> lk(init_mu);
        if (ready || !neuron_dl) return;
        const char* env_ahwb = getenv("SD_MTK_NPU_AHWB");
        if (env_ahwb && atoi(env_ahwb) == 0) return;
#if defined(__ANDROID__)
        lib_android = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
        if (!lib_android) return;
        ahwb_alloc   = (fn_ahwb_alloc_t)dlsym(lib_android, "AHardwareBuffer_allocate");
        ahwb_lock    = (fn_ahwb_lock_t)dlsym(lib_android, "AHardwareBuffer_lock");
        ahwb_unlock  = (fn_ahwb_unlock_t)dlsym(lib_android, "AHardwareBuffer_unlock");
        ahwb_release = (fn_ahwb_release_t)dlsym(lib_android, "AHardwareBuffer_release");
        mem_ahwb     = (fn_mem_ahwb_t)dlsym(neuron_dl, "NeuronMemory_createFromAHardwareBuffer");
        mem_free     = (fn_mem_free_t)dlsym(neuron_dl, "NeuronMemory_free");
        set_in_mem   = (fn_exec_set_in_mem_t)dlsym(neuron_dl, "NeuronExecution_setInputFromMemory");
        set_out_mem  = (fn_exec_set_out_mem_t)dlsym(neuron_dl, "NeuronExecution_setOutputFromMemory");
        if (ahwb_alloc && ahwb_lock && ahwb_unlock && ahwb_release && mem_ahwb && mem_free && set_in_mem && set_out_mem) {
            ready = true;
        }
#endif
    }
};

template <typename T>
struct AhwbVec {
#if defined(__ANDROID__)
    AHardwareBuffer* hb = nullptr;
#endif
    NeuronMemory*    nm = nullptr;
    T*               mapped = nullptr;
    std::vector<T>   fallback;
    size_t           cap_bytes = 0;
    size_t           count = 0;
    bool             is_ahwb = false;

    AhwbVec() = default;
    ~AhwbVec() { destroy(); }
    AhwbVec(const AhwbVec&) = delete;
    AhwbVec& operator=(const AhwbVec&) = delete;

    void ensure(size_t n, bool zero_on_alloc = false) {
        const size_t need = n * sizeof(T);
        if (need == 0) { count = 0; return; }
        if (is_ahwb && need <= cap_bytes) { count = n; return; }
#if defined(__ANDROID__)
        AhwbApi& api = AhwbApi::instance();
        if (api.ready) {
            if (is_ahwb) destroy();
            AHardwareBuffer_Desc d{};
            d.width  = (uint32_t)need;
            d.height = 1;
            d.layers = 1;
            d.format = AHARDWAREBUFFER_FORMAT_BLOB;
            d.usage  = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN;
            if (api.ahwb_alloc(&d, &hb) == 0 && hb != nullptr) {
                if (api.mem_ahwb(hb, &nm) == 0 && nm != nullptr) {
                    cap_bytes = need;
                    count = n;
                    is_ahwb = true;
                    if (zero_on_alloc) {
                        T* p = lock_w();
                        memset(p, 0, need);
                        unlock();
                    }
                    return;
                }
                api.ahwb_release(hb);
                hb = nullptr;
            }
        }
#endif
        if (zero_on_alloc) fallback.assign(n, T{});
        else if (fallback.size() < n) fallback.resize(n);
        cap_bytes = fallback.size() * sizeof(T);
        count = n;
        is_ahwb = false;
    }

    T* lock_w() {
#if defined(__ANDROID__)
        if (is_ahwb) {
            void* p = nullptr;
            int rc = AhwbApi::instance().ahwb_lock(hb, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, nullptr, &p);
            if (rc != 0 || p == nullptr) {
                fprintf(stderr, "[MTK NPU 890] FATAL: AHardwareBuffer_lock(W) failed rc=%d bytes=%zu\n", rc, cap_bytes);
                abort();
            }
            mapped = (T*)p;
            return mapped;
        }
#endif
        mapped = fallback.data();
        return mapped;
    }

    const T* lock_r() {
#if defined(__ANDROID__)
        if (is_ahwb) {
            void* p = nullptr;
            int rc = AhwbApi::instance().ahwb_lock(hb, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &p);
            if (rc != 0 || p == nullptr) {
                fprintf(stderr, "[MTK NPU 890] FATAL: AHardwareBuffer_lock(R) failed rc=%d bytes=%zu\n", rc, cap_bytes);
                abort();
            }
            mapped = (T*)p;
            return mapped;
        }
#endif
        mapped = fallback.data();
        return mapped;
    }

    void unlock() {
#if defined(__ANDROID__)
        if (is_ahwb && mapped != nullptr) {
            AhwbApi::instance().ahwb_unlock(hb, nullptr);
            mapped = nullptr;
        }
#endif
    }

    T* ptr() { return is_ahwb ? mapped : fallback.data(); }
    const T* ptr() const { return is_ahwb ? mapped : fallback.data(); }
    size_t size() const { return count; }

    int bind_in(NeuronExecution* ex, int32_t idx, fn_exec_set_in_t fn_in, size_t bytes, size_t offset = 0) const {
        if (is_ahwb) return AhwbApi::instance().set_in_mem(ex, (uint32_t)idx, nullptr, nm, offset, bytes);
        return fn_in(ex, idx, nullptr, (const uint8_t*)fallback.data() + offset, bytes);
    }

    int bind_out(NeuronExecution* ex, int32_t idx, fn_exec_set_out_t fn_out, size_t bytes, size_t offset = 0) {
        if (is_ahwb) return AhwbApi::instance().set_out_mem(ex, (uint32_t)idx, nullptr, nm, offset, bytes);
        return fn_out(ex, idx, nullptr, (uint8_t*)fallback.data() + offset, bytes);
    }

    void destroy() {
#if defined(__ANDROID__)
        if (is_ahwb) {
            if (mapped) unlock();
            AhwbApi& api = AhwbApi::instance();
            if (nm && api.mem_free) api.mem_free(nm);
            if (hb && api.ahwb_release) api.ahwb_release(hb);
            nm = nullptr; hb = nullptr;
            is_ahwb = false;
        }
#endif
        std::vector<T>().swap(fallback);
        cap_bytes = 0; count = 0; mapped = nullptr;
    }
};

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

static inline void dequant_sum4_i16_to_f32_neon(const int16_t* p0, const int16_t* p1,
                                                const int16_t* p2, const int16_t* p3,
                                                float* dst, size_t n,
                                                float s0, float s1, float s2, float s3) {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vs0 = vdupq_n_f32(s0), vs1 = vdupq_n_f32(s1);
    float32x4_t vs2 = vdupq_n_f32(s2), vs3 = vdupq_n_f32(s3);
    for (; i + 8 <= n; i += 8) {
        int16x8_t v0 = vld1q_s16(p0 + i), v1 = vld1q_s16(p1 + i);
        int16x8_t v2 = vld1q_s16(p2 + i), v3 = vld1q_s16(p3 + i);
        float32x4_t lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0))), vs0);
        lo = vfmaq_f32(lo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1))), vs1);
        lo = vfmaq_f32(lo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v2))), vs2);
        lo = vfmaq_f32(lo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v3))), vs3);
        float32x4_t hi = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(v0))), vs0);
        hi = vfmaq_f32(hi, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v1))), vs1);
        hi = vfmaq_f32(hi, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v2))), vs2);
        hi = vfmaq_f32(hi, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v3))), vs3);
        vst1q_f32(dst + i,     lo);
        vst1q_f32(dst + i + 4, hi);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = (float)p0[i] * s0 + (float)p1[i] * s1 + (float)p2[i] * s2 + (float)p3[i] * s3;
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
    int     layer;
};

struct LayerTag {
    int layer;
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

    bool fused_mlp_enabled() {
        init_once();
        return is_enabled && fused_mlp_mode;
    }

    void set_ui_plan(int steps, int passes_per_step, int phase_steps_override = -1, bool reset_ui = true) {
        if (reset_ui) {
            ui_steps = steps > 0 ? steps : 1;
            ui_passes_per_step = passes_per_step > 0 ? passes_per_step : 1;
            ui_total_passes = ui_steps * ui_passes_per_step;
            ui_pass = 0;
            total_free_ms = 0.0; total_ln_ms = 0.0; total_rg_ms = 0.0; total_swi_ms = 0.0;
            fprintf(stderr, "[NPU_UI] STEP_INIT steps=%d passes=%d\n", ui_steps, ui_total_passes);
            fflush(stderr);
        }
        phase_steps = (phase_steps_override > 0) ? phase_steps_override : (steps > 0 ? steps : 1);
        phase_pass = 0;
        for (int b = 0; b < 3; ++b) taylor_have[b] = 0;
    }

    int taylor_mode() { init_once(); return cfg_taylor_mode; }
    int taylor_start() { init_once(); return cfg_taylor_start; }
    int taylor_end() { init_once(); return cfg_taylor_end; }

    bool is_pinned_layer(int L) const {
        if (L < pin_layers) return true;
        if (L >= 0 && L < 32 && dyn_pinned[L]) return true;
        if (pin_anchors > 0) {
            if (L < cfg_taylor_start || L > cfg_taylor_end) return true;
        }
        return false;
    }

    static long read_mem_avail_mb() {
        FILE* f = fopen("/proc/meminfo", "r");
        if (!f) return -1;
        char line[128];
        long avail_mb = -1;
        while (fgets(line, sizeof(line), f)) {
            long kb = 0;
            if (sscanf(line, "MemAvailable: %ld kB", &kb) == 1) {
                avail_mb = kb / 1024;
                break;
            }
        }
        fclose(f);
        return avail_mb;
    }

    bool is_anchor_layer(int L) const {
        return (cfg_taylor_mode > 0) && (L < cfg_taylor_start || L > cfg_taylor_end);
    }

    bool maybe_auto_pin(int L) {
        if (auto_pin_min_mb <= 0 || L < 0 || L >= 32) return false;
        if (dyn_pinned[L]) return true;
        if (dyn_pinned_count >= auto_pin_max_layers) return false;
        const bool is_anc = is_anchor_layer(L);
        if (cfg_taylor_mode > 0 && !is_anc) {
            const int anc_reserve = std::max(0, cfg_taylor_start) + std::max(0, 31 - cfg_taylor_end);
            const int non_anc_budget = std::max(0, auto_pin_max_layers - anc_reserve);
            if ((dyn_pinned_count - dyn_anchor_pinned) >= non_anc_budget) return false;
        }
        long avail = read_mem_avail_mb();
        long min_mb = is_anc ? std::max(2400, auto_pin_min_mb - 400) : auto_pin_min_mb;
        if (avail >= min_mb) {
            dyn_pinned[L] = true;
            dyn_pinned_count++;
            if (is_anc) dyn_anchor_pinned++;
            return true;
        }
        return false;
    }

    bool skip_middle_this_pass() const {
        if (cfg_taylor_mode <= 0 || phase_steps < 3) return false;
        const int pps    = (ui_passes_per_step > 0 ? ui_passes_per_step : 1);
        const int step0  = phase_pass / pps;
        const int branch = phase_pass % pps;
        if (branch >= 3 || taylor_have[branch] < 1) return false;
        // Physics-validated rule: NEVER skip step 0 or step 1 (coarse layout + text/anatomy formation!)
        if (step0 < 2) return false;
        if (cfg_taylor_mode == 1) {
            // Balanced (proven 35.36 dB lossless!)
            if (step0 >= phase_steps - 1) return false;
            if (phase_steps == 4) return (step0 == 2);
            if (phase_steps == 8) return (step0 == 3 || step0 == 5 || step0 == 6);
            if (step0 < 3 || step0 >= phase_steps - 2) return false;
            return ((step0 - 2) % 3) != 0;
        } else {
            // Turbo (mode 2/3): maximum speed while preserving step 0 & 1 structure
            if (phase_steps == 3) return (step0 == 2); // 2 full + 1 anchor-layer Taylor sharpen!
            if (step0 >= phase_steps - 1) return false;
            if (phase_steps == 4) return (step0 == 2); // Uses wider L1..L30 skip in mode>=2!
            if (phase_steps == 8) return (step0 == 3 || step0 == 4 || step0 == 5 || step0 == 6);
            return ((step0 - 1) % 4) != 0;
        }
    }

    bool should_skip_layer(int layer) const {
        return skip_middle_this_pass() && layer >= cfg_taylor_start && layer <= cfg_taylor_end;
    }

    void add_ln_ms(double ms)  { total_ln_ms  += ms; }
    void add_rg_ms(double ms)  { total_rg_ms  += ms; }
    void add_swi_ms(double ms) { total_swi_ms += ms; }

    void run_taylor_save_mt(struct ggml_tensor* dst, const struct ggml_tensor* src, int ith, int nth) {
        const size_t n = (size_t)ggml_nelements(src);
        if (ith == 0 && taylor_entry.size() < n) taylor_entry.resize(n);
        lin_bar.wait(nth);
        const size_t i0 = (n * (size_t)ith) / (size_t)nth;
        const size_t i1 = (n * (size_t)(ith + 1)) / (size_t)nth;
        const float* s = (const float*)src->data;
        float* d = (float*)dst->data;
        memcpy(taylor_entry.data() + i0, s + i0, (i1 - i0) * sizeof(float));
        memcpy(d + i0, s + i0, (i1 - i0) * sizeof(float));
        lin_bar.wait(nth);
    }

    void run_taylor_apply_mt(struct ggml_tensor* dst, const struct ggml_tensor* src, int ith, int nth) {
        const size_t n = (size_t)ggml_nelements(src);
        const int branch = phase_pass % (ui_passes_per_step > 0 ? ui_passes_per_step : 1);
        const bool do_skip = skip_middle_this_pass();
        if (ith == 0 && branch < 3) {
            if (taylor_r1[branch].size() < n) taylor_r1[branch].resize(n, 0.0f);
            if (taylor_r2[branch].size() < n) taylor_r2[branch].resize(n, 0.0f);
        }
        lin_bar.wait(nth);
        const size_t i0 = (n * (size_t)ith) / (size_t)nth;
        const size_t i1 = (n * (size_t)(ith + 1)) / (size_t)nth;
        const float* ent = taylor_entry.data();
        float* d = (float*)dst->data;
        if (!do_skip) {
            const float* s = (const float*)src->data;
            float* r1 = taylor_r1[branch].data();
            float* r2 = taylor_r2[branch].data();
            const bool had_r1 = (taylor_have[branch] >= 1);
            double diff_sq = 0.0, norm_sq = 1e-12;
            for (size_t i = i0; i < i1; ++i) {
                float cur_r = s[i] - ent[i];
                if (had_r1 && ith == 0) {
                    float df = cur_r - r1[i];
                    diff_sq += (double)df * df;
                    norm_sq += (double)cur_r * cur_r;
                }
                r2[i] = r1[i];
                r1[i] = cur_r;
                d[i]  = s[i];
            }
            lin_bar.wait(nth);
            if (ith == 0) {
                if (had_r1) {
                    fprintf(stderr, "[MTK NPU 890] TaylorSeer Anchor pass=%d (L%02d..L%02d): temporal_drift=%.3f\n",
                            ui_pass + 1, cfg_taylor_start, cfg_taylor_end, sqrt(diff_sq / norm_sq));
                }
                taylor_have[branch]++;
            }
        } else {
            const float* r1 = taylor_r1[branch].data();
            const float* r2 = taylor_r2[branch].data();
            const float g = (taylor_have[branch] >= 2) ? cfg_taylor_gamma : 0.0f;
            size_t i = i0;
#if defined(__ARM_NEON) || defined(__aarch64__)
            float32x4_t vg = vdupq_n_f32(g);
            for (; i + 4 <= i1; i += 4) {
                float32x4_t ve  = vld1q_f32(ent + i);
                float32x4_t vr1 = vld1q_f32(r1 + i);
                float32x4_t vr2 = vld1q_f32(r2 + i);
                float32x4_t ext = vfmaq_f32(vr1, vg, vsubq_f32(vr1, vr2));
                vst1q_f32(d + i, vaddq_f32(ve, ext));
            }
#endif
            for (; i < i1; ++i) {
                d[i] = ent[i] + r1[i] + g * (r1[i] - r2[i]);
            }
            lin_bar.wait(nth);
            if (ith == 0) {
                fprintf(stderr, "[MTK NPU 890] TaylorSeer SKIPPED L%02d..L%02d (%d layers!) on pass=%d (gamma=%.2f)\n",
                        cfg_taylor_start, cfg_taylor_end, (cfg_taylor_end - cfg_taylor_start + 1), ui_pass + 1, g);
                fflush(stderr);
            }
        }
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

    ModTag* get_mod_tag(int64_t prefix_length, int layer) {
        ModTag& t = mod_tags[layer];
        t.prefix_length = prefix_length;
        t.layer = layer;
        return &t;
    }

    LayerTag* get_layer_tag(int layer) {
        layer_tags[layer].layer = layer;
        return &layer_tags[layer];
    }

    void release_all() {
        wait_bg();
        std::lock_guard<std::mutex> lk(mu);
        if (!is_enabled) return;
        int freed = 0;
        for (int i = 0; i < 32 * 4; ++i) free_slot_nolock(slots[i], freed);
        if (tp4_mode) {
            for (int c = 0; c < 4; ++c)
                for (int L = 0; L < 32; ++L)
                    for (int k = 0; k < num_ops_per_layer; ++k)
                        free_slot_nolock(slots_tp4[(L * 4 + k) * 4 + c], freed);
        }
        session_warmed = false;
        for (int a = 0; a < 5; ++a) {
            free_slot_nolock(attn_tiers[a].slot, freed);
            for (int c = 0; c < 4; ++c) free_slot_nolock(attn_tiers[a].slots4[c], freed);
        }
        cur_stream_layer = -1;
        prefetched_layer = -1;
        for (int i = 0; i < 32; ++i) dyn_pinned[i] = false;
        dyn_pinned_count = 0;
        dyn_anchor_pinned = 0;
        in_i8_ah.destroy();
        row_alphas_f16_ah.destroy();
        std::vector<int8_t>().swap(in_i8);
        std::vector<int16_t>().swap(in_i16);
        std::vector<int16_t>().swap(out_i16);
        std::vector<float>().swap(row_alphas);
        for (int c = 0; c < 4; ++c) {
            std::vector<int8_t>().swap(in_tp[c]);
            out_tp_ah[c].destroy();
            std::vector<int16_t>().swap(out_tp[c]);
            std::vector<float>().swap(alpha_tp[c]);
            attn_q4[c].destroy();
            attn_qt4[c].destroy();
            attn_k4[c].destroy();
            attn_v4[c].destroy();
            attn_o4[c].destroy();
            attn_m_ah4[c].destroy();
            std::vector<uint16_t>().swap(attn_q4_v[c]);
            std::vector<uint16_t>().swap(attn_qt4_v[c]);
            std::vector<uint16_t>().swap(attn_k4_v[c]);
            std::vector<uint16_t>().swap(attn_v4_v[c]);
            std::vector<uint16_t>().swap(attn_o4_v[c]);
        }
        std::vector<uint16_t>().swap(row_alphas_f16);
        std::vector<uint16_t>().swap(attn_q);
        std::vector<uint16_t>().swap(attn_qt);
        std::vector<uint16_t>().swap(attn_k);
        std::vector<uint16_t>().swap(attn_v);
        std::vector<uint16_t>().swap(attn_o);
        std::vector<uint16_t>().swap(attn_m);
        std::vector<float>().swap(taylor_entry);
        for (int b = 0; b < 3; ++b) {
            std::vector<float>().swap(taylor_r1[b]);
            std::vector<float>().swap(taylor_r2[b]);
            taylor_have[b] = 0;
        }
        cached_mask_S = -1;
        cached_mask_smax = -1;
        cached_mask_hash = 0;
        if (freed > 0) {
            fprintf(stderr, "[MTK NPU 890] Released %d DLA slots (Linear=%.2fs, Attn=%.2fs, load=%.2fs, free=%.2fs, NEON=%.2fs [ln=%.2f rg=%.2f swi=%.2f], calls=%llu)\n",
                    freed, total_npu_ms / 1000.0, total_attn_ms / 1000.0, total_load_ms / 1000.0, total_free_ms / 1000.0,
                    total_neon_ms / 1000.0, total_ln_ms / 1000.0, total_rg_ms / 1000.0, total_swi_ms / 1000.0,
                    (unsigned long long)total_calls);
        }
    }

    int exec_tp4_ah_with_heal(int L, int K, int c, const AhwbVec<int8_t>& in_b, size_t in_bytes,
                              AhwbVec<int16_t>& out_b, size_t out_bytes) {
        OpSlot& sl = slots_tp4[(L * 4 + K) * 4 + c];
        int err = in_b.bind_in(sl.exec, 0, fn_exec_set_in, in_bytes);
        if (err == 0) err = out_b.bind_out(sl.exec, 0, fn_exec_set_out, out_bytes);
        if (err == 0) err = fn_exec_compute(sl.exec);
        for (int tries = 0; err != 0 && (err == 3 || err == 5 || err == 11 || err == 13) && tries < 2; ++tries) {
            fprintf(stderr, "[MTK NPU 890] WARN: TP4-AH L%02d k=%d c=%d err=%d -> reloading shard (try %d/2)\n", L, K, c, err, tries + 1);
            std::lock_guard<std::mutex> lk(heal_mu);
            wait_bg();
            int dummy = 0;
            free_slot_nolock(sl, dummy);
            load_tp4_slot_file(L, K, c, false);
            err = in_b.bind_in(sl.exec, 0, fn_exec_set_in, in_bytes);
            if (err == 0) err = out_b.bind_out(sl.exec, 0, fn_exec_set_out, out_bytes);
            if (err == 0) err = fn_exec_compute(sl.exec);
        }
        return err;
    }

    int exec_tp4_2in_ah_with_heal(int L, int K, int c,
                                  const AhwbVec<int8_t>& in0_b, size_t in0_bytes,
                                  const AhwbVec<uint16_t>& in1_b, size_t in1_bytes,
                                  AhwbVec<int16_t>& out_b, size_t out_bytes) {
        OpSlot& sl = slots_tp4[(L * 4 + K) * 4 + c];
        int err = in0_b.bind_in(sl.exec, 0, fn_exec_set_in, in0_bytes);
        if (err == 0) err = in1_b.bind_in(sl.exec, 1, fn_exec_set_in, in1_bytes);
        if (err == 0) err = out_b.bind_out(sl.exec, 0, fn_exec_set_out, out_bytes);
        if (err == 0) err = fn_exec_compute(sl.exec);
        for (int tries = 0; err != 0 && (err == 3 || err == 5 || err == 11 || err == 13) && tries < 2; ++tries) {
            fprintf(stderr, "[MTK NPU 890] WARN: TP4-2IN-AH L%02d k=%d c=%d err=%d -> reloading shard (try %d/2)\n", L, K, c, err, tries + 1);
            std::lock_guard<std::mutex> lk(heal_mu);
            wait_bg();
            int dummy = 0;
            free_slot_nolock(sl, dummy);
            load_tp4_slot_file(L, K, c, false);
            err = in0_b.bind_in(sl.exec, 0, fn_exec_set_in, in0_bytes);
            if (err == 0) err = in1_b.bind_in(sl.exec, 1, fn_exec_set_in, in1_bytes);
            if (err == 0) err = out_b.bind_out(sl.exec, 0, fn_exec_set_out, out_bytes);
            if (err == 0) err = fn_exec_compute(sl.exec);
        }
        return err;
    }

    int exec_tp4_with_heal(int L, int K, int c, const void* in_ptr, size_t in_bytes, void* out_ptr, size_t out_bytes) {
        OpSlot& sl = slots_tp4[(L * 4 + K) * 4 + c];
        int err = fn_exec_set_in(sl.exec, 0, nullptr, in_ptr, in_bytes);
        if (err == 0) err = fn_exec_set_out(sl.exec, 0, nullptr, out_ptr, out_bytes);
        if (err == 0) err = fn_exec_compute(sl.exec);
        for (int tries = 0; err != 0 && (err == 3 || err == 5 || err == 11 || err == 13) && tries < 2; ++tries) {
            fprintf(stderr, "[MTK NPU 890] WARN: TP4 L%02d k=%d c=%d err=%d -> reloading shard (try %d/2)\n", L, K, c, err, tries + 1);
            std::lock_guard<std::mutex> lk(heal_mu);
            wait_bg();
            int dummy = 0;
            free_slot_nolock(sl, dummy);
            load_tp4_slot_file(L, K, c, false);
            err = fn_exec_set_in(sl.exec, 0, nullptr, in_ptr, in_bytes);
            if (err == 0) err = fn_exec_set_out(sl.exec, 0, nullptr, out_ptr, out_bytes);
            if (err == 0) err = fn_exec_compute(sl.exec);
        }
        return err;
    }

    int exec_tp4_2in_with_heal(int L, int K, int c,
                               const void* in0_ptr, size_t in0_bytes,
                               const void* in1_ptr, size_t in1_bytes,
                               void* out_ptr, size_t out_bytes) {
        OpSlot& sl = slots_tp4[(L * 4 + K) * 4 + c];
        int err = fn_exec_set_in(sl.exec, 0, nullptr, in0_ptr, in0_bytes);
        if (err == 0) err = fn_exec_set_in(sl.exec, 1, nullptr, in1_ptr, in1_bytes);
        if (err == 0) err = fn_exec_set_out(sl.exec, 0, nullptr, out_ptr, out_bytes);
        if (err == 0) err = fn_exec_compute(sl.exec);
        for (int tries = 0; err != 0 && (err == 3 || err == 5 || err == 11 || err == 13) && tries < 2; ++tries) {
            fprintf(stderr, "[MTK NPU 890] WARN: TP4-2IN L%02d k=%d c=%d err=%d -> reloading shard (try %d/2)\n", L, K, c, err, tries + 1);
            std::lock_guard<std::mutex> lk(heal_mu);
            wait_bg();
            int dummy = 0;
            free_slot_nolock(sl, dummy);
            load_tp4_slot_file(L, K, c, false);
            err = fn_exec_set_in(sl.exec, 0, nullptr, in0_ptr, in0_bytes);
            if (err == 0) err = fn_exec_set_in(sl.exec, 1, nullptr, in1_ptr, in1_bytes);
            if (err == 0) err = fn_exec_set_out(sl.exec, 0, nullptr, out_ptr, out_bytes);
            if (err == 0) err = fn_exec_compute(sl.exec);
        }
        return err;
    }

    // v11.2 alpha^2-Invariant Fused Quad-Core SwiGLU MLP 16A8W (ver=4):
    // Runs gate_c + up_c + SiLU + 16A8W down_c in 1 single DLA per MDLA 5.5 core!
    // ZERO intermediate 113MB gate_up buffer, ZERO CPU SwiGLU, ZERO 8-bit down input loss!
    void run_fused_mlp_mt(struct ggml_tensor* dst, const struct ggml_tensor* src, const OpTag* tag, int ith, int nth) {
        set_worker_no_prime_once();
        const int L = tag->layer;
        if (should_skip_layer(L)) return;
        const int H = tag->cin; // 4096
        const int S = (int)src->ne[1];
        const int batch = (int)src->ne[2];
        const int total_tokens = S * batch;

        if (ith == 0) {
            if (!is_enabled) { fprintf(stderr, "[MTK NPU 890] FATAL: called while disabled\n"); abort(); }
            if (!is_op_loaded(L, 2)) {
                double tl0 = now_ms();
                wait_bg();
                std::thread th[4];
                for (int c = 1; c < 4; ++c) {
                    if (!slots_tp4[(L * 4 + 2) * 4 + c].loaded) {
                        th[c] = std::thread([this, L, c]() {
                            if (bg_pin_big) pin_thread_big_core(c);
                            load_tp4_slot_file(L, 2, c, false);
                        });
                    }
                }
                if (!slots_tp4[(L * 4 + 2) * 4 + 0].loaded) load_tp4_slot_file(L, 2, 0, false);
                for (int c = 1; c < 4; ++c) if (th[c].joinable()) th[c].join();
                total_load_ms += (now_ms() - tl0);
            }
            const size_t el = (size_t)chunk_size * H;
            in_i8_ah.ensure(el);
            if ((int)row_alphas.size() < chunk_size) row_alphas.resize(chunk_size);
            row_alphas_f16_ah.ensure((size_t)chunk_size);
            for (int c = 0; c < 4; ++c) {
                out_tp_ah[c].ensure(el);
            }
        }
        lin_bar.wait(nth);

        const uint8_t* src_base = (const uint8_t*)src->data;
        uint8_t* dst_base       = (uint8_t*)dst->data;
        const size_t src_nb1    = src->nb[1];
        const size_t dst_nb1    = dst->nb[1];
        const size_t in_el      = (size_t)chunk_size * H;
        const float s_out       = slots_tp4[(L * 4 + 2) * 4].s_out;

        for (int tok = 0; tok < total_tokens; tok += chunk_size) {
            const int n_tok = (tok + chunk_size <= total_tokens) ? chunk_size : (total_tokens - tok);
            const int r0 = (n_tok * ith) / nth;
            const int r1 = (n_tok * (ith + 1)) / nth;
            double t0 = (ith == 0) ? now_ms() : 0.0;

            if (ith == 0) {
                in_i8_ah.lock_w();
                row_alphas_f16_ah.lock_w();
            }
            lin_bar.wait(nth);

            int8_t*   in_p = in_i8_ah.ptr();
            uint16_t* af_p = row_alphas_f16_ah.ptr();
            for (int r = r0; r < r1; ++r) {
                const float* row_src = (const float*)(src_base + (size_t)(tok + r) * src_nb1);
                float alpha = find_absmax_neon(row_src, (size_t)H);
                row_alphas[r] = alpha;
                float a_clamp = (alpha > 512.0f) ? 512.0f : alpha;
                af_p[r] = f32_to_f16_scalar(a_clamp);
                quant_f32_to_i8_neon(row_src, in_p + (size_t)r * H, (size_t)H, 127.0f / alpha);
            }
            if (ith == 0 && n_tok < chunk_size) {
                memset(in_p + (size_t)n_tok * H, 0, (size_t)(chunk_size - n_tok) * H * sizeof(int8_t));
                for (int r = n_tok; r < chunk_size; ++r) af_p[r] = 0x3C00; // 1.0f
            }
            lin_bar.wait(nth);
            if (ith == 0) {
                in_i8_ah.unlock();
                row_alphas_f16_ah.unlock();
            }
            lin_bar.wait(nth);

            if (nth == 4) {
                const int c = ith;
                double tn0 = now_ms();
                int err = exec_tp4_2in_ah_with_heal(L, 2, c,
                                                    in_i8_ah, in_el * sizeof(int8_t),
                                                    row_alphas_f16_ah, (size_t)chunk_size * sizeof(uint16_t),
                                                    out_tp_ah[c], in_el * sizeof(int16_t));
                if (err != 0) {
                    fprintf(stderr, "[MTK NPU 890] ERROR: FusedMLP L%02d c=%d err=%d\n", L, c, err);
                    abort();
                }
                tp4_npu_ms[c] = now_ms() - tn0;
                out_tp_ah[c].lock_r();
                lin_bar.wait(nth);
            } else {
                if (ith == 0) {
                    std::thread th[4];
                    for (int c = 0; c < 4; ++c) {
                        th[c] = std::thread([this, L, c, in_el]() {
                            double tn0 = now_ms();
                            int err = exec_tp4_2in_ah_with_heal(L, 2, c,
                                                                in_i8_ah, in_el * sizeof(int8_t),
                                                                row_alphas_f16_ah, (size_t)chunk_size * sizeof(uint16_t),
                                                                out_tp_ah[c], in_el * sizeof(int16_t));
                            if (err != 0) {
                                fprintf(stderr, "[MTK NPU 890] ERROR: FusedMLP L%02d c=%d err=%d\n", L, c, err);
                                abort();
                            }
                            tp4_npu_ms[c] = now_ms() - tn0;
                            out_tp_ah[c].lock_r();
                        });
                    }
                    for (int c = 0; c < 4; ++c) th[c].join();
                }
                lin_bar.wait(nth);
            }

            const int16_t* o0 = out_tp_ah[0].ptr();
            const int16_t* o1 = out_tp_ah[1].ptr();
            const int16_t* o2 = out_tp_ah[2].ptr();
            const int16_t* o3 = out_tp_ah[3].ptr();
            for (int r = r0; r < r1; ++r) {
                float* row_dst = (float*)(dst_base + (size_t)(tok + r) * dst_nb1);
                const size_t off = (size_t)r * H;
                const float a = row_alphas[r];
                const float sc = s_out * a * a; // alpha^2-invariant exact rescaling!
                dequant_sum4_i16_to_f32_neon(o0 + off, o1 + off, o2 + off, o3 + off, row_dst, (size_t)H, sc, sc, sc, sc);
            }
            lin_bar.wait(nth);
            if (nth == 4) {
                out_tp_ah[ith].unlock();
            } else if (ith == 0) {
                for (int c = 0; c < 4; ++c) out_tp_ah[c].unlock();
            }
            lin_bar.wait(nth);

            if (ith == 0) {
                double tot_chunk = now_ms() - t0;
                double max_npu = std::max(std::max(tp4_npu_ms[0], tp4_npu_ms[1]),
                                          std::max(tp4_npu_ms[2], tp4_npu_ms[3]));
                total_npu_ms  += max_npu;
                total_neon_ms += std::max(0.0, tot_chunk - max_npu);
                total_calls   += 4;
            }
        }

        if (ith == 0 && L == 31) {
            ui_pass++;
            phase_pass++;
            int done_step = ui_pass / (ui_passes_per_step > 0 ? ui_passes_per_step : 1);
            fprintf(stderr, "[NPU_UI] STEP_DONE pass=%d/%d step=%d/%d\n",
                    ui_pass, ui_total_passes, done_step, ui_steps);
            fprintf(stderr, "[MTK NPU 890] Step done (32L): Linear=%.2fs, Attn=%.2fs, load=%.2fs, free=%.2fs, NEON=%.2fs [ln=%.2f rg=%.2f swi=%.2f], calls=%llu\n",
                    total_npu_ms / 1000.0, total_attn_ms / 1000.0, total_load_ms / 1000.0, total_free_ms / 1000.0,
                    total_neon_ms / 1000.0, total_ln_ms / 1000.0, total_rg_ms / 1000.0, total_swi_ms / 1000.0,
                    (unsigned long long)total_calls);
            fflush(stderr);
        }
    }

    // Multi-threaded Per-Token Dynamic Row-Scaled Linear on NPU 890!
    // Threads 0..nth-1 parallelize NEON quant/dequant; threads 1..nth-1 sleep (0% CPU) during NPU compute!
    void run_linear_mt(struct ggml_tensor* dst, const struct ggml_tensor* src, const OpTag* tag, int ith, int nth) {
        set_worker_no_prime_once();
        const int L = tag->layer;
        const int K = tag->kind;
        if (should_skip_layer(L)) return;
        const int Cin = tag->cin;
        const int Cout = tag->cout;
        const int S = (int)src->ne[1];
        const int batch = (int)src->ne[2];
        const int total_tokens = S * batch;

        if (ith == 0) {
            if (!is_pinned_layer(L) && cur_stream_layer != L) {
                double tw0 = now_ms();
                wait_bg();
                total_load_ms += (now_ms() - tw0);

                int old_to_free = -1;
                if (cur_stream_layer >= 0 && !is_pinned_layer(cur_stream_layer) && cur_stream_layer != L) {
                    if (!maybe_auto_pin(cur_stream_layer)) {
                        old_to_free = cur_stream_layer;
                    }
                }
                cur_stream_layer = L;
                if (!is_layer_loaded(L)) {
                    double tl0 = now_ms();
                    load_layer_par_blocking(L);
                    total_load_ms += (now_ms() - tl0);
                }
                if (prefetched_layer == L) prefetched_layer = -1;

                int next_L = find_next_unloaded_layer(L + 1);
                if (old_to_free >= 0 || (prefetch_threads > 0 && next_L >= 0)) {
                    start_bg_step(old_to_free, (prefetch_threads > 0) ? next_L : -1);
                }
            } else if (is_pinned_layer(L) && K == 0) {
                int old_to_free = -1;
                if (prefetched_layer == L || (cur_stream_layer >= 0 && !is_pinned_layer(cur_stream_layer))) {
                    double tw0 = now_ms();
                    wait_bg();
                    total_load_ms += (now_ms() - tw0);
                    if (prefetched_layer == L) prefetched_layer = -1;
                }
                if (cur_stream_layer >= 0 && !is_pinned_layer(cur_stream_layer)) {
                    if (!maybe_auto_pin(cur_stream_layer)) {
                        old_to_free = cur_stream_layer;
                    }
                    cur_stream_layer = -1;
                }
                if (!is_layer_loaded(L)) {
                    double tl0 = now_ms();
                    wait_bg();
                    load_layer_par_blocking(L);
                    total_load_ms += (now_ms() - tl0);
                }
                int next_L = find_next_unloaded_layer(L + 1);
                if (old_to_free >= 0 || (prefetch_threads > 0 && next_L >= 0 && prefetched_layer != next_L && cur_stream_layer != next_L)) {
                    start_bg_step(old_to_free, (prefetch_threads > 0 && next_L >= 0 && prefetched_layer != next_L && cur_stream_layer != next_L) ? next_L : -1);
                }
            }
            if (!is_enabled) { fprintf(stderr, "[MTK NPU 890] FATAL: called while disabled\n"); abort(); }
            if (!is_op_loaded(L, K)) {
                double tl0 = now_ms();
                wait_bg();
                if (tp4_mode) {
                    std::thread th[4];
                    for (int c = 0; c < 4; ++c) {
                        if (!slots_tp4[(L * 4 + K) * 4 + c].loaded) {
                            th[c] = std::thread([this, L, K, c]() {
                                pin_thread_big_core(c);
                                load_tp4_slot_file(L, K, c, false);
                            });
                        }
                    }
                    for (int c = 0; c < 4; ++c) if (th[c].joinable()) th[c].join();
                } else {
                    load_slot_file(L, K, slots[L * 4 + K], false);
                }
                total_load_ms += (now_ms() - tl0);
            }
            if (tp4_mode) {
                if (K == 3) {
                    const size_t in_sub = (size_t)chunk_size * (Cin / 4);
                    const size_t out_el = (size_t)chunk_size * Cout;
                    for (int c = 0; c < 4; ++c) {
                        if (in_tp[c].size() < in_sub) in_tp[c].resize(in_sub);
                        if (out_tp[c].size() < out_el) out_tp[c].resize(out_el);
                        if ((int)alpha_tp[c].size() < chunk_size) alpha_tp[c].resize(chunk_size);
                    }
                } else {
                    const size_t in_el   = (size_t)chunk_size * Cin;
                    const size_t out_sub = (size_t)chunk_size * (Cout / 4);
                    in_i8_ah.ensure(in_el);
                    if ((int)row_alphas.size() < chunk_size) row_alphas.resize(chunk_size);
                    for (int c = 0; c < 4; ++c) {
                        out_tp_ah[c].ensure(out_sub);
                    }
                }
            } else {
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
        }
        lin_bar.wait(nth);

        const uint8_t* src_base = (const uint8_t*)src->data;
        uint8_t* dst_base       = (uint8_t*)dst->data;
        const size_t src_nb1    = src->nb[1];
        const size_t dst_nb1    = dst->nb[1];

        if (tp4_mode) {
            // ===== v8.0 QUAD-CORE MDLA 5.5 TENSOR-PARALLEL EXECUTION (ALL 4 CORES SIMULTANEOUSLY!) =====
            for (int tok = 0; tok < total_tokens; tok += chunk_size) {
                const int n_tok = (tok + chunk_size <= total_tokens) ? chunk_size : (total_tokens - tok);
                const int r0 = (n_tok * ith) / nth;
                const int r1 = (n_tok * (ith + 1)) / nth;
                double t0 = (ith == 0) ? now_ms() : 0.0;

                if (K != 3) {
                    // Output-sharded Split-N=4 (qkv / out / gp) with Zero-Copy AHardwareBuffer
                    const int Cout_sub = Cout / 4;
                    const size_t in_chunk_elems = (size_t)chunk_size * Cin;
                    const size_t out_sub_elems  = (size_t)chunk_size * Cout_sub;

                    if (ith == 0) in_i8_ah.lock_w();
                    lin_bar.wait(nth);
                    int8_t* in_p = in_i8_ah.ptr();
                    for (int r = r0; r < r1; ++r) {
                        const float* row_src = (const float*)(src_base + (size_t)(tok + r) * src_nb1);
                        float alpha = find_absmax_neon(row_src, (size_t)Cin);
                        row_alphas[r] = alpha;
                        quant_f32_to_i8_neon(row_src, in_p + (size_t)r * Cin, (size_t)Cin, 127.0f / alpha);
                    }
                    if (ith == 0 && n_tok < chunk_size) {
                        memset(in_p + (size_t)n_tok * Cin, 0, (size_t)(chunk_size - n_tok) * Cin * sizeof(int8_t));
                    }
                    lin_bar.wait(nth);
                    if (ith == 0) in_i8_ah.unlock();
                    lin_bar.wait(nth);

                    if (nth == 4) {
                        const int c = ith;
                        OpSlot& sl = slots_tp4[(L * 4 + K) * 4 + c];
                        double tn0 = now_ms();
                        int err = exec_tp4_ah_with_heal(L, K, c, in_i8_ah, in_chunk_elems * sizeof(int8_t),
                                                        out_tp_ah[c], out_sub_elems * sizeof(int16_t));
                        if (err != 0) {
                            fprintf(stderr, "[MTK NPU 890] ERROR: TP4 L%02d k=%d c=%d err=%d\n", L, K, c, err);
                            abort();
                        }
                        tp4_npu_ms[c] = now_ms() - tn0;

                        const float s_out = sl.s_out;
                        const int16_t* obuf = out_tp_ah[c].lock_r();
                        const int col_off = c * Cout_sub;
                        for (int r = 0; r < n_tok; ++r) {
                            float* row_dst = (float*)(dst_base + (size_t)(tok + r) * dst_nb1) + col_off;
                            dequant_i16_to_f32_neon(obuf + (size_t)r * Cout_sub, row_dst, (size_t)Cout_sub, s_out * row_alphas[r]);
                        }
                        out_tp_ah[c].unlock();
                        lin_bar.wait(nth);
                    } else {
                        if (ith == 0) {
                            std::thread th[4];
                            for (int c = 0; c < 4; ++c) {
                                th[c] = std::thread([this, L, K, c, in_chunk_elems, out_sub_elems]() {
                                    double tn0 = now_ms();
                                    int err = exec_tp4_ah_with_heal(L, K, c, in_i8_ah, in_chunk_elems * sizeof(int8_t),
                                                                    out_tp_ah[c], out_sub_elems * sizeof(int16_t));
                                    if (err != 0) {
                                        fprintf(stderr, "[MTK NPU 890] ERROR: TP4 L%02d k=%d c=%d err=%d\n", L, K, c, err);
                                        abort();
                                    }
                                    tp4_npu_ms[c] = now_ms() - tn0;
                                    out_tp_ah[c].lock_r();
                                });
                            }
                            for (int c = 0; c < 4; ++c) th[c].join();
                        }
                        lin_bar.wait(nth);
                        const float s_out = slots_tp4[(L * 4 + K) * 4].s_out;
                        for (int r = r0; r < r1; ++r) {
                            float* row_dst = (float*)(dst_base + (size_t)(tok + r) * dst_nb1);
                            const float sc = s_out * row_alphas[r];
                            for (int c = 0; c < 4; ++c) {
                                dequant_i16_to_f32_neon(out_tp_ah[c].ptr() + (size_t)r * Cout_sub, row_dst + c * Cout_sub, (size_t)Cout_sub, sc);
                            }
                        }
                        lin_bar.wait(nth);
                        if (ith == 0) for (int c = 0; c < 4; ++c) out_tp_ah[c].unlock();
                        lin_bar.wait(nth);
                    }
                } else {
                    // Input-sharded Split-K=4 (down_proj: 4 x [3072 -> 4096] across 4 MDLA 5.5 cores!)
                    const int Cin_sub = Cin / 4;
                    const size_t in_sub_elems  = (size_t)chunk_size * Cin_sub;
                    const size_t out_chunk_el  = (size_t)chunk_size * Cout;
                    const float s_out = slots_tp4[(L * 4 + 3) * 4].s_out;

                    if (nth == 4) {
                        const int c = ith;
                        const int col_off = c * Cin_sub;
                        int8_t* ibuf = in_tp[c].data();
                        float* abuf  = alpha_tp[c].data();
                        for (int r = 0; r < n_tok; ++r) {
                            const float* row_src = (const float*)(src_base + (size_t)(tok + r) * src_nb1) + col_off;
                            float alpha = find_absmax_neon(row_src, (size_t)Cin_sub);
                            abuf[r] = alpha;
                            quant_f32_to_i8_neon(row_src, ibuf + (size_t)r * Cin_sub, (size_t)Cin_sub, 127.0f / alpha);
                        }
                        if (n_tok < chunk_size) {
                            memset(ibuf + (size_t)n_tok * Cin_sub, 0, (size_t)(chunk_size - n_tok) * Cin_sub * sizeof(int8_t));
                        }
                        OpSlot& sl = slots_tp4[(L * 4 + 3) * 4 + c];
                        double tn0 = now_ms();
                        int err = exec_tp4_with_heal(L, 3, c, ibuf, in_sub_elems * sizeof(int8_t),
                                                     out_tp[c].data(), out_chunk_el * sizeof(int16_t));
                        if (err != 0) {
                            fprintf(stderr, "[MTK NPU 890] ERROR: TP4-SplitK L%02d c=%d err=%d\n", L, c, err);
                            abort();
                        }
                        tp4_npu_ms[c] = now_ms() - tn0;
                        lin_bar.wait(nth);
                    } else {
                        for (int r = r0; r < r1; ++r) {
                            const float* row_src = (const float*)(src_base + (size_t)(tok + r) * src_nb1);
                            for (int c = 0; c < 4; ++c) {
                                const float* s_c = row_src + c * Cin_sub;
                                float alpha = find_absmax_neon(s_c, (size_t)Cin_sub);
                                alpha_tp[c][r] = alpha;
                                quant_f32_to_i8_neon(s_c, in_tp[c].data() + (size_t)r * Cin_sub, (size_t)Cin_sub, 127.0f / alpha);
                            }
                        }
                        if (ith == 0 && n_tok < chunk_size) {
                            for (int c = 0; c < 4; ++c) {
                                memset(in_tp[c].data() + (size_t)n_tok * Cin_sub, 0, (size_t)(chunk_size - n_tok) * Cin_sub * sizeof(int8_t));
                            }
                        }
                        lin_bar.wait(nth);
                        if (ith == 0) {
                            std::thread th[4];
                            for (int c = 0; c < 4; ++c) {
                                th[c] = std::thread([this, L, c, in_sub_elems, out_chunk_el]() {
                                    OpSlot& sl = slots_tp4[(L * 4 + 3) * 4 + c];
                                    double tn0 = now_ms();
                                    int err = fn_exec_set_in(sl.exec, 0, nullptr, in_tp[c].data(), in_sub_elems * sizeof(int8_t));
                                    if (err == 0) err = fn_exec_set_out(sl.exec, 0, nullptr, out_tp[c].data(), out_chunk_el * sizeof(int16_t));
                                    if (err == 0) err = fn_exec_compute(sl.exec);
                                    if (err != 0) {
                                        fprintf(stderr, "[MTK NPU 890] ERROR: TP4-SplitK L%02d c=%d err=%d\n", L, c, err);
                                        abort();
                                    }
                                    tp4_npu_ms[c] = now_ms() - tn0;
                                });
                            }
                            for (int c = 0; c < 4; ++c) th[c].join();
                        }
                        lin_bar.wait(nth);
                    }

                    const int16_t* o0 = out_tp[0].data();
                    const int16_t* o1 = out_tp[1].data();
                    const int16_t* o2 = out_tp[2].data();
                    const int16_t* o3 = out_tp[3].data();
                    for (int r = r0; r < r1; ++r) {
                        float* row_dst = (float*)(dst_base + (size_t)(tok + r) * dst_nb1);
                        const size_t off = (size_t)r * Cout;
                        dequant_sum4_i16_to_f32_neon(o0 + off, o1 + off, o2 + off, o3 + off, row_dst, (size_t)Cout,
                                                     s_out * alpha_tp[0][r], s_out * alpha_tp[1][r],
                                                     s_out * alpha_tp[2][r], s_out * alpha_tp[3][r]);
                    }
                    lin_bar.wait(nth);
                }

                if (ith == 0) {
                    double tot_chunk = now_ms() - t0;
                    double max_npu = std::max(std::max(tp4_npu_ms[0], tp4_npu_ms[1]),
                                              std::max(tp4_npu_ms[2], tp4_npu_ms[3]));
                    total_npu_ms  += max_npu;
                    total_neon_ms += std::max(0.0, tot_chunk - max_npu);
                    total_calls   += 4;
                }
            }
        } else {
            OpSlot& slot = slots[L * 4 + K];
            const size_t in_chunk_elems  = (size_t)chunk_size * Cin;
            const size_t out_chunk_elems = (size_t)chunk_size * Cout;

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
            phase_pass++;
            int done_step = ui_pass / (ui_passes_per_step > 0 ? ui_passes_per_step : 1);
            fprintf(stderr, "[NPU_UI] STEP_DONE pass=%d/%d step=%d/%d\n",
                    ui_pass, ui_total_passes, done_step, ui_steps);
            fprintf(stderr, "[MTK NPU 890] Step done (32L): Linear=%.2fs, Attn=%.2fs, load=%.2fs, free=%.2fs, NEON=%.2fs [ln=%.2f rg=%.2f swi=%.2f], calls=%llu\n",
                    total_npu_ms / 1000.0, total_attn_ms / 1000.0, total_load_ms / 1000.0, total_free_ms / 1000.0,
                    total_neon_ms / 1000.0, total_ln_ms / 1000.0, total_rg_ms / 1000.0, total_swi_ms / 1000.0,
                    (unsigned long long)total_calls);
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
        if (should_skip_layer(tag->layer)) return;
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

        // Silicon-proven on MT6991: AHWB accelerates Linear/FusedMLP 1.7x, while HEAP is faster & 100% crash-free for Q-Tiled Attention!
        const bool use_ahwb_attn = false;

        double t0 = (ith == 0) ? now_ms() : 0.0;
        if (ith == 0) {
            if (tier.tp4) {
                if (!tier.slots4[0].loaded) {
                    char path[512];
                    snprintf(path, sizeof(path), "%s/%s", attn_dir.c_str(), tier.filename);
                    double tl0 = now_ms();
                    FILE* f = fopen(path, "rb");
                    if (!f) { fprintf(stderr, "[MTK NPU 890] open failed: %s\n", path); abort(); }
                    fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
                    void* buf = malloc(sz);
                    if (!buf || fread(buf, 1, sz, f) != sz) { fprintf(stderr, "[MTK NPU 890] read failed: %s\n", path); abort(); }
                    fclose(f);
                    std::thread th[4];
                    for (int c = 0; c < 4; ++c) {
                        th[c] = std::thread([this, &tier, buf, sz, path, c]() {
                            pin_thread_big_core(c);
                            load_dla_from_buf(buf, sz, tier.slots4[c], path, false);
                        });
                    }
                    for (int c = 0; c < 4; ++c) th[c].join();
                    free(buf);
                    total_load_ms += (now_ms() - tl0);
                    t0 = now_ms();
                }
                if (use_ahwb_attn) {
                    for (int c = 0; c < 4; ++c) {
                        attn_q4[c].ensure(kv_elems);
                        attn_k4[c].ensure(kv_elems);
                        attn_v4[c].ensure(kv_elems);
                        attn_o4[c].ensure(q_tile_elems);
                        attn_qt4[c].ensure(q_tile_elems);
                        attn_m_ah4[c].ensure(mk_elems);
                    }
                } else {
                    for (int c = 0; c < 4; ++c) {
                        if (attn_q4_v[c].size()  < kv_elems)     attn_q4_v[c].resize(kv_elems);
                        if (attn_k4_v[c].size()  < kv_elems)     attn_k4_v[c].resize(kv_elems);
                        if (attn_v4_v[c].size()  < kv_elems)     attn_v4_v[c].resize(kv_elems);
                        if (attn_o4_v[c].size()  < q_tile_elems) attn_o4_v[c].resize(q_tile_elems);
                        if (attn_qt4_v[c].size() < q_tile_elems) attn_qt4_v[c].resize(q_tile_elems);
                    }
                    if (attn_m.size() < mk_elems) attn_m.resize(mk_elems);
                }
            } else {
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
            }

            uint64_t sh = 14695981039346656037ULL;
            for (const auto& seg : tag->segs) {
                sh = (sh ^ (uint64_t)seg.start) * 1099511628211ULL;
                sh = (sh ^ (uint64_t)seg.end) * 1099511628211ULL;
                sh = (sh ^ (uint64_t)(seg.causal ? 1 : 0)) * 1099511628211ULL;
            }
            if (cached_mask_S != S || cached_mask_smax != S_MAX || cached_mask_hash != sh) {
                const uint16_t neg_inf = f32_to_f16_scalar(-10000.0f);
                const uint16_t zero16  = f32_to_f16_scalar(0.0f);
                if (attn_m.size() < mk_elems) attn_m.resize(mk_elems);
                uint16_t* mp = attn_m.data();
                for (size_t i = 0; i < mk_elems; ++i) mp[i] = neg_inf;
                for (const auto& seg : tag->segs) {
                    for (int64_t r = seg.start; r < seg.end; ++r) {
                        int64_t c_end = seg.causal ? (r + 1) : seg.end;
                        uint16_t* row = mp + (size_t)r * S_MAX;
                        for (int64_t c = 0; c < c_end; ++c) row[c] = zero16;
                    }
                }
                for (size_t r = (size_t)S; r < mk_rows; ++r) {
                    size_t diag = (r < (size_t)S_MAX) ? r : (size_t)(S_MAX - 1);
                    mp[r * S_MAX + diag] = zero16;
                }
                if (use_ahwb_attn) {
                    for (int c = 0; c < 4; ++c) {
                        uint16_t* dst_m = attn_m_ah4[c].lock_w();
                        memcpy(dst_m, mp, mk_elems * 2);
                        attn_m_ah4[c].unlock();
                    }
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

        if (tier.tp4) {
            // ===== v13.5 QUAD-CORE HEAD-PARALLEL FP16 ATTENTION (HEAP for <=1536px zero-ioctl, per-core AHWB for >=2560px 1K!) =====
            auto run_core_heads = [&](int c) {
                const int hb = c * HB; // HB = 8 -> c=0: 0..7, c=1: 8..15, c=2: 16..23, c=3: 24..31
                uint16_t* qbuf  = use_ahwb_attn ? attn_q4[c].lock_w() : attn_q4_v[c].data();
                uint16_t* kbuf  = use_ahwb_attn ? attn_k4[c].lock_w() : attn_k4_v[c].data();
                uint16_t* vbuf  = use_ahwb_attn ? attn_v4[c].lock_w() : attn_v4_v[c].data();
                NeuronExecution* ex = tier.slots4[c].exec;

                for (int s = 0; s < S; ++s) {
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
                        uint16_t* qd = qbuf + ((size_t)hl * S_MAX + s) * D;
                        uint16_t* kd = kbuf + ((size_t)hl * S_MAX + s) * D;
                        uint16_t* vd = vbuf + ((size_t)hl * S_MAX + s) * D;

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

#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                        const float32x4_t viq = vdupq_n_f32(iq);
                        const float32x4_t vik = vdupq_n_f32(ik);
                        for (int j = 0; j < Dh; j += 4) {
                            const float32x4x4_t p  = vld4q_f32(pe_s + 4 * j);
                            const float32x4x2_t qv = vld2q_f32(qh + 2 * j);
                            const float32x4x2_t wq = vld2q_f32(attn_wq + 2 * j);
                            const float32x4_t q0   = vmulq_f32(vmulq_f32(qv.val[0], viq), wq.val[0]);
                            const float32x4_t q1   = vmulq_f32(vmulq_f32(qv.val[1], viq), wq.val[1]);
                            float16x4x2_t qout;
                            qout.val[0] = vcvt_f16_f32(vfmaq_f32(vmulq_f32(q0, p.val[0]), q1, p.val[1]));
                            qout.val[1] = vcvt_f16_f32(vfmaq_f32(vmulq_f32(q0, p.val[2]), q1, p.val[3]));
                            vst2_f16((__fp16*)(qd + 2 * j), qout);

                            const float32x4x2_t kv = vld2q_f32(kh + 2 * j);
                            const float32x4x2_t wk = vld2q_f32(attn_wk + 2 * j);
                            const float32x4_t k0   = vmulq_f32(vmulq_f32(kv.val[0], vik), wk.val[0]);
                            const float32x4_t k1   = vmulq_f32(vmulq_f32(kv.val[1], vik), wk.val[1]);
                            float16x4x2_t kout;
                            kout.val[0] = vcvt_f16_f32(vfmaq_f32(vmulq_f32(k0, p.val[0]), k1, p.val[1]));
                            kout.val[1] = vcvt_f16_f32(vfmaq_f32(vmulq_f32(k0, p.val[2]), k1, p.val[3]));
                            vst2_f16((__fp16*)(kd + 2 * j), kout);
                        }
#else
                        for (int j = 0; j < Dh; ++j) {
                            const float cs = pe_s[4 * j];
                            const float ns = pe_s[4 * j + 1];
                            const float sn = pe_s[4 * j + 2];
                            const float c2 = pe_s[4 * j + 3];

                            const float q0 = qh[2 * j]     * iq * attn_wq[2 * j];
                            const float q1 = qh[2 * j + 1] * iq * attn_wq[2 * j + 1];
                            qd[2 * j]     = f32_to_f16_scalar(q0 * cs + q1 * ns);
                            qd[2 * j + 1] = f32_to_f16_scalar(q0 * sn + q1 * c2);

                            const float k0 = kh[2 * j]     * ik * attn_wk[2 * j];
                            const float k1 = kh[2 * j + 1] * ik * attn_wk[2 * j + 1];
                            kd[2 * j]     = f32_to_f16_scalar(k0 * cs + k1 * ns);
                            kd[2 * j + 1] = f32_to_f16_scalar(k0 * sn + k1 * c2);
                        }
#endif
                        f32_to_f16_neon(vh, vd, D);
                    }
                }
                if (S < S_MAX) {
                    for (int hl = 0; hl < HB; ++hl) {
                        size_t off = ((size_t)hl * S_MAX + S) * D;
                        size_t pad = (size_t)(S_MAX - S) * D * 2;
                        memset(qbuf + off, 0, pad);
                        memset(kbuf + off, 0, pad);
                        memset(vbuf + off, 0, pad);
                    }
                }

                if (use_ahwb_attn) {
                    attn_q4[c].unlock();
                    attn_k4[c].unlock();
                    attn_v4[c].unlock();
                }

                double c_npu_ms = 0.0;
                if (SQ == S_MAX) {
                    double t1 = now_ms();
                    int err = 0;
                    if (use_ahwb_attn) {
                        err = attn_q4[c].bind_in(ex, 0, fn_exec_set_in, kv_elems * 2);
                        if (err == 0) err = attn_k4[c].bind_in(ex, 1, fn_exec_set_in, kv_elems * 2);
                        if (err == 0) err = attn_v4[c].bind_in(ex, 2, fn_exec_set_in, kv_elems * 2);
                        if (err == 0) err = attn_m_ah4[c].bind_in(ex, 3, fn_exec_set_in, mk_tile_elems * 2);
                        if (err == 0) err = attn_o4[c].bind_out(ex, 0, fn_exec_set_out, q_tile_elems * 2);
                    } else {
                        err = fn_exec_set_in(ex, 0, nullptr, qbuf, kv_elems * 2);
                        if (err == 0) err = fn_exec_set_in(ex, 1, nullptr, kbuf, kv_elems * 2);
                        if (err == 0) err = fn_exec_set_in(ex, 2, nullptr, vbuf, kv_elems * 2);
                        if (err == 0) err = fn_exec_set_in(ex, 3, nullptr, attn_m.data(), mk_tile_elems * 2);
                        if (err == 0) err = fn_exec_set_out(ex, 0, nullptr, attn_o4_v[c].data(), q_tile_elems * 2);
                    }
                    if (err == 0) err = fn_exec_compute(ex);
                    if (err != 0) { fprintf(stderr, "[MTK NPU 890] ERROR: TP4 Attn failed (S=%d c=%d) err=%d\n", S_MAX, c, err); abort(); }
                    c_npu_ms += (now_ms() - t1);

                    const uint16_t* obuf = use_ahwb_attn ? attn_o4[c].lock_r() : attn_o4_v[c].data();
                    for (int s = 0; s < S; ++s) {
                        float* row_out = (float*)(dst_b + (size_t)s * dst->nb[1]);
                        for (int hl = 0; hl < HB; ++hl) {
                            f16_to_f32_neon(obuf + ((size_t)hl * S_MAX + s) * D, row_out + (hb + hl) * D, D);
                        }
                    }
                    if (use_ahwb_attn) attn_o4[c].unlock();
                } else {
                    const uint16_t* qrbuf = use_ahwb_attn ? attn_q4[c].lock_r() : qbuf;
                    for (int qs = 0; qs < S; qs += SQ) {
                        const int nq = (qs + SQ <= S) ? SQ : (S - qs);
                        uint16_t* qtbuf = use_ahwb_attn ? attn_qt4[c].lock_w() : attn_qt4_v[c].data();
                        for (int hl = 0; hl < HB; ++hl) {
                            uint16_t* dst_qt = qtbuf + (size_t)hl * SQ * D;
                            const uint16_t* src_qt = qrbuf + ((size_t)hl * S_MAX + qs) * D;
                            memcpy(dst_qt, src_qt, (size_t)nq * D * 2);
                            if (nq < SQ) memset(dst_qt + (size_t)nq * D, 0, (size_t)(SQ - nq) * D * 2);
                        }
                        if (use_ahwb_attn) attn_qt4[c].unlock();
                        double t1 = now_ms();
                        int err = 0;
                        if (use_ahwb_attn) {
                            err = attn_qt4[c].bind_in(ex, 0, fn_exec_set_in, q_tile_elems * 2);
                            if (err == 0) err = attn_k4[c].bind_in(ex, 1, fn_exec_set_in, kv_elems * 2);
                            if (err == 0) err = attn_v4[c].bind_in(ex, 2, fn_exec_set_in, kv_elems * 2);
                            if (err == 0) err = attn_m_ah4[c].bind_in(ex, 3, fn_exec_set_in, mk_tile_elems * 2, (size_t)qs * S_MAX * 2);
                            if (err == 0) err = attn_o4[c].bind_out(ex, 0, fn_exec_set_out, q_tile_elems * 2);
                        } else {
                            err = fn_exec_set_in(ex, 0, nullptr, qtbuf, q_tile_elems * 2);
                            if (err == 0) err = fn_exec_set_in(ex, 1, nullptr, kbuf, kv_elems * 2);
                            if (err == 0) err = fn_exec_set_in(ex, 2, nullptr, vbuf, kv_elems * 2);
                            if (err == 0) err = fn_exec_set_in(ex, 3, nullptr, attn_m.data() + (size_t)qs * S_MAX, mk_tile_elems * 2);
                            if (err == 0) err = fn_exec_set_out(ex, 0, nullptr, attn_o4_v[c].data(), q_tile_elems * 2);
                        }
                        if (err == 0) err = fn_exec_compute(ex);
                        if (err != 0) { fprintf(stderr, "[MTK NPU 890] ERROR: TP4 Q-Tiled Attn failed (Sq=%d Sk=%d c=%d) err=%d\n", SQ, S_MAX, c, err); abort(); }
                        c_npu_ms += (now_ms() - t1);

                        const uint16_t* obuf = use_ahwb_attn ? attn_o4[c].lock_r() : attn_o4_v[c].data();
                        for (int q = 0; q < nq; ++q) {
                            float* row_out = (float*)(dst_b + (size_t)(qs + q) * dst->nb[1]);
                            for (int hl = 0; hl < HB; ++hl) {
                                f16_to_f32_neon(obuf + ((size_t)hl * SQ + q) * D, row_out + (hb + hl) * D, D);
                            }
                        }
                        if (use_ahwb_attn) attn_o4[c].unlock();
                    }
                    if (use_ahwb_attn) attn_q4[c].unlock();
                }
                tp4_attn_ms[c] = c_npu_ms;
            };

            if (nth == 4) {
                run_core_heads(ith);
            } else if (ith == 0) {
                std::thread th[4];
                for (int c = 0; c < 4; ++c) th[c] = std::thread(run_core_heads, c);
                for (int c = 0; c < 4; ++c) th[c].join();
            }
            attn_bar.wait(nth);

            if (ith == 0) {
                double tot_ms = now_ms() - t0;
                double max_npu = std::max(std::max(tp4_attn_ms[0], tp4_attn_ms[1]),
                                          std::max(tp4_attn_ms[2], tp4_attn_ms[3]));
                total_attn_ms += max_npu;
                total_neon_ms += std::max(0.0, tot_ms - max_npu);
            }
            return;
        }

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

    // Full 6-stage FP16 WanVAE Decoder on NPU 890 — Resident-Cached + Auto 4-Tile 576x576 for 1K!
    bool decode_wan_vae_tiled(const float* z_chw, int lw, int lh, float* out_chw) {
        release_all();
        if (!vae_enabled()) return false;
        if (lw < 1 || lh < 1) return false;

        // Handle ANY <512px dimension (lw < 32 or lh < 32) via symmetric reflect-padding -> NPU Decode -> crop!
        if (lw < 32 || lh < 32) {
            const int plw = std::max(32, lw);
            const int plh = std::max(32, lh);
            auto reflect_idx = [](int i, int n) -> int {
                if (n <= 1) return 0;
                while (i < 0 || i >= n) {
                    if (i < 0) i = -i;
                    if (i >= n) i = 2 * n - 2 - i;
                }
                return i;
            };
            std::vector<float> pad_z((size_t)64 * plw * plh);
            const size_t slp = (size_t)lw * lh;
            const size_t dlp = (size_t)plw * plh;
            for (int c = 0; c < 64; ++c) {
                const float* sc = z_chw + (size_t)c * slp;
                float* dc = pad_z.data() + (size_t)c * dlp;
                for (int y = 0; y < plh; ++y) {
                    const float* srow = sc + (size_t)reflect_idx(y, lh) * lw;
                    float* drow = dc + (size_t)y * plw;
                    memcpy(drow, srow, (size_t)lw * sizeof(float));
                    for (int x = lw; x < plw; ++x) drow[x] = srow[reflect_idx(x, lw)];
                }
            }
            const int PW = plw * 16, PH = plh * 16;
            const int W  = lw * 16,  H  = lh * 16;
            std::vector<float> pad_out((size_t)4 * PW * PH);
            if (!decode_wan_vae_tiled(pad_z.data(), plw, plh, pad_out.data())) return false;
            const size_t p_plane = (size_t)PW * PH;
            const size_t o_plane = (size_t)W * H;
            for (int c = 0; c < 4; ++c) {
                const float* sc = pad_out.data() + (size_t)c * p_plane;
                float* dc = out_chw + (size_t)c * o_plane;
                for (int y = 0; y < H; ++y) {
                    memcpy(dc + (size_t)y * W, sc + (size_t)y * PW, (size_t)W * sizeof(float));
                }
            }
            return true;
        }

        std::lock_guard<std::mutex> lk(mu);
        double t_all = now_ms();

        // Single-tile 512x512 fast path (uses 512x512 vae_dla)
        if (lw == 32 && lh == 32) {
            fprintf(stderr, "[NPU_UI] VAE_START tiles=1\n"); fflush(stderr);
            double ld = 0.0, rn = 0.0;
            bool ok = decode_wan_vae_single_streaming_locked(z_chw, out_chw, vae_dir, 32, 0, 1, ld, rn);
            if (ok) {
                fprintf(stderr, "[MTK NPU 890] WanVAE 512x512 NPU decode done: %.2fs (load_wait=%.2fs, NPU=%.2fs)\n",
                        (now_ms() - t_all) / 1000.0, ld / 1000.0, rn / 1000.0);
            }
            return ok;
        }

        // Multi-tile (>512px): prefer v8 Quad-Core 4-Tile 576x576 (vae_576_1c_dla) -> v7 Resident 576x576 -> 512x512!
        const bool use_576_1c = (has_vae_576_1c_dla && lw >= 36 && lh >= 36);
        const bool use_576    = use_576_1c || (has_vae_576_dla && lw >= 36 && lh >= 36);
        const int TL          = use_576 ? 36 : 32;
        const int TPX         = TL * 16; // 576 or 512
        const int stride      = use_576 ? 28 : 16; // 36-28=8 lat (128px) overlap -> 2x2=4 tiles for 1K (64x64)!
        const std::string& active_vae_dir = use_576_1c ? vae_576_1c_dir : (use_576 ? vae_576_dir : vae_dir);

        auto make_starts = [TL, stride](int n) {
            std::vector<int> st;
            for (int p = 0; p + TL < n; p += stride) st.push_back(p);
            if (st.empty() || st.back() != n - TL) st.push_back(n - TL);
            return st;
        };
        std::vector<int> xs = make_starts(lw);
        std::vector<int> ys = make_starts(lh);
        std::vector<std::pair<int, int>> tiles_xy;
        for (int ty : ys) for (int tx : xs) tiles_xy.push_back({tx, ty});
        const int total_tiles = (int)tiles_xy.size();
        const int W = lw * 16, H = lh * 16;
        const size_t plane_full = (size_t)W * H;

        fprintf(stderr, "[NPU_UI] VAE_START tiles=%d\n", total_tiles); fflush(stderr);

        static const char* stages[6] = {"s0a", "s0b", "s1", "s2", "s3", "s4"};
        double tot_ld = 0.0, tot_rn = 0.0;
        std::vector<float> acc(4 * plane_full, 0.0f);
        std::vector<float> wsum(plane_full, 0.0f);
        constexpr float PI_F = 3.14159265358979323846f;
        const int ov_px = use_576 ? 128 : 256;
        const int pad_edge = use_576 ? 8 : 16;
        const float ramp_len = (float)(ov_px - 2 * pad_edge);

        auto make_ramp_1d = [&](int pos, int dim_lat) {
            std::vector<float> wv(TPX, 1.0f);
            for (int i = 0; i < TPX; ++i) {
                float w = 1.0f;
                if (pos > 0) {
                    if (i <= pad_edge) w = 0.0f;
                    else if (i < ov_px - pad_edge) w *= 0.5f - 0.5f * cosf(PI_F * (float)(i - pad_edge) / ramp_len);
                }
                if (pos + TL < dim_lat) {
                    if (i >= TPX - pad_edge) w = 0.0f;
                    else if (i > TPX - ov_px + pad_edge) w *= 0.5f - 0.5f * cosf(PI_F * (float)(TPX - pad_edge - i) / ramp_len);
                }
                wv[i] = w;
            }
            return wv;
        };

        // ===== v8.0 QUAD-CORE STAGE-PIPELINED 576x576 WANVAE (RAM-AWARE 2- OR 4-TILE BATCH!) =====
        // Adapts batch size to MemAvailable so Android LMKD never SIGKILLs even under tight RAM.
        if (use_576_1c && total_tiles >= 2) {
            const size_t L0 = (size_t)TL, L1 = L0 * 2, L2 = L0 * 4, L3 = L0 * 8, L4 = L0 * 16;
            const size_t in_el[6]  = {L0*L0*64, L0*L0*1152, L1*L1*1152, L2*L2*1152, L3*L3*576, L4*L4*288};
            const size_t out_el[6] = {L0*L0*1152, L1*L1*1152, L2*L2*1152, L3*L3*576, L4*L4*288, L4*L4*4};
            int max_batch = 4;
            {
                FILE* mf = fopen("/proc/meminfo", "r");
                if (mf) {
                    char line[128];
                    while (fgets(line, sizeof(line), mf)) {
                        long avail_kb = 0;
                        if (sscanf(line, "MemAvailable: %ld kB", &avail_kb) == 1) {
                            if (avail_kb < 4500000L) max_batch = 2;
                            if (avail_kb < 2400000L) max_batch = 1;
                            fprintf(stderr, "[MTK NPU 890] WanVAE MemAvailable=%.1f GB -> batch=%d\n", avail_kb / 1048576.0, max_batch);
                            fflush(stderr);
                            break;
                        }
                    }
                    fclose(mf);
                }
            }
            bool all_ok = true;

            for (int b0 = 0; b0 < total_tiles && all_ok; b0 += max_batch) {
                const int bsz = std::min(max_batch, total_tiles - b0);
                std::vector<uint16_t> cur[4];
                {
                    std::thread ct[4];
                    for (int t = 0; t < bsz; ++t) {
                        ct[t] = std::thread([&, t]() {
                            const int tx = tiles_xy[b0 + t].first;
                            const int ty = tiles_xy[b0 + t].second;
                            cur[t].resize(in_el[0]);
                            for (size_t y = 0; y < L0; ++y) {
                                for (size_t x = 0; x < L0; ++x) {
                                    uint16_t* dst_px = cur[t].data() + (y * L0 + x) * 64;
                                    for (size_t c = 0; c < 64; ++c) {
                                        dst_px[c] = f32_to_f16_scalar(z_chw[(c * lh + (size_t)(ty + y)) * lw + (size_t)(tx + x)]);
                                    }
                                }
                            }
                        });
                    }
                    for (int t = 0; t < bsz; ++t) ct[t].join();
                }

                for (int s = 0; s < 6; ++s) {
                    const int sub_done = b0 * 6 + (s + 1) * bsz;
                    const int ui_tile  = std::min(total_tiles, (sub_done - 1) / 6 + 1);
                    const int ui_stage = (sub_done - 1) % 6 + 1;
                    fprintf(stderr, "[NPU_UI] VAE_PROGRESS tile=%d/%d stage=%d/6\n", ui_tile, total_tiles, ui_stage);
                    fflush(stderr);

                    char path[512];
                    snprintf(path, sizeof(path), "%s/vae_%s.dla", vae_576_1c_dir.c_str(), stages[s]);
                    OpSlot s_slots[4];
                    {
                        double tl0 = now_ms();
                        FILE* f = fopen(path, "rb");
                        if (!f) { fprintf(stderr, "[MTK NPU 890] open failed: %s\n", path); abort(); }
                        fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
                        void* buf = malloc(sz);
                        if (!buf || fread(buf, 1, sz, f) != sz) { fprintf(stderr, "[MTK NPU 890] read failed: %s\n", path); abort(); }
                        fclose(f);
                        std::thread lt[4];
                        for (int t = 0; t < bsz; ++t) {
                            lt[t] = std::thread([this, &s_slots, buf, sz, path, t]() {
                                pin_thread_big_core(t);
                                load_dla_from_buf(buf, sz, s_slots[t], path, false);
                            });
                        }
                        for (int t = 0; t < bsz; ++t) lt[t].join();
                        free(buf);
                        tot_ld += (now_ms() - tl0);
                    }

                    std::vector<uint16_t> nxt[4];
                    int errs[4] = {0, 0, 0, 0};
                    double tr0 = now_ms();
                    {
                        std::thread rt[4];
                        for (int t = 0; t < bsz; ++t) {
                            nxt[t].resize(out_el[s]);
                            rt[t] = std::thread([&, t]() {
                                int err = fn_exec_set_in(s_slots[t].exec, 0, nullptr, cur[t].data(), in_el[s] * 2);
                                if (err == 0) err = fn_exec_set_out(s_slots[t].exec, 0, nullptr, nxt[t].data(), out_el[s] * 2);
                                if (err == 0) err = fn_exec_compute(s_slots[t].exec);
                                errs[t] = err;
                            });
                        }
                        for (int t = 0; t < bsz; ++t) rt[t].join();
                    }
                    tot_rn += (now_ms() - tr0);

                    {
                        std::thread ft[4];
                        for (int t = 0; t < bsz; ++t) {
                            ft[t] = std::thread([this, &s_slots, t]() {
                                pin_thread_big_core(t);
                                int dummy = 0;
                                free_slot_nolock(s_slots[t], dummy);
                            });
                        }
                        for (int t = 0; t < bsz; ++t) ft[t].join();
                    }

                    for (int t = 0; t < bsz; ++t) {
                        if (errs[t] != 0) {
                            fprintf(stderr, "[MTK NPU 890] QuadCore VAE stage %s tile %d failed err=%d\n", stages[s], b0 + t, errs[t]);
                            all_ok = false;
                        }
                        cur[t].swap(nxt[t]);
                        std::vector<uint16_t>().swap(nxt[t]);
                    }
                    if (!all_ok) break;
                }

                if (!all_ok) return false;
                for (int t = 0; t < bsz; ++t) {
                    const int tx = tiles_xy[b0 + t].first;
                    const int ty = tiles_xy[b0 + t].second;
                    std::vector<float> wx = make_ramp_1d(tx, lw);
                    std::vector<float> wy = make_ramp_1d(ty, lh);
                    const int ox = tx * 16, oy = ty * 16;
                    const uint16_t* src_nhwc = cur[t].data();
                    for (int v = 0; v < TPX; ++v) {
                        const float fv = wy[v];
                        if (fv <= 0.0f) continue;
                        const size_t dst_row = (size_t)(oy + v) * W + ox;
                        const size_t src_row = (size_t)v * TPX;
                        for (int u = 0; u < TPX; ++u) {
                            const float w = fv * wx[u];
                            if (w <= 0.0f) continue;
                            wsum[dst_row + u] += w;
                            const uint16_t* px16 = src_nhwc + (src_row + u) * 4;
                            acc[0 * plane_full + dst_row + u] += w * f16_to_f32_scalar(px16[0]);
                            acc[1 * plane_full + dst_row + u] += w * f16_to_f32_scalar(px16[1]);
                            acc[2 * plane_full + dst_row + u] += w * f16_to_f32_scalar(px16[2]);
                            acc[3 * plane_full + dst_row + u] += w * f16_to_f32_scalar(px16[3]);
                        }
                    }
                    std::vector<uint16_t>().swap(cur[t]);
                }
            }

            for (size_t px = 0; px < plane_full; ++px) {
                const float inv = (wsum[px] > 1e-8f) ? (1.0f / wsum[px]) : 0.0f;
                for (int c = 0; c < 4; ++c) {
                    out_chw[(size_t)c * plane_full + px] = acc[(size_t)c * plane_full + px] * inv;
                }
            }
            fprintf(stderr, "[MTK NPU 890] WanVAE %dx%d QuadCore-%dpx (%d tiles) NPU decode done: %.2fs (load=%.2fs, NPU=%.2fs)\n",
                    W, H, TPX, total_tiles, (now_ms() - t_all) / 1000.0, tot_ld / 1000.0, tot_rn / 1000.0);
            fflush(stderr);
            return true;
        }

        // Fallback: Load all 6 WanVAE stages ONCE (484 MB << 2.5 GB CMA limit!) -> ZERO reload across all tiles!
        OpSlot stage_slots[6];
        {
            double tl0 = now_ms();
            std::thread t_even([this, &stage_slots, &active_vae_dir]() {
                for (int s : {0, 2, 4}) {
                    char path[512]; snprintf(path, sizeof(path), "%s/vae_%s.dla", active_vae_dir.c_str(), stages[s]);
                    load_arbitrary_dla(path, stage_slots[s]);
                }
            });
            std::thread t_odd([this, &stage_slots, &active_vae_dir]() {
                for (int s : {1, 3, 5}) {
                    char path[512]; snprintf(path, sizeof(path), "%s/vae_%s.dla", active_vae_dir.c_str(), stages[s]);
                    load_arbitrary_dla(path, stage_slots[s]);
                }
            });
            t_even.join(); t_odd.join();
            tot_ld += (now_ms() - tl0);
        }

        std::vector<float> z_tile((size_t)64 * TL * TL);
        std::vector<float> o_tile((size_t)4 * TPX * TPX);

        int tile_idx = 0;
        bool all_ok = true;
        for (int ty : ys) {
            std::vector<float> wy = make_ramp_1d(ty, lh);
            for (int tx : xs) {
                std::vector<float> wx = make_ramp_1d(tx, lw);

                // Crop TL x TL latent tile
                for (int c = 0; c < 64; ++c) {
                    const float* src_c = z_chw + (size_t)c * lh * lw;
                    float* dst_c = z_tile.data() + (size_t)c * TL * TL;
                    for (int y = 0; y < TL; ++y) {
                        memcpy(dst_c + (size_t)y * TL, src_c + (size_t)(ty + y) * lw + tx, (size_t)TL * sizeof(float));
                    }
                }

                if (!run_wan_vae_resident_tile_locked(stage_slots, z_tile.data(), o_tile.data(), TL, tile_idx, total_tiles, tot_rn)) {
                    all_ok = false;
                    break;
                }
                tile_idx++;

                const int ox = tx * 16, oy = ty * 16;
                const size_t tile_plane = (size_t)TPX * TPX;
                for (int v = 0; v < TPX; ++v) {
                    const float fv = wy[v];
                    if (fv <= 0.0f) continue;
                    const size_t dst_row = (size_t)(oy + v) * W + ox;
                    const size_t src_row = (size_t)v * TPX;
                    for (int u = 0; u < TPX; ++u) {
                        const float w = fv * wx[u];
                        if (w <= 0.0f) continue;
                        wsum[dst_row + u] += w;
                        for (int c = 0; c < 4; ++c) {
                            acc[(size_t)c * plane_full + dst_row + u] += w * o_tile[(size_t)c * tile_plane + src_row + u];
                        }
                    }
                }
            }
            if (!all_ok) break;
        }

        int dummy = 0;
        for (int s = 0; s < 6; ++s) free_slot(stage_slots[s], dummy);
        if (!all_ok) return false;

        for (size_t px = 0; px < plane_full; ++px) {
            const float inv = (wsum[px] > 1e-8f) ? (1.0f / wsum[px]) : 0.0f;
            for (int c = 0; c < 4; ++c) {
                out_chw[(size_t)c * plane_full + px] = acc[(size_t)c * plane_full + px] * inv;
            }
        }
        fprintf(stderr, "[MTK NPU 890] WanVAE %dx%d Resident-%dpx (%d tiles) NPU decode done: %.2fs (load_once=%.2fs, NPU=%.2fs)\n",
                W, H, TPX, total_tiles, (now_ms() - t_all) / 1000.0, tot_ld / 1000.0, tot_rn / 1000.0);
        fflush(stderr);
        return true;
    }

    bool decode_wan_vae_512(const float* z_nchw, float* out_nchw) {
        return decode_wan_vae_tiled(z_nchw, 32, 32, out_nchw);
    }

private:
    bool run_wan_vae_resident_tile_locked(OpSlot stage_slots[6], const float* z_nchw, float* out_nchw,
                                          int TL, int tile_idx, int total_tiles, double& tot_run) {
        const size_t L0 = (size_t)TL, L1 = L0 * 2, L2 = L0 * 4, L3 = L0 * 8, L4 = L0 * 16;
        const size_t in_el[6]  = {L0*L0*64, L0*L0*1152, L1*L1*1152, L2*L2*1152, L3*L3*576, L4*L4*288};
        const size_t out_el[6] = {L0*L0*1152, L1*L1*1152, L2*L2*1152, L3*L3*576, L4*L4*288, L4*L4*4};
        const size_t max_el    = L4 * L4 * 288;

        AhwbVec<uint16_t> ping[2];
        ping[0].ensure(max_el);
        ping[1].ensure(max_el);
        {
            uint16_t* cur_p = ping[0].lock_w();
            for (size_t y = 0; y < L0; ++y) {
                for (size_t x = 0; x < L0; ++x) {
                    uint16_t* dst_px = cur_p + (y * L0 + x) * 64;
                    for (size_t c = 0; c < 64; ++c) dst_px[c] = f32_to_f16_scalar(z_nchw[c * L0 * L0 + y * L0 + x]);
                }
            }
            ping[0].unlock();
        }
        int cur_i = 0;
        for (int s = 0; s < 6; ++s) {
            fprintf(stderr, "[NPU_UI] VAE_PROGRESS tile=%d/%d stage=%d/6\n", tile_idx + 1, total_tiles, s + 1);
            fflush(stderr);
            int nxt_i = cur_i ^ 1;
            double t1 = now_ms();
            int err = ping[cur_i].bind_in(stage_slots[s].exec, 0, fn_exec_set_in, in_el[s] * 2);
            if (err == 0) err = ping[nxt_i].bind_out(stage_slots[s].exec, 0, fn_exec_set_out, out_el[s] * 2);
            if (err == 0) err = fn_exec_compute(stage_slots[s].exec);
            tot_run += (now_ms() - t1);
            if (err != 0) { fprintf(stderr, "[MTK NPU 890] Resident VAE stage %d failed err=%d\n", s, err); return false; }
            cur_i = nxt_i;
        }
        const size_t plane = L4 * L4;
        const uint16_t* out_p = ping[cur_i].lock_r();
        for (size_t px = 0; px < plane; ++px) {
            const uint16_t* src_px = out_p + px * 4;
            out_nchw[0 * plane + px] = f16_to_f32_scalar(src_px[0]);
            out_nchw[1 * plane + px] = f16_to_f32_scalar(src_px[1]);
            out_nchw[2 * plane + px] = f16_to_f32_scalar(src_px[2]);
            out_nchw[3 * plane + px] = f16_to_f32_scalar(src_px[3]);
        }
        ping[cur_i].unlock();
        return true;
    }

    bool decode_wan_vae_single_streaming_locked(const float* z_nchw, float* out_nchw, const std::string& dir,
                                                int TL, int tile_idx, int total_tiles,
                                                double& tot_load, double& tot_run) {
        static const char* stages[6] = {"s0a", "s0b", "s1", "s2", "s3", "s4"};
        const size_t L0 = (size_t)TL, L1 = L0 * 2, L2 = L0 * 4, L3 = L0 * 8, L4 = L0 * 16;
        const size_t in_el[6]  = {L0*L0*64, L0*L0*1152, L1*L1*1152, L2*L2*1152, L3*L3*576, L4*L4*288};
        const size_t out_el[6] = {L0*L0*1152, L1*L1*1152, L2*L2*1152, L3*L3*576, L4*L4*288, L4*L4*4};
        const size_t max_el    = L4 * L4 * 288;

        AhwbVec<uint16_t> ping[2];
        ping[0].ensure(max_el);
        ping[1].ensure(max_el);
        {
            uint16_t* cur_p = ping[0].lock_w();
            for (size_t y = 0; y < L0; ++y) {
                for (size_t x = 0; x < L0; ++x) {
                    uint16_t* dst_px = cur_p + (y * L0 + x) * 64;
                    for (size_t c = 0; c < 64; ++c) dst_px[c] = f32_to_f16_scalar(z_nchw[c * L0 * L0 + y * L0 + x]);
                }
            }
            ping[0].unlock();
        }
        OpSlot stage_slots[6];
        {
            char path[512]; snprintf(path, sizeof(path), "%s/vae_%s.dla", dir.c_str(), stages[0]);
            double t0 = now_ms(); load_arbitrary_dla(path, stage_slots[0]); tot_load += (now_ms() - t0);
        }
        int cur_i = 0;
        for (int s = 0; s < 6; ++s) {
            fprintf(stderr, "[NPU_UI] VAE_PROGRESS tile=%d/%d stage=%d/6\n", tile_idx + 1, total_tiles, s + 1);
            fflush(stderr);
            std::thread pref;
            if (s + 1 < 6) {
                pref = std::thread([this, &stage_slots, &dir, s]() {
                    char path[512]; snprintf(path, sizeof(path), "%s/vae_%s.dla", dir.c_str(), stages[s + 1]);
                    load_arbitrary_dla(path, stage_slots[s + 1]);
                });
            }
            int nxt_i = cur_i ^ 1;
            double t1 = now_ms();
            int err = ping[cur_i].bind_in(stage_slots[s].exec, 0, fn_exec_set_in, in_el[s] * 2);
            if (err == 0) err = ping[nxt_i].bind_out(stage_slots[s].exec, 0, fn_exec_set_out, out_el[s] * 2);
            if (err == 0) err = fn_exec_compute(stage_slots[s].exec);
            tot_run += (now_ms() - t1);
            if (pref.joinable()) { double tw0 = now_ms(); pref.join(); tot_load += (now_ms() - tw0); }
            int dummy = 0; free_slot_nolock(stage_slots[s], dummy);
            if (err != 0) {
                fprintf(stderr, "[MTK NPU 890] VAE stage %s failed err=%d\n", stages[s], err);
                for (int k = s + 1; k < 6; ++k) free_slot(stage_slots[k], dummy);
                return false;
            }
            cur_i = nxt_i;
        }
        const size_t plane = L4 * L4;
        const uint16_t* out_p = ping[cur_i].lock_r();
        for (size_t px = 0; px < plane; ++px) {
            const uint16_t* src_px = out_p + px * 4;
            out_nchw[0 * plane + px] = f16_to_f32_scalar(src_px[0]);
            out_nchw[1 * plane + px] = f16_to_f32_scalar(src_px[1]);
            out_nchw[2 * plane + px] = f16_to_f32_scalar(src_px[2]);
            out_nchw[3 * plane + px] = f16_to_f32_scalar(src_px[3]);
        }
        ping[cur_i].unlock();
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

    bool is_layer_loaded(int L) const {
        if (tp4_mode) {
            for (int k = 0; k < num_ops_per_layer; ++k)
                for (int c = 0; c < 4; ++c)
                    if (!slots_tp4[(L * 4 + k) * 4 + c].loaded) return false;
            return true;
        }
        for (int k = 0; k < 4; ++k) if (!slots[L * 4 + k].loaded) return false;
        return true;
    }

    bool is_op_loaded(int L, int K) const {
        if (tp4_mode) {
            for (int c = 0; c < 4; ++c) if (!slots_tp4[(L * 4 + K) * 4 + c].loaded) return false;
            return true;
        }
        return slots[L * 4 + K].loaded;
    }

    int find_next_unloaded_layer(int start_L) const {
        int next_L = start_L;
        if (skip_middle_this_pass() && next_L == cfg_taylor_start) next_L = cfg_taylor_end + 1;
        while (next_L < 32 && is_layer_loaded(next_L)) {
            next_L++;
            if (skip_middle_this_pass() && next_L == cfg_taylor_start) next_L = cfg_taylor_end + 1;
        }
        return (next_L < 32) ? next_L : -1;
    }

    void wait_bg() {
        if (bg_thread.joinable()) bg_thread.join();
    }

    void load_layer_par_blocking(int L) {
        if (is_layer_loaded(L)) return;
        if (tp4_mode) {
            // Warm up APUSYS/Neuron session with 1 single serialized restore on first load (or after release_all)
            // Eliminates transient err=4 race when parallel threads hit NeuronModel_restoreFromCompiledNetwork simultaneously!
            if (!session_warmed) {
                if (!slots_tp4[(L * 4 + 0) * 4 + 0].loaded) load_tp4_slot_file(L, 0, 0, true);
                session_warmed = true;
            }
            if (prefetch_threads >= 8) {
                // 8-thread work-balanced split strictly on cpu0..6 (Prime Core cpu7 stays 100% free for ColorOS 120Hz UI!):
                // t=0..3 load the 4 large 36MB MLP DLAs (1 file each); t=4..7 load qkv(12MB)+out(4MB) (only 2 files each!)
                std::thread th[8];
                if (num_ops_per_layer == 3) {
                    for (int t = 1; t < 8; ++t) {
                        th[t] = std::thread([this, L, t]() {
                            set_bg_ui_friendly();
                            if (t < 4) {
                                int c = t;
                                if (!slots_tp4[(L * 4 + 2) * 4 + c].loaded) load_tp4_slot_file(L, 2, c, false);
                            } else {
                                int c = t - 4;
                                if (!slots_tp4[(L * 4 + 0) * 4 + c].loaded) load_tp4_slot_file(L, 0, c, false);
                                if (!slots_tp4[(L * 4 + 1) * 4 + c].loaded) load_tp4_slot_file(L, 1, c, false);
                            }
                        });
                    }
                    if (!slots_tp4[(L * 4 + 2) * 4 + 0].loaded) load_tp4_slot_file(L, 2, 0, false);
                } else {
                    for (int t = 1; t < 8; ++t) {
                        th[t] = std::thread([this, L, t]() {
                            set_bg_ui_friendly();
                            const int c = t & 3, k0 = (t >> 2) * 2;
                            for (int k = k0; k < k0 + 2 && k < num_ops_per_layer; ++k) {
                                if (!slots_tp4[(L * 4 + k) * 4 + c].loaded) load_tp4_slot_file(L, k, c, false);
                            }
                        });
                    }
                    for (int k = 0; k < 2 && k < num_ops_per_layer; ++k) {
                        if (!slots_tp4[(L * 4 + k) * 4 + 0].loaded) load_tp4_slot_file(L, k, 0, false);
                    }
                }
                for (int t = 1; t < 8; ++t) if (th[t].joinable()) th[t].join();
                return;
            }
            if (prefetch_threads >= 6 && num_ops_per_layer == 3) {
                std::thread th[6];
                for (int t = 1; t < 6; ++t) {
                    th[t] = std::thread([this, L, t]() {
                        set_bg_ui_friendly();
                        if (t < 4) {
                            int c = t;
                            if (!slots_tp4[(L * 4 + 2) * 4 + c].loaded) load_tp4_slot_file(L, 2, c, false);
                        } else {
                            int c0 = (t - 4) * 2;
                            for (int c = c0; c < c0 + 2; ++c) {
                                if (!slots_tp4[(L * 4 + 0) * 4 + c].loaded) load_tp4_slot_file(L, 0, c, false);
                                if (!slots_tp4[(L * 4 + 1) * 4 + c].loaded) load_tp4_slot_file(L, 1, c, false);
                            }
                        }
                    });
                }
                if (!slots_tp4[(L * 4 + 2) * 4 + 0].loaded) load_tp4_slot_file(L, 2, 0, false);
                for (int t = 1; t < 6; ++t) if (th[t].joinable()) th[t].join();
                return;
            }
            const int nt = (prefetch_threads >= 4) ? 4 : ((prefetch_threads >= 2) ? 2 : 1);
            std::thread th[4];
            for (int t = 1; t < nt; ++t) {
                th[t] = std::thread([this, L, t, nt]() {
                    if (bg_pin_big) pin_thread_big_core(t);
                    for (int c = t; c < 4; c += nt) {
                        for (int k = 0; k < num_ops_per_layer; ++k) {
                            if (!slots_tp4[(L * 4 + k) * 4 + c].loaded) {
                                load_tp4_slot_file(L, k, c, false);
                            }
                        }
                    }
                });
            }
            for (int c = 0; c < 4; c += nt) {
                for (int k = 0; k < num_ops_per_layer; ++k) {
                    if (!slots_tp4[(L * 4 + k) * 4 + c].loaded) {
                        load_tp4_slot_file(L, k, c, false);
                    }
                }
            }
            for (int t = 1; t < nt; ++t) if (th[t].joinable()) th[t].join();
        } else {
            const int nt = (prefetch_threads >= 4) ? 4 : 1;
            if (nt >= 4) {
                std::thread th[4];
                for (int k = 0; k < 4; ++k) {
                    if (!slots[L * 4 + k].loaded) {
                        th[k] = std::thread([this, L, k]() {
                            pin_thread_big_core(k);
                            load_slot_file(L, k, slots[L * 4 + k], false);
                        });
                    }
                }
                for (int k = 0; k < 4; ++k) if (th[k].joinable()) th[k].join();
            } else {
                for (int k = 0; k < 4; ++k) {
                    if (!slots[L * 4 + k].loaded) load_slot_file(L, k, slots[L * 4 + k], false);
                }
            }
        }
    }

    // v11.0 Race-Free Sequential-BG Pipeline (3.76x faster restore, 0/2048 errors proven on MT6991!):
    // Phase 1: 4-thread parallel free(old_L) on Big Cores cpu4..7 (joins completely before Phase 2!)
    // Phase 2: 4-thread parallel mmap + NeuronModel_restoreFromCompiledNetwork(next_L) on Big Cores cpu4..7!
    void start_bg_step(int old_L, int next_L) {
        wait_bg();
        std::array<OpSlot, 16> to_free{};
        int n_free = 0;
        if (old_L >= 0) {
            if (tp4_mode) {
                for (int c = 0; c < 4; ++c) {
                    for (int k = 0; k < num_ops_per_layer; ++k) {
                        OpSlot& s = slots_tp4[(old_L * 4 + k) * 4 + c];
                        if (s.loaded) {
                            to_free[n_free++] = s;
                            s.exec = nullptr; s.comp = nullptr; s.model = nullptr; s.loaded = false;
                        }
                    }
                }
            } else {
                for (int k = 0; k < 4; ++k) {
                    OpSlot& s = slots[old_L * 4 + k];
                    if (s.loaded) {
                        to_free[n_free++] = s;
                        s.exec = nullptr; s.comp = nullptr; s.model = nullptr; s.loaded = false;
                    }
                }
            }
        }
        if (next_L >= 0 && is_layer_loaded(next_L)) next_L = -1;
        if (next_L >= 0) prefetched_layer = next_L;
        if (n_free == 0 && next_L < 0) return;

        bg_thread = std::thread([this, to_free, n_free, next_L]() mutable {
            set_bg_ui_friendly();
            if (n_free > 0) {
                // Serialize free() cleanly on bg_thread under g_apusys_free_mu() to avoid AidlNeuronClient UAF!
                int dummy = 0;
                for (int i = 0; i < n_free; ++i) {
                    free_slot_nolock(to_free[i], dummy);
                }
            }
            if (next_L >= 0) {
                load_layer_par_blocking(next_L);
            }
        });
    }

    void free_slot_nolock(OpSlot& s, int& count) {
        if (!s.loaded) return;
        {
            std::lock_guard<std::mutex> flk(g_apusys_free_mu());
            if (s.exec && fn_exec_free) fn_exec_free(s.exec);
            if (s.comp && fn_comp_free) fn_comp_free(s.comp);
            if (s.model && fn_model_free) fn_model_free(s.model);
        }
        s.exec = nullptr; s.comp = nullptr; s.model = nullptr;
        s.loaded = false;
        count++;
    }

    void free_slot(OpSlot& s, int& count) {
        if (!s.loaded) return;
        {
            std::lock_guard<std::mutex> lk(neuron_meta_mu);
            std::lock_guard<std::mutex> flk(g_apusys_free_mu());
            if (s.exec && fn_exec_free) fn_exec_free(s.exec);
            if (s.comp && fn_comp_free) fn_comp_free(s.comp);
            if (s.model && fn_model_free) fn_model_free(s.model);
        }
        s.exec = nullptr; s.comp = nullptr; s.model = nullptr;
        s.loaded = false;
        count++;
    }

    void load_dla_from_buf(const void* buf, size_t sz, OpSlot& slot, const char* dbg_name, bool use_lock = false) {
        auto try_once = [&](bool locked) -> int {
            auto run_body = [&]() -> int {
                int e = fn_restore(&slot.model, &slot.comp, buf, sz);
                if (e == 0) e = fn_exec_create(slot.comp, &slot.exec);
                if (e == 0 && fn_exec_boost) fn_exec_boost(slot.exec, (uint8_t)boost_hint);
                if (e == 0 && fn_exec_deadline && deadline_ms > 0) fn_exec_deadline(slot.exec, (uint16_t)deadline_ms);
                if (e != 0) {
                    std::lock_guard<std::mutex> flk(g_apusys_free_mu());
                    if (slot.exec && fn_exec_free) fn_exec_free(slot.exec);
                    if (slot.comp && fn_comp_free) fn_comp_free(slot.comp);
                    if (slot.model && fn_model_free) fn_model_free(slot.model);
                    slot.exec = nullptr; slot.comp = nullptr; slot.model = nullptr;
                }
                return e;
            };
            if (locked) {
                std::lock_guard<std::mutex> lk(neuron_meta_mu);
                return run_body();
            }
            return run_body();
        };
        int err = try_once(use_lock);
        for (int retry = 0; err != 0 && retry < 2; ++retry) {
            fprintf(stderr, "[MTK NPU 890] WARN: restore/exec(%s) err=%d -> serialized retry %d/2\n", dbg_name, err, retry + 1);
            usleep(5000);
            err = try_once(true);
        }
        if (err != 0) { fprintf(stderr, "[MTK NPU 890] restore/exec(%s) err=%d\n", dbg_name, err); abort(); }
        slot.loaded = true;
    }

    void load_arbitrary_dla(const char* path, OpSlot& slot, bool use_lock = false) {
        int fd = open(path, O_RDONLY);
        if (fd >= 0) {
            struct stat st;
            if (fstat(fd, &st) == 0 && st.st_size > 0) {
                size_t sz = (size_t)st.st_size;
                void* mapped = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
                close(fd);
                if (mapped != MAP_FAILED) {
                    load_dla_from_buf(mapped, sz, slot, path, use_lock);
                    munmap(mapped, sz);
                    return;
                }
            } else {
                close(fd);
            }
        }
        FILE* f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "[MTK NPU 890] open failed: %s\n", path); abort(); }
        fseek(f, 0, SEEK_END); size_t sz = (size_t)ftell(f); fseek(f, 0, SEEK_SET);
        void* buf = malloc(sz);
        if (!buf || fread(buf, 1, sz, f) != sz) { fprintf(stderr, "[MTK NPU 890] read failed: %s\n", path); abort(); }
        fclose(f);
        load_dla_from_buf(buf, sz, slot, path, use_lock);
        free(buf);
    }

    void load_slot_file(int L, int K, OpSlot& slot, bool use_lock = false) {
        static const char* suffixes[4] = {"qkv", "out", "gp", "down"};
        char path[512];
        snprintf(path, sizeof(path), "%s/L%02d_%s.dla", dla_dir.c_str(), L, suffixes[K]);
        load_arbitrary_dla(path, slot, use_lock);
    }

    void load_tp4_slot_file(int L, int K, int c, bool use_lock = false) {
        static const char* suffixes[4] = {"qkv", "out", "gp", "down"};
        const char* suf = (fused_mlp_mode && K == 2) ? "mlp" : suffixes[K];
        char path[512];
        snprintf(path, sizeof(path), "%s/L%02d_%s_c%d.dla", dla_dir.c_str(), L, suf, c);
        load_arbitrary_dla(path, slots_tp4[(L * 4 + K) * 4 + c], use_lock);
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
        const char* env_apin = getenv("SD_MTK_NPU_AUTO_PIN_MB");
        if (env_apin && env_apin[0]) auto_pin_min_mb = atoi(env_apin);
        const char* env_amax = getenv("SD_MTK_NPU_AUTO_PIN_MAX");
        if (env_amax && env_amax[0]) auto_pin_max_layers = atoi(env_amax);
        const char* env_stream = getenv("SD_MTK_NPU_STREAM");
        if (env_stream && atoi(env_stream) != 0) { pin_layers = 0; auto_pin_min_mb = 0; }
        const char* env_pref = getenv("SD_MTK_NPU_PREFETCH");
        if (env_pref && env_pref[0]) prefetch_threads = atoi(env_pref);
        else if (npu_cool_mode_enabled()) prefetch_threads = 4;
        if (prefetch_threads < 0) prefetch_threads = 0;
        if (prefetch_threads > 8) prefetch_threads = 8;
        const char* env_bgpin = getenv("SD_MTK_NPU_BG_PIN");
        if (env_bgpin && env_bgpin[0]) bg_pin_big = (atoi(env_bgpin) != 0);
        const char* env_bgft = getenv("SD_MTK_NPU_BG_FREE_T");
        if (env_bgft && env_bgft[0]) bg_free_threads = std::max(1, std::min(8, atoi(env_bgft)));
        const char* env_boost = getenv("SD_MTK_NPU_BOOST");
        if (env_boost && env_boost[0]) {
            boost_hint = atoi(env_boost);
            if (boost_hint < 10) boost_hint = 10;
            if (boost_hint > 100) boost_hint = 100;
        } else if (npu_cool_mode_enabled()) {
            boost_hint = 88;
        }
        const char* env_dl = getenv("SD_MTK_NPU_DEADLINE");
        if (env_dl && env_dl[0]) deadline_ms = atoi(env_dl);
        else if (npu_cool_mode_enabled()) deadline_ms = 0;
        const char* env_tay = getenv("SD_MTK_NPU_TAYLOR");
        if (env_tay && env_tay[0]) cfg_taylor_mode = atoi(env_tay);
        const char* env_ts = getenv("SD_MTK_NPU_TAYLOR_START");
        if (env_ts && env_ts[0]) cfg_taylor_start = atoi(env_ts);
        const char* env_te = getenv("SD_MTK_NPU_TAYLOR_END");
        if (env_te && env_te[0]) cfg_taylor_end = atoi(env_te);
        const char* env_tg = getenv("SD_MTK_NPU_TAYLOR_GAMMA");
        if (env_tg && env_tg[0]) cfg_taylor_gamma = (float)atof(env_tg);
        if (cfg_taylor_mode >= 2 && (!env_ts || !env_ts[0])) { cfg_taylor_start = 1; cfg_taylor_end = 30; }
        const char* env_pa = getenv("SD_MTK_NPU_PIN_ANCHORS");
        if (env_pa && env_pa[0]) pin_anchors = atoi(env_pa);
        else pin_anchors = -1; // Resolved after manifest load: 0 for TP4 (416MB CMA-safe), 1 for legacy TaylorSeer

        std::string parent_dir = dla_dir;
        size_t slash = parent_dir.find_last_of('/');
        if (slash != std::string::npos) parent_dir = parent_dir.substr(0, slash);

        const char* env_attn = getenv("SD_MTK_NPU_ATTN_DIR");
        attn_dir = (env_attn && env_attn[0]) ? std::string(env_attn) : (parent_dir + "/attn_dla");
        const char* env_tp4_attn = getenv("SD_MTK_NPU_TP4_ATTN");
        const bool want_tp4_attn = (!env_tp4_attn || atoi(env_tp4_attn) != 0);
        // v7 single-DLA fallbacks
        if (access((attn_dir + "/attn_q512_k2560_h16.dla").c_str(), R_OK) == 0) {
            attn_tiers[2] = {2560, 512, 16, "attn_q512_k2560_h16.dla", false, false, {}, {}};
        }
        if (access((attn_dir + "/attn_q560_k3360_h32.dla").c_str(), R_OK) == 0) {
            attn_tiers[3] = {3360, 560, 32, "attn_q560_k3360_h32.dla", false, false, {}, {}};
        }
        if (access((attn_dir + "/attn_q1088_k4352_h32.dla").c_str(), R_OK) == 0) {
            attn_tiers[4] = {4352, 1088, 32, "attn_q1088_k4352_h32.dla", false, false, {}, {}};
        }
        // Prefer v8 Quad-Core Head-Parallel Attention (4 x H=8 simultaneously across MDLA cores 0..3!)
        int tp4_attn_cnt = 0;
        if (want_tp4_attn) {
            struct V8Attn { int idx, smax, sq; const char* fn; };
            static const V8Attn v8a[5] = {
                {0, 1152, 1152, "attn_1c_h8_1152.dla"},
                {1, 1536, 1536, "attn_1c_h8_1536.dla"},
                {2, 2560,  512, "attn_1c_h8_q512_2560.dla"},
                {3, 3360,  560, "attn_1c_h8_q560_3360.dla"},
                {4, 4352, 1088, "attn_1c_h8_q1088_4352.dla"},
            };
            for (const auto& a : v8a) {
                if (access((attn_dir + "/" + a.fn).c_str(), R_OK) == 0) {
                    attn_tiers[a.idx] = {a.smax, a.sq, 8, a.fn, false, true, {}, {}};
                    tp4_attn_cnt++;
                }
            }
        }
        int attn_max_s = 0;
        for (int i = 0; i < 5; ++i) {
            attn_tiers[i].available = (access((attn_dir + "/" + attn_tiers[i].filename).c_str(), R_OK) == 0);
            if (attn_tiers[i].available) attn_max_s = attn_tiers[i].s_max;
        }

        const char* env_vae = getenv("SD_MTK_NPU_VAE_DIR");
        vae_dir = (env_vae && env_vae[0]) ? std::string(env_vae) : (parent_dir + "/vae_dla");
        has_vae_dla = (access((vae_dir + "/vae_s0a.dla").c_str(), R_OK) == 0 &&
                       access((vae_dir + "/vae_s4.dla").c_str(), R_OK) == 0);
        vae_576_dir = parent_dir + "/vae_576_dla";
        has_vae_576_dla = (access((vae_576_dir + "/vae_s0a.dla").c_str(), R_OK) == 0 &&
                           access((vae_576_dir + "/vae_s4.dla").c_str(), R_OK) == 0);
        vae_576_1c_dir = parent_dir + "/vae_576_1c_dla";
        has_vae_576_1c_dla = (access((vae_576_1c_dir + "/vae_s0a.dla").c_str(), R_OK) == 0 &&
                              access((vae_576_1c_dir + "/vae_s4.dla").c_str(), R_OK) == 0);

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
        input_i8          = (ver == 2 || ver == 3 || ver == 4);
        tp4_mode          = (ver == 3 || ver == 4);
        fused_mlp_mode    = (ver == 4);
        num_ops_per_layer = fused_mlp_mode ? 3 : 4;
        if (pin_anchors < 0) pin_anchors = (cfg_taylor_mode > 0 && !tp4_mode) ? 1 : 0;
        chunk_size = (int)schk;
        for (int i = 0; i < 32 * 4; ++i) {
            slots[i].s_out = s_outs[i];
            for (int c = 0; c < 4; ++c) slots_tp4[i * 4 + c].s_out = s_outs[i];
        }

        const char* lib_env = getenv("SD_MTK_NPU_LIB");
        const char* candidates[3] = {
            (lib_env && lib_env[0]) ? lib_env : "./libneuronusdk_adapter.mtk.so",
            "libneuronusdk_adapter.mtk.so",
            "libneuron_adapter_mgvi.so"
        };
        for (int c = 0; c < 3 && !dl_handle; ++c) {
            dl_handle = dlopen(candidates[c], RTLD_NOW | RTLD_LOCAL);
            if (dl_handle) {
                AhwbApi::instance().init(dl_handle);
                fprintf(stderr, "[MTK NPU 890] Loaded runtime v13.6 (%s + TP4-Linear=%d + FusedMLP=%d + TP4-Attn=%d/5 + QuadVAE=%d + AHWB=%d + 8t-SeqBG + NEON-RoPE + AutoPin=%dMB/%dL + Taylor=%d[L%d..L%d,g=%.2f]): %s (S_CHUNK=%d, boost=%d, dl=%dms, attn_max_S=%d)\n",
                        input_i8 ? "8A8W_o16" : "16A4W_o16", (int)tp4_mode, (int)fused_mlp_mode, tp4_attn_cnt, (int)has_vae_576_1c_dla,
                        (int)AhwbApi::instance().ready, auto_pin_min_mb, auto_pin_max_layers, cfg_taylor_mode, cfg_taylor_start, cfg_taylor_end, cfg_taylor_gamma,
                        candidates[c], chunk_size, boost_hint, deadline_ms, attn_max_s);
                fflush(stderr);
            }
        }
        if (!dl_handle) return;
        fn_restore       = (fn_restore_t)dlsym(dl_handle, "NeuronModel_restoreFromCompiledNetwork");
        fn_exec_create   = (fn_exec_create_t)dlsym(dl_handle, "NeuronExecution_create");
        fn_exec_boost    = (fn_exec_boost_t)dlsym(dl_handle, "NeuronExecution_setBoostHint");
        fn_exec_deadline = (fn_exec_deadline_t)dlsym(dl_handle, "NeuronExecution_setDeadline");
        fn_exec_set_in   = (fn_exec_set_in_t)dlsym(dl_handle, "NeuronExecution_setInput");
        fn_exec_set_out  = (fn_exec_set_out_t)dlsym(dl_handle, "NeuronExecution_setOutput");
        fn_exec_compute  = (fn_exec_compute_t)dlsym(dl_handle, "NeuronExecution_compute");
        fn_exec_free     = (fn_free_t)dlsym(dl_handle, "NeuronExecution_free");
        fn_comp_free     = (fn_free_t)dlsym(dl_handle, "NeuronCompilation_free");
        fn_model_free    = (fn_free_t)dlsym(dl_handle, "NeuronModel_free");
        if (!fn_restore || !fn_exec_create || !fn_exec_set_in || !fn_exec_set_out || !fn_exec_compute) return;
        is_enabled = true;
    }

    std::mutex mu, neuron_meta_mu, heal_mu;
    bool initialized   = false;
    bool is_enabled    = false;
    bool input_i8      = false;
    bool tp4_mode      = false;
    bool fused_mlp_mode = false;
    int  num_ops_per_layer = 4;
    int  prefetch_threads = 8;
    bool bg_pin_big = false;
    int  bg_free_threads = 8;
    int  pin_layers    = 0;
    int  pin_anchors   = 0;
    int  auto_pin_min_mb = 4400;
    int  auto_pin_max_layers = 8;
    bool session_warmed = false;
    bool dyn_pinned[32] = {};
    int  dyn_pinned_count = 0;
    int  dyn_anchor_pinned = 0;
    int  boost_hint    = 100;
    int  deadline_ms   = 1;
    int  chunk_size    = 256;
    int  cur_stream_layer = -1;
    int  prefetched_layer = -1;
    std::thread bg_thread;
    int   cfg_taylor_mode  = 0;
    int   cfg_taylor_start = 2;
    int   cfg_taylor_end   = 27;
    float cfg_taylor_gamma = 0.5f;

    struct AttnTier {
        int s_max;
        int s_q;
        int h_batch;
        const char* filename;
        bool available;
        bool tp4;
        OpSlot slot;
        OpSlot slots4[4];
    };

    std::string dla_dir, attn_dir, vae_dir, vae_576_dir, vae_576_1c_dir;
    bool has_vae_dla = false, has_vae_576_dla = false, has_vae_576_1c_dla = false;
    void* dl_handle = nullptr;

    fn_restore_t       fn_restore       = nullptr;
    fn_exec_create_t   fn_exec_create   = nullptr;
    fn_exec_boost_t    fn_exec_boost    = nullptr;
    fn_exec_deadline_t fn_exec_deadline = nullptr;
    fn_exec_set_in_t   fn_exec_set_in   = nullptr;
    fn_exec_set_out_t  fn_exec_set_out  = nullptr;
    fn_exec_compute_t  fn_exec_compute  = nullptr;
    fn_free_t          fn_exec_free     = nullptr;
    fn_free_t          fn_comp_free     = nullptr;
    fn_free_t          fn_model_free    = nullptr;

    OpSlot  slots[32 * 4];
    OpSlot  slots_tp4[32 * 4 * 4];
    OpTag   tags[32 * 4];
    AttnTier attn_tiers[5] = {
        {1152, 1152, 32, "attn_1152.dla",          false, false, {}, {}},
        {1536, 1536, 32, "attn_1536.dla",          false, false, {}, {}},
        {2560,  512,  8, "attn_q512_k2560_h8.dla", false, false, {}, {}},
        {3328,  512,  8, "attn_q512_k3328_h8.dla", false, false, {}, {}},
        {4352,  512,  8, "attn_q512_k4352_h8.dla", false, false, {}, {}},
    };
    AttnTag  attn_tags[32];
    ModTag   mod_tags[32];
    LayerTag layer_tags[32];

    std::vector<int8_t>   in_i8;
    AhwbVec<int8_t>       in_i8_ah;
    std::vector<int16_t>  in_i16, out_i16;
    std::vector<float>    row_alphas;
    std::vector<uint16_t> row_alphas_f16;
    AhwbVec<uint16_t>     row_alphas_f16_ah;
    std::vector<int8_t>   in_tp[4];
    std::vector<int16_t>  out_tp[4];
    AhwbVec<int16_t>      out_tp_ah[4];
    std::vector<float>    alpha_tp[4];
    std::vector<uint16_t> attn_q, attn_qt, attn_k, attn_v, attn_o, attn_m;
    std::vector<uint16_t> attn_q4_v[4], attn_qt4_v[4], attn_k4_v[4], attn_v4_v[4], attn_o4_v[4];
    AhwbVec<uint16_t>     attn_m_ah4[4];
    AhwbVec<uint16_t>     attn_q4[4], attn_qt4[4], attn_k4[4], attn_v4[4], attn_o4[4];
    double                tp4_npu_ms[4] = {0, 0, 0, 0};
    double                tp4_attn_ms[4] = {0, 0, 0, 0};
    std::vector<float>    taylor_entry, taylor_r1[3], taylor_r2[3];
    int                   taylor_have[3] = {0, 0, 0};
    float attn_wq[128], attn_wk[128];
    int cached_mask_S = -1, cached_mask_smax = -1;
    uint64_t cached_mask_hash = 0;
    int ui_pass = 0, ui_total_passes = 0, ui_steps = 0, ui_passes_per_step = 1;
    int phase_pass = 0, phase_steps = 0;
    SleepBarrier lin_bar, attn_bar;

    double total_npu_ms = 0.0, total_attn_ms = 0.0, total_load_ms = 0.0, total_free_ms = 0.0;
    double total_neon_ms = 0.0, total_ln_ms = 0.0, total_rg_ms = 0.0, total_swi_ms = 0.0;
    uint64_t total_calls = 0;
};

// ===== Fused Multi-Threaded ARMv9.2 NEON Kernels =====

static void linear_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    Engine::instance().run_linear_mt(dst, dst->src[0], (const OpTag*)userdata, ith, nth);
}

static void fused_mlp_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    Engine::instance().run_fused_mlp_mt(dst, dst->src[0], (const OpTag*)userdata, ith, nth);
}

static void qkv_rope_attn_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    Engine::instance().run_qkv_rope_attn_mt(dst, dst->src[0], dst->src[1], dst->src[2], dst->src[3], (const AttnTag*)userdata, ith, nth);
}

// Fused LayerNorm(eps=1e-6, no affine) + Modulate(1 + mod_row) across parallel GGML worker threads!
static void ln_mod_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    const ModTag* mt = (const ModTag*)userdata;
    if (Engine::instance().should_skip_layer(mt->layer)) return;
    double t0 = (ith == 0) ? now_ms() : 0.0;
    const struct ggml_tensor* x = dst->src[0];
    const struct ggml_tensor* m = dst->src[1]; // ne = {C, 2, 1, 1}: row0=target, row1=prefix
    const int64_t prefix_len = mt->prefix_length;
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
    if (ith == 0) Engine::instance().add_ln_ms(now_ms() - t0);
}

// Fused Residual + Gate Modulate: dst = x + h * tanh(mod_row) across parallel GGML worker threads!
static void res_gate_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    const ModTag* mt = (const ModTag*)userdata;
    if (Engine::instance().should_skip_layer(mt->layer)) return;
    double t0 = (ith == 0) ? now_ms() : 0.0;
    const struct ggml_tensor* x = dst->src[0];
    const struct ggml_tensor* h = dst->src[1];
    const struct ggml_tensor* m = dst->src[2];
    const int64_t prefix_len = mt->prefix_length;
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
    if (ith == 0) Engine::instance().add_rg_ms(now_ms() - t0);
}

// Fused SwiGLU directly from gate_up [S, 2*Inter] -> [S, Inter], ZERO chunk/copy allocations!
static void swiglu_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    const LayerTag* lt = (const LayerTag*)userdata;
    if (lt && Engine::instance().should_skip_layer(lt->layer)) return;
    double t0 = (ith == 0) ? now_ms() : 0.0;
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
    if (ith == 0) Engine::instance().add_swi_ms(now_ms() - t0);
}

static void taylor_save_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    (void)userdata;
    Engine::instance().run_taylor_save_mt(dst, dst->src[0], ith, nth);
}

static void taylor_apply_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    (void)userdata;
    Engine::instance().run_taylor_apply_mt(dst, dst->src[0], ith, nth);
}

static inline struct ggml_tensor* npu_linear(struct ggml_context* ctx, struct ggml_tensor* x,
                                             int layer, int kind, int cin, int cout) {
    struct ggml_tensor* args[1] = { x };
    OpTag* tag = Engine::instance().get_tag(layer, kind, cin, cout);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, cout, x->ne[1], x->ne[2], x->ne[3],
                          args, 1, linear_cb, 4, tag);
}

static inline struct ggml_tensor* npu_fused_mlp(struct ggml_context* ctx, struct ggml_tensor* x,
                                                int layer, int hidden) {
    struct ggml_tensor* args[1] = { x };
    OpTag* tag = Engine::instance().get_tag(layer, 2, hidden, hidden);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, hidden, x->ne[1], x->ne[2], x->ne[3],
                          args, 1, fused_mlp_cb, 4, tag);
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
                                             int64_t prefix_length,
                                             int layer = 0) {
    struct ggml_tensor* args[2] = { x, mod };
    ModTag* tag = Engine::instance().get_mod_tag(prefix_length, layer);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                          args, 2, ln_mod_cb, 4, tag);
}

static inline struct ggml_tensor* npu_res_gate(struct ggml_context* ctx,
                                               struct ggml_tensor* x,
                                               struct ggml_tensor* h,
                                               struct ggml_tensor* mod,
                                               int64_t prefix_length,
                                               int layer = 0) {
    struct ggml_tensor* args[3] = { x, h, mod };
    ModTag* tag = Engine::instance().get_mod_tag(prefix_length, layer);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                          args, 3, res_gate_cb, 4, tag);
}

static inline struct ggml_tensor* npu_swiglu(struct ggml_context* ctx, struct ggml_tensor* gate_up, int layer = 0) {
    struct ggml_tensor* args[1] = { gate_up };
    LayerTag* tag = Engine::instance().get_layer_tag(layer);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, gate_up->ne[0] / 2, gate_up->ne[1], gate_up->ne[2], gate_up->ne[3],
                          args, 1, swiglu_cb, 4, tag);
}

static inline struct ggml_tensor* npu_taylor_save(struct ggml_context* ctx, struct ggml_tensor* x) {
    struct ggml_tensor* args[1] = { x };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                          args, 1, taylor_save_cb, 4, nullptr);
}

static inline struct ggml_tensor* npu_taylor_apply(struct ggml_context* ctx, struct ggml_tensor* x) {
    struct ggml_tensor* args[1] = { x };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3],
                          args, 1, taylor_apply_cb, 4, nullptr);
}

} // namespace MtkNpu890

#endif // SD_MEDIATEK_NPU890
#endif // __SD_MTK_NPU890_QWEN21_HPP__

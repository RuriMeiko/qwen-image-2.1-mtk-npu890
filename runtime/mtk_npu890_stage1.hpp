#ifndef __SD_MTK_NPU890_STAGE1_HPP__
#define __SD_MTK_NPU890_STAGE1_HPP__

#ifdef SD_MEDIATEK_NPU890

#include "model/diffusion/mtk_npu890_qwen21.hpp"

namespace MtkNpu890 {

static inline void dequant_i16_add_bias_neon(const int16_t* src, const float* bias, float* dst, size_t n, float scale) {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 8 <= n; i += 8) {
        int16x8_t v = vld1q_s16(src + i);
        float32x4_t f0 = vfmaq_f32(vld1q_f32(bias + i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))),  vs);
        float32x4_t f1 = vfmaq_f32(vld1q_f32(bias + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(v))), vs);
        vst1q_f32(dst + i,     f0);
        vst1q_f32(dst + i + 4, f1);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = (float)src[i] * scale + bias[i];
    }
}

static inline void dequant_sum4_add_bias_neon(const int16_t* p0, const int16_t* p1,
                                              const int16_t* p2, const int16_t* p3,
                                              const float* bias, float* dst, size_t n,
                                              float s0, float s1, float s2, float s3) {
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vs0 = vdupq_n_f32(s0), vs1 = vdupq_n_f32(s1);
    float32x4_t vs2 = vdupq_n_f32(s2), vs3 = vdupq_n_f32(s3);
    for (; i + 8 <= n; i += 8) {
        int16x8_t v0 = vld1q_s16(p0 + i), v1 = vld1q_s16(p1 + i);
        int16x8_t v2 = vld1q_s16(p2 + i), v3 = vld1q_s16(p3 + i);
        float32x4_t lo = vfmaq_f32(vld1q_f32(bias + i), vcvtq_f32_s32(vmovl_s16(vget_low_s16(v0))), vs0);
        lo = vfmaq_f32(lo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v1))), vs1);
        lo = vfmaq_f32(lo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v2))), vs2);
        lo = vfmaq_f32(lo, vcvtq_f32_s32(vmovl_s16(vget_low_s16(v3))), vs3);
        float32x4_t hi = vfmaq_f32(vld1q_f32(bias + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(v0))), vs0);
        hi = vfmaq_f32(hi, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v1))), vs1);
        hi = vfmaq_f32(hi, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v2))), vs2);
        hi = vfmaq_f32(hi, vcvtq_f32_s32(vmovl_s16(vget_high_s16(v3))), vs3);
        vst1q_f32(dst + i,     lo);
        vst1q_f32(dst + i + 4, hi);
    }
#endif
    for (; i < n; ++i) {
        dst[i] = bias[i] + (float)p0[i] * s0 + (float)p1[i] * s1 + (float)p2[i] * s2 + (float)p3[i] * s3;
    }
}

// L1-cache fused SwiGLU + dynamic int16 quantization:
//   mid[i] = silu(gate_i16[i] * sc_gp) * (up_i16[i] * sc_gp)
//   returns alpha = max(|mid|) and writes int16_t round(mid * 32767 / alpha)
static inline float swiglu_i16_requant_i16_neon(const int16_t* gate_i16, const int16_t* up_i16,
                                                float* tmp_f32, int16_t* dst_i16, size_t n, float sc_gp) {
    float vmax = 1e-8f;
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t vsc = vdupq_n_f32(sc_gp);
    float32x4_t v1  = vdupq_n_f32(1.0f);
    float32x4_t vm0 = vdupq_n_f32(1e-8f), vm1 = vdupq_n_f32(1e-8f);
    for (; i + 8 <= n; i += 8) {
        int16x8_t vg = vld1q_s16(gate_i16 + i);
        int16x8_t vu = vld1q_s16(up_i16 + i);
        float32x4_t g0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(vg))),  vsc);
        float32x4_t g1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(vg))), vsc);
        float32x4_t u0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(vu))),  vsc);
        float32x4_t u1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(vu))), vsc);
        float32x4_t m0 = vmulq_f32(vdivq_f32(g0, vaddq_f32(v1, fast_exp_neg_neon(g0))), u0);
        float32x4_t m1 = vmulq_f32(vdivq_f32(g1, vaddq_f32(v1, fast_exp_neg_neon(g1))), u1);
        vst1q_f32(tmp_f32 + i,     m0);
        vst1q_f32(tmp_f32 + i + 4, m1);
        vm0 = vmaxq_f32(vm0, vabsq_f32(m0));
        vm1 = vmaxq_f32(vm1, vabsq_f32(m1));
    }
    vmax = vmaxvq_f32(vmaxq_f32(vm0, vm1));
#endif
    for (; i < n; ++i) {
        float g = (float)gate_i16[i] * sc_gp;
        float u = (float)up_i16[i] * sc_gp;
        float gc = (g > 40.0f) ? 40.0f : ((g < -40.0f) ? -40.0f : g);
        float m = (g / (1.0f + expf(-gc))) * u;
        tmp_f32[i] = m;
        float a = fabsf(m);
        if (a > vmax) vmax = a;
    }
    quant_f32_to_i16_neon(tmp_f32, dst_i16, n, 32767.0f / vmax);
    return vmax;
}

// L1-cache fused Bias + GELU (tanh or erf) + dynamic int16 quantization:
//   mid[i] = gelu(src_i16[i] * sc + bias[i])
//   returns alpha = max(|mid|) and writes int16_t round(mid * 32767 / alpha)
static inline float gelu_bias_i16_requant_i16(const int16_t* src_i16, const float* bias,
                                              float* tmp_f32, int16_t* dst_i16, size_t n,
                                              float sc, bool use_erf) {
    float vmax = 1e-8f;
    const float kSqrt2OverPi = 0.7978845608028654f;
    const float kInvSqrt2    = 0.7071067811865475f;
    size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    if (!use_erf) {
        // Exact algebraic identity: 0.5*x*(1 + tanh(t)) == x / (1 + exp(-2*t)),
        // where 2*t = 1.5957691216 * x * (1 + 0.044715 * x^2)
        float32x4_t vsc  = vdupq_n_f32(sc);
        float32x4_t v1   = vdupq_n_f32(1.0f);
        float32x4_t vc0  = vdupq_n_f32(1.5957691216057308f);
        float32x4_t vc1  = vdupq_n_f32(0.044715f);
        float32x4_t vm0  = vdupq_n_f32(1e-8f), vm1 = vdupq_n_f32(1e-8f);
        for (; i + 8 <= n; i += 8) {
            int16x8_t vs = vld1q_s16(src_i16 + i);
            float32x4_t x0 = vfmaq_f32(vld1q_f32(bias + i),     vcvtq_f32_s32(vmovl_s16(vget_low_s16(vs))),  vsc);
            float32x4_t x1 = vfmaq_f32(vld1q_f32(bias + i + 4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(vs))), vsc);
            float32x4_t u0 = vmulq_f32(vc0, vmulq_f32(x0, vfmaq_f32(v1, vc1, vmulq_f32(x0, x0))));
            float32x4_t u1 = vmulq_f32(vc0, vmulq_f32(x1, vfmaq_f32(v1, vc1, vmulq_f32(x1, x1))));
            float32x4_t g0 = vdivq_f32(x0, vaddq_f32(v1, fast_exp_neg_neon(u0)));
            float32x4_t g1 = vdivq_f32(x1, vaddq_f32(v1, fast_exp_neg_neon(u1)));
            vst1q_f32(tmp_f32 + i,     g0);
            vst1q_f32(tmp_f32 + i + 4, g1);
            vm0 = vmaxq_f32(vm0, vabsq_f32(g0));
            vm1 = vmaxq_f32(vm1, vabsq_f32(g1));
        }
        vmax = vmaxvq_f32(vmaxq_f32(vm0, vm1));
    }
#endif
    for (; i < n; ++i) {
        float x = (float)src_i16[i] * sc + bias[i];
        float g;
        if (use_erf) {
            g = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
        } else {
            float t = kSqrt2OverPi * (x + 0.044715f * x * x * x);
            g = 0.5f * x * (1.0f + tanhf(t));
        }
        tmp_f32[i] = g;
        float a = fabsf(g);
        if (a > vmax) vmax = a;
    }
    quant_f32_to_i16_neon(tmp_f32, dst_i16, n, 32767.0f / vmax);
    return vmax;
}

struct Stage1Tag {
    int id;    // layer index (0..26 for ViT, 0..35 for LLM) or merger index (0..3)
    int kind;  // ViT: 0=qkv, 1=out, 2=mlp, 3=merger, 4=attn | LLM: 0=qkv, 1=out, 2=mlp
};

class Stage1Engine {
public:
    static Stage1Engine& instance() {
        static Stage1Engine inst;
        return inst;
    }

    bool vae_enc_enabled() { init_once(); return api_ready && has_vae_enc; }
    bool vit_enabled()     { init_once(); return api_ready && has_vit; }
    bool vit_attn_enabled(){ init_once(); return api_ready && has_vit_attn; }
    bool llm_enabled()     { init_once(); return api_ready && has_llm; }

    int vit_num_layers() const { return vit_n_layers; }
    int llm_num_layers() const { return llm_n_layers; }

    Stage1Tag* get_vit_tag(int id, int kind) {
        int idx = (kind == 3) ? (27 * 4 + id) : (id * 4 + (kind == 4 ? 3 : kind));
        vit_tags[idx] = {id, kind};
        return &vit_tags[idx];
    }

    Stage1Tag* get_llm_tag(int id, int kind) {
        int idx = id * 3 + kind;
        llm_tags[idx] = {id, kind};
        return &llm_tags[idx];
    }

    // ==================== 1. NATIVE NPU WANVAE ENCODER (FP16) ====================
    bool encode_wan_vae_tiled(const float* img_nchw, int W, int H, float* out_nchw) {
        if (!vae_enc_enabled()) return false;
        if (W < 16 || H < 16 || (W % 16) != 0 || (H % 16) != 0) return false;

        // Handle ANY non-square or <512px reference image (e.g. 384x672, 448x608) via symmetric reflect-padding
        // to >= 512x512 -> exact Native NPU Encode -> crop latent back to (W/16, H/16)!
        if (W < 512 || H < 512) {
            const int PW = std::max(512, W);
            const int PH = std::max(512, H);
            auto reflect_idx = [](int i, int n) -> int {
                if (n <= 1) return 0;
                while (i < 0 || i >= n) {
                    if (i < 0) i = -i;
                    if (i >= n) i = 2 * n - 2 - i;
                }
                return i;
            };
            std::vector<float> pad_img((size_t)4 * PW * PH);
            const size_t src_plane = (size_t)W * H;
            const size_t dst_plane = (size_t)PW * PH;
            std::vector<int> rx(PW), ry(PH);
            for (int x = 0; x < PW; ++x) rx[x] = reflect_idx(x, W);
            for (int y = 0; y < PH; ++y) ry[y] = reflect_idx(y, H);
            for (int c = 0; c < 4; ++c) {
                const float* sc = img_nchw + (size_t)c * src_plane;
                float* dc = pad_img.data() + (size_t)c * dst_plane;
                for (int y = 0; y < PH; ++y) {
                    const float* srow = sc + (size_t)ry[y] * W;
                    float* drow = dc + (size_t)y * PW;
                    memcpy(drow, srow, (size_t)W * sizeof(float));
                    for (int x = W; x < PW; ++x) drow[x] = srow[rx[x]];
                }
            }
            const int plw = PW / 16, plh = PH / 16;
            const int lw  = W / 16,  lh  = H / 16;
            std::vector<float> pad_out((size_t)64 * plw * plh);
            fprintf(stderr, "[MTK NPU 890] WanVAE Encode %dx%d -> reflect-padded %dx%d on NPU\n", W, H, PW, PH);
            fflush(stderr);
            if (!encode_wan_vae_tiled(pad_img.data(), PW, PH, pad_out.data())) return false;
            const size_t p_lplane = (size_t)plw * plh;
            const size_t o_lplane = (size_t)lw * lh;
            for (int c = 0; c < 64; ++c) {
                const float* sc = pad_out.data() + (size_t)c * p_lplane;
                float* dc = out_nchw + (size_t)c * o_lplane;
                for (int y = 0; y < lh; ++y) {
                    memcpy(dc + (size_t)y * lw, sc + (size_t)y * plw, (size_t)lw * sizeof(float));
                }
            }
            return true;
        }

        Engine::instance().release_all();
        release_vit();
        release_llm();

        std::lock_guard<std::mutex> lk(mu);
        double t_all = now_ms();
        double tot_ld = 0.0, tot_rn = 0.0;
        static const char* stages[6] = {"e0", "e1", "e2", "e3", "e4", "e5"};

        // Fast exact single-tile 512x512 -> 32x32x64 (zero tiling, streaming lookahead!)
        if (W == 512 && H == 512) {
            bool ok = run_vae_enc_512_streaming_locked(img_nchw, out_nchw, tot_ld, tot_rn);
            if (ok) {
                fprintf(stderr, "[MTK NPU 890] WanVAE 512x512 NPU ENCODE done: %.2fs (load=%.2fs, NPU=%.2fs)\n",
                        (now_ms() - t_all) / 1000.0, tot_ld / 1000.0, tot_rn / 1000.0);
                fflush(stderr);
            }
            return ok;
        }

        // General arbitrary size >= 512x512 using overlapping 512x512 tiles (64px overlap = 4 latent cells)
        const int TPX = 512, TL = 32, OV_L = 4, STR_L = TL - OV_L; // 28 latent stride = 448px
        const int lw = W / 16, lh = H / 16;
        auto make_coords = [&](int total) {
            std::vector<int> cs;
            for (int c = 0; c + TL < total; c += STR_L) cs.push_back(c);
            if (cs.empty() || cs.back() + TL < total) cs.push_back(total - TL);
            return cs;
        };
        auto xs = make_coords(lw), ys = make_coords(lh);
        auto make_ramp = [&](int start, int total) {
            std::vector<float> r(TL, 1.0f);
            if (start > 0)          for (int i = 0; i < OV_L; ++i) r[i] = (i + 0.5f) / (float)OV_L;
            if (start + TL < total) for (int i = 0; i < OV_L; ++i) r[TL - 1 - i] = (i + 0.5f) / (float)OV_L;
            return r;
        };

        // Load all 6 encoder stages ONCE (149 MB total!) across tiles
        OpSlot st[6];
        {
            double tl0 = now_ms();
            std::thread t0([&]() {
                for (int s : {0, 2, 4}) {
                    char path[512]; snprintf(path, sizeof(path), "%s/enc_%s.dla", vae_enc_dir.c_str(), stages[s]);
                    load_dla_mmap(path, st[s]);
                }
            });
            std::thread t1([&]() {
                for (int s : {1, 3, 5}) {
                    char path[512]; snprintf(path, sizeof(path), "%s/enc_%s.dla", vae_enc_dir.c_str(), stages[s]);
                    load_dla_mmap(path, st[s]);
                }
            });
            t0.join(); t1.join();
            tot_ld += (now_ms() - tl0);
        }

        const size_t full_lat = (size_t)lw * lh;
        const size_t full_img = (size_t)W * H;
        std::vector<float> acc((size_t)64 * full_lat, 0.0f);
        std::vector<float> wsum(full_lat, 0.0f);
        std::vector<float> tile_in((size_t)4 * TPX * TPX);
        std::vector<float> tile_out((size_t)64 * TL * TL);

        bool all_ok = true;
        for (int ty : ys) {
            auto wy = make_ramp(ty, lh);
            for (int tx : xs) {
                auto wx = make_ramp(tx, lw);
                const int ox = tx * 16, oy = ty * 16;
                for (int c = 0; c < 4; ++c) {
                    const float* sc = img_nchw + (size_t)c * full_img;
                    float* dc = tile_in.data() + (size_t)c * TPX * TPX;
                    for (int y = 0; y < TPX; ++y) {
                        memcpy(dc + (size_t)y * TPX, sc + (size_t)(oy + y) * W + ox, (size_t)TPX * sizeof(float));
                    }
                }
                if (!run_vae_enc_resident_tile_locked(st, tile_in.data(), tile_out.data(), tot_rn)) {
                    all_ok = false; break;
                }
                for (int y = 0; y < TL; ++y) {
                    for (int x = 0; x < TL; ++x) {
                        float w = wy[y] * wx[x];
                        size_t dst_p = (size_t)(ty + y) * lw + (tx + x);
                        size_t src_p = (size_t)y * TL + x;
                        wsum[dst_p] += w;
                        for (int c = 0; c < 64; ++c) {
                            acc[(size_t)c * full_lat + dst_p] += w * tile_out[(size_t)c * TL * TL + src_p];
                        }
                    }
                }
            }
            if (!all_ok) break;
        }
        for (int s = 0; s < 6; ++s) free_slot_nolock(st[s]);
        if (!all_ok) return false;

        for (size_t p = 0; p < full_lat; ++p) {
            float inv = (wsum[p] > 1e-8f) ? (1.0f / wsum[p]) : 0.0f;
            for (int c = 0; c < 64; ++c) out_nchw[(size_t)c * full_lat + p] = acc[(size_t)c * full_lat + p] * inv;
        }
        fprintf(stderr, "[MTK NPU 890] WanVAE %dx%d Tiled (%zu tiles) NPU ENCODE done: %.2fs (load=%.2fs, NPU=%.2fs)\n",
                W, H, xs.size() * ys.size(), (now_ms() - t_all) / 1000.0, tot_ld / 1000.0, tot_rn / 1000.0);
        fflush(stderr);
        return true;
    }

    // ==================== 2. NATIVE NPU MMPROJ VISION VIT ====================
    void run_vit_lin_mt(struct ggml_tensor* dst, const struct ggml_tensor* src, int L, int kind, int ith, int nth) {
        // kind=0: qkv (1152->3456, 4x864), kind=1: out (1152->1152, 4x288)
        const int Cin = 1152;
        const int Cout = (kind == 0) ? 3456 : 1152;
        const int Cout_sub = Cout / 4;
        const int total_tokens = (int)(src->ne[1] * src->ne[2] * src->ne[3]);

        if (ith == 0) {
            if (vit_wall_t0 <= 0.0) vit_wall_t0 = now_ms();
            double t0 = now_ms();
            ensure_vit_layer_locked(L);
            vit_load_ms += (now_ms() - t0);
            vit_in_i16.resize((size_t)vit_s_chunk * Cin);
            vit_alphas.resize((size_t)vit_s_chunk);
            for (int c = 0; c < 4; ++c) vit_out_tp[c].resize((size_t)vit_s_chunk * Cout_sub);
        }
        vit_bar.wait(nth);

        const uint8_t* src_base = (const uint8_t*)src->data;
        uint8_t* dst_base       = (uint8_t*)dst->data;
        const size_t src_nb1    = src->nb[1];
        const size_t dst_nb1    = dst->nb[1];
        const float* bias_ptr   = (kind == 0) ? (vit_b_qkv.data() + (size_t)L * 3456)
                                              : (vit_b_out.data() + (size_t)L * 1152);
        const float s_out       = vit_s_blocks[L * 4 + kind];
        const size_t in_bytes   = (size_t)vit_s_chunk * Cin * sizeof(int16_t);
        const size_t out_bytes  = (size_t)vit_s_chunk * Cout_sub * sizeof(int16_t);

        for (int tok = 0; tok < total_tokens; tok += vit_s_chunk) {
            const int n_tok = std::min(vit_s_chunk, total_tokens - tok);
            const int r0 = (n_tok * ith) / nth, r1 = (n_tok * (ith + 1)) / nth;

            for (int r = r0; r < r1; ++r) {
                const float* row_src = (const float*)(src_base + (size_t)(tok + r) * src_nb1);
                float alpha = find_absmax_neon(row_src, Cin);
                vit_alphas[r] = alpha;
                quant_f32_to_i16_neon(row_src, vit_in_i16.data() + (size_t)r * Cin, Cin, 32767.0f / alpha);
            }
            if (ith == 0 && n_tok < vit_s_chunk) {
                memset(vit_in_i16.data() + (size_t)n_tok * Cin, 0, (size_t)(vit_s_chunk - n_tok) * Cin * sizeof(int16_t));
            }
            vit_bar.wait(nth);

            if (nth == 4) {
                const int c = ith;
                double tn0 = now_ms();
                int err = exec_1in(vit_slots[(L * 4 + kind) * 4 + c], vit_in_i16.data(), in_bytes, vit_out_tp[c].data(), out_bytes);
                if (err != 0) { fprintf(stderr, "[MTK NPU 890] ViT L%02d k=%d c=%d err=%d\n", L, kind, c, err); abort(); }
                vit_tp_ms[c] = now_ms() - tn0;

                const int col_off = c * Cout_sub;
                const int16_t* obuf = vit_out_tp[c].data();
                const float* bsub = bias_ptr + col_off;
                for (int r = 0; r < n_tok; ++r) {
                    float* row_dst = (float*)(dst_base + (size_t)(tok + r) * dst_nb1) + col_off;
                    dequant_i16_add_bias_neon(obuf + (size_t)r * Cout_sub, bsub, row_dst, Cout_sub, s_out * vit_alphas[r]);
                }
                vit_bar.wait(nth);
            } else {
                if (ith == 0) {
                    std::thread th[4];
                    for (int c = 0; c < 4; ++c) {
                        th[c] = std::thread([this, L, kind, c, in_bytes, out_bytes]() {
                            double tn0 = now_ms();
                            int err = exec_1in(vit_slots[(L * 4 + kind) * 4 + c], vit_in_i16.data(), in_bytes, vit_out_tp[c].data(), out_bytes);
                            if (err != 0) { fprintf(stderr, "[MTK NPU 890] ViT L%02d k=%d c=%d err=%d\n", L, kind, c, err); abort(); }
                            vit_tp_ms[c] = now_ms() - tn0;
                        });
                    }
                    for (int c = 0; c < 4; ++c) th[c].join();
                }
                vit_bar.wait(nth);
                for (int r = r0; r < r1; ++r) {
                    float* row_dst = (float*)(dst_base + (size_t)(tok + r) * dst_nb1);
                    const float sc = s_out * vit_alphas[r];
                    for (int c = 0; c < 4; ++c) {
                        dequant_i16_add_bias_neon(vit_out_tp[c].data() + (size_t)r * Cout_sub, bias_ptr + c * Cout_sub,
                                                  row_dst + c * Cout_sub, Cout_sub, sc);
                    }
                }
                vit_bar.wait(nth);
            }
            if (ith == 0) {
                vit_npu_ms += std::max(std::max(vit_tp_ms[0], vit_tp_ms[1]), std::max(vit_tp_ms[2], vit_tp_ms[3]));
            }
        }
    }

    void run_vit_mlp_mt(struct ggml_tensor* dst, const struct ggml_tensor* src, int L, int ith, int nth) {
        // Pure 16A8W: fc1 (1152->4x1088 padded from 1076) -> L1-cache Bias+GELU(tanh)+dynamic i16 -> fc2 (4x1088->1152) + b2
        const int H = 1152, M_sub = 1088;
        const int total_tokens = (int)(src->ne[1] * src->ne[2] * src->ne[3]);

        if (ith == 0) {
            if (vit_wall_t0 <= 0.0) vit_wall_t0 = now_ms();
            double t0 = now_ms();
            ensure_vit_layer_locked(L);
            vit_load_ms += (now_ms() - t0);
            vit_in_i16.resize((size_t)vit_s_chunk * H);
            vit_alphas.resize((size_t)vit_s_chunk);
            for (int c = 0; c < 4; ++c) {
                vit_fc1_tp[c].resize((size_t)vit_s_chunk * M_sub);
                vit_mid_tp[c].resize((size_t)vit_s_chunk * M_sub);
                vit_out_tp[c].resize((size_t)vit_s_chunk * H);
                vit_mid_alpha[c].resize((size_t)vit_s_chunk);
                vit_gelu_tmp[c].resize((size_t)M_sub);
            }
        }
        vit_bar.wait(nth);

        const uint8_t* src_base = (const uint8_t*)src->data;
        uint8_t* dst_base       = (uint8_t*)dst->data;
        const size_t src_nb1    = src->nb[1];
        const size_t dst_nb1    = dst->nb[1];
        const float* b1_base    = vit_b_fc1.data() + (size_t)L * 4352;
        const float* b2_ptr     = vit_b_fc2.data() + (size_t)L * H;
        const float s_fc1       = vit_s_blocks[L * 4 + 2];
        const float s_fc2       = vit_s_blocks[L * 4 + 3];
        const size_t in_bytes   = (size_t)vit_s_chunk * H * sizeof(int16_t);
        const size_t mid_bytes  = (size_t)vit_s_chunk * M_sub * sizeof(int16_t);
        const size_t out_bytes  = (size_t)vit_s_chunk * H * sizeof(int16_t);

        for (int tok = 0; tok < total_tokens; tok += vit_s_chunk) {
            const int n_tok = std::min(vit_s_chunk, total_tokens - tok);
            const int r0 = (n_tok * ith) / nth, r1 = (n_tok * (ith + 1)) / nth;

            for (int r = r0; r < r1; ++r) {
                const float* row_src = (const float*)(src_base + (size_t)(tok + r) * src_nb1);
                float alpha = find_absmax_neon(row_src, H);
                vit_alphas[r] = alpha;
                quant_f32_to_i16_neon(row_src, vit_in_i16.data() + (size_t)r * H, H, 32767.0f / alpha);
            }
            if (ith == 0 && n_tok < vit_s_chunk) {
                memset(vit_in_i16.data() + (size_t)n_tok * H, 0, (size_t)(vit_s_chunk - n_tok) * H * sizeof(int16_t));
            }
            vit_bar.wait(nth);

            auto run_core = [&](int c) {
                double tn0 = now_ms();
                int err = exec_1in(vit_slots[(L * 4 + 2) * 4 + c], vit_in_i16.data(), in_bytes, vit_fc1_tp[c].data(), mid_bytes);
                if (err != 0) { fprintf(stderr, "[MTK NPU 890] ViT FC1 L%02d c=%d err=%d\n", L, c, err); abort(); }
                double t1 = now_ms() - tn0;

                const int16_t* hbuf = vit_fc1_tp[c].data();
                int16_t* mbuf       = vit_mid_tp[c].data();
                const float* b1_sub = b1_base + c * M_sub;
                float* tmp          = vit_gelu_tmp[c].data();
                for (int r = 0; r < n_tok; ++r) {
                    vit_mid_alpha[c][r] = gelu_bias_i16_requant_i16(
                        hbuf + (size_t)r * M_sub, b1_sub, tmp, mbuf + (size_t)r * M_sub, M_sub, s_fc1 * vit_alphas[r], false);
                }
                if (n_tok < vit_s_chunk) {
                    memset(mbuf + (size_t)n_tok * M_sub, 0, (size_t)(vit_s_chunk - n_tok) * M_sub * sizeof(int16_t));
                }

                double tn1 = now_ms();
                err = exec_1in(vit_slots[(L * 4 + 3) * 4 + c], mbuf, mid_bytes, vit_out_tp[c].data(), out_bytes);
                if (err != 0) { fprintf(stderr, "[MTK NPU 890] ViT FC2 L%02d c=%d err=%d\n", L, c, err); abort(); }
                vit_tp_ms[c] = t1 + (now_ms() - tn1);
            };

            if (nth == 4) {
                run_core(ith);
                vit_bar.wait(nth);
            } else {
                if (ith == 0) {
                    std::thread th[4];
                    for (int c = 0; c < 4; ++c) th[c] = std::thread([&run_core, c]() { run_core(c); });
                    for (int c = 0; c < 4; ++c) th[c].join();
                }
                vit_bar.wait(nth);
            }

            const int16_t* o0 = vit_out_tp[0].data(), *o1 = vit_out_tp[1].data();
            const int16_t* o2 = vit_out_tp[2].data(), *o3 = vit_out_tp[3].data();
            for (int r = r0; r < r1; ++r) {
                float* row_dst = (float*)(dst_base + (size_t)(tok + r) * dst_nb1);
                const size_t off = (size_t)r * H;
                dequant_sum4_add_bias_neon(o0 + off, o1 + off, o2 + off, o3 + off, b2_ptr, row_dst, H,
                                           s_fc2 * vit_mid_alpha[0][r], s_fc2 * vit_mid_alpha[1][r],
                                           s_fc2 * vit_mid_alpha[2][r], s_fc2 * vit_mid_alpha[3][r]);
            }
            vit_bar.wait(nth);

            if (ith == 0) {
                vit_npu_ms += std::max(std::max(vit_tp_ms[0], vit_tp_ms[1]), std::max(vit_tp_ms[2], vit_tp_ms[3]));
            }
        }
    }

    // Dual-Core Fused QKV-split + NEON Non-Interleaved 2D-RoPE + FP16 Vision Attention
    // Reuses silicon-verified DiT attn_1c_h8_1152.dla (H=8/core x 2 cores = 16 heads, S<=1152, D=72 padded to 128)
    // Eliminates ALL 27 x (split_qkv + 2 x apply_rope) CPU tensor copies!
    void run_vit_qkv_rope_attn_mt(struct ggml_tensor* dst,
                                  const struct ggml_tensor* qkv_t, // [3456, S, 1, 1] -> [Q(1152), K(1152), V(1152)]
                                  const struct ggml_tensor* pe_t,  // [2, 2, 36, S]   -> [cos, -sin, sin, cos] per freq
                                  int ith, int nth) {
        constexpr int S_MAX = 1152, D = 72, Dh = 36, D_PAD = 128, H_sub = 8, HID = 1152;
        const int S = (int)qkv_t->ne[1];
        const float scale = 1.0f / sqrtf((float)D);
        if (ith == 0) {
            if (!vit_attn_slots[0].loaded) {
                double tl0 = now_ms();
                std::thread th[2];
                for (int c = 0; c < 2; ++c) th[c] = std::thread([this, c]() { load_dla_mmap(vit_attn_path.c_str(), vit_attn_slots[c]); });
                for (int c = 0; c < 2; ++c) th[c].join();
                vit_load_ms += (now_ms() - tl0);
            }
            const size_t qkv_el = (size_t)H_sub * S_MAX * D_PAD;
            bool need_zero = (vit_attn_mask_S != S);
            if (need_zero) {
                vit_attn_mask.resize((size_t)S_MAX * S_MAX);
                const uint16_t neg_inf = f32_to_f16_scalar(-10000.0f);
                const uint16_t zero16  = f32_to_f16_scalar(0.0f);
                for (int r = 0; r < S_MAX; ++r) {
                    uint16_t* row = vit_attn_mask.data() + (size_t)r * S_MAX;
                    if (r < S) {
                        for (int c = 0; c < S; ++c)     row[c] = zero16;
                        for (int c = S; c < S_MAX; ++c) row[c] = neg_inf;
                    } else {
                        for (int c = 0; c < S_MAX; ++c) row[c] = (c == r) ? zero16 : neg_inf;
                    }
                }
                vit_attn_mask_S = S;
            }
            for (int c = 0; c < 2; ++c) {
                if (need_zero || vit_aq[c].size() != qkv_el) vit_aq[c].assign(qkv_el, 0);
                if (need_zero || vit_ak[c].size() != qkv_el) vit_ak[c].assign(qkv_el, 0);
                if (need_zero || vit_av[c].size() != qkv_el) vit_av[c].assign(qkv_el, 0);
                if (vit_ao[c].size() != qkv_el) vit_ao[c].resize(qkv_el);
            }
        }
        vit_bar.wait(nth);

        auto run_core = [&](int c) {
            const uint8_t* qkv_b = (const uint8_t*)qkv_t->data;
            const size_t qkv_nb1 = qkv_t->nb[1];
            const float* pe_f    = (const float*)pe_t->data;
            uint8_t* db          = (uint8_t*)dst->data;
            uint16_t* qd = vit_aq[c].data();
            uint16_t* kd = vit_ak[c].data();
            uint16_t* vd = vit_av[c].data();
            uint16_t* od = vit_ao[c].data();
            const int hb = c * H_sub;

            for (int s = 0; s < S; ++s) {
                const float* row   = (const float*)(qkv_b + (size_t)s * qkv_nb1);
                const float* q_row = row;
                const float* k_row = row + HID;
                const float* v_row = row + 2 * HID;
                const float* pe_s  = pe_f + (size_t)s * Dh * 4;

                for (int hh = 0; hh < H_sub; ++hh) {
                    const int h = hb + hh;
                    const float* qh = q_row + h * D;
                    const float* kh = k_row + h * D;
                    const float* vh = v_row + h * D;
                    uint16_t* qo = qd + ((size_t)hh * S_MAX + s) * D_PAD;
                    uint16_t* ko = kd + ((size_t)hh * S_MAX + s) * D_PAD;
                    uint16_t* vo = vd + ((size_t)hh * S_MAX + s) * D_PAD;

#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
                    const float32x4_t vsc = vdupq_n_f32(scale);
                    for (int j = 0; j < Dh; j += 4) {
                        // pe_s[4*j .. 4*j+15] -> deinterleaved: val[0]=cos, val[1]=-sin, val[2]=sin, val[3]=cos
                        const float32x4x4_t p = vld4q_f32(pe_s + 4 * j);
                        const float32x4_t q0  = vmulq_f32(vld1q_f32(qh + j),      vsc);
                        const float32x4_t q1  = vmulq_f32(vld1q_f32(qh + j + Dh), vsc);
                        vst1_f16((__fp16*)(qo + j),      vcvt_f16_f32(vfmaq_f32(vmulq_f32(q0, p.val[0]), q1, p.val[1])));
                        vst1_f16((__fp16*)(qo + j + Dh), vcvt_f16_f32(vfmaq_f32(vmulq_f32(q0, p.val[2]), q1, p.val[3])));

                        const float32x4_t k0  = vld1q_f32(kh + j);
                        const float32x4_t k1  = vld1q_f32(kh + j + Dh);
                        vst1_f16((__fp16*)(ko + j),      vcvt_f16_f32(vfmaq_f32(vmulq_f32(k0, p.val[0]), k1, p.val[1])));
                        vst1_f16((__fp16*)(ko + j + Dh), vcvt_f16_f32(vfmaq_f32(vmulq_f32(k0, p.val[2]), k1, p.val[3])));
                    }
#else
                    for (int j = 0; j < Dh; ++j) {
                        const float cs = pe_s[4 * j], ns = pe_s[4 * j + 1], sn = pe_s[4 * j + 2], c2 = pe_s[4 * j + 3];
                        const float q0 = qh[j] * scale, q1 = qh[j + Dh] * scale;
                        qo[j]      = f32_to_f16_scalar(q0 * cs + q1 * ns);
                        qo[j + Dh] = f32_to_f16_scalar(q0 * sn + q1 * c2);
                        const float k0 = kh[j], k1 = kh[j + Dh];
                        ko[j]      = f32_to_f16_scalar(k0 * cs + k1 * ns);
                        ko[j + Dh] = f32_to_f16_scalar(k0 * sn + k1 * c2);
                    }
#endif
                    f32_to_f16_neon(vh, vo, D);
                }
            }
            double tn0 = now_ms();
            const size_t qkv_b_sz = (size_t)H_sub * S_MAX * D_PAD * sizeof(uint16_t);
            const size_t msk_b_sz = (size_t)S_MAX * S_MAX * sizeof(uint16_t);
            OpSlot& sl = vit_attn_slots[c];
            int err = fn_exec_set_in(sl.exec, 0, nullptr, qd, qkv_b_sz);
            if (err == 0) err = fn_exec_set_in(sl.exec, 1, nullptr, kd, qkv_b_sz);
            if (err == 0) err = fn_exec_set_in(sl.exec, 2, nullptr, vd, qkv_b_sz);
            if (err == 0) err = fn_exec_set_in(sl.exec, 3, nullptr, vit_attn_mask.data(), msk_b_sz);
            if (err == 0) err = fn_exec_set_out(sl.exec, 0, nullptr, od, qkv_b_sz);
            if (err == 0) err = fn_exec_compute(sl.exec);
            if (err != 0) { fprintf(stderr, "[MTK NPU 890] ViT QKV+RoPE+Attn(1152) c=%d err=%d\n", c, err); abort(); }
            vit_tp_ms[c] = now_ms() - tn0;
            for (int s = 0; s < S; ++s) {
                float* row_out = (float*)(db + (size_t)s * dst->nb[1]);
                for (int hh = 0; hh < H_sub; ++hh) {
                    f16_to_f32_neon(od + ((size_t)hh * S_MAX + s) * D_PAD, row_out + (hb + hh) * D, D);
                }
            }
        };

        if (nth == 2) {
            run_core(ith);
            vit_bar.wait(nth);
        } else {
            if (ith == 0) {
                std::thread th[2];
                for (int c = 0; c < 2; ++c) th[c] = std::thread([&run_core, c]() { run_core(c); });
                for (int c = 0; c < 2; ++c) th[c].join();
            }
            vit_bar.wait(nth);
        }
        if (ith == 0) {
            vit_attn_ms += std::max(vit_tp_ms[0], vit_tp_ms[1]);
        }
    }

    void run_vit_merger_mt(struct ggml_tensor* dst, const struct ggml_tensor* src, int m_idx, int ith, int nth) {
        // Pure 16A8W: fc1 (4608->4x1152) -> L1-cache Bias+GELU(erf)+dynamic i16 -> fc2 (4x1152->4096) + b2
        const int H_in = 4608, M_sub = 1152, H_out = 4096;
        const int total_tokens = (int)(src->ne[1] * src->ne[2] * src->ne[3]);

        if (ith == 0) {
            wait_vit_bg();
            double t0 = now_ms();
            std::thread th[4];
            for (int c = 0; c < 4; ++c) {
                th[c] = std::thread([this, m_idx, c]() {
                    char p1[512], p2[512];
                    snprintf(p1, sizeof(p1), "%s/M%d_fc1_c%d.dla", vit_dir.c_str(), m_idx, c);
                    snprintf(p2, sizeof(p2), "%s/M%d_fc2_c%d.dla", vit_dir.c_str(), m_idx, c);
                    load_dla_mmap(p1, vit_mrg_fc1_slots[c]);
                    load_dla_mmap(p2, vit_mrg_fc2_slots[c]);
                });
            }
            for (int c = 0; c < 4; ++c) th[c].join();
            vit_load_ms += (now_ms() - t0);
            vit_in_i16.resize((size_t)vit_s_mrg * H_in);
            vit_alphas.resize((size_t)vit_s_mrg);
            for (int c = 0; c < 4; ++c) {
                vit_fc1_tp[c].resize((size_t)vit_s_mrg * M_sub);
                vit_mid_tp[c].resize((size_t)vit_s_mrg * M_sub);
                vit_out_tp[c].resize((size_t)vit_s_mrg * H_out);
                vit_mid_alpha[c].resize((size_t)vit_s_mrg);
                vit_gelu_tmp[c].resize((size_t)M_sub);
            }
        }
        vit_bar.wait(nth);

        const uint8_t* src_base = (const uint8_t*)src->data;
        uint8_t* dst_base       = (uint8_t*)dst->data;
        const size_t src_nb1    = src->nb[1];
        const size_t dst_nb1    = dst->nb[1];
        const float* b1_base    = vit_b_mrg1.data() + (size_t)m_idx * 4608;
        const float* b2_ptr     = vit_b_mrg2.data() + (size_t)m_idx * H_out;
        const float s1          = vit_s_mergers[m_idx * 2 + 0];
        const float s2          = vit_s_mergers[m_idx * 2 + 1];
        const size_t in_bytes   = (size_t)vit_s_mrg * H_in * sizeof(int16_t);
        const size_t mid_bytes  = (size_t)vit_s_mrg * M_sub * sizeof(int16_t);
        const size_t out_bytes  = (size_t)vit_s_mrg * H_out * sizeof(int16_t);

        for (int tok = 0; tok < total_tokens; tok += vit_s_mrg) {
            const int n_tok = std::min(vit_s_mrg, total_tokens - tok);
            const int r0 = (n_tok * ith) / nth, r1 = (n_tok * (ith + 1)) / nth;

            for (int r = r0; r < r1; ++r) {
                const float* row_src = (const float*)(src_base + (size_t)(tok + r) * src_nb1);
                float alpha = find_absmax_neon(row_src, H_in);
                vit_alphas[r] = alpha;
                quant_f32_to_i16_neon(row_src, vit_in_i16.data() + (size_t)r * H_in, H_in, 32767.0f / alpha);
            }
            if (ith == 0 && n_tok < vit_s_mrg) {
                memset(vit_in_i16.data() + (size_t)n_tok * H_in, 0, (size_t)(vit_s_mrg - n_tok) * H_in * sizeof(int16_t));
            }
            vit_bar.wait(nth);

            auto run_core = [&](int c) {
                double tn0 = now_ms();
                int err = exec_1in(vit_mrg_fc1_slots[c], vit_in_i16.data(), in_bytes, vit_fc1_tp[c].data(), mid_bytes);
                if (err != 0) { fprintf(stderr, "[MTK NPU 890] ViT MrgFC1 M%d c=%d err=%d\n", m_idx, c, err); abort(); }
                double t1 = now_ms() - tn0;

                const int16_t* hbuf = vit_fc1_tp[c].data();
                int16_t* mbuf       = vit_mid_tp[c].data();
                const float* b1_sub = b1_base + c * M_sub;
                float* tmp          = vit_gelu_tmp[c].data();
                for (int r = 0; r < n_tok; ++r) {
                    vit_mid_alpha[c][r] = gelu_bias_i16_requant_i16(
                        hbuf + (size_t)r * M_sub, b1_sub, tmp, mbuf + (size_t)r * M_sub, M_sub, s1 * vit_alphas[r], true);
                }
                if (n_tok < vit_s_mrg) {
                    memset(mbuf + (size_t)n_tok * M_sub, 0, (size_t)(vit_s_mrg - n_tok) * M_sub * sizeof(int16_t));
                }

                double tn1 = now_ms();
                err = exec_1in(vit_mrg_fc2_slots[c], mbuf, mid_bytes, vit_out_tp[c].data(), out_bytes);
                if (err != 0) { fprintf(stderr, "[MTK NPU 890] ViT MrgFC2 M%d c=%d err=%d\n", m_idx, c, err); abort(); }
                vit_tp_ms[c] = t1 + (now_ms() - tn1);
            };

            if (nth == 4) {
                run_core(ith);
                vit_bar.wait(nth);
            } else {
                if (ith == 0) {
                    std::thread th[4];
                    for (int c = 0; c < 4; ++c) th[c] = std::thread([&run_core, c]() { run_core(c); });
                    for (int c = 0; c < 4; ++c) th[c].join();
                }
                vit_bar.wait(nth);
            }

            const int16_t* o0 = vit_out_tp[0].data(), *o1 = vit_out_tp[1].data();
            const int16_t* o2 = vit_out_tp[2].data(), *o3 = vit_out_tp[3].data();
            for (int r = r0; r < r1; ++r) {
                float* row_dst = (float*)(dst_base + (size_t)(tok + r) * dst_nb1);
                const size_t off = (size_t)r * H_out;
                dequant_sum4_add_bias_neon(o0 + off, o1 + off, o2 + off, o3 + off, b2_ptr, row_dst, H_out,
                                           s2 * vit_mid_alpha[0][r], s2 * vit_mid_alpha[1][r],
                                           s2 * vit_mid_alpha[2][r], s2 * vit_mid_alpha[3][r]);
            }
            vit_bar.wait(nth);

            if (ith == 0) {
                vit_npu_ms += std::max(std::max(vit_tp_ms[0], vit_tp_ms[1]), std::max(vit_tp_ms[2], vit_tp_ms[3]));
            }
        }

        if (ith == 0) {
            std::thread ft[4];
            for (int c = 0; c < 4; ++c) ft[c] = std::thread([this, c]() {
                free_slot_nolock(vit_mrg_fc1_slots[c]);
                free_slot_nolock(vit_mrg_fc2_slots[c]);
            });
            for (int c = 0; c < 4; ++c) ft[c].join();
            if (m_idx == 0) {
                release_vit();
            }
        }
        vit_bar.wait(nth);
    }

    void release_vit() {
        wait_vit_bg();
        std::lock_guard<std::mutex> lk(vit_mu);
        int freed = 0;
        for (int c = 0; c < 4; ++c) {
            for (int L = 0; L < 27; ++L)
                for (int k = 0; k < 4; ++k)
                    if (vit_slots[(L * 4 + k) * 4 + c].loaded) { free_slot_nolock(vit_slots[(L * 4 + k) * 4 + c]); freed++; }
            if (vit_attn_slots[c].loaded)    { free_slot_nolock(vit_attn_slots[c]); freed++; }
            if (vit_mrg_fc1_slots[c].loaded) { free_slot_nolock(vit_mrg_fc1_slots[c]); freed++; }
            if (vit_mrg_fc2_slots[c].loaded) { free_slot_nolock(vit_mrg_fc2_slots[c]); freed++; }
        }
        vit_cur_layer = -1;
        vit_warmed = false;
        vit_attn_mask_S = -1;
        std::vector<int16_t>().swap(vit_in_i16);
        std::vector<float>().swap(vit_alphas);
        std::vector<uint16_t>().swap(vit_attn_mask);
        for (int c = 0; c < 4; ++c) {
            std::vector<int16_t>().swap(vit_fc1_tp[c]);
            std::vector<int16_t>().swap(vit_mid_tp[c]);
            std::vector<int16_t>().swap(vit_out_tp[c]);
            std::vector<float>().swap(vit_mid_alpha[c]);
            std::vector<float>().swap(vit_gelu_tmp[c]);
            std::vector<uint16_t>().swap(vit_aq[c]); std::vector<uint16_t>().swap(vit_ak[c]);
            std::vector<uint16_t>().swap(vit_av[c]); std::vector<uint16_t>().swap(vit_ao[c]);
        }
        if (freed > 0) {
            double wall_s = (vit_wall_t0 > 0.0) ? ((now_ms() - vit_wall_t0) / 1000.0) : 0.0;
            fprintf(stderr, "[MTK NPU 890] ViT Vision done & released %d slots (Wall=%.2fs, Linear=%.2fs, Attn=%.2fs, load=%.2fs)\n",
                    freed, wall_s, vit_npu_ms / 1000.0, vit_attn_ms / 1000.0, vit_load_ms / 1000.0);
            fflush(stderr);
            vit_npu_ms = vit_attn_ms = vit_load_ms = vit_wall_t0 = 0.0;
        }
    }

    // ==================== 3. NATIVE NPU QWEN3VL-8B LLM ====================
    void run_llm_lin_mt(struct ggml_tensor* dst, const struct ggml_tensor* src, int L, int kind, int ith, int nth) {
        // kind=0: qkv (4096->6144, 4x1536), kind=1: out (4096->4096, 4x1024)
        const int Cin = llm_hidden;
        const int Cout = (kind == 0) ? llm_qkv_dim : llm_hidden;
        const int Cout_sub = Cout / 4;
        const int total_tokens = (int)(src->ne[1] * src->ne[2] * src->ne[3]);

        if (ith == 0) {
            if (llm_wall_t0 <= 0.0) llm_wall_t0 = now_ms();
            double t0 = now_ms();
            ensure_llm_layer_locked(L);
            llm_load_ms += (now_ms() - t0);
            llm_in_i16.ensure((size_t)llm_s_chunk * Cin);
            llm_alphas.resize((size_t)llm_s_chunk);
            // Pre-allocate to max output dim (llm_hidden=4096) once so AHWB never destroys/reallocates across qkv/out/mlp!
            const size_t max_out_sub = (size_t)llm_s_chunk * std::max(Cout_sub, llm_hidden);
            for (int c = 0; c < 4; ++c) llm_out_tp[c].ensure(max_out_sub);
        }
        llm_bar.wait(nth);

        const uint8_t* src_base = (const uint8_t*)src->data;
        uint8_t* dst_base       = (uint8_t*)dst->data;
        const size_t src_nb1    = src->nb[1];
        const size_t dst_nb1    = dst->nb[1];
        const float s_out       = llm_s_outs[L * 4 + kind];
        const size_t in_bytes   = (size_t)llm_s_chunk * Cin * sizeof(int16_t);
        const size_t out_bytes  = (size_t)llm_s_chunk * Cout_sub * sizeof(int16_t);

        for (int tok = 0; tok < total_tokens; tok += llm_s_chunk) {
            const int n_tok = std::min(llm_s_chunk, total_tokens - tok);
            const int r0 = (n_tok * ith) / nth, r1 = (n_tok * (ith + 1)) / nth;

            if (ith == 0) llm_in_i16.lock_w();
            llm_bar.wait(nth);
            int16_t* in_p = llm_in_i16.ptr();
            for (int r = r0; r < r1; ++r) {
                const float* row_src = (const float*)(src_base + (size_t)(tok + r) * src_nb1);
                float alpha = find_absmax_neon(row_src, Cin);
                llm_alphas[r] = alpha;
                quant_f32_to_i16_neon(row_src, in_p + (size_t)r * Cin, Cin, 32767.0f / alpha);
            }
            if (ith == 0 && n_tok < llm_s_chunk) {
                memset(in_p + (size_t)n_tok * Cin, 0, (size_t)(llm_s_chunk - n_tok) * Cin * sizeof(int16_t));
            }
            llm_bar.wait(nth);
            if (ith == 0) llm_in_i16.unlock();
            llm_bar.wait(nth);

            if (nth == 4) {
                const int c = ith;
                double tn0 = now_ms();
                int err = exec_1in_ah(llm_slots[(L * 4 + kind) * 4 + c], llm_in_i16, in_bytes, llm_out_tp[c], out_bytes);
                if (err != 0) { fprintf(stderr, "[MTK NPU 890] LLM L%02d k=%d c=%d err=%d\n", L, kind, c, err); abort(); }
                llm_tp_ms[c] = now_ms() - tn0;

                const int col_off = c * Cout_sub;
                const int16_t* obuf = llm_out_tp[c].lock_r();
                for (int r = 0; r < n_tok; ++r) {
                    float* row_dst = (float*)(dst_base + (size_t)(tok + r) * dst_nb1) + col_off;
                    dequant_i16_to_f32_neon(obuf + (size_t)r * Cout_sub, row_dst, Cout_sub, s_out * llm_alphas[r]);
                }
                llm_out_tp[c].unlock();
                llm_bar.wait(nth);
            } else {
                if (ith == 0) {
                    std::thread th[4];
                    for (int c = 0; c < 4; ++c) {
                        th[c] = std::thread([this, L, kind, c, in_bytes, out_bytes]() {
                            double tn0 = now_ms();
                            int err = exec_1in_ah(llm_slots[(L * 4 + kind) * 4 + c], llm_in_i16, in_bytes, llm_out_tp[c], out_bytes);
                            if (err != 0) { fprintf(stderr, "[MTK NPU 890] LLM L%02d k=%d c=%d err=%d\n", L, kind, c, err); abort(); }
                            llm_tp_ms[c] = now_ms() - tn0;
                            llm_out_tp[c].lock_r();
                        });
                    }
                    for (int c = 0; c < 4; ++c) th[c].join();
                }
                llm_bar.wait(nth);
                for (int r = r0; r < r1; ++r) {
                    float* row_dst = (float*)(dst_base + (size_t)(tok + r) * dst_nb1);
                    const float sc = s_out * llm_alphas[r];
                    for (int c = 0; c < 4; ++c) {
                        dequant_i16_to_f32_neon(llm_out_tp[c].ptr() + (size_t)r * Cout_sub, row_dst + c * Cout_sub, Cout_sub, sc);
                    }
                }
                llm_bar.wait(nth);
                if (ith == 0) for (int c = 0; c < 4; ++c) llm_out_tp[c].unlock();
                llm_bar.wait(nth);
            }
            if (ith == 0) {
                llm_npu_ms += std::max(std::max(llm_tp_ms[0], llm_tp_ms[1]), std::max(llm_tp_ms[2], llm_tp_ms[3]));
            }
        }
    }

    // Fused C++ callback for Qwen3VL-8B SwiGLU MLP:
    //   gp_c (16A{8|4}W: 4096 -> 6144 [gate_c(3072), up_c(3072)])
    //   -> L1-cache NEON SwiGLU + fresh per-token 16-bit dynamic alpha (100% immune to 13,000 BOS spikes!)
    //   -> down_c (16A{8|4}W: 3072 -> 4096) -> NEON 4-core sum!
    void run_llm_mlp_mt(struct ggml_tensor* dst, const struct ggml_tensor* src, int L, int ith, int nth) {
        const int H = llm_hidden;           // 4096
        const int M_sub = llm_inter / 4;    // 3072
        const int GP_sub = M_sub * 2;       // 6144 ([gate_c(3072), up_c(3072)])
        const int total_tokens = (int)(src->ne[1] * src->ne[2] * src->ne[3]);

        if (ith == 0) {
            if (llm_wall_t0 <= 0.0) llm_wall_t0 = now_ms();
            double t0 = now_ms();
            ensure_llm_layer_locked(L);
            llm_load_ms += (now_ms() - t0);
            llm_in_i16.ensure((size_t)llm_s_chunk * H);
            llm_alphas.resize((size_t)llm_s_chunk);
            for (int c = 0; c < 4; ++c) {
                llm_gp_tp[c].ensure((size_t)llm_s_chunk * GP_sub);
                llm_mid_tp[c].ensure((size_t)llm_s_chunk * M_sub);
                llm_out_tp[c].ensure((size_t)llm_s_chunk * H);
                llm_mid_alpha[c].resize((size_t)llm_s_chunk);
                llm_swi_tmp[c].resize((size_t)M_sub);
            }
        }
        llm_bar.wait(nth);

        const uint8_t* src_base = (const uint8_t*)src->data;
        uint8_t* dst_base       = (uint8_t*)dst->data;
        const size_t src_nb1    = src->nb[1];
        const size_t dst_nb1    = dst->nb[1];
        const float s_gp        = llm_s_outs[L * 4 + 2];
        const float s_dn        = llm_s_outs[L * 4 + 3];
        const size_t in_bytes   = (size_t)llm_s_chunk * H * sizeof(int16_t);
        const size_t gp_bytes   = (size_t)llm_s_chunk * GP_sub * sizeof(int16_t);
        const size_t mid_bytes  = (size_t)llm_s_chunk * M_sub * sizeof(int16_t);
        const size_t out_bytes  = (size_t)llm_s_chunk * H * sizeof(int16_t);

        for (int tok = 0; tok < total_tokens; tok += llm_s_chunk) {
            const int n_tok = std::min(llm_s_chunk, total_tokens - tok);
            const int r0 = (n_tok * ith) / nth, r1 = (n_tok * (ith + 1)) / nth;

            if (ith == 0) llm_in_i16.lock_w();
            llm_bar.wait(nth);
            int16_t* in_p = llm_in_i16.ptr();
            for (int r = r0; r < r1; ++r) {
                const float* row_src = (const float*)(src_base + (size_t)(tok + r) * src_nb1);
                float alpha = find_absmax_neon(row_src, H);
                llm_alphas[r] = alpha;
                quant_f32_to_i16_neon(row_src, in_p + (size_t)r * H, H, 32767.0f / alpha);
            }
            if (ith == 0 && n_tok < llm_s_chunk) {
                memset(in_p + (size_t)n_tok * H, 0, (size_t)(llm_s_chunk - n_tok) * H * sizeof(int16_t));
            }
            llm_bar.wait(nth);
            if (ith == 0) llm_in_i16.unlock();
            llm_bar.wait(nth);

            auto run_core_mlp = [&](int c) {
                double tn0 = now_ms();
                int err = exec_1in_ah(llm_slots[(L * 4 + 2) * 4 + c], llm_in_i16, in_bytes, llm_gp_tp[c], gp_bytes);
                if (err != 0) { fprintf(stderr, "[MTK NPU 890] LLM GP L%02d c=%d err=%d\n", L, c, err); abort(); }
                double t_gp = now_ms() - tn0;

                const int16_t* gp_buf = llm_gp_tp[c].lock_r();
                int16_t* mid_buf      = llm_mid_tp[c].lock_w();
                float* tmp_f = llm_swi_tmp[c].data();
                for (int r = 0; r < n_tok; ++r) {
                    const int16_t* row_gp = gp_buf + (size_t)r * GP_sub;
                    llm_mid_alpha[c][r] = swiglu_i16_requant_i16_neon(
                        row_gp, row_gp + M_sub, tmp_f, mid_buf + (size_t)r * M_sub, M_sub, s_gp * llm_alphas[r]);
                }
                if (n_tok < llm_s_chunk) {
                    memset(mid_buf + (size_t)n_tok * M_sub, 0, (size_t)(llm_s_chunk - n_tok) * M_sub * sizeof(int16_t));
                }
                llm_gp_tp[c].unlock();
                llm_mid_tp[c].unlock();

                double tn1 = now_ms();
                err = exec_1in_ah(llm_slots[(L * 4 + 3) * 4 + c], llm_mid_tp[c], mid_bytes, llm_out_tp[c], out_bytes);
                if (err != 0) { fprintf(stderr, "[MTK NPU 890] LLM DN L%02d c=%d err=%d\n", L, c, err); abort(); }
                llm_tp_ms[c] = t_gp + (now_ms() - tn1);
                llm_out_tp[c].lock_r();
            };

            if (nth == 4) {
                run_core_mlp(ith);
                llm_bar.wait(nth);
            } else {
                if (ith == 0) {
                    std::thread th[4];
                    for (int c = 0; c < 4; ++c) th[c] = std::thread([&run_core_mlp, c]() { run_core_mlp(c); });
                    for (int c = 0; c < 4; ++c) th[c].join();
                }
                llm_bar.wait(nth);
            }

            const int16_t* o0 = llm_out_tp[0].ptr(), *o1 = llm_out_tp[1].ptr();
            const int16_t* o2 = llm_out_tp[2].ptr(), *o3 = llm_out_tp[3].ptr();
            for (int r = r0; r < r1; ++r) {
                float* row_dst = (float*)(dst_base + (size_t)(tok + r) * dst_nb1);
                const size_t off = (size_t)r * H;
                dequant_sum4_i16_to_f32_neon(o0 + off, o1 + off, o2 + off, o3 + off, row_dst, H,
                                             s_dn * llm_mid_alpha[0][r], s_dn * llm_mid_alpha[1][r],
                                             s_dn * llm_mid_alpha[2][r], s_dn * llm_mid_alpha[3][r]);
            }
            llm_bar.wait(nth);
            if (nth == 4) llm_out_tp[ith].unlock();
            else if (ith == 0) for (int c = 0; c < 4; ++c) llm_out_tp[c].unlock();
            llm_bar.wait(nth);

            if (ith == 0) {
                llm_npu_ms += std::max(std::max(llm_tp_ms[0], llm_tp_ms[1]), std::max(llm_tp_ms[2], llm_tp_ms[3]));
            }
        }

        if (ith == 0 && L == llm_n_layers - 1) {
            release_llm();
        }
        llm_bar.wait(nth);
    }

    void release_llm() {
        wait_llm_bg();
        std::lock_guard<std::mutex> lk(llm_mu);
        int freed = 0;
        for (int c = 0; c < 4; ++c)
            for (int L = 0; L < 36; ++L)
                for (int k = 0; k < 4; ++k)
                    if (llm_slots[(L * 4 + k) * 4 + c].loaded) { free_slot_nolock(llm_slots[(L * 4 + k) * 4 + c]); freed++; }
        llm_cur_layer = -1;
        llm_warmed = false;
        llm_in_i16.destroy();
        std::vector<float>().swap(llm_alphas);
        for (int c = 0; c < 4; ++c) {
            llm_gp_tp[c].destroy();
            llm_mid_tp[c].destroy();
            llm_out_tp[c].destroy();
            std::vector<float>().swap(llm_mid_alpha[c]);
            std::vector<float>().swap(llm_swi_tmp[c]);
        }
        if (freed > 0) {
            double wall_s = (llm_wall_t0 > 0.0) ? ((now_ms() - llm_wall_t0) / 1000.0) : 0.0;
            fprintf(stderr, "[MTK NPU 890] Qwen3VL-8B LLM done & released %d slots (Wall=%.2fs, NPU=%.2fs, load=%.2fs)\n",
                    freed, wall_s, llm_npu_ms / 1000.0, llm_load_ms / 1000.0);
            fflush(stderr);
            llm_npu_ms = llm_load_ms = llm_wall_t0 = 0.0;
        }
    }

private:
    Stage1Engine() {}
    ~Stage1Engine() {
        release_vit();
        release_llm();
        if (dl_handle) dlclose(dl_handle);
    }

    void init_once() {
        std::lock_guard<std::mutex> lk(mu);
        if (initialized) return;
        initialized = true;

        // Locate parent directory from SD_MTK_NPU_DLA_DIR if individual env vars are unset
        std::string parent_dir;
        const char* env_dla = getenv("SD_MTK_NPU_DLA_DIR");
        if (env_dla && env_dla[0]) {
            std::string d(env_dla);
            while (d.size() > 1 && d.back() == '/') d.pop_back();
            size_t sl = d.find_last_of('/');
            parent_dir = (sl != std::string::npos) ? d.substr(0, sl) : ".";
        }

        auto resolve_dir = [&](const char* env_name, const char* sub) -> std::string {
            const char* v = getenv(env_name);
            if (v) {
                if (strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "OFF") == 0) return "";
                if (v[0]) return std::string(v);
            }
            return parent_dir.empty() ? "" : (parent_dir + "/" + sub);
        };

        vae_enc_dir = resolve_dir("SD_MTK_NPU_VAE_ENC_DIR", "vae_enc_dla");
        vit_dir     = resolve_dir("SD_MTK_NPU_VIT_DIR",     "vit_dla");
        llm_dir     = resolve_dir("SD_MTK_NPU_LLM_DIR",     "llm_dla");

        has_vae_enc = (!vae_enc_dir.empty() &&
                       access((vae_enc_dir + "/enc_e0.dla").c_str(), R_OK) == 0 &&
                       access((vae_enc_dir + "/enc_e5.dla").c_str(), R_OK) == 0);

        // Load ViT manifest (Q3VN ver=2: Pure 16A8W Linear + L1-NEON GELU)
        if (!vit_dir.empty()) {
            FILE* fm = fopen((vit_dir + "/manifest.bin").c_str(), "rb");
            if (fm) {
                char magic[4]; uint32_t hdr[6] = {};
                if (fread(magic, 1, 4, fm) == 4 && memcmp(magic, "Q3VN", 4) == 0 && fread(hdr, 4, 6, fm) == 6 && hdr[0] == 2) {
                    vit_n_layers = (int)hdr[1]; vit_n_mergers = (int)hdr[2];
                    vit_s_chunk  = (int)hdr[3]; vit_s_mrg     = (int)hdr[4];
                    if (vit_n_layers == 27 && vit_n_mergers == 4) {
                        vit_s_blocks.resize(27 * 4);
                        vit_s_mergers.resize(4 * 2);
                        vit_b_qkv.resize(27 * 3456);
                        vit_b_out.resize(27 * 1152);
                        vit_b_fc1.resize(27 * 4352);
                        vit_b_fc2.resize(27 * 1152);
                        vit_b_mrg1.resize(4 * 4608);
                        vit_b_mrg2.resize(4 * 4096);
                        bool ok = (fread(vit_s_blocks.data(), 4, vit_s_blocks.size(), fm) == vit_s_blocks.size() &&
                                   fread(vit_s_mergers.data(), 4, vit_s_mergers.size(), fm) == vit_s_mergers.size() &&
                                   fread(vit_b_qkv.data(), 4, vit_b_qkv.size(), fm) == vit_b_qkv.size() &&
                                   fread(vit_b_out.data(), 4, vit_b_out.size(), fm) == vit_b_out.size() &&
                                   fread(vit_b_fc1.data(), 4, vit_b_fc1.size(), fm) == vit_b_fc1.size() &&
                                   fread(vit_b_fc2.data(), 4, vit_b_fc2.size(), fm) == vit_b_fc2.size() &&
                                   fread(vit_b_mrg1.data(), 4, vit_b_mrg1.size(), fm) == vit_b_mrg1.size() &&
                                   fread(vit_b_mrg2.data(), 4, vit_b_mrg2.size(), fm) == vit_b_mrg2.size());
                        if (ok) {
                            has_vit = true;
                            std::string attn_dir_s = resolve_dir("SD_MTK_NPU_ATTN_DIR", "attn_dla");
                            const char* env_va = getenv("SD_MTK_NPU_VIT_ATTN");
                            bool allow_va = (!env_va || atoi(env_va) != 0);
                            if (allow_va && !attn_dir_s.empty()) {
                                std::string cand = attn_dir_s + "/attn_1c_h8_1152.dla";
                                if (access(cand.c_str(), R_OK) == 0) {
                                    vit_attn_path = cand;
                                    has_vit_attn = true;
                                }
                            }
                        }
                    }
                }
                fclose(fm);
            }
        }

        // Load LLM manifest (Q3LN)
        if (!llm_dir.empty()) {
            FILE* fm = fopen((llm_dir + "/manifest.bin").c_str(), "rb");
            if (fm) {
                char magic[4]; uint32_t hdr[6] = {};
                if (fread(magic, 1, 4, fm) == 4 && memcmp(magic, "Q3LN", 4) == 0 && fread(hdr, 4, 6, fm) == 6) {
                    llm_n_layers = (int)hdr[1]; llm_s_chunk = (int)hdr[2];
                    llm_hidden   = (int)hdr[3]; llm_qkv_dim = (int)hdr[4]; llm_inter = (int)hdr[5];
                    if (llm_n_layers == 36 && llm_hidden == 4096) {
                        llm_s_outs.resize(36 * 4);
                        if (fread(llm_s_outs.data(), 4, llm_s_outs.size(), fm) == llm_s_outs.size()) {
                            has_llm = true;
                        }
                    }
                }
                fclose(fm);
            }
        }

        if (!has_vae_enc && !has_vit && !has_llm) return;

        const char* lib_env = getenv("SD_MTK_NPU_LIB");
        const char* candidates[3] = {
            (lib_env && lib_env[0]) ? lib_env : "./libneuronusdk_adapter.mtk.so",
            "libneuronusdk_adapter.mtk.so",
            "libneuron_adapter_mgvi.so"
        };
        for (int c = 0; c < 3 && !dl_handle; ++c) dl_handle = dlopen(candidates[c], RTLD_NOW | RTLD_LOCAL);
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
        const char* env_b = getenv("SD_MTK_NPU_BOOST");
        if (env_b && env_b[0]) s1_boost_hint = std::max(10, std::min(100, atoi(env_b)));
        else if (npu_cool_mode_enabled()) s1_boost_hint = 88;
        const char* env_d = getenv("SD_MTK_NPU_DEADLINE");
        if (env_d && env_d[0]) s1_deadline_ms = atoi(env_d);
        else if (npu_cool_mode_enabled()) s1_deadline_ms = 0;
        AhwbApi::instance().init(dl_handle);
        api_ready = true;
        fprintf(stderr, "[MTK NPU 890] Stage 1 Native NPU Engine READY: WanVAE-Enc=%d, ViT=%d(attn=%d), Qwen3VL-8B=%d(S=%d), AHWB=%d, Cool=%d(boost=%d,dl=%d)\n",
                (int)has_vae_enc, (int)has_vit, (int)has_vit_attn, (int)has_llm, llm_s_chunk,
                (int)AhwbApi::instance().ready, (int)npu_cool_mode_enabled(), s1_boost_hint, s1_deadline_ms);
        fflush(stderr);
    }

    void load_dla_mmap(const char* path, OpSlot& s, bool use_lock = false) {
        if (s.loaded) return;
        int fd = open(path, O_RDONLY);
        if (fd < 0) { fprintf(stderr, "[MTK NPU 890] Stage1 cannot open %s\n", path); abort(); }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); abort(); }
        size_t sz = (size_t)st.st_size;
        void* mapped = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED) { close(fd); abort(); }
        auto try_once = [&](bool locked) -> int {
            auto body = [&]() -> int {
                int e = fn_restore(&s.model, &s.comp, mapped, sz);
                if (e == 0) e = fn_exec_create(s.comp, &s.exec);
                if (e == 0 && fn_exec_boost) fn_exec_boost(s.exec, (uint8_t)s1_boost_hint);
                if (e == 0 && fn_exec_deadline && s1_deadline_ms > 0) fn_exec_deadline(s.exec, (uint16_t)s1_deadline_ms);
                if (e != 0) {
                    std::lock_guard<std::mutex> flk(g_apusys_free_mu());
                    if (s.exec && fn_exec_free) fn_exec_free(s.exec);
                    if (s.comp && fn_comp_free) fn_comp_free(s.comp);
                    if (s.model && fn_model_free) fn_model_free(s.model);
                    s.exec = nullptr; s.comp = nullptr; s.model = nullptr;
                }
                return e;
            };
            if (locked) {
                std::lock_guard<std::mutex> lk(restore_mu);
                return body();
            }
            return body();
        };
        int err = try_once(use_lock);
        for (int retry = 0; err != 0 && retry < 2; ++retry) {
            fprintf(stderr, "[MTK NPU 890] WARN: Stage1 restore/exec %s err=%d -> serialized retry %d/2\n", path, err, retry + 1);
            usleep(5000);
            err = try_once(true);
        }
        munmap(mapped, sz);
        // Drop dead Stage 1 file page cache immediately so DiT gets maximum Linux RAM headroom!
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
        if (err != 0) { fprintf(stderr, "[MTK NPU 890] Stage1 restore %s err=%d\n", path, err); abort(); }
        s.loaded = true;
    }

    void free_slot_nolock(OpSlot& s) {
        if (!s.loaded) return;
        {
            std::lock_guard<std::mutex> flk(g_apusys_free_mu());
            if (s.exec && fn_exec_free) fn_exec_free(s.exec);
            if (s.comp && fn_comp_free) fn_comp_free(s.comp);
            if (s.model && fn_model_free) fn_model_free(s.model);
        }
        s.exec = nullptr; s.comp = nullptr; s.model = nullptr; s.loaded = false;
    }

    int exec_1in(OpSlot& sl, const void* in0, size_t b0, void* out0, size_t bo) {
        int e = fn_exec_set_in(sl.exec, 0, nullptr, in0, b0);
        if (e == 0) e = fn_exec_set_out(sl.exec, 0, nullptr, out0, bo);
        if (e == 0) e = fn_exec_compute(sl.exec);
        return e;
    }

    template <typename Tin, typename Tout>
    int exec_1in_ah(OpSlot& sl, const AhwbVec<Tin>& in0, size_t b0, AhwbVec<Tout>& out0, size_t bo) {
        int e = in0.bind_in(sl.exec, 0, fn_exec_set_in, b0);
        if (e == 0) e = out0.bind_out(sl.exec, 0, fn_exec_set_out, bo);
        if (e == 0) e = fn_exec_compute(sl.exec);
        return e;
    }

    int exec_3in(OpSlot& sl, const void* in0, size_t b0, const void* in1, size_t b1, const void* in2, size_t b2, void* out0, size_t bo) {
        int e = fn_exec_set_in(sl.exec, 0, nullptr, in0, b0);
        if (e == 0) e = fn_exec_set_in(sl.exec, 1, nullptr, in1, b1);
        if (e == 0) e = fn_exec_set_in(sl.exec, 2, nullptr, in2, b2);
        if (e == 0) e = fn_exec_set_out(sl.exec, 0, nullptr, out0, bo);
        if (e == 0) e = fn_exec_compute(sl.exec);
        return e;
    }

    // ---- WanVAE Encode helpers ----
    bool run_vae_enc_512_streaming_locked(const float* img_nchw, float* out_nchw, double& tot_ld, double& tot_rn) {
        static const char* stages[6] = {"e0", "e1", "e2", "e3", "e4", "e5"};
        const size_t in_el[6]  = {512*512*4ULL, 256*256*96ULL, 128*128*192ULL, 64*64*384ULL, 32*32*768ULL, 32*32*768ULL};
        const size_t out_el[6] = {256*256*96ULL, 128*128*192ULL, 64*64*384ULL, 32*32*768ULL, 32*32*768ULL, 32*32*64ULL};

        std::vector<uint16_t> cur(in_el[0]);
        const size_t plane = 512ULL * 512ULL;
        for (size_t px = 0; px < plane; ++px) {
            uint16_t* dst_px = cur.data() + px * 4;
            dst_px[0] = f32_to_f16_scalar(img_nchw[0 * plane + px]);
            dst_px[1] = f32_to_f16_scalar(img_nchw[1 * plane + px]);
            dst_px[2] = f32_to_f16_scalar(img_nchw[2 * plane + px]);
            dst_px[3] = f32_to_f16_scalar(img_nchw[3 * plane + px]);
        }

        OpSlot st[6];
        {
            char path[512]; snprintf(path, sizeof(path), "%s/enc_%s.dla", vae_enc_dir.c_str(), stages[0]);
            double t0 = now_ms(); load_dla_mmap(path, st[0]); tot_ld += (now_ms() - t0);
        }
        for (int s = 0; s < 6; ++s) {
            std::thread pref;
            if (s + 1 < 6) {
                pref = std::thread([this, &st, s]() {
                    char path[512]; snprintf(path, sizeof(path), "%s/enc_%s.dla", vae_enc_dir.c_str(), stages[s + 1]);
                    load_dla_mmap(path, st[s + 1]);
                });
            }
            double t1 = now_ms();
            std::vector<uint16_t> nxt(out_el[s]);
            int err = exec_1in(st[s], cur.data(), in_el[s] * 2, nxt.data(), out_el[s] * 2);
            tot_rn += (now_ms() - t1);
            if (pref.joinable()) { double tw = now_ms(); pref.join(); tot_ld += (now_ms() - tw); }
            free_slot_nolock(st[s]);
            if (err != 0) {
                fprintf(stderr, "[MTK NPU 890] WanVAE Enc stage %s err=%d\n", stages[s], err);
                for (int k = s + 1; k < 6; ++k) free_slot_nolock(st[k]);
                return false;
            }
            cur.swap(nxt);
        }
        const size_t lp = 32ULL * 32ULL;
        for (size_t px = 0; px < lp; ++px) {
            const uint16_t* sp = cur.data() + px * 64;
            for (size_t c = 0; c < 64; ++c) out_nchw[c * lp + px] = f16_to_f32_scalar(sp[c]);
        }
        return true;
    }

    bool run_vae_enc_resident_tile_locked(OpSlot st[6], const float* img_nchw, float* out_nchw, double& tot_rn) {
        const size_t in_el[6]  = {512*512*4ULL, 256*256*96ULL, 128*128*192ULL, 64*64*384ULL, 32*32*768ULL, 32*32*768ULL};
        const size_t out_el[6] = {256*256*96ULL, 128*128*192ULL, 64*64*384ULL, 32*32*768ULL, 32*32*768ULL, 32*32*64ULL};
        std::vector<uint16_t> cur(in_el[0]);
        const size_t plane = 512ULL * 512ULL;
        for (size_t px = 0; px < plane; ++px) {
            uint16_t* dst_px = cur.data() + px * 4;
            dst_px[0] = f32_to_f16_scalar(img_nchw[0 * plane + px]);
            dst_px[1] = f32_to_f16_scalar(img_nchw[1 * plane + px]);
            dst_px[2] = f32_to_f16_scalar(img_nchw[2 * plane + px]);
            dst_px[3] = f32_to_f16_scalar(img_nchw[3 * plane + px]);
        }
        for (int s = 0; s < 6; ++s) {
            double t1 = now_ms();
            std::vector<uint16_t> nxt(out_el[s]);
            int err = exec_1in(st[s], cur.data(), in_el[s] * 2, nxt.data(), out_el[s] * 2);
            tot_rn += (now_ms() - t1);
            if (err != 0) return false;
            cur.swap(nxt);
        }
        const size_t lp = 32ULL * 32ULL;
        for (size_t px = 0; px < lp; ++px) {
            const uint16_t* sp = cur.data() + px * 64;
            for (size_t c = 0; c < 64; ++c) out_nchw[c * lp + px] = f16_to_f32_scalar(sp[c]);
        }
        return true;
    }

    // ---- ViT SeqBG 4t mmap streamer ----
    void wait_vit_bg() { if (vit_bg.joinable()) vit_bg.join(); }

    void load_vit_layer_par(int L) {
        static const char* ks[4] = {"qkv", "out", "fc1", "fc2"};
        if (!vit_warmed) {
            OpSlot& s0 = vit_slots[(L * 4 + 0) * 4 + 0];
            if (!s0.loaded) {
                char path[512]; snprintf(path, sizeof(path), "%s/V%02d_%s_c%d.dla", vit_dir.c_str(), L, ks[0], 0);
                load_dla_mmap(path, s0, true);
            }
            vit_warmed = true;
        }
        std::thread th[4];
        for (int c = 0; c < 4; ++c) {
            th[c] = std::thread([this, L, c]() {
                for (int k = 0; k < 4; ++k) {
                    OpSlot& sl = vit_slots[(L * 4 + k) * 4 + c];
                    if (!sl.loaded) {
                        char path[512]; snprintf(path, sizeof(path), "%s/V%02d_%s_c%d.dla", vit_dir.c_str(), L, ks[k], c);
                        load_dla_mmap(path, sl);
                    }
                }
            });
        }
        for (int c = 0; c < 4; ++c) th[c].join();
    }

    void ensure_vit_layer_locked(int L) {
        if (vit_cur_layer == L) return;
        wait_vit_bg();
        int old_L = vit_cur_layer;
        load_vit_layer_par(L);
        vit_cur_layer = L;
        int next_L = (L + 1 < vit_n_layers) ? (L + 1) : -1;
        // Race-free Sequential-BG: 4t PAR free(old_L) joins completely -> THEN 4t PAR mmap restore(next_L)
        std::array<OpSlot, 16> to_free{};
        int nf = 0;
        if (old_L >= 0 && old_L != L) {
            for (int c = 0; c < 4; ++c)
                for (int k = 0; k < 4; ++k) {
                    OpSlot& s = vit_slots[(old_L * 4 + k) * 4 + c];
                    if (s.loaded) { to_free[nf++] = s; s = OpSlot{}; }
                }
        }
        if (nf > 0 || next_L >= 0) {
            vit_bg = std::thread([this, to_free, nf, next_L]() mutable {
                set_bg_ui_friendly();
                for (int i = 0; i < nf; ++i) free_slot_nolock(to_free[i]);
                if (next_L >= 0) load_vit_layer_par(next_L);
            });
        }
    }

    // ---- LLM SeqBG 4t mmap streamer ----
    void wait_llm_bg() { if (llm_bg.joinable()) llm_bg.join(); }

    void load_llm_layer_par(int L) {
        static const char* ks[4] = {"qkv", "out", "gp", "down"};
        if (!llm_warmed) {
            OpSlot& s0 = llm_slots[(L * 4 + 0) * 4 + 0];
            if (!s0.loaded) {
                char path[512]; snprintf(path, sizeof(path), "%s/L%02d_%s_c%d.dla", llm_dir.c_str(), L, ks[0], 0);
                load_dla_mmap(path, s0, true);
            }
            llm_warmed = true;
        }
        // Cool mode: 4 threads strictly on A720 (cpu0..3) to keep SoC cool & ColorOS 120Hz silky!
        // Turbo mode: 8 threads x 2 DLAs on cpu0..6 (Prime Core cpu7 still reserved for ColorOS!)
        if (npu_cool_mode_enabled()) {
            std::thread th[4];
            for (int c = 0; c < 4; ++c) {
                th[c] = std::thread([this, L, c]() {
                    set_bg_ui_friendly();
                    for (int k = 0; k < 4; ++k) {
                        OpSlot& sl = llm_slots[(L * 4 + k) * 4 + c];
                        if (!sl.loaded) {
                            char path[512]; snprintf(path, sizeof(path), "%s/L%02d_%s_c%d.dla", llm_dir.c_str(), L, ks[k], c);
                            load_dla_mmap(path, sl);
                        }
                    }
                });
            }
            for (int c = 0; c < 4; ++c) th[c].join();
            return;
        }
        std::thread th[8];
        for (int t = 0; t < 8; ++t) {
            th[t] = std::thread([this, L, t]() {
                set_bg_ui_friendly();
                const int c = t & 3;
                const int k0 = (t >> 2) * 2;
                for (int k = k0; k < k0 + 2; ++k) {
                    OpSlot& sl = llm_slots[(L * 4 + k) * 4 + c];
                    if (!sl.loaded) {
                        char path[512]; snprintf(path, sizeof(path), "%s/L%02d_%s_c%d.dla", llm_dir.c_str(), L, ks[k], c);
                        load_dla_mmap(path, sl);
                    }
                }
            });
        }
        for (int t = 0; t < 8; ++t) th[t].join();
    }

    void ensure_llm_layer_locked(int L) {
        if (llm_cur_layer == L) return;
        wait_llm_bg();
        int old_L = llm_cur_layer;
        load_llm_layer_par(L);
        llm_cur_layer = L;
        int next_L = (L + 1 < llm_n_layers) ? (L + 1) : -1;
        std::array<OpSlot, 16> to_free{};
        int nf = 0;
        if (old_L >= 0 && old_L != L) {
            for (int c = 0; c < 4; ++c)
                for (int k = 0; k < 4; ++k) {
                    OpSlot& s = llm_slots[(old_L * 4 + k) * 4 + c];
                    if (s.loaded) { to_free[nf++] = s; s = OpSlot{}; }
                }
        }
        if (nf > 0 || next_L >= 0) {
            llm_bg = std::thread([this, to_free, nf, next_L]() mutable {
                set_bg_ui_friendly();
                for (int i = 0; i < nf; ++i) free_slot_nolock(to_free[i]);
                if (next_L >= 0) load_llm_layer_par(next_L);
            });
        }
    }

    std::mutex mu, vit_mu, llm_mu, restore_mu;
    bool initialized = false, api_ready = false, vit_warmed = false, llm_warmed = false;
    int s1_boost_hint = 100, s1_deadline_ms = 1;
    bool has_vae_enc = false, has_vit = false, has_vit_attn = false, has_llm = false;
    std::string vae_enc_dir, vit_dir, llm_dir, vit_attn_path;
    int vit_attn_mask_S = -1;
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

    // ViT state (ver=2: Pure 16A8W Linear + L1-NEON GELU)
    int vit_n_layers = 27, vit_n_mergers = 4, vit_s_chunk = 512, vit_s_mrg = 256, vit_cur_layer = -1;
    std::vector<float> vit_s_blocks, vit_s_mergers, vit_b_qkv, vit_b_out, vit_b_fc1, vit_b_fc2, vit_b_mrg1, vit_b_mrg2;
    OpSlot vit_slots[27 * 4 * 4];
    OpSlot vit_mrg_fc1_slots[4];
    OpSlot vit_mrg_fc2_slots[4];
    OpSlot vit_attn_slots[4];
    Stage1Tag vit_tags[27 * 4 + 4];
    std::thread vit_bg;
    SleepBarrier vit_bar;
    std::vector<int16_t> vit_in_i16, vit_fc1_tp[4], vit_mid_tp[4], vit_out_tp[4];
    std::vector<float> vit_alphas, vit_mid_alpha[4], vit_gelu_tmp[4];
    std::vector<uint16_t> vit_attn_mask;
    std::vector<uint16_t> vit_aq[4], vit_ak[4], vit_av[4], vit_ao[4];
    double vit_tp_ms[4] = {}, vit_npu_ms = 0.0, vit_attn_ms = 0.0, vit_load_ms = 0.0, vit_wall_t0 = 0.0;

    // LLM state
    int llm_n_layers = 36, llm_s_chunk = 512, llm_hidden = 4096, llm_qkv_dim = 6144, llm_inter = 12288, llm_cur_layer = -1;
    std::vector<float> llm_s_outs;
    OpSlot llm_slots[36 * 4 * 4];
    Stage1Tag llm_tags[36 * 3];
    std::thread llm_bg;
    SleepBarrier llm_bar;
    AhwbVec<int16_t> llm_in_i16, llm_gp_tp[4], llm_mid_tp[4], llm_out_tp[4];
    std::vector<float> llm_alphas, llm_mid_alpha[4], llm_swi_tmp[4];
    double llm_tp_ms[4] = {}, llm_npu_ms = 0.0, llm_load_ms = 0.0, llm_wall_t0 = 0.0;
};

// ===== GGML Custom Callbacks for Stage 1 Native NPU =====
static void vit_lin_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    const Stage1Tag* t = (const Stage1Tag*)userdata;
    Stage1Engine::instance().run_vit_lin_mt(dst, dst->src[0], t->id, t->kind, ith, nth);
}
static void vit_mlp_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    const Stage1Tag* t = (const Stage1Tag*)userdata;
    Stage1Engine::instance().run_vit_mlp_mt(dst, dst->src[0], t->id, ith, nth);
}
static void vit_merger_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    const Stage1Tag* t = (const Stage1Tag*)userdata;
    Stage1Engine::instance().run_vit_merger_mt(dst, dst->src[0], t->id, ith, nth);
}
static void vit_attn_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    (void)userdata;
    Stage1Engine::instance().run_vit_qkv_rope_attn_mt(dst, dst->src[0], dst->src[1], ith, nth);
}
static void llm_lin_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    const Stage1Tag* t = (const Stage1Tag*)userdata;
    Stage1Engine::instance().run_llm_lin_mt(dst, dst->src[0], t->id, t->kind, ith, nth);
}
static void llm_mlp_cb(struct ggml_tensor* dst, int ith, int nth, void* userdata) {
    const Stage1Tag* t = (const Stage1Tag*)userdata;
    Stage1Engine::instance().run_llm_mlp_mt(dst, dst->src[0], t->id, ith, nth);
}

static inline struct ggml_tensor* npu_vit_linear(struct ggml_context* ctx, struct ggml_tensor* x, int L, int kind) {
    if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
    int64_t cout = (kind == 0) ? 3456 : 1152;
    return ggml_custom_4d(ctx, GGML_TYPE_F32, cout, x->ne[1], x->ne[2], x->ne[3],
                          &x, 1, vit_lin_cb, 4, Stage1Engine::instance().get_vit_tag(L, kind));
}
static inline struct ggml_tensor* npu_vit_mlp(struct ggml_context* ctx, struct ggml_tensor* x, int L) {
    if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 1152, x->ne[1], x->ne[2], x->ne[3],
                          &x, 1, vit_mlp_cb, 4, Stage1Engine::instance().get_vit_tag(L, 2));
}
static inline struct ggml_tensor* npu_vit_merger(struct ggml_context* ctx, struct ggml_tensor* x, int m_idx) {
    if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 4096, x->ne[1], x->ne[2], x->ne[3],
                          &x, 1, vit_merger_cb, 4, Stage1Engine::instance().get_vit_tag(m_idx, 3));
}
static inline struct ggml_tensor* npu_vit_qkv_rope_attn(struct ggml_context* ctx,
                                                        struct ggml_tensor* qkv, struct ggml_tensor* pe, int L) {
    if (!ggml_is_contiguous(qkv)) qkv = ggml_cont(ctx, qkv);
    if (!ggml_is_contiguous(pe))  pe  = ggml_cont(ctx, pe);
    struct ggml_tensor* srcs[2] = {qkv, pe};
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 1152, qkv->ne[1], 1, 1,
                          srcs, 2, vit_attn_cb, 2, Stage1Engine::instance().get_vit_tag(L, 4));
}
static inline struct ggml_tensor* npu_llm_linear(struct ggml_context* ctx, struct ggml_tensor* x, int L, int kind) {
    if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
    int64_t cout = (kind == 0) ? 6144 : 4096;
    return ggml_custom_4d(ctx, GGML_TYPE_F32, cout, x->ne[1], x->ne[2], x->ne[3],
                          &x, 1, llm_lin_cb, 4, Stage1Engine::instance().get_llm_tag(L, kind));
}
static inline struct ggml_tensor* npu_llm_mlp(struct ggml_context* ctx, struct ggml_tensor* x, int L) {
    if (!ggml_is_contiguous(x)) x = ggml_cont(ctx, x);
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 4096, x->ne[1], x->ne[2], x->ne[3],
                          &x, 1, llm_mlp_cb, 4, Stage1Engine::instance().get_llm_tag(L, 2));
}

} // namespace MtkNpu890

#endif // SD_MEDIATEK_NPU890
#endif // __SD_MTK_NPU890_STAGE1_HPP__

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include "neuron/api/NeuronAdapter.h"

#define CHECK(expr) do { \
    int _e = (expr); \
    if (_e != NEURON_NO_ERROR) { \
        fprintf(stderr, "NEURON ERR %d at %s:%d: %s\n", _e, __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int exp = (int)((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FF;
    uint32_t rem = x & 0x1FFF;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        uint32_t m = ((x & 0x7FFFFF) | 0x800000) >> (14 - exp);
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7BFF);
    if (rem > 0x1000 || (rem == 0x1000 && (mant & 1))) {
        mant++;
        if (mant == 0x400) { mant = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7BFF); }
    }
    return (uint16_t)(sign | (exp << 10) | mant);
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16;
    uint32_t e = (h >> 10) & 0x1F;
    uint32_t f = h & 0x3FF;
    if (e == 0) return ldexpf((float)f, -24) * (s ? -1.0f : 1.0f);
    if (e == 31) return s ? -65504.0f : 65504.0f;
    uint32_t u = s | ((e - 15 + 127) << 23) | (f << 13);
    float fv;
    memcpy(&fv, &u, 4);
    return fv;
}

struct WeightEntry {
    std::vector<uint32_t> shape;
    std::vector<uint16_t> data;
};

struct WeightBank {
    std::unordered_map<std::string, WeightEntry> map;

    void load(const char* path) {
        FILE* f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "Cannot open weight bank %s\n", path); exit(1); }
        uint32_t n = 0;
        if (fread(&n, 4, 1, f) != 1) exit(1);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t klen = 0, nd = 0;
            fread(&klen, 4, 1, f);
            std::string key(klen, '\0');
            fread(&key[0], 1, klen, f);
            fread(&nd, 4, 1, f);
            WeightEntry e;
            e.shape.resize(nd);
            fread(e.shape.data(), 4, nd, f);
            size_t numel = 1;
            for (auto d : e.shape) numel *= d;
            e.data.resize(numel);
            fread(e.data.data(), 2, numel, f);
            map[key] = std::move(e);
        }
        fclose(f);
        printf("Loaded %u FP16 encoder weights from %s\n", n, path);
    }

    const WeightEntry& get(const std::string& k) const {
        auto it = map.find(k);
        if (it == map.end()) { fprintf(stderr, "Missing weight: %s\n", k.c_str()); exit(1); }
        return it->second;
    }
};

struct GraphBuilder {
    NeuronModel* m = nullptr;
    uint32_t next_id = 0;
    uint32_t c_i0 = 0, c_i1 = 0, c_i2 = 0, c_i3 = 0;
    uint32_t c_pad_same = 0, c_pad_valid = 0;
    uint32_t c_b0 = 0, c_b1 = 0, c_f16_one = 0, c_neg1 = 0;
    std::vector<std::vector<uint16_t>> f16_pool;
    std::vector<std::vector<int32_t>>  i32_pool;

    GraphBuilder() {
        CHECK(NeuronModel_create(&m));
        c_i0        = add_i32_scalar(0);
        c_i1        = add_i32_scalar(1);
        c_i2        = add_i32_scalar(2);
        c_i3        = add_i32_scalar(3);
        c_pad_same  = add_i32_scalar(NEURON_PADDING_SAME);
        c_pad_valid = add_i32_scalar(NEURON_PADDING_VALID);
        c_neg1      = add_i32_scalar(-1);
        c_b0        = add_bool_scalar(0);
        c_b1        = add_bool_scalar(1);
        c_f16_one   = add_f16_scalar(1.0f);
    }

    ~GraphBuilder() {
        if (m) NeuronModel_free(m);
    }

    uint32_t add_tensor_f16(const std::vector<uint32_t>& dims) {
        NeuronOperandType t = { NEURON_TENSOR_FLOAT16, (uint32_t)dims.size(), dims.data(), 0.0f, 0 };
        CHECK(NeuronModel_addOperand(m, &t));
        return next_id++;
    }

    uint32_t add_const_f16(const std::vector<uint32_t>& dims, const uint16_t* data, size_t numel) {
        uint32_t id = add_tensor_f16(dims);
        f16_pool.emplace_back(data, data + numel);
        CHECK(NeuronModel_setOperandValue(m, id, f16_pool.back().data(), numel * sizeof(uint16_t)));
        return id;
    }

    uint32_t add_const_f16_scalar_tensor(float v) {
        uint16_t h = f32_to_f16(v);
        return add_const_f16({1}, &h, 1);
    }

    uint32_t add_const_i32_vec(const std::vector<int32_t>& vals) {
        uint32_t d[1] = { (uint32_t)vals.size() };
        NeuronOperandType t = { NEURON_TENSOR_INT32, 1, d, 0.0f, 0 };
        CHECK(NeuronModel_addOperand(m, &t));
        uint32_t id = next_id++;
        i32_pool.push_back(vals);
        CHECK(NeuronModel_setOperandValue(m, id, i32_pool.back().data(), vals.size() * sizeof(int32_t)));
        return id;
    }

    uint32_t add_i32_scalar(int32_t v) {
        NeuronOperandType t = { NEURON_INT32, 0, nullptr, 0.0f, 0 };
        CHECK(NeuronModel_addOperand(m, &t));
        uint32_t id = next_id++;
        CHECK(NeuronModel_setOperandValue(m, id, &v, 4));
        return id;
    }

    uint32_t add_bool_scalar(uint8_t v) {
        NeuronOperandType t = { NEURON_BOOL, 0, nullptr, 0.0f, 0 };
        CHECK(NeuronModel_addOperand(m, &t));
        uint32_t id = next_id++;
        CHECK(NeuronModel_setOperandValue(m, id, &v, 1));
        return id;
    }

    uint32_t add_f16_scalar(float v) {
        NeuronOperandType t = { NEURON_FLOAT16, 0, nullptr, 0.0f, 0 };
        CHECK(NeuronModel_addOperand(m, &t));
        uint32_t id = next_id++;
        uint16_t h = f32_to_f16(v);
        CHECK(NeuronModel_setOperandValue(m, id, &h, 2));
        return id;
    }

    uint32_t op_add(uint32_t a, uint32_t b, const std::vector<uint32_t>& out_dims) {
        uint32_t o = add_tensor_f16(out_dims);
        uint32_t in[3] = {a, b, c_i0}, out[1] = {o};
        CHECK(NeuronModel_addOperation(m, NEURON_ADD, 3, in, 1, out));
        return o;
    }

    uint32_t op_mul(uint32_t a, uint32_t b, const std::vector<uint32_t>& out_dims) {
        uint32_t o = add_tensor_f16(out_dims);
        uint32_t in[3] = {a, b, c_i0}, out[1] = {o};
        CHECK(NeuronModel_addOperation(m, NEURON_MUL, 3, in, 1, out));
        return o;
    }

    uint32_t op_silu(uint32_t x, const std::vector<uint32_t>& dims) {
        uint32_t sig = add_tensor_f16(dims);
        { uint32_t in[1] = {x}, out[1] = {sig}; CHECK(NeuronModel_addOperation(m, NEURON_LOGISTIC, 1, in, 1, out)); }
        return op_mul(x, sig, dims);
    }

    uint32_t op_rmsnorm(uint32_t x, uint32_t H, uint32_t W, uint32_t C, const WeightEntry& gamma, float k_gain = 2.0f) {
        // Exact overflow-proof & underflow-proof FP16 RMSNorm (v13.7):
        //   u       = x * (K / sqrt(C))
        //   mean_k2 = REDUCE_SUM(u * u, axis=3, keep_dims=true) == K^2 * mean(x^2)
        //   rsq     = rsqrt(mean_k2 + 6.1035e-5f)
        //   out     = (x * rsq) * (gamma * K)
        std::vector<uint32_t> xd = {1, H, W, C};
        std::vector<uint32_t> md = {1, H, W, 1};
        uint32_t inv_sc = add_const_f16_scalar_tensor(k_gain / sqrtf((float)C));
        uint32_t u      = op_mul(x, inv_sc, xd);
        uint32_t u2     = op_mul(u, u, xd);
        uint32_t ax     = add_const_i32_vec({3});
        uint32_t mean   = add_tensor_f16(md);
        { uint32_t in[3] = {u2, ax, c_b1}, out[1] = {mean}; CHECK(NeuronModel_addOperation(m, NEURON_REDUCE_SUM, 3, in, 1, out)); }
        uint32_t eps    = add_const_f16_scalar_tensor(6.1035e-5f);
        uint32_t me     = op_add(mean, eps, md);
        uint32_t rsq    = add_tensor_f16(md);
        { uint32_t in[1] = {me}, out[1] = {rsq}; CHECK(NeuronModel_addOperation(m, NEURON_RSQRT, 1, in, 1, out)); }
        uint32_t nx     = op_mul(x, rsq, xd);
        std::vector<uint16_t> g_scaled(C);
        for (uint32_t i = 0; i < C; ++i) g_scaled[i] = f32_to_f16(f16_to_f32(gamma.data[i]) * k_gain);
        uint32_t g      = add_const_f16({1, 1, 1, C}, g_scaled.data(), C);
        return op_mul(nx, g, xd);
    }

    uint32_t op_conv2d(uint32_t x, uint32_t H, uint32_t W, uint32_t Cin, uint32_t Cout,
                       const WeightEntry& wt, const WeightEntry& bias) {
        uint32_t wid = add_const_f16(wt.shape, wt.data.data(), wt.data.size());
        uint32_t bid = add_const_f16({Cout}, bias.data.data(), Cout);
        uint32_t o   = add_tensor_f16({1, H, W, Cout});
        uint32_t in[7] = {x, wid, bid, c_pad_same, c_i1, c_i1, c_i0};
        uint32_t out[1] = {o};
        CHECK(NeuronModel_addOperation(m, NEURON_CONV_2D, 7, in, 1, out));
        return o;
    }

    // Exact WanVAE Resample downsample: pad(L=0, R=1, T=0, B=1) + 3x3 Conv stride=2
    uint32_t op_conv2d_s2_pad0101(uint32_t x, uint32_t H, uint32_t W, uint32_t Cin, uint32_t Cout,
                                  const WeightEntry& wt, const WeightEntry& bias) {
        uint32_t wid = add_const_f16(wt.shape, wt.data.data(), wt.data.size());
        uint32_t bid = add_const_f16({Cout}, bias.data.data(), Cout);
        uint32_t o   = add_tensor_f16({1, H / 2, W / 2, Cout});
        uint32_t in[10] = {x, wid, bid, c_i0, c_i1, c_i0, c_i1, c_i2, c_i2, c_i0};
        uint32_t out[1] = {o};
        CHECK(NeuronModel_addOperation(m, NEURON_CONV_2D, 10, in, 1, out));
        return o;
    }

    uint32_t op_avgpool2d(uint32_t x, uint32_t H, uint32_t W, uint32_t C) {
        uint32_t o = add_tensor_f16({1, H / 2, W / 2, C});
        uint32_t in[7] = {x, c_pad_valid, c_i2, c_i2, c_i2, c_i2, c_i0};
        uint32_t out[1] = {o};
        CHECK(NeuronModel_addOperation(m, NEURON_AVERAGE_POOL_2D, 7, in, 1, out));
        return o;
    }

    uint32_t op_reshape(uint32_t x, const std::vector<uint32_t>& out_dims) {
        std::vector<int32_t> idims(out_dims.begin(), out_dims.end());
        uint32_t sh = add_const_i32_vec(idims);
        uint32_t o  = add_tensor_f16(out_dims);
        uint32_t in[2] = {x, sh}, out[1] = {o};
        CHECK(NeuronModel_addOperation(m, NEURON_RESHAPE, 2, in, 1, out));
        return o;
    }

    // Exact WanVAE AvgDown3D (T=1):
    //   ft=1, Cin==Cout: AvgPool2D(2x2, stride=2)
    //   ft=2, Cout==2*Cin: out[..., 2c] = 0, out[..., 2c+1] = AvgPool2D(x)[..., c]
    uint32_t op_avgdown3d(uint32_t x, uint32_t H, uint32_t W, uint32_t Cin, uint32_t Cout, int ft) {
        uint32_t p = op_avgpool2d(x, H, W, Cin);
        if (ft == 1 && Cin == Cout) {
            return p;
        } else if (ft == 2 && Cout == 2 * Cin) {
            uint32_t oh = H / 2, ow = W / 2;
            uint32_t zero_sc = add_const_f16_scalar_tensor(0.0f);
            uint32_t z  = op_mul(p, zero_sc, {1, oh, ow, Cin});
            uint32_t z1 = op_reshape(z, {1, oh, ow * Cin, 1});
            uint32_t p1 = op_reshape(p, {1, oh, ow * Cin, 1});
            uint32_t cc = add_tensor_f16({1, oh, ow * Cin, 2});
            { uint32_t in[3] = {z1, p1, c_i3}, out[1] = {cc}; CHECK(NeuronModel_addOperation(m, NEURON_CONCATENATION, 3, in, 1, out)); }
            return op_reshape(cc, {1, oh, ow, Cout});
        }
        fprintf(stderr, "Unsupported AvgDown3D (%u->%u, ft=%d)\n", Cin, Cout, ft);
        exit(1);
    }

    uint32_t op_resblock(uint32_t x, uint32_t H, uint32_t W, uint32_t Cin, uint32_t Cout,
                         const std::string& pfx, const WeightBank& wb) {
        uint32_t h = x;
        if (Cin != Cout) {
            h = op_conv2d(x, H, W, Cin, Cout, wb.get(pfx + ".shortcut.weight"), wb.get(pfx + ".shortcut.bias"));
        }
        uint32_t y = op_rmsnorm(x, H, W, Cin, wb.get(pfx + ".residual.0.gamma"));
        y = op_silu(y, {1, H, W, Cin});
        y = op_conv2d(y, H, W, Cin, Cout, wb.get(pfx + ".residual.2.weight"), wb.get(pfx + ".residual.2.bias"));
        y = op_rmsnorm(y, H, W, Cout, wb.get(pfx + ".residual.3.gamma"));
        y = op_silu(y, {1, H, W, Cout});
        y = op_conv2d(y, H, W, Cout, Cout, wb.get(pfx + ".residual.6.weight"), wb.get(pfx + ".residual.6.bias"));
        return op_add(y, h, {1, H, W, Cout});
    }

    uint32_t op_attention(uint32_t x, uint32_t H, uint32_t W, uint32_t C,
                          const std::string& pfx, const WeightBank& wb) {
        uint32_t S = H * W;
        uint32_t h = op_rmsnorm(x, H, W, C, wb.get(pfx + ".norm.gamma"));
        uint32_t qkv = op_conv2d(h, H, W, C, 3 * C, wb.get(pfx + ".to_qkv.weight"), wb.get(pfx + ".to_qkv.bias"));
        uint32_t qkv3 = op_reshape(qkv, {1, S, 3 * C});
        uint32_t q = add_tensor_f16({1, S, C});
        uint32_t k = add_tensor_f16({1, S, C});
        uint32_t v = add_tensor_f16({1, S, C});
        {
            uint32_t in[3] = {qkv3, c_i2, c_i3};
            uint32_t out[3] = {q, k, v};
            CHECK(NeuronModel_addOperation(m, NEURON_SPLIT, 3, in, 3, out));
        }
        uint32_t inv_s = add_const_f16_scalar_tensor(1.0f / sqrtf((float)C));
        uint32_t qs = op_mul(q, inv_s, {1, S, C});
        uint32_t scores = add_tensor_f16({1, S, S});
        { uint32_t in[4] = {qs, k, c_b0, c_b1}, out[1] = {scores}; CHECK(NeuronModel_addOperation(m, NEURON_BATCH_MATMUL, 4, in, 1, out)); }
        uint32_t probs = add_tensor_f16({1, S, S});
        { uint32_t in[3] = {scores, c_f16_one, c_neg1}, out[1] = {probs}; CHECK(NeuronModel_addOperation(m, NEURON_SOFTMAX, 3, in, 1, out)); }
        uint32_t attn = add_tensor_f16({1, S, C});
        { uint32_t in[4] = {probs, v, c_b0, c_b0}, out[1] = {attn}; CHECK(NeuronModel_addOperation(m, NEURON_BATCH_MATMUL, 4, in, 1, out)); }
        uint32_t a4 = op_reshape(attn, {1, H, W, C});
        uint32_t p  = op_conv2d(a4, H, W, C, C, wb.get(pfx + ".proj.weight"), wb.get(pfx + ".proj.bias"));
        return op_add(p, x, {1, H, W, C});
    }

    void compile_to_dla(uint32_t in_id, uint32_t out_id, const char* out_path) {
        uint32_t mi[1] = {in_id}, mo[1] = {out_id};
        CHECK(NeuronModel_identifyInputsAndOutputs(m, 1, mi, 1, mo));
        CHECK(NeuronModel_finish(m));
        const char* opts = "--arch=mdla5.5 --l1-size-kb=7168 --num-mdla=1 --opt=3 --opt-aggressive --mdla-auto-pipeline";
        NeuronCompilation* c = nullptr;
        CHECK(NeuronCompilation_createV2(m, COMPILATION_TYPE_NORMAL, opts, &c));
        CHECK(NeuronCompilation_setPreference(c, NEURON_PREFER_TURBO_BOOST));
        CHECK(NeuronCompilation_setPriority(c, NEURON_PRIORITY_HIGH));
        CHECK(NeuronCompilation_finish(c));
        size_t sz = 0;
        CHECK(NeuronCompilation_getCompiledNetworkSize(c, &sz));
        void* buf = malloc(sz);
        CHECK(NeuronCompilation_storeCompiledNetwork(c, buf, sz));
        FILE* f = fopen(out_path, "wb");
        if (!f || fwrite(buf, 1, sz, f) != sz) { fprintf(stderr, "write %s failed\n", out_path); exit(1); }
        fclose(f);
        free(buf);
        NeuronCompilation_free(c);
        printf("Compiled %s -> %.2f MB\n", out_path, sz / 1048576.0);
    }
};

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <enc_weights.bin> <stage: e0|e1|e2|e3|e4|e5> <out.dla> [latent_tile=32]\n", argv[0]);
        return 1;
    }
    WeightBank wb;
    wb.load(argv[1]);
    std::string stage = argv[2];
    const char* out_path = argv[3];
    const uint32_t L0 = (argc >= 5) ? (uint32_t)atoi(argv[4]) : 32;
    const uint32_t L1 = L0 * 2, L2 = L0 * 4, L3 = L0 * 8, L4 = L0 * 16;

    GraphBuilder gb;
    uint32_t x = 0, y = 0;
    if (stage == "e0") {
        x = gb.add_tensor_f16({1, L4, L4, 4});
        uint32_t c0 = gb.op_conv2d(x, L4, L4, 4, 96, wb.get("encoder.conv1.weight"), wb.get("encoder.conv1.bias"));
        y = gb.op_resblock(c0, L4, L4, 96, 96, "encoder.downsamples.0.downsamples.0", wb);
        y = gb.op_resblock(y,  L4, L4, 96, 96, "encoder.downsamples.0.downsamples.1", wb);
        y = gb.op_conv2d_s2_pad0101(y, L4, L4, 96, 96,
                                    wb.get("encoder.downsamples.0.downsamples.2.resample.1.weight"),
                                    wb.get("encoder.downsamples.0.downsamples.2.resample.1.bias"));
        uint32_t sc = gb.op_avgdown3d(c0, L4, L4, 96, 96, 1);
        y = gb.op_add(y, sc, {1, L3, L3, 96});
    } else if (stage == "e1") {
        x = gb.add_tensor_f16({1, L3, L3, 96});
        y = gb.op_resblock(x, L3, L3, 96,  192, "encoder.downsamples.1.downsamples.0", wb);
        y = gb.op_resblock(y, L3, L3, 192, 192, "encoder.downsamples.1.downsamples.1", wb);
        y = gb.op_conv2d_s2_pad0101(y, L3, L3, 192, 192,
                                    wb.get("encoder.downsamples.1.downsamples.2.resample.1.weight"),
                                    wb.get("encoder.downsamples.1.downsamples.2.resample.1.bias"));
        uint32_t sc = gb.op_avgdown3d(x, L3, L3, 96, 192, 2);
        y = gb.op_add(y, sc, {1, L2, L2, 192});
    } else if (stage == "e2") {
        x = gb.add_tensor_f16({1, L2, L2, 192});
        y = gb.op_resblock(x, L2, L2, 192, 384, "encoder.downsamples.2.downsamples.0", wb);
        y = gb.op_resblock(y, L2, L2, 384, 384, "encoder.downsamples.2.downsamples.1", wb);
        y = gb.op_conv2d_s2_pad0101(y, L2, L2, 384, 384,
                                    wb.get("encoder.downsamples.2.downsamples.2.resample.1.weight"),
                                    wb.get("encoder.downsamples.2.downsamples.2.resample.1.bias"));
        uint32_t sc = gb.op_avgdown3d(x, L2, L2, 192, 384, 2);
        y = gb.op_add(y, sc, {1, L1, L1, 384});
    } else if (stage == "e3") {
        x = gb.add_tensor_f16({1, L1, L1, 384});
        y = gb.op_resblock(x, L1, L1, 384, 768, "encoder.downsamples.3.downsamples.0", wb);
        y = gb.op_resblock(y, L1, L1, 768, 768, "encoder.downsamples.3.downsamples.1", wb);
        y = gb.op_conv2d_s2_pad0101(y, L1, L1, 768, 768,
                                    wb.get("encoder.downsamples.3.downsamples.2.resample.1.weight"),
                                    wb.get("encoder.downsamples.3.downsamples.2.resample.1.bias"));
        uint32_t sc = gb.op_avgdown3d(x, L1, L1, 384, 768, 2);
        y = gb.op_add(y, sc, {1, L0, L0, 768});
    } else if (stage == "e4") {
        x = gb.add_tensor_f16({1, L0, L0, 768});
        y = gb.op_resblock(x, L0, L0, 768, 768, "encoder.downsamples.4.downsamples.0", wb);
        y = gb.op_resblock(y, L0, L0, 768, 768, "encoder.downsamples.4.downsamples.1", wb);
        y = gb.op_add(y, x, {1, L0, L0, 768});
    } else if (stage == "e5") {
        x = gb.add_tensor_f16({1, L0, L0, 768});
        y = gb.op_resblock(x, L0, L0, 768, 768, "encoder.middle.0", wb);
        y = gb.op_attention(y, L0, L0, 768, "encoder.middle.1", wb);
        y = gb.op_resblock(y, L0, L0, 768, 768, "encoder.middle.2", wb);
        y = gb.op_rmsnorm(y, L0, L0, 768, wb.get("encoder.head.0.gamma"));
        y = gb.op_silu(y, {1, L0, L0, 768});
        y = gb.op_conv2d(y, L0, L0, 768, 128, wb.get("encoder.head.2.weight"), wb.get("encoder.head.2.bias"));
        y = gb.op_conv2d(y, L0, L0, 128, 64,  wb.get("conv1_mu.weight"), wb.get("conv1_mu.bias"));
    } else {
        fprintf(stderr, "Unknown stage %s\n", stage.c_str());
        return 1;
    }

    gb.compile_to_dla(x, y, out_path);
    return 0;
}

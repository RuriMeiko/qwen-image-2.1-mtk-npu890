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
    if (exp >= 31) return (uint16_t)(sign | 0x7BFF); // clamp to max finite FP16
    if (rem > 0x1000 || (rem == 0x1000 && (mant & 1))) {
        mant++;
        if (mant == 0x400) { mant = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7BFF); }
    }
    return (uint16_t)(sign | (exp << 10) | mant);
}

struct WeightEntry {
    std::vector<uint32_t> shape;
    std::vector<uint16_t> data; // FP16 already transposed to OHWI / 1D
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
        printf("Loaded %u FP16 weights from %s\n", n, path);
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
    uint32_t c_i0 = 0, c_i1 = 0, c_pad_same = 0, c_b0 = 0, c_b1 = 0, c_f16_one = 0, c_neg1 = 0;
    std::vector<std::vector<uint16_t>> f16_pool;
    std::vector<std::vector<int32_t>>  i32_pool;

    GraphBuilder() {
        CHECK(NeuronModel_create(&m));
        c_i0       = add_i32_scalar(0);
        c_i1       = add_i32_scalar(1);
        c_pad_same = add_i32_scalar(1); // NEURON_PADDING_SAME
        c_neg1     = add_i32_scalar(-1);
        c_b0       = add_bool_scalar(0);
        c_b1       = add_bool_scalar(1);
        c_f16_one  = add_f16_scalar(1.0f);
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
        // Copy into pool so pointer stays valid until NeuronModel_free (Neuron does not copy >128B buffers)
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

    uint32_t op_rmsnorm(uint32_t x, uint32_t H, uint32_t W, uint32_t C, const WeightEntry& gamma) {
        // Exact overflow-proof FP16 RMSNorm:
        //   u = x * (1 / sqrt(C))
        //   mean_x2 = REDUCE_SUM(u * u, axis=3, keep_dims=true)  == mean(x^2)!
        // Prevents MDLA FP16 sum(x^2) overflow by C* (1152x headroom!) while keeping mean(x^2) unscaled!
        std::vector<uint32_t> xd = {1, H, W, C};
        std::vector<uint32_t> md = {1, H, W, 1};
        uint32_t inv_sc = add_const_f16_scalar_tensor(1.0f / sqrtf((float)C));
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
        uint32_t g      = add_const_f16({1, 1, 1, C}, gamma.data.data(), C);
        return op_mul(nx, g, xd);
    }

    uint32_t op_conv2d(uint32_t x, uint32_t H, uint32_t W, uint32_t Cin, uint32_t Cout,
                       const WeightEntry& wt, const WeightEntry& bias, float bias_scale = 1.0f) {
        uint32_t wid = add_const_f16(wt.shape, wt.data.data(), wt.data.size());
        uint32_t bid = 0;
        if (bias_scale == 1.0f) {
            bid = add_const_f16({Cout}, bias.data.data(), Cout);
        } else {
            std::vector<uint16_t> bs(Cout);
            for (uint32_t i = 0; i < Cout; ++i) {
                uint16_t h = bias.data[i];
                uint32_t s = (h & 0x8000) << 16;
                uint32_t e = (h >> 10) & 0x1F;
                uint32_t f = h & 0x3FF;
                float fv = 0.0f;
                if (e == 0) { fv = ldexpf((float)f, -24) * (s ? -1.0f : 1.0f); }
                else if (e < 31) { uint32_t u = s | ((e - 15 + 127) << 23) | (f << 13); memcpy(&fv, &u, 4); }
                bs[i] = f32_to_f16(fv * bias_scale);
            }
            bid = add_const_f16({Cout}, bs.data(), Cout);
        }
        uint32_t o   = add_tensor_f16({1, H, W, Cout});
        uint32_t in[7] = {x, wid, bid, c_pad_same, c_i1, c_i1, c_i0};
        uint32_t out[1] = {o};
        CHECK(NeuronModel_addOperation(m, NEURON_CONV_2D, 7, in, 1, out));
        return o;
    }

    uint32_t op_resize_nearest(uint32_t x, uint32_t outH, uint32_t outW, uint32_t C) {
        uint32_t ow = add_i32_scalar((int32_t)outW);
        uint32_t oh = add_i32_scalar((int32_t)outH);
        uint32_t o  = add_tensor_f16({1, outH, outW, C});
        uint32_t in[4] = {x, ow, oh, c_b0}, out[1] = {o};
        CHECK(NeuronModel_addOperation(m, NEURON_RESIZE_NEAREST_NEIGHBOR, 4, in, 1, out));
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

    uint32_t op_transpose(uint32_t x, const std::vector<int32_t>& perm, const std::vector<uint32_t>& out_dims) {
        uint32_t p = add_const_i32_vec(perm);
        uint32_t o = add_tensor_f16(out_dims);
        uint32_t in[2] = {x, p}, out[1] = {o};
        CHECK(NeuronModel_addOperation(m, NEURON_TRANSPOSE, 2, in, 1, out));
        return o;
    }

    uint32_t op_slice(uint32_t x, const std::vector<int32_t>& begin, const std::vector<int32_t>& size,
                      const std::vector<uint32_t>& out_dims) {
        uint32_t bg = add_const_i32_vec(begin);
        uint32_t sz = add_const_i32_vec(size);
        uint32_t o  = add_tensor_f16(out_dims);
        uint32_t in[3] = {x, bg, sz}, out[1] = {o};
        CHECK(NeuronModel_addOperation(m, NEURON_SLICE, 3, in, 1, out));
        return o;
    }

    uint32_t op_resblock(uint32_t x, uint32_t H, uint32_t W, uint32_t Cin, uint32_t Cout,
                         const std::string& pfx, const WeightBank& wb, float stream_scale = 1.0f) {
        uint32_t h = x;
        if (Cin != Cout) {
            h = op_conv2d(x, H, W, Cin, Cout, wb.get(pfx + ".shortcut.weight"), wb.get(pfx + ".shortcut.bias"), stream_scale);
        }
        uint32_t y = op_rmsnorm(x, H, W, Cin, wb.get(pfx + ".residual.0.gamma"));
        y = op_silu(y, {1, H, W, Cin});
        y = op_conv2d(y, H, W, Cin, Cout, wb.get(pfx + ".residual.2.weight"), wb.get(pfx + ".residual.2.bias"));
        y = op_rmsnorm(y, H, W, Cout, wb.get(pfx + ".residual.3.gamma"));
        y = op_silu(y, {1, H, W, Cout});
        y = op_conv2d(y, H, W, Cout, Cout, wb.get(pfx + ".residual.6.weight"), wb.get(pfx + ".residual.6.bias"));
        if (stream_scale != 1.0f) {
            uint32_t sc = add_const_f16_scalar_tensor(stream_scale);
            y = op_mul(y, sc, {1, H, W, Cout});
        }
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
            uint32_t ax = add_i32_scalar(2);
            uint32_t ns = add_i32_scalar(3);
            uint32_t in[3] = {qkv3, ax, ns};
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

    uint32_t op_dupup3d(uint32_t x, uint32_t H, uint32_t W, uint32_t Cin, uint32_t Cout, int ft) {
        if (Cin == Cout && ft == 2) {
            // Bit-exact: pure ResizeNearest 2x
            return op_resize_nearest(x, 2 * H, 2 * W, Cout);
        } else if (Cin == 2 * Cout && ft == 2) {
            // Bit-exact: odd channels (1, 3, ..., Cin-1) then ResizeNearest 2x
            uint32_t r1 = op_reshape(x, {1, H * W, Cout, 2});
            uint32_t sl = op_slice(r1, {0, 0, 0, 1}, {1, (int32_t)(H * W), (int32_t)Cout, 1}, {1, H * W, Cout, 1});
            uint32_t r2 = op_reshape(sl, {1, H, W, Cout});
            return op_resize_nearest(r2, 2 * H, 2 * W, Cout);
        } else if (Cin == 2 * Cout && ft == 1) {
            // Bit-exact: ResizeNearest(W->2W) -> reshape(H, 2W, Cout, 2) -> transpose(0,3,1,2) -> reshape(1, 2H, 2W, Cout)
            uint32_t rw = op_resize_nearest(x, H, 2 * W, Cin);
            uint32_t r1 = op_reshape(rw, {H, 2 * W, Cout, 2});
            uint32_t tp = op_transpose(r1, {0, 3, 1, 2}, {H, 2, 2 * W, Cout});
            return op_reshape(tp, {1, 2 * H, 2 * W, Cout});
        }
        fprintf(stderr, "Unsupported DupUp3D (%u->%u, ft=%d)\n", Cin, Cout, ft);
        exit(1);
    }

    void compile_to_dla(uint32_t in_id, uint32_t out_id, const char* out_path) {
        uint32_t mi[1] = {in_id}, mo[1] = {out_id};
        CHECK(NeuronModel_identifyInputsAndOutputs(m, 1, mi, 1, mo));
        CHECK(NeuronModel_finish(m));
        const char* opts = "--arch=mdla5.5 --l1-size-kb=7168 --num-mdla=4 --mdla-multicore-barrier=0 --mdla-not-preemptable-scenario --opt=3 --opt-bw";
        NeuronCompilation* c = nullptr;
        CHECK(NeuronCompilation_createV2(m, COMPILATION_TYPE_NORMAL, opts, &c));
        CHECK(NeuronCompilation_setPreference(c, NEURON_PREFER_SUSTAINED_SPEED));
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
        fprintf(stderr, "Usage: %s <weights.bin> <stage: s0a|s0b|s1|s2|s3|s4> <out.dla>\n", argv[0]);
        return 1;
    }
    WeightBank wb;
    wb.load(argv[1]);
    std::string stage = argv[2];
    const char* out_path = argv[3];

    GraphBuilder gb;
    uint32_t x = 0, y = 0;
    if (stage == "s0a") {
        // [1, 32, 32, 64] -> conv2 -> conv1 -> mid.0 -> mid.1 (attn) -> mid.2 -> [1, 32, 32, 1152]
        x = gb.add_tensor_f16({1, 32, 32, 64});
        y = gb.op_conv2d(x, 32, 32, 64, 64, wb.get("conv2.weight"), wb.get("conv2.bias"));
        y = gb.op_conv2d(y, 32, 32, 64, 1152, wb.get("decoder.conv1.weight"), wb.get("decoder.conv1.bias"));
        y = gb.op_resblock(y, 32, 32, 1152, 1152, "decoder.middle.0", wb);
        y = gb.op_attention(y, 32, 32, 1152, "decoder.middle.1", wb);
        y = gb.op_resblock(y, 32, 32, 1152, 1152, "decoder.middle.2", wb);
    } else if (stage == "s0b") {
        // upsamples.0: [1, 32, 32, 1152] (S=1) -> [1, 64, 64, 1152] (S=1/4)
        const float S_cur = 1.0f, S_nxt = 0.25f, ratio = S_nxt / S_cur;
        x = gb.add_tensor_f16({1, 32, 32, 1152});
        y = gb.op_resblock(x, 32, 32, 1152, 1152, "decoder.upsamples.0.upsamples.0", wb, S_cur);
        y = gb.op_resblock(y, 32, 32, 1152, 1152, "decoder.upsamples.0.upsamples.1", wb, S_cur);
        y = gb.op_resblock(y, 32, 32, 1152, 1152, "decoder.upsamples.0.upsamples.2", wb, S_cur);
        y = gb.op_resize_nearest(y, 64, 64, 1152);
        y = gb.op_conv2d(y, 64, 64, 1152, 1152, wb.get("decoder.upsamples.0.upsamples.3.resample.1.weight"),
                         wb.get("decoder.upsamples.0.upsamples.3.resample.1.bias"), S_cur);
        uint32_t rsc = gb.add_const_f16_scalar_tensor(ratio);
        y = gb.op_mul(y, rsc, {1, 64, 64, 1152});
        uint32_t sc = gb.op_dupup3d(x, 32, 32, 1152, 1152, 2);
        sc = gb.op_mul(sc, rsc, {1, 64, 64, 1152});
        y = gb.op_add(y, sc, {1, 64, 64, 1152});
    } else if (stage == "s1") {
        // upsamples.1: [1, 64, 64, 1152] (S=1/4) -> [1, 128, 128, 1152] (S=1/16)
        const float S_cur = 0.25f, S_nxt = 1.0f / 16.0f, ratio = S_nxt / S_cur;
        x = gb.add_tensor_f16({1, 64, 64, 1152});
        y = gb.op_resblock(x, 64, 64, 1152, 1152, "decoder.upsamples.1.upsamples.0", wb, S_cur);
        y = gb.op_resblock(y, 64, 64, 1152, 1152, "decoder.upsamples.1.upsamples.1", wb, S_cur);
        y = gb.op_resblock(y, 64, 64, 1152, 1152, "decoder.upsamples.1.upsamples.2", wb, S_cur);
        y = gb.op_resize_nearest(y, 128, 128, 1152);
        y = gb.op_conv2d(y, 128, 128, 1152, 1152, wb.get("decoder.upsamples.1.upsamples.3.resample.1.weight"),
                         wb.get("decoder.upsamples.1.upsamples.3.resample.1.bias"), S_cur);
        uint32_t rsc = gb.add_const_f16_scalar_tensor(ratio);
        y = gb.op_mul(y, rsc, {1, 128, 128, 1152});
        uint32_t sc = gb.op_dupup3d(x, 64, 64, 1152, 1152, 2);
        sc = gb.op_mul(sc, rsc, {1, 128, 128, 1152});
        y = gb.op_add(y, sc, {1, 128, 128, 1152});
    } else if (stage == "s2") {
        // upsamples.2: [1, 128, 128, 1152] (S=1/16) -> [1, 256, 256, 576] (S=1/256)
        const float S_cur = 1.0f / 16.0f, S_nxt = 1.0f / 256.0f, ratio = S_nxt / S_cur;
        x = gb.add_tensor_f16({1, 128, 128, 1152});
        y = gb.op_resblock(x, 128, 128, 1152, 576, "decoder.upsamples.2.upsamples.0", wb, S_cur);
        y = gb.op_resblock(y, 128, 128, 576, 576, "decoder.upsamples.2.upsamples.1", wb, S_cur);
        y = gb.op_resblock(y, 128, 128, 576, 576, "decoder.upsamples.2.upsamples.2", wb, S_cur);
        y = gb.op_resize_nearest(y, 256, 256, 576);
        y = gb.op_conv2d(y, 256, 256, 576, 576, wb.get("decoder.upsamples.2.upsamples.3.resample.1.weight"),
                         wb.get("decoder.upsamples.2.upsamples.3.resample.1.bias"), S_cur);
        uint32_t rsc = gb.add_const_f16_scalar_tensor(ratio);
        y = gb.op_mul(y, rsc, {1, 256, 256, 576});
        uint32_t sc = gb.op_dupup3d(x, 128, 128, 1152, 576, 2);
        sc = gb.op_mul(sc, rsc, {1, 256, 256, 576});
        y = gb.op_add(y, sc, {1, 256, 256, 576});
    } else if (stage == "s3") {
        // upsamples.3: [1, 256, 256, 576] (S=1/256) -> [1, 512, 512, 288] (S=1/2048)
        const float S_cur = 1.0f / 256.0f, S_nxt = 1.0f / 2048.0f, ratio = S_nxt / S_cur;
        x = gb.add_tensor_f16({1, 256, 256, 576});
        y = gb.op_resblock(x, 256, 256, 576, 288, "decoder.upsamples.3.upsamples.0", wb, S_cur);
        y = gb.op_resblock(y, 256, 256, 288, 288, "decoder.upsamples.3.upsamples.1", wb, S_cur);
        y = gb.op_resblock(y, 256, 256, 288, 288, "decoder.upsamples.3.upsamples.2", wb, S_cur);
        y = gb.op_resize_nearest(y, 512, 512, 288);
        y = gb.op_conv2d(y, 512, 512, 288, 288, wb.get("decoder.upsamples.3.upsamples.3.resample.1.weight"),
                         wb.get("decoder.upsamples.3.upsamples.3.resample.1.bias"), S_cur);
        uint32_t rsc = gb.add_const_f16_scalar_tensor(ratio);
        y = gb.op_mul(y, rsc, {1, 512, 512, 288});
        uint32_t sc = gb.op_dupup3d(x, 256, 256, 576, 288, 1);
        sc = gb.op_mul(sc, rsc, {1, 512, 512, 288});
        y = gb.op_add(y, sc, {1, 512, 512, 288});
    } else if (stage == "s4") {
        // upsamples.4 + head: [1, 512, 512, 288] (S=1/2048) -> head RMSNorm auto-cancels S -> [1, 512, 512, 4] (unscaled!)
        const float S_cur = 1.0f / 2048.0f;
        x = gb.add_tensor_f16({1, 512, 512, 288});
        y = gb.op_resblock(x, 512, 512, 288, 144, "decoder.upsamples.4.upsamples.0", wb, S_cur);
        y = gb.op_resblock(y, 512, 512, 144, 144, "decoder.upsamples.4.upsamples.1", wb, S_cur);
        y = gb.op_resblock(y, 512, 512, 144, 144, "decoder.upsamples.4.upsamples.2", wb, S_cur);
        y = gb.op_rmsnorm(y, 512, 512, 144, wb.get("decoder.head.0.gamma"));
        y = gb.op_silu(y, {1, 512, 512, 144});
        y = gb.op_conv2d(y, 512, 512, 144, 4, wb.get("decoder.head.2.weight"), wb.get("decoder.head.2.bias"));
    } else {
        fprintf(stderr, "Unknown stage %s\n", stage.c_str());
        return 1;
    }

    gb.compile_to_dla(x, y, out_path);
    return 0;
}

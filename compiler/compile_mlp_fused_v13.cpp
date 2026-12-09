#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include "neuron/api/NeuronAdapter.h"

#define CHECK(expr) do { \
    int _err = (expr); \
    if (_err != NEURON_NO_ERROR) { \
        fprintf(stderr, "ERROR %d at %s:%d: %s\n", _err, __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

// MediaTek Dimensity 9400 (MT6991 / MDLA 5.5) v13 Fused Quad-Core SwiGLU MLP Compiler:
// Supports:
//   - w_bits=8, mid_bits=16: 8A8W gu + 16A8W down (anchor ultra precision, 62.8ms/L)
//   - w_bits=8, mid_bits=8 : 8A8W-ALL (100% INT8 weights, 51.4ms/L w/ AHWB, cos=0.998+)
//   - w_bits=4, mid_bits=8 : 8A4W-ALL (INT4 weights + INT8 down, 34.7ms/L w/ AHWB, 72.6MB/L!)
// Usage: compile_mlp_fused_v13 <out.dla> <S> <H> <M_sub> <wg> <sg> <s_gate> <wu> <su> <s_up> <wd> <sd> <s_down> <w_bits=8|4> <mid_bits=16|8> <mid_scale>
int main(int argc, char** argv) {
    if (argc < 17) {
        fprintf(stderr, "Usage: %s <out.dla> <S> <H> <M> <wg> <sg> <s_gate> <wu> <su> <s_up> <wd> <sd> <s_down> <w_bits> <mid_bits> <mid_scale>\n", argv[0]);
        return 1;
    }
    const char* out_path = argv[1];
    uint32_t S = (uint32_t)atoi(argv[2]), H = (uint32_t)atoi(argv[3]), M = (uint32_t)atoi(argv[4]);
    const char* wg_p = argv[5]; const char* sg_p = argv[6]; float s_gate = (float)atof(argv[7]);
    const char* wu_p = argv[8]; const char* su_p = argv[9]; float s_up   = (float)atof(argv[10]);
    const char* wd_p = argv[11]; const char* sd_p = argv[12]; float s_down = (float)atof(argv[13]);
    int w_bits = atoi(argv[14]);
    int mid_bits = atoi(argv[15]);
    float mid_scale = (float)atof(argv[16]);

    auto read_i8 = [](const char* p, size_t n) {
        std::vector<int8_t> v(n); FILE* f = fopen(p, "rb");
        if (!f || fread(v.data(), 1, n, f) != n) { fprintf(stderr, "read %s failed\n", p); exit(1); }
        fclose(f); return v;
    };
    auto read_f32 = [](const char* p, size_t n) {
        std::vector<float> v(n); FILE* f = fopen(p, "rb");
        if (!f || fread(v.data(), 4, n, f) != n) { fprintf(stderr, "read %s failed\n", p); exit(1); }
        fclose(f); return v;
    };

    auto wg = read_i8(wg_p, (size_t)M * H); auto sg = read_f32(sg_p, M);
    auto wu = read_i8(wu_p, (size_t)M * H); auto su = read_f32(su_p, M);
    auto wd = read_i8(wd_p, (size_t)H * M); auto sd = read_f32(sd_p, H);

    NeuronModel* m = nullptr;
    CHECK(NeuronModel_create(&m));

    uint32_t dx[2] = {S, H}, da[2] = {S, 1}, dm[2] = {S, M}, dy[2] = {S, H};
    uint32_t dw_gu[2] = {M, H}, db_gu[1] = {M};
    uint32_t dw_dn[2] = {H, M}, db_dn[1] = {H};
    int32_t wtype = (w_bits == 8) ? NEURON_TENSOR_QUANT8_SYMM_PER_CHANNEL : NEURON_EXT_TENSOR_QUANT4_SYMM_PER_CHANNEL;
    int32_t mtype = (mid_bits == 8) ? NEURON_TENSOR_QUANT8_ASYMM_SIGNED : NEURON_TENSOR_QUANT16_SYMM;
    float   mscale = (mid_bits == 8) ? mid_scale : (1.0f / 256.0f);

    auto add_op = [&](const NeuronOperandType& t) { CHECK(NeuronModel_addOperand(m, &t)); };
    add_op({NEURON_TENSOR_QUANT8_ASYMM_SIGNED, 2, dx, 1.0f/127.0f, 0}); // 0: x_i8
    add_op({NEURON_TENSOR_FLOAT16,             2, da, 0.0f, 0});        // 1: alpha_f16
    add_op({wtype,                             2, dw_gu, 0.0f, 0});     // 2: W_gate
    add_op({NEURON_TENSOR_INT32,               1, db_gu, 0.0f, 0});     // 3: b_gate
    add_op({wtype,                             2, dw_gu, 0.0f, 0});     // 4: W_up
    add_op({NEURON_TENSOR_INT32,               1, db_gu, 0.0f, 0});     // 5: b_up
    add_op({wtype,                             2, dw_dn, 0.0f, 0});     // 6: W_down
    add_op({NEURON_TENSOR_INT32,               1, db_dn, 0.0f, 0});     // 7: b_down
    add_op({NEURON_INT32,                      0, nullptr, 0.0f, 0});   // 8: fuse=0
    add_op({NEURON_TENSOR_QUANT16_SYMM,        2, dm, s_gate, 0});      // 9: gate_i16
    add_op({NEURON_TENSOR_QUANT16_SYMM,        2, dm, s_up, 0});        // 10: up_i16
    add_op({NEURON_TENSOR_FLOAT16,             2, dm, 0.0f, 0});        // 11: gate_f16
    add_op({NEURON_TENSOR_FLOAT16,             2, dm, 0.0f, 0});        // 12: gate_real
    add_op({NEURON_TENSOR_FLOAT16,             2, dm, 0.0f, 0});        // 13: sig_f16
    add_op({NEURON_TENSOR_FLOAT16,             2, dm, 0.0f, 0});        // 14: silu_norm_f16
    add_op({NEURON_TENSOR_FLOAT16,             2, dm, 0.0f, 0});        // 15: up_f16
    add_op({NEURON_TENSOR_FLOAT16,             2, dm, 0.0f, 0});        // 16: mid_norm_f16
    add_op({mtype,                             2, dm, mscale, 0});      // 17: mid_q (8-bit or 16-bit)
    add_op({NEURON_TENSOR_QUANT16_SYMM,        2, dy, s_down, 0});      // 18: y_i16

    NeuronSymmPerChannelQuantParams qg = {0, M, sg.data()};
    NeuronSymmPerChannelQuantParams qu = {0, M, su.data()};
    NeuronSymmPerChannelQuantParams qd = {0, H, sd.data()};
    CHECK(NeuronModel_setOperandSymmPerChannelQuantParams(m, 2, &qg));
    CHECK(NeuronModel_setOperandSymmPerChannelQuantParams(m, 4, &qu));
    CHECK(NeuronModel_setOperandSymmPerChannelQuantParams(m, 6, &qd));

    CHECK(NeuronModel_setOperandValue(m, 2, wg.data(), wg.size()));
    CHECK(NeuronModel_setOperandValue(m, 4, wu.data(), wu.size()));
    CHECK(NeuronModel_setOperandValue(m, 6, wd.data(), wd.size()));
    std::vector<int32_t> bm(M, 0), bh(H, 0);
    CHECK(NeuronModel_setOperandValue(m, 3, bm.data(), (size_t)M * 4));
    CHECK(NeuronModel_setOperandValue(m, 5, bm.data(), (size_t)M * 4));
    CHECK(NeuronModel_setOperandValue(m, 7, bh.data(), (size_t)H * 4));
    int32_t fuse = 0;
    CHECK(NeuronModel_setOperandValue(m, 8, &fuse, 4));

    uint32_t i_fcg[4] = {0, 2, 3, 8}, o_fcg[1] = {9};
    CHECK(NeuronModel_addOperation(m, NEURON_FULLY_CONNECTED, 4, i_fcg, 1, o_fcg));
    uint32_t i_fcu[4] = {0, 4, 5, 8}, o_fcu[1] = {10};
    CHECK(NeuronModel_addOperation(m, NEURON_FULLY_CONNECTED, 4, i_fcu, 1, o_fcu));
    uint32_t i_dqg[1] = {9},  o_dqg[1] = {11};
    CHECK(NeuronModel_addOperation(m, NEURON_DEQUANTIZE, 1, i_dqg, 1, o_dqg));
    uint32_t i_mul1[3] = {11, 1, 8}, o_mul1[1] = {12};
    CHECK(NeuronModel_addOperation(m, NEURON_MUL, 3, i_mul1, 1, o_mul1));
    uint32_t i_sig[1] = {12}, o_sig[1] = {13};
    CHECK(NeuronModel_addOperation(m, NEURON_LOGISTIC, 1, i_sig, 1, o_sig));
    uint32_t i_mul2[3] = {11, 13, 8}, o_mul2[1] = {14};
    CHECK(NeuronModel_addOperation(m, NEURON_MUL, 3, i_mul2, 1, o_mul2));
    uint32_t i_dqu[1] = {10}, o_dqu[1] = {15};
    CHECK(NeuronModel_addOperation(m, NEURON_DEQUANTIZE, 1, i_dqu, 1, o_dqu));
    uint32_t i_mul3[3] = {14, 15, 8}, o_mul3[1] = {16};
    CHECK(NeuronModel_addOperation(m, NEURON_MUL, 3, i_mul3, 1, o_mul3));
    uint32_t i_qm[1]  = {16}, o_qm[1]  = {17};
    CHECK(NeuronModel_addOperation(m, NEURON_QUANTIZE, 1, i_qm, 1, o_qm));
    uint32_t i_fcd[4] = {17, 6, 7, 8}, o_fcd[1] = {18};
    CHECK(NeuronModel_addOperation(m, NEURON_FULLY_CONNECTED, 4, i_fcd, 1, o_fcd));

    uint32_t mi[2] = {0, 1}, mo[1] = {18};
    CHECK(NeuronModel_identifyInputsAndOutputs(m, 2, mi, 1, mo));
    CHECK(NeuronModel_finish(m));

    const char* opts = "--arch=mdla5.5 --l1-size-kb=1792 --num-mdla=1 --opt=3 --opt-aggressive --opt-bw --enable-cbfc --mdla-not-preemptable-scenario";
    NeuronCompilation* comp = nullptr;
    CHECK(NeuronCompilation_createV2(m, COMPILATION_TYPE_NORMAL, opts, &comp));
    CHECK(NeuronCompilation_setPreference(comp, NEURON_PREFER_TURBO_BOOST));
    CHECK(NeuronCompilation_setPriority(comp, NEURON_PRIORITY_HIGH));
    CHECK(NeuronCompilation_finish(comp));

    size_t sz = 0; CHECK(NeuronCompilation_getCompiledNetworkSize(comp, &sz));
    void* buf = malloc(sz); CHECK(NeuronCompilation_storeCompiledNetwork(comp, buf, sz));
    FILE* fout = fopen(out_path, "wb");
    if (!fout || fwrite(buf, 1, sz, fout) != sz) { fprintf(stderr, "write dla failed\n"); return 1; }
    fclose(fout);
    free(buf); NeuronCompilation_free(comp); NeuronModel_free(m);
    return 0;
}

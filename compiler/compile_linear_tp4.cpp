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

// MediaTek Dimensity 9400 (MT6991 / MDLA 5.5) v8 Quad-Core Tensor-Parallel Linear Compiler:
//   Compiles a single 1/4-sharded FC op with --num-mdla=1 + NEURON_PREFER_TURBO_BOOST + NEURON_PRIORITY_HIGH
//   so 4 GGML threads execute all 4 shards simultaneously across MDLA 5.5 Cores 0, 1, 2, 3!
// Usage: compile_linear_tp4 <out.dla> <S> <Cin> <Cout> <wq_i8.bin> <wscales_f32.bin> <s_out_f32> [bits=8|4]
int main(int argc, char** argv) {
    if (argc < 8) {
        fprintf(stderr, "Usage: %s <out.dla> <S> <Cin> <Cout> <wq_i8.bin> <wscales_f32.bin> <s_out> [bits=8|4]\n", argv[0]);
        return 1;
    }
    const char* out_path = argv[1];
    uint32_t S    = (uint32_t)atoi(argv[2]);
    uint32_t Cin  = (uint32_t)atoi(argv[3]);
    uint32_t Cout = (uint32_t)atoi(argv[4]);
    const char* wq_path = argv[5];
    const char* sc_path = argv[6];
    float s_out = (float)atof(argv[7]);
    int bits = (argc >= 9) ? atoi(argv[8]) : 8;

    size_t w_count = (size_t)Cout * Cin;
    std::vector<int8_t> wq(w_count);
    std::vector<float> scales(Cout);
    FILE* fw = fopen(wq_path, "rb");
    if (!fw || fread(wq.data(), 1, w_count, fw) != w_count) { fprintf(stderr, "read wq failed\n"); return 1; }
    fclose(fw);
    FILE* fs = fopen(sc_path, "rb");
    if (!fs || fread(scales.data(), sizeof(float), Cout, fs) != Cout) { fprintf(stderr, "read scales failed\n"); return 1; }
    fclose(fs);

    NeuronModel* m = nullptr;
    CHECK(NeuronModel_create(&m));
    uint32_t dx[2] = {S, Cin}, dw[2] = {Cout, Cin}, db[1] = {Cout}, dy[2] = {S, Cout};
    NeuronOperandType tx = { NEURON_TENSOR_QUANT8_ASYMM_SIGNED, 2, dx, 1.0f / 127.0f, 0 };
    NeuronOperandType tw = (bits == 8)
        ? NeuronOperandType{ NEURON_TENSOR_QUANT8_SYMM_PER_CHANNEL,        2, dw, 0.0f, 0 }
        : NeuronOperandType{ NEURON_TENSOR_QUANT4_ASYMM_SIGNED_PER_CHANNEL, 2, dw, 0.0f, 0 };
    NeuronOperandType tb = { NEURON_TENSOR_INT32, 1, db, 0.0f, 0 };
    NeuronOperandType ti = { NEURON_INT32, 0, nullptr, 0.0f, 0 };
    NeuronOperandType ty = { NEURON_TENSOR_QUANT16_SYMM, 2, dy, s_out, 0 };

    CHECK(NeuronModel_addOperand(m, &tx)); // 0
    CHECK(NeuronModel_addOperand(m, &tw)); // 1
    CHECK(NeuronModel_addOperand(m, &tb)); // 2
    CHECK(NeuronModel_addOperand(m, &ti)); // 3
    CHECK(NeuronModel_addOperand(m, &ty)); // 4

    std::vector<int32_t> zps(Cout, 0), bias(Cout, 0);
    if (bits == 8) {
        NeuronSymmPerChannelQuantParams qp = { 0, Cout, scales.data() };
        CHECK(NeuronModel_setOperandSymmPerChannelQuantParams(m, 1, &qp));
    } else {
        NeuronPerChannelQuantParams qp = { 0, Cout, scales.data(), Cout, zps.data() };
        CHECK(NeuronModel_setOperandPerChannelQuantParams(m, 1, &qp));
    }
    CHECK(NeuronModel_setOperandValue(m, 1, wq.data(), wq.size()));
    CHECK(NeuronModel_setOperandValue(m, 2, bias.data(), (size_t)Cout * 4));
    int32_t fuse = 0;
    CHECK(NeuronModel_setOperandValue(m, 3, &fuse, 4));

    uint32_t ins[4] = {0, 1, 2, 3}, outs[1] = {4};
    CHECK(NeuronModel_addOperation(m, NEURON_FULLY_CONNECTED, 4, ins, 1, outs));
    uint32_t mi[1] = {0}, mo[1] = {4};
    CHECK(NeuronModel_identifyInputsAndOutputs(m, 1, mi, 1, mo));
    CHECK(NeuronModel_finish(m));

    const char* opts = "--arch=mdla5.5 --l1-size-kb=7168 --num-mdla=1 --opt=3 --opt-aggressive --mdla-auto-pipeline --mdla-wt-to-l1";
    NeuronCompilation* comp = nullptr;
    CHECK(NeuronCompilation_createV2(m, COMPILATION_TYPE_NORMAL, opts, &comp));
    CHECK(NeuronCompilation_setPreference(comp, NEURON_PREFER_TURBO_BOOST));
    CHECK(NeuronCompilation_setPriority(comp, NEURON_PRIORITY_HIGH));
    CHECK(NeuronCompilation_finish(comp));

    size_t sz = 0;
    CHECK(NeuronCompilation_getCompiledNetworkSize(comp, &sz));
    void* buf = malloc(sz);
    CHECK(NeuronCompilation_storeCompiledNetwork(comp, buf, sz));
    FILE* fout = fopen(out_path, "wb");
    if (!fout || fwrite(buf, 1, sz, fout) != sz) { fprintf(stderr, "write dla failed\n"); return 1; }
    fclose(fout);

    free(buf);
    NeuronCompilation_free(comp);
    NeuronModel_free(m);
    return 0;
}

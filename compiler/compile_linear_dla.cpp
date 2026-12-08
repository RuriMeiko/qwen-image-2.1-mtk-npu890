#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include "neuron/api/NeuronAdapter.h"

#define CHECK(expr) do { \
    int _err = (expr); \
    if (_err != NEURON_NO_ERROR) { \
        fprintf(stderr, "ERROR %d at %s:%d: %s\n", _err, __FILE__, __LINE__, #expr); \
        return 1; \
    } \
} while (0)

// Compile a single pure-linear 1x1 CONV_2D for MediaTek MT6991 (MDLA 5.5):
//   mode = 4 (16A4W_o16): QUANT16_SYMM x QUANT4_ASYMM_SIGNED_PER_CHANNEL -> QUANT16_SYMM
//   mode = 8 (8A8W_o16) : QUANT8_ASYMM_SIGNED x QUANT8_SYMM_PER_CHANNEL -> QUANT16_SYMM (2x faster & BF16-grade!)
// Usage: compile_linear_dla <out.dla> <H> <W> <Cin> <Cout> <wq_i8.bin> <wscales_f32.bin> <s_out_f32> [bits=4|8]
int main(int argc, char** argv) {
    if (argc < 9) {
        fprintf(stderr, "Usage: %s <out.dla> <H> <W> <Cin> <Cout> <wq_i8.bin> <wscales_f32.bin> <s_out> [bits=4|8]\n", argv[0]);
        return 1;
    }
    const char* out_path = argv[1];
    uint32_t H = (uint32_t)atoi(argv[2]);
    uint32_t W = (uint32_t)atoi(argv[3]);
    uint32_t Cin = (uint32_t)atoi(argv[4]);
    uint32_t Cout = (uint32_t)atoi(argv[5]);
    const char* wq_path = argv[6];
    const char* sc_path = argv[7];
    float s_out = (float)atof(argv[8]);
    int bits = (argc >= 10) ? atoi(argv[9]) : 4;
    if (bits != 4 && bits != 8) { fprintf(stderr, "bits must be 4 or 8\n"); return 1; }

    size_t w_count = (size_t)Cout * Cin;
    int8_t* wq = (int8_t*)malloc(w_count);
    float* scales = (float*)malloc((size_t)Cout * sizeof(float));
    int32_t* zps = (int32_t*)calloc(Cout, sizeof(int32_t));
    int32_t* bias = (int32_t*)calloc(Cout, sizeof(int32_t));
    if (!wq || !scales || !zps || !bias) { fprintf(stderr, "OOM\n"); return 1; }

    FILE* fw = fopen(wq_path, "rb");
    if (!fw || fread(wq, 1, w_count, fw) != w_count) { fprintf(stderr, "read wq failed\n"); return 1; }
    fclose(fw);
    FILE* fs = fopen(sc_path, "rb");
    if (!fs || fread(scales, sizeof(float), Cout, fs) != Cout) { fprintf(stderr, "read scales failed\n"); return 1; }
    fclose(fs);

    NeuronModel* model = nullptr;
    CHECK(NeuronModel_create(&model));

    uint32_t x_dims[4] = {1, H, W, Cin};
    uint32_t w_dims[4] = {Cout, 1, 1, Cin};
    uint32_t b_dims[1] = {Cout};
    uint32_t y_dims[4] = {1, H, W, Cout};

    NeuronOperandType tx = (bits == 8)
        ? NeuronOperandType{ NEURON_TENSOR_QUANT8_ASYMM_SIGNED, 4, x_dims, 1.0f / 127.0f, 0 }
        : NeuronOperandType{ NEURON_TENSOR_QUANT16_SYMM,        4, x_dims, 1.0f / 32767.0f, 0 };
    NeuronOperandType tw = (bits == 8)
        ? NeuronOperandType{ NEURON_TENSOR_QUANT8_SYMM_PER_CHANNEL,        4, w_dims, 0.0f, 0 }
        : NeuronOperandType{ NEURON_TENSOR_QUANT4_ASYMM_SIGNED_PER_CHANNEL, 4, w_dims, 0.0f, 0 };
    NeuronOperandType tb = { NEURON_TENSOR_INT32, 1, b_dims, 0.0f, 0 };
    NeuronOperandType ti = { NEURON_INT32, 0, nullptr, 0.0f, 0 };
    NeuronOperandType ty = { NEURON_TENSOR_QUANT16_SYMM, 4, y_dims, s_out, 0 };

    CHECK(NeuronModel_addOperand(model, &tx)); // 0
    CHECK(NeuronModel_addOperand(model, &tw)); // 1
    CHECK(NeuronModel_addOperand(model, &tb)); // 2
    for (int k = 0; k < 7; k++) CHECK(NeuronModel_addOperand(model, &ti)); // 3..9
    CHECK(NeuronModel_addOperand(model, &ty)); // 10

    if (bits == 8) {
        NeuronSymmPerChannelQuantParams qp = { 0, Cout, scales };
        CHECK(NeuronModel_setOperandSymmPerChannelQuantParams(model, 1, &qp));
    } else {
        NeuronPerChannelQuantParams qp = { 0, Cout, scales, Cout, zps };
        CHECK(NeuronModel_setOperandPerChannelQuantParams(model, 1, &qp));
    }
    CHECK(NeuronModel_setOperandValue(model, 1, wq, w_count));
    CHECK(NeuronModel_setOperandValue(model, 2, bias, (size_t)Cout * sizeof(int32_t)));

    int32_t z = 0, o = 1;
    CHECK(NeuronModel_setOperandValue(model, 3, &z, 4));
    CHECK(NeuronModel_setOperandValue(model, 4, &z, 4));
    CHECK(NeuronModel_setOperandValue(model, 5, &z, 4));
    CHECK(NeuronModel_setOperandValue(model, 6, &z, 4));
    CHECK(NeuronModel_setOperandValue(model, 7, &o, 4));
    CHECK(NeuronModel_setOperandValue(model, 8, &o, 4));
    CHECK(NeuronModel_setOperandValue(model, 9, &z, 4));

    uint32_t ins[10] = {0,1,2,3,4,5,6,7,8,9}, outs[1] = {10};
    CHECK(NeuronModel_addOperation(model, NEURON_CONV_2D, 10, ins, 1, outs));
    uint32_t mi[1] = {0}, mo[1] = {10};
    CHECK(NeuronModel_identifyInputsAndOutputs(model, 1, mi, 1, mo));
    CHECK(NeuronModel_finish(model));

    const char* opts = "--arch=mdla5.5 --l1-size-kb=7168 --num-mdla=4 --mdla-multicore-barrier=0 --mdla-not-preemptable-scenario --opt=3 --opt-bw";
    NeuronCompilation* comp = nullptr;
    CHECK(NeuronCompilation_createV2(model, COMPILATION_TYPE_NORMAL, opts, &comp));
    CHECK(NeuronCompilation_setPreference(comp, NEURON_PREFER_SUSTAINED_SPEED));
    CHECK(NeuronCompilation_finish(comp));

    size_t sz = 0;
    CHECK(NeuronCompilation_getCompiledNetworkSize(comp, &sz));
    void* buf = malloc(sz);
    CHECK(NeuronCompilation_storeCompiledNetwork(comp, buf, sz));

    FILE* fout = fopen(out_path, "wb");
    if (!fout || fwrite(buf, 1, sz, fout) != sz) { fprintf(stderr, "write dla failed\n"); return 1; }
    fclose(fout);

    free(buf); free(wq); free(scales); free(zps); free(bias);
    NeuronCompilation_free(comp);
    NeuronModel_free(model);
    return 0;
}

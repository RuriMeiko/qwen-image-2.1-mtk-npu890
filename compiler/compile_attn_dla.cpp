#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include "neuron/api/NeuronAdapter.h"

#define CHECK(expr) do { \
    int _e = (expr); \
    if (_e != NEURON_NO_ERROR) { \
        fprintf(stderr, "NEURON ERR %d at %s:%d: %s\n", _e, __FILE__, __LINE__, #expr); \
        return 1; \
    } \
} while (0)

// Compile Multi-Head Self-Attention (FP16) for MediaTek MT6991 (MDLA 5.5):
//   Inputs : Q [H, S, D] (pre-scaled by 1/sqrt(D)), K [H, S, D], V [H, S, D], Mask [1, S, S]
//   Outputs: O [H, S, D] = Softmax(Q @ K^T + Mask) @ V
// Usage: compile_attn_dla <H> <S> <D> <out.dla>
int main(int argc, char** argv) {
    uint32_t H = argc > 1 ? (uint32_t)atoi(argv[1]) : 32;
    uint32_t S = argc > 2 ? (uint32_t)atoi(argv[2]) : 1152;
    uint32_t D = argc > 3 ? (uint32_t)atoi(argv[3]) : 128;
    const char* out_path = argc > 4 ? argv[4] : "attn_1152.dla";

    NeuronModel* m = nullptr;
    CHECK(NeuronModel_create(&m));

    uint32_t qkv_d[3] = {H, S, D};
    uint32_t sc_d[3]  = {H, S, S};
    uint32_t mk_d[3]  = {1, S, S};

    NeuronOperandType t_qkv = { NEURON_TENSOR_FLOAT16, 3, qkv_d, 0.0f, 0 };
    NeuronOperandType t_sc  = { NEURON_TENSOR_FLOAT16, 3, sc_d,  0.0f, 0 };
    NeuronOperandType t_mk  = { NEURON_TENSOR_FLOAT16, 3, mk_d,  0.0f, 0 };
    NeuronOperandType t_b   = { NEURON_BOOL, 0, nullptr, 0.0f, 0 };
    NeuronOperandType t_i   = { NEURON_INT32, 0, nullptr, 0.0f, 0 };
    NeuronOperandType t_f16 = { NEURON_FLOAT16, 0, nullptr, 0.0f, 0 };

    CHECK(NeuronModel_addOperand(m, &t_qkv)); // 0: Q (pre-scaled)
    CHECK(NeuronModel_addOperand(m, &t_qkv)); // 1: K
    CHECK(NeuronModel_addOperand(m, &t_qkv)); // 2: V
    CHECK(NeuronModel_addOperand(m, &t_mk));  // 3: Mask [1, S, S]
    CHECK(NeuronModel_addOperand(m, &t_b));   // 4: false
    CHECK(NeuronModel_addOperand(m, &t_b));   // 5: true
    CHECK(NeuronModel_addOperand(m, &t_sc));  // 6: scores = Q @ K^T
    CHECK(NeuronModel_addOperand(m, &t_i));   // 7: fuse = NONE (0)
    CHECK(NeuronModel_addOperand(m, &t_sc));  // 8: masked = scores + Mask
    CHECK(NeuronModel_addOperand(m, &t_f16)); // 9: beta = 1.0 (MUST be FP16 for FP16 Softmax!)
    CHECK(NeuronModel_addOperand(m, &t_i));   // 10: axis = -1
    CHECK(NeuronModel_addOperand(m, &t_sc));  // 11: probs = Softmax(masked)
    CHECK(NeuronModel_addOperand(m, &t_qkv)); // 12: out = probs @ V

    uint8_t bf = 0, bt = 1;
    int32_t i0 = 0, ia = -1;
    uint16_t beta_f16 = 0x3C00; // 1.0 in IEEE-754 half precision
    CHECK(NeuronModel_setOperandValue(m, 4, &bf, 1));
    CHECK(NeuronModel_setOperandValue(m, 5, &bt, 1));
    CHECK(NeuronModel_setOperandValue(m, 7, &i0, 4));
    CHECK(NeuronModel_setOperandValue(m, 9, &beta_f16, 2));
    CHECK(NeuronModel_setOperandValue(m, 10, &ia, 4));

    uint32_t bmm1_in[4] = {0, 1, 4, 5}, bmm1_out[1] = {6};
    CHECK(NeuronModel_addOperation(m, NEURON_BATCH_MATMUL, 4, bmm1_in, 1, bmm1_out));

    uint32_t add_in[3] = {6, 3, 7}, add_out[1] = {8};
    CHECK(NeuronModel_addOperation(m, NEURON_ADD, 3, add_in, 1, add_out));

    uint32_t sm_in[3] = {8, 9, 10}, sm_out[1] = {11};
    CHECK(NeuronModel_addOperation(m, NEURON_SOFTMAX, 3, sm_in, 1, sm_out));

    uint32_t bmm2_in[4] = {11, 2, 4, 4}, bmm2_out[1] = {12};
    CHECK(NeuronModel_addOperation(m, NEURON_BATCH_MATMUL, 4, bmm2_in, 1, bmm2_out));

    uint32_t mi[4] = {0, 1, 2, 3}, mo[1] = {12};
    CHECK(NeuronModel_identifyInputsAndOutputs(m, 4, mi, 1, mo));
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
    if (!f || fwrite(buf, 1, sz, f) != sz) { fprintf(stderr, "write %s failed\n", out_path); return 1; }
    fclose(f);

    printf("Compiled %s: %zu bytes (H=%u, S=%u, D=%u)\n", out_path, sz, H, S, D);
    free(buf);
    NeuronCompilation_free(c);
    NeuronModel_free(m);
    return 0;
}

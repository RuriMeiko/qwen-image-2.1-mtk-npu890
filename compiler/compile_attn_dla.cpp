#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include "neuron/api/NeuronAdapter.h"
#define CHECK(e) do{int _e=(e);if(_e!=NEURON_NO_ERROR){fprintf(stderr,"ERR %d @%d\n",_e,__LINE__);return 1;}}while(0)
int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "Usage: %s <H> <Sq> <Sk> <D> <out.dla> [num_mdla=1]\n", argv[0]); return 1; }
    uint32_t H=atoi(argv[1]), Sq=atoi(argv[2]), Sk=atoi(argv[3]), D=atoi(argv[4]);
    const char* out = argv[5];
    int ncores = (argc >= 7) ? atoi(argv[6]) : 1;
    char opts[256];
    snprintf(opts, sizeof(opts),
        "--arch=mdla5.5 --l1-size-kb=7168 --num-mdla=%d --opt=3 --opt-aggressive --mdla-auto-pipeline", ncores);
    NeuronModel* m=nullptr; CHECK(NeuronModel_create(&m));
    uint32_t qd[3]={H,Sq,D}, kvd[3]={H,Sk,D}, scd[3]={H,Sq,Sk}, mkd[3]={1,Sq,Sk};
    NeuronOperandType tq={NEURON_TENSOR_FLOAT16,3,qd,0,0}, tkv={NEURON_TENSOR_FLOAT16,3,kvd,0,0};
    NeuronOperandType tsc={NEURON_TENSOR_FLOAT16,3,scd,0,0}, tmk={NEURON_TENSOR_FLOAT16,3,mkd,0,0};
    NeuronOperandType tb={NEURON_BOOL,0,nullptr,0,0}, ti={NEURON_INT32,0,nullptr,0,0}, tf={NEURON_FLOAT16,0,nullptr,0,0};
    CHECK(NeuronModel_addOperand(m,&tq)); CHECK(NeuronModel_addOperand(m,&tkv));
    CHECK(NeuronModel_addOperand(m,&tkv)); CHECK(NeuronModel_addOperand(m,&tmk));
    CHECK(NeuronModel_addOperand(m,&tb)); CHECK(NeuronModel_addOperand(m,&tb));
    CHECK(NeuronModel_addOperand(m,&tsc)); CHECK(NeuronModel_addOperand(m,&ti));
    CHECK(NeuronModel_addOperand(m,&tsc)); CHECK(NeuronModel_addOperand(m,&tf));
    CHECK(NeuronModel_addOperand(m,&ti)); CHECK(NeuronModel_addOperand(m,&tsc)); CHECK(NeuronModel_addOperand(m,&tq));
    uint8_t bf=0, bt=1; int32_t i0=0, ia=-1; uint16_t b16=0x3C00;
    CHECK(NeuronModel_setOperandValue(m,4,&bf,1)); CHECK(NeuronModel_setOperandValue(m,5,&bt,1));
    CHECK(NeuronModel_setOperandValue(m,7,&i0,4)); CHECK(NeuronModel_setOperandValue(m,9,&b16,2));
    CHECK(NeuronModel_setOperandValue(m,10,&ia,4));
    uint32_t b1i[4]={0,1,4,5}, b1o[1]={6}, ai[3]={6,3,7}, ao[1]={8}, si[3]={8,9,10}, so[1]={11}, b2i[4]={11,2,4,4}, b2o[1]={12};
    CHECK(NeuronModel_addOperation(m,NEURON_BATCH_MATMUL,4,b1i,1,b1o));
    CHECK(NeuronModel_addOperation(m,NEURON_ADD,3,ai,1,ao));
    CHECK(NeuronModel_addOperation(m,NEURON_SOFTMAX,3,si,1,so));
    CHECK(NeuronModel_addOperation(m,NEURON_BATCH_MATMUL,4,b2i,1,b2o));
    uint32_t mi[4]={0,1,2,3}, mo[1]={12};
    CHECK(NeuronModel_identifyInputsAndOutputs(m,4,mi,1,mo)); CHECK(NeuronModel_finish(m));
    NeuronCompilation* c=nullptr;
    CHECK(NeuronCompilation_createV2(m,COMPILATION_TYPE_NORMAL,opts,&c));
    CHECK(NeuronCompilation_setPreference(c,NEURON_PREFER_TURBO_BOOST));
    CHECK(NeuronCompilation_setPriority(c,NEURON_PRIORITY_HIGH));
    CHECK(NeuronCompilation_finish(c));
    size_t sz=0; CHECK(NeuronCompilation_getCompiledNetworkSize(c,&sz));
    void* buf=malloc(sz); CHECK(NeuronCompilation_storeCompiledNetwork(c,buf,sz));
    FILE* f=fopen(out,"wb"); fwrite(buf,1,sz,f); fclose(f); free(buf);
    NeuronCompilation_free(c); NeuronModel_free(m);
    printf("Compiled %s -> %zu bytes (H=%u Sq=%u Sk=%u nc=%d)\n", out, sz, H, Sq, Sk, ncores);
    return 0;
}

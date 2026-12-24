// SPDX-License-Identifier: Apache-2.0
#define COPY_SFA_MTP_C8 1
#include "kernel_operator.h"
#include "copy_sfa_routes.h"
#include "a5_qsfa_mtp/arch35/kv_quant_sparse_flash_attention_kernel_mla.h"
using namespace AscendC;

// 数学流水开始前，将 PAD 行分给不同 AIV 清零。
template<class T>
__aicore__ inline void ZeroPadding(GM_ADDR address, uint32_t first, uint32_t end, uint32_t width) {
    if ASCEND_IS_AIV {
        GlobalTensor<T> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
        for (uint32_t row=first+GetBlockIdx(); row<end; row+=GetBlockNum()*2) {
            auto dst=out[uint64_t(row)*width];
            InitGlobalMemory(dst,width,T(0));
        }
    }
}

template<bool ResidentInput>
__aicore__ inline void RunCopySfa(
    GM_ADDR query, GM_ADDR packed, GM_ADDR prepared, GM_ADDR table, GM_ADDR actualQ,
    GM_ADDR rows, GM_ADDR generation, GM_ADDR ticket, GM_ADDR mirror,
    GM_ADDR packedOut, GM_ADDR mirrorOut, GM_ADDR ticketOut, GM_ADDR attentionOut,
    GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR status, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA_WITH_STRUCT(A5CopySfaMtpC8TilingData,data,tiling);
    TPipe pipe;
    const auto* ctx=reinterpret_cast<__gm__ const copy_sfa::ReplyView*>(data.runtime);
    const uint32_t capacity=data.sfa.baseParams.batchSize;
    const auto* ids=reinterpret_cast<__gm__ const int32_t*>(rows);
    uint32_t active=0;
    while (active<capacity && uint32_t(ids[active])<ctx->batch) ++active;
    bool valid=active<=ctx->batch;
    for (uint32_t b=active;b<capacity;++b) valid=valid && ids[b]==-1;
    const auto* lengths=reinterpret_cast<__gm__ const int32_t*>(actualQ);
    const auto* gens=reinterpret_cast<__gm__ const uint64_t*>(generation);
    const uint32_t globalGroups=(ctx->batch+15)/16;
    const uint32_t firstGroup=active ? ((gens[0]-1)%ctx->period)%globalGroups : 0;
    valid=valid && firstGroup+(active+15)/16<=globalGroups;
    for (uint32_t b=0;b<active;++b)
        valid=valid && lengths[b]==int32_t((b+1)*4);
    for (uint32_t g=0;g<(active+15)/16;++g)
        valid=valid && gens[g]>0 && (gens[g]-1)%ctx->period<ctx->layers*globalGroups &&
            (gens[g]-1)%ctx->period%globalGroups==firstGroup+g && gens[g]==gens[0]+g;
    if (!valid) active=0;
    ZeroPadding<bfloat16_t>(attentionOut,active*4,capacity*4,
        data.sfa.baseParams.nNumOfQInOneGroup*512);
    if (valid) ZeroPadding<int32_t>(status,active,capacity,8);
    if ASCEND_IS_AIV {
        if (active<capacity) { pipe_barrier(PIPE_ALL); pipe.Reset(); }
    }
    if (!valid) {
        if ASCEND_IS_AIV {
            // Single writer: status rows are only 32B apart.
            if (GetBlockIdx()==0) {
                auto* result=reinterpret_cast<__gm__ uint64_t*>(status);
                for (uint32_t b=0;b<capacity;++b) {
                    result[b*4]=0; result[b*4+1]=0x3409;
                    result[b*4+2]=0; result[b*4+3]=0;
                }
                constexpr uint64_t line=64;
                const auto base=reinterpret_cast<uint64_t>(status);
                for (uint64_t p=base&~(line-1);p<base+capacity*32;p+=line)
                    dcci(reinterpret_cast<__gm__ void*>(p),SINGLE_CACHE_LINE);
            }
        }
        return;
    }
    if (!active) return;
    data.sfa.baseParams.batchSize=active;
    data.sfa.baseParams.actualLenDimsQ=active;
    using Cube=typename std::conditional<g_coreType==AIC,
        BaseApi::QSFAMatmulService<bfloat16_t,fp8_e4m3fn_t,float,bfloat16_t,false,true,
            QSFA_LAYOUT::TND,QSFA_LAYOUT::PA_BSND,QSFATemplateMode::SCFA_TEMPLATE_MODE,false,true,ResidentInput>,
        BaseApi::QSFAMatmulServiceDummy<bfloat16_t,fp8_e4m3fn_t,float,bfloat16_t,false,true,
            QSFA_LAYOUT::TND,QSFA_LAYOUT::PA_BSND,QSFATemplateMode::SCFA_TEMPLATE_MODE,false,true,ResidentInput>>::type;
    using Vec=typename std::conditional<g_coreType==AIC,
        BaseApi::QSFAVectorServiceDummy<bfloat16_t,fp8_e4m3fn_t,float,bfloat16_t,false,true,
            QSFA_LAYOUT::TND,QSFA_LAYOUT::PA_BSND,QSFATemplateMode::SCFA_TEMPLATE_MODE,false,true,ResidentInput>,
        BaseApi::QSFAVectorService<bfloat16_t,fp8_e4m3fn_t,float,bfloat16_t,false,true,
            QSFA_LAYOUT::TND,QSFA_LAYOUT::PA_BSND,QSFATemplateMode::SCFA_TEMPLATE_MODE,false,true,ResidentInput>>::type;
    BaseApi::KvQuantSparseFlashAttentionMla<Cube,Vec> op;
    auto user=GetUserWorkspace(workspace);
    op.template BindRemote<ResidentInput>(data.runtime,data.profile,prepared,table,rows,generation,ticket,
        packedOut,mirrorOut,user,status,data.sfa.baseParams.maxBlockNumPerBatch,ticketOut,
        data.sfa.baseParams.nNumOfQInOneGroup,data.sfa.baseParams.sparseBlockCount,data.updateMirror!=0,
        data.mirrorStride);
    op.Init(query,packedOut,packedOut,prepared,nullptr,nullptr,table,actualQ,nullptr,
        attentionOut,user,&data.sfa,&pipe);
    op.Process();
    // 不在主循环内部做全核 barrier：无任务核也必须到达这里。
    op.FinishRemote();
}

extern "C" __global__ __aicore__ void a5_copy_sfa_mtp_c8(
    GM_ADDR query, GM_ADDR packed, GM_ADDR prepared, GM_ADDR table, GM_ADDR actualQ,
    GM_ADDR rows, GM_ADDR generation, GM_ADDR ticket, GM_ADDR mirror,
    GM_ADDR packedOut, GM_ADDR mirrorOut, GM_ADDR ticketOut, GM_ADDR attentionOut,
    GM_ADDR softmaxMax, GM_ADDR softmaxSum, GM_ADDR status, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (TILING_KEY_IS(1)) RunCopySfa<false>(query,packed,prepared,table,actualQ,rows,generation,ticket,mirror,
        packedOut,mirrorOut,ticketOut,attentionOut,softmaxMax,softmaxSum,status,workspace,tiling);
    if (TILING_KEY_IS(2)) RunCopySfa<true>(query,packed,prepared,table,actualQ,rows,generation,ticket,mirror,
        packedOut,mirrorOut,ticketOut,attentionOut,softmaxMax,softmaxSum,status,workspace,tiling);
}

// SPDX-License-Identifier: Apache-2.0
#include "g1_vector.hpp"
extern "C" __global__ __mix__(1,2) void qwen4_g1_split_attention_r1(
 GM_ADDR query,GM_ADDR cache,GM_ADDR groups,GM_ADDR masks,GM_ADDR counts,
 GM_ADDR scores,GM_ADDR probability,GM_ADDR contribution,GM_ADDR partials,
 uint32_t heads,uint32_t numPages,uint32_t splits,uint32_t reserved,
 uint64_t pageStride,uint64_t queryRowStride,uint64_t queryHeadStride,uint64_t control){
 AscendC::SetSyncBaseAddr(control);
 const uint32_t core=g_coreType==AscendC::AIV?AscendC::GetBlockIdx()/2:AscendC::GetBlockIdx();
 if(core>=splits)return;
 auto coreScores=scores+uint64_t(core)*3*16*128*sizeof(float);
 auto coreProbability=probability+uint64_t(core)*3*16*128*sizeof(G1SplitBase::BF16);
 auto coreContribution=contribution+uint64_t(core)*3*16*256*sizeof(float);
 if constexpr(g_coreType==AscendC::AIC){
  G1SplitBase::cube(query,cache,groups,masks,counts,coreScores,coreProbability,coreContribution,pageStride,queryRowStride,queryHeadStride,0,0,heads,0,1,core,splits,numPages);
 }
 if constexpr(g_coreType==AscendC::AIV){
  G1SplitVector::vector_direct(masks,counts,coreScores,coreProbability,coreContribution,partials,1,heads,heads,0,0,0,core,splits,numPages,groups);
 }
}

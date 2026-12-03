// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <cstdint>
#include <tuple>
#include "dcp_sharedkv_mla.h"

namespace {
using at::Tensor;

std::tuple<Tensor, Tensor> dcpSharedkvSfaC8(
    const Tensor& query,
    const Tensor& kvCache,
    const Tensor& blockTable,
    const Tensor& sparseIndices,
    const c10::optional<Tensor>& localTopkLen,
    int64_t uCap,
    int64_t maxKvPos,
    double scaleValue)
{
    TORCH_CHECK(query.dim() == 3 && query.scalar_type() == at::kBFloat16 &&
                    query.size(1) == 96 && query.size(2) == 576,
                "dcp_sharedkv_sfa_c8: query must be [B_dp*T, 96, 576] bf16");
    TORCH_CHECK(kvCache.element_size() == 1 && kvCache.size(-1) == 656,
                "dcp_sharedkv_sfa_c8: kv_cache must be packed 656B C8");
    TORCH_CHECK(blockTable.dim() == 2 && blockTable.scalar_type() == at::kInt,
                "dcp_sharedkv_sfa_c8: block_table must be [B_dp, max_blocks] int32");
    TORCH_CHECK(sparseIndices.scalar_type() == at::kInt && sparseIndices.size(-1) == 2048,
                "dcp_sharedkv_sfa_c8: sparse_indices must have last dim 2048 int32");

    const int64_t bDp = blockTable.size(0);
    const int64_t maxBlocks = blockTable.size(1);
    const int64_t totalQ = query.size(0);
    TORCH_CHECK(bDp > 0 && bDp <= 64 && totalQ > 0 && (totalQ % bDp == 0),
                "dcp_sharedkv_sfa_c8: invalid B_dp or total_q");
    const int64_t tVal = totalQ / bDp;
    TORCH_CHECK(tVal >= 1 && tVal <= 8, "dcp_sharedkv_sfa_c8: T must be in [1, 8]");
    TORCH_CHECK(uCap >= 128 && (uCap % 128 == 0) && uCap <= 2048,
                "dcp_sharedkv_sfa_c8: u_cap must be a multiple of 128 in [128, 2048]");
    const int64_t maxSupportedPos = (bDp > 32) ? 49152 : 65536;
    TORCH_CHECK(maxKvPos > 0 && maxKvPos <= maxSupportedPos,
                "dcp_sharedkv_sfa_c8: max_kv_pos exceeds shard limit (49152 for B_dp>32, 65536 otherwise)");

    c10_npu::NPUGuard guard(query.device());
    Tensor qKeep = query.contiguous();
    Tensor kvKeep = kvCache.contiguous();
    Tensor btKeep = blockTable.contiguous();
    Tensor idxKeep = sparseIndices.contiguous();
    Tensor lenKeep = (localTopkLen.has_value() && localTopkLen->defined())
        ? localTopkLen->contiguous()
        : Tensor();

    auto bf16Opts = qKeep.options().dtype(at::kBFloat16);
    auto f32Opts = qKeep.options().dtype(at::kFloat);
    auto i32Opts = qKeep.options().dtype(at::kInt);
    auto u8Opts = qKeep.options().dtype(at::kByte);

    Tensor kCompact = at::empty({bDp, uCap, 576}, bf16Opts);
    Tensor tokMask = at::empty({bDp, uCap}, u8Opts);
    Tensor ucnt = at::zeros({bDp, 16}, i32Opts);
    Tensor wsCnt = at::empty({bDp, 16, 16}, i32Opts);
    Tensor wsP = at::empty({32, 2, 96, 128}, bf16Opts);
    Tensor out = at::empty({totalQ, 96, 512}, bf16Opts);
    Tensor lse = at::empty({totalQ, 96}, f32Opts);

    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t bU = static_cast<uint32_t>(bDp);
    const uint32_t tU = static_cast<uint32_t>(tVal);
    const uint32_t mbU = static_cast<uint32_t>(maxBlocks);
    const uint32_t uCapU = static_cast<uint32_t>(uCap);
    const uint32_t maxPosU = static_cast<uint32_t>(maxKvPos);
    const float scaleF = static_cast<float>(scaleValue);

    at_npu::native::OpCommand::RunOpApiV2(
        "DcpSharedkvDgd",
        [stream, kvKeep, btKeep, idxKeep, lenKeep, kCompact, tokMask, ucnt, wsCnt,
         bU, tU, mbU, uCapU, maxPosU]() -> int {
            launch_dcp_sharedkv_dgd(
                64U, stream.stream(false),
                kvKeep.data_ptr(),
                btKeep.data_ptr(),
                idxKeep.data_ptr(),
                lenKeep.defined() ? lenKeep.data_ptr() : nullptr,
                kCompact.data_ptr(),
                tokMask.data_ptr(),
                ucnt.data_ptr(),
                wsCnt.data_ptr(),
                bU, tU, 2048U, mbU, uCapU, maxPosU, 0U);
            return 0;
        });

    at_npu::native::OpCommand::RunOpApiV2(
        "DcpSharedkvMaskedFlashMlaLse",
        [stream, qKeep, kCompact, tokMask, ucnt, out, lse, wsP,
         bU, tU, uCapU, scaleF]() -> int {
            launch_dcp_sharedkv_masked_flash_mla_lse(
                32U, stream.stream(false),
                qKeep.data_ptr(),
                kCompact.data_ptr(),
                tokMask.data_ptr(),
                ucnt.data_ptr(),
                out.data_ptr(),
                lse.data_ptr(),
                wsP.data_ptr(),
                bU, tU, uCapU, scaleF);
            return 0;
        });
    return std::make_tuple(out, lse);
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "dcp_sharedkv_sfa_c8("
        "Tensor query, Tensor kv_cache, Tensor block_table, Tensor sparse_indices, "
        "Tensor? local_topk_len, int u_cap, int max_kv_pos, float scale_value) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("dcp_sharedkv_sfa_c8", &dcpSharedkvSfaC8);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("dcp_sharedkv_sfa_c8",
           [](const Tensor& query, const Tensor&, const Tensor&, const Tensor&,
              const c10::optional<Tensor>&, int64_t, int64_t, double) {
               int64_t totalQ = query.size(0);
               return std::make_tuple(
                   at::empty({totalQ, 96, 512}, query.options().dtype(at::kBFloat16)),
                   at::empty({totalQ, 96}, query.options().dtype(at::kFloat)));
           });
}

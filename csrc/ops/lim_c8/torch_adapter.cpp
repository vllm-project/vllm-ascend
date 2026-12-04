// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include "lim_c8.h"

namespace {
using at::Tensor;

void limResidencyC8Simt(
    const Tensor& topkLogical,
    Tensor& hotTags,
    Tensor& lru,
    Tensor& resolvedSlots,
    Tensor& missMask,
    Tensor& missHostRows,
    Tensor& missHotSlots,
    Tensor& missCounts,
    Tensor& unionCounts)
{
    TORCH_CHECK(topkLogical.dim() == 3 && topkLogical.scalar_type() == at::kInt,
                "lim_residency_c8_simt: topk_logical must be [B, T, K] int32");
    const int64_t B = topkLogical.size(0);
    const int64_t T = topkLogical.size(1);
    const int64_t K = topkLogical.size(2);
    const int64_t hotSlots = hotTags.size(1);
    const int64_t maxMiss = missHostRows.size(1);
    TORCH_CHECK(B > 0 && B <= 256 && T * K <= 16384 && hotSlots > 0 && hotSlots <= 8192,
                "lim_residency_c8_simt: invalid geometry");
    TORCH_CHECK(hotTags.scalar_type() == at::kInt && hotTags.is_contiguous() && hotTags.size(0) == B,
                "lim_residency_c8_simt: invalid hot_tags");
    TORCH_CHECK(lru.scalar_type() == at::kShort && lru.is_contiguous() && lru.sizes() == hotTags.sizes(),
                "lim_residency_c8_simt: invalid lru");
    TORCH_CHECK(resolvedSlots.scalar_type() == at::kInt && resolvedSlots.is_contiguous() &&
                    resolvedSlots.sizes() == topkLogical.sizes(),
                "lim_residency_c8_simt: invalid resolved_slots");
    TORCH_CHECK(missMask.scalar_type() == at::kByte && missMask.is_contiguous() &&
                    missMask.sizes() == topkLogical.sizes(),
                "lim_residency_c8_simt: invalid miss_mask");
    TORCH_CHECK(missHostRows.scalar_type() == at::kInt && missHostRows.is_contiguous() &&
                    missHotSlots.scalar_type() == at::kInt && missHotSlots.is_contiguous() &&
                    missCounts.scalar_type() == at::kInt && missCounts.is_contiguous() &&
                    unionCounts.scalar_type() == at::kInt && unionCounts.is_contiguous(),
                "lim_residency_c8_simt: invalid miss outputs");

    c10_npu::NPUGuard guard(topkLogical.device());
    auto stream = c10_npu::getCurrentNPUStream();
    const uint32_t blocks = static_cast<uint32_t>(std::min<int64_t>(64, B));

    Tensor tlKeep = topkLogical.contiguous();
    Tensor htKeep = hotTags;
    Tensor lruKeep = lru;
    Tensor rsKeep = resolvedSlots;
    Tensor mmKeep = missMask;
    Tensor mhrKeep = missHostRows;
    Tensor mhsKeep = missHotSlots;
    Tensor mcKeep = missCounts;
    Tensor ucKeep = unionCounts;

    const uint32_t bu = static_cast<uint32_t>(B);
    const uint32_t tu = static_cast<uint32_t>(T);
    const uint32_t ku = static_cast<uint32_t>(K);
    const uint32_t hu = static_cast<uint32_t>(hotSlots);
    const uint32_t mu = static_cast<uint32_t>(maxMiss);

    at_npu::native::OpCommand::RunOpApiV2(
        "LimResidencyC8Simt",
        [stream, blocks, tlKeep, htKeep, lruKeep, rsKeep, mmKeep, mhrKeep, mhsKeep, mcKeep, ucKeep,
         bu, tu, ku, hu, mu]() -> int {
            launch_lim_residency_c8_simt(
                stream.stream(false), blocks,
                static_cast<uint8_t*>(tlKeep.data_ptr()),
                static_cast<uint8_t*>(htKeep.data_ptr()),
                static_cast<uint8_t*>(lruKeep.data_ptr()),
                static_cast<uint8_t*>(rsKeep.data_ptr()),
                static_cast<uint8_t*>(mmKeep.data_ptr()),
                static_cast<uint8_t*>(mhrKeep.data_ptr()),
                static_cast<uint8_t*>(mhsKeep.data_ptr()),
                static_cast<uint8_t*>(mcKeep.data_ptr()),
                static_cast<uint8_t*>(ucKeep.data_ptr()),
                bu, tu, ku, hu, mu);
            return 0;
        });
}

void ubDirectGatherC8(
    int64_t hostDevicePtr,
    Tensor& dstHbm,
    const Tensor& missHostRows,
    const Tensor& missHotSlots,
    const Tensor& missCounts,
    int64_t hostReqStrideBytes,
    int64_t dstReqStrideBytes,
    int64_t rowBytes)
{
    const int64_t B = missCounts.size(0);
    const int64_t maxMiss = missHostRows.size(1);
    TORCH_CHECK(B > 0 && B <= 64 && rowBytes > 0 && (rowBytes % 16 == 0),
                "ub_direct_gather_c8: invalid geometry");
    TORCH_CHECK(dstHbm.is_contiguous(), "ub_direct_gather_c8: dst_hbm must be contiguous");

    c10_npu::NPUGuard guard(dstHbm.device());
    auto stream = c10_npu::getCurrentNPUStream();
    const uint32_t blocks = 64U;

    Tensor dstKeep = dstHbm;
    Tensor mhrKeep = missHostRows.contiguous();
    Tensor mhsKeep = missHotSlots.contiguous();
    Tensor mcKeep = missCounts.contiguous();

    const uint64_t hp = static_cast<uint64_t>(hostDevicePtr);
    const uint64_t hrs = static_cast<uint64_t>(hostReqStrideBytes);
    const uint64_t drs = static_cast<uint64_t>(dstReqStrideBytes);
    const uint32_t bu = static_cast<uint32_t>(B);
    const uint32_t mu = static_cast<uint32_t>(maxMiss);
    const uint32_t rb = static_cast<uint32_t>(rowBytes);

    at_npu::native::OpCommand::RunOpApiV2(
        "UbDirectGatherC8",
        [stream, blocks, hp, dstKeep, mhrKeep, mhsKeep, mcKeep, bu, mu, hrs, drs, rb]() -> int {
            launch_ub_direct_gather_c8(
                stream.stream(false), blocks, hp,
                static_cast<uint8_t*>(dstKeep.data_ptr()),
                static_cast<uint8_t*>(mhrKeep.data_ptr()),
                static_cast<uint8_t*>(mhsKeep.data_ptr()),
                static_cast<uint8_t*>(mcKeep.data_ptr()),
                bu, mu, hrs, drs, rb);
            return 0;
        });
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "lim_residency_c8_simt("
        "Tensor topk_logical, Tensor(a!) hot_tags, Tensor(b!) lru, Tensor(c!) resolved_slots, "
        "Tensor(d!) miss_mask, Tensor(e!) miss_host_rows, Tensor(f!) miss_hot_slots, "
        "Tensor(g!) miss_counts, Tensor(h!) union_counts) -> ()");
    m.def(
        "ub_direct_gather_c8("
        "int host_device_ptr, Tensor(a!) dst_hbm, Tensor miss_host_rows, Tensor miss_hot_slots, "
        "Tensor miss_counts, int host_req_stride_bytes, int dst_req_stride_bytes, int row_bytes) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("lim_residency_c8_simt", &limResidencyC8Simt);
    m.impl("ub_direct_gather_c8", &ubDirectGatherC8);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("lim_residency_c8_simt",
           [](const Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&, Tensor&) {});
    m.impl("ub_direct_gather_c8",
           [](int64_t, Tensor&, const Tensor&, const Tensor&, const Tensor&, int64_t, int64_t, int64_t) {});
}

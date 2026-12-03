// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_rt.h>
#include "dcp_w4_meta.h"

namespace {
using at::Tensor;

constexpr int64_t kDcpFastMetaSchedCols = 16384;

Tensor aivSearchsorted(const Tensor& sortedSeq, const Tensor& values, bool rightSide)
{
    TORCH_CHECK(sortedSeq.dim() == 1, "aiv_searchsorted: sorted_seq must be 1D");
    TORCH_CHECK(sortedSeq.scalar_type() == values.scalar_type(), "aiv_searchsorted: dtype mismatch");
    TORCH_CHECK(sortedSeq.scalar_type() == at::kInt || sortedSeq.scalar_type() == at::kLong,
                "aiv_searchsorted: int32 or int64 only");

    c10_npu::NPUGuard guard(sortedSeq.device());
    Tensor sKeep = sortedSeq.contiguous();
    Tensor vKeep = values.contiguous();
    Tensor outKeep = at::empty(vKeep.sizes(), vKeep.options().dtype(at::kLong));
    const int64_t numVals = vKeep.numel();
    if (numVals == 0) {
        return outKeep;
    }

    auto stream = c10_npu::getCurrentNPUStream();
    const uint32_t blocks = (numVals <= 256) ? 1U : 64U;
    const uint32_t slen = static_cast<uint32_t>(sKeep.numel());
    const uint32_t nval = static_cast<uint32_t>(numVals);
    const uint32_t rside = rightSide ? 1U : 0U;
    const uint32_t is64 = (sKeep.scalar_type() == at::kLong) ? 1U : 0U;

    at_npu::native::OpCommand::RunOpApiV2(
        "AivSearchSorted",
        [stream, blocks, sKeep, vKeep, outKeep, slen, nval, rside, is64]() -> int {
            launch_aiv_searchsorted(
                stream.stream(false), blocks,
                static_cast<uint8_t*>(sKeep.data_ptr()),
                static_cast<uint8_t*>(vKeep.data_ptr()),
                static_cast<uint8_t*>(outKeep.data_ptr()),
                slen, nval, rside, is64);
            return 0;
        });
    return outKeep;
}

void fusedDcpSlotMapping(
    const Tensor& queryStartLoc,
    const Tensor& positions,
    const Tensor& blockTable,
    Tensor& slotMappingOut,
    const c10::optional<Tensor>& reqIndicesOut,
    const c10::optional<Tensor>& globalSeqLens,
    const c10::optional<Tensor>& localSeqLensOut,
    int64_t numReqs,
    int64_t numActualTokens,
    int64_t blockSize,
    int64_t dcpSize,
    int64_t dcpRank)
{
    TORCH_CHECK(queryStartLoc.scalar_type() == at::kInt, "fused_dcp_slot_mapping: invalid qsl");
    TORCH_CHECK(positions.scalar_type() == at::kInt, "fused_dcp_slot_mapping: invalid positions");
    TORCH_CHECK(blockTable.dim() == 2 && blockTable.scalar_type() == at::kInt,
                "fused_dcp_slot_mapping: invalid block_table");
    TORCH_CHECK(slotMappingOut.scalar_type() == at::kInt && slotMappingOut.is_contiguous(),
                "fused_dcp_slot_mapping: slot_mapping_out must be contiguous int32");
    const int64_t numInputTokens = slotMappingOut.numel();
    TORCH_CHECK(numReqs >= 0 && numReqs <= 512 && numInputTokens <= 2048,
                "fused_dcp_slot_mapping: bounds exceeded");

    c10_npu::NPUGuard guard(slotMappingOut.device());
    auto stream = c10_npu::getCurrentNPUStream();

    Tensor qslKeep = queryStartLoc.contiguous();
    Tensor posKeep = positions.contiguous();
    Tensor btKeep = blockTable.contiguous();
    Tensor slKeep = slotMappingOut;
    Tensor reqKeep = (reqIndicesOut.has_value() && reqIndicesOut->defined()) ? *reqIndicesOut : Tensor();
    Tensor glKeep = (globalSeqLens.has_value() && globalSeqLens->defined()) ? globalSeqLens->contiguous() : Tensor();
    Tensor llKeep = (localSeqLensOut.has_value() && localSeqLensOut->defined()) ? *localSeqLensOut : Tensor();

    if (reqKeep.defined()) {
        TORCH_CHECK(reqKeep.is_contiguous() && reqKeep.scalar_type() == at::kInt,
                    "fused_dcp_slot_mapping: req_indices_out must be contiguous int32");
    }
    if (llKeep.defined()) {
        TORCH_CHECK(llKeep.is_contiguous() && llKeep.scalar_type() == at::kInt,
                    "fused_dcp_slot_mapping: local_seq_lens_out must be contiguous int32");
    }

    const uint32_t nr = static_cast<uint32_t>(numReqs);
    const uint32_t nit = static_cast<uint32_t>(numInputTokens);
    const uint32_t nat = static_cast<uint32_t>(numActualTokens);
    const uint32_t btc = static_cast<uint32_t>(btKeep.size(1));
    const uint32_t bs = static_cast<uint32_t>(blockSize);
    const uint32_t ds = static_cast<uint32_t>(dcpSize);
    const uint32_t dr = static_cast<uint32_t>(dcpRank);

    at_npu::native::OpCommand::RunOpApiV2(
        "FusedDcpSlotMapping",
        [stream, qslKeep, posKeep, btKeep, slKeep, reqKeep, glKeep, llKeep,
         nr, nit, nat, btc, bs, ds, dr]() -> int {
            launch_fused_dcp_slot_mapping(
                stream.stream(false),
                static_cast<uint8_t*>(qslKeep.data_ptr()),
                static_cast<uint8_t*>(posKeep.data_ptr()),
                static_cast<uint8_t*>(btKeep.data_ptr()),
                static_cast<uint8_t*>(slKeep.data_ptr()),
                reqKeep.defined() ? static_cast<uint8_t*>(reqKeep.data_ptr()) : nullptr,
                glKeep.defined() ? static_cast<uint8_t*>(glKeep.data_ptr()) : nullptr,
                llKeep.defined() ? static_cast<uint8_t*>(llKeep.data_ptr()) : nullptr,
                nr, nit, nat, btc, bs, ds, dr);
            return 0;
        });
}

Tensor dcpFastFlashMlaMeta(
    const Tensor& lengths,
    const Tensor& cu,
    const c10::optional<Tensor>& used,
    int64_t heads)
{
    const auto device = lengths.device();
    const int64_t requests = lengths.numel();
    TORCH_CHECK(lengths.scalar_type() == at::kInt && requests > 0, "dcp_fast_flash_mla_meta: invalid lengths");
    TORCH_CHECK(cu.scalar_type() == at::kInt && cu.numel() == requests + 1, "dcp_fast_flash_mla_meta: invalid cu");
    if (used.has_value() && used->defined()) {
        TORCH_CHECK(used->scalar_type() == at::kInt && used->numel() == requests,
                    "dcp_fast_flash_mla_meta: invalid used");
    }

    c10_npu::NPUGuard guard(device);
    int64_t cores = 0;
    TORCH_CHECK(aclrtGetDeviceInfo(device.index(), ACL_DEV_ATTR_CUBE_CORE_NUM, &cores) == ACL_SUCCESS &&
                cores > 0 && cores <= 64, "dcp_fast_flash_mla_meta: invalid cube core count");

    Tensor lKeep = lengths.contiguous();
    Tensor cKeep = cu.contiguous();
    Tensor uKeep = (used.has_value() && used->defined()) ? used->contiguous() : Tensor();
    Tensor sKeep = at::empty({2, kDcpFastMetaSchedCols}, lKeep.options().dtype(at::kInt));
    auto stream = c10_npu::getCurrentNPUStream();

    const uint32_t reqU = static_cast<uint32_t>(requests);
    const uint32_t headsU = static_cast<uint32_t>(heads);
    const uint32_t coresU = static_cast<uint32_t>(cores);
    const uint32_t colsU = static_cast<uint32_t>(kDcpFastMetaSchedCols);

    at_npu::native::OpCommand::RunOpApiV2(
        "DcpFastFlashMlaMeta",
        [stream, lKeep, cKeep, uKeep, sKeep, reqU, headsU, coresU, colsU]() -> int {
            launch_dcp_fast_flash_mla_meta(
                stream.stream(false),
                static_cast<uint8_t*>(lKeep.data_ptr()),
                static_cast<uint8_t*>(cKeep.data_ptr()),
                uKeep.defined() ? static_cast<uint8_t*>(uKeep.data_ptr()) : nullptr,
                static_cast<uint8_t*>(sKeep.data_ptr()),
                reqU, headsU, coresU, colsU);
            return 0;
        });
    return sKeep;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def("aiv_searchsorted(Tensor sorted_seq, Tensor values, bool right_side) -> Tensor");
    m.def(
        "fused_dcp_slot_mapping("
        "Tensor query_start_loc, Tensor positions, Tensor block_table, "
        "Tensor(a!) slot_mapping_out, Tensor(b!)? req_indices_out, Tensor? global_seq_lens, "
        "Tensor(c!)? local_seq_lens_out, int num_reqs, int num_actual_tokens, "
        "int block_size, int dcp_size, int dcp_rank) -> ()");
    m.def("dcp_fast_flash_mla_meta(Tensor lengths, Tensor cu, Tensor? used, int heads) -> Tensor");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("aiv_searchsorted", &aivSearchsorted);
    m.impl("fused_dcp_slot_mapping", &fusedDcpSlotMapping);
    m.impl("dcp_fast_flash_mla_meta", &dcpFastFlashMlaMeta);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("aiv_searchsorted", [](const Tensor&, const Tensor& values, bool) {
        return at::empty(values.sizes(), values.options().dtype(at::kLong));
    });
    m.impl("fused_dcp_slot_mapping",
           [](const Tensor&, const Tensor&, const Tensor&, Tensor&,
              const c10::optional<Tensor>&, const c10::optional<Tensor>&,
              const c10::optional<Tensor>&, int64_t, int64_t, int64_t, int64_t, int64_t) {});
    m.impl("dcp_fast_flash_mla_meta",
           [](const Tensor& lengths, const Tensor&, const c10::optional<Tensor>&, int64_t) {
               return at::empty({2, kDcpFastMetaSchedCols}, lengths.options().dtype(at::kInt));
           });
}

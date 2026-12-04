// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <algorithm>
#include <cstdint>
#include "dcp_w2_kernels.h"

namespace {
using at::Tensor;

static constexpr uint32_t MAX_AIV = 64;

void dcpPackSorted4B(
    const Tensor& indices,
    const Tensor& scores,
    Tensor& out)
{
    TORCH_CHECK(indices.dim() == 3 && scores.dim() == 3,
                "dcp_pack_sorted_4b: indices/scores must be [rows, 1, 2048]");
    TORCH_CHECK(indices.size(0) == scores.size(0) && indices.size(1) == 1 && scores.size(1) == 1 &&
                    indices.size(2) == 2048 && scores.size(2) == 2048,
                "dcp_pack_sorted_4b: expected shape [rows, 1, 2048]");
    TORCH_CHECK(indices.scalar_type() == at::kInt, "dcp_pack_sorted_4b: indices must be int32");
    TORCH_CHECK(scores.scalar_type() == at::kBFloat16, "dcp_pack_sorted_4b: scores must be bfloat16");
    const int64_t rows64 = indices.size(0);
    TORCH_CHECK(out.is_contiguous() && out.element_size() == 2 &&
                    out.numel() == rows64 * 2 * 2048,
                "dcp_pack_sorted_4b: out must be contiguous 16-bit [rows, 2, 2048]");
    if (rows64 == 0) {
        return;
    }

    c10_npu::NPUGuard guard(indices.device());
    auto npu_stream = c10_npu::getCurrentNPUStream();

    // Ensure colStride == 1 so the kernel always executes pure MTE2 DataCopy (ACLGraph-safe, no scalar GetValue).
    Tensor idx_cap = (indices.stride(2) == 1) ? indices : indices.contiguous();
    Tensor sc_cap = (scores.stride(2) == 1) ? scores : scores.contiguous();
    Tensor pk_cap = out;

    const uint32_t rows = static_cast<uint32_t>(rows64);
    const uint32_t idxRowStride = static_cast<uint32_t>(idx_cap.stride(0));
    const uint32_t idxColStride = static_cast<uint32_t>(idx_cap.stride(2));
    const uint32_t scoreRowStride = static_cast<uint32_t>(sc_cap.stride(0));
    const uint32_t scoreColStride = static_cast<uint32_t>(sc_cap.stride(2));
    const uint32_t blockDim = std::min<uint32_t>(rows, MAX_AIV);

    at_npu::native::OpCommand::RunOpApiV2(
        "DcpPackSorted4B",
        [npu_stream, idx_cap, sc_cap, pk_cap, rows, idxRowStride, idxColStride,
         scoreRowStride, scoreColStride, blockDim]() -> int {
            launch_dcp_pack_sorted_4b(
                idx_cap.data_ptr(), sc_cap.data_ptr(), pk_cap.data_ptr(),
                rows, idxRowStride, idxColStride, scoreRowStride, scoreColStride,
                blockDim, npu_stream.stream(false));
            return 0;
        });
}

void dcpPackSorted8B(
    const Tensor& indices,
    const Tensor& scores,
    int64_t world_size,
    int64_t rank,
    int64_t interleave,
    Tensor& out)
{
    TORCH_CHECK(indices.dim() == 3 && scores.dim() == 3,
                "dcp_pack_sorted_8b: indices/scores must be [rows, 1, 2048]");
    TORCH_CHECK(indices.size(0) == scores.size(0) && indices.size(1) == 1 && scores.size(1) == 1 &&
                    indices.size(2) == 2048 && scores.size(2) == 2048,
                "dcp_pack_sorted_8b: expected shape [rows, 1, 2048]");
    TORCH_CHECK(indices.scalar_type() == at::kInt, "dcp_pack_sorted_8b: indices must be int32");
    TORCH_CHECK(scores.scalar_type() == at::kBFloat16 || scores.scalar_type() == at::kFloat,
                "dcp_pack_sorted_8b: scores must be bfloat16 or float32");
    TORCH_CHECK(world_size >= 1 && rank >= 0 && rank < world_size && interleave >= 1,
                "dcp_pack_sorted_8b: invalid world_size/rank/interleave");
    const int64_t rows64 = indices.size(0);
    TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kInt &&
                    out.numel() == rows64 * 2048 * 2,
                "dcp_pack_sorted_8b: out must be contiguous int32 [rows, 2048, 2]");
    if (rows64 == 0) {
        return;
    }

    c10_npu::NPUGuard guard(indices.device());
    auto npu_stream = c10_npu::getCurrentNPUStream();

    Tensor idx_cap = (indices.stride(2) == 1) ? indices : indices.contiguous();
    Tensor sc_cap = (scores.stride(2) == 1) ? scores : scores.contiguous();
    Tensor pk_cap = out;

    const uint32_t rows = static_cast<uint32_t>(rows64);
    const uint32_t idxRowStride = static_cast<uint32_t>(idx_cap.stride(0));
    const uint32_t idxColStride = static_cast<uint32_t>(idx_cap.stride(2));
    const uint32_t scoreRowStride = static_cast<uint32_t>(sc_cap.stride(0));
    const uint32_t scoreColStride = static_cast<uint32_t>(sc_cap.stride(2));
    const uint32_t isBf16 = (sc_cap.scalar_type() == at::kBFloat16) ? 1U : 0U;
    const uint32_t wU32 = static_cast<uint32_t>(world_size);
    const uint32_t rU32 = static_cast<uint32_t>(rank);
    const uint32_t interU32 = static_cast<uint32_t>(interleave);
    const uint32_t blockDim = std::min<uint32_t>(rows, MAX_AIV);

    at_npu::native::OpCommand::RunOpApiV2(
        "DcpPackSorted8B",
        [npu_stream, idx_cap, sc_cap, pk_cap, rows, idxRowStride, idxColStride,
         scoreRowStride, scoreColStride, wU32, rU32, interU32, isBf16, blockDim]() -> int {
            launch_dcp_pack_sorted_8b(
                idx_cap.data_ptr(), sc_cap.data_ptr(), pk_cap.data_ptr(),
                rows, idxRowStride, idxColStride, scoreRowStride, scoreColStride,
                wU32, rU32, interU32, isBf16, blockDim, npu_stream.stream(false));
            return 0;
        });
}

void dcpMergeOwnerPrefix4B(
    const Tensor& packed,
    int64_t rows,
    int64_t world_size,
    int64_t owner_rank,
    int64_t interleave,
    Tensor& out,
    Tensor& local_len)
{
    TORCH_CHECK(rows >= 0 && world_size >= 1 && world_size <= 16 &&
                    owner_rank >= 0 && owner_rank < world_size && interleave >= 1,
                "dcp_merge_owner_prefix_4b: invalid rows/world_size/owner_rank/interleave");
    TORCH_CHECK(packed.is_contiguous() && packed.element_size() == 2 &&
                    packed.numel() == world_size * rows * 2 * 2048,
                "dcp_merge_owner_prefix_4b: packed must be contiguous 16-bit [world*rows, 2, 2048]");
    TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kInt && out.numel() == rows * 2048,
                "dcp_merge_owner_prefix_4b: out must be contiguous int32 [rows, 1, 2048]");
    TORCH_CHECK(local_len.is_contiguous() && local_len.scalar_type() == at::kInt && local_len.numel() == rows,
                "dcp_merge_owner_prefix_4b: local_len must be contiguous int32 [rows]");
    if (rows == 0) {
        return;
    }

    c10_npu::NPUGuard guard(packed.device());
    auto npu_stream = c10_npu::getCurrentNPUStream();

    Tensor pk_cap = packed;
    Tensor out_cap = out;
    Tensor len_cap = local_len;

    const uint32_t rU32 = static_cast<uint32_t>(rows);
    const uint32_t wU32 = static_cast<uint32_t>(world_size);
    const uint32_t oU32 = static_cast<uint32_t>(owner_rank);
    const uint32_t interU32 = static_cast<uint32_t>(interleave);
    const uint32_t blockDim = std::min<uint32_t>(rU32, MAX_AIV);

    at_npu::native::OpCommand::RunOpApiV2(
        "DcpMergeOwnerPrefix4B",
        [npu_stream, pk_cap, out_cap, len_cap, rU32, wU32, oU32, interU32, blockDim]() -> int {
            launch_dcp_merge_owner_prefix_4b(
                pk_cap.data_ptr(), out_cap.data_ptr(), len_cap.data_ptr(),
                rU32, wU32, oU32, interU32, blockDim, npu_stream.stream(false));
            return 0;
        });
}

void dcpMergeOwnerPrefix8B(
    const Tensor& packed,
    int64_t rows,
    int64_t world_size,
    int64_t owner_rank,
    int64_t interleave,
    Tensor& out,
    Tensor& local_len)
{
    TORCH_CHECK(rows >= 0 && world_size >= 1 &&
                    owner_rank >= 0 && owner_rank < world_size && interleave >= 1,
                "dcp_merge_owner_prefix_8b: invalid rows/world_size/owner_rank/interleave");
    TORCH_CHECK(packed.is_contiguous() && packed.scalar_type() == at::kInt &&
                    packed.numel() == world_size * rows * 2048 * 2,
                "dcp_merge_owner_prefix_8b: packed must be contiguous int32 [world*rows, 2048, 2]");
    TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kInt && out.numel() == rows * 2048,
                "dcp_merge_owner_prefix_8b: out must be contiguous int32 [rows, 1, 2048]");
    TORCH_CHECK(local_len.is_contiguous() && local_len.scalar_type() == at::kInt && local_len.numel() == rows,
                "dcp_merge_owner_prefix_8b: local_len must be contiguous int32 [rows]");
    if (rows == 0) {
        return;
    }

    c10_npu::NPUGuard guard(packed.device());
    auto npu_stream = c10_npu::getCurrentNPUStream();

    Tensor pk_cap = packed;
    Tensor out_cap = out;
    Tensor len_cap = local_len;

    const uint32_t rU32 = static_cast<uint32_t>(rows);
    const uint32_t wU32 = static_cast<uint32_t>(world_size);
    const uint32_t oU32 = static_cast<uint32_t>(owner_rank);
    const uint32_t interU32 = static_cast<uint32_t>(interleave);
    const uint32_t blockDim = std::min<uint32_t>(rU32, MAX_AIV);

    at_npu::native::OpCommand::RunOpApiV2(
        "DcpMergeOwnerPrefix8B",
        [npu_stream, pk_cap, out_cap, len_cap, rU32, wU32, oU32, interU32, blockDim]() -> int {
            launch_dcp_merge_owner_prefix_8b(
                pk_cap.data_ptr(), out_cap.data_ptr(), len_cap.data_ptr(),
                rU32, wU32, oU32, interU32, blockDim, npu_stream.stream(false));
            return 0;
        });
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
    m.def(
        "dcp_pack_sorted_4b("
        "Tensor indices, Tensor scores, Tensor(a!) out) -> ()");
    m.def(
        "dcp_pack_sorted_8b("
        "Tensor indices, Tensor scores, int world_size, int rank, int interleave, Tensor(a!) out) -> ()");
    m.def(
        "dcp_merge_owner_prefix_4b("
        "Tensor packed, int rows, int world_size, int owner_rank, int interleave, "
        "Tensor(a!) out, Tensor(b!) local_len) -> ()");
    m.def(
        "dcp_merge_owner_prefix_8b("
        "Tensor packed, int rows, int world_size, int owner_rank, int interleave, "
        "Tensor(a!) out, Tensor(b!) local_len) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) {
    m.impl("dcp_pack_sorted_4b", &dcpPackSorted4B);
    m.impl("dcp_pack_sorted_8b", &dcpPackSorted8B);
    m.impl("dcp_merge_owner_prefix_4b", &dcpMergeOwnerPrefix4B);
    m.impl("dcp_merge_owner_prefix_8b", &dcpMergeOwnerPrefix8B);
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m) {
    m.impl("dcp_pack_sorted_4b",
           [](const Tensor&, const Tensor&, Tensor&) {});
    m.impl("dcp_pack_sorted_8b",
           [](const Tensor&, const Tensor&, int64_t, int64_t, int64_t, Tensor&) {});
    m.impl("dcp_merge_owner_prefix_4b",
           [](const Tensor&, int64_t, int64_t, int64_t, int64_t, Tensor&, Tensor&) {});
    m.impl("dcp_merge_owner_prefix_8b",
           [](const Tensor&, int64_t, int64_t, int64_t, int64_t, Tensor&, Tensor&) {});
}

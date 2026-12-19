// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <ATen/ATen.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "../../ops.h"
#include "gdn_recoverssm_constants.h"

namespace vllm_ascend {
namespace {
int64_t RecoverSSMValueHeads(const at::Tensor &state)
{
    const auto heads = state.size(1);
    TORCH_CHECK(state.scalar_type() == torch::kBFloat16 && heads > 0 && heads <= gdn_recoverssm::kMaxValueHeads,
                "Expected a BF16 RecoverSSM state with 1 to ", gdn_recoverssm::kMaxValueHeads, " value heads");
    return heads;
}

int64_t RecoverSSMRows(const at::Tensor &indices)
{
    TORCH_CHECK(indices.numel() <= gdn_recoverssm::kMaxRows,
                "RecoverSSM supports up to ", gdn_recoverssm::kMaxRows, " rows");
    return indices.numel();
}

// Resolve pointers before enqueueing so the handler captures only launch arguments.
template <typename Kernel, typename... Args>
void LaunchRecoverSSM(std::pair<const char*, Kernel> entry, Args... args)
{
    const auto kernel = entry.second;
    auto stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name(entry.first);
    cmd.SetCustomHandler([=]() -> int {
        kernel(stream, args...);
        return 0;
    });
    cmd.Run();
}
}  // namespace

// Use the same symbol for the profiler label and the host launch function.
#define RECOVERSSM_ENTRY(name) std::make_pair(#name, &name##_impl)

inline void gdn_recoverssm_compact(
    at::Tensor &conv_state_ref,
    const at::Tensor &base_addr, const at::Tensor &block_strides, const at::Tensor &token_strides,
    const at::Tensor &source, const at::Tensor &counts, const at::Tensor &finals,
    const at::Tensor &boundaries, const at::Tensor &lengths,
    int64_t null_page, int64_t history, int64_t tile, bool align)
{
    TORCH_CHECK(source.scalar_type() == torch::kInt32 || source.scalar_type() == torch::kInt64,
                "gdn_recoverssm_compact: source must be int32 or int64");
    LaunchRecoverSSM(RECOVERSSM_ENTRY(gdn_recoverssm_compact),
        base_addr.data_ptr<int64_t>(), block_strides.data_ptr<int64_t>(), token_strides.data_ptr<int64_t>(),
        source.data_ptr(),
        counts.data_ptr<int32_t>(), finals.data_ptr<int32_t>(),
        boundaries.data_ptr<int32_t>(), lengths.data_ptr<int32_t>(),
        RecoverSSMRows(source), base_addr.numel(), source.stride(0), null_page, conv_state_ref.size(1),
        history, tile, align, source.scalar_type() == torch::kInt64, gdn_recoverssm::kVectorCores);
}

inline void gdn_recoverssm_prepare_metadata(
    const at::Tensor &starts, const at::Tensor &slots, at::Tensor &meta,
    int64_t tokens, int64_t pages, int64_t state_page_stride_rows)
{
    LaunchRecoverSSM(RECOVERSSM_ENTRY(gdn_recoverssm_prepare_metadata),
        starts.data_ptr<int32_t>(), slots.data_ptr<int32_t>(), meta.data_ptr<int32_t>(), tokens,
        RecoverSSMRows(slots), slots.stride(0), pages, state_page_stride_rows);
}

inline void gdn_recoverssm_verify_bf16(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &a, const at::Tensor &b,
    const at::Tensor &alog, const at::Tensor &bias, const at::Tensor &meta,
    at::Tensor &packed, at::Tensor &gates, at::Tensor &yws, at::Tensor &gws,
    const at::Tensor &state, const at::Tensor &v, at::Tensor &replay, at::Tensor &output,
    const at::Tensor &norm_z, const at::Tensor &norm_w, double norm_eps, bool prefetch_state, int64_t norm_mode)
{
    const auto heads = q.size(2);
    const auto values = RecoverSSMValueHeads(state);
    const bool h2 = values == 2 * heads;
    TORCH_CHECK(values == v.size(2) && (h2 || values == 3 * heads),
                "Unsupported RecoverSSM heads (Q, V, state): ", heads, ", ", v.size(2), ", ", values);
    TORCH_CHECK(output.sizes() == v.sizes() && output.is_contiguous(),
                "RecoverSSM output must be contiguous and match the value shape");
    const auto entry = h2 ? RECOVERSSM_ENTRY(gdn_recoverssm_verify_bf16_h2)
                          : RECOVERSSM_ENTRY(gdn_recoverssm_verify_bf16_h3);
    LaunchRecoverSSM(entry,
        q.data_ptr(), k.data_ptr(), a.data_ptr(), b.data_ptr(), alog.data_ptr<float>(), bias.data_ptr<float>(),
        q.stride(1), k.stride(1), a.stride(0), b.stride(0),
        state.data_ptr(), meta.data_ptr<int32_t>(), packed.data_ptr(), gates.data_ptr(), yws.data_ptr(), gws.data_ptr(),
        v.data_ptr(), replay.data_ptr<float>(), output.data_ptr<at::BFloat16>(),
        norm_z.data_ptr(), norm_w.data_ptr(), state.size(0),
        replay.stride(0), replay.stride(1), v.stride(1), static_cast<float>(norm_eps), heads, prefetch_state,
        norm_mode, norm_w.scalar_type() == torch::kFloat32);
}

inline void gdn_recoverssm_commit_bf16(
    at::Tensor &state, const at::Tensor &replay, const at::Tensor &table, const at::Tensor &src,
    const at::Tensor &counts, const at::Tensor &finals, const at::Tensor &bounds, const at::Tensor &prefixes,
    bool align)
{
    const auto entry = align ? RECOVERSSM_ENTRY(gdn_recoverssm_commit_bf16_aligned)
                             : RECOVERSSM_ENTRY(gdn_recoverssm_commit_bf16_unaligned);
    LaunchRecoverSSM(entry,
        table.data_ptr<int64_t>(), src.data_ptr<int32_t>(), counts.data_ptr<int32_t>(), finals.data_ptr<int32_t>(),
        bounds.data_ptr<int32_t>(), prefixes.data_ptr<int32_t>(), RecoverSSMRows(src), table.size(2),
        src.stride(0), RecoverSSMValueHeads(state), replay.stride(1), gdn_recoverssm::kVectorCores);
}
#undef RECOVERSSM_ENTRY
}  // namespace vllm_ascend

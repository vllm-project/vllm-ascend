// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <ATen/ATen.h>

namespace vllm_ascend::meta {
inline void gdn_recoverssm_compact_meta(
    at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
    const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, int64_t, int64_t,
    int64_t, bool) {}

inline void gdn_recoverssm_prepare_metadata_meta(
    const at::Tensor &, const at::Tensor &, at::Tensor &, int64_t, int64_t, int64_t) {}

inline void gdn_recoverssm_verify_bf16_meta(
    const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
    const at::Tensor &, const at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &,
    const at::Tensor &, const at::Tensor &, at::Tensor &, at::Tensor &, const at::Tensor &,
    const at::Tensor &, double, bool, int64_t) {}

inline void gdn_recoverssm_commit_bf16_meta(
    at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
    const at::Tensor &, const at::Tensor &, const at::Tensor &, bool) {}
}  // namespace vllm_ascend::meta

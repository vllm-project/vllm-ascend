// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

namespace vllm_ascend {
void sampling_mask_impl(void* stream, uint8_t* logits, uint8_t* starts, uint8_t* live, uint8_t* ids,
                        uint8_t* bitmap, uint8_t* counts, int rows, int vocab, int blocks, int slots, int capacity);

namespace {
using Mask = std::tuple<at::Tensor, at::Tensor, at::Tensor>;

Mask allocate_mask(const at::Tensor& logits, const at::Tensor& starts, const at::Tensor& live,
                   int64_t capacity, int64_t slots)
{
    TORCH_CHECK(logits.dim() == 2 && logits.scalar_type() == at::kFloat && logits.is_contiguous(),
                "expected contiguous FP32 logits");
    TORCH_CHECK(starts.device() == logits.device() && live.device() == logits.device() &&
                starts.dim() == 1 && live.dim() == 1 && starts.numel() == live.numel() + 1 &&
                starts.scalar_type() == at::kInt && live.scalar_type() == at::kInt &&
                starts.is_contiguous() && live.is_contiguous(), "expected int32 offsets and lengths on logits device");
    const auto vocab = logits.size(1);
    TORCH_CHECK(logits.size(0) <= INT32_MAX && vocab > 0 && vocab <= INT32_MAX - 4095,
                "invalid sampling mask dimensions");
    TORCH_CHECK(slots > 0 && slots <= 65535 && live.numel() <= 65535 / slots, "invalid sampling mask grid");
    TORCH_CHECK(capacity >= 0 && capacity <= 2048 && capacity <= vocab, "invalid compact capacity");
    const auto blocks = live.numel() * slots;
    const auto options = logits.options().dtype(at::kInt);
    return {at::empty({blocks, capacity}, options),
            at::empty({blocks, (vocab + 7) / 8}, options.dtype(at::kByte)),
            at::empty({blocks}, options)};
}

Mask sampling_mask(const at::Tensor& logits, const at::Tensor& starts, const at::Tensor& live,
                   int64_t capacity, int64_t slots)
{
    const c10::DeviceGuard guard(logits.device());
    auto result = allocate_mask(logits, starts, live, capacity, slots);
    const int blocks = std::get<2>(result).numel();
    if (blocks == 0) {
        return result;
    }
    const int rows = logits.size(0);
    const int vocab = logits.size(1);
    const auto stream = c10_npu::getCurrentNPUStream();
    // Capture only stream-ordered allocation addresses and scalar descriptors.
    // Resolve the ACL stream inside the queued command, never drain the host queue.
    auto ptr = [](const at::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
    auto submit = [stream, rows, vocab, blocks, slots, capacity, x = ptr(logits), offsets = ptr(starts),
                   lengths = ptr(live), ids = ptr(std::get<0>(result)), bitmap = ptr(std::get<1>(result)),
                   counts = ptr(std::get<2>(result))]() -> int {
        sampling_mask_impl(stream.stream(false), x, offsets, lengths, ids, bitmap, counts,
                           rows, vocab, blocks, slots, capacity);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("SamplingMask", submit);
    return result;
}

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def("_sampling_mask(Tensor logits, Tensor starts, Tensor live, int capacity, int slots) "
            "-> (Tensor, Tensor, Tensor)");
    ops.impl("_sampling_mask", c10::DispatchKey::PrivateUse1, &sampling_mask);
    ops.impl("_sampling_mask", c10::DispatchKey::Meta, &allocate_mask);
}
}  // namespace
}  // namespace vllm_ascend
#endif

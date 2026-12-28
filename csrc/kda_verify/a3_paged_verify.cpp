// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include <torch/library.h>
#include <ATen/ATen.h>
#include <c10/core/DeviceGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <array>
#include <cstdint>
#include <limits>

extern "C" void launch_paged_raw_verify_strided(
    void *checkpoint, void *pages, void *starts, void *q, void *k, void *v, void *gate,
    void *beta, void *log_a, void *bias, void *out, void *correction, void *key_gate,
    void *probes, void *projection, uint32_t tasks, uint32_t heads, uint32_t qkv_stride,
    uint32_t beta_stride, uint32_t page_stride, uint64_t checkpoint_page_stride,
    float lower_bound, uint32_t blocks,
    void *stream);

namespace {
constexpr int64_t kHeads = 6;
constexpr int64_t kDim = 128;
constexpr int64_t kWindow = 4;
constexpr int64_t kMaxBatch = 32;
constexpr int64_t kCubeBlocks = 24;
constexpr int64_t kVectorLanes = 2;

void verify(
    const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &gate,
    const at::Tensor &beta, const at::Tensor &log_a, const at::Tensor &bias,
    const at::Tensor &checkpoint, const at::Tensor &starts, const at::Tensor &pages,
    double lower_bound, const at::Tensor &out, const at::Tensor &correction,
    const at::Tensor &key_gate)
{
    const c10::DeviceGuard device_guard(q.device());
    TORCH_CHECK(pages.dim() == 1, "A3 Verify pages must be a vector");
    const auto batch = pages.numel();
    TORCH_CHECK(batch > 0 && batch <= kMaxBatch, "Unsupported A3 Verify batch");
    const auto tokens = batch * kWindow;
    const std::array<int64_t, 4> activation_shape{1, tokens, kHeads, kDim};
    for (const auto *input : {&q, &k, &v}) {
        TORCH_CHECK(input->sizes() == activation_shape && input->scalar_type() == at::kBFloat16
                        && input->stride(1) == q.stride(1)
                        && input->stride(2) == kDim && input->stride(3) == 1,
                    "Unsupported A3 Verify Q/K/V layout");
    }
    for (const auto *tensor : {&gate, &beta, &log_a, &bias, &checkpoint, &starts, &pages,
                               &out, &correction, &key_gate, &k, &v}) {
        TORCH_CHECK(tensor->device() == q.device(), "A3 Verify tensors must share an NPU");
    }
    TORCH_CHECK(gate.sizes() == activation_shape && out.sizes() == activation_shape
                    && gate.is_contiguous() && out.is_contiguous()
                    && gate.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16,
                "Unsupported A3 Verify gate or output");
    TORCH_CHECK(beta.sizes() == at::IntArrayRef({1, tokens, kHeads})
                    && beta.scalar_type() == at::kBFloat16 && beta.stride(2) == 1,
                "Unsupported A3 Verify beta");
    TORCH_CHECK(log_a.numel() == kHeads && bias.numel() == kHeads * kDim
                    && log_a.scalar_type() == at::kFloat && bias.scalar_type() == at::kFloat
                    && log_a.is_contiguous() && bias.is_contiguous(),
                "Unsupported A3 Verify gate parameters");
    TORCH_CHECK(checkpoint.dim() == 4 && checkpoint.sizes().slice(1) == at::IntArrayRef({kHeads, kDim, kDim})
                    && checkpoint.strides().slice(1) == at::IntArrayRef({kDim * kDim, kDim, 1})
                    && checkpoint.stride(0) >= kHeads * kDim * kDim
                    && checkpoint.scalar_type() == at::kFloat,
                "Unsupported A3 Verify checkpoint");
    TORCH_CHECK(starts.sizes() == at::IntArrayRef({batch + 1}) && starts.is_contiguous()
                    && starts.scalar_type() == at::kInt && pages.scalar_type() == at::kInt,
                "Unsupported A3 Verify request metadata");
    TORCH_CHECK(correction.dim() == 4 && correction.size(0) >= batch
                    && correction.sizes().slice(1) == at::IntArrayRef({kHeads, kWindow, kDim})
                    && key_gate.sizes() == at::IntArrayRef({correction.size(0), kHeads, kWindow, 2 * kDim})
                    && correction.scalar_type() == at::kFloat && key_gate.scalar_type() == at::kBFloat16
                    && correction.is_contiguous() && key_gate.is_contiguous(),
                "Unsupported A3 Verify records");
    for (const auto stride : {q.stride(1), beta.stride(1), pages.stride(0)}) {
        TORCH_CHECK(stride > 0 && stride <= std::numeric_limits<uint32_t>::max(),
                    "Unsupported A3 Verify stride");
    }

    const auto tasks = batch * kHeads;
    // Each MIX_AIC_1_2 block pairs kVectorLanes AIV sub-blocks with one AIC core
    // and double-buffers checkpoint prefetches across tasks. Keep per-block work
    // even (multiples of kVectorLanes) to avoid idle AIV lanes and MTE2 contention.
    const auto pairs = (tasks + kVectorLanes - 1) / kVectorLanes;
    const auto pairs_per_block = (pairs + kCubeBlocks - 1) / kCubeBlocks;
    const auto blocks = (pairs + pairs_per_block - 1) / pairs_per_block;
    // Allocations use the current stream and its graph memory pool during capture.
    const auto probes = at::empty({kVectorLanes * blocks, 4 * kWindow, kDim}, checkpoint.options());
    const auto projection = at::empty_like(probes);
    const auto stream = c10_npu::getCurrentNPUStream(q.get_device()).stream();
    // Keep tensor ownership on the submitting thread. The queued callback may
    // be destroyed by the runtime while the graph allocator is locked.
    const std::array<void *, 15> buffers{
        checkpoint.data_ptr(), pages.data_ptr(), starts.data_ptr(), q.data_ptr(), k.data_ptr(),
        v.data_ptr(), gate.data_ptr(), beta.data_ptr(), log_a.data_ptr(), bias.data_ptr(), out.data_ptr(),
        correction.data_ptr(), key_gate.data_ptr(), probes.data_ptr(), projection.data_ptr()};
    const auto qkv_stride = static_cast<uint32_t>(q.stride(1));
    const auto beta_stride = static_cast<uint32_t>(beta.stride(1));
    const auto page_stride = static_cast<uint32_t>(pages.stride(0));
    const auto checkpoint_page_stride = static_cast<uint64_t>(checkpoint.stride(0));
    at_npu::native::OpCommand command;
    command.Name("A3KDAVerify");
    command.SetCustomHandler([=]() -> int {
        launch_paged_raw_verify_strided(
            buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5],
            buffers[6], buffers[7], buffers[8], buffers[9], buffers[10], buffers[11],
            buffers[12], buffers[13], buffers[14], tasks, kHeads, qkv_stride, beta_stride,
            page_stride, checkpoint_page_stride, static_cast<float>(lower_bound), blocks, stream);
        return 0;
    });
    command.Run();
}
} // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def(
        "a3_kda_verify(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor log_a, "
        "Tensor bias, Tensor checkpoint, Tensor starts, Tensor pages, float lower_bound, "
        "Tensor(a!) out, Tensor(b!) correction, Tensor(c!) key_gate) -> ()");
    ops.impl("a3_kda_verify", c10::DispatchKey::PrivateUse1, TORCH_FN(verify));
    ops.impl(
        "a3_kda_verify", c10::DispatchKey::Meta,
        [](const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
           const at::Tensor &, const at::Tensor &, const at::Tensor &, const at::Tensor &,
           const at::Tensor &, const at::Tensor &, double, const at::Tensor &,
           const at::Tensor &, const at::Tensor &) {});
}

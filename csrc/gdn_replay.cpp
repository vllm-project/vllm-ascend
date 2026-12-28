// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
#include <ATen/ATen.h>
#include <torch/library.h>
#include <acl/acl.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" void launch_gdn_replay(void*, void*, void*, void*, void*, void*, void*, void*, void*, void*,
                                  uint32_t, uint32_t, uint32_t, uint32_t, int64_t, int64_t, int64_t, uint32_t, uint32_t,
                                  void*, void*, int64_t, int64_t, int64_t, int64_t, void*, uint32_t);

namespace {
at::Tensor Replay(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& g,
                  const at::Tensor& beta, const at::Tensor& slots, at::Tensor state, at::Tensor history,
                  std::optional<at::Tensor> logA, std::optional<at::Tensor> bias,
                  std::optional<at::Tensor> resetIds)
{
    TORCH_CHECK(q.dim() == 3 && q.sizes() == k.sizes() && v.dim() == 3 && v.size(0) == q.size(0));
    TORCH_CHECK(q.size(2) == 128 && v.size(2) == 128 && q.size(1) > 0 && v.size(1) % q.size(1) == 0);
    TORCH_CHECK((q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kFloat) && k.scalar_type() == q.scalar_type() && v.scalar_type() == at::kBFloat16);
    auto heads = v.size(1);
    auto total = heads * v.size(0);
    TORCH_CHECK(heads > 0 && slots.numel() == v.size(0) && slots.scalar_type() == at::kInt);
    TORCH_CHECK(g.numel() == total && beta.numel() == total && logA.has_value() == bias.has_value());
    TORCH_CHECK(g.device() == q.device() && beta.device() == q.device());
    if (logA) {
        TORCH_CHECK(heads == 8 && q.scalar_type() == at::kBFloat16);
        for (const auto& t : {g, beta}) {
            TORCH_CHECK(t.dim() == 2 && t.size(1) == heads && t.scalar_type() == at::kBFloat16 && t.stride(1) == 1);
        }
        for (const auto& t : {*logA, *bias}) {
            TORCH_CHECK(t.numel() == heads && t.scalar_type() == at::kFloat && t.device() == q.device() && t.is_contiguous());
        }
    } else {
        TORCH_CHECK(g.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat && g.is_contiguous() && beta.is_contiguous());
    }
    TORCH_CHECK(state.dim() == 4 && state.size(1) == heads && state.size(2) == 128 && state.size(3) == 128);
    TORCH_CHECK(state.scalar_type() == at::kFloat || state.scalar_type() == at::kBFloat16);
    TORCH_CHECK(history.dim() == 3 && history.size(0) == state.size(0) && history.size(1) == heads);
    const bool compact = history.size(2) == 808 || history.size(2) == 3112;
    TORCH_CHECK(history.scalar_type() == at::kFloat && history.size(2) % 256 == 40);
    TORCH_CHECK(!compact || k.scalar_type() == at::kBFloat16, "Compact history requires BF16 keys");
    auto length = (history.size(2) - 40) / (compact ? 192 : 256);
    TORCH_CHECK(length == 4 || length == 8 || length == 16 || length == 32);
    for (const auto& t : {q, k}) {
        TORCH_CHECK(t.device() == q.device() && t.stride(2) == 1 && t.stride(1) == 128);
    }
    for (const auto& t : {slots}) {
        TORCH_CHECK(t.device() == q.device() && t.is_contiguous());
    }
    for (const auto& t : {state, history}) {
        TORCH_CHECK(t.device() == q.device() && t.size(0) > 0 && t[0].is_contiguous() && t.stride(0) >= t[0].numel());
    }
    TORCH_CHECK(v.device() == q.device() && v.stride(2) == 1 && v.stride(1) == 128);
    if (resetIds) {
        TORCH_CHECK(total > 0 && resetIds->device() == q.device() && resetIds->scalar_type() == at::kInt);
        TORCH_CHECK(resetIds->is_contiguous());
    }
    auto rp = resetIds ? resetIds->data_ptr() : nullptr;
    auto resets = resetIds ? resetIds->numel() : 0;
    auto out = at::empty(v.sizes(), v.options());
    if (total == 0) {
        return out;
    }
    auto lp = logA ? logA->data_ptr() : nullptr;
    auto dp = bias ? bias->data_ptr() : nullptr;
    auto qs = q.stride(0), ks = k.stride(0), gs = g.stride(0), bs = beta.stride(0);
    auto vs = v.stride(0);
    auto stream = c10_npu::getCurrentNPUStream().stream();
    static thread_local int64_t cores = [] {
        int64_t n = 0;
        int device = 0;
        TORCH_CHECK(aclrtGetDevice(&device) == ACL_SUCCESS);
        TORCH_CHECK(aclGetDeviceCapability(device, ACL_DEVICE_INFO_VECTOR_CORE_NUM, &n) == ACL_SUCCESS && n > 0);
        return n;
    }();
    at_npu::native::OpCommand cmd;
    cmd.Name("GdnReplay");
    // Resolve tensors on the caller thread. The NPU queue must not destroy
    // temporary casts or acquire allocator locks inside a launch callback.
    auto qp = q.data_ptr(), kp = k.data_ptr(), vp = v.data_ptr(), gp = g.data_ptr(), bp = beta.data_ptr();
    auto ids = slots.data_ptr(), sp = state.data_ptr(), hp = history.data_ptr(), op = out.data_ptr();
    auto group = heads / q.size(1);
    auto ss = state.stride(0), hs = history.stride(0);
    uint32_t fp32 = (state.scalar_type() == at::kFloat) | ((q.scalar_type() == at::kFloat) << 1) | (compact << 2);
    auto blocks = std::min<int64_t>(total, cores);
    cmd.SetCustomHandler([=]() -> int {
        launch_gdn_replay(stream, qp, kp, vp, gp, bp, ids, sp, hp, op, total, heads, group, length, ss, hs, vs, fp32, blocks,
                          lp, dp, qs, ks, gs, bs, rp, resets);
        return 0;
    });
    cmd.Run();
    return out;
}
} // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def("gdn_replay(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor slots, Tensor(a!) state, Tensor(b!) history, Tensor? log_a=None, Tensor? bias=None, Tensor? reset_ids=None) -> Tensor");
    ops.impl("gdn_replay", c10::DispatchKey::PrivateUse1, &Replay);
}
#endif

// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include <ATen/ATen.h>
#include <ATen/MemoryOverlap.h>
#include <acl/acl.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include "o_proj_allreduce.h"

namespace vllm_ascend::o_proj {
void check_workspace(const at::Tensor& view, int64_t rank, int64_t world, aclrtStream stream);

namespace {
void check_tensor(const at::Tensor& tensor, const char* name, c10::Device device, at::ScalarType dtype, c10::SymInt size)
{
    TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == dtype && tensor.is_contiguous() &&
                    tensor.sym_numel() == size,
                "o_proj_allreduce: expected contiguous ", name, " on ", device, " with ", size, " ", dtype, " values");
}

// This out variant also mutates the HCCL workspace. The Meta path checks the
// same tensor contract without accessing device memory or peer mappings.
void o_proj_meta(const at::Tensor& x, const at::Tensor& packed_weight, const at::Tensor& scale,
                 const at::Tensor& offset, const at::Tensor& deq_scale, const at::Tensor& quant_bias,
                 at::Tensor& out, at::Tensor& workspace, int64_t rank, int64_t world, bool dynamic)
{
    TORCH_CHECK(OProj::IsValidTpGroup(rank, world), "o_proj_allreduce: invalid TP group");
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous() &&
                    (x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kChar),
                "o_proj_allreduce: expected contiguous BF16 or INT8 input [M, K]");
    const auto m = x.sym_size(0);
    TORCH_CHECK(m > 0 && m <= c10::SymInt(OProj::kMaxM), "o_proj_allreduce: unsupported M=", m);
    TORCH_CHECK(out.dim() == 2 && out.sym_size(0) == m, "o_proj_allreduce: expected output [M, N]");
    const auto k = x.sym_size(1);
    const auto n = out.sym_size(1);
    const c10::SymInt tile_n(OProj::kTileN);
    TORCH_CHECK(k > 0 && k <= c10::SymInt(OProj::kMaxK) && k % 64 == 0, "o_proj_allreduce: unsupported K=", k);
    TORCH_CHECK(n > 0 && n <= c10::SymInt(OProj::kTileN * OProj::kMaxTiles) && n % tile_n == 0,
                "o_proj_allreduce: unsupported N=", n);
    check_tensor(packed_weight, "packed_weight", x.device(), at::kChar, k * n);
    const bool per_token = dynamic && x.scalar_type() == at::kChar;
    check_tensor(scale, "scale", x.device(), at::kFloat, per_token ? m : c10::SymInt(1));
    check_tensor(offset, "offset", x.device(), at::kFloat, 1);
    check_tensor(deq_scale, "deq_scale", x.device(), at::kFloat, n);
    check_tensor(quant_bias, "quant_bias", x.device(), at::kInt, n);
    check_tensor(out, "out", x.device(), at::kBFloat16, m * n);
    check_tensor(workspace, "workspace", x.device(), at::kByte, o_proj_workspace_size(world));
}

void o_proj_npu(const at::Tensor& x, const at::Tensor& packed_weight, const at::Tensor& scale,
                const at::Tensor& offset, const at::Tensor& deq_scale, const at::Tensor& quant_bias,
                at::Tensor& out, at::Tensor& workspace, int64_t rank, int64_t world, bool dynamic)
{
    o_proj_meta(x, packed_weight, scale, offset, deq_scale, quant_bias, out, workspace, rank, world, dynamic);
    c10_npu::NPUGuard guard(x.device());
    for (const auto* input : {&x, &packed_weight, &scale, &offset, &deq_scale, &quant_bias}) {
        at::assert_no_overlap(*input, out);
        at::assert_no_overlap(*input, workspace);
    }
    at::assert_no_overlap(out, workspace);
    const auto stream = c10_npu::getCurrentNPUStream().stream();
    check_workspace(workspace, rank, world, stream);
    const auto m = x.sym_size(0).expect_int();
    const auto n = out.sym_size(1).expect_int();
    const auto k = x.sym_size(1).expect_int();
    const bool prepared = x.scalar_type() == at::kChar;
    void* x_ptr = x.data_ptr();
    void* weight_ptr = packed_weight.data_ptr();
    void* scale_ptr = scale.data_ptr();
    void* offset_ptr = offset.data_ptr();
    void* deq_ptr = deq_scale.data_ptr();
    void* bias_ptr = quant_bias.data_ptr();
    void* out_ptr = out.data_ptr();
    void* workspace_ptr = workspace.data_ptr();
    for (auto* ptr : {x_ptr, weight_ptr, deq_ptr, bias_ptr, out_ptr}) {
        TORCH_CHECK(reinterpret_cast<uintptr_t>(ptr) % 32 == 0, "o_proj_allreduce: unaligned MTE operand");
    }

    at_npu::native::OpCommand cmd;
    cmd.Name("o_proj_allreduce");
    cmd.SetCustomHandler([=]() -> int {
        launch_o_proj_allreduce(stream, x_ptr, weight_ptr, scale_ptr, offset_ptr, deq_ptr, bias_ptr, out_ptr,
                                workspace_ptr, m, n, k, rank, world, dynamic, prepared);
        return 0;
    });
    cmd.Run();
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(_C_ascend, m)
{
    m.def("o_proj_allreduce(Tensor x, Tensor packed_weight, Tensor scale, Tensor offset, Tensor deq_scale, "
          "Tensor quant_bias, Tensor(a!) out, Tensor(b!) workspace, int rank, int world, bool dynamic) -> ()");
}

TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m)
{
    m.impl("o_proj_allreduce", TORCH_FN(o_proj_npu));
}

TORCH_LIBRARY_IMPL(_C_ascend, Meta, m)
{
    m.impl("o_proj_allreduce", TORCH_FN(o_proj_meta));
}
}  // namespace vllm_ascend::o_proj

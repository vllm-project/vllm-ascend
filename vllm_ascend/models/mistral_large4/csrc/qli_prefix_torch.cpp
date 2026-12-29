#include <ATen/ATen.h>
#include <torch/library.h>

#include "aclrtlaunch_qli_prefix_batched.h"
#include "aclrtlaunch_qli_prefix_reuse.h"
#include "aclrtlaunch_qli_prefix_single.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace {

void qliPrefixOut(const at::Tensor &output, int64_t firstVisible, int64_t variant)
{
    constexpr int64_t topK = 2048;
    TORCH_CHECK(output.scalar_type() == at::kInt && output.is_contiguous() &&
                output.dim() == 2 && output.size(1) == topK,
                "Expected contiguous int32 indices [rows, 2048]");
    const int64_t rows = output.size(0);
    TORCH_CHECK(rows > 0 && rows < topK && firstVisible > 0 && firstVisible <= topK - rows,
                "All visible lengths must be within [1, 2047]");
    using Launch = decltype(&aclrtlaunch_qli_prefix_single);
    constexpr Launch launches[] = {
        aclrtlaunch_qli_prefix_single,
        aclrtlaunch_qli_prefix_batched,
        aclrtlaunch_qli_prefix_reuse,
    };
    TORCH_CHECK(variant >= 0 && variant < 3, "Unknown QLI prefix variant");
    const auto launch = launches[variant];
    const auto stream = c10_npu::getCurrentNPUStream(output.device().index()).stream(false);
    const auto blocks = static_cast<uint32_t>(rows < 48 ? rows : 48);
    at_npu::native::OpCommand cmd;
    cmd.Name("MistralQLIPrefix");
    // Submit to the same host queue as torch-npu tensor operations.
    cmd.SetCustomHandler([output, launch, stream, blocks, rows, firstVisible]() -> int {
        return launch(blocks, stream, output.data_ptr(), rows, firstVisible);
    });
    cmd.Run();
}

} // namespace

TORCH_LIBRARY(ml4_ascendc_trial, library)
{
    library.def("qli_prefix_out(Tensor(a!) output, int first_visible, int variant) -> ()");
}

TORCH_LIBRARY_IMPL(ml4_ascendc_trial, PrivateUse1, library)
{
    library.impl("qli_prefix_out", qliPrefixOut);
}

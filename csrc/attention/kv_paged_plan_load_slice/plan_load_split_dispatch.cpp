#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <c10/core/DeviceGuard.h>
#include <array>
#include <limits>

extern "C" void launch_kv_paged_plan_load_slice(
    uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*, uint8_t*,
    uint8_t*, uint8_t*, uint8_t*, uint8_t*, unsigned, unsigned, unsigned, unsigned,
    unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
    unsigned, unsigned, void*);

namespace {
void LoadSlice(const at::Tensor& hotK, const at::Tensor& hotV, at::TensorList inputs,
               int64_t hostK, int64_t hostV, at::IntArrayRef config) {
    TORCH_CHECK(inputs.size() == 8 && config.size() == 14 && hostK > 0 && hostV > 0,
                "unexpected sliced paged KV launch arguments");
    const c10::DeviceGuard guard(hotK.device());
    const auto device = hotK.device();
    TORCH_CHECK(hotV.device() == device, "resident K/V device mismatch");
    std::array<unsigned, 14> dims;
    for (size_t i = 0; i < dims.size(); ++i) {
        TORCH_CHECK(config[i] >= 0 && config[i] <= std::numeric_limits<unsigned>::max(),
                    "invalid sliced paged KV argument at ", i);
        dims[i] = static_cast<unsigned>(config[i]);
    }
    TORCH_CHECK(dims[12] <= dims[13] && dims[13] <= 100U, "invalid slice percentage range");
    TORCH_CHECK(inputs[6].scalar_type() == at::kShort || inputs[6].scalar_type() == at::kInt,
                "Echo HTD must be int16 or int32");
    if (inputs[6].scalar_type() == at::kInt) dims[10] |= (1U << 31);
    const auto state = inputs.vec();
    for (const auto& tensor : state) TORCH_CHECK(tensor.device() == device, "plan device mismatch");
    const auto stream = c10_npu::getCurrentNPUStream().stream(false);
    auto launch = [=]() -> int {
        auto ptr = [](const at::Tensor& t) { return static_cast<uint8_t*>(t.data_ptr()); };
        launch_kv_paged_plan_load_slice(
            reinterpret_cast<uint8_t*>(hostK), reinterpret_cast<uint8_t*>(hostV),
            ptr(hotK), ptr(hotV), ptr(state[0]), ptr(state[1]), ptr(state[2]), ptr(state[3]),
            ptr(state[4]), ptr(state[5]), ptr(state[6]), ptr(state[7]),
            dims[0], dims[1], dims[2], dims[3], dims[4], dims[5], dims[6], dims[7],
            dims[8], dims[9], dims[10], dims[11], dims[12], dims[13], stream);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApi("KvPagedPlanLoadSlice", launch);
}
} // namespace

TORCH_LIBRARY(kv_decode_split, m) {
    m.def("paged_load_slice(Tensor(a!) hot_k, Tensor(b!) hot_v, Tensor[] state, int host_k, int host_v, int[] geometry) -> ()");
}
TORCH_LIBRARY_IMPL(kv_decode_split, PrivateUse1, m) {
    m.impl("paged_load_slice", LoadSlice);
}

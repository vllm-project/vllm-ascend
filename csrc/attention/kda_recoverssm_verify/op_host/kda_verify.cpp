// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "kda_verify.h"

#include <ATen/ATen.h>
#include <ATen/core/stack.h>
#include <acl/acl_rt.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>

#include "kda_binaries.h"

namespace vllm_ascend::kda_verify {
constexpr int HEAD_DIM = 128;
constexpr int MAX_HEADS = 128;
constexpr uint32_t UBUF_BYTES = 128 * 1024;
constexpr int POINTER_COUNT = 17;
static_assert(sizeof(BINARIES) / sizeof(BINARIES[0]) == 16, "The AOT variant table must be complete");

struct Arguments {
  std::array<void*, POINTER_COUNT> pointers;
  float lower;
  int32_t null_id, batch, heads, cube_cores, index_stride;
  int64_t token_stride, gate_stride, state_stride;
};
static_assert(sizeof(Arguments) == 184, "CANN host argument ABI must match the device entry");

struct ContextKernels {
  std::array<aclrtBinHandle, 16> binaries{};
  std::array<aclrtFuncHandle, 16> functions{};
  int32_t cores = 0;
};

// One immutable bundle per worker NPU context. Only preparation mutates this
// registry. Handles and embedded bytes live until process teardown, including
// captured graph replay. Workers must be restarted after destroying a context.
// The mutex protects concurrent model construction/lookup; no device sync or
// compiler is invoked here or in the serving path.
ContextKernels& context_kernels(bool prepare) {
  static std::mutex mutex;
  static std::unordered_map<aclrtContext, std::unique_ptr<ContextKernels>> contexts;
  std::lock_guard<std::mutex> guard(mutex);
  aclrtContext context = nullptr;
  TORCH_CHECK(aclrtGetCurrentContext(&context) == ACL_SUCCESS && context, "KDA Verify requires an NPU context");
  auto found = contexts.find(context);
  if (found != contexts.end()) return *found->second;
  TORCH_CHECK(prepare, "KDA Verify binaries must be prepared before execution/graph capture");
  auto kernels = std::make_unique<ContextKernels>();
  int32_t device = 0;
  int64_t cores = 0;
  TORCH_CHECK(aclrtGetDevice(&device) == ACL_SUCCESS, "Cannot query current NPU");
  TORCH_CHECK(aclrtGetDeviceInfo(device, ACL_DEV_ATTR_CUBE_CORE_NUM, &cores) == ACL_SUCCESS && cores > 0,
              "Cannot query KDA Verify Cube count");
  kernels->cores = static_cast<int32_t>(cores);
  for (size_t index = 0; index < kernels->binaries.size(); ++index) {
    const auto& binary = BINARIES[index];
    TORCH_CHECK(aclrtBinaryLoadFromData(binary.data, binary.size, nullptr, &kernels->binaries[index]) == ACL_SUCCESS,
                "Cannot load packaged KDA Verify binary ", index);
    TORCH_CHECK(aclrtBinaryGetFunction(kernels->binaries[index], "kda_native_verify", &kernels->functions[index]) ==
                    ACL_SUCCESS,
                "Cannot resolve KDA Verify entry ", index);
  }
  auto* result = kernels.get();
  contexts.emplace(context, std::move(kernels));
  return *result;
}

int64_t prepare() { return context_kernels(true).cores; }

void launch(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const at::Tensor& gate,
            const at::Tensor& beta, const at::Tensor& a, const at::Tensor& bias, const at::Tensor& state,
            at::Tensor& correction, at::Tensor& kg, at::Tensor& output, at::Tensor& decay, at::Tensor& normalized,
            const at::Tensor& starts, const at::Tensor& indices, at::Tensor& probes, at::Tensor& projected,
            int64_t window, bool bounded, bool raw, double lower, int64_t null_id) {
  TORCH_CHECK(q.dim() == 4 && q.size(0) == 1 && q.size(3) == HEAD_DIM, "Invalid KDA Q shape");
  const auto heads = q.size(2), batch = indices.numel(), tokens = q.size(1);
  TORCH_CHECK(heads > 0 && heads <= MAX_HEADS && batch > 0 && batch <= std::numeric_limits<int32_t>::max() / heads,
              "Unsupported KDA batch/head count");
  TORCH_CHECK(window == 4 || window == 8, "KDA Verify window must be 4 or 8");
  TORCH_CHECK(batch * heads * window * 2 * HEAD_DIM <= std::numeric_limits<int32_t>::max(),
              "KDA record offsets must fit int32");
  TORCH_CHECK(tokens > 0 && tokens <= batch * window, "Invalid KDA token extent");
  const auto device = q.device();
  TORCH_CHECK(device.type() == at::kPrivateUse1, "KDA Verify requires NPU tensors");
  for (const at::Tensor* tensor :
       std::initializer_list<const at::Tensor*>{&q, &k, &v, &gate, &beta, &kg, &output, &decay, &normalized}) {
    TORCH_CHECK(tensor->device() == device && tensor->scalar_type() == at::kBFloat16,
                "KDA activations/records must be BF16 on the same NPU");
  }
  for (const at::Tensor* tensor :
       std::initializer_list<const at::Tensor*>{&a, &bias, &state, &correction, &probes, &projected}) {
    TORCH_CHECK(tensor->device() == device && tensor->scalar_type() == at::kFloat,
                "KDA parameters/state/scratch must be FP32 on the same NPU");
  }
  for (const at::Tensor* tensor : std::initializer_list<const at::Tensor*>{&starts, &indices}) {
    TORCH_CHECK(tensor->device() == device && tensor->scalar_type() == at::kInt && tensor->dim() == 1,
                "KDA metadata must be int32 vectors on the same NPU");
  }
  TORCH_CHECK(
      k.sizes() == q.sizes() && v.sizes() == q.sizes() && gate.sizes() == q.sizes() && output.sizes() == q.sizes(),
      "KDA activation shapes must match");
  for (const at::Tensor* tensor : std::initializer_list<const at::Tensor*>{&q, &k, &v, &gate}) {
    TORCH_CHECK(tensor->stride(3) == 1 && tensor->stride(2) == HEAD_DIM, "Unsupported KDA head layout");
  }
  TORCH_CHECK(q.stride(1) == k.stride(1) && q.stride(1) == v.stride(1), "Inconsistent KDA QKV strides");
  TORCH_CHECK((q.stride(1) == heads * HEAD_DIM || q.stride(1) == 3 * heads * HEAD_DIM) && gate.stride(1) > 0 &&
                  gate.stride(1) <= std::numeric_limits<int32_t>::max(),
              "Unsupported KDA token/gate stride");
  TORCH_CHECK(beta.is_contiguous() && beta.numel() == tokens * heads && a.is_contiguous() && a.numel() == heads &&
                  bias.is_contiguous() && bias.numel() == heads * HEAD_DIM && output.is_contiguous(),
              "Invalid KDA parameter/output layout");
  TORCH_CHECK(state.dim() == 4 && state.size(0) > 0 && state.size(1) == heads && state.size(2) == HEAD_DIM &&
                  state.size(3) == HEAD_DIM && state.stride(3) == 1 && state.stride(2) == HEAD_DIM &&
                  state.stride(1) == HEAD_DIM * HEAD_DIM && state.stride(0) >= heads * HEAD_DIM * HEAD_DIM,
              "Invalid KDA checkpoint layout");
  for (const at::Tensor* tensor : std::initializer_list<const at::Tensor*>{&correction, &decay, &normalized}) {
    TORCH_CHECK(tensor->is_contiguous() && tensor->dim() == 4 && tensor->size(0) >= batch && tensor->size(1) == heads &&
                    tensor->size(2) == window && tensor->size(3) == HEAD_DIM,
                "Invalid KDA derived record layout");
  }
  TORCH_CHECK(kg.is_contiguous() && kg.dim() == 4 && kg.size(0) >= batch && kg.size(1) == heads &&
                  kg.size(2) == window && kg.size(3) == 2 * HEAD_DIM && starts.numel() == batch + 1 &&
                  starts.stride(0) == 1 && indices.stride(0) > 0 &&
                  indices.stride(0) <= std::numeric_limits<int32_t>::max() &&
                  null_id >= std::numeric_limits<int32_t>::min() && null_id <= std::numeric_limits<int32_t>::max(),
              "Invalid KDA raw records/metadata");
  const c10_npu::NPUGuard device_guard(device);
  auto& kernels = context_kernels(false);
  const int64_t blocks = std::min<int64_t>(kernels.cores, (batch * heads + 1) / 2);
  for (const at::Tensor* tensor : std::initializer_list<const at::Tensor*>{&probes, &projected}) {
    TORCH_CHECK(tensor->is_contiguous() && tensor->numel() >= blocks * 2 * 2 * 16 * HEAD_DIM,
                "Insufficient KDA worker scratch");
  }
  const size_t variant = (((window == 8 ? 1 : 0) * 2 + bounded) * 2 + raw) * 2 + (heads == 96);
  Arguments arguments{
      {q.data_ptr(), k.data_ptr(), v.data_ptr(), gate.data_ptr(), beta.data_ptr(), a.data_ptr(), bias.data_ptr(),
       state.data_ptr(), correction.data_ptr(), kg.data_ptr(), output.data_ptr(), decay.data_ptr(),
       normalized.data_ptr(), starts.data_ptr(), indices.data_ptr(), probes.data_ptr(), projected.data_ptr()},
      static_cast<float>(lower),
      static_cast<int32_t>(null_id),
      static_cast<int32_t>(batch),
      static_cast<int32_t>(heads),
      static_cast<int32_t>(blocks),
      static_cast<int32_t>(indices.stride(0)),
      q.stride(1),
      gate.stride(1),
      state.stride(0)};
  // Preserve torch_npu task-queue ordering, including auxiliary streams. Keep
  // the host argument packet alive until the custom handler has copied it.
  const auto stream = c10_npu::getCurrentNPUStream().stream();
  const auto function = kernels.functions[variant];
  at_npu::native::OpCommand command;
  command.Name("kda_recoverssm_verify");
  command.SetCustomHandler([function, blocks, stream, arguments]() mutable -> int {
    aclrtLaunchKernelAttr attribute{};
    attribute.id = ACL_RT_LAUNCH_KERNEL_ATTR_DYN_UBUF_SIZE;
    attribute.value.dynUBufSize = UBUF_BYTES;
    aclrtLaunchKernelCfg config{&attribute, 1};
    return aclrtLaunchKernelWithHostArgs(function, blocks, stream, &config, &arguments, sizeof(arguments), nullptr, 0);
  });
  command.Run();
}

void meta(const c10::OperatorHandle&, torch::jit::Stack* stack) {
  // The op mutates supplied buffers and returns no tensors. FakeTensor/Meta
  // dispatch must not prepare binaries, access pointers or initialize an NPU.
  torch::jit::drop(*stack, POINTER_COUNT + 5);
}
}  // namespace vllm_ascend::kda_verify

namespace vllm_ascend {
void register_kda_verify_ops(torch::Library& library) {
  library.def("kda_recoverssm_verify_prepare() -> int");
  library.impl("kda_recoverssm_verify_prepare", c10::DispatchKey::CompositeExplicitAutograd,
               TORCH_FN(kda_verify::prepare));
  library.def(
      "kda_recoverssm_verify(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor a, Tensor bias, "
      "Tensor state, Tensor(c!) correction, Tensor(g!) kg, Tensor(o!) output, Tensor(d!) decay, "
      "Tensor(n!) normalized, Tensor starts, Tensor indices, Tensor(p!) probes, Tensor(y!) projected, "
      "int window, bool bounded, bool raw, float lower, int null_id) -> ()");
  library.impl("kda_recoverssm_verify", c10::DispatchKey::PrivateUse1, TORCH_FN(kda_verify::launch));
  library.impl("kda_recoverssm_verify", c10::DispatchKey::Meta,
               torch::CppFunction::makeFromBoxedFunction<&kda_verify::meta>());
}
}  // namespace vllm_ascend

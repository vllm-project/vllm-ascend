// SPDX-License-Identifier: Apache-2.0
// Queue C220 kernels alongside torch_npu operations on the current stream.
#include <ATen/ATen.h>
#include <acl/acl_rt.h>
#include <torch/library.h>
#include <map>
#include <mutex>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace {
#include "vector.o.inc"
#include "gate_up.o.inc"
#include "gate_up_nz.o.inc"
#include "loopmax_gate_up.o.inc"
#include "qkv.o.inc"
#include "qkv_nz.o.inc"
#include "loopmax_qkv.o.inc"
#include "attn_out.o.inc"
#include "loopmax_attn_out.o.inc"
#include "mlp_down_nz.o.inc"
#include "loopmax_mlp_down.o.inc"
#include "adapter_half_fp32.o.inc"
#include "loopmax_adapter.o.inc"
#include "loopmax_vocab.o.inc"

using at::Tensor;
constexpr int kHidden = 5280;
constexpr int kIntermediate = 17920;
constexpr int kVocab = 65536;
constexpr int kProposalRows = 16;
constexpr int kVocabTile = 256;
constexpr int kVocabGroups = 20;
constexpr int kVocabRecord = 8;

struct Projection {
    const unsigned char* data;
    size_t size;
    int input;
    int output;
};

const std::map<std::string, Projection> projections = {
    {"gate_up", {gate_up_image, sizeof(gate_up_image), kHidden, 2 * kIntermediate}},
    {"gate_up_nz", {gate_up_nz_image, sizeof(gate_up_nz_image), kHidden, 2 * kIntermediate}},
    {"qkv", {qkv_image, sizeof(qkv_image), kHidden, 3 * kHidden}},
    {"qkv_nz", {qkv_nz_image, sizeof(qkv_nz_image), kHidden, 3 * kHidden}},
    {"attn_out", {attn_out_image, sizeof(attn_out_image), kHidden, kHidden}},
    {"mlp_down_nz", {mlp_down_nz_image, sizeof(mlp_down_nz_image), kIntermediate, kHidden}},
    {"adapter_half_fp32", {adapter_half_fp32_image, sizeof(adapter_half_fp32_image), kHidden, kHidden}},
};

struct Kernels {
    std::vector<aclrtBinHandle> binaries;
    std::map<std::string, aclrtFuncHandle> functions;

    void load(const unsigned char* data, size_t size, uint32_t magic, std::initializer_list<std::string> names) {
        aclrtBinaryLoadOption option{};
        option.type = ACL_RT_BINARY_LOAD_OPT_MAGIC;
        option.value.magic = magic;
        aclrtBinaryLoadOptions options{&option, 1};
        aclrtBinHandle binary = nullptr;
        auto status = aclrtBinaryLoadFromData(data, size, &options, &binary);
        TORCH_CHECK(status == 0, "Huginn binary load failed: ", status);
        binaries.push_back(binary);
        for (const auto& name : names) {
            auto symbol = "huginn_" + name + "_direct";
            status = aclrtBinaryGetFunction(binary, symbol.c_str(), &functions[name]);
            TORCH_CHECK(status == 0, "Cannot resolve ", symbol, ": ", status);
        }
    }
};

// Keep successful loads alive for the worker lifetime, including captured graphs.
std::mutex load_mutex;
std::map<int, Kernels> registry;

void initialize(const Tensor& anchor) {
    const c10_npu::OptionalNPUGuard guard(anchor.device());
    std::lock_guard<std::mutex> lock(load_mutex);
    if (registry.count(anchor.get_device())) return;
    Kernels kernels;
    try {
        kernels.load(vector_image, sizeof(vector_image), 0x41415246, {"rms", "rms_pair", "qk_rope", "swiglu"});
        for (const auto& [name, p] : projections) {
            kernels.load(p.data, p.size, 0x41494343, {name});
        }
        kernels.load(loopmax_gate_up_image, sizeof(loopmax_gate_up_image), 0x41494343,
                     {"loopmax_gate_up_16", "loopmax_gate_up_32"});
        kernels.load(loopmax_qkv_image, sizeof(loopmax_qkv_image), 0x41494343,
                     {"loopmax_qkv_16", "loopmax_qkv_32"});
        kernels.load(loopmax_mlp_down_image, sizeof(loopmax_mlp_down_image), 0x41494343,
                     {"loopmax_mlp_down_16", "loopmax_mlp_down_32"});
        kernels.load(loopmax_attn_out_image, sizeof(loopmax_attn_out_image), 0x41494343,
                     {"loopmax_attn_out_16", "loopmax_attn_out_32"});
        kernels.load(loopmax_adapter_image, sizeof(loopmax_adapter_image), 0x41494343,
                     {"loopmax_adapter_16", "loopmax_adapter_32"});
        kernels.load(loopmax_vocab_image, sizeof(loopmax_vocab_image), ACL_RT_BINARY_MAGIC_ELF_AICORE,
                     {"loopmax_vocab"});
        registry.emplace(anchor.get_device(), std::move(kernels));
    } catch (...) {
        for (auto binary : kernels.binaries) aclrtBinaryUnLoad(binary);
        throw;
    }
}

void check(const Tensor& x, at::Device device, int64_t elements, at::ScalarType dtype = at::kBFloat16) {
    TORCH_CHECK(x.device() == device && x.scalar_type() == dtype && x.is_contiguous() && x.numel() == elements,
                "Unexpected Huginn kernel input");
}

// Capture tensor references until the torch_npu command queue consumes them.
template <typename F>
void submit(const Tensor& x, const std::string& name, uint32_t blocks, F args_fn) {
    const c10_npu::OptionalNPUGuard guard(x.device());
    aclrtFuncHandle fn;
    {
        std::lock_guard<std::mutex> lock(load_mutex);
        fn = registry.at(x.get_device()).functions.at(name);
    }
    auto stream = c10_npu::getCurrentNPUStream().stream(false);
    at_npu::native::OpCommand::RunOpApiV2("HuginnC220", [=]() -> int {
        auto args = args_fn();
        return aclrtLaunchKernelWithHostArgs(fn, blocks, stream, nullptr, &args, sizeof(args), nullptr, 0);
    });
}

Tensor project(const Tensor& x, const Tensor& weight, const std::string& name) {
    const auto& p = projections.at(name);
    check(x, x.device(), p.input);
    check(weight, x.device(), p.input * p.output);
    auto out = at::empty({1, p.output}, x.options().dtype(name == "adapter_half_fp32" ? at::kFloat : at::kBFloat16));
    submit(x, name, 20, [=] { return std::array<void*, 3>{x.data_ptr(), weight.data_ptr(), out.data_ptr()}; });
    return out;
}

Tensor loopmax_projection(const Tensor& x, const Tensor& weight, int input_width, int output_width,
                          const char* kernel16, const char* kernel32) {
    TORCH_CHECK(x.dim() == 2 && x.size(1) == input_width && (x.size(0) == 16 || x.size(0) == 32),
                "LoopMax projection requires 16 or 32 Huginn rows");
    check(x, x.device(), x.size(0) * input_width);
    check(weight, x.device(), input_width * output_width);
    auto out = at::empty({x.size(0), output_width}, x.options());
    const char* kernel = x.size(0) == 16 ? kernel16 : kernel32;
    submit(x, kernel, 20, [=] { return std::array<void*, 3>{x.data_ptr(), weight.data_ptr(), out.data_ptr()}; });
    return out;
}

Tensor loopmax_gate_up(const Tensor& x, const Tensor& weight) {
    return loopmax_projection(x, weight, kHidden, 2 * kIntermediate, "loopmax_gate_up_16", "loopmax_gate_up_32");
}

Tensor loopmax_qkv(const Tensor& x, const Tensor& weight) {
    return loopmax_projection(x, weight, kHidden, 3 * kHidden, "loopmax_qkv_16", "loopmax_qkv_32");
}

Tensor loopmax_mlp_down(const Tensor& x, const Tensor& weight) {
    return loopmax_projection(x, weight, kIntermediate, kHidden, "loopmax_mlp_down_16", "loopmax_mlp_down_32");
}

Tensor loopmax_attn_out(const Tensor& x, const Tensor& weight) {
    return loopmax_projection(x, weight, kHidden, kHidden, "loopmax_attn_out_16", "loopmax_attn_out_32");
}

Tensor loopmax_adapter(const Tensor& state, const Tensor& embedded, const Tensor& weight) {
    TORCH_CHECK(state.dim() == 2 && state.size(1) == kHidden
                && (state.size(0) == 16 || state.size(0) == 32) && state.sizes() == embedded.sizes(),
                "LoopMax adapter requires matching state and embedding matrices with 16 or 32 Huginn rows");
    check(state, state.device(), state.size(0) * kHidden);
    check(embedded, state.device(), state.numel());
    check(weight, state.device(), 2 * kHidden * kHidden);
    auto out = at::empty_like(state);
    const char* kernel = state.size(0) == 16 ? "loopmax_adapter_16" : "loopmax_adapter_32";
    submit(state, kernel, 20, [=] {
        return std::array<void*, 4>{state.data_ptr(), embedded.data_ptr(), weight.data_ptr(), out.data_ptr()};
    });
    return out;
}

Tensor loopmax_vocab(const Tensor& x, const Tensor& weight, const Tensor& lanes) {
    TORCH_CHECK(x.dim() == 2 && x.size(0) == kProposalRows && x.size(1) == kHidden,
                "LoopMax vocabulary projection requires 16 Huginn rows");
    check(x, x.device(), kProposalRows * kHidden);
    check(weight, x.device(), kVocab * kHidden);
    check(lanes, x.device(), kVocabTile, at::kFloat);
    auto records = at::empty({kVocabGroups, kProposalRows, kVocabRecord}, x.options().dtype(at::kFloat));
    // The Cube and both Vector subblocks exchange BF16 tiles in two slots per group.
    auto workspace = at::empty({kVocabGroups * 2 * kProposalRows * kVocabTile * sizeof(uint16_t)},
                               x.options().dtype(at::kByte));
    submit(x, "loopmax_vocab", kVocabGroups, [=] {
        return std::array<void*, 5>{x.data_ptr(), weight.data_ptr(), lanes.data_ptr(),
                                    records.data_ptr(), workspace.data_ptr()};
    });
    return records;
}

Tensor rms(const Tensor& x, const Tensor& weight, const std::optional<Tensor>& residual) {
    TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && x.size(0) <= INT32_MAX / kHidden);
    check(x, x.device(), x.size(0) * kHidden);
    check(weight, x.device(), kHidden);
    if (residual) check(*residual, x.device(), x.numel());
    auto out = at::empty_like(x);
    struct Args {
        void *x, *residual, *weight, *out;
        int32_t rows, add;
    };
    submit(x, "rms", 32, [=] {
        return Args{x.data_ptr(), residual ? residual->data_ptr() : x.data_ptr(), weight.data_ptr(), out.data_ptr(),
                    static_cast<int32_t>(x.size(0)), static_cast<int32_t>(residual.has_value())};
    });
    return out;
}

std::tuple<Tensor, Tensor> rms_pair(const Tensor& x, const Tensor& residual, const Tensor& w1, const Tensor& w2) {
    for (const auto* t : {&x, &residual, &w1, &w2}) check(*t, x.device(), kHidden);
    auto intermediate = at::empty_like(x);
    auto out = at::empty_like(x);
    submit(x, "rms_pair", 1, [=] {
        return std::array<void*, 6>{x.data_ptr(), residual.data_ptr(), w1.data_ptr(), w2.data_ptr(),
                                    intermediate.data_ptr(), out.data_ptr()};
    });
    return {intermediate, out};
}

std::tuple<Tensor, Tensor> rotary(const Tensor& x, const Tensor& bias, const Tensor& cos,
                                  const Tensor& sin, const Tensor& swap) {
    auto rows = x.size(0);
    TORCH_CHECK(rows > 0 && rows <= 4);
    check(x, x.device(), rows * 3 * kHidden);
    check(bias, x.device(), 2 * kHidden);
    check(cos, x.device(), rows * 96, at::kFloat);
    check(sin, x.device(), rows * 96, at::kFloat);
    check(swap, x.device(), 128, at::kInt);
    auto q = at::empty({rows, kHidden}, x.options());
    auto k = at::empty_like(q);
    struct Args {
        void *x, *bias, *cos, *sin, *swap, *q, *k;
        int32_t rows;
    };
    submit(x, "qk_rope", 32, [=] {
        return Args{x.data_ptr(), bias.data_ptr(), cos.data_ptr(), sin.data_ptr(), swap.data_ptr(),
                    q.data_ptr(), k.data_ptr(), static_cast<int32_t>(rows)};
    });
    return {q, k};
}

Tensor swiglu(const Tensor& x) {
    check(x, x.device(), 2 * kIntermediate);
    auto out = at::empty({1, kIntermediate}, x.options());
    submit(x, "swiglu", 32, [=] { return std::array<void*, 2>{x.data_ptr(), out.data_ptr()}; });
    return out;
}
}  // namespace

TORCH_LIBRARY(vllm_huginn, m) {
    m.def("initialize(Tensor anchor) -> ()");
    m.def("project(Tensor x, Tensor weight, str name) -> Tensor");
    m.def("loopmax_gate_up(Tensor x, Tensor weight) -> Tensor");
    m.def("loopmax_qkv(Tensor x, Tensor weight) -> Tensor");
    m.def("loopmax_mlp_down(Tensor x, Tensor weight) -> Tensor");
    m.def("loopmax_attn_out(Tensor x, Tensor weight) -> Tensor");
    m.def("loopmax_adapter(Tensor state, Tensor embedded, Tensor weight) -> Tensor");
    m.def("loopmax_vocab(Tensor x, Tensor weight, Tensor lanes) -> Tensor");
    m.def("rms(Tensor x, Tensor weight, Tensor? residual) -> Tensor");
    m.def("rms_pair(Tensor x, Tensor residual, Tensor w1, Tensor w2) -> (Tensor, Tensor)");
    m.def("rotary(Tensor x, Tensor bias, Tensor cos, Tensor sin, Tensor swap) -> (Tensor, Tensor)");
    m.def("swiglu(Tensor x) -> Tensor");
}

TORCH_LIBRARY_IMPL(vllm_huginn, PrivateUse1, m) {
    m.impl("initialize", &initialize);
    m.impl("project", &project);
    m.impl("loopmax_gate_up", &loopmax_gate_up);
    m.impl("loopmax_qkv", &loopmax_qkv);
    m.impl("loopmax_mlp_down", &loopmax_mlp_down);
    m.impl("loopmax_attn_out", &loopmax_attn_out);
    m.impl("loopmax_adapter", &loopmax_adapter);
    m.impl("loopmax_vocab", &loopmax_vocab);
    m.impl("rms", &rms);
    m.impl("rms_pair", &rms_pair);
    m.impl("rotary", &rotary);
    m.impl("swiglu", &swiglu);
}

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
#include "qkv.o.inc"
#include "qkv_nz.o.inc"
#include "attn_out.o.inc"
#include "mlp_down_nz.o.inc"
#include "adapter_half_fp32.o.inc"

using at::Tensor;
constexpr int kHidden = 5280;
constexpr int kIntermediate = 17920;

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
    m.def("rms(Tensor x, Tensor weight, Tensor? residual) -> Tensor");
    m.def("rms_pair(Tensor x, Tensor residual, Tensor w1, Tensor w2) -> (Tensor, Tensor)");
    m.def("rotary(Tensor x, Tensor bias, Tensor cos, Tensor sin, Tensor swap) -> (Tensor, Tensor)");
    m.def("swiglu(Tensor x) -> Tensor");
}

TORCH_LIBRARY_IMPL(vllm_huginn, PrivateUse1, m) {
    m.impl("initialize", &initialize);
    m.impl("project", &project);
    m.impl("rms", &rms);
    m.impl("rms_pair", &rms_pair);
    m.impl("rotary", &rotary);
    m.impl("swiglu", &swiglu);
}

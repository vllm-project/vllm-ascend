// SPDX-License-Identifier: Apache-2.0
// Typed, graph-visible metadata bridge. No raw Tensor pointer lifetime escapes.
#include <ATen/core/Tensor.h>
#include <c10/core/DeviceGuard.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <dlfcn.h>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace {
using Load = int32_t (*)(const char*, void*, void**);
using Get = int32_t (*)(void*, const char*, void**);
using Launch = int32_t (*)(void*, uint32_t, void*, void*, void*, size_t, void*, size_t);
struct Kernel { std::string path; int64_t device; void* binary; void* function; Launch launch; };
std::mutex mutex;
std::vector<std::shared_ptr<Kernel>> kernels;
int64_t loadKernel(const std::string& path, int64_t device) {
    TORCH_CHECK(device >= 0 && device < 128, "Invalid metadata device index");
    c10::DeviceGuard guard(c10::Device(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(device)));
    std::lock_guard<std::mutex> lock(mutex);
    for (size_t i = 0; i < kernels.size(); ++i)
        if (kernels[i]->path == path && kernels[i]->device == device) return static_cast<int64_t>(i);
    void* library = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    TORCH_CHECK(library, "CANN runtime unavailable");
    auto load = reinterpret_cast<Load>(dlsym(library, "aclrtBinaryLoadFromFile"));
    auto get = reinterpret_cast<Get>(dlsym(library, "aclrtBinaryGetFunction"));
    auto launch = reinterpret_cast<Launch>(dlsym(library, "aclrtLaunchKernelWithHostArgs"));
    TORCH_CHECK(load && get && launch, "Native metadata launch APIs unavailable");
    auto kernel = std::make_shared<Kernel>();
    kernel->path = path; kernel->device = device; kernel->launch = launch;
    int rc = load(path.c_str(), nullptr, &kernel->binary);
    TORCH_CHECK(rc == 0, "Metadata ELF load failed: ", rc);
    rc = get(kernel->binary, "qwen4_union_metadata_pieces_only_r5", &kernel->function);
    TORCH_CHECK(rc == 0, "Metadata entry lookup failed: ", rc);
    kernels.push_back(kernel);
    return static_cast<int64_t>(kernels.size() - 1);
}
struct Arguments {
    void *groups, *positions, *owners, *lengths, *table, *physical, *masks, *counts;
    uint32_t flags, rows, requests, pages, columns, cores;
    uint64_t groupRow, groupColumn, tableRow, tableColumn;
    void* aux;
};
static_assert(sizeof(Arguments) == 128);
bool integer(const at::Tensor& tensor) { return tensor.scalar_type() == at::kInt || tensor.scalar_type() == at::kLong; }

void launchMetadata(const at::Tensor& groups, const at::Tensor& positions, const at::Tensor& owners,
    const at::Tensor& lengths, const at::Tensor& table, const at::Tensor& physical,
    const at::Tensor& masks, const at::Tensor& counts, const at::Tensor& aux, int64_t pages, int64_t cores, int64_t handle) {
    TORCH_CHECK(groups.device().type() == c10::DeviceType::PrivateUse1, "Metadata requires NPU tensors");
    c10::DeviceGuard guard(groups.device());
    TORCH_CHECK(groups.dim() == 2 && groups.size(1) == 512 && groups.scalar_type() == at::kInt, "Metadata requires raw int32 LI [row,512]");
    const int64_t rows = groups.size(0), batches = (rows + 3) / 4;
    TORCH_CHECK(rows <= UINT32_MAX && pages > 0 && pages <= (1 << 18), "Metadata range exceeds contract");
    TORCH_CHECK(lengths.dim() == 1 && lengths.numel() > 0 && lengths.stride(0) == 1 && integer(lengths), "Invalid metadata lengths");
    TORCH_CHECK(table.dim() == 2 && table.size(0) == lengths.numel() && table.size(1) > 0 && integer(table), "Invalid metadata block table");
    for (const auto& tensor : {positions, owners})
        TORCH_CHECK(tensor.dim() == 1 && tensor.numel() == rows && tensor.stride(0) == 1 && integer(tensor), "Invalid metadata row integers");
    TORCH_CHECK(physical.dim() == 2 && physical.size(0) == batches && physical.size(1) == 4096 && masks.sizes() == physical.sizes() &&
        counts.dim() == 1 && counts.numel() == batches, "Metadata output shape mismatch");
    for (const auto& tensor : {physical, masks, counts})
        TORCH_CHECK(tensor.scalar_type() == at::kInt && tensor.is_contiguous(), "Metadata outputs must be contiguous int32");
    TORCH_CHECK(aux.scalar_type() == at::kLong && aux.is_contiguous() && aux.dim() == 2 && aux.size(0) == batches && aux.size(1) == 4096, "Aux must be contiguous int64 [batches,4096]");
    std::vector<at::Tensor> retained{groups, positions, owners, lengths, table, physical, masks, counts, aux};
    for (const auto& tensor : retained) TORCH_CHECK(tensor.device() == groups.device(), "Metadata tensors must share a device");
    if (!rows) return;
    TORCH_CHECK(cores > 0 && cores <= (batches + 1) / 2, "Invalid metadata core grid");
    std::shared_ptr<Kernel> kernel;
    { std::lock_guard<std::mutex> lock(mutex);
      TORCH_CHECK(handle >= 0 && static_cast<size_t>(handle) < kernels.size(), "Metadata binary must be loaded before capture");
      kernel = kernels[handle]; }
    TORCH_CHECK(kernel->device == groups.device().index(), "Metadata binary belongs to another device");
    uint32_t flags = uint32_t(positions.scalar_type() == at::kLong) | (uint32_t(owners.scalar_type() == at::kLong) << 1) |
        (uint32_t(lengths.scalar_type() == at::kLong) << 2) | (uint32_t(table.scalar_type() == at::kLong) << 3);
    Arguments arguments{groups.data_ptr(), positions.data_ptr(), owners.data_ptr(), lengths.data_ptr(), table.data_ptr(),
        physical.data_ptr(), masks.data_ptr(), counts.data_ptr(), flags, static_cast<uint32_t>(rows),
        static_cast<uint32_t>(lengths.numel()), static_cast<uint32_t>(pages), static_cast<uint32_t>(table.size(1)), static_cast<uint32_t>(cores),
        static_cast<uint64_t>(groups.stride(0)), static_cast<uint64_t>(groups.stride(1)),
        static_cast<uint64_t>(table.stride(0)), static_cast<uint64_t>(table.stride(1)), aux.data_ptr()};
    auto stream = c10_npu::getCurrentNPUStream();
    for (const auto& tensor : retained) c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    auto nativeStream = stream.stream(false);
    at_npu::native::OpCommand::RunOpApiV2("Qwen4UnionMetadataPiecesFused",
        [kernel, nativeStream, arguments, retained = std::move(retained)]() mutable -> int {
            return kernel->launch(kernel->function, arguments.cores, nativeStream, nullptr,
                &arguments, sizeof(arguments), nullptr, 0);
        }, false);
}
void launchMeta(const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, int64_t, int64_t, int64_t) {}
}  // namespace
TORCH_LIBRARY(qwen4_union_meta_pieces_only_private, m) {
    m.def("load(str path, int device) -> int", TORCH_FN(loadKernel));
    m.def("launch(Tensor groups, Tensor positions, Tensor owners, Tensor lengths, Tensor table, Tensor(a!) physical, Tensor(b!) masks, Tensor(c!) counts, Tensor(d!) aux, int pages, int cores, int handle) -> ()");
}
TORCH_LIBRARY_IMPL(qwen4_union_meta_pieces_only_private, PrivateUse1, m) { m.impl("launch", TORCH_FN(launchMetadata)); }
TORCH_LIBRARY_IMPL(qwen4_union_meta_pieces_only_private, Meta, m) { m.impl("launch", TORCH_FN(launchMeta)); }

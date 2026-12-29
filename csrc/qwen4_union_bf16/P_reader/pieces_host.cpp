// SPDX-License-Identifier: Apache-2.0
// Typed Torch bridge: queue-owned Tensor references and allocator stream records.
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
using GetFunction = int32_t (*)(void*, const char*, void**);
using Launch = int32_t (*)(void*, uint32_t, void*, void*, void*, size_t, void*, size_t);
using GetControl = int32_t (*)(uint64_t*, uint32_t*);
struct Kernel {
    std::string path;
    int64_t device;
    void* binary = nullptr;
    void* function = nullptr;
    uint64_t control = 0;
    Launch launch = nullptr;
    void* builderBinary=nullptr;
    void* builderFunction=nullptr;
};
std::mutex mutex;
std::vector<std::shared_ptr<Kernel>> kernels;

int64_t loadKernel(const std::string& path, const std::string& builderPath, int64_t device) {
    TORCH_CHECK(device >= 0 && device < 128, "Invalid NPU device index");
    c10::DeviceGuard guard(c10::Device(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(device)));
    std::lock_guard<std::mutex> lock(mutex);
    for (size_t i = 0; i < kernels.size(); ++i) {
        if (kernels[i]->device == device && kernels[i]->path == path+"|"+builderPath) return static_cast<int64_t>(i);
    }
    void* acl = dlopen("libascendcl.so", RTLD_NOW | RTLD_LOCAL);
    void* runtime = dlopen("libruntime.so", RTLD_NOW | RTLD_LOCAL);
    TORCH_CHECK(acl && runtime, "CANN runtime libraries unavailable");
    auto load = reinterpret_cast<Load>(dlsym(acl, "aclrtBinaryLoadFromFile"));
    auto get = reinterpret_cast<GetFunction>(dlsym(acl, "aclrtBinaryGetFunction"));
    auto control = reinterpret_cast<GetControl>(dlsym(runtime, "rtGetC2cCtrlAddr"));
    auto kernel = std::make_shared<Kernel>();
    kernel->path = path+"|"+builderPath;
    kernel->device = device;
    kernel->launch = reinterpret_cast<Launch>(dlsym(acl, "aclrtLaunchKernelWithHostArgs"));
    TORCH_CHECK(load && get && control && kernel->launch, "Required public native launch API unavailable");
    int rc = load(path.c_str(), nullptr, &kernel->binary);
    TORCH_CHECK(rc == 0, "Native ELF load failed: ", rc);
    rc = get(kernel->binary, "qwen4_union_bf16_attention_nopack_wide", &kernel->function);
    TORCH_CHECK(rc == 0, "Native entry lookup failed: ", rc);
    rc=load(builderPath.c_str(),nullptr,&kernel->builderBinary);
    TORCH_CHECK(rc==0,"Piece builder ELF load failed: ",rc);
    rc=get(kernel->builderBinary,"qwen4_union_n128_piece_builder",&kernel->builderFunction);
    TORCH_CHECK(rc==0,"Piece builder lookup failed: ",rc);
    uint32_t length=0;
    rc = control(&kernel->control, &length);
    TORCH_CHECK(rc == 0 && kernel->control, "Native C2C control lookup failed: ", rc);
    kernels.push_back(kernel);  // process lifetime: graphs may retain this binary
    return static_cast<int64_t>(kernels.size() - 1);
}

struct Arguments {
    void *query, *cache, *groups, *masks, *unused, *counts, *scores, *probability, *contribution, *output;
    uint32_t tasks, cores, kvHeads, headTiles, rows, queryHeads;
    uint64_t pageStride, control, queryRow, queryHead;
};
static_assert(sizeof(Arguments) == 136);

void launchNative(const at::Tensor& query, const at::Tensor& cache, const at::Tensor& groups,
    const at::Tensor& masks, const at::Tensor& counts, const at::Tensor& pieces, const at::Tensor& scores,
    const at::Tensor& probability, const at::Tensor& contribution, const at::Tensor& output,
    int64_t tasks, int64_t cores, int64_t kvHeads, int64_t headTiles, int64_t rows,
    int64_t queryHeads, int64_t pageStride, int64_t queryRow, int64_t queryHead, int64_t handle) {
    TORCH_CHECK(query.device().type() == c10::DeviceType::PrivateUse1, "Native Union requires NPU tensors");
    c10::DeviceGuard guard(query.device());
    TORCH_CHECK(tasks > 0 && tasks <= UINT32_MAX && cores > 0 && cores <= tasks, "Invalid native task grid");
    TORCH_CHECK(rows > 0 && rows <= UINT32_MAX && queryHeads > 0 && kvHeads > 0 && queryHeads % kvHeads == 0,
        "Invalid native query/head geometry");
    TORCH_CHECK(headTiles == (queryHeads / kvHeads + 3) / 4 && tasks == ((rows + 3) / 4) * kvHeads * headTiles,
        "Native task geometry mismatch");
    std::vector<at::Tensor> retained{query, cache, groups, masks, counts, pieces, scores, probability, contribution, output};
    for (const auto& tensor : retained) TORCH_CHECK(tensor.device() == query.device(), "Native tensors must share one device");
    TORCH_CHECK(query.scalar_type() == at::kBFloat16 && cache.scalar_type() == at::kBFloat16 &&
        probability.scalar_type() == at::kBFloat16 && output.scalar_type() == at::kBFloat16, "Native Q/K/V/P/O must be BF16");
    TORCH_CHECK(groups.scalar_type() == at::kInt && masks.scalar_type() == at::kInt && counts.scalar_type() == at::kInt,
        "Native metadata must be int32");
    TORCH_CHECK(scores.scalar_type() == at::kFloat && contribution.scalar_type() == at::kFloat, "Native accumulators must be FP32");
    for (const auto& tensor : {groups, masks, counts, pieces, scores, probability, contribution, output})
        TORCH_CHECK(tensor.is_contiguous(), "Native work/metadata tensors must be contiguous");
    const int64_t batches = (rows + 3) / 4;
    TORCH_CHECK(query.dim() == 3 && query.size(0) == rows && query.size(1) == queryHeads && query.size(2) == 256 && query.stride(2) == 1 && query.stride(0) == queryRow && query.stride(1) == queryHead && queryRow > 0 && queryHead > 0 && output.numel() == rows * queryHeads * 256, "Native Q/O buffer shape mismatch");
    TORCH_CHECK(groups.numel() == batches * 4096 && masks.numel() == batches * 4096 && counts.numel() == batches,
        "Native metadata buffer shape mismatch");
    TORCH_CHECK(pieces.scalar_type()==at::kLong && pieces.numel()==batches*4096,"Private piece buffer must be i64[batch,4096]");
    TORCH_CHECK(scores.numel() >= cores * 3 * 16 * 128 && probability.numel() >= cores * 3 * 16 * 128 &&
        contribution.numel() >= cores * 3 * 16 * 256, "Native scratch buffer too small");
    TORCH_CHECK(cache.dim() == 5 && cache.size(1) == kvHeads && cache.size(2) == 16 && cache.size(3) == 128 && cache.size(4) == 16 &&
        cache.stride(0) == pageStride && cache.stride(1) == 65536 && cache.stride(2) == 2048 && cache.stride(3) == 16 && cache.stride(4) == 1,
        "Native persistent KKVV cache layout mismatch");
    std::shared_ptr<Kernel> kernel;
    {
        std::lock_guard<std::mutex> lock(mutex);
        TORCH_CHECK(handle >= 0 && static_cast<size_t>(handle) < kernels.size(), "Native kernel not loaded during warmup");
        kernel = kernels[handle];
    }
    TORCH_CHECK(kernel->device == query.device().index(), "Native kernel belongs to another device");
    auto stream = c10_npu::getCurrentNPUStream();
    for (const auto& tensor : retained) c10_npu::NPUCachingAllocator::recordStream(tensor.storage().data_ptr(), stream);
    Arguments arguments{query.data_ptr(), cache.data_ptr(), groups.data_ptr(), masks.data_ptr(), pieces.data_ptr(),
        counts.data_ptr(), scores.data_ptr(), probability.data_ptr(), contribution.data_ptr(), output.data_ptr(),
        static_cast<uint32_t>(tasks), static_cast<uint32_t>(cores), static_cast<uint32_t>(kvHeads), static_cast<uint32_t>(headTiles),
        static_cast<uint32_t>(rows), static_cast<uint32_t>(queryHeads), static_cast<uint64_t>(pageStride), kernel->control, static_cast<uint64_t>(queryRow), static_cast<uint64_t>(queryHead)};
    auto nativeStream = stream.stream(false);
    at_npu::native::OpCommand::RunOpApiV2("Qwen4UnionN128PiecesReader",
        [kernel, nativeStream, arguments, retained = std::move(retained)]() mutable -> int {
            return kernel->launch(kernel->function, arguments.cores, nativeStream, nullptr,
                &arguments, sizeof(arguments), nullptr, 0);
        }, false);
}

struct BuilderArgs {void *groups,*masks,*counts,*pieces;uint32_t batches,cores;};
static_assert(sizeof(BuilderArgs)==40);
void buildPieces(const at::Tensor& groups,const at::Tensor& masks,const at::Tensor& counts,
    const at::Tensor& pieces,int64_t cores,int64_t handle){
    TORCH_CHECK(groups.device().type()==c10::DeviceType::PrivateUse1,"Piece builder requires NPU");
    c10::DeviceGuard guard(groups.device());
    TORCH_CHECK(groups.scalar_type()==at::kInt && masks.scalar_type()==at::kInt && counts.scalar_type()==at::kInt && pieces.scalar_type()==at::kLong,"Piece builder dtype mismatch");
    TORCH_CHECK(groups.dim()==2 && groups.size(1)==4096 && masks.sizes()==groups.sizes() && counts.dim()==1 && counts.numel()==groups.size(0) && pieces.sizes()==groups.sizes(),"Piece builder shape mismatch");
    std::vector<at::Tensor> retained{groups,masks,counts,pieces};
    for(const auto& t:retained)TORCH_CHECK(t.is_contiguous() && t.device()==groups.device(),"Piece builder layout/device mismatch");
    const int64_t batches=groups.size(0);if(!batches)return;
    TORCH_CHECK(batches<=UINT32_MAX && cores>0 && cores<=(batches+1)/2,"Piece builder grid mismatch");
    std::shared_ptr<Kernel> kernel;
    {std::lock_guard<std::mutex> lock(mutex);TORCH_CHECK(handle>=0 && size_t(handle)<kernels.size(),"Pieces not loaded before capture");kernel=kernels[handle];}
    TORCH_CHECK(kernel->device==groups.device().index(),"Piece builder device mismatch");
    auto stream=c10_npu::getCurrentNPUStream();auto nativeStream=stream.stream(false);
    for(const auto& t:retained)c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(),stream);
    BuilderArgs a{groups.data_ptr(),masks.data_ptr(),counts.data_ptr(),pieces.data_ptr(),uint32_t(batches),uint32_t(cores)};
    at_npu::native::OpCommand::RunOpApiV2("Qwen4UnionN128PiecesBuild",
        [kernel,nativeStream,a,retained=std::move(retained)]() mutable -> int{
            return kernel->launch(kernel->builderFunction,a.cores,nativeStream,nullptr,&a,sizeof(a),nullptr,0);
        },false);
}
void buildMeta(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,int64_t,int64_t){}
void launchMeta(const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,const at::Tensor&,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t,int64_t){}
}  // namespace

TORCH_LIBRARY(qwen4_union_n128_pieces_private, m) {
    m.def("build(Tensor groups, Tensor masks, Tensor counts, Tensor(a!) pieces, int cores, int handle) -> ()");
    m.def("load(str path, str builder_path, int device) -> int", TORCH_FN(loadKernel));
    m.def("launch(Tensor query, Tensor cache, Tensor groups, Tensor masks, Tensor counts, Tensor pieces, Tensor(a!) scores, Tensor(b!) probability, Tensor(c!) contribution, Tensor(d!) output, int tasks, int cores, int kv_heads, int head_tiles, int rows, int query_heads, int page_stride, int query_row_stride, int query_head_stride, int handle) -> ()");
}
TORCH_LIBRARY_IMPL(qwen4_union_n128_pieces_private, PrivateUse1, m) { m.impl("launch", TORCH_FN(launchNative)); m.impl("build",TORCH_FN(buildPieces)); }
TORCH_LIBRARY_IMPL(qwen4_union_n128_pieces_private, Meta, m) { m.impl("launch", TORCH_FN(launchMeta)); m.impl("build",TORCH_FN(buildMeta)); }

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

#ifdef VLLM_ASCEND_ENABLE_SPARSE_KV_OFFLOAD

#include <ATen/ATen.h>
#include <array>
#include <limits>
#include <optional>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include <acl/acl_base_rt.h>
#include <tiling/platform/platform_ascendc.h>

#include "attention/hisparse_resolve_residency/op_kernel/resolver_scratch.h"
#include "kernels/hisparse/miss_resolver_abi.h"

extern "C" void hisparse_launch_dynamic_hit_marks(uint32_t rows, uint32_t owners, void* stream,
                                                 uint8_t* hit_slots, uint8_t* row_owners, uint8_t* groups,
                                                 uint8_t* planes, uint8_t* flags);
extern "C" void hisparse_launch_miss_resolver(uint32_t rows, void* stream, const uint64_t* descriptor);
extern "C" void hisparse_launch_device_fallback(uint32_t rows, void* stream, const uint64_t* descriptor);

namespace vllm_ascend::hisparse {
namespace {

using namespace hisparse_device;

constexpr int64_t kMaxRows = 16;
constexpr int64_t kBlockRows = 128;
constexpr int64_t kMarkerPasses = 2;
constexpr size_t kFallbackWords = 50;

// The Python producer uses the same list order. The output tensors are
// caller-owned, including scratch that must be retained by an ACLGraph.
enum Value : size_t {
    kLogical, kRequests, kStates, kSource, kResident, kHotTable, kValidRows,
    kGroups, kHitSlots, kRowOwners, kMissCount, kBadCount, kMissPackets, kValueCount,
};
enum Scratch : size_t {
    kAttention, kPlan, kTags, kLru, kReverse, kFlags, kPlanes, kStatus, kFallbackStatus, kVirtual, kScratchCount,
};
enum Geometry : size_t {
    kHostRows, kHotBlock, kSourceBlock, kResidentBlock, kResidentNull, kAttentionStride, kMaxUnion,
    kAttentionCapacity, kGeometryCount,
};

void check_buffer(const at::Tensor& tensor, const c10::Device& device, at::ScalarType type, bool dense)
{
    TORCH_CHECK(tensor.device() == device && tensor.scalar_type() == type && tensor.numel() != 0 &&
                    (!dense || tensor.is_contiguous()),
                "HiSparse A3 resolver requires nonempty buffers on the same NPU with the expected dtype and stride");
}

bool matrix(const at::Tensor& tensor, int64_t rows, int64_t cols)
{
    return tensor.dim() == 2 && tensor.size(0) == rows && tensor.size(1) == cols;
}

uint8_t* bytes(const at::Tensor& tensor)
{
    return static_cast<uint8_t*>(tensor.data_ptr());
}

uint64_t address(const at::Tensor& tensor)
{
    return reinterpret_cast<uint64_t>(tensor.data_ptr());
}

uint64_t fallback_hash_size(int64_t hot, int64_t max_union)
{
    static const uint64_t budget = [] {
        auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance(aclrtGetSocName());
        TORCH_CHECK(platform != nullptr, "HiSparse A3 resolver failed to query the target UB capacity");
        uint64_t ub_bytes = 0;
        platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub_bytes);
        return resolver_arch22_ub_budget(ub_bytes);
    }();
    TORCH_CHECK(resolver_arch22_scratch_bytes(hot, max_union + 1) <= budget,
                "HiSparse A3 fallback union exceeds the target UB capacity");
    return resolver_arch22_hash_capacity(hot, max_union, budget);
}

void device_resolve_a3(at::TensorList values, at::TensorList scratch, at::IntArrayRef geometry,
                       const std::optional<at::Tensor>& stats)
{
    TORCH_CHECK(values.size() == kValueCount && scratch.size() == kScratchCount && geometry.size() == kGeometryCount,
                "HiSparse A3 resolver received an invalid number of arguments");
    const auto& logical = values[kLogical];
    const auto& requests = values[kRequests];
    const auto& states = values[kStates];
    const auto& source = values[kSource];
    const auto& resident = values[kResident];
    const auto& table = values[kHotTable];
    const auto& tags = scratch[kTags];
    const auto& reverse = scratch[kReverse];
    const auto device = logical.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "HiSparse A3 resolver requires NPU tensors");

    for (size_t i = 0; i < kValueCount; ++i) {
        const bool dense = i != kLogical && i != kSource && i != kResident && i != kHotTable;
        check_buffer(values[i], device, i == kHitSlots ? at::kShort : at::kInt, dense);
    }
    for (size_t i = 0; i < kScratchCount; ++i) {
        const bool is_short = i == kLru || i == kReverse || i == kPlanes;
        check_buffer(scratch[i], device, is_short ? at::kShort : at::kInt, true);
    }
    if (stats) {
        check_buffer(*stats, device, at::kLong, true);
        TORCH_CHECK(stats->numel() == 2, "HiSparse A3 resolver stats must contain two int64 counters");
    }
    for (const auto& tensor : {logical, source, resident, table}) {
        TORCH_CHECK(tensor.dim() == 2 && tensor.stride(1) == 1 && tensor.stride(0) >= tensor.size(1),
                    "HiSparse A3 resolver logical rows and block tables must be dense row views");
    }
    const int64_t rows = logical.size(0);
    const int64_t topk = logical.size(1);
    const int64_t tiles = topk / kTile;
    TORCH_CHECK(rows <= kMaxRows && topk == kMaxTopK && tags.dim() == 2 && tags.size(1) == kMaxHot &&
                    reverse.dim() == 2 && reverse.size(0) == tags.size(0) &&
                    reverse.size(0) <= std::numeric_limits<int32_t>::max() / kMaxHot,
                "HiSparse A3 resolver requires at most 16 query rows, top-k 2048 and 10240 Hot slots");
    const int64_t owners = reverse.size(0);
    const int64_t width = reverse.size(1);
    const int64_t hot = tags.size(1);
    TORCH_CHECK(geometry[kHostRows] > 0 && geometry[kHostRows] < (1 << 24) && width >= geometry[kHostRows] &&
                    geometry[kHotBlock] == kBlockRows && geometry[kSourceBlock] == kBlockRows &&
                    geometry[kResidentBlock] == kBlockRows && geometry[kResidentNull] >= 0 &&
                    geometry[kResidentNull] <= std::numeric_limits<int32_t>::max() &&
                    geometry[kAttentionStride] >= kBlockRows && geometry[kAttentionCapacity] >= geometry[kAttentionStride] &&
                    geometry[kAttentionCapacity] <= std::numeric_limits<int32_t>::max() &&
                    geometry[kMaxUnion] > 0 && geometry[kMaxUnion] <= hot &&
                    table.size(1) >= hot / kBlockRows && table.size(0) >= states.numel() && resident.size(0) >= owners,
                "HiSparse A3 resolver received unsupported block geometry");
    TORCH_CHECK(requests.dim() == 1 && requests.numel() >= rows && states.dim() == 1 &&
                    values[kValidRows].numel() == 1 && values[kRowOwners].numel() == rows &&
                    matrix(values[kGroups], rows, kGroupWords) && matrix(values[kHitSlots], rows, topk) &&
                    matrix(values[kMissCount], rows, tiles) && matrix(values[kBadCount], rows, tiles) &&
                    values[kMissPackets].sizes() == at::IntArrayRef({rows, tiles, kTile}) &&
                    matrix(scratch[kAttention], rows, topk) && matrix(scratch[kVirtual], rows, topk) &&
                    matrix(scratch[kPlan], rows, topk + kPlanSuffix) && matrix(scratch[kLru], owners, hot) &&
                    matrix(scratch[kStatus], rows, kStatusWords) && matrix(scratch[kFallbackStatus], rows, kStatusWords) &&
                    matrix(scratch[kPlanes], rows * kMarkerPasses, hot) &&
                    scratch[kFlags].numel() == owners * hot + rows * tiles,
                "HiSparse A3 resolver scratch buffers do not match the logical Top-K geometry");

    const c10_npu::OptionalNPUGuard guard(device);
    const auto stream = c10_npu::getCurrentNPUStream().stream();

    using MissArgs = std::array<uint64_t, DescriptorWords>;
    MissArgs miss{};
    miss[Groups] = address(values[kGroups]);
    miss[Attention] = address(scratch[kAttention]);
    miss[HitSlots] = address(scratch[kFlags]);
    miss[MissCount] = address(values[kMissCount]);
    miss[BadCount] = address(values[kBadCount]);
    miss[MissPackets] = address(values[kMissPackets]);
    miss[Plan] = address(scratch[kPlan]);
    miss[Tags] = address(tags);
    miss[Lru] = address(scratch[kLru]);
    miss[Reverse] = address(reverse);
    miss[HotTable] = address(table);
    miss[Result] = address(scratch[kStatus]);
    miss[Rows] = miss[GroupCount] = rows;
    miss[TopK] = topk;
    miss[StateRows] = miss[OwnerRows] = owners;
    miss[Hot] = hot;
    miss[BankWidth] = width;
    miss[RequestRows] = table.size(0);
    miss[TableWidth] = table.size(1);
    miss[TableStride] = table.stride(0);
    miss[HotBlock] = geometry[kHotBlock];
    miss[AttentionStride] = geometry[kAttentionStride];
    miss[AttentionCapacity] = geometry[kAttentionCapacity];
    miss[MaxUnion] = geometry[kMaxUnion];
    miss[TagStride] = tags.stride(0);
    miss[LruStride] = scratch[kLru].stride(0);
    miss[PlanStride] = scratch[kPlan].stride(0);

    // Fallback header, followed by the old arch22 resolver pointer and geometry layouts.
    // The reverse fallback launch uses the stats slot for the combined counters.
    const auto u64 = [](int64_t value) { return static_cast<uint64_t>(value); };
    const std::array<uint64_t, kFallbackWords> fallback{
        miss[Result], miss[Groups], miss[Reverse], miss[OwnerRows], miss[BankWidth],
        address(logical), address(requests), address(states), address(source), address(resident),
        miss[HotTable], miss[Tags], miss[Lru], address(scratch[kVirtual]), miss[Attention], miss[Plan],
        0, 0, 0, 0, 0, stats ? address(*stats) : 0, address(scratch[kFallbackStatus]), address(values[kValidRows]),
        miss[Rows], miss[TopK], miss[Hot], u64(geometry[kHostRows]), u64(logical.stride(0)),
        u64(states.numel()), miss[StateRows], u64(source.size(0)), u64(source.size(1)), u64(source.stride(0)),
        u64(geometry[kSourceBlock]), u64(resident.size(0)), u64(resident.size(1)), u64(resident.stride(0)),
        u64(geometry[kResidentBlock]), u64(geometry[kResidentNull]), miss[HotBlock], miss[TableStride],
        u64(scratch[kAttention].stride(0)), miss[AttentionStride], 1, miss[MaxUnion],
        fallback_hash_size(hot, geometry[kMaxUnion]), miss[AttentionCapacity], 0, kOverlapBitmapMode,
    };
    const auto hit_slots = bytes(values[kHitSlots]);
    const auto row_owners = bytes(values[kRowOwners]);
    const auto groups = bytes(values[kGroups]);
    const auto planes = bytes(scratch[kPlanes]);
    const auto flags = bytes(scratch[kFlags]);
    at_npu::native::OpCommand cmd;
    cmd.Name("HisparseDeviceResolveA3");
    cmd.SetCustomHandler([=]() -> int {
        // Launch arguments are copied by value into each captured task.
        hisparse_launch_dynamic_hit_marks(rows, owners, stream, hit_slots, row_owners, groups, planes, flags);
        hisparse_launch_miss_resolver(rows, stream, miss.data());
        hisparse_launch_device_fallback(rows, stream, fallback.data());
        return 0;
    });
    cmd.Run();
}

}  // namespace
}  // namespace vllm_ascend::hisparse

TORCH_LIBRARY_FRAGMENT(_C_ascend, ops)
{
    ops.def("hisparse_device_resolve_a3(Tensor[] values, Tensor(a!)[] scratch, int[] geometry, "
            "Tensor(b!)? stats=None) -> ()");
    ops.impl("hisparse_device_resolve_a3", c10::DispatchKey::PrivateUse1, &vllm_ascend::hisparse::device_resolve_a3);
    ops.impl("hisparse_device_resolve_a3", c10::DispatchKey::Meta,
             [](at::TensorList, at::TensorList, at::IntArrayRef, const std::optional<at::Tensor>&) {});
}

#endif  // VLLM_ASCEND_ENABLE_SPARSE_KV_OFFLOAD

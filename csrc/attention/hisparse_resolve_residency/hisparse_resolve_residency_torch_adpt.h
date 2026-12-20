// SPDX-License-Identifier: Apache-2.0
#ifndef HISPARSE_RESOLVE_RESIDENCY_TORCH_ADPT_H
#define HISPARSE_RESOLVE_RESIDENCY_TORCH_ADPT_H

#include <ATen/ATen.h>
#include <dlfcn.h>
#include <string>

#include <acl/acl_base_rt.h>
#include <tiling/platform/platform_ascendc.h>

#include "op_kernel/resolver_scratch.h"

namespace vllm_ascend::hisparse {

// Symbol lookup can search several OPP installations. Require the marker
// and both halves of the selected ACLNN entry to come from the same library.
inline bool resolver_supports_plan()
{
    static const bool supported = [] {
        Dl_info marker{}, query{}, run{};
        auto lookup = [](const char* name, Dl_info& info) {
            void* addr = GetOpApiFuncAddr(name);
            return addr != nullptr && dladdr(addr, &info) != 0;
        };
        return lookup("vllmAscendHisparsePlanV1", marker) &&
               lookup("aclnnHisparseResolveResidencyGetWorkspaceSize", query) &&
               lookup("aclnnHisparseResolveResidency", run) &&
               marker.dli_fbase == query.dli_fbase && marker.dli_fbase == run.dli_fbase;
    }();
    return supported;
}

inline bool is_arch22_soc()
{
    // Match TileResolve's platform_ascendc::SocVersion whitelist (ASCEND910B / ASCEND910_93).
    static const bool cached = []() -> bool {
        const char* socName = aclrtGetSocName();
        auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance(socName);
        if (platform != nullptr) {
            const auto socVersion = platform->GetSocVersion();
            return socVersion == platform_ascendc::SocVersion::ASCEND910B ||
                   socVersion == platform_ascendc::SocVersion::ASCEND910_93;
        }
        return (socName == nullptr) || (std::string(socName).find("Ascend950") == std::string::npos);
    }();
    return cached;
}

inline void validate_resolver_scratch(int64_t hot, int64_t union_rows)
{
    // Fail fast at workspace construction; the tiling stage enforces the same
    // platform-specific UB budget again at launch time. One body serves both
    // targets: the scratch formulas are constexpr and selected by the runtime
    // SoC name, exactly like the tiling dispatch.
    TORCH_CHECK(union_rows > 0 && union_rows <= hot &&
                    hot <= static_cast<int64_t>(kResolverMaxHotSlots),
                "HiSparse union must fit the hot cache and int16 LRU slots");
    uint64_t platform_ub_bytes = 0;
    auto* platform = platform_ascendc::PlatformAscendCManager::GetInstance(aclrtGetSocName());
    TORCH_CHECK(platform != nullptr, "HiSparse failed to query the target UB capacity");
    platform->GetCoreMemSize(platform_ascendc::CoreMemType::UB, platform_ub_bytes);
    const bool arch22 = is_arch22_soc();
    const uint64_t budget = arch22 ? resolver_arch22_ub_budget(platform_ub_bytes)
                                   : resolver_simt_ub_budget(platform_ub_bytes);
    TORCH_CHECK(budget != 0, "HiSparse platform UB does not cover the resolver reserve.");
    const uint64_t minimum_bytes = arch22 ? resolver_arch22_scratch_bytes(hot, union_rows + 1)
                                          : resolver_scratch_bytes(hot, union_rows + 1);
    TORCH_CHECK(minimum_bytes <= budget,
                "HiSparse hot_size=", hot, ", max_union_rows=", union_rows,
                " needs at least ", minimum_bytes,
                " UB bytes; the target allows ", budget,
                ". Lower device_buffer_size or speculative tokens.");
}

/**
 * HiSparse residency resolution. All outputs are caller-owned and mutated in
 * place; the adapter maps the torch op arguments onto a shared ACLNN
 * wrapper signature (inputs, attributes, outputs). Invalidation runs as the
 * shared Triton kernel on every SoC, so it never reaches this aclnn wrapper.
 * The aclnn wrapper selects the arch22 scalar-UB kernel or the A5 SIMT kernel
 * through the registered SoC configs. arch22 stats are accumulated below
 * with INT64 tensor operations; the SIMT kernel accumulates stats inline.
 */
template<bool kOverlap>
inline void resolve_residency(
    const at::Tensor &logical, const at::Tensor &hot_table,
    const std::optional<at::Tensor> &requests, const std::optional<at::Tensor> &states,
    const std::optional<at::Tensor> &source, const std::optional<at::Tensor> &resident,
    const std::optional<at::Tensor> &valid_rows, const at::Tensor &dgi,
    const at::Tensor &lru, const at::Tensor &output, const at::Tensor &resolved,
    const at::Tensor &errors, const std::optional<at::Tensor> &attention,
    const std::optional<at::Tensor> &counts, const std::optional<at::Tensor> &swap_host,
    const std::optional<at::Tensor> &swap_device, const std::optional<at::Tensor> &swap_counts,
    const std::optional<at::Tensor> &miss_mask, const std::optional<at::Tensor> &stats,
    int64_t host_rows, int64_t hot_block_size, int64_t source_block_size,
    int64_t resident_block_size, int64_t resident_null_block,
    int64_t attention_block_stride, int64_t union_rows, int64_t attention_capacity)
{
    const int64_t topk = logical.size(1);
    // EXEC_NPU_CMD binds arguments to non-const lvalue references, so every
    // argument must be a named local instead of a temporary.
    const at::Tensor requests_t = requests.value_or(at::Tensor());
    const at::Tensor states_t = states.value_or(at::Tensor());
    const at::Tensor source_t = source.value_or(at::Tensor());
    const at::Tensor resident_t = resident.value_or(at::Tensor());
    const at::Tensor valid_rows_t = valid_rows.value_or(at::Tensor());
    const at::Tensor attention_t = attention.value_or(at::Tensor());
    const at::Tensor counts_t = counts.value_or(at::Tensor());
    const at::Tensor swap_host_t = swap_host.value_or(at::Tensor());
    const at::Tensor swap_device_t = swap_device.value_or(at::Tensor());
    const at::Tensor swap_counts_t = swap_counts.value_or(at::Tensor());
    const at::Tensor miss_mask_t = miss_mask.value_or(at::Tensor());
    const at::Tensor stats_t = stats.value_or(at::Tensor());
    const int64_t logical_stride = logical.stride(0);
    const int64_t source_stride = source ? source->stride(0) : 0;
    const int64_t resident_stride = resident ? resident->stride(0) : 0;
    const int64_t hot_table_stride = hot_table.stride(0);
    const int64_t attention_stride = attention ? attention->stride(0) : topk;
    const int64_t counts_stride = counts ? counts->stride(0) : 1;
    const int64_t miss_mask_bytes = kOverlap ? kRefillPlanMode :
        static_cast<int64_t>(miss_mask.has_value() && miss_mask->element_size() == 1);
    const bool arch22 = is_arch22_soc();
    if constexpr (kOverlap) {
        TORCH_CHECK(resolver_supports_plan(), "Rebuild the HiSparse OPP to enable refill plans");
        const bool has_swap = swap_host_t.defined();
        TORCH_CHECK(has_swap == swap_device_t.defined() && has_swap == swap_counts_t.defined(),
                    "HiSparse overlap requires all three compact swap outputs together");
        TORCH_CHECK(!arch22 && attention_capacity > 0 && attention_t.defined() && !miss_mask_t.defined() &&
                    resolved.is_contiguous() && resolved.scalar_type() == at::kInt &&
                    resolved.dim() == 2 && resolved.size(0) == logical.size(0) &&
                    is_overlap_bitmap_width(topk, resolved.size(1)),
                    "HiSparse overlap requires A5 compact attention and a contiguous K + 8 bitmap plan");
    }
    const bool may_alloc_coop_workspace =
        hot_block_size == static_cast<int64_t>(kResolverArch22FastBlockSize) &&
        source_block_size == static_cast<int64_t>(kResolverArch22FastBlockSize) &&
        resident_block_size == static_cast<int64_t>(kResolverArch22FastBlockSize) &&
        topk >= static_cast<int64_t>(kResolverArch22VecChunk) &&
        (topk % static_cast<int64_t>(kResolverArch22VecChunk) == 0) &&
        dgi.size(1) >= static_cast<int64_t>(kResolverArch22VecChunk) &&
        (dgi.size(1) % static_cast<int64_t>(kResolverArch22VecChunk) == 0) &&
        source.has_value() && resident.has_value() &&
        attention.has_value() && swap_host.has_value() && !miss_mask.has_value() &&
        resident_null_block >= 0 &&
        resident_null_block < static_cast<int64_t>(kResolverFp32ExactLimit);
    if (arch22 && (stats_t.defined() || may_alloc_coop_workspace)) {
        // Submit queued side-stream waits before EXEC_NPU_CMD or arch22 stats reduction allocates graph temporaries.
        c10_npu::getCurrentNPUStream().stream();
    }
    EXEC_NPU_CMD(
        aclnnHisparseResolveResidency,
        logical, hot_table,
        requests_t, states_t,
        source_t, resident_t,
        valid_rows_t,
        host_rows, hot_block_size, source_block_size, resident_block_size,
        resident_null_block, attention_block_stride, union_rows, attention_capacity,
        logical_stride, source_stride,
        resident_stride, hot_table_stride,
        attention_stride, counts_stride,
        miss_mask_bytes,
        dgi, lru, output, resolved, errors,
        attention_t, counts_t,
        swap_host_t, swap_device_t,
        swap_counts_t, miss_mask_t,
        stats_t);
    if (stats_t.defined() && arch22) {
        // arch22 DMA atomics cannot carry between the words of an INT64 counter.
        // Reduce per-request counts on the same stream, including during replay.
        stats_t.add_(errors.slice(1, 1, 3).sum(at::IntArrayRef{0}, false, at::kLong));
    }
}

}  // namespace vllm_ascend::hisparse

#endif  // HISPARSE_RESOLVE_RESIDENCY_TORCH_ADPT_H

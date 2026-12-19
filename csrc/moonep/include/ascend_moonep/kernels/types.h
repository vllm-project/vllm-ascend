#pragma once

#include <cstdint>

namespace ascend_moonep {

// Shared host/device launch width. Lives here so unity builds of multiple
// kernels do not redefine a file-local kMoonEPAivNum.
inline constexpr uint32_t kMoonEPAivNum = 32;
inline constexpr uint32_t kMoonEPUdmaCombineQpCount = 2;

struct alignas(8) MoonEPCombineTilingData {
    uint32_t rank;              // current rank
    uint32_t world_size;        // EP size
    uint32_t num_tokens;        // S (capacity: tensor sizes / chunk geometry)
    uint32_t hidden;            // H
    uint32_t num_topk;          // K
    uint32_t block_dim;         // fixed 32 AIV (host always writes 32)
    // Weighted Combine receives weights separately. Keep the valid-token field at byte 32.
    uint32_t reserved[2];
    // Zero selects all rows. The symmetric stride stays at num_tokens * num_topk.
    uint32_t num_valid_tokens;
};

struct alignas(8) MoonEPUdmaCombineTilingData {
    uint32_t S;
    uint32_t H;
    uint32_t K;
    uint32_t R;
    uint32_t rank;
    uint32_t reserved;  // Keep the UDMA valid-token field at byte 24.
    // Zero selects all S rows.
    uint32_t num_valid_tokens;
};

struct alignas(8) MoonEPDispatchTilingData {
    uint32_t S;
    uint32_t H;
    uint32_t K;
    uint32_t R;
    uint32_t rank;
    uint32_t with_weights;
    // Zero selects all S rows. Destination offsets always use the S*K stride.
    uint32_t num_valid_tokens;
    // Zero lets the device select the queue count for serial prefetch.
    uint32_t udma_dispatch_qp_count;
};

enum class PlanningLoadStatsBarrierMode : uint8_t {
    kAuto = 0,
    kPush = 1,
    kPull = 2,
};

struct alignas(8) PlanningTilingData {
    uint32_t rank;
    uint32_t world_size;
    uint32_t num_tokens;
    uint32_t num_topk;
    uint32_t num_experts;
    uint32_t num_max_tokens_per_rank;
    uint32_t num_prefetch_slots;
    uint32_t block_dim;
    uint32_t symmetric_tpe_offset;
    uint32_t symmetric_dup_rank_counts_offset;
    uint32_t source_dup_tokens_per_tile;
    uint32_t owner_reduce_tile_elems;
    // Zero selects all rows. Workspace sizes always use num_tokens.
    uint32_t num_valid_tokens;
    // Skip the duplicate exchange and clear both counts when set.
    uint8_t skip_source_dup;
    // All EP ranks must use the same barrier before gathering expert counts.
    PlanningLoadStatsBarrierMode load_stats_barrier_mode;
};

static_assert(sizeof(PlanningTilingData) == 56,
              "PlanningTilingData ABI must remain 56 bytes");

}  // namespace ascend_moonep

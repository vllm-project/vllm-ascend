#ifndef LIM_CACHE_BUDGET_H
#define LIM_CACHE_BUDGET_H

#include <cstdint>
#include "kernel_operator.h"
#include "lim_payload_layout.h"
#include "lim_request_limits.h"

namespace lim_cache_budget {
constexpr uint32_t TOPK = lim_request_limits::TOPK;
constexpr uint32_t BLOCK = lim_request_limits::BLOCK_SIZE;
constexpr uint32_t MAX_CACHE_TOKENS =
    lim_payload_layout::RESIDENT_SLOT / BLOCK * BLOCK;
static_assert(MAX_CACHE_TOKENS < lim_payload_layout::RESIDENT_SLOT,
              "hot slots must stay below reserved payload slots");

// The block table establishes K alignment before this budget check.
__aicore__ inline bool Valid(uint32_t budget, uint32_t prefix, uint32_t routes)
{
    return routes != 0U && budget != 0U &&
        budget <= MAX_CACHE_TOKENS && budget <= prefix &&
        (prefix <= routes * TOPK
            ? budget == prefix : budget >= routes * TOPK);
}
} // namespace lim_cache_budget

#endif

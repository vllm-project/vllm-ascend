#pragma once

#include <cstddef>
#include <cstdint>
#include "../op_kernel/qli_v2_contract.h"
#include "../op_kernel/qlih_tiling.h"

namespace qlih {
enum Input : size_t {
    WEIGHTS, QUERY_SCALE, QUERY, KEY_SCALE, KEY, INDEX_TABLE,
    RESIDENT_TABLE, HOT_TABLE, QUERY_ENDS, KEY_LENGTHS, VALID_ROWS,
    FIRST_FILL, POOL_ROWS, FORWARD, EPOCHS, ROW_STATE, EVICT_SLOTS,
    EVICT_COUNTS, USED_BITMAP, SLOT_SRC_POOL, INPUT_COUNT
};
enum Output : size_t {
    BITMAP_OUT, SCORE_KEYS, SNAPSHOT, TOPK_SRC, TOPK_DST,
    TOPK_COUNTS, MISS_SRC, MISS_DST, MISS_COUNTS, OUTPUT_COUNT
};
enum Attr : size_t { KV_BLOCK_SIZE, NULL_BLOCK, KEY_STRIDE, SCALE_STRIDE, WEIGHT_STRIDE, STAGE };
constexpr int64_t MAX_PLAN = 32768;
constexpr int64_t MAX_SOURCE = 1 << 21;
} // namespace qlih

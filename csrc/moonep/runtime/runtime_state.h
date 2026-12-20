// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ATen/core/dispatch/Dispatcher.h>
#include <cstdint>
#include <tuple>

namespace ascend_moonep {

struct RuntimeState {
    int64_t rank;
    int64_t world_size;
    int64_t dispatch_qp_count;
    int64_t prefetch_qp;
};

// Cache the query handle only. SHMEM can be finalized and initialized again.
inline RuntimeState ReadRuntimeState() {
    using Result = std::tuple<int64_t, int64_t, int64_t, int64_t>;
    static const auto query = c10::Dispatcher::singleton()
        .findSchemaOrThrow("_moonep_runtime::communication_state", "").typed<Result()>();
    auto [rank, world_size, dispatch_qps, prefetch_qp] = query.call();
    return {rank, world_size, dispatch_qps, prefetch_qp};
}

}  // namespace ascend_moonep

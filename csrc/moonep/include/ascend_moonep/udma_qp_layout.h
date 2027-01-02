#pragma once

#include <cstdint>
#include <stdexcept>

namespace ascend_moonep {

// Immutable after SHMEM initialization. Queue capacity and dispatch fan-out
// are independent: allocating a prefetch queue must not add a dispatch writer.
struct UdmaQpLayout {
    uint32_t qp_count = 0;
    uint32_t dispatch_qp_count = 0;  // Zero lets the device select the fan-out.
    int32_t prefetch_qp = -1;       // Serial prefetch uses the default queue.
};

inline UdmaQpLayout MakeUdmaQpLayout(
    bool enable_udma, uint32_t requested_qp_count, bool prefetch_overlap) {
    if (!enable_udma) {
        if (prefetch_overlap) {
            throw std::invalid_argument("UDMA prefetch overlap requires enable_udma=true");
        }
        return {};
    }
    const uint32_t count = requested_qp_count == 0 ? 2 : requested_qp_count;
    if (!prefetch_overlap) {
        return {count, 0, -1};
    }
    if (count == 2) {
        return {3, 2, 2};  // Dispatch: 0/1; prefetch: 2.
    }
    if (count == 6) {
        return {6, 4, 3};  // Dispatch: 0/1/2/4; prefetch: 3.
    }
    throw std::invalid_argument(
        "UDMA prefetch overlap supports a base qp_count of 2 (or 0) or 6");
}

inline bool SameUdmaQpLayout(const UdmaQpLayout& a, const UdmaQpLayout& b) {
    return a.qp_count == b.qp_count &&
           a.dispatch_qp_count == b.dispatch_qp_count &&
           a.prefetch_qp == b.prefetch_qp;
}

}  // namespace ascend_moonep

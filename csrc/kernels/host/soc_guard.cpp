// SPDX-License-Identifier: Apache-2.0

#include <atomic>

#include "acl/acl_rt.h"

namespace {
// The kernel library constructor runs before the Python extension initializer.
std::atomic<bool> soc_query_failed{false};
}

extern "C" const char* __real_aclrtGetSocName();

extern "C" const char* __wrap_aclrtGetSocName() {
    const char* soc_name = __real_aclrtGetSocName();
    if (soc_name == nullptr) {
        soc_query_failed.store(true, std::memory_order_relaxed);
        // CANN's generated registration code constructs a std::string from
        // this result. An empty name safely fails its SoC compatibility check.
        return "";
    }
    return soc_name;
}

extern "C" __attribute__((visibility("default"))) bool direct_kernel_soc_query_failed() noexcept {
    return soc_query_failed.load(std::memory_order_relaxed);
}

// SPDX-License-Identifier: Apache-2.0
#include <cassert>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "../op_api/storage_bounds.h"
#define __aicore__
#include "../op_kernel/arch35/routed_row_bounds.h"
#undef __aicore__

struct Counts {
    std::vector<int64_t> values;
    int64_t GetValue(uint64_t index) const { return values.at(index); }
};

int main(int argc, char** argv)
{
    assert(argc == 2);
    if (std::string(argv[1]) == "storage") {
        auto check = [](std::vector<int64_t> dims, std::vector<int64_t> strides, int64_t offset, uint64_t storage) {
            return gmm::CheckViewStorageBounds(dims.data(), strides.data(), dims.size(), offset, storage);
        };
        assert(check({2, 3}, {3, 1}, 0, 6));
        assert(check({2, 3}, {3, 1}, 2, 8));
        assert(!check({2, 3}, {3, 1}, 2, 7));
        assert(check({2, 3}, {4, 1}, 0, 7));
        assert(!check({2, 3}, {4, 1}, 0, 6));
        assert(check({0, 64}, {64, 1}, 0, 0));
        assert(check({0, 64}, {64, 1}, 8, 8));
        assert(!check({0, 64}, {64, 1}, 9, 8));
        assert(!check({2, -1}, {1, 1}, 0, 8));
        assert(!check({2, 3}, {-3, 1}, 0, 8));
        assert(!check({2, 3}, {3, 1}, -1, 8));
        assert(!check({std::numeric_limits<int64_t>::max(), 3},
                      {std::numeric_limits<int64_t>::max(), 1}, 0, std::numeric_limits<uint64_t>::max()));
        assert(check({}, {}, 0, 1));
        assert(!check({}, {}, 0, 0));
    } else {
        assert(std::string(argv[1]) == "routes");
        auto check = [](std::vector<int64_t> values, uint64_t capacity, bool expected, uint64_t total) {
            Counts counts{values};
            uint64_t liveRows = 999;
            bool valid = MixedW2W4GroupedMatmulSwigluQuantDownWeightNz::CheckRoutedRowBounds(
                counts, values.size(), capacity, liveRows);
            assert(valid == expected);
            if (valid) { assert(liveRows == total); }
        };
        check({3, 1, 0, 2}, 6, true, 6);
        check({3, 1, 0, 2}, 8, true, 6);
        check({0, 0, 0, 0}, 8, true, 0);
        check({0, 0, 0, 0}, 0, true, 0);
        check({0, -1, 2, 0}, 8, false, 0);
        check({3, 1, 0, 2}, 5, false, 0);
        check({1, 0}, 0, false, 0);
        check({std::numeric_limits<int64_t>::max(), 1},
              static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), false, 0);
        check({std::numeric_limits<int64_t>::min()}, 8, false, 0);
    }
}

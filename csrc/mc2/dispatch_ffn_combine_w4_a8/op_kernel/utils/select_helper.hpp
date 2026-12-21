#ifndef SELECT_HELPER_HPP
#define SELECT_HELPER_HPP

#include "catlass/layout/layout.hpp"
using namespace AscendC;
using namespace Catlass;

template <typename Layout, typename ElementType, typename = void>
struct LayoutBInitializer {
    CATLASS_DEVICE
    static Layout create(uint32_t k, uint32_t n) {
        return Layout{k, n};
    }
};

template <typename Layout, typename ElementType>
struct LayoutBInitializer<Layout, ElementType,
    std::enable_if_t<std::is_same_v<Layout, layout::zN>>
> {
    CATLASS_DEVICE
    static Layout create(uint32_t k, uint32_t n) {
        return Layout::template MakeLayout<ElementType>(k, n);
    }
};

template <>
struct LayoutBInitializer<layout::nZ, AscendC::int4b_t> {
    CATLASS_DEVICE
    static layout::nZ create(uint32_t k, uint32_t n) {
        // GM order in INT4 elements: [N / panel, K / c0, panel, c0].
        // GetOffset advances by a whole panel along N and one 32-byte row per column.
        constexpr uint32_t c0 = 64;
        constexpr uint32_t panel = W4A8_PANEL_N;
        return {k, n, c0, k / c0, panel, n / panel, 1, panel * c0, c0, static_cast<int64_t>(k) * panel};
    }
};
#endif // SELECT_HELPER_HPP
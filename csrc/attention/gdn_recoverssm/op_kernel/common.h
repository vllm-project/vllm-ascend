// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include "kernel_operator.h"
#include "../gdn_recoverssm_constants.h"
#include "../../../kernels/types.h"

namespace gdn_recoverssm {

// Fixed layouts are never instantiated. Use the same C++ layout for InitBuffer and its views.
#define GDN_UB_VIEW(buffer, layout, field) \
    (buffer).GetWithOffset<std::remove_extent_t<decltype(layout::field)>>( \
        std::extent_v<decltype(layout::field)>, offsetof(layout, field))

__aicore__ inline bool NeedsBoundary(int64_t page, int64_t dst, int32_t prefix, int32_t count, int64_t null_page)
{
    return page > null_page && (page != dst || prefix != count);
}

template <typename T>
__aicore__ inline void LoadRows(AscendC::LocalTensor<T> dst, AscendC::GlobalTensor<T> src,
                                uint32_t width, uint16_t rows = 1, uint32_t gap = 0)
{
    AscendC::DataCopyPad(dst, src, AscendC::DataCopyExtParams(rows, width * sizeof(T), gap * sizeof(T), 0, 0),
                         AscendC::DataCopyPadExtParams<T>(false, 0, 0, 0));
}

}  // namespace gdn_recoverssm

// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __has_include("../../../attn_res_fwd/op_kernel/arch35/attn_res_fwd_reload.h")
#include "../../../attn_res_fwd/op_kernel/arch35/attn_res_fwd_reload.h"
#include "../../../attn_res_fwd/op_kernel/arch35/attn_res_fwd_resident.h"
#include "../../../attn_res_fwd/op_kernel/arch35/attn_res_fwd_cooperative.h"
#include "../../../attn_res_fwd/op_kernel/arch35/attn_res_fwd_token_group.h"
#include "../../../attn_res_fwd/op_kernel/tiling_key_attn_res_fwd.h"
#else
// The installed AscendC source package flattens the op_kernel directory.
#include "../../attn_res_fwd/arch35/attn_res_fwd_reload.h"
#include "../../attn_res_fwd/arch35/attn_res_fwd_resident.h"
#include "../../attn_res_fwd/arch35/attn_res_fwd_cooperative.h"
#include "../../attn_res_fwd/arch35/attn_res_fwd_token_group.h"
#include "../../attn_res_fwd/tiling_key_attn_res_fwd.h"
#endif

namespace AttnResFwd {

template <typename D_IN, typename InputQueue>
__aicore__ inline LocalTensor<D_IN> LoadExpertRow(InputQueue &queue, const GlobalTensor<D_IN> &src,
                                                 uint64_t offset, uint32_t count)
{
    auto in = queue.template AllocTensor<D_IN>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(D_IN)), 0, 0, 0};
    DataCopyPadExtParams<D_IN> pad{false, 0, 0, 0};
    DataCopyPad(in, src[offset], copy, pad);
    queue.EnQue(in);
    return queue.template DeQue<D_IN>();
}

template <typename D_IN, typename InputQueue>
__aicore__ inline void PrepareExpertPrefix(InputQueue &queue, const GlobalTensor<D_IN> &prefix,
                                          const GlobalTensor<D_IN> &shared, const GlobalTensor<D_IN> &routed,
                                          uint64_t offset, uint32_t count, const LocalTensor<D_IN> &result)
{
    auto row = LoadExpertRow(queue, shared, offset, count);
    constexpr uint32_t step = 256U / sizeof(D_IN);
    constexpr uint32_t maxRepeats = 255;
    uint32_t offsetInRow = 0;
    uint32_t remaining = count;
    while (remaining >= step) {
        const uint32_t repeats = remaining / step > maxRepeats ? maxRepeats : remaining / step;
        Copy(result[offsetInRow], row[offsetInRow], static_cast<uint64_t>(step),
             static_cast<uint8_t>(repeats), {1, 1, 8, 8});
        offsetInRow += repeats * step;
        remaining -= repeats * step;
    }
    if (remaining != 0) {
        Copy(result[offsetInRow], row[offsetInRow], static_cast<uint64_t>(remaining), 1, {1, 1, 8, 8});
    }
    PipeBarrier<PIPE_V>();
    queue.FreeTensor(row);

    row = LoadExpertRow(queue, routed, offset, count);
    // Round the expert sum to BF16 before adding it to the previous prefix.
    RegBase::AddB16(result, row, count);
    PipeBarrier<PIPE_V>();
    queue.FreeTensor(row);

    row = LoadExpertRow(queue, prefix, offset, count);
    RegBase::AddB16<true>(result, row, count);
    PipeBarrier<PIPE_V>();
    queue.FreeTensor(row);
}

template <typename D_IN>
class ExpertPrefixLoader {
public:
    static constexpr bool kEnabled = true;

    __aicore__ inline void InitPrefixLoader(GM_ADDR routed)
    {
        routed_.SetGlobalBuffer(reinterpret_cast<__gm__ D_IN *>(routed));
    }

    template <typename InputQueue>
    __aicore__ inline void LoadPrefix(InputQueue &queue, const GlobalTensor<D_IN> &prefix,
        const GlobalTensor<D_IN> &shared, uint64_t offset, uint32_t count, const LocalTensor<D_IN> &result)
    {
        PrepareExpertPrefix(queue, prefix, shared, routed_, offset, count, result);
    }

private:
    GlobalTensor<D_IN> routed_;
};
} // namespace AttnResFwd

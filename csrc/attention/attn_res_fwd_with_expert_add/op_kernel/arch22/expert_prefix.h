// SPDX-License-Identifier: Apache-2.0
#pragma once

#if __has_include("../../../attn_res_fwd/op_kernel/arch22/attn_res_fwd_reload.h")
#include "../../../attn_res_fwd/op_kernel/arch22/attn_res_fwd_reload.h"
#include "../../../attn_res_fwd/op_kernel/arch22/attn_res_fwd_resident.h"
#include "../../../attn_res_fwd/op_kernel/arch22/attn_res_fwd_cooperative.h"
#include "../../../attn_res_fwd/op_kernel/arch22/attn_res_fwd_token_group.h"
#include "../../../attn_res_fwd/op_kernel/tiling_key_attn_res_fwd.h"
#else
// The installed AscendC source package flattens the op_kernel directory.
#include "../../attn_res_fwd/arch22/attn_res_fwd_reload.h"
#include "../../attn_res_fwd/arch22/attn_res_fwd_resident.h"
#include "../../attn_res_fwd/arch22/attn_res_fwd_cooperative.h"
#include "../../attn_res_fwd/arch22/attn_res_fwd_token_group.h"
#include "../../attn_res_fwd/tiling_key_attn_res_fwd.h"
#endif

namespace AttnResFwd {

template <typename D_IN, typename InputQueue>
__aicore__ inline void LoadRowAsFloat(InputQueue &inQueue, const GlobalTensor<D_IN> &src, uint64_t offset,
                                     const LocalTensor<float> &dst, uint32_t count)
{
    auto in = inQueue.template AllocTensor<D_IN>();
    DataCopyExtParams copy{1, static_cast<uint32_t>(count * sizeof(D_IN)), 0, 0, 0};
    DataCopyPadExtParams<D_IN> pad{false, 0, 0, 0};
    DataCopyPad(in, src[offset], copy, pad);
    inQueue.EnQue(in);
    in = inQueue.template DeQue<D_IN>();
    Cast(dst, in, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    inQueue.FreeTensor(in);
}

template <typename D_IN, typename InputQueue>
__aicore__ inline void PrepareExpertPrefix(InputQueue &inQueue, const GlobalTensor<D_IN> &prefix,
                                            const GlobalTensor<D_IN> &shared, const GlobalTensor<D_IN> &routed,
                                            uint64_t offset, uint32_t count, const LocalTensor<D_IN> &result,
                                            const LocalTensor<float> &row, const LocalTensor<float> &scratch)
{
    LoadRowAsFloat(inQueue, shared, offset, row, count);
    LoadRowAsFloat(inQueue, routed, offset, scratch, count);
    Add(row, row, scratch, count);
    PipeBarrier<PIPE_V>();
    // The original MoE add wrote a BF16 temporary before the prefix add.
    Cast(result, row, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
    Cast(scratch, result, RoundMode::CAST_NONE, count);
    LoadRowAsFloat(inQueue, prefix, offset, row, count);
    Add(row, row, scratch, count);
    PipeBarrier<PIPE_V>();
    Cast(result, row, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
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
        const GlobalTensor<D_IN> &shared, uint64_t offset, uint32_t count, const LocalTensor<D_IN> &result,
        const LocalTensor<float> &row, const LocalTensor<float> &scratch)
    {
        PrepareExpertPrefix(queue, prefix, shared, routed_, offset, count, result, row, scratch);
    }

private:
    GlobalTensor<D_IN> routed_;
};
} // namespace AttnResFwd

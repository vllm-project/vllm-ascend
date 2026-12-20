// SPDX-License-Identifier: Apache-2.0
// Adapted for QLIH from nanovllm-DSA-offload-A5/csrc/lim at 06bfd79.
#ifndef VLLM_HISPARSE_QLIH_QLI_V2_LD_H
#define VLLM_HISPARSE_QLIH_QLI_V2_LD_H

#include "kernel_operator.h"
#include "qli_v2_contract.h"
#include "qli_v2_ub.h"
#include "qli_v2_sync.h"
#include "qli_v2_topk_vf.h"

namespace qlih {

class QliV2Ld {
public:
    __aicore__ inline void Init(const AscendC::LocalTensor<uint8_t> &arena)
    {
        scores_ = arena[LD_SCORES_OFFSET].template ReinterpretCast<uint16_t>();
        payload_ = arena[LD_PAYLOAD_OFFSET].template ReinterpretCast<uint32_t>();
        tmp_ = arena[LD_TMP_OFFSET].template ReinterpretCast<uint16_t>();
        selectedScores_ = arena[LD_SELECTED_SCORES_OFFSET].template ReinterpretCast<uint16_t>();
        selectedPayload_ = arena[LD_SELECTED_PAYLOAD_OFFSET].template ReinterpretCast<int32_t>();
        histogram_ = arena[LD_HIST_OFFSET].template ReinterpretCast<uint32_t>();
        high_ = arena[LD_HIGH_OFFSET].template ReinterpretCast<uint32_t>();
        low_ = arena[LD_LOW_OFFSET].template ReinterpretCast<uint32_t>();
        rank_ = arena[LD_KTH_OFFSET].template ReinterpretCast<uint32_t>();
    }

    __aicore__ inline void MergeRow(
        const AscendC::GlobalTensor<uint32_t> &partialPayload,
        const AscendC::GlobalTensor<uint16_t> &partialScores,
        uint32_t partialBase, uint32_t partialCount,
        uint32_t queryTile, uint32_t row)
    {
        if (partialCount == 0U) {
            AscendC::Duplicate(selectedPayload_, -1, TOPK);
            AscendC::Duplicate(selectedScores_, static_cast<uint16_t>(0), TOPK);
            AscendC::PipeBarrier<PIPE_V>();
            return;
        }
        uint32_t carry = 0U;
        for (uint32_t partStart = 0U; partStart < partialCount;
             partStart += PARTIAL_TOPK_PARTS_PER_ITERATION) {
            uint32_t count = partialCount - partStart;
            if (count > PARTIAL_TOPK_PARTS_PER_ITERATION) {
                count = PARTIAL_TOPK_PARTS_PER_ITERATION;
            }
            if (carry != 0U) {
                AscendC::DataCopy(scores_, selectedScores_, TOPK);
                AscendC::DataCopy(payload_, selectedPayload_.template ReinterpretCast<uint32_t>(), TOPK);
                AscendC::PipeBarrier<PIPE_V>();
            }
            SyncLocalPipe<AscendC::HardEvent::V_MTE2>(AscendC::HardEvent::V_MTE2);
            for (uint32_t part = 0U; part < count; ++part) {
                const uint64_t source =
                    (static_cast<uint64_t>(partialBase + partStart + part) * queryTile + row) * TOPK;
                const uint32_t destination = carry + part * TOPK;
                AscendC::DataCopyExtParams scoreCopy{1U, TOPK * sizeof(uint16_t), 0U, 0U, 0U};
                AscendC::DataCopyExtParams payloadCopy{1U, TOPK * sizeof(uint32_t), 0U, 0U, 0U};
                AscendC::DataCopyPadExtParams<uint16_t> scorePad{false, 0U, 0U, 0U};
                AscendC::DataCopyPadExtParams<uint32_t> payloadPad{false, 0U, 0U, 0U};
                AscendC::DataCopyPad(scores_[destination], partialScores[source], scoreCopy, scorePad);
                AscendC::DataCopyPad(payload_[destination], partialPayload[source], payloadCopy, payloadPad);
            }
            SyncLocalPipe<AscendC::HardEvent::MTE2_V>(AscendC::HardEvent::MTE2_V);
            const uint32_t length = carry + count * TOPK;
            SelectTopK2048(tmp_, selectedScores_, scores_, histogram_, high_, low_, rank_,
                length, partStart + count < partialCount);
            AscendC::PipeBarrier<PIPE_V>();
            GatherSelectedPayload2048(
                (__ubuf__ uint32_t *)selectedPayload_.GetPhyAddr(),
                (__ubuf__ uint32_t *)payload_.GetPhyAddr(),
                (__ubuf__ uint16_t *)tmp_.GetPhyAddr());
            AscendC::PipeBarrier<PIPE_V>();
            carry = TOPK;
        }
    }

    __aicore__ inline AscendC::LocalTensor<int32_t> SelectedPayload() const
    {
        return selectedPayload_;
    }

private:
    AscendC::LocalTensor<uint16_t> scores_;
    AscendC::LocalTensor<uint32_t> payload_;
    AscendC::LocalTensor<uint16_t> tmp_;
    AscendC::LocalTensor<uint16_t> selectedScores_;
    AscendC::LocalTensor<int32_t> selectedPayload_;
    AscendC::LocalTensor<uint32_t> histogram_;
    AscendC::LocalTensor<uint32_t> high_;
    AscendC::LocalTensor<uint32_t> low_;
    AscendC::LocalTensor<uint32_t> rank_;
};

} // namespace qlih

#endif

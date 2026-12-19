// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Publish a BF16 expert-output prefix to SHMEM, with optional tail clearing.
// Local HBM only: no communication, quantization, or weighted arithmetic.
#include <cstdint>
#include "kernel_operator.h"
#include "moonep_combine_publish_tiling.h"

using namespace AscendC;

namespace {
constexpr uint32_t kTileElements = 32768;  // 64 KiB of BF16.
constexpr uint32_t kMaxGroups = 4096;
constexpr uint32_t kElementsPerBlock = 16;

class PublishKernel {
public:
    __aicore__ inline void Run(
        GM_ADDR source, GM_ADDR destination, GM_ADDR counts, const MoonepCombinePublishTiling& args) {
        TPipe pipe;
        TBuf<TPosition::VECCALC> row_storage;
        TBuf<TPosition::VECCALC> count_storage;
        pipe.InitBuffer(row_storage, kTileElements * sizeof(bfloat16_t));
        pipe.InitBuffer(count_storage, kMaxGroups * sizeof(int64_t));
        auto local = row_storage.Get<bfloat16_t>();
        auto local_counts = count_storage.Get<int64_t>();
        GlobalTensor<bfloat16_t> input, output;
        GlobalTensor<int64_t> group_counts;
        input.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(source));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(destination));
        int64_t valid_rows = args.source_rows;
        if (args.use_counts != 0U) {
            valid_rows = 0;
            if (args.groups != 0U) {
                group_counts.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(counts));
                DataCopyExtParams copy_counts{1, static_cast<uint32_t>(args.groups * sizeof(int64_t)), 0, 0, 0};
                DataCopyPadExtParams<int64_t> count_padding{false, 0, 0, 0};
                DataCopyPad(local_counts, group_counts, copy_counts, count_padding);
                SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
                for (uint32_t index = 0; index < args.groups; ++index) {
                    valid_rows += local_counts.GetValue(index);
                }
            }
            // Same bounded prefix as where(row_ids < sum(counts), source, 0).
            // Clamping also makes an invalid count incapable of reading past source.
            if (valid_rows < 0) valid_rows = 0;
            if (valid_rows > static_cast<int64_t>(args.source_rows)) {
                valid_rows = args.source_rows;
            }
        }
        const uint64_t valid_elements = static_cast<uint64_t>(valid_rows) * args.hidden;
        const uint64_t total_elements = args.clear_tail
            ? static_cast<uint64_t>(args.destination_rows) * args.hidden
            : valid_elements;
        // MTE2 copies and V zeroing can both overwrite this UB tile. Each
        // producer must wait for the previous MTE3 store before reusing it.
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        for (uint64_t begin = static_cast<uint64_t>(GetBlockIdx()) * kTileElements;
             begin < total_elements;
             begin += static_cast<uint64_t>(args.blocks) * kTileElements) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            const uint32_t elements = static_cast<uint32_t>(
                total_elements - begin < kTileElements
                    ? total_elements - begin : kTileElements);
            const uint32_t copied = begin >= valid_elements ? 0U :
                static_cast<uint32_t>(valid_elements - begin < elements
                    ? valid_elements - begin : elements);
            if (copied != elements) {
                const uint32_t aligned =
                    (elements + kElementsPerBlock - 1U) / kElementsPerBlock * kElementsPerBlock;
                Duplicate(local, static_cast<bfloat16_t>(0.0f), aligned);
                if (copied != 0U) {
                    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                } else {
                    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
                    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
                }
            }
            if (copied != 0U) {
                DataCopyExtParams copy_input{1, static_cast<uint32_t>(copied * sizeof(bfloat16_t)), 0, 0, 0};
                // Padding must be explicit: isPad=false may write unspecified
                // bytes into the final UB block and corrupt an already-zero tail.
                const uint8_t right_padding = static_cast<uint8_t>(
                    (kElementsPerBlock - copied % kElementsPerBlock) % kElementsPerBlock);
                DataCopyPadExtParams<bfloat16_t> input_padding{
                    true, 0, right_padding, static_cast<bfloat16_t>(0.0f)};
                DataCopyPad(local, input[begin], copy_input, input_padding);
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
            }
            DataCopyExtParams copy_output{1, static_cast<uint32_t>(elements * sizeof(bfloat16_t)), 0, 0, 0};
            DataCopyPad(output[begin], local, copy_output);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
};
}  // namespace

extern "C" __global__ __aicore__ void moonep_combine_publish(
    GM_ADDR source, GM_ADDR counts, GM_ADDR destination, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(MoonepCombinePublishTiling);
    GET_TILING_DATA_WITH_STRUCT(MoonepCombinePublishTiling, args, tiling);
    (void)workspace;
    PublishKernel kernel;
    kernel.Run(source, destination, counts, args);
}

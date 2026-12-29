#include "kernel_operator.h"

namespace {

using namespace AscendC;
constexpr uint32_t kTopK = 2048;
constexpr uint32_t kRowsPerCopy = 4;

// Single causal sequence, no score output or index offset. All visible lengths
// are strictly below kTopK. The host must enforce these dispatch constraints.
template <uint32_t RowsPerCopy>
__aicore__ inline void WriteRows(GM_ADDR indices, uint32_t rows, uint32_t firstVisible)
{
    const uint32_t begin = rows * GetBlockIdx() / GetBlockNum();
    const uint32_t end = rows * (GetBlockIdx() + 1) / GetBlockNum();
    GlobalTensor<int32_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(indices), rows * kTopK);
    TPipe pipe;
    TBuf<TPosition::VECCALC> rowBuffer;
    pipe.InitBuffer(rowBuffer, RowsPerCopy * kTopK * sizeof(int32_t));
    auto buffer = rowBuffer.Get<int32_t>();
    for (uint32_t row = begin; row < end; row += RowsPerCopy) {
        const uint32_t count = end - row < RowsPerCopy ? end - row : RowsPerCopy;
        Duplicate(buffer, int32_t{-1}, count * kTopK);
        PipeBarrier<PIPE_V>();
        for (uint32_t lane = 0; lane < count; ++lane) {
            const auto visible = firstVisible + row + lane;
            if (visible != 0) {
                CreateVecIndex(buffer[lane * kTopK], int32_t{0}, visible);
            }
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(output[row * kTopK], buffer, count * kTopK);
        SetFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(0);
    }
}

} // namespace

extern "C" __global__ __aicore__ void qli_prefix_single(GM_ADDR indices, uint32_t rows, uint32_t firstVisible)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    WriteRows<1>(indices, rows, firstVisible);
}

extern "C" __global__ __aicore__ void qli_prefix_batched(GM_ADDR indices, uint32_t rows, uint32_t firstVisible)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    WriteRows<kRowsPerCopy>(indices, rows, firstVisible);
}

extern "C" __global__ __aicore__ void qli_prefix_reuse(GM_ADDR indices, uint32_t rows, uint32_t firstVisible)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace AscendC;
    const uint32_t begin = rows * GetBlockIdx() / GetBlockNum();
    const uint32_t end = rows * (GetBlockIdx() + 1) / GetBlockNum();
    if (begin == end) {
        return;
    }
    GlobalTensor<int32_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(indices), rows * kTopK);
    TPipe pipe;
    TBuf<TPosition::VECCALC> rowBuffer;
    pipe.InitBuffer(rowBuffer, kTopK * sizeof(int32_t));
    auto buffer = rowBuffer.Get<int32_t>();
    Duplicate(buffer, int32_t{-1}, kTopK);
    PipeBarrier<PIPE_V>();
    const uint32_t maxVisible = firstVisible + end - 1;
    if (maxVisible != 0) {
        CreateVecIndex(buffer, int32_t{0}, maxVisible);
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    for (uint32_t row = end; row > begin; --row) {
        DataCopy(output[(row - 1) * kTopK], buffer, kTopK);
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
        if (row > begin + 1) {
            buffer.SetValue(firstVisible + row - 2, int32_t{-1});
            SetFlag<HardEvent::S_MTE3>(0);
            WaitFlag<HardEvent::S_MTE3>(0);
        }
    }
}

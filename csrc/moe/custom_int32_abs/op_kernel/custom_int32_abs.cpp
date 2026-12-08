#include "kernel_operator.h"
using namespace AscendC;
class Int32AbsKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, int64_t total, uint32_t tile) {
        total_ = total; tile_ = tile;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(x), total);
        z_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(z), total);
        pipe_.InitBuffer(xq_, 2, tile * sizeof(int32_t));
        pipe_.InitBuffer(zq_, 2, tile * sizeof(int32_t));
        pipe_.InitBuffer(negative_, tile * sizeof(int32_t));
    }
    __aicore__ inline void Process() {
        const int64_t tasks = total_ == 0 ? 0 : (total_ - 1) / tile_ + 1;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t offset = task * tile_;
            const uint32_t count = total_ - offset > tile_ ? tile_ : total_ - offset;
            auto input = xq_.AllocTensor<int32_t>();
            DataCopyExtParams cp{1, count * static_cast<uint32_t>(sizeof(int32_t)), 0, 0, 0};
            DataCopyPadExtParams<int32_t> pad{false, 0, 0, 0};
            DataCopyPad(input, x_[offset], cp, pad);
            xq_.EnQue(input); input = xq_.DeQue<int32_t>();
            auto output = zq_.AllocTensor<int32_t>();
            auto negative = negative_.Get<int32_t>();
            // A3 supports INT32 Sub and Max. Keep all bits in integer arithmetic.
            // INT32_MIN negates to itself, matching fixed-width torch.abs overflow.
            Duplicate(output, static_cast<int32_t>(0), count);
            PipeBarrier<PIPE_V>();
            Sub(negative, output, input, count);
            PipeBarrier<PIPE_V>();
            Max(output, input, negative, count);
            zq_.EnQue(output); xq_.FreeTensor(input);
            output = zq_.DeQue<int32_t>();
            DataCopyPad(z_[offset], output, cp);
            zq_.FreeTensor(output);
        }
    }
private:
    TPipe pipe_;
    GlobalTensor<int32_t> x_, z_;
    TQue<TPosition::VECIN, 2> xq_;
    TQue<TPosition::VECOUT, 2> zq_;
    TBuf<TPosition::VECCALC> negative_;
    int64_t total_;
    uint32_t tile_;
};
extern "C" __global__ __aicore__ void custom_int32_abs(
    GM_ADDR x, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data, tiling);
    Int32AbsKernel op;
    op.Init(x, z, data.totalLength, data.tileLength);
    op.Process();
}

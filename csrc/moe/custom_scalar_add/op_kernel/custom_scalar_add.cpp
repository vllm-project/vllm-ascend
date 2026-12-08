#include "kernel_operator.h"
using namespace AscendC;
template <typename T> class ScalarAddKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, int64_t total, uint32_t tile, float value) {
        total_ = total; tile_ = tile; value_ = value;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), total);
        z_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z), total);
        pipe_.InitBuffer(xq_, 2, tile * sizeof(T));
        pipe_.InitBuffer(zq_, 2, tile * sizeof(T));
        pipe_.InitBuffer(fp32_, tile * sizeof(float));
    }
    __aicore__ inline void Process() {
        const int64_t tasks = total_ == 0 ? 0 : (total_ - 1) / tile_ + 1;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t offset = task * tile_;
            const uint32_t count = total_ - offset > tile_ ? tile_ : total_ - offset;
            auto input = xq_.AllocTensor<T>();
            DataCopyExtParams cp{1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(input, x_[offset], cp, pad);
            xq_.EnQue(input); input = xq_.DeQue<T>();
            auto output = zq_.AllocTensor<T>();
            if constexpr (IsSameType<T, float>::value) {
                Adds(output, input, value_, count);
            } else {
                auto promoted = fp32_.Get<float>();
                Cast(promoted, input, RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                Adds(promoted, promoted, value_, count);
                PipeBarrier<PIPE_V>();
                Cast(output, promoted, RoundMode::CAST_RINT, count);
            }
            zq_.EnQue(output); xq_.FreeTensor(input);
            output = zq_.DeQue<T>();
            DataCopyPad(z_[offset], output, cp);
            zq_.FreeTensor(output);
        }
    }
private:
    TPipe pipe_;
    GlobalTensor<T> x_, z_;
    TQue<TPosition::VECIN, 2> xq_;
    TQue<TPosition::VECOUT, 2> zq_;
    TBuf<TPosition::VECCALC> fp32_;
    int64_t total_;
    uint32_t tile_;
    float value_;
};
extern "C" __global__ __aicore__ void custom_scalar_add(
    GM_ADDR x, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data, tiling);
    ScalarAddKernel<DTYPE_X> op;
    op.Init(x, z, data.totalLength, data.tileLength, data.value);
    op.Process();
}

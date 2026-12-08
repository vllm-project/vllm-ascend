#include "kernel_operator.h"
using namespace AscendC;
template <typename T> class TensorMulKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                               int64_t total, int64_t width, uint32_t tile, bool broadcast) {
        total_ = total; width_ = width; tile_ = tile; broadcast_ = broadcast;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), total);
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), broadcast ? total / width : total);
        z_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z), total);
        pipe_.InitBuffer(xq_, 2, tile * sizeof(T));
        pipe_.InitBuffer(yq_, 2, tile * sizeof(T));
        pipe_.InitBuffer(zq_, 2, tile * sizeof(T));
        pipe_.InitBuffer(xf_, tile * sizeof(float));
        pipe_.InitBuffer(yf_, tile * sizeof(float));
    }
    __aicore__ inline void Process() {
        if (total_ == 0) return;
        const int64_t chunks = (width_ - 1) / tile_ + 1;
        const int64_t tasks = broadcast_ ? (total_ / width_) * chunks : (total_ - 1) / tile_ + 1;
        for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
            const int64_t row = broadcast_ ? task / chunks : 0;
            const int64_t inner = broadcast_ ? (task % chunks) * tile_ : task * tile_;
            const int64_t offset = broadcast_ ? row * width_ + inner : inner;
            const int64_t left = broadcast_ ? width_ - inner : total_ - offset;
            const uint32_t count = left > tile_ ? tile_ : left;
            auto a = xq_.AllocTensor<T>();
            auto b = yq_.AllocTensor<T>();
            DataCopyExtParams cp{1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(a, x_[offset], cp, pad);
            DataCopyExtParams yp{1, (broadcast_ ? 1U : count) * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            DataCopyPad(b, y_[broadcast_ ? row : offset], yp, pad);
            xq_.EnQue(a); yq_.EnQue(b);
            a = xq_.DeQue<T>(); b = yq_.DeQue<T>();
            auto out = zq_.AllocTensor<T>();
            auto af = xf_.Get<float>(); auto bf = yf_.Get<float>();
            if constexpr (IsSameType<T, float>::value) {
                if (broadcast_) {
                    // Route DMA data through the vector pipeline before scalar consumption,
                    // matching the promotion path and its explicit V -> S dependency.
                    Muls(bf, b, 1.0F, 1);
                    const event_t event = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
                    SetFlag<HardEvent::V_S>(event); WaitFlag<HardEvent::V_S>(event);
                    Muls(out, a, bf.GetValue(0), count);
                } else {
                    Mul(out, a, b, count);
                }
            } else {
                Cast(af, a, RoundMode::CAST_NONE, count);
                Cast(bf, b, RoundMode::CAST_NONE, broadcast_ ? 1 : count);
                PipeBarrier<PIPE_V>();
                if (broadcast_) {
                    const event_t event = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_S));
                    SetFlag<HardEvent::V_S>(event); WaitFlag<HardEvent::V_S>(event);
                    Muls(af, af, bf.GetValue(0), count);
                } else {
                    Mul(af, af, bf, count);
                }
                PipeBarrier<PIPE_V>();
                Cast(out, af, RoundMode::CAST_RINT, count);
            }
            zq_.EnQue(out); xq_.FreeTensor(a); yq_.FreeTensor(b);
            out = zq_.DeQue<T>();
            DataCopyPad(z_[offset], out, cp);
            zq_.FreeTensor(out);
        }
    }
private:
    TPipe pipe_;
    GlobalTensor<T> x_, y_, z_;
    TQue<TPosition::VECIN, 2> xq_, yq_;
    TQue<TPosition::VECOUT, 2> zq_;
    TBuf<TPosition::VECCALC> xf_, yf_;
    int64_t total_, width_;
    uint32_t tile_;
    bool broadcast_;
};
extern "C" __global__ __aicore__ void custom_tensor_mul(
    GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data, tiling);
    TensorMulKernel<DTYPE_X> op;
    op.Init(x, y, z, data.totalLength, data.rowWidth, data.tileLength, data.broadcastRow != 0);
    op.Process();
}

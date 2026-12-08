#include "kernel_operator.h"
using namespace AscendC;
template <typename T>
class IndexSliceKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR z, int64_t rows, int64_t columns,
                               int64_t stride, int64_t offset, uint32_t tile) {
        rows_ = rows; columns_ = columns; stride_ = stride; offset_ = offset; tile_ = tile;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
        z_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(z), rows * columns);
        pipe_.InitBuffer(queue_, 2, tile * sizeof(T));
        if constexpr (sizeof(T) == sizeof(int32_t)) {
            if (columns_ == 1 && stride_ > 0 && stride_ <= UINT32_MAX / sizeof(T)) {
                pipe_.InitBuffer(offsetBuffer_, ROW_TILE * sizeof(uint32_t));
                pipe_.InitBuffer(outQueue_, 2, ROW_TILE * sizeof(T));
                auto offsets = offsetBuffer_.Get<uint32_t>();
                const uint32_t count = rows_ < ROW_TILE ? rows_ : ROW_TILE;
                for (uint32_t i = 0; i < count; ++i) offsets.SetValue(i, i * DMA_BLOCK_BYTES);
                SetFlag<HardEvent::S_V>(0); WaitFlag<HardEvent::S_V>(0);
            }
        }
    }
    __aicore__ inline void Process() {
        if constexpr (sizeof(T) == sizeof(int32_t)) {
            if (columns_ == 1 && stride_ > 0 && stride_ <= UINT32_MAX / sizeof(T)) {
                ProcessColumn();
                return;
            }
        }
        for (int64_t row = 0; row < rows_; ++row) {
            for (int64_t col = 0; col < columns_; col += tile_) {
                const uint32_t count = columns_ - col > tile_ ? tile_ : columns_ - col;
                auto data = queue_.AllocTensor<T>();
                DataCopyExtParams cp{1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> pad{false, 0, 0, 0};
                DataCopyPad(data, x_[offset_ + row * stride_ + col], cp, pad);
                queue_.EnQue(data); data = queue_.DeQue<T>();
                SetFlag<HardEvent::MTE2_MTE3>(0); WaitFlag<HardEvent::MTE2_MTE3>(0);
                DataCopyPad(z_[row * columns_ + col], data, cp);
                SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
                queue_.FreeTensor(data);
            }
        }
    }
private:
    // Batch strided GM reads into padded UB rows, then compact with a vector Gather.
    // One core owns the output, including sub-cache-line tails.
    static constexpr uint32_t DMA_BLOCK_BYTES = 32;
    static constexpr uint32_t ROW_TILE = 256;
    __aicore__ inline void ProcessColumn() {
        for (int64_t row = 0; row < rows_; row += ROW_TILE) {
            const uint32_t count = rows_ - row > ROW_TILE ? ROW_TILE : rows_ - row;
            auto input = queue_.template AllocTensor<T>();
            DataCopyExtParams cp{static_cast<uint16_t>(count), sizeof(T),
                                 static_cast<uint32_t>((stride_ - 1) * sizeof(T)), 0, 0};
            DataCopyPadExtParams<T> pad{false, 0, 0, 0};
            DataCopyPad(input, x_[offset_ + row * stride_], cp, pad);
            queue_.EnQue(input); input = queue_.template DeQue<T>();
            auto output = outQueue_.template AllocTensor<T>();
            Gather(output, input, offsetBuffer_.Get<uint32_t>(), 0, count);
            outQueue_.EnQue(output); output = outQueue_.template DeQue<T>();
            DataCopyExtParams outParams{1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            DataCopyPad(z_[row], output, outParams);
            outQueue_.FreeTensor(output); queue_.FreeTensor(input);
        }
    }
    TPipe pipe_;
    TBuf<TPosition::VECCALC> offsetBuffer_;
    TQue<TPosition::VECOUT, 2> outQueue_;
    TQue<TPosition::VECIN, 2> queue_;
    GlobalTensor<T> x_, z_;
    int64_t rows_, columns_, stride_, offset_;
    uint32_t tile_;
};
extern "C" __global__ __aicore__ void custom_index_slice(
    GM_ADDR x, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data, tiling);
    IndexSliceKernel<DTYPE_X> op;
    op.Init(x, z, data.rows, data.columns, data.rowStride, data.offset, data.tileLength);
    op.Process();
}

#include "kernel_operator.h"
using namespace AscendC;
class RopeCacheIndexKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR positions, GM_ADDR z, int64_t vocabulary,
                               int64_t rowBytes, int64_t count, uint32_t indexTile, uint32_t copyTile) {
        vocabulary_=vocabulary; rowBytes_=rowBytes; count_=count; indexTile_=indexTile; copyTile_=copyTile;
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x),vocabulary*rowBytes);
        positions_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(positions),count);
        z_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(z),count*rowBytes);
        pipe_.InitBuffer(indexQueue_,1,indexTile*sizeof(int64_t));
        pipe_.InitBuffer(copyQueue_,2,copyTile);
    }
    __aicore__ inline void Process() {
        const int64_t tasks=count_==0 ? 0 : (count_-1)/indexTile_+1;
        for (int64_t task=GetBlockIdx(); task<tasks; task+=GetBlockNum()) {
            const int64_t first=task*indexTile_;
            const uint32_t n=count_-first>indexTile_ ? indexTile_ : count_-first;
            auto indices=indexQueue_.AllocTensor<int64_t>();
            DataCopyExtParams icp{1,n*static_cast<uint32_t>(sizeof(int64_t)),0,0,0};
            DataCopyPadExtParams<int64_t> ipad{false,0,0,0};
            DataCopyPad(indices,positions_[first],icp,ipad);
            indexQueue_.EnQue(indices); indices=indexQueue_.DeQue<int64_t>();
            SetFlag<HardEvent::MTE2_S>(0); WaitFlag<HardEvent::MTE2_S>(0);
            for (uint32_t i=0;i<n;++i) {
                int64_t index=indices.GetValue(i); // UB, after the batched DMA and MTE2_S fence.
                if (index < -vocabulary_ || index >= vocabulary_) {
                    Trap(); return; // Never issue a cache DMA for an invalid index.
                }
                if (index<0) index+=vocabulary_;
                for (int64_t col=0;col<rowBytes_;col+=copyTile_) {
                    const uint32_t bytes=rowBytes_-col>copyTile_ ? copyTile_ : rowBytes_-col;
                    auto data=copyQueue_.AllocTensor<uint8_t>();
                    DataCopyExtParams cp{1,bytes,0,0,0};
                    DataCopyPadExtParams<uint8_t> pad{false,0,0,0};
                    DataCopyPad(data,x_[index*rowBytes_+col],cp,pad);
                    copyQueue_.EnQue(data); data=copyQueue_.DeQue<uint8_t>();
                    SetFlag<HardEvent::MTE2_MTE3>(0); WaitFlag<HardEvent::MTE2_MTE3>(0);
                    DataCopyPad(z_[(first+i)*rowBytes_+col],data,cp);
                    SetFlag<HardEvent::MTE3_MTE2>(0); WaitFlag<HardEvent::MTE3_MTE2>(0);
                    copyQueue_.FreeTensor(data);
                }
            }
            indexQueue_.FreeTensor(indices);
        }
    }
private:
    TPipe pipe_;
    TQue<TPosition::VECIN,1> indexQueue_;
    TQue<TPosition::VECIN,2> copyQueue_;
    GlobalTensor<uint8_t> x_,z_;
    GlobalTensor<int64_t> positions_;
    int64_t vocabulary_,rowBytes_,count_;
    uint32_t indexTile_,copyTile_;
};
extern "C" __global__ __aicore__ void custom_rope_cache_index(
    GM_ADDR x, GM_ADDR positions, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(data,tiling);
    RopeCacheIndexKernel op;
    op.Init(x,positions,z,data.vocabulary,data.rowBytes,data.count,data.indexTile,data.copyTile);
    op.Process();
}

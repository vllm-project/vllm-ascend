#pragma once
namespace vllm_ascend {
// TODO(310P): Handle unaligned addresses and partial 32-byte blocks. Plain DataCopy
// can silently drop FP16 tail elements or skip an entire short FP32 shrink row.
template<class T> __aicore__ inline void LoraCopyIn(AscendC::LocalTensor<T> dst, AscendC::GlobalTensor<T> src, uint32_t count) {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    AscendC::DataCopy(dst, src, count);
#else
    if ((count*sizeof(T))%32 == 0 && reinterpret_cast<uint64_t>(src.GetPhyAddr())%32 == 0) {
        AscendC::DataCopy(dst, src, count);
    } else {
        AscendC::DataCopyParams cp{1, static_cast<uint16_t>(count*sizeof(T)), 0, 0};
        AscendC::DataCopyPadParams pad{false,0,0,0};
        AscendC::DataCopyPad(dst,src,cp,pad);
    }
#endif
}
template<class T> __aicore__ inline void LoraCopyOut(AscendC::GlobalTensor<T> dst, AscendC::LocalTensor<T> src, uint32_t count) {
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    AscendC::DataCopy(dst, src, count);
#else
    if ((count*sizeof(T))%32 == 0 && reinterpret_cast<uint64_t>(dst.GetPhyAddr())%32 == 0) {
        AscendC::DataCopy(dst, src, count);
    } else {
        AscendC::DataCopyParams cp{1, static_cast<uint16_t>(count*sizeof(T)), 0, 0};
        AscendC::DataCopyPad(dst,src,cp);
    }
#endif
}
}

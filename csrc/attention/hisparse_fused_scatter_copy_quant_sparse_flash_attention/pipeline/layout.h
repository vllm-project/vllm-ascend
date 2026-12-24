#pragma once
#include "c_api_compat.h"

namespace copy_sfa_pipeline {
constexpr int Cores = 32, Heads = 64, Dim = 576, ValueDim = 512;
constexpr int TopK = 2048, TileRows = 128, RowBytes = 656;
constexpr int RawPitch = 672, KvDepth = 3, L0Depth = 4, DelayDepth = 8;

__aicore__ inline int Min(int a, int b) { return a < b ? a : b; }
__aicore__ inline int Max(int a, int b) { return a > b ? a : b; }

struct QueryRange {
    int begin, end;
    __aicore__ inline QueryRange(int first, int last) : begin(first), end(last) {}
};

template<class T> __aicore__ inline __ubuf__ T* Ub(uint64_t bytes) {
    return (__ubuf__ T*)(uintptr_t)bytes;
}
__aicore__ inline __cbuf__ bfloat16_t* L1(uint64_t bytes) {
    return (__cbuf__ bfloat16_t*)(uintptr_t)bytes;
}
__aicore__ inline __ca__ bfloat16_t* L0a(int slot) {
    return (__ca__ bfloat16_t*)(uintptr_t)(slot * 16384);
}
__aicore__ inline __cb__ bfloat16_t* L0b(int slot) {
    return (__cb__ bfloat16_t*)(uintptr_t)(slot * 16384);
}
__aicore__ inline __cc__ float* L0c(int slot) {
    return (__cc__ float*)(uintptr_t)(slot * 16384);
}

// All addresses are BYTES. P aliases the rope columns after QK has consumed them.
// Keep the 4096-byte bank gap between Q lower and KV lower.
__aicore__ inline __cbuf__ bfloat16_t* Kv(int half, int slot) {
    return L1((half ? 262144 : 36864) + slot * 73728);
}
__aicore__ inline __cbuf__ bfloat16_t* Q(int half) { return L1(half ? 483328 : 0); }
constexpr int ProbabilityOffset = 64 * 512;  // BF16 elements, not bytes
__aicore__ inline __ubuf__ float* Pv(int half) { return Ub<float>(half * 65536); }
__aicore__ inline __ubuf__ float* Scores() { return Ub<float>(131072); }
__aicore__ inline __ubuf__ bfloat16_t* Probability() { return Ub<bfloat16_t>(147456); }
__aicore__ inline __ubuf__ float* MaxState(int slot) { return Ub<float>(155904 + slot * 256); }
__aicore__ inline __ubuf__ float* SumState(int slot) { return Ub<float>(156416 + slot * 256); }
__aicore__ inline __ubuf__ float* Correction(int slot) { return Ub<float>(156928 + slot * 256); }
__aicore__ inline __ubuf__ uint8_t* Raw(int slot) { return Ub<uint8_t>(157696 + slot * 21504); }
__aicore__ inline __ubuf__ bfloat16_t* Dequant(int slot) { return Ub<bfloat16_t>(200704 + slot * 19584); }
__aicore__ inline __ubuf__ uint8_t* RefillBuffer() { return Ub<uint8_t>(239872); }
constexpr int RefillLock = 7;
static_assert(239872 + 16 * RawPitch <= 250624, "refill/output alias overlap");
static_assert(250624 + 1024 <= 256 * 1024, "UB capacity");
static_assert(483328 + 32 * Dim * 2 <= 512 * 1024, "L1 capacity");

// Inter-core tokens: 0..5 KV, 6..11 P, 12/13 PV halves, 14 scores.
// AIC uses both id and id+16 to communicate with its two AIVs.
template<pipe_t Pipe> __aicore__ inline void CubeWait(int id) {
    asc_sync_intra_wait(Pipe, id); asc_sync_intra_wait(Pipe, id + 16);
}
template<pipe_t Pipe> __aicore__ inline void CubeSignal(int id) {
    asc_sync_intra_arrive(Pipe, id); asc_sync_intra_arrive(Pipe, id + 16);
}
__aicore__ inline void InitializeSoc() {
    asc_init();
    asc_set_ctrl(0x1000000000000008ULL | (asc_get_ctrl() & (1ULL << 48)));
    asc_set_gm2l1_loop_size(1, 1); asc_set_gm2ub_loop_size(1, 1); asc_set_ub2gm_loop_size(1, 1);
    asc_set_l0c2gm_config(0, 0, false); asc_set_l0c2gm_nz2nd(0, 0, 0);
    cannbotdsl_92::asc_set_l0c_copy_prequant(0); asc_set_l0c2gm_quant_post(0);
    asc_set_l0c2gm_relu_alpha(0); float alpha = 0; asc_set_l0c2gm_lrelu_alpha(alpha);
    asc_set_l0c2gm_channel_para(0); asc_set_copy_pad_val(uint32_t(0));
    asc_set_ndim_pad_value(uint32_t(0)); asc_set_gm2l1_pad(uint32_t(0));
    asc_set_l13d_padding(uint64_t(0)); asc_set_l12l0_padding_val(uint64_t(0));
}
}  // namespace copy_sfa_pipeline

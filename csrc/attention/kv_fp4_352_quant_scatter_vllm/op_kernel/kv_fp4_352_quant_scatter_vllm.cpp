// Licensed under CANN Open Software License Agreement Version 2.0.
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../kv_fp4_layout.h"

namespace vllm_ascend::kv_fp4 {
using namespace AscendC;
using namespace AscendC::Reg;

constexpr int BATCH_ROWS = 16;
constexpr int FP32_VECTOR = 64;
constexpr int BF16_VECTOR = 128;
constexpr int GROUPS_PER_BEAT = BF16_VECTOR / GROUP_WIDTH;
constexpr uint16_t BF16_ABS = 0x7fff;
constexpr uint32_t BF16_INF = 0x7f80;
constexpr uint32_t FP32_INF = 0x7f800000;
constexpr uint32_t FP32_NAN = 0x7fc00000;
constexpr uint32_t FP32_ABS = 0x7fffffff;
constexpr float MIN_SCALE = 0.001953125f;
constexpr float MAX_E4M3 = 448.0f;
constexpr float MAX_E2M1 = 6.0f;
constexpr CastTrait WIDEN = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait NARROW = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait PACK_E2M1 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__simd_callee__ inline void NormalizeHalf(RegTensor<bfloat16_t> &result,
    __ubuf__ bfloat16_t *input, __ubuf__ float *scales, RegTensor<uint32_t> &groupIndices, MaskReg &mask)
{
    RegTensor<bfloat16_t> values;
    RegTensor<float> fp32, scale, zero;
    MaskReg finite;
    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(values, input);
    Cast<float, bfloat16_t, WIDEN>(fp32, values, mask);
    Gather(scale, scales, groupIndices, mask);
    Duplicate(zero, 0.0f);
    Compare<float, CMPMODE::GT>(finite, scale, zero, mask);
    Div(fp32, fp32, scale, finite);
    Mins(fp32, fp32, MAX_E2M1, finite);
    Maxs(fp32, fp32, -MAX_E2M1, finite);
    Select(fp32, fp32, zero, finite);
    // Every finite BF16 input divided by a positive finite E4M3 scale
    // gives the same E2M1 code after one BF16 narrowing.
    Cast<bfloat16_t, float, NARROW>(result, fp32, mask);
}

template <bool HasRope>
__simd_vf__ inline void QuantizeRows(__ubuf__ bfloat16_t *input, __ubuf__ uint8_t *output,
    __ubuf__ float *scratch, uint16_t rows)
{
    constexpr int inputWidth = LATENT_WIDTH + (HasRope ? ROPE_WIDTH : 0);
    constexpr int outputWidth = NOPE_ROW_BYTES + (HasRope ? ROPE_WIDTH : 0);
    MaskReg bf16Mask = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg fp32Mask = CreateMask<float, MaskPattern::ALL>();
    uint32_t groups = SCALE_BYTES;
    MaskReg groupMask = UpdateMask<float>(groups);
    RegTensor<uint16_t> absMask16, absValues, amax;
    Duplicate(absMask16, BF16_ABS);

    for (uint16_t row = 0; row < rows; ++row) {
        auto *amaxOut = reinterpret_cast<__ubuf__ uint16_t *>(scratch + row * SCALE_BYTES);
        UnalignRegForStore store;
        for (int col = 0; col < LATENT_WIDTH; col += BF16_VECTOR) {
            RegTensor<uint16_t> values;
            LoadAlign(values, reinterpret_cast<__ubuf__ uint16_t *>(input + row * inputWidth + col));
            And(absValues, values, absMask16, bf16Mask);
            ReduceDataBlock<ReduceType::MAX, uint16_t>(amax, absValues, bf16Mask);
            StoreUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(amaxOut, amax, store, GROUPS_PER_BEAT);
        }
        StoreUnAlignPost(amaxOut, store, 0);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<uint32_t> bf16Inf, nanBits;
    RegTensor<float> zero;
    Duplicate(bf16Inf, BF16_INF);
    Duplicate(nanBits, FP32_NAN);
    Duplicate(zero, 0.0f);
    auto &canonicalNan = reinterpret_cast<RegTensor<float> &>(nanBits);
    for (uint16_t row = 0; row < rows; ++row) {
        auto *scales = scratch + row * SCALE_BYTES;
        RegTensor<uint16_t> maxBits;
        RegTensor<float> scale;
        RegTensor<fp8_e4m3fn_t> packed;
        MaskReg poisoned;
        LoadAlign<uint16_t, LoadDist::DIST_UNPACK_B16>(maxBits, reinterpret_cast<__ubuf__ uint16_t *>(scales));
        Compare<uint32_t, CMPMODE::GE>(poisoned, reinterpret_cast<RegTensor<uint32_t> &>(maxBits),
            bf16Inf, groupMask);
        Cast<float, bfloat16_t, WIDEN>(scale, reinterpret_cast<RegTensor<bfloat16_t> &>(maxBits), groupMask);
        Muls(scale, scale, 1.0f / MAX_E2M1, groupMask);
        Mins(scale, scale, MAX_E4M3, groupMask);
        Maxs(scale, scale, MIN_SCALE, groupMask);
        Select(scale, canonicalNan, scale, poisoned);
        Cast<fp8_e4m3fn_t, float, NARROW>(packed, scale, groupMask);
        StoreAlign<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(
            reinterpret_cast<__ubuf__ fp8_e4m3fn_t *>(output + row * outputWidth + PAYLOAD_BYTES), packed, groupMask);

        Cast<float, fp8_e4m3fn_t, WIDEN>(scale, packed, groupMask);
        Select(scale, zero, scale, poisoned);
        StoreAlign(scales, scale, groupMask);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();

    RegTensor<int32_t> lanes;
    RegTensor<uint32_t> groupIndices;
    Arange(lanes, 0);
    ShiftRights(groupIndices, reinterpret_cast<RegTensor<uint32_t> &>(lanes), static_cast<int16_t>(4), fp32Mask);
    for (uint16_t row = 0; row < rows; ++row) {
        auto *in = input + row * inputWidth;
        auto *out = output + row * outputWidth;
        auto *scales = scratch + row * SCALE_BYTES;
        for (int col = 0; col < LATENT_WIDTH; col += BF16_VECTOR) {
            RegTensor<bfloat16_t> lo, hi, dense, unused;
            RegTensor<fp4x2_e2m1_t> packed;
            NormalizeHalf(lo, in + col, scales + col / GROUP_WIDTH, groupIndices, fp32Mask);
            NormalizeHalf(hi, in + col + FP32_VECTOR, scales + (col + FP32_VECTOR) / GROUP_WIDTH,
                groupIndices, fp32Mask);
            DeInterleave(dense, unused, lo, hi);
            Cast<fp4x2_e2m1_t, bfloat16_t, PACK_E2M1>(packed, dense, bf16Mask);
            StoreAlign<int8_t, StoreDist::DIST_PACK4_B32>(reinterpret_cast<__ubuf__ int8_t *>(out + col / 2),
                reinterpret_cast<RegTensor<int8_t> &>(packed), bf16Mask);
        }
        if constexpr (HasRope) {
            RegTensor<bfloat16_t> bf16;
            RegTensor<float> rope;
            RegTensor<uint32_t> absMask32, infin, absRope;
            RegTensor<fp8_e4m3fn_t> packed;
            MaskReg isNan;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(bf16, in + LATENT_WIDTH);
            Cast<float, bfloat16_t, WIDEN>(rope, bf16, fp32Mask);
            Duplicate(absMask32, FP32_ABS);
            Duplicate(infin, FP32_INF);
            And(absRope, reinterpret_cast<RegTensor<uint32_t> &>(rope), absMask32, fp32Mask);
            Compare<uint32_t, CMPMODE::GT>(isNan, absRope, infin, fp32Mask);
            Mins(rope, rope, MAX_E4M3, fp32Mask);
            Maxs(rope, rope, -MAX_E4M3, fp32Mask);
            Select(rope, canonicalNan, rope, isNan);
            Cast<fp8_e4m3fn_t, float, NARROW>(packed, rope, fp32Mask);
            StoreAlign<fp8_e4m3fn_t, StoreDist::DIST_PACK4_B32>(
                reinterpret_cast<__ubuf__ fp8_e4m3fn_t *>(out + NOPE_ROW_BYTES), packed, fp32Mask);
        }
    }
}

template <typename Slot, bool HasRope>
__aicore__ inline void Scatter(GM_ADDR cache, GM_ADDR latent, GM_ADDR rope, GM_ADDR slotMapping,
    const KvFp4352QuantScatterVllmTilingData &data)
{
    constexpr int inputWidth = LATENT_WIDTH + (HasRope ? ROPE_WIDTH : 0);
    constexpr int outputWidth = NOPE_ROW_BYTES + (HasRope ? ROPE_WIDTH : 0);
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<QuePosition::VECCALC> slotsBuffer, scaleBuffer;
    pipe.InitBuffer(inputQueue, 2, BATCH_ROWS * inputWidth * sizeof(bfloat16_t));
    pipe.InitBuffer(outputQueue, 2, BATCH_ROWS * outputWidth);
    pipe.InitBuffer(slotsBuffer, BATCH_ROWS * sizeof(int64_t));
    pipe.InitBuffer(scaleBuffer, BATCH_ROWS * SCALE_BYTES * sizeof(float));
    auto localSlots = slotsBuffer.Get<int64_t>();
    auto scales = scaleBuffer.Get<float>();
    GlobalTensor<bfloat16_t> latentGm, ropeGm;
    GlobalTensor<uint8_t> cacheGm;
    GlobalTensor<Slot> slots;
    latentGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(latent));
    if constexpr (HasRope) {
        ropeGm.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(rope));
    }
    cacheGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(cache));
    slots.SetGlobalBuffer(reinterpret_cast<__gm__ Slot *>(slotMapping));

    int64_t first = GetBlockIdx() * data.rowsPerCore;
    int64_t end = first + data.rowsPerCore;
    end = end < data.inputRows ? end : data.inputRows;
    for (; first < end; first += BATCH_ROWS) {
        const int64_t stop = first + BATCH_ROWS < end ? first + BATCH_ROWS : end;
        auto in = inputQueue.AllocTensor<bfloat16_t>();
        uint16_t rows = 0;
        for (int64_t i = first; i < stop; ++i) {
            const int64_t slot = slots.GetValue(i);
            if (slot < 0 || slot >= data.cacheRows) {
                continue;
            }
            DataCopy(in[rows * inputWidth], latentGm[i * LATENT_WIDTH], LATENT_WIDTH);
            if constexpr (HasRope) {
                DataCopy(in[rows * inputWidth + LATENT_WIDTH], ropeGm[i * ROPE_WIDTH], ROPE_WIDTH);
            }
            localSlots.SetValue(rows++, slot);
        }
        if (rows == 0) {
            inputQueue.FreeTensor(in);
            continue;
        }
        inputQueue.EnQue(in);
        in = inputQueue.DeQue<bfloat16_t>();
        auto out = outputQueue.AllocTensor<uint8_t>();
        QuantizeRows<HasRope>(reinterpret_cast<__ubuf__ bfloat16_t *>(in.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint8_t *>(out.GetPhyAddr()),
            reinterpret_cast<__ubuf__ float *>(scales.GetPhyAddr()), rows);
        inputQueue.FreeTensor(in);
        outputQueue.EnQue(out);
        out = outputQueue.DeQue<uint8_t>();
        for (uint16_t row = 0; row < rows; ++row) {
            const int64_t slot = localSlots.GetValue(row);
            const int64_t offset = slot / data.blockSize * data.blockStride + slot % data.blockSize * outputWidth;
            DataCopy(cacheGm[offset], out[row * outputWidth], outputWidth);
        }
        outputQueue.FreeTensor(out);
    }
}
} // namespace vllm_ascend::kv_fp4

extern "C" __global__ __aicore__ void kv_fp4352_quant_scatter_vllm(GM_ADDR cache, GM_ADDR kNope, GM_ADDR kPe,
    GM_ADDR slots, GM_ADDR cacheOut, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    (void)cacheOut;
    (void)workspace;
    GET_TILING_DATA_WITH_STRUCT(KvFp4352QuantScatterVllmTilingData, data, tiling);
    if (TILING_KEY_IS(0)) {
        vllm_ascend::kv_fp4::Scatter<DTYPE_SLOT_MAPPING, false>(cache, kNope, kPe, slots, data);
    } else if (TILING_KEY_IS(1)) {
        vllm_ascend::kv_fp4::Scatter<DTYPE_SLOT_MAPPING, true>(cache, kNope, kPe, slots, data);
    }
}

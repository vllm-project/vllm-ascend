// Ascend C primitives derived from the DSL 0.8.4 reference.
#pragma once
#include "c_api/asc_simd.h"
#include "acl/acl_rt.h"
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510) || defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
namespace cannbotdsl_92 {

__simd_callee__ inline void cannbotdsl_squeeze_store_init()
{
    if ASC_IS_AIV { sprclr(SPR_AR); }
}

__simd_callee__ inline void cannbotdsl_squeeze_store(
    __ubuf__ float* dst_addr, vector_float& dst, vector_store_unalign& cursor,
    vector_float src, vector_bool mask)
{
    if ASC_IS_AIV {
        vsqz(dst, src, mask, MODE_STORED);
        vstur(cursor, dst, dst_addr, POST_UPDATE);
    }
}

__simd_callee__ inline void cannbotdsl_squeeze_store_finalize(
    __ubuf__ float* dst, vector_store_unalign cursor)
{
    if ASC_IS_AIV { vstar(cursor, dst); }
}

template <typename T>
__aicore__ inline void cannbotdsl_copy_gm2ub_align(
    __ubuf__ T* dst, __gm__ T* src, uint32_t burst_count, uint32_t burst_len,
    uint8_t left_padding_num, uint8_t right_padding_num, bool enable_constant_pad,
    uint8_t l2_cache_mode, uint64_t src_stride, uint32_t dst_stride)
{
    if ASC_IS_AIV {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
        // npu_arch_9201 asc_copy_gm2ub_align takes asc_load_l2_cache_mode.
        // The uint8_t overload is a declaration without a .vector body.
        asc_copy_gm2ub_align(
            dst, src, burst_count, burst_len, left_padding_num, right_padding_num,
            enable_constant_pad, static_cast<asc_load_l2_cache_mode>(l2_cache_mode),
            src_stride, dst_stride);
#else
        if constexpr (sizeof(T) == 8) {
            copy_gm_to_ubuf_align_v2(
                (__ubuf__ uint8_t*)dst, (__gm__ uint8_t*)src, 0, burst_count, burst_len,
                left_padding_num * 8, right_padding_num * 8,
                enable_constant_pad, l2_cache_mode, src_stride, dst_stride);
        } else {
            copy_gm_to_ubuf_align_v2(
                dst, src, 0, burst_count, burst_len, left_padding_num, right_padding_num,
                enable_constant_pad, l2_cache_mode, src_stride, dst_stride);
        }
#endif
    }
}

template <typename T>
__aicore__ inline void cannbotdsl_copy_ub2gm_align(
    __gm__ T* dst, __ubuf__ T* src, uint32_t burst_count, uint32_t burst_len,
    uint8_t l2_cache_mode, uint64_t dst_stride, uint32_t src_stride)
{
    if ASC_IS_AIV {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201)
        // npu_arch_9201 asc_copy_ub2gm_align takes asc_store_l2_cache_mode and
        // calls the 12-arg copy_ubuf_to_gm_align_v2. The 8-arg A5 intrinsic
        // does not support dav-9201.
        asc_copy_ub2gm_align(
            dst, src, burst_count, burst_len,
            static_cast<asc_store_l2_cache_mode>(l2_cache_mode), dst_stride, src_stride);
#else
        copy_ubuf_to_gm_align_v2(
            (__gm__ void*)dst, (__ubuf__ void*)src, 0, burst_count, burst_len,
            l2_cache_mode, dst_stride, src_stride);
#endif
    }
}

__aicore__ inline void asc_set_l0c_copy_prequant(uint64_t config)
{
    if ASC_IS_AIC { set_quant_pre(config); }
}

template <typename DstT, typename SrcT>
__aicore__ inline void asc_copy_l0c2ub(
    __ubuf__ DstT* dst, __cc__ SrcT* src, uint16_t n_size, uint16_t m_size, uint32_t dst_stride, uint16_t src_stride,
    uint8_t dual_dst_ctrl, bool sub_blockid, uint8_t enable_clip_relu_pre, uint8_t unit_flag_mode,
    uint64_t quant_pre_mode, uint8_t relu_pre_mode, bool enable_channel_split, bool enable_nz2nd, uint64_t quant_post,
    uint8_t relu_post, bool clip_relu_post, uint8_t eltwise_op, bool eltwise_antq_en, bool c0_pad_en, bool broadcast_en,
    bool enable_nz2dn)
{
    if ASC_IS_AIC {
        if constexpr (__is_same(DstT, int4b_t)) {
            copy_matrix_cc_to_ub_s4(
                (__ubuf__ void*)dst, src, 0, n_size, m_size, dst_stride, src_stride, dual_dst_ctrl, sub_blockid,
                enable_clip_relu_pre,
                unit_flag_mode, static_cast<QuantMode_t>(quant_pre_mode), relu_pre_mode,
                enable_channel_split, enable_nz2nd,
                static_cast<QuantMode_post>(quant_post), relu_post, clip_relu_post, false, eltwise_op, eltwise_antq_en,
                false, c0_pad_en, false, broadcast_en, enable_nz2dn);
        } else {
            copy_matrix_cc_to_ub(
                dst, src, 0, n_size, m_size, dst_stride, src_stride, dual_dst_ctrl, sub_blockid,
                enable_clip_relu_pre,
                unit_flag_mode, static_cast<QuantMode_t>(quant_pre_mode), relu_pre_mode,
                enable_channel_split, enable_nz2nd,
                static_cast<QuantMode_post>(quant_post), relu_post, clip_relu_post, false, eltwise_op, eltwise_antq_en,
                false, c0_pad_en, false, broadcast_en, enable_nz2dn);
        }
    }
}

// Stable FP32 -> BF16 register casts: preserve SDK 9.2 position semantics.
template <bool Odd>
__simd_callee__ inline void cannbotdsl_float2bfloat16_rn(vector_bfloat16_t& dst, vector_float src, vector_bool mask) {
    if ASC_IS_AIV {
        if constexpr (Odd) { vcvt(dst, src, mask, ROUND_R, RS_DISABLE, PART_ODD, MODE_ZEROING); }
        else { vcvt(dst, src, mask, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING); }
    }
}

} // namespace cannbotdsl_92
#endif

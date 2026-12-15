#pragma once
#include "arguments.h"

namespace copy_sfa_hisparse {
// Temporary UB: two 8192-entry tables, source/slot rows, then striped output.
// No address truncation: workspace stores physical row IDs; gather uses int64 strides.
__simd_vf__ inline void MapRows(__ubuf__ int32_t* resident, __ubuf__ int32_t* hot,
    __ubuf__ int32_t* sources, __ubuf__ int32_t* slots, __ubuf__ int32_t* output,
    int sub, int valid, int shift, int page, int nullValue, int residentWidth, int hotWidth,
    int blocks) {
    vector_bool all = asc_create_mask_b32(PAT_ALL), predicate;
    vector_int32_t lanes, group, lane, offset, mask, negative;
    asc_arange(lanes, 0);
    asc_shiftright_scalar(group, lanes, 5, all);
    asc_mul_scalar(group, group, 64, all);
    asc_duplicate_scalar(mask, 31);
    asc_and(lane, lanes, mask, all);
    asc_add(offset, group, lane, all);
    asc_add_scalar(offset, offset, sub * 32, all);
    asc_duplicate_scalar(mask, page - 1);
    asc_duplicate_scalar(negative, -1);
    for (int tile = 0; tile < 16; ++tile) {
        vector_int32_t index, src, dst, rp, hp, logical, safe, rowR, rowH, row;
        asc_add_scalar(index, offset, tile * 128, all);
        asc_min_scalar(index, index, valid - 1, all);
        asc_gather(src, sources, (vector_uint32_t&)index, all);
        asc_gather(dst, slots, (vector_uint32_t&)index, all);
        asc_shiftright_scalar(logical, src, shift, all);
        asc_min_scalar(safe, logical, residentWidth - 1, all);
        asc_gather(rp, resident, (vector_uint32_t&)safe, all);
        asc_ge_scalar(predicate, logical, residentWidth, all);
        asc_select(rp, negative, rp, predicate);
        asc_eq_scalar(predicate, rp, nullValue, all);
        asc_select(rp, negative, rp, predicate);
        asc_ge_scalar(predicate, rp, blocks, all);
        asc_select(rp, negative, rp, predicate);
        // Resident dst=-1 must never become an out-of-range UB gather.
        asc_shiftright_scalar(logical, dst, shift, all);
        asc_max_scalar(safe, logical, 0, all);
        asc_min_scalar(safe, safe, hotWidth - 1, all);
        asc_gather(hp, hot, (vector_uint32_t&)safe, all);
        asc_mul_scalar(rowR, rp, page, all);
        asc_and(row, src, mask, all);
        asc_add(rowR, rowR, row, all);
        asc_mul_scalar(rowH, hp, page, all);
        asc_and(row, dst, mask, all);
        asc_add(rowH, rowH, row, all);
        asc_ge_scalar(predicate, rp, 0, all);
        asc_select(row, rowR, rowH, predicate);
        asc_storealign(output + tile * 64, row, all);
    }
}

__aicore__ inline void MapQueries(const Arguments& a, QueryRange range, int core, int sub) {
    using namespace copy_sfa_pipeline;
    auto resident = Ub<int32_t>(0), hot = Ub<int32_t>(32768);
    auto sources = Ub<int32_t>(65536), slots = Ub<int32_t>(73728), output = Ub<int32_t>(81920);
    int loadedRequest = -1;
    for (int query = range.begin; query < range.end; ++query) {
        int request = RequestOf(a, query), valid = ValidCount(a, query, request);
        if (!valid) continue;
        asc_lock(PIPE_MTE2, 3);
        if (request != loadedRequest) {
            cannbotdsl_92::cannbotdsl_copy_gm2ub_align(resident, a.residentTable + request * a.residentStride,
                1, a.residentWidth * 4, 0, 0, false, uint8_t(0), uint64_t(0), 0);
            cannbotdsl_92::cannbotdsl_copy_gm2ub_align(hot, a.hotTable + request * a.hotStride,
                1, a.hotWidth * 4, 0, 0, false, uint8_t(0), uint64_t(0), 0);
            loadedRequest = request;
        }
        cannbotdsl_92::cannbotdsl_copy_gm2ub_align(sources, a.sources + int64_t(query) * TopK,
            1, TopK * 4, 0, 0, false, uint8_t(0), uint64_t(0), 0);
        cannbotdsl_92::cannbotdsl_copy_gm2ub_align(slots, a.slots + int64_t(query) * TopK,
            1, TopK * 4, 0, 0, false, uint8_t(0), uint64_t(0), 0);
        asc_unlock(PIPE_MTE2, 3);
        asc_lock(PIPE_V, 3); asc_lock(PIPE_V, 4);
        MapRows(resident, hot, sources, slots, output, sub, valid, a.pageShift, a.page,
                a.residentNull, a.residentWidth, a.hotWidth, a.hbmBlocks);
        asc_unlock(PIPE_V, 4); asc_unlock(PIPE_V, 3);
        asc_lock(PIPE_MTE3, 4);
        cannbotdsl_92::cannbotdsl_copy_ub2gm_align(
            a.physicalRows + int64_t(core + query) * TopK + sub * 32, output,
            TopK / 64, 128, uint8_t(0), uint64_t(256), 128);
        asc_unlock(PIPE_MTE3, 4);
    }
    asc_sync();
}
}

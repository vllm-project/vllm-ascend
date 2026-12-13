/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 */
#ifndef QSA_UNION_INPUTS_KERNEL_ARCH20_H
#define QSA_UNION_INPUTS_KERNEL_ARCH20_H

// Ascend310P (dav-m200, __CCE_AICORE__ == 200) variant of qsa_union_inputs.
//
// Semantics are those of the __CCE_AICORE__ == 220 kernel: per union group of 8
// lanes, the union of the causally visible 4-token KV blocks selected by every lane
// (compact_indices[row][b], 0 <= b < K, 0 <= c < floor(visible / 4)) plus the lane's
// partial tail block floor(visible / 4) when visible % 4 != 0, emitted as an
// ascending duplicate-free block list (union_idx), its size (union_count) and the
// per-token 8-bit lane bitmaps (exact_mask).  A lane whose row is out of range or
// whose visible length is <= 0 contributes nothing.
//
// dav-m200 has no Sort, no usable GatherMask, no int32 Select/Compare/Shift/And/Div
// and no DataCopyPad, so the sort / dedup / segmented-OR pipeline is replaced by a
// sort-free direct-addressed table scheme:
//   * Per group and window, one Scatter writes every (lane, column) element of the
//     row window array [8][stride] into lane_table[lane][block - window_base]: full
//     blocks carry the lane bit in the low byte, the lane's tail block (stored at
//     column n8) carries it in the high byte.  Duplicates inside a lane carry the same
//     value, so vscatter's "later write wins" rule is harmless; lanes never share a
//     table; everything invalid goes to the lane's trash slot.
//   * The 8 lane tables are summed (lane bits are disjoint: sum == OR); a slot is
//     present iff the sum is non-zero.
//   * Present slots are compacted in ascending order by an exclusive prefix sum (11
//     Gather+Add levels behind a 32-byte zero block) and a second Scatter into the
//     group output tile.  Windows of WINDOW_SLOTS blocks are processed in ascending
//     order up to max_lane floor(visible / 4).
//   * exact_mask bytes come from the compacted entries: b0 = full | tail,
//     b1 = full | (tail & lanes with residual >= 2), b2 = full | (tail & residual == 3),
//     b3 = full; the two lane masks are applied with the 16-bit And on int32 views
//     (the high 16-bit half of every operand is always zero).
// Scheduling: output window w (groups [8w, 8w+8)) is owned by core w % block_num.
// union_count is kept in one 8-element UB tile and stored with a single aligned
// DataCopy: no cross-core barrier, no workspace, one writer per 32-byte block.
// All cross-pipe ordering uses PipeBarrier<PIPE_ALL>() at stage boundaries; the
// kernel has no SetFlag/WaitFlag pair and no scalar GM store.  Scalar reads are the
// row ids of the row map (UB, address generation of the row loads), at most
// input_groups scalar GM loads for the last row when K in {1, 3} (window would read
// past the tensor), scalar GM loads of visible lengths only when rows < 8, and two
// vector results per group (window upper bound, per-window count).
#include "kernel_operator.h"
#include "qsa_union_inputs_arch20_layout.h"
#include "../qsa_union_inputs_tiling_data.h"

namespace qsa_union_inputs_arch20 {
using namespace AscendC;
using namespace qsa_union_inputs_arch20_layout;

static constexpr uint32_t BLOCK_Y = 4;
static constexpr int32_t TRASH_BIG = 1 << 20;
static constexpr uint32_t SCAN_LEVELS = 11;   // log2(WINDOW_SLOTS)

// aicore code may not cast between floating and unsigned integer types directly.
__aicore__ inline float F(uint32_t v) { return static_cast<float>(static_cast<int32_t>(v)); }

class QsaUnionInputsKernelArch20 {
public:
    __aicore__ inline explicit QsaUnionInputsKernelArch20(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR compact_indices, GM_ADDR visible_lengths,
                                GM_ADDR group_row_map, GM_ADDR union_idx,
                                GM_ADDR union_count, GM_ADDR exact_mask,
                                const QsaUnionInputsTilingData* tiling)
    {
        rows_ = tiling->rows;
        groups_ = tiling->groups;
        input_groups_ = tiling->input_groups;
        output_width_ = tiling->output_width;
        compact_row_stride_ = tiling->compact_row_stride;
        n8_ = RowWindowElements(input_groups_);
        stride_ = RowStrideElements(input_groups_);
        nElems_ = RowArrayElements(input_groups_);
        halfElems_ = nElems_ / 2;

        compact_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(compact_indices),
                                    rows_ * compact_row_stride_);
        visible_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(visible_lengths), rows_);
        row_map_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(group_row_map),
                                    groups_ * UNION_SIZE);
        union_idx_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_idx),
                                      groups_ * output_width_);
        union_count_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(union_count),
                                        qsa_union_inputs_arch20_layout::AlignUp(groups_, UNION_SIZE));
        exact_mask_gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(exact_mask),
                                       groups_ * output_width_ * BLOCK_Y);
        InitUb();
    }

    __aicore__ inline void Process()
    {
        const uint32_t core = GetBlockIdx();
        const uint32_t cores = GetBlockNum();
        const uint32_t windows = (groups_ + GROUPS_PER_WINDOW - 1) / GROUPS_PER_WINDOW;
        InitConstants();
        for (uint32_t w = core; w < windows; w += cores) {
            ProcessWindow(w);
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    // ------------------------------------------------------------------ UB layout
    __aicore__ inline void InitUb()
    {
        maskStride0_ = qsa_union_inputs_arch20_layout::AlignUp(nElems_ / 8, 32);
        maskStride1_ = qsa_union_inputs_arch20_layout::AlignUp(nElems_ / 16, 32);
        uint32_t off = 0;
        offTab_ = off;   off += UNION_SIZE * TABLE_SLOTS * 4;
        offIdx_ = off;   off += (output_width_ + 8) * 4;
        offMsk_ = off;   off += (4 * output_width_ + 8) * 4;
        offS1_ = off;    off += nElems_ * 4;
        offFill_ = off;  off += FILL_ELEMENTS * 4;
        offA_ = off;     off += nElems_ * 4;
        offC_ = off;     off += nElems_ * 4;
        offR1_ = off;    off += halfElems_ * 4;
        offR2_ = off;    off += halfElems_ * 4;     // adjacent to R1: together nElems_ elements
        offVis_ = off;   off += (VISIBLE_CHUNK + 8) * 4;
        offMeta_ = off;  off += META_BYTES;
        offM0_ = off;    off += maskStride0_ * 4;
        offM1_ = off;    off += maskStride1_ * 10;
        offM2_ = off;    off += 64 * 4;
        pipe_->InitBuffer(ub_, off);
        base_ = ub_.Get<int32_t>();
    }

    __aicore__ inline LocalTensor<int32_t> Tab(uint32_t lane)
    {
        return base_[(offTab_ / 4) + lane * TABLE_SLOTS];
    }
    __aicore__ inline LocalTensor<int32_t> OutIdx() { return base_[offIdx_ / 4]; }
    __aicore__ inline LocalTensor<int32_t> OutMask() { return base_[offMsk_ / 4]; }
    __aicore__ inline LocalTensor<int32_t> S1() { return base_[offS1_ / 4]; }
    __aicore__ inline LocalTensor<int32_t> Fill() { return base_[offFill_ / 4]; }
    __aicore__ inline LocalTensor<int32_t> A() { return base_[offA_ / 4]; }
    __aicore__ inline LocalTensor<float> Af() { return A().ReinterpretCast<float>(); }
    __aicore__ inline LocalTensor<int32_t> C() { return base_[offC_ / 4]; }
    __aicore__ inline LocalTensor<float> Cf() { return C().ReinterpretCast<float>(); }
    __aicore__ inline LocalTensor<int32_t> Vals() { return base_[offR1_ / 4]; }        // R1 ++ R2
    __aicore__ inline LocalTensor<float> R1() { return base_[offR1_ / 4].ReinterpretCast<float>(); }
    __aicore__ inline LocalTensor<float> R2() { return base_[offR2_ / 4].ReinterpretCast<float>(); }
    __aicore__ inline LocalTensor<int32_t> Vis() { return base_[offVis_ / 4]; }
    __aicore__ inline LocalTensor<int32_t> Meta() { return base_[offMeta_ / 4]; }
    __aicore__ inline LocalTensor<uint8_t> Mask0(uint32_t i)
    {
        return base_.ReinterpretCast<uint8_t>()[offM0_ + i * maskStride0_];
    }
    __aicore__ inline LocalTensor<uint8_t> Mask1(uint32_t i)
    {
        return base_.ReinterpretCast<uint8_t>()[offM1_ + i * maskStride1_];
    }
    __aicore__ inline LocalTensor<uint8_t> Mask2(uint32_t i)
    {
        return base_.ReinterpretCast<uint8_t>()[offM2_ + i * 32];
    }

    // Meta int32 slots:
    //   [0,64) row map   [64,128) visible   [128,200) vg(f)+zero   [200,272) tail slot(f)+zero
    //   [272,344) max vg(f)+zero   [344,416) c2(i)+zero   [416,488) c3(i)+zero   [488,496) count tile
    //   [496,504) pow2   [504,568) tree off s=4   [568,632) s=2   [632,696) s=1   [696,760) bcast
    //   [760,824) lane offsets
    __aicore__ inline LocalTensor<float> MetaVg() { return Meta()[128].ReinterpretCast<float>(); }
    __aicore__ inline LocalTensor<float> MetaTsl() { return Meta()[200].ReinterpretCast<float>(); }
    __aicore__ inline LocalTensor<float> MetaMax() { return Meta()[272].ReinterpretCast<float>(); }
    __aicore__ inline LocalTensor<int32_t> MetaC2() { return Meta()[344]; }
    __aicore__ inline LocalTensor<int32_t> MetaC3() { return Meta()[416]; }
    __aicore__ inline LocalTensor<int32_t> CountTile() { return Meta()[488]; }
    __aicore__ inline LocalTensor<int32_t> Pow2() { return Meta()[496]; }
    __aicore__ inline LocalTensor<uint32_t> TreeOff(uint32_t s)
    {
        const uint32_t slot = s == 4 ? 504 : (s == 2 ? 568 : 632);
        return Meta()[slot].ReinterpretCast<uint32_t>();
    }
    __aicore__ inline LocalTensor<uint32_t> BcastOff() { return Meta()[696].ReinterpretCast<uint32_t>(); }
    __aicore__ inline LocalTensor<uint32_t> LaneOff() { return Meta()[760].ReinterpretCast<uint32_t>(); }

    // ---------------------------------------------------------- per-kernel constants
    __aicore__ inline void InitConstants()
    {
        LocalTensor<int32_t> cI = C();
        LocalTensor<float> cF = Cf();
        for (uint32_t lane = 0; lane < UNION_SIZE; ++lane) {
            ArithProgression(cI[lane * stride_], 0, 1, stride_);
        }
        Cast(cF, cI, RoundMode::CAST_NONE, nElems_);
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t o = h * halfElems_;
            LocalTensor<float> colF = cF[o];
            LocalTensor<float> ind = Af()[o];
            LocalTensor<float> tmp = R1();
            Compares(Mask0(h), colF, F(input_groups_) - 0.5f, CMPMODE::LT, halfElems_);
            // isTail = [col >= n8] - [col >= n8 + 1]
            Adds(ind, colF, -F(n8_), halfElems_);
            Maxs(ind, ind, 0.0f, halfElems_);
            Mins(ind, ind, 1.0f, halfElems_);
            Adds(tmp, colF, -F(n8_) - 1.0f, halfElems_);
            Maxs(tmp, tmp, 0.0f, halfElems_);
            Mins(tmp, tmp, 1.0f, halfElems_);
            Sub(ind, ind, tmp, halfElems_);
            Compares(Mask0(2 + h), ind, 0.5f, CMPMODE::LE, halfElems_);   // notTail
        }
        // ---- 64-lane constant tables (scratch in C)
        LocalTensor<int32_t> iI = cI;
        LocalTensor<int32_t> g8I = cI[64];
        LocalTensor<int32_t> lI = cI[128];
        LocalTensor<float> iF = Af()[0];     // separate from iI: the int32 ramp must stay intact
        LocalTensor<float> g8F = cF[64];
        LocalTensor<float> lF = cF[128];
        LocalTensor<float> tF = cF[192];
        ArithProgression(iI, 0, 1, META_LANES);
        Cast(iF, iI, RoundMode::CAST_NONE, META_LANES);
        Muls(g8F, iF, 0.125f, META_LANES);
        Cast(g8I, g8F, RoundMode::CAST_FLOOR, META_LANES);
        Muls(g8I, g8I, 8, META_LANES);
        Sub(lI, iI, g8I, META_LANES);                       // lane within the group
        Cast(lF, lI, RoundMode::CAST_NONE, META_LANES);
        Cast(g8F, g8I, RoundMode::CAST_NONE, META_LANES);
        Muls(tF, g8F, 4.0f, META_LANES);
        Cast(BcastOff().ReinterpretCast<int32_t>(), tF, RoundMode::CAST_TRUNC, META_LANES);
        Muls(tF, lF, 4.0f, META_LANES);
        Cast(LaneOff().ReinterpretCast<int32_t>(), tF, RoundMode::CAST_TRUNC, META_LANES);
        const uint32_t shifts[3] = {4, 2, 1};
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t s = shifts[k];
            Duplicate(g8F, F(META_LANES), META_LANES);       // zero slot index 64
            Cast(iF, iI, RoundMode::CAST_NONE, META_LANES);
            Adds(tF, iF, F(s), META_LANES);
            Compares(Mask2(0), lF, F(UNION_SIZE - s) - 0.5f, CMPMODE::LT, META_LANES);
            Select(iF, Mask2(0), tF, g8F, SELMODE::VSEL_TENSOR_TENSOR_MODE, META_LANES);
            Muls(iF, iF, 4.0f, META_LANES);
            Cast(TreeOff(s).ReinterpretCast<int32_t>(), iF, RoundMode::CAST_TRUNC, META_LANES);
        }
        for (uint32_t l = 0; l < UNION_SIZE; ++l) {
            Pow2().SetValue(l, static_cast<int32_t>(1 << l));
        }
        PipeBarrier<PIPE_ALL>();
    }

    // ------------------------------------------------------------------ window
    __aicore__ inline void ProcessWindow(uint32_t w)
    {
        const uint32_t g0 = w * GROUPS_PER_WINDOW;
        const uint32_t ng = groups_ - g0 < GROUPS_PER_WINDOW ? groups_ - g0 : GROUPS_PER_WINDOW;
        Duplicate(CountTile(), 0, GROUPS_PER_WINDOW);
        Duplicate(Meta(), -1, META_LANES);
        PipeBarrier<PIPE_ALL>();
        DataCopy(Meta(), row_map_gm_[g0 * UNION_SIZE], ng * UNION_SIZE);
        PipeBarrier<PIPE_ALL>();
        LoadVisible(ng);
        // The lane trees read slot 64 of each field (the "no partner" slot): keep it zero.
        Duplicate(Meta()[128 + 64], 0, 8);
        Duplicate(Meta()[200 + 64], 0, 8);
        Duplicate(Meta()[272 + 64], 0, 8);
        Duplicate(Meta()[344 + 64], 0, 8);
        Duplicate(Meta()[416 + 64], 0, 8);
        ComputeFields();
        PipeBarrier<PIPE_ALL>();
        for (uint32_t gw = 0; gw < ng; ++gw) {
            ProcessGroup(g0, gw);
        }
        PipeBarrier<PIPE_ALL>();
        DataCopy(union_count_gm_[g0], CountTile(), GROUPS_PER_WINDOW);
        PipeBarrier<PIPE_ALL>();   // the next window re-zeroes the tile: wait for the store
    }

    // visible_lengths[row] for every mapped lane, gathered from a UB chunk of the tensor.
    __aicore__ inline void LoadVisible(uint32_t ng)
    {
        LocalTensor<int32_t> rowsI = Meta();
        LocalTensor<int32_t> visI = Meta()[64];
        const uint32_t lanes = ng * UNION_SIZE;
        if (rows_ < 8) {
            for (uint32_t k = 0; k < lanes; ++k) {
                const int32_t row = rowsI.GetValue(k);
                visI.SetValue(k, (row >= 0 && static_cast<uint32_t>(row) < rows_)
                                       ? visible_gm_.GetValue(row) : 0);
            }
            PipeBarrier<PIPE_ALL>();
            Adds(visI, visI, 0, META_LANES);     // materialize the scalar stores on the V pipe
            PipeBarrier<PIPE_ALL>();
            return;
        }
        LocalTensor<float> rf = R1();
        LocalTensor<int32_t> offI = C()[64];
        LocalTensor<int32_t> gatI = C()[128];
        LocalTensor<float> gatF = gatI.ReinterpretCast<float>();
        LocalTensor<float> visF = visI.ReinterpretCast<float>();
        Duplicate(visI, 0, META_LANES);
        Duplicate(Vis()[VISIBLE_CHUNK], 0, 8);                   // zero slot for invalid rows
        const float zeroSlot = F(VISIBLE_CHUNK);
        for (uint32_t start = 0; start < rows_; start += VISIBLE_CHUNK) {
            const uint32_t n = rows_ - start < VISIBLE_CHUNK ? rows_ - start : VISIBLE_CHUNK;
            const uint32_t n8c = n / 8 * 8;
            if (n8c > 0) {
                DataCopy(Vis(), visible_gm_[start], n8c);
            }
            PipeBarrier<PIPE_ALL>();
            for (uint32_t k = n8c; k < n; ++k) {                  // < 8 elements, last chunk only
                Vis().SetValue(k, visible_gm_.GetValue(start + k));
            }
            PipeBarrier<PIPE_ALL>();
            Cast(rf, rowsI, RoundMode::CAST_NONE, META_LANES);
            Compares(Mask2(0), rf, -0.5f, CMPMODE::GT, META_LANES);
            Compares(Mask2(1), rf, F(rows_) - 0.5f, CMPMODE::LT, META_LANES);
            Compares(Mask2(2), rf, F(start) - 0.5f, CMPMODE::GE, META_LANES);
            Adds(rf, rf, -F(start), META_LANES);
            Compares(Mask2(3), rf, F(n) - 0.5f, CMPMODE::LT, META_LANES);
            Select(rf, Mask2(0), rf, zeroSlot, SELMODE::VSEL_TENSOR_SCALAR_MODE, META_LANES);
            Select(rf, Mask2(1), rf, zeroSlot, SELMODE::VSEL_TENSOR_SCALAR_MODE, META_LANES);
            Select(rf, Mask2(2), rf, zeroSlot, SELMODE::VSEL_TENSOR_SCALAR_MODE, META_LANES);
            Select(rf, Mask2(3), rf, zeroSlot, SELMODE::VSEL_TENSOR_SCALAR_MODE, META_LANES);
            Muls(rf, rf, 4.0f, META_LANES);
            Cast(offI, rf, RoundMode::CAST_TRUNC, META_LANES);
            Gather(gatF, Vis().ReinterpretCast<float>(), offI.ReinterpretCast<uint32_t>(), 0U, META_LANES);
            // Only lanes whose row lies in this chunk take the gathered value; the other lanes
            // keep what an earlier chunk produced (bit move on float views, no arithmetic).
            Select(gatF, Mask2(0), gatF, visF, SELMODE::VSEL_TENSOR_TENSOR_MODE, META_LANES);
            Select(gatF, Mask2(1), gatF, visF, SELMODE::VSEL_TENSOR_TENSOR_MODE, META_LANES);
            Select(gatF, Mask2(2), gatF, visF, SELMODE::VSEL_TENSOR_TENSOR_MODE, META_LANES);
            Select(gatF, Mask2(3), gatF, visF, SELMODE::VSEL_TENSOR_TENSOR_MODE, META_LANES);
            Adds(visI, gatI, 0, META_LANES);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // Per lane: vg = floor(max(visible,0)/4), tail slot = residual>0 ? vg : -1, max vg per group,
    // c2 = lanes with residual >= 2, c3 = lanes with residual == 3.
    __aicore__ inline void ComputeFields()
    {
        LocalTensor<int32_t> visI = Meta()[64];
        LocalTensor<float> vgF = MetaVg();
        LocalTensor<float> tslF = MetaTsl();
        LocalTensor<float> maxF = MetaMax();
        LocalTensor<float> ellF = Cf()[0];
        LocalTensor<float> resF = Cf()[64];
        LocalTensor<float> bitsF = Cf()[128];
        LocalTensor<float> accF = Cf()[192];
        LocalTensor<float> tmpF = Cf()[256];
        LocalTensor<int32_t> tmpI = C()[320];
        Cast(ellF, visI, RoundMode::CAST_NONE, META_LANES);
        Maxs(ellF, ellF, 0.0f, META_LANES);
        Muls(vgF, ellF, 0.25f, META_LANES);
        Cast(tmpI, vgF, RoundMode::CAST_FLOOR, META_LANES);
        Cast(vgF, tmpI, RoundMode::CAST_NONE, META_LANES);
        Muls(resF, vgF, 4.0f, META_LANES);
        Sub(resF, ellF, resF, META_LANES);                           // residual
        Compares(Mask2(0), resF, 0.5f, CMPMODE::GT, META_LANES);
        Select(tslF, Mask2(0), vgF, -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, META_LANES);
        Adds(maxF, vgF, 0.0f, META_LANES);
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t s = k == 0 ? 4 : (k == 1 ? 2 : 1);
            Gather(tmpF, maxF, TreeOff(s), 0U, META_LANES);
            Compare(Mask2(1), maxF, tmpF, CMPMODE::GE, META_LANES);
            Select(maxF, Mask2(1), maxF, tmpF, SELMODE::VSEL_TENSOR_TENSOR_MODE, META_LANES);
        }
        Gather(bitsF, Pow2().ReinterpretCast<float>(), LaneOff(), 0U, META_LANES);   // raw int32 bits
        Cast(bitsF, bitsF.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, META_LANES);  // -> 1.0f, 2.0f, ...
        for (uint32_t pass = 0; pass < 2; ++pass) {
            const float threshold = pass == 0 ? 1.5f : 2.5f;
            Compares(Mask2(0), resF, threshold, CMPMODE::GT, META_LANES);
            Select(accF, Mask2(0), bitsF, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, META_LANES);
            for (uint32_t k = 0; k < 3; ++k) {
                const uint32_t s = k == 0 ? 4 : (k == 1 ? 2 : 1);
                Gather(tmpF, accF, TreeOff(s), 0U, META_LANES);
                Add(accF, accF, tmpF, META_LANES);
            }
            Gather(tmpF, accF, BcastOff(), 0U, META_LANES);
            Cast(pass == 0 ? MetaC2() : MetaC3(), tmpF, RoundMode::CAST_TRUNC, META_LANES);
        }
    }

    // ------------------------------------------------------------------ group
    __aicore__ inline void ProcessGroup(uint32_t g0, uint32_t gw)
    {
        const uint32_t g = g0 + gw;
        LocalTensor<int32_t> rowsI = Meta();
        LocalTensor<int32_t> cI = C();
        const bool lastRowScalar = n8_ > compact_row_stride_;   // K in {1, 3}
        for (uint32_t lane = 0; lane < UNION_SIZE; ++lane) {
            const int32_t row = rowsI.GetValue(gw * UNION_SIZE + lane);
            if (row < 0 || static_cast<uint32_t>(row) >= rows_) {
                continue;
            }
            if (lastRowScalar && static_cast<uint32_t>(row) + 1 == rows_) {
                for (uint32_t c = 0; c < input_groups_; ++c) {
                    cI.SetValue(lane * stride_ + c, compact_gm_.GetValue(row * compact_row_stride_ + c));
                }
            } else {
                DataCopy(cI[lane * stride_], compact_gm_[row * compact_row_stride_], n8_);
            }
        }
        PipeBarrier<PIPE_ALL>();
        FilterGroup(gw);
        PipeBarrier<PIPE_ALL>();
        const int32_t bmax = static_cast<int32_t>(MetaMax().GetValue(gw * UNION_SIZE));
        const uint32_t windows = static_cast<uint32_t>(bmax) / WINDOW_SLOTS + 1;
        FillOutput(union_idx_gm_, g * output_width_, output_width_, -1);
        FillOutput(exact_mask_gm_, g * output_width_ * BLOCK_Y, output_width_ * BLOCK_Y, 0);
        Duplicate(OutIdx(), -1, output_width_ + 8);
        Duplicate(S1(), 0, output_width_ + 8);
        int32_t total = 0;
        for (uint32_t j = 0; j < windows; ++j) {
            ProcessRange(j * WINDOW_SLOTS, total);
        }
        if (total > 0) {
            ProduceMask(gw);
            const uint32_t n8out = qsa_union_inputs_arch20_layout::AlignUp(static_cast<uint32_t>(total), 8);
            PipeBarrier<PIPE_ALL>();
            DataCopy(union_idx_gm_[g * output_width_], OutIdx(), n8out);
            DataCopy(exact_mask_gm_[g * output_width_ * BLOCK_Y], OutMask(), n8out * BLOCK_Y);
        }
        // Vector-visible write: scalar UB stores are not reliably visible to MTE3 on dav-m200.
        Duplicate(CountTile()[gw], total, 1);
        PipeBarrier<PIPE_ALL>();
    }

    // v (A, float, nElems_) = valid block id of every (lane, column) element or -1.
    __aicore__ inline void FilterGroup(uint32_t gw)
    {
        for (uint32_t lane = 0; lane < UNION_SIZE; ++lane) {
            Duplicate(S1()[lane * stride_], static_cast<int32_t>(4 * lane), stride_);
        }
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t o = h * halfElems_;
            LocalTensor<uint32_t> laneOff = S1()[o].ReinterpretCast<uint32_t>();
            LocalTensor<float> vgN = R1();
            LocalTensor<float> tslN = R2();
            LocalTensor<float> vh = Af()[o];
            Gather(vgN, MetaVg(), laneOff, 32U * gw, halfElems_);
            Gather(tslN, MetaTsl(), laneOff, 32U * gw, halfElems_);
            Cast(vh, C()[o], RoundMode::CAST_NONE, halfElems_);
            Select(vh, Mask0(h), vh, -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, halfElems_);
            Select(vh, Mask0(2 + h), vh, tslN, SELMODE::VSEL_TENSOR_TENSOR_MODE, halfElems_);
            Adds(tslN, vgN, 1.0f, halfElems_);
            Select(vgN, Mask0(2 + h), vgN, tslN, SELMODE::VSEL_TENSOR_TENSOR_MODE, halfElems_);
            Compares(Mask1(5 * h + 0), vh, 0.0f, CMPMODE::GE, halfElems_);
            Compare(Mask1(5 * h + 1), vh, vgN, CMPMODE::LT, halfElems_);
            Select(vh, Mask1(5 * h + 0), vh, -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, halfElems_);
            Select(vh, Mask1(5 * h + 1), vh, -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, halfElems_);
        }
    }

    // One window [base, base + WINDOW_SLOTS): table scatter, merge, prefix sum, compaction.
    __aicore__ inline void ProcessRange(uint32_t base, int32_t& total)
    {
        LocalTensor<int32_t> tab0 = Tab(0);
        LocalTensor<int32_t> offI = C();
        Duplicate(tab0, 0, UNION_SIZE * TABLE_SLOTS);
        for (uint32_t h = 0; h < 2; ++h) {
            const uint32_t o = h * halfElems_;
            LocalTensor<float> relf = R1();
            LocalTensor<float> laneOffF = R2();
            for (uint32_t l = 0; l < 4; ++l) {
                Duplicate(laneOffF[l * stride_],
                          F((h * 4 + l) * TABLE_SLOTS * 4), stride_);
            }
            Adds(relf, Af()[o], -F(base), halfElems_);
            Compares(Mask1(5 * h + 2), relf, 0.0f, CMPMODE::GE, halfElems_);
            Compares(Mask1(5 * h + 3), relf, F(WINDOW_SLOTS), CMPMODE::LT, halfElems_);
            Select(relf, Mask1(5 * h + 2), relf, -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, halfElems_);
            Select(relf, Mask1(5 * h + 3), relf, -1.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, halfElems_);
            Compares(Mask1(5 * h + 4), relf, -0.5f, CMPMODE::GE, halfElems_);
            Select(relf, Mask1(5 * h + 4), relf, F(WINDOW_SLOTS),
                   SELMODE::VSEL_TENSOR_SCALAR_MODE, halfElems_);
            Muls(relf, relf, 4.0f, halfElems_);
            Add(relf, relf, laneOffF, halfElems_);
            Cast(offI[o], relf, RoundMode::CAST_TRUNC, halfElems_);
        }
        LocalTensor<int32_t> vals = Vals();
        for (uint32_t lane = 0; lane < UNION_SIZE; ++lane) {
            Duplicate(vals[lane * stride_], static_cast<int32_t>(1 << lane), stride_);
            Duplicate(vals[lane * stride_ + n8_], static_cast<int32_t>((1 << lane) << 8), 8);
        }
        Scatter(tab0, vals, offI.ReinterpretCast<uint32_t>(), 0U, nElems_);
        for (uint32_t lane = 1; lane < UNION_SIZE; ++lane) {
            Add(tab0, tab0, Tab(lane), WINDOW_SLOTS);
        }
        LocalTensor<int32_t> scan = Tab(1);
        LocalTensor<int32_t> tmp = Tab(2);
        LocalTensor<int32_t> offw = Tab(3);
        LocalTensor<int32_t> p01 = Tab(4);
        LocalTensor<int32_t> roff = Tab(5);
        Mins(p01, tab0, 1, WINDOW_SLOTS);
        Duplicate(scan, 0, 8);
        Adds(scan[8], p01, 0, WINDOW_SLOTS);
        for (uint32_t k = 0; k < SCAN_LEVELS; ++k) {
            const int32_t s = 1 << k;
            ArithProgression(offw, 4 * (8 - s), 4, WINDOW_SLOTS);
            if (s > 8) {
                Maxs(offw, offw, 0, WINDOW_SLOTS);
            }
            Gather(tmp.ReinterpretCast<float>(), scan.ReinterpretCast<float>(),
                   offw.ReinterpretCast<uint32_t>(), 0U, WINDOW_SLOTS);
            Add(scan[8], scan[8], tmp, WINDOW_SLOTS);
        }
        PipeBarrier<PIPE_ALL>();
        const int32_t cnt = scan.GetValue(8 + WINDOW_SLOTS - 1);
        if (cnt == 0) {
            return;
        }
        Sub(tmp, scan[8], p01, WINDOW_SLOTS);                      // exclusive rank
        Muls(p01, p01, -1, WINDOW_SLOTS);
        Adds(p01, p01, 1, WINDOW_SLOTS);                           // absent
        Muls(p01, p01, TRASH_BIG, WINDOW_SLOTS);
        Add(roff, tmp, p01, WINDOW_SLOTS);
        Adds(roff, roff, total, WINDOW_SLOTS);
        Mins(roff, roff, static_cast<int32_t>(output_width_), WINDOW_SLOTS);
        Muls(roff, roff, 4, WINDOW_SLOTS);
        ArithProgression(offw, static_cast<int32_t>(base), 1, WINDOW_SLOTS);
        Scatter(OutIdx(), offw, roff.ReinterpretCast<uint32_t>(), 0U, WINDOW_SLOTS);
        Scatter(S1(), tab0, roff.ReinterpretCast<uint32_t>(), 0U, WINDOW_SLOTS);
        total += cnt;
        PipeBarrier<PIPE_ALL>();
    }

    // exact_mask tile (interleaved [r][4] int32) from the compacted entries in S1.
    __aicore__ inline void ProduceMask(uint32_t gw)
    {
        const uint32_t ow = output_width_;
        const uint32_t scat = qsa_union_inputs_arch20_layout::AlignUp(ow, 64);
        const int32_t trash = static_cast<int32_t>(16 * ow);
        LocalTensor<int32_t> entry = S1();
        LocalTensor<int32_t> f = A();
        LocalTensor<int32_t> e1 = C();
        // Scratch carved contiguously from the whole (dead) table region: 4 * ow <= 8 * TABLE_SLOTS for
        // every legal K, whereas a single lane table (TABLE_SLOTS = 2056) is shorter than ow for K >= 511.
        LocalTensor<int32_t> l0 = base_[offTab_ / 4];
        LocalTensor<int32_t> l1 = base_[(offTab_ / 4) + ow];
        LocalTensor<int32_t> l2 = base_[(offTab_ / 4) + 2 * ow];
        LocalTensor<int32_t> l3 = Vals();     // scat = AlignUp(ow, 64) <= nElems_: separate scratch, no overrun
        LocalTensor<uint32_t> offU = l3.ReinterpretCast<uint32_t>();
        LocalTensor<int16_t> e16 = e1.ReinterpretCast<int16_t>();
        LocalTensor<int16_t> c16 = l1.ReinterpretCast<int16_t>();
        LocalTensor<int16_t> a16 = l2.ReinterpretCast<int16_t>();
        Cast(l0.ReinterpretCast<float>(), entry, RoundMode::CAST_NONE, ow);
        Muls(l0.ReinterpretCast<float>(), l0.ReinterpretCast<float>(), 0.00390625f, ow);
        Cast(e1, l0.ReinterpretCast<float>(), RoundMode::CAST_TRUNC, ow);    // tail bits
        Muls(l0, e1, 256, ow);
        Sub(f, entry, l0, ow);                                                // full bits
        // byte 3 = full
        Adds(l2, f, 0, ow);
        ArithProgression(l3, 12, 16, scat);
        Mins(l3, l3, trash, scat);
        Scatter(OutMask(), l2, offU, 0U, scat);
        // byte 2 = full | (tail & residual == 3 lanes)
        Duplicate(l3, 0, ow);
        Gather(l1.ReinterpretCast<float>(), MetaC3().ReinterpretCast<float>(), offU, 32U * gw, ow);
        And(a16, e16, c16, static_cast<int32_t>(2 * ow));
        PipeBarrier<PIPE_ALL>();   // 16-bit vand write must land before the 32-bit Add reads l2 (observed hazard)
        Add(l2, l2, f, ow);
        PipeBarrier<PIPE_ALL>();
        ArithProgression(l3, 8, 16, scat);
        Mins(l3, l3, trash, scat);
        Scatter(OutMask(), l2, offU, 0U, scat);
        // byte 1 = full | (tail & residual >= 2 lanes)
        Duplicate(l3, 0, ow);
        Gather(l1.ReinterpretCast<float>(), MetaC2().ReinterpretCast<float>(), offU, 32U * gw, ow);
        And(a16, e16, c16, static_cast<int32_t>(2 * ow));
        PipeBarrier<PIPE_ALL>();   // 16-bit vand write must land before the 32-bit Add reads l2 (observed hazard)
        Add(l2, l2, f, ow);
        PipeBarrier<PIPE_ALL>();
        ArithProgression(l3, 4, 16, scat);
        Mins(l3, l3, trash, scat);
        Scatter(OutMask(), l2, offU, 0U, scat);
        // byte 0 = full | tail
        Add(l2, f, e1, ow);
        ArithProgression(l3, 0, 16, scat);
        Mins(l3, l3, trash, scat);
        Scatter(OutMask(), l2, offU, 0U, scat);
    }

    __aicore__ inline void FillOutput(const GlobalTensor<int32_t>& gm, uint32_t offset,
                                      uint32_t count, int32_t value)
    {
        Duplicate(Fill(), value, FILL_ELEMENTS);
        PipeBarrier<PIPE_ALL>();
        for (uint32_t done = 0; done < count; done += FILL_ELEMENTS) {
            const uint32_t cur = count - done < FILL_ELEMENTS ? count - done : FILL_ELEMENTS;
            DataCopy(gm[offset + done], Fill(), cur);
        }
        PipeBarrier<PIPE_ALL>();
    }

    TPipe* pipe_;
    TBuf<TPosition::VECCALC> ub_;
    LocalTensor<int32_t> base_;
    GlobalTensor<int32_t> compact_gm_;
    GlobalTensor<int32_t> visible_gm_;
    GlobalTensor<int32_t> row_map_gm_;
    GlobalTensor<int32_t> union_idx_gm_;
    GlobalTensor<int32_t> union_count_gm_;
    GlobalTensor<int32_t> exact_mask_gm_;
    uint32_t offTab_, offIdx_, offMsk_, offS1_, offFill_, offA_, offC_, offR1_, offR2_, offVis_, offMeta_, offM0_, offM1_, offM2_;
    uint32_t maskStride0_, maskStride1_;
    uint32_t rows_, groups_, input_groups_, output_width_, compact_row_stride_;
    uint32_t n8_, stride_, nElems_, halfElems_;
};
}  // namespace qsa_union_inputs_arch20

#endif

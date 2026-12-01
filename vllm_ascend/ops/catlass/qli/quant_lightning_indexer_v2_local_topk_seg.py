from __future__ import annotations

import catlass.tla as tla

CHUNK = 128


@tla.jit
def _hw_radix_select(
    merge_t,
    cdf16_t,
    selected_t,
    merge_len,
    topk,
):
    """Vectorized hardware-CDF radix selection.

    ``merge_t`` holds ``merge_len`` monotonic UInt16 keys, ``cdf16_t`` is a
    ``2 * N_BINS`` Int16 scratch buffer (high CDF in ``[0..255]``, low CDF in
    ``[256..511]``) and ``selected_t`` must hold at least ``merge_len`` Int16
    positions.  ``selected_t[0:topk]`` receives the cannBot gt-first/eq-first
    selection; both callers take the first ``topk`` entries.

    The 256-lane vector histogram unit produces the high-byte CDF and the
    conditional low-byte CDF 1024 keys at a time (four 256-key groups per loop
    body).  The CDF target/prev/quota arithmetic uses the vector
    ``arange/cmp/where/reduce`` primitives instead of a per-bin scalar scan,
    and compaction uses ``tla.squeeze`` with the unaligned-store byte cursor.
    """
    with tla.vec.func(mode="simd"):
        half_u8 = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt8)
        acc_lo = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN0,
            type=tla.params.HistogramsType.ACCUMULATE,
        )
        acc_hi = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN1,
            type=tla.params.HistogramsType.ACCUMULATE,
        )
        hist_lo = tla.full(0, tla.Int16)
        hist_hi = tla.full(0, tla.Int16)
        full_blocks = merge_len // tla.Int32(1024)
        for blk in tla.range(0, full_blocks, 1):
            # group 0
            hp_pair = blk * tla.Int32(4)
            hp_k0 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2)).load()
            hp_k1 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2 + 1)).load()
            hp_hb0 = tla.pack(
                tla.shift_right(hp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            hp_hb1 = tla.pack(
                tla.shift_right(hp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            hp_high = tla.where(half_u8, hp_hb0, hp_hb1)
            hist_lo = tla.histograms(hp_high, hist_lo, acc_lo)
            hist_hi = tla.histograms(hp_high, hist_hi, acc_hi)
            # group 1
            hp_pair = hp_pair + tla.Int32(1)
            hp_k0 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2)).load()
            hp_k1 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2 + 1)).load()
            hp_hb0 = tla.pack(
                tla.shift_right(hp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            hp_hb1 = tla.pack(
                tla.shift_right(hp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            hp_high = tla.where(half_u8, hp_hb0, hp_hb1)
            hist_lo = tla.histograms(hp_high, hist_lo, acc_lo)
            hist_hi = tla.histograms(hp_high, hist_hi, acc_hi)
            # group 2
            hp_pair = hp_pair + tla.Int32(1)
            hp_k0 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2)).load()
            hp_k1 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2 + 1)).load()
            hp_hb0 = tla.pack(
                tla.shift_right(hp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            hp_hb1 = tla.pack(
                tla.shift_right(hp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            hp_high = tla.where(half_u8, hp_hb0, hp_hb1)
            hist_lo = tla.histograms(hp_high, hist_lo, acc_lo)
            hist_hi = tla.histograms(hp_high, hist_hi, acc_hi)
            # group 3
            hp_pair = hp_pair + tla.Int32(1)
            hp_k0 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2)).load()
            hp_k1 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(hp_pair * 2 + 1)).load()
            hp_hb0 = tla.pack(
                tla.shift_right(hp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            hp_hb1 = tla.pack(
                tla.shift_right(hp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            hp_high = tla.where(half_u8, hp_hb0, hp_hb1)
            hist_lo = tla.histograms(hp_high, hist_lo, acc_lo)
            hist_hi = tla.histograms(hp_high, hist_hi, acc_hi)
        tail_start = full_blocks * tla.Int32(4)
        tail_end = (merge_len + tla.Int32(255)) // tla.Int32(256)
        for ht_pair in tla.range(tail_start, tail_end, 1):
            ht_k0 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(ht_pair * 2)).load()
            ht_k1 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(ht_pair * 2 + 1)).load()
            ht_hb0 = tla.pack(
                tla.shift_right(ht_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            ht_hb1 = tla.pack(
                tla.shift_right(ht_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            ht_high = tla.where(half_u8, ht_hb0, ht_hb1)
            ht_width = merge_len - ht_pair * tla.Int32(256)
            if ht_width > tla.Int32(256):
                ht_width = tla.Int32(256)
            ht_valid, _ = tla.update_mask(ht_width, tla.UInt8)
            hist_lo = tla.histograms(ht_high, hist_lo, acc_lo, mask=ht_valid)
            hist_hi = tla.histograms(ht_high, hist_hi, acc_hi, mask=ht_valid)
        tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(0)).store(hist_lo)
        tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(1)).store(hist_hi)
    tla.pipe_barrier(tla.pipes.ALL)

    with tla.vec.func(mode="simd"):
        cdf_lo = tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(0)).load()
        cdf_hi = tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(1)).load()
        lane = tla.arange(0, order="increase", dtype=tla.Int16)
        mask_i16, _ = tla.update_mask(128, tla.Int16)
        all_ones = tla.full(32767, tla.Int16)
        zero_i16 = tla.full(0, tla.Int16)
        # The high-byte CDF is nondecreasing, so its maximum is the total
        # count.  Use a vector reduction instead of a scalar UB read: this
        # body also runs on a pointer-backed arena (persistent kernel), where
        # scalar accesses inside ``tla.vec.func`` are not allowed.
        total_frag = cdf_hi.reduce(tla.ReductionOp.MAX, mask=mask_i16)
        total_v = tla.full(total_frag, tla.Int16)
        rank_v = tla.add(
            tla.sub(total_v, tla.full(tla.Int16(topk), tla.Int16), mask=mask_i16),
            tla.full(1, tla.Int16),
            mask=mask_i16,
        )
        cand_lo = tla.where(tla.cmp(cdf_lo, rank_v, "ge"), lane, all_ones)
        cand_hi = tla.where(
            tla.cmp(cdf_hi, rank_v, "ge"),
            tla.add(lane, tla.full(128, tla.Int16), mask=mask_i16),
            all_ones,
        )
        target_frag = tla.min(cand_lo, cand_hi, mask=mask_i16).reduce(tla.ReductionOp.MIN, mask=mask_i16)
        target_v = tla.full(target_frag, tla.Int16)
        one_i16 = tla.full(1, tla.Int16)
        c128 = tla.full(128, tla.Int16)
        tm1 = tla.sub(target_v, one_i16, mask=mask_i16)
        prev_lo = tla.where(tla.cmp(lane, tm1, "eq"), cdf_lo, zero_i16).reduce(tla.ReductionOp.ADD, mask=mask_i16)
        prev_hi = tla.where(
            tla.cmp(lane, tla.sub(tm1, c128, mask=mask_i16), "eq"),
            cdf_hi,
            zero_i16,
        ).reduce(tla.ReductionOp.ADD, mask=mask_i16)
        prev = tla.add(prev_lo, prev_hi)
        lorank_v = tla.sub(rank_v, tla.full(prev, tla.Int16), mask=mask_i16)
        target_i8_vec = tla.bitwise_or(target_v, tla.shift_left(target_v, 8)).bitcast(tla.UInt8)
        half_u8b = tla.create_mask(pattern=tla.mask.H, dtype=tla.UInt8)
        acc_lo2 = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN0,
            type=tla.params.HistogramsType.ACCUMULATE,
        )
        acc_hi2 = tla.params.HistogramsParams(
            mode=tla.params.HistogramsBinType.BIN1,
            type=tla.params.HistogramsType.ACCUMULATE,
        )
        low_hist_lo = tla.full(0, tla.Int16)
        low_hist_hi = tla.full(0, tla.Int16)
        full_blocks2 = merge_len // tla.Int32(1024)
        for blk in tla.range(0, full_blocks2, 1):
            lp_pair = blk * tla.Int32(4)
            # group 0
            lp_k0 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2)).load()
            lp_k1 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2 + 1)).load()
            lp_hb0 = tla.pack(
                tla.shift_right(lp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            lp_hb1 = tla.pack(
                tla.shift_right(lp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            lp_high = tla.where(half_u8b, lp_hb0, lp_hb1)
            lp_lb0 = tla.pack(lp_k0.bitcast(tla.Int16), part=tla.RegPart.LOW)
            lp_lb1 = tla.pack(lp_k1.bitcast(tla.Int16), part=tla.RegPart.HIGH)
            lp_low = tla.where(half_u8b, lp_lb0, lp_lb1)
            lp_sel = tla.cmp(lp_high, target_i8_vec, "eq")
            low_hist_lo = tla.histograms(lp_low, low_hist_lo, acc_lo2, mask=lp_sel)
            low_hist_hi = tla.histograms(lp_low, low_hist_hi, acc_hi2, mask=lp_sel)
            # group 1
            lp_pair = lp_pair + tla.Int32(1)
            lp_k0 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2)).load()
            lp_k1 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2 + 1)).load()
            lp_hb0 = tla.pack(
                tla.shift_right(lp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            lp_hb1 = tla.pack(
                tla.shift_right(lp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            lp_high = tla.where(half_u8b, lp_hb0, lp_hb1)
            lp_lb0 = tla.pack(lp_k0.bitcast(tla.Int16), part=tla.RegPart.LOW)
            lp_lb1 = tla.pack(lp_k1.bitcast(tla.Int16), part=tla.RegPart.HIGH)
            lp_low = tla.where(half_u8b, lp_lb0, lp_lb1)
            lp_sel = tla.cmp(lp_high, target_i8_vec, "eq")
            low_hist_lo = tla.histograms(lp_low, low_hist_lo, acc_lo2, mask=lp_sel)
            low_hist_hi = tla.histograms(lp_low, low_hist_hi, acc_hi2, mask=lp_sel)
            # group 2
            lp_pair = lp_pair + tla.Int32(1)
            lp_k0 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2)).load()
            lp_k1 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2 + 1)).load()
            lp_hb0 = tla.pack(
                tla.shift_right(lp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            lp_hb1 = tla.pack(
                tla.shift_right(lp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            lp_high = tla.where(half_u8b, lp_hb0, lp_hb1)
            lp_lb0 = tla.pack(lp_k0.bitcast(tla.Int16), part=tla.RegPart.LOW)
            lp_lb1 = tla.pack(lp_k1.bitcast(tla.Int16), part=tla.RegPart.HIGH)
            lp_low = tla.where(half_u8b, lp_lb0, lp_lb1)
            lp_sel = tla.cmp(lp_high, target_i8_vec, "eq")
            low_hist_lo = tla.histograms(lp_low, low_hist_lo, acc_lo2, mask=lp_sel)
            low_hist_hi = tla.histograms(lp_low, low_hist_hi, acc_hi2, mask=lp_sel)
            # group 3
            lp_pair = lp_pair + tla.Int32(1)
            lp_k0 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2)).load()
            lp_k1 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(lp_pair * 2 + 1)).load()
            lp_hb0 = tla.pack(
                tla.shift_right(lp_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            lp_hb1 = tla.pack(
                tla.shift_right(lp_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            lp_high = tla.where(half_u8b, lp_hb0, lp_hb1)
            lp_lb0 = tla.pack(lp_k0.bitcast(tla.Int16), part=tla.RegPart.LOW)
            lp_lb1 = tla.pack(lp_k1.bitcast(tla.Int16), part=tla.RegPart.HIGH)
            lp_low = tla.where(half_u8b, lp_lb0, lp_lb1)
            lp_sel = tla.cmp(lp_high, target_i8_vec, "eq")
            low_hist_lo = tla.histograms(lp_low, low_hist_lo, acc_lo2, mask=lp_sel)
            low_hist_hi = tla.histograms(lp_low, low_hist_hi, acc_hi2, mask=lp_sel)
        tail_start2 = full_blocks2 * tla.Int32(4)
        tail_end2 = (merge_len + tla.Int32(255)) // tla.Int32(256)
        for lt_pair in tla.range(tail_start2, tail_end2, 1):
            lt_k0 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(lt_pair * 2)).load()
            lt_k1 = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(lt_pair * 2 + 1)).load()
            lt_hb0 = tla.pack(
                tla.shift_right(lt_k0.bitcast(tla.Int16), 8),
                part=tla.RegPart.LOW,
            )
            lt_hb1 = tla.pack(
                tla.shift_right(lt_k1.bitcast(tla.Int16), 8),
                part=tla.RegPart.HIGH,
            )
            lt_high = tla.where(half_u8b, lt_hb0, lt_hb1)
            lt_lb0 = tla.pack(lt_k0.bitcast(tla.Int16), part=tla.RegPart.LOW)
            lt_lb1 = tla.pack(lt_k1.bitcast(tla.Int16), part=tla.RegPart.HIGH)
            lt_low = tla.where(half_u8b, lt_lb0, lt_lb1)
            lt_width = merge_len - lt_pair * tla.Int32(256)
            if lt_width > tla.Int32(256):
                lt_width = tla.Int32(256)
            lt_valid, _ = tla.update_mask(lt_width, tla.UInt8)
            lt_sel = tla.bitwise_and(tla.cmp(lt_high, target_i8_vec, "eq"), lt_valid)
            low_hist_lo = tla.histograms(lt_low, low_hist_lo, acc_lo2, mask=lt_sel)
            low_hist_hi = tla.histograms(lt_low, low_hist_hi, acc_hi2, mask=lt_sel)
        tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(2)).store(low_hist_lo)
        tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(3)).store(low_hist_hi)
    tla.pipe_barrier(tla.pipes.ALL)

    with tla.vec.func(mode="simd"):
        cdf_lo = tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(0)).load()
        cdf_hi = tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(1)).load()
        lane = tla.arange(0, order="increase", dtype=tla.Int16)
        mask_i16, _ = tla.update_mask(128, tla.Int16)
        all_ones = tla.full(32767, tla.Int16)
        zero_i16 = tla.full(0, tla.Int16)
        # The high-byte CDF is nondecreasing, so its maximum is the total
        # count.  Use a vector reduction instead of a scalar UB read: this
        # body also runs on a pointer-backed arena (persistent kernel), where
        # scalar accesses inside ``tla.vec.func`` are not allowed.
        total_frag = cdf_hi.reduce(tla.ReductionOp.MAX, mask=mask_i16)
        total_v = tla.full(total_frag, tla.Int16)
        rank_v = tla.add(
            tla.sub(total_v, tla.full(tla.Int16(topk), tla.Int16), mask=mask_i16),
            tla.full(1, tla.Int16),
            mask=mask_i16,
        )
        cand_lo = tla.where(tla.cmp(cdf_lo, rank_v, "ge"), lane, all_ones)
        cand_hi = tla.where(
            tla.cmp(cdf_hi, rank_v, "ge"),
            tla.add(lane, tla.full(128, tla.Int16), mask=mask_i16),
            all_ones,
        )
        target_frag = tla.min(cand_lo, cand_hi, mask=mask_i16).reduce(tla.ReductionOp.MIN, mask=mask_i16)
        target_v = tla.full(target_frag, tla.Int16)
        one_i16 = tla.full(1, tla.Int16)
        c128 = tla.full(128, tla.Int16)
        tm1 = tla.sub(target_v, one_i16, mask=mask_i16)
        prev_lo = tla.where(tla.cmp(lane, tm1, "eq"), cdf_lo, zero_i16).reduce(tla.ReductionOp.ADD, mask=mask_i16)
        prev_hi = tla.where(
            tla.cmp(lane, tla.sub(tm1, c128, mask=mask_i16), "eq"),
            cdf_hi,
            zero_i16,
        ).reduce(tla.ReductionOp.ADD, mask=mask_i16)
        prev = tla.add(prev_lo, prev_hi)
        lorank_v = tla.sub(rank_v, tla.full(prev, tla.Int16), mask=mask_i16)
        cdf_l0 = tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(2)).load()
        cdf_l1 = tla.tile_view(cdf16_t, tla.make_shape(128), tla.make_coord(3)).load()
        lane2 = tla.arange(0, order="increase", dtype=tla.Int16)
        mask_i16b, _ = tla.update_mask(128, tla.Int16)
        all_ones2 = tla.full(32767, tla.Int16)
        cand_l0 = tla.where(tla.cmp(cdf_l0, lorank_v, "ge"), lane2, all_ones2)
        cand_l1 = tla.where(
            tla.cmp(cdf_l1, lorank_v, "ge"),
            tla.add(lane2, tla.full(128, tla.Int16), mask=mask_i16b),
            all_ones2,
        )
        low_target_frag = tla.min(cand_l0, cand_l1, mask=mask_i16b).reduce(tla.ReductionOp.MIN, mask=mask_i16b)
        kth_vec = tla.bitwise_or(
            tla.shift_left(target_v, 8),
            tla.full(low_target_frag, tla.Int16),
        ).bitcast(tla.UInt16)
        selected_store = tla.tile_view(selected_t, tla.make_shape(128), tla.make_coord(0))
        tla.arch.clear_ar()
        chunk_count = (merge_len + tla.Int32(127)) // tla.Int32(128)
        for gt_chunk in tla.range(0, chunk_count, 1):
            gt_keys = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(gt_chunk)).load()
            gt_pos = tla.arange(
                gt_chunk * tla.Int32(128),
                order="increase",
                dtype=tla.Int16,
            )
            # The final chunk is only partially valid; stale merge-buffer
            # keys past merge_len must not enter the gt/eq masks.
            gt_width = merge_len - gt_chunk * tla.Int32(128)
            if gt_width > tla.Int32(128):
                gt_width = tla.Int32(128)
            gt_valid, _ = tla.update_mask(gt_width, tla.Int16)
            gt_mask = tla.bitwise_and(tla.cmp(gt_keys, kth_vec, "gt"), gt_valid)
            gt_packed = tla.squeeze(gt_pos, gt_mask, record_nbytes=True)
            selected_store.store(
                gt_packed,
                tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES),
            )
        for eq_chunk in tla.range(0, chunk_count, 1):
            eq_keys = tla.tile_view(merge_t, tla.make_shape(CHUNK), tla.make_coord(eq_chunk)).load()
            eq_pos = tla.arange(
                eq_chunk * tla.Int32(128),
                order="increase",
                dtype=tla.Int16,
            )
            eq_width = merge_len - eq_chunk * tla.Int32(128)
            if eq_width > tla.Int32(128):
                eq_width = tla.Int32(128)
            eq_valid, _ = tla.update_mask(eq_width, tla.Int16)
            eq_mask = tla.bitwise_and(tla.cmp(eq_keys, kth_vec, "eq"), eq_valid)
            eq_packed = tla.squeeze(eq_pos, eq_mask, record_nbytes=True)
            selected_store.store(
                eq_packed,
                tla.params.UnalignStoreParams(post_mode=tla.params.PostMode.POST_MODE_UPDATE_NBYTES),
            )
        tla.local_mem_bar(tla.params.MemType.VEC_ALL, tla.params.MemType.VEC_ALL)
    tla.pipe_barrier(tla.pipes.ALL)

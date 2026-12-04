# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""NPU device parity and C++ guard tests for Ascend 910C direct Key-Pool kernel."""

from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.ops import kpool_direct_a3


def _require_a3_npu() -> torch.device:
    npu_mod = getattr(torch, "npu", None)
    if npu_mod is None or not npu_mod.is_available():
        pytest.skip("Ascend NPU device required")
    if not kpool_direct_a3._is_a3_device(0, capturing=False):
        pytest.skip("Ascend 910C A3 device required")
    return torch.device("npu:0")


def _try_run_stock_cann_keypool(
    hidden: torch.Tensor,
    key_w: torch.Tensor,
    gate_w: torch.Tensor,
    ape: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    tail_cache_ref: torch.Tensor,
    indexer_cache_ref: torch.Tensor,
    idx_meta: SimpleNamespace,
    tail_meta: SimpleNamespace,
    *,
    norm_eps: float,
) -> bool:
    try:
        import_module("cann_ops_transformer")
        adapters = import_module("vllm_ascend.ops.cann_keypool")
        fused = import_module("vllm_ascend.ops.triton.glm5_next_cann_keypool")
        key_pool_op = torch.ops.cann_ops_transformer.key_pool
    except (ImportError, AttributeError):
        return False

    state = adapters.prepare_keypool_state(tail_cache_ref, idx_meta.start_pos, tail_meta, 4)
    pooled_key = key_pool_op(
        hidden,
        key_w,
        gate_w,
        ape,
        state,
        idx_meta.keypool_state_table,
        idx_meta.keypool_start_offsets,
        norm_weight=norm_w,
        norm_bias=norm_b,
        cu_seqlens=idx_meta.query_start_loc,
        cmp_ratio=4,
        norm_eps=norm_eps,
    )
    tail_key = tail_gate = None
    if tail_meta.cann_inputs.retained_indices is not None:
        tail_hidden = adapters.gather_retained_hidden(hidden, tail_meta.cann_inputs.retained_indices)
        tail_key = F.layer_norm(F.linear(tail_hidden, key_w).float(), (128,), norm_w, norm_b, norm_eps)
        tail_gate = F.linear(tail_hidden, gate_w).float()
    fused.write_keypool_caches(
        tail_cache_ref,
        indexer_cache_ref,
        tail_key,
        tail_gate,
        pooled_key,
        idx_meta,
        tail_meta,
        state,
    )
    torch.npu.synchronize()
    return True


def _run_pairwise_bf16_reference(
    hidden: torch.Tensor,
    key_w: torch.Tensor,
    gate_w: torch.Tensor,
    ape: torch.Tensor,
    norm_w: torch.Tensor,
    norm_b: torch.Tensor,
    tail_cache_init: torch.Tensor,
    indexer_cache_init: torch.Tensor,
    qsl: torch.Tensor,
    start_offsets: torch.Tensor,
    history_indices: torch.Tensor,
    write_indices: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    page_rows: int,
    speculative: bool,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    k_lin = F.linear(hidden.cpu(), key_w.cpu()).float()
    g_lin = F.linear(hidden.cpu(), gate_w.cpu()).float()
    mean = k_lin.mean(dim=-1, keepdim=True)
    var = ((k_lin - mean) ** 2).mean(dim=-1, keepdim=True)
    k_norm = (k_lin - mean) / torch.sqrt(var + norm_eps) * norm_w.cpu() + norm_b.cpu()
    ape_c = ape.cpu()
    qsl_c = qsl.cpu().tolist()
    s_offs = start_offsets.cpu().tolist()
    hist_c = history_indices.cpu().tolist()
    write_c = write_indices.cpu().tolist()
    slot_c = slot_mapping.cpu().tolist()
    ref_tail = tail_cache_init.cpu().clone()
    ref_idx = indexer_cache_init.cpu().clone()
    tail_cap = ref_tail.shape[1]
    write_w = write_indices.shape[1]

    for r, s_off in enumerate(s_offs):
        q0, q1 = qsl_c[r], qsl_c[r + 1]
        ring_k = torch.zeros((4, 128), dtype=torch.float32)
        ring_g = torch.zeros((4, 128), dtype=torch.float32)
        for h in range(s_off):
            h_idx = hist_c[r][h]
            if h_idx >= 0:
                page, row_in_page = divmod(h_idx, page_rows)
                if page < ref_tail.shape[0] and row_in_page < tail_cap:
                    ring_k[h] = ref_tail[page, row_in_page, :128]
                    ring_g[h] = ref_tail[page, row_in_page, 128:]
        ret_start = q1 - write_w
        for step in range(q1 - q0):
            tok = q0 + step
            pos = (s_off + step) & 3
            ring_k[pos] = k_norm[tok]
            ring_g[pos] = g_lin[tok]
            if speculative:
                w_col = tok - ret_start
                if 0 <= w_col < write_w:
                    dest = write_c[r][w_col]
                    if dest >= 0:
                        page, row_in_page = divmod(dest, page_rows)
                        if page < ref_tail.shape[0] and row_in_page < tail_cap:
                            ref_tail[page, row_in_page, :128] = k_norm[tok]
                            ref_tail[page, row_in_page, 128:] = g_lin[tok]
            if pos == 3:
                slot = slot_c[tok]
                if slot >= 0:
                    logits = ring_g + ape_c
                    p = torch.softmax(logits, dim=0).to(torch.bfloat16).float()
                    z = p * ring_k
                    pooled = ((z[0] + z[2]) + (z[1] + z[3])).to(torch.bfloat16)
                    blk, off = divmod(slot, ref_idx.shape[1])
                    ref_idx[blk, off, 0] = pooled
        if not speculative:
            final_len = (s_off + (q1 - q0)) & 3
            for p_idx in range(min(final_len, write_w)):
                dest = write_c[r][p_idx]
                if dest >= 0:
                    page, row_in_page = divmod(dest, page_rows)
                    if page < ref_tail.shape[0] and row_in_page < tail_cap:
                        ref_tail[page, row_in_page, :128] = ring_k[p_idx]
                        ref_tail[page, row_in_page, 128:] = ring_g[p_idx]
    return ref_tail, ref_idx


@pytest.mark.parametrize("speculative", [False, True])
def test_kpool_direct_device_grid_stride_parity(monkeypatch, speculative: bool):
    """Device parity for grid-stride KeyPool (B=96 > AIV count) with non-sentinel history and speculative mode."""
    dev = _require_a3_npu()

    monkeypatch.setenv("VLLM_ASCEND_INDEXER_KPOOL_DIRECT", "1")
    assert kpool_direct_a3.prepare_kpool_direct_ready(dev) is True

    torch.manual_seed(41 + int(speculative))
    B, L, page_rows, tail_cap = 96, 5, 8, 7
    T = B * L
    # Stock CANN aclnnKeyPool requires hidden_size in [1024, 10240] and 512-aligned.
    hidden_size = 1024
    hidden = torch.randn((T, hidden_size), dtype=torch.bfloat16, device=dev) * 0.1
    key_w = torch.randn((128, hidden_size), dtype=torch.bfloat16, device=dev) * 0.1
    gate_w = torch.randn((128, hidden_size), dtype=torch.bfloat16, device=dev) * 0.1
    ape = torch.randn((4, 128), dtype=torch.float32, device=dev) * 0.1
    norm_w = torch.randn((128,), dtype=torch.float32, device=dev) * 0.2 + 1.0
    norm_b = torch.randn((128,), dtype=torch.float32, device=dev) * 0.1

    # Pre-populate non-sentinel history in tail_cache so s_off > 0 requests exercise real history reads.
    tail_backing = torch.randn((B, page_rows, 256), dtype=torch.float32, device=dev) * 0.2
    tail_backing_ref = tail_backing.clone()
    tail_cache = tail_backing[:, :tail_cap, :]
    tail_cache_ref = tail_backing_ref[:, :tail_cap, :]
    indexer_cache = torch.zeros((8, 32, 1, 128), dtype=torch.bfloat16, device=dev)
    indexer_cache_ref = torch.zeros_like(indexer_cache)

    qsl = torch.arange(0, T + 1, L, dtype=torch.int32, device=dev)
    start_offsets = torch.tensor([r % 4 for r in range(B)], dtype=torch.int32, device=dev)
    history_indices = (torch.arange(B, dtype=torch.int64, device=dev)[:, None] * page_rows) + torch.arange(
        4, dtype=torch.int64, device=dev
    )

    slot_mapping = torch.full((T,), -1, dtype=torch.int64, device=dev)
    pooled_slots: list[int] = []
    next_slot = 0
    for r in range(B):
        s_off = r % 4
        for step in range(L):
            if ((s_off + step) & 3) == 3:
                slot_mapping[r * L + step] = next_slot
                pooled_slots.append(next_slot)
                next_slot += 1

    if speculative:
        write_w = L
        write_indices = (torch.arange(B, dtype=torch.int64, device=dev)[:, None] * page_rows) + (
            torch.arange(write_w, dtype=torch.int64, device=dev) % tail_cap
        )
        retained_indices = torch.arange(B, dtype=torch.int64, device=dev)[:, None] * L + torch.arange(
            write_w, dtype=torch.int64, device=dev
        )
        state_indices = torch.zeros((B, write_w), dtype=torch.int64, device=dev)
    else:
        write_w = 4
        write_rows = torch.full((B, write_w), -1, dtype=torch.int64)
        state_rows = torch.zeros((B, write_w), dtype=torch.int64)
        for r in range(B):
            s_off = r % 4
            end = s_off + L
            final_len = end & 3
            state_base = (r + 1 + (B if end >= 4 else 0)) * 4
            for p_idx in range(write_w):
                state_rows[r, p_idx] = state_base + p_idx
                if p_idx < final_len:
                    write_rows[r, p_idx] = r * page_rows + ((4 + p_idx) % tail_cap)
        write_indices = write_rows.to(dev)
        state_indices = state_rows.to(dev)
        retained_indices = None

    cols = 1 + (L + 3) // 4
    rows_i32 = torch.arange(1, B + 1, dtype=torch.int32, device=dev)
    state_table = (rows_i32 + B)[:, None].expand(B, cols).clone()
    state_table[:, 0] = rows_i32

    pooled_cap = min(T, T // 4 + B)
    pooled_slot_mapping = torch.full((pooled_cap,), -1, dtype=torch.int64, device=dev)
    pooled_slot_mapping[: len(pooled_slots)] = torch.tensor(pooled_slots, dtype=torch.int64, device=dev)

    idx_meta = SimpleNamespace(
        query_metadata=None,
        query_start_loc=qsl,
        start_pos=start_offsets,
        keypool_start_offsets=start_offsets,
        keypool_state_table=state_table,
        slot_mapping=slot_mapping,
        pooled_slot_mapping=pooled_slot_mapping,
    )
    tail_meta = SimpleNamespace(
        cann_inputs=SimpleNamespace(
            history_indices=history_indices,
            write_indices=write_indices,
            state_indices=state_indices,
            page_rows=page_rows,
            retained_indices=retained_indices,
        )
    )

    tail_ver_before = tail_cache._version
    idx_ver_before = indexer_cache._version
    ok = kpool_direct_a3.try_direct_keypool_compress_and_write(
        hidden,
        key_w,
        gate_w,
        ape,
        norm_w,
        norm_b,
        tail_cache,
        indexer_cache,
        idx_meta,
        tail_meta,
        pool_size=4,
        head_dim=128,
        norm_eps=1e-6,
    )
    assert ok is True
    assert tail_cache._version > tail_ver_before
    assert indexer_cache._version > idx_ver_before
    torch.npu.synchronize()

    used_stock = _try_run_stock_cann_keypool(
        hidden,
        key_w,
        gate_w,
        ape,
        norm_w,
        norm_b,
        tail_cache_ref,
        indexer_cache_ref,
        idx_meta,
        tail_meta,
        norm_eps=1e-6,
    )
    if used_stock:
        ref_tail = tail_cache_ref.cpu()
        ref_idx = indexer_cache_ref.cpu()
    else:
        ref_tail, ref_idx = _run_pairwise_bf16_reference(
            hidden,
            key_w,
            gate_w,
            ape,
            norm_w,
            norm_b,
            tail_cache_ref,
            indexer_cache_ref,
            qsl,
            start_offsets,
            history_indices,
            write_indices,
            slot_mapping,
            page_rows=page_rows,
            speculative=speculative,
            norm_eps=1e-6,
        )

    torch.testing.assert_close(tail_cache.cpu(), ref_tail, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(indexer_cache.cpu().float(), ref_idx.float(), atol=2e-2, rtol=2e-2)


def test_kpool_direct_device_shared_page_slab_and_cpp_guards(monkeypatch):
    """C++ binding enforces shared-page slab invariants, opt-in flag, norm_eps, and requires_grad."""
    dev = _require_a3_npu()

    monkeypatch.setenv("VLLM_ASCEND_INDEXER_KPOOL_DIRECT", "1")
    assert kpool_direct_a3.prepare_kpool_direct_ready(dev) is True

    num_blocks = 4
    page_rows = 8
    slab = torch.zeros((num_blocks * page_rows * 256,), dtype=torch.float32, device=dev)
    tail_cache = torch.as_strided(slab, size=(num_blocks, 7, 256), stride=(page_rows * 256, 256, 1))
    indexer_cache = torch.as_strided(
        slab.view(torch.bfloat16), size=(num_blocks, 32, 1, 128), stride=(32 * 128, 128, 128, 1)
    )

    # 5 tokens with start_offset=0 completes 1 compressed pool (step 3 -> slot 67 in block 2)
    # AND writes 1 residual tail row (row 12 = block 1, row 4) into the shared slab.
    torch.manual_seed(7)
    hidden = torch.randn((5, 16), dtype=torch.bfloat16, device=dev) * 0.2 + 0.5
    key_w = torch.randn((128, 16), dtype=torch.bfloat16, device=dev) * 0.2 + 0.1
    gate_w = torch.randn((128, 16), dtype=torch.bfloat16, device=dev) * 0.2 + 0.1
    ape = torch.randn((4, 128), dtype=torch.float32, device=dev) * 0.1
    qsl = torch.tensor([0, 5], dtype=torch.int32, device=dev)
    start_offsets = torch.tensor([0], dtype=torch.int32, device=dev)
    # Tail uses physical block 1 (rows 8..14); indexer writes to disjoint physical block 2 (slot 67).
    history_indices = torch.tensor([[8, 9, 10, 11]], dtype=torch.int64, device=dev)
    write_indices = torch.tensor([[12, 13, 14, 8]], dtype=torch.int64, device=dev)
    slot_mapping = torch.tensor([64, 65, 66, 67, -1], dtype=torch.int64, device=dev)

    idx_meta = SimpleNamespace(
        query_metadata=None,
        query_start_loc=qsl,
        keypool_start_offsets=start_offsets,
        slot_mapping=slot_mapping,
    )
    tail_meta = SimpleNamespace(
        cann_inputs=SimpleNamespace(
            history_indices=history_indices,
            write_indices=write_indices,
            page_rows=page_rows,
            retained_indices=None,
        )
    )

    # 1. Default (allow_shared_page_backing=False) must reject overlapping tail/indexer caches.
    assert (
        kpool_direct_a3.try_direct_keypool_compress_and_write(
            hidden,
            key_w,
            gate_w,
            ape,
            None,
            None,
            tail_cache,
            indexer_cache,
            idx_meta,
            tail_meta,
            pool_size=4,
            head_dim=128,
            norm_eps=1e-6,
            allow_shared_page_backing=False,
        )
        is False
    )

    # 2. Invalid norm_eps (zero, negative, FP32 subnormal, inf) must reject cleanly in C++.
    for bad_eps in (0.0, -1e-6, 1e-42, float("inf")):
        assert (
            kpool_direct_a3.try_direct_keypool_compress_and_write(
                hidden,
                key_w,
                gate_w,
                ape,
                None,
                None,
                tail_cache,
                indexer_cache,
                idx_meta,
                tail_meta,
                pool_size=4,
                head_dim=128,
                norm_eps=bad_eps,
                allow_shared_page_backing=True,
            )
            is False
        )

    # 3. Shifted base pointer and mismatched block count must reject even with allow_shared_page_backing=True.
    shifted_indexer = torch.as_strided(
        slab.view(torch.bfloat16)[128:], size=(num_blocks - 1, 32, 1, 128), stride=(32 * 128, 128, 128, 1)
    )
    assert (
        kpool_direct_a3.try_direct_keypool_compress_and_write(
            hidden,
            key_w,
            gate_w,
            ape,
            None,
            None,
            tail_cache,
            shifted_indexer,
            idx_meta,
            tail_meta,
            pool_size=4,
            head_dim=128,
            norm_eps=1e-6,
            allow_shared_page_backing=True,
        )
        is False
    )
    short_indexer = indexer_cache[:-1]
    assert (
        kpool_direct_a3.try_direct_keypool_compress_and_write(
            hidden,
            key_w,
            gate_w,
            ape,
            None,
            None,
            tail_cache,
            short_indexer,
            idx_meta,
            tail_meta,
            pool_size=4,
            head_dim=128,
            norm_eps=1e-6,
            allow_shared_page_backing=True,
        )
        is False
    )

    # 4. Authorized exact GLM-Next shared-page slab succeeds and writes BOTH compressed indexer and residual tail rows.
    assert (
        kpool_direct_a3.try_direct_keypool_compress_and_write(
            hidden,
            key_w,
            gate_w,
            ape,
            None,
            None,
            tail_cache,
            indexer_cache,
            idx_meta,
            tail_meta,
            pool_size=4,
            head_dim=128,
            norm_eps=1e-6,
            allow_shared_page_backing=True,
        )
        is True
    )
    torch.npu.synchronize()
    assert indexer_cache[2, 3, 0].abs().sum().item() > 0.0
    assert tail_cache[1, 4].abs().sum().item() > 0.0

    # 5. requires_grad=True output caches must reject cleanly and leave caches untouched.
    grad_tail_backing = torch.zeros((num_blocks, page_rows, 256), dtype=torch.float32, device=dev, requires_grad=True)
    grad_tail = grad_tail_backing[:, :7, :]
    sep_idx = torch.zeros((num_blocks, 32, 1, 128), dtype=torch.bfloat16, device=dev)
    assert (
        kpool_direct_a3.try_direct_keypool_compress_and_write(
            hidden,
            key_w,
            gate_w,
            ape,
            None,
            None,
            grad_tail,
            sep_idx,
            idx_meta,
            tail_meta,
            pool_size=4,
            head_dim=128,
            norm_eps=1e-6,
            allow_shared_page_backing=False,
        )
        is False
    )
    assert torch.equal(grad_tail.detach().cpu(), torch.zeros_like(grad_tail.detach().cpu()))
    assert torch.equal(sep_idx.cpu(), torch.zeros_like(sep_idx.cpu()))

    sep_tail_backing = torch.zeros((num_blocks, page_rows, 256), dtype=torch.float32, device=dev)
    sep_tail = sep_tail_backing[:, :7, :]
    grad_idx = torch.zeros((num_blocks, 32, 1, 128), dtype=torch.bfloat16, device=dev, requires_grad=True)
    assert (
        kpool_direct_a3.try_direct_keypool_compress_and_write(
            hidden,
            key_w,
            gate_w,
            ape,
            None,
            None,
            sep_tail,
            grad_idx,
            idx_meta,
            tail_meta,
            pool_size=4,
            head_dim=128,
            norm_eps=1e-6,
            allow_shared_page_backing=False,
        )
        is False
    )
    assert torch.equal(sep_tail.cpu(), torch.zeros_like(sep_tail.cpu()))
    assert torch.equal(grad_idx.detach().cpu(), torch.zeros_like(grad_idx.detach().cpu()))

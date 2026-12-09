# SPDX-License-Identifier: Apache-2.0
import gc
from types import SimpleNamespace

import pytest
import torch

if not (pytest.importorskip("torch_npu") and torch.npu.is_available()):
    pytest.skip("Requires an Ascend NPU", allow_module_level=True)


def _run_mixed_batch_sfa(h: int, q: int) -> None:
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.distributed.kv_transfer.selected_kv_prefill.plan import (
        EXPECTED_UNION_LAYOUT,
        SelectedWorkspaceSpec,
    )
    from vllm_ascend.utils import enable_custom_op

    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("A3 selected-KV kernel")
    t, dev, rows, moff, tc = torch, torch.device("npu:0"), 128, 4096, torch.testing.assert_close
    enable_custom_op()
    ops = t.ops._C_ascend
    assert tuple(ops.selected_kv_union_layout()) == EXPECTED_UNION_LAYOUT

    reqs, sel_rows = (4, (0, 2, 3)) if h <= 262144 else (3, (0, 2))
    cols, gen = (h + q + rows - 1) // rows, t.Generator().manual_seed(31031)
    npages, sh = reqs * cols + 2, (reqs * cols + 2, rows, 1)
    table_cpu = t.randperm(reqs * cols, generator=gen).reshape(reqs, cols).to(t.int32) + 1
    table_cpu[list(sel_rows), 0] = table_cpu[1, 0]
    p_n = t.randint(-8, 8, (*sh, 512), generator=gen, dtype=t.int8)
    p_r = t.randn((*sh, 64), generator=gen).to(t.bfloat16).view(t.int8)
    ref_cpu = t.cat((p_n, p_r, (t.rand((*sh, 4), generator=gen) * 0.05 + 0.05).view(t.int8)), dim=-1)
    ref, src, dst_cpu = ref_cpu.to(dev), ref_cpu.to(dev).clone(), ref_cpu.clone()
    om = sorted({p for r in sel_rows for p in table_cpu[r, 1 : h // rows].tolist()})
    dst_cpu[om] = -1
    exp_cpu, dst = dst_cpu.clone(), dst_cpu.to(dev)
    bases = t.tensor(
        [src.data_ptr() - moff + p * (rows * 656) if p in om else 0 for p in range(npages)],
        dtype=t.uint64,
    ).to(dev)
    z_dev = lambda s, dt: t.zeros(s, dtype=dt, device=dev)
    lq, base = t.arange(q, dtype=t.int32)[:, None], t.arange(2048, dtype=t.int32)[None, :] * 17
    topk_cpu = t.cat([t.cat([((base + lq * 79 + r * 11) % h)[:, :-2], h + lq, lq * 0 - 1], 1) for r in range(reqs)], 0)
    topk_cpu, exp_ids, om_t = topk_cpu.reshape(reqs * q, 1, 2048), [], t.tensor(om, dtype=t.int32)
    for row in sel_rows:
        flat = topk_cpu[row * q : (row + 1) * q].flatten()
        exp_ids.append(ids_i := t.unique(flat[(flat >= 0) & (flat < h)], sorted=True))
        pages, mask = table_cpu[row, ids_i // rows], t.isin(table_cpu[row, ids_i // rows], om_t)
        exp_cpu[pages[mask], (ids_i % rows)[mask]] = ref_cpu[pages[mask], (ids_i % rows)[mask]]
    assert all(not t.equal(a, b) for i, a in enumerate(exp_ids) for b in exp_ids[i + 1 :])

    n_sel = len(sel_rows)
    spec = SelectedWorkspaceSpec.from_bounds(reqs * q, n_sel, h)
    sc, out = ([t.empty(s, dtype=t.int32, device=dev) for s in sp] for sp in (spec.scratch_shapes, spec.output_shapes))
    padded, topk = z_dev((reqs, cols + 3), t.int32), topk_cpu.to(dev)
    padded[:, :cols].copy_(table_cpu.to(dev))
    meta = t.tensor([[r, h, r * q, q] for r in sel_rows], dtype=t.int32, device=dev)
    ops.selected_kv_union_plan(
        topk,
        sc,
        out,
        [h] * n_sel,
        [r * q for r in sel_rows],
        [q] * n_sel,
        spec.union_capacity,
        rows,
        1,
    )
    ops.selected_kv_inplace_copy(
        out[0],
        out[1],
        bases,
        meta,
        padded[:, :cols],
        [dst],
        [moff],
        [656],
        [rows * 656],
        rows,
        1,
    )
    t.npu.synchronize()
    for i, exp in enumerate(exp_ids):
        assert out[1].cpu()[i, :5].tolist() == [len(exp), q, len(exp) + q, 0, 0]
        tc(out[0].cpu()[i, : len(exp)], exp, atol=0, rtol=0)
    tc(dst.cpu(), exp_cpu, atol=0, rtol=0)
    tc(src.cpu(), ref_cpu, atol=0, rtol=0)
    del src

    ql, kl = t.arange(1, reqs + 1, dtype=t.int32, device=dev) * q, t.full((reqs,), h + q, dtype=t.int32, device=dev)
    kw = {"query": t.randn((reqs * q, 16, 576), generator=gen).to(t.bfloat16).to(dev), "sparse_indices": topk}
    kw |= {"scale_value": 576**-0.5, "sparse_block_size": 1, "block_table": table_cpu.to(dev), "layout_query": "TND"}
    kw |= {"layout_kv": "PA_BSND", "sparse_mode": 3, "actual_seq_lengths_query": ql, "actual_seq_lengths_kv": kl}
    kw |= {"attention_mode": 2, "tile_size": 128, "quant_scale_repo_mode": 1, "key_quant_mode": 2}
    kw |= {"value_quant_mode": 2, "rope_head_dim": 64, "return_softmax_lse": False}
    fn = ops.npu_kv_quant_sparse_flash_attention_vllm
    sfa = lambda c: r[0] if isinstance(r := fn(key=c, value=c, **kw), tuple) else r
    full_out, sel_out = sfa(ref), sfa(dst)
    # Perturb omitted pages in ref so non-triviality fails if SFA reads zero/garbage from unselected slots.
    pert = ref.clone()
    pert[om] = ~pert[om]
    pert_out = sfa(pert)
    t.npu.synchronize()
    assert t.isfinite(sel_out.cpu()).all()
    assert not t.equal(pert_out.cpu(), full_out.cpu())
    tc(sel_out.cpu(), full_out.cpu(), atol=0, rtol=0)

    import torch_npu

    if hasattr(torch_npu, "npu_kv_quant_sparse_flash_attention"):
        cann_kw = {k: v for k, v in kw.items() if k not in ("query", "sparse_indices", "return_softmax_lse")}
        cann_fn = torch_npu.npu_kv_quant_sparse_flash_attention
        cann_sfa = lambda c: r[0] if isinstance(r := cann_fn(kw["query"], c, c, topk, **cann_kw), tuple) else r
        cann_full, cann_sel = cann_sfa(ref), cann_sfa(dst)
        t.npu.synchronize()
        assert t.isfinite(cann_sel.cpu()).all()
        tc(cann_sel.cpu(), cann_full.cpu(), atol=0, rtol=0)


@pytest.mark.parametrize("h,q", [(65536, 1), (65536, 128), (65537, 125), (65663, 127), (262144, 2048), (1048576, 4)])
@torch.inference_mode()
def test_selected_kv_ops_preserve_exact_mixed_batch_sfa(h, q):
    try:
        _run_mixed_batch_sfa(h, q)
    finally:
        gc.collect()
        torch.npu.synchronize()
        torch.npu.empty_cache()


def _run_page_major_indexer(monkeypatch) -> None:
    from vllm_ascend.attention import indexer as indexer_module
    from vllm_ascend.attention.indexer import AscendSFAIndexerBackend
    from vllm_ascend.core.indexer_cache_config import indexer_page_transfer_view
    from vllm_ascend.device import device_op
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.utils import enable_custom_op
    from vllm_ascend.worker.v2 import attn_utils

    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("A3 page-major V2 indexer kernel")
    enable_custom_op()

    dev = torch.device("npu:0")
    pages, page_tokens, page_bytes = 4, 128, 16640
    seq_len, q_len, num_heads_q, head_dim, topk = 259, 4, 64, 128, 32
    phys_pages = (2, 0, 3)

    raw = torch.full((pages * page_bytes,), -37, dtype=torch.int8, device=dev)
    caches = attn_utils.create_cache_component_views(
        raw,
        [(pages, page_tokens, 1, head_dim), (pages, page_tokens, 1, 1)],
        [torch.int8, torch.float16],
        page_bytes,
    )
    key_view, scale_view = caches
    assert key_view.stride(0) == 16640 and scale_view.stride(0) == 8320
    transfer_view = indexer_page_transfer_view(tuple(caches))
    assert transfer_view.shape == (pages, page_tokens, 130)
    assert transfer_view.stride(0) == 16640 and transfer_view.data_ptr() == raw.data_ptr()

    gen = torch.Generator().manual_seed(20261209)
    k_li_valid_cpu = torch.randint(-4, 5, (seq_len, head_dim), generator=gen, dtype=torch.int8)
    # Give the first four columns a positive signal and strictly distinct FP16 scales to avoid Top-32 ties.
    k_li_valid_cpu[:, :4] = 8
    perm = torch.randperm(seq_len, generator=gen)
    k_scale_valid_cpu = ((perm.to(torch.float32) + 16.0) / 64.0).to(torch.float16).unsqueeze(1)

    valid_slots = [phys_pages[s // page_tokens] * page_tokens + (s % page_tokens) for s in range(seq_len)]
    slot_vals = [-1, -1, -1, *valid_slots[:128], -1, -1, *valid_slots[128:], -1, -1, -1, -1]
    k_rows, s_rows = [], []
    v_idx = 0
    for slot in slot_vals:
        if slot == -1:
            k_rows.append(torch.full((1, head_dim), 127, dtype=torch.int8))
            s_rows.append(torch.full((1, 1), 99.0, dtype=torch.float16))
        else:
            k_rows.append(k_li_valid_cpu[v_idx : v_idx + 1])
            s_rows.append(k_scale_valid_cpu[v_idx : v_idx + 1])
            v_idx += 1
    assert v_idx == seq_len

    k_li_write = torch.cat(k_rows, dim=0).to(dev)
    k_scale_write = torch.cat(s_rows, dim=0).to(dev)
    slot_mapping = torch.tensor(slot_vals, dtype=torch.int32, device=dev)

    impl = object.__new__(AscendSFAIndexerBackend)
    impl.k_cache = SimpleNamespace(kv_cache=tuple(caches))
    with monkeypatch.context() as mp:
        mp.setattr(indexer_module, "indexer_page_major_enabled", lambda: True)
        impl.write_cache(k_li_write, k_scale_write, slot_mapping)
    torch.npu.synchronize()

    expected_raw_cpu = torch.full((pages * page_bytes,), -37, dtype=torch.int8)
    expected_pages = expected_raw_cpu.view(pages, page_bytes)
    for s in range(seq_len):
        p = phys_pages[s // page_tokens]
        r = s % page_tokens
        expected_pages[p, r * head_dim : (r + 1) * head_dim] = k_li_valid_cpu[s]
        expected_pages[p, page_tokens * head_dim :].view(torch.float16)[r] = k_scale_valid_cpu[s, 0]
    assert torch.equal(raw.cpu(), expected_raw_cpu)

    q_li_cpu = torch.randint(-4, 5, (q_len, num_heads_q, head_dim), generator=gen, dtype=torch.int8)
    q_li_cpu[:, :, :4] = 8
    q_scale_cpu = ((torch.randint(1, 16, (q_len, num_heads_q), generator=gen)).to(torch.float32) / 16.0).to(
        torch.float16
    )
    weights_cpu = ((torch.randint(1, 16, (q_len, num_heads_q), generator=gen)).to(torch.float32) / 16.0).to(
        torch.float16
    )

    # Independent dense FP32 reference across causal visible keys s <= seq_len - q_len + t.
    qk_dots = torch.einsum("thd,sd->ths", q_li_cpu.float(), k_li_valid_cpu.float())
    scaled = torch.relu(qk_dots * q_scale_cpu.float().unsqueeze(-1) * k_scale_valid_cpu.float().view(1, 1, seq_len))
    dense_scores = (scaled * weights_cpu.float().unsqueeze(-1)).sum(dim=1)  # (q_len, seq_len)
    ref_topk = []
    for t_idx in range(q_len):
        causal_len = seq_len - q_len + t_idx + 1
        row_scores = dense_scores[t_idx, :causal_len]
        sorted_scores, _ = torch.sort(row_scores, descending=True)
        assert (sorted_scores[topk - 1] - sorted_scores[topk]).item() > 1e-2
        ref_topk.append(torch.topk(row_scores, topk).indices.to(torch.int32))
    ref_sorted = torch.sort(torch.stack(ref_topk, dim=0), dim=-1).values

    block_table = torch.tensor([list(phys_pages)], dtype=torch.int32, device=dev)
    seq_lens_q = torch.tensor([q_len], dtype=torch.int32, device=dev)
    seq_lens_k = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    q_li_dev = q_li_cpu.to(dev)
    q_scale_dev = q_scale_cpu.to(dev)
    weights_dev = weights_cpu.to(dev)
    attn_meta = SimpleNamespace(block_table=block_table)

    with monkeypatch.context() as mp:
        mp.setattr(device_op, "indexer_page_major_enabled", lambda: True)
        actual_topk = device_op.BaseDeviceAdaptor.indexer_select_post_process(
            q_li_dev,
            q_scale_dev,
            (q_len, num_heads_q, head_dim),
            weights_dev,
            tuple(caches),
            0,
            1,
            attn_meta,
            seq_lens_q,
            seq_lens_k,
            True,
            False,
            True,
            topk=topk,
        )

    legacy_k = torch.zeros((pages, page_tokens, 1, head_dim), dtype=torch.int8, device=dev)
    legacy_s = torch.zeros((pages, page_tokens, 1, 1), dtype=torch.float16, device=dev)
    for s in range(seq_len):
        p = phys_pages[s // page_tokens]
        r = s % page_tokens
        legacy_k[p, r, 0].copy_(k_li_valid_cpu[s].to(dev))
        legacy_s[p, r, 0, 0].copy_(k_scale_valid_cpu[s, 0].to(dev))

    with monkeypatch.context() as mp:
        mp.setattr(device_op, "indexer_page_major_enabled", lambda: False)
        legacy_topk = device_op.BaseDeviceAdaptor.indexer_select_post_process(
            q_li_dev,
            q_scale_dev,
            (q_len, num_heads_q, head_dim),
            weights_dev,
            (legacy_k, legacy_s),
            0,
            1,
            attn_meta,
            seq_lens_q,
            seq_lens_k,
            True,
            False,
            True,
            topk=topk,
        )
    torch.npu.synchronize()

    actual_sorted = torch.sort(actual_topk.cpu().reshape(q_len, topk).to(torch.int32), dim=-1).values
    legacy_sorted = torch.sort(legacy_topk.cpu().reshape(q_len, topk).to(torch.int32), dim=-1).values
    assert torch.equal(actual_sorted, ref_sorted)
    assert torch.equal(actual_sorted, legacy_sorted)


@torch.inference_mode()
def test_page_major_triton_store_and_v2_indexer_match_dense_reference(monkeypatch):
    try:
        _run_page_major_indexer(monkeypatch)
    finally:
        gc.collect()
        torch.npu.synchronize()
        torch.npu.empty_cache()

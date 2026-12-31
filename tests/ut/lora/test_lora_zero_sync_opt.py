# SPDX-License-Identifier: Apache-2.0
import inspect
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.lora import fused_moe, lora_ops, punica_npu
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAllGather


def _w(mp: pytest.MonkeyPatch, n: int = 8, m: int = 1) -> punica_npu.PunicaWrapperNPU:
    mp.setattr(punica_npu, "get_ascend_device_type", lambda: punica_npu.AscendDeviceType.A3)
    mp.setattr(punica_npu, "refresh_all_lora_classes", lambda: None)
    cfg = SimpleNamespace(max_loras=m, max_lora_rank=8, fully_sharded_loras=False, lora_dtype=torch.bfloat16)
    return punica_npu.PunicaWrapperNPU(n, 8, "cpu", lora_config=cfg)


def test_cpu_rle_zero_sync_and_decode_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    exp = ([0, 2, 4, 5], [2, 2, 1, 1], [-1, 0, -1, 1], 4, 2, 6, False)
    assert punica_npu._compute_prefill_meta_from_index_mapping([0, -1, 7, 7, 0, 9], [7, 9, 7]) == exp
    with torch.inference_mode():
        assert punica_npu._tensor_version_token(torch.zeros(2)) is None

    w = _w(monkeypatch, n=8, m=2)
    pf = SimpleNamespace(index_mapping=(7, 7, 0, 9), prompt_mapping=(7, 9), is_prefill=True)
    with patch.object(torch, "unique_consecutive", side_effect=AssertionError("sync")):
        w.update_metadata(pf, [7, 9], 2, 32)
    assert (w.batch_size, w.max_length, w.token_nums, w.no_lora) == (3, 2, 4, False)
    assert w._seq_start_locs[:3].tolist() == [0, 2, 3] and w._lora_indices_per_batch[:3].tolist() == [0, -1, 1]

    # Steady-state decode update_metadata cache skips redundant H2D copies and invalidates on mutation.
    wd = _w(monkeypatch, n=8, m=1)
    dm = SimpleNamespace(index_mapping=(5, 5), prompt_mapping=(5, 5), is_prefill=False)
    wd.update_metadata(dm, [5], 1, 32)
    with patch.object(punica_npu.PunicaWrapperBase, "update_metadata", side_effect=AssertionError("cache miss")):
        wd.update_metadata(dm, [5], 1, 32)
    wd._token_lora_indices[0] = -1
    base_upd = punica_npu.PunicaWrapperBase.update_metadata
    with patch.object(punica_npu.PunicaWrapperBase, "update_metadata", autospec=True, side_effect=base_upd) as sp:
        wd.update_metadata(dm, [5], 1, 32)
        assert sp.call_count == 1 and wd._token_lora_indices[:2].tolist() == [0, 0]


def test_packed_w13_combined_rank_guard_and_zero_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    can_pack = lora_ops.can_pack_fused_moe_2slice_w13
    for r, ok in ((8, True), (16, True), (32, True), (64, False)):
        assert can_pack(r, 256, torch.bfloat16, use_triton_lora=True, out_size=128) is ok
    assert not can_pack(16, 256, torch.bfloat16, use_triton_lora=False, use_torch_ops=True)

    monkeypatch.setattr(fused_moe, "get_ascend_device_type", lambda: fused_moe.AscendDeviceType.A3)
    bf16, fp16 = torch.bfloat16, torch.float16
    for r, out_sz, in_dt, lora_dt, ok in (
        (32, 128, bf16, bf16, True),
        (64, 128, bf16, bf16, False),
        (32, 128, bf16, fp16, False),
        (32, 16, bf16, bf16, False),
    ):
        moe = object.__new__(fused_moe.AscendFusedMoEWithLoRA)
        moe._w13_slices, moe.moe_config = 2, SimpleNamespace(in_dtype=in_dt)
        moe.w13_lora_a_stacked = (torch.zeros(1, 2, r, 256, dtype=lora_dt), torch.zeros(1, 2, r, 256, dtype=lora_dt))
        b_o = (torch.zeros(1, 2, out_sz, r, dtype=lora_dt), torch.zeros(1, 2, out_sz, r, dtype=lora_dt))
        set_b = lambda s, *_, v=b_o: setattr(s, "w13_lora_b_stacked", v)  # noqa: E731
        with patch.object(fused_moe.FusedMoEWithLoRA, "_create_lora_b_weights", set_b):
            moe._create_lora_b_weights(1, SimpleNamespace(max_lora_rank=r))  # type: ignore[arg-type]
        assert (moe._w13_lora_a_packed is not None) is ok and (moe._w13_lora_b_packed is not None) is ok
        assert ok or all(t.is_contiguous() for t in (*moe.w13_lora_a_stacked, *moe.w13_lora_b_stacked))

    w = _w(monkeypatch)
    ranks: list[int] = []

    def _mv(x: torch.Tensor, m: torch.Tensor, out: torch.Tensor, idx: torch.Tensor, sc: float, add: bool) -> None:
        for i, k in enumerate(idx.tolist()):
            if k >= 0:
                d = ((x[i].float() @ m[k].float().T) * sc).to(out.dtype)
                out[i] = out[i] + d if add else d

    def _sh(x: torch.Tensor, a: torch.Tensor, o: torch.Tensor, idx: torch.Tensor, sc: float) -> None:
        ranks.append(int(a.shape[-2]))
        o.zero_()
        _mv(x, a, o, idx, sc, False)

    monkeypatch.setattr(w, "bgmv_shrink", _sh)
    monkeypatch.setattr(w, "bgmv_expand", lambda x, b, o, idx, add_inputs=True: _mv(x, b, o, idx, 1.0, add_inputs))
    monkeypatch.setattr(
        w,
        "bgmv_expand_slice",
        lambda x, b, o, idx, off, sz, add_inputs=True: _mv(x, b, o[:, off : off + sz], idx, 1.0, add_inputs),
    )
    torch.manual_seed(0)
    x, y0 = torch.randn(4, 32, dtype=bf16), torch.randn(4, 32, dtype=bf16)
    a_p, b_p = torch.randn(1, 2, 2, 8, 32, dtype=bf16) * 0.2, torch.randn(1, 2, 2, 16, 8, dtype=bf16) * 0.2
    a_s, b_s = (a_p[:, :, 0], a_p[:, :, 1]), (b_p[:, :, 0], b_p[:, :, 1])
    a_u, b_u = tuple(t.contiguous() for t in a_s), tuple(t.contiguous() for t in b_s)
    e4, en, m4 = torch.tensor([0, 1, 1, 0]), torch.tensor([1, 0]), torch.tensor([0, -1, 0, -1])
    y_u, y_p = y0.clone(), y0.clone()
    w.add_lora_fused_moe(y_u, x, a_u, b_u, expert_ids=e4, adapter_enabled=en, token_lora_mapping=m4)
    w.add_lora_fused_moe(
        y_p, x, a_s, b_s, expert_ids=e4, adapter_enabled=en, token_lora_mapping=m4, lora_a_packed=a_p, lora_b_packed=b_p
    )
    torch.testing.assert_close(y_p, y_u, rtol=1e-2, atol=1e-2)
    assert not torch.equal(y_p[0], y0[0]) and torch.equal(y_p[1], y0[1]) and torch.equal(y_p[3], y0[3])
    assert ranks == [8, 8, 16]


def test_padding_triton_mask_dp_pcp_cache_and_capture_guards(monkeypatch: pytest.MonkeyPatch) -> None:
    w = _w(monkeypatch)
    w.update_metadata(SimpleNamespace(index_mapping=(5,), prompt_mapping=(5,), is_prefill=True), [5], 1, 32)
    ctx = object.__new__(fused_moe.AscendMoELoRAContext)
    ctx.punica_wrapper, ctx.top_k, ctx.use_ep, ctx.ep_rank, ctx.dp_size = w, 1, False, 0, 1
    ctx.local_num_experts, ctx.gathered_lora_indices = 2, None
    _, slots = fused_moe._recover_moe_lora_routing_allgather(ctx, torch.tensor([[0], [1]]), torch.tensor([[0], [1]]))
    assert slots.tolist() == [0, -1]

    # Both Triton expand kernels predicate shrink & store_mask on active_row; dense matmul masks inf rows.
    src = inspect.getsource(lora_ops)
    assert src.count("active_row = adapter_mask != 0.0") == 2 and src.count("& active_row[:, None] &") == 2
    x_inf, y_inf = torch.randn(2, 8, dtype=torch.bfloat16), torch.zeros(2, 6, dtype=torch.bfloat16)
    x_inf[1] = float("inf")
    a_d, b_d = torch.randn(1, 1, 4, 8, dtype=torch.bfloat16), torch.randn(1, 1, 6, 4, dtype=torch.bfloat16)
    w._lora_linear_matmul(y_inf, x_inf, (a_d,), (b_d,), 1.0, (6,), None, None, True)
    assert torch.isfinite(y_inf[1]).all() and (y_inf[1] == 0).all()

    # DP=2 heterogeneous (rank0 active vs rank1 no_lora) & DP=1 PCP=2 gather local_num_tokens once per step.
    for dp_size, pcp_size, no_lora in ((2, 1, False), (2, 1, True), (1, 2, False)):
        wdp = _w(monkeypatch, n=8, m=1)
        wdp.no_lora = no_lora
        wdp._token_lora_indices[:3] = torch.tensor([-1, -1, -1] if no_lora else [0, -1, 0])
        c: Any = SimpleNamespace(punica_wrapper=wdp, use_ep=True, dp_size=dp_size, pcp_size=pcp_size)
        pf = PrepareAndFinalizeWithAllGather(
            SimpleNamespace(is_sequence_parallel=False, dp_size=dp_size, pcp_size=pcp_size)
        )
        if dp_size > 1:
            pf.num_tokens = 3
        pf.num_tokens_pcp, pf.flat_ep = 3, False
        pf.set_lora_context(c)
        fctx = SimpleNamespace(additional_kwargs={}, capturing=False, is_padding=None)
        seen_lens: list[int] = []
        mult = dp_size * pcp_size
        monkeypatch.setattr(
            pf, "_prepare_with_dp_group", lambda h, *_a, _m=mult, **_k: SimpleNamespace(hidden_states=h.repeat(_m, 1))
        )
        monkeypatch.setattr(
            pf,
            "_all_gather_token_metadata",
            lambda s, *, padding_value=-1, _sl=seen_lens, _m=mult: (_sl.append(int(s.numel())), s.repeat(_m))[1],
        )
        monkeypatch.setattr("vllm_ascend.ops.fused_moe.prepare_finalize.is_forward_context_available", lambda: True)
        monkeypatch.setattr("vllm_ascend.ops.fused_moe.prepare_finalize.get_forward_context", lambda _c=fctx: _c)
        for _ in range(2):
            pf.prepare(torch.zeros(3, 4), torch.zeros(3, 2))
        assert seen_lens == [3] and c.gathered_lora_indices.numel() == 3 * mult
        if pcp_size > 1:
            c.gathered_lora_indices = None
            with pytest.raises(ValueError, match="cross-DP/PCP"):
                fused_moe._recover_ep_allgather_rows(c, torch.arange(6), torch.zeros(6, 1, dtype=torch.long))

    # Capture-time fail-fast, graph-pinned multi-element tensor safety, and scatter padding.
    assert (
        lora_ops.compute_moe_lora_workspace_rows(4096, 8, 32, ep_size=16, pcp_size=2, rank=8, num_slices=2)
        == 4096 * 8 * 2 * 16
    )
    assert lora_ops.compute_moe_lora_workspace_rows(128, 8, 2, ep_size=16, pcp_size=1) == 128 * 8 * 16
    assert lora_ops.compute_moe_lora_workspace_rows(128, 8, 32, tp_size=1, ep_size=1, dp_size=4) == 128 * 8 * 4
    wc = _w(monkeypatch, n=4, m=1)
    buf = wc._get_moe_lora_meta_buffer(24, torch.device("cpu"))
    backing = wc._moe_lora_meta_buffers[torch.device("cpu")]
    monkeypatch.setattr(wc, "_is_capturing", lambda: True)
    assert wc._get_moe_lora_meta_buffer(24, torch.device("cpu")).data_ptr() == buf.data_ptr()
    assert backing in wc._graph_pinned_buffers
    for fn, args, msg in (
        (wc._get_moe_lora_shrink_buffer, (16, 16, torch.device("cpu")), "preallocated MoE LoRA shrink"),
        (wc._get_moe_lora_meta_buffer, (backing.numel() + 16, torch.device("cpu")), "preallocated MoE LoRA metadata"),
        (wc._get_dense_shrink_buffer, (16, 16, torch.bfloat16, torch.device("cpu")), "preallocated dense LoRA shrink"),
        (wc.get_lora_delta_buffer, (16, 32, torch.bfloat16, torch.device("cpu")), "preallocated LoRA delta buffer"),
        (wc._write_prefill_metadata, ([0], [2], [0], 1, 2, 2, False), "ACLGraph capture"),
    ):
        with pytest.raises(RuntimeError, match=msg):
            fn(*args)
    # P1-2: mismatched _pending_prefill_mapping during capture fails fast before .cpu().tolist() sync.
    wc._pending_prefill_mapping = ([1], [1])
    with (
        patch.object(torch.Tensor, "tolist", side_effect=AssertionError("unexpected host sync")),
        pytest.raises(RuntimeError, match="ACLGraph capture"),
    ):
        wc._update_prefill_metadata(torch.tensor([0, 0]))
    wc._pending_prefill_mapping = None
    # P1-3: growing after capture keeps old pinned buffer alive while promoting active slot for larger captures.
    monkeypatch.setattr(wc, "_is_capturing", lambda: False)
    bigger = backing.numel() + 16
    assert wc._get_moe_lora_meta_buffer(bigger, torch.device("cpu")).numel() == bigger
    promoted = wc._moe_lora_meta_buffers[torch.device("cpu")]
    assert backing in wc._graph_pinned_buffers and promoted is not backing and promoted.numel() >= bigger
    wc.preallocate_moe_lora_workspace(max_rows=bigger, rank=8, num_slices=2, device=torch.device("cpu"))
    assert wc._moe_lora_shrink_buffers[torch.device("cpu")].numel() >= bigger * 16
    delta0 = wc.get_lora_delta_buffer(4, 16, torch.bfloat16, torch.device("cpu"))
    shrink0 = wc._get_shrink_buffer(2, 4, 8, torch.device("cpu"))
    monkeypatch.setattr(wc, "_is_capturing", lambda: True)
    assert wc._get_moe_lora_meta_buffer(bigger, torch.device("cpu")).data_ptr() == promoted.data_ptr()
    assert wc.get_lora_delta_buffer(4, 16, torch.bfloat16, torch.device("cpu")).data_ptr() == delta0.data_ptr()
    assert wc._get_shrink_buffer(2, 4, 8, torch.device("cpu"))[0].data_ptr() == shrink0[0].data_ptr()
    assert promoted in wc._graph_pinned_buffers and len(wc._graph_pinned_buffers) >= 4
    monkeypatch.setattr(wc, "_is_capturing", lambda: False)
    assert wc.get_lora_delta_buffer(16, 16, torch.bfloat16, torch.device("cpu")).shape == (16, 16)
    assert wc._get_shrink_buffer(2, 16, 8, torch.device("cpu"))[0].shape == (16, 8)
    assert wc._lora_delta_buffers[(16, torch.bfloat16, torch.device("cpu"))].shape[0] >= 16
    assert wc._lora_shrink_buffers[(2, 8)].shape[1] >= 16
    wc.clear_graph_pinned_buffers()
    assert len(wc._graph_pinned_buffers) == 0
    # Sub-rank Triton split-K workspace reuses the flat preallocated backing during capture (e.g. rank=8*3 < max=32).
    wc.lora_config = SimpleNamespace(max_lora_rank=32)
    wc._init_preallocated_dense_workspaces(torch.device("cpu"), torch.bfloat16)
    assert 24 not in wc._lora_triton_workspaces and 48 not in wc._lora_triton_workspaces
    monkeypatch.setattr(lora_ops, "_lora_is_capturing", lambda: True)
    ws24 = lora_ops._get_lora_triton_workspace(wc, 24, torch.device("cpu"))
    assert ws24.shape == (lora_ops._LORA_TRITON_K_SPLIT, lora_ops._LORA_TRITON_MAX_TOKENS, 24)
    assert ws24.data_ptr() == wc._lora_triton_workspace_buf.data_ptr()
    monkeypatch.setattr(lora_ops, "_lora_is_capturing", lambda: False)
    # P1-1: shared-only (num_experts=1) preserves routed experts >= 1 for both NUM_SLOTS=1 and NUM_SLOTS>1.
    for slots_t, en_t, exp_out in (
        (torch.tensor([0, 0, 0]), torch.tensor([1]), [0, 0, -1]),
        (torch.tensor([0, 1, 1]), torch.tensor([1, 1]), [0, 1, -1]),
    ):
        pe, _, _ = wc._build_moe_lora_indices(
            slots_t,
            torch.tensor([0, 5, -1]),
            en_t,
            1,
            has_shared_factor=False,
            need_expand_2x=False,
            expand_2x_shared=False,
        )
        assert pe.tolist() == exp_out
    assert fused_moe._scatter_permute_torch(torch.tensor([3]), torch.tensor([2, 0, 1, 3]), top_k=2).tolist() == [
        3,
        -1,
        3,
        -1,
    ]


def test_magicmock_npu_leak_does_not_trigger_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shared-worker torch.npu=MagicMock() leaks must not falsely enable ACLGraph capture."""
    w = _w(monkeypatch, n=8, m=1)
    leaked_npu = MagicMock()
    monkeypatch.setattr(torch, "npu", leaked_npu, raising=False)
    monkeypatch.setattr(lora_ops, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(lora_ops, "get_forward_context", lambda: MagicMock())
    assert lora_ops._lora_is_capturing() is False
    assert w._in_graph_mode() is False
    assert w._is_capturing() is False
    assert w._get_moe_lora_shrink_buffer(40, 1, torch.device("cpu")).shape == (40, 1)

    leaked_npu.is_current_stream_capturing.return_value = True
    assert lora_ops._lora_is_capturing() is True
    assert w._in_graph_mode() is True
    with pytest.raises(RuntimeError, match="preallocated MoE LoRA shrink"):
        w._get_moe_lora_shrink_buffer(1024, 1, torch.device("cpu"))

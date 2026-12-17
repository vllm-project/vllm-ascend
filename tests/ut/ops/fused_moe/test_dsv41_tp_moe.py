# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend.ops.fused_moe import prepare_finalize as pf_mod
from vllm_ascend.ops.fused_moe import symm_comm as symm_mod
from vllm_ascend.ops.fused_moe import tp_megamoe as tp_mod
from vllm_ascend.ops.fused_moe.prepare_finalize import (
    PrepareAndFinalizeWithAllGather,
    _uneven_dp_all_gather,
)
from vllm_ascend.ops.fused_moe.token_dispatcher import (
    MoEAllGatherCombineMetadata,
    TokenDispatcherWithAllGather,
)


def test_token_combine_without_async_flag_skips_shared_fusion(monkeypatch):
    dispatcher = TokenDispatcherWithAllGather.__new__(TokenDispatcherWithAllGather)
    dispatcher.num_experts = 384
    dispatcher.num_experts_local = 384

    symm_ctx = SimpleNamespace(num_ranks=8, top_k=6, hidden=16)
    m_pad, m_loc = 2, 2
    m_global = symm_ctx.num_ranks * m_pad

    shared_out = torch.randn(m_loc, symm_ctx.hidden, dtype=torch.bfloat16)
    shared_evt = MagicMock()
    dispatcher._symm_unpermute_rs_cfg = (symm_ctx, m_pad, m_loc, None)
    dispatcher._symm_early_shared_out = (shared_out, shared_evt)

    mock_stream = MagicMock()
    monkeypatch.setattr(torch.npu, "current_stream", lambda: mock_stream)

    captured = {}

    def fake_symm_rs(ctx, x, idx, probs, *, m_pad, m_loc, shared_out):
        captured["shared_out"] = shared_out
        return torch.zeros(m_loc, ctx.hidden, dtype=torch.bfloat16)

    monkeypatch.setattr(symm_mod, "symm_unpermute_reduce_scatter", fake_symm_rs)

    hidden = torch.randn(m_global * symm_ctx.top_k, symm_ctx.hidden, dtype=torch.bfloat16)
    metadata = MoEAllGatherCombineMetadata(
        topk_weights=torch.ones(m_global, symm_ctx.top_k, dtype=torch.bfloat16),
        expanded_row_idx=torch.arange(m_global * symm_ctx.top_k, dtype=torch.int32),
        restore_shape=torch.Size((m_global, symm_ctx.hidden)),
    )

    out = dispatcher.token_combine(hidden, metadata, bias=None)
    assert out.shape == (m_loc, symm_ctx.hidden)
    assert dispatcher._symm_rs_completed is True
    assert dispatcher._symm_rs_fused_shared is False
    mock_stream.wait_event.assert_not_called()
    assert captured["shared_out"] is None


def test_tp_fused_mlp_constants_and_fake_tensor_meta():
    assert tp_mod._MAX_ACTIVE_BLOCKS == 2048
    assert tp_mod._META_BUF_U64 == 230912

    if not tp_mod._has_tp_fused_mlp_op():
        pytest.skip("npu_tp_moe_fused_mlp custom op not built")

    E, N, H = 8, 64, 5120
    with FakeTensorMode():
        x = torch.empty((N, H), dtype=torch.float8_e4m3fn)
        x_sf = torch.empty((N, H // 64), dtype=torch.int16)
        counts = torch.empty((E,), dtype=torch.int64)
        w13 = torch.empty((E, 5, 10, 128, 256), dtype=torch.uint8)
        w13_sf = torch.empty((E, 5, 10, 128, 16), dtype=torch.uint8)
        w2 = torch.empty((E, 20, 9, 256, 16), dtype=torch.uint8)
        w2_sf = torch.empty((E, 20, 256, 10), dtype=torch.uint8)
        inter_fp8 = torch.empty((2048 * 5 * 32 * 64,), dtype=torch.uint8)
        inter_sf = torch.empty((2048 * 5 * 64,), dtype=torch.uint8)
        meta_buf = torch.empty((230912,), dtype=torch.int64)

        out_new = torch.ops._C_ascend.npu_tp_moe_fused_mlp(
            x, x_sf, counts, w13, w13_sf, w2, w2_sf, inter_fp8, inter_sf, meta_buf, 10.0
        )
        assert out_new.shape == (N, H)
        assert out_new.dtype == torch.bfloat16

        prealloc = torch.empty((N, H), dtype=torch.bfloat16)
        out_inplace = torch.ops._C_ascend.npu_tp_moe_fused_mlp(
            x, x_sf, counts, w13, w13_sf, w2, w2_sf, inter_fp8, inter_sf, meta_buf, 10.0, prealloc
        )
        assert out_inplace is prealloc


def test_run_tp_fused_mlp_single_vs_chunked_inplace_out(monkeypatch):
    # Verify single-shot threshold covers a 4096-token prefill chunk (N=24576, E=384)
    # and chunked path passes pre-allocated output slices in-place without copies.
    calls = []

    def fake_op(x, x_sf, counts, w13, w13_sf, w2, w2_sf, inter_fp8, inter_sf, meta_buf, clamp, out=None):
        calls.append((int(x.shape[0]), out is not None, out))
        if out is not None:
            out.fill_(1.0)
            return out
        return torch.ones((x.shape[0], x.shape[1]), dtype=torch.bfloat16)

    fake_c_ascend = SimpleNamespace(npu_tp_moe_fused_mlp=fake_op)
    monkeypatch.setattr(torch.ops, "_C_ascend", fake_c_ascend, raising=False)
    monkeypatch.setattr(
        tp_mod,
        "_ensure_workspace",
        lambda device: (
            torch.empty(1, dtype=torch.uint8),
            torch.empty(1, dtype=torch.uint8),
            torch.empty(1, dtype=torch.int64),
        ),
    )

    def make_input(E: int, N: int, counts_vals: list[int]):
        H = 64
        layer = SimpleNamespace(
            _tp_fused_mlp_cfg=(E, H, 288),
            w13_weight=SimpleNamespace(data=torch.empty((E, 1), dtype=torch.uint8)),
            w13_weight_scale=SimpleNamespace(data=torch.empty((E, 1), dtype=torch.uint8)),
            w2_weight=SimpleNamespace(data=torch.empty((E, 1), dtype=torch.uint8)),
            w2_weight_scale=SimpleNamespace(data=torch.empty((E, 1), dtype=torch.uint8)),
        )
        return SimpleNamespace(
            layer=layer,
            hidden_states=torch.empty((N, H), dtype=torch.float8_e4m3fn),
            dynamic_scale=torch.empty((N, H // 64, 2), dtype=torch.uint8),
            group_list=torch.tensor(counts_vals, dtype=torch.int64),
            group_list_type=1,
            swiglu_limit=10.0,
        )

    # Single-shot for N=24576, E=384 (384 + 767 = 1151 <= 2048)
    calls.clear()
    out_single = tp_mod.run_tp_fused_mlp(make_input(384, 24576, [64] * 384))
    assert out_single.shape == (24576, 64)
    assert len(calls) == 1
    assert calls[0][0] == 24576 and calls[0][1] is False

    # Chunked for N=70000 > _MAX_SINGLE_ROW_START: must pass in-place output slices
    calls.clear()
    out_chunked = tp_mod.run_tp_fused_mlp(make_input(4, 70000, [20000, 20000, 20000, 10000]))
    assert out_chunked.shape == (70000, 64)
    assert len(calls) >= 2
    assert all(used_out for _, used_out, _ in calls)
    assert sum(n for n, _, _ in calls) == 70000
    assert torch.all(out_chunked == 1.0)

    # Hot single expert > _MAX_ACTIVE_BLOCKS * _BLOCK_M: splits in-place as well
    calls.clear()
    out_hot = tp_mod.run_tp_fused_mlp(make_input(2, 70000, [68000, 2000]))
    assert out_hot.shape == (70000, 64)
    assert len(calls) == 3
    assert all(used_out for _, used_out, _ in calls)
    assert sum(n for n, _, _ in calls) == 70000
    assert torch.all(out_hot == 1.0)


def _make_pf(dp_size=8, dp_rank=6, ep_size=1, pcp_size=1, sp=False, tp_size=1):
    moe_config = SimpleNamespace(
        dp_size=dp_size,
        ep_size=ep_size,
        pcp_size=pcp_size,
        is_sequence_parallel=sp,
        tp_group=SimpleNamespace(world_size=tp_size),
        dp_group=SimpleNamespace(
            rank_in_group=dp_rank,
            world_size=dp_size,
            ranks=list(range(dp_size)),
            device_group=None,
        ),
    )
    pf = PrepareAndFinalizeWithAllGather.__new__(PrepareAndFinalizeWithAllGather)
    pf.moe_config = moe_config
    pf.flat_ep = False
    pf._uneven_dp_splits = None
    pf._uneven_dp_offset = 0
    return pf


def test_resolve_uneven_dp_splits_guards(monkeypatch):
    from vllm_ascend.ops.triton import moe_init_routing_triton as tri_mod

    pf = _make_pf(dp_size=8, dp_rank=6)
    splits_uneven = [1, 1, 1, 1, 1, 1, 4096, 1]
    extra_ctx = SimpleNamespace(in_profile_run=False, capturing=False, max_tokens_across_dp=4096)
    fwd_ctx = SimpleNamespace(dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor(splits_uneven)))

    monkeypatch.setattr(pf_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(pf_mod, "_EXTRA_CTX", extra_ctx)
    monkeypatch.setattr(pf_mod, "get_forward_context", lambda: fwd_ctx)
    monkeypatch.setattr(tri_mod, "is_dsv41_model", lambda: True)

    x_heavy = torch.empty((4096, 16), dtype=torch.bfloat16)
    assert pf._resolve_uneven_dp_splits(x_heavy) == (splits_uneven, 6)

    # Non-DSV4.1 model must be isolated
    monkeypatch.setattr(tri_mod, "is_dsv41_model", lambda: False)
    assert pf._resolve_uneven_dp_splits(x_heavy) is None
    monkeypatch.setattr(tri_mod, "is_dsv41_model", lambda: True)

    # No forward context
    monkeypatch.setattr(pf_mod, "is_forward_context_available", lambda: False)
    assert pf._resolve_uneven_dp_splits(x_heavy) is None
    monkeypatch.setattr(pf_mod, "is_forward_context_available", lambda: True)

    # Profile run / capturing
    extra_ctx.in_profile_run = True
    assert pf._resolve_uneven_dp_splits(x_heavy) is None
    extra_ctx.in_profile_run = False
    extra_ctx.capturing = True
    assert pf._resolve_uneven_dp_splits(x_heavy) is None
    extra_ctx.capturing = False

    # Decode (max_tok <= 64) must stay on fixed/SHMEM paths
    fwd_ctx.dp_metadata.num_tokens_across_dp_cpu = torch.tensor([1, 1, 1, 1, 1, 1, 6, 1])
    assert pf._resolve_uneven_dp_splits(torch.empty((6, 16))) is None

    # Balanced full-DP prefill (> 75% filled) stays on standard AG/RS
    fwd_ctx.dp_metadata.num_tokens_across_dp_cpu = torch.tensor([4096] * 7 + [1])
    assert pf._resolve_uneven_dp_splits(x_heavy) is None

    # Local row count mismatch
    fwd_ctx.dp_metadata.num_tokens_across_dp_cpu = torch.tensor(splits_uneven)
    assert pf._resolve_uneven_dp_splits(torch.empty((10, 16))) is None

    # Non-DP / EP>1 / TP>1 / SP / PCP>1
    assert _make_pf(dp_size=1, dp_rank=0)._resolve_uneven_dp_splits(x_heavy) is None
    assert _make_pf(ep_size=8)._resolve_uneven_dp_splits(x_heavy) is None
    assert _make_pf(tp_size=8)._resolve_uneven_dp_splits(x_heavy) is None
    assert _make_pf(sp=True)._resolve_uneven_dp_splits(x_heavy) is None
    assert _make_pf(pcp_size=2)._resolve_uneven_dp_splits(x_heavy) is None


def test_uneven_dp_all_gather_broadcast_and_fallback(monkeypatch):
    # Case 1: 1 heavy rank + tiny idle ranks -> broadcast + small uniform all_gather
    splits = [1, 2, 100, 0]
    rank_tensors = [
        torch.full((1, 4), 10.0),
        torch.full((2, 4), 20.0),
        torch.arange(400, dtype=torch.float32).view(100, 4),
        torch.empty((0, 4), dtype=torch.float32),
    ]
    broadcast_calls = []

    def fake_broadcast(dst, src, group=None):
        broadcast_calls.append((src, tuple(dst.shape)))
        dst.copy_(rank_tensors[src])

    def fake_all_gather(small_in, dim=0):
        small_max = small_in.shape[0]
        parts = []
        for r, s in enumerate(splits):
            buf = torch.zeros((small_max, 4), dtype=small_in.dtype)
            if r != 2 and s > 0:
                buf[:s].copy_(rank_tensors[r])
            parts.append(buf)
        return torch.cat(parts, dim=0)

    monkeypatch.setattr(pf_mod.dist, "broadcast", fake_broadcast)
    dp_group = SimpleNamespace(
        rank_in_group=1,
        world_size=4,
        ranks=[0, 1, 2, 3],
        device_group="g",
        all_gather=fake_all_gather,
    )
    out = _uneven_dp_all_gather(rank_tensors[1], splits, dp_group)
    assert broadcast_calls == [(2, (100, 4))]
    assert torch.equal(out, torch.cat(rank_tensors, dim=0))

    # Case 2: 3 heavy ranks -> fallback to torch_npu.distributed.all_gather_into_tensor_uneven
    splits_3 = [100, 100, 100, 1]
    uneven_called = []

    def fake_uneven(out_t, in_t, output_split_sizes, group=None):
        uneven_called.append(list(output_split_sizes))
        out_t.fill_(7.0)

    monkeypatch.setattr(pf_mod.torch_npu.distributed, "all_gather_into_tensor_uneven", fake_uneven)
    out2 = _uneven_dp_all_gather(torch.zeros((100, 4)), splits_3, dp_group)
    assert uneven_called == [splits_3]
    assert out2.shape == (301, 4) and torch.all(out2 == 7.0)


def test_prepare_finalize_uneven_dp_lifecycle(monkeypatch):
    pf = _make_pf(dp_size=4, dp_rank=2)
    splits = [1, 1, 100, 1]
    pf._uneven_dp_splits = splits
    pf._uneven_dp_offset = 2
    pf.num_tokens = 100

    # all_gather_input_ids uses _uneven_dp_all_gather on local slice
    seen = {}

    def fake_ag(x, sp, grp):
        seen["shape"] = tuple(x.shape)
        seen["splits"] = sp
        return torch.arange(sum(sp), dtype=x.dtype)

    monkeypatch.setattr(pf_mod, "_uneven_dp_all_gather", fake_ag)
    ids_out = pf.all_gather_input_ids(torch.arange(120, dtype=torch.int64))
    assert seen == {"shape": (100,), "splits": splits}
    assert ids_out.shape == (103,)

    # finalize performs dist.all_reduce(SUM), slices local range, and resets state
    reduced = []

    def fake_all_reduce(tensor, op, group=None):
        reduced.append((op, tuple(tensor.shape)))
        tensor.mul_(2.0)

    monkeypatch.setattr(pf_mod.dist, "all_reduce", fake_all_reduce)
    gathered = torch.arange(103 * 8, dtype=torch.float32).view(103, 8)
    expected = gathered[2:102] * 2.0
    res = pf._finalize_with_dp_group(gathered, reduce_results=True)
    assert reduced == [(pf_mod.dist.ReduceOp.SUM, (103, 8))]
    assert torch.equal(res, expected)
    assert res.is_contiguous()
    assert pf._uneven_dp_splits is None
    assert pf._uneven_dp_offset == 0
def test_prepare_packed_ag_router_and_milestones_reuses_shared_quant(monkeypatch):
    from vllm_ascend.ops.fused_moe import fused_moe as fm_mod

    runner = fm_mod.AscendMoERunner.__new__(fm_mod.AscendMoERunner)
    torch.nn.Module.__init__(runner)

    hidden = torch.randn(4, 64, dtype=torch.bfloat16)
    router_logits = torch.empty((4, 8), dtype=torch.float32)
    q_x = torch.empty((4, 64), dtype=torch.float8_e4m3fn)
    q_s = torch.empty((4, 2), dtype=torch.uint8)
    quant_evt = MagicMock()
    shared_in_evt = MagicMock()
    router_out_evt = MagicMock()
    evts = iter([shared_in_evt, router_out_evt])

    prepared_exec = SimpleNamespace(gate_up_input=(q_x, q_s), gate_up_input_ready=quant_evt)
    submitted_gate_up = object()
    local_topk = (torch.zeros((4, 6), dtype=torch.int32), torch.ones((4, 6), dtype=torch.float32))

    prep_mock = MagicMock(return_value=prepared_exec)
    enq_mock = MagicMock(return_value=submitted_gate_up)
    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=True,
        prepare_for_router_overlap=prep_mock,
        enqueue_gate_up_after_router=enq_mock,
    )
    runner._compute_local_topk_for_packed_ag = MagicMock(return_value=local_topk)

    mock_stream = MagicMock()
    monkeypatch.setattr(fm_mod, "maybe_record_event", lambda: next(evts))
    monkeypatch.setattr(fm_mod.torch.npu, "current_stream", lambda: mock_stream)

    out = runner._prepare_packed_ag_router_and_milestones(
        fm_mod.PreparedSharedExpertInput(hidden),
        hidden,
        router_logits,
        input_ids=None,
        image_token_mask=None,
    )
    assert out == (router_logits, shared_in_evt, router_out_evt, submitted_gate_up, local_topk, (q_x, q_s))
    prep_mock.assert_called_once_with(
        fm_mod.PreparedSharedExpertInput(hidden),
        shared_in_evt,
        record_quant_ready=True,
    )
    mock_stream.wait_event.assert_called_once_with(quant_evt)
    enq_mock.assert_called_once_with(prepared_exec, router_out_evt)


def test_should_use_async_shared_add_in_symm_rs_guards(monkeypatch):
    from vllm_ascend.ops.fused_moe import symm_comm as sc_mod

    monkeypatch.setattr(sc_mod, "is_dsv41_model", lambda: True)
    monkeypatch.setattr(sc_mod, "_has_rs_op", lambda: True)
    monkeypatch.setattr(sc_mod, "_has_sdma_signal_op", lambda: True)

    assert sc_mod.should_use_async_shared_add_in_symm_rs(True) is True
    assert sc_mod.should_use_async_shared_add_in_symm_rs(False) is False

    monkeypatch.setattr(sc_mod, "is_dsv41_model", lambda: False)
    assert sc_mod.should_use_async_shared_add_in_symm_rs(True) is False

    monkeypatch.setattr(sc_mod, "is_dsv41_model", lambda: True)
    monkeypatch.setattr(sc_mod, "_has_sdma_signal_op", lambda: False)
    assert sc_mod.should_use_async_shared_add_in_symm_rs(True) is False


def test_token_combine_route_a_async_shared_flag(monkeypatch):
    from vllm_ascend.ops.fused_moe import symm_comm as sc_mod
    from vllm_ascend.ops.fused_moe.token_dispatcher import (
        MoEAllGatherCombineMetadata,
        TokenDispatcherWithAllGather,
    )

    disp = TokenDispatcherWithAllGather.__new__(TokenDispatcherWithAllGather)
    disp.num_experts = 384
    disp.num_experts_local = 384
    disp.with_quant = True

    symm_ctx = SimpleNamespace(num_ranks=8, rank_idx=0, hidden=64, top_k=6, max_m_pad=64)
    async_flag = torch.zeros(16, dtype=torch.int64)
    disp._symm_unpermute_rs_cfg = (symm_ctx, 4, 4, async_flag)
    disp._symm_rs_completed = False
    disp._symm_rs_fused_shared = False

    shared_out = torch.ones((4, 64), dtype=torch.bfloat16)
    shared_evt = MagicMock()
    recorded_streams = []
    monkeypatch.setattr(shared_out, "record_stream", lambda s: recorded_streams.append(s))
    disp._symm_early_shared_out = (shared_out, shared_evt)

    events_order = []
    mock_stream = MagicMock()
    mock_stream.wait_event.side_effect = lambda e: events_order.append(("wait_event", e))
    monkeypatch.setattr(torch.npu, "current_stream", lambda: mock_stream)

    def fake_rs(ctx, h, ridx, wts, *, m_pad, m_loc, shared_out=None, shared_ready_flag=None):
        events_order.append(("rs", shared_out is not None, shared_ready_flag is async_flag))
        return torch.zeros((m_loc, ctx.hidden), dtype=torch.bfloat16)

    monkeypatch.setattr(sc_mod, "symm_unpermute_reduce_scatter", fake_rs)

    hidden = torch.zeros((32 * 6, 64), dtype=torch.bfloat16)
    meta = MoEAllGatherCombineMetadata(
        topk_weights=torch.ones((32, 6), dtype=torch.float32),
        expanded_row_idx=torch.arange(32 * 6, dtype=torch.int32),
        restore_shape=(32, 64),
    )
    out = disp.token_combine(hidden, meta)
    assert out.shape == (4, 64)
    assert disp._symm_rs_completed is True
    assert disp._symm_rs_fused_shared is True
    assert recorded_streams == [mock_stream]
    # RS must run BEFORE post-RS wait_event (no pre-RS stall!)
    assert events_order == [("rs", True, True), ("wait_event", shared_evt)]


def test_enqueue_finish_after_event_emits_sdma_signal(monkeypatch):
    from contextlib import nullcontext
    from vllm_ascend.ops.fused_moe import shared_experts as se_mod

    se = se_mod.AscendSharedExperts.__new__(se_mod.AscendSharedExperts)
    se.multistream_overlap = True

    signal_calls = []
    monkeypatch.setattr(se_mod, "npu_stream_switch", lambda stream, enabled=True: nullcontext())
    monkeypatch.setattr(se_mod, "shared_experts_calculation_stream", lambda: MagicMock())
    mock_stream = MagicMock()
    mock_evt = MagicMock()
    mock_stream.record_event.return_value = mock_evt
    monkeypatch.setattr(torch.npu, "current_stream", lambda: mock_stream)
    monkeypatch.setattr(
        torch.ops._C_ascend,
        "npu_sdma_signal_flag",
        lambda flag, one: signal_calls.append((flag, one)),
        raising=False,
    )

    flag = torch.zeros(16, dtype=torch.int64)
    one = torch.ones(16, dtype=torch.int64)

    # Non-empty shared_out -> emits SDMA signal
    monkeypatch.setattr(se, "_finish_shared_mlp", lambda sub, ms: torch.zeros((4, 64), dtype=torch.bfloat16))
    out, evt = se.enqueue_finish_after_event(MagicMock(), None, signal_flag=flag, signal_one=one)
    assert out.shape == (4, 64)
    assert evt is mock_evt
    assert len(signal_calls) == 1
    assert signal_calls[0][0] is flag and signal_calls[0][1] is one

    # Empty shared_out (m_loc=0) -> does NOT emit SDMA signal
    signal_calls.clear()
    monkeypatch.setattr(se, "_finish_shared_mlp", lambda sub, ms: torch.zeros((0, 64), dtype=torch.bfloat16))
    out0, _ = se.enqueue_finish_after_event(MagicMock(), None, signal_flag=flag, signal_one=one)
    assert out0.shape == (0, 64)
    assert signal_calls == []

def test_can_use_packed_mxfp8_allgather_unlocks_symm_ag_dispatch_above_512_pairs(monkeypatch):
    from vllm_ascend.ops.fused_moe import symm_comm as sc_mod
    from vllm_ascend.ops.fused_moe.moe_comm_method import MoECommType
    from vllm_ascend.ops.fused_moe.router.fused_topk_router import AscendFusedTopKRouter
    from vllm_ascend.ops.triton import moe_init_routing_triton as tr_mod
    from vllm_ascend.quantization.quant_type import QuantType

    monkeypatch.setattr(tr_mod, "is_dsv41_model", lambda: True)

    router = AscendFusedTopKRouter.__new__(AscendFusedTopKRouter)
    router.bias_vl = None
    router.scoring_func = "sqrtsoftplus"
    router.renormalize = True
    router.use_grouped_topk = False
    router.custom_routing_function = None
    router.tid2eid = None
    router.capture_fn = None
    router.eplb_state = None

    moe_config = SimpleNamespace(
        dp_size=8,
        pcp_size=1,
        is_sequence_parallel=False,
        num_experts=384,
        experts_per_token=6,
    )
    routed_experts = SimpleNamespace(
        quant_type=QuantType.W4A8MXFP,
        _ascend_moe_lora_context=None,
        apply_router_weight_on_input=False,
        ascend_expert_map=None,
        moe_config=moe_config,
        router=router,
    )
    gate = SimpleNamespace(
        weight=torch.randn((384, 5120), dtype=torch.bfloat16),
        e_score_correction_bias=torch.zeros(384, dtype=torch.float32),
    )

    # m_pad=48, dp=8, top_k=6 -> 2304 pairs (>512 Triton cap, <=3072 symm_ag_dispatch cap)
    x_48 = torch.randn((48, 5120), dtype=torch.bfloat16)
    monkeypatch.setattr(sc_mod, "get_symm_comm_for_ag_dispatch", lambda *a, **kw: object())
    assert (
        tr_mod.can_use_packed_mxfp8_allgather(
            routed_experts,
            gate,
            x_48,
            moe_comm_type=MoECommType.ALLGATHER,
            max_tokens_across_dp=48,
            in_profile_run=False,
        )
        is True
    )

    # Without symm_ag_dispatch available, N=2304 (>512) must return False so Triton is never overrun
    monkeypatch.setattr(sc_mod, "get_symm_comm_for_ag_dispatch", lambda *a, **kw: None)
    assert (
        tr_mod.can_use_packed_mxfp8_allgather(
            routed_experts,
            gate,
            x_48,
            moe_comm_type=MoECommType.ALLGATHER,
            max_tokens_across_dp=48,
            in_profile_run=False,
        )
        is False
    )

    # Without symm_ag_dispatch, small batch m_pad=6 also returns False (falls back to standard AG)
    x_6 = torch.randn((6, 5120), dtype=torch.bfloat16)
    assert (
        tr_mod.can_use_packed_mxfp8_allgather(
            routed_experts,
            gate,
            x_6,
            moe_comm_type=MoECommType.ALLGATHER,
            max_tokens_across_dp=6,
            in_profile_run=False,
        )
        is False
    )


def test_symm_comm_and_tp_megamoe_delegate_enable_custom_op(monkeypatch):
    from vllm_ascend import utils as asc_utils
    from vllm_ascend.ops.fused_moe import symm_comm as sc_mod
    from vllm_ascend.ops.fused_moe import tp_megamoe as tp_mod

    calls = []
    monkeypatch.setattr(asc_utils, "enable_custom_op", lambda: calls.append("enable") or False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)

    fake_ops = SimpleNamespace(_C_ascend=SimpleNamespace())
    monkeypatch.setattr(sc_mod.torch, "ops", fake_ops)
    monkeypatch.setattr(tp_mod.torch, "ops", fake_ops)

    assert sc_mod._has_ag_dispatch_op() is False
    assert tp_mod._has_tp_fused_mlp_op() is False
    assert calls == ["enable", "enable"]


def test_prepare_mega_gate_image_mask_and_symm_forwarding(monkeypatch):
    from vllm_ascend.models.deepseek_v41 import model as dsv41_model
    from vllm_ascend.ops.fused_moe import fused_moe as fm_mod
    from vllm_ascend.ops.fused_moe import symm_comm as sc_mod
    from vllm_ascend.ops.fused_moe.router.fused_topk_router import (
        DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID,
        deepseek_v4_image_token_mask,
    )

    cfg = SimpleNamespace(vision_n_layers=1, image_sentinel_base_id=DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID)
    input_ids = torch.tensor([10, DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID, 20, DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID + 1])

    monkeypatch.setattr(dsv41_model, "is_deepgemm_mega_moe_requested", lambda: False)
    monkeypatch.setattr(sc_mod, "has_active_symm_ag_dispatch", lambda: False)
    assert dsv41_model.prepare_mega_gate_image_mask(input_ids, cfg) is None

    monkeypatch.setattr(sc_mod, "has_active_symm_ag_dispatch", lambda: True)
    mask = dsv41_model.prepare_mega_gate_image_mask(input_ids, cfg)
    expected = deepseek_v4_image_token_mask(input_ids, DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID)
    assert mask is not None and torch.equal(mask, expected)

    # DeepseekV41MoE.forward forwards image_token_mask to self.experts when provided
    moe = dsv41_model.DeepseekV41MoE.__new__(dsv41_model.DeepseekV41MoE)
    torch.nn.Module.__init__(moe)
    moe.is_sequence_parallel = False
    moe.tp_size = 1
    moe.shared_experts = None
    moe.routed_scaling_factor = 1.0
    received = {}

    class FakeExperts:
        is_internal_router = True

        def __call__(self, *, hidden_states, router_logits, input_ids=None, **kwargs):
            received.clear()
            received.update(kwargs)
            return hidden_states

    moe.experts = FakeExperts()
    x = torch.zeros((4, 8), dtype=torch.bfloat16)
    moe.forward(x, input_ids=input_ids, image_token_mask=mask)
    assert received.get("image_token_mask") is mask
    moe.forward(x, input_ids=input_ids)
    assert "image_token_mask" not in received

    # _ascend_moe_forward_symm_combined and its fake_impl propagate image_token_mask
    fwd_kwargs = {}

    class FakeLayer:
        def _forward_impl(self, h, r, s, ids, *, image_token_mask=None, allow_symm_fused_shared=False):
            fwd_kwargs["image_token_mask"] = image_token_mask
            fwd_kwargs["allow_symm_fused_shared"] = allow_symm_fused_shared
            return None, h

    monkeypatch.setattr(fm_mod, "_resolve_layer_name", lambda name: name)
    monkeypatch.setattr(fm_mod, "get_layer_from_name", lambda name: FakeLayer())
    out = fm_mod._ascend_moe_forward_symm_combined(x, x, None, input_ids, "layer0", 0, mask)
    assert out is x
    assert fwd_kwargs == {"image_token_mask": mask, "allow_symm_fused_shared": True}
    fake_out = fm_mod._ascend_moe_forward_symm_combined_fake(x, x, None, input_ids, "layer0", 0, mask)
    assert fake_out.shape == x.shape and fake_out.dtype == x.dtype


def test_symm_unpermute_rs_async_shared_reserves_aiv_blocks(monkeypatch):
    from vllm_ascend.ops.fused_moe import symm_comm as sc_mod

    captured = []

    def fake_op(*args):
        captured.append(args)
        return torch.zeros((4, 64), dtype=torch.bfloat16)

    monkeypatch.setattr(
        sc_mod.torch,
        "ops",
        SimpleNamespace(_C_ascend=SimpleNamespace(npu_symm_unpermute_rs_add=fake_op)),
    )
    ctx = sc_mod.SymmCommContext(
        rank_idx=0,
        num_ranks=8,
        max_m_pad=64,
        hidden=64,
        top_k=6,
        handle=None,
        ag_disp_peer_ptrs=None,
        rs_peer_ptrs=[100 + i for i in range(8)],
    )
    permuted = torch.zeros((32 * 6, 64), dtype=torch.bfloat16)
    indices = torch.arange(32 * 6, dtype=torch.int32)
    probs = torch.ones((32, 6), dtype=torch.bfloat16)
    shared_out = torch.zeros((4, 64), dtype=torch.bfloat16)
    flag = torch.zeros(16, dtype=torch.int64)

    sc_mod.symm_unpermute_reduce_scatter(
        ctx,
        permuted,
        indices,
        probs,
        m_pad=4,
        m_loc=4,
        shared_out=shared_out,
        shared_ready_flag=flag,
    )
    assert len(captured) == 1
    assert captured[0][10] == 56
    assert captured[0][11] is flag

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 recovery: FP32 recurrence, BF16 rounding, pooled pages and graph replay."""

from types import SimpleNamespace as NS

import pytest
import torch
import torch_npu  # noqa: F401
from fla_npu.ops.ascendc import recurrent_gated_delta_rule
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd

from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.tilelang_recoverssm_a3 import backend as tl
from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify as tr_verify
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

pytestmark = pytest.mark.skipif(
    get_ascend_device_type() != AscendDeviceType.A3,
    reason="Requires the optional A3 TileLang FP32 recovery runtime",
)


def run_tilelang_commit(ctx, accepted, indices, offsets):
    from vllm_ascend.ops.tilelang_recoverssm_a3.recovery import commit

    cache, plan = ctx.layer_caches[0], ctx.commit_plan
    return commit(
        accepted,
        indices,
        offsets,
        conv=cache.conv,
        checkpoint=cache.checkpoint,
        replay=cache.replay,
        plan_rows=(
            plan.commit_lens,
            plan.state_commit_lens,
            plan.boundary_commit_lens,
            plan.final_state_indices,
            plan.boundary_state_indices,
            plan.boundary_recovery_lens,
        ),
        conv_table=tuple(ctx._conv_cache_address_stride_table.unbind(0)),
        state_table=ctx._state_commit_cache_address_stride_table,
        spec_query_len=ctx.spec_query_len,
        history_len=ctx.conv_history_len,
        conv_dim_stride=ctx.conv_shared_dim_stride,
    )


@pytest.fixture(autouse=True)
def setup_device():
    pytest.importorskip("tilelang")
    torch.npu.set_device(0)
    torch.manual_seed(397)
    init_device_properties_triton()


def cpu_reference(q, k, v, h, log_a, aa, bb, bias, starts, slots):
    q, k, v, h, log_a, aa, bb, bias = (x.cpu() for x in (q, k, v, h, log_a, aa, bb, bias))
    out = torch.zeros_like(v)
    rep = torch.zeros(h.shape[0], h.shape[1], 4, 257)
    states = {}
    for row, slot in enumerate(slots.cpu().tolist()):
        begin, end = starts[row].item(), starts[row + 1].item()
        if slot <= 0 or begin == end:
            continue
        state = h[slot].clone()
        for j, t in enumerate(range(begin, end)):
            query = q[0, t].float().repeat_interleave(v.shape[2] // q.shape[2], 0) / 128**0.5
            key = k[0, t].float().repeat_interleave(v.shape[2] // q.shape[2], 0)
            decay = torch.exp(-log_a.float().exp() * torch.nn.functional.softplus(aa[t].float() + bias.float()))
            beta = bb[t].float().sigmoid().bfloat16().float()
            state = state * decay[:, None, None]
            correction = (v[0, t].float() - (state * key[:, None, :]).sum(-1)) * beta[:, None]
            state = state + correction[:, :, None] * key[:, None, :]
            out[0, t] = (state * query[:, None, :]).sum(-1).bfloat16()
            rep[slot, :, j, :128] = correction
            rep[slot, :, j, 128:256] = key
            rep[slot, :, j, 256] = decay
            states[(row, j + 1)] = state.clone()
    return out, rep, states


@pytest.mark.parametrize("rows", [1, 4, 16, 28, 32, 48, 64])
def test_verify_commit_compact_pooled_pages_and_graph(rows):
    hv, hk = 16, 4
    pages = rows + 2
    tokens = rows * 4
    q = torch.randn(1, tokens, hk, 128, device="npu", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn(1, tokens, hv, 128, device="npu", dtype=torch.bfloat16)
    qn, kn = l2norm_fwd(q), l2norm_fwd(k)
    aa = torch.randn(tokens, hv, device="npu", dtype=torch.bfloat16) - 2
    bb = torch.randn_like(aa)
    bias = torch.zeros(hv, device="npu", dtype=torch.bfloat16)
    log_a = torch.full((hv,), -2.0, device="npu")
    backing = torch.randn(pages, hv * 16384 + 64, device="npu") * 0.01
    h = backing[:, : hv * 16384].view(pages, hv, 128, 128)
    replay_store = torch.zeros(pages, hv * 1028 + 32, device="npu")
    replay = replay_store[:, : hv * 1028].view(pages, hv, 4, 257)
    starts = torch.arange(rows + 1, device="npu", dtype=torch.int32) * 4
    slots = torch.arange(1, rows + 1, device="npu", dtype=torch.int32)
    kw = dict(
        checkpoint_state=h,
        replay_cache=replay,
        query_start_loc=starts,
        state_indices=slots,
        spec_query_len=4,
        use_qk_l2norm_in_kernel=False,
    )
    before = h.clone()
    out = tl.verify_step(log_a, aa, bb, bias, qn, kn, v, **kw)
    torch.npu.synchronize()
    reference, records, states = cpu_reference(qn, kn, v, h, log_a, aa, bb, bias, starts, slots)
    torch.testing.assert_close(out.cpu(), reference, atol=0.004, rtol=0.02)
    torch.testing.assert_close(replay[1 : rows + 1].cpu(), records[1 : rows + 1], atol=3e-5, rtol=5e-4)
    assert torch.equal(h, before), "Verify must not mutate checkpoint"
    # Real native Off chain, including its gate and normalization boundaries.
    off_pages = torch.zeros(rows * 4 + 1, hv, 128, 128, device="npu")
    off_indices = torch.arange(1, rows * 4 + 1, device="npu", dtype=torch.int32).view(rows, 4)
    off_pages[off_indices[:, 0].long()] = before[slots.long()]
    accepted_prev = torch.ones(rows, device="npu", dtype=torch.int32)
    seq_lengths = torch.cat((starts[:1], starts[1:] - starts[:-1]))

    def off_chain():
        g, beta = DeviceOperator.fused_gdn_gating(log_a, aa, bb, bias)
        return recurrent_gated_delta_rule(
            l2norm_fwd(q).squeeze(0),
            l2norm_fwd(k).squeeze(0),
            v.squeeze(0),
            off_pages,
            g=g.squeeze(0),
            beta=beta.squeeze(0),
            scale=128**-0.5,
            actual_seq_lengths=seq_lengths,
            ssm_state_indices=off_indices.flatten(),
            num_accepted_tokens=accepted_prev,
        ).unsqueeze(0)

    native_off = off_chain()
    torch.npu.synchronize()
    torch.testing.assert_close(out, native_off, atol=0.004, rtol=0.02)
    # Commit/Compact share the same plan and real multilayer address tables.
    layers = []
    for _ in range(3):
        conv = torch.randn(pages, 6, 3072, device="npu", dtype=torch.bfloat16).transpose(1, 2)
        layer_h = backing.clone()[:, : hv * 16384].view(pages, hv, 128, 128)
        raw_conv = conv if is_conv_state_dim_first() else conv.transpose(1, 2)
        layers.append(NS(kv_cache=(raw_conv, layer_h, replay.clone()), num_k_heads=16, tp_size=4))
    ctx = GDNRecoverSSMCommitContext.create(layers, spec_query_len=4, max_num_reqs=rows)
    counts = (torch.arange(rows, device="npu", dtype=torch.int32) % 4) + 1
    old_conv = [cache.conv.clone() for cache in ctx.layer_caches]
    run_tilelang_commit(ctx, counts, slots, starts)
    torch.npu.synchronize()
    for li, layer in enumerate(layers):
        for row in range(rows):
            n = int(counts[row].cpu())
            slot = row + 1
            torch.testing.assert_close(layer.kv_cache[1][slot].cpu(), states[(row, n)], atol=5e-5, rtol=5e-4)
            assert torch.equal(ctx.layer_caches[li].conv[slot, :, :3], old_conv[li][slot, :, n - 1 : n + 2])
    # Padded rows and null page must be no-ops, including on a non-default stream.
    padding_slots = slots.clone()
    padding_slots[-1] = 0
    empty_counts = counts.clone()
    empty_counts[-1] = 0
    null_before = [tuple(t[0].clone() for t in x.kv_cache) for x in layers]
    side = torch.npu.Stream()
    side.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(side):
        run_tilelang_commit(ctx, empty_counts, padding_slots, starts)
    torch.npu.current_stream().wait_stream(side)
    torch.npu.synchronize()
    for li, layer in enumerate(layers):
        for original, current in zip(null_before[li], layer.kv_cache):
            assert torch.equal(original, current[0])
    # Capture occurs before live requests, after all JIT specializations are hot.
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=side):
        run_tilelang_commit(ctx, counts, slots, starts)
    graph.replay()
    torch.npu.synchronize()
    tr_kw = {**kw, "replay_cache": torch.zeros_like(replay), "use_qk_l2norm_in_kernel": True}
    tr_fn = lambda: tr_verify(log_a, aa, bb, bias, q, k, v, **tr_kw)
    torch.testing.assert_close(tr_fn(), out, atol=0.004, rtol=0.02)


@pytest.mark.parametrize("hk,hv", [(2, 8), (4, 16), (8, 24), (1, 3), (1, 1), (8, 32)])
def test_ragged_strided_metadata_and_three_state_transitions(hk, hv):
    rows = 5
    pages = 7
    tokens = 10
    backing = torch.randn(pages, hv * 16384 + 64, device="npu") * 0.01
    h = backing[:, : hv * 16384].view(pages, hv, 128, 128)
    replay_back = torch.zeros(pages, hv * 1028 + 32, device="npu")
    replay = replay_back[:, : hv * 1028].view(pages, hv, 4, 257)
    starts = torch.tensor([0, 0, 1, 3, 6, 10], dtype=torch.int32, device="npu")
    slot_back = torch.tensor([0, 99, 2, 99, 4, 99, 1, 99, 3, 99], dtype=torch.int32, device="npu")
    slots = slot_back[::2]
    counts = torch.tensor([0, 1, 2, 2, 3], dtype=torch.int32, device="npu")
    conv = torch.randn(pages, 6, hv * 128 + 2 * hk * 128, device="npu", dtype=torch.bfloat16).transpose(1, 2)
    layer = NS(
        kv_cache=(conv if is_conv_state_dim_first() else conv.transpose(1, 2), h, replay),
        num_k_heads=hk,
        tp_size=1,
    )
    ctx = GDNRecoverSSMCommitContext.create([layer], spec_query_len=4, max_num_reqs=rows)
    for iteration in range(3):
        q = torch.randn(1, tokens, hk, 128, device="npu", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        qn, kn = l2norm_fwd(q), l2norm_fwd(k)
        v = torch.randn(1, tokens, hv + 4, 128, device="npu", dtype=torch.bfloat16)[:, :, :hv, :]
        aa = torch.randn(tokens, hv + 16, device="npu", dtype=torch.bfloat16)[:, :hv]
        bb = torch.randn(tokens, hv + 16, device="npu", dtype=torch.bfloat16)[:, :hv]
        bias = torch.randn(hv, device="npu", dtype=torch.bfloat16) * 0.2
        log_a = torch.full((hv,), -2.0, device="npu")
        reference, records, states = cpu_reference(qn, kn, v, h, log_a, aa, bb, bias, starts, slots)
        null = h[0].clone()
        old_conv = ctx.layer_caches[0].conv.clone()
        out = tl.verify_step(
            log_a,
            aa,
            bb,
            bias,
            qn,
            kn,
            v,
            checkpoint_state=h,
            replay_cache=replay,
            query_start_loc=starts,
            state_indices=slots,
            spec_query_len=4,
            use_qk_l2norm_in_kernel=False,
        )
        torch.testing.assert_close(out.cpu(), reference, atol=0.004, rtol=0.02)
        for row in range(1, 5):
            n = int((starts[row + 1] - starts[row]).cpu())
            slot = int(slots[row].cpu())
            torch.testing.assert_close(replay[slot, :, :n].cpu(), records[slot, :, :n], atol=3e-5, rtol=5e-4)
        run_tilelang_commit(ctx, counts, slots, starts)
        torch.npu.synchronize()
        for row in range(1, 5):
            n = int(counts[row].cpu())
            slot = int(slots[row].cpu())
            torch.testing.assert_close(h[slot].cpu(), states[(row, n)], atol=5e-5, rtol=5e-4)
            assert torch.equal(ctx.layer_caches[0].conv[slot, :, :3], old_conv[slot, :, n - 1 : n + 2])
        assert torch.equal(h[0], null)

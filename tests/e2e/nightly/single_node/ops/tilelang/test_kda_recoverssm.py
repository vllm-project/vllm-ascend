# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi TileLang Verify accuracy, records and ACLGraph execution contracts."""

from itertools import accumulate
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.worker.workspace import current_workspace_manager, init_workspace_manager, reset_workspace_manager

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as kda_verify

pytestmark = [
    pytest.mark.skipif(not (HAS_TILELANG and is_950()), reason="requires TileLang on Ascend 950"),
    pytest.mark.skip_global_cleanup,
]

HEAD_DIM = 128
SENTINEL = -31.0
RECORD_NAMES = ("correction_cache", "kg_cache", "decay_cache", "normalized_key_cache")


def assert_accuracy(actual, expected, name):
    """Require both the mixed-tolerance pass ratio and maximum-error limit."""
    rtol, atol, limit = {
        torch.bfloat16: (2**-6, 2**-6, 1.0),
        torch.float32: (2**-10, 2**-16, 0.01),
    }[actual.dtype]
    assert actual.shape == expected.shape
    observed, golden = (tensor.detach().to(device="cpu", dtype=torch.float64) for tensor in (actual, expected))
    error = (observed - golden).abs()
    ratio = float((error <= atol + rtol * golden.abs()).double().mean())
    maximum = float(error.max())
    assert ratio >= 0.99, f"{name}: mixed-tolerance pass ratio {ratio} < 0.99"
    assert maximum <= limit, f"{name}: maximum absolute error {maximum}, allowed {limit}"


def reference(call, starts, blocks):
    """Independent FP64 recurrence for Verify output and numerical records."""
    q, k, v, raw_g, raw_beta, a_log, bias, state = (
        call[name].detach().to(device="cpu", dtype=torch.float64)
        for name in ("q", "k", "v", "raw_g", "raw_beta", "A_log", "dt_bias", "checkpoint_state")
    )
    output, records = torch.zeros_like(v), {}
    heads, _, dim = state.shape[1:]
    for row, block in enumerate(blocks):
        if block == 0:
            continue
        current = state[block].clone()
        corrections, decays, normalized_keys = [], [], []
        for token in range(starts[row], starts[row + 1]):
            key, query = k[0, token], q[0, token]
            key_norm = torch.linalg.vector_norm(key, dim=-1, keepdim=True)
            query_norm = torch.linalg.vector_norm(query, dim=-1, keepdim=True)
            key = key / torch.where(key_norm == 0, 1.0, key_norm)
            query = query / torch.where(query_norm == 0, 1.0, query_norm) * dim**-0.5
            gate_input = raw_g[0, token] + bias.view(heads, dim)
            a = a_log.view(heads, 1).exp()
            gate = call["lower_bound"] * torch.sigmoid(a * gate_input)
            decay = gate.exp()
            current = current * decay[:, None, :]
            correction = raw_beta[0, token].sigmoid()[:, None] * (v[0, token] - (current * key[:, None, :]).sum(-1))
            corrections.append(correction)
            decays.append(decay)
            normalized_keys.append(key)
            current = current + correction[:, :, None] * key[:, None, :]
            output[0, token] = (current * query[:, None, :]).sum(-1)
        records[block] = tuple(torch.stack(values, dim=1) for values in (corrections, decays, normalized_keys))
    return output, records


@pytest.fixture(autouse=True)
def worker_workspace():
    pytest.importorskip("tilelang.ascend")
    torch.npu.set_device(0)
    torch.manual_seed(61566)
    reset_workspace_manager()
    init_workspace_manager(torch.device("npu", 0))
    yield current_workspace_manager()
    torch.npu.synchronize()
    reset_workspace_manager()


def make_case(heads, window, batch=3, *, record_dtype=torch.bfloat16, strided_beta=False):
    """Build the packed, bounded-gate Kimi serving layout."""
    device, dim = torch.device("npu", 0), HEAD_DIM
    capacity = batch + 2
    starts = list(accumulate((window, window - 1, 1)[:batch], initial=0))
    blocks = list(range(1, batch + 1))
    indices = torch.tensor(blocks, dtype=torch.int32, device=device)[:, None].repeat(1, window)[:, 0]
    q, k, v = torch.randn(1, starts[-1], 3 * heads, dim, dtype=torch.bfloat16, device=device).split(heads, dim=2)
    q[:, 0].zero_()
    k[:, -1].zero_()
    gate = torch.randn_like(q).contiguous()
    row_stride = heads * dim * dim + dim
    storage = torch.randn(batch + 3, row_stride, device=device) * 0.05
    state = storage.as_strided((batch + 3, heads, dim, dim), (row_stride, dim * dim, dim, 1))
    shape = (capacity, heads, window, dim)
    beta = torch.randn(1, starts[-1], heads, dtype=q.dtype, device=device)
    if strided_beta:
        # Match the TP8 beta view into the fused BFG projection.
        bfg = beta.new_full((1, starts[-1], heads * (1 + 2 * dim)), float("nan"))
        beta = bfg[..., :heads].copy_(beta)
        assert not beta.is_contiguous()
    call = dict(
        q=q,
        k=k,
        v=v,
        raw_g=gate,
        raw_beta=beta,
        A_log=torch.randn(heads, device=device) * 0.1,
        dt_bias=torch.randn(heads * dim, device=device) * 0.1,
        lower_bound=-5.0,
        checkpoint_state=state,
        correction_cache=torch.full(shape, SENTINEL, device=device),
        kg_cache=torch.full((*shape[:-1], 2 * dim), SENTINEL, dtype=q.dtype, device=device),
        query_start_loc=torch.tensor(starts, dtype=torch.int32, device=device),
        state_indices=indices,
        spec_query_len=window,
        out=torch.full(v.shape, SENTINEL, dtype=q.dtype, device=device),
        decay_cache=torch.full(shape, SENTINEL, dtype=record_dtype, device=device),
        normalized_key_cache=torch.full(shape, SENTINEL, dtype=record_dtype, device=device),
    )
    # exp(-5 * sigmoid(-8.5)) is about 0.999 and rounds to one in BF16.
    call["A_log"][0] = 0
    call["dt_bias"][0] = 0
    gate[0, 0, 0, 0] = -8.5
    layer = SimpleNamespace(
        recoverssm_records=SimpleNamespace(
            correction=call["correction_cache"],
            key_gate=call["kg_cache"],
            decay_cache=call["decay_cache"],
            normalized_key_cache=call["normalized_key_cache"],
        ),
        gate_lower_bound=-5.0,
        kv_cache=(None, state),
    )
    kda_verify.prepare_kda_verify([layer])
    owner = getattr(call["correction_cache"], kda_verify.VERIFY_OWNER_ATTRIBUTE)
    return SimpleNamespace(
        call=call, layer=layer, owner=owner, starts=starts, blocks=blocks, storage=storage, original=storage.clone()
    )


def assert_result(case):
    """Validate outputs, read-only checkpoints, copied data and record bounds."""
    call, starts, blocks = case.call, case.starts, case.blocks
    torch.testing.assert_close(case.storage, case.original, rtol=0, atol=0)
    expected, records = reference(call, starts, blocks)
    assert_accuracy(call["out"], expected, "output")
    if blocks[0] > 0 and call["decay_cache"].dtype == torch.float32:
        torch.testing.assert_close(
            call["decay_cache"][0, 0, 0, 0].cpu().double(), records[blocks[0]][1][0, 0, 0], rtol=1e-5, atol=1e-6
        )
    for row, block in enumerate(blocks):
        length = starts[row + 1] - starts[row]
        if block > 0:
            for name, golden in zip(("correction_cache", "decay_cache", "normalized_key_cache"), records[block]):
                assert_accuracy(call[name][row, :, :length], golden, f"row{row}/{name}")
            span = slice(starts[row], starts[row + 1])
            kg = call["kg_cache"][row, :, :length]
            torch.testing.assert_close(kg[..., :HEAD_DIM], call["k"][0, span].transpose(0, 1), rtol=0, atol=0)
        else:
            length = 0
        for name in RECORD_NAMES:
            assert torch.all(call[name][row, :, length:] == SENTINEL)
    for name in RECORD_NAMES:
        assert torch.all(call[name][len(blocks) :] == SENTINEL)
    assert torch.all(call["kg_cache"][..., HEAD_DIM:] == SENTINEL)


def capture(cases, workspace):
    workspace.lock()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for case in cases:
            output = kda_verify.kda_recoverssm_verify(**case.call)
            assert case.call["out"] is None or output is case.call["out"]
            case.call["out"] = output
    return graph


def check_replay(graph, cases):
    for case in cases:
        for name in (*RECORD_NAMES, "out"):
            case.call[name].fill_(SENTINEL)
    graph.replay()
    torch.npu.synchronize()
    for case in cases:
        assert_result(case)


@pytest.mark.parametrize(
    "window,heads,second_batch,record_dtype",
    [
        (2, 12, 1, torch.bfloat16),
        (4, 12, 2, torch.float32),
        (4, 96, 1, torch.bfloat16),
        (8, 3, 2, torch.float32),
    ],
)
@torch.inference_mode()
def test_warmed_multilayer_graph_replay(window, heads, second_batch, record_dtype, worker_workspace, monkeypatch):
    """First capture reuses warmed kernels and scratch without mixing layers."""
    cases = [
        make_case(heads, window, record_dtype=record_dtype, strided_beta=True),
        make_case(heads, window, second_batch, record_dtype=record_dtype),
    ]
    assert cases[0].owner.kernel is None
    cases[0].call["out"] = None
    registry = JitWarmupRegistry(None)
    with registry.activate():
        kda_verify.register_kda_verify({str(i): case.layer for i, case in enumerate(cases)})
    registry.warmup()
    owner = cases[0].owner
    assert owner.kernel is cases[1].owner.kernel
    key = kda_verify.VerifyCompileKey(True, window, heads * HEAD_DIM, True, record_dtype)
    # Layers that can defer also warm fused-replay keys; the stock set stays two.
    assert sum(not compiled.replay for compiled in owner.kernel._compiled_cache) == 2
    executor = Mock(wraps=owner.kernel.executor)
    unexpected = Mock(side_effect=AssertionError("Capture must reuse startup executors"))
    monkeypatch.setattr(owner.kernel, "executor", executor)
    monkeypatch.setattr(owner.kernel, "compile", unexpected)
    monkeypatch.setattr(kda_verify, "_fallback_verify", unexpected)
    shared = owner._workspace()
    pointers = tuple(t.data_ptr() for t in shared)
    assert tuple(t.data_ptr() for t in cases[1].owner._workspace()) == pointers
    # No eager launch before capture may hide a missing startup key.
    graph = capture(cases, worker_workspace)
    assert cases[0].call["out"].data_ptr() == owner.output(cases[0].call["v"]).data_ptr()
    assert executor.call_args_list == [call(key)] * len(cases)
    for blocks in ([1, 2, 3], [0, 1, 2]):
        for case in cases:
            case.blocks = blocks[: len(case.starts) - 1]
            case.call["state_indices"].copy_(torch.tensor(case.blocks, dtype=torch.int32, device="npu"))
            case.call["q"].mul_(-0.5)
            case.call["v"].mul_(-1)
            case.call["raw_beta"].add_(0.125)
        for tensor in shared:
            tensor.fill_(float("nan"))
        check_replay(graph, cases)
    graph.reset()


@pytest.mark.parametrize("record_dtype", [torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_capture_miss_uses_real_fallback(record_dtype, worker_workspace, monkeypatch):
    case = make_case(3, 4, record_dtype=record_dtype, strided_beta=True)
    case.owner.bind(case.call["checkpoint_state"], {})
    # Compile the existing fallback before capture without an unprepared Verify call.
    kda_verify._fallback_verify(**case.call)
    fallback = Mock(wraps=kda_verify._fallback_verify)
    monkeypatch.setattr(kda_verify, "_fallback_verify", fallback)
    monkeypatch.setattr(
        case.owner.kernel, "compile", Mock(side_effect=AssertionError("Capture must not compile TileLang"))
    )
    graph = capture([case], worker_workspace)
    check_replay(graph, [case])
    fallback.assert_called_once()
    assert fallback.call_args.args[4] is case.call["raw_beta"]
    graph.reset()

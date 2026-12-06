# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 block verify must preserve the existing verify and commit contract."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

pytest.importorskip("torch_npu")

from vllm_ascend.device.device_config import get_ascend_device_type  # noqa: E402
from vllm_ascend.device.hardware import AscendDeviceType  # noqa: E402
from vllm_ascend.ops.triton.kda import recoverssm  # noqa: E402
from vllm_ascend.ops.triton.kda.block_verify import KDABlockVerifyWorkspace  # noqa: E402

DIM = 128
WINDOW = 6
LOWER_BOUND = -5.0


def _requires_a3():
    if not torch.npu.is_available() or get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("requires an Atlas A3 NPU")


def _make_inputs(lengths, heads):
    device = torch.device("npu")
    total_tokens = sum(lengths)
    q, k, v, gate = [
        torch.randn((1, total_tokens * 2, heads, DIM), device=device, dtype=torch.bfloat16)[:, ::2] for _ in range(4)
    ]
    beta = torch.randn((1, total_tokens * 2, heads), device=device, dtype=torch.bfloat16)[:, ::2]
    a_log = torch.randn(heads, device=device) * 0.25
    bias = torch.randn(heads * DIM, device=device) * 0.1
    pages = torch.arange(len(lengths), 0, -1, dtype=torch.int32, device=device)
    pages[-1] = 0
    starts_list = [0]
    for length in lengths:
        starts_list.append(starts_list[-1] + length)
    starts = torch.tensor(starts_list, dtype=torch.int32, device=device)
    checkpoint = torch.randn(((len(lengths) + 1) * 2, heads, DIM, DIM), device=device, dtype=torch.bfloat16)[::2]
    return q, k, v, gate, beta, a_log, bias, checkpoint, starts, pages


def _records(q, batch, heads):
    device = q.device
    out = torch.empty((1, q.shape[1] * 2, heads, DIM), dtype=q.dtype, device=device)[:, ::2]
    correction = torch.full((batch, heads, WINDOW, DIM + 16), float("nan"), device=device)[..., :DIM]
    key_gate = torch.full((batch, heads, WINDOW, 2 * DIM + 16), float("nan"), dtype=q.dtype, device=device)[
        ..., : 2 * DIM
    ]
    return SimpleNamespace(
        out=out, correction=correction, key_gate=key_gate, decay_cache=None, normalized_key_cache=None
    )


def _verify(inputs, rec, workspace):
    q, k, v, gate, beta, a_log, bias, checkpoint, starts, pages = inputs
    return recoverssm.kda_recoverssm_verify(
        q,
        k,
        v,
        gate,
        beta,
        a_log,
        bias,
        LOWER_BOUND,
        checkpoint,
        rec.correction,
        rec.key_gate,
        starts,
        pages,
        WINDOW,
        out=rec.out,
        block_workspace=workspace,
    )


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_kda_block_verify_preserves_ragged_records_and_commit(graph_mode, ragged, monkeypatch):
    _requires_a3()
    torch.manual_seed(51133)
    batch, heads = 7, 64
    lengths = (6, 1, 4, 2, 0, 3, 6) if ragged else (WINDOW,) * batch
    inputs = _make_inputs(lengths, heads)
    q, k, _, gate, _, a_log, bias, checkpoint, starts, pages = inputs
    q[:, 1].zero_()
    k[:, 2].zero_()
    gate[:, 3].fill_(7)
    original = checkpoint.clone()
    reference = _records(q, batch, heads)
    result = _records(q, batch, heads)
    workspace = KDABlockVerifyWorkspace.allocate(batch, heads, q.device)

    launched = []
    real_launch = recoverssm.launch_kda_block_verify

    def launch(*args, **kwargs):
        launched.append(True)
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(recoverssm, "launch_kda_block_verify", launch)
    _verify(inputs, reference, None)
    _verify(inputs, result, workspace)
    if graph_mode:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            _verify(inputs, result, workspace)
        graph.replay()
    torch.npu.synchronize()
    assert len(launched) == (2 if graph_mode else 1)
    torch.testing.assert_close(result.out, reference.out, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(result.correction, reference.correction, atol=5e-5, rtol=5e-4, equal_nan=True)
    torch.testing.assert_close(result.key_gate, reference.key_gate, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(checkpoint, original, atol=0, rtol=0)

    counts = (6, 1, 3, 2, 0, 2, 0) if ragged else (1, 2, 3, 4, 5, 6, 0)
    accepted = torch.tensor(counts, device=q.device, dtype=torch.int32)
    conv = torch.randn((batch + 1, 3 * heads * DIM, WINDOW + 2), device=q.device, dtype=q.dtype)
    if not is_conv_state_dim_first():
        conv = conv.transpose(-1, -2).contiguous()

    def commit(records):
        state = original.clone()
        conv_state = conv.clone()
        layer = SimpleNamespace(
            kv_cache=(conv_state, state),
            recoverssm_records=records,
            A_log=a_log,
            dt_bias=bias,
            gate_lower_bound=LOWER_BOUND,
            local_num_heads=heads,
            head_dim=DIM,
        )
        context = recoverssm.KDARecoverSSMCommitContext.create([layer], spec_query_len=WINDOW, max_num_reqs=batch)
        context.commit(accepted, pages, starts)
        torch.npu.synchronize()
        return state, conv_state

    expected_state, expected_conv = commit(reference)
    actual_state, actual_conv = commit(result)
    torch.testing.assert_close(actual_state, expected_state, atol=1e-3, rtol=2e-2)
    torch.testing.assert_close(actual_conv, expected_conv, atol=0, rtol=0)


@pytest.mark.parametrize(("batch", "heads"), [(1, 64), (2, 8)])
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_kda_block_verify_falls_back_on_unqualified_shape(batch, heads, monkeypatch):
    _requires_a3()
    inputs = _make_inputs((WINDOW,) * batch, heads)
    q = inputs[0]
    reference = _records(q, batch, heads)
    result = _records(q, batch, heads)
    workspace = KDABlockVerifyWorkspace.allocate(batch, heads, q.device)

    def unexpected_launch(*args, **kwargs):
        pytest.fail("small request-head grids should use the original verify")

    monkeypatch.setattr(recoverssm, "launch_kda_block_verify", unexpected_launch)
    _verify(inputs, reference, None)
    _verify(inputs, result, workspace)
    torch.testing.assert_close(result.out, reference.out, atol=0, rtol=0)
    torch.testing.assert_close(result.correction, reference.correction, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(result.key_gate, reference.key_gate, atol=0, rtol=0, equal_nan=True)

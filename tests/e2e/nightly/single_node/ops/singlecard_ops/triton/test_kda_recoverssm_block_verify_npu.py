# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A3 block verify must preserve the existing verify and commit contract."""

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

pytest.importorskip("torch_npu")

from vllm.v1.worker.workspace import WorkspaceManager  # noqa: E402

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_kda_recoverssm_npu import (  # noqa: E402
    assert_accuracy,
)
from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_kda_recoverssm_npu import (
    reference as fp64_reference,
)
from vllm_ascend.device.device_config import get_ascend_device_type  # noqa: E402
from vllm_ascend.device.hardware import AscendDeviceType  # noqa: E402
from vllm_ascend.ops.triton.kda import block_verify, recoverssm  # noqa: E402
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


def _verify(inputs, rec, workspace, lower_bound=LOWER_BOUND):
    q, k, v, gate, beta, a_log, bias, checkpoint, starts, pages = inputs
    return recoverssm.kda_recoverssm_verify(
        q,
        k,
        v,
        gate,
        beta,
        a_log,
        bias,
        lower_bound,
        checkpoint,
        rec.correction,
        rec.key_gate,
        starts,
        pages,
        WINDOW,
        out=rec.out,
        block_workspace=workspace,
    )


@pytest.mark.parametrize(
    "batch,heads,ragged,graph_mode,packed,lower_bound",
    [
        (7, 64, False, False, False, -5.0),
        (7, 64, True, False, False, -5.0),
        (7, 64, False, True, False, -5.0),
        (7, 64, True, True, False, -5.0),
        (2, 64, False, False, True, -5.0),
        (4, 32, True, False, True, -4.0),
        (8, 16, False, False, True, -5.0),
        (16, 8, True, False, True, -5.0),
        (64, 64, True, True, True, -5.0),
    ],
    ids=["uniform", "ragged", "uniform-graph", "ragged-graph", "B2-H64", "B4-H32", "B8-H16", "B16-H8", "B64-H64"],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_kda_block_verify_preserves_ragged_records_and_commit(
    batch, heads, ragged, graph_mode, packed, lower_bound, monkeypatch, record_property
):
    _requires_a3()
    torch.manual_seed(51133)
    ragged_lengths = (6, 1, 4, 2, 0, 3, 6)
    lengths = tuple(ragged_lengths[row % len(ragged_lengths)] if ragged else WINDOW for row in range(batch))
    inputs = _make_inputs(lengths, heads)
    q, k, v, gate, beta, a_log, bias, checkpoint, starts, pages = inputs
    if packed:
        q, k, v = torch.cat((q, k, v), dim=2).split(heads, dim=2)
        inputs = (q, k, v, *inputs[3:])
    q[:, 1].zero_()
    k[:, 2].zero_()
    gate[:, 3].fill_(7)
    gate[:, 4].fill_(-7)
    original = checkpoint.clone()
    reference = _records(q, batch, heads)
    result = _records(q, batch, heads)
    manager = WorkspaceManager(q.device)
    monkeypatch.setattr(block_verify, "current_workspace_manager", lambda: manager)
    workspace = KDABlockVerifyWorkspace.for_worker(batch, heads, q.device)
    assert workspace is not None
    assert workspace.max_requests == batch
    assert KDABlockVerifyWorkspace.for_worker(batch, heads, q.device) is workspace

    launched = []
    real_launch = recoverssm.launch_kda_block_verify

    def launch(*args, **kwargs):
        launched.append(True)
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(recoverssm, "launch_kda_block_verify", launch)
    _verify(inputs, reference, None, lower_bound)
    _verify(inputs, result, workspace, lower_bound)
    if graph_mode:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            _verify(inputs, result, workspace, lower_bound)
        result.out.fill_(float("nan"))
        result.correction.fill_(float("nan"))
        result.key_gate.fill_(float("nan"))
        graph.replay()
    torch.npu.synchronize()
    assert len(launched) == (2 if graph_mode else 1)
    torch.testing.assert_close(result.out, reference.out, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(result.correction, reference.correction, atol=5e-5, rtol=5e-4, equal_nan=True)
    torch.testing.assert_close(result.key_gate, reference.key_gate, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(checkpoint, original, atol=0, rtol=0)

    page_ids = pages.cpu().tolist()
    accepted_pattern = (6, 1, 3, 2, 0, 2, 0) if ragged else (1, 2, 3, 4, 5, 6, 0)
    counts = [
        min(length, accepted_pattern[row % len(accepted_pattern)]) if page_ids[row] else 0
        for row, length in enumerate(lengths)
    ]
    golden_out, golden_state, golden_records = fp64_reference(
        q, k, v, gate, beta, a_log, bias, lower_bound, original, starts.cpu().tolist(), page_ids, counts
    )
    assert_accuracy(result.out, golden_out, record_property, "block_verify_output")
    for row, (page, length) in enumerate(zip(page_ids, lengths)):
        if page and length:
            golden_correction, golden_key_gate = golden_records[page]
            assert_accuracy(
                result.correction[row, :, :length], golden_correction, record_property, f"block_correction_row{row}"
            )
            torch.testing.assert_close(
                result.key_gate[row, :, :length].cpu(), golden_key_gate.to(q.dtype), atol=0, rtol=0
            )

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
            gate_lower_bound=lower_bound,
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
    touched = {page for page, count in zip(page_ids, counts) if page and count}
    for page in sorted(touched):
        assert_accuracy(actual_state[page], golden_state[page], record_property, f"block_checkpoint_page{page}")
    untouched = sorted(set(range(actual_state.shape[0])) - touched)
    torch.testing.assert_close(actual_state[untouched], original[untouched], atol=0, rtol=0)


@pytest.mark.parametrize(("batch", "heads", "capacity"), [(1, 64, 1), (2, 8, 2), (17, 8, 16)])
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_kda_block_verify_falls_back_on_unqualified_shape(batch, heads, capacity, monkeypatch):
    _requires_a3()
    inputs = _make_inputs((WINDOW,) * batch, heads)
    q = inputs[0]
    reference = _records(q, batch, heads)
    result = _records(q, batch, heads)
    workspace = KDABlockVerifyWorkspace.allocate(capacity, heads, q.device)

    def unexpected_launch(*args, **kwargs):
        pytest.fail("unqualified request-head grids should use the original verify")

    monkeypatch.setattr(recoverssm, "launch_kda_block_verify", unexpected_launch)
    _verify(inputs, reference, None)
    _verify(inputs, result, workspace)
    torch.testing.assert_close(result.out, reference.out, atol=0, rtol=0)
    torch.testing.assert_close(result.correction, reference.correction, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(result.key_gate, reference.key_gate, atol=0, rtol=0, equal_nan=True)


def test_kda_block_verify_skips_unreachable_workspace(monkeypatch):
    def unexpected_manager():
        pytest.fail("a worker below the dispatch threshold should not access the workspace manager")

    monkeypatch.setattr(block_verify, "current_workspace_manager", unexpected_manager)
    assert KDABlockVerifyWorkspace.for_worker(8, 8, torch.device("cpu")) is None


@pytest.mark.parametrize("index,error", [(8, "query offsets"), (9, "state indices")])
@torch.inference_mode()
def test_kda_block_verify_rejects_nonvector_metadata(index, error):
    _requires_a3()
    batch, heads = 2, 64
    inputs = list(_make_inputs((WINDOW,) * batch, heads))
    records = _records(inputs[0], batch, heads)
    workspace = KDABlockVerifyWorkspace.allocate(batch, heads, inputs[0].device)
    inputs[index] = inputs[index].unsqueeze(-1)
    with pytest.raises(ValueError, match=error):
        _verify(inputs, records, workspace)

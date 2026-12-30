# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Chunked Verify must preserve the existing Verify and Commit contract."""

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
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile  # noqa: E402
from vllm_ascend.ops.triton.kda import chunked_verify, recoverssm  # noqa: E402
from vllm_ascend.ops.triton.kda.chunked_verify import KDAChunkedVerifyWorkspace  # noqa: E402

DIM = 128
WINDOW = 6
LOWER_BOUND = -5.0


def _requires_npu():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    if not get_current_hardware_profile().supports(HardwareCapability.KDA_CHUNKED_VERIFY):
        pytest.skip("requires Atlas A3 chunked verification support")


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


def _records(q, batch, heads, window=WINDOW):
    device = q.device
    out = torch.empty((1, q.shape[1] * 2, heads, DIM), dtype=q.dtype, device=device)[:, ::2]
    correction = torch.full((batch, heads, window, DIM + 16), float("nan"), device=device)[..., :DIM]
    key_gate = torch.full((batch, heads, window, 2 * DIM + 16), float("nan"), dtype=q.dtype, device=device)[
        ..., : 2 * DIM
    ]
    decay_cache, normalized_key_cache = recoverssm.allocate_kda_verify_caches(key_gate, dtype=torch.float32)
    decay_cache.fill_(float("nan"))
    normalized_key_cache.fill_(float("nan"))
    return SimpleNamespace(
        out=out,
        correction=correction,
        key_gate=key_gate,
        decay_cache=decay_cache,
        normalized_key_cache=normalized_key_cache,
    )


def _verify(inputs, rec, workspace, lower_bound=LOWER_BOUND, *, window=WINDOW, write_key_gate=True):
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
        window,
        out=rec.out,
        decay_cache=rec.decay_cache,
        normalized_key_cache=rec.normalized_key_cache,
        chunked_workspace=workspace,
        write_key_gate=write_key_gate,
    )


@pytest.mark.parametrize(
    "batch,heads,ragged,graph_mode,packed,lower_bound,window",
    [
        pytest.param(7, 64, False, False, False, -5.0, WINDOW, id="uniform"),
        pytest.param(7, 64, True, False, False, -5.0, WINDOW, id="ragged"),
        pytest.param(7, 64, False, True, False, -5.0, WINDOW, id="uniform-graph"),
        pytest.param(7, 64, True, True, False, -5.0, WINDOW, id="ragged-graph"),
        pytest.param(2, 64, False, False, True, -5.0, WINDOW, id="B2-H64"),
        pytest.param(4, 32, True, False, True, -4.0, WINDOW, id="B4-H32"),
        pytest.param(8, 16, False, False, True, -5.0, WINDOW, id="B8-H16"),
        pytest.param(16, 8, True, False, True, -5.0, WINDOW, id="B16-H8"),
        pytest.param(64, 64, True, True, True, -5.0, WINDOW, id="B64-H64"),
        pytest.param(4, 32, True, True, True, -4.0, 3, id="MTP2-graph"),
        pytest.param(8, 16, True, False, True, -5.0, 4, id="MTP3"),
        pytest.param(16, 8, True, True, True, -5.0, 5, id="MTP4-graph"),
    ],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_kda_chunked_verify_preserves_ragged_records_and_commit(
    batch, heads, ragged, graph_mode, packed, lower_bound, window, monkeypatch, record_property
):
    _requires_npu()
    torch.manual_seed(51133)
    ragged_lengths = (6, 1, 4, 2, 0, 3, 6)
    lengths = tuple(
        min(window, ragged_lengths[row % len(ragged_lengths)]) if ragged else window for row in range(batch)
    )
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
    reference = _records(q, batch, heads, window)
    result = _records(q, batch, heads, window)
    manager = WorkspaceManager(q.device)
    monkeypatch.setattr(chunked_verify, "current_workspace_manager", lambda: manager)
    workspace = KDAChunkedVerifyWorkspace.for_worker(batch, heads, q.device, window=window)
    assert workspace is not None
    assert workspace.max_requests == batch
    assert KDAChunkedVerifyWorkspace.for_worker(batch, heads, q.device, window=window) is workspace

    launched = []
    real_launch = recoverssm.launch_kda_chunked_verify

    def launch(*args, **kwargs):
        launched.append(True)
        return real_launch(*args, **kwargs)

    monkeypatch.setattr(recoverssm, "launch_kda_chunked_verify", launch)
    _verify(inputs, reference, None, lower_bound, window=window)
    _verify(inputs, result, workspace, lower_bound, window=window)
    if graph_mode:
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            _verify(inputs, result, workspace, lower_bound, window=window)
        result.out.fill_(float("nan"))
        result.correction.fill_(float("nan"))
        result.key_gate.fill_(float("nan"))
        result.decay_cache.fill_(float("nan"))
        result.normalized_key_cache.fill_(float("nan"))
        graph.replay()
    torch.npu.synchronize()
    assert len(launched) == (2 if graph_mode else 1)
    torch.testing.assert_close(result.out, reference.out, atol=2e-3, rtol=2e-2)
    torch.testing.assert_close(result.correction, reference.correction, atol=5e-5, rtol=5e-4, equal_nan=True)
    torch.testing.assert_close(result.key_gate, reference.key_gate, atol=0, rtol=0, equal_nan=True)
    assert result.key_gate[..., DIM:].isnan().all()
    for records in (result, reference):
        for cache in (records.decay_cache, records.normalized_key_cache):
            assert cache.dtype == torch.float32
            assert (cache.isfinite() & (cache != cache.bfloat16().float())).any()
    torch.testing.assert_close(result.decay_cache, reference.decay_cache, atol=1e-6, rtol=1e-5, equal_nan=True)
    torch.testing.assert_close(
        result.normalized_key_cache,
        reference.normalized_key_cache,
        atol=1e-7,
        rtol=1e-5,
        equal_nan=True,
    )
    torch.testing.assert_close(checkpoint, original, atol=0, rtol=0)

    page_ids = pages.cpu().tolist()
    accepted_pattern = (6, 1, 3, 2, 0, 2, 0) if ragged else (1, 2, 3, 4, 5, 6, 0)
    counts = [
        min(length, accepted_pattern[row % len(accepted_pattern)]) if page_ids[row] else 0
        for row, length in enumerate(lengths)
    ]
    golden_out, golden_state, golden_records = fp64_reference(
        q,
        k,
        v,
        gate,
        beta,
        a_log,
        bias,
        lower_bound,
        original,
        starts.cpu().tolist(),
        page_ids,
        counts,
        verify_dtype=result.decay_cache.dtype,
    )
    assert_accuracy(result.out, golden_out, record_property, "chunked_verify_output")
    for row, (page, length) in enumerate(zip(page_ids, lengths)):
        if page and length:
            golden_correction, golden_key_gate = golden_records[page]
            assert_accuracy(
                result.correction[row, :, :length], golden_correction, record_property, f"block_correction_row{row}"
            )
            torch.testing.assert_close(
                result.key_gate[row, :, :length, :DIM].cpu(),
                golden_key_gate[..., :DIM].to(q.dtype),
                atol=0,
                rtol=0,
            )

    accepted = torch.tensor(counts, device=q.device, dtype=torch.int32)
    conv = torch.randn((batch + 1, 3 * heads * DIM, window + 2), device=q.device, dtype=q.dtype)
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
        context = recoverssm.KDARecoverSSMCommitContext.create([layer], spec_query_len=window, max_num_reqs=batch)
        context.commit(accepted, pages, starts)
        torch.npu.synchronize()
        return state, conv_state

    # GLM skips raw key writes. A stale key record must neither be
    # overwritten by chunked Verify nor influence accepted-state recovery.
    result.key_gate.fill_(17)
    actual = _verify(inputs, result, workspace, lower_bound, window=window, write_key_gate=False)
    assert actual is result.out
    assert (result.key_gate == 17).all()
    torch.testing.assert_close(actual, reference.out, atol=2e-3, rtol=2e-2)
    expected_state, expected_conv = commit(reference)
    actual_state, actual_conv = commit(result)
    torch.testing.assert_close(actual_state, expected_state, atol=1e-3, rtol=2e-2)
    torch.testing.assert_close(actual_conv, expected_conv, atol=0, rtol=0)
    touched = {page for page, count in zip(page_ids, counts) if page and count}
    for page in sorted(touched):
        assert_accuracy(actual_state[page], golden_state[page], record_property, f"block_checkpoint_page{page}")
    untouched = sorted(set(range(actual_state.shape[0])) - touched)
    torch.testing.assert_close(actual_state[untouched], original[untouched], atol=0, rtol=0)


@pytest.mark.parametrize(
    ("batch", "heads", "capacity", "window"),
    [(1, 64, 1, 6), (2, 8, 2, 6), (17, 8, 16, 6), (2, 64, 2, 2), (2, 64, 2, 7)],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_kda_chunked_verify_falls_back_on_unqualified_shape(batch, heads, capacity, window, monkeypatch):
    _requires_npu()
    inputs = _make_inputs((window,) * batch, heads)
    q = inputs[0]
    reference = _records(q, batch, heads, window)
    result = _records(q, batch, heads, window)
    workspace = KDAChunkedVerifyWorkspace.allocate(capacity, heads, q.device)

    def unexpected_launch(*args, **kwargs):
        pytest.fail("unqualified Verify shapes should use the recurrent kernel")

    monkeypatch.setattr(recoverssm, "launch_kda_chunked_verify", unexpected_launch)
    _verify(inputs, reference, None, window=window)
    _verify(inputs, result, workspace, window=window)
    torch.testing.assert_close(result.out, reference.out, atol=0, rtol=0)
    torch.testing.assert_close(result.correction, reference.correction, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(result.key_gate, reference.key_gate, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(result.decay_cache, reference.decay_cache, atol=0, rtol=0, equal_nan=True)
    torch.testing.assert_close(
        result.normalized_key_cache, reference.normalized_key_cache, atol=0, rtol=0, equal_nan=True
    )


@pytest.mark.parametrize(("max_requests", "heads", "window"), [(8, 8, 6), (16, 8, 2), (16, 8, 7), (128, 1, 6)])
def test_kda_chunked_verify_skips_unreachable_workspace(max_requests, heads, window, monkeypatch):
    def unexpected_manager():
        pytest.fail("a worker below the dispatch threshold should not access the workspace manager")

    monkeypatch.setattr(chunked_verify, "current_workspace_manager", unexpected_manager)
    assert KDAChunkedVerifyWorkspace.for_worker(max_requests, heads, torch.device("cpu"), window=window) is None


@pytest.mark.parametrize("index,error", [(8, "query offsets"), (9, "state indices")])
@torch.inference_mode()
def test_kda_chunked_verify_rejects_nonvector_metadata(index, error):
    _requires_npu()
    batch, heads = 2, 64
    inputs = list(_make_inputs((WINDOW,) * batch, heads))
    records = _records(inputs[0], batch, heads)
    workspace = KDAChunkedVerifyWorkspace.allocate(batch, heads, inputs[0].device)
    inputs[index] = inputs[index].unsqueeze(-1)
    with pytest.raises(ValueError, match=error):
        _verify(inputs, records, workspace)

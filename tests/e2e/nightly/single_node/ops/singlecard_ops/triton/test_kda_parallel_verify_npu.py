# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate the production Cube/Vector path and its unchanged Commit ABI."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first  # noqa: E402
from vllm.v1.worker.workspace import (  # noqa: E402
    current_workspace_manager,
    init_workspace_manager,
    reset_workspace_manager,
)

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_kda_recoverssm_npu import (  # noqa: E402
    assert_accuracy,
    reference,
)
from vllm_ascend.device.device_config import is_950  # noqa: E402
from vllm_ascend.ops.ascendc.kda_recoverssm import KDAParallelVerify, kda_recoverssm_verify  # noqa: E402
from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext  # noqa: E402

pytestmark = [pytest.mark.skipif(not is_950(), reason="requires Ascend 950"), pytest.mark.skip_global_cleanup]


@pytest.fixture(autouse=True)
def worker_workspace():
    torch.npu.set_device(0)
    reset_workspace_manager()
    init_workspace_manager(torch.device("npu", 0))
    yield current_workspace_manager()
    torch.npu.synchronize()
    reset_workspace_manager()


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize(
    "batch,heads,window,lower,ragged,packed,store_raw,strided,scale",
    [
        (6, 96, 4, -5.0, False, True, False, False, 1.0),
        (8, 96, 4, -5.0, True, True, False, True, 1.0),
        (1, 3, 4, None, False, False, True, False, 1e-18),
        (4, 12, 8, None, True, True, True, True, 1e-3),
        (2, 128, 8, -5.0, False, True, False, True, 1.0),
        (1, 1, 4, -5.0, False, False, False, False, 1.0),
    ],
)
@torch.inference_mode()
def test_parallel_verify_and_commit(
    batch, heads, window, lower, ragged, packed, store_raw, strided, scale, graph_mode, record_property
):
    torch.npu.set_device(0)
    torch.manual_seed(61566)
    device, dim, capacity, sentinel = torch.device("npu", 0), 128, batch + 2, -31.0
    lengths = [window] * batch
    if ragged:
        lengths[-2:] = [0, 1]
        if batch == 4:
            lengths[1] = 3
    starts = [0]
    for length in lengths:
        starts.append(starts[-1] + length)
    blocks = list(range(1, batch + 1))
    if ragged:
        blocks[-2:] = [0, 0]
    offsets = torch.tensor(starts, dtype=torch.int32, device=device)
    index_storage = torch.zeros((batch, window if strided else 1), dtype=torch.int32, device=device)
    indices = index_storage[:, 0]
    indices.copy_(torch.tensor(blocks, device=device, dtype=torch.int32))
    if packed:
        projection = torch.randn(1, starts[-1], 3 * heads, dim, dtype=torch.bfloat16, device=device)
        q, k, v = projection.split(heads, dim=2)
    else:
        q, k, v = (torch.randn(1, starts[-1], heads, dim, dtype=torch.bfloat16, device=device) for _ in range(3))
    gate_storage = torch.randn(1, starts[-1], heads * (2 if strided else 1), dim, dtype=torch.bfloat16, device=device)
    gate = gate_storage[:, :, :heads]
    if lower is None:
        gate.mul_(12)
    q[:, 0].zero_()
    k[:, -1].zero_()
    q.mul_(scale)
    k.mul_(scale)
    beta = torch.randn(1, starts[-1], heads, dtype=torch.bfloat16, device=device)
    a_log = torch.randn(heads, device=device) * 0.1
    bias = torch.randn(heads * dim, device=device) * 0.1
    row_stride = heads * dim * dim + (dim if strided else 0)
    storage = torch.randn(batch + 3, row_stride, device=device) * 0.05
    original_storage = storage.clone()
    state = storage.as_strided((batch + 3, heads, dim, dim), (row_stride, dim * dim, dim, 1))
    initial_state = state.clone()
    correction = torch.full((capacity, heads, window, dim), sentinel, device=device)
    kg = torch.full((capacity, heads, window, 2 * dim), sentinel, dtype=q.dtype, device=device)
    decay = torch.full_like(kg[..., :dim].contiguous(), sentinel)
    normalized_key = torch.full_like(decay, sentinel)
    output = torch.full(v.shape, sentinel, dtype=q.dtype, device=device)
    owner = KDAParallelVerify(capacity, heads, window, device)

    def verify():
        return kda_recoverssm_verify(
            q,
            k,
            v,
            gate,
            beta,
            a_log,
            bias,
            lower,
            state,
            correction,
            kg,
            offsets,
            indices,
            window,
            out=output,
            decay_cache=decay,
            normalized_key_cache=normalized_key,
            store_raw_gate=store_raw,
            parallel_verify=owner,
        )

    assert verify() is output
    assert owner.kernel is not None and len(owner.kernel._compiled_cache) == 1
    graph = None
    if graph_mode:
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            verify()
    for replay in range(2):
        if replay:
            q.mul_(-0.5)
            blocks = list(reversed(blocks))
            indices.copy_(torch.tensor(blocks, device=device, dtype=torch.int32))
        for buffer in (correction, kg, decay, normalized_key, output):
            buffer.fill_(sentinel)
        if graph is not None:
            graph.replay()
        else:
            verify()
        torch.npu.synchronize()
        golden, _, records = reference(
            q, k, v, gate, beta, a_log, bias, lower, initial_state, starts, blocks, [0] * batch
        )
        assert_accuracy(output, golden, record_property, f"replay{replay}/output")
        torch.testing.assert_close(storage, original_storage, rtol=0, atol=0)
        for row, block in enumerate(blocks):
            length = lengths[row]
            if block > 0 and length:
                token_slice = slice(starts[row], starts[row + 1])
                assert_accuracy(
                    correction[row, :, :length],
                    records[block][0],
                    record_property,
                    f"replay{replay}/row{row}/correction",
                )
                key = k[0, token_slice].cpu().double().transpose(0, 1)
                key_norm = torch.linalg.vector_norm(key, dim=-1, keepdim=True)
                key = key / torch.where(key_norm == 0, 1, key_norm)
                gate_input = gate[0, token_slice].cpu().double().transpose(0, 1) + bias.cpu().double().view(
                    heads, 1, dim
                )
                scale = a_log.cpu().double().exp().view(heads, 1, 1)
                golden_gate = (
                    -scale * torch.nn.functional.softplus(gate_input)
                    if lower is None
                    else lower * torch.sigmoid(scale * gate_input)
                )
                assert_accuracy(
                    decay[row, :, :length], golden_gate.exp(), record_property, f"replay{replay}/row{row}/decay"
                )
                assert_accuracy(
                    normalized_key[row, :, :length], key, record_property, f"replay{replay}/row{row}/normalized_key"
                )
                torch.testing.assert_close(kg[row, :, :length, :dim], k[0, token_slice].transpose(0, 1), rtol=0, atol=0)
                if store_raw:
                    torch.testing.assert_close(
                        kg[row, :, :length, dim:], gate[0, token_slice].transpose(0, 1), rtol=0, atol=0
                    )
            else:
                length = 0
            for buffer in (correction, kg, decay, normalized_key):
                assert torch.all(buffer[row, :, length:] == sentinel)
        for buffer in (correction, kg, decay, normalized_key):
            assert torch.all(buffer[batch:] == sentinel)
        if not store_raw:
            assert torch.all(kg[..., dim:] == sentinel)
    assert len(owner.kernel._compiled_cache) == 1

    # Commit must consume the BF16 records, including zero and partial accepts.
    accepted = [
        min(length, row % (window + 1)) if block > 0 else 0 for row, (length, block) in enumerate(zip(lengths, blocks))
    ]
    _, golden_state, _ = reference(
        q, k, v, gate, beta, a_log, bias, lower, initial_state, starts, blocks, accepted, cached_commit=True
    )
    conv = torch.randn(batch + 3, 3 * heads * dim, window + 2, dtype=q.dtype, device=device)
    conv = conv if is_conv_state_dim_first() else conv.transpose(-1, -2).contiguous()
    layer = SimpleNamespace(
        kv_cache=(conv, state),
        recoverssm_records=SimpleNamespace(
            correction=correction, key_gate=kg, decay_cache=decay, normalized_key_cache=normalized_key
        ),
        A_log=a_log,
        dt_bias=bias,
        gate_lower_bound=lower,
        local_num_heads=heads,
        head_dim=dim,
    )
    context = KDARecoverSSMCommitContext.create([layer], spec_query_len=window, max_num_reqs=capacity)
    counts = torch.tensor(accepted, dtype=torch.int32, device=device)
    context.commit(counts, indices, offsets)
    assert_accuracy(state, golden_state, record_property, "commit/checkpoint")

    # Reusing the same captured kernel with only null pages must not wait on a
    # missing producer or overwrite any of the request records.
    indices.zero_()
    for buffer in (correction, kg, decay, normalized_key):
        buffer.fill_(sentinel)
    if graph is not None:
        graph.replay()
    else:
        verify()
    torch.npu.synchronize()
    assert torch.count_nonzero(output) == 0
    for buffer in (correction, kg, decay, normalized_key):
        assert torch.all(buffer == sentinel)


@pytest.mark.parametrize("window", [4, 8])
@torch.inference_mode()
def test_multilayer_shared_workspace_graph_replay(window, worker_workspace, record_property):
    """Later layers may overwrite scratch, but never earlier layers' records."""
    torch.manual_seed(71942)
    device, batch, heads, dim, capacity = torch.device("npu", 0), 2, 96, 128, 4
    sentinel, lower = -31.0, -5.0
    starts = list(range(0, (batch + 1) * window, window))
    offsets = torch.tensor(starts, dtype=torch.int32, device=device)
    indices = torch.tensor([1, 2], dtype=torch.int32, device=device)
    counts = torch.empty(batch, dtype=torch.int32, device=device)
    layers, calls, owners, inputs = [], [], [], []
    kernels = {}

    # Different checkpoints, inputs and persistent records share one scratch.
    for _ in range(3):
        packed = torch.randn(1, batch * window, 3 * heads, dim, dtype=torch.bfloat16, device=device)
        q, k, v = packed.split(heads, dim=2)
        gate = torch.randn_like(q)
        beta = torch.randn(1, batch * window, heads, dtype=q.dtype, device=device)
        a_log = torch.randn(heads, device=device) * 0.1
        bias = torch.randn(heads * dim, device=device) * 0.1
        state = torch.randn(batch + 3, heads, dim, dim, device=device) * 0.05
        initial = state.clone()
        shape = (capacity, heads, window, dim)
        correction = torch.empty(shape, device=device)
        kg = torch.empty(*shape[:-1], 2 * dim, dtype=q.dtype, device=device)
        decay = torch.empty(shape, dtype=q.dtype, device=device)
        normalized_key = torch.empty_like(decay)
        output = torch.empty_like(v)
        conv = torch.randn(batch + 3, 3 * heads * dim, window + 2, dtype=q.dtype, device=device)
        conv = conv if is_conv_state_dim_first() else conv.transpose(-1, -2).contiguous()
        records = SimpleNamespace(
            correction=correction, key_gate=kg, decay_cache=decay, normalized_key_cache=normalized_key
        )
        layers.append(
            SimpleNamespace(
                kv_cache=(conv, state),
                recoverssm_records=records,
                A_log=a_log,
                dt_bias=bias,
                gate_lower_bound=lower,
                local_num_heads=heads,
                head_dim=dim,
            )
        )
        owner = KDAParallelVerify(capacity, heads, window, device)
        owner.bind(state, kernels)
        owners.append(owner)
        inputs.append((q, k, v, gate, beta, a_log, bias, initial))
        calls.append(
            dict(
                q=q,
                k=k,
                v=v,
                raw_g=gate,
                raw_beta=beta,
                A_log=a_log,
                dt_bias=bias,
                lower_bound=lower,
                checkpoint_state=state,
                correction_cache=correction,
                kg_cache=kg,
                query_start_loc=offsets,
                state_indices=indices,
                spec_query_len=window,
                out=output,
                decay_cache=decay,
                normalized_key_cache=normalized_key,
                store_raw_gate=False,
                parallel_verify=owner,
            )
        )
    assert len(kernels) == 1

    # All layers bind the same persistent buffers before graph capture.
    shared = owners[0]._workspace()
    pointers = tuple(t.data_ptr() for t in shared)
    for owner, call in zip(owners, calls):
        assert tuple(t.data_ptr() for t in owner._workspace()) == pointers
        kda_recoverssm_verify(**call)
    assert len(owners[0].kernel._compiled_cache) == 1
    context = KDARecoverSSMCommitContext.create(layers, spec_query_len=window, max_num_reqs=capacity)
    worker_workspace.lock()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for call in calls:
            kda_recoverssm_verify(**call)

    # Replay with changed values/pages, including a null request. Poisoning the
    # shared scratch ensures no layer depends on another layer's old contents.
    for replay, blocks in enumerate(([1, 2], [0, 1], [2, 1])):
        indices.copy_(torch.tensor(blocks, dtype=torch.int32, device=device))
        accepted = [1 if blocks[0] else 0, window - 1]
        counts.copy_(torch.tensor(accepted, dtype=torch.int32, device=device))
        for call, values in zip(calls, inputs):
            call["checkpoint_state"].copy_(values[-1])
            values[0].mul_(-0.5)
            values[4].add_(0.125)
            for name in ("correction_cache", "kg_cache", "decay_cache", "normalized_key_cache", "out"):
                call[name].fill_(sentinel)
        for tensor in shared:
            tensor.fill_(float("nan"))
        graph.replay()
        torch.npu.synchronize()
        expected_states = []
        for layer_id, (call, values) in enumerate(zip(calls, inputs)):
            q, k, v, gate, beta, a_log, bias, initial = values
            expected, expected_state, records = reference(
                q, k, v, gate, beta, a_log, bias, lower, initial, starts, blocks, accepted, cached_commit=True
            )
            prefix = f"replay{replay}/layer{layer_id}"
            assert_accuracy(call["out"], expected, record_property, prefix + "/output")
            torch.testing.assert_close(call["checkpoint_state"], initial, rtol=0, atol=0)
            for row, block in enumerate(blocks):
                if block > 0:
                    assert_accuracy(
                        call["correction_cache"][row], records[block][0], record_property, prefix + "/correction"
                    )
                    torch.testing.assert_close(
                        call["kg_cache"][row, :, :, :dim],
                        k[0, starts[row] : starts[row + 1]].transpose(0, 1),
                        rtol=0,
                        atol=0,
                    )
                else:
                    for name in ("correction_cache", "kg_cache", "decay_cache", "normalized_key_cache"):
                        assert torch.all(call[name][row] == sentinel)
            for name in ("correction_cache", "kg_cache", "decay_cache", "normalized_key_cache"):
                assert torch.all(call[name][batch:] == sentinel)
            assert torch.all(call["kg_cache"][..., dim:] == sentinel)
            expected_states.append(expected_state)
        context.commit(counts, indices, offsets)
        for layer_id, (layer, expected) in enumerate(zip(layers, expected_states)):
            assert_accuracy(layer.kv_cache[1], expected, record_property, f"replay{replay}/layer{layer_id}/commit")
        assert all(tuple(t.data_ptr() for t in owner._workspace()) == pointers for owner in owners)
        assert len(owners[0].kernel._compiled_cache) == 1
    graph.reset()


@pytest.mark.parametrize("heads", [3, 96])
@pytest.mark.parametrize("window", [4, 8])
@pytest.mark.parametrize("lower", [None, -5.0])
@pytest.mark.parametrize("store_raw", [False, True])
def test_all_packaged_aot_modes(heads, window, lower, store_raw, record_property):
    # Exercise every fixed-head/generic, window, gate and record-storage binary
    # against FP64 and production Commit, not merely successful binary loading.
    test_parallel_verify_and_commit(1, heads, window, lower, False, True, store_raw, False, 1.0, False, record_property)


@pytest.mark.parametrize("window", [4, 8])
def test_native_meta_dispatch_returns_no_tensors(window, monkeypatch):
    def unexpected_runtime(*_args):
        raise AssertionError("Meta must not initialize/launch an NPU kernel")

    monkeypatch.setattr(torch.npu, "current_stream", unexpected_runtime)
    heads, dim, batch = 96, 128, 2
    q = torch.empty(1, batch * window, heads, dim, device="meta", dtype=torch.bfloat16)
    beta = torch.empty(1, batch * window, heads, device="meta", dtype=q.dtype)
    state = torch.empty(3, heads, dim, dim, device="meta")
    correction = torch.empty(batch, heads, window, dim, device="meta")
    kg = torch.empty(batch, heads, window, 2 * dim, device="meta", dtype=q.dtype)
    cache = torch.empty_like(correction, dtype=q.dtype)
    indices = torch.empty(batch, device="meta", dtype=torch.int32)
    starts = torch.empty(batch + 1, device="meta", dtype=torch.int32)
    scratch = torch.empty(72, 2, 16, dim, device="meta")
    assert (
        torch.ops._C_ascend.kda_recoverssm_verify(
            q,
            q,
            q,
            q,
            beta,
            torch.empty(heads, device="meta"),
            torch.empty(heads * dim, device="meta"),
            state,
            correction,
            kg,
            q,
            cache,
            cache,
            starts,
            indices,
            scratch,
            scratch,
            window,
            True,
            False,
            -5.0,
            0,
        )
        is None
    )

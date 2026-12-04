# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate the production Cube/Vector path and its unchanged Commit ABI."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")
pytest.importorskip("tilelang.ascend")

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first  # noqa: E402

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_kda_recoverssm_npu import (  # noqa: E402
    assert_accuracy,
    reference,
)
from vllm_ascend.device.device_config import is_950  # noqa: E402
from vllm_ascend.ops.tilelang.kda_recoverssm import KDAParallelVerify  # noqa: E402
from vllm_ascend.ops.triton.kda.recoverssm import KDARecoverSSMCommitContext, kda_recoverssm_verify  # noqa: E402

pytestmark = [pytest.mark.skipif(not is_950(), reason="requires Ascend 950"), pytest.mark.skip_global_cleanup]


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize(
    "batch,heads,window,lower,ragged,packed,store_raw,strided,scale",
    [
        (6, 96, 4, -5.0, False, True, False, False, 1.0),
        (8, 96, 4, -5.0, True, True, False, True, 1.0),
        (1, 3, 4, None, False, False, True, False, 1e-18),
        (4, 12, 8, None, True, True, True, True, 1e-3),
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

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check A3 Ascend C RecoverSSM dispatch, replay records and page ownership."""

from functools import partial
from itertools import accumulate

import pytest
import torch

pytest.importorskip("torch_npu")

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first  # noqa: E402

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (  # noqa: E402
    check_accuracy,
    check_records,
    cpu_reference,
    model_inputs,
    npu_device,
    packed_layer,
    replay_commit,
)
from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitContext  # noqa: E402
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile  # noqa: E402
from vllm_ascend.ops.tilelang.gdn_recoverssm_adapter import gdn_recoverssm_verify  # noqa: E402

npu = pytest.fixture(npu_device, name="npu")


@pytest.mark.parametrize(
    "batch,hk,hv,window,graph_mode,state_dtype,align",
    [
        (8, 8, 32, 6, False, torch.float32, True),
        (51, 8, 32, 6, False, torch.float32, True),  # Multiple pipeline turns and a partial last wave.
        (8, 8, 32, 6, False, torch.bfloat16, True),
        (8, 8, 32, 7, False, torch.float32, True),
        (1, 1, 1, 8, False, torch.bfloat16, False),
        (8, 16, 64, 8, False, torch.float32, True),
        (8, 4, 16, 7, False, torch.bfloat16, True),
        (8, 2, 8, 4, False, torch.float32, False),
        (8, 1, 4, 2, False, torch.bfloat16, False),
        (8, 2, 2, 3, False, torch.float32, True),
        (8, 3, 9, 5, False, torch.bfloat16, True),
        (8, 2, 10, 8, False, torch.float32, False),
        (8, 8, 16, 6, False, torch.float32, True),
        (36, 8, 32, 6, True, torch.float32, True),  # 34 requests plus two graph padding rows.
        (65, 2, 16, 8, True, torch.bfloat16, False),
        (128, 1, 4, 8, False, torch.float32, True),
        (8, 2, 8, 9, False, torch.float32, True),  # Unsupported window.
    ],
)
def test_window_pages(npu, batch, hk, hv, window, graph_mode, state_dtype, align, record_property, monkeypatch):
    """Check strided QKV, mixed lengths, checkpoint ownership and dispatch."""
    pattern = [window, 3, 0, 1, 2, 4, 5, window, window, window]
    lengths = [min(pattern[i % len(pattern)], window) for i in range(batch)]
    if batch == 36:
        lengths = [window] * 34 + [0, 0]
    offsets = list(accumulate(lengths[:batch], initial=0))
    pages = list(range(1, batch + 1))
    if batch >= 8:
        pages[-2:] = [0, -1]
    if batch >= 16 and batch != 36:
        pages[2] = 0
    eligible = get_current_hardware_profile().supports(HardwareCapability.GDN_RECOVERSSM_ASCENDC) and 2 <= window <= 8
    native_verify = eligible and hasattr(torch.ops._C_ascend, "gdn_recoverssm_verify")
    native_commit = eligible and hasattr(torch.ops._C_ascend, "gdn_recoverssm_commit")
    native_calls = []
    workspaces = []

    def trace_native(name):
        op = getattr(torch.ops._C_ascend, name)

        def record(*args):
            native_calls.append(name)
            if name == "gdn_recoverssm_verify" and not graph_mode:
                workspaces.append(args[-1])
            return op(*args)

        monkeypatch.setattr(torch.ops._C_ascend, name, record)

    for name in ("gdn_recoverssm_verify", "gdn_recoverssm_commit"):
        if hasattr(torch.ops._C_ascend, name):
            trace_native(name)

    def index(items):
        return torch.tensor(items, device=npu, dtype=torch.int32)

    sources = index([[p] + [0] * (window - 1) for p in pages])[:, 0]
    counts = [min(offsets[i + 1] - offsets[i], (i % window) + 1) for i in range(batch)]
    counts[0] = window
    final = [j + 1 for j in range(batch)]
    boundary = [0] * batch
    prefixes = [1] * batch
    # Row zero keeps its old page as a boundary checkpoint. Row one needs no
    # additional write because final and boundary have the same page and length.
    final[0] = batch + 1
    boundary[0], prefixes[0] = pages[0], window - 1
    if batch >= 8:
        counts[4] = 2
        counts[5] = 0
        boundary[1], prefixes[1] = final[1], counts[1]
        boundary[4], prefixes[4] = batch + 2, 1
    if batch >= 16:
        final[7] = batch + 3
        boundary[7], prefixes[7] = batch + 4, 1
    if not align:
        boundary = [0] * batch
        final = pages.copy()
    # Drive the actual plan kernel. A crossing row has just its prefix
    # left in the first block, and an exact boundary ends on that block.
    block_size = 16
    computed = index([block_size - n if page else 0 for page, n in zip(boundary, prefixes)])
    blocks = index([[edge or dst, dst] for edge, dst in zip(boundary, final)])
    accepted = index(counts)
    starts = index(offsets)
    layers, backings, expected_states = [], [], []
    for layer_id in range(2):
        layer, raw = packed_layer(npu, batch + 5, hk, hv, 128, 128, window, state_dtype, is_conv_state_dim_first())
        _, state, replay = layer.kv_cache
        inputs = model_inputs(npu, offsets[-1], hk, hv, 128, 128)
        if layer_id == 1:
            # Dense split views and BF16 gate parameters exercise the other native layouts.
            logs, a, b, bias, q, k, v = inputs
            inputs = logs.bfloat16(), a, b, bias.bfloat16(), q.contiguous(), k.contiguous(), v.contiguous()
        expected, histories, records = cpu_reference(inputs, state, offsets, pages)
        previous = state.clone()
        # Make the caller-provided output token stride different from the V stride.
        buf = torch.full((1, offsets[-1], hv + 1, 128), -7.0, dtype=torch.bfloat16, device=npu)
        verify = partial(
            gdn_recoverssm_verify,
            *inputs,
            checkpoint_state=state,
            replay_cache=replay,
            query_start_loc=starts,
            state_indices=sources,
            spec_query_len=window,
            use_tilelang=False,
        )

        view = buf[:, :, :hv]
        out = verify(out=view)
        if native_verify:
            assert out is view
        if graph_mode:
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                verify(out=out)
            out.zero_()
            replay.fill_(float("nan"))
            graph.replay()
            torch.npu.synchronize()
        check_accuracy(out, expected, record_property, f"output_{layer_id}")
        check_records(replay, records, 128, record_property, f"records_{layer_id}")
        assert torch.equal(state, previous)
        assert (buf[:, :, hv].cpu() == -7).all()
        assert torch.isnan(replay[0].cpu()).all()
        for page in range(1, state.shape[0]):
            length = records[page].shape[1] if page in records else 0
            assert torch.isnan(replay[page, :, length:].cpu()).all()
        target = previous.cpu()
        for row, states in histories.items():
            if not counts[row]:
                continue
            if boundary[row]:
                target[boundary[row]] = states[prefixes[row]].float()
            target[final[row]] = states[counts[row]].float()
        expected_states.append(target)
        layers.append(layer)
        backings.append(raw)
        del expected, histories, records, previous, states
    context = GDNRecoverSSMCommitContext.create(layers, spec_query_len=window, max_num_reqs=batch)

    def launch():
        context.commit(
            accepted,
            sources,
            starts,
            block_table=blocks if align else None,
            num_computed_tokens=computed if align else None,
            mamba_block_size=block_size if align else None,
            commit_conv=False,
        )

    replay_commit(launch, backings, graph_mode)
    verify_calls = 4 if graph_mode else 2
    assert native_calls.count("gdn_recoverssm_verify") == (verify_calls if native_verify else 0)
    assert ("gdn_recoverssm_commit" in native_calls) == native_commit
    if native_verify and not graph_mode:
        assert workspaces[0] is workspaces[1]
    for layer_id, layer in enumerate(layers):
        state = layer.kv_cache[1]
        touched = {
            dst[i] for i in range(batch) for dst in (boundary, final) if counts[i] and pages[i] > 0 and dst[i] > 0
        }
        for page in range(state.shape[0]):
            target = expected_states[layer_id][page]
            if page in touched:
                check_accuracy(state[page], target, record_property, f"checkpoint_{layer_id}_{page}")
            else:
                assert torch.equal(state[page].cpu(), target)

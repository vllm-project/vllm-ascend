# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check A3 Ascend C RecoverSSM dispatch, replay records and page ownership."""

from itertools import accumulate

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (  # noqa: E402
    check_accuracy,
    check_records,
    cpu_reference,
    model_inputs,
    npu_device,
    packed_layer,
    replay_commit,
    verify,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile  # noqa: E402
from vllm_ascend.ops.triton.gdn import gdn_recoverssm_commit as commit_mod  # noqa: E402

npu = pytest.fixture(npu_device, name="npu")


@pytest.mark.parametrize(
    "batch,hk,hv,window,graph_mode,state_dtype",
    [
        (1, 8, 32, 6, False, torch.float32),
        (2, 8, 32, 6, False, torch.float32),
        (7, 8, 32, 6, False, torch.float32),
        (8, 8, 32, 6, True, torch.float32),
        (8, 8, 32, 4, False, torch.float32),  # Unsupported window.
        (8, 8, 16, 6, False, torch.float32),  # Different local head count.
        (22, 8, 32, 6, False, torch.float32),
        (32, 8, 32, 6, True, torch.float32),
        (36, 8, 32, 6, True, torch.float32),  # 34 requests plus two graph padding rows.
        (37, 8, 32, 6, True, torch.float32),
        (38, 8, 32, 6, True, torch.float32),
        (40, 8, 32, 6, True, torch.float32),
        (41, 8, 32, 6, False, torch.float32),
        (64, 8, 32, 6, True, torch.float32),
        (8, 8, 32, 6, False, torch.bfloat16),  # FP32-only native dispatch falls back.
    ],
)
def test_window_pages(npu, batch, hk, hv, window, graph_mode, state_dtype, record_property, monkeypatch):
    """Check strided QKV, mixed lengths, checkpoint ownership and dispatch."""
    lengths = [min(x, window) for x in [window, 3, 0, 1, 2, 4, 5, window, window, window] * 7]
    if batch == 36:
        lengths = [window] * 34 + [0, 0]
    offsets = list(accumulate(lengths[:batch], initial=0))
    pages = list(range(1, batch + 1))
    if batch >= 8:
        pages[-2:] = [0, -1]
    if batch >= 16 and batch != 36:
        pages[2] = 0
    eligible = get_current_hardware_profile().supports(HardwareCapability.GDN_RECOVERSSM_WINDOW6) and (
        hk,
        hv,
        window,
        state_dtype,
    ) == (8, 32, 6, torch.float32)
    native_calls = []

    def trace_native(name):
        op = getattr(torch.ops._C_ascend, name)

        def record(*args):
            native_calls.append(name)
            return op(*args)

        monkeypatch.setattr(torch.ops._C_ascend, name, record)

    for name in ("gdn_recoverssm_verify6", "gdn_recoverssm_commit6"):
        if hasattr(torch.ops._C_ascend, name):
            trace_native(name)

    def index(items):
        return torch.tensor(items, device=npu, dtype=torch.int32)

    sources = index([[p] + [0] * (window - 1) for p in pages])[:, 0]
    counts = [min(offsets[i + 1] - offsets[i], (i % window) + 1) for i in range(batch)]
    counts[0] = window
    if batch > 5:
        counts[5] = 0
    final = [j + 1 for j in range(batch)]
    boundary = [0] * batch
    prefixes = [1] * batch
    # Row zero keeps its old page as a boundary checkpoint. Row one needs no
    # additional write because final and boundary have the same page and length.
    final[0] = batch + 1
    boundary[0], prefixes[0] = pages[0], window - 1
    if batch > 1:
        boundary[1], prefixes[1] = final[1], counts[1]
    if batch > 4:
        boundary[4], prefixes[4] = batch + 2, 1
    if batch >= 16:
        final[7] = batch + 3
        boundary[7], prefixes[7] = batch + 4, 1
    plan = [index(x) for x in (counts, final, boundary, prefixes)]
    starts = index(offsets)
    layers, backings, expected_states = [], [], []
    for layer_id in range(2):
        layer, raw = packed_layer(npu, batch + 5, hk, hv, 128, 128, window, state_dtype, layer_id == 0)
        _, state, replay = layer.kv_cache
        inputs = model_inputs(npu, offsets[-1], hk, hv, 128, 128)
        expected, histories, records = cpu_reference(inputs, state, offsets, pages)
        previous = state.clone()
        # Make the caller-provided output token stride different from the V stride.
        buf = torch.full((1, offsets[-1], hv + 1, 128), -7.0, dtype=torch.bfloat16, device=npu)
        out = verify(inputs, layer, starts, sources, window, out=buf[:, :, :hv])
        if batch == 36:
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                verify(inputs, layer, starts, sources, window, out=out)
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
        layers.append((state, replay))
        backings.append(raw)
        del expected, histories, records, previous, states
    table = torch.tensor(
        [[[x.data_ptr() for x in group], [x.stride(0) for x in group]] for group in zip(*layers)],
        device=npu,
        dtype=torch.int64,
    )

    def launch():
        commit_mod.gdn_recoverssm_commit(*layers[0], table, sources, *plan, spec_query_len=window, align_mode=True)

    replay_commit(launch, backings, graph_mode)
    native_verify = eligible and hasattr(torch.ops._C_ascend, "gdn_recoverssm_verify6")
    native_commit = eligible and batch >= 2 and hasattr(torch.ops._C_ascend, "gdn_recoverssm_commit6")
    expected_calls = 4 if batch == 36 else 2
    assert native_calls.count("gdn_recoverssm_verify6") == (expected_calls if native_verify else 0)
    assert ("gdn_recoverssm_commit6" in native_calls) == native_commit
    for layer_id, (state, _) in enumerate(layers):
        touched = {
            dst[i] for i in range(batch) for dst in (boundary, final) if counts[i] and pages[i] > 0 and dst[i] > 0
        }
        for page in range(state.shape[0]):
            target = expected_states[layer_id][page]
            if page in touched:
                check_accuracy(state[page], target, record_property, f"checkpoint_{layer_id}_{page}")
            else:
                assert torch.equal(state[page].cpu(), target)

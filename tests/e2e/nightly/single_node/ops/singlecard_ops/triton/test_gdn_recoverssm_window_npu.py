# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare A3 projected Verify and serial-prefix Commit with recurrent Triton."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (  # noqa: E402
    check_accuracy,
    model_inputs,
    npu_device,
    packed_layer,
    replay_commit,
    trace_launches,
    verify,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile  # noqa: E402
from vllm_ascend.ops.triton.gdn import gdn_recoverssm_commit as commit_op  # noqa: E402
from vllm_ascend.ops.triton.gdn import gdn_recoverssm_verify as verify_op  # noqa: E402


@pytest.fixture
def device():
    npu = npu_device()
    if not get_current_hardware_profile().supports(HardwareCapability.GDN_RECOVERSSM_TRITON_WINDOW):
        pytest.skip("requires A3 window kernels")
    return npu


def disable_window(patch, module):
    patch.setattr(module, "get_current_hardware_profile", lambda: SimpleNamespace(supports=lambda cap: False))


@pytest.mark.parametrize("capture", [False, True])
def test_projected_window(device, monkeypatch, record_property, capture):
    layer, raw = packed_layer(device, 5, 16, 32, 128, 128, 8, torch.float32, True)
    _, state, records = layer.kv_cache
    # Mixed lengths, a negative padding page, and an empty row without a valid page.
    pages = torch.tensor([1, 0, -1, 0, 3, 0, 2, 0, 4, 0], device=device, dtype=torch.int32)[::2]
    starts = torch.tensor([0, 8, 10, 10, 13, 14], device=device, dtype=torch.int32)
    inputs = model_inputs(device, 14, 16, 32, 128, 128)
    out = torch.empty_like(inputs[-1], memory_format=torch.contiguous_format)
    records.fill_(42)
    saved = raw.clone()

    def run():
        verify(inputs, layer, starts, pages, 8, out=out)

    with monkeypatch.context() as patch:
        disable_window(patch, verify_op)
        run()
        expected = out.clone()
        expected_records = records.clone()
    raw.copy_(saved)
    out.fill_(float("nan"))
    launches = trace_launches(monkeypatch, verify_op, "_project", "_solve")
    replay_commit(run, [raw, out], capture)
    assert {name for name, *_ in launches} == {"_project", "_solve"}
    check_accuracy(out, expected, record_property, "projected_output")
    check_accuracy(records, expected_records, record_property, "projected_records")
    torch.testing.assert_close(
        records[expected_records == 42], expected_records[expected_records == 42], atol=0, rtol=0
    )
    records.fill_(42)
    torch.testing.assert_close(raw, saved, atol=0, rtol=0)


def test_projected_window_fallback(device, monkeypatch):
    layer, _ = packed_layer(device, 2, 16, 32, 128, 128, 8, torch.float32, True)
    inputs = model_inputs(device, 8, 16, 32, 128, 128)
    starts = torch.tensor([0, 8], device=device, dtype=torch.int32)
    pages = torch.tensor([1], device=device, dtype=torch.int32)
    launches = trace_launches(monkeypatch, verify_op, "_project", "_gdn_recoverssm_verify_kernel")
    verify(inputs, layer, starts, pages, 8, use_qk_l2norm_in_kernel=False)
    assert [name for name, *_ in launches] == ["_gdn_recoverssm_verify_kernel"]


@pytest.mark.parametrize("align", [False, True])
def test_serial_commit_mixed_pages(device, monkeypatch, align):
    # Share a plan across distinct layer base addresses and physical page pitches.
    layers = []
    backings = []
    for padding in (256, 512):
        layer, raw = packed_layer(device, 9, 16, 32, 128, 128, 8, torch.float32, True, padding=padding)
        state, replay = layer.kv_cache[1:]
        replay.copy_(torch.randn_like(replay) * 0.1)
        replay[..., -1].sigmoid_()
        layers.append((state, replay))
        backings.append(raw)
    table = torch.tensor(
        [[[t.data_ptr() for t in group], [t.stride(0) for t in group]] for group in zip(*layers)],
        device=device,
        dtype=torch.int64,
    )
    # Source aliases the boundary in row zero and the final page in row one.
    fields = [
        [1, 2, 3, 4, 5, 0],
        [8, 1, 0, 4, 7, 2],
        [6, 2, 3, 4, 7, 0],
        [1, 0, 0, 4, 8, 0],
        [3, 8, 0, 4, 4, 0],
    ]
    metadata = [torch.tensor(values, device=device, dtype=torch.int32) for values in fields]

    def run():
        commit_op.gdn_recoverssm_commit(*layers[0], table, *metadata, spec_query_len=8, align_mode=align)

    saved = [raw.clone() for raw in backings]
    with monkeypatch.context() as patch:
        disable_window(patch, commit_op)
        run()
        expected = [raw.clone() for raw in backings]
    for raw, original in zip(backings, saved):
        raw.copy_(original)
    launches = trace_launches(monkeypatch, commit_op, "_commit_gdn_state_kernel")
    replay_commit(run, backings, True)
    assert launches and all(kwargs["SERIAL_PREFIXES"] for _, _, kwargs in launches)
    for raw, reference in zip(backings, expected):
        torch.testing.assert_close(raw, reference, atol=0, rtol=0)

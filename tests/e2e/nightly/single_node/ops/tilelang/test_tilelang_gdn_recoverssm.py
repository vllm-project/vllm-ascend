# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify that the A5 backend uses request offsets inside padded capture buffers."""

import pytest
import torch

from vllm_ascend.device.device_config import is_950
from vllm_ascend.ops.tilelang import HAS_TILELANG

pytestmark = pytest.mark.skipif(
    not (HAS_TILELANG and is_950()),
    reason="requires TileLang on Ascend 950",
)


@pytest.mark.parametrize("window", [2, 3, 4])
@pytest.mark.parametrize("prefix", [0, 1])
@pytest.mark.parametrize("zero_output_padding", [False, True])
def test_verify_padded_requests(window, prefix, zero_output_padding):
    pytest.importorskip("torch_npu")
    pytest.importorskip("tilelang.ascend.language")
    from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (
        cpu_reference,
        model_inputs,
        npu_device,
    )
    from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import verify

    device = npu_device()

    # Includes a null-page row with a live span, plus prefix/trailing padding.
    offsets = [prefix, prefix + window - 1, prefix + window, prefix + window + 1]
    pages = [2, 0, 1]
    inputs = model_inputs(device, 3 * window, 4, 12, 128, 128)
    checkpoint = torch.randn((3, 12, 128, 128), device=device, dtype=torch.bfloat16) * 0.02
    original = checkpoint.clone()
    replay = torch.full((3, 12, window, 257), -7.0, device=device, dtype=torch.float32)
    expected_replay = replay.cpu().clone()
    output = torch.full_like(inputs[-1], 13.0, memory_format=torch.contiguous_format)
    expected, _, records = cpu_reference(inputs, checkpoint, offsets, pages)
    for page, record in records.items():
        expected_replay[page, :, : record.shape[1]] = record.float()

    verify(
        *inputs,
        checkpoint_state=checkpoint,
        replay_cache=replay,
        query_start_loc=torch.tensor(offsets, device=device, dtype=torch.int32),
        state_indices=torch.tensor(pages, device=device, dtype=torch.int32),
        spec_query_len=window,
        out=output,
        zero_output_padding=zero_output_padding,
    )
    active = offsets[-1]
    torch.testing.assert_close(
        output[:, prefix:active].cpu().float(), expected[:, prefix:active].float(), atol=8e-3, rtol=8e-3
    )
    assert (output[:, :prefix] == 13.0).all()
    assert (output[:, active:] == 13.0).all()
    default_output = verify(
        *inputs,
        checkpoint_state=checkpoint,
        replay_cache=replay,
        query_start_loc=torch.tensor(offsets, device=device, dtype=torch.int32),
        state_indices=torch.tensor(pages, device=device, dtype=torch.int32),
        spec_query_len=window,
        zero_output_padding=zero_output_padding,
    )
    torch.testing.assert_close(default_output[:, prefix:active], output[:, prefix:active], atol=0, rtol=0)
    assert torch.count_nonzero(default_output[:, :prefix]).item() == 0
    assert torch.count_nonzero(default_output[:, active:]).item() == 0
    assert torch.isfinite(default_output).all()
    torch.testing.assert_close(checkpoint, original, atol=0, rtol=0)
    torch.testing.assert_close(replay.cpu(), expected_replay, atol=2e-4, rtol=2e-4)


def test_gate_parameter_conversion_in_kernel():
    pytest.importorskip("torch_npu")
    pytest.importorskip("tilelang.ascend.language")
    from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (
        model_inputs,
        npu_device,
    )
    from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import verify

    device = npu_device()
    inputs = list(model_inputs(device, 8, 4, 12, 128, 128))
    inputs[0] = inputs[0].bfloat16()
    inputs[3] = inputs[3].bfloat16()
    checkpoint = torch.randn((3, 12, 128, 128), device=device, dtype=torch.bfloat16) * 0.02
    reference = [t.float() if i in (0, 3) else t for i, t in enumerate(inputs)]
    results = []
    for args in (reference, inputs):
        replay = torch.zeros((3, 12, 4, 257), device=device, dtype=torch.float32)
        out = verify(
            *args,
            checkpoint_state=checkpoint,
            replay_cache=replay,
            query_start_loc=torch.tensor([0, 4, 8], device=device, dtype=torch.int32),
            state_indices=torch.tensor([1, 2], device=device, dtype=torch.int32),
            spec_query_len=4,
        )
        results.append((out.cpu(), replay.cpu()))
    for actual, expected in zip(results[1], results[0]):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("window", [2, 3, 4])
def test_strided_qkv_and_tail_blocks(window):
    pytest.importorskip("torch_npu")
    pytest.importorskip("tilelang.ascend.language")
    from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (
        cpu_reference,
        npu_device,
    )
    from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import verify

    device = npu_device()
    torch.manual_seed(20261208)
    batch, hk, hv = 10, 8, 24
    lengths = [window, 2, window, 1, window - 1, window, 2]
    total_tokens = batch * window
    active_tokens = sum(lengths)
    packed_qkv = torch.randn((total_tokens, (2 * hk + hv) * 128), device=device, dtype=torch.bfloat16) * 0.05
    q_raw, k_raw, v_raw = packed_qkv.split((hk * 128, hk * 128, hv * 128), dim=-1)
    q = q_raw.view(1, total_tokens, hk, 128)
    k = k_raw.view(1, total_tokens, hk, 128)
    v = v_raw.view(1, total_tokens, hv, 128)
    al = torch.randn(hv, device=device, dtype=torch.float32) * 0.2
    a = torch.randn((1, total_tokens, hv), device=device, dtype=torch.bfloat16) * 0.2
    b = torch.randn((1, total_tokens, hv), device=device, dtype=torch.bfloat16) * 0.2
    bias = torch.randn(hv, device=device, dtype=torch.bfloat16) * 0.1
    checkpoint = torch.randn((batch + 1, hv, 128, 128), device=device, dtype=torch.bfloat16) * 0.02
    replay = torch.zeros((batch + 1, hv, window, 257), device=device, dtype=torch.float32)
    ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 0, 0, 0], device=device, dtype=torch.int32)
    prefix = [0]
    for ln in lengths:
        prefix.append(prefix[-1] + ln)
    while len(prefix) < batch + 1:
        prefix.append(active_tokens)
    offsets = torch.tensor(prefix, device=device, dtype=torch.int32)
    output = torch.zeros((1, total_tokens, hv, 128), device=device, dtype=torch.bfloat16)

    result = verify(
        al,
        a,
        b,
        bias,
        q,
        k,
        v,
        checkpoint_state=checkpoint,
        replay_cache=replay,
        query_start_loc=offsets,
        state_indices=ids,
        spec_query_len=window,
        out=output,
        cube_block_cap=28,
    )
    torch.npu.synchronize()
    assert result is output
    ref_inputs = (al, a, b, bias, q.contiguous(), k.contiguous(), v.contiguous())
    ref_out, _, ref_records = cpu_reference(ref_inputs, checkpoint, offsets.cpu().tolist(), ids.cpu().tolist())
    torch.testing.assert_close(
        output[:, :active_tokens].cpu().float(),
        ref_out[:, :active_tokens].float(),
        atol=8e-3,
        rtol=8e-3,
    )
    assert (output[:, active_tokens:] == 0).all()
    for page, expected in ref_records.items():
        torch.testing.assert_close(
            replay[page, :, : expected.shape[1]].cpu().float(),
            expected.float(),
            atol=2e-4,
            rtol=2e-4,
        )


@pytest.mark.parametrize("tokens", [0, 12])
def test_mega_gdn_v4_packed_conv_and_strided_norm(tokens):
    pytest.importorskip("torch_npu")
    from types import SimpleNamespace

    from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import npu_device
    from vllm_ascend.ops.triton.gdn.mega_gdn_v4 import norm_out, prepare

    device = npu_device()
    generator = torch.Generator().manual_seed(42)

    def sample(*shape):
        return (torch.randn(*shape, generator=generator) * 0.2).bfloat16()

    # A full row, empty row, null page, short row and trailing graph padding.
    offsets = [0, 4, 4, 5, 7, 7] if tokens else [0] * 6
    pages = [2, 3, 0, 1, 3]
    loc = torch.tensor(offsets, dtype=torch.int32, device=device)
    ids = torch.tensor(pages, dtype=torch.int32, device=device)
    proj, weights = sample(tokens, 12288), sample(4, 8192)
    # Include a guard row between pages. The entire backing storage is checked.
    history = sample(4, 7, 8192)
    cache = history.to(device)
    packed = proj.to(device)
    actual = prepare(packed, cache[:, :6], weights.to(device), loc, ids)
    expected = torch.zeros(tokens, 8192, dtype=torch.bfloat16)
    for page, start, end in zip(pages, offsets[:-1], offsets[1:]):
        if page == 0 or start == end:
            continue
        window = torch.cat([history[page, :3], proj[start:end, :8192]])
        for i in range(end - start):
            value = (window[i : i + 4].float() * weights.float()).sum(0)
            expected[start + i] = torch.nn.functional.silu(value).bfloat16()
        history[page, : end - start + 2] = window[1:]
    torch.testing.assert_close(cache.cpu(), history, atol=0, rtol=0)
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-4, rtol=8e-3)
    assert torch.count_nonzero(actual.cpu()[offsets[-1] :]) == 0
    with pytest.raises(ValueError, match="packed QKVZ"):
        prepare(packed[:, :-1], cache[:, :6], weights.to(device), loc, ids)

    x, scale = sample(tokens, 32, 128), sample(128)
    norm = SimpleNamespace(weight=scale.to(device), eps=1e-6, activation="silu")
    out = torch.full_like(x, float("nan"), device=device)
    z = packed[:, 8192:].unflatten(1, (32, 128))
    norm_out(x.to(device), z, norm, out, loc[-1:])
    rms = torch.sqrt(x.float().square().mean(-1, keepdim=True) + norm.eps)
    gate = torch.nn.functional.silu(proj[:, 8192:].float().reshape(tokens, 32, 128))
    reference = (x.float() / rms * scale.float() * gate).bfloat16()
    reference[offsets[-1] :] = 0
    torch.testing.assert_close(out.cpu(), reference, atol=1e-4, rtol=8e-3)
    assert torch.count_nonzero(out.cpu()[offsets[-1] :]) == 0

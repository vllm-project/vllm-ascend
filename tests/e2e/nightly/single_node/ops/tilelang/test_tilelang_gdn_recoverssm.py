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


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_verify_padded_requests(state_dtype):
    pytest.importorskip("torch_npu")
    pytest.importorskip("tilelang.ascend.language")
    from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (
        cpu_reference,
        model_inputs,
        npu_device,
    )
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import verify

    device = npu_device()
    if get_ascend_device_type() != AscendDeviceType.A5:
        pytest.skip("requires an A5 NPU")

    offsets = [0, 3, 3, 5]
    pages = [2, 0, 1]
    inputs = model_inputs(device, 12, 4, 12, 128, 128)
    checkpoint = torch.randn((3, 12, 128, 128), device=device, dtype=state_dtype) * 0.02
    original = checkpoint.clone()
    replay = torch.full((3, 12, 4, 257), -7.0, device=device, dtype=torch.float32)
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
        spec_query_len=4,
        out=output,
    )
    active = offsets[-1]
    torch.testing.assert_close(output[:, :active].cpu().float(), expected[:, :active].float(), atol=8e-3, rtol=8e-3)
    assert (output[:, active:] == 13.0).all()
    default_output = verify(
        *inputs,
        checkpoint_state=checkpoint,
        replay_cache=replay,
        query_start_loc=torch.tensor(offsets, device=device, dtype=torch.int32),
        state_indices=torch.tensor(pages, device=device, dtype=torch.int32),
        spec_query_len=4,
    )
    torch.testing.assert_close(default_output[:, :active], output[:, :active], atol=0, rtol=0)
    assert torch.count_nonzero(default_output[:, active:]).item() == 0
    assert torch.isfinite(default_output).all()
    torch.testing.assert_close(checkpoint, original, atol=0, rtol=0)
    torch.testing.assert_close(replay.cpu(), expected_replay, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32])
def test_gate_parameter_conversion_in_kernel(state_dtype):
    pytest.importorskip("torch_npu")
    pytest.importorskip("tilelang.ascend.language")
    from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (
        model_inputs,
        npu_device,
    )
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import verify

    device = npu_device()
    if get_ascend_device_type() != AscendDeviceType.A5:
        pytest.skip("requires an A5 NPU")
    inputs = list(model_inputs(device, 8, 4, 12, 128, 128))
    inputs[0] = inputs[0].bfloat16()
    inputs[3] = inputs[3].bfloat16()
    checkpoint = torch.randn((3, 12, 128, 128), device=device, dtype=state_dtype) * 0.02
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


def test_strided_qkv_and_non_divisible_56aiv_28aic_caps():
    pytest.importorskip("torch_npu")
    pytest.importorskip("tilelang.ascend.language")
    from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (
        cpu_reference,
        npu_device,
    )
    from vllm_ascend.device.device_config import get_ascend_device_type
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.ops.tilelang.gdn_recoverssm.verify import verify

    device = npu_device()
    if get_ascend_device_type() != AscendDeviceType.A5:
        pytest.skip("requires an A5 NPU")
    torch.manual_seed(20261208)
    batch, hk, hv, window = 10, 8, 24, 4
    lengths = [4, 2, 4, 1, 3, 4, 2]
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
        block_cap=56,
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

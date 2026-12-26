# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.glm5next.mtp import GLM_MTP_EH_NORM
from vllm_ascend.ops.triton.linearnorm.fused_eh_norm import fused_eh_norm

TOLERANCES = {
    torch.float16: (2e-3, 2e-2),
    torch.bfloat16: (2e-2, 5e-2),
    torch.float32: (1e-4, 1e-4),
}


def fused_eh_norm_ref(positions, embeds, previous_hidden, enorm_w, hnorm_w, eps):
    """CPU fp32 reference using PyTorch RMSNorm for each output half."""
    masked_embeds = torch.where(positions[:, None] == 0, 0.0, embeds.float())
    shape = (embeds.shape[-1],)
    e_norm = F.rms_norm(masked_embeds, shape, enorm_w.float(), eps)
    h_norm = F.rms_norm(previous_hidden.float(), shape, hnorm_w.float(), eps)
    return torch.cat((e_norm, h_norm), dim=-1).to(embeds.dtype)


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    ("positions_list", "hidden_size", "eps", "strided_rows"),
    [
        pytest.param([7], 4096, 1e-5, False, id="decode-False"),
        pytest.param([0, 1, 0, 9], 4096, 1e-5, False, id="mixed-start-positions-False"),
        pytest.param([0, 1, 0, 9], 4096, 1e-5, True, id="mixed-start-positions-True"),
        pytest.param(list(range(17)), 4096, 1e-5, False, id="prefill-False"),
        pytest.param(list(range(17)), 4096, 1e-5, True, id="prefill-True"),
        pytest.param([0, 2, 5], 513, 1e-6, False, id="masked-hidden-tail-False"),
        pytest.param([0, 2, 5], 513, 1e-6, True, id="masked-hidden-tail-True"),
    ],
)
@torch.inference_mode()
def test_fused_eh_norm_matches_reference(dtype, strided_rows, positions_list, hidden_size, eps):
    # 4096 and 1e-5 are the GLM text config defaults; 513 exercises tail masks.
    generator = torch.Generator().manual_seed(42)
    num_tokens = len(positions_list)
    positions = torch.tensor(positions_list, dtype=torch.int64)
    embeds = torch.randn(num_tokens, hidden_size, generator=generator).to(dtype)
    previous_hidden = torch.randn(num_tokens, hidden_size, generator=generator).to(dtype)
    enorm_w = torch.randn(hidden_size, generator=generator).to(dtype)
    hnorm_w = torch.randn(hidden_size, generator=generator).to(dtype)
    if num_tokens > 1:
        # Exercise epsilon on zero rows at a nonzero position as well.
        embeds[1].zero_()
        previous_hidden[1].zero_()

    def to_npu_rows(x, padding):
        backing = torch.full((num_tokens, hidden_size + padding), 19.0, dtype=dtype, device="npu")
        backing[:, :hidden_size].copy_(x)
        return backing[:, :hidden_size]

    # Different row strides detect accidental reuse of the embedding stride.
    embeds_npu = to_npu_rows(embeds, 16 if strided_rows else 0)
    previous_npu = to_npu_rows(previous_hidden, 32 if strided_rows else 0)
    actual = fused_eh_norm(positions.to("npu"), embeds_npu, previous_npu, enorm_w.to("npu"), hnorm_w.to("npu"), eps)
    expected = fused_eh_norm_ref(positions, embeds, previous_hidden, enorm_w, hnorm_w, eps)

    assert actual.shape == (num_tokens, 2 * hidden_size)
    assert actual.dtype == dtype
    assert actual.device == embeds_npu.device
    actual_cpu = actual.cpu()
    rtol, atol = TOLERANCES[dtype]
    torch.testing.assert_close(actual_cpu, expected, rtol=rtol, atol=atol)
    assert torch.count_nonzero(actual_cpu[positions == 0, :hidden_size]) == 0
    torch.testing.assert_close(embeds_npu.cpu(), embeds, rtol=0, atol=0)
    torch.testing.assert_close(previous_npu.cpu(), previous_hidden, rtol=0, atol=0)


@pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A2, reason="A2 dense MTP prefill")
@pytest.mark.parametrize("num_tokens", [4095, 4096, 4097])
@torch.inference_mode()
def test_dense_mtp_prefill(num_tokens):
    # Include a masked row in the last partial wave as well as the first.
    pos = torch.arange(num_tokens, dtype=torch.int64, device="npu")
    pos[-1] = 0
    embeds = torch.randn(num_tokens, 4096, dtype=torch.bfloat16, device="npu")
    previous = torch.randn_like(embeds)
    ew, hw = torch.randn_like(embeds[0]), torch.randn_like(embeds[0])
    eps = 1e-5
    actual = fused_eh_norm(pos, embeds, previous, ew, hw, eps, persistent_kernel=GLM_MTP_EH_NORM)
    baseline = fused_eh_norm(pos, embeds, previous, ew, hw, eps)
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    expected = fused_eh_norm_ref(pos.cpu(), embeds.cpu(), previous.cpu(), ew.cpu(), hw.cpu(), eps)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2**-6, atol=2**-6)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.hy_v4_flash.merge_paged_c8_partitions import merge_paged_c8_partitions

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("batch", [2, 3])
@torch.inference_mode()
def test_partition_merge_matches_stable_softmax(batch):
    count, heads, value_dim = batch * 6, 32, 512
    live_queries = (torch.arange(batch) < batch - 1).repeat_interleave(6).repeat(2)
    rng = torch.Generator().manual_seed(11)
    maximum = torch.randn(2, count, heads, generator=rng)
    sinks = torch.randn(heads, generator=rng)
    sinks[0] = -torch.inf
    context = torch.randn(2, count, heads, value_dim, generator=rng).bfloat16()
    sums = torch.ones_like(maximum)
    output = merge_paged_c8_partitions(
        context.flatten(0, 1).npu(),
        maximum.flatten(0, 1).npu(),
        sums.flatten(0, 1).npu(),
        live_queries.npu(),
        sinks.npu(),
    )
    sinks = torch.where(live_queries[:count, None], sinks, 0)
    logits = torch.cat((maximum.masked_fill(~live_queries.view(2, count, 1), -torch.inf), sinks[None]))
    reference = (logits.softmax(0)[:2, ..., None] * context.float()).sum(0).bfloat16()
    torch.testing.assert_close(output.cpu(), reference, atol=2**-6, rtol=2**-6)
    assert (output.cpu().float() - reference.float()).abs().max() <= 1


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_partition_merge_ignores_empty_statistics(dtype):
    context = torch.ones(4, 2, 512, dtype=dtype)
    maximum, sums = torch.zeros(4, 2), torch.ones(4, 2)
    context[0] = torch.nan
    maximum[0, 0], sums[0, 1] = -torch.inf, 0
    live = torch.tensor([True, True, False, False], device="npu")
    sinks = torch.tensor([-torch.inf, 0.0], device="npu")
    actual = merge_paged_c8_partitions(context.npu(), maximum.npu(), sums.npu(), live, sinks)
    expected = torch.tensor([[0.0, 0.0], [1.0, 0.5]], dtype=dtype).unsqueeze(-1).expand(-1, -1, 512)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

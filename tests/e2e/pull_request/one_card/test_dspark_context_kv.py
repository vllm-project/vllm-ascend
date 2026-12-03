# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Match the three DSpark SWA writes, including padding and pos 127/128."""

import pytest
import torch
import torch_npu

from vllm_ascend.utils import bootstrap_custom_op_env, enable_custom_op


@pytest.mark.parametrize("rows", [128, 256])
@torch.inference_mode()
def test_context_post_projection_packed_bytes(rows):
    bootstrap_custom_op_env()
    if not torch.npu.is_available() or "950" not in torch.npu.get_device_name():
        pytest.skip("requires the Ascend 950 mixed-quant SWA writer")
    if not enable_custom_op():
        pytest.skip("custom SWA writer unavailable")
    from vllm_ascend.models.deepseek_v41.mixed_quant_attention import write_attention_cache
    from vllm_ascend.ops.triton.dspark_context_kv import store_context_kv

    gen = torch.Generator().manual_seed(1181)

    def normal(*shape):
        return torch.randn(shape, generator=gen).bfloat16().npu()

    projected = normal(rows, 3, 512)
    projected[0].zero_()
    gains = [normal(512) for _ in range(3)]
    phases = [normal(rows, 32).float().repeat_interleave(2, -1).view(rows, 1, 1, 64) for _ in gains]
    cosines, sines = [t.cos() for t in phases], [t.sin() for t in phases]
    slots = []
    reference, actual = [], []
    for idx, gain in enumerate(gains):
        mapping = (torch.arange(rows, device="npu") + 127 + idx) % 384
        mapping[1::11] = -1
        slots.append(mapping)
        page = torch.full((3, 128, 1, 544), 23, device="npu", dtype=torch.uint8)
        reference.append(page)
        actual.append(page.clone())
        y, _ = torch_npu.npu_rms_norm(projected[:, idx], gain, epsilon=1e-6)
        tail = torch_npu.npu_rotary_mul(
            y[:, 448:].contiguous().view(rows, 1, 1, 64),
            cosines[idx].bfloat16(),
            sines[idx].bfloat16(),
            rotary_mode="interleave",
        )
        kv = torch.cat((y[:, :448], tail.view(rows, 64)), dim=-1)
        write_attention_cache(page, mapping, kv, kind="win")
    store_context_kv(projected, gains, cosines, sines, slots, actual, 1e-6)
    for candidate, expected in zip(actual, reference):
        assert torch.equal(candidate, expected)

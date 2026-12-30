# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import pytest
import torch

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.hisparse.c8 import pack_c8_components
from vllm_ascend.ops.triton.hy_v4_flash import write_c8_rows as write_c8_rows_ops

pytestmark = pytest.mark.skipif(get_ascend_device_type() != AscendDeviceType.A5, reason="Requires Ascend A5")


@pytest.mark.parametrize("tokens,axes", [(1, 1), (6, 3), (512, 1)])
@torch.inference_mode()
def test_prefill_c8_writer_normalizes_strided_positions_once(tokens, axes):
    latent = torch.ones(tokens, 512, dtype=torch.float8_e4m3fn)
    rope = torch.arange(tokens * 64).reshape(tokens, 64).bfloat16()
    scales = torch.full((tokens, 4), 0.5)
    keys = torch.arange(tokens * 128).reshape(tokens, 128).bfloat16()
    positions = torch.arange(axes * tokens * 2).reshape(axes, tokens * 2)[:, ::2]
    positions = positions[0] if axes == 1 else positions
    slots = torch.arange(1, tokens + 1)
    if tokens > 1:
        slots[-1] = -1
    expected = torch.zeros(tokens + 1, 1000, dtype=torch.uint8)
    payload = pack_c8_components(latent, rope, scales)
    write_c8_rows_ops.write_packed_cache_rows(expected, slots, payload, keys, positions)
    actual = torch.zeros_like(expected, device="npu")
    # Slice on device as well: singleton tensors can be contiguous with stride 2.
    mapped_positions = torch.arange(axes * tokens * 2, device="npu").reshape(axes, tokens * 2)[:, ::2]
    mapped_positions = mapped_positions[0] if axes == 1 else mapped_positions
    write_c8_rows_ops.write_prefill_c8_rows(
        actual, slots.to("npu"), latent.to("npu"), rope.to("npu"), scales.to("npu"), keys.to("npu"), mapped_positions
    )
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("tokens,axes", [(512, 1), (4096, 3)])
@torch.inference_mode()
def test_prefill_normalized_keys_and_cache_preserve_skipped_slots_across_writes(tokens, axes):
    generator = torch.Generator().manual_seed(1024)
    latent = (torch.randint(-8, 9, (tokens, 512), generator=generator).float() / 8).to(torch.float8_e4m3fn)
    rope = torch.randn(tokens, 64, generator=generator).bfloat16()
    scales = torch.full((tokens, 4), 0.5)
    keys = (torch.randint(-8, 9, (tokens, 128), generator=generator).float() / 8).bfloat16()
    gamma = torch.linspace(0.5, 1.5, 128)
    inverse = torch.linspace(0.25, 1.25, tokens)
    expected = torch.full((tokens + 4, 1000), 0x5A, dtype=torch.uint8)
    actual = expected.npu()
    latent_npu, rope_npu, scales_npu = latent.npu(), rope.npu(), scales.npu()
    for step, skip_every in enumerate((17, 19)):
        current_keys = keys if step == 0 else -keys
        positions = torch.arange(axes * tokens, dtype=torch.int64).reshape(axes, tokens) + 2**40 + step
        position_view = positions[0] if axes == 1 else positions
        slots = torch.arange(tokens) + 2
        slots[::skip_every] = -1
        normalized = ((current_keys.float() * inverse[:, None]) * gamma[None, :]).bfloat16()
        coords = positions.T.expand(-1, 3).contiguous()
        payload = torch.cat(
            (
                latent.view(torch.uint8),
                rope.view(torch.uint8),
                scales.view(torch.uint8),
                normalized.view(torch.uint8),
                coords.view(torch.uint8),
            ),
            dim=1,
        )
        payload = torch.nn.functional.pad(payload, (0, 1000 - payload.shape[-1]))
        live = slots >= 0
        expected[slots[live]] = payload[live]
        output_keys = write_c8_rows_ops.write_prefill_c8_rows(
            actual,
            slots.npu(),
            latent_npu,
            rope_npu,
            scales_npu,
            current_keys.npu(),
            position_view.npu(),
            index_norm=(gamma.npu(), inverse.npu()),
        )
        # Normalized keys include skipped slots; skipped cache rows must retain their prior contents.
        torch.testing.assert_close(output_keys.cpu(), normalized, rtol=0, atol=0)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)

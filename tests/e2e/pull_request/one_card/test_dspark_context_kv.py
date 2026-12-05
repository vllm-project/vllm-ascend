# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Match DSpark SWA writes across physical pages in the unified KV backing."""

from types import SimpleNamespace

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
    from vllm_ascend.models.deepseek_v41.mixed_quant_attention import MixedQuantPackedCacheOps, write_attention_cache
    from vllm_ascend.ops.triton.dspark_context_kv import try_store_context_kv

    # Includes a BF16 midpoint in row 129, layer 2, NoPE dim 362 at M256.
    gen = torch.Generator().manual_seed(1198)
    eps = 1e-20

    def normal(*shape):
        return torch.randn(shape, generator=gen).bfloat16().npu()

    projected = normal(rows, 3, 512)
    projected[0].zero_()
    gains = [normal(512) for _ in range(3)]
    phases = [normal(rows, 32).float().repeat_interleave(2, -1).view(rows, 1, 1, 64) for _ in gains]
    cosines, sines = [t.cos() for t in phases], [t.sin() for t in phases]
    slots, layers = [], []
    page_bytes = 128 * 544
    # M256 matches the EP8 service: three adjacent pitched banks with one slot map.
    # M128 exercises separate layer regions interleaved within one physical page.
    pitch = 131072 if rows == 256 else 3 * (page_bytes + 256)
    layer_stride = 3 * pitch if rows == 256 else page_bytes + 256
    reference = torch.full((3 * pitch + 2 * layer_stride + 512,), 23, device="npu", dtype=torch.uint8)
    actual = reference.clone()

    def pages(backing, layer):
        return backing.as_strided((3, 128, 1, 544), (pitch, 544, 544, 1), 256 + layer_stride * layer)

    for idx, gain in enumerate(gains):
        if rows == 256 and slots:
            mapping = slots[0]
        else:
            mapping = (torch.arange(rows, dtype=torch.int32, device="npu") + 127 + idx) % 384
            mapping[1::11] = -1
        slots.append(mapping)
        attn = SimpleNamespace(
            packed_cache_ops=MixedQuantPackedCacheOps,
            nope_head_dim=448,
            kv_norm=SimpleNamespace(weight=gain, variance_epsilon=eps),
            rotary_emb=SimpleNamespace(layername=idx),
            dsa_attn=SimpleNamespace(swa_cache_layer=SimpleNamespace(kv_cache=pages(actual, idx))),
        )
        layers.append(SimpleNamespace(self_attn=attn))
        y, _ = torch_npu.npu_rms_norm(projected[:, idx], gain, epsilon=eps)
        tail = torch_npu.npu_rotary_mul(
            y[:, 448:].contiguous().view(rows, 1, 1, 64),
            cosines[idx].bfloat16(),
            sines[idx].bfloat16(),
            rotary_mode="interleave",
        )
        kv = torch.cat((y[:, :448], tail.view(rows, 64)), dim=-1)
        write_attention_cache(pages(reference, idx), mapping, kv, kind="win")
    assert try_store_context_kv(projected, layers, (cosines, sines), slots)
    # Includes leading/trailing bytes, holes between layers and every untouched slot.
    assert torch.equal(actual, reference)
    if rows == 256:
        assert pages(actual, 2)[2, 0, 0, 362].item() == 217
    layers[1].self_attn.dsa_attn.swa_cache_layer.kv_cache = pages(actual, 0)
    assert not try_store_context_kv(projected, layers, (cosines, sines), slots)

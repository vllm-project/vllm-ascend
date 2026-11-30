# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark compact-cache integration with the unmodified categorical sampler."""

from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.ops.triton.sample.categorical_sample import categorical_sample
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


@pytest.mark.skipif(
    get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5),
    reason="Requires Ascend A2/A3/A5",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_dspark_compact_mapping_and_export(monkeypatch, dtype, with_bias):
    """Check real vocabulary sizes, slot reuse, greedy ties and all-masked rows."""
    init_device_properties_triton()
    device = torch.device("npu:0")
    batch, slots, steps, draft_vocab, target_vocab = 4, 6, 3, 32000, 248320
    generator = torch.Generator().manual_seed(41)
    mapping_cpu = torch.cat(
        [
            torch.zeros(1, dtype=torch.long),
            torch.randperm(target_vocab - 1, generator=generator)[: draft_vocab - 1].sort().values + 1,
        ]
    )
    mapping = mapping_cpu.to(device)
    spec = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    spec.draft_logits = SimpleNamespace(
        values=torch.full((slots, steps, target_vocab), -torch.inf, dtype=dtype, device=device)
    )
    spec._compact_draft_logits = torch.full((slots, steps, draft_vocab), -torch.inf, dtype=dtype, device=device)
    spec._d2t_scatter_index = mapping
    spec.draft_watermarker = None
    spec.temperature = torch.tensor([0.0, 0.7, 1.0, 0.0, 1.3, 0.0], device=device)
    spec.seeds = torch.arange(slots, device=device, dtype=torch.long) * 104729 + 17
    spec._step_cols = torch.arange(steps, dtype=torch.int32, device=device)
    spec.use_fp64_gumbel = False
    monkeypatch.setattr(spec, "_maybe_predict_acceptance", lambda *args: None)
    idx = torch.tensor([4, 0, 3, 1], dtype=torch.int32, device=device)
    pos = torch.arange(batch, dtype=torch.int32, device=device) + 100
    logits = torch.randn(batch, draft_vocab, generator=generator).to(device)
    logits[:, 0] = 10
    logits[:, 8200] = 10
    bias = torch.full_like(logits, 0.125) if with_bias else None
    reference_cache = torch.full_like(spec._compact_draft_logits, -torch.inf)
    for step in range(steps):
        if step == 1:
            logits[:, 0] = -torch.inf
        elif step == 2:
            logits.fill_(-torch.inf)
        sampled = spec._sample_logits(logits, idx, pos, step, bias=bias)
        reference = categorical_sample(
            logits.to(dtype),
            idx,
            spec.temperature,
            spec.seeds,
            pos - 1,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=reference_cache,
            logits_cache_col=spec._step_cols[step],
            bias=bias,
        )
        torch.testing.assert_close(sampled.cpu(), mapping_cpu[reference.cpu()], rtol=0, atol=0)
        torch.testing.assert_close(spec._compact_draft_logits.cpu(), reference_cache.cpu(), rtol=0, atol=0)
        if step == 2:
            assert sampled.cpu().tolist() == [0] * batch
        else:
            effective = logits.to(dtype)
            if bias is not None:
                effective = (effective.float() + bias).to(dtype)
            greedy = spec.temperature[idx.long()].cpu() == 0
            expected_ids = mapping_cpu[effective.cpu().argmax(-1)]
            torch.testing.assert_close(sampled.cpu()[greedy], expected_ids[greedy], rtol=0, atol=0)
        spec._export_compact_logits()
        dense = torch.full((slots, steps, target_vocab), -torch.inf, dtype=dtype)
        dense[:, :, mapping_cpu] = reference_cache.cpu()
        torch.testing.assert_close(spec.draft_logits.values.cpu(), dense, rtol=0, atol=0)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm_ascend.worker.v2.sample import top_p_sampler as module


@pytest.fixture
def sampler(monkeypatch):
    monkeypatch.setattr(module.envs, "VLLM_BATCH_INVARIANT", False)
    sampler = module.AscendTopPSampler.__new__(module.AscendTopPSampler)
    sampler.logits_processors = []
    sampler.thinking_budget_state = SimpleNamespace(enabled=False)
    sampler.sampling_states = SimpleNamespace(
        vocab_size=64,
        top_p=SimpleNamespace(np=np.array([0.8, 1.0, 0.9]), gpu=torch.tensor([0.8, 1.0, 0.9])),
        top_k=SimpleNamespace(np=np.array([64, 3, 64])),
        min_p=SimpleNamespace(np=np.zeros(3)),
        temperature=SimpleNamespace(gpu=torch.tensor([0.5, 1.0, 2.0])),
        any_greedy=lambda ids: False,
    )
    return sampler


@pytest.mark.parametrize("verify", [False, True])
def test_target_top_p_uses_request_slots_once(sampler, monkeypatch, verify):
    states = sampler.sampling_states
    slots = np.array([2, 0])
    mapping = torch.tensor([2, 2, 0]) if verify else torch.tensor([2, 0])
    logits = torch.randn(len(mapping), 64, dtype=torch.bfloat16)
    output = logits.float()
    kernel = Mock(return_value=output)
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.tilelang.target_top_p", SimpleNamespace(fused_target_logits=kernel)
    )
    args = (logits, mapping, torch.tensor(slots), slots, None, None, None, None)
    if verify:
        assert sampler.apply_sampling_params(*args) is output
    else:
        draw = Mock(return_value=(None, output))
        monkeypatch.setattr(sampler, "_sample_random", draw)
        assert sampler.sample(*args)[1] is output
        assert draw.call_args.args[0] is output
        assert draw.call_args.kwargs["top_p"] is None
        assert draw.call_args.kwargs["top_k"] is None
    kernel.assert_called_once_with(logits, states.temperature.gpu, states.top_p.gpu, mapping)


@pytest.mark.parametrize(
    "case", ["top_k", "min_p", "greedy", "custom", "bias", "budget", "fp16", "unaligned", "no_filter"]
)
def test_target_top_p_falls_back_for_whole_batch(sampler, monkeypatch, case):
    states = sampler.sampling_states
    if case == "top_k":
        states.top_k.np[0] = 8
    elif case == "min_p":
        states.min_p.np[0] = 0.1
    elif case == "greedy":
        states.any_greedy = lambda ids: True
    elif case == "custom":
        sampler.logits_processors = [object()]
    elif case == "bias":
        bias = module.LogitBiasState.__new__(module.LogitBiasState)
        bias.use_logit_bias = np.array([False, False, True])
        sampler.logits_processors = [bias]
    elif case == "budget":
        sampler.thinking_budget_state = SimpleNamespace(enabled=True, use_thinking_budget=np.array([1, 0, 0]))
    elif case == "no_filter":
        states.top_p.np[:] = 1.0
    logits = torch.zeros(2, 63 if case == "unaligned" else 64, dtype=torch.float16 if case == "fp16" else torch.float32)
    slots = np.array([2, 0])
    args = (logits, torch.tensor(slots), torch.tensor(slots), slots, None, None, None, None)
    for name in ("sample", "apply_sampling_params"):
        original = Mock()
        monkeypatch.setattr(module.Sampler, name, original)
        assert getattr(sampler, name)(*args) is original.return_value
        original.assert_called_once()

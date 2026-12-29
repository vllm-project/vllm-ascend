# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU inputs for draft speculator tests that do not load a model."""

from types import SimpleNamespace

import torch
from vllm.config import ParallelConfig


def draft_config(monkeypatch, *, steps=3):
    monkeypatch.setattr("vllm.model_executor.model_loader.utils.get_model_cls", lambda _: torch.nn.Module)
    return SimpleNamespace(
        speculative_config=SimpleNamespace(
            method="mtp",
            num_speculative_tokens=steps,
            draft_model_config=SimpleNamespace(get_hidden_size=lambda: 8, get_vocab_size=lambda: 32),
            draft_decode_context_parallel_size=1,
            use_local_argmax_reduction=False,
            enable_adaptive_verification=False,
            draft_sample_method="greedy",
            draft_early_exit=False,
            enforce_eager=False,
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=16),
        model_config=SimpleNamespace(max_model_len=64, dtype=torch.float32, use_fp64_gumbel=False),
        parallel_config=ParallelConfig(),
    )

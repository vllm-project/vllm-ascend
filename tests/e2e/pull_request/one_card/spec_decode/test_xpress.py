# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

import pytest
from huggingface_hub import constants, snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from vllm.config import CompilationConfig

from tests.e2e.pull_request.utils import SPEC_DECODE_PROMPTS, _run_speculative_decoding


def test_xpress_acceptance(monkeypatch):
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    draft_id = "UIUC-SSAIL/Qwen3-8B-XPress-b16"
    revision = "278146509737924005a8e15d64787a32b27bb7ad"
    files = ["config.json", "model.safetensors"]
    try:
        draft = snapshot_download(draft_id, revision=revision, allow_patterns=files)
    except LocalEntryNotFoundError:
        if not constants.HF_HUB_OFFLINE:
            raise
        pytest.fail(
            f"Missing XPress draft snapshot {draft_id}@{revision} with HF_HUB_OFFLINE=1. "
            f"Pre-cache it in {constants.HF_HUB_CACHE} on the A3 runner."
        )

    # Offline snapshot_download can return a partially populated snapshot directory.
    for name in files:
        if not (Path(draft) / name).is_file():
            pytest.fail(f"Missing {name} in {draft_id}@{revision}. Re-cache the snapshot in {draft}.")

    # A3 baseline: 2,005 drafts and 5,800 accepted tokens over the shared 40 prompts.
    num_speculative_tokens = 8
    _run_speculative_decoding(
        model_name="Qwen/Qwen3-8B",
        speculative_config={
            "method": "dflash",
            "model": draft,
            "num_speculative_tokens": num_speculative_tokens,
            "draft_sample_method": "greedy",
        },
        expected_acceptance_length=3.89,
        runner_kwargs={
            "max_model_len": 4096,
            "tensor_parallel_size": 1,
            "distributed_executor_backend": "mp",
            "gpu_memory_utilization": 0.8,
            "compilation_config": CompilationConfig(
                cudagraph_mode="FULL_DECODE_ONLY",
                cudagraph_capture_sizes=[len(SPEC_DECODE_PROMPTS) * (num_speculative_tokens + 1)],
            ),
            "enable_prefix_caching": False,
        },
        example_prompts=SPEC_DECODE_PROMPTS,
        max_tokens=256,
        is_moe=False,
        enable_thinking=False,
    )

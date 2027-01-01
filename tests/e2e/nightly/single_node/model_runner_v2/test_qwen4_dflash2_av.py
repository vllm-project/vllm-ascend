# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A3 TP2 validation with the Qwen4 W4A8C8 and DFlash2 checkpoints."""

import pytest
import torch
from vllm import SamplingParams
from vllm.config import CompilationConfig

from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

TARGET = "Eco-Tech/Qwen4-35B-A3B-w4a8c8"


@pytest.mark.e2e_model(TARGET)
@pytest.mark.parametrize("k", [3, 7])
def test_pp1_dflash2_av(monkeypatch, k):
    from tests.e2e.conftest import VllmRunner

    if get_ascend_device_type() != AscendDeviceType.A3 or torch.npu.device_count() < 2:
        pytest.skip("requires two A3 devices")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    prompts = ["Count from 1 to 100:", "def gcd(a, b):", "Explain gravity.", "One two three. " * 220]
    params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True)

    for adaptive in (False, True):
        with VllmRunner(
            TARGET,
            disable_log_stats=False,
            hf_overrides={"aux_hidden_state": "hc_mix"},
            quantization="ascend",
            dtype="bfloat16",
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            enable_expert_parallel=True,
            block_size=2048,
            max_model_len=4096,
            max_num_seqs=4,
            max_num_batched_tokens=512,
            enable_prefix_caching=False,
            engram_config={"cpu_offload": True, "dp_shared_memory": False},
            speculative_config={
                "method": "dflash",
                "model": "RadixArk/Qwen4-35B-A3B-Dflash2",
                "num_speculative_tokens": k,
                "enable_adaptive_verification": adaptive,
                "use_local_argmax_reduction": False,
            },
            compilation_config=CompilationConfig(cudagraph_mode="FULL_DECODE_ONLY"),
            additional_config={
                "enable_shared_expert_dp": True,
                "multistream_overlap_shared_expert": True,
                "enable_fused_mc2": 0,
                "ascend_compilation_config": {"enable_static_kernel": False, "enable_super_kernel": False},
            },
        ) as runner:
            outputs = runner.model.generate(prompts, params, use_tqdm=False)
            tokens = [list(out.outputs[0].token_ids) for out in outputs]
            assert len(tokens) == len(prompts) and all(len(ids) == 64 for ids in tokens)
            metrics = runner.get_metrics()
            drafted = metrics["vllm:spec_decode_num_draft_tokens"]
            verified = metrics["vllm:spec_decode_num_verified_tokens"]
            accepted = metrics["vllm:spec_decode_num_accepted_tokens"]
            assert 0 < accepted <= verified <= drafted
            if not adaptive:
                expected = tokens
            else:
                assert tokens == expected


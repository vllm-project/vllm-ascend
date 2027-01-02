# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check online INT8 weight loading, layer exclusion and decoding on Ascend."""

import math
from typing import Any

import pytest
import torch
from vllm import SamplingParams


class OnlineQuantizationWorker:
    """Inspect a selected and an ignored projection without serializing a callable."""

    model_runner: Any

    def online_projection_state(self):
        attn = self.model_runner.get_model().model.layers[0].self_attn
        proj = attn.qkv_proj
        return (
            type(proj.quant_method).__name__,
            str(proj.weight.dtype),
            str(proj.weight_scale.dtype),
            list(proj.weight_scale.shape),
            proj.output_size_per_partition,
            str(attn.o_proj.weight.dtype),
        )


@pytest.mark.parametrize(
    ("linear_spec", "expected_method"),
    [
        ("int8_per_channel_static", "AscendInt8PerChannelOnlineLinearMethod"),
        ({"weight": "int8_per_channel_static", "activation": None}, "AscendOnlineW8A16LinearMethod"),
    ],
    ids=["w8a8", "w8a16"],
)
def test_online_int8_from_bf16(linear_spec, expected_method):
    # Keep the test harness and its platform hooks out of spawned workers.
    from tests.e2e.conftest import VllmRunner

    with VllmRunner(
        "Qwen/Qwen3-0.6B",
        dtype="bfloat16",
        max_model_len=256,
        enforce_eager=True,
        worker_extension_cls=f"{__name__}.OnlineQuantizationWorker",
        quantization="online",
        quantization_config={"linear": linear_spec, "ignore": ["*.self_attn.o_proj"]},
    ) as runner:
        [state] = runner.model.collective_rpc("online_projection_state")
        method, dtype, scale_dtype, scales, n, skipped_dtype = state
        assert method == expected_method
        assert dtype == str(torch.int8)
        assert scale_dtype == str(torch.bfloat16)
        assert scales == [n]
        assert skipped_dtype == str(torch.bfloat16)

        params = SamplingParams(temperature=0, max_tokens=4, ignore_eos=True, logprobs=1)
        request = runner.model.generate(["The capital of France is"], params)[0]
        output = request.outputs[0]
        assert len(output.token_ids) == 4
        assert output.logprobs is not None
        for token, candidates in zip(output.token_ids, output.logprobs, strict=True):
            assert math.isfinite(candidates[token].logprob)

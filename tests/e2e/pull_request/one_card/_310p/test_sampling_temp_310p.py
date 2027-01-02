# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# 310P e2e smoke for temperature / top-k / top-p post-process (default MRV2).
# Style mirrors ``tests/e2e/pull_request/one_card/test_sampler.py``
# (single generate with SamplingParams; no distributional asserts).

from __future__ import annotations

import math
import os

from vllm import SamplingParams

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

# CI uses hub id; local verify can override (e.g. /home/weights/Qwen3-0.6B).
QWEN3_06B_MODEL = os.environ.get("QWEN3_06B_MODEL", "Qwen/Qwen3-0.6B")


@wait_until_npu_memory_free(0.7)
def test_qwen3_310p_topk() -> None:
    """310P sampling smoke (default MRV2).

    Upstream ``test_qwen3_topk`` uses ``temperature=0.0, top_k=50, top_p=0.9``
    (vLLM clears top_k/top_p when temperature==0). Here temperature>0 so
    Ascend310PSampler's temperature / top-k / top-p path is exercised under
    ACLGraph.
    """
    example_prompts = ["Hello, my name is"]
    sampling_params = SamplingParams(max_tokens=5, temperature=0.8, top_k=50, top_p=0.9)
    with VllmRunner(
        QWEN3_06B_MODEL,
        tensor_parallel_size=1,
        enforce_eager=False,
        dtype="float16",
        max_model_len=2048,
        max_num_seqs=8,
        gpu_memory_utilization=0.8,
        enable_prefix_caching=True,
        additional_config={"ascend_compilation_config": {"fuse_norm_quant": False, "enable_npugraph_ex": False}},
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 8],
        },
    ) as vllm_model:
        vllm_model.generate(example_prompts, sampling_params)

        # Exercise mixed explicit-ID and ordinary top-k requests on the same 310P runner.
        outputs = vllm_model.model.generate(
            ["The capital of France is", "The capital of Japan is"],
            sampling_params=[
                SamplingParams(temperature=0, max_tokens=3, logprob_token_ids=[42, 17]),
                SamplingParams(temperature=0, max_tokens=3, logprobs=1),
            ],
        )
        custom, ordinary = (request.outputs[0] for request in outputs)
        assert custom.logprobs and len(custom.logprobs) == len(custom.token_ids)
        for token, row in zip(custom.token_ids, custom.logprobs):
            assert set(row) == {token, 42, 17}
            assert all(math.isfinite(row[i].logprob) for i in (42, 17))
        assert ordinary.logprobs and len(ordinary.logprobs) == len(ordinary.token_ids)
        for token, row in zip(ordinary.token_ids, ordinary.logprobs):
            assert token in row and len(row) <= 2

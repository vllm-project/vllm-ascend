# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.


import pytest
from vllm import SamplingParams
from vllm.v1.metrics.reader import Counter, Vector

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.one_card.model_runner_v2.utils import calculate_acceptance_per_pos

MODEL = "Qwen/Qwen3-8B"
DRAFT_MODEL = "Qwen/Qwen3-0.6B"
MIN_ACCEPTED_DRAFT_TOKENS_PER_ROUND = 0.1


@pytest.mark.e2e_model(MODEL)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen3_plain_draft_model_spec_decoding() -> None:
    """Smoke-test plain draft-model speculative decoding on ModelRunner V2."""
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]
    num_speculative_tokens = 3
    sampling_params = SamplingParams(max_tokens=32, temperature=0.0)

    with VllmRunner(
        MODEL,
        max_model_len=1024,
        max_num_seqs=len(prompts),
        enforce_eager=True,
        async_scheduling=True,
        disable_log_stats=False,
        enable_prefix_caching=False,
        speculative_config={
            "method": "draft_model",
            "model": DRAFT_MODEL,
            "num_speculative_tokens": num_speculative_tokens,
        },
    ) as runner:
        outputs = runner.model.generate(prompts, sampling_params)
        assert len(outputs) == len(prompts)
        assert all(output.outputs[0].token_ids for output in outputs)
        metrics = runner.model.get_metrics()

    acceptance_per_pos = calculate_acceptance_per_pos(
        metrics,
        num_speculative_tokens,
        Counter,
        Vector,
    )

    golden = [0.82, 0.64, 0.42]
    assert len(acceptance_per_pos) == len(golden)
    match = all(abs(a - b) < 0.1 for a, b in zip(acceptance_per_pos, golden))
    assert match, f"acceptance_per_pos {acceptance_per_pos} does not match golden {golden}"

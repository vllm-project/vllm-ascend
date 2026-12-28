#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#

from pathlib import Path
from typing import Any

from vllm.config import CompilationConfig

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free
from tests.e2e.pull_request.utils import PROMPTS_SHORT, golden_reference


@wait_until_npu_memory_free()
def test_dense_w8a8_eagle3_full_graph(tmp_path: Path):
    """Verify dense W8A8 inference with Eagle-3 speculative decoding."""
    model = "vllm-ascend/Qwen3-8B-W8A8"
    max_tokens = 64
    common: dict[str, Any] = dict(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        disable_log_stats=False,
        max_model_len=4096,
        max_num_seqs=len(PROMPTS_SHORT),
        seed=1024,
        async_scheduling=False,
        quantization="ascend",
    )
    with VllmRunner(
        model,
        **common,
        speculative_config={
            "method": "eagle3",
            "model": "RedHatAI/Qwen3-8B-speculator.eagle3",
            "num_speculative_tokens": 2,
            "draft_tensor_parallel_size": 1,
            "max_model_len": 128,
        },
        compilation_config=CompilationConfig(cudagraph_mode="FULL", cudagraph_capture_sizes=[5, 12]),
    ) as runner:
        spec_outputs = runner.generate_greedy(PROMPTS_SHORT, max_tokens)
    assert len(spec_outputs) == len(PROMPTS_SHORT)

    reference_config: dict[str, Any] = dict(
        cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[len(PROMPTS_SHORT)]
    )
    inputs = dict(
        model=model, prompts=PROMPTS_SHORT, max_tokens=max_tokens, runner=common, compilation=reference_config
    )

    def generate():
        with VllmRunner(model, compilation_config=CompilationConfig(**reference_config), **common) as runner:
            return runner.generate_greedy(PROMPTS_SHORT, max_tokens)

    with golden_reference("qwen3_8b_w8a8_eagle3", tmp_path, inputs, generate) as ref_outputs:
        assert len(ref_outputs) == len(PROMPTS_SHORT)
        matches = 0
        for (ref_ids, ref_text), (spec_ids, spec_text) in zip(ref_outputs, spec_outputs):
            assert ref_ids and spec_ids
            if ref_ids == spec_ids[: len(ref_ids)]:
                matches += 1
            else:
                print(f"ref_output: {ref_text}\nspec_output: {spec_text}")
        assert matches > int(0.66 * len(ref_outputs))

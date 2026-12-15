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
#

from pathlib import Path

import pytest
from vllm import SamplingParams
from vllm.config.compilation import CompilationMode, CUDAGraphMode

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

MODELS = ["Qwen/Qwen3-0.6B"]


def _captured_full_graph_sizes(worker) -> list[int]:
    manager = worker.model_runner.cudagraph_manager
    assert not manager.use_breakable_cg
    return sorted({desc.num_tokens for desc in manager.graphs if desc.cg_mode == CUDAGraphMode.FULL})


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("max_tokens", [32])
@pytest.mark.parametrize("enforce_eager", [True])
def test_qwen3_dense_eager_mode(
    model: str,
    max_tokens: int,
    enforce_eager: bool,
) -> None:
    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]

    sampling_params = SamplingParams(
        max_tokens=max_tokens,
        temperature=0.5,
        top_p=0.95,
        top_k=10,
        repetition_penalty=1.03,
        logprobs=2,
        prompt_logprobs=2,
        logit_bias={0: -1.0, 1: 0.5},
        min_p=0.01,
        bad_words=["the", " the"],
    )
    with VllmRunner(
        model,
        max_model_len=1024,
        enforce_eager=enforce_eager,
        async_scheduling=True,
    ) as runner:
        runner.generate(prompts, sampling_params)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("max_tokens", [32])
@pytest.mark.parametrize("enforce_eager", [False])
@pytest.mark.parametrize(
    ("compilation_config", "enable_static_kernel"),
    [
        pytest.param({}, False, id="default_full_and_piecewise"),
        pytest.param(
            {"cudagraph_capture_sizes": [1, 4, 32]},
            True,
            id="static_kernel_full_and_piecewise",
        ),
        pytest.param(
            {
                "mode": CompilationMode.NONE,
                "cudagraph_mode": CUDAGraphMode.FULL_DECODE_ONLY,
                "cudagraph_capture_sizes": [1, 4, 32],
            },
            True,
            id="static_kernel_full_decode_only_no_fx",
        ),
    ],
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_qwen3_dense_graph_mode(
    model: str,
    max_tokens: int,
    enforce_eager: bool,
    compilation_config: dict,
    enable_static_kernel: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    additional_config = {}
    if enable_static_kernel:
        monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")
        monkeypatch.chdir(tmp_path)
        additional_config = {
            "ascend_compilation_config": {
                "enable_npugraph_ex": False,
                "enable_static_kernel": True,
                "enable_super_kernel": True,
            }
        }

    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is",
    ]

    sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0.0)
    with VllmRunner(
        model,
        max_model_len=1024,
        enforce_eager=enforce_eager,
        compilation_config=compilation_config,
        additional_config=additional_config,
    ) as runner:
        if enable_static_kernel:
            config = runner.model.llm_engine.vllm_config
            assert config.compilation_config.mode == CompilationMode.NONE
            assert config.additional_config["ascend_compilation_config"]["enable_npugraph_ex"] is False
            if "cudagraph_mode" in compilation_config:
                assert config.compilation_config.cudagraph_mode == CUDAGraphMode.FULL_DECODE_ONLY
                assert runner.model.collective_rpc(_captured_full_graph_sizes) == [[1, 4, 32]]
        outputs = runner.model.generate(prompts, sampling_params)

    assert len(outputs) == len(prompts)
    if enable_static_kernel:
        assert list((tmp_path / "static_kernel_compile_outputs").glob("*/*.run")), "No static kernels were compiled"

    expected_outputs = [
        " Lina. I'm a 22-year-old student from China.",
        " the same as the president of the United Nations. This is because the president",
        " Paris. The capital of France is also the capital of the Republic of France",
        " not just about the technology itself but also about the human aspect-how we",
    ]

    matches = 0
    misses = 0
    for output, expected_output in zip(outputs, expected_outputs):
        if output.outputs[0].text[:10] == expected_output[:10]:
            matches += 1
        else:
            misses += 1
            print(f"output: {output.outputs[0].text}")
            print(f"expected_output: {expected_output}")

    assert misses == 0

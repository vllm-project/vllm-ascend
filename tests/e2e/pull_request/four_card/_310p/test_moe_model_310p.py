#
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

import torch_npu

from tests.e2e.conftest import VllmRunner
from vllm_ascend._310p.worker_310p import NPUWorker310


class DeterministicWorker310(NPUWorker310):
    def init_device(self):
        # Configure each spawned TP worker before weight loading.
        torch_npu.npu.set_deterministic_level(2)
        super().init_device()


def test_qwen3_5_moe_tp4_fp16(monkeypatch):
    example_prompts = [
        "Hello, my name is",
    ]
    max_tokens = 5
    with VllmRunner(
        "Qwen/Qwen3.5-35B-A3B",
        tensor_parallel_size=4,
        worker_cls="tests.e2e.pull_request.four_card._310p.test_moe_model_310p.DeterministicWorker310",
        enforce_eager=True,
        dtype="float16",
        additional_config={"multistream_overlap_shared_expert": True},
        max_model_len=16384,
        max_num_batched_tokens=2048,
        max_num_seqs=256,
    ) as vllm_model:
        vllm_model.generate_greedy(example_prompts, max_tokens)

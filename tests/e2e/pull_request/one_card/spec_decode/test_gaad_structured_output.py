#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
"""Grammar-as-a-Drafter (additional_config["gaad"]) with MTP and JSON outputs.

The draft rows are 6 wide and the MTP drafter fills 2 slots; grammar-forced
tokens fill the rest. Lossless mode must equal non-speculative greedy decoding;
fast mode must still produce outputs that satisfy the schema.
"""

from __future__ import annotations

import json
import os
from typing import Any

import huggingface_hub
import pytest
from huggingface_hub import snapshot_download as hf_snapshot_download
from vllm import SamplingParams
from vllm.sampling_params import StructuredOutputsParams

from tests.e2e.conftest import VllmRunner, wait_until_npu_memory_free

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

MODEL = "Qwen/Qwen3.5-0.8B"
NUM_SPECULATIVE_TOKENS = 6
NUM_DRAFT_TOKENS = 2
CHARACTER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "skills": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "city": {"type": "string"},
    },
    "required": ["name", "age", "skills", "city"],
    "additionalProperties": False,
}
PROMPTS = [
    "Describe a fictional software engineer as JSON.",
    "Describe a fictional chef as JSON.",
    "Describe a fictional pilot as JSON.",
    "Describe a fictional teacher as JSON.",
]


def _generate(model_path: str, speculative: bool, gaad: dict | None = None) -> list[list[int]]:
    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=128,
        structured_outputs=StructuredOutputsParams(json=CHARACTER_SCHEMA),
    )
    with VllmRunner(
        model_path,
        dtype="bfloat16",
        max_model_len=1024,
        # One request at a time keeps every decode step a uniform batch.
        max_num_seqs=1,
        async_scheduling=False,
        structured_outputs_config={"backend": "xgrammar"},
        speculative_config=(
            {"method": "mtp", "num_speculative_tokens": NUM_SPECULATIVE_TOKENS} if speculative else None
        ),
        **({} if gaad is None else {"additional_config": {"gaad": gaad}}),
        compilation_config={
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, NUM_SPECULATIVE_TOKENS + 1],
        },
    ) as runner:
        outputs = runner.model.generate(PROMPTS, sampling_params)

    for output in outputs:
        parsed = json.loads(output.outputs[0].text)
        assert set(parsed) == set(CHARACTER_SCHEMA["required"])
    return [list(output.outputs[0].token_ids) for output in outputs]


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="mamba_ssm",
    feature="mtp,guided_decoding",
    parallel="TP",
    deploy="pd_mix",
    quantization="BF16",
    hardware="A2",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free()
def test_gaad_mtp_structured_output():
    model_path = hf_snapshot_download(
        MODEL,
        local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
    )
    reference = _generate(model_path, speculative=False)
    lossless = _generate(model_path, speculative=True, gaad={"draft_tokens": NUM_DRAFT_TOKENS, "mode": "lossless"})
    assert lossless == reference
    # Fast mode keeps the grammar's tokenization of forced text, so its token
    # ids may differ; _generate already checked every output against the schema.
    _generate(model_path, speculative=True, gaad={"draft_tokens": NUM_DRAFT_TOKENS})

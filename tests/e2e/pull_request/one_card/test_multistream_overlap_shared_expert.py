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
"""
Compare eager outputs of vLLM with multistream_overlap_shared_expert
enabled and disabled.

Run `pytest tests/e2e/pull_request/one_card/test_multistream_overlap_shared_expert.py`.
"""

from pathlib import Path
from typing import Any

import pytest

from tests.e2e.conftest import VllmRunner
from tests.e2e.pull_request.utils import PROMPTS_SHORT, check_greedy_against_reference

MODELS = [
    "vllm-ascend/DeepSeek-V2-Lite-W8A8",
]


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("max_tokens", [32])
def test_models_with_multistream_overlap_shared_expert(
    model: str,
    max_tokens: int,
    tmp_path: Path,
) -> None:
    common: dict[str, Any] = dict(
        max_model_len=1024,
        enforce_eager=True,
        max_num_seqs=len(PROMPTS_SHORT),
        quantization="ascend",
    )
    with VllmRunner(model, additional_config={"multistream_overlap_shared_expert": True}, **common) as runner:
        outputs = runner.generate_greedy(PROMPTS_SHORT, max_tokens)

    check_greedy_against_reference(
        "multistream_shared_expert", tmp_path, model, PROMPTS_SHORT, max_tokens, outputs, **common
    )

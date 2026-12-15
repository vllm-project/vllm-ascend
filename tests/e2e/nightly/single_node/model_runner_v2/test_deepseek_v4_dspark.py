# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2026 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

"""Extended four-card DeepSeek V4 DSpark graph coverage for A3 nightly runs."""

import os
from unittest.mock import patch

import pytest

from tests.e2e.conftest import wait_until_npu_memory_free
from tests.e2e.pull_request.four_card.model_runner_v2.test_deepseek_v4 import (
    DSPARK_MAIN_MODEL,
    run_dspark_spec_decoding,
)


@pytest.mark.parametrize("model", DSPARK_MAIN_MODEL)
@pytest.mark.parametrize(
    ("compilation_config", "enable_adaptive_verification"),
    [
        pytest.param({}, False, id="default_full_and_piecewise"),
        pytest.param(
            {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [6, 12]},
            True,
            id="full_decode_only-adaptive",
        ),
    ],
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
@patch.dict(os.environ, {"VLLM_USE_V2_MODEL_RUNNER": "1"})
def test_dspark_graph_modes(model: str, compilation_config: dict, enable_adaptive_verification: bool) -> None:
    run_dspark_spec_decoding(model, compilation_config, enable_adaptive_verification)

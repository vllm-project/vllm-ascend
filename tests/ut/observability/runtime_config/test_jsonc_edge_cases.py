#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Edge-case regression tests for JSONC comment stripping in runtime_config."""

from __future__ import annotations

import json

import pytest

from vllm_ascend.observability.runtime_config.config import loads_jsonc


def test_loads_jsonc_handles_comments_trailing_commas_and_strings():
    raw = """
    {
        // line comment
        "url": "https://example.com /* keep */",
        "items": [1, 2, /* trailing */ ],
    }
    """
    assert loads_jsonc(raw) == {
        "url": "https://example.com /* keep */",
        "items": [1, 2],
    }


@pytest.mark.parametrize(
    "raw",
    [
        '{"a": 1} /* unterminated',
        '{"a": 1, /* unterminated after comma',
        "/* unclosed",
    ],
)
def test_loads_jsonc_rejects_unterminated_block_comment(raw: str):
    with pytest.raises(json.JSONDecodeError, match="Unterminated block comment"):
        loads_jsonc(raw)


def test_loads_jsonc_does_not_glue_tokens_across_block_comment():
    with pytest.raises(json.JSONDecodeError):
        loads_jsonc('{"a": 1/*comment*/2}')

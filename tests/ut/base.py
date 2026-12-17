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

import unittest

import pytest
import torch
from packaging.version import InvalidVersion, Version

import vllm_ascend.envs as envs_ascend
from vllm_ascend.utils import adapt_patch, register_ascend_customop


def _is_legacy_vllm_without_byte_container_copy() -> bool:
    """Return True only for known legacy vLLM releases (<= 0.34.0) predating vllm#65256.

    Untagged dev builds (e.g. ``0.1.dev*``) and ``>= 0.34.1rc0`` / pinned main
    return False so byte-preservation regressions fail instead of skipping.
    """
    if envs_ascend.VLLM_VERSION is not None:
        vllm_version = envs_ascend.VLLM_VERSION
    else:
        import vllm

        vllm_version = vllm.__version__
    try:
        public = Version(Version(vllm_version).public)
    except InvalidVersion:
        return False
    return Version("0.2.0") <= public <= Version("0.34.0")


def requires_vllm_byte_container_copy(*dtype_names: str) -> pytest.MarkDecorator:
    """Shared skip marker requiring vLLM#65256 byte-container copy_weight_ and torch dtypes."""
    missing = [name for name in dtype_names if getattr(torch, name, None) is None]
    if missing:
        return pytest.mark.skipif(True, reason=f"Requires PyTorch dtype(s): {', '.join(missing)}")
    return pytest.mark.skipif(
        _is_legacy_vllm_without_byte_container_copy(),
        reason="Requires vLLM > 0.34.0 with copy_weight_ byte-container support (vllm#65256)",
    )


class TestBase(unittest.TestCase):
    def __init__(self, *args, **kwargs):
        # adapt patch by default.
        adapt_patch(True)
        adapt_patch()
        register_ascend_customop()
        super().setUp()
        super().__init__(*args, **kwargs)


class PytestBase:
    """Base class for pytest-based tests.
    because pytest mocker and parametrize usage are not compatible with unittest.
    so we need to use a separate base class for pytest tests.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        adapt_patch(True)
        adapt_patch()
        register_ascend_customop()

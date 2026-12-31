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

from unittest.mock import patch

from torch import fx
from vllm.config import CompilationConfig, VllmConfig

from tests.ut.base import TestBase
from vllm_ascend.compilation.ascend_post_grad_pass_manager import (
    AscendPostGradPassManager,
    _AscendNoopPass,
)


class TestAscendPostGradPassManager(TestBase):
    @patch("vllm_ascend.platform.NPUPlatform.check_and_update_config")
    def test_configure_replaces_fix_functionalization_with_noop(self, _mock_platform):
        vllm_config = VllmConfig(compilation_config=CompilationConfig(backend="inductor"))
        manager = AscendPostGradPassManager()
        manager.configure(vllm_config)

        self.assertIs(manager.pass_config, vllm_config.compilation_config.pass_config)
        self.assertIsNotNone(manager.ir_lowering)
        self.assertIsNotNone(manager.clone_elimination)
        self.assertIsNotNone(manager.post_cleanup)
        self.assertIsInstance(manager.fix_functionalization, _AscendNoopPass)
        self.assertEqual(manager.fix_functionalization.pass_name, "AscendNoopFixFunctionalizationPass")

        graph = fx.Graph()
        x = graph.placeholder("x")
        graph.output(x)
        before = str(graph)
        manager.fix_functionalization(graph)
        self.assertEqual(str(graph), before)

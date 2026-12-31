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
"""PostGradPassManager for running vLLM's Inductor backend on NPU."""

from torch import fx
from vllm.compilation.passes.pass_manager import PostGradPassManager
from vllm.compilation.passes.vllm_inductor_pass import VllmInductorPass
from vllm.config import VllmConfig


class _AscendNoopPass(VllmInductorPass):
    """A pass that leaves the graph unchanged."""

    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config)
        self.pass_name = "AscendNoopFixFunctionalizationPass"

    def __call__(self, graph: fx.Graph) -> None:
        pass


class AscendPostGradPassManager(PostGradPassManager):
    """Upstream PostGradPassManager with FixFunctionalizationPass replaced.

    FixFunctionalizationPass dereferences the CUDA-only
    torch.ops._C.rotary_embedding, which does not exist on NPU.
    """

    def configure(self, config: VllmConfig) -> None:
        super().configure(config)
        self.fix_functionalization = _AscendNoopPass(config)

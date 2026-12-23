#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

from __future__ import annotations

import torch
from torch._inductor.pattern_matcher import PatternMatcherPass
from vllm.compilation.passes.inductor_pass import InductorPass
from vllm.compilation.passes.vllm_inductor_pass import (
    VllmInductorPass,
    VllmPatternMatcherPass,
)
from vllm.config import VllmConfig
from vllm.config.compilation import Range
from vllm.logger import logger

from vllm_ascend.compilation.passes.base_pattern import BasePattern


class MulsAddPattern(BasePattern):
    """
    Pattern that matches an element-wise mul + add sequence:
        tmp = x * scale
        out = tmp + y
    and replaces it with a call to the muls_add_triton kernel.
    """

    def __init__(self, vllm_config: VllmConfig, scale: float = 1.0):
        super().__init__(vllm_config)
        self.scale = scale

    def get_inputs(self) -> list[torch.Tensor]:
        """
        Generate example inputs for the MulsAddPattern.

        The exact shapes are not important for pattern matching; they only
        provide meta information for the pattern matcher.
        """
        x = torch.randn(2, 2048, device="npu", dtype=self.dtype)
        y = torch.randn(2, 2048, device="npu", dtype=self.dtype)
        # Only tensor inputs are needed here. The scalar scale is stored on the
        # pattern instance (self.scale) instead of being passed as an input.
        return [x, y]

    def get_pattern(self):
        def pattern(x: torch.Tensor, y: torch.Tensor):
            """
            Pattern for element-wise x * scale + y.
            """
            tmp = x * self.scale
            out = tmp + y
            return out

        return pattern

    def get_replacement(self):
        def replacement(x: torch.Tensor, y: torch.Tensor):
            """
            Replacement that calls the muls_add_triton kernel using the
            class-level scalar self.scale.
            """
            return torch.ops.vllm.muls_add(x, y, self.scale)

        return replacement


class MulsAddSharedFirstPattern(MulsAddPattern):
    def get_pattern(self):
        def pattern(x: torch.Tensor, y: torch.Tensor):
            return y + x * self.scale

        return pattern


class MulsForeachAddPattern(MulsAddPattern):
    def get_pattern(self):
        def pattern(x: torch.Tensor, y: torch.Tensor):
            return torch._foreach_add([x * self.scale], [y])[0]

        return pattern


class MulsForeachAddSharedFirstPattern(MulsAddPattern):
    def get_pattern(self):
        def pattern(x: torch.Tensor, y: torch.Tensor):
            return torch._foreach_add([y], [x * self.scale])[0]

        return pattern


class MulsAddFusionPass(VllmInductorPass):
    """
    Fuse out-of-place scalar mul followed by add or singleton foreach_add,
    in either add operand order, with the Triton muls_add kernel on Ascend.
    """

    def __init__(self, vllm_config: VllmConfig):
        super().__init__(vllm_config)
        self.pattern_match_passes: PatternMatcherPass = PatternMatcherPass(pass_name="muls_add_fusion_pass")
        # Config branches change the registered pattern set, so fold them into
        # the cache key (the inherited source-hash uuid alone would collide
        # across different scales).
        self._uuid_factors: dict = {"dtype": str(vllm_config.model_config.dtype)}

        # For now we enable this pass for all floating-point dtypes that the
        # model is configured to use.
        dtype = vllm_config.model_config.dtype
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            logger.debug("MulsAdd fusion not enabled: unsupported dtype %s", dtype)
            return

        routed_scaling_factor = getattr(vllm_config.model_config.hf_text_config, "routed_scaling_factor", 1.0)
        self._uuid_factors["scale"] = str(routed_scaling_factor)
        # Match functionalized muls only. Replacing a raw mul_ would discard
        # the mutation observed by aliases of the routed output.
        for pattern_type in (
            MulsAddPattern,
            MulsAddSharedFirstPattern,
            MulsForeachAddPattern,
            MulsForeachAddSharedFirstPattern,
        ):
            pattern_type(vllm_config, scale=routed_scaling_factor).register(self.pattern_match_passes)

    def uuid(self) -> str:
        return InductorPass.hash_dict({"src": super().uuid(), **self._uuid_factors})

    def __call__(self, graph: torch.fx.Graph) -> None:  # type: ignore[override]
        self.begin()
        self.matched_count = self.pattern_match_passes.apply(graph)
        VllmPatternMatcherPass.match_table[self.pattern_match_passes.pass_name] += self.matched_count
        logger.debug("Fused %s muls_add patterns", self.matched_count)
        self.end_and_log()

    def is_applicable_for_range(self, compile_range: Range) -> bool:
        """
        Check if the pass is applicable for the current configuration.

        For now, muls_add fusion is always allowed for the selected ranges.
        This hook exists so that we can add more fine-grained range control
        in the future if needed.
        """
        return True

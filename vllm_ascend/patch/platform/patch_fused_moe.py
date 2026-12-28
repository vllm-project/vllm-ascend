#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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

"""Allow Ascend-supported non-gated MoE activations in FusedMoEConfig."""

from functools import wraps

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.platforms import current_platform

_PATCH_MARKER = "_vllm_ascend_fused_moe_config_patch"


def _patch_fused_moe_config() -> None:
    original_post_init = FusedMoEConfig.__post_init__
    if getattr(original_post_init, _PATCH_MARKER, False):
        return

    @wraps(original_post_init)
    def _post_init(self: FusedMoEConfig) -> None:
        try:
            original_post_init(self)
        except NotImplementedError as exc:
            # TODO: Remove this workaround once upstream FusedMoEConfig.__post_init__
            # delegates non-gated activation support to the active platform
            # (https://github.com/vllm-project/vllm/pull/78471).
            # Upstream's final platform check rejects non-gated activations on OOT
            # platforms before Ascend can select its supported ReLU-squared experts.
            if (
                current_platform.device_type != "npu"
                or self.activation != MoEActivation.RELU2_NO_MUL
                or not str(exc).startswith("is_act_and_mul=False is supported only for ")
            ):
                raise

    setattr(_post_init, _PATCH_MARKER, True)
    FusedMoEConfig.__post_init__ = _post_init  # type: ignore[method-assign]


_patch_fused_moe_config()

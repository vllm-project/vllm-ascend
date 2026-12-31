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

"""Support non-gated MoE activations and FastEEP expert allocation."""

import sys
from functools import wraps
from inspect import signature

import vllm.model_executor.layers.fused_moe as _fused_moe_pkg
import vllm.model_executor.layers.fused_moe.layer as _fused_moe_layer
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.platforms import current_platform

from vllm_ascend.distributed.fasteep.policy import is_fasteep
from vllm_ascend.utils import vllm_version_is

_PATCH_MARKER = "_vllm_ascend_fused_moe_config_patch"


def _patch_fused_moe_config() -> None:
    # vLLM main (vllm-project/vllm#78471) delegates non-gated MoE support to
    # Platform.supports_non_gated_moe(), which NPUPlatform implements. Only
    # v0.36.0 needs this workaround; remove this patch once v0.36.0 support ends.
    if not vllm_version_is("0.36.0"):
        return
    original_post_init = FusedMoEConfig.__post_init__
    if getattr(original_post_init, _PATCH_MARKER, False):
        return

    @wraps(original_post_init)
    def _post_init(self: FusedMoEConfig) -> None:
        try:
            original_post_init(self)
        except NotImplementedError as exc:
            # TODO: Remove this workaround once v0.36.0 support ends
            # (vLLM main uses Platform.supports_non_gated_moe() from
            # https://github.com/vllm-project/vllm/pull/78471).
            # v0.36.0's final platform check rejects non-gated activations on OOT
            # platforms before Ascend can select its supported ReLU-squared experts.
            if (
                current_platform.device_type != "npu"
                or self.activation != MoEActivation.RELU2_NO_MUL
                or not str(exc).startswith("is_act_and_mul=False is supported only for ")
            ):
                raise

    setattr(_post_init, _PATCH_MARKER, True)
    FusedMoEConfig.__post_init__ = _post_init  # type: ignore[method-assign]


if vllm_version_is("0.36.0"):
    _patch_fused_moe_config()

_original_factory = _fused_moe_layer.FusedMoEFactory


@wraps(_original_factory)
def _fasteep_factory(*args, **kwargs):
    if not is_fasteep(get_current_vllm_config_or_none()):
        return _original_factory(*args, **kwargs)

    from vllm_ascend.ascend_config import get_ascend_config

    # The native factory requires EPLB to allocate redundant slots. FastEEP
    # supplies its own placement when the Ascend runner takes over routing.
    bound = signature(_original_factory).bind(*args, **kwargs)
    redundancy = get_ascend_config().fasteep.num_redundant_experts
    if bound.arguments.get("num_redundant_experts", 0) not in (0, redundancy):
        raise ValueError("Conflicting FastEEP and model redundant expert counts.")
    bound.arguments.update(enable_eplb=True, num_redundant_experts=redundancy)
    return _original_factory(*bound.args, **bound.kwargs)


_fused_moe_layer.FusedMoEFactory = _fasteep_factory
_fused_moe_pkg.FusedMoEFactory = _fasteep_factory
for module_name, module in list(sys.modules.items()):
    if module_name.startswith("vllm.model_executor.models.") and module is not None:
        if module.__dict__.get("FusedMoEFactory") is _original_factory:
            module.FusedMoEFactory = _fasteep_factory

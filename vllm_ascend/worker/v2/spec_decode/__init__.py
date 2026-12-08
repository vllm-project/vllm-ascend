# Adapt from https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/spec_decode/__init__.py
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
# This file is a part of the vllm-ascend project.
#
import copy
import inspect
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import CompilationMode, VllmConfig
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.worker.gpu import spec_decode as upstream_spec_decode

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.states import RequestState

_NGRAM_SPECULATOR_QUALNAME = "vllm.v1.worker.gpu.spec_decode.ngram.speculator.NgramGPUSpeculator"
_UPSTREAM_PACKAGE = "vllm.v1.worker.gpu.spec_decode"
_ASCEND_PACKAGE = "vllm_ascend.worker.v2.spec_decode"

_NPU_SPECULATORS: dict[str, str] = {
    f"{_UPSTREAM_PACKAGE}.dspark.speculator.DSparkSpeculator": (
        f"{_ASCEND_PACKAGE}.dspark.speculator.AscendDSparkSpeculator"
    ),
    f"{_UPSTREAM_PACKAGE}.lilicorr.speculator.LiLiCorrSpeculator": (
        f"{_ASCEND_PACKAGE}.lilicorr.speculator.AscendLiLiCorrSpeculator"
    ),
    f"{_UPSTREAM_PACKAGE}.dspine.speculator.DSpineSpeculator": (
        f"{_ASCEND_PACKAGE}.dspine.speculator.AscendDSpineSpeculator"
    ),
    f"{_UPSTREAM_PACKAGE}.dflash2.speculator.DFlash2Speculator": (
        f"{_ASCEND_PACKAGE}.dflash2.speculator.AscendDFlash2Speculator"
    ),
    f"{_UPSTREAM_PACKAGE}.dflash.speculator.DFlashSpeculator": (
        f"{_ASCEND_PACKAGE}.dflash.speculator.AscendDFlashSpeculator"
    ),
    f"{_UPSTREAM_PACKAGE}.gemma4.speculator.Gemma4Speculator": (
        f"{_ASCEND_PACKAGE}.gemma4.speculator.AscendGemma4Speculator"
    ),
    f"{_UPSTREAM_PACKAGE}.multi_module_mtp.speculator.MultiModuleMTPSpeculator": (
        f"{_ASCEND_PACKAGE}.multi_module_mtp.speculator.AscendMultiModuleMTPSpeculator"
    ),
    f"{_UPSTREAM_PACKAGE}.mtp.speculator.MTPSpeculator": f"{_ASCEND_PACKAGE}.mtp.speculator.AscendMTPSpeculator",
    f"{_UPSTREAM_PACKAGE}.eagle.speculator.EagleSpeculator": (
        f"{_ASCEND_PACKAGE}.eagle.speculator.AscendEagleSpeculator"
    ),
    f"{_UPSTREAM_PACKAGE}.standalone_ar.speculator.StandaloneARSpeculator": (
        f"{_ASCEND_PACKAGE}.standalone_ar.speculator.AscendStandaloneARSpeculator"
    ),
}
_SHARED_SPECULATORS = frozenset(
    (
        _NGRAM_SPECULATOR_QUALNAME,
        f"{_UPSTREAM_PACKAGE}.extract_hidden_states.ExtractHiddenStatesSpeculator",
    )
)
# Mutable mapping so platform patches (e.g. 310P MTP) can override a specific
# entry without adding hardware-specific branches here.
_UPSTREAM_TO_ASCEND_SPECULATOR: dict[str, str] = {
    **{qualname: qualname for qualname in _SHARED_SPECULATORS},
    **_NPU_SPECULATORS,
}


def init_speculator(
    vllm_config: VllmConfig,
    device: torch.device,
    req_states: "RequestState | None" = None,
) -> Any:
    """Build the Ascend or upstream MRV2 speculator selected by vllm_config."""
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    if speculative_config.enforce_eager:
        vllm_config = copy.copy(vllm_config)
        vllm_config.compilation_config = copy.copy(vllm_config.compilation_config)
        vllm_config.compilation_config.mode = CompilationMode.NONE

    speculator_config = speculative_config.speculator_config
    qualname = speculator_config.speculator_class
    if qualname is None:
        raise NotImplementedError(f"{speculative_config.method} is not supported yet.")

    target_qualname = _UPSTREAM_TO_ASCEND_SPECULATOR.get(qualname)
    if target_qualname is not None:
        factory = cast(Callable[..., Any], resolve_obj_by_qualname(target_qualname))
        if target_qualname == _NGRAM_SPECULATOR_QUALNAME:
            if req_states is None:
                raise ValueError("MRV2 n-gram speculative decoding requires request states")
            # MRV2 postprocess has already updated history. The MRV1 NPU kernel
            # appends sampled tokens itself and cannot be used here unchanged.
            return factory(vllm_config, device, req_states)
        return factory(vllm_config, device)

    if qualname.startswith(f"{_UPSTREAM_PACKAGE}.") and qualname not in _SHARED_SPECULATORS:
        raise NotImplementedError(f"No Ascend adapter for speculator_class '{qualname}'.")

    # Delegate out-of-tree custom speculators to upstream init_speculator so
    # constructor signature validation and BaseSpeculator checks stay unified.
    custom_method = getattr(speculative_config, "custom_method", None)
    if req_states is None and custom_method is not None:
        from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

        speculator_cls = upstream_spec_decode.resolve_obj_by_qualname(qualname)
        if (
            isinstance(speculator_cls, type)
            and issubclass(speculator_cls, BaseSpeculator)
            and "req_states" in inspect.signature(speculator_cls).parameters
        ):
            raise ValueError(f"MRV2 {custom_method} speculative decoding requires request states")

    return upstream_spec_decode.init_speculator(vllm_config, device, req_states)  # type: ignore[arg-type]

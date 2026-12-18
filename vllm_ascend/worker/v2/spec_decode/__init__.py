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
from typing import TYPE_CHECKING, Any, cast

import torch
from vllm.config import CompilationMode, VllmConfig
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.worker.gpu.spec_decode import init_speculator as init_upstream_speculator

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.states import RequestState

_NGRAM_SPECULATOR_QUALNAME = "vllm.v1.worker.gpu.spec_decode.ngram.speculator.NgramGPUSpeculator"

_SUFFIX_SPECULATOR_QUALNAME = "vllm.v1.worker.gpu.spec_decode.suffix.speculator.SuffixSpeculator"

_FLASH_DFLY_SPECULATOR = "vllm_ascend.worker.v2.spec_decode.dfly.speculator.AscendFlashDFlySpeculator"

_UPSTREAM_TO_ASCEND_SPECULATOR: dict[str, str] = {
    _FLASH_DFLY_SPECULATOR: _FLASH_DFLY_SPECULATOR,
    _SUFFIX_SPECULATOR_QUALNAME: "vllm_ascend.worker.v2.spec_decode.suffix.speculator.AscendSuffixSpeculator",
    _NGRAM_SPECULATOR_QUALNAME: _NGRAM_SPECULATOR_QUALNAME,
    "vllm.v1.worker.gpu.spec_decode.extract_hidden_states.ExtractHiddenStatesSpeculator": (
        "vllm.v1.worker.gpu.spec_decode.extract_hidden_states.ExtractHiddenStatesSpeculator"
    ),
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator": (
        "vllm_ascend.worker.v2.spec_decode.dspark.speculator.AscendDSparkSpeculator"
    ),
    "vllm.v1.worker.gpu.spec_decode.lilicorr.speculator.LiLiCorrSpeculator": (
        "vllm_ascend.worker.v2.spec_decode.lilicorr.speculator.AscendLiLiCorrSpeculator"
    ),
    "vllm.v1.worker.gpu.spec_decode.dspine.speculator.DSpineSpeculator": (
        "vllm_ascend.worker.v2.spec_decode.dspine.speculator.AscendDSpineSpeculator"
    ),
    "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator": (
        "vllm_ascend.worker.v2.spec_decode.dflash2.speculator.AscendDFlash2Speculator"
    ),
    "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator": (
        "vllm_ascend.worker.v2.spec_decode.dflash.speculator.AscendDFlashSpeculator"
    ),
    "vllm.v1.worker.gpu.spec_decode.gemma4.speculator.Gemma4Speculator": (
        "vllm_ascend.worker.v2.spec_decode.gemma4.speculator.AscendGemma4Speculator"
    ),
    "vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator.MultiModuleMTPSpeculator": (
        "vllm_ascend.worker.v2.spec_decode.multi_module_mtp.speculator.AscendMultiModuleMTPSpeculator"
    ),
    "vllm.v1.worker.gpu.spec_decode.mtp.speculator.MTPSpeculator": (
        "vllm_ascend.worker.v2.spec_decode.mtp.speculator.AscendMTPSpeculator"
    ),
    "vllm.v1.worker.gpu.spec_decode.eagle.speculator.EagleSpeculator": (
        "vllm_ascend.worker.v2.spec_decode.eagle.speculator.AscendEagleSpeculator"
    ),
    "vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator.StandaloneARSpeculator": (
        "vllm_ascend.worker.v2.spec_decode.standalone_ar.speculator.AscendStandaloneARSpeculator"
    ),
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
    if qualname in (_NGRAM_SPECULATOR_QUALNAME, _SUFFIX_SPECULATOR_QUALNAME) and req_states is None:
        method_name = "suffix" if qualname == _SUFFIX_SPECULATOR_QUALNAME else "n-gram"
        raise ValueError(f"MRV2 {method_name} speculative decoding requires request states")

    if target_qualname is not None and target_qualname != qualname:
        factory = resolve_obj_by_qualname(target_qualname)
        if qualname == _SUFFIX_SPECULATOR_QUALNAME:
            return factory(vllm_config, device, req_states)
        return factory(vllm_config, device)

    if target_qualname == qualname or speculative_config.custom_method is not None:
        # The runner supplies request state. The upstream factory only forwards
        # it to constructors that take it.
        return init_upstream_speculator(vllm_config, device, cast("RequestState", req_states))

    raise NotImplementedError(
        f"Speculator class '{qualname}' (method='{speculative_config.method}') is not supported on Ascend MRV2 yet."
    )

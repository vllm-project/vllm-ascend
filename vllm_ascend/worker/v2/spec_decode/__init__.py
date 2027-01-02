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
from vllm.v1.worker.gpu.spec_decode import init_speculator as init_vllm_speculator

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.states import RequestState

_NGRAM_SPECULATOR_QUALNAME = "vllm.v1.worker.gpu.spec_decode.ngram.speculator.NgramGPUSpeculator"

_SUFFIX_SPECULATOR_QUALNAME = "vllm.v1.worker.gpu.spec_decode.suffix.speculator.SuffixSpeculator"

_FLASH_DFLY_SPECULATOR = "vllm_ascend.worker.v2.spec_decode.dfly.speculator.AscendFlashDFlySpeculator"

_UPSTREAM_TO_ASCEND_SPECULATOR: dict[str, str] = {
    _FLASH_DFLY_SPECULATOR: _FLASH_DFLY_SPECULATOR,
    _SUFFIX_SPECULATOR_QUALNAME: "vllm_ascend.worker.v2.spec_decode.suffix.speculator.AscendSuffixSpeculator",
    "vllm.v1.worker.gpu.spec_decode.xpress.speculator.XPressSpeculator": (
        "vllm_ascend.worker.v2.spec_decode.xpress.speculator.AscendXPressSpeculator"
    ),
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


def is_replicated_draft(speculative_config: Any) -> bool:
    """Whether the draft runs replicated at TP=1 on each target TP > 1 rank."""
    if speculative_config is None:
        return False
    replicate = getattr(speculative_config, "replicate_draft", None)
    if isinstance(replicate, bool):
        return replicate
    draft_parallel = getattr(speculative_config, "draft_parallel_config", None)
    target_parallel = getattr(speculative_config, "target_parallel_config", None)
    return (
        draft_parallel is not None
        and target_parallel is not None
        and draft_parallel.tensor_parallel_size == 1
        and target_parallel.tensor_parallel_size > 1
    )


def validate_replicated_draft(speculative_config: Any) -> None:
    """Reject unsupported draft_tensor_parallel_size=1 with target TP > 1."""
    if not is_replicated_draft(speculative_config):
        return
    speculator_config = getattr(speculative_config, "speculator_config", None)
    if not getattr(speculator_config, "draft_has_own_vocab", False):
        raise ValueError(
            "Only a standalone draft can use draft_tensor_parallel_size=1 "
            "with target TP > 1. Omit it to use the target TP size."
        )
    dcp = getattr(speculative_config, "draft_decode_context_parallel_size", 1)
    if dcp is None:
        dcp = 1
    draft_parallel = getattr(speculative_config, "draft_parallel_config", None)
    draft_ep = bool(getattr(draft_parallel, "enable_expert_parallel", False))
    if dcp != 1 or draft_ep:
        raise ValueError("Replicated drafts need DCP=1 and EP disabled")


def can_reuse_speculator(vllm_config: VllmConfig) -> bool:
    """Keep vLLM's instance when Ascend changes neither its class nor its compilation mode."""
    spec = vllm_config.speculative_config
    assert spec is not None
    if spec.enforce_eager and vllm_config.compilation_config.mode != CompilationMode.NONE:
        return False
    qualname = spec.speculator_config.speculator_class
    assert qualname is not None
    target = _UPSTREAM_TO_ASCEND_SPECULATOR.get(qualname)
    if target is not None:
        return target == qualname
    return spec.custom_method is not None


def init_speculator(
    vllm_config: VllmConfig,
    device: torch.device,
    req_states: "RequestState | None" = None,
) -> Any:
    """Build the Ascend or upstream MRV2 speculator selected by vllm_config."""
    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    validate_replicated_draft(speculative_config)
    if speculative_config.enforce_eager:
        vllm_config = copy.copy(vllm_config)
        vllm_config.compilation_config = copy.copy(vllm_config.compilation_config)
        vllm_config.compilation_config.mode = CompilationMode.NONE

    speculator_config = speculative_config.speculator_config
    qualname = speculator_config.speculator_class
    if qualname is None:
        raise NotImplementedError(f"{speculative_config.method} is not supported yet.")

    # TODO(vllm-project/vllm#71940): [PATCH] Use native dispatch when DFlash2 advertises drafts_trees for MegaTree.
    if qualname == "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator":
        from vllm_ascend.attention.tree_attention.common_tree import get_tree_spec_config

        if get_tree_spec_config(vllm_config) is not None:
            from vllm_ascend.worker.v2.spec_decode.tree.speculator import AscendDFlash2TreeSpeculator

            return AscendDFlash2TreeSpeculator(vllm_config, device)

    target_qualname = _UPSTREAM_TO_ASCEND_SPECULATOR.get(qualname)
    if target_qualname is not None:
        factory = cast(Callable[..., Any], resolve_obj_by_qualname(target_qualname))
        if qualname in (_NGRAM_SPECULATOR_QUALNAME, _SUFFIX_SPECULATOR_QUALNAME):
            if req_states is None:
                method_name = "suffix" if qualname == _SUFFIX_SPECULATOR_QUALNAME else "n-gram"
                raise ValueError(f"MRV2 {method_name} speculative decoding requires request states")
            # Both speculators consume history maintained by MRV2
            # postprocess through the current request states.
            return factory(vllm_config, device, req_states)
        return factory(vllm_config, device)

    custom_method = getattr(speculative_config, "custom_method", None)
    if custom_method is not None:
        # Ascend allows omitted states only for constructors that do not use them.
        if req_states is None:
            from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

            speculator_cls = resolve_obj_by_qualname(qualname)
            if (
                isinstance(speculator_cls, type)
                and issubclass(speculator_cls, BaseSpeculator)
                and "req_states" in inspect.signature(speculator_cls).parameters
            ):
                raise ValueError(f"MRV2 {custom_method} speculative decoding requires request states")
        return init_vllm_speculator(vllm_config, device, req_states)  # type: ignore[arg-type]

    raise NotImplementedError(
        f"Speculator class '{qualname}' (method='{speculative_config.method}') is not supported on Ascend MRV2 yet."
    )

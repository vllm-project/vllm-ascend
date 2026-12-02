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
from contextlib import suppress
from contextvars import ContextVar
from functools import wraps
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn as nn
from vllm.config import CompilationMode, SpeculativeConfig, VllmConfig
from vllm.utils.import_utils import resolve_obj_by_qualname

from vllm_ascend.ascend_config import draft_config_context
from vllm_ascend.ascend_forward_context import bind_draft_moe_comm_context

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
    from vllm.v1.worker.gpu.states import RequestState

_NGRAM_SPECULATOR_QUALNAME = "vllm.v1.worker.gpu.spec_decode.ngram.speculator.NgramGPUSpeculator"
_EXTRACT_HIDDEN_STATES_QUALNAME = "vllm.v1.worker.gpu.spec_decode.extract_hidden_states.ExtractHiddenStatesSpeculator"

_UPSTREAM_TO_ASCEND_SPECULATOR: dict[str, str] = {
    _NGRAM_SPECULATOR_QUALNAME: _NGRAM_SPECULATOR_QUALNAME,
    _EXTRACT_HIDDEN_STATES_QUALNAME: _EXTRACT_HIDDEN_STATES_QUALNAME,
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator": (
        "vllm_ascend.worker.v2.spec_decode.dspark.speculator.AscendDSparkSpeculator"
    ),
    "vllm.v1.worker.gpu.spec_decode.lilicorr.speculator.LiLiCorrSpeculator": (
        "vllm_ascend.worker.v2.spec_decode.lilicorr.speculator.AscendLiLiCorrSpeculator"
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


_ACTIVE_SPECULATOR_CONTEXT: ContextVar["BaseSpeculator | None"] = ContextVar("active_speculator", default=None)


def resolve_speculator_draft_vllm_config(speculator, vllm_config: VllmConfig | None = None) -> VllmConfig | None:
    """Resolve the draft's model metadata and runtime parallel settings."""
    if speculator is None:
        speculator = _ACTIVE_SPECULATOR_CONTEXT.get()
    for attr in ("draft_vllm_config", "_draft_vllm_config", "_ascend_resolved_draft_vllm_config"):
        config = getattr(speculator, attr, None)
        if config is not None:
            return config

    base_config = getattr(speculator, "vllm_config", None)
    if base_config is None:
        base_config = vllm_config
    if base_config is None:
        return None

    speculative_config = getattr(base_config, "speculative_config", None)
    draft_model_config = getattr(speculator, "draft_model_config", None)
    if draft_model_config is None:
        draft_model_config = getattr(speculative_config, "draft_model_config", None)
    if draft_model_config is None:
        return base_config

    draft_parallel = None
    # Standalone AR loads from the declared topology. Other loaders derive
    # their runtime parallel settings from the target.
    if getattr(speculative_config, "method", None) == "draft_model":
        draft_parallel = getattr(speculative_config, "draft_parallel_config", None)
        draft_tp = getattr(speculative_config, "draft_tensor_parallel_size", None)
        if draft_parallel is None and draft_tp is not None:
            draft_parallel = SpeculativeConfig.create_draft_parallel_config(
                base_config.parallel_config, draft_tp, draft_model_config
            )
    if draft_parallel is None and getattr(base_config, "model_config", None) is draft_model_config:
        return base_config

    resolved = copy.copy(base_config)
    resolved.model_config = draft_model_config
    parallel_config = draft_parallel if draft_parallel is not None else getattr(base_config, "parallel_config", None)
    draft_is_moe = getattr(draft_model_config, "is_moe", None)
    if (
        parallel_config is not None
        and isinstance(draft_is_moe, bool)
        and getattr(parallel_config, "is_moe_model", None) is not draft_is_moe
    ):
        parallel_config = copy.copy(parallel_config)
        parallel_config.is_moe_model = draft_is_moe
    if parallel_config is not None:
        resolved.parallel_config = parallel_config
    if (
        getattr(draft_model_config, "quantization", None) is None
        and getattr(base_config, "quant_config", None) is not None
    ):
        resolved.quant_config = None
    if speculator is not None:
        with suppress(Exception):
            speculator._ascend_resolved_draft_vllm_config = resolved
    return resolved


def _needs_draft_moe_comm_isolation(speculator, vllm_config: VllmConfig) -> bool:
    """Return False only when both target and draft are provably non-MoE."""
    target_model_cfg = getattr(vllm_config, "model_config", None)
    target_parallel_cfg = getattr(vllm_config, "parallel_config", None)
    target_is_moe = getattr(target_model_cfg, "is_moe", None)
    if not isinstance(target_is_moe, bool):
        target_is_moe = getattr(target_parallel_cfg, "is_moe_model", None)

    spec_cfg = getattr(vllm_config, "speculative_config", None)
    draft_model_cfg = getattr(speculator, "draft_model_config", None) or getattr(spec_cfg, "draft_model_config", None)
    draft_is_moe = getattr(draft_model_cfg, "is_moe", None)
    return not (target_is_moe is False and draft_is_moe is False)


def _wrap_speculator_draft_model_context(speculator, vllm_config: VllmConfig):
    """Ensure ``speculator.model`` isolates draft MoE comm across eager, PIECEWISE, and capture."""
    if not _needs_draft_moe_comm_isolation(speculator, vllm_config):
        return speculator
    load_model = getattr(speculator, "load_model", None)
    if not callable(load_model):
        return speculator

    @wraps(load_model)
    def wrapped_load_model(*args, **kwargs):
        draft_config = getattr(speculator, "draft_vllm_config", None)
        parallel_config = getattr(draft_config, "parallel_config", None)
        if draft_config is not None and parallel_config is not None:
            # The upstream loader can revalidate a target-derived config.
            draft_config.parallel_config = copy.copy(parallel_config)
        try:
            with draft_config_context():
                result = load_model(*args, **kwargs)
        finally:
            if draft_config is not None and parallel_config is not None:
                draft_config.parallel_config = parallel_config
        draft_model = getattr(speculator, "model", None)
        if isinstance(draft_model, nn.Module):
            bind_draft_moe_comm_context(draft_model, resolve_speculator_draft_vllm_config(speculator, vllm_config))
        return result

    speculator.load_model = wrapped_load_model
    init_cudagraph_manager = getattr(speculator, "init_cudagraph_manager", None)
    if callable(init_cudagraph_manager):

        @wraps(init_cudagraph_manager)
        def wrapped_init_cudagraph_manager(*args, **kwargs):
            token = _ACTIVE_SPECULATOR_CONTEXT.set(speculator)
            try:
                return init_cudagraph_manager(*args, **kwargs)
            finally:
                _ACTIVE_SPECULATOR_CONTEXT.reset(token)

        speculator.init_cudagraph_manager = wrapped_init_cudagraph_manager
    return speculator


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
        speculator = factory(vllm_config, device)
        if target_qualname == _EXTRACT_HIDDEN_STATES_QUALNAME:
            return speculator
        return _wrap_speculator_draft_model_context(speculator, vllm_config)

    custom_method = getattr(speculative_config, "custom_method", None)
    if custom_method is not None:
        from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator

        speculator_cls = resolve_obj_by_qualname(qualname)
        if not (isinstance(speculator_cls, type) and issubclass(speculator_cls, BaseSpeculator)):
            raise TypeError(
                f"speculator_class '{qualname}' of {type(speculator_config).__name__} "
                f"must be a subclass of {BaseSpeculator.__module__}."
                f"{BaseSpeculator.__qualname__}."
            )
        factory = cast(Callable[..., Any], speculator_cls)
        if "req_states" in inspect.signature(factory).parameters:
            if req_states is None:
                raise ValueError(f"MRV2 {custom_method} speculative decoding requires request states")
            speculator = factory(vllm_config, device, req_states=req_states)
        else:
            speculator = factory(vllm_config, device)
        return _wrap_speculator_draft_model_context(speculator, vllm_config)

    raise NotImplementedError(
        f"Speculator class '{qualname}' (method='{speculative_config.method}') is not supported on Ascend MRV2 yet."
    )

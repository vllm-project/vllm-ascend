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

from __future__ import annotations

from typing import TYPE_CHECKING

import vllm.v1.engine.core as _engine_core_mod
from vllm.exceptions import VLLMValidationError
from vllm.v1.engine.core import EngineCore, EngineCoreProc

from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.models.deepseek_v41.encoder_only_config import is_dsv41_encoder_only_prefill
from vllm_ascend.patch.platform.patch_balance_schedule import BalanceDPEngineCoreProc, _balance_scheduling_enabled
from vllm_ascend.patch.platform.patch_dyntra_lb_core import DyntraLBDPEngineCoreProc, _get_dyntra_lb_config
from vllm_ascend.patch.platform.patch_dyntra_lb_core import _print_rank_0 as dyntra_print_rank_0

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutputs, EngineCoreRequest
    from vllm.v1.request import Request

_PATCHED = False

_OriginalRunEngineCore = EngineCoreProc.run_engine_core
_OriginalPreprocessAddRequest = EngineCore.preprocess_add_request
_OriginalStepWithBatchQueue = EngineCore.step_with_batch_queue


def _step_with_batch_queue(self: EngineCore) -> tuple[dict[int, EngineCoreOutputs] | None, bool]:
    if not is_dsv41_encoder_only_prefill(self.vllm_config):
        return _OriginalStepWithBatchQueue(self)

    # Use Core's execute-only queue path. The producer's execute_model result
    # already waits for KV readiness and contains all the output for this step.
    was_pooling_model = self.is_pooling_model
    self.is_pooling_model = True
    try:
        return _OriginalStepWithBatchQueue(self)
    finally:
        self.is_pooling_model = was_pooling_model


def _preprocess_add_request(self: EngineCore, request: EngineCoreRequest) -> tuple[Request, int]:
    if is_dsv41_encoder_only_prefill(self.vllm_config):
        sampling_params = request.sampling_params
        if sampling_params is None or request.pooling_params is not None:
            raise VLLMValidationError("A V4.1 encoder-only producer requires a generation request.")
        if request.mm_features or request.prompt_embeds is not None or request.resumable:
            raise VLLMValidationError("A V4.1 encoder-only producer requires a non-resumable text prompt.")
        if sampling_params.prompt_logprobs is not None or sampling_params.prompt_logprob_token_ids is not None:
            raise VLLMValidationError("A V4.1 encoder-only producer does not support prompt logprobs.")

        params = (sampling_params.extra_args or {}).get("kv_transfer_params")
        if (
            not isinstance(params, dict)
            or params.get("do_remote_decode") is not True
            or params.get("cache_only") is not True
            or params.get("do_remote_prefill")
            or params.get("do_virtual")
        ):
            raise VLLMValidationError("A V4.1 encoder-only producer requires a cache-only remote decode request.")
    return _OriginalPreprocessAddRequest(self, request)


def _patch_dp_engine_core_proc(vllm_config, dp_rank: int):
    dyntra_lb_config = _get_dyntra_lb_config(vllm_config)
    if dyntra_lb_config.enabled:
        dyntra_print_rank_0(
            "Enable DyntraLB DP load balancing.",
            dp_rank,
            dyntra_lb_config.enable_diagnostics,
        )
        _engine_core_mod.DPEngineCoreProc = DyntraLBDPEngineCoreProc
    elif _balance_scheduling_enabled(vllm_config):
        _engine_core_mod.DPEngineCoreProc = BalanceDPEngineCoreProc


def _run_engine_core_patch_func(*args, dp_rank: int = 0, local_dp_rank: int = 0, **kwargs):
    vllm_config = kwargs.get("vllm_config")
    init_ascend_config(vllm_config)

    _patch_dp_engine_core_proc(vllm_config, dp_rank)

    return _OriginalRunEngineCore(*args, dp_rank=dp_rank, local_dp_rank=local_dp_rank, **kwargs)


def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True

    # Patch EngineCoreProc.run_engine_core
    # And in _run_engine_core_patch_func:
    # 1. Patch EngineCore.__init__ by _apply_profiling_patches
    # 2. Patch class DPEngineCoreProc by _patch_dp_engine_core_proc
    EngineCoreProc.run_engine_core = staticmethod(_run_engine_core_patch_func)
    EngineCore.preprocess_add_request = _preprocess_add_request
    EngineCore.step_with_batch_queue = _step_with_batch_queue


_apply_patch()

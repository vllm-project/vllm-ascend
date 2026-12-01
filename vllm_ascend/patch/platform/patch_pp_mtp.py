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
"""Adapt parallel validation for local drafters and PCP-axis DCP.

The local Eagle/MTP drafter is loaded on the last PP stage rather than
partitioned across all PP ranks. Keep its parallel validation at PP=1.
PCP-axis DCP retains the same heads on its ranks, so TP-head constraints
do not apply. Both adjustments use validation-only configuration copies.
"""

from __future__ import annotations

import copy
from functools import wraps

from vllm.logger import logger

_PATCHED = False


def _patch_model_config_validation() -> None:
    from typing import get_args

    from vllm.config.model import ModelConfig
    from vllm.config.speculative import MTPModelTypes

    original_verify = ModelConfig.verify_with_parallel_config
    if getattr(original_verify, "_vllm_ascend_pp_mtp_patched", False):
        return

    mtp_model_types = set(get_args(MTPModelTypes))

    @wraps(original_verify)
    def _patched_verify_with_parallel_config(self, parallel_config):
        if (
            parallel_config.decode_context_parallel_size > 1
            and parallel_config.decode_context_parallel_size == parallel_config.prefill_context_parallel_size
            and not self.use_mla
        ):
            # Only the validation copy disables DCP; runtime KV sharding is unchanged.
            # TODO: Remove this branch once supported vLLM versions apply GQA/DCP
            # checks only when DCP > PCP (https://github.com/vllm-project/vllm/pull/49564).
            parallel_config = copy.copy(parallel_config)
            parallel_config.decode_context_parallel_size = 1
        hf_config = getattr(self, "hf_config", None)
        model_type = getattr(hf_config, "model_type", None)
        architectures = getattr(self, "architectures", ())
        is_eagle_drafter = (model_type == "eagle" or model_type == "speculators") and any(
            arch.startswith("Eagle") or arch.endswith("Eagle3") for arch in architectures
        )
        is_mtp_drafter = model_type in mtp_model_types
        is_dspark_drafter = any(
            arch in {"DSparkDraftModel", "K3DSparkModel", "Qwen3DSparkModel"} for arch in architectures
        )
        if (
            getattr(self, "runner", None) == "draft"
            and (is_eagle_drafter or is_mtp_drafter or is_dspark_drafter)
            and getattr(parallel_config, "pipeline_parallel_size", 1) > 1
        ):
            # Local speculative drafters are loaded on the last PP stage
            # rather than partitioned across all PP stages. Keep normal target
            # validation intact, but validate these draft models as PP=1.
            logger.warning(
                "Validating local speculative drafter with pipeline_parallel_size=1 "
                "because it is loaded locally on the last pipeline stage."
            )
            patched_config = copy.copy(parallel_config)
            patched_config.pipeline_parallel_size = 1
            return original_verify(self, patched_config)
        return original_verify(self, parallel_config)

    _patched_verify_with_parallel_config._vllm_ascend_pp_mtp_patched = True  # type: ignore[attr-defined]
    ModelConfig.verify_with_parallel_config = _patched_verify_with_parallel_config


def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED:
        return
    _PATCHED = True
    _patch_model_config_validation()


_apply_patch()

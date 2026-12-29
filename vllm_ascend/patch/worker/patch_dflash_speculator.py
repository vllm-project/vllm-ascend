# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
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
from contextvars import ContextVar
from functools import WRAPPER_ASSIGNMENTS, wraps
from typing import Any

import vllm.v1.attention.selector as selector_module
import vllm.v1.worker.gpu.spec_decode.dflash.cudagraph as cudagraph_module
import vllm.v1.worker.gpu.spec_decode.dflash.speculator as speculator_module
import vllm.v1.worker.gpu.spec_decode.dflash2.speculator as speculator2_module
from vllm.compilation import backends
from vllm.config import ParallelConfig, get_current_vllm_config_or_none

from vllm_ascend.attention.backend_selector import is_flash_attn_draft
from vllm_ascend.attention.utils import is_replicated_draft_model_tag
from vllm_ascend.worker.v2.attn_utils import build_attn_metadata
from vllm_ascend.worker.v2.spec_decode.dflash.aclgraph import DFlashAclGraphManager
from vllm_ascend.worker.v2.spec_decode.dflash2.speculator import (
    _selector_walk_kernel_ascend,
)

cudagraph_module.build_attn_metadata = build_attn_metadata
speculator_module.DFlashCudaGraphManager = DFlashAclGraphManager

# Use Ascend's int32 random path with the upstream stable Gumbel transform
# and draft noise salt; keep the shared candidate sampler unchanged.
speculator2_module._selector_walk_kernel = _selector_walk_kernel_ascend

# TODO(vllm-project/vllm#65643): Remove _IN_DFLASH_INIT, _preserve_pcp_replace,
# _dflash_init_preserve_pcp, and the DFlashSpeculator.__init__/replace overrides
# once upstream vLLM keeps physical prefill_context_parallel_size in
# DFlashSpeculator.__init__.
_IN_DFLASH_INIT: ContextVar[bool] = ContextVar("_in_dflash_init", default=False)
_original_dflash_init = speculator_module.DFlashSpeculator.__init__
_original_dflash_replace = speculator_module.replace


def _preserve_pcp_replace(config: Any, **changes: Any) -> Any:
    """Keep physical PCP topology during DFlashSpeculator.__init__."""
    if (
        _IN_DFLASH_INIT.get()
        and isinstance(config, ParallelConfig)
        and changes.get("prefill_context_parallel_size") == 1
        and config.prefill_context_parallel_size > 1
    ):
        changes = {k: v for k, v in changes.items() if k != "prefill_context_parallel_size"}
    return _original_dflash_replace(config, **changes)


@wraps(_original_dflash_init)
def _dflash_init_preserve_pcp(self, vllm_config, device):
    token = _IN_DFLASH_INIT.set(True)
    try:
        _original_dflash_init(self, vllm_config, device)
    finally:
        _IN_DFLASH_INIT.reset(token)


speculator_module.DFlashSpeculator.__init__ = _dflash_init_preserve_pcp
speculator_module.replace = _preserve_pcp_replace

# TODO(vllm-project/vllm#65643): Drop the PCP override when vLLM handles replicated drafts.
_original_cached_get_attn_backend = selector_module._cached_get_attn_backend


@wraps(_original_cached_get_attn_backend, assigned=(*WRAPPER_ASSIGNMENTS, "cache_clear", "cache_info"))
def _cached_get_attn_backend(backend, attn_selector_config, *args, **kwargs):
    if is_replicated_draft_model_tag():
        if attn_selector_config.use_pcp:
            attn_selector_config = attn_selector_config._replace(use_pcp=False)
        # A dense FIA target and a FlashAttention draft can share a cache key,
        # including a C8 target and a floating-point draft with cache dtype auto.
        # TODO: Drop the bypass when identical keys always select the same backend
        # or vLLM distinguishes these routes in the cache.
        config = get_current_vllm_config_or_none()
        spec = config.speculative_config if config is not None else None
        if (
            spec is not None
            and is_flash_attn_draft(spec, backends.model_tag)
            and not attn_selector_config.use_mla
            and not attn_selector_config.use_sparse
            and not getattr(attn_selector_config, "use_compress", False)
        ):
            return _original_cached_get_attn_backend.__wrapped__(backend, attn_selector_config, *args, **kwargs)
    return _original_cached_get_attn_backend(backend, attn_selector_config, *args, **kwargs)


selector_module._cached_get_attn_backend = _cached_get_attn_backend

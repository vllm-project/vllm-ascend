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
from functools import wraps
from typing import Any

import vllm.v1.attention.selector as selector_module
import vllm.v1.worker.gpu.spec_decode.dflash.cudagraph as cudagraph_module
import vllm.v1.worker.gpu.spec_decode.dflash.speculator as speculator_module
import vllm.v1.worker.gpu.spec_decode.dflash2.speculator as speculator2_module
from vllm.config import ParallelConfig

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

# TODO(vllm-project/vllm#65643): Remove _ReplicatedDraftAwareBackendCache and
# the selector_module._cached_get_attn_backend override once upstream
# vllm/v1/attention/selector.py clears use_pcp for dflash_head/dspark_head.
_original_cached_get_attn_backend = selector_module._cached_get_attn_backend


class _ReplicatedDraftAwareBackendCache:
    """Clear use_pcp before backend cache lookup for replicated DFlash/DSpark drafts."""

    def __call__(
        self,
        backend,
        attn_selector_config,
        num_heads=None,
        *,
        _run_kv_cache_dtype=None,
    ):
        if getattr(attn_selector_config, "use_pcp", False) and is_replicated_draft_model_tag():
            attn_selector_config = attn_selector_config._replace(use_pcp=False)
        return _original_cached_get_attn_backend(
            backend,
            attn_selector_config,
            num_heads=num_heads,
            _run_kv_cache_dtype=_run_kv_cache_dtype,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(_original_cached_get_attn_backend, name)


selector_module._cached_get_attn_backend = _ReplicatedDraftAwareBackendCache()

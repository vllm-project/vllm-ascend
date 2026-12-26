# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
from __future__ import annotations

from collections.abc import Sequence

from vllm.v1.core.single_type_kv_cache_manager import KVCacheBlock, MambaManager

from vllm_ascend.utils import vllm_version_is

_original_get_num_blocks_to_allocate = MambaManager.get_num_blocks_to_allocate


class AscendMambaManager(MambaManager):
    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int | None = None,
        num_tokens_main_model: int | None = None,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
        num_prompt_tokens: int | None = None,
        retention_interval: int | None = None,
    ) -> int:
        if num_tokens_main_model is None:
            assert num_local_computed_tokens is not None
            num_tokens_main_model = num_local_computed_tokens
        # Include tokens this request already computed locally. New hit blocks
        # alone omit running-request state and round partial hits up to a full
        # block, either inventing an external load or hiding a real one.
        local_hit_tokens = (
            num_local_computed_tokens
            if num_local_computed_tokens is not None
            else len(new_computed_blocks) * self.block_size
        )
        retention_kwargs = (
            {}
            if vllm_version_is("0.35.0")
            else {"num_prompt_tokens": num_prompt_tokens, "retention_interval": retention_interval}
        )
        num_new_blocks = _original_get_num_blocks_to_allocate(
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
            **retention_kwargs,
        )
        # When external KV cache is loaded synchronously with new
        # tokens, allocate_new_computed_blocks() allocates one
        # extra block to hold the external cache content. Account
        # for it here so the free-capacity check is accurate.
        # (External tokens exist when total_computed_tokens exceeds
        # what local prefix-cache hits cover; sync loading when
        # num_tokens_main_model exceeds total_computed_tokens.)
        # vLLM #70743 includes the transferred state in new prefix-cache admissions.
        if not vllm_version_is("0.35.0") and self.prefix_caching and not self.req_to_blocks[request_id]:
            return num_new_blocks
        has_external_tokens = total_computed_tokens > local_hit_tokens
        has_new_scheduled_tokens = num_tokens_main_model > total_computed_tokens
        has_existing_blocks = bool(self.req_to_blocks.get(request_id))
        if not has_existing_blocks and has_external_tokens and has_new_scheduled_tokens:
            # one more block for external computed tokens
            num_new_blocks += 1
        return num_new_blocks


MambaManager.get_num_blocks_to_allocate = AscendMambaManager.get_num_blocks_to_allocate

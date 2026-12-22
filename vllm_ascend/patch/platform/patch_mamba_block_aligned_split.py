# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Materialize reusable recurrent checkpoints for external Store with local APC off."""

import functools
import inspect

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import get_reusable_prefix_length
from vllm.v1.request import Request

from vllm_ascend.patch.platform.patch_mamba_config import _get_sparse_index_kpool
from vllm_ascend.utils import get_mamba_cache_mode

_EXPECTED_PARAMETERS = (
    "self",
    "request",
    "num_new_tokens",
    "num_new_local_computed_tokens",
    "num_external_computed_tokens",
)

_original_mamba_block_aligned_split = Scheduler._mamba_block_aligned_split


def _uses_store_align(vllm_config) -> bool:
    return not vllm_config.cache_config.enable_prefix_caching and get_mamba_cache_mode(vllm_config) == "align"


_original_scheduler_init = Scheduler.__init__


@functools.wraps(_original_scheduler_init)
def _init_with_store_align(self: Scheduler, *args, **kwargs) -> None:
    _original_scheduler_init(self, *args, **kwargs)
    # External Store reuse needs checkpoint materialization even when local
    # HBM APC is disabled. Keep Core's cache and partial-hit policies intact.
    if self.has_mamba_layers and _uses_store_align(self.vllm_config):
        self.need_mamba_block_aligned_split = True
        # Core disables PP microbatch capping for block-aligned prefills.
        self.pp_microbatch_cap = None


Scheduler.__init__ = _init_with_store_align


@functools.wraps(_original_mamba_block_aligned_split)
def _mamba_block_aligned_split(
    self: Scheduler,
    request: Request,
    num_new_tokens: int,
    num_new_local_computed_tokens: int = 0,
    num_external_computed_tokens: int = 0,
) -> int:
    """Leave ordinary P/D and local prefix caching on the native scheduler."""
    if not _uses_store_align(self.vllm_config):
        return _original_mamba_block_aligned_split(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )
    kv_transfer_config = self.vllm_config.kv_transfer_config
    # Extra verifier or asynchronous output rows need an unsplit window.
    # Ordinary prefills must still stop at reusable checkpoints.
    num_computed_tokens = request.num_computed_tokens + num_new_local_computed_tokens + num_external_computed_tokens
    remaining_tokens = max(request.num_tokens - num_computed_tokens, 0)
    if (
        kv_transfer_config is not None
        and kv_transfer_config.is_kv_consumer
        and num_computed_tokens > 0
        and num_new_tokens > remaining_tokens
    ):
        return num_new_tokens

    if _get_sparse_index_kpool(self.vllm_config.model_config) is None:
        return _original_mamba_block_aligned_split(
            self, request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
        )
    if num_computed_tokens < max(request.num_prompt_tokens, request.num_tokens - 1):
        block_size = self.block_size
        last_cache_position = get_reusable_prefix_length(
            request.num_tokens, self.num_hash_lookahead_tokens, alignment_tokens=block_size
        )
        scheduled_end = num_computed_tokens + num_new_tokens
        if scheduled_end < last_cache_position:
            chunked_tokens = num_new_tokens // block_size * block_size
            if chunked_tokens > 0:
                num_new_tokens = chunked_tokens
        elif num_computed_tokens < last_cache_position < scheduled_end:
            num_new_tokens = last_cache_position - num_computed_tokens

        # AscendStore looks up complete, verified prompt pages for a
        # sparse-index hybrid. The speculative scheduler can stop one
        # page earlier, then skip over the pool's replay boundary. End
        # an ordinary prefill chunk there to materialize the actual
        # recurrent checkpoint before its scratch slot is relocated.
        if getattr(kv_transfer_config, "kv_role", None) == "kv_both":
            replay_boundary = max(request.num_prompt_tokens - 1, 0) // block_size * block_size
            if num_computed_tokens < replay_boundary < num_computed_tokens + num_new_tokens:
                num_new_tokens = replay_boundary - num_computed_tokens
    return num_new_tokens


current_parameters = tuple(inspect.signature(_original_mamba_block_aligned_split).parameters)
if current_parameters != _EXPECTED_PARAMETERS:
    raise RuntimeError(
        "Cannot apply the PD consumer Mamba split patch: unexpected "
        "Scheduler._mamba_block_aligned_split signature "
        f"{current_parameters}"
    )

Scheduler._mamba_block_aligned_split = _mamba_block_aligned_split

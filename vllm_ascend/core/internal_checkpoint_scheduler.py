# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.kv_cache_interface import get_mamba_prefill_checkpoint_position, is_mamba_prefill_checkpoint_valid
from vllm.v1.request import Request


class InternalCheckpointScheduler(AsyncScheduler):
    """Bypass the split on a full local APC prefill with a separate export slot."""

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        start = num_new_local_computed_tokens
        end = start + num_new_tokens
        block = self.cache_config.block_size
        # Core owns the target page and publishes the hash after the worker write.
        # Only bypass clipping when the entire remaining prompt fits this step.
        if (
            self.cache_config.enable_prefix_caching
            and self.hash_block_size == block
            and self.mamba_has_prefill_checkpoint_blocks
            and not self.mamba_partial_cache_hit
            and self.connector is None
            and not self.num_spec_tokens
            and not self.use_eagle_block_drop
            and not self.num_hash_lookahead_tokens
            and not num_external_computed_tokens
            and not request.num_computed_tokens
            and not request.has_encoder_inputs
            and not request.shared_prefix_boundary
            and end == request.num_prompt_tokens == request.num_tokens
            and self.block_size == block
            and start % block == 0
        ):
            pos = get_mamba_prefill_checkpoint_position(end, self.block_size, False, num_hash_lookahead_tokens=0)
            if is_mamba_prefill_checkpoint_valid(
                query_start=start,
                query_end=end,
                checkpoint_position=pos,
                hash_block_size=self.hash_block_size,
                mamba_block_size=block,
                checkpoint_alignment=self.mamba_prefill_checkpoint_alignment,
            ):
                return num_new_tokens
        return super()._mamba_block_aligned_split(
            request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
        )

# SPDX-License-Identifier: Apache-2.0
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request


class Scheduler310(Scheduler):
    """Keep cold GDN requests on the prefill path during speculative decode."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Run the split hook even without prefix caching. Preserve the original
        # flag for real cache alignment and leave upstream initialization intact.
        self._align_mamba_blocks = self.need_mamba_block_aligned_split
        if self.has_mamba_layers and self.num_spec_tokens:
            self.need_mamba_block_aligned_split = True

    def _mamba_block_aligned_split(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_local_computed_tokens: int = 0,
        num_external_computed_tokens: int = 0,
    ) -> int:
        # Upstream drops placeholder drafts when the split clips a padded
        # admission. GDN must initialize recycled state before any verification.
        if (
            num_new_tokens > 1
            and request.num_tokens == 1
            and request.num_computed_tokens == 0
            and num_new_local_computed_tokens == 0
            and num_external_computed_tokens == 0
        ):
            return 1
        if not self._align_mamba_blocks:
            return num_new_tokens
        return super()._mamba_block_aligned_split(
            request, num_new_tokens, num_new_local_computed_tokens, num_external_computed_tokens
        )


class AsyncScheduler310(AsyncScheduler, Scheduler310):
    """Use upstream async bookkeeping with the same cold admission rule."""

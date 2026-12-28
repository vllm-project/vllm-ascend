# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import ExecuteModelState


class TreeSamplingMixin:
    """Bind proposal verification to the live batch during sampling."""

    supports_sharded_verify = False
    tree_sampling_step: "ExecuteModelState | None" = None

    @contextmanager
    def tree_sampling(self, state: "ExecuteModelState"):
        """Keep the batch live across vLLM clearing execute_model_state and postprocessing."""
        assert self.tree_sampling_step is None
        self.tree_sampling_step = state
        try:
            yield
        finally:
            # The path is a view of reusable sampler scratch space.
            state.input_batch.tree_acceptance = None
            self.tree_sampling_step = None

    def custom_sampler(self, sampler):
        from vllm_ascend.worker.v2.spec_decode.tree.rejection_sampler import TreeRejectionSampler

        spec_config = self.vllm_config.speculative_config
        assert spec_config is not None
        return sampler, TreeRejectionSampler(
            sampler,
            spec_config,
            self.device,
            async_scheduling=self.vllm_config.scheduler_config.async_scheduling,
        )

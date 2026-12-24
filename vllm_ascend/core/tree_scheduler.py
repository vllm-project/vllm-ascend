# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Schedule the verification budget while the draft model still owns K steps."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_ascend.tree_config import TreeSpecDecodeConfig


class _TreeBudget:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tree = TreeSpecDecodeConfig.parse(self.vllm_config.additional_config["tree_spec_decode"])
        tree.validate_backend(self.vllm_config.speculative_config)
        # AsyncScheduler creates this many placeholders. Draft lookahead is
        # model-owned and must remain independent of the number of siblings.
        self.num_spec_tokens = tree.budget
        self._decode_step_tokens = 1 + self.num_spec_tokens + self.num_lookahead_tokens


class TreeScheduler(_TreeBudget, Scheduler):
    """Synchronous tree scheduler."""


class TreeAsyncScheduler(_TreeBudget, AsyncScheduler):
    """Asynchronous tree scheduler."""

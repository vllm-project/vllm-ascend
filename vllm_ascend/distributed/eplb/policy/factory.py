# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from vllm.distributed.eplb.policy import AbstractEplbPolicy, DefaultEplbPolicy

from vllm_ascend.ascend_config import StairConfig
from vllm_ascend.distributed.eplb.policy.deepinfer import DeepInferEplbPolicy
from vllm_ascend.distributed.eplb.policy.stair import StairEplbPolicy


def create_eplb_policy(policy: str, stair_config: StairConfig) -> AbstractEplbPolicy:
    """Create the configured Ascend EPLB policy."""
    if policy == "default":
        return DefaultEplbPolicy()
    if policy == "stair":
        return StairEplbPolicy(stair_config)
    if policy == "deepinfer":
        return DeepInferEplbPolicy()
    raise ValueError(f"Unsupported EPLB policy: {policy!r}")

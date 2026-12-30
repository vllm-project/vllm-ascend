# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

"""RFork loader guards for configurations with mutable model storage."""

from typing import Any


def mutable_weights_bypass_reason(vllm_config: Any, model_config: Any) -> str | None:
    """Return why RFork must not register weights that can later be replaced."""
    if any(
        bool(getattr(config, "enable_sleep_mode", False))
        for config in (model_config, getattr(vllm_config, "model_config", None))
    ):
        return "sleep mode"
    if getattr(vllm_config, "weight_transfer_config", None) is not None:
        return "online weight transfer (weight_transfer_config)"
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if parallel_config is not None and getattr(parallel_config, "enable_eplb", False):
        return "EPLB (enable_eplb)"
    # A draft may rotate weights in place after RFork publishes the seed.
    # A receiver would then apply the same rotation a second time.
    spec_config = getattr(vllm_config, "speculative_config", None)
    if model_config is not None and model_config is getattr(spec_config, "draft_model_config", None):
        from vllm_ascend.utils import get_rotation_path

        if get_rotation_path(vllm_config) is not None:
            return "QuaRot draft weight alignment"
    return None

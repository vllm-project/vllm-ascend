# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 construction components."""


def is_v41_target(model_config) -> bool:
    """Use the architecture selected by vLLM, excluding DSpark drafts."""
    return getattr(model_config, "architecture", None) in (
        "DeepseekV41ForCausalLM",
        "DeepseekV41ForConditionalGeneration",
    )


def bounded_replay_enabled(cache_config) -> bool:
    # Older vLLM releases do not expose the switch.
    return bool(getattr(cache_config, "swa_bounded_replay", False))

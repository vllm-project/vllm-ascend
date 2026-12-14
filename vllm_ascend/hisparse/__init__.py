# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Shared HiSparse cache operations, layouts and Core backend integration."""


def avsg_enabled(config) -> bool:
    """Older vLLM Core releases do not expose the opt-in flag."""
    return getattr(config, "enable_avsg", False)

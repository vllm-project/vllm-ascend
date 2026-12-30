# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend Engram for DeepSeek V4.1.

``hash_state`` computes n-gram hashes, ``common`` provides gating helpers,
and ``npu`` implements device lookups."""

from .common import engram_enabled, engram_gate
from .npu import engram_cpu_offload

__all__ = [
    "engram_cpu_offload",
    "engram_enabled",
    "engram_gate",
]

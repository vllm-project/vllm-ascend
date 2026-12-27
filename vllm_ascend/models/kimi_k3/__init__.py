# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3/K3.1 models and cache planning."""

CACHE_REUSE_MODEL_TYPES = ("kimi_linear",)


def get_cache_reuse_policy():
    from .cache_reuse import KIMI_K3_CACHE_REUSE_POLICY

    return KIMI_K3_CACHE_REUSE_POLICY

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


def get_cache_reuse_policy():
    from .cache_reuse import GLM_CACHE_REUSE_POLICY

    return GLM_CACHE_REUSE_POLICY

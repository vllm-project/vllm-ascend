# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project


def get_cache_reuse_policy():
    from .cache_reuse import DEEPSEEK_V4_CACHE_REUSE_POLICY

    return DEEPSEEK_V4_CACHE_REUSE_POLICY

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

CACHE_REUSE_MODEL_TYPES = ("glm5_next", "glm5_next_text", "glm_moe_dsa")


def get_cache_reuse_policy():
    from .cache_reuse import GLM_CACHE_REUSE_POLICY

    return GLM_CACHE_REUSE_POLICY

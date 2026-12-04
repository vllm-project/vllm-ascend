# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Keep Ascend on vLLM's FX-based AOT cache instead of Inductor artifacts."""

import vllm.envs as envs


def _disable_mega_aot_artifact() -> bool:
    return False


def _apply_patch() -> None:
    # Mega artifacts require Inductor's serialize()/deserialize() contract.
    # AscendCompiler returns other callables, which vLLM silently omits when
    # saving a mega artifact. Reload then binds the missing subgraphs to None.
    # Override the existing getter so both cache hashing and save/load agree,
    # including when the upstream switch is explicitly enabled. Ordinary AOT
    # caching and ACL Graph capture retain their existing settings.
    if "VLLM_USE_MEGA_AOT_ARTIFACT" not in envs.environment_variables:
        return
    envs.environment_variables["VLLM_USE_MEGA_AOT_ARTIFACT"] = _disable_mega_aot_artifact
    # Normally installed before env caching; also handle an already cached
    # getter, without disabling vLLM's environment cache for subsequent reads.
    cache_clear = getattr(envs.__getattr__, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()


_apply_patch()

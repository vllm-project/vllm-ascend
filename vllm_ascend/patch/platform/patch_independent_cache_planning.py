# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reserve fixed draft-pool backing with the released vLLM 0.34 planner.

This startup-only bridge leaves the installed vLLM sources untouched. Remove
it once supported vLLM releases expose a fixed-pool budget hook to builders.
"""

from __future__ import annotations

import inspect
import sys
import textwrap

from vllm.v1.core import kv_cache_planning

from vllm_ascend.core.cache_pool_planning import rewrite_fixed_pool_planning


def _fixed_pool_bytes(builder, config, groups) -> int:
    hook = getattr(builder, "_get_fixed_pool_bytes", None)
    return hook(config, groups) if hook is not None else 0


def _install_planning_patch() -> None:
    original = kv_cache_planning.get_kv_cache_configs
    source = getattr(original, "_ascend_source", None)
    if source is None:
        source = textwrap.dedent(inspect.getsource(original))
    patched_source = rewrite_fixed_pool_planning(source)
    if patched_source == source:
        return
    namespace = dict(original.__globals__)
    namespace["_ascend_fixed_pool_bytes"] = _fixed_pool_bytes
    exec(compile(patched_source, original.__code__.co_filename, "exec"), namespace)
    patched = namespace[original.__name__]
    patched._ascend_source = patched_source
    kv_cache_planning.get_kv_cache_configs = patched
    for name in ("vllm.v1.engine.core", "vllm.v1.core.kv_cache_utils"):
        module = sys.modules.get(name)
        if module is not None and getattr(module, "get_kv_cache_configs", None) is original:
            module.get_kv_cache_configs = patched


_install_planning_patch()

#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Carry the metadata Ascend's config builder attaches to the scheduler's KV cache config."""

import sys
from copy import deepcopy
from dataclasses import fields

import vllm.v1.core.kv_cache_planning as _planning


def _with_builder_attributes(plan_kv_cache):
    """Make ``plan_kv_cache`` attach to the scheduler's config what the builder attached to a worker's.

    ``AscendKVCacheConfigBuilder`` attaches ``kv_transfer_config`` and the DSpark
    group ids to the configs it materializes, and the scheduler's coordinator and
    connectors read them. Before vLLM #71176 the scheduler's config was a deep
    copy of worker 0's and carried them along. Since #71176 planning builds that
    config itself, so the attributes of the first worker's config are copied
    onto it. Its fields are not: they describe that worker's stage. Neither are
    values the class declares, such as cached properties.
    """

    def plan_kv_cache_with_builder_attributes(*args, **kwargs):
        scheduler_config, worker_configs = plan_kv_cache(*args, **kwargs)
        if worker_configs:
            config_type = type(scheduler_config)
            declared = set(dir(config_type)) | {field.name for field in fields(config_type)}
            for name, value in vars(worker_configs[0]).items():
                if name not in declared:
                    setattr(scheduler_config, name, deepcopy(value))
        return scheduler_config, worker_configs

    return plan_kv_cache_with_builder_attributes


def apply_patch() -> None:
    plan_kv_cache = getattr(_planning, "plan_kv_cache", None)
    if plan_kv_cache is None:
        # vLLM before #71176 copies worker 0's config, attributes included.
        return
    patched = _with_builder_attributes(plan_kv_cache)
    _planning.plan_kv_cache = patched
    # The engine core binds the planner by name. A module still importing it
    # binds the patched ``_planning.plan_kv_cache``; a complete one needs the
    # binding replaced.
    engine_core = sys.modules.get("vllm.v1.engine.core")
    if engine_core is not None and hasattr(engine_core, "EngineCore"):
        engine_core.plan_kv_cache = patched  # type: ignore[attr-defined]


apply_patch()

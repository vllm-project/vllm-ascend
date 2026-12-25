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

"""Leaf constants for the runtime-config control plane.

Import-cycle-free by construction: this module must stay dependency-free
(stdlib-only, no ``vllm_ascend`` imports). Detector modules import their
knobs from HERE instead of :mod:`_defaults` — ``_defaults`` bottom-imports
``detector_catalog``, which imports every detector, so any detector that
imported ``_defaults`` could not be imported directly as a process's first
``vllm_ascend`` module (circular import, latent since the catalog wiring).

``_defaults`` re-exports these names for backward compatibility.
"""

# Startup-only / internal knobs (not exposed in runtime_config.json).
HOT_RELOAD_INTERVAL_SECONDS: float = 3.0
ACTION_QUEUE_MAX_SIZE: int = 64
DUMP_FREE_HEADROOM_BYTES: int = 5 * 1024 * 1024 * 1024
SPEC_SHORT_LOG_INTERVAL_SECONDS: float = 2.0
LOGITS_FINITE_DEFERRED_QUEUE_MAX: int = 256

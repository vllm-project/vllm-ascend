#
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

"""Leaf constants for runtime_config internals.

These knobs are consumed by ``runtime_guard`` detector / action modules at
import time. They must live in a module that imports nothing from
``runtime_config`` or ``runtime_guard`` so the detector catalog can import
detector classes (which import these constants) without creating a module
cycle (deep-import-first crashes, e.g. importing
``runtime_guard.detector.rare_chars`` before ``runtime_config``).
"""

from __future__ import annotations

# Startup-only / internal knobs (not exposed in runtime_config.json).
HOT_RELOAD_INTERVAL_SECONDS: float = 3.0
ACTION_QUEUE_MAX_SIZE: int = 64
DUMP_FREE_HEADROOM_BYTES: int = 5 * 1024 * 1024 * 1024
SPEC_SHORT_LOG_INTERVAL_SECONDS: float = 2.0
LOGITS_FINITE_DEFERRED_QUEUE_MAX: int = 256

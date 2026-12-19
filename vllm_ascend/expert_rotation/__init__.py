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
"""Compatibility imports for the original K31 entry point."""

from vllm_ascend.expert_rotation.config import ExpertRotationConfig

__all__ = [
    "ExpertRotationConfig",
    "ExpertRotationManager",
    "get_expert_rotation_manager",
    "has_expert_rotation_manager",
    "maybe_init_expert_rotation_manager",
    "rotation_split_apply",
]


def __getattr__(name: str):
    # AscendConfig is imported during platform discovery, before torch_npu.
    if name == "rotation_split_apply":
        from .split_apply import rotation_split_apply

        return rotation_split_apply
    if name in __all__:
        from . import manager

        return getattr(manager, name)
    raise AttributeError(name)

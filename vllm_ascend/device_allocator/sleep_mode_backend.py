#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#
"""Ascend implementation of the upstream sleep-mode backend interface."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager

from vllm.device_allocator.sleep_mode_backend import CuMemBackend, SleepModeBackendFactory

from vllm_ascend.device_allocator.camem import CaMemAllocator


class CaMemBackend(CuMemBackend):
    """Default Ascend backend.

    Wraps the platform sleep-mode allocator, `CaMemAllocator` on Ascend.
    Suspend offloads per-allocation between NPU and host.
    """

    def __init__(self, allocator: Callable[[], CaMemAllocator] | None = None) -> None:
        super().__init__()
        self._staged_final: bool | None = None
        self._allocator = allocator or CaMemAllocator.get_instance

    def suspend(self, discardable: Collection[int] = (), *, resident_tags: tuple[str, ...] = ()) -> None:
        self._state = "SUSPENDED"
        allocator = self._allocator()
        offload_tags = ("weights", "runtime", "cudagraph")
        if resident_tags:
            allocations = (
                (ptr, data) for ptr, data in allocator.pointer_to_data.items() if data.tag not in resident_tags
            )
            allocator.sleep_allocations(allocations, offload_tags, discardable)
        else:
            allocator.sleep(offload_tags, discardable)

    def resume(self, tags: list[str] | None = None) -> None:
        self._state = "RESUMING"
        self._allocator().wake_up(tags)
        if self._staged_final and any(data.is_asleep for data in self._allocator().pointer_to_data.values()):
            raise RuntimeError("CaMem still has asleep allocations after staged resume")
        if self._staged_final is None:
            self._state = "RUNNING"

    @contextmanager
    def staged_resume(self, *, final: bool) -> Iterator[None]:
        """Publish readiness after all work in the final restore step succeeds."""
        self._state = "RESUMING"
        self._staged_final = final
        try:
            yield
            if final:
                self._state = "RUNNING"
        finally:
            self._staged_final = None

    def discard(self, tags: tuple[str, ...]) -> None:
        self._state = "SUSPENDED"
        self._allocator().discard(tags)

    @classmethod
    def preserves_communicators(cls) -> bool:
        # HCCL groups survive unless sleep_mode_extra_cleanup destroys them.
        try:
            from vllm_ascend.ascend_config import get_ascend_config

            rl_config = get_ascend_config().rl_config
        except RuntimeError:
            return False
        return not (getattr(rl_config, "enabled", False) and getattr(rl_config, "sleep_mode_extra_cleanup", False))


# Register at import time, mirroring the upstream built-in backend.
SleepModeBackendFactory.register_backend(
    "camem",
    "vllm_ascend.device_allocator.sleep_mode_backend",
    "CaMemBackend",
)

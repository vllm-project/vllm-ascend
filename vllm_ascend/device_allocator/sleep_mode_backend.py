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

from collections.abc import Callable, Iterator
from contextlib import contextmanager

from vllm.device_allocator.sleep_mode_backend import CuMemBackend, SleepModeBackendFactory

from vllm_ascend.device_allocator.camem import CaMemAllocator


class CaMemBackend(CuMemBackend):
    """Ascend sleep-mode backend using CaMemAllocator through the upstream hooks."""

    def __init__(self, allocator: Callable[[], CaMemAllocator] | None = None) -> None:
        super().__init__()
        self._allocator = allocator or CaMemAllocator.get_instance
        self._after_resume: Callable[[], None] | None = None

    def _get_allocator(self) -> CaMemAllocator:
        return self._allocator()

    @contextmanager
    def after_resume(self, callback: Callable[[], None]) -> Iterator[None]:
        """Run a worker-local callback after remapping, before upstream registers KV."""
        previous = self._after_resume
        self._after_resume = callback
        try:
            yield
        finally:
            self._after_resume = previous

    def resume(self, tags: list[str] | None = None) -> None:
        super().resume(tags)
        if self._after_resume is not None:
            self._after_resume()


# Register at import time, mirroring the upstream built-in backend.
SleepModeBackendFactory.register_backend(
    "camem",
    "vllm_ascend.device_allocator.sleep_mode_backend",
    "CaMemBackend",
)

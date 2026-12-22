# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Cache store interface for the encoder cache.

The interface is storage-agnostic: a store persists opaque values under
string keys. The default memcache-backed store lives in the ``similarity``
subpackage.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class CacheStore(ABC):
    """Persist values for a cache matcher."""

    @abstractmethod
    def put(self, key: str, value: Any) -> bool:
        """Persist ``value`` under ``key``."""

    @abstractmethod
    def shutdown(self) -> None:
        """Release resources."""

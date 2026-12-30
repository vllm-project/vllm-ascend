"""Startup configuration for heterogeneous KV conversion staging buffers.

The staging pool is sized once per worker at registration time, so every value
must be known before the first transfer.  Keeping the parsing here (standard
library only) lets the connector validate the configuration while the engine is
still starting, instead of failing on the first remote READ.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

HETEROGENEOUS_CONFIG_KEY = "heterogeneous"

DEFAULT_STAGING_BUFFER_COUNT = 8
DEFAULT_STAGING_BATCH_BLOCKS = 64
MAX_STAGING_BUFFER_COUNT = 32
MAX_STAGING_BATCH_BLOCKS = 512

_KEY_BUFFER_COUNT = "staging_buffer_count"
_KEY_BATCH_BLOCKS = "staging_batch_blocks"
_KNOWN_KEYS = (_KEY_BUFFER_COUNT, _KEY_BATCH_BLOCKS)


def _bounded_int(section: Mapping[str, Any], key: str, default: int, minimum: int, maximum: int) -> int:
    if key not in section:
        return default
    value = section[key]
    # ``bool`` is an ``int`` subclass, and JSON floats such as ``8.0`` must not
    # be silently truncated: both indicate a malformed configuration.
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{HETEROGENEOUS_CONFIG_KEY}.{key} must be an integer, got {value!r}")
    if not minimum <= value <= maximum:
        raise ValueError(f"{HETEROGENEOUS_CONFIG_KEY}.{key} must be within [{minimum}, {maximum}], got {value}")
    return value


@dataclass(frozen=True)
class HeterogeneousStagingConfig:
    """Bounded staging pool sizing for one worker."""

    buffer_count: int = DEFAULT_STAGING_BUFFER_COUNT
    batch_blocks: int = DEFAULT_STAGING_BATCH_BLOCKS

    @property
    def effective_batch_blocks(self) -> int:
        """Blocks converted per staging batch.

        A single buffer takes the global lock and synchronizes the caller's
        stream, so it must convert one block at a time; batching more would
        overflow a buffer that was sized for a single block.
        """
        return 1 if self.buffer_count == 1 else self.batch_blocks

    @classmethod
    def from_extra_config(cls, extra_config: Mapping[str, Any] | None) -> HeterogeneousStagingConfig:
        section = (extra_config or {}).get(HETEROGENEOUS_CONFIG_KEY)
        if section is None:
            return cls()
        if not isinstance(section, Mapping):
            raise ValueError(f"{HETEROGENEOUS_CONFIG_KEY} must be a JSON object, got {section!r}")
        unknown = sorted(set(section) - set(_KNOWN_KEYS))
        if unknown:
            raise ValueError(f"Unknown {HETEROGENEOUS_CONFIG_KEY} keys: {', '.join(unknown)}")
        return cls(
            buffer_count=_bounded_int(
                section, _KEY_BUFFER_COUNT, DEFAULT_STAGING_BUFFER_COUNT, 1, MAX_STAGING_BUFFER_COUNT
            ),
            batch_blocks=_bounded_int(
                section, _KEY_BATCH_BLOCKS, DEFAULT_STAGING_BATCH_BLOCKS, 1, MAX_STAGING_BATCH_BLOCKS
            ),
        )

from __future__ import annotations

from typing import Any, Protocol


class GvaBatch(Protocol):
    """Layerwise transfers using shared addresses and explicit leases."""

    def batch_is_readable(self, keys: list[str]) -> list[bool]: ...

    def batch_get_key_info(self, keys: list[str]) -> list[Any] | None: ...

    def batch_alloc(self, keys: list[str], sizes: list[int], lease_ttl_ms: int = 0) -> list[int]: ...

    def batch_add_lease(self, keys: list[str], lease_ttl_ms: int = 0) -> list[int]: ...

    def batch_remove_lease(self, keys: list[str]) -> int: ...

    def batch_write_finish(self, keys: list[str], results: list[int]) -> list[int]: ...


class BlockKeyBatch(Protocol):
    """Layerwise transfers using sessions for keyed block objects."""

    def batch_is_readable(self, keys: list[str]) -> list[bool]: ...

    def validate_layerwise_support(self) -> None: ...

    def batch_put_start(self, keys: list[str], sizes: list[int]) -> list[int]: ...

    def batch_copy_put(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_dst_offsets: list[list[int]],
    ) -> list[int]: ...

    def batch_commit(self, keys: list[str]) -> list[int]: ...

    def batch_revoke(self, keys: list[str]) -> list[int]: ...

    def batch_get_start(self, keys: list[str]) -> list[int]: ...

    def batch_copy_get(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_src_offsets: list[list[int]],
    ) -> list[int]: ...

    def batch_get_end(self, keys: list[str]) -> int: ...

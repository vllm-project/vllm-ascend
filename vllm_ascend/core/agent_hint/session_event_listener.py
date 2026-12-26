from typing import Protocol

from vllm.v1.core.kv_cache_utils import BlockHash


class SessionEventListener(Protocol):
    """Listener protocol for session-aware manager events."""

    def on_session_blocks_protected(
        self,
        session_id,
        block_hashes: list[BlockHash],
    ) -> None: ...

    def on_session_evicted(
        self,
        session_id,
        block_hashes: list[BlockHash],
    ) -> None: ...

    def on_context_management_offload(
        self,
        block_hashes: list[BlockHash] = None,
    ) -> None: ...

    def on_session_blocks_allocated(
        self,
        session_id: str | None,
        block_hashes: list[BlockHash],
    ) -> None: ...

    def on_session_cache_hit(
        self,
        session_id: str | None = None,
        block_id: int | None = None,
        block_hash: BlockHash | None = None,
    ) -> None: ...

    def on_context_management_prefetch(
        self,
        session_id: str | None = None,
        block_hashes: list[BlockHash] = None,
    ) -> bool: ...

    def on_session_ttl_expired(
        self,
        session_id: str | None = None,
        block_hashes: list[BlockHash] | None = None,
    ) -> int: ...

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import resolve_backend

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import Backend


@dataclass(frozen=True)
class KVPoolProfile:
    """Resolved backend and transfer mode, independent of rank-local KV layout."""

    use_layerwise: bool
    backend_name: str
    backend_class: type[Backend] | None
    plane_kind: str | None

    @classmethod
    def from_config(cls, extra_config: Mapping[str, Any], use_layerwise: bool) -> KVPoolProfile:
        backend_name, backend_class = resolve_backend(extra_config)
        plane_kind = backend_class.layerwise_data_plane if backend_class is not None else None
        if use_layerwise and plane_kind not in ("block_key", "gva"):
            raise ValueError(
                f"Backend {backend_name!r} does not support layerwise KV pooling: "
                f"unsupported layerwise_data_plane={plane_kind!r}"
            )
        return cls(use_layerwise, backend_name, backend_class, plane_kind)

    @property
    def supports_block_key_layerwise(self) -> bool:
        return self.plane_kind == "block_key"

    @property
    def supports_gva_layerwise(self) -> bool:
        return self.plane_kind == "gva"

    @property
    def use_block_key_layerwise(self) -> bool:
        return self.use_layerwise and self.supports_block_key_layerwise

    @property
    def use_layerwise_transfer(self) -> bool:
        return self.use_layerwise and self.supports_gva_layerwise

    def uses_hybrid(self, use_hybrid: bool, kv_cache_groups: Sequence[object] | None) -> bool:
        return use_hybrid or (self.use_block_key_layerwise and kv_cache_groups is not None and len(kv_cache_groups) > 1)

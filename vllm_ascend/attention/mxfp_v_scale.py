# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any
from weakref import proxy

import torch

if TYPE_CHECKING:
    from vllm.v1.worker.extensible_kv_cache import ExtensibleKVCache

_initial_cache: ContextVar["ExtensibleKVCache | None"] = ContextVar("initial_mxfp_cache", default=None)


@contextmanager
def mxfp_initial_binding(cache: "ExtensibleKVCache | None") -> Iterator[None]:
    """Limit initial scale writes to mapped pages while binding full-size capture views."""
    token = _initial_cache.set(cache)
    try:
        yield
    finally:
        _initial_cache.reset(token)


def mxfp_v_scale_reciprocal(scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Decode the E8M0 bytes into the reciprocal used by dense V quantization."""
    return (1 / torch.exp2(scale.to(torch.float32) - 127)).to(dtype)


def fill_mxfp_v_scale_cache(value_scale: torch.Tensor, value_scale_cache: torch.Tensor) -> None:
    """Broadcast V's static per-channel E8M0 scale over its whole paged cache.

    ``value_scale`` is the checkpoint's flat ``(num_kv_heads * head_dim,)``
    E8M0 byte vector, ``value_scale_cache`` the PA_NZ 6-D cache
    ``[num_blocks, num_kv_heads, head_dim // 16, block_size // 64, 16, 2]``.
    Reshaping the source to ``(num_kv_heads, head_dim // 16, 1, 16, 1)`` lines
    its channel axis up with the cache's fragment split and lets the block,
    token-group and even/odd axes broadcast. Head count and V head dim are
    read from the cache so a model whose V head dim differs from Q/K's stays
    correct. Fill the whole cache at allocation, then refill only newly
    assigned physical pages before attention. Hybrid Mamba groups can
    overwrite these bytes while they own a page; static checkpoint scales
    do not imply a permanent value in shared backing storage.
    """
    value_scale_cache.copy_(_scale_view(value_scale, value_scale_cache))


def _scale_view(scale: torch.Tensor, pages: torch.Tensor) -> torch.Tensor:
    return scale.view(1, pages.shape[1], pages.shape[2], 1, pages.shape[4], 1)


def _is_mxfp_cache(kv_cache: object) -> bool:
    return isinstance(kv_cache, (tuple, list)) and len(kv_cache) == 4


# TODO(vllm-project/vllm-ascend#24634): Remove the dense page refills once
# quant_flash_attn can consume the static per-channel scale directly.
class MXFPVScale:
    """Static calibration for one bound attention layer.

    Resolve device tensors from the layer so clearing its KV cache also releases
    the pages. Only the calibration snapshot survives a KV- or weights-only sleep.
    """

    shared_pages = True
    cache_component = 3

    def __init__(self, layer: Any) -> None:
        self.layer = proxy(layer)
        self.value_scale_cpu = self.value_scale.detach().to(device="cpu", copy=True)

    @classmethod
    def bind(cls, layer: Any, kv_cache: tuple[torch.Tensor, ...] | torch.Tensor) -> None:
        """Keep the previous binding intact until the new V-scale pages are filled."""
        if not _is_mxfp_cache(kv_cache):
            raise ValueError("MXFP requires K/V and two scale caches")
        # Only the owner snapshots calibration and writes shared pages.
        if not getattr(layer, "kv_sharing_target_layer_name", None):
            state = cls(layer)
            pages = state._pages(kv_cache)
            # The final bind receives committed views and fills them in full.
            if (cache := _initial_cache.get()) is not None:
                ratio, remainder = divmod(pages.shape[0], cache.capacity_blocks)
                if not ratio or remainder:
                    raise ValueError("MXFP scale pages must cover whole KV cache blocks.")
                pages = pages[: cache.num_committed_blocks * ratio]
            fill_mxfp_v_scale_cache(state.value_scale, pages)
            layer.mxfp_v_scale = state

        layer.kv_cache = kv_cache
        # Aliases must also exclude the static component from block zeroing.
        layer.static_kv_cache_components = (cls.cache_component,)

    @property
    def is_bound(self) -> bool:
        return _is_mxfp_cache(self.layer.kv_cache)

    @property
    def value_scale(self) -> torch.Tensor:
        return self.layer.v_cache_scale

    def _pages(self, cache: tuple[torch.Tensor, ...] | torch.Tensor) -> torch.Tensor:
        return cache[self.cache_component]

    @property
    def value_scale_cache(self) -> torch.Tensor:
        return self._pages(self.layer.kv_cache)

    def refresh(self, kv_resident: bool) -> None:
        snapshot = self.value_scale.detach().to(device="cpu", copy=True)
        if kv_resident:
            if not torch.equal(snapshot, self.value_scale_cpu):
                raise RuntimeError("Cannot change dense C8 MXFP V scales while the KV cache is resident.")
        elif bool((snapshot != 0).all()):
            self.value_scale_cpu = snapshot
        elif not snapshot.any():
            self.restore_weights()

    def restore_weights(self) -> None:
        self.value_scale.copy_(self.value_scale_cpu)
        # Level-2 sleep can discard the dense quantizer's derived parameter too.
        reciprocal = getattr(self.layer, "v_cache_scale_float_reciprocal", None)
        if reciprocal is not None:
            reciprocal.copy_(mxfp_v_scale_reciprocal(self.value_scale, reciprocal.dtype))

    def restore_cache(self) -> None:
        pages = self.value_scale_cache
        fill_mxfp_v_scale_cache(self.value_scale_cpu.to(device=pages.device), pages)

    def refill_pages(self, indices: torch.Tensor) -> None:
        # A zeroer can outlive the cache views detached by clear_layer_kv_caches.
        if not self.is_bound:
            return
        pages = self.value_scale_cache
        source = _scale_view(self.value_scale, pages)
        pages[indices] = source.expand(indices.numel(), *pages.shape[1:])


class QSAMXFPVScale(MXFPVScale):
    """Restore QSA's dedicated scale pages and refresh its reciprocal on weight updates."""

    shared_pages = False

    @property
    def value_scale(self) -> torch.Tensor:
        return self.layer.attn.v_cache_scale

    def _pages(self, cache: tuple[torch.Tensor, ...] | torch.Tensor) -> torch.Tensor:
        return self.layer._v_scale_view(cache)

    def refresh(self, kv_resident: bool) -> None:
        snapshot = self.value_scale.detach().to(device="cpu", copy=True)
        if not torch.equal(snapshot, self.value_scale_cpu):
            self.layer._refresh_mxfp_v_scale(kv_resident)
            self.value_scale_cpu.copy_(self.value_scale)


def bound_mxfp_v_scales(layers: Iterable[Any]) -> Iterator[MXFPVScale]:
    for layer in layers:
        state = getattr(layer, "mxfp_v_scale", None)
        if isinstance(state, MXFPVScale) and state.is_bound:
            yield state


def restore_mxfp_v_scales(layers: Iterable[Any], tags: list[str] | None) -> None:
    """Restore weights and KV scale pages only for the pools being woken."""
    scales = list(bound_mxfp_v_scales(layers))
    if tags is None or "weights" in tags:
        for scale in scales:
            scale.restore_weights()
    if tags is None or "kv_cache" in tags:
        for scale in scales:
            scale.restore_cache()


def refresh_mxfp_v_scales(layers: Iterable[Any], *, kv_resident: bool) -> None:
    """Publish calibration changes after either weight update path."""
    for scale in bound_mxfp_v_scales(layers):
        scale.refresh(kv_resident=kv_resident)


class MXFPScalePages:
    """Shared packet layouts that need static V scales restored on block reuse."""

    def __init__(self, layers: Iterable[Any], num_blocks: int) -> None:
        self.num_blocks = num_blocks
        self.layouts: dict[tuple[torch.device, int], list[MXFPVScale]] = {}
        if num_blocks <= 0:
            return
        for state in bound_mxfp_v_scales(layers):
            if state.shared_pages:
                pages = state.value_scale_cache
                ratio, remainder = divmod(pages.shape[0], num_blocks)
                assert ratio > 0 and remainder == 0
                self.layouts.setdefault((pages.device, ratio), []).append(state)

    def validate(self, block_ids: list[int]) -> None:
        low, high = min(block_ids), max(block_ids)
        if low < 0 or high >= self.num_blocks:
            bad = low if low < 0 else high
            raise IndexError(f"C8 physical block ID out of range: {bad} (num_blocks={self.num_blocks})")

    def refill(self, block_ids: list[int]) -> None:
        for (device, ratio), states in self.layouts.items():
            indices = torch.tensor(block_ids, dtype=torch.long, device=device)
            if ratio != 1:
                indices = (indices[:, None] * ratio + torch.arange(ratio, device=device)).flatten()
            for state in states:
                state.refill_pages(indices)

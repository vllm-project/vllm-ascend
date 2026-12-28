# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections.abc import Iterable, Iterator
from typing import Any
from weakref import proxy

import torch
from vllm.triton_utils import tl, triton

_MAX_REFILL_GRID_PROGRAMS = 65535


def _max_refill_programs() -> int:
    from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

    try:
        init_device_properties_triton()
        return min(get_vectorcore_num(), _MAX_REFILL_GRID_PROGRAMS)
    except Exception:
        return _MAX_REFILL_GRID_PROGRAMS


@triton.jit(do_not_specialize=("num_indices",))
def _refill_mxfp_v_scale_pages_kernel(
    raw_pages_ptr,
    template_ptr,
    indices_ptr,
    num_indices,
    stride_page,
    page_bytes,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for idx in range(pid, num_indices, num_programs):
        page_id = tl.load(indices_ptr + idx).to(tl.int64)
        base = raw_pages_ptr + page_id * stride_page
        for start in range(0, page_bytes, BLOCK_SIZE):
            offs = start + tl.arange(0, BLOCK_SIZE)
            mask = offs < page_bytes
            vals = tl.load(template_ptr + offs, mask=mask)
            tl.store(base + offs, vals, mask=mask)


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
        self._page_template: torch.Tensor | None = None

    def _capture_page_template(self, kv_cache: tuple[torch.Tensor, ...] | torch.Tensor) -> None:
        raw_pages = kv_cache[self.cache_component]
        if (
            raw_pages.ndim >= 2
            and raw_pages.shape[0] > 0
            and raw_pages[:1].is_contiguous()
            and raw_pages.dtype == torch.uint8
        ):
            self._page_template = raw_pages[0].detach().clone().contiguous().view(-1)
        else:
            self._page_template = None

    @classmethod
    def bind(cls, layer: Any, kv_cache: tuple[torch.Tensor, ...] | torch.Tensor) -> None:
        """Keep the previous binding intact until the new V-scale pages are filled."""
        if not _is_mxfp_cache(kv_cache):
            raise ValueError("MXFP requires K/V and two scale caches")
        # Only the owner snapshots calibration and writes shared pages.
        if not getattr(layer, "kv_sharing_target_layer_name", None):
            state = cls(layer)
            fill_mxfp_v_scale_cache(state.value_scale, state._pages(kv_cache))
            state._capture_page_template(kv_cache)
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
            self._page_template = None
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
        self._capture_page_template(self.layer.kv_cache)

    def refill_pages(self, indices: torch.Tensor) -> None:
        # A zeroer can outlive the cache views detached by clear_layer_kv_caches.
        if not self.is_bound or indices.numel() == 0:
            return
        raw_pages = self.layer.kv_cache[self.cache_component]
        if (
            self._page_template is not None
            and raw_pages.device.type == "npu"
            and raw_pages.ndim >= 2
            and raw_pages[:1].is_contiguous()
            and raw_pages.dtype == torch.uint8
            and self._page_template.device == raw_pages.device
            and self._page_template.numel() == raw_pages[0].numel()
        ):
            num_indices = indices.numel()
            page_bytes = self._page_template.numel()
            block_size = min(4096, triton.next_power_of_2(page_bytes))
            num_programs = min(num_indices, _max_refill_programs())
            _refill_mxfp_v_scale_pages_kernel[(num_programs,)](
                raw_pages,
                self._page_template,
                indices,
                num_indices,
                raw_pages.stride(0),
                page_bytes,
                BLOCK_SIZE=block_size,
            )
            return
        pages = self.value_scale_cache
        source = _scale_view(self.value_scale, pages)
        pages[indices] = source.expand(indices.numel(), *pages.shape[1:])


class QSAMXFPVScale(MXFPVScale):
    """Restore QSA's scale pages and refresh its reciprocal on weight updates."""

    @property
    def value_scale(self) -> torch.Tensor:
        return self.layer.attn.v_cache_scale

    def _pages(self, cache: tuple[torch.Tensor, ...] | torch.Tensor) -> torch.Tensor:
        return self.layer._v_scale_view(cache)

    def refresh(self, kv_resident: bool) -> None:
        snapshot = self.value_scale.detach().to(device="cpu", copy=True)
        # Initial load normalizes zero-absmax bytes to E8M0 scale 1 (127).
        # Compare normalized bytes so reloading an unchanged checkpoint with
        # raw zeros does not falsely trip the resident-cache guard.
        normalized = snapshot.masked_fill(snapshot == 0, 127)
        if torch.equal(normalized, self.value_scale_cpu):
            if not torch.equal(snapshot, normalized):
                self.value_scale.copy_(normalized)
            return
        if kv_resident:
            raise RuntimeError(
                "Cannot change QSA MXFP V scales while the KV cache is resident in shared pages. "
                "Suspend the KV cache before updating weights and wake it afterwards."
            )
        self.layer._refresh_mxfp_v_scale()
        self.value_scale_cpu.copy_(self.value_scale)
        self._page_template = None

    def restore_weights(self) -> None:
        super().restore_weights()
        self.layer._refresh_mxfp_v_scale()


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


def _last_page_writers(states: list[MXFPVScale]) -> list[MXFPVScale]:
    """Keep the last full write to each exact view in original order."""
    last = {}
    for ordinal, state in enumerate(states):
        view = state.value_scale_cache
        last[view.data_ptr(), view.dtype, view.shape, view.stride()] = ordinal
    return [states[j] for j in sorted(last.values())] if len(last) < len(states) else states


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
            expand = ratio != 1
            if device.type == "npu":
                from vllm.utils.torch_utils import async_tensor_h2d

                # Keep large refills asynchronous, but expand large ID lists on device.
                ids = block_ids
                if expand and len(block_ids) * ratio <= 4096:
                    ids = [page for block in block_ids for page in range(block * ratio, (block + 1) * ratio)]
                    expand = False
                indices = async_tensor_h2d(ids, device=device, dtype=torch.long)
            else:
                indices = torch.tensor(block_ids, dtype=torch.long, device=device)
            if expand:
                indices = (indices[:, None] * ratio + torch.arange(ratio, device=device)).flatten()
            # Each call writes the complete page. For aliasing layers only the
            # final write survives. Keep the original order for distinct views.
            if (
                len(states) > 1
                and device.type == "npu"
                and all(type(s) is MXFPVScale and s.is_bound and s._page_template is not None for s in states)
            ):
                states = _last_page_writers(states)
            for state in states:
                state.refill_pages(indices)

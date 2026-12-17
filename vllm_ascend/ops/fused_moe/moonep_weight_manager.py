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
"""Publish local expert weights to Home and manage remote expert prefetch.

For each weight or scale tensor, a Home chunk stores the local expert rows.
Layers with the same geometry share a Slot pool for remote rows. MoonEP
prefetches through a projection indexed by global expert and Slot IDs.
Grouped MLP instead reads a zero-copy alias with local Home rows followed
by Slot rows.

BF16 carriers describe byte ranges for prefetch. The MLP aliases preserve
the loaded tensor's dtype and layout, including packed NZ weights and E8M0
scales for W4A8MXFP. Supported BF16 and W4A8MXFP parameters can use Home as
their backing storage after publication.
"""

from __future__ import annotations

import dataclasses
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch

from vllm_ascend import envs
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops.fused_moe.dataclass.fused_experts import MoEFusedExpertsInput, MoEWeights
from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import build_mlp_compute_input
from vllm_ascend.ops.fused_moe.moonep_mlp import SlotMLPLayerView, apply_slot_mlp, home_gemm_apply_mlp
from vllm_ascend.quantization.quant_type import QuantType

if TYPE_CHECKING:
    from vllm_ascend.moonep.planning import MoonEPCommPlan

# Limit each BF16 carrier row to 64 KiB so it fits in the prefetch UB tile.
_MAX_CARRIER_ROW_ELEMS = 32768

# Optional per-layer cache reuses remote weights across steps. Snapshot the
# configured capacity once so layers do not read the environment on each step.
_CACHED_EXPERT_COUNT = envs.MOONEP_CACHED_REDUNDANT_EXPERT_COUNT


@dataclass(frozen=True)
class _PayloadSpec:
    """Describe a weight or scale using the loaded tensor's layout.

    The final NZ format may differ from the format requested during casting.
    Retain the actual format and strides when aliasing the mirrored storage.
    """

    name: str
    ref: torch.Tensor
    is_nz: bool  # NZ transposed view (w13/w2): alias needs cast-shape + transpose
    row_bytes: int  # per-expert bytes == stride(0) * element_size()
    nbytes: int  # per-expert bytes * local expert count
    carrier: tuple[int, int]  # bf16 (R, C) with R*C*2 == row_bytes
    npu_format: int


def _flat_bytes(t: torch.Tensor, nbytes: int) -> torch.Tensor:
    """View dense expert blocks as bytes, including NZ weights and strided scales.

    _make_spec verifies the dense byte range. Start at the tensor's data pointer
    to respect the storage offset of a rank-local slice.
    """
    from vllm_ascend.moonep._common import create_sym_tensor_from_ptr

    return create_sym_tensor_from_ptr(t.data_ptr(), (int(nbytes),), torch.uint8, t.device)


def _carrier_shape(row_bytes: int, natural: tuple[int, int] | None = None) -> tuple[int, int]:
    """Factor the per-expert byte count into a bf16 carrier (R, C), R*C*2 == row_bytes.

    Keep the original BF16 row layout when it fits. For packed weights and
    scales, use the widest divisor that fits the prefetch tile.
    """
    elems = row_bytes // 2
    if elems <= 0 or elems * 2 != row_bytes:
        raise ValueError(f"row_bytes={row_bytes} must be a positive even number.")
    if natural is not None and natural[0] * natural[1] == elems and natural[1] <= _MAX_CARRIER_ROW_ELEMS:
        return (int(natural[0]), int(natural[1]))
    cols = min(elems, _MAX_CARRIER_ROW_ELEMS)
    while cols > 1 and elems % cols:
        cols //= 2
    return (elems // cols, cols)


def _make_spec(name: str, ref: torch.Tensor, *, is_nz: bool, natural: tuple[int, int] | None = None) -> _PayloadSpec:
    import torch_npu

    experts = int(ref.shape[0])
    row_bytes = int(ref.stride(0)) * int(ref.element_size())
    if experts <= 0 or row_bytes <= 0:
        raise NotImplementedError(
            f"MoonEP slot mode: {name} has an empty/unstrided layout "
            f"(shape={tuple(ref.shape)} stride={tuple(ref.stride())})."
        )
    # The packed [epn+B] alias assumes one dense block per expert; NZ padding
    # would silently shift every row after the first. Both sides in bytes --
    # for 1-byte payloads the element count happens to match, for bf16 it does not.
    numel_per_expert = ref.numel() // experts * int(ref.element_size())
    if numel_per_expert != row_bytes:
        raise NotImplementedError(
            f"MoonEP slot mode: {name} has per-expert padding "
            f"(numel/experts={numel_per_expert} != stride(0)*element_size={row_bytes}); "
            "the packed [epn+B] alias needs one contiguous block per expert."
        )
    nbytes = experts * row_bytes
    # The weight may be a slice of a larger table (the harnesses build ranks from
    # `full[rank*epn:(rank+1)*epn]`), so it need not start at the storage head --
    # it only needs `nbytes` to fit from its own offset. `_flat_bytes` starts at
    # `data_ptr()`, which already accounts for the offset.
    offset_bytes = int(ref.storage_offset()) * int(ref.element_size())
    storage = ref.untyped_storage()
    if offset_bytes + nbytes > int(storage.nbytes()):
        raise NotImplementedError(
            f"MoonEP slot mode: {name} payload runs past its storage "
            f"(storage_offset*element_size={offset_bytes} + nbytes={nbytes} > "
            f"storage_nbytes={int(storage.nbytes())})."
        )
    return _PayloadSpec(
        name=name,
        ref=ref,
        is_nz=is_nz,
        row_bytes=row_bytes,
        nbytes=nbytes,
        carrier=_carrier_shape(row_bytes, natural),
        npu_format=int(torch_npu.get_npu_format(ref)),
    )


def _infer_F(layer, H: int) -> int:
    """Derive the per-partition ffn size from the layer's own weight layout.

    Both layouts keep ``2F`` on the last axis, so only the hidden axis differs:
    bf16 leaves w13 as ``[epn, H, 2F]``, while W4A8MXFP packs 2 values per byte
    along the hidden axis and transposes to ``[epn, H/2, 2F]``.
    """
    w13 = layer.w13_weight
    if w13.dim() != 3 or int(w13.shape[2]) % 2:
        raise NotImplementedError(f"MoonEP slot mode: unexpected w13 shape {tuple(w13.shape)}.")
    F = int(w13.shape[2]) // 2
    if w13.dtype == torch.bfloat16:
        if int(w13.shape[1]) != H:
            raise NotImplementedError(f"MoonEP slot mode: bf16 w13 should be [epn, H={H}, 2F], got {tuple(w13.shape)}.")
        if tuple(layer.w2_weight.shape) != (int(w13.shape[0]), F, H):
            raise NotImplementedError(
                f"MoonEP slot mode: bf16 w2 should be [epn, F={F}, H={H}], got {tuple(layer.w2_weight.shape)}."
            )
        return F
    if int(w13.shape[1]) * 2 != H:
        raise NotImplementedError(
            f"MoonEP slot mode: quantized w13 should be [epn, H/2={H // 2}, 2F], "
            f"got {tuple(w13.shape)} (2 values per byte along hidden)."
        )
    scale13 = getattr(layer, "w13_weight_scale", None)
    if scale13 is None:
        raise NotImplementedError("MoonEP slot mode with quantized weights requires w13_weight_scale.")
    # DS leaves the scale 4-D after process_weights_after_loading:
    # [epn, H/(2*group), 2F, 2] — cross-check 2F on its own axis.
    if scale13.dim() == 4 and int(scale13.shape[2]) != 2 * F:
        raise NotImplementedError(
            f"MoonEP slot mode: w13_weight_scale {tuple(scale13.shape)} disagrees with w13's 2F={2 * F}."
        )
    return F


def _payload_specs(layer, H: int, F: int) -> list[_PayloadSpec]:
    """Every payload this layer needs mirrored, prefetched and aliased."""
    w13, w2 = layer.w13_weight, layer.w2_weight
    if w13.dtype == torch.bfloat16:
        return [
            _make_spec("w13", w13, is_nz=False, natural=(H, 2 * F)),
            _make_spec("w2", w2, is_nz=False, natural=(F, H)),
        ]
    scale13 = getattr(layer, "w13_weight_scale", None)
    scale2 = getattr(layer, "w2_weight_scale", None)
    if scale13 is None or scale2 is None:
        raise NotImplementedError(
            "MoonEP slot mode with quantized weights requires both w13_weight_scale and w2_weight_scale on the layer."
        )
    for name, weight in (("w13", w13), ("w2", w2)):
        if int(weight.element_size()) != 1:
            raise NotImplementedError(
                f"MoonEP slot mode: unsupported {name} layout dtype={weight.dtype} "
                f"element_size={weight.element_size()}."
            )
    return [
        _make_spec("w13", w13, is_nz=True),
        _make_spec("w13_scale", scale13, is_nz=False),
        _make_spec("w2", w2, is_nz=True),
        _make_spec("w2_scale", scale2, is_nz=False),
    ]


@dataclass(frozen=True)
class _LayerWeightLayout:
    E: int
    H: int
    F: int
    epn: int
    specs: list[_PayloadSpec]


def _layer_weight_layout(layer, E: int, H: int) -> _LayerWeightLayout:
    """Describe loaded payloads without allocating Slot or cache storage."""
    if not hasattr(layer, "w13_weight") or not hasattr(layer, "w2_weight"):
        raise NotImplementedError("MoonEP Slot requires unsplit expert weight tensors after loading")
    w13 = layer.w13_weight
    epn = int(w13.shape[0])
    F = _infer_F(layer, H)
    return _LayerWeightLayout(E, H, F, epn, _payload_specs(layer, H, F))


def _slot_pool_key(layout: _LayerWeightLayout, rank: int, dev: int) -> tuple:
    payloads = tuple((spec.name, *spec.carrier) for spec in layout.specs)
    return (layout.E, layout.H, layout.F, layout.epn, rank, dev, payloads)


def _build_slot_states(entries, rank: int, dev: int) -> list:
    """Size every pool from unique registered layers before any pool allocation."""
    layers, counts, seen = [], {}, set()
    for entry in entries:
        layer = entry.get("layer")
        if layer is None or id(layer) in seen:
            continue
        seen.add(id(layer))
        layout = _layer_weight_layout(layer, int(entry["E"]), int(entry["H"]))
        if layout.epn != entry["nle"]:
            raise ValueError(f"MoonEP expected {entry['nle']} local experts, got {layout.epn} weight rows")
        key = _slot_pool_key(layout, rank, dev)
        layers.append((layer, layout, key))
        counts[key] = counts.get(key, 0) + 1

    states, indices = [], {}
    for layer, layout, key in layers:
        cache_index = indices.get(key, 0)
        state = _LayerWeightState(
            layer,
            layout,
            rank,
            dev,
            cache_layer_index=cache_index,
            cache_layer_count=counts[key],
        )
        states.append(state)
        indices[key] = cache_index + 1
    if indices != counts:
        raise RuntimeError("MoonEP Slot cache layer counts do not match registered layers")
    return states


class _SharedSlots:
    """Share slots across layers of the same shape. Each layer finishes using
    its slots before the next layer reuses them.
    """

    _lock = threading.Lock()
    _pools: dict[tuple, dict] = {}

    @classmethod
    def get(cls, layout: _LayerWeightLayout, rank: int, dev: int, *, cache_layers: int) -> dict:
        if cache_layers < 1:
            raise ValueError("MoonEP Slot cache requires at least one registered layer per pool")
        key = _slot_pool_key(layout, rank, dev)
        with cls._lock:
            pool = cls._pools.get(key)
            if pool is not None and pool["cache_layers"] != cache_layers:
                raise RuntimeError("MoonEP Slot cache pool layer count changed after allocation")
            if pool is None:
                from vllm_ascend.moonep.buffer_c import create_vmm_physical

                # Weights and scales can have different byte counts per expert.
                slots = {}
                for spec in layout.specs:
                    rows, cols = spec.carrier
                    slot = create_vmm_physical([layout.epn, rows, cols], torch.bfloat16, dev)
                    slot.zero_()
                    slots[spec.name] = slot
                # One contiguous cache allocation per payload, sized to the
                # actual unique registered layers using this exact Slot pool.
                cache = {}
                if _CACHED_EXPERT_COUNT > 0:
                    for spec in layout.specs:
                        rows, cols = spec.carrier
                        c = create_vmm_physical([cache_layers, _CACHED_EXPERT_COUNT, rows, cols], torch.bfloat16, dev)
                        c.zero_()
                        cache[spec.name] = c
                pool = {"slots": slots, "cache": cache, "cache_layers": cache_layers}
                cls._pools[key] = pool
        return pool


class _LayerWeightState:
    """Home mirrors + full projections + packed [epn+B] aliases for ONE MoE layer."""

    def __init__(
        self,
        layer,
        layout: _LayerWeightLayout,
        rank: int,
        dev: int,
        *,
        cache_layer_index: int,
        cache_layer_count: int,
    ):
        from vllm_ascend.moonep.buffer_c import (
            attach_local_source_addresses,
            create_full_projection_tensor,
            create_vmm_physical,
        )

        if not 0 <= cache_layer_index < cache_layer_count:
            raise ValueError("MoonEP Slot cache layer index is outside its pool capacity")
        E, H, F, epn = layout.E, layout.H, layout.F, layout.epn
        # Planning reserves one temporary slot per local expert.
        B = epn
        w13 = layer.w13_weight
        self.E, self.H, self.F, self.epn = E, H, F, epn
        self._specs = layout.specs

        shared = _SharedSlots.get(layout, rank, dev, cache_layers=cache_layer_count)
        for spec in self._specs:
            cached = shared["cache"].get(spec.name)
            if _CACHED_EXPERT_COUNT > 0 and (
                cached is None or tuple(cached.shape) != (cache_layer_count, _CACHED_EXPERT_COUNT, *spec.carrier)
            ):
                raise RuntimeError("MoonEP Slot cache allocation does not match registered layers")
        self.slots: dict[str, torch.Tensor] = {}
        self.homes: dict[str, torch.Tensor] = {}
        self.fulls: dict[str, torch.Tensor] = {}
        self.aliases: dict[str, torch.Tensor] = {}
        for spec in self._specs:
            rows, cols = spec.carrier
            # per-layer home chunk (mirror of the local vllm weight rows)
            home = create_vmm_physical([epn, rows, cols], torch.bfloat16, dev)
            home.zero_()
            slot = shared["slots"][spec.name]
            full = create_full_projection_tensor(home, slot, E, B, rank, dev)
            attach_local_source_addresses(full, home.data_ptr(), slot.data_ptr())
            self.slots[spec.name] = slot
            self.homes[spec.name] = home
            self.fulls[spec.name] = full
            self.aliases[spec.name] = _packed_alias(home, slot, dev, spec)

        self._w13_src = w13  # keep the original Parameter identity for layer lookup
        self._w2_src = layer.w2_weight
        self._published = False
        self._layer = layer
        # Each layer has a private cache slice even when its slots are shared.
        self.cache_layer_index = cache_layer_index
        self.caches = dict(shared.get("cache") or {})
        self.cache_experts = [-1] * max(_CACHED_EXPERT_COUNT, 1)
        self.cache_next = 0
        self._vmm_tensors = list(self.homes.values())
        # Read-only metadata is stable for the life of this layer's aliases.
        self._prefetch_views = [self.fulls[spec.name] for spec in self._specs]
        self._compute_weights = MoEWeights(
            w1=self.aliases["w13"],
            w2=self.aliases["w2"],
            w1_scale=self.aliases.get("w13_scale"),
            w2_scale=self.aliases.get("w2_scale"),
        )
        self._shared = shared
        self._home_gmm_runner = None

    def publish(self) -> None:
        """One-time mirror of the local vllm weight rows into the home chunks.

        Must run after ShmemRuntime init (copies only; no new descriptors).
        Quantized payloads are NZ / 4-D non-contiguous views, so every mirror is
        a raw byte copy of the payload range (``_flat_bytes``).

        For static BF16 and supported W4A8MXFP weights, transfer the existing
        Parameters to Home-backed views. Parameter identity is the runtime's
        layer lookup key. Weight reload and sleep require separate ownership.
        """
        if self._published:
            return
        with torch.no_grad():
            for spec in self._specs:
                dst = _flat_bytes(self.homes[spec.name], spec.nbytes)
                src = _flat_bytes(spec.ref, spec.nbytes)
                dst.copy_(src)
        self._release_sources()
        self._published = True

    def _release_sources(self) -> None:
        """Point the layer's weight Parameters at the home chunks (drop the copies)."""
        if self._specs[0].ref.dtype != torch.bfloat16:
            if getattr(self._layer, "quant_type", None) == QuantType.W4A8MXFP:
                self._release_mxfp_sources()
            return
        released = False
        for name, src_attr, spec_name in (("w13_weight", "_w13_src", "w13"), ("w2_weight", "_w2_src", "w2")):
            src = getattr(self, src_attr, None)
            home = self.homes.get(spec_name)
            if src is None or home is None:
                continue
            layer_param = getattr(self._layer, name, None)
            if layer_param is None:
                continue
            if layer_param is not src:
                # the layer was re-parameterised after the state was built: the
                # id() lookup would already be broken, so leave it alone
                continue
            if tuple(layer_param.shape) != tuple(home.shape) or layer_param.dtype != home.dtype:
                raise RuntimeError(
                    f"MoonEP release: {name} shape/dtype changed "
                    f"({tuple(layer_param.shape)} {layer_param.dtype} vs "
                    f"{tuple(home.shape)} {home.dtype}); refusing to swap"
                )
            # in-place storage swap: the Parameter object (and therefore the
            # runtime's id()-keyed state lookup) is preserved
            layer_param.data = home
            released = True
        if released:
            self._released = True

    def _release_mxfp_sources(self) -> None:
        """Transfer the four loaded packed-NZ / E8M0 parameters as one layer."""
        import torch_npu

        from vllm_ascend.moonep._common import create_sym_tensor_from_ptr

        replacements = []
        for spec in self._specs:
            ref = spec.ref
            field = spec.name.replace("_scale", "_weight_scale") if not spec.is_nz else spec.name + "_weight"
            if getattr(self._layer, field) is not ref:
                raise RuntimeError(f"MoonEP: {field} changed after Home allocation")
            home = self.homes[spec.name]
            ptr = home.data_ptr()
            if spec.is_nz:
                if ref.dtype != torch.uint8 or ref.ndim != 3:
                    return
                experts, packed_in, out = ref.shape
                base_shape = (experts, out, packed_in)
            else:
                if ref.dtype != getattr(torch, "float8_e8m0fnu", None) or ref.ndim != 4 or ref.shape[-1] != 2:
                    return
                experts, pairs, out, pair = ref.shape
                base_shape = (experts, out, pairs * pair)

            # Rebuild the pre-transpose descriptor. Creating the 4-D scale
            # directly gives it NCHW metadata on A5 even with ND requested.
            view = create_sym_tensor_from_ptr(
                ptr, base_shape, ref.dtype, ref.device, nbytes=spec.nbytes, npu_format=spec.npu_format
            )
            if not spec.is_nz:
                view = view.view(experts, out, pairs, pair)
            view = view.transpose(1, 2)
            if (
                view.shape != ref.shape
                or view.stride() != ref.stride()
                or torch_npu.get_npu_format(view) != spec.npu_format
                or view.data_ptr() != ptr
            ):
                return  # The published mirror remains usable for other layouts.
            replacements.append((ref, view))

        # _flat_bytes wraps raw pointers without retaining allocator ownership.
        # Finish the copies before releasing the last reference to the old storage.
        torch.npu.current_stream().synchronize()
        originals = [ref.detach() for ref, _ in replacements]
        try:
            for ref, view in replacements:
                ref.data = view
        except Exception:
            for (ref, _), original in zip(replacements, originals):
                ref.data = original
            raise
        self._released = True

    def prefetch_views(self) -> list[torch.Tensor]:
        """The [E+B] projection descriptors handed to the prefetch kernel."""
        return self._prefetch_views

    def compute_weights(self) -> MoEWeights:
        """Grouped-matmul weights: [epn+B] aliases, scales included."""
        return self._compute_weights

    def home_gmm_runner(self):
        """Share the native entry points within this existing shape/device pool."""
        if self._home_gmm_runner is None:
            from vllm_ascend.moonep.home_gmm import HomeGmmRange

            with _SharedSlots._lock:
                runner = self._shared.get("home_gmm_range")
                if runner is None:
                    runner = HomeGmmRange()
                    self._shared["home_gmm_range"] = runner
                self._home_gmm_runner = runner
        return self._home_gmm_runner

    def destroy(self):
        if getattr(self, "_released", False):
            # after a release the home chunks *are* the layer's weights: freeing
            # them would leave the layer pointing at unmapped memory
            raise RuntimeError(
                "MoonEP: refusing to destroy weight state whose home chunks back "
                "the layer after source-storage handoff."
            )
        for tensor in self._vmm_tensors:
            alloc = getattr(tensor, "_vmm_allocation", None)
            if alloc is not None:
                try:  # noqa: SIM105 - retain the existing best-effort cleanup
                    alloc.destroy()
                except Exception:
                    pass


def _packed_alias(home: torch.Tensor, slot: torch.Tensor, dev: int, spec: _PayloadSpec) -> torch.Tensor:
    """Zero-copy [epn+B] alias: home at rows 0..epn, slot after.

    Rebuild packed NZ tensors from their pre-transpose shape and format.
    For ND tensors, reuse the within-row strides and start at the alias base.
    """
    from vllm_ascend.moonep._common import create_sym_tensor_from_ptr
    from vllm_ascend.moonep.buffer_c import (
        VmmProjection,
        acl_vmm_granularity,
        acl_vmm_map,
        acl_vmm_release,
        acl_vmm_reserve,
        acl_vmm_set_access,
        acl_vmm_unmap,
    )

    ref = spec.ref
    epn = int(home.shape[0])
    B = int(slot.shape[0])
    row = spec.row_bytes
    gran = int(acl_vmm_granularity(int(dev)))
    slot_off = epn * row
    if slot_off % gran != 0:
        raise RuntimeError(
            f"packed [epn+B] alias requires epn*row aligned to VMM gran: "
            f"epn*row={slot_off} gran={gran} (payload={spec.name})."
        )
    home_alloc = getattr(home, "_vmm_allocation", None)
    slot_alloc = getattr(slot, "_vmm_allocation", None)
    if home_alloc is None or slot_alloc is None:
        raise ValueError("home/slot must be VMM chunks (create_vmm_physical)")
    n_rows = epn + B
    total = slot_off + int(slot_alloc.size)
    base = int(acl_vmm_reserve(total))
    segments = []
    try:
        for alloc, off in ((home_alloc, 0), (slot_alloc, slot_off)):
            va = base + off
            acl_vmm_map(va, int(alloc.size), alloc.mem_handle, 0)
            acl_vmm_set_access(va, int(alloc.size), int(dev))
            segments.append((va, int(alloc.size), alloc.mem_handle))
    except Exception:
        for va, _, _ in segments:
            try:  # noqa: SIM105 - retain the existing best-effort cleanup
                acl_vmm_unmap(va)
            except Exception:
                pass
        try:  # noqa: SIM105 - retain the existing best-effort cleanup
            acl_vmm_release(base)
        except Exception:
            pass
        raise
    device = torch.device(f"npu:{int(dev)}")
    if spec.is_nz:
        cast = create_sym_tensor_from_ptr(
            base,
            (n_rows, int(ref.shape[2]), int(ref.shape[1])),
            ref.dtype,
            device,
            nbytes=n_rows * row,
            npu_format=spec.npu_format,
        )
        tensor = cast.transpose(1, 2)
    else:
        # Within-row strides come from the reference, but the row base is the
        # alias head: the reference's own storage_offset (a `full[rank*epn:...]`
        # slice carries one) must not shift the alias into the slot segment.
        tensor = create_sym_tensor_from_ptr(
            base,
            (n_rows,) + tuple(int(d) for d in ref.shape[1:]),
            ref.dtype,
            device,
            stride=ref.stride(),
            nbytes=n_rows * row,
            npu_format=spec.npu_format,
        )
    expected_shape = (n_rows,) + tuple(int(d) for d in ref.shape[1:])
    # stride(0) is in elements, row_bytes in bytes: only equal for 1-byte payloads.
    stride0_bytes = int(tensor.stride(0)) * int(ref.element_size())
    if tensor.shape != expected_shape or stride0_bytes != row or int(tensor.data_ptr()) != base:
        raise RuntimeError(
            f"MoonEP slot mode: {spec.name} alias mismatch shape={tuple(tensor.shape)} "
            f"(want {expected_shape}) stride0={stride0_bytes}B (want {row}B) "
            f"ptr={int(tensor.data_ptr())} (want {base})."
        )
    tensor._projection = VmmProjection(base, segments)  # noqa: SLF001
    return tensor


# Stream events order prefetch, consumption and slot reuse without a peer barrier.
# Join before GEMM1 in dispatch mode, or after Home GEMM1 in dispatch|home_gemm1 mode.
_PREFETCH_OVERLAP = envs.MOONEP_PREFETCH_SIDE_STREAM_OVERLAP

_PF: dict = {"stream": None, "cur_key": None}


class _SlotPrefetchReady(NamedTuple):
    """Cache decision and side-stream completion event for one layer on this Buffer."""

    state: _LayerWeightState
    plan: MoonEPCommPlan
    cache_plan: tuple[list[tuple[int, int]], list[tuple[int, int]]] | None
    skip_prefetch: bool
    completion_event: torch.npu.Event


def select_prefetch_layer(layer) -> None:
    """Select the weight owner at the actual MoE call, including wrapped models."""
    _PF["cur_key"] = id(layer.w13_weight)


def _prepare_slot_cache(state, plan):
    """Mask cache hits before issuing remote GETs; consume once per layer call."""
    if _CACHED_EXPERT_COUNT <= 0 or state.caches.get("w13") is None:
        return plan, None, False
    from vllm.distributed.parallel_state import get_ep_group

    rank = get_ep_group().rank_in_group
    row = [int(v) for v in plan.experts_to_copy[rank].tolist()]
    hits, misses = [], []
    masked = list(row)
    for i, expert in enumerate(row):
        if expert < 0:
            continue
        if expert in state.cache_experts:
            hits.append((state.cache_experts.index(expert), i))
            masked[i] = -1
        else:
            misses.append((expert, i))
    if hits:
        experts_to_copy = plan.experts_to_copy.clone()
        experts_to_copy[rank] = torch.tensor(masked, dtype=experts_to_copy.dtype, device=experts_to_copy.device)
        plan = dataclasses.replace(plan, experts_to_copy=experts_to_copy)
    return plan, (hits, misses), not misses


def _apply_slot_cache_updates(
    state: _LayerWeightState, cache_plan: tuple[list[tuple[int, int]], list[tuple[int, int]]]
) -> None:
    """Copy all hits into Slots before a miss can overwrite a cached expert."""
    hits, misses = cache_plan
    with torch.no_grad():
        for cache_index, slot_index in hits:
            for name, cache in state.caches.items():
                state.slots[name][slot_index].copy_(cache[state.cache_layer_index, cache_index])
        for expert_id, slot_index in misses:
            cache_index = state.cache_next
            state.cache_next = (cache_index + 1) % max(_CACHED_EXPERT_COUNT, 1)
            for name, cache in state.caches.items():
                cache[state.cache_layer_index, cache_index].copy_(state.slots[name][slot_index])
            state.cache_experts[cache_index] = expert_id


def udma_prefetch_overlap_requested(use_udma: bool) -> bool:
    """Only overlapping UDMA transfers require a dedicated prefetch queue."""
    return use_udma and _PREFETCH_OVERLAP != "none"


def _pf_stream_hook(buffer, lookup_slot_state: Callable[[int], _LayerWeightState | None]):
    """Issue prefetch after Planning produces the expert list and before Dispatch.

    Recording the event later would make the side stream wait for Dispatch,
    preventing the two transfers from overlapping.
    """

    def _after(plan):
        ctx = buffer._require_ctx()
        # Overlapped UDMA prefetch must use a dedicated queue.
        if _PREFETCH_OVERLAP != "none" and ctx["use_udma"] and not ctx.get("udma_prefetch_overlap_ready", False):
            raise RuntimeError("UDMA prefetch overlap requires dedicated QP initialization")
        try:
            key = _PF.get("cur_key")
            state = lookup_slot_state(key) if key is not None else None
            if state is None:  # The current layer has no registered weight state.
                return
            import torch_npu

            main = torch_npu.npu.current_stream()
            if ctx.get("slot_prefetch_ready") is not None:
                raise RuntimeError("Unconsumed Slot prefetch from the preceding layer")
            # Cache lookup must precede the side-stream GET. Doing it after
            # dispatch would mask a plan whose full transfer was already issued.
            plan_use, cache_plan, skip_prefetch = _prepare_slot_cache(state, plan)
            if _PF["stream"] is None:
                _PF["stream"] = torch_npu.npu.Stream()
            side = _PF["stream"]
            side.wait_event(main.record_event())
            with torch_npu.npu.stream(side):
                if not skip_prefetch:
                    buffer.prefetch_projections(plan=plan_use, projections=state.prefetch_views())
            # Keep the prepared decision and completion event together on this
            # Buffer so the forward path can reuse both.
            ctx["slot_prefetch_ready"] = _SlotPrefetchReady(
                state=state,
                plan=plan_use,
                cache_plan=cache_plan,
                skip_prefetch=skip_prefetch,
                completion_event=side.record_event(),
            )
        except Exception as exc:
            # Some projections may already be in flight. Retrying on the main
            # stream could write the same slots without a completion event.
            transport = "UDMA" if ctx["use_udma"] else "MTE"
            raise RuntimeError(f"{transport} side-stream prefetch failed") from exc

    return _after


def run_slot_forward(
    *,
    state: _LayerWeightState,
    lookup_slot_state: Callable[[int], _LayerWeightState | None],
    buffer,
    plan,
    token_dispatch_output,
    fused_experts_input: MoEFusedExpertsInput,
    use_fusion_ops: bool | None,
    moe_config=None,
    quant_method=None,
    record_before_gmm2: bool = False,
):
    """Consume or issue Slot prefetch, then compute on the Home/Slot views.

    The ordinary path waits before the quant-method MLP reads the weights.
    Home overlap runs GEMM1 for Home rows before waiting for the Slot data.
    Return the MLP output in dispatched row order and the optional GEMM2 event.
    """
    try:
        capturing = _EXTRA_CTX.capturing
    except Exception:
        capturing = False  # outside an engine forward context (harness use)
    if capturing:
        raise RuntimeError(
            "MoonEP slot mode cannot run inside captured graphs; "
            "run with --enforce-eager (or disable graph capture) when enable_moonep is on."
        )
    home_overlap = _PREFETCH_OVERLAP == "dispatch|home_gemm1"
    if home_overlap and _CACHED_EXPERT_COUNT > 0:
        raise RuntimeError(
            "Home GEMM overlap currently requires cache disabled (MOONEP_CACHED_REDUNDANT_EXPERT_COUNT=0)"
        )
    plan_use = plan
    # Install before the next dispatch; first use safely takes the main-stream
    # path. When the hook ran, reuse its cache decision and completion event.
    prefetched = None
    if _PREFETCH_OVERLAP != "none":
        _pf_ctx = buffer._require_ctx()
        if _pf_ctx.get("after_planning_hook") is None:
            _pf_ctx["after_planning_hook"] = _pf_stream_hook(buffer, lookup_slot_state)
        prefetched = _pf_ctx.pop("slot_prefetch_ready", None)
    pf_ev = None
    if prefetched is not None:
        if prefetched.state is not state:
            raise RuntimeError("Slot prefetch belongs to a different MoE layer")
        plan_use = prefetched.plan
        cache_plan = prefetched.cache_plan
        skip_prefetch = prefetched.skip_prefetch
        pf_ev = prefetched.completion_event
    else:
        plan_use, cache_plan, skip_prefetch = _prepare_slot_cache(state, plan_use)
    if not skip_prefetch and pf_ev is None:
        buffer.prefetch_projections(
            plan=plan_use,
            projections=state.prefetch_views(),
        )
    if pf_ev is not None and not home_overlap:
        # Side-stream prefetch overlaps dispatch; the main stream proceeds until
        # cache refill / unified GEMM needs Slot weights. Join here before
        # consuming them; actual overlap depends on the current workload.
        import torch_npu as _tn_pf

        _tn_pf.npu.current_stream().wait_event(pf_ev)
    if cache_plan is not None:
        _apply_slot_cache_updates(state, cache_plan)
    mlp_compute_input = build_mlp_compute_input(
        fused_experts_input=fused_experts_input,
        token_dispatch_output=token_dispatch_output,
        use_fusion_ops=use_fusion_ops,
        moe_config=moe_config,
    )
    # Native quant hooks consume the explicit Home/Slot layer view.
    if mlp_compute_input.layer is None or quant_method is None:
        raise RuntimeError("MoonEP MLP requires its routed-expert layer and quant method")
    weights = state.compute_weights()
    mlp_compute_input = dataclasses.replace(
        mlp_compute_input, weights=weights, layer=SlotMLPLayerView(mlp_compute_input.layer, weights)
    )
    combine_output = getattr(buffer, "combine_output", None)
    if home_overlap:
        runner = state.home_gmm_runner()
        rows, before_gmm2_evt = home_gemm_apply_mlp(
            mlp_compute_input=mlp_compute_input,
            home_experts=state.epn,
            intermediate_size=state.F,
            range_kernel=runner,
            quant_method=quant_method,
            combine_output=combine_output,
            prefetch_ready=pf_ev,
            record_before_gmm2=record_before_gmm2,
        )
    else:
        rows, before_gmm2_evt = apply_slot_mlp(
            mlp_compute_input, quant_method, combine_output=combine_output, record_before_gmm2=record_before_gmm2
        )
    return rows, before_gmm2_evt


__all__ = [
    "_LayerWeightState",
    "_SharedSlots",
    "run_slot_forward",
]

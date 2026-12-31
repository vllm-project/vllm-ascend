# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan layerwise cache reuse from native cache groups."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import replace
from hashlib import sha256
from math import lcm
from typing import Any

from vllm.config import VllmConfig
from vllm.utils.math_utils import round_up
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup, KVCacheSpec, KVCacheTensor, MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import get_backend_class
from vllm_ascend.models.common.kv_cache import get_cache_reuse_policy as get_cache_reuse_policy

from .layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
    CacheReusePolicy,
    LayerwiseCacheConfig,
    LayerwiseReuseLayout,
    SpecReuseRules,
    cache_view_alignment,
    get_cache_layer_indices,
    get_cache_views,
    get_layerwise_kv_cache_specs,
    get_layerwise_reuse_backing_bytes,
)


def get_layerwise_ascend_store_config(kv_transfer_config: Any) -> dict[str, Any] | None:
    """Return the extra config for layerwise AscendStore."""
    store_connectors = ("AscendStoreConnector", "MooncakeConnectorStoreV1")
    connector_name = getattr(kv_transfer_config, "kv_connector", None)
    extra_config = getattr(kv_transfer_config, "kv_connector_extra_config", None) or {}
    if connector_name == "MultiConnector":
        for child_config in extra_config.get("connectors", ()):
            if isinstance(child_config, dict) and child_config.get("kv_connector") in store_connectors:
                extra_config = child_config.get("kv_connector_extra_config") or {}
                break
        else:
            return None
    elif connector_name not in store_connectors:
        return None

    if not extra_config.get("use_layerwise", False):
        return None
    if extra_config.get("layerwise_num_shared_buffers") is not None:
        assert getattr(kv_transfer_config, "kv_role", None) == "kv_producer", (
            "Layerwise shared-buffer KV reuse requires kv_role=kv_producer"
        )
    return extra_config


def get_layerwise_gva_config(kv_transfer_config: Any) -> dict[str, Any] | None:
    """Return the config for a layerwise store using GVA."""
    extra_config = get_layerwise_ascend_store_config(kv_transfer_config)
    if extra_config is None:
        return None
    backend_class = get_backend_class(str(extra_config.get("backend", "mooncake")))
    if backend_class is not None and backend_class.layerwise_data_plane == "gva":
        return extra_config
    return None


def get_layerwise_offload_config(kv_transfer_config: Any) -> dict[str, Any] | None:
    """Find a layerwise store with an explicit shared-buffer count."""
    extra_config = get_layerwise_ascend_store_config(kv_transfer_config)
    if extra_config is not None and extra_config.get("layerwise_num_shared_buffers") is not None:
        return extra_config
    return None


class LayerwiseCachePlanner:
    @staticmethod
    def can_reuse_spec(
        spec: KVCacheSpec,
        rules: SpecReuseRules | None,
        *,
        manager_cls: type | None = None,
        allow_sliding_window: bool = False,
    ) -> bool:
        """Apply the rule for the concrete spec type, defaulting to false."""
        from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager, SlidingWindowManager

        from vllm_ascend.attention.kv_cache_interface import AscendSlidingWindowMLASpec

        # A plain AttentionSpec can also represent a window. Only a dedicated
        # window spec or a policy preserving overlaid window packs can opt in.
        if manager_cls is CircularBufferManager or (
            not allow_sliding_window
            and manager_cls is not None
            and issubclass(manager_cls, SlidingWindowManager)
            and not isinstance(spec, AscendSlidingWindowMLASpec)
        ):
            return False

        spec_type = MambaSpec if isinstance(spec, MambaSpec) else type(spec)
        rule = False if rules is None else rules.get(spec_type, False)
        result = rule(spec) if callable(rule) else rule
        if not isinstance(result, bool):
            raise TypeError("Spec reuse rules must return bool")
        return result

    def __init__(
        self,
        config: KVCacheConfig,
        vllm_config: VllmConfig,
        extra_config: dict[str, Any],
        *,
        reuse_policy: CacheReusePolicy,
    ) -> None:
        self.config = config
        self.extra_config = extra_config
        self.reuse_policy = reuse_policy
        self.spec_by_entry = get_layerwise_kv_cache_specs(config)
        self.group_id_by_entry = {
            entry_name: group_id
            for group_id, group in enumerate(config.kv_cache_groups)
            for entry_name in group.layer_names
        }
        model_config = vllm_config.model_config
        self.total_layers = model_config.get_total_num_hidden_layers()
        self.layer_id_by_entry = get_cache_layer_indices(
            self.spec_by_entry, self.total_layers, getattr(model_config, "hf_text_config", None)
        )
        self.draft_names = {
            name
            for name, spec in self.spec_by_entry.items()
            if getattr(spec, "is_draft", False) or self.layer_id_by_entry[name] >= self.total_layers
        }
        self.target_layer_ids = tuple(
            sorted({index for name, index in self.layer_id_by_entry.items() if name not in self.draft_names})
        )

    def _plan_cross_layer_kv_dependencies(
        self,
        slot_layouts: list[tuple[int, int, list[str]]],
        kv_dependencies: dict[str, tuple[str, ...]],
    ) -> tuple[dict[int, tuple[str, ...]], dict[int, set[int]]]:
        """Return the displaced KV entries to restore and the layers each prefetch must wait for."""
        # Cache entry name -> (slot index, cache group ID). Each group has its own block table.
        slot_group_by_entry = {
            entry_name: (slot_index, self.group_id_by_entry[entry_name])
            for slot_index, (_, _, entry_names) in enumerate(slot_layouts)
            for entry_name in entry_names
        }
        # kv_dependencies maps each reader entry to the source entries it reads.
        # Track only the (slot, group) pairs containing those sources.
        source_slots = {slot_group_by_entry[source] for sources in kv_dependencies.values() for source in sources}
        # (Slot index, cache group ID) -> (last execution layer ID, entry it used).
        last_use: dict[tuple[int, int], tuple[int, str]] = {}
        # Reader layer ID -> KV entry names to reload before that layer reads them.
        # Add an entry if its slot now holds another entry's KV for the same cache group.
        restores: dict[int, list[str]] = defaultdict(list)
        # Layer about to overwrite a slot -> layer IDs whose KV use or save must finish first.
        wait_layers_before_overwrite: dict[int, set[int]] = defaultdict(set)
        for own_entry, layer in sorted(self.layer_id_by_entry.items(), key=lambda item: item[1]):
            for entry in (own_entry, *kv_dependencies.get(own_entry, ())):
                slot_group = slot_group_by_entry.get(entry)
                if slot_group not in source_slots:
                    continue
                previous = last_use.get(slot_group)
                last_use[slot_group] = (layer, entry)
                if previous is None or previous[1] == entry:
                    continue
                last_layer, displaced_entry = previous
                if last_layer == layer:
                    raise ValueError(f"Layer {layer} requires two entries at the same KV address")
                if entry != own_entry:
                    restores[layer].append(entry)
                    # Wait for the source KV to be saved and the destination to be free.
                    wait_layers_before_overwrite[layer].update((self.layer_id_by_entry[entry], last_layer))
                elif last_layer != self.layer_id_by_entry[displaced_entry]:
                    # The next writer must also wait for the layer that read the displaced entry.
                    wait_layers_before_overwrite[layer].add(last_layer)
        return {layer: tuple(entries) for layer, entries in restores.items()}, wait_layers_before_overwrite

    def build(self) -> LayerwiseReuseLayout:
        settings = LayerwiseCacheConfig.parse(self.total_layers, self.extra_config, stage_layers=self.target_layer_ids)
        independent = settings.independent_layers
        num_shared_buffers = settings.num_shared_buffers or 0
        native_cache_tensors = self.config.kv_cache_tensors
        num_blocks = self.config.num_blocks
        preserve_native_bindings = self.reuse_policy.preserve_native_cache_entry_bindings
        # Block stride in bytes -> cache entry names eligible for rotation.
        reusable_entries_by_stride: dict[int, list[str]] = defaultdict(list)
        # Block stride in bytes -> list of packs, one per native cache view.
        # Each pack maps cache group ID -> (global layer ID, cache entry name).
        native_packs_by_stride: dict[int, list[dict[int, tuple[int, str]]]] = defaultdict(list)
        # Cache entry name -> length of its native cache view in bytes.
        cache_view_sizes: dict[str, int] = {}
        # Each slot is (byte offset in backing, block stride in bytes, entry names).
        slot_layouts: list[tuple[int, int, list[str]]] = []
        backing_bytes = 0
        reusable_entry_names = set()
        if num_shared_buffers:
            reusable_entry_names = {
                entry_name
                for group in self.config.kv_cache_groups
                if group.prefix_cacheable
                for entry_name in group.layer_names
                if entry_name not in self.draft_names
                and self.layer_id_by_entry[entry_name] not in independent
                and self.can_reuse_spec(
                    self.spec_by_entry[entry_name],
                    self.reuse_policy.spec_reuse_rules,
                    manager_cls=group.manager_cls,
                    allow_sliding_window=preserve_native_bindings,
                )
            }
        if reusable_entry_names:
            native_cache_views = get_cache_views(self.config, self.spec_by_entry)
            cache_view_sizes = {
                entry_name: view_end - view_start
                for entry_name, (_, view_start, view_end) in native_cache_views.items()
            }
            # Block stride in bytes -> resident slots, each a list of cache entry names.
            resident_slots_by_stride: dict[int, list[list[str]]] = defaultdict(list)
            if not preserve_native_bindings:
                for entry_name, (tensor_index, _, _) in native_cache_views.items():
                    block_stride = native_cache_tensors[tensor_index].block_stride
                    if entry_name in reusable_entry_names:
                        reusable_entries_by_stride[block_stride].append(entry_name)
                        continue
                    # Different groups own disjoint block IDs in the device pool.
                    # Give each resident of the same group a separate fixed slot.
                    group_id = self.group_id_by_entry[entry_name]
                    resident_slots = resident_slots_by_stride[block_stride]
                    for slot_entry_names in resident_slots:
                        if all(
                            self.group_id_by_entry[assigned_entry_name] != group_id
                            for assigned_entry_name in slot_entry_names
                        ):
                            slot_entry_names.append(entry_name)
                            break
                    else:
                        resident_slots.append([entry_name])
            else:
                names_by_view = defaultdict(list)
                # Native overlays can use distinct descriptors into the same device pool.
                for name, (tensor_index, start, end) in native_cache_views.items():
                    stride = native_cache_tensors[tensor_index].block_stride
                    names_by_view[start, end, stride].append(name)
                for (_, _, block_stride), names in names_by_view.items():
                    if not reusable_entry_names.issuperset(names):
                        resident_slots_by_stride[block_stride].append(names)
                        continue
                    native_pack = {self.group_id_by_entry[name]: (self.layer_id_by_entry[name], name) for name in names}
                    if len(native_pack) != len(names):
                        raise ValueError(f"Rotating native cache entries must have distinct groups: {names}")
                    native_packs_by_stride[block_stride].append(native_pack)
            for block_stride, resident_slots in resident_slots_by_stride.items():
                for slot_entry_names in resident_slots:
                    slot_alignment = lcm(
                        *(cache_view_alignment(self.spec_by_entry[entry_name]) for entry_name in slot_entry_names)
                    )
                    slot_offset = round_up(backing_bytes, slot_alignment)
                    slot_layouts.append((slot_offset, block_stride, slot_entry_names))
                    slot_bytes = max(cache_view_sizes[entry_name] for entry_name in slot_entry_names)
                    backing_bytes = slot_offset + slot_bytes
        save_dependencies_by_layer = defaultdict(set)
        rotated_entry_names: set[str] = set()
        block_strides = native_packs_by_stride.keys() if preserve_native_bindings else reusable_entries_by_stride.keys()
        for block_stride in block_strides:
            if not preserve_native_bindings:
                candidate_entry_names = reusable_entries_by_stride[block_stride]
                # Each pack holds at most one entry per cache group.
                # Start a new pack if the next entry's group is already in the current pack.
                # Cache group ID -> (global layer ID, cache entry name).
                pack: dict[int, tuple[int, str]] = {}
                # Completed packs for this block stride, in the order they were built.
                packs: list[dict[int, tuple[int, str]]] = []
                for entry_name in sorted(
                    candidate_entry_names,
                    key=lambda entry_name: (
                        self.layer_id_by_entry[entry_name],
                        self.group_id_by_entry[entry_name],
                        entry_name,
                    ),
                ):
                    group_id = self.group_id_by_entry[entry_name]
                    if group_id in pack:
                        packs.append(pack)
                        pack = {}
                    pack[group_id] = (self.layer_id_by_entry[entry_name], entry_name)
                if pack:
                    packs.append(pack)
            else:
                # Rotate native packs in the order of their earliest entry. Keep the view's member order.
                packs = native_packs_by_stride[block_stride]
                packs.sort(key=lambda pack: min((layer, group, name) for group, (layer, name) in pack.items()))
            slot_alignment = lcm(
                *(cache_view_alignment(self.spec_by_entry[name]) for pack in packs for _, name in pack.values())
            )
            slot_bytes = num_blocks * block_stride
            # Rotation slot index -> cache entry names assigned to that slot.
            entries_by_slot: dict[int, list[str]] = {}
            # A native view can pair a late window with an early full-attention layer.
            # Check all owners, since pack order need not be monotone within a group.
            slot_owners: dict[int, set[tuple[int, int]]] = defaultdict(set)
            next_slot = 0
            slot_count = num_shared_buffers
            for pack in packs:
                for distance in range(slot_count):
                    slot_index = (next_slot + distance) % slot_count
                    if not any((group, layer) in slot_owners[slot_index] for group, (layer, _) in pack.items()):
                        break
                else:
                    slot_index = slot_count
                    slot_count += 1
                rotation_slot_entries = entries_by_slot.get(slot_index)
                if rotation_slot_entries is None:
                    slot_offset = round_up(backing_bytes, slot_alignment)
                    rotation_slot_entries = entries_by_slot[slot_index] = []
                    slot_layouts.append((slot_offset, block_stride, rotation_slot_entries))
                    backing_bytes = slot_offset + slot_bytes
                for group_id, (layer, entry_name) in pack.items():
                    rotation_slot_entries.append(entry_name)
                    slot_owners[slot_index].add((group_id, layer))
                next_slot = (slot_index + 1) % slot_count

            # Wait for the preceding writer in execution order, not placement order.
            for entries in entries_by_slot.values():
                last_by_group: dict[int, str] = {}
                for name in sorted(entries, key=self.layer_id_by_entry.__getitem__):
                    group_id = self.group_id_by_entry[name]
                    previous = last_by_group.get(group_id)
                    if previous is not None:
                        save_dependencies_by_layer[self.layer_id_by_entry[name]].add(self.layer_id_by_entry[previous])
                        rotated_entry_names.update((previous, name))
                    last_by_group[group_id] = name
        restore_entries: dict[int, tuple[str, ...]] = {}
        kv_cache_tensors: tuple[KVCacheTensor, ...] = ()
        if save_dependencies_by_layer:
            kv_dependencies: dict[str, tuple[str, ...]] = {
                reader: (source,)
                for group in self.config.kv_cache_groups
                for reader, source in getattr(group, "source_layers", {}).items()
            }
            if kv_dependencies:
                # restore_entries[layer]: source KV entry names to reload for this layer.
                # wait_layers_before_overwrite[layer]: layer IDs to wait for before this layer overwrites the slot.
                restore_entries, wait_layers_before_overwrite = self._plan_cross_layer_kv_dependencies(
                    slot_layouts, kv_dependencies
                )
                for layer, dependencies in wait_layers_before_overwrite.items():
                    save_dependencies_by_layer[layer].update(dependencies)
            for layer, sources in save_dependencies_by_layer.items():
                if any(source >= layer for source in sources):
                    raise ValueError(f"Invalid KV reuse dependency for layer {layer}: {sorted(sources)}")
            kv_cache_tensors = tuple(
                KVCacheTensor(
                    size=backing_bytes, layers=entry_names, layer_stride=0, block_stride=block_stride, offset=offset
                )
                for offset, block_stride, entry_names in slot_layouts
            )
        return LayerwiseReuseLayout(
            layers=self.target_layer_ids,
            cache_layer_indices=self.layer_id_by_entry,
            kv_cache_tensors=kv_cache_tensors,
            cache_view_sizes=cache_view_sizes,
            prefetch_layer_map={layer: tuple(sorted(sources)) for layer, sources in save_dependencies_by_layer.items()},
            independent_layers=independent,
            num_prefetch_layers=settings.num_prefetch_layers,
            reused_cache_names=frozenset(rotated_entry_names),
            draft_entry_names=frozenset(self.draft_names),
            restore_entries=restore_entries,
        )


def plan_layerwise_cache_reuse(
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
) -> LayerwiseReuseLayout | None:
    """Build the KV buffer layout for prefill offload on one worker rank."""
    extra_config = get_layerwise_offload_config(getattr(vllm_config, "kv_transfer_config", None))
    if extra_config is None:
        return None
    # An empty device pool has no byte views to reuse.
    if not kv_cache_config.kv_cache_tensors or kv_cache_config.num_blocks == 0 or not kv_cache_config.kv_cache_groups:
        return None
    policy = get_cache_reuse_policy(vllm_config)
    if policy is None:
        return None
    planner = LayerwiseCachePlanner(
        kv_cache_config,
        vllm_config,
        extra_config,
        reuse_policy=policy,
    )
    layout = planner.build()
    if not layout.has_layer_reuse:
        return None
    backend_name = str(extra_config.get("backend", "mooncake")).strip().lower()
    if not policy.supported_backends:
        raise ValueError(
            "Layerwise shared-buffer offload requires an explicitly supported backend. "
            "Remove layerwise_num_shared_buffers for this model."
        )
    if backend_name not in policy.supported_backends:
        choices = " or ".join(policy.supported_backends)
        raise ValueError(
            f"Layerwise shared-buffer offload requires the {choices} backend. "
            "Select a supported backend or remove layerwise_num_shared_buffers."
        )

    for name in layout.reused_cache_names:
        group = kv_cache_config.kv_cache_groups[planner.group_id_by_entry[name]]
        if isinstance(params := group.manager_config.params, MambaManager.Params) and (
            not params.enable_prefix_caching or params.num_prefill_checkpoint_blocks != 0
        ):
            spec = planner.spec_by_entry[name]
            raise NotImplementedError(f"Reusable cache {name} has unsupported state semantics: {type(spec).__name__}")
    if vllm_config.cache_config.num_gpu_blocks_override is not None:
        raise ValueError("Layerwise offload does not support num_gpu_blocks_override; use automatic block sizing.")
    if any(tensor.host_resident for tensor in kv_cache_config.kv_cache_tensors) or any(
        getattr(spec, "store_on_host", False) for spec in planner.spec_by_entry.values()
    ):
        raise ValueError("Layerwise offload requires device-resident cache tensors.")
    return layout


def layerwise_bytes_per_block(
    place: Callable[[VllmConfig, list[KVCacheGroup], int], KVCacheConfig],
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
) -> int | None:
    """Probe the same projected placement that publishes the final reuse budget."""
    extra_config = get_layerwise_offload_config(getattr(vllm_config, "kv_transfer_config", None))
    if extra_config is None or not kv_cache_groups or get_cache_reuse_policy(vllm_config) is None:
        return None
    probe = place(vllm_config, kv_cache_groups, 1)
    return get_layerwise_reuse_backing_bytes(probe)


def _layout_signature(layout: LayerwiseReuseLayout) -> str:
    """Compare placement and rotation without sending a second layout to each rank."""
    slots = sorted((t.offset, t.block_stride, t.layer_stride, t.size, tuple(t.layers)) for t in layout.kv_cache_tensors)
    placement = (
        slots,
        sorted(layout.cache_view_sizes.items()),
        sorted(layout.cache_layer_indices.items()),
        sorted(layout.prefetch_layer_map.items()),
        sorted(layout.reused_cache_names),
        sorted(layout.draft_entry_names),
        layout.independent_layers,
        layout.num_prefetch_layers,
    )
    return sha256(repr(placement).encode()).hexdigest()


def validate_layerwise_plan(config: KVCacheConfig, layout: LayerwiseReuseLayout | None) -> None:
    """Reject drift before the worker replaces the native descriptors or binds a connector."""
    expected = get_layerwise_reuse_backing_bytes(config)
    actual = layout.kv_cache_tensors[0].size if layout is not None else None
    if expected != actual:
        raise RuntimeError(f"Layerwise reuse backing mismatch: planner={expected}, worker={actual} bytes.")
    if layout is not None and getattr(config, "layerwise_reuse_signature", None) != _layout_signature(layout):
        raise RuntimeError(f"Layerwise reuse layout mismatch at {actual} bytes: check slots and rotation dependencies.")


def apply_layerwise_budget(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> KVCacheConfig:
    """Publish actual backing bytes for this placement without changing runtime config."""
    kv_transfer_config = kv_cache_config.kv_transfer_config
    reuse_layout = plan_layerwise_cache_reuse(kv_cache_config, vllm_config)
    if reuse_layout is not None:
        assert kv_transfer_config is not None
        kv_cache_config.layerwise_reuse_signature = _layout_signature(reuse_layout)
        kv_cache_config.kv_transfer_config = replace(
            kv_transfer_config,
            kv_connector_extra_config={
                **kv_transfer_config.kv_connector_extra_config,
                LAYERWISE_REUSE_BACKING_BYTES: reuse_layout.kv_cache_tensors[0].size,
            },
        )
    return kv_cache_config

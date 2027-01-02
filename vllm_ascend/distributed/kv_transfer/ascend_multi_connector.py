"""[Role] Compose Ascend KV connectors for one engine.
[Invariants] Only children eligible to load KV can complete a divergent local hit.
[Timeouts & Locks] Child connectors own transfer synchronization.
[Side-Effect Policy] Delegate KV movement to the configured children.
"""

from contextlib import suppress
from dataclasses import replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorRole,
    SupportsHMA,
    supports_hma,
)
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import ExampleConnector
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector

from vllm_ascend.distributed.kv_transfer.kv_p2p.sfa_pd_rd2h.dspark_context import uses_sfa_dspark_kv_transfer
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import (
    HiSparseStoreMode,
    has_hisparse_cache_layout,
    hisparse_store_mode,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_layerwise_reuse_layout,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_events import KVConnectorKVEvents
    from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBaseType
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
        KVConnectorPromMetrics,
        KVConnectorStats,
        PromMetric,
        PromMetricT,
    )
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.draft_host_mirror import (
        HiSparseDraftHostMirrorSaveHook,
    )
    from vllm_ascend.hisparse.connector import HiSparseConnector


def _validate_hisparse_decode_topology(config: "VllmConfig") -> None:
    """Check the Decode parent before Core constructs any child connectors."""
    from vllm_ascend.hisparse.host_pool import uses_memfabric_pd, validate_hisparse_pd_order

    transfer = config.kv_transfer_config
    assert transfer is not None
    children = transfer.kv_connector_extra_config["connectors"]
    if transfer.kv_connector_module_path or any(child.get("kv_connector_module_path") for child in children):
        raise ValueError("HiSparse Decode capacity requires built-in connectors")
    if not uses_memfabric_pd(transfer):
        raise ValueError("HiSparse Decode requires a supported PD transport with transfer_backend=memfabric")
    # Core derives the parent role from all children, including HiSparse.
    if transfer.is_kv_producer:
        raise ValueError("HiSparse Decode capacity requires consumer-only children")
    validate_hisparse_pd_order(config)


def _normalize_hisparse_metrics(data: dict[str, Any]) -> None:
    """Use the registered Mooncake name when exporting or restoring HiSparse metrics."""
    from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import (
        _HiSparseMooncakePullConnector,
        _HiSparseMooncakePushConnector,
    )
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakeConnectorV2

    for connector in (_HiSparseMooncakePullConnector, _HiSparseMooncakePushConnector):
        entry = data.pop(connector.__name__, None)
        if entry is not None:
            data[MooncakeConnectorV2.__name__] = entry


def _example_kv_views(connector: ExampleConnector, name: str, cache: tuple):
    # ExampleConnector indexes [block, head, slot, dim]. Give each component
    # its own file and a writable view, without stacking the whole cache.
    from vllm_ascend.attention.attention_v1 import _uses_hnd_kv_cache

    hnd = _uses_hnd_kv_cache(connector._vllm_config)
    for index, component in enumerate(cache):
        yield f"{name}.{index}", component if hnd else component.transpose(1, 2)


def _example_load_context(connector: ExampleConnector, context: "ForwardContext") -> "ForwardContext":
    if not isinstance(context.attn_metadata, dict):
        return context
    layers = dict(context.no_compile_layers)
    metadata = dict(context.attn_metadata)
    for name, layer in context.no_compile_layers.items():
        cache = getattr(layer, "kv_cache", None)
        if isinstance(cache, tuple):
            del layers[name]
            if name not in metadata:
                continue
            for key, view in _example_kv_views(connector, name, cache):
                layers[key] = SimpleNamespace(kv_cache=view)
                metadata[key] = metadata[name]
    return replace(context, no_compile_layers=layers, attn_metadata=metadata)


class AscendMultiConnector(MultiConnector, SupportsHMA):
    _async_restore_source: "HiSparseConnector | None" = None

    @property
    def supports_divergent_local_hybrid_hits(self) -> bool:
        if self._kv_transfer_config.kv_role != "kv_consumer":
            return super().supports_divergent_local_hybrid_hits

        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector

        # A lookup-disabled Decode store cannot be selected to supply missing hybrid state.
        providers = [
            child
            for child in self._connectors
            if not (
                isinstance(child, AscendStoreConnector)
                and child.kv_role == "kv_consumer"
                and child.connector_scheduler is not None
                and not child.connector_scheduler.enable_lookup
            )
        ]
        return bool(providers) and all(child.supports_divergent_local_hybrid_hits for child in providers)

    @classmethod
    def _get_connector_classes_and_configs(
        cls, vllm_config: "VllmConfig"
    ) -> list[tuple[type["KVConnectorBaseType"], "VllmConfig"]]:
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector import MooncakeConnectorV2
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_sfa.connector import MooncakeSFACompatibleConnector

        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        # Reject unsupported SFA wrapping before expanding child configurations.
        if any(transfer.has_connector(name) for name in ("MooncakeConnectorV2", "MooncakePullConnector")):
            MooncakeSFACompatibleConnector._uses_sparse_offload(vllm_config)
        has_hisparse = transfer.has_connector("HiSparseConnector")
        decode_capacity = hisparse_store_mode(transfer) is HiSparseStoreMode.DECODE_CAPACITY
        children = super()._get_connector_classes_and_configs(vllm_config)
        for index, (connector_cls, config) in enumerate(children):
            child_transfer = config.kv_transfer_config
            assert child_transfer is not None
            if decode_capacity and child_transfer.kv_connector == "AscendStoreConnector":
                from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
                    validate_hisparse_decode_store,
                )

                validate_hisparse_decode_store(config)
            if connector_cls in (MooncakeConnectorV2, MooncakeSFACompatibleConnector):
                # An explicit Pull entry must retain ordinary Pull selection.
                if child_transfer.kv_connector == "MooncakePullConnector":
                    continue
                extra_config = child_transfer.kv_connector_extra_config or {}
                use_hisparse = has_hisparse and extra_config.get("transfer_backend") == "memfabric"
                children[index] = (
                    MooncakeConnectorV2._get_connector_cls(child_transfer, use_hisparse=use_hisparse),
                    config,
                )
        return children

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: "VllmConfig",
        metric_types: dict[type["PromMetric"], type["PromMetricT"]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> "KVConnectorPromMetrics":
        from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiKVConnectorPromMetrics

        metrics = super().build_prom_metrics(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        assert isinstance(metrics, MultiKVConnectorPromMetrics)
        _normalize_hisparse_metrics(metrics._prom_metrics)
        return metrics

    def get_kv_connector_stats(self) -> "KVConnectorStats | None":
        stats = super().get_kv_connector_stats()
        if stats is not None:
            _normalize_hisparse_metrics(stats.data)
        return stats

    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole, kv_cache_config: "KVCacheConfig"):
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_scheduler import MooncakePushConnectorScheduler
        from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_worker import MooncakePushConnectorWorker
        from vllm_ascend.hisparse.host_pool import uses_memfabric_pd

        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        children = transfer.kv_connector_extra_config.get("connectors", ())
        child_names = [child.get("kv_connector", "") for child in children]
        names = set(child_names)
        if "HiSparseConnector" in names and "MooncakeConnectorStoreV1" in names:
            raise ValueError("Use AscendStoreConnector when combining the pool with HiSparseConnector.")
        self._hisparse_store_shutdown_order: tuple[int, int] | None = None
        mode = hisparse_store_mode(transfer)
        if mode is HiSparseStoreMode.DECODE_CAPACITY:
            _validate_hisparse_decode_topology(vllm_config)
        elif mode is HiSparseStoreMode.COLOCATED:
            colocated_pair = {"HiSparseConnector", "AscendStoreConnector"}
            # Both children share the local Host Source and Indexer import path.
            # Reject other transfer topologies before creating any child.
            if any(child.get("kv_role") != "kv_both" for child in children):
                raise ValueError(
                    "HiSparse with AscendStore requires kv_role='kv_both' on MultiConnector and all children. "
                    "PD disaggregation is unsupported for this combination."
                )
            if names != colocated_pair:
                raise ValueError(
                    "HiSparse with AscendStore supports only HiSparseConnector and AscendStoreConnector children."
                )
            if len(children) != len(colocated_pair):
                raise ValueError(
                    "HiSparse pooling requires exactly one HiSparseConnector and one AscendStoreConnector."
                )
            self._hisparse_store_shutdown_order = (
                child_names.index("AscendStoreConnector"),
                child_names.index("HiSparseConnector"),
            )

        try:
            super().__init__(
                vllm_config=vllm_config,
                role=role,
                kv_cache_config=kv_cache_config,
            )
        except Exception:
            if mode is HiSparseStoreMode.DECODE_CAPACITY and getattr(self, "_connectors", None):
                # Core logs each cleanup failure. Preserve the original construction error.
                with suppress(Exception):
                    super().shutdown()
            raise
        # Only standalone Push can keep WRITEs in flight across the step boundary.
        for child in self._connectors:
            impl = getattr(
                child, "connector_scheduler" if role == KVConnectorRole.SCHEDULER else "connector_worker", None
            )
            if isinstance(impl, (MooncakePushConnectorScheduler, MooncakePushConnectorWorker)):
                impl.delay_free = False

        if "HiSparseConnector" in names and uses_memfabric_pd(transfer):
            from vllm_ascend.hisparse.connector import HiSparseConnector

            for child in self._connectors:
                if isinstance(child, HiSparseConnector):
                    child.enable_async_restore()
                    if role == KVConnectorRole.SCHEDULER:
                        self._async_restore_source = child

        self._requires_full_dspark_prompt = (
            uses_sfa_dspark_kv_transfer(vllm_config) and transfer.is_kv_producer and not transfer.is_kv_consumer
        )
        self._dspark_prefix_provider_index: int | None = None
        if self._requires_full_dspark_prompt:
            self.configure_dspark_prefix_cache(vllm_config)

        self._all_support_hma = all(supports_hma(c) for c in self._connectors)
        assert vllm_config.scheduler_config.disable_hybrid_kv_cache_manager or self._all_support_hma, (
            "HMA should not be enabled unless all sub-connectors support it"
        )
        self._configure_layerwise_reuse_completion()
        uses_shared_buffers = role == KVConnectorRole.WORKER and get_layerwise_reuse_layout(kv_cache_config) is not None
        if uses_shared_buffers and len(self._connectors) > 1:
            all_pd_fenced = len(self._non_slot_release_connectors) == 1
            if not (all_pd_fenced and self._external_slot_release_sink_configured):
                raise ValueError("Layerwise offload requires a slot-release fence for every PD connector.")
        self._draft_host_mirror_save_hook: HiSparseDraftHostMirrorSaveHook | None = None
        if (
            role == KVConnectorRole.WORKER
            and mode is not HiSparseStoreMode.DECODE_CAPACITY
            and has_hisparse_cache_layout(kv_cache_config)
            and vllm_config.speculative_config is not None
        ):
            self._configure_draft_host_mirror_save_hook()
        # Handle to the (V2) mamba hybrid model state while its per-layer
        # align pre-copy is deferred behind a layerwise child connector.
        self._mamba_state: Any = None
        self.requires_mamba_state_copy_after_layer_load = any(
            getattr(
                connector,
                "requires_mamba_state_copy_after_layer_load",
                False,
            )
            for connector in self._connectors
        )

        self.requires_mamba_state_copy_after_load = any(
            getattr(connector, "requires_mamba_state_copy_after_load", False) for connector in self._connectors
        )

    def update_connector_output(self, connector_output) -> None:
        # Pull must ACK the producer as soon as the receive finishes, regardless
        # of child order. Only delay the scheduler's admission to decode.
        super().update_connector_output(connector_output)
        source = self._async_restore_source
        if source is not None:
            meta = connector_output.kv_connector_worker_meta
            child_meta = meta.metadata[self._connectors.index(source)] if meta is not None else None
            source.filter_restoring_requests(connector_output, child_meta)

    def get_hisparse_child(self) -> "HiSparseConnector":
        """Return the HiSparse child when MultiConnector wraps an allowed PCP topology."""
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import (
            AscendStoreConnector,
        )
        from vllm_ascend.hisparse.connector import HiSparseConnector

        if self._hisparse_store_shutdown_order is not None:
            store_index, source_index = self._hisparse_store_shutdown_order
            source, store = self._connectors[source_index], self._connectors[store_index]
            if type(source) is HiSparseConnector and type(store) is AscendStoreConnector:
                return source
        if len(self._connectors) == 1 and type(self._connectors[0]) is HiSparseConnector:
            return self._connectors[0]
        raise ValueError(
            "HiSparse PCP requires the exact standalone HiSparseConnector or "
            "HiSparseConnector and AscendStoreConnector pair."
        )

    def _configure_draft_host_mirror_save_hook(self) -> None:
        from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector

        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import AscendStoreConnector
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.draft_host_mirror import (
            HiSparseDraftHostMirrorSaveHook,
        )

        source = next((child for child in self._connectors if isinstance(child, HiSparseConnector)), None)
        stores = [child for child in self._connectors if isinstance(child, AscendStoreConnector)]
        if source is not None and stores:
            assert source.connector_worker is not None
            self._draft_host_mirror_save_hook = HiSparseDraftHostMirrorSaveHook(source.connector_worker, stores)

    def wait_for_save(self):
        if self._draft_host_mirror_save_hook is not None:
            self._draft_host_mirror_save_hook.flush_host_mirror_if_needed()
        super().wait_for_save()

    def configure_dspark_prefix_cache(self, vllm_config: "VllmConfig") -> bool:
        """Select a store that restores both target and persistent draft KV."""
        providers = []
        for index, connector in enumerate(self._connectors):
            configure = getattr(connector, "configure_dspark_prefix_cache", None)
            if callable(configure) and configure(vllm_config):
                providers.append(index)
        if len(providers) > 1:
            raise ValueError("DSpark prefix reuse requires exactly one paired target/draft store")
        self._dspark_prefix_provider_index = providers[0] if providers else None
        if providers:
            self._requires_full_dspark_prompt = False
        return bool(providers)

    def _configure_layerwise_reuse_completion(self) -> None:
        # Producers that report when a shared physical KV slot is safe to reuse.
        self._layerwise_slot_release_providers = [
            connector
            for connector in self._connectors
            if getattr(connector, "is_producer", False)
            and getattr(connector, "connector_worker", None) is not None
            and getattr(connector, "supports_layerwise_buffer_reuse", False)
            and callable(getattr(connector, "wait_for_layer_reuse", None))
        ]
        # All remaining connectors, which run after the slot-release providers.
        self._non_slot_release_connectors = [
            connector
            for connector in self._connectors
            if all(connector is not provider for provider in self._layerwise_slot_release_providers)
        ]
        self._external_slot_release_sink_configured = False
        if not self._layerwise_slot_release_providers:
            return
        for connector in self._connectors:
            set_waiter = getattr(connector, "set_external_slot_release_waiter", None)
            if callable(set_waiter) and set_waiter(self._wait_for_external_slot_release) is not False:
                self._external_slot_release_sink_configured = True

    def _wait_for_external_slot_release(self, layer_idx: int) -> None:
        for provider in self._layerwise_slot_release_providers:
            provider.wait_for_layer_reuse(layer_idx)

    def shutdown(self) -> None:
        if self._hisparse_store_shutdown_order is not None:
            store_index, hisparse_index = self._hisparse_store_shutdown_order
            # Join the Store's transfers before freeing HiSparse Host memory.
            # If Store shutdown raises, the Host registration must stay live.
            self._connectors[store_index].shutdown()
            self._connectors[hisparse_index].shutdown()
            return
        # Release provider waits before joining the store's receive threads.
        self._connectors[:] = [*self._layerwise_slot_release_providers, *self._non_slot_release_connectors]
        super().shutdown()

    def wait_for_layer_load_ready(self, layer_name: str) -> None:
        """Observe child completion without advancing their layer cursors."""
        for connector in self._connectors:
            wait_ready = getattr(connector, "wait_for_layer_load_ready", None)
            if wait_ready is not None:
                wait_ready(layer_name)

    def get_copy_sfa_slot_bindings(self) -> dict[str, int]:
        """Expose request-owned Copy-SFA rows through MultiConnector."""
        bindings: dict[str, int] = {}
        for connector in self._connectors:
            getter = getattr(connector, "get_copy_sfa_slot_bindings", None)
            if not callable(getter):
                continue
            for req_id, pool_slot in getter().items():
                previous = bindings.setdefault(req_id, pool_slot)
                if previous != pool_slot:
                    raise RuntimeError(
                        "MultiConnector children returned conflicting Copy-SFA "
                        f"slots for request {req_id}: {previous} and {pool_slot}"
                    )
        return bindings

    def wait_for_layer_load(self, layer_name: str) -> None:
        if getattr(self, "_external_slot_release_sink_configured", False):
            # AscendStore owns the layer-entry reuse wait after accepting the
            # composite waiter, so provider layer-entry waits are redundant.
            connectors = self._non_slot_release_connectors
        else:
            # Without a sink, preserve the original protection by waiting on
            # providers before any sibling connector can write shared slots.
            connectors = [*self._layerwise_slot_release_providers, *self._non_slot_release_connectors]
        for connector in connectors:
            connector.wait_for_layer_load(layer_name)
        # Mamba state copy runs after every child connector finished this
        # layer's load so the copy never reads half-loaded state. The model
        # state no-ops for non-mamba layers and for already-copied layers.
        if (mamba_state := getattr(self, "_mamba_state", None)) is not None:
            mamba_state.do_mamba_copy_for_layer(layer_name)

    def prepare_mamba_state_copy(self, mamba_state_or_copy_bufs) -> bool:
        """Take over the mamba align pre-copy for this step.

        Returns True when any child connector executes per-layer copies from its
        ``wait_for_layer_load``; see ``AscendStoreConnector.prepare_mamba_state_copy``.
        """
        if not self.requires_mamba_state_copy_after_layer_load:
            return False
        if not hasattr(mamba_state_or_copy_bufs, "do_mamba_copy_for_layer"):
            raise TypeError(
                "prepare_mamba_state_copy expects a mamba hybrid model state with "
                f"do_mamba_copy_for_layer, got {type(mamba_state_or_copy_bufs).__name__}"
            )
        self._mamba_state = mamba_state_or_copy_bufs
        return True

    def finish_mamba_state_copy(self) -> None:
        self._mamba_state = None

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs) -> None:
        for connector in self._connectors:
            context = (
                _example_load_context(connector, forward_context)
                if isinstance(connector, ExampleConnector)
                else forward_context
            )
            connector.start_load_kv(context, **kwargs)

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer,
        attn_metadata: Any,
        **kwargs,
    ) -> None:
        # Phase 1: providers must close any new slot gate before returning.
        for connector in self._layerwise_slot_release_providers:
            connector.save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)
        # Phase 2: siblings may now publish work that can enable slot reuse.
        for connector in self._non_slot_release_connectors:
            if isinstance(kv_layer, tuple) and isinstance(connector, ExampleConnector):
                for name, view in _example_kv_views(connector, layer_name, kv_layer):
                    connector.save_kv_layer(name, view, attn_metadata, **kwargs)
            else:
                connector.save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)

    def on_kv_cache_written(self, layer_name: str = "") -> None:
        # Phase 1: providers close their gates at the earliest cache-write hook.
        for connector in self._layerwise_slot_release_providers:
            hook = getattr(connector, "on_kv_cache_written", None)
            if callable(hook):
                hook(layer_name)
        # Phase 2: only then may sibling hooks publish reuse-enabling work.
        for connector in self._non_slot_release_connectors:
            hook = getattr(connector, "on_kv_cache_written", None)
            if callable(hook):
                hook(layer_name)

    def update_state_after_alloc(self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int):
        req_id = request.request_id
        assignments = {}
        chosen_connector = -1
        if self._range_load:
            # Resolve only the adopted prefix. Observers need its full length
            # but must not participate in async load completion.
            if num_external_tokens > 0:
                start = self._load_plans[req_id].assignments[0].load_range.start_token
                plan = self._resolve_plan_for_prefix(request, start + num_external_tokens)
                self._load_plans[req_id] = plan
                if plan.is_async:
                    self._async_load_connectors_to_send[req_id] = plan.connector_indices
                assignments = {a.connector_index: a for a in plan.assignments}
        else:
            chosen_connector = self._requests_to_connector.get(req_id, -1)

        for i, connector in enumerate(self._connectors):
            assignment = assignments.get(i)
            if assignment is not None:
                if assignment.use_range_api:
                    connector.update_state_after_alloc_for_range(request, blocks, assignment.load_range)
                else:
                    connector.update_state_after_alloc(request, blocks, assignment.load_range.num_tokens)
                continue

            # Every child connector observes the request's real blocks, which is
            # the upstream MultiConnector contract (vllm-project/vllm#46865).
            # The offloading scheduler needs them to notice the block IDs that
            # another connector allocated and to flush the store jobs that
            # still reference those blocks (vllm-project/vllm#47046).
            #
            # `requires_full_blocks_on_update_after_alloc` keeps its name, but
            # only the external token count is Ascend-specific now: the
            # producers that must observe the request's external tokens even
            # when a sibling connector serves the request still need them.
            needs_external_tokens = i == chosen_connector or bool(
                getattr(connector, "requires_full_blocks_on_update_after_alloc", False)
            )
            connector.update_state_after_alloc(
                request,
                blocks,
                num_external_tokens if needs_external_tokens else 0,
            )

    def _record_exclusive_hit(self, request: "Request", index: int, start: int, tokens: int, load_async: bool) -> None:
        # DSpark and preempted requests must use their designated provider.
        if self._range_load:
            self._load_plans[request.request_id] = self._single_load_plan(
                request,
                index,
                start,
                start + tokens,
                tuple(i == index and load_async for i in range(len(self._connectors))),
            )
        else:
            self._requests_to_connector[request.request_id] = index

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        # A target-only child cannot initialize the skipped draft context.
        if getattr(self, "_requires_full_dspark_prompt", False):
            return 0, False
        provider_index = getattr(self, "_dspark_prefix_provider_index", None)
        if provider_index is not None:
            tokens, load_async = self._connectors[provider_index].get_num_new_matched_tokens(
                request, num_computed_tokens
            )
            if tokens is not None and tokens > 0:
                self._record_exclusive_hit(request, provider_index, num_computed_tokens, tokens, load_async)
            return tokens, load_async

        # Recompute offload may contain an unhashed partial block that other
        # prefix-cache connectors cannot restore. Give its request state
        # priority regardless of connector ordering.
        for i, connector in enumerate(self._connectors):
            has_preempted_request = getattr(connector, "has_preempted_request", None)
            if has_preempted_request is None or not has_preempted_request(request.request_id):
                continue
            tokens, load_async = connector.get_num_new_matched_tokens(request, num_computed_tokens)
            if tokens is None:
                return None, False
            if tokens > 0:
                self._record_exclusive_hit(request, i, num_computed_tokens, tokens, load_async)
                return tokens, load_async
            break

        return super().get_num_new_matched_tokens(request, num_computed_tokens)

    def update_state_before_preempt(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
        num_computed_tokens: int,
    ) -> bool:
        offloaded = False
        for c in self._connectors:
            hook = getattr(c, "update_state_before_preempt", None)
            if hook is not None:
                offloaded = bool(hook(request, block_ids, num_computed_tokens)) or offloaded
        return offloaded

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        if not self._all_support_hma:
            assert len(block_ids) == 1, "HMA with multiple kv_cache_groups requires all sub-connectors to support HMA"
            return super().request_finished(request, block_ids[0])

        async_saves = 0
        kv_txfer_params = None
        for c in self._connectors:
            async_save, txfer_params = cast(SupportsHMA, c).request_finished_all_groups(request, block_ids)
            if async_save:
                async_saves += 1
            if txfer_params is not None:
                if kv_txfer_params is not None:
                    raise RuntimeError("Only one connector can produce KV transfer params")
                kv_txfer_params = txfer_params
        if async_saves > 1:
            self._extra_async_saves[request.request_id] = async_saves - 1

        self._requests_to_connector.pop(request.request_id, None)
        self._load_plans.pop(request.request_id, None)
        self._async_load_connectors_to_send.pop(request.request_id, None)

        return async_saves > 0, kv_txfer_params

    def get_kv_connector_kv_cache_events(self) -> "KVConnectorKVEvents | None":
        """Collect worker-side KV cache events from all child connectors."""
        combined = None
        for connector in self._connectors:
            events = connector.get_kv_connector_kv_cache_events()
            if events is None:
                continue
            if combined is None:
                combined = events
            else:
                combined.add_events(events.get_all_events())
                combined.increment_workers(events.get_number_of_workers())
        return combined

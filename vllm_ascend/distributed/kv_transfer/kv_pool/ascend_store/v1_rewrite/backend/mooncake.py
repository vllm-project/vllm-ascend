# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import json
import os
from collections.abc import Callable, Collection, Sequence
from functools import partial
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING

from vllm.distributed.utils import get_pp_indices
from vllm.logger import logger
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.core.kv_cache_compat import SlidingWindowSpec, UniformTypeKVCacheSpecs
from vllm_ascend.core.kv_cache_interface import is_prefix_cacheable
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import GlobalTE

from . import (
    BackendClient,
    ObjectBatch,
    Segments,
    _shard_suffix,
    bind_session,
    buffer_addresses_and_sizes,
    session_results,
    validate_qos,
)

if TYPE_CHECKING:
    from mooncake.engine import TransferEngine
    from mooncake.store import ExistOptions, MooncakeDistributedStore, ReplicateConfig
    from vllm.config import ParallelConfig, VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec


def open_mooncake(parallel: ParallelConfig, device_id: int, metadata_only: bool, defer: bool, qos: int | None):
    from mooncake import store
    from vllm.distributed.mooncake_store import _normalize_tenant_id, _parse_size
    from vllm.utils.network_utils import get_ip

    from vllm_ascend.distributed.parallel_state import get_global_rank

    with Path(os.environ["MOONCAKE_CONFIG_PATH"]).open(encoding="utf-8") as file:
        settings = json.load(file)
    if settings.get("protocol", "ascend") != "ascend":
        raise ValueError("Mooncake KV pooling requires protocol=ascend")
    fabric = os.getenv("ASCEND_ENABLE_USE_FABRIC_MEM") == "1"
    independent = _configure_store_qos(qos)
    hostname = get_ip()
    options = {
        "local_hostname": hostname,
        "metadata_server": settings["metadata_server"],
        "master_server_addr": os.getenv("MOONCAKE_MASTER") or settings["master_server_address"],
        "rdma_devices": "" if metadata_only else settings.get("device_name", ""),
        "protocol": "rpc_only" if metadata_only else "ascend",
        "global_segment_size": 0,
        "local_buffer_size": 0,
    }
    tenant = _normalize_tenant_id(settings.get("tenant_id"))
    if tenant != "default":
        options["tenant_id"] = tenant
    if not metadata_only:
        size = os.getenv("MOONCAKE_GLOBAL_SEGMENT_SIZE", settings.get("global_segment_size", 1 << 30))
        options["global_segment_size"] = _parse_size(size)
        if not fabric and not independent:
            options["local_buffer_size"] = _parse_size(settings.get("local_buffer_size", 1 << 30))
        if settings.get("enable_ssd_offload"):
            path = Path(settings.get("ssd_offload_path", ""))
            if not path.is_absolute():
                raise ValueError("Mooncake SSD offload requires an absolute ssd_offload_path")
            path = path / f"rank_{get_global_rank(parallel)}"
            path.mkdir(parents=True, exist_ok=True)
            options.update(enable_ssd_offload=True, ssd_offload_path=str(path))

    prefetch = bool(settings.get("enable_ssd_prefetch"))
    knobs = {
        name: int(settings[name])
        for name in ("ssd_prefetch_cooldown_sec", "ssd_prefetch_dedup_ttl_sec")
        if options.get("enable_ssd_offload") and settings.get(name) is not None
    }
    exist_options = None
    if prefetch or knobs:
        setup_doc = store.MooncakeDistributedStore.setup.__doc__ or ""
        if hasattr(store, "ExistOptions") and "enable_ssd_prefetch" in setup_doc:
            if prefetch:
                options["enable_ssd_prefetch"] = True
                exist_options = store.ExistOptions()
                exist_options.prefetch_to_memory = True
            options.update(knobs)
        else:
            logger.warning("Installed Mooncake SDK cannot configure SSD prefetch; using its defaults")
            prefetch, knobs = False, {}
    replica = store.ReplicateConfig()
    replica.prefer_alloc_in_same_node = settings.get("prefer_alloc_in_same_node", True)
    client = store.MooncakeDistributedStore()
    backend = MooncakeBackend(
        client, replicate_config=replica, fabric_memory=fabric, owns_client=True, device_id=device_id
    )
    if exist_options is not None:
        backend._lookup_options = (exist_options,)

    def setup():
        if not metadata_only:
            backend.set_device()
        if prefetch or knobs:
            args = {
                key: str(value).lower() if isinstance(value, bool) else str(value) for key, value in options.items()
            }
            code = client.setup(args)
        else:
            if not (metadata_only or fabric or independent):
                engine, backend._shared_buffers = _shared_engine(hostname)
                options["engine"] = engine.get_engine()
                options["local_hostname"] = f"{hostname}:{engine.get_rpc_port()}"
            code = client.setup(**options)
        if code != 0:
            raise RuntimeError(f"Mooncake setup failed with code {code} for {options['master_server_addr']}")
        if not metadata_only and settings.get("preferred_segment"):
            replica.preferred_segment = client.get_hostname() or options["local_hostname"]

    backend.configure(setup, defer=defer and fabric)
    return backend


def _configure_store_qos(qos: int | None):
    raw = os.getenv("ASCEND_GLOBAL_RESOURCE_CONFIG", "")
    if not raw and qos is None:
        return False
    resources = json.loads(raw) if raw else {}
    if qos is not None:
        resources.setdefault("store", {}).setdefault("comm_resource_config", {})["qos"] = qos
        os.environ["ASCEND_GLOBAL_RESOURCE_CONFIG"] = json.dumps(resources)
    else:
        comm = resources.get("store", {}).get("comm_resource_config", {})
        if "qos" in comm:
            validate_qos(comm["qos"])
    return True


def validate_layerwise_config(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, layouts: tuple[KVCacheSpec, ...]
):
    parallel = vllm_config.parallel_config
    pp_size = parallel.pipeline_parallel_size
    if pp_size > 1:
        layers = vllm_config.model_config.get_total_num_hidden_layers()
        partitions = (get_pp_indices(layers, rank, pp_size) for rank in range(pp_size))
        if any(start == end for start, end in partitions) or any(
            not group.layer_names for group in kv_cache_config.kv_cache_groups
        ):
            raise ValueError("Mooncake layerwise PP requires every stage to own layers in every KV cache group")
    if parallel.decode_context_parallel_size <= 1:
        return

    model = vllm_config.model_config
    if parallel.prefill_context_parallel_size > 1 or (vllm_config.additional_config or {}).get("enable_kvpp", False):
        raise ValueError("Mooncake layerwise DCP requires PCP=1 and enable_kvpp=false")
    heads = 1 if model.use_mla else model.get_total_num_kv_heads()
    if parallel.tensor_parallel_size // heads < parallel.decode_context_parallel_size:
        raise ValueError("Mooncake layerwise DCP requires at least one TP replica of each KV head per DCP rank")
    if vllm_config.cache_config.prefix_match_unit is not None:
        raise ValueError("Mooncake layerwise DCP requires an unset prefix_match_unit")

    sizes = set()
    for group_id, layout in enumerate(layouts):
        specs = layout.kv_cache_specs.values() if isinstance(layout, UniformTypeKVCacheSpecs) else (layout,)
        if any(not spec.dcp_sharded or isinstance(spec, (MambaSpec, SlidingWindowSpec)) for spec in specs):
            raise ValueError(f"KV cache group {group_id} cannot use Mooncake layerwise DCP")
        if is_prefix_cacheable(layout):
            block_sizes = {spec.block_size for spec in specs}
            if len(block_sizes) != 1:
                raise ValueError(f"Mooncake layerwise DCP requires one block size in cacheable group {group_id}")
            sizes.update(block_sizes)
    if sizes:
        smallest = min(sizes)
        if any(size % smallest for size in sizes):
            raise ValueError(f"Mooncake layerwise DCP block sizes must be divisible by {smallest}, got {sorted(sizes)}")


def mooncake_layer_key_template(
    group_id: int,
    rank: int,
    *,
    model: str,
    namespace: str = "",
    hybrid_layout: tuple[str, int] | None = None,
    pp_rank: int | None = None,
    pcp_shard: tuple[int, int] | None = None,
    dcp_shard: tuple[int, int] | None = None,
):
    if hybrid_layout is not None:
        layout, block_size = hybrid_layout
        stage = "" if pp_rank is None else f"@pp_rank:{pp_rank}"
        prefix = f"{model}@mooncake_hybrid_v1:{layout}{stage}@group:{group_id}@block:{block_size}@"
    elif namespace:
        prefix = f"{model}@{namespace}@pp_rank:{pp_rank or 0}@"
    else:
        prefix = f"{model}@"
    return prefix, f"@{rank}" + _shard_suffix(pcp_shard, dcp_shard)


class MooncakeBackend(BackendClient["MooncakeDistributedStore"]):
    """One adapter owns all range sessions on its SDK client, including when the client itself is borrowed."""

    def __init__(
        self,
        client: MooncakeDistributedStore,
        *,
        replicate_config: ReplicateConfig | None = None,
        shared_buffers: SharedMooncakeBuffers | None = None,
        fabric_memory: bool = False,
        owns_client: bool = False,
        device_id: int = 0,
    ):
        super().__init__(client, owns_client, device_id)
        self._shared_buffers = shared_buffers
        self._fabric_memory = fabric_memory
        self._reads: set[str] = set()
        self._writes: set[str] = set()
        self._put_options = {} if replicate_config is None else {"config": replicate_config}
        self._lookup_options: tuple[ExistOptions, ...] = ()

    def register_buffer(self, address: int, size: int, *, host: bool):
        if host:
            raise ValueError("Mooncake requires device buffers")
        if self._fabric_memory:
            return
        if self._shared_buffers is not None:
            self._shared_buffers.acquire(address, size)
        elif self._client.register_buffer(address, size) != 0:
            raise RuntimeError(f"Mooncake failed to register buffer {address:#x}")

    def unregister_buffer(self, address: int, size: int):
        if self._fabric_memory:
            return
        if self._shared_buffers is not None:
            self._shared_buffers.release(address)
        elif self._client.unregister_buffer(address) != 0:
            raise RuntimeError(f"Mooncake failed to unregister buffer {address:#x}")

    def lookup(self, keys: Sequence[str]):
        if self._setup is not None:
            return (False,) * len(keys)
        states = self._client.batch_is_exist(list(keys), *self._lookup_options) if keys else ()
        if any(state not in (0, 1) for state in states):
            raise RuntimeError("Mooncake could not determine object readability")
        return tuple(state == 1 for _, state in zip(keys, states, strict=True))

    def reset_store(self) -> bool:
        return self._client.remove_all(force=True) >= 0

    def load(self, objects: ObjectBatch):
        rows = [(key, segments) for key, _, segments in objects]
        return _copy_rows(self._client.batch_get_into_multi_buffers, rows)

    def store(self, objects: ObjectBatch):
        unique = {key: segments for key, _, segments in objects}
        put = partial(self._client.batch_put_from_multi_buffers, **self._put_options)
        written = dict(zip(unique, _copy_rows(put, list(unique.items())), strict=True))
        return tuple(written[key] for key, _, _ in objects)

    def open_load(self, objects: tuple[tuple[str, int], ...]):
        keys = tuple(key for key, _ in objects)
        unique = list(dict.fromkeys(key for key in keys if key not in self._reads))
        self._reads.update(unique)
        codes = self._client.batch_get_session_start(unique) if unique else ()
        opened = _opened_sessions(unique, codes, self._reads)
        copy = partial(_copy_rows, self._client.batch_get_into_multi_buffer_ranges, ranged=True)
        return bind_session(keys, opened, set(), copy, self._release)

    def open_store(self, objects: tuple[tuple[str, int], ...]):
        sizes = dict(objects)
        candidates = tuple(key for key in sizes if key not in self._writes)
        existing = {key for key, readable in zip(candidates, self.lookup(candidates), strict=True) if readable}
        missing = [key for key in candidates if key not in existing]
        opened = {}
        if missing:
            self._writes.update(missing)
            codes = self._client.batch_put_session_start(missing, [sizes[key] for key in missing], **self._put_options)
            opened = _opened_sessions(missing, codes, self._writes)
        copy = partial(_copy_rows, self._client.batch_put_from_multi_buffer_ranges, ranged=True)
        return bind_session(tuple(key for key, _ in objects), opened, existing, copy, self._publish, write=True)

    def release_resources(self):
        self._release(self._reads)
        if self._writes:
            self._revoke(list(self._writes))
        if self._reads:
            raise RuntimeError("Mooncake could not release all read sessions")

    def _release(self, keys: Collection[str]) -> Collection[str]:
        if keys and self._client.batch_get_session_end(list(keys)) != 0:
            return ()
        self._reads.difference_update(keys)
        return keys

    def _publish(self, complete: dict[str, bool]):
        ready = [key for key, ok in complete.items() if ok]
        codes = self._client.batch_put_session_end(ready) if ready else ()
        published = {key for key, code in zip(ready, codes, strict=True) if code == 0}
        self._writes.difference_update(published)
        revoked = [key for key in complete if key not in published]
        if revoked:
            self._revoke(revoked)
        return published

    def _revoke(self, keys: list[str]):
        codes = self._client.batch_put_session_revoke(keys)
        revoked = {key for key, code in zip(keys, codes, strict=True) if code == 0}
        self._writes.difference_update(revoked)
        if len(revoked) != len(keys):
            raise RuntimeError("Mooncake could not revoke all incomplete writes")


class SharedMooncakeBuffers:
    """All owners borrowing the same transfer engine share this registration table."""

    def __init__(self, engine: TransferEngine):
        self._engine = engine
        self._lock = Lock()
        self._buffers: dict[int, tuple[int, int]] = {}

    def acquire(self, address: int, size: int):
        with self._lock:
            length, users = self._buffers.get(address, (size, 0))
            if length != size:
                raise ValueError(f"Mooncake buffer {address:#x} already has a registration of {length} bytes")
            if not users and self._engine.register_memory(address, size) != 0:
                raise RuntimeError(f"Mooncake failed to register shared buffer {address:#x}")
            self._buffers[address] = size, users + 1

    def release(self, address: int):
        with self._lock:
            length, users = self._buffers[address]
            if users > 1:
                self._buffers[address] = length, users - 1
            elif self._engine.unregister_memory(address) != 0:
                raise RuntimeError(f"Mooncake failed to unregister shared buffer {address:#x}")
            else:
                del self._buffers[address]


# The P/D global_te unregisters its entire buffer list at once. Pool buffers need independent lifetimes.
_engine_owner = GlobalTE()
_registrations: SharedMooncakeBuffers | None = None


def _shared_engine(hostname: str):
    global _registrations
    engine = _engine_owner.get_transfer_engine(hostname, device_name=None)
    with _engine_owner.register_buffer_lock:
        if _registrations is None:
            _registrations = SharedMooncakeBuffers(engine)
        return engine, _registrations


def _opened_sessions(keys: Sequence[str], codes: Sequence[int], pending: set[str]):
    opened = {}
    for key, code in session_results(keys, codes):
        if code == 0:
            opened[key] = key
        else:
            pending.discard(key)
    return opened


def _copy_rows(operation: Callable[..., Sequence[int]], rows: list[tuple[str, Segments]], *, ranged: bool = False):
    if not rows:
        return ()
    keys, segments = zip(*rows)
    addresses, sizes = buffer_addresses_and_sizes(segments)
    if ranged:
        offsets = [[offset for _, _, offset in row] for row in segments]
        codes = operation(list(keys), addresses, sizes, offsets)
    else:
        codes = operation(list(keys), addresses, sizes)
    return tuple(code >= 0 for _, code in zip(rows, codes, strict=True))

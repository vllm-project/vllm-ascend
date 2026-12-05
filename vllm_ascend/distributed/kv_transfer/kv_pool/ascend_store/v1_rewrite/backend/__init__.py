# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence, Set
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import torch
from vllm.logger import logger

if TYPE_CHECKING:
    from memcache_hybrid import DistributedObjectStore
    from mooncake.store import MooncakeDistributedStore
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from .memcache import MemcacheBackend
    from .mooncake import MooncakeBackend

Segments = tuple[tuple[int, int, int], ...]
ObjectBatch = tuple[tuple[str, int, Segments], ...]
Results = tuple[bool, ...]
Completion = Results | Future[Results]
TransferObjects = Callable[[ObjectBatch], Completion]
TransferLayer = Callable[[dict[int, Segments]], Completion]
Finish = Callable[[Results], Completion]
OpenSession = Callable[[tuple[tuple[str, int], ...]], tuple[TransferLayer, Finish]]
Handle = TypeVar("Handle")
Client = TypeVar("Client", bound="DistributedObjectStore | MooncakeDistributedStore")


def open_backend(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, config: dict[str, Any], *, metadata_only: bool = False
) -> MemcacheBackend | MooncakeBackend:
    from vllm.platforms import current_platform
    from vllm.platforms.interface import set_assigned_physical_gpu_ids

    parallel = vllm_config.parallel_config
    if metadata_only:
        device_id = 0
        if config["backend"] == "memcache" and parallel.assigned_physical_gpu_ids is not None:
            set_assigned_physical_gpu_ids(parallel.assigned_physical_gpu_ids)
            device_id = current_platform.logical_device_id_to_visible_device_id(0)
    else:
        device_id = torch.npu.current_device()
    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    qos = validate_qos(extra["qos_priority"]) if "qos_priority" in extra else None
    model = vllm_config.model_config
    text = model.hf_text_config
    defer = not metadata_only and (
        getattr(text, "compress_ratios", None) is not None
        or getattr(model.hf_config, "compress_ratios", None) is not None
        or (hasattr(text, "index_topk") and vllm_config.cache_config.cache_dtype in ("fp8", "int8"))
        or "Qwen4ExpForConditionalGeneration" in (getattr(text, "architectures", None) or ())
    )
    if config["backend"] == "memcache":
        from .memcache import open_memcache

        return open_memcache(device_id, metadata_only, defer, qos)
    from .mooncake import open_mooncake

    return open_mooncake(parallel, device_id, metadata_only, defer, qos)


def validate_qos(value: object) -> int:
    if type(value) is not int or not 0 <= value <= 7:
        raise ValueError(f"KV pool QoS must be an integer from 0 to 7, got {value!r}")
    if value > 4:
        logger.warning("KV pool QoS %d requires matching transfer backend and switch configuration", value)
    return value


class BackendClient(Generic[Client]):
    def __init__(self, client: Client, owns_client: bool, device_id: int):
        self._client = client
        self._owns_client = owns_client
        self._device_id = device_id
        self._setup: Callable[[], None] | None = None
        self._setup_error: BaseException | None = None

    def set_device(self):
        torch.npu.set_device(self._device_id)

    def configure(self, setup: Callable[[], None], *, defer: bool):
        self._setup = setup
        if not defer:
            try:
                self.on_kv_cache_ready()
            except BaseException:
                self.close_client()
                raise

    def on_kv_cache_ready(self):
        if self._setup is not None:
            if self._setup_error is not None:
                raise RuntimeError("KV pool client setup previously failed") from self._setup_error
            try:
                self._setup()
            except BaseException as error:
                self._setup_error = error
                raise
            self._setup = None

    def close_client(self):
        if self._owns_client and self._client.close() not in (None, 0):
            raise RuntimeError("KV pool SDK client failed to close")
        self._owns_client = False
        self._setup = None
        self._setup_error = None


def object_key_template(
    group_id: int, rank: int, *, model: str, dcp_rank: int, pp_rank: int, cache_role: str, cache_family: str
):
    prefix = f"{model}@dcp:{dcp_rank}@head_or_tp_rank:{rank}@pp_rank:{pp_rank}@group:{group_id}"
    return f"{prefix}@cache_role:{cache_role}@cache_family:{cache_family}@", ""


def buffer_addresses_and_sizes(rows: Iterable[Segments]) -> tuple[list[list[int]], list[list[int]]]:
    addresses, sizes = [], []
    for segments in rows:
        row_addresses, row_sizes = [], []
        for address, size, _ in segments:
            row_addresses.append(address)
            row_sizes.append(size)
        addresses.append(row_addresses)
        sizes.append(row_sizes)
    return addresses, sizes


def session_results(keys: Sequence[str], codes: Sequence[int]):
    """Check the entire SDK reply before the caller changes ownership of any key."""
    if len(keys) != len(codes):
        raise ValueError(f"Received {len(codes)} session results for {len(keys)} keys")
    return zip(keys, codes)


def bind_session(
    keys: tuple[str, ...],
    opened: Mapping[str, Handle],
    existing: Set[str],
    copy: Callable[[list[tuple[Handle, Segments]]], Sequence[bool]],
    finish: Callable[[dict[str, bool]], Collection[str]],
    *,
    write: bool = False,
) -> tuple[TransferLayer, Finish]:
    def transfer(layer: dict[int, Segments]):
        if not opened:
            return tuple(keys[i] in existing for i in layer)
        rows: dict[str | int, tuple[Handle, Segments]] = {}
        for index, segments in layer.items():
            key = keys[index]
            if key in opened:
                rows.setdefault(key if write else index, (opened[key], segments))
        copied = dict(zip(rows, copy(list(rows.values())), strict=True)) if rows else {}
        return tuple(keys[i] in existing or copied.get(keys[i] if write else i, False) for i in layer)

    def close(complete: Results):
        ready = dict.fromkeys(opened, False)
        for key, ok in zip(keys, complete, strict=True):
            if ok and key in opened:
                ready[key] = True
        closed = finish(ready) if ready else ()
        return tuple(ok and (key in existing or key in closed) for key, ok in zip(keys, complete, strict=True))

    return transfer, close


def _shard_suffix(pcp_shard: tuple[int, int] | None, dcp_shard: tuple[int, int] | None):
    suffix = ""
    if pcp_shard is not None:
        size, rank = pcp_shard
        suffix = f"@pcp_size:{size}@pcp_rank:{rank}"
    if dcp_shard is not None:
        size, rank = dcp_shard
        suffix += f"@dcp_size:{size}@dcp_rank:{rank}"
    return suffix

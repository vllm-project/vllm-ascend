# Standard
import os
import threading
import time
from collections.abc import Callable
from enum import Enum
from typing import Any

import regex as re
import torch
from vllm.config import ParallelConfig, VllmConfig
from vllm.logger import logger
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    QOS_DEFAULT,
    QOS_VALUE_MAX,
    QOS_VALUE_MIN,
    QOS_WARNING_THRESHOLD,
    Backend,
    BatchResultShapeError,
    get_scheduler_device_id,
    parse_qos_from_extra_config,
    require_aligned_batch_results,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import (
    LayerwiseKeyBuilder,
    layerwise_cp_layout_digest,
    with_mtp_layer_order_namespace,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    BufferDescriptor,
    MemoryLocation,
    buffer_arrays,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    get_sharded_mamba_group_ids,
    infer_group_block_sizes,
)

_MEMCACHE_PROTOCOL_KEY = "ock.mmc.local_service.protocol"
_MEMCACHE_DRAM_SIZE = "ock.mmc.local_service.dram.size"
_MEMCACHE_HBM_SIZE = "ock.mmc.local_service.hbm.size"
_MEMCACHE_STORAGE_ENABLED = "ock.mmc.local_service.storage.enabled"
_MEMCACHE_STORAGE_PREFETCH_ENABLED = "ock.mmc.storage.prefetch.enabled"
_ZERO_SIZE = re.compile(r"(?:0+(?:\.0*)?|\.0+)\s*(?:b|[kmgt]b?)?", re.IGNORECASE | re.ASCII)
_PCP_DCP_KEY_NAMESPACE = "memcache-cp-v3"


def _cp_layout_namespace(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig, block_sizes: list[int]) -> str:
    digest = layerwise_cp_layout_digest(vllm_config, kv_cache_config, block_sizes)
    return f"{_PCP_DCP_KEY_NAMESPACE}:{digest}"


def _validate_stacked_pcp_dcp_topology(vllm_config: VllmConfig, tp_size: int, pcp_size: int, dcp_size: int) -> None:
    if dcp_size not in (pcp_size, pcp_size * tp_size):
        raise ValueError(f"Stacked DCP must span PCP or PCP x TP; got PCP={pcp_size}, TP={tp_size}, DCP={dcp_size}.")
    if dcp_size == pcp_size * tp_size and tp_size > 1:
        model_config = vllm_config.model_config
        num_kv_heads = 1 if model_config.use_mla else model_config.get_total_num_kv_heads()
        if num_kv_heads != 1:
            raise ValueError(
                "MemCache layerwise DCP spanning PCP x TP requires a single TP-replicated KV head "
                f"(MLA/MQA); got TP={tp_size}, PCP={pcp_size}, DCP={dcp_size}, num_kv_heads={num_kv_heads}."
            )


def _read_memcache_settings_from_path(
    config_path: str,
    *keys: str,
    reject_duplicates: bool,
) -> dict[str, str]:
    settings: dict[str, str] = {}
    with open(config_path, encoding="utf-8") as config_file:
        for line in config_file:
            line = line.strip()
            if not line or line.startswith(("#", ";")):
                continue
            key, separator, value = line.partition("=")
            key = key.strip()
            if not separator or key not in keys:
                continue
            if key in settings and reject_duplicates:
                raise ValueError(f"MemCache config '{config_path}' contains duplicate {key} entries.")
            settings.setdefault(key, value.strip())
            if not reject_duplicates and len(settings) == len(keys):
                break
    return settings


def read_memcache_local_settings(*keys: str, reject_duplicates: bool = True) -> dict[str, str]:
    config_path = os.getenv("MMC_LOCAL_CONFIG_PATH")
    if not config_path:
        raise ValueError("The environment variable 'MMC_LOCAL_CONFIG_PATH' is not set.")
    return _read_memcache_settings_from_path(config_path, *keys, reject_duplicates=reject_duplicates)


def memcache_meta_prefetch_configured() -> bool:
    # Prefer MMC_META_CONFIG_PATH for separated configs, and fall back to
    # MMC_LOCAL_CONFIG_PATH for MemCache 1.5 unified mmc.conf deployments.
    path = os.getenv("MMC_META_CONFIG_PATH") or os.getenv("MMC_LOCAL_CONFIG_PATH")
    if not path:
        return False
    try:
        value = _read_memcache_settings_from_path(
            path,
            _MEMCACHE_STORAGE_PREFETCH_ENABLED,
            reject_duplicates=False,
        ).get(_MEMCACHE_STORAGE_PREFETCH_ENABLED)
    except OSError:
        return False
    return value is not None and value.lower() == "true"


def validate_standalone_memcache_worker_config() -> None:
    error = (
        "AscendStore on A3 requires standalone MemCache. The worker's MemCache DRAM and HBM contributions "
        "must be zero because the standalone LocalService provides the KV pool capacity. "
        "Start the standalone LocalService and point the worker's MMC_LOCAL_CONFIG_PATH to its zero-capacity config."
    )
    try:
        settings = read_memcache_local_settings(_MEMCACHE_DRAM_SIZE, _MEMCACHE_HBM_SIZE, _MEMCACHE_STORAGE_ENABLED)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{error} {exc}") from exc

    dram_size = settings.get(_MEMCACHE_DRAM_SIZE)
    if dram_size is None:
        raise ValueError(f"{error} Missing required field {_MEMCACHE_DRAM_SIZE}. Set it to 0GB in the worker config.")

    # MemCache 1.5 allows sharing one mmc.conf across provider and worker by
    # setting MMC_LOCAL_SERVICE_DRAM_SIZE=0 on the worker, which overrides
    # dram.size and disables SSD storage for that process.
    env_dram_size = os.getenv("MMC_LOCAL_SERVICE_DRAM_SIZE")
    dram_zero_by_env = bool(env_dram_size and _ZERO_SIZE.fullmatch(env_dram_size.rstrip()))
    if env_dram_size and not dram_zero_by_env:
        raise ValueError(f"{error} Set MMC_LOCAL_SERVICE_DRAM_SIZE=0 or unset it.")

    # The SDK defaults to zero HBM and disabled SSD storage.
    hbm_size = settings.get(_MEMCACHE_HBM_SIZE, "0")
    if not dram_zero_by_env and not _ZERO_SIZE.fullmatch(dram_size):
        raise ValueError(f"{error} Set {_MEMCACHE_DRAM_SIZE}=0GB in that config or set MMC_LOCAL_SERVICE_DRAM_SIZE=0.")
    if not _ZERO_SIZE.fullmatch(hbm_size):
        raise ValueError(f"{error} Set {_MEMCACHE_HBM_SIZE}=0GB in that config.")
    if not dram_zero_by_env and settings.get(_MEMCACHE_STORAGE_ENABLED, "false").lower() != "false":
        raise ValueError(f"{error} Set {_MEMCACHE_STORAGE_ENABLED}=false in that config.")


def _get_memcache_protocol(*, reject_duplicates: bool = False) -> str | None:
    return read_memcache_local_settings(_MEMCACHE_PROTOCOL_KEY, reject_duplicates=reject_duplicates).get(
        _MEMCACHE_PROTOCOL_KEY
    )


def _uses_memcache_device_sdma(protocol: str | None) -> bool:
    """Return whether a single or layered MemCache protocol enables device_sdma."""
    if not protocol:
        return False
    return any(layer.strip() == "device_sdma" for layer in protocol.split(":"))


MEMCACHE_THREAD_START_WAIT_S = 0.1
_HISPARSE_GET_MAX_BYTES = 256 * 1024 * 1024

# memfabric (hybm) validates the host Ascend driver against its internal
# minimum-version whitelist at store init time. The Innerversion field is read
# from the driver version.info; a missing or empty file (e.g. a container that
# only mounts driver/lib64) makes that check fail with a misleading
# "driver does not support mf" error, so surface the file path explicitly.
ASCEND_DRIVER_VERSION_INFO_PATH = "/usr/local/Ascend/driver/version.info"


def _validate_device_ub_qos() -> None:
    """Validate MF_DEVICE_UB_QOS used by the MemCache store transfers.

    Only integers in [QOS_VALUE_MIN, QOS_VALUE_MAX] are supported; MemCache
    silently falls back to its default QoS on invalid values, so fail fast
    with a clear error instead.
    """
    qos_str = os.getenv("MF_DEVICE_UB_QOS")
    if qos_str is None or not qos_str.strip():
        return
    try:
        qos = int(qos_str)
    except ValueError as e:
        raise ValueError(
            f"Invalid MF_DEVICE_UB_QOS value {qos_str!r}: QoS must be an integer in [{QOS_VALUE_MIN}, {QOS_VALUE_MAX}]."
        ) from e
    if not (QOS_VALUE_MIN <= qos <= QOS_VALUE_MAX):
        raise ValueError(
            f"Invalid MF_DEVICE_UB_QOS value {qos}: QoS must be an integer in [{QOS_VALUE_MIN}, {QOS_VALUE_MAX}]."
        )
    if qos > QOS_WARNING_THRESHOLD:
        logger.warning(
            "QoS %d in MF_DEVICE_UB_QOS exceeds %d. "
            "Verify that the transfer backend and switch are configured for this priority.",
            qos,
            QOS_WARNING_THRESHOLD,
        )


def _read_driver_innerversion() -> str | None:
    """Read the Ascend driver Innerversion used by memfabric's whitelist check.

    Returns ``None`` when the version file is missing, empty, or lacks both the
    ``Innerversion`` and ``Version`` fields, which is exactly the situation
    that makes memfabric fail with a misleading "driver does not support mf".
    """
    if not os.path.isfile(ASCEND_DRIVER_VERSION_INFO_PATH):
        return None
    innerversion = None
    fallback_version = None
    try:
        with open(ASCEND_DRIVER_VERSION_INFO_PATH, encoding="utf-8", errors="replace") as version_file:
            for line in version_file:
                key, separator, value = line.strip().partition("=")
                if not separator:
                    continue
                key = key.strip()
                if key == "Innerversion":
                    innerversion = value.strip() or None
                elif key == "Version":
                    fallback_version = value.strip() or None
    except OSError:
        return None
    return innerversion or fallback_version


class MmcDirect(Enum):
    COPY_L2G = 0
    COPY_G2L = 1
    COPY_G2H = 2
    COPY_H2G = 3


# =========================================================================
# Layerwise key helpers
# =========================================================================
# The generic layers (worker / scheduler / layout) resolve these functions
# through the backend class; the key strings are wire
# formats shared with deployed clusters: a single character of drift turns
# hits into misses after an upgrade.
# tests/ut/distributed/ascend_store/test_backend.py locks the key formats
# with snapshot assertions.


def make_full_key(
    model_name: str,
    group_id: int,
    block_hash_hex: str,
    head_or_tp_rank: int,
    num_groups: int,
    pp_rank: int = 0,
    pp_size: int = 1,
) -> str:
    """Full-block key for the layerwise transfer.

    Single-group models use the PR #11585 format (model@hash@rank) for
    backward compatibility. Multi-group models include group_id
    (model@group_id@hash@rank) to distinguish groups.
    """
    pp_tag = f"@pp{pp_rank}" if pp_size > 1 else ""
    if num_groups > 1:
        return f"{model_name}@{group_id}{pp_tag}@{block_hash_hex}@{head_or_tp_rank}"
    return f"{model_name}{pp_tag}@{block_hash_hex}@{head_or_tp_rank}"


def _inject_device_ub_qos(extra_config: dict[str, Any] | None) -> None:
    """Use the worker connector priority, then the environment, then the pool default."""
    if extra_config is None:  # Scheduler client
        return
    qos = parse_qos_from_extra_config(extra_config)
    current = os.getenv("MF_DEVICE_UB_QOS")
    if qos is None:
        if current and current.strip():
            return
        qos = QOS_DEFAULT
    if current is not None and current.strip() and current.strip() != str(qos):
        logger.warning(
            "Overriding MF_DEVICE_UB_QOS=%s with qos=%s from kv_connector_extra_config.",
            current.strip(),
            qos,
        )
    os.environ["MF_DEVICE_UB_QOS"] = str(qos)
    logger.info("Injected MF_DEVICE_UB_QOS=%d.", qos)


def _make_session_replicate_config(session_ids: list[str]) -> Any:
    """Build a MemCache ReplicateConfig for request-affinity placement.

    ``sessionIds`` is a per-key list; keys whose session id is non-empty are
    placed on the node chosen for that session, co-locating the KV cache of
    one request on the same machine. ``replicaNum`` and
    ``preferredLocalServiceIDs`` keep their defaults (1 and empty).
    """
    from memcache_hybrid import ReplicateConfig  # type: ignore

    config = ReplicateConfig()
    config.sessionIds = list(session_ids)
    return config


# Capability of the installed memcache_hybrid SDK. ``None`` until probed; ``False`` means the
# SDK predates per-key session placement, so the backend keeps using the legacy call shapes.
_session_placement_supported: bool | None = None
_session_placement_probe_lock = threading.Lock()


def _probe_session_placement() -> bool:
    """Return whether ``ReplicateConfig`` exposes the per-key ``sessionIds`` placement hint."""
    global _session_placement_supported
    if _session_placement_supported is None:
        with _session_placement_probe_lock:
            if _session_placement_supported is None:
                try:
                    from memcache_hybrid import ReplicateConfig  # type: ignore

                    _session_placement_supported = hasattr(ReplicateConfig(), "sessionIds")
                except (ImportError, AttributeError):
                    _session_placement_supported = False
    return _session_placement_supported


def _disable_session_placement(reason: BaseException) -> None:
    global _session_placement_supported
    _session_placement_supported = False
    logger.warning(
        "memcache_hybrid does not support per-key session placement (%s: %s); "
        "falling back to default KV placement. Upgrade memcache_hybrid to keep session affinity.",
        type(reason).__name__,
        reason,
    )


def _call_with_session_placement(session_ids: list[str], func: Callable[..., Any], *args: Any) -> Any:
    """Call ``func(*args, replicate_config)`` when the SDK supports session placement.

    Every store path passes ``session_ids`` for writes, so an older ``memcache_hybrid``
    that neither accepts the extra ``ReplicateConfig`` argument nor exposes
    ``sessionIds`` must not break the backend: the call is retried once without the
    config and later calls go straight to the legacy shape (without affinity).
    """
    if not _probe_session_placement():
        return func(*args)
    try:
        return func(*args, _make_session_replicate_config(session_ids))
    except (TypeError, ImportError, AttributeError) as exc:
        _disable_session_placement(exc)
        return func(*args)


class MemcacheBackend(Backend):
    layerwise_data_plane = "gva"
    resident_only = False
    _prefer_local_allocation = False

    @classmethod
    def bind_layerwise_keys(
        cls,
        *,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        model_name: str,
        use_hybrid: bool,
        grouped_block_size: list[int],
    ) -> LayerwiseKeyBuilder:
        num_groups = len(grouped_block_size)
        parallel = vllm_config.parallel_config
        pp_size = parallel.pipeline_parallel_size
        tp_size = parallel.tensor_parallel_size
        pcp_size = parallel.prefill_context_parallel_size
        dcp_size = parallel.decode_context_parallel_size
        pcp_sharded_group_ids = get_sharded_mamba_group_ids(kv_cache_config)

        # With PCP + DCP, each context shard commits independently. Give each
        # shard its own object so an early commit cannot hide a missing shard.
        # Sharded recurrent states already have separate PCP head-shard keys.
        is_stacked_pcp_dcp = pcp_size > 1 and dcp_size > 1
        kv_cache_groups = kv_cache_config.kv_cache_groups
        dcp_sharded_group_ids: set[int] | None = None
        if is_stacked_pcp_dcp:
            _validate_stacked_pcp_dcp_topology(vllm_config, tp_size, pcp_size, dcp_size)
            dcp_sharded_group_ids = {
                group_id
                for group_id, group in enumerate(kv_cache_groups)
                # PCP-sharded groups must not also be DCP-sharded.
                if group.dcp_sharded and group_id not in pcp_sharded_group_ids
            }
        raw_block_sizes = infer_group_block_sizes(1, kv_cache_groups)
        corrected_state_spans = infer_group_block_sizes(1, kv_cache_groups, dcp_size=dcp_size) != [
            size * dcp_size for size in raw_block_sizes
        ]
        namespace = (
            _cp_layout_namespace(vllm_config, kv_cache_config, grouped_block_size)
            if is_stacked_pcp_dcp or corrected_state_spans
            else ""
        )
        namespace = with_mtp_layer_order_namespace(vllm_config, namespace)

        def make_key(group: int, block_hash: str, head: int, stage: int) -> str:
            return make_full_key(model_name, group, block_hash, head, num_groups, stage, pp_size)

        return LayerwiseKeyBuilder(
            make_key,
            pp_size,
            pcp_size,
            pcp_sharded_group_ids,
            dcp_size=dcp_size if is_stacked_pcp_dcp else 1,
            dcp_sharded_group_ids=dcp_sharded_group_ids,
            # Old objects may contain overwritten shards; never reuse them.
            namespace=namespace,
        )

    def __init__(
        self,
        parallel_config: ParallelConfig,
        device_id: int | None = None,
        init_bm: bool = True,
        lazy_init: bool = False,
        extra_config: dict[str, Any] | None = None,
    ):
        self._prefer_local_allocation = (extra_config or {}).get("prefer_local_allocation", False)
        if not isinstance(self._prefer_local_allocation, bool):
            raise ValueError("prefer_local_allocation must be a boolean")
        _inject_device_ub_qos(extra_config)
        _validate_device_ub_qos()
        self.device_id = torch.npu.current_device() if device_id is None else device_id
        self._init_bm = init_bm
        self._lazy_init = lazy_init and _uses_memcache_device_sdma(_get_memcache_protocol())

        self.store: Any | None = None
        self._store_initialized = False
        self._store_init_lock = threading.Lock()
        self._pending_buffers: tuple[list[int], list[int], bool] | None = None
        self._checked_buffer_sizes: dict[int, int] = {}

        if not self._lazy_init:
            self.store = self._setup_store()
            self._store_initialized = True

    def close(self) -> None:
        if self.store is not None:
            self.store.close()
            self.store = None
            self._store_initialized = False
            self._checked_buffer_sizes.clear()

    def ensure_initialized(self):
        if self._store_initialized:
            return

        with self._store_init_lock:
            if self._store_initialized:
                return

            logger.info("Initializing Memcache store. device_id=%d", self.device_id)
            self.store = self._setup_store()
            self._store_initialized = True
            self._register_buffers_if_needed()

    def _setup_store(self):
        try:
            from memcache_hybrid import DistributedObjectStore  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Please install memcache by following the instructions at "
                "https://gitee.com/ascend/memfabric_hybrid "  # noqa: E501
                "to run vLLM with MemcacheConnector."
            ) from e

        # Scheduler clients are metadata-only. Binding them with set_device()
        # creates an otherwise unnecessary EngineCore NPU context.
        if self._init_bm:
            self.set_device()
        store = DistributedObjectStore()

        # memfabric validates the host driver version during init. Surface the
        # effective version for diagnosis; the init failure below includes the
        # missing-file and mount hints when validation fails.
        driver_version = _read_driver_innerversion()
        if driver_version is not None:
            logger.info("Memcache driver Innerversion=%s", driver_version)

        try:
            res = store.init(self.device_id, init_bm=self._init_bm)
        except ValueError as e:
            logger.error("Configuration loading failed. error=%s. Check memcache config and environment.", e)
            raise
        except Exception as exc:
            logger.error("Store initialization failed. error=%s. Check memcache setup and dependencies.", exc)
            raise

        if res != 0:
            raise RuntimeError(
                f"MemCache (hybm) store initialization failed with return code {res}. "
                "A common cause is an Ascend driver version that does not meet "
                "the memfabric minimum requirement, or a missing/empty driver "
                f"version file at {ASCEND_DRIVER_VERSION_INFO_PATH} "
                f"(detected Innerversion: {driver_version or '<unknown>'}). "
                "Ensure the host Ascend driver directory is mounted into the "
                "container (e.g. -v /usr/local/Ascend/driver:/usr/local/Ascend/driver) "
                "and that the installed driver is supported by memfabric."
            )
        time.sleep(MEMCACHE_THREAD_START_WAIT_S)
        return store

    @classmethod
    def create_scheduler_client(cls, parallel_config: ParallelConfig):
        return cls(
            parallel_config,
            device_id=get_scheduler_device_id(parallel_config),
            init_bm=False,
        )

    @classmethod
    def create_scheduler_data_client(cls, parallel_config: ParallelConfig):
        """Create the single data-capable Memcache client in a scheduler.

        Memcache initialization is process-global, so a metadata-only client
        cannot be upgraded later by constructing a second backend object.
        Callers that need scheduler-side data transfers must select this
        factory before the process performs its first Memcache initialization.
        """
        return cls(
            parallel_config,
            device_id=get_scheduler_device_id(parallel_config),
            init_bm=True,
        )

    def init_store(self, init_bm: bool = True):
        if self.store is not None:
            return
        self._init_bm = init_bm
        self.store = self._setup_store()
        self._store_initialized = True
        self._register_buffers_if_needed()

    def set_device(self):
        torch.npu.set_device(self.device_id)

    strict_get_results = True
    # Only workers have the runtime topology and local MemCache protocol.
    hisparse_validation_worker_only = True

    @classmethod
    def validate_hisparse_colocated_config(cls) -> None:
        from vllm.distributed.parallel_state import get_node_count

        protocol = _get_memcache_protocol(reject_duplicates=True)
        allowed = ("host_tcp", "device_sdma", "device_urma") if get_node_count() > 1 else ("host_tcp",)
        if protocol not in allowed:
            raise ValueError(
                f"HiSparse with AscendStore requires {_MEMCACHE_PROTOCOL_KEY}={' or '.join(allowed)} "
                f"in MMC_LOCAL_CONFIG_PATH, got {protocol!r}."
            )

    def _get_registered(
        self, keys: list[str], addrs: list[list[int]], sizes: list[list[int]], *, memory_location: MemoryLocation
    ) -> list[int] | None:
        if not len(keys) == len(addrs) == len(sizes):
            raise ValueError("MemCache bulk GET requires one buffer list per key")
        self.ensure_initialized()
        assert self.store is not None
        direction = MmcDirect.COPY_G2H if memory_location is MemoryLocation.HOST else MmcDirect.COPY_G2L
        result = []
        begin, batch_bytes = 0, 0
        # Both copy directions acquire read leases per SDK call. Bound each
        # call's payload, and send an indivisible oversized key on its own.
        try:
            for end in range(len(keys) + 1):
                key_bytes = sum(sizes[end]) if end < len(keys) else 0
                if end > begin and (end == len(keys) or batch_bytes + key_bytes > _HISPARSE_GET_MAX_BYTES):
                    result.extend(
                        require_aligned_batch_results(
                            "HiSparse Memcache GET",
                            keys[begin:end],
                            self.store.batch_get_into_layers(
                                keys[begin:end], addrs[begin:end], sizes[begin:end], direction.value
                            ),
                        )
                    )
                    begin, batch_bytes = end, 0
                batch_bytes += key_bytes
            return result
        except Exception:
            logger.exception("MemCache bulk GET failed for %d keys", len(keys))
            return None

    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        ptrs, sizes = buffer_arrays(buffers)
        self._pending_buffers = (ptrs, sizes, any(buffer.memory_location is MemoryLocation.HOST for buffer in buffers))
        self._register_buffers_if_needed()

    def unregister_buffer(self, ptrs: list[int], sizes: list[int]):
        if len(ptrs) != len(sizes):
            raise ValueError(f"ptrs and sizes must have the same length: {len(ptrs)} != {len(sizes)}")
        if not self._store_initialized:
            return
        assert self.store is not None
        for ptr, size in zip(ptrs, sizes):
            result = self.store.unregister_buffer(ptr, size)
            if result == 0 and self._checked_buffer_sizes.get(ptr) == size:
                del self._checked_buffer_sizes[ptr]

    def _register_buffers_if_needed(self):
        if self._pending_buffers is None or not self._store_initialized:
            return
        assert self.store is not None
        ptrs, sizes, check_result = self._pending_buffers
        if not check_result:
            for ptr, size in zip(ptrs, sizes):
                self.store.register_buffer(ptr, size)
            self._pending_buffers = None
            return

        # An SDK success can mean the same range was already registered. Keep
        # earlier successful registrations out of this call's rollback set.
        registered: dict[int, int] = {}
        try:
            for ptr, size in zip(ptrs, sizes, strict=True):
                previous_size = registered.get(ptr, self._checked_buffer_sizes.get(ptr))
                if previous_size == size:
                    continue
                if previous_size is not None:
                    raise RuntimeError(
                        f"HiSparse MemCache buffer registration failed: already registered with size={previous_size}, "
                        f"requested size={size}."
                    )
                result = self.store.register_buffer(ptr, size)
                if result != 0:
                    raise RuntimeError(f"HiSparse MemCache buffer registration failed: size={size}, result={result}.")
                registered[ptr] = size
        except Exception:
            for ptr, size in reversed(registered.items()):
                try:
                    result = self.store.unregister_buffer(ptr, size)
                    if result != 0:
                        logger.error("HiSparse MemCache buffer rollback failed: size=%s, result=%s", size, result)
                except Exception:
                    logger.exception("HiSparse MemCache buffer rollback failed: size=%s", size)
            raise
        else:
            self._checked_buffer_sizes.update(registered)
        finally:
            self._pending_buffers = None

    def exists(self, keys: list[str]) -> list[int]:
        if self._lazy_init and not self._store_initialized:
            logger.debug(
                "MemcacheBackend.exists called before store initialization; treating %d keys as missing.",
                len(keys),
            )
            return [0] * len(keys)
        assert self.store is not None
        return self.store.batch_is_exist(keys)

    def batch_get_key_info(self, keys: list[str]) -> list[Any] | None:
        if self._lazy_init and not self._store_initialized:
            logger.debug(
                "MemcacheBackend.batch_get_key_info called before store initialization; "
                "returning empty list for %d keys.",
                len(keys),
            )
            return []
        assert self.store is not None
        # Only the prefetch scheduler skips synchronous SSD rewarming.
        if self.resident_only:
            return self.store.batch_get_key_info(keys, 0)
        return self.store.batch_get_key_info(keys)

    def batch_get_into_buffers(
        self,
        keys: list[str],
        addrs: list[int],
        sizes: list[int],
        direction: int = MmcDirect.COPY_G2L.value,
    ) -> list[int] | None:
        if self._lazy_init and not self._store_initialized:
            logger.error(
                "Failed to get %d keys out of %d. Store is not initialized; "
                "call put() first to trigger initialization.",
                len(keys),
                len(keys),
            )
            logger.debug("Failed to get key details. keys=%s", keys)
            return None
        assert self.store is not None
        try:
            res = self.store.batch_get_into(keys, addrs, sizes, direction)
            failed_codes = [int(value) for value in res if value != 0]
            failed_count = len(failed_codes)
            if failed_count:
                error_codes = sorted(set(failed_codes))
                logger.error(
                    "Failed to get %d keys out of %d. error_codes=%s. Check key existence and memory state.",
                    failed_count,
                    len(keys),
                    error_codes,
                )
                logger.debug("Failed to get key details. keys=%s, result=%s", keys, res)
            return res
        except Exception as e:
            logger.error(
                "Failed to get %d keys out of %d. type=%s, error=%s. Check store state and network.",
                len(keys),
                len(keys),
                type(e).__name__,
                e,
            )
            logger.debug("Failed to get key details. keys=%s", keys)
            return None

    def batch_is_readable(self, keys: list[str]) -> list[bool]:
        """Map valid MemCache GVA metadata to the common readability contract."""
        if self._lazy_init and not self._store_initialized:
            return [False] * len(keys)
        key_infos = self.batch_get_key_info(keys)
        if key_infos is None or len(key_infos) != len(keys):
            logger.error(
                "Memcache readability query failed: expected=%d key infos, got=%s; treating as cache misses",
                len(keys),
                len(key_infos) if key_infos is not None else None,
            )
            return [False] * len(keys)
        readable = []
        for key_info in key_infos:
            if key_info is None:
                readable.append(False)
                continue
            try:
                size = int(key_info.size())
                raw_gvas = key_info.gva_list()
                gvas = [int(gva) for gva in raw_gvas] if raw_gvas else []
                readable.append(size > 0 and any(gva > 0 for gva in gvas))
            except (AttributeError, IndexError, TypeError, ValueError) as exc:
                raise BatchResultShapeError("batch_get_key_info returned invalid key metadata") from exc
        return readable

    def batch_alloc(
        self,
        keys: list[str],
        sizes: list[int],
        lease_ttl_ms: int = 0,
        session_ids: list[str] | None = None,
    ) -> list[int]:
        """Return GVAs, 0 for allocation failures, and UINT64_MAX for SSD hits.

        ``session_ids`` carries one session id per key so MemCache places the
        allocated objects of the same request on the same node; it must match
        ``keys`` in length when provided. ``replicaNum`` stays 1, which is the
        only value the session-affinity allocation contract allows.
        """
        if session_ids is not None and len(session_ids) != len(keys):
            raise ValueError(f"session_ids must have the same length as keys: {len(session_ids)} != {len(keys)}")
        self.ensure_initialized()
        assert self.store is not None
        if session_ids is not None:
            return _call_with_session_placement(session_ids, self.store.batch_alloc, keys, sizes, 1, lease_ttl_ms)
        if not self._prefer_local_allocation or not keys:
            return self.store.batch_alloc(keys, sizes, 1, lease_ttl_ms)
        if len(keys) != len(sizes):
            raise ValueError("sizes must have the same length as keys")

        # Keep the sender's layer-wise writes local while its service has space.
        # Explicit session placement above takes precedence. Readers still use
        # the global keys and can fetch the objects from any service.
        from memcache_hybrid import ReplicateConfig  # type: ignore

        placement = ReplicateConfig()
        placement.preferredLocalServiceIDs = [self.store.get_local_service_id()]
        gvas = list(self.store.batch_alloc(keys, sizes, 1, lease_ttl_ms, placement))
        if len(gvas) != len(keys):
            raise BatchResultShapeError("local batch_alloc returned an unexpected number of GVAs")

        # A zero GVA is a failed allocation. Never retry an existing lease or
        # the UINT64_MAX SSD sentinel, even on a partially successful batch.
        missing = [i for i, gva in enumerate(gvas) if gva == 0]
        if missing:
            retry = self.store.batch_alloc([keys[i] for i in missing], [sizes[i] for i in missing], 1, lease_ttl_ms)
            if len(retry) != len(missing):
                raise BatchResultShapeError("fallback batch_alloc returned an unexpected number of GVAs")
            for i, gva in zip(missing, retry, strict=True):
                gvas[i] = gva
        return gvas

    def soft_pin_add(self, keys: list[str], ttl_ms: int) -> list[int]:
        """Temporary mock until the native soft-pin API is generally available.

        No eviction protection is provided; validation requires a non-full pool.
        """
        return [0] * len(keys)

    def soft_pin_dec(self, keys: list[str]) -> list[int]:
        """Match the mocked add without calling the native soft-pin API."""
        return [0] * len(keys)

    def batch_add_lease(self, keys: list[str], lease_ttl_ms: int = 0) -> list[int]:
        assert self.store is not None
        return self.store.batch_add_lease(keys, lease_ttl_ms)

    def batch_remove_lease(self, keys: list[str]) -> int:
        assert self.store is not None
        return self.store.batch_remove_lease(keys)

    def batch_write_finish(self, keys: list[str], results: list[int]) -> list[int]:
        assert self.store is not None
        return self.store.batch_write_finish(keys, results)

    def get(
        self,
        key: list[str],
        addr: list[list[int]],
        size: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ):
        if memory_location is not None:
            return self._get_registered(key, addr, size, memory_location=memory_location)
        if self._lazy_init and not self._store_initialized:
            logger.error(
                "Failed to get %d keys out of %d. Store is not initialized; "
                "call put() first to trigger initialization.",
                len(key),
                len(key),
            )
            logger.debug("Failed to get key details. keys=%s", key)
            return
        assert self.store is not None
        try:
            res = self.store.batch_get_into_layers(key, addr, size, MmcDirect.COPY_G2L.value)
            failed_codes = [int(value) for value in res if value != 0]
            failed_count = len(failed_codes)
            if failed_count:
                error_codes = sorted(set(failed_codes))
                logger.error(
                    "Failed to get %d keys out of %d. error_codes=%s. Check key existence and memory state.",
                    failed_count,
                    len(key),
                    error_codes,
                )
                logger.debug("Failed to get key details. keys=%s, result=%s", key, res)
            return res
        except Exception as e:
            logger.error(
                "Failed to get %d keys out of %d. type=%s, error=%s. Check store state and network.",
                len(key),
                len(key),
                type(e).__name__,
                e,
            )
            logger.debug("Failed to get key details. keys=%s", key)
            return None

    def put(
        self,
        key: list[str],
        addr: list[list[int]],
        size: list[list[int]],
        session_ids: list[str] | None = None,
        *,
        memory_location: MemoryLocation | None = None,
    ) -> list[bool] | bool:
        """Store a batch, optionally co-locating keys of the same request.

        ``session_ids`` carries one session id per key. When provided, MemCache places keys sharing a session id on the
        same node so a request's KV cache is read back from one machine. It
        must be ``None`` or match ``key`` in length; reads never need it.
        """
        if session_ids is not None and len(session_ids) != len(key):
            raise ValueError(f"session_ids must have the same length as keys: {len(session_ids)} != {len(key)}")
        if memory_location is not None and not (len(key) == len(addr) == len(size)):
            logger.error("Invalid HiSparse MemCache PUT metadata: expected one address and size per key")
            return False
        self.ensure_initialized()
        assert self.store is not None
        try:
            direction = MmcDirect.COPY_H2G if memory_location is MemoryLocation.HOST else MmcDirect.COPY_L2G
            if session_ids is not None:
                res = _call_with_session_placement(
                    session_ids, self.store.batch_put_from_layers, key, addr, size, direction.value
                )
            else:
                res = self.store.batch_put_from_layers(key, addr, size, direction.value)
            if memory_location is not None:
                res = require_aligned_batch_results("HiSparse Memcache PUT", key, res)
            failed_codes = [int(value) for value in res if value != 0]
            failed_count = len(failed_codes)
            if failed_count:
                error_codes = sorted(set(failed_codes))
                logger.error(
                    "Failed to put %d keys out of %d. error_codes=%s. Check memory and store capacity.",
                    failed_count,
                    len(key),
                    error_codes,
                )
                logger.debug("Failed to put key details. keys=%s, result=%s", key, res)
                if self._lazy_init:
                    logger.warning("First DSV4(compress) request failure is expected. This is normal behavior.")
            return [int(value) == 0 for value in res]
        except Exception as e:
            logger.error(
                "Failed to put %d keys out of %d. type=%s, error=%s. Check store state and memory.",
                len(key),
                len(key),
                type(e).__name__,
                e,
            )
            logger.debug("Failed to put key details. keys=%s", key)
            if self._lazy_init:
                logger.warning("First DSV4(compress) request failure is expected. This is normal behavior.")
            return False

    def put_from(
        self,
        key: str,
        addr: int,
        size: int,
        direction: int = MmcDirect.COPY_L2G.value,
        session_id: str | None = None,
    ) -> int | None:
        """Store one object, optionally with a session-affinity placement.

        ``session_id`` is the single session id for this single-key write
        per the MemCache API contract; an empty string keeps the original
        placement. Content-addressed objects shared across requests (e.g.
        the EC embedding store) keep the default and use the original
        placement.
        """
        self.ensure_initialized()
        assert self.store is not None
        try:
            if session_id is not None:
                res = _call_with_session_placement([session_id], self.store.put_from, key, addr, size, direction)
            else:
                res = self.store.put_from(key, addr, size, direction)
            if res != 0:
                logger.error(
                    "Failed to put key %s. error_code=%s. Check memory and store capacity.",
                    key,
                    res,
                )
            return res
        except Exception as e:
            logger.error(
                "Failed to put key %s. type=%s, error=%s. Check store state and memory.",
                key,
                type(e).__name__,
                e,
            )
            return None

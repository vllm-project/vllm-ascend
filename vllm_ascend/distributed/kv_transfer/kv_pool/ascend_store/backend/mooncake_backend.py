# Standard
import functools
import json
import os
import threading
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, NamedTuple

import regex as re
import torch

# Third Party
from mooncake.store import ReplicateConfig  # type: ignore
from vllm.config import ParallelConfig
from vllm.logger import logger
from vllm.utils.network_utils import get_ip

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import mooncake_layerwise
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import (
    QOS_VALUE_MAX,
    QOS_VALUE_MIN,
    QOS_WARNING_THRESHOLD,
    Backend,
    BatchResultShapeError,
    StoreCapacityError,
    TransferCompletionUnknown,
    parse_qos_from_extra_config,
    require_aligned_batch_results,
    set_scheduler_device,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import LayerwiseKeyBuilder
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import (
    BufferDescriptor,
    MemoryLocation,
    buffer_arrays,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import get_sharded_mamba_group_ids
from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te
from vllm_ascend.distributed.parallel_state import get_global_rank

DEFAULT_GLOBAL_SEGMENT_SIZE = 1073741824  # 1.0 GiB
DEFAULT_LOCAL_BUFFER_SIZE = 1073741824  # 1.0 GiB
DEFAULT_TENANT_ID = "default"
# Mooncake store ErrorCode values pinned to mooncake-transfer-engine-npu 0.3.14.post1:
# -200 (NO_AVAILABLE_HANDLE): store capacity exhaustion before transfer starts.
# -704 (OBJECT_NOT_FOUND): key missing/evicted during GET without writing destination.
MOONCAKE_ERR_NO_AVAILABLE_HANDLE = -200
MOONCAKE_ERR_OBJECT_NOT_FOUND = -704
MOONCAKE_LAYERWISE_CLIENT_METHODS = (
    "batch_put_session_start",
    "batch_put_from_multi_buffer_ranges",
    "batch_put_session_end",
    "batch_put_session_revoke",
    "batch_get_session_start",
    "batch_get_into_multi_buffer_ranges",
    "batch_get_session_end",
)
_KVPOOL_RANGE_DEBUG_PREFIX = "[KVPOOL_RANGE_DEBUG]"


def _emit_whole_key_debug_event(direction: str, key_count: int) -> None:
    try:
        if not get_ascend_config().kv_pool_range_debug:
            return
        payload = {
            "event": "whole_key",
            "direction": direction,
            "key_count": int(key_count),
        }
        logger.info("%s %s", _KVPOOL_RANGE_DEBUG_PREFIX, json.dumps(payload, separators=(",", ":")))
    except Exception:
        pass


@functools.lru_cache(maxsize=1)
def _mooncake_setup_supports_ssd_offload() -> bool:
    """True when installed Mooncake exposes SSD kwargs on setup() (v0.3.11+)."""
    from mooncake.store import MooncakeDistributedStore  # type: ignore

    setup = MooncakeDistributedStore.setup
    try:
        import inspect

        sig = inspect.signature(setup)
        return "enable_ssd_offload" in sig.parameters
    except (TypeError, ValueError):
        # pybind11 overloaded bindings often reject inspect.signature
        doc = setup.__doc__ or ""
        return "enable_ssd_offload" in doc


@functools.lru_cache(maxsize=1)
def _mooncake_exist_options_class() -> type | None:
    """Return ``ExistOptions`` when the installed Mooncake exposes it."""
    try:
        from mooncake.store import ExistOptions  # type: ignore

        options = ExistOptions()
        if hasattr(options, "prefetch_to_memory"):
            return ExistOptions
    except Exception:
        pass
    return None


@functools.lru_cache(maxsize=1)
def _mooncake_supports_exist_prefetch() -> bool:
    """True when is_exist / batch_is_exist accept ``ExistOptions`` (RFC #2213, kvcache-ai/Mooncake#4272)."""
    return _mooncake_exist_options_class() is not None


@functools.lru_cache(maxsize=1)
def _mooncake_setup_has_config_dict() -> bool:
    """True when ``setup()`` has the config-dict overload that takes the prefetch keys (kvcache-ai/Mooncake#4272)."""
    try:
        from mooncake.store import MooncakeDistributedStore  # type: ignore

        doc = MooncakeDistributedStore.setup.__doc__ or ""
    except Exception:
        return False
    if not isinstance(doc, str):
        return False
    return "Supported keys:" in doc and "enable_ssd_prefetch" in doc


def _stringify_setup_cfg(cfg: dict[str, object]) -> dict[str, str]:
    # pybind copies every value through py::str; TryParseBool wants true/false.
    out: dict[str, str] = {}
    for key, val in cfg.items():
        if val is True:
            out[key] = "true"
        elif val is False:
            out[key] = "false"
        else:
            out[key] = str(val)
    return out


class SsdPrefetchConf(NamedTuple):
    """Resolved SSD-prefetch configuration, built once at store setup.

    knobs carries only the throttle keys the user set; the master switch is
    written separately on the config-dict path. use_dict_setup means setup
    must take the config-dict overload, so the store owns its TransferEngine.
    """

    enabled: bool
    options: Any | None
    knobs: dict[str, object]
    use_dict_setup: bool

    @classmethod
    def disabled(cls) -> "SsdPrefetchConf":
        return cls(enabled=False, options=None, knobs={}, use_dict_setup=False)


_SSD_PREFETCH_KNOB_KEYS = ("ssd_prefetch_cooldown_sec", "ssd_prefetch_dedup_ttl_sec")


def _resolve_ssd_prefetch(config: "MooncakeStoreConfig", contribute_memory: bool) -> SsdPrefetchConf:
    """Resolve prefetch for both requesting clients and local SSD holders.

    A requester needs its own prefetch runtime to find and contact remote SSD
    holders, even when it contributes no segment or local SSD storage. Every
    enabled client must use config-dict setup to initialize that runtime.
    """
    # Only local SSD holders receive throttle overrides. Requesting clients
    # without local SSD offload retain Mooncake's per-client defaults.
    knobs: dict[str, object] = {}
    if contribute_memory and config.enable_ssd_offload and _mooncake_supports_exist_prefetch():
        for key in _SSD_PREFETCH_KNOB_KEYS:
            value = getattr(config, key, None)
            if value is not None:
                knobs[key] = value

    enabled = bool(getattr(config, "enable_ssd_prefetch", False))
    if enabled and not _mooncake_supports_exist_prefetch():
        logger.warning(
            "enable_ssd_prefetch is true, but the installed Mooncake does not support ExistOptions on "
            "batch_is_exist / is_exist (kvcache-ai/Mooncake#4272; concept from RFC #2213). Upgrade Mooncake "
            "to a version that implements this feature. Prefetch will be disabled."
        )
        enabled = False
    elif enabled and not _mooncake_setup_has_config_dict():
        logger.warning(
            "enable_ssd_prefetch is true, but the installed Mooncake setup() has no config-dict overload "
            "to receive it (kvcache-ai/Mooncake#4272). Prefetch will be disabled."
        )
        enabled = False

    # The keyword overload takes neither the knobs nor the master switch;
    # anything undeliverable is dropped rather than crashing setup().
    use_dict_setup = bool(knobs or enabled) and _mooncake_setup_has_config_dict()
    if knobs and not use_dict_setup:
        logger.warning(
            "SSD prefetch knobs are set, but the installed Mooncake setup() has no config-dict overload "
            "to receive them (kvcache-ai/Mooncake#4272). The knobs will be ignored."
        )
        knobs = {}

    options = None
    if enabled:
        logger.info("Mooncake SSD prefetch on exist enabled.")
        options_cls = _mooncake_exist_options_class()
        assert options_cls is not None  # guaranteed by the gates above
        options = options_cls()
        options.prefetch_to_memory = True
    return SsdPrefetchConf(enabled=enabled, options=options, knobs=knobs, use_dict_setup=use_dict_setup)


def _ssd_setup_kwargs(config: "MooncakeStoreConfig") -> dict[str, object]:
    """Keyword args for store.setup(); empty on old Mooncake or when SSD is off."""
    if not config.enable_ssd_offload:
        return {}
    if not _mooncake_setup_supports_ssd_offload():
        raise RuntimeError(
            "mooncake.json has enable_ssd_offload=true, but the installed "
            "Mooncake does not support enable_ssd_offload/ssd_offload_path in "
            "MooncakeDistributedStore.setup(). Upgrade Mooncake to v0.3.11 or "
            "later (see Mooncake ssd-offload.md Step 3A), or set "
            "enable_ssd_offload to false."
        )
    kwargs: dict[str, object] = {
        "enable_ssd_offload": config.enable_ssd_offload,
        "ssd_offload_path": config.ssd_offload_path,
    }
    return kwargs


def _validate_store_qos() -> None:
    """Validate the store QoS configured via ASCEND_GLOBAL_RESOURCE_CONFIG.

    KV pool transfers go through the Mooncake store, whose HIXL QoS comes from
    the ``store.comm_resource_config.qos`` field. The top-level
    ``comm_resource_config.qos`` belongs to other HIXL users and is not
    validated here. Only integers in [QOS_VALUE_MIN, QOS_VALUE_MAX] are
    supported; an invalid value fails fast with a clear error instead of an
    obscure failure inside the transfer engine.
    """
    config_str = os.getenv("ASCEND_GLOBAL_RESOURCE_CONFIG")
    if not config_str:
        return
    try:
        config = json.loads(config_str)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"ASCEND_GLOBAL_RESOURCE_CONFIG is not valid JSON: {e}. "
            'Expected e.g. \'{"store": {"comm_resource_config": {"qos": 3}}}\'.'
        ) from e
    if not isinstance(config, dict):
        return
    store_config = config.get("store")
    if not isinstance(store_config, dict):
        return
    comm_resource_config = store_config.get("comm_resource_config")
    if not isinstance(comm_resource_config, dict) or "qos" not in comm_resource_config:
        return
    qos = comm_resource_config["qos"]
    if isinstance(qos, bool) or not isinstance(qos, int) or not (QOS_VALUE_MIN <= qos <= QOS_VALUE_MAX):
        raise ValueError(
            f"Invalid store QoS {qos!r} in ASCEND_GLOBAL_RESOURCE_CONFIG "
            f"(store.comm_resource_config.qos): QoS must be an integer in "
            f"[{QOS_VALUE_MIN}, {QOS_VALUE_MAX}]."
        )
    if qos > QOS_WARNING_THRESHOLD:
        logger.warning(
            "QoS %d in ASCEND_GLOBAL_RESOURCE_CONFIG (store.comm_resource_config.qos) exceeds %d. "
            "Verify that the transfer backend and switch are configured for this priority.",
            qos,
            QOS_WARNING_THRESHOLD,
        )


def _inject_store_qos(extra_config: dict[str, Any] | None) -> None:
    """Inject the QoS from kv_connector_extra_config into the
    ``store.comm_resource_config.qos`` field of ASCEND_GLOBAL_RESOURCE_CONFIG.

    The QoS is parsed from the connector's extra_config passed by the pool
    worker; the call is a no-op when no qos is configured. Merges into the
    existing config so other HIXL fields (protocol_desc, listen_port, ...)
    are preserved. An explicit extra-config value overrides a qos already
    present in the environment.
    """
    qos = parse_qos_from_extra_config(extra_config)
    if qos is None:
        return
    config_str = os.getenv("ASCEND_GLOBAL_RESOURCE_CONFIG")
    config: dict[str, Any] = {}
    if config_str is not None and config_str.strip():
        try:
            config = json.loads(config_str)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"ASCEND_GLOBAL_RESOURCE_CONFIG is not valid JSON: {e}. "
                'Expected e.g. \'{"store": {"comm_resource_config": {"qos": 3}}}\'.'
            ) from e
        if not isinstance(config, dict):
            raise ValueError(
                "ASCEND_GLOBAL_RESOURCE_CONFIG must be a JSON object when qos_priority "
                "is set in kv_connector_extra_config."
            )
    store_config = config.setdefault("store", {})
    if not isinstance(store_config, dict):
        raise ValueError("The 'store' field of ASCEND_GLOBAL_RESOURCE_CONFIG must be a JSON object.")
    comm_resource_config = store_config.setdefault("comm_resource_config", {})
    if not isinstance(comm_resource_config, dict):
        raise ValueError(
            "The 'store.comm_resource_config' field of ASCEND_GLOBAL_RESOURCE_CONFIG must be a JSON object."
        )
    existing_qos = comm_resource_config.get("qos")
    if existing_qos is not None and existing_qos != qos:
        logger.warning(
            "Overriding store.comm_resource_config.qos=%s from ASCEND_GLOBAL_RESOURCE_CONFIG "
            "with qos=%s from kv_connector_extra_config.",
            existing_qos,
            qos,
        )
    comm_resource_config["qos"] = qos
    os.environ["ASCEND_GLOBAL_RESOURCE_CONFIG"] = json.dumps(config)
    logger.info(
        "Injected store.comm_resource_config.qos=%d from kv_connector_extra_config into ASCEND_GLOBAL_RESOURCE_CONFIG.",
        qos,
    )


class MooncakeBackend(Backend):
    layerwise_data_plane: str | None = "block_key"
    LAYERWISE_SEND_FENCE_BACKLOG = 8

    @classmethod
    def bind_layerwise_keys(
        cls,
        *,
        vllm_config: Any,
        kv_cache_config: Any,
        model_name: str,
        use_hybrid: bool,
        grouped_block_size: list[int],
    ) -> LayerwiseKeyBuilder:
        parallel = vllm_config.parallel_config
        cache_config = getattr(vllm_config, "cache_config", None)

        def parallel_size(name: str) -> int:
            value = getattr(parallel, name, 1)
            return value if isinstance(value, int) and not isinstance(value, bool) else 1

        pcp_size = parallel_size("prefill_context_parallel_size")
        dcp_size = parallel_size("decode_context_parallel_size")
        stacked_cp = pcp_size > 1 and dcp_size > 1
        if dcp_size > 1 and (getattr(vllm_config, "additional_config", None) or {}).get("enable_kvpp", False):
            raise ValueError("Mooncake layerwise DCP does not support enable_kvpp layer-sharded caches")
        if dcp_size > 1:
            mooncake_layerwise.validate_dcp_groups(kv_cache_config)
            model_config = getattr(vllm_config, "model_config", None)
            tp_size = parallel.tensor_parallel_size
            if stacked_cp:
                if dcp_size not in (pcp_size, pcp_size * tp_size):
                    raise ValueError(
                        f"Stacked DCP must span PCP or PCP x TP; got PCP={pcp_size}, TP={tp_size}, DCP={dcp_size}."
                    )
                if not getattr(model_config, "use_mla", False):
                    raise ValueError("Mooncake layerwise PCP + DCP requires a model with use_mla=True.")
            else:
                num_kv_heads = (
                    1
                    if getattr(model_config, "use_mla", False)
                    else int(getattr(model_config, "get_total_num_kv_heads", lambda: 1)())
                )
                put_step = tp_size // num_kv_heads if num_kv_heads < tp_size else 1
                if put_step < dcp_size:
                    raise ValueError(
                        "Mooncake layerwise DCP requires put_step >= decode_context_parallel_size; got "
                        f"put_step={put_step}, num_kv_heads={num_kv_heads}, "
                        f"tensor_parallel_size={tp_size}, decode_context_parallel_size={dcp_size}."
                    )
            if getattr(cache_config, "prefix_match_unit", None) is not None:
                raise ValueError("Mooncake layerwise DCP does not support prefix_match_unit.")
        mooncake_layerwise.validate_pp_groups(kv_cache_config, parallel)
        if stacked_cp:
            namespace = mooncake_layerwise.stacked_cp_layout_namespace(vllm_config, kv_cache_config, grouped_block_size)
        else:
            namespace = mooncake_layerwise.layerwise_topology_namespace(vllm_config, kv_cache_config)
        pp_size = parallel.pipeline_parallel_size
        pcp_sharded_group_ids = get_sharded_mamba_group_ids(kv_cache_config)
        if pp_size > 1:
            logger.info(
                "Mooncake PP namespace=%s rank=%d pp_size=%d config_block_size=%s group_block_sizes=%s",
                namespace,
                parallel.rank,
                pp_size,
                vllm_config.cache_config.block_size,
                [mooncake_layerwise.group_block_size_signature(g) for g in kv_cache_config.kv_cache_groups]
                if kv_cache_config is not None
                else [],
            )
        if use_hybrid:
            layout = mooncake_layerwise.hybrid_layout_id(
                kv_cache_config, parallel.tensor_parallel_size, namespace=namespace
            )
            block_sizes = tuple(grouped_block_size)

            def make_key(group: int, block_hash: str, head: int, stage: int) -> str:
                return mooncake_layerwise.hybrid_block_key(
                    model_name,
                    layout,
                    group,
                    block_sizes[group],
                    block_hash,
                    head,
                    pp_rank=stage if pp_size > 1 else None,
                )

            return LayerwiseKeyBuilder(make_key, pp_size, pcp_size, pcp_sharded_group_ids, dcp_size)

        def make_single_group_key(group: int, block_hash: str, head: int, stage: int) -> str:
            return mooncake_layerwise.make_block_key(model_name, block_hash, head, namespace=namespace, pp_rank=stage)

        return LayerwiseKeyBuilder(make_single_group_key, pp_size, pcp_size, pcp_sharded_group_ids, dcp_size)

    @classmethod
    def send_fence_backlog(cls) -> int:
        return cls.LAYERWISE_SEND_FENCE_BACKLOG

    def __init__(
        self,
        parallel_config: ParallelConfig,
        lazy_init: bool = False,
        contribute_memory: bool = True,
        extra_config: dict[str, Any] | None = None,
    ):
        self.parallel_config = parallel_config
        self.config = MooncakeStoreConfig.load_from_env()
        if self.config.protocol != "ascend":
            raise NotImplementedError(f"MooncakeBackend does not support protocol {self.config.protocol!r}.")
        self.store: Any | None = None
        # Only device regions registered directly with this store. GlobalTE
        # releases and restores its own registrations in the worker hooks.
        self._device_regions: dict[int, int] = {}
        self._released_regions: set[int] = set()
        self._completion_unknown: bool = False
        self.local_seg: str | None = None
        self._configure_transfer_engine(extra_config)
        self.device_id = torch.npu.current_device()
        self._lazy_init = lazy_init and self._use_fabric_mem
        self._contribute_memory = contribute_memory
        self._store_initialized = False
        self._store_init_lock = threading.Lock()
        self._prefetch_conf = SsdPrefetchConf.disabled()

        if not self._lazy_init:
            self.store = self._setup_store()
            self._store_initialized = True

    def _assert_completion_known(self, operation: str) -> None:
        if getattr(self, "_completion_unknown", False):
            raise TransferCompletionUnknown(
                f"Mooncake {operation} refused because a prior transfer ended with unknown completion status."
            )

    # Only in-place recovery needs native teardown. Normal shutdown leaves it
    # to process exit to avoid unmapping fabric memory on an active device.
    def release_for_recovery(self) -> None:
        """Release the store's engine reference after its transfer threads exit."""
        if getattr(self, "_completion_unknown", False):
            raise TransferCompletionUnknown(
                "Mooncake recovery refused because a prior transfer ended with unknown completion status."
            )
        with self._store_init_lock:
            if self.store is not None:
                result = self.store.close()
                if result not in (None, 0):
                    raise RuntimeError(f"Mooncake store close failed: {result}")
                self.store = None
                self.local_seg = None
                self._store_initialized = False
                self._device_regions.clear()
                self._released_regions.clear()

    def _configure_transfer_engine(self, extra_config: dict[str, Any] | None) -> None:
        _inject_store_qos(extra_config)
        _validate_store_qos()
        self._use_fabric_mem = os.getenv("ASCEND_ENABLE_USE_FABRIC_MEM", "0") == "1"
        self._use_store_independent_te = bool(os.getenv("ASCEND_GLOBAL_RESOURCE_CONFIG")) and not self._use_fabric_mem

    def ensure_initialized(self):
        if self._store_initialized:
            return

        with self._store_init_lock:
            if self._store_initialized:
                return

            logger.info("Initializing Mooncake store. metadata_server=%s", self.config.metadata_server)
            self.store = self._setup_store()
            self._store_initialized = True

    def _setup_store(self):
        try:
            from mooncake.store import MooncakeDistributedStore  # type: ignore
        except ImportError as e:
            raise ImportError(
                "Please install mooncake by following the instructions at "
                "https://github.com/kvcache-ai/Mooncake/blob/main/doc/en/build.md "  # noqa: E501
                "to run vLLM with MooncakeConnector."
            ) from e

        self.set_device()
        store = MooncakeDistributedStore()
        local_hostname = get_ip()
        # Resolve prefetch once; everything below reads self._prefetch_conf.
        self._prefetch_conf = _resolve_ssd_prefetch(self.config, self._contribute_memory)
        # Scheduler-only clients must not register SSD storage with Mooncake,
        # which would inflate the active client count and reported SSD usage.
        ssd_kwargs = _ssd_setup_kwargs(self.config) if self._contribute_memory else {}
        # Each rank that contributes memory to the pool uses its own SSD
        # directory to avoid bucket file collisions. Key by the globally unique
        # rank so that DP/TP/PP/CP replicas never share a directory (dense and
        # MoE alike); only ranks that contribute memory need an offload dir.
        if ssd_kwargs and ssd_kwargs.get("ssd_offload_path"):
            global_rank = get_global_rank(self.parallel_config)
            rank_path = os.path.join(str(ssd_kwargs["ssd_offload_path"]), f"rank_{global_rank}")
            try:
                os.makedirs(rank_path, exist_ok=True)
            except OSError as e:
                raise RuntimeError(f"Failed to create per-rank SSD offload directory: {rank_path!r} ({e})")
            ssd_kwargs["ssd_offload_path"] = rank_path
        # The config-dict overload (needed to forward knobs) cannot share the
        # global TransferEngine; the keyword path keeps shared-TE mode.
        if self._prefetch_conf.use_dict_setup:
            ret = self._setup_store_config_dict(store, local_hostname, ssd_kwargs)
        else:
            ret = self._setup_store_kwargs(store, local_hostname, ssd_kwargs)

        if ret != 0:
            msg = "Initialize mooncake failed."
            logger.error(
                "Initialize mooncake failed. ret=%d, metadata_server=%s. Check mooncake config and network.",
                ret,
                self.config.metadata_server,
            )
            raise RuntimeError(msg)
        if self._use_store_independent_te and self._contribute_memory and self.config.preferred_segment:
            get_hostname = getattr(store, "get_hostname", None)
            if get_hostname is not None:
                configured_segment = get_hostname()
                if configured_segment:
                    self.local_seg = configured_segment
                    logger.info("Mooncake preferred segment for store worker: %s", self.local_seg)
        if ssd_kwargs:
            logger.info(
                "Mooncake SSD offload enabled (Mode A): path=%s",
                ssd_kwargs["ssd_offload_path"],
            )
        logger.info("Mooncake tenant_id=%s", self.config.tenant_id)
        return store

    def _setup_store_config_dict(
        self,
        store: Any,
        local_hostname: str,
        ssd_kwargs: dict[str, object],
    ) -> int:
        """setup(config) path. The store owns its TransferEngine."""
        self.local_seg = local_hostname
        # Buffer sizing matches the keyword path: a local buffer only when this
        # process contributes memory outside fabric-mem / store-independent-TE mode.
        setup_cfg: dict[str, object] = {
            "local_hostname": local_hostname,
            "metadata_server": self.config.metadata_server,
            "global_segment_size": self.config.global_segment_size if self._contribute_memory else 0,
            "local_buffer_size": (
                self.config.local_buffer_size
                if self._contribute_memory and not self._use_fabric_mem and not self._use_store_independent_te
                else 0
            ),
            "protocol": self.config.protocol,
            "rdma_devices": self.config.device_name or "",
            "master_server_addr": self.config.master_server_address,
        }
        if self.config.tenant_id != DEFAULT_TENANT_ID:
            setup_cfg["tenant_id"] = self.config.tenant_id
        if ssd_kwargs:
            setup_cfg["enable_ssd_offload"] = True
            setup_cfg["ssd_offload_path"] = ssd_kwargs["ssd_offload_path"]
        setup_cfg.update(self._prefetch_conf.knobs)
        if self._prefetch_conf.enabled:
            setup_cfg["enable_ssd_prefetch"] = True
        cfg_str = _stringify_setup_cfg(setup_cfg)
        logger.info(
            "Mooncake store.setup(config) enable_ssd_prefetch=%s",
            cfg_str.get("enable_ssd_prefetch", "false"),
        )
        return store.setup(cfg_str)

    def _setup_store_kwargs(
        self,
        store: Any,
        local_hostname: str,
        ssd_kwargs: dict[str, object],
    ) -> int:
        setup_kwargs = dict(ssd_kwargs)
        setup_kwargs.update(self._prefetch_conf.knobs)
        if self.config.tenant_id != DEFAULT_TENANT_ID:
            setup_kwargs["tenant_id"] = self.config.tenant_id
        # Scheduler clients only query the master. rpc_only skips TransferEngine
        # init, so this process does not AdxlEngine::Initialize on the replica's
        # first NPU. A shared or store-owned ascend engine stays alive across
        # worker sleep and exhausts HCCL streams during training.
        if not self._contribute_memory:
            self.local_seg = local_hostname
            return store.setup(
                local_hostname=self.local_seg,
                metadata_server=self.config.metadata_server,
                global_segment_size=0,
                local_buffer_size=0,
                protocol="rpc_only",
                rdma_devices="",
                master_server_addr=self.config.master_server_address,
                **setup_kwargs,
            )
        # ASCEND_ENABLE_USE_FABRIC_MEM: Enable unified memory address direct transmission scheme
        # and only can be used for 800 I/T A3 series.
        # Required supporting hardware versions are as follows:
        # ASCEND_GLOBAL_RESOURCE_CONFIG takes the same store-independent-TE setup path as fabric-mem.
        if not self._use_fabric_mem and not self._use_store_independent_te:
            transfer_engine = global_te.get_transfer_engine(local_hostname, device_name=None)
            self.local_seg = local_hostname + ":" + str(transfer_engine.get_rpc_port())
            return store.setup(
                local_hostname=self.local_seg,
                metadata_server=self.config.metadata_server,
                global_segment_size=self.config.global_segment_size if self._contribute_memory else 0,
                local_buffer_size=self.config.local_buffer_size if self._contribute_memory else 0,
                protocol=self.config.protocol,
                rdma_devices=self.config.device_name,
                master_server_addr=self.config.master_server_address,
                engine=transfer_engine.get_engine(),
                **setup_kwargs,
            )
        self.local_seg = local_hostname
        return store.setup(
            local_hostname=self.local_seg,
            metadata_server=self.config.metadata_server,
            global_segment_size=self.config.global_segment_size if self._contribute_memory else 0,
            local_buffer_size=0,
            protocol=self.config.protocol,
            rdma_devices=self.config.device_name,
            master_server_addr=self.config.master_server_address,
            **setup_kwargs,
        )

    @classmethod
    def create_scheduler_client(cls, parallel_config: ParallelConfig):
        set_scheduler_device(parallel_config)
        return cls(parallel_config, contribute_memory=False)

    def set_device(self):
        torch.npu.set_device(self.device_id)

    @classmethod
    def validate_hisparse_colocated_config(cls) -> None:
        # Closing the client after the SDK reports a timeout cannot protect a
        # pool allocation that the master has already made available for reuse.
        raise ValueError(
            "HiSparse with Mooncake is disabled because a timed-out PUT can overwrite another pool object "
            "(kvcache-ai/Mooncake#4491). Set backend=memcache and configure the host_tcp protocol."
        )

    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        if any(buffer.memory_location is MemoryLocation.HOST for buffer in buffers):
            raise ValueError("Mooncake does not support Host pool buffers")
        ptrs, sizes = buffer_arrays(buffers)
        if self._use_store_independent_te or self._prefetch_conf.use_dict_setup:
            assert self.store is not None
            for ptr, size in zip(ptrs, sizes):
                ret = self.store.register_buffer(ptr, size)
                if ret != 0:
                    logger.error(
                        "Failed to register buffer via store: ptr=%s, length=%s, ret=%s",
                        ptr,
                        size,
                        ret,
                    )
                else:
                    self._device_regions[ptr] = size
        elif not self._use_fabric_mem:
            local_hostname = get_ip()
            global_te.get_transfer_engine(local_hostname, device_name=None)
            global_te.register_buffer(ptrs, sizes)

    @staticmethod
    def _is_covered_by_regions(
        addr: int,
        size: int,
        sorted_starts: list[int],
        sorted_ends: list[int],
    ) -> bool:
        idx = bisect_right(sorted_starts, addr) - 1
        return idx >= 0 and addr + size <= sorted_ends[idx]

    @staticmethod
    def _merge_sorted_extents(extents: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
        if not extents:
            return [], []
        ordered = sorted((ptr, ptr + length) for ptr, length in extents if length > 0)
        starts: list[int] = []
        ends: list[int] = []
        for start, end in ordered:
            if starts and start <= ends[-1]:
                ends[-1] = max(ends[-1], end)
            else:
                starts.append(start)
                ends.append(end)
        return starts, ends

    def _active_registered_extents(self) -> tuple[list[int], list[int]] | None:
        if self._use_store_independent_te or self._prefetch_conf.use_dict_setup:
            raw = [(ptr, length) for ptr, length in self._device_regions.items() if ptr not in self._released_regions]
            return self._merge_sorted_extents(raw)
        if not self._use_fabric_mem:
            with global_te.register_buffer_lock:
                raw = [
                    (ptr, length)
                    for ptr, length in global_te.registered_buffers
                    if ptr not in global_te._unregistered_ptrs
                ]
            return self._merge_sorted_extents(raw)
        return None

    def register_buffer_checked(self, ptrs: list[int], lengths: list[int]) -> None:
        """Register shared-pool device regions with fail-fast coverage and checked rollback."""
        self._assert_completion_known("register_buffer_checked")
        self.ensure_initialized()
        if len(ptrs) != len(lengths):
            raise ValueError(f"register_buffer_checked ptr/length mismatch: {len(ptrs)} vs {len(lengths)}")
        for ptr, length in zip(ptrs, lengths):
            if (
                isinstance(ptr, bool)
                or not isinstance(ptr, int)
                or ptr <= 0
                or isinstance(length, bool)
                or not isinstance(length, int)
                or length <= 0
            ):
                raise ValueError(f"Invalid register_buffer_checked range: ptr={ptr!r}, length={length!r}")
        if not ptrs:
            return
        if self._use_store_independent_te or self._prefetch_conf.use_dict_setup:
            assert self.store is not None
            newly_registered: list[int] = []
            try:
                for ptr, length in zip(ptrs, lengths):
                    if (
                        ptr in self._device_regions
                        and ptr not in self._released_regions
                        and self._device_regions[ptr] >= length
                    ):
                        continue
                    ret = self.store.register_buffer(ptr, length)
                    if type(ret) is not int or ret != 0:
                        raise RuntimeError(
                            f"Mooncake store.register_buffer failed for ptr={ptr:#x}, length={length}, ret={ret!r}"
                        )
                    self._device_regions[ptr] = length
                    self._released_regions.discard(ptr)
                    newly_registered.append(ptr)
            except Exception as reg_exc:
                rollback_failed: list[int] = []
                for prev_ptr in reversed(newly_registered):
                    try:
                        unreg_ret = self.store.unregister_buffer(prev_ptr)
                    except Exception:
                        logger.warning(
                            "Failed to roll back Mooncake store registration for ptr=%#x; retaining tracked region",
                            prev_ptr,
                        )
                        rollback_failed.append(prev_ptr)
                        continue
                    if type(unreg_ret) is not int or unreg_ret != 0:
                        logger.warning(
                            "Mooncake store rollback unregister_buffer returned %r for ptr=%#x; retaining region",
                            unreg_ret,
                            prev_ptr,
                        )
                        rollback_failed.append(prev_ptr)
                        continue
                    self._device_regions.pop(prev_ptr, None)
                    self._released_regions.discard(prev_ptr)
                if rollback_failed:
                    self._completion_unknown = True
                    raise TransferCompletionUnknown(
                        f"Mooncake registration failed and rollback left {len(rollback_failed)} region(s) registered"
                    ) from reg_exc
                raise
        elif not self._use_fabric_mem:
            local_hostname = get_ip()
            global_te.get_transfer_engine(local_hostname, device_name=None)
            global_te.register_buffer(ptrs, lengths)
            extents = self._active_registered_extents()
            starts, ends = extents if extents is not None else ([], [])
            for ptr, length in zip(ptrs, lengths):
                if not self._is_covered_by_regions(ptr, length, starts, ends):
                    raise RuntimeError(
                        f"Mooncake GlobalTE registered_buffers do not cover shared-pool region "
                        f"[{ptr:#x}, {ptr + length:#x})"
                    )

    def unregister_buffer_checked(self, ptrs: list[int]) -> None:
        """Unregister store-owned device regions unless transfer completion is unknown."""
        self._assert_completion_known("unregister_buffer_checked")
        if not (self._use_store_independent_te or self._prefetch_conf.use_dict_setup):
            return
        for ptr in ptrs:
            if ptr not in self._device_regions or ptr in self._released_regions:
                continue
            assert self.store is not None
            ret = self.store.unregister_buffer(ptr)
            if type(ret) is not int or ret != 0:
                raise RuntimeError(f"Mooncake unregister_buffer failed for {ptr:#x} with code {ret!r}")
            self._device_regions.pop(ptr, None)
            self._released_regions.discard(ptr)

    def unregister_kv_caches(self) -> None:
        self._assert_completion_known("unregister_kv_caches")
        for ptr in self._device_regions:
            if ptr in self._released_regions:
                continue
            assert self.store is not None
            ret = self.store.unregister_buffer(ptr)
            if ret != 0:
                raise RuntimeError(f"Mooncake unregister_buffer failed for {ptr:#x} with code {ret}")
            self._released_regions.add(ptr)

    def restore_kv_caches(self) -> None:
        self._assert_completion_known("restore_kv_caches")
        for ptr, size in self._device_regions.items():
            if ptr not in self._released_regions:
                continue
            assert self.store is not None
            ret = self.store.register_buffer(ptr, size)
            if ret != 0:
                raise RuntimeError(f"Mooncake register_buffer failed for {ptr:#x} with code {ret}")
            self._released_regions.remove(ptr)

    def exists(self, keys: list[str]) -> list[int]:
        if self._lazy_init and not self._store_initialized:
            logger.debug(
                "MooncakeBackend.exists called before store initialization; treating %d keys as missing.",
                len(keys),
            )
            return [0] * len(keys)
        with self._store_init_lock:
            if self.store is None:
                return [0] * len(keys)
            if self._prefetch_conf.enabled and self._prefetch_conf.options is not None:
                return self.store.batch_is_exist(keys, self._prefetch_conf.options)
            return self.store.batch_is_exist(keys)

    def remove_all(self) -> None:
        """Delete every object on the Mooncake master. The client stays open."""
        if not self._store_initialized or self.store is None:
            return
        removed_count = self.store.remove_all(force=True)
        if removed_count < 0:
            raise RuntimeError(f"Mooncake remove_all failed with code {removed_count}")

    def batch_is_readable(self, keys: list[str]) -> list[bool]:
        """Map committed Mooncake objects to the common readability contract."""
        states = require_aligned_batch_results("batch_is_exist", keys, self.batch_is_exist(keys))
        if any(state not in (0, 1) for state in states):
            raise BatchResultShapeError("batch_is_exist returned states other than 0 or 1")
        return [state == 1 for state in states]

    def _build_replicate_config(self) -> ReplicateConfig:
        config = ReplicateConfig()
        if self.config.preferred_segment:
            config.preferred_segment = self.local_seg
        config.prefer_alloc_in_same_node = self.config.prefer_alloc_in_same_node
        return config

    def validate_layerwise_support(self) -> None:
        """Fail before serving traffic when the installed client is too old."""
        self.ensure_initialized()
        missing_methods = [
            method_name
            for method_name in MOONCAKE_LAYERWISE_CLIENT_METHODS
            if self.store is None or not callable(getattr(self.store, method_name, None))
        ]
        if missing_methods:
            raise RuntimeError(
                "Mooncake layerwise requires a client containing the session/range APIs "
                "from Mooncake PR #2881. Missing methods: " + ", ".join(missing_methods)
            )

    def _call_layerwise_batch(self, operation: str, keys: list[str], *args: object) -> list[int]:
        self.ensure_initialized()
        if self.store is None:
            raise RuntimeError(f"Mooncake store is unavailable for {operation}")
        method = getattr(self.store, operation, None)
        if not callable(method):
            raise RuntimeError(f"Mooncake client does not support {operation}")
        return require_aligned_batch_results(operation, keys, method(*args))

    def batch_put_start(self, keys: list[str], sizes: list[int]) -> list[int]:
        return self._call_layerwise_batch(
            "batch_put_session_start",
            keys,
            keys,
            sizes,
            self._build_replicate_config(),
        )

    def batch_copy_put(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_dst_offsets: list[list[int]],
    ) -> list[int]:
        return self._call_layerwise_batch(
            "batch_put_from_multi_buffer_ranges",
            keys,
            keys,
            all_buffers,
            all_sizes,
            all_dst_offsets,
        )

    def batch_commit(self, keys: list[str]) -> list[int]:
        return self._call_layerwise_batch("batch_put_session_end", keys, keys)

    def batch_revoke(self, keys: list[str]) -> list[int]:
        return self._call_layerwise_batch("batch_put_session_revoke", keys, keys)

    def batch_get_start(self, keys: list[str]) -> list[int]:
        return self._call_layerwise_batch("batch_get_session_start", keys, keys)

    def batch_copy_get(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_src_offsets: list[list[int]],
    ) -> list[int]:
        return self._call_layerwise_batch(
            "batch_get_into_multi_buffer_ranges",
            keys,
            keys,
            all_buffers,
            all_sizes,
            all_src_offsets,
        )

    def batch_get_end(self, keys: list[str]) -> int:
        self.ensure_initialized()
        if self.store is None:
            raise RuntimeError("Mooncake store is unavailable for batch_get_session_end")
        method = getattr(self.store, "batch_get_session_end", None)
        if not callable(method):
            raise RuntimeError("Mooncake client does not support batch_get_session_end")
        return int(method(keys))

    def _validate_checked_batch(
        self,
        operation: str,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        require_unique_keys: bool,
    ) -> list[int]:
        self._assert_completion_known(operation)
        self.ensure_initialized()
        if self.store is None:
            raise RuntimeError(f"Mooncake store is unavailable for {operation}")
        if not keys:
            raise ValueError(f"{operation} requires at least one key")
        if len(keys) != len(addrs) or len(keys) != len(sizes):
            raise ValueError(
                f"{operation} batch length mismatch: keys={len(keys)}, addrs={len(addrs)}, sizes={len(sizes)}"
            )
        if require_unique_keys and len(set(keys)) != len(keys):
            raise ValueError(f"{operation} requires unique keys per batch")
        extents = self._active_registered_extents()
        expected_totals: list[int] = []
        for idx, (part_addrs, part_sizes) in enumerate(zip(addrs, sizes)):
            if not part_addrs or len(part_addrs) != len(part_sizes):
                raise ValueError(
                    f"{operation} row {idx} has invalid descriptor lengths: "
                    f"addrs={len(part_addrs)}, sizes={len(part_sizes)}"
                )
            row_total = 0
            for addr, size in zip(part_addrs, part_sizes):
                if (
                    isinstance(addr, bool)
                    or not isinstance(addr, int)
                    or addr <= 0
                    or isinstance(size, bool)
                    or not isinstance(size, int)
                    or size <= 0
                ):
                    raise ValueError(f"{operation} row {idx} has invalid segment ({addr!r}, {size!r})")
                if extents is not None and not self._is_covered_by_regions(addr, size, extents[0], extents[1]):
                    raise ValueError(
                        f"{operation} row {idx} segment [{addr:#x}, {addr + size:#x}) "
                        "is outside registered Mooncake buffers"
                    )
                row_total += size
            expected_totals.append(row_total)
        return expected_totals

    def put_checked(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
    ) -> list[int]:
        """Submit a checked multi-buffer PUT under npu-v0.3.14.post1 settlement semantics."""
        self._validate_checked_batch("put_checked", keys, addrs, sizes, require_unique_keys=False)
        assert self.store is not None
        replicate_cfg = self._build_replicate_config()
        single_mem_replica = getattr(replicate_cfg, "replica_num", 1) == 1 and not getattr(
            replicate_cfg, "with_soft_pin", False
        )
        try:
            _emit_whole_key_debug_event("put", len(keys))
            raw = self.store.batch_put_from_multi_buffers(keys, addrs, sizes, replicate_cfg)
            statuses = require_aligned_batch_results("batch_put_from_multi_buffers", keys, raw)
        except Exception as exc:
            self._completion_unknown = True
            raise TransferCompletionUnknown(
                f"Mooncake put_checked failed with uncertain transfer completion: {exc}"
            ) from exc

        releasable = (0, MOONCAKE_ERR_NO_AVAILABLE_HANDLE) if single_mem_replica else (0,)
        if any(status not in releasable for status in statuses):
            self._completion_unknown = True
            raise TransferCompletionUnknown(
                f"Mooncake put_checked returned non-releasable statuses {sorted(set(statuses))} "
                f"(single_mem_replica={single_mem_replica})"
            )
        if MOONCAKE_ERR_NO_AVAILABLE_HANDLE in statuses:
            failed = sum(status == MOONCAKE_ERR_NO_AVAILABLE_HANDLE for status in statuses)
            raise StoreCapacityError(
                f"Mooncake put_checked hit store capacity ({MOONCAKE_ERR_NO_AVAILABLE_HANDLE}) "
                f"for {failed}/{len(statuses)} keys",
                results=statuses,
            )
        return statuses

    def get_checked(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
    ) -> list[int]:
        """Submit a checked single-request unique-key multi-buffer GET."""
        expected_totals = self._validate_checked_batch("get_checked", keys, addrs, sizes, require_unique_keys=True)
        assert self.store is not None
        try:
            _emit_whole_key_debug_event("get", len(keys))
            raw = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
            counts = require_aligned_batch_results("batch_get_into_multi_buffers", keys, raw)
        except Exception as exc:
            self._completion_unknown = True
            raise TransferCompletionUnknown(
                f"Mooncake get_checked failed with uncertain transfer completion: {exc}"
            ) from exc

        for count, expected in zip(counts, expected_totals):
            if (count < 0 and count != MOONCAKE_ERR_OBJECT_NOT_FOUND) or count > expected:
                self._completion_unknown = True
                raise TransferCompletionUnknown(
                    f"Mooncake get_checked returned unexpected byte count {count} (expected <= {expected})"
                )
        return counts

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        session_ids: list[str] | None = None,
        *,
        memory_location: MemoryLocation | None = None,
    ) -> list[bool] | bool:
        # session_ids (per-key session affinity) is a MemCache-only placement
        # hint; mooncake placement is governed by its own replicate config.
        if memory_location is MemoryLocation.HOST:
            raise ValueError("Mooncake does not support Host pool transfers")
        self.ensure_initialized()
        assert self.store is not None
        try:
            config = self._build_replicate_config()
            _emit_whole_key_debug_event("put", len(keys))
            res = self.store.batch_put_from_multi_buffers(keys, addrs, sizes, config)
            failed_codes = [int(value) for value in res if value < 0]
            failed_count = len(failed_codes)
            if failed_count:
                error_codes = sorted(set(failed_codes))
                logger.error(
                    "Failed to put %d keys out of %d. error_codes=%s. Check memory and store capacity.",
                    failed_count,
                    len(keys),
                    error_codes,
                )
                logger.debug("Failed to put key details. keys=%s, result=%s", keys, res)
                if self._lazy_init:
                    logger.warning("First DSV4(compress) request failure is expected. This is normal behavior.")
            return [int(value) >= 0 for value in res]
        except Exception as e:
            logger.error(
                "Failed to put %d keys out of %d. type=%s, error=%s. Check store state and memory.",
                len(keys),
                len(keys),
                type(e).__name__,
                e,
            )
            logger.debug("Failed to put key details. keys=%s", keys)
            if self._lazy_init:
                logger.warning("First DSV4(compress) request failure is expected. This is normal behavior.")
            return False

    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ):
        if memory_location is MemoryLocation.HOST:
            raise ValueError("Mooncake does not support Host pool transfers")
        if self._lazy_init and not self._store_initialized:
            logger.error(
                "Failed to get %d keys out of %d. Store is not initialized; "
                "call put() first to trigger initialization.",
                len(keys),
                len(keys),
            )
            logger.debug("Failed to get key details. keys=%s", keys)
            return
        assert self.store is not None
        logger.debug(
            "MooncakeBackend.get enter keys=%d sample_keys=%s",
            len(keys),
            keys[:3],
        )
        try:
            _emit_whole_key_debug_event("get", len(keys))
            res = self.store.batch_get_into_multi_buffers(keys, addrs, sizes)
            res_list = list(res)
            failed_codes = [int(value) for value in res_list if value < 0]
            failed_count = len(failed_codes)
            error_codes = sorted(set(failed_codes))
            if failed_count:
                logger.error(
                    "Failed to get %d keys out of %d. error_codes=%s. Check key existence and memory state.",
                    failed_count,
                    len(keys),
                    error_codes,
                )
                logger.debug("Failed to get key details. keys=%s, result=%s", keys, res_list)
            for i, value in enumerate(res_list):
                if value > 0:
                    res_list[i] = 0
            return res_list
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


@dataclass
class MooncakeStoreConfig:
    metadata_server: str
    global_segment_size: int | str
    local_buffer_size: int
    protocol: str
    device_name: str
    master_server_address: str
    preferred_segment: bool
    prefer_alloc_in_same_node: bool
    enable_ssd_offload: bool = False
    ssd_offload_path: str = ""
    tenant_id: str = DEFAULT_TENANT_ID
    enable_ssd_prefetch: bool = False
    # None means "not set in mooncake.json". Omit the knob from setup() so
    # Mooncake keeps its own default (cooldown 5s, dedup 30s).
    ssd_prefetch_cooldown_sec: int | None = None
    ssd_prefetch_dedup_ttl_sec: int | None = None

    def __post_init__(self) -> None:
        if not self.enable_ssd_offload:
            return
        if not self.ssd_offload_path:
            raise ValueError(
                "enable_ssd_offload is true but ssd_offload_path is empty. Set ssd_offload_path in mooncake.json."
            )
        if not os.path.isabs(self.ssd_offload_path):
            raise ValueError(f"ssd_offload_path must be an absolute path, got: {self.ssd_offload_path!r}")

    @staticmethod
    def from_file(file_path: str) -> "MooncakeStoreConfig":
        with open(file_path) as file:
            config = json.load(file)
        master_server_address = os.getenv("MOONCAKE_MASTER", None)
        global_segment_size_env = os.getenv("MOONCAKE_GLOBAL_SEGMENT_SIZE", None)
        return MooncakeStoreConfig(
            metadata_server=config.get("metadata_server"),
            global_segment_size=_parse_global_segment_size(
                global_segment_size_env
                if global_segment_size_env is not None
                else config.get("global_segment_size", DEFAULT_GLOBAL_SEGMENT_SIZE)
            ),
            local_buffer_size=_parse_global_segment_size(config.get("local_buffer_size", DEFAULT_LOCAL_BUFFER_SIZE)),
            protocol=config.get("protocol", "ascend"),
            device_name=config.get("device_name", ""),
            master_server_address=master_server_address
            if master_server_address is not None
            else config.get("master_server_address"),
            preferred_segment=config.get("preferred_segment", False),
            prefer_alloc_in_same_node=config.get("prefer_alloc_in_same_node", True),
            enable_ssd_offload=bool(config.get("enable_ssd_offload", False)),
            ssd_offload_path=config.get("ssd_offload_path", ""),
            tenant_id=_normalize_tenant_id(config.get("tenant_id", DEFAULT_TENANT_ID)),
            enable_ssd_prefetch=bool(config.get("enable_ssd_prefetch", False)),
            ssd_prefetch_cooldown_sec=(
                int(config["ssd_prefetch_cooldown_sec"])
                if config.get("ssd_prefetch_cooldown_sec") is not None
                else None
            ),
            ssd_prefetch_dedup_ttl_sec=(
                int(config["ssd_prefetch_dedup_ttl_sec"])
                if config.get("ssd_prefetch_dedup_ttl_sec") is not None
                else None
            ),
        )

    @staticmethod
    def load_from_env() -> "MooncakeStoreConfig":
        config_path = os.getenv("MOONCAKE_CONFIG_PATH")
        if not config_path:
            raise ValueError("The environment variable 'MOONCAKE_CONFIG_PATH' is not set.")
        return MooncakeStoreConfig.from_file(config_path)


def _normalize_tenant_id(value: Any) -> str:
    if value is None:
        return DEFAULT_TENANT_ID
    if not isinstance(value, str):
        raise TypeError(f"tenant_id must be a string or null, got {type(value).__name__}: {value!r}")
    tenant_id = value.strip()
    return tenant_id if tenant_id else DEFAULT_TENANT_ID


def _parse_global_segment_size(value) -> int:
    """
    Parse storage size strings with support for units: GB, MB, KB, B

    Args:
        value: Input value (int, str, or other convertible types)

    Returns:
        int: Size in bytes

    Raises:
        ValueError: For invalid format, missing number, or negative values
        TypeError: For unsupported input types
    """

    if isinstance(value, int):
        return value
    elif not isinstance(value, str):
        try:
            return int(value)
        except (TypeError, ValueError) as e:
            raise TypeError(f"Unsupported type for global_segment_size: {type(value)}") from e

    cleaned_input = value.strip().lower()
    if not cleaned_input:
        raise ValueError("global segment size cannot be empty.")

    UNIT_MULTIPLIERS = {
        "gb": 1024**3,  # 1 GB = 1024^3 bytes
        "mb": 1024**2,  # 1 MB = 1024^2 bytes
        "kb": 1024,  # 1 KB = 1024 bytes
        "b": 1,  # 1 B = 1 byte
    }
    pattern = r"^\s*([\d.]+)\s*(gb|mb|kb|b)?\s*$"
    match = re.match(pattern, cleaned_input)

    if not match:
        raise ValueError(f"Invalid format: '{value}'")

    number_str = match.group(1)
    unit = match.group(2) or "b"

    multiplier = UNIT_MULTIPLIERS[unit]
    return _convert_to_bytes(number_str, multiplier, value)


def _convert_to_bytes(number_str: str, multiplier: int, original_input: str) -> int:
    """
    Convert numeric string to byte count

    Args:
        number_str: Numeric portion of input
        multiplier: Unit conversion factor
        original_input: Original input string (for error messages)

    Returns:
        int: Byte count

    Raises:
        ValueError: For invalid numbers or negative results
    """
    try:
        numeric_value = float(number_str)
    except ValueError:
        raise ValueError(f"Invalid numeric value '{number_str}' in: '{original_input}'")
    # Calculate byte count
    try:
        byte_count = int(numeric_value * multiplier)
    except OverflowError:
        raise ValueError(f"Storage size too large: '{original_input}'")
    return byte_count

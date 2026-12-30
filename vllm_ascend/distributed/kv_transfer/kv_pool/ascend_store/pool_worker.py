from __future__ import annotations

import importlib
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Sequence

import torch
import vllm.envs as envs
from packaging.version import InvalidVersion, Version
from vllm.config import VllmConfig
from vllm.distributed import (
    get_dcp_group,
    get_pcp_group,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.kv_events import BlockStored
from vllm.logger import logger
from vllm.model_executor.model_loader.utils import get_model_cls
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    is_mamba_group,
    is_mamba_prefix_caching_group,
    maybe_convert_block_hash,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    MambaSpec,
)
from vllm.v1.worker.mamba_utils import get_mamba_groups

from vllm_ascend.ascend_config import KVPPConfig
from vllm_ascend.core.kv_cache_placement import map_kvpp_layers_to_owners
from vllm_ascend.device.device_config import is_950
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import (
    backend_map,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import writer_state_getter
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import DEVICE_BUFFER_ALIGNMENT, BufferDescriptor
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    PoolCachePolicy,
    get_group_cache_family,
    get_sharded_mamba_group_ids,
    infer_group_cache_families,
    infer_tp_mismatch_info,
    uses_hybrid_kv_cache,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import (
    AscendStoreCoordinator,
    ExternalCachedBlockPool,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.evidence import (
    AscendStoreAttemptEvidence,
    EvidenceBuffer,
    contract_available,
    evidence_enabled,
    validate_evidence_certification,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.layout import (
    HiSparseTransferLayout,
    build_pool_key_namespace,
    has_hisparse_cache_layout,
    plan_hisparse_store_views,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import (
    KeyHeadMode,
    KVCacheStoreBatch,
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
    KVTransferThread,
    dcp_write_layout,
    group_lookup_key_coordinates,
    key_head_or_tp_rank,
    record_failed_blocks,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerSendingThread,
    _circular_shift,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    get_physical_layer_index,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    AscendStoreKVConnectorWorkerMetadata,
    ReqMeta,
    StoreLookupResult,
    TailKeyBoundary,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metrics import (
    AscendStoreKVConnectorStats,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import (
    KeyMetadata,
    block_hash_to_bytes,
    block_hash_to_str,
    get_block_hashes,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.token_database import (
    ChunkedTokenDatabase,
)

SAVE_BATCH_FAILURE_POLL_INTERVAL_S = 1.0
DRAIN_QUEUED_SAVES_TIMEOUT_S = 60.0
DRAIN_QUEUED_SAVES_POLL_INTERVAL_S = 1.0


def _get_hdk_version() -> Version | None:
    # The torch_npu DRIVER query can return an empty string on older drivers.
    try:
        with open("/usr/local/Ascend/driver/version.info", encoding="utf-8", errors="replace") as driver:
            for line in driver:
                key, _, value = line.partition("=")
                if key.strip() == "Version":
                    return Version(value.strip())
    except (OSError, InvalidVersion):
        pass
    logger.warning("Cannot determine HDK version from driver/version.info. Keeping existing KV pool behavior.")
    return None


class BaseKVPoolWorker(PoolCachePolicy, ABC):
    """Common cache registration, metadata, lookup, and lifecycle for pool workers."""

    shared_pool = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig,
    ):
        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        extra_config = vllm_config.kv_transfer_config.kv_connector_extra_config
        self.vllm_config = vllm_config
        self.use_recoverssm = getattr(vllm_config.cache_config, "use_kda_recoverssm", False) is True
        self.use_kvpp = KVPPConfig.from_vllm_config(vllm_config).size > 1
        if "store_tp_size" in extra_config:
            if not model_config.use_mla and envs.VLLM_KV_CACHE_LAYOUT not in ("HND", "LBHNC"):
                raise ValueError("Shared pool currently requires Ascend HND cache layout")
            if self.use_kvpp:
                raise ValueError("Shared pool KVPP buffer ownership is not implemented")
        self.kv_cache_config = kv_cache_config
        hf_text_config = getattr(model_config, "hf_text_config", None)
        hf_config = getattr(model_config, "hf_config", hf_text_config)
        self.hf_config = hf_text_config or hf_config
        self.compress_ratios = getattr(hf_text_config, "compress_ratios", None)
        self.max_model_len = model_config.max_model_len
        if self.compress_ratios is None:
            self.compress_ratios = getattr(hf_config, "compress_ratios", None)
        self.use_compress = self.compress_ratios is not None
        self.dp_rank = parallel_config.data_parallel_rank

        self._init_parallelism_info(model_config, parallel_config)
        self._init_kv_transfer_config(vllm_config, extra_config, use_layerwise, kv_cache_config)
        self._group_pp_ranks = self._collect_group_pp_ranks()
        self._init_key_head_config(model_config)
        # The evidence gate runs only AFTER _init_key_head_config: it reads
        # self.tp_mismatch, which that method sets (Phase-2 F-4 -- the gate
        # previously ran before the attribute existed and silently read
        # False for every layout).
        self._init_evidence_path(vllm_config, use_layerwise)
        self._init_metadata(model_config, vllm_config, extra_config)
        self._init_backend(parallel_config, extra_config)
        self._init_kv_events(vllm_config)
        self._previous_save_batch: KVCacheStoreBatch | None = None
        # The transfer-attempt identities of the receives drained by the last
        # get_finished(), forwarded beside the finished set when the Core
        # terminal-identity contract is present.
        self._last_recv_generations: dict[str, int] = {}
        self.physical_layer_to_group_layers: dict[int, list[tuple[int, int]]] = {}
        self._global_to_local_layer: dict[int, int] = {}
        self.kv_send_thread: KVTransferThread | None = None
        self.kv_recv_thread: KVTransferThread | None = None
        self._transfer_threads_started = False
        self._kv_stats = AscendStoreKVConnectorStats()
        self._kv_stats_lock = threading.Lock()
        self.shared_pool = None
        if "store_tp_size" in extra_config:
            from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import SharedPoolTransfer

            self.shared_pool = SharedPoolTransfer(self)

    @abstractmethod
    def _start_kv_transfer_threads(self) -> None:
        """Start the transfer threads required by this worker mode."""

    @abstractmethod
    def set_external_slot_release_waiter(self, waiter: Callable[[int], None]) -> bool:
        """Register a callback when the transfer mode supports it."""
        return False

    @abstractmethod
    def start_load_kv(self, metadata: AscendConnectorMetadata) -> None:
        """Start loads for the current connector step."""
        return

    @abstractmethod
    def _build_lookup_keys(
        self, token_len: int, block_hashes: list[BlockHash], group_id: int
    ) -> tuple[list[str], list[int], list[int]]:
        """Build the storage keys for a group lookup."""

    def _init_parallelism_info(self, model_config, parallel_config) -> None:
        self.local_rank = envs.LOCAL_RANK

        self.use_mla = False
        if hasattr(model_config, "use_mla") and isinstance(model_config.use_mla, bool) and model_config.use_mla:
            self.use_mla = True
        self.use_sparse = hasattr(model_config.hf_text_config, "index_topk")

        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.pp_size = parallel_config.pipeline_parallel_size
        self.pp_rank = get_pp_group().rank_in_group if self.pp_size > 1 else 0

        self.pcp_size = get_pcp_group().world_size
        self.pcp_rank = get_pcp_group().rank_in_group if self.pcp_size > 1 else 0
        self.kvpp_rank = self.pcp_rank * self.tp_size + self.tp_rank
        dcp_group = get_dcp_group()
        self.dcp_size = dcp_group.world_size
        self.dcp_rank = dcp_group.rank_in_group if self.dcp_size > 1 else 0
        self.model_name = model_config.model.split("/")[-1]

        self.pp_layer_offset = 0
        self.pp_layer_end = None
        self.total_layers = None
        try:
            start, end = model_config.get_layers_start_end_indices(parallel_config)
            self.total_layers = model_config.get_total_num_hidden_layers()
            self.pp_layer_offset, self.pp_layer_end = start, end
        except AttributeError:
            # Older vLLM without PP layer-index APIs: fall back to the
            # non-PP layout (offset 0, total == local).
            self.pp_layer_offset = 0
            self.total_layers = None
        except Exception as e:
            logger.warning(
                "Failed to get PP layer indices (pp_size=%d), falling back to local layer addressing: %s",
                self.pp_size,
                e,
            )
            self.pp_layer_offset = 0
            self.total_layers = None
        self.num_layers = model_config.get_num_layers(parallel_config)

    def _init_kv_transfer_config(
        self, vllm_config: VllmConfig, extra_config, use_layerwise: bool, kv_cache_config: KVCacheConfig
    ) -> None:
        self._extra_config = extra_config
        self._init_transfer_policy(vllm_config, use_layerwise)
        self._save_disabled = threading.Event()
        self._closed = False
        self._invalid_block_ids: set[int] = set()
        self._failed_requests: set[str] = set()
        self._invalid_block_ids_lock = threading.Lock()
        self._retired_store_req_ids: set[str] = set()
        self.backend = extra_config.get("backend", "mooncake")
        self.backend_name = self.backend.lower()
        kv_cache_groups = kv_cache_config.kv_cache_groups
        self.use_hybrid = self._compute_use_hybrid(vllm_config, kv_cache_groups)
        self._attention_saved_layers: set[int] = set()
        self.use_mamba = self._uses_mamba_kv_cache(self.use_hybrid, kv_cache_config)
        self._init_cache_blocks(
            kv_cache_config,
            vllm_config.cache_config.block_size,
            self.dcp_size,
            hisparse=has_hisparse_cache_layout(kv_cache_config),
        )
        self.block_size = self.grouped_block_size[0]
        self.num_kv_cache_groups = len(self.grouped_block_size)
        self.kv_cache_group_families = infer_group_cache_families(kv_cache_groups, self.compress_ratios, self.hf_config)
        self.group_uses_align_state = self._infer_group_uses_align_state()
        self.sharded_mamba_group_ids = get_sharded_mamba_group_ids(kv_cache_config)

        logger.info(
            "use_hybrid: %s, use_mamba: %s, num_kv_cache_groups: %s, hash_block_size: %s, lcm_block_size: %s",
            self.use_hybrid,
            self.use_mamba,
            self.num_kv_cache_groups,
            self.hash_block_size,
            self.lcm_block_size,
        )

    def _collect_group_pp_ranks(self) -> tuple[tuple[int, ...], ...] | None:
        """Collect the PP ranks that own each projected global cache group."""
        if self.pp_size <= 1 or self.use_layerwise:
            return None
        local_groups = tuple(bool(group.layer_names) for group in self.kv_cache_config.kv_cache_groups)
        gathered: list[tuple[bool, ...]] = [()] * self.pp_size
        torch.distributed.all_gather_object(gathered, local_groups, group=get_pp_group().cpu_group)
        owners = tuple(
            tuple(rank for rank, rank_groups in enumerate(gathered) if rank_groups[group_id])
            for group_id in range(len(local_groups))
        )
        assert all(owners), "Each global cache group must have at least one PP owner"
        return owners

    def _compute_use_hybrid(self, vllm_config: VllmConfig, kv_cache_groups: Sequence[KVCacheGroup]) -> bool:
        return uses_hybrid_kv_cache(vllm_config.scheduler_config, kv_cache_groups)

    def _init_evidence_path(self, vllm_config, use_layerwise: bool) -> None:
        """Decide and configure the hole-repair evidence path.

        The evidence channels activate ONLY under the explicitly configured
        repair policy, on the blockwise single-group layout the v1 evidence
        contract can judge, and against a vLLM core that ships the contract
        (see evidence.evidence_enabled). In every other configuration the
        connector keeps its legacy failure channels byte-identically
        (#9701): invalid_block_ids for single-group loads, failed_recving
        for hybrid/memcache whole-request failures. An explicit repair
        policy without the contract fails closed (evidence_enabled raises).
        """
        # Defensive read: config objects that predate the
        # kv_load_failure_policy field (or test fakes without it) read as
        # not-repair -- exactly the pre-evidence behavior.
        kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
        policy = getattr(kv_transfer_config, "kv_load_failure_policy", None)
        # The caller order guarantees self.tp_mismatch is already set by
        # _init_key_head_config (see BaseKVPoolWorker.__init__).
        evidence_active = evidence_enabled(
            policy,
            contract_importable=contract_available(),
            num_prefix_cacheable_groups=len(self.cacheable_group_ids),
            num_kv_cache_groups=self.num_kv_cache_groups,
            use_hybrid=self.use_hybrid,
            use_layerwise=use_layerwise,
            tp_mismatch=bool(getattr(self, "tp_mismatch", False)),
            use_kvpp=self.use_kvpp,
            dcp_size=self.dcp_size,
            pcp_size=self.pcp_size,
            pp_size=self.pp_size,
            group_uses_align_state=any(self.group_uses_align_state or []),
        )
        self.evidence_buffer: EvidenceBuffer | None = EvidenceBuffer() if evidence_active else None
        self._evidence_staged: list[AscendStoreAttemptEvidence] | None = None
        if evidence_active:
            # The honest certification mode for what the blockwise GET path
            # actually verifies. Keys embed the block's chained token hash
            # (an identity key, NOT a payload digest) and the blockwise PUT
            # path skips already-present keys, so GET success means the
            # bytes bound to that identity key were returned: correct
            # content iff the store's key-to-data binding is trustworthy
            # (the documented store-trust assumption). The yuanrong backend
            # re-PUTs unconditionally, so its binding is not write-once and
            # it cannot claim even that much. "sha256" is never claimed:
            # no GET path performs an independent digest check.
            requested = str(self._extra_config.get("evidence_certification", "content"))
            if self.backend_name in ("yuanrong", "memcache"):
                # Neither backend can honestly claim the "content" level.
                # Memcache's installed service was MEASURED to behave as
                # add-if-absent and write atomically (second put to an existing
                # key is a silent no-op; no torn reads observed), but that
                # behavior is undocumented and version-specific, so it is
                # not a citable contract. The load-bearing reason stands
                # regardless: the pool key addressing (model@block_hash@rank
                # from tokens + model + parallel coordinates) does NOT bind
                # content uniquely -- two legitimate serving configurations
                # (different dtype/quantization) collide on one key and
                # first-writer-wins permanently binds possibly-wrong bytes.
                # Yuanrong additionally re-PUTs every key on every save
                # (requires_exists_before_put=False), so its binding is
                # continuously mutable. Underclaim: force "none"; the
                # scheduler then fails publication closed exactly as
                # designed. Only the mooncake store -- whose vLLM-side
                # wrapper and claim match the upstream mooncake producer
                # under the documented store-trust assumption -- may
                # default to "content".
                if requested != "none":
                    logger.warning(
                        "AscendStore %s backend cannot claim content "
                        "certification (its key addressing does not bind "
                        "content uniquely and its binding is not a "
                        "documented contract); forcing "
                        "evidence_certification=none.",
                        self.backend_name,
                    )
                requested = "none"
            self._evidence_certification = validate_evidence_certification(requested)
            # The TARGET model's attention-layer count -- the exact bound
            # the scheduler's report battery enforces. NOT self.num_layers,
            # which additionally counts EAGLE/MTP draft layers and would
            # make every honest report read as malformed. A model config
            # without the attribute cannot produce honest evidence; refuse
            # loudly at init rather than emitting malformed reports.
            hf_num_layers = getattr(self.hf_config, "num_hidden_layers", None)
            if hf_num_layers is None:
                raise ValueError(
                    "kv_load_failure_policy='repair' requires a model config "
                    "with hf_config.num_hidden_layers (the evidence layer "
                    "bound); this model does not expose it. Use a different "
                    "kv_load_failure_policy or a supported model family."
                )
            self._evidence_num_layers = int(hf_num_layers)
        else:
            self._evidence_certification = "none"
            self._evidence_num_layers = 0
        if evidence_active:
            logger.info(
                "AscendStore hole-repair evidence path ACTIVE "
                "(certification=%s, layers=%d); flat load-failure channels "
                "are suppressed for evidence-active loads.",
                self._evidence_certification,
                self._evidence_num_layers,
            )

    def _init_key_head_config(self, model_config) -> None:
        self.current_layer = 0

        if self.use_mla:
            self.num_kv_head = 1
        else:
            self.num_kv_head = model_config.get_total_num_kv_heads()

        if self.num_kv_head < self.tp_size:
            self.put_step = self.tp_size // self.num_kv_head
        else:
            self.put_step = 1
        if self.use_kvpp:
            # Every owner saves all blocks of its layer shard, including its MTP replica.
            self.put_step = 1
        self.head_or_tp_rank = key_head_or_tp_rank(
            KeyHeadMode.PCP_TP_IDX if self.use_kvpp else KeyHeadMode.TP_STEP,
            self.tp_rank,
            self.pcp_rank,
            self.tp_size,
            self.pcp_size,
            self.put_step,
        )
        self.my_key_index = (
            self.pcp_rank * self.dcp_size * (self.tp_size // self.put_step)
            + self.dcp_rank * (self.tp_size // self.put_step)
            + self.head_or_tp_rank
        )
        self.num_ranks_per_layer = self.pcp_size * self.dcp_size * (self.tp_size // self.put_step)

        extra_cfg = self._extra_config
        tp_mismatch_info = infer_tp_mismatch_info(
            self.kv_role,
            extra_cfg,
            self.tp_size,
            self.num_kv_head,
            self.use_mla,
        )
        self.peer_tp_size = tp_mismatch_info.peer_tp_size
        self.effective_tp_size = tp_mismatch_info.effective_tp_size
        self.tp_mismatch = tp_mismatch_info.enabled
        if self.tp_mismatch:
            if self.use_sparse:
                raise ValueError(
                    f"TP mismatch (local_tp={self.tp_size}, peer_tp={self.peer_tp_size}) "
                    "is not supported with sparse KV layouts (use_sparse=True). "
                    "Strided I/O requires uniform block_len across all cache entries."
                )
            if self.use_hybrid and not self.use_layerwise:
                raise NotImplementedError(
                    f"TP mismatch (local_tp={self.tp_size}, peer_tp={self.peer_tp_size}) "
                    "is not yet supported with hybrid KV cache layouts (e.g. DSV4). "
                    "The strided I/O path assumes a single dense KV group."
                )
            self.local_heads_per_rank = tp_mismatch_info.local_heads_per_rank
            self.effective_heads_per_rank = tp_mismatch_info.effective_heads_per_rank
            self.num_sub_keys = tp_mismatch_info.num_sub_keys
            logger.info(
                "TP mismatch detected: local_tp=%d, peer_tp=%d, effective_tp=%d, "
                "local_heads_per_rank=%d, effective_heads_per_rank=%d, num_sub_keys=%d",
                self.tp_size,
                self.peer_tp_size,
                self.effective_tp_size,
                self.local_heads_per_rank,
                self.effective_heads_per_rank,
                self.num_sub_keys,
            )
        else:
            self.local_heads_per_rank = tp_mismatch_info.local_heads_per_rank
            self.effective_heads_per_rank = tp_mismatch_info.effective_heads_per_rank
            self.num_sub_keys = tp_mismatch_info.num_sub_keys

    def _hisparse_pcp_group_sharding(self) -> tuple[tuple[int, int], ...]:
        if self.pcp_size == 1 or not has_hisparse_cache_layout(self.kv_cache_config):
            return ()
        groups = []
        for group_id in self.cacheable_group_ids:
            group = self.kv_cache_config.kv_cache_groups[group_id]
            if not group.host_resident and group.role != KVCacheGroupRole.HISPARSE_INDEXER:
                raise ValueError(f"Invalid HiSparse PCP group {group_id}: role={group.role}")
            groups.append((group_id, self.get_group_tp_size(group_id)))
        return tuple(groups)

    def _init_metadata(self, model_config, vllm_config, extra_config) -> None:
        partitions = None
        if self.kv_role == "kv_consumer" and self.can_put:
            num_hidden_layers = model_config.hf_text_config.num_hidden_layers
            partition_list_str = extra_config.get("prefill_pp_layer_partition", None)
            prefill_pp_size = int(extra_config.get("prefill_pp_size", 1))

            if partition_list_str is not None:
                try:
                    partitions = [int(layer) for layer in partition_list_str.split(",")]
                except ValueError as err:
                    raise ValueError("Invalid partition string: {}".format(partition_list_str)) from err
                if len(partitions) != prefill_pp_size:
                    raise ValueError(f"{len(partitions)=} does not match {prefill_pp_size=}.")
                if sum(partitions) != num_hidden_layers:
                    raise ValueError(f"{sum(partitions)=} does not match {num_hidden_layers=}.")
            else:
                layers_per_partition = num_hidden_layers // prefill_pp_size
                partitions = [layers_per_partition for _ in range(prefill_pp_size)]

                if remaining_layers := num_hidden_layers % prefill_pp_size:
                    for i in range(2, remaining_layers + 2):
                        partitions[-i] += 1

        pool_key_namespace = build_pool_key_namespace(
            vllm_config,
            self.kv_cache_config,
            self.dcp_size,
            self.cache_transfer_granularity,
            group_sharding=self._hisparse_pcp_group_sharding(),
        )
        self.metadata: list[KeyMetadata] = []
        for group_id in range(self.num_kv_cache_groups):
            # the mamba kv_heads is not same with the full attention, can't share the cache data
            group_tp_rank = key_head_or_tp_rank(
                self._group_key_head_mode(group_id),
                self.tp_rank,
                self.pcp_rank,
                self.tp_size,
                self.pcp_size,
                self.put_step,
            )
            self.metadata.append(
                KeyMetadata(
                    pool_key_namespace,
                    group_tp_rank,
                    self.dcp_rank,
                    self.pp_rank,
                    group_id,
                )
            )

        self.token_database = ChunkedTokenDatabase(
            self.metadata, self.grouped_block_size, partitions, hash_block_size=self.hash_block_size
        )
        self.cache_coordinator = None if self.capacity_only else self._build_cache_coordinator()
        self.token_database.cache_coordinator = self.cache_coordinator

    def _init_backend(self, parallel_config, extra_config) -> None:
        backend = backend_map.get(self.backend.lower())
        assert backend is not None
        backend_path = backend.get("path")
        backend_name = backend.get("name")
        assert backend_path is not None and backend_name is not None
        backend_module = importlib.import_module(backend_path)
        real_backend = getattr(backend_module, backend_name)

        backend_kwargs = {}
        # Backends still decide whether their transport supports lazy initialization.
        is_a5 = is_950()
        hdk_version = None if is_a5 else _get_hdk_version()
        if is_a5 or (hdk_version is not None and hdk_version >= Version("26.1.0")):
            backend_kwargs["lazy_init"] = False
        else:
            if hdk_version is not None:
                assert self.kv_role != "kv_consumer", (
                    "Decode KV pooling requires HDK 26.1.0 or later on non-A5 devices. "
                    "Remove AscendStoreConnector from the decode node or upgrade HDK."
                )
            cache_dtype = self.vllm_config.cache_config.cache_dtype
            packed_c8_path = self.use_sparse and cache_dtype in ("fp8", "int8")
            architectures = getattr(self.hf_config, "architectures", None) or []
            backend_kwargs["lazy_init"] = (
                self.use_compress or packed_c8_path or "Qwen4ExpForConditionalGeneration" in architectures
            )
        # The connector's extra_config (with MultiConnector the child's own
        # config, not the top-level one) carries the QoS the backends inject.
        backend_kwargs["extra_config"] = extra_config
        self.m_store = real_backend(  # type: ignore[misc]
            parallel_config,
            **backend_kwargs,
        )

    def _init_kv_events(self, vllm_config) -> None:
        kv_event_config = vllm_config.kv_events_config
        self.enable_kv_events = False
        if kv_event_config and kv_event_config.enable_kv_cache_events:
            self.enable_kv_events = True

    def _stop_transfer_threads(self) -> None:
        threads = [thread for thread in (self.kv_send_thread, self.kv_recv_thread) if thread is not None]
        for thread in threads:
            thread.stop()
        for thread in threads:
            if thread.is_alive():
                thread.join()

    def shutdown(self) -> None:
        if self._closed:
            return
        if self.shared_pool is not None:
            self.shared_pool.close()
        self._stop_transfer_threads()
        self.m_store.close()
        self._closed = True

    def _build_cache_coordinator(self) -> AscendStoreCoordinator | None:
        if not self.use_hybrid:
            return None
        retention_interval = self.kv_cache_config.prefix_cache_retention_interval
        return AscendStoreCoordinator(
            self.kv_cache_config.kv_cache_groups,
            scheduler_block_size=self.cache_transfer_granularity,
            hash_block_size=self.hash_block_size,
            group_block_sizes=self.grouped_block_size,
            group_cache_families=self.kv_cache_group_families,
            use_eagle=self.use_eagle,
            retention_interval=retention_interval,
            enable_partial_hash_hits=self.enable_partial_hash_hits,
            num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
        )

    def _infer_group_uses_align_state(self) -> list[bool]:
        return [is_mamba_prefix_caching_group(group) for group in self.kv_cache_config.kv_cache_groups]

    @staticmethod
    def _uses_mamba_kv_cache(use_hybrid: bool, kv_cache_config: KVCacheConfig) -> bool:
        if not use_hybrid:
            return False
        return any(is_mamba_group(group) for group in kv_cache_config.kv_cache_groups)

    @staticmethod
    def _as_cache_tuple(cache_or_caches) -> tuple[torch.Tensor, ...]:
        if isinstance(cache_or_caches, torch.Tensor):
            cache_or_caches = (cache_or_caches,)
        # NoPE MLA exposes an empty RoPE view whose data_ptr() is zero.
        return tuple(cache for cache in cache_or_caches if cache.numel())

    def _get_cache_block_metadata(
        self, cache: torch.Tensor, *, num_blocks: int | None = None
    ) -> tuple[int, int, int, int]:
        tensor_num_blocks = cache.shape[0]
        if num_blocks is None:
            num_blocks = self.num_blocks
        assert tensor_num_blocks % num_blocks == 0, (
            "The external block size must be an integer multiple of the kernel block size."
        )
        block_size_scale = tensor_num_blocks // num_blocks
        block_len = cache[0].numel() * cache.element_size() * block_size_scale
        block_stride = cache.stride(0) * cache.element_size() * block_size_scale
        # Registration covers the physical span, including gaps between kernel
        # blocks inside one scheduler block and non-contiguous inner views.
        region_len = (
            (1 + sum((size - 1) * stride for size, stride in zip(cache.shape, cache.stride()))) * cache.element_size()
            if cache.numel()
            else 0
        )
        return block_len, block_stride, region_len, block_size_scale

    def _get_cache_transfer_segments(
        self, cache: torch.Tensor, *, num_blocks: int | None = None
    ) -> list[tuple[int, int, int]]:
        """Describe full-block pool transfers without crossing kernel-page gaps.

        Both bulk and layerwise transfers must preserve physical-block gaps.
        Partial layerwise transfers also retain each segment's token interval.
        """
        block_len, block_stride, _, scale = self._get_cache_block_metadata(cache, num_blocks=num_blocks)
        physical_bytes = block_len // scale
        physical_stride = block_stride // scale
        if scale == 1 or physical_stride == physical_bytes:
            return [(cache.data_ptr(), block_len, block_stride)]
        if not cache[0].is_contiguous():
            raise ValueError("Segmented KV pool transfer requires contiguous data inside each physical block.")
        return [(cache.data_ptr() + index * physical_stride, physical_bytes, block_stride) for index in range(scale)]

    def _get_combined_cache_transfer_segments(
        self, caches: tuple[torch.Tensor, ...], group_id: int, *, num_blocks: int | None = None
    ) -> list[tuple[int, int, int]] | None:
        """Coalesce adjacent MLA components for complete bulk pages only.

        The packed object becomes physical-page major. All readers and writers
        must use this layout and a fresh namespace when upgrading an old pool.
        Layerwise/partial transfers retain component-major segment metadata.
        """
        if self.use_layerwise or len(caches) != 2:
            return None
        extra_config = getattr(self, "_extra_config", None)
        if not isinstance(extra_config, dict) or extra_config.get("discard_partial_chunks", True) is not True:
            return None
        if extra_config.get("save_decode_cache", False) or getattr(self, "tp_mismatch", False):
            return None
        if getattr(self, "dcp_size", 1) != 1 or getattr(self, "use_kvpp", False):
            return None
        block_sizes = getattr(self, "grouped_block_size", ())
        granularity = getattr(self, "cache_transfer_granularity", 0)
        if group_id >= len(block_sizes) or not granularity or granularity % block_sizes[group_id]:
            return None
        align_state = getattr(self, "group_uses_align_state", ())
        if group_id < len(align_state) and align_state[group_id]:
            return None
        first, second = caches
        if (
            first.ndim != 4
            or second.ndim != 4
            or first.shape[:-1] != second.shape[:-1]
            or first.dtype != second.dtype
            or first.device != second.device
            or self._get_storage_key(first) != self._get_storage_key(second)
            or not first[0].is_contiguous()
            or not second[0].is_contiguous()
        ):
            return None
        first_len, block_stride, _, scale = self._get_cache_block_metadata(first, num_blocks=num_blocks)
        second_len, second_stride, _, second_scale = self._get_cache_block_metadata(second, num_blocks=num_blocks)
        if scale <= 1 or scale != second_scale or block_stride != second_stride:
            return None
        first_bytes = first_len // scale
        page_bytes = (first_len + second_len) // scale
        page_stride = block_stride // scale
        if second.data_ptr() != first.data_ptr() + first_bytes or page_stride < page_bytes:
            return None
        if page_stride == page_bytes:
            return [(first.data_ptr(), first_len + second_len, block_stride)]
        return [(first.data_ptr() + index * page_stride, page_bytes, block_stride) for index in range(scale)]

    @staticmethod
    def _get_storage_key(cache: torch.Tensor) -> int:
        try:
            return cache.untyped_storage().data_ptr()
        except AttributeError:
            return cache.storage().data_ptr()

    def _extract_physical_layer_index(self, layer_name: str) -> int:
        base_layers = getattr(
            self.hf_config,
            "num_hidden_layers",
            self.num_layers,
        )
        return get_physical_layer_index(layer_name, base_layers)

    def _infer_cache_group_metadata(self, group_id: int, layer_names: list[str]):
        if not hasattr(self, "offsets_by_cache_entry"):
            self.offsets_by_cache_entry: dict[str, tuple[int, int]] = {}
        group_addrs: list[int] = []
        group_block_lens: list[int] = []
        group_block_strides: list[int] = []
        group_cache_entry_segments: list[tuple[int, int]] = []
        layer_names_by_physical: dict[int, list[str]] = {}
        num_blocks = self._get_host_num_blocks(layer_names[0]) if layer_names else None
        for layer_name in layer_names:
            phys = self._extract_physical_layer_index(layer_name)
            phys = self._global_to_local_layer.get(phys, phys)
            layer_names_by_physical.setdefault(phys, []).append(layer_name)

        layer_cache_entry_offsets = [0]
        for phys in sorted(layer_names_by_physical):
            if getattr(self, "use_kvpp", False):
                self.physical_layer_to_group_layers.setdefault(phys, []).append(
                    (group_id, len(layer_cache_entry_offsets) - 1)
                )
            for layer_name in sorted(layer_names_by_physical[phys]):
                entry_start = len(group_addrs)
                cache_or_caches = self.kv_caches[layer_name]
                caches = self._as_cache_tuple(cache_or_caches)
                combined = self._get_combined_cache_transfer_segments(caches, group_id, num_blocks=num_blocks)
                cache_segments = (
                    [combined]
                    if combined is not None
                    else [self._get_cache_transfer_segments(cache, num_blocks=num_blocks) for cache in caches]
                )
                for segments in cache_segments:
                    for segment_index, (base_addr, block_len, block_stride) in enumerate(segments):
                        group_cache_entry_segments.append((segment_index, len(segments)))
                        group_addrs.append(base_addr)
                        group_block_lens.append(block_len)
                        group_block_strides.append(block_stride)
                self.offsets_by_cache_entry[layer_name] = (entry_start, len(group_addrs))
                if combined is not None:
                    logger.info(
                        "KVPool coalesced bulk cache layer=%s group=%d descriptors=%d->%d",
                        layer_name,
                        group_id,
                        2 * (caches[0].shape[0] // (num_blocks or self.num_blocks)),
                        len(combined),
                    )
            layer_cache_entry_offsets.append(len(group_addrs))
        self.group_kv_caches_base_addr[group_id] = group_addrs
        self.group_block_len[group_id] = group_block_lens
        self.group_block_stride[group_id] = group_block_strides
        self.group_layer_cache_entry_offsets[group_id] = layer_cache_entry_offsets
        self.group_cache_entry_segments[group_id] = group_cache_entry_segments
        self.group_num_layers[group_id] = len(layer_names_by_physical)

    def _include_registration_range(
        self, regions: dict[int, tuple[int, int]], cache: torch.Tensor, address: int, size: int
    ) -> None:
        start, end = address, address + size
        alignment = getattr(type(self.m_store), "direct_registration_alignment", None)
        if self._transfer_layout is not None and isinstance(alignment, int):
            # The transport registers whole pages. PyTorch storage bounds establish
            # ownership, including when several layer views share one allocation.
            owner = cache.untyped_storage()
            storage_key = owner.data_ptr()
            start -= start % alignment
            end += (-end) % alignment
            if size <= 0 or start < storage_key or end > storage_key + owner.nbytes():
                raise ValueError("Aligned HiSparse registration exceeds the owning cache storage")
        else:
            storage_key = self._get_storage_key(cache)
        old_start, old_end = regions.get(storage_key, (start, end))
        regions[storage_key] = (min(old_start, start), max(old_end, end))

    def _align_kv_ptrs(self, registered_regions: dict[int, tuple[int, int]]):
        """
        In hybrid scenario, where a KVCacheTensor is shared by multiple layers,
        but sometimes, layers cannot be evenly distributed among multiple groups,
        the layers sharing the KVCacheTensor may not completely occupy all the space of the KVCacheTensor.
        This results in the calculated start address not being the previously aligned address.
        Therefore, we down-align the start address to meet the 2MB alignment requirement.
        """
        if not self.use_hybrid:
            return
        alignment = DEVICE_BUFFER_ALIGNMENT
        if (
            self._transfer_layout is not None
            and getattr(type(self.m_store), "direct_registration_alignment", None) == alignment
        ):
            # _include_registration_range already aligned both ends within the owning storage.
            return
        for storage_key in registered_regions:
            if self._transfer_layout is not None and storage_key in self._transfer_layout.host_storage_base_ptrs:
                continue
            start, end = registered_regions[storage_key]
            new_start = start // alignment * alignment
            # Because the addresses of raw tensors are aligned to 2MB,
            # all shared sub-tensors, when aligned downwards, should theoretically not exceed the address bounds.
            assert new_start >= storage_key, "invalid kv cache tensor, raw tensor ptr must be align to 2MB"
            registered_regions[storage_key] = (new_start, end)

    def _recoverssm_store_caches(self, kv_caches):
        """Export the model's copyable state prefix, leaving verification records local."""
        result = dict(kv_caches)
        copy_funcs = None
        for group in self.kv_cache_config.kv_cache_groups:
            if not isinstance(params := group.manager_config.params, MambaManager.Params):
                continue
            if params.num_speculative_blocks != 0:
                raise ValueError("RecoverSSM pooling requires zero speculative state blocks")
            for name, spec in group.kv_cache_specs.items():
                if not isinstance(spec, MambaSpec):
                    continue
                if copy_funcs is None:
                    mamba_groups = get_mamba_groups(self.kv_cache_config)
                    model_cls = get_model_cls(self.vllm_config.model_config)
                    copy_funcs = model_cls.get_mamba_state_copy_funcs({s.mamba_type for s in mamba_groups})
                caches = self._as_cache_tuple(kv_caches[name])
                num_states = len(copy_funcs[spec.mamba_type])
                if len(caches) < num_states:
                    raise ValueError(
                        f"RecoverSSM pooling layer {name!r} requires at least {num_states} persistent state tensors, "
                        f"got {len(caches)}"
                    )
                result[name] = caches[:num_states]
        return result

    _transfer_layout: HiSparseTransferLayout | None = None

    def _get_host_num_blocks(self, name: str) -> int | None:
        layout = self._transfer_layout
        return layout.get_host_num_blocks(name) if layout is not None else None

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        if self.shared_pool is not None:
            self.shared_pool.register(kv_caches)
            return
        if self.use_recoverssm:
            kv_caches = self._recoverssm_store_caches(kv_caches)
        excluded_layer_names = None
        self._transfer_layout = None
        if has_hisparse_cache_layout(self.kv_cache_config):
            if self.capacity_only:
                # PD owns the request buffers. The Store backend manages the capacity separately.
                logger.info("Skipping HiSparse buffer registration for capacity-only AscendStoreConnector.")
                return
            self._transfer_layout, kv_caches, excluded_layer_names = plan_hisparse_store_views(
                self.kv_cache_config,
                kv_caches,
                self.vllm_config.compilation_config.static_forward_context,
                self._as_cache_tuple,
                self._get_storage_key,
            )
        self.num_blocks = self.kv_cache_config.num_blocks
        self._register_kv_caches(kv_caches, excluded_layer_names=excluded_layer_names)

    def _register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor],
        auxiliary_caches: dict[str, torch.Tensor] | None = None,
        excluded_layer_names: set[str] | None = None,
    ) -> None:
        first_name, first_kv_cache_tuple = next(iter(kv_caches.items()))
        first_kv_cache_tuple = self._as_cache_tuple(first_kv_cache_tuple)
        first_kv_cache = first_kv_cache_tuple[0]
        logger.info("num_blocks: %s", self.num_blocks)
        self.block_len = []
        self.block_stride = []
        num_blocks = self._get_host_num_blocks(first_name)
        for cache in first_kv_cache_tuple:
            block_len, block_stride, _, _ = self._get_cache_block_metadata(cache, num_blocks=num_blocks)
            logger.info("block_shape: %s", cache.shape[1:])
            self.block_len.append(block_len)
            self.block_stride.append(block_stride)

        self.group_kv_caches_base_addr: dict[int, list[int]] = {}
        self.group_block_len: dict[int, list[int]] = {}
        self.group_block_stride: dict[int, list[int]] = {}
        self.offsets_by_cache_entry = {}
        self.group_layer_cache_entry_offsets: dict[int, list[int]] = {}
        self.group_cache_entry_segments: dict[int, list[tuple[int, int]]] = {}
        self.kv_caches = kv_caches
        if self.use_kvpp:
            self.physical_layer_to_group_layers.clear()
            owners = map_kvpp_layers_to_owners(self.vllm_config, kv_caches.keys())
            kv_caches = {
                name: caches for name, caches in kv_caches.items() if owners.get(name) in (None, self.kvpp_rank)
            }
            self.kv_caches = kv_caches
        self.group_kv_cache_families: dict[int, str] = {
            group_id: get_group_cache_family(self.kv_cache_group_families, group_id)
            for group_id in range(self.num_kv_cache_groups)
        }
        self.group_num_layers: dict[int, int] = {}

        logger.info(
            "Registering KV_Caches. use_mla: %s, use_sparse: %s, shape %s",
            self.use_mla,
            self.use_sparse,
            first_kv_cache.shape,
        )

        self.kv_caches_base_addr = []

        registered_regions: dict[int, tuple[int, int]] = {}
        registration_caches = {**kv_caches, **auxiliary_caches} if auxiliary_caches else kv_caches
        for layer_name, cache_or_caches in registration_caches.items():
            num_blocks = self._get_host_num_blocks(layer_name)
            for cache in self._as_cache_tuple(cache_or_caches):
                base_addr = cache.data_ptr()
                _, _, region_len, _ = self._get_cache_block_metadata(cache, num_blocks=num_blocks)
                if not isinstance(region_len, int):
                    region_len = 0
                self.kv_caches_base_addr.append(base_addr)
                self._include_registration_range(registered_regions, cache, base_addr, region_len)

        self._align_kv_ptrs(registered_regions)

        if self.use_hybrid:
            for group_id, group_spec in enumerate(self.kv_cache_config.kv_cache_groups):
                layer_names = [name for name in group_spec.layer_names if name not in (excluded_layer_names or ())]
                if self.use_kvpp:
                    layer_names = [name for name in layer_names if name in kv_caches]
                self._infer_cache_group_metadata(group_id, layer_names)
        else:
            self._infer_cache_group_metadata(0, list(kv_caches.keys()))

        # group_num_layers is computed from the actual kv_caches dict which
        # includes ALL attention layers (main + MTP). For single-group models,
        # sum(group_num_layers.values()) equals the physical layer count
        # (including MTP). For multi-group models, it counts (group, layer)
        # pairs which is NOT the physical layer count — keep the original
        # num_layers (physical layers) in that case.
        original_num_layers = self.num_layers
        new_num_layers = sum(self.group_num_layers.values())
        if not self.use_kvpp and self.num_kv_cache_groups == 1 and new_num_layers != original_num_layers:
            self.num_layers = new_num_layers
            logger.info(
                "KVPoolWorker: updated num_layers %d -> %d (includes MTP/spec-decode draft layers).",
                original_num_layers,
                self.num_layers,
            )

        self.page_size_bytes = sum(self.block_len)
        self.token_database.set_group_buffers(
            self.group_kv_caches_base_addr,
            self.group_block_len,
            self.group_block_stride,
            cache_role="kv",
            group_cache_families=self.group_kv_cache_families,
            group_num_layers=self.group_num_layers,
            group_layer_cache_entry_offsets=self.group_layer_cache_entry_offsets,
            group_cache_entry_segments=self.group_cache_entry_segments,
        )

        if self.tp_mismatch:
            first_cache = self._as_cache_tuple(next(iter(kv_caches.values())))[0]
            self.elem_size = first_cache.element_size()
            self.head_dim = first_cache.shape[-1]
            # block_len[0] = block_size * num_kv_head_per_local_rank * head_dim * elem_size
            self.per_token_bytes = self.group_block_len[0][0] // self.block_size
            self.sub_size_bytes = self.effective_heads_per_rank * self.head_dim * self.elem_size
            logger.info(
                "TP mismatch strided I/O: per_token_bytes=%d, sub_size_bytes=%d",
                self.per_token_bytes,
                self.sub_size_bytes,
            )

        # Host/device memory location and alignment are registration metadata shared by all backends.
        buffers = (
            self._transfer_layout.buffer_descriptors(registered_regions)
            if self._transfer_layout is not None
            else [BufferDescriptor(address=start, size_bytes=end - start) for start, end in registered_regions.values()]
        )
        self.m_store.register_buffer(buffers)
        self._registered_buffers = buffers
        self._start_kv_transfer_threads()

    def _record_kv_connector_operation(self, operation: str, duration_seconds: float, num_keys: int) -> None:
        with self._kv_stats_lock:
            self._kv_stats.record_operation(operation, duration_seconds, num_keys)

    def get_stats(self) -> AscendStoreKVConnectorStats | None:
        with self._kv_stats_lock:
            if self._kv_stats.is_empty():
                return None
            stats = self._kv_stats
            self._kv_stats = AscendStoreKVConnectorStats()
            return stats

    def _record_invalid_blocks_ids(self, block_ids: Iterable[int]) -> None:
        new_block_ids = tuple(block_ids)
        if not new_block_ids:
            return
        with self._invalid_block_ids_lock:
            self._invalid_block_ids.update(new_block_ids)

    def _record_failed_request(self, request: ReqMeta) -> None:
        request.can_save = False
        if self.num_kv_cache_groups > 1:
            with self._invalid_block_ids_lock:
                self._failed_requests.add(request.req_id)
        else:
            self._record_invalid_blocks_ids([block_id for block_id in request.block_ids if block_id != NULL_BLOCK_ID])
        self._save_disabled.set()

    def _start_load_evidence(self, request: ReqMeta) -> AscendStoreAttemptEvidence | None:
        """Register per-attempt evidence bookkeeping for one request load.

        The transfer identity is captured ONCE here, from the load spec the
        scheduler-role connector built when the attempt was scheduled --
        never re-read at emission time, so a delayed old attempt can never
        inherit a newer attempt's identity. Returns None whenever the
        evidence path is inactive (the load path then behaves exactly as
        before) or the attempt carries no identity (an unscheduled
        attempt; the evidence gates would reject its output anyway).
        """
        evidence_buffer = getattr(self, "evidence_buffer", None)
        if evidence_buffer is None:
            return None
        load_spec = request.load_spec
        if load_spec is None or load_spec.transfer_generation is None:
            return None
        # Clamp the restoration target to the honest external extent: the
        # un-padded kvpool claim (pool_hit_tokens skips the padded token the
        # scheduler reserves for the request's final token when the hit
        # covers the whole prompt; the report's span/restoration must stay
        # within what the attempt actually vouches for).
        restored_extent = min(load_spec.pool_hit_tokens, load_spec.kvpool_cached_tokens)
        evidence = AscendStoreAttemptEvidence(
            req_id=request.req_id,
            transfer_generation=load_spec.transfer_generation,
            num_layers=self._evidence_num_layers,
            block_size=self.block_size,
            restored_extent=restored_extent,
            certification_mode=self._evidence_certification,
        )
        evidence_buffer.start_attempt(evidence)
        return evidence

    def _record_load_get_outcome(
        self,
        request: ReqMeta,
        evidence: AscendStoreAttemptEvidence | None,
        block_ids: list[int],
        ret,
        logical_ids: list[int] | None = None,
    ) -> bool:
        """Fold the per-key outcomes of one batch GET into failure channels.

        logical_ids carries, parallel to block_ids (the physical ids), the
        request-absolute LOGICAL block indices of the GET'd objects -- the
        evidence accounting's unit. The flat #9701 channel is written ONLY
        when the evidence path is inactive for this load: under the repair
        policy the structured channel owns load failures (the scheduler's
        conflict rules dissolve any repair plan the flat channels touch, so
        writing both would demote every recovery to recompute). Returns True
        when the whole-batch failure shape (ret is None / a memcache any-fail
        or wrong-shape result) was detected, so callers follow their existing
        whole-request failure handling.
        """
        if evidence is not None and logical_ids is None:
            # Defensive: an evidence-active load must always supply the
            # logical indices; fail every expected block rather than
            # attributing outcomes to the wrong physical ids.
            evidence.note_blocks_failed(sorted(evidence.expected_blocks))
            return True
        if evidence is not None:
            if ret is None:
                # Whole-batch failure: the backend caught an exception or
                # was uninitialized; every expected block failed.
                evidence.note_blocks_failed(sorted(evidence.expected_blocks))
                return True
            if len(ret) != len(block_ids):
                # Malformed backend result: an honest accounting is
                # impossible, so treat the attempt as entirely failed
                # rather than inventing per-block outcomes.
                evidence.note_blocks_failed(sorted(evidence.expected_blocks))
                return True
            for logical, code in zip(logical_ids or [], ret):
                evidence.note_block_outcome(logical, code == 0)
            return False
        if (self.backend_name == "memcache" or self.enable_partial_hash_hits) and (
            ret is None or len(ret) != len(block_ids) or any(r != 0 for r in ret)
        ):
            self._record_failed_request(request)
            return True
        if ret is None or len(ret) != len(block_ids):
            if ret is not None:
                logger.error(
                    "KV GET count mismatch req=%s expected=%d actual=%d", request.req_id, len(block_ids), len(ret)
                )
            missing_block_ids = record_failed_blocks(block_ids, [1] * len(block_ids))
            if len(request.block_ids_by_group) == 1:
                self._record_invalid_blocks_ids(missing_block_ids)
            elif missing_block_ids:
                logger.error(
                    "KV load failed for hybrid request %s. "
                    "Skip invalid-block fallback to avoid scheduler crash. "
                    "failed_blocks=%s",
                    request.req_id,
                    missing_block_ids,
                )
        elif any(r != 0 for r in ret):
            missing_block_ids = record_failed_blocks(block_ids, ret)
            if len(request.block_ids_by_group) == 1:
                self._record_invalid_blocks_ids(missing_block_ids)
            elif missing_block_ids:
                logger.error(
                    "KV load failed for hybrid request %s. "
                    "Skip invalid-block fallback to avoid scheduler crash. "
                    "failed_blocks=%s",
                    request.req_id,
                    missing_block_ids,
                )
        return False

    def get_failed_requests(self) -> set[str]:
        with self._invalid_block_ids_lock:
            failed = self._failed_requests.copy()
            self._failed_requests.clear()
        if self.kv_send_thread is not None:
            failed.update(self.kv_send_thread.get_and_clear_failed_requests())
        if self.kv_recv_thread is not None and (not self.load_async or self.use_layerwise):
            failed.update(self.kv_recv_thread.get_and_clear_failed_requests())
        return failed

    def get_block_ids_with_load_errors(self) -> set[int]:
        with self._invalid_block_ids_lock:
            invalid_blocks = self._invalid_block_ids.copy()
            self._invalid_block_ids.clear()
        return invalid_blocks

    def _evidence_step_attempts(self) -> list[AscendStoreAttemptEvidence]:
        """The terminal attempts of this step, staged exactly once.

        get_load_failure_reports and get_load_attestations are both called
        in the same post_forward (reports first); staging the drained
        attempts here once lets both getters observe the SAME attempts
        instead of whichever drained first -- a reports getter that raises
        mid-drain must not consume the attempt before the attestations
        getter observed it. get_finished (the first drain of the step)
        resets the staging so an interrupted earlier pass is never
        re-emitted.
        """
        evidence_buffer = getattr(self, "evidence_buffer", None)
        if evidence_buffer is None:
            return []
        staged = self._evidence_staged
        if staged is None:
            staged = evidence_buffer.drain_terminal()
            self._evidence_staged = staged
        return staged

    def get_load_failure_reports(self) -> list:
        """Drain the terminal attempts' structured failure reports.

        A report is emitted only when the actual failure geometry fits the
        v1 single-region contract (exactly one failed block with a captured
        physical id and a healthy block-aligned prefix). Any other shape --
        multi-block failures, whole-request exceptions, unaligned final
        blocks -- emits nothing for that attempt, the truthful attestation
        still arrives, and the scheduler's evidence gates fail the delivery
        closed to recomputation.
        """
        if getattr(self, "evidence_buffer", None) is None:
            return []
        reports = []
        for evidence in self._evidence_step_attempts():
            if not evidence.failed_blocks:
                continue
            report = evidence.to_failure_report()
            if report is not None:
                reports.append(report)
            else:
                logger.warning(
                    "AscendStore load failure for req=%s affects %d blocks "
                    "(generation=%r): not representable by the v1 "
                    "single-region repair contract -> no report, the "
                    "scheduler will fail the delivery closed to "
                    "recomputation",
                    evidence.req_id,
                    len(evidence.failed_blocks),
                    evidence.transfer_generation,
                )
        return reports

    def get_load_attestations(self) -> list:
        """Drain the terminal attempts' per-rank attestations.

        One terminal attestation per completed load attempt (healthy or
        failed), derived from the ACTUAL GET outcomes, in (block, layer)
        cells -- the unit the scheduler's reconciliation enforces.
        Non-terminal attempts stay buffered until their load completes; an
        interrupted attempt never attests success. The attestation getter
        runs last in post_forward: release the staging so the next step
        drains afresh.
        """
        statements = self._take_non_terminal_attestations()
        if getattr(self, "evidence_buffer", None) is None:
            return statements
        staged = self._evidence_step_attempts()
        self._evidence_staged = None
        return statements + [evidence.to_attestation() for evidence in staged]

    def _take_non_terminal_attestations(self) -> list:
        """Liveness statements of receives that failed with an unknown transport
        writer state, whatever the failure policy (they are not evidence)."""
        take = getattr(self.kv_recv_thread, "take_non_terminal_attestations", None)
        return list(take()) if take is not None else []

    def _get_with_writer_state(self, keys, addrs, sizes) -> tuple[list | None, bool]:
        """The backend GET and whether its result may come with a native writer
        still running (backends without the classifier never do)."""
        get_with_state = writer_state_getter(self.m_store)
        if get_with_state is not None:
            return get_with_state(keys, addrs, sizes)
        return self.m_store.get(keys, addrs, sizes), False

    def _sync_get_or_raise(self, req_id: str, keys, addrs, sizes) -> list | None:
        """GET of the synchronous load path (load_async=False). The forward
        cannot park a claim: a failure with an unknown transport writer state
        ends the worker here, before anything reuses the blocks."""
        started = time.perf_counter()
        ret, writer_unknown = self._get_with_writer_state(keys, addrs, sizes)
        if writer_unknown:
            raise RuntimeError(
                f"KV load of request {req_id} failed with an unknown transport "
                f"writer state after {time.perf_counter() - started:.1f}s ({len(keys)} "
                "keys): its blocks may still be written by the transport. Restart "
                "the engine."
            )
        return ret

    def wait_for_previous_save(self) -> None:
        save_batch = self._previous_save_batch
        if save_batch is None:
            return

        assert self.kv_send_thread is not None
        send_thread = self.kv_send_thread
        wait_start = time.perf_counter()
        while True:
            send_thread.raise_if_failed()
            if save_batch.done.wait(timeout=SAVE_BATCH_FAILURE_POLL_INTERVAL_S):
                break
        elapsed = time.perf_counter() - wait_start
        logger.debug(
            "Previous KV save batch completed after waiting %.3f ms tp_rank=%d",
            elapsed * 1000,
            self.tp_rank,
        )
        self._previous_save_batch = None

    def get_finished(self, finished_req_ids: set[str], meta: AscendConnectorMetadata) -> tuple[set[str], set[str]]:
        self._last_recv_generations = {}
        if self.kv_send_thread is not None:
            send_thread = self.kv_send_thread
            for req_id in meta.preempted_req_ids:
                if isinstance(send_thread, (KVCacheStoreSendingThread, KVCacheStoreLayerSendingThread)):
                    send_thread.delete_finished_stored_request(req_id)
                if isinstance(send_thread, KVCacheStoreSendingThread):
                    send_thread.reset_saved_request(req_id)
                    self._retired_store_req_ids.discard(req_id)
            if isinstance(send_thread, KVCacheStoreSendingThread):
                for req_id in finished_req_ids:
                    if send_thread.is_stored_request(req_id):
                        self._retired_store_req_ids.add(req_id)
                    else:
                        send_thread.reset_saved_request(req_id)
                        self._retired_store_req_ids.discard(req_id)
                for req_id in self._retired_store_req_ids.copy():
                    if not send_thread.is_stored_request(req_id):
                        send_thread.reset_saved_request(req_id)
                        self._retired_store_req_ids.discard(req_id)
            self.kv_send_thread.discard_finished_requests(meta.preempted_req_ids)
            # Bulk save pins are released by per-event worker acknowledgements.
            # The scheduler does not defer request-level cleanup for these saves.
            self.kv_send_thread.get_and_clear_finished_requests()
            done_sending: set[str] = set()
        else:
            done_sending = set()

        done_recving: set[str] = set()
        failed: set[str] = set()
        if self.kv_recv_thread is not None:
            if self.load_async and not self.use_layerwise:
                assert isinstance(self.kv_recv_thread, KVCacheStoreRecvingThread)
                done_recving, failed, generations = self.kv_recv_thread.get_and_clear_receive_results_with_generations(
                    meta.loading_req_ids, meta.preempted_req_ids
                )
                self._last_recv_generations.update(generations)
            else:
                self.kv_recv_thread.discard_finished_requests(meta.preempted_req_ids)

        # A cancelled load that never reached the worker needs a terminal
        # acknowledgement, with failure set so HiSparse cannot publish its pages.
        done_recving.update(meta.cancelled_load_req_ids)
        failed.update(meta.cancelled_load_req_ids)
        cancelled_generations = getattr(meta, "cancelled_load_generations", None) or {}
        for req_id in meta.cancelled_load_req_ids:
            generation = cancelled_generations.get(req_id)
            if generation is not None:
                self._last_recv_generations[req_id] = generation
        if failed:
            with self._invalid_block_ids_lock:
                self._failed_requests.update(failed)

        # get_finished is the FIRST getter of every post_forward drain: the
        # finished/preempted-request evidence drop and the staging reset
        # must run here for EVERY role, so a pass interrupted between the
        # evidence getters is never re-emitted, and the buffered evidence
        # of a request that will never deliver another pass (finished) or
        # whose attempt is superseded (preempted requests re-admit with a
        # NEW transfer generation) cannot leak into a later drain.
        # A worker built without the evidence path (or a test stub) carries no
        # buffer.
        evidence_buffer = getattr(self, "evidence_buffer", None)
        if evidence_buffer is not None:
            for req_id in finished_req_ids | set(meta.preempted_req_ids):
                evidence_buffer.drop(req_id)
            self._evidence_staged = None

        logger.debug(
            "Number of completed KV cache send requests: %d, receive requests: %d, tp_rank:%d",
            len(done_sending),
            len(done_recving),
            self.tp_rank,
        )
        # A receive that failed with an unknown transport writer state on a
        # Core without the permanent-quarantine contract cannot publish a
        # terminal record; stop the engine so its claim's blocks stay out of
        # the allocator.
        restart_error = getattr(self.kv_recv_thread, "restart_required_error", None)
        if restart_error is not None:
            error = restart_error() if callable(restart_error) else None
            if isinstance(error, BaseException):
                raise error
        return done_sending, done_recving

    def get_last_recv_generations(self) -> dict[str, int]:
        """The attempt generations drained by the last get_finished() call.

        The scheduler-role connector forwards this beside the finished set on
        a Core that echoes terminal receive attempt identities; on a pin
        without the contract the dict is never consumed.
        """
        return dict(self._last_recv_generations)

    def ensure_store_initialized(self) -> None:
        ensure_initialized = getattr(self.m_store, "ensure_initialized", None)
        if ensure_initialized is not None:
            ensure_initialized()

    def reset_store(self) -> None:
        """Drain queued puts, then wipe the backend.

        Join first so a put already on the send thread cannot land after
        ``remove_all`` and repopulate the pool with the previous weights.
        """
        if self.shared_pool is not None:
            raise RuntimeError("Shared pool reset requires a new cache_prefix; global deletion is not allowed")
        if self.kv_send_thread is not None:
            self.kv_send_thread.request_queue.join()
        self.m_store.remove_all()

    def lookup(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        kv_cache_group_ids: list[int] | None = None,
        use_layerwise: bool = False,
    ) -> int:
        """
        Checks the existence of KV cache of the tokens from the cache engine.
        :param tokens: the input tokens, with shape [seq_len]
        :return: An int indicating how many prefix tokens are cached.
        """
        try:
            hits = []
            kv_cache_group_ids = kv_cache_group_ids or [0]
            coordinator_hit = (
                None
                if use_layerwise
                else self._lookup_with_coordinator(
                    token_len,
                    block_hashes,
                    kv_cache_group_ids,
                    include_all_ranks=False,
                )
            )
            if coordinator_hit is not None:
                return coordinator_hit.hit_length
            for group_id in kv_cache_group_ids:
                keys, starts, ends = self._build_lookup_keys(token_len, block_hashes, group_id)

                if not keys:
                    hits.append(0)
                    continue

                res = self.m_store.exists(keys)  # type: ignore[assignment]

                if use_layerwise:
                    res = self.check_all_layers_exists(
                        res,
                        getattr(self, "layerwise_key_layers", 0) or self.num_layers,
                    )
                if group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]:
                    hit_end = 0
                    for index in range(len(ends) - 1, -1, -1):
                        if (
                            res[index] == 1  # type: ignore[index]
                            and ends[index] % self.cache_transfer_granularity == 0
                        ):
                            hit_end = ends[index]
                            break
                else:
                    hit_end = ends[-1]
                    for index, value in enumerate(res):  # type: ignore[arg-type]
                        if value != 1:
                            hit_end = 0
                            for hit_index in range(index, 0, -1):
                                if starts[hit_index] % self.cache_transfer_granularity == 0:
                                    hit_end = starts[hit_index]
                                    break
                            break
                hits.append(hit_end)
        except Exception as e:
            logger.error(
                "Remote connection failed in get_common_prefix_length. type=%s, error=%s. "
                "Check network and remote store.",
                type(e).__name__,
                e,
            )
            return 0
        return min(hits) if hits else 0

    def _get_group_num_kv_heads(self, group_id: int) -> int:
        if self.use_mla or self.use_sparse:
            return 1
        if group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]:
            return 1
        return self.num_kv_head

    def get_group_tp_size(self, kv_cache_group_id: int):
        if self.use_kvpp:
            return self.tp_size * self.pcp_size
        if self.tp_mismatch:
            return self.effective_tp_size
        if kv_cache_group_id in self.sharded_mamba_group_ids:
            return self.tp_size * self.pcp_size
        if self.group_uses_align_state[kv_cache_group_id]:
            return self.tp_size
        return min(self.tp_size, self._get_group_num_kv_heads(kv_cache_group_id))

    @property
    def group_tp_replication_factors(self) -> tuple[int, ...]:
        """Per-group count of aggregated workers that do not report one block.

        The output aggregator counts every PP, TP and PCP worker. A logical
        block is complete when ``reports * factor >= num_workers``. PP stages
        store different layers of the same block, so they stay in the report
        count. ``put_step`` replicas and PCP ranks own different blocks, so
        they multiply the factor. Under DCP with replicated KV
        (``put_step == tp_size``, e.g. MLA), block ownership rotates across
        the DCP replica groups and the factor is the group count, so the
        quorum closes exactly when the duty group's members have reported;
        otherwise every rank writes every block and all workers must report.
        Align-state, KVPP and sharded Mamba keep the TP ranks that must all
        finish on the same blocks.
        """
        num_groups = max(1, self.num_kv_cache_groups)
        return tuple(self._group_tp_replication_factor(group_id) for group_id in range(num_groups))

    def _group_tp_replication_factor(self, group_id: int) -> int:
        pcp_size = max(1, self.pcp_size)
        if self.use_kvpp or group_id in self.sharded_mamba_group_ids:
            return 1
        align_state = group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]
        if self.dcp_size > 1:
            # Share the write-ownership mapping with the sending thread so
            # the quorum always matches who writes: rotation across DCP
            # replica groups for replicated KV (put_step == tp_size), full
            # write otherwise. Align-state stays full-write (factor 1) until
            # the model owner confirms rotation semantics.
            _, _, factor = dcp_write_layout(
                self.tp_rank,
                self.tp_size,
                self.pcp_rank,
                pcp_size,
                self.dcp_size,
                self.put_step,
                align_state=align_state,
            )
            return factor
        if align_state:
            return pcp_size
        return max(1, self.put_step) * pcp_size

    @staticmethod
    def _replace_key_field(key: str, field: str, value: int) -> str:
        marker = f"@{field}:"
        start = key.find(marker)
        if start < 0:
            return key
        value_start = start + len(marker)
        value_end = key.find("@", value_start)
        if value_end < 0:
            value_end = len(key)
        return f"{key[:value_start]}{value}{key[value_end:]}"

    def _group_key_head_mode(self, group_id: int) -> KeyHeadMode:
        """The write-side ``head_or_tp_rank`` mapping of a cache group."""
        if group_id in self.sharded_mamba_group_ids:
            # Layerwise keys carry PCP coordinates in their own suffix.
            return KeyHeadMode.TP_RANK if self.use_layerwise else KeyHeadMode.TP_PCP_IDX
        if self.group_uses_align_state[group_id]:
            return KeyHeadMode.TP_RANK
        if self.use_kvpp:
            return KeyHeadMode.PCP_TP_IDX
        return KeyHeadMode.TP_STEP

    def _expand_lookup_keys_by_rank(self, keys: list[str], group_id: int) -> list[str]:
        # Keep each rank shard's block/layer keys contiguous to match
        # lookup_scheduler()'s [rank_shard][block] result slicing.
        expanded: list[str] = []
        pp_ranks = self._group_pp_ranks[group_id] if self._group_pp_ranks is not None else range(self.pp_size)
        if self.tp_mismatch:
            # TP-mismatch peers publish with a different TP layout; keep the
            # cross-product expansion over the effective TP size.
            rank_pairs = [(head, dcp) for dcp in range(self.dcp_size) for head in range(self.effective_tp_size)]
        else:
            # Query exactly the coordinates the write side can produce (the
            # same mapping): a head x dcp cross product invents phantom keys
            # for groups whose two fields both derive from the flattened rank
            # index (head-sharded Mamba/KDA under DCP), and phantom keys
            # permanently fail the all-present hit check.
            rank_pairs = group_lookup_key_coordinates(
                self._group_key_head_mode(group_id),
                self.tp_size,
                self.pcp_size,
                self.dcp_size,
                self.put_step,
            )
        for pp_rank in pp_ranks:
            for head_or_tp_rank, dcp_rank in rank_pairs:
                for key in keys:
                    rank_key = self._replace_key_field(key, "dcp", dcp_rank)
                    rank_key = self._replace_key_field(rank_key, "head_or_tp_rank", head_or_tp_rank)
                    expanded.append(self._replace_key_field(rank_key, "pp_rank", pp_rank))
        return expanded

    def _expand_lookup_key_variants(self, key: str, group_id: int, include_all_ranks: bool) -> list[str]:
        if not include_all_ranks:
            return [key]
        return self._expand_lookup_keys_by_rank([key], group_id)

    def _iter_present_lookup_candidates(self, keys: list[str], variant_counts: list[int]) -> Iterator[int]:
        """Yield a candidate's index when all of its rank keys exist."""
        if not keys:
            return
        values = self.m_store.exists(keys)
        if values is None or len(values) != len(keys):
            raise ValueError("Incomplete Store existence response")
        offset = 0
        for index, count in enumerate(variant_counts):
            end = offset + count
            if count and all(value == 1 for value in values[offset:end]):
                yield index
            offset = end

    def _tail_key_boundaries(
        self,
        coordinator: AscendStoreCoordinator,
        hashes: Sequence[BlockHash],
        hit: int,
        pool: ExternalCachedBlockPool,
    ) -> tuple[TailKeyBoundary, ...]:
        """Find the stored key for each group's last recoverable physical page."""
        boundaries = []
        hit_index = hit // self.hash_block_size - 1
        for group in coordinator.cacheable_group_ids:
            page = coordinator.group_effective_block_sizes[group]
            # A later key in this page can contain all Attention bytes
            # needed at hit. Mamba managers require an exact state key.
            page_end = min(((hit - 1) // page + 1) * page // self.hash_block_size, len(hashes))
            for index in range(hit_index, page_end):
                if pool.contains(group, hashes[index]):
                    boundaries.append(TailKeyBoundary(group, (index + 1) * self.hash_block_size))
                    break
            else:
                raise ValueError(f"No recoverable tail value for group {group} at {hit}")
        return tuple(boundaries)

    def _lookup_with_coordinator(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        kv_cache_group_ids: list[int],
        include_all_ranks: bool,
        hbm_hit_tokens: int = 0,
    ) -> StoreLookupResult | None:
        if self.cache_coordinator is None:
            return None
        if sorted(kv_cache_group_ids) != list(range(self.num_kv_cache_groups)):
            return None
        coordinator = self.cache_coordinator
        if coordinator.enable_partial_hash_hits:
            # Query hash keys, then let Core's cache managers arbitrate a joint
            # recoverable boundary. IO later restores the containing pages.
            keys, candidates, variant_counts = [], [], []
            hashes = block_hashes[: token_len // self.hash_block_size]
            if not hashes:
                return StoreLookupResult(0)
            # Keep absolute hash positions for Core and tail keys. Core marks
            # the local prefix as present even when no external keys remain.
            num_hbm_hashes = hbm_hit_tokens // self.hash_block_size
            for group in coordinator.cacheable_group_ids:
                prefix = self.token_database._get_key_prefix(group)
                for index in range(num_hbm_hashes, len(hashes)):
                    value = hashes[index]
                    variants = self._expand_lookup_key_variants(
                        prefix + block_hash_to_str(value),
                        group,
                        include_all_ranks,
                    )
                    keys.extend(variants)
                    candidates.append((group, block_hash_to_bytes(value)))
                    variant_counts.append(len(variants))
            present = {candidates[index] for index in self._iter_present_lookup_candidates(keys, variant_counts)}
            pool = ExternalCachedBlockPool(
                self.hash_block_size, present, num_hash_lookahead_tokens=coordinator.num_hash_lookahead_tokens
            )
            # Match _skips_eagle_block_drop for dedicated Prefill so the GDN
            # checkpoint stays recoverable. Under MultiConnector, HBM/GDN use
            # the process-wide roles and this worker sees the AscendStore child role.
            hit = coordinator.find_partial_hit_tokens(
                hashes,
                token_len,
                pool,
                hbm_hit_tokens=hbm_hit_tokens,
                apply_eagle=self.kv_role != "kv_producer",
            )
            if hit <= hbm_hit_tokens:
                return StoreLookupResult(hit)
            return StoreLookupResult(hit, self._tail_key_boundaries(coordinator, hashes, hit, pool))

        def query_group_hits(
            group_id: int,
            _group_block_hashes: Sequence[BlockHash | str],
            lookup_mask: Sequence[bool] | None,
        ) -> list[BlockHash | str]:
            group_block_size = coordinator.group_effective_block_sizes[group_id]
            lookup_start = hbm_hit_tokens // group_block_size * group_block_size

            keys: list[str] = []
            chunk_hashes: list[BlockHash | str] = []
            variant_counts: list[int] = []
            for _, _, key_string, chunk_hash in self.token_database.process_token_key_strings(
                token_len,
                block_hashes,
                mask_num=lookup_start,
                kv_cache_group_id=group_id,
                chunk_mask=lookup_mask,
            ):
                variants = self._expand_lookup_key_variants(key_string, group_id, include_all_ranks)
                keys.extend(variants)
                chunk_hashes.append(chunk_hash)
                variant_counts.append(len(variants))

            present = [chunk_hashes[index] for index in self._iter_present_lookup_candidates(keys, variant_counts)]

            logger.debug(
                "KV pool coordinator lookup group=%d token_len=%d keys=%d exists_chunks=%d sample_keys=%s",
                group_id,
                token_len,
                len(keys),
                len(present),
                keys[:3],
            )
            return present

        hit = coordinator.find_reachable_hit_tokens(
            block_hashes,
            token_len,
            query_group_hits,
            log_context="KV pool coordinator lookup",
            hbm_hit_tokens=hbm_hit_tokens,
        )
        return StoreLookupResult(hit)

    def lookup_scheduler(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        kv_cache_group_ids: list[int] | None = None,
        use_layerwise: bool = False,
        hbm_hit_tokens: int = 0,
        draft_suffixes: list[int | str] | None = None,
    ) -> StoreLookupResult:
        """
        Checks the existence of KV cache of the tokens from the cache engine.
        :param tokens: the input tokens, with shape [seq_len]
        :return: Recoverable prefix length and per-group tail-key boundaries.
        """
        if self.shared_pool is not None:
            return StoreLookupResult(self.shared_pool.lookup(token_len, block_hashes, draft_suffixes or ()))
        try:
            hits: list[list[int]] = []
            max_hit_position = self.max_model_len
            kv_cache_group_ids = kv_cache_group_ids or [0]
            coordinator_hit = (
                None
                if use_layerwise
                else self._lookup_with_coordinator(
                    token_len,
                    block_hashes,
                    kv_cache_group_ids,
                    include_all_ranks=True,
                    hbm_hit_tokens=hbm_hit_tokens,
                )
            )
            if coordinator_hit is not None:
                return coordinator_hit
            for group_id in kv_cache_group_ids:
                keys, starts, ends = self._build_lookup_keys(token_len, block_hashes, group_id)

                if not keys:
                    return StoreLookupResult(0)

                multi_tp_keys = self._expand_lookup_keys_by_rank(keys, group_id)
                num_ranks = len(multi_tp_keys) // len(keys)
                res = self.m_store.exists(multi_tp_keys)  # type: ignore[assignment]
                num_block = len(keys)
                if use_layerwise:
                    res = self.check_all_layers_exists(
                        res,
                        getattr(self, "layerwise_key_layers", 0) or self.num_layers,
                    )
                    num_block = len(keys) // (getattr(self, "layerwise_key_layers", 0) or self.num_layers)
                multi_tp_values = [
                    res[i * num_block : (i + 1) * num_block]  # type: ignore[index]
                    for i in range(num_ranks)
                ]
                logger.debug(
                    "KV pool lookup request token_len=%d group=%d keys=%d multi_tp_keys=%d "
                    "exists_count=%d/%d exists_sample=%s sample_keys=%s",
                    token_len,
                    group_id,
                    len(keys),
                    len(multi_tp_keys),
                    sum(1 for value in res if value == 1),  # type: ignore[union-attr]
                    len(res),
                    list(res[: min(12, len(res))]),  # type: ignore[index]
                    multi_tp_keys[:3],
                )
                if group_id < len(self.group_uses_align_state) and self.group_uses_align_state[group_id]:
                    group_hits = self.find_all_discontinuous_hit_positions(
                        multi_tp_values, ends, num_block, max_hit_position, self.cache_transfer_granularity
                    )
                else:
                    group_hits = self.find_all_continuous_hit_positions(
                        multi_tp_values, ends, num_block, max_hit_position, self.cache_transfer_granularity
                    )
                if not group_hits:
                    return StoreLookupResult(0)
                max_hit_position = min(max_hit_position, group_hits[-1])
                hits.append(group_hits)
                logger.debug(
                    "KV pool scheduler lookup group=%d keys=%d hit=%d token_len=%d",
                    group_id,
                    len(keys),
                    max_hit_position,
                    token_len,
                )
        except Exception as e:
            logger.error(
                "Remote connection failed in lookup. type=%s, error=%s. Check network and remote store.",
                type(e).__name__,
                e,
            )
            return StoreLookupResult(0)
        final_hits = self._max_intersection_hit_position(hits)
        logger.debug(
            "KV pool scheduler lookup final token_len=%d groups=%s hit=%d",
            token_len,
            kv_cache_group_ids,
            final_hits,
        )
        return StoreLookupResult(final_hits)

    @staticmethod
    def _max_intersection_hit_position(hits: list[list[int]]) -> int:
        """
        For all attention groups, treat the position of the maximum common hit as the final hit position
        """
        if not hits:
            return 0
        common_elements = set(hits[0]).intersection(*hits[1:])
        if not common_elements:
            return 0
        return max(common_elements)

    def check_all_layers_exists(self, res: list[int], num_layers: int) -> list[int]:
        total_chunks = len(res) // num_layers
        result = []

        for chunk_idx in range(total_chunks):
            start = chunk_idx * num_layers
            end = start + num_layers
            chunk = res[start:end]
            result.append(1 if all(x == 1 for x in chunk) else 0)

        return result

    @staticmethod
    def find_all_discontinuous_hit_positions(
        arr, ends, num_blocks: int, max_hit_position: int, cache_transfer_granularity: int
    ) -> list[int]:
        """
        For mamba attn, there will be some uncached null blocks, we just collect all hit positions,
        and use the last position as final hit position
        """
        hits: list[int] = []
        for i in range(num_blocks):
            if ends[i] > max_hit_position:
                break
            if all(row[i] == 1 for row in arr):
                if ends[i] % cache_transfer_granularity == 0:
                    hits.append(ends[i])
        return hits

    @staticmethod
    def find_all_continuous_hit_positions(
        arr, ends, num_blocks: int, max_hit_position: int, cache_transfer_granularity: int
    ) -> list[int]:
        hits: list[int] = []
        for i in range(num_blocks):
            if ends[i] > max_hit_position:
                break
            if all(row[i] == 1 for row in arr):
                if ends[i] % cache_transfer_granularity == 0:
                    hits.append(ends[i])
            else:
                break
        return hits

    def get_kv_events(self) -> list[BlockStored]:
        if self.enable_kv_events and self.kv_send_thread is not None:
            # collect store kv events form sending thread
            events = self.kv_send_thread.get_kv_events()
            return events
        return []

    def build_connector_worker_meta(self) -> AscendStoreKVConnectorWorkerMetadata | None:
        if self.shared_pool is not None:
            events = self.shared_pool.completed_events
            self.shared_pool.completed_events = {}
            return AscendStoreKVConnectorWorkerMetadata(events) if events else None
        if isinstance(self.kv_send_thread, KVCacheStoreSendingThread):
            if ce := self.kv_send_thread.get_completed_events():
                return AscendStoreKVConnectorWorkerMetadata(ce)
        return None


class KVPoolWorker(BaseKVPoolWorker):
    """Blockwise worker: cache layout, transfer threads, and TP shard I/O."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        use_layerwise: bool,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, use_layerwise, kv_cache_config)
        self._init_cache_layout()

    def set_external_slot_release_waiter(self, waiter: Callable[[int], None]) -> bool:
        return False

    def _init_cache_layout(self) -> None:
        physical_layers = {
            self._extract_physical_layer_index(layer_name)
            for group in self.kv_cache_config.kv_cache_groups
            for layer_name in group.layer_names
        }
        self._global_to_local_layer = {
            global_layer: local_layer for local_layer, global_layer in enumerate(sorted(physical_layers))
        }
        self.num_layers = max(self.num_layers, len(physical_layers))
        if self.num_kv_cache_groups > 1:
            for group_id, group in enumerate(self.kv_cache_config.kv_cache_groups):
                if group_id not in self.cacheable_group_ids:
                    continue
                local_layers = sorted(
                    {
                        self._global_to_local_layer[self._extract_physical_layer_index(name)]
                        for name in group.layer_names
                    }
                )
                for layer_index, local_layer in enumerate(local_layers):
                    self.physical_layer_to_group_layers.setdefault(local_layer, []).append((group_id, layer_index))

    def _start_kv_transfer_threads(self) -> None:
        if self._transfer_threads_started:
            return
        host_memory_group_ids: frozenset[int] = (
            self._transfer_layout.host_memory_group_ids if self._transfer_layout is not None else frozenset()
        )

        if self.can_put:
            self.kv_send_thread = KVCacheStoreSendingThread(
                self.m_store,
                self.token_database,
                self.grouped_block_size,
                self.tp_rank,
                self.tp_size,
                # KVPP owners hold different layers, not PCP replicas.
                0 if self.use_kvpp else self.pcp_rank,
                1 if self.use_kvpp else self.pcp_size,
                self.dcp_size,
                self.put_step,
                self.kv_role,
                group_uses_align_state=self.group_uses_align_state,
                enable_kv_event=self.enable_kv_events,
                num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
                worker=self if self.tp_mismatch else None,
                sharded_mamba_group_ids=self.sharded_mamba_group_ids,
                host_memory_group_ids=host_memory_group_ids,
            )
        if self.load_async:
            self.kv_recv_thread = KVCacheStoreRecvingThread(
                self.m_store,
                self.token_database,
                self.grouped_block_size,
                self.kvpp_rank if has_hisparse_cache_layout(self.kv_cache_config) else self.tp_rank,
                self.dcp_size,
                invalid_block_ids=self._invalid_block_ids,
                invalid_block_ids_lock=self._invalid_block_ids_lock,
                worker=self if self.tp_mismatch else None,
                record_operation=self._record_kv_connector_operation,
                host_memory_group_ids=host_memory_group_ids,
                evidence_buffer=self.evidence_buffer,
                # The evidence accounting facts, passed EXPLICITLY: the
                # thread receives a worker only on the tp_mismatch path,
                # which the evidence gate refuses, so it cannot read them
                # through the worker object (Phase-2 F-1).
                evidence_num_layers=self._evidence_num_layers,
                evidence_certification=self._evidence_certification,
            )
        try:
            for thread in (self.kv_send_thread, self.kv_recv_thread):
                if thread is not None:
                    thread.start()
                    thread.ready_event.wait()
                    thread.raise_if_failed()
        except BaseException:
            self._stop_transfer_threads()
            raise
        self._transfer_threads_started = True

    def start_load_kv(self, metadata: AscendConnectorMetadata):
        if self.shared_pool is not None:
            self.shared_pool.start_load(metadata)
            return
        self.current_layer = 0
        logger.debug("KV pool worker start_load_kv requests=%d", len(metadata.requests))
        if len(metadata.requests) == 0:
            return
        for request in metadata.requests:
            load_spec = request.load_spec
            if load_spec is None or not load_spec.can_load:  # load =0
                logger.debug(
                    "KV pool worker skip get req=%s reason=%s",
                    request.req_id,
                    "no_load_spec" if load_spec is None else f"can_load={load_spec.can_load}",
                )
                continue
            requested_group_ids = request.kv_cache_group_ids or [0]
            evidence = self._start_load_evidence(request)
            token_len = request.token_len_chunk
            if (load_spec.kvpool_cached_tokens % self.cache_transfer_granularity != 0) and (
                load_spec.kvpool_cached_tokens == token_len - 1
            ):
                token_len = load_spec.kvpool_cached_tokens + 1
            else:
                token_len = load_spec.kvpool_cached_tokens
            load_spec.token_len = token_len
            logger.debug(
                "KV pool worker prepare get req=%s token_len_chunk=%d get_token_len=%d "
                "vllm_cached=%d kvpool_cached=%d groups=%s load_async=%s",
                request.req_id,
                request.token_len_chunk,
                token_len,
                load_spec.vllm_cached_tokens,
                load_spec.kvpool_cached_tokens,
                requested_group_ids,
                self.load_async,
            )
            if self.load_async:
                self.kv_recv_thread.add_request(  # type: ignore[union-attr]
                    request,
                )
                continue

            if self.tp_mismatch:
                # TP mismatch is restricted to non-hybrid, single-group KV.
                group_block_size = self.grouped_block_size[0]
                mask_num = load_spec.vllm_cached_tokens // group_block_size * group_block_size
                loaded = self._load_kv_tp_mismatch(
                    request.block_hashes,
                    request.block_ids_by_group[0],
                    token_len,
                    mask_num,
                )
                if loaded is False:
                    self._record_failed_request(request)
                continue

            load_group_ids = self.token_database.project_group_ids(requested_group_ids)
            addr_list = []
            size_list = []
            key_list = []
            block_id_list: list[int] = []
            logical_id_list: list[int] = []
            load_masks = self.token_database.load_mask(request.block_hashes, token_len)
            tail_boundaries = dict(load_spec.tail_key_boundaries)
            for group_id in load_group_ids:
                if group_id >= len(request.block_ids_by_group):
                    continue
                block_ids = request.block_ids_by_group[group_id]
                group_block_size = self.grouped_block_size[group_id]
                mask_num = load_spec.vllm_cached_tokens // group_block_size * group_block_size

                def chunk_filter(start: int, group_id=group_id, load_masks=load_masks) -> bool:
                    return self.token_database.mask_allows_chunk(load_masks, group_id, start)

                for (
                    start,
                    end,
                    key,
                    _block_hash,
                    block_id,
                ) in self.token_database.process_token_key_strings_with_block_ids(
                    token_len,
                    request.block_hashes,
                    block_ids,
                    mask_num,
                    kv_cache_group_id=group_id,
                    chunk_filter=chunk_filter,
                    tail_key_boundary=tail_boundaries.get(group_id),
                ):
                    if evidence is not None and group_id == 0:
                        # Evidence counts single-group (block, layer) cells:
                        # one cell per expected block, layers folded. Use the
                        # physical id the iterator resolved (not block_ids[logical]:
                        # the iterator applies a block-table offset).
                        logical = start // group_block_size
                        evidence.note_expected_block(logical)
                        evidence.block_ids[logical] = block_id
                    addr, size, block_id = self.token_database.prepare_value(
                        start,
                        end,
                        block_ids,
                        kv_cache_group_id=group_id,
                        block_id=block_id,
                    )
                    key_list.append(key)
                    addr_list.append(addr)
                    size_list.append(size)
                    block_id_list.append(block_id)
                    logical_id_list.append(start // group_block_size)
                if evidence is not None and group_id == 0:
                    # The scheduler's expected set is the transfer promise, not
                    # only the keys the enumeration attempted: an unhashed or
                    # filtered tail is expected-but-failed, never silently
                    # dropped (never treat a missing key as proof).
                    evidence.note_promised_range(
                        load_spec.vllm_cached_tokens // group_block_size,
                        -(-load_spec.kvpool_cached_tokens // group_block_size),
                    )
            if not key_list:
                if evidence is not None:
                    # Nothing to load for this rank: a terminal but VACUOUS
                    # attempt (empty expected set). The scheduler's
                    # completeness gate refuses to count a vacuous
                    # attestation, so the delivery fails closed -- never a
                    # non-terminal entry left parked in the buffer.
                    evidence.finalize()
                continue
            key_list_c = _circular_shift(key_list, self.tp_rank % len(key_list))
            addr_list_c = _circular_shift(addr_list, self.tp_rank % len(addr_list))
            size_list_c = _circular_shift(size_list, self.tp_rank % len(size_list))
            block_id_list_c = _circular_shift(block_id_list, self.tp_rank % len(block_id_list))
            logical_id_list_c = _circular_shift(logical_id_list, self.tp_rank % len(logical_id_list))
            logger.debug(
                "KV pool worker calls backend get request=%s token_len=%d groups=%s keys=%d sample_keys=%s",
                request.req_id,
                token_len,
                load_group_ids,
                len(key_list_c),
                key_list_c[:3],
            )
            load_get_start = time.perf_counter()
            self._wait_for_block_zeroing_before_get()
            ret = self._sync_get_or_raise(request.req_id, key_list_c, addr_list_c, size_list_c)
            self._record_kv_connector_operation(
                "load_get",
                time.perf_counter() - load_get_start,
                len(key_list_c),
            )
            whole_batch_failed = self._record_load_get_outcome(
                request,
                evidence,
                block_id_list_c,
                ret,
                logical_ids=logical_id_list_c,
            )
            if evidence is not None:
                # The attempt reached its terminal state on every path above:
                # full success, per-block failures, or a whole-batch failure.
                # Exactly-once finalize; a later drain turns the accounting
                # into the report and the per-rank attestation.
                evidence.finalize()
                continue
            if whole_batch_failed:
                continue
            logger.debug(
                "KV pool worker backend get returned request=%s token_len=%d groups=%s keys=%d",
                request.req_id,
                token_len,
                load_group_ids,
                len(key_list_c),
            )

    def wait_for_save(self, connector_metadata: AscendConnectorMetadata) -> None:
        assert self.kv_send_thread is not None
        send_thread = self.kv_send_thread
        if not isinstance(send_thread, KVCacheStoreSendingThread):
            raise TypeError(
                f"Non-layerwise KV save requires KVCacheStoreSendingThread, but got {type(send_thread).__name__}"
            )
        requests = [request for request in connector_metadata.requests if request.can_save]
        if requests:
            current_event = torch.npu.Event()
            current_event.record()
            for request in requests:
                request.current_event = current_event
            self._previous_save_batch = send_thread.add_save_batch(requests)
            if send_thread.host_memory_group_ids:
                # Device block references do not reserve HiSparse's host mirror pages.
                send_thread.request_queue.join()
        send_thread.raise_if_failed()

    def drain_queued_saves(self, timeout: float = DRAIN_QUEUED_SAVES_TIMEOUT_S) -> None:
        """Wait until queued puts on this rank have left execute().

        Called once before peer disconnect. ``DRAIN_QUEUED_SAVES_POLL_INTERVAL_S``
        only rechecks the thread; ``timeout`` is the total deadline. A failed
        send thread that already acknowledged its queue is logged so sleep can
        still release memory. A dead thread that left items unacknowledged
        raises. A live thread still blocked in the SDK send at the deadline
        also raises, so disconnect is skipped and registrations stay intact.
        """
        send_thread = self.kv_send_thread
        if not isinstance(send_thread, KVCacheStoreSendingThread):
            return
        queue = send_thread.request_queue
        deadline = time.monotonic() + timeout
        with queue.all_tasks_done:
            while queue.unfinished_tasks:
                send_thread.raise_if_failed()
                if not send_thread.is_alive():
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                queue.all_tasks_done.wait(timeout=min(DRAIN_QUEUED_SAVES_POLL_INTERVAL_S, remaining))
        if queue.unfinished_tasks:
            if send_thread.is_alive():
                raise RuntimeError(
                    f"{send_thread.name} still blocked with {queue.unfinished_tasks} unfinished saves "
                    f"after {timeout:g}s; leaving memory registrations intact"
                )
            raise RuntimeError(f"{send_thread.name} exited with {queue.unfinished_tasks} unfinished saves")
        if send_thread._fatal_error is not None:
            logger.error(
                "KV send thread %s failed before disconnect: %s",
                send_thread.name,
                send_thread._fatal_error,
            )

    def _make_sub_key_str(self, base_key: str, effective_rank: int) -> str:
        """Rewrite ``@head_or_tp_rank:<local>`` in serialized ``base_key`` to ``<effective_rank>``.

        Under TP mismatch, both sides address the pool at the effective_tp_size
        namespace rather than the local TP rank.
        """
        return self._replace_key_field(base_key, "head_or_tp_rank", effective_rank)

    def _build_strided_addrs(self, block_id: int, token_count: int, sub_idx: int) -> tuple[list[int], list[int]]:
        """Build per-token (addr, size) pairs into local KV cache memory for one
        sub-key inside one block.

        KV cache layout: [num_block, block_size, num_kv_head_per_local_rank, head_dim].
        Heads of consecutive tokens are interleaved with token position, so a
        sub-slice of heads requires one transfer per token. Block stepping uses
        ``block_stride`` because the kernel may pad between blocks.
        """
        head_offset_bytes = sub_idx * self.sub_size_bytes
        addrs: list[int] = []
        sizes: list[int] = []
        # tp_mismatch is restricted to a single dense KV group -> group 0.
        group_addrs = self.group_kv_caches_base_addr[0]
        group_block_len = self.group_block_len[0]
        group_block_stride = self.group_block_stride[0]
        for base_addr, entry_block_len, entry_block_stride in zip(
            group_addrs, group_block_len, group_block_stride, strict=True
        ):
            entry_per_token_bytes = entry_block_len // self.block_size
            block_base = base_addr + block_id * entry_block_stride
            for t in range(token_count):
                addrs.append(block_base + t * entry_per_token_bytes + head_offset_bytes)
                sizes.append(self.sub_size_bytes)
        return addrs, sizes

    def _build_tp_mismatch_keys_and_addrs(
        self,
        block_hashes: list,
        block_ids: list[int],
        token_len: int,
        mask_num: int = 0,
        shard_rank: int | None = None,
        shard_size: int | None = None,
        save_start_token: int = 0,
    ) -> tuple[list[str], list[list[int]], list[list[int]], list[int]]:
        """Walk chunks x sub-keys; emit (keys, addrs, sizes, block_ids) for backend put/get.

        Each key represents one (chunk, sub_idx) pair. Its addrs/sizes cover all
        layer-entries x all tokens in the chunk, addressed at the head-slice
        owned by sub_idx within this rank's local cache.
        """
        all_keys: list[str] = []
        all_addrs: list[list[int]] = []
        all_sizes: list[list[int]] = []
        all_block_ids: list[int] = []
        for start, end, base_key, _block_hash, block_id in self.token_database.process_token_key_strings_with_block_ids(
            token_len,
            block_hashes,
            block_ids,
            mask_num=mask_num,
            shard_rank=shard_rank,
            shard_size=shard_size,
        ):
            if end <= save_start_token:
                continue
            token_count = end - start
            for sub_idx in range(self.num_sub_keys):
                effective_rank = self.tp_rank * self.num_sub_keys + sub_idx
                addrs, sizes = self._build_strided_addrs(block_id, token_count, sub_idx)
                all_keys.append(self._make_sub_key_str(base_key, effective_rank))
                all_addrs.append(addrs)
                all_sizes.append(sizes)
                all_block_ids.append(block_id)
        return all_keys, all_addrs, all_sizes, all_block_ids

    def _wait_for_block_zeroing_before_get(self) -> None:
        # A native GET can race with block zeroing on the prefill compute stream.
        # The async receiver runs on a different thread with a different current stream.
        if not self.load_async and self.kv_role in ("kv_producer", "kv_both"):
            torch.npu.current_stream().synchronize()

    def _load_kv_tp_mismatch(
        self,
        block_hashes: list,
        block_ids: list[int],
        token_len: int,
        mask_num: int,
    ) -> bool | None:
        keys, addrs, sizes, key_block_ids = self._build_tp_mismatch_keys_and_addrs(
            block_hashes, block_ids, token_len, mask_num
        )
        if not keys:
            return None
        offset = self.tp_rank % len(keys)
        keys_c = keys[offset:] + keys[:offset]
        addrs_c = addrs[offset:] + addrs[:offset]
        sizes_c = sizes[offset:] + sizes[:offset]
        block_ids_c = key_block_ids[offset:] + key_block_ids[:offset]
        logger.debug(
            "KV pool worker tp_mismatch get keys=%d sample_keys=%s",
            len(keys_c),
            keys_c[:3],
        )
        load_get_start = time.perf_counter()
        self._wait_for_block_zeroing_before_get()
        ret = self._sync_get_or_raise("<tp-mismatch load>", keys_c, addrs_c, sizes_c)
        self._record_kv_connector_operation(
            "load_get",
            time.perf_counter() - load_get_start,
            len(keys_c),
        )
        if self.backend_name == "memcache" and (ret is None or len(ret) != len(keys_c) or any(r != 0 for r in ret)):
            return False
        if ret is None or len(ret) != len(keys_c):
            if ret is not None:
                logger.error("KV GET count mismatch for tp-mismatch load: expected=%d actual=%d", len(keys_c), len(ret))
            missing_block_ids = record_failed_blocks(block_ids_c, [1] * len(block_ids_c))
            with self._invalid_block_ids_lock:
                self._invalid_block_ids.update(missing_block_ids)
        elif any(r != 0 for r in ret):
            missing_block_ids = record_failed_blocks(block_ids_c, ret)
            with self._invalid_block_ids_lock:
                self._invalid_block_ids.update(missing_block_ids)
        logger.debug(
            "KV pool worker tp_mismatch get returned keys=%d",
            len(keys_c),
        )
        return None

    def _store_kv_tp_mismatch(self, req_meta: ReqMeta) -> bool:
        send_thread = self.kv_send_thread
        if send_thread is None:
            logger.error("Cannot save TP-mismatch KV without a sending thread")
            return False
        assert isinstance(send_thread, KVCacheStoreSendingThread)
        req_id = req_meta.req_id
        if not send_thread.is_live_store_job(req_meta):
            return False
        token_len = req_meta.token_len_chunk
        block_ids = req_meta.block_ids_by_group[0]
        save_start_token = send_thread.get_saved_offset(req_id)
        # Shard ownership follows the sending thread's write mapping: DCP
        # group rotation for replicated KV, full write otherwise, so PCP
        # rotation must not suppress writes under DCP.
        shard_rank, shard_size = send_thread.block_write_sharding(0)
        keys, addrs, sizes, _ = self._build_tp_mismatch_keys_and_addrs(
            req_meta.block_hashes,
            block_ids,
            token_len,
            mask_num=0,
            shard_rank=shard_rank,
            shard_size=shard_size,
            save_start_token=save_start_token,
        )
        if not keys:
            return True
        logical_key_count = len(keys)
        partitions = getattr(self.token_database, "partitions", None)
        if self.kv_role == "kv_consumer" and partitions is not None and len(partitions) > 1:
            # TP-mismatch keys still represent logical Decode blocks here.
            # Expand them before lookup so a partial Prefill-PP write retries
            # only the missing physical partition rather than treating rank 0
            # as proof that the whole block exists.
            keys, addrs, sizes = send_thread._decode_adaptor_prefill_pp(
                keys,
                addrs,
                sizes,
            )
        if not keys or len(keys) % logical_key_count != 0:
            logger.error("Prefill-PP adaptor expanded %s TP keys to an invalid count %s", logical_key_count, len(keys))
            return False
        physical_keys_per_logical_key = len(keys) // logical_key_count
        physical_keys_per_block = self.num_sub_keys * physical_keys_per_logical_key
        exists_states = send_thread.check_keys_exist(keys, req_id=req_id)
        if exists_states is None:
            return False
        missing_indices = [i for i, exists in enumerate(exists_states) if not exists]
        if not missing_indices:
            return True
        missing_keys = [keys[i] for i in missing_indices]
        missing_addrs = [addrs[i] for i in missing_indices]
        missing_sizes = [sizes[i] for i in missing_indices]
        if req_meta.current_event is not None:
            req_meta.current_event.synchronize()
        logger.debug(
            "KV pool worker tp_mismatch put req=%s keys=%d sample_keys=%s",
            req_id,
            len(missing_keys),
            missing_keys[:3],
        )
        put_result = self.m_store.put(
            missing_keys, missing_addrs, missing_sizes, [req_meta.affinity_session_id] * len(missing_keys)
        )
        if isinstance(put_result, list):
            if len(put_result) != len(missing_keys):
                logger.error(
                    "KV store backend returned %s results for %s TP-mismatch keys", len(put_result), len(missing_keys)
                )
                return False
            put_failed = not all(put_result)
        else:
            put_failed = put_result is False

        if self.enable_kv_events:
            successful_missing_indices = (
                {physical_idx for physical_idx, succeeded in zip(missing_indices, put_result, strict=True) if succeeded}
                if isinstance(put_result, list)
                else (set() if put_failed else set(missing_indices))
            )
            completed_block_indices = {
                block_idx
                for block_idx in {index // physical_keys_per_block for index in missing_indices}
                if all(
                    exists_states[index] or index in successful_missing_indices
                    for index in range(
                        block_idx * physical_keys_per_block,
                        min((block_idx + 1) * physical_keys_per_block, len(keys)),
                    )
                )
            }
            stored_events: list[BlockStored] = []
            group_hashes = get_block_hashes(
                req_meta.block_hashes,
                self.block_size,
                self.token_database.hash_block_size,
            )
            # Match the block selection and ordering used to build PUT keys.
            # Without DCP, PCP ranks own disjoint blocks; with DCP shard
            # ownership follows the sending thread's write mapping (group
            # rotation for replicated KV, full write otherwise), matching PUT.
            shard_rank, shard_size = send_thread.block_write_sharding(0)
            store_chunks = self.token_database.process_token_key_strings_with_block_ids(
                token_len,
                req_meta.block_hashes,
                block_ids,
                mask_num=0,
                shard_rank=shard_rank,
                shard_size=shard_size,
            )
            for relative_idx, (start, end, _base_key, _hash, _block_id) in enumerate(
                chunk for chunk in store_chunks if chunk[1] > save_start_token
            ):
                if relative_idx not in completed_block_indices:
                    continue
                block_idx = start // self.block_size
                if block_idx >= len(group_hashes):
                    continue
                block_hash = maybe_convert_block_hash(group_hashes[block_idx])
                parent_hash = maybe_convert_block_hash(group_hashes[block_idx - 1]) if block_idx > 0 else None
                token_ids = send_thread.get_event_token_ids(req_meta, start, end)
                stored_events.append(
                    BlockStored(
                        block_hashes=[block_hash],
                        parent_block_hash=parent_hash,
                        token_ids=token_ids,
                        block_size=self.block_size,
                        lora_id=None,
                        medium="cpu",
                        lora_name=None,
                        group_idx=0,
                    )
                )
            if stored_events:
                send_thread.update_kv_event(stored_events)
        if put_failed:
            qualifier = "partially " if isinstance(put_result, list) else ""
            logger.error("KV store backend %sfailed to put TP-mismatch request %s", qualifier, req_id)
            return False
        return True

    def _build_lookup_keys(
        self,
        token_len: int,
        block_hashes: list[BlockHash],
        group_id: int,
    ) -> tuple[list[str], list[int], list[int]]:
        keys: list[str] = []
        starts: list[int] = []
        ends: list[int] = []
        for start, end, key_string, _ in self.token_database.process_token_key_strings(
            token_len, block_hashes, kv_cache_group_id=group_id
        ):
            keys.append(key_string)
            starts.append(start)
            ends.append(end)
        return keys, starts, ends

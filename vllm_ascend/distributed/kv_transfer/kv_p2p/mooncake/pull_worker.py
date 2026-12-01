# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Worker-side implementation entry point for Mooncake pull transfers."""

import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Any

import msgspec
import torch
import zmq
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorTransferResults
from vllm.logger import logger
from vllm.utils.network_utils import make_zmq_path
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SlidingWindowSpec,
)

from vllm_ascend.ascend_config import is_kimi_c8_config
from vllm_ascend.core.kv_cache_interface import (
    AscendGQADraftFullAttentionSpec,
    AscendGQADraftSlidingWindowSpec,
    AscendSFAIndexerCacheSpec,
    get_kv_cache_dcp_size,
    is_circular_kv_cache_spec,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import (
    MooncakeBaseConnectorWorker,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import (
    POOL_LAYOUT_MISMATCH,
    POOL_LOCAL_IDS_V1,
    MooncakeConnectorMetadata,
    MooncakePPTransferMetadata,
    MooncakeTransferMetadata,
    MooncakeTransferMetadataGroups,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils import (
    SizedDict,
    ensure_zmq_recv,
    ensure_zmq_send,
    group_concurrent_contiguous,
    uses_kimi_k31_paired_handoff,
    zmq_ctx,
)


class MooncakePullRecvingThread(threading.Thread):
    """D-side execution thread for Mooncake pull requests.

    The queue/result lifecycle is intentionally implemented separately from
    the transfer algorithm. Metadata lookup, block mapping, and Mooncake READ
    submission belong in _handle_requests.
    """

    def __init__(
        self,
        engine: Any,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        kv_cache_specs: list[KVCacheSpec],
        layer_name_to_group_index: dict[str, int],
        layer_name_to_spec_index: dict[str, int],
        local_metadata: MooncakeTransferMetadata,
        tp_rank: int,
        tp_size: int,
        pp_rank: int,
        pp_size: int,
        dp_rank: int,
        dp_size: int,
        pcp_rank: int,
        pcp_size: int,
        dcp_rank: int,
        dcp_size: int,
        device: Any,
        ready_event: threading.Event,
    ) -> None:
        super().__init__(daemon=True, name="MooncakePullRecvingThread")
        self.engine = engine
        self.vllm_config = vllm_config
        self._kimi_c8_enabled = is_kimi_c8_config(vllm_config)
        self._kimi_k31_paired_handoff = uses_kimi_k31_paired_handoff(vllm_config)
        self.model_config = vllm_config.model_config
        self.kv_cache_config = kv_cache_config
        self.kv_cache_specs = kv_cache_specs
        self.layer_name_to_group_index = layer_name_to_group_index
        self.layer_name_to_spec_index = layer_name_to_spec_index
        self.local_metadata = local_metadata

        self.block_size = local_metadata.block_size
        self.layer_names = local_metadata.layer_names
        self.layer_block_sizes = local_metadata.layer_block_sizes
        self.group_indices = local_metadata.group_indices
        self.spec_indices = [layer_name_to_spec_index[layer_name] for layer_name in self.layer_names]
        self.kv_caches_base_addr = local_metadata.kv_caches_base_addr
        self.block_strides = local_metadata.block_strides
        self.block_lens = local_metadata.block_lens
        self.block_shapes = local_metadata.block_shapes
        self.block_size_scales = local_metadata.block_size_scales

        self.use_mla = self.model_config.is_deepseek_mla
        hf_text_config = self.model_config.hf_text_config
        self.num_key_value_heads = getattr(hf_text_config, "num_key_value_heads", 0)
        speculative_config = vllm_config.speculative_config
        self.num_speculative_tokens = speculative_config.num_speculative_tokens if speculative_config is not None else 0

        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.pp_rank = pp_rank
        self.pp_size = pp_size
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.pcp_rank = pcp_rank
        self.pcp_size = pcp_size
        self.dcp_rank = dcp_rank
        self.dcp_size = dcp_size
        self.device = device
        self.ready_event = ready_event
        self.executor = ThreadPoolExecutor(
            max_workers=32,
            initializer=torch.npu.set_device,
            initargs=(self.device,),
        )
        self.can_report_invalid_block_ids = len(kv_cache_config.kv_cache_groups) == 1
        self.encoder = msgspec.msgpack.Encoder()
        self.decoder = msgspec.msgpack.Decoder(MooncakeTransferMetadataGroups)
        self.remote_metadata: SizedDict[str, MooncakeTransferMetadataGroups] = SizedDict()
        # Candidate producer TP ranks cached independently for each engine:
        # engine_id -> remote_pp_rank -> (local_layer_index, remote_layer_index)
        # -> candidate_groups. Each outer candidate group represents one
        # remote head/TP piece required by this local worker. With remote DCP=1,
        # ranks inside a group are interchangeable replicas and one is selected;
        # with remote DCP>1, they are the DCP shards that jointly provide it.
        self.remote_tp_rank_groups: SizedDict[str, dict[int, dict[tuple[int, int], list[list[int]]]]] = SizedDict()
        # engine_id -> remote_pp_rank
        # -> [(local_layer_index, remote_layer_index), ...]
        self.remote_layer_index_pairs: SizedDict[str, dict[int, list[tuple[int, int]]]] = SizedDict()
        self.request_queue: queue.Queue[tuple[str, dict[str, ReqMeta]]] = queue.Queue()
        self.finished_requests: queue.SimpleQueue[tuple[str, bool]] = queue.SimpleQueue()
        self.invalid_block_ids: set[int] = set()
        self.invalid_block_ids_lock = threading.Lock()
        assert self.local_metadata is not None

    def add_requests(
        self,
        remote_engine_id: str,
        requests: dict[str, ReqMeta],
    ) -> None:
        """Queue requests for one remote engine."""
        if requests:
            self.request_queue.put((remote_engine_id, requests))

    def get_and_clear_finished_requests(self) -> KVConnectorTransferResults:
        """Drain completion and failure together for each finished request."""
        results = KVConnectorTransferResults()
        while True:
            try:
                request_id, failed = self.finished_requests.get_nowait()
            except queue.Empty:
                return results
            results.finished_recving.add(request_id)
            if failed:
                results.failed_recving.add(request_id)

    def get_and_clear_invalid_block_ids(self) -> set[int]:
        """Drain local block IDs affected by failed pull attempts."""
        with self.invalid_block_ids_lock:
            invalid_block_ids = self.invalid_block_ids
            self.invalid_block_ids = set()
        return invalid_block_ids

    def run(self) -> None:
        """Consume queued requests and invoke the transfer implementation."""
        torch.npu.set_device(self.device)
        self.ready_event.set()
        while True:
            remote_engine_id, requests = self.request_queue.get()
            failed_request_ids: set[str] = set()
            request_endpoints = {(request.remote_host, request.remote_port) for request in requests.values()}
            try:
                remote_host, remote_port = self._get_remote_endpoint(request_endpoints)
                failed_request_ids = self._handle_requests(
                    remote_engine_id,
                    remote_host,
                    remote_port,
                    requests,
                )
                for request_id in failed_request_ids:
                    self._mark_request_failed(requests[request_id])
            except Exception as exc:
                failed_request_ids = set(requests)
                if self.can_report_invalid_block_ids:
                    for request_metadata in requests.values():
                        self._mark_request_failed(request_metadata)
                logger.exception(
                    "Mooncake pull failed for remote engine %s at %s, marking batch requests failed: %s; error=%s",
                    remote_engine_id,
                    sorted(request_endpoints),
                    sorted(failed_request_ids),
                    exc,
                )
            finally:
                for request_id in requests:
                    self.finished_requests.put((request_id, request_id in failed_request_ids))
                self.request_queue.task_done()

    def _mark_request_failed(self, request_metadata: ReqMeta) -> None:
        if not self.can_report_invalid_block_ids:
            return
        with self.invalid_block_ids_lock:
            for group_block_ids in request_metadata.local_block_ids:
                self.invalid_block_ids.update(group_block_ids)

    @staticmethod
    def _get_remote_endpoint(
        endpoints: set[tuple[str, int]],
    ) -> tuple[str, int]:
        if len(endpoints) != 1:
            raise ValueError(
                f"Requests for one remote engine must share one scheduler endpoint, got {sorted(endpoints)}"
            )
        return next(iter(endpoints))

    def _build_remote_transfer_layout(
        self,
        remote_metadata: MooncakeTransferMetadataGroups,
    ) -> tuple[
        dict[int, dict[tuple[int, int], list[list[int]]]],
        dict[int, list[tuple[int, int]]],
    ]:
        """Build per-PP layer matches and producer PCP/TP candidates.

        Candidate ranks are TP-major/PCP-minor flattened worker ranks. Groups
        use the same layout as ``remote_tp_rank_groups``:
        one outer entry per required remote head/TP piece and one inner list of
        replica candidates (DCP=1) or participating DCP shards (DCP>1).
        """
        if remote_metadata.use_kv_pp and remote_metadata.dcp_size != 1:
            raise ValueError("Mooncake producer cannot enable KV parallel and DCP together")
        groups_by_pp_rank: dict[int, dict[tuple[int, int], list[list[int]]]] = {}
        layer_pairs_by_pp_rank: dict[int, list[tuple[int, int]]] = {}
        matched_local_layer_indices: set[int] = set()
        # local_spec_index -> topology-derived candidate groups before the
        # per-layer KVPP owner filter. Layers sharing one spec reuse this value.
        raw_tp_rank_groups_by_spec: dict[int, list[list[int]]] = {}

        for remote_pp_rank, pp_metadata in sorted(remote_metadata.metadata_by_pp_rank.items()):
            layer_index_pairs: list[tuple[int, int]] = []
            groups_by_layer_pair: dict[tuple[int, int], list[list[int]]] = {}
            remote_layer_index_by_name = {
                layer_name: layer_index for layer_index, layer_name in enumerate(pp_metadata.layer_names)
            }
            # remote_layer_index -> TP-major/PCP-minor flattened worker ranks
            # that physically own this layer.
            owner_worker_ranks_by_layer_index: list[set[int]] = [set() for _ in pp_metadata.layer_names]
            if remote_metadata.use_kv_pp:
                for remote_pcp_rank, pcp_metadata in pp_metadata.metadata_by_pcp_rank.items():
                    for remote_tp_rank, tp_metadata in pcp_metadata.metadata_by_tp_rank.items():
                        worker_rank = remote_tp_rank * remote_metadata.pcp_size + remote_pcp_rank
                        for owned_remote_layer_index in tp_metadata.layer_indices:
                            owner_worker_ranks_by_layer_index[owned_remote_layer_index].add(worker_rank)

            for local_layer_index, layer_name in enumerate(self.layer_names):
                remote_layer_index = remote_layer_index_by_name.get(layer_name)
                if remote_layer_index is None:
                    continue

                local_layout = self.local_metadata.block_pool_ids
                remote_layout = pp_metadata.block_pool_ids
                if local_layout or remote_layout:
                    if (
                        not local_layout
                        or not remote_layout
                        or local_layout[self.group_indices[local_layer_index]]
                        != remote_layout[pp_metadata.group_indices[remote_layer_index]]
                    ):
                        raise ValueError(f"Mooncake P/D block pool layout mismatch for layer {layer_name!r}")

                local_geometry = self.local_metadata.kimi_k31_bf16_geometry
                remote_geometry = pp_metadata.kimi_k31_bf16_geometry
                if local_geometry or remote_geometry:
                    if (
                        len(local_geometry) != len(self.layer_names)
                        or len(remote_geometry) != len(pp_metadata.layer_names)
                        or local_geometry[local_layer_index] != remote_geometry[remote_layer_index]
                    ):
                        raise ValueError(
                            f"Mooncake P/D Kimi K3.1 BF16 cache geometry mismatch for layer {layer_name!r}"
                        )

                layer_pair = (local_layer_index, remote_layer_index)
                layer_index_pairs.append(layer_pair)
                matched_local_layer_indices.add(local_layer_index)
                local_spec_index = self.spec_indices[local_layer_index]
                if isinstance(self.kv_cache_specs[local_spec_index], AscendGQADraftSlidingWindowSpec):
                    local_page = self.layer_block_sizes[local_layer_index]
                    remote_page = pp_metadata.layer_block_sizes[remote_layer_index]
                    if local_page != remote_page:
                        raise ValueError(
                            f"Mooncake Kimi DSpark sliding-window manager page mismatch for {layer_name!r}: "
                            f"producer={remote_page}, consumer={local_page}. Configure the same draft page on P and D."
                        )
                raw_tp_rank_groups = raw_tp_rank_groups_by_spec.get(local_spec_index)
                if raw_tp_rank_groups is None:
                    raw_tp_rank_groups = self._get_layer_remote_tp_rank_groups(
                        local_layer_index,
                        remote_layer_index,
                        self.kv_cache_specs[local_spec_index],
                        pp_metadata,
                        remote_metadata.pcp_size,
                        remote_metadata.tp_size,
                        remote_metadata.dcp_size,
                    )
                    raw_tp_rank_groups_by_spec[local_spec_index] = raw_tp_rank_groups

                remote_tp_rank_groups = raw_tp_rank_groups
                if remote_metadata.use_kv_pp:
                    owner_worker_ranks = owner_worker_ranks_by_layer_index[remote_layer_index]
                    remote_tp_rank_groups = [
                        [worker_rank for worker_rank in group if worker_rank in owner_worker_ranks]
                        for group in remote_tp_rank_groups
                    ]
                    if any(not group for group in remote_tp_rank_groups):
                        raise ValueError(
                            "Mooncake KV parallel metadata has no producer PCP/TP worker owning "
                            f"layer {layer_name!r} for every required TP group on PP rank {remote_pp_rank}"
                        )
                groups_by_layer_pair[layer_pair] = remote_tp_rank_groups

            layer_pairs_by_pp_rank[remote_pp_rank] = layer_index_pairs
            groups_by_pp_rank[remote_pp_rank] = groups_by_layer_pair

        missing_local_layer_indices = set(range(len(self.layer_names))) - matched_local_layer_indices
        if missing_local_layer_indices:
            missing_local_layers = [
                self.layer_names[layer_index] for layer_index in sorted(missing_local_layer_indices)
            ]
            raise ValueError(
                f"Mooncake producer metadata is missing layers required by this worker: {missing_local_layers}"
            )
        return groups_by_pp_rank, layer_pairs_by_pp_rank

    def _get_layer_remote_tp_rank_groups(
        self,
        local_layer_index: int,
        remote_layer_index: int,
        spec: KVCacheSpec,
        remote_metadata: MooncakePPTransferMetadata,
        remote_pcp_size: int,
        remote_tp_size: int,
        remote_dcp_size: int,
    ) -> list[list[int]]:
        """Infer one matched layer's TP strategy and remote rank groups."""
        if isinstance(spec, MambaSpec):
            if getattr(spec, "tp_replicated", False):
                # PLE keeps the complete state on every PCP/TP worker.
                return [list(range(remote_pcp_size * remote_tp_size))]
            return self._get_mamba_remote_tp_rank_groups(
                remote_pcp_size,
                remote_tp_size,
            )

        fixed_total_num_kv_heads = None
        if is_circular_kv_cache_spec(spec):
            # Every rank owns a complete request-lifetime ring page. Treat
            # PCP/TP/DCP ranks as replicas rather than sequence/head shards.
            local_dcp_size = remote_dcp_size = 1
            local_num_kv_heads = remote_num_kv_heads = 1
            fixed_total_num_kv_heads = 1
        elif isinstance(spec, AscendSFAIndexerCacheSpec) and (
            spec.sfa_dcp_replicated_indexer_size > 1
            or remote_metadata.indexer_replication_sizes[remote_layer_index] > 1
        ):
            # A replicated SFA indexer stores the complete sequence on every
            # DCP rank, so keep the original effective-DCP1 path.
            local_num_kv_heads = remote_num_kv_heads = 1
            local_dcp_size = remote_dcp_size = 1
            fixed_total_num_kv_heads = 1
        elif isinstance(spec, SlidingWindowMLASpec):
            local_dcp_size = remote_dcp_size = 1
            local_num_kv_heads = remote_num_kv_heads = 1
            fixed_total_num_kv_heads = 1
        elif isinstance(spec, MLAAttentionSpec):
            local_dcp_size = self.dcp_size
            local_num_kv_heads = remote_num_kv_heads = 1
            fixed_total_num_kv_heads = 1
        # Registration publishes HND-shaped metadata, including byte-equivalent
        # single-head NHD. Multi-head FA/SWA still requires physical HND.
        elif isinstance(spec, SlidingWindowSpec):
            local_dcp_size = remote_dcp_size = 1
            local_num_kv_heads = self.block_shapes[local_layer_index][0][0]
            remote_num_kv_heads = remote_metadata.block_shapes[remote_layer_index][0][0]
        elif isinstance(spec, FullAttentionSpec):
            local_num_kv_heads = self.block_shapes[local_layer_index][0][0]
            remote_num_kv_heads = remote_metadata.block_shapes[remote_layer_index][0][0]
            local_dcp_size, remote_dcp_size = self._get_full_attention_dcp_sizes(
                spec, local_layer_index, remote_layer_index, remote_metadata, remote_pcp_size, remote_dcp_size
            )
        else:
            raise NotImplementedError(f"Mooncake pull has no TP grouping rule for KV cache spec {type(spec).__name__}")

        total_num_kv_heads = self._infer_total_num_kv_heads(
            local_num_kv_heads=local_num_kv_heads,
            remote_num_kv_heads=remote_num_kv_heads,
            local_pcp_size=self.pcp_size,
            remote_pcp_size=remote_pcp_size,
            remote_tp_size=remote_tp_size,
            local_dcp_size=local_dcp_size,
            remote_dcp_size=remote_dcp_size,
            fixed_total_num_kv_heads=fixed_total_num_kv_heads,
        )
        return self._get_attention_remote_tp_rank_groups(
            remote_tp_size=remote_tp_size,
            remote_pcp_size=remote_pcp_size,
            local_dcp_size=local_dcp_size,
            remote_dcp_size=remote_dcp_size,
            total_num_kv_heads=total_num_kv_heads,
        )

    def _get_full_attention_dcp_sizes(
        self,
        spec: KVCacheSpec,
        local_layer_index: int,
        remote_layer_index: int,
        remote_metadata: MooncakePPTransferMetadata,
        remote_pcp_size: int,
        remote_dcp_size: int,
    ) -> tuple[int, int]:
        """Use TP head shards for multi-head FA when PCP is disabled."""
        local_size = get_kv_cache_dcp_size(spec, self.dcp_size)
        remote_size = get_kv_cache_dcp_size(spec, remote_dcp_size)
        if isinstance(spec, MLAAttentionSpec):
            return local_size, remote_size
        local_heads = self.block_shapes[local_layer_index][0][0]
        remote_heads = remote_metadata.block_shapes[remote_layer_index][0][0]
        local_size = 1 if self.pcp_size == 1 and local_heads > 1 else local_size
        remote_size = 1 if remote_pcp_size == 1 and remote_heads > 1 else remote_size
        return local_size, remote_size

    def _get_mamba_remote_tp_rank_groups(
        self,
        remote_pcp_size: int,
        remote_tp_size: int,
    ) -> list[list[int]]:
        """Each Mamba PCP/TP worker owns a required head shard, not a replica."""
        local_rank = self.tp_rank * self.pcp_size + self.pcp_rank
        local_size = self.pcp_size * self.tp_size
        remote_size = remote_pcp_size * remote_tp_size
        larger_size, smaller_size = max(local_size, remote_size), min(local_size, remote_size)
        if smaller_size <= 0 or larger_size % smaller_size:
            raise ValueError(
                "Mooncake Mamba head shard sizes must have an integer ratio, "
                f"got local={local_size}, remote={remote_size}"
            )
        ratio = larger_size // smaller_size
        if remote_size >= local_size:
            remote_ranks = range(local_rank * ratio, (local_rank + 1) * ratio)
        else:
            remote_ranks = range(local_rank // ratio, local_rank // ratio + 1)
        # Head shards follow transfer worker IDs: TP-major, PCP-minor.
        return [[rank] for rank in remote_ranks]

    def _infer_total_num_kv_heads(
        self,
        local_num_kv_heads: int,
        remote_num_kv_heads: int | None,
        local_pcp_size: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        local_dcp_size: int,
        remote_dcp_size: int,
        fixed_total_num_kv_heads: int | None,
    ) -> int:
        """Infer and validate the total KV heads for one transfer spec."""
        if fixed_total_num_kv_heads is not None:
            return fixed_total_num_kv_heads
        if remote_num_kv_heads is None:
            raise ValueError("Remote KV head count is required when it cannot be inferred from the cache spec")
        assert max(self.tp_size, remote_tp_size) % min(self.tp_size, remote_tp_size) == 0
        assert max(local_num_kv_heads, remote_num_kv_heads) % min(local_num_kv_heads, remote_num_kv_heads) == 0
        local_dcp_tp_size = 1 if local_dcp_size == 1 else local_dcp_size // local_pcp_size
        remote_dcp_tp_size = 1 if remote_dcp_size == 1 else remote_dcp_size // remote_pcp_size
        local_head_tp_size = self.tp_size // local_dcp_tp_size
        remote_head_tp_size = remote_tp_size // remote_dcp_tp_size
        inferred_total_heads: set[int] = set()
        if local_num_kv_heads > 1:
            inferred_total_heads.add(local_num_kv_heads * self.tp_size)
        if remote_num_kv_heads > 1:
            inferred_total_heads.add(remote_num_kv_heads * remote_tp_size)
        if local_dcp_tp_size > 1:
            inferred_total_heads.add(local_head_tp_size)
        if remote_dcp_tp_size > 1:
            inferred_total_heads.add(remote_head_tp_size)

        if not inferred_total_heads:
            inferred_total_heads.add(min(local_head_tp_size, remote_head_tp_size))
        if len(inferred_total_heads) != 1:
            raise ValueError(f"Mooncake inferred inconsistent total KV head counts: {sorted(inferred_total_heads)}")

        return inferred_total_heads.pop()

    def _get_attention_remote_tp_rank_groups(
        self,
        remote_tp_size: int,
        remote_pcp_size: int,
        local_dcp_size: int,
        remote_dcp_size: int,
        total_num_kv_heads: int,
    ) -> list[list[int]]:
        """Build remote TP groups from an already inferred head topology.

        Each result entry covers one intersection between this local rank's
        head interval and a remote head shard. Its rank list contains either
        interchangeable replicas or all DCP ranks for that remote head shard.
        """
        local_dcp_tp_size = 1 if local_dcp_size == 1 else local_dcp_size // self.pcp_size
        remote_dcp_tp_size = 1 if remote_dcp_size == 1 else remote_dcp_size // remote_pcp_size
        local_head_tp_size = self.tp_size // local_dcp_tp_size
        remote_head_tp_size = remote_tp_size // remote_dcp_tp_size
        local_head_tp_rank = self.tp_rank // local_dcp_tp_size
        local_head_interval = self._get_head_interval(local_head_tp_rank, local_head_tp_size, total_num_kv_heads)

        ranks_by_head_piece: dict[tuple[int, int], list[int]] = {}
        num_remote_dcp_groups = remote_pcp_size * remote_tp_size // remote_dcp_size
        for remote_dcp_group_rank in range(num_remote_dcp_groups):
            remote_rank_start = remote_dcp_group_rank * remote_dcp_size
            remote_tp_rank = remote_rank_start // remote_pcp_size
            remote_head_tp_rank = remote_tp_rank // remote_dcp_tp_size
            remote_head_interval = self._get_head_interval(remote_head_tp_rank, remote_head_tp_size, total_num_kv_heads)
            head_start = max(local_head_interval[0], remote_head_interval[0])
            head_end = min(local_head_interval[1], remote_head_interval[1])
            if head_start >= head_end:
                continue
            ranks_by_head_piece.setdefault((head_start, head_end), []).extend(
                range(remote_rank_start, remote_rank_start + remote_dcp_size)
            )

        if not ranks_by_head_piece:
            raise ValueError(
                "MooncakeConnector found no remote TP group for local rank "
                f"{self.pcp_rank}/{self.tp_rank}, local_pcp/tp={self.pcp_size}/{self.tp_size}, "
                f"remote_pcp/tp={remote_pcp_size}/{remote_tp_size}, "
                f"total_heads={total_num_kv_heads}, local_dcp={local_dcp_size}, remote_dcp={remote_dcp_size}"
            )
        return [ranks for _, ranks in sorted(ranks_by_head_piece.items())]

    @staticmethod
    def _get_head_interval(
        tp_rank: int,
        tp_size: int,
        total_num_kv_heads: int,
    ) -> tuple[int, int]:
        if total_num_kv_heads >= tp_size:
            heads_per_rank = total_num_kv_heads // tp_size
            start = tp_rank * heads_per_rank
            return start, start + heads_per_rank

        replication_size = tp_size // total_num_kv_heads
        head_index = tp_rank // replication_size
        return head_index, head_index + 1

    def _handle_requests(
        self,
        remote_engine_id: str,
        remote_host: str,
        remote_port: int,
        requests: dict[str, ReqMeta],
    ) -> set[str]:
        """Build and execute transfer buckets for one producer engine."""
        remote_metadata = self._get_remote_metadata(remote_engine_id, remote_host, remote_port)
        tp_rank_groups_by_pp_rank = self.remote_tp_rank_groups[remote_engine_id]
        layer_pairs_by_pp_rank = self.remote_layer_index_pairs[remote_engine_id]
        # Cache block mappings for this producer-engine batch:
        # request_id -> (local_spec_index, normalized_remote_tp_rank_groups) ->
        # [(selected_remote_tp_rank, local_kernel_block_ids,
        #   remote_kernel_block_ids), ...].
        # Layers with the same spec and candidate topology share their block
        # mapping across PP ranks. Candidate groups are part of the key because
        # KVPP layers using the same spec can have different owner TP ranks.
        transfer_block_ids_by_spec: dict[
            str,
            dict[
                tuple[Any, ...],
                list[tuple[int, list[int], list[int]]],
            ],
        ] = {}
        # future -> (remote_pp_rank, remote_pcp_rank, remote_tp_rank,
        # affected_request_ids). A failed replica/TP task marks only the
        # requests represented in that bucket.
        future_to_task: dict[Future[None], tuple[int, int, int, set[str]]] = {}
        submission_error: Exception | None = None
        try:
            for remote_pp_rank, layer_pairs in layer_pairs_by_pp_rank.items():
                pp_metadata = remote_metadata.metadata_by_pp_rank[remote_pp_rank]
                transfer_block_buckets, request_ids_by_remote_rank = self._build_transfer_block_buckets(
                    pp_metadata,
                    layer_pairs,
                    tp_rank_groups_by_pp_rank[remote_pp_rank],
                    remote_metadata.pcp_size,
                    remote_metadata.dcp_size,
                    requests,
                    transfer_block_ids_by_spec,
                )
                for (remote_pcp_rank, remote_tp_rank), transfer_entries_by_spec in transfer_block_buckets.items():
                    future = self.executor.submit(
                        self._execute_tp_transfer_bucket,
                        remote_pp_rank,
                        remote_pcp_rank,
                        remote_tp_rank,
                        remote_metadata.pcp_size,
                        remote_metadata.tp_size,
                        remote_metadata.dcp_size,
                        pp_metadata,
                        transfer_entries_by_spec,
                    )
                    future_to_task[future] = (
                        remote_pp_rank,
                        remote_pcp_rank,
                        remote_tp_rank,
                        request_ids_by_remote_rank[(remote_pcp_rank, remote_tp_rank)],
                    )
        except Exception as exc:
            submission_error = exc

        failed_request_ids: set[str] = set()
        for future in as_completed(future_to_task):
            remote_pp_rank, remote_pcp_rank, remote_tp_rank, request_ids = future_to_task[future]
            try:
                future.result()
            except Exception:
                logger.exception(
                    "Mooncake transfer task failed for remote PP rank %s, PCP rank %s, TP rank %s, requests=%s",
                    remote_pp_rank,
                    remote_pcp_rank,
                    remote_tp_rank,
                    sorted(request_ids),
                )
                failed_request_ids.update(request_ids)

        if submission_error is not None:
            raise submission_error
        return failed_request_ids

    def _build_transfer_block_buckets(
        self,
        remote_metadata: MooncakePPTransferMetadata,
        layer_pairs: list[tuple[int, int]],
        tp_rank_groups_by_layer: dict[tuple[int, int], list[list[int]]],
        remote_pcp_size: int,
        remote_dcp_size: int,
        requests: dict[str, ReqMeta],
        transfer_block_ids_by_spec: dict[
            str,
            dict[
                tuple[Any, ...],
                list[tuple[int, list[int], list[int]]],
            ],
        ],
    ) -> tuple[
        dict[tuple[int, int], dict[int, dict[tuple[int, int], list[tuple[str, list[int], list[int]]]]]],
        dict[tuple[int, int], set[str]],
    ]:
        """Bucket one PP rank's requests by PCP replica, TP, spec, and layer."""
        # (remote_pcp_rank, remote_tp_rank) -> local_spec_index ->
        # (local_layer_index, remote_layer_index) ->
        # [(request_id, local_kernel_block_ids, remote_kernel_block_ids), ...]
        transfer_block_buckets: dict[
            tuple[int, int],
            dict[
                int,
                dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
            ],
        ] = {}
        # (remote_pcp_rank, remote_tp_rank) -> requests with at least one
        # transfer entry in the bucket.
        request_ids_by_remote_rank: dict[tuple[int, int], set[str]] = {}
        for selection_index, (request_id, request_metadata) in enumerate(requests.items()):
            transfer_end = None
            if getattr(self, "_kimi_k31_paired_handoff", False):
                transfer_end = request_metadata.num_computed_tokens + request_metadata.num_external_tokens
            if remote_metadata.num_blocks_per_group:
                for ids_by_group, counts in (
                    (request_metadata.remote_block_ids, remote_metadata.num_blocks_per_group),
                    (request_metadata.local_block_ids, self.local_metadata.num_blocks_per_group),
                    (request_metadata.local_full_block_ids, self.local_metadata.num_blocks_per_group),
                ):
                    for ids, capacity in zip(ids_by_group, counts, strict=True):
                        if ids and (min(ids) < 0 or max(ids) >= capacity):
                            raise ValueError(f"Mooncake block ID outside its pool for request {request_id!r}")
            request_block_ids_by_spec = transfer_block_ids_by_spec.setdefault(request_id, {})
            for local_layer_index, remote_layer_index in layer_pairs:
                spec_index = self.spec_indices[local_layer_index]
                spec = self.kv_cache_specs[spec_index]
                layer_transfer_end = transfer_end
                if getattr(self, "_kimi_c8_enabled", False) and isinstance(
                    spec, (AscendGQADraftFullAttentionSpec, AscendGQADraftSlidingWindowSpec)
                ):
                    layer_transfer_end = request_metadata.num_computed_tokens + request_metadata.num_external_tokens
                layer_pair = (local_layer_index, remote_layer_index)
                remote_tp_rank_groups = tp_rank_groups_by_layer[layer_pair]
                if isinstance(spec, FullAttentionSpec):
                    local_dcp_size, layer_remote_dcp_size = self._get_full_attention_dcp_sizes(
                        spec, local_layer_index, remote_layer_index, remote_metadata, remote_pcp_size, remote_dcp_size
                    )
                else:
                    local_dcp_size, layer_remote_dcp_size = self.dcp_size, remote_dcp_size
                group_index = self.group_indices[local_layer_index]
                cache_key = (
                    spec_index,
                    group_index,
                    tuple(tuple(group) for group in remote_tp_rank_groups),
                    remote_metadata.group_indices[remote_layer_index],
                    # Request mappings can span PP ranks with different layouts.
                    (
                        local_dcp_size,
                        layer_remote_dcp_size,
                        remote_metadata.layer_block_sizes[remote_layer_index],
                        remote_metadata.block_size_scales[remote_layer_index][0],
                        remote_metadata.cp_kv_cache_interleave_size,
                        remote_metadata.indexer_replication_sizes[remote_layer_index],
                    ),
                )
                transfer_block_ids = request_block_ids_by_spec.get(cache_key)
                if transfer_block_ids is None:
                    if not isinstance(spec, MambaSpec):
                        local_kernel_block_size = (
                            self.layer_block_sizes[local_layer_index] // self.block_size_scales[local_layer_index][0]
                        )
                        remote_kernel_block_size = (
                            remote_metadata.layer_block_sizes[remote_layer_index]
                            // remote_metadata.block_size_scales[remote_layer_index][0]
                        )
                        if getattr(spec, "static_fp8_pa_nz", False):
                            # Physical scale includes page padding, not tokens.
                            local_kernel_block_size = remote_kernel_block_size = 128
                        if local_kernel_block_size != remote_kernel_block_size:
                            raise ValueError(
                                "Mooncake requires equal P/D kernel block sizes, "
                                f"got local={local_kernel_block_size}, remote={remote_kernel_block_size}"
                            )
                    transfer_block_ids = self._compute_group_block_ids(
                        request_id,
                        remote_tp_rank_groups,
                        layer_remote_dcp_size,
                        spec_index,
                        self.layer_block_sizes[local_layer_index],
                        remote_metadata.layer_block_sizes[remote_layer_index],
                        request_metadata.local_block_ids[group_index],
                        request_metadata.local_full_block_ids[group_index],
                        request_metadata.remote_block_ids[remote_metadata.group_indices[remote_layer_index]],
                        request_metadata.local_num_prompt_tokens,
                        request_metadata.remote_num_prompt_tokens,
                        request_metadata.num_computed_tokens,
                        self.block_size_scales[local_layer_index][0],
                        remote_metadata.block_size_scales[remote_layer_index][0],
                        spec,
                        selection_index,
                        remote_metadata.cp_kv_cache_interleave_size,
                        local_dcp_size,
                        remote_metadata.indexer_replication_sizes[remote_layer_index],
                        transfer_end=layer_transfer_end,
                    )
                    request_block_ids_by_spec[cache_key] = transfer_block_ids

                for remote_worker_rank, local_block_ids, remote_block_ids in transfer_block_ids:
                    remote_tp_rank, remote_pcp_rank = divmod(
                        remote_worker_rank,
                        remote_pcp_size,
                    )
                    remote_rank = (remote_pcp_rank, remote_tp_rank)
                    request_ids_by_remote_rank.setdefault(remote_rank, set()).add(request_id)
                    transfer_entries_by_spec = transfer_block_buckets.setdefault(remote_rank, {})
                    transfer_entries_by_layer = transfer_entries_by_spec.setdefault(spec_index, {})
                    transfer_entries_by_layer.setdefault(layer_pair, []).append(
                        (request_id, local_block_ids, remote_block_ids)
                    )
        return transfer_block_buckets, request_ids_by_remote_rank

    @staticmethod
    def _expand_block_ids(block_ids: list[int], scale: int) -> list[int]:
        """Expand logical block IDs into contiguous kernel block IDs."""
        if scale == 1:
            return block_ids
        return [block_id * scale + offset for block_id in block_ids for offset in range(scale)]

    @staticmethod
    def _select_remote_tp_rank(candidate_tp_ranks: list[int], selection_index: int) -> int:
        """Select a replicated producer TP rank using round-robin."""
        return candidate_tp_ranks[selection_index % len(candidate_tp_ranks)]

    def _compute_group_block_ids(
        self,
        request_id: str,
        remote_tp_rank_groups: list[list[int]],
        remote_dcp_size: int,
        spec_index: int,
        local_block_size: int,
        remote_block_size: int,
        local_group_block_ids: list[int],
        local_full_group_block_ids: list[int],
        remote_group_block_ids: list[int],
        local_num_prompt_tokens: int,
        remote_num_prompt_tokens: int,
        num_computed_tokens: int,
        local_block_size_scale: int,
        remote_block_size_scale: int,
        spec: KVCacheSpec,
        selection_index: int,
        remote_interleave_size: int,
        local_dcp_size: int | None = None,
        remote_indexer_replication_size: int = 1,
        *,
        transfer_end: int | None = None,
    ) -> list[tuple[int, list[int], list[int]]]:
        """Pair remote TP ranks with local and remote kernel block IDs."""
        if transfer_end is not None and transfer_end <= num_computed_tokens:
            return []
        if local_dcp_size is None:
            local_dcp_size = self.dcp_size
        local_dcp_rank = self.dcp_rank if local_dcp_size > 1 else 0
        if getattr(spec, "static_fp8_pa_nz", False):
            # Transfer planning retains 128-token fragments; byte emission
            # below addresses each fragment within the native PA_NZ page.
            local_block_size_scale = local_block_size // 128
            remote_block_size_scale = remote_block_size // 128
        is_replicated_sfa_indexer = isinstance(spec, AscendSFAIndexerCacheSpec) and (
            spec.sfa_dcp_replicated_indexer_size > 1 or remote_indexer_replication_size > 1
        )
        is_dcp_transfer = (
            (local_dcp_size > 1 or remote_dcp_size > 1)
            and isinstance(spec, FullAttentionSpec)
            and not is_replicated_sfa_indexer
        )
        if is_circular_kv_cache_spec(spec):
            if len(local_group_block_ids) != 1 or len(remote_group_block_ids) != 1:
                raise ValueError(
                    "Mooncake circular cache requires exactly one block per request: "
                    f"request={request_id!r}, local={local_group_block_ids}, "
                    f"remote={remote_group_block_ids}"
                )
            local_kernel_block_ids = self._expand_block_ids(
                local_group_block_ids,
                local_block_size_scale,
            )
            remote_kernel_block_ids = self._expand_block_ids(
                remote_group_block_ids,
                remote_block_size_scale,
            )
            if len(local_kernel_block_ids) != len(remote_kernel_block_ids):
                raise ValueError(
                    "Mooncake circular cache requires equal P/D physical block counts: "
                    f"request={request_id!r}, local={len(local_kernel_block_ids)}, "
                    f"remote={len(remote_kernel_block_ids)}"
                )
        elif isinstance(spec, SlidingWindowSpec):
            if local_block_size != remote_block_size:
                raise ValueError("Mooncake SWA requires the same P/D logical block size.")
            if transfer_end is None:
                local_unhashed_start_idx = len(local_full_group_block_ids) - len(local_group_block_ids)
                local_kernel_block_ids = self._expand_block_ids(local_group_block_ids, local_block_size_scale)
                remote_kernel_block_ids = self._expand_block_ids(
                    remote_group_block_ids[local_unhashed_start_idx:], remote_block_size_scale
                )
            else:
                # Transfer only the live suffix needed for the next query.
                # Both full tables preserve absolute positions and null IDs.
                first_live_token = max(0, transfer_end - spec.sliding_window + 1 - spec.extra_retained_tokens)
                # D can publish this whole manager page to its prefix cache.
                # Fill its leading kernel blocks even if the current window
                # has moved past them. A shorter prefix can still need them.
                if isinstance(spec, AscendGQADraftSlidingWindowSpec):
                    first_live_token = first_live_token // local_block_size * local_block_size
                num_computed_tokens = max(num_computed_tokens, first_live_token)
                local_kernel_block_ids, remote_kernel_block_ids = self._get_kimi_k31_attention_blocks(
                    local_block_size,
                    local_block_size_scale,
                    remote_block_size_scale,
                    local_full_group_block_ids,
                    remote_group_block_ids,
                    num_computed_tokens,
                    transfer_end,
                )
        elif isinstance(spec, FullAttentionSpec):
            if is_dcp_transfer:
                local_kernel_block_size = local_block_size // local_block_size_scale
                remote_kernel_block_size = remote_block_size // remote_block_size_scale
                if local_kernel_block_size != remote_kernel_block_size:
                    raise ValueError(
                        "Mooncake DCP requires the same P/D kernel block size: "
                        f"local={local_kernel_block_size}, remote={remote_kernel_block_size}"
                    )

                kernel_block_size = local_kernel_block_size
                # An effective-DCP1 cache is contiguous, regardless of the
                # service's configured interleave (e.g. replicated KV heads).
                local_interleave = (
                    self.vllm_config.parallel_config.cp_kv_cache_interleave_size
                    if local_dcp_size > 1 and not getattr(self, "_kimi_c8_enabled", False)
                    else local_block_size
                )
                remote_interleave = (
                    remote_interleave_size
                    if remote_dcp_size > 1 and not getattr(self, "_kimi_c8_enabled", False)
                    else remote_block_size
                )
                for side, page_size, interleave in (
                    ("local", local_block_size, local_interleave),
                    ("remote", remote_block_size, remote_interleave),
                ):
                    if interleave <= 0 or interleave % kernel_block_size:
                        raise ValueError(
                            f"Mooncake {side} DCP interleave must be a positive multiple of the kernel block size: "
                            f"interleave={interleave}, kernel_block_size={kernel_block_size}"
                        )
                    if page_size % interleave:
                        raise ValueError(
                            f"Mooncake DCP interleave must divide the {side} scheduler page size: "
                            f"interleave={interleave}, page_size={page_size}"
                        )

                end_token = transfer_end
                if end_token is None:
                    end_token = min(
                        local_num_prompt_tokens - (0 if getattr(self, "_kimi_c8_enabled", False) else 1),
                        remote_num_prompt_tokens,
                    )
                if end_token <= num_computed_tokens:
                    return []
                start_token = num_computed_tokens // kernel_block_size * kernel_block_size
                # Visit only stripes owned by this D rank. Within each stripe,
                # one entry covers a whole kernel block, including prefix/tail
                # boundary blocks. Both page tables use absolute local positions.
                first_stripe = start_token // local_interleave
                first_stripe += (local_dcp_rank - first_stripe) % local_dcp_size
                end_stripe = (end_token + local_interleave - 1) // local_interleave
                block_ids_by_remote_dcp_rank: dict[int, tuple[list[int], list[int]]] = {}
                for stripe in range(first_stripe, end_stripe, local_dcp_size):
                    stripe_start = stripe * local_interleave
                    for token_start in range(
                        max(start_token, stripe_start),
                        min(end_token, stripe_start + local_interleave),
                        kernel_block_size,
                    ):
                        local_token = stripe // local_dcp_size * local_interleave + token_start - stripe_start
                        remote_stripe, remote_stripe_offset = divmod(token_start, remote_interleave)
                        remote_dcp_rank = remote_stripe % remote_dcp_size
                        remote_token = remote_stripe // remote_dcp_size * remote_interleave + remote_stripe_offset
                        local_page, local_offset = divmod(local_token, local_block_size)
                        remote_page, remote_offset = divmod(remote_token, remote_block_size)
                        if local_page >= len(local_full_group_block_ids) or remote_page >= len(remote_group_block_ids):
                            raise ValueError(
                                "Mooncake DCP block tables do not cover the requested transfer token range"
                            )
                        if transfer_end is not None and (
                            local_full_group_block_ids[local_page] <= 0 or remote_group_block_ids[remote_page] <= 0
                        ):
                            raise ValueError("Mooncake Kimi K3.1 DCP transfer references a null block")
                        local_ids, remote_ids = block_ids_by_remote_dcp_rank.setdefault(remote_dcp_rank, ([], []))
                        local_ids.append(
                            local_full_group_block_ids[local_page] * local_block_size_scale
                            + local_offset // kernel_block_size
                        )
                        remote_ids.append(
                            remote_group_block_ids[remote_page] * remote_block_size_scale
                            + remote_offset // kernel_block_size
                        )

                transfer_block_ids: list[tuple[int, list[int], list[int]]] = []
                for candidate_tp_ranks in remote_tp_rank_groups:
                    if remote_dcp_size == 1:
                        remote_tp_ranks = [self._select_remote_tp_rank(candidate_tp_ranks, selection_index)]
                    else:
                        if len(candidate_tp_ranks) % remote_dcp_size != 0:
                            raise ValueError(
                                "Mooncake DCP candidate rank count must be a multiple of remote DCP size: "
                                f"ranks={candidate_tp_ranks}, remote_dcp={remote_dcp_size}"
                            )
                        num_remote_replicas = len(candidate_tp_ranks) // remote_dcp_size
                        replica_start = selection_index % num_remote_replicas * remote_dcp_size
                        remote_tp_ranks = candidate_tp_ranks[replica_start : replica_start + remote_dcp_size]
                    transfer_block_ids.extend(
                        (remote_tp_ranks[rank], local_ids, remote_ids)
                        for rank, (local_ids, remote_ids) in block_ids_by_remote_dcp_rank.items()
                    )
                return transfer_block_ids
            if transfer_end is not None:
                local_kernel_block_ids, remote_kernel_block_ids = self._get_kimi_k31_attention_blocks(
                    local_block_size,
                    local_block_size_scale,
                    remote_block_size_scale,
                    local_full_group_block_ids,
                    remote_group_block_ids,
                    num_computed_tokens,
                    transfer_end,
                )
            else:
                local_kernel_block_ids = self._expand_block_ids(local_group_block_ids, local_block_size_scale)
                remote_kernel_block_ids = self._expand_block_ids(remote_group_block_ids, remote_block_size_scale)
                kernel_block_size = local_block_size // local_block_size_scale
                remote_start_block_idx = num_computed_tokens // kernel_block_size
                remote_kernel_block_ids = remote_kernel_block_ids[remote_start_block_idx:]
        elif isinstance(spec, MambaSpec):
            if transfer_end is not None and spec.mamba_cache_mode == "align":
                checkpoint_idx = (transfer_end - 1) // local_block_size
                if (
                    not 0 <= checkpoint_idx < len(local_full_group_block_ids)
                    or local_full_group_block_ids[checkpoint_idx] <= 0
                    or len(remote_group_block_ids) != 1
                    or remote_group_block_ids[0] <= 0
                ):
                    raise ValueError(f"Mooncake Kimi K3.1 checkpoint is missing at transfer end {transfer_end}")
                local_kernel_block_ids = [local_full_group_block_ids[checkpoint_idx]]
            elif not getattr(self, "_kimi_c8_enabled", False):
                local_kernel_block_ids = [local_group_block_ids[-spec.num_speculative_blocks - 1]]
            elif spec.mamba_cache_mode == "align":
                # The producer publishes one normalized state block in aligned
                # mode.  The local unhashed list is likewise a one-block
                # destination when a prefix state is missing.
                local_kernel_block_ids = [local_group_block_ids[0]]
            else:
                state_tail_blocks = spec.num_speculative_blocks
                local_kernel_block_ids = [local_group_block_ids[-state_tail_blocks - 1]]
            remote_kernel_block_ids = [remote_group_block_ids[-1]]
        else:
            raise NotImplementedError(f"Mooncake block ID expansion does not support {type(spec).__name__}")

        num_kernel_blocks = min(len(local_kernel_block_ids), len(remote_kernel_block_ids))
        local_kernel_block_ids = local_kernel_block_ids[:num_kernel_blocks]
        remote_kernel_block_ids = remote_kernel_block_ids[:num_kernel_blocks]
        return [
            (
                candidate_tp_ranks[0]
                if len(candidate_tp_ranks) == 1
                else self._select_remote_tp_rank(candidate_tp_ranks, selection_index),
                local_kernel_block_ids,
                remote_kernel_block_ids,
            )
            for candidate_tp_ranks in remote_tp_rank_groups
        ]

    def _get_kimi_k31_attention_blocks(
        self,
        local_block_size: int,
        local_block_size_scale: int,
        remote_block_size_scale: int,
        local_full_group_block_ids: list[int],
        remote_group_block_ids: list[int],
        transfer_start: int,
        transfer_end: int,
    ) -> tuple[list[int], list[int]]:
        """Pair physical pages covering a non-sharded K3.1 token range."""
        if transfer_start >= transfer_end:
            return [], []
        kernel_block_size = local_block_size // local_block_size_scale
        first_block = transfer_start // kernel_block_size
        past_last_block = (transfer_end + kernel_block_size - 1) // kernel_block_size
        local_blocks = self._expand_block_ids(local_full_group_block_ids, local_block_size_scale)
        remote_blocks = self._expand_block_ids(remote_group_block_ids, remote_block_size_scale)
        local_ids = local_blocks[first_block:past_last_block]
        remote_ids = remote_blocks[first_block:past_last_block]
        if (
            len(local_ids) != past_last_block - first_block
            or len(remote_ids) != len(local_ids)
            or min(local_ids) < local_block_size_scale
            or min(remote_ids) < remote_block_size_scale
        ):
            raise ValueError("Mooncake block tables do not cover the requested Kimi K3.1 token range")
        return local_ids, remote_ids

    def _append_mamba_transfer_addresses(
        self,
        spec: MambaSpec,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_tp_size: int,
        transfer_entries_by_layer: dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
        remote_metadata: MooncakePPTransferMetadata,
        src_list: list[int],
        dst_list: list[int],
        length_list: list[int],
    ) -> None:
        """Append a replicated Mamba state or one producer PCP/TP head shard."""
        tp_replicated = getattr(spec, "tp_replicated", False)
        remote_tp_metadata = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        local_rank = self.tp_rank * self.pcp_size + self.pcp_rank
        local_size = self.pcp_size * self.tp_size
        remote_rank = remote_tp_rank * len(remote_metadata.metadata_by_pcp_rank) + remote_pcp_rank
        remote_size = len(remote_metadata.metadata_by_pcp_rank) * remote_tp_size
        larger_tp_size = max(local_size, remote_size)
        smaller_tp_size = min(local_size, remote_size)
        if smaller_tp_size <= 0 or (not tp_replicated and larger_tp_size % smaller_tp_size != 0):
            raise ValueError(
                f"Mooncake Mamba TP sizes must have an integer ratio, got local={local_size}, remote={remote_size}"
            )
        tp_ratio = larger_tp_size // smaller_tp_size
        if tp_replicated:
            rank_offset = 0
        elif remote_size >= local_size:
            rank_offset = remote_rank % tp_ratio
            if remote_rank // tp_ratio != local_rank:
                raise ValueError(f"Mooncake Mamba remote TP {remote_rank} does not belong to local TP {local_rank}")
        else:
            rank_offset = local_rank % tp_ratio
            if local_rank // tp_ratio != remote_rank:
                raise ValueError(f"Mooncake Mamba local TP {local_rank} does not belong to remote TP {remote_rank}")

        for (local_layer_index, remote_layer_index), transfer_entries in transfer_entries_by_layer.items():
            local_base_addrs = self.kv_caches_base_addr[local_layer_index]
            remote_base_addrs = remote_tp_metadata.kv_caches_base_addr[remote_layer_index]
            local_shapes = self.block_shapes[local_layer_index]
            remote_shapes = remote_metadata.block_shapes[remote_layer_index]
            if not (
                len(local_base_addrs)
                == len(remote_base_addrs)
                == len(local_shapes)
                == len(remote_shapes)
                == len(spec.dtypes)
            ):
                raise ValueError(
                    f"Mooncake Mamba cache metadata count mismatch for layer {self.layer_names[local_layer_index]!r}"
                )

            for cache_index, (local_base_addr, remote_base_addr) in enumerate(zip(local_base_addrs, remote_base_addrs)):
                local_block_stride = self.block_strides[local_layer_index][cache_index]
                remote_block_stride = remote_metadata.block_strides[remote_layer_index][cache_index]
                local_block_len = self.block_lens[local_layer_index][cache_index]
                remote_block_len = remote_metadata.block_lens[remote_layer_index][cache_index]
                local_shape = local_shapes[cache_index]
                remote_shape = remote_shapes[cache_index]

                address_slices: list[tuple[int, int, int]]
                if tp_replicated:
                    if local_shape != remote_shape or local_block_len != remote_block_len:
                        raise ValueError(
                            f"Mooncake replicated Mamba metadata mismatch for layer "
                            f"{self.layer_names[local_layer_index]!r}, cache {cache_index}"
                        )
                    address_slices = [(0, 0, local_block_len)]
                elif local_size == remote_size:
                    if remote_rank != local_rank or local_block_len != remote_block_len:
                        raise ValueError(
                            f"Mooncake Mamba equal-TP metadata mismatch for layer "
                            f"{self.layer_names[local_layer_index]!r}, cache {cache_index}"
                        )
                    address_slices = [(0, 0, local_block_len)]
                elif cache_index == 0 and len(local_shape) == len(remote_shape) == 2:
                    if local_shape[0] != remote_shape[0]:
                        raise ValueError(
                            f"Mooncake Mamba conv row mismatch for layer {self.layer_names[local_layer_index]!r}: "
                            f"local={local_shape}, remote={remote_shape}"
                        )
                    dtype_size = torch.tensor([], dtype=spec.dtypes[cache_index]).element_size()
                    mamba_type = spec.mamba_type
                    local_projection_widths: tuple[int, ...]
                    remote_projection_widths: tuple[int, ...]
                    if mamba_type == MambaAttentionBackendEnum.MAMBA1:
                        local_projection_widths = (local_shape[1],)
                        remote_projection_widths = (remote_shape[1],)
                    elif mamba_type in (MambaAttentionBackendEnum.MAMBA2, MambaAttentionBackendEnum.GDN_ATTN):
                        if len(local_shapes) < 2 or len(remote_shapes) < 2:
                            raise ValueError(
                                f"Mooncake {mamba_type.name} conv transfer requires a temporal state shape"
                            )
                        local_state_shape = local_shapes[1]
                        remote_state_shape = remote_shapes[1]
                        local_state_width = local_state_shape[0] * local_state_shape[1]
                        remote_state_width = remote_state_shape[0] * remote_state_shape[1]
                        local_remainder = local_shape[1] - local_state_width
                        remote_remainder = remote_shape[1] - remote_state_width
                        if local_remainder <= 0 or remote_remainder <= 0 or local_remainder % 2 or remote_remainder % 2:
                            raise ValueError(
                                f"Mooncake {mamba_type.name} conv shape cannot be decomposed: "
                                f"local={local_shape}, remote={remote_shape}, "
                                f"local_state={local_state_shape}, remote_state={remote_state_shape}"
                            )
                        if mamba_type == MambaAttentionBackendEnum.MAMBA2:
                            local_projection_widths = (
                                local_state_width,
                                local_remainder // 2,
                                local_remainder // 2,
                            )
                            remote_projection_widths = (
                                remote_state_width,
                                remote_remainder // 2,
                                remote_remainder // 2,
                            )
                        else:
                            local_projection_widths = (
                                local_remainder // 2,
                                local_remainder // 2,
                                local_state_width,
                            )
                            remote_projection_widths = (
                                remote_remainder // 2,
                                remote_remainder // 2,
                                remote_state_width,
                            )
                    else:
                        raise NotImplementedError(
                            f"Mooncake unequal-TP conv transfer does not support Mamba type {mamba_type!r}"
                        )
                    if (
                        sum(local_projection_widths) != local_shape[1]
                        or sum(remote_projection_widths) != remote_shape[1]
                    ):
                        raise ValueError(
                            f"Mooncake Mamba conv projections do not match cache shapes for layer "
                            f"{self.layer_names[local_layer_index]!r}: local={local_shape}, remote={remote_shape}"
                        )

                    address_slices = []
                    local_projection_offset = 0
                    remote_projection_offset = 0
                    for local_projection_width, remote_projection_width in zip(
                        local_projection_widths, remote_projection_widths
                    ):
                        if remote_size > local_size:
                            if local_projection_width != remote_projection_width * tp_ratio:
                                raise ValueError("Mooncake Mamba conv projection TP ratio mismatch")
                            local_slice_offset = local_projection_offset + rank_offset * remote_projection_width
                            remote_slice_offset = remote_projection_offset
                            transfer_width = remote_projection_width
                        else:
                            if remote_projection_width != local_projection_width * tp_ratio:
                                raise ValueError("Mooncake Mamba conv projection TP ratio mismatch")
                            local_slice_offset = local_projection_offset
                            remote_slice_offset = remote_projection_offset + rank_offset * local_projection_width
                            transfer_width = local_projection_width
                        for row_index in range(local_shape[0]):
                            address_slices.append(
                                (
                                    (row_index * local_shape[1] + local_slice_offset) * dtype_size,
                                    (row_index * remote_shape[1] + remote_slice_offset) * dtype_size,
                                    transfer_width * dtype_size,
                                )
                            )
                        local_projection_offset += local_projection_width
                        remote_projection_offset += remote_projection_width
                elif remote_size > local_size:
                    if local_block_len != remote_block_len * tp_ratio:
                        raise ValueError(
                            f"Mooncake Mamba state TP ratio mismatch for layer "
                            f"{self.layer_names[local_layer_index]!r}, cache {cache_index}"
                        )
                    address_slices = [(rank_offset * remote_block_len, 0, remote_block_len)]
                else:
                    if remote_block_len != local_block_len * tp_ratio:
                        raise ValueError(
                            f"Mooncake Mamba state TP ratio mismatch for layer "
                            f"{self.layer_names[local_layer_index]!r}, cache {cache_index}"
                        )
                    address_slices = [(0, rank_offset * local_block_len, local_block_len)]

                for _, local_block_ids, remote_block_ids in transfer_entries:
                    for local_block_id, remote_block_id in zip(local_block_ids, remote_block_ids):
                        local_block_addr = local_base_addr + local_block_id * local_block_stride
                        remote_block_addr = remote_base_addr + remote_block_id * remote_block_stride
                        for local_inner_offset, remote_inner_offset, transfer_len in address_slices:
                            src_list.append(local_block_addr + local_inner_offset)
                            dst_list.append(remote_block_addr + remote_inner_offset)
                            length_list.append(transfer_len)

    @staticmethod
    def _append_block_transfer_addresses(
        local_block_groups: list[list[int]],
        remote_block_groups: list[list[int]],
        local_base_addr: int,
        remote_base_addr: int,
        local_block_stride: int,
        remote_block_stride: int,
        transfer_len: int,
        src_list: list[int],
        dst_list: list[int],
        length_list: list[int],
        local_inner_offset: int = 0,
        remote_inner_offset: int = 0,
    ) -> None:
        """Append addresses from block groups prepared for one request."""
        if transfer_len <= 0:
            return
        for local_block_group, remote_block_group in zip(local_block_groups, remote_block_groups):
            src_list.append(local_base_addr + local_block_group[0] * local_block_stride + local_inner_offset)
            dst_list.append(remote_base_addr + remote_block_group[0] * remote_block_stride + remote_inner_offset)
            length_list.append(transfer_len * len(local_block_group))

    @staticmethod
    def _plan_c8_transfer_spans(
        block_groups: tuple[list[list[int]], list[list[int]]],
        local_stride: int,
        remote_stride: int,
        local_size: int,
        remote_size: int,
    ) -> list[tuple[int, int, int]]:
        """Plan relative byte offsets for native NZ pages and partial feature tiles."""
        local_units, remote_units = local_size // 128, remote_size // 128
        payload = local_size * 576
        spans = []
        local_groups, remote_groups = block_groups
        for local_group, remote_group in zip(local_groups, remote_groups):
            local_id, remote_id, remaining = local_group[0], remote_group[0], len(local_group)
            while remaining:
                local_page, local_offset = divmod(local_id, local_units)
                remote_page, remote_offset = divmod(remote_id, remote_units)
                count = min(remaining, local_units - local_offset, remote_units - remote_offset)
                local_start = local_page * local_stride
                remote_start = remote_page * remote_stride
                if count == local_units == remote_units:
                    pages = remaining // local_units if local_stride == remote_stride == payload else 1
                    spans.append((local_start, remote_start, pages * payload))
                    count *= pages
                else:
                    for tile in range(18):
                        spans.append(
                            (
                                local_start + (tile * local_size + local_offset * 128) * 32,
                                remote_start + (tile * remote_size + remote_offset * 128) * 32,
                                count * 128 * 32,
                            )
                        )
                local_id += count
                remote_id += count
                remaining -= count
        return spans

    def _append_spec_transfer_addresses(
        self,
        spec_index: int,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        remote_dcp_size: int,
        transfer_entries_by_layer: dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
        remote_metadata: MooncakePPTransferMetadata,
        src_list: list[int],
        dst_list: list[int],
        length_list: list[int],
    ) -> None:
        """Append all layers and requests belonging to one local spec."""
        spec = self.kv_cache_specs[spec_index]
        is_c8 = bool(getattr(spec, "static_fp8_pa_nz", False))
        for local_idx, remote_idx in transfer_entries_by_layer:
            local_contracts = getattr(self.local_metadata, "kimi_c8_contracts", [])
            remote_contracts = getattr(remote_metadata, "kimi_c8_contracts", [])
            if (local_contracts and len(local_contracts) != len(self.layer_names)) or (
                remote_contracts and len(remote_contracts) != len(remote_metadata.layer_names)
            ):
                raise ValueError("Mooncake kimi_c8_contracts must contain one contract per layer")
            local_contract = local_contracts[local_idx] if local_contracts else None
            remote_contract = remote_contracts[remote_idx] if remote_contracts else None
            if local_contract != remote_contract or (is_c8 and local_contract is None):
                raise ValueError("Mooncake Kimi C8 format/static KV descale mismatch between producer and consumer")
        if isinstance(spec, MambaSpec):
            self._append_mamba_transfer_addresses(
                spec,
                remote_pcp_rank,
                remote_tp_rank,
                remote_tp_size,
                transfer_entries_by_layer,
                remote_metadata,
                src_list,
                dst_list,
                length_list,
            )
            return

        block_ids_by_request: dict[str, tuple[list[int], list[int]]] = {}
        for (local_layer_index, _), transfer_entries in transfer_entries_by_layer.items():
            for request_id, local_block_ids, remote_block_ids in transfer_entries:
                if len(local_block_ids) != len(remote_block_ids):
                    raise ValueError(
                        f"Mooncake block ID count mismatch for request {request_id!r}, "
                        f"layer {self.layer_names[local_layer_index]!r}: "
                        f"local={len(local_block_ids)}, remote={len(remote_block_ids)}"
                    )
                block_ids = (local_block_ids, remote_block_ids)
                previous_block_ids = block_ids_by_request.setdefault(request_id, block_ids)
                if previous_block_ids != block_ids:
                    raise ValueError(f"Mooncake block IDs differ within spec {spec_index} for request {request_id!r}")

        if not any(local_block_ids for local_block_ids, _ in block_ids_by_request.values()):
            return

        single_block_ids_by_request = (
            {}
            if is_c8
            else {
                request_id: (
                    [[block_id] for block_id in local_block_ids],
                    [[block_id] for block_id in remote_block_ids],
                )
                for request_id, (local_block_ids, remote_block_ids) in block_ids_by_request.items()
            }
        )
        contiguous_block_ids_by_request = {
            request_id: group_concurrent_contiguous(local_block_ids, remote_block_ids)
            for request_id, (local_block_ids, remote_block_ids) in block_ids_by_request.items()
        }
        remote_tp_metadata = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        transfer_whole_block = is_circular_kv_cache_spec(spec) or isinstance(
            spec,
            (MLAAttentionSpec, SlidingWindowMLASpec, AscendSFAIndexerCacheSpec),
        )
        if transfer_whole_block:
            c8_spans_by_request_geometry: dict[tuple[str, int, int, int, int], list[tuple[int, int, int]]] = {}
            for (local_layer_index, remote_layer_index), transfer_entries in transfer_entries_by_layer.items():
                local_base_addrs = self.kv_caches_base_addr[local_layer_index]
                remote_base_addrs = remote_tp_metadata.kv_caches_base_addr[remote_layer_index]
                if len(local_base_addrs) != len(remote_base_addrs):
                    raise ValueError(
                        f"Mooncake KV tensor count mismatch for layer {self.layer_names[local_layer_index]!r}: "
                        f"local={len(local_base_addrs)}, remote={len(remote_base_addrs)}"
                    )
                for cache_index, (local_base_addr, remote_base_addr) in enumerate(
                    zip(local_base_addrs, remote_base_addrs)
                ):
                    if is_circular_kv_cache_spec(spec):
                        local_shape = self.block_shapes[local_layer_index][cache_index]
                        remote_shape = remote_metadata.block_shapes[remote_layer_index][cache_index]
                        if local_shape != remote_shape:
                            raise ValueError(
                                f"Mooncake circular cache layout mismatch for layer "
                                f"{self.layer_names[local_layer_index]!r}, cache {cache_index}: "
                                f"local={local_shape}, remote={remote_shape}"
                            )
                    local_block_stride = self.block_strides[local_layer_index][cache_index]
                    remote_block_stride = remote_metadata.block_strides[remote_layer_index][cache_index]
                    local_block_len = self.block_lens[local_layer_index][cache_index]
                    remote_block_len = remote_metadata.block_lens[remote_layer_index][cache_index]
                    if local_block_len != remote_block_len and not is_c8:
                        raise ValueError(
                            f"Mooncake whole-block length mismatch for layer "
                            f"{self.layer_names[local_layer_index]!r}, cache {cache_index}: "
                            f"local={local_block_len}, remote={remote_block_len}"
                        )
                    if is_c8:
                        local_size = self.layer_block_sizes[local_layer_index]
                        remote_size = remote_metadata.layer_block_sizes[remote_layer_index]
                        for request_id, _, _ in transfer_entries:
                            key = (
                                request_id,
                                local_block_stride,
                                remote_block_stride,
                                local_size,
                                remote_size,
                            )
                            spans = c8_spans_by_request_geometry.get(key)
                            if spans is None:
                                spans = self._plan_c8_transfer_spans(
                                    contiguous_block_ids_by_request[request_id],
                                    local_block_stride,
                                    remote_block_stride,
                                    local_size,
                                    remote_size,
                                )
                                c8_spans_by_request_geometry[key] = spans
                            for local_offset, remote_offset, length in spans:
                                src_list.append(local_base_addr + local_offset)
                                dst_list.append(remote_base_addr + remote_offset)
                                length_list.append(length)
                        continue
                    block_ids_to_transfer = (
                        contiguous_block_ids_by_request
                        if local_block_stride == remote_block_stride == local_block_len
                        else single_block_ids_by_request
                    )
                    for request_id, _, _ in transfer_entries:
                        local_block_groups, remote_block_groups = block_ids_to_transfer[request_id]
                        self._append_block_transfer_addresses(
                            local_block_groups=local_block_groups,
                            remote_block_groups=remote_block_groups,
                            local_base_addr=local_base_addr,
                            remote_base_addr=remote_base_addr,
                            local_block_stride=local_block_stride,
                            remote_block_stride=remote_block_stride,
                            transfer_len=local_block_len,
                            src_list=src_list,
                            dst_list=dst_list,
                            length_list=length_list,
                        )
            return

        if not isinstance(spec, (FullAttentionSpec, SlidingWindowSpec)):
            raise NotImplementedError(f"Mooncake transfer address calculation does not support {type(spec).__name__}")

        first_local_layer_index, first_remote_layer_index = next(iter(transfer_entries_by_layer))
        local_num_heads = self.block_shapes[first_local_layer_index][0][0]
        remote_num_heads = remote_metadata.block_shapes[first_remote_layer_index][0][0]
        if isinstance(spec, SlidingWindowSpec):
            local_attention_dcp_size = remote_attention_dcp_size = 1
        else:
            local_attention_dcp_size, remote_attention_dcp_size = self._get_full_attention_dcp_sizes(
                spec,
                first_local_layer_index,
                first_remote_layer_index,
                remote_metadata,
                remote_pcp_size,
                remote_dcp_size,
            )
        total_num_kv_heads = self._infer_total_num_kv_heads(
            local_num_kv_heads=local_num_heads,
            remote_num_kv_heads=remote_num_heads,
            local_pcp_size=self.pcp_size,
            remote_pcp_size=remote_pcp_size,
            remote_tp_size=remote_tp_size,
            local_dcp_size=local_attention_dcp_size,
            remote_dcp_size=remote_attention_dcp_size,
            fixed_total_num_kv_heads=None,
        )
        local_dcp_tp_size = 1 if local_attention_dcp_size == 1 else local_attention_dcp_size // self.pcp_size
        remote_dcp_tp_size = 1 if remote_attention_dcp_size == 1 else remote_attention_dcp_size // remote_pcp_size
        local_head_tp_size = self.tp_size // local_dcp_tp_size
        remote_head_tp_size = remote_tp_size // remote_dcp_tp_size
        local_head_tp_rank = self.tp_rank // local_dcp_tp_size
        remote_head_tp_rank = remote_tp_rank // remote_dcp_tp_size
        local_head_start, local_head_end = self._get_head_interval(
            local_head_tp_rank, local_head_tp_size, total_num_kv_heads
        )
        remote_head_start, remote_head_end = self._get_head_interval(
            remote_head_tp_rank, remote_head_tp_size, total_num_kv_heads
        )
        transfer_head_start = max(local_head_start, remote_head_start)
        transfer_head_end = min(local_head_end, remote_head_end)
        if transfer_head_start >= transfer_head_end:
            raise ValueError(
                f"Mooncake found no head overlap for local TP {self.tp_rank} and remote TP {remote_tp_rank}"
            )
        if local_head_end - local_head_start != local_num_heads:
            raise ValueError(
                f"Mooncake local HND head shape does not match inferred topology for spec {spec_index}: "
                f"shape={local_num_heads}, interval={local_head_end - local_head_start}"
            )
        if remote_head_end - remote_head_start != remote_num_heads:
            raise ValueError(
                f"Mooncake remote HND head shape does not match inferred topology for spec {spec_index}: "
                f"shape={remote_num_heads}, interval={remote_head_end - remote_head_start}"
            )

        local_head_offset = transfer_head_start - local_head_start
        remote_head_offset = transfer_head_start - remote_head_start
        num_transfer_heads = transfer_head_end - transfer_head_start
        for (local_layer_index, remote_layer_index), transfer_entries in transfer_entries_by_layer.items():
            local_base_addrs = self.kv_caches_base_addr[local_layer_index]
            remote_base_addrs = remote_tp_metadata.kv_caches_base_addr[remote_layer_index]
            if len(local_base_addrs) != len(remote_base_addrs):
                raise ValueError(
                    f"Mooncake KV tensor count mismatch for layer {self.layer_names[local_layer_index]!r}: "
                    f"local={len(local_base_addrs)}, remote={len(remote_base_addrs)}"
                )
            if self.block_shapes[local_layer_index][0][0] != local_num_heads:
                raise ValueError(f"Mooncake local head count differs within spec {spec_index}")
            if remote_metadata.block_shapes[remote_layer_index][0][0] != remote_num_heads:
                raise ValueError(f"Mooncake remote head count differs within local spec {spec_index}")

            for cache_index, (local_base_addr, remote_base_addr) in enumerate(zip(local_base_addrs, remote_base_addrs)):
                local_block_shape = self.block_shapes[local_layer_index][cache_index]
                remote_block_shape = remote_metadata.block_shapes[remote_layer_index][cache_index]
                if not local_block_shape or local_block_shape[0] != local_num_heads:
                    raise ValueError(
                        f"Mooncake local K/V head counts differ for layer {self.layer_names[local_layer_index]!r}"
                    )
                if not remote_block_shape or remote_block_shape[0] != remote_num_heads:
                    raise ValueError(
                        f"Mooncake remote K/V head counts differ for layer {self.layer_names[local_layer_index]!r}"
                    )

                local_block_stride = self.block_strides[local_layer_index][cache_index]
                remote_block_stride = remote_metadata.block_strides[remote_layer_index][cache_index]
                local_block_len = self.block_lens[local_layer_index][cache_index]
                remote_block_len = remote_metadata.block_lens[remote_layer_index][cache_index]
                if local_block_len % local_num_heads or remote_block_len % remote_num_heads:
                    raise ValueError(
                        f"Mooncake HND block length is not divisible by head count for layer "
                        f"{self.layer_names[local_layer_index]!r}, cache {cache_index}"
                    )
                local_head_len = local_block_len // local_num_heads
                remote_head_len = remote_block_len // remote_num_heads
                if local_head_len != remote_head_len:
                    raise ValueError(
                        f"Mooncake P/D head length mismatch for layer {self.layer_names[local_layer_index]!r}, "
                        f"cache {cache_index}: local={local_head_len}, remote={remote_head_len}"
                    )
                transfer_len = num_transfer_heads * local_head_len
                local_inner_offset = local_head_offset * local_head_len
                remote_inner_offset = remote_head_offset * remote_head_len
                block_ids_to_transfer = (
                    contiguous_block_ids_by_request
                    if local_block_stride == local_block_len == transfer_len
                    and remote_block_stride == remote_block_len == transfer_len
                    else single_block_ids_by_request
                )
                for request_id, _, _ in transfer_entries:
                    local_block_groups, remote_block_groups = block_ids_to_transfer[request_id]
                    self._append_block_transfer_addresses(
                        local_block_groups=local_block_groups,
                        remote_block_groups=remote_block_groups,
                        local_base_addr=local_base_addr,
                        remote_base_addr=remote_base_addr,
                        local_block_stride=local_block_stride,
                        remote_block_stride=remote_block_stride,
                        transfer_len=transfer_len,
                        local_inner_offset=local_inner_offset,
                        remote_inner_offset=remote_inner_offset,
                        src_list=src_list,
                        dst_list=dst_list,
                        length_list=length_list,
                    )

    def _execute_tp_transfer_bucket(
        self,
        remote_pp_rank: int,
        remote_pcp_rank: int,
        remote_tp_rank: int,
        remote_pcp_size: int,
        remote_tp_size: int,
        remote_dcp_size: int,
        remote_metadata: MooncakePPTransferMetadata,
        transfer_entries_by_spec: dict[
            int,
            dict[tuple[int, int], list[tuple[str, list[int], list[int]]]],
        ],
    ) -> None:
        """Calculate addresses and execute one remote PP/PCP/TP transfer bucket.

        ``transfer_entries_by_spec`` maps local spec index to layer-index pairs,
        then to ``(request_id, local_block_ids, remote_block_ids)`` records.
        """
        src_list: list[int] = []
        dst_list: list[int] = []
        length_list: list[int] = []
        plan_start_time = time.perf_counter()
        for spec_index, transfer_entries_by_layer in transfer_entries_by_spec.items():
            self._append_spec_transfer_addresses(
                spec_index=spec_index,
                remote_pcp_rank=remote_pcp_rank,
                remote_tp_rank=remote_tp_rank,
                remote_pcp_size=remote_pcp_size,
                remote_tp_size=remote_tp_size,
                remote_dcp_size=remote_dcp_size,
                transfer_entries_by_layer=transfer_entries_by_layer,
                remote_metadata=remote_metadata,
                src_list=src_list,
                dst_list=dst_list,
                length_list=length_list,
            )

        if not src_list:
            return
        plan_elapsed_ms = (time.perf_counter() - plan_start_time) * 1000
        tp_metadata = remote_metadata.metadata_by_pcp_rank[remote_pcp_rank].metadata_by_tp_rank[remote_tp_rank]
        session_id = f"{tp_metadata.local_ip}:{tp_metadata.te_rpc_port}"
        request_ids = sorted(
            {
                request_id
                for transfer_entries_by_layer in transfer_entries_by_spec.values()
                for transfer_entries in transfer_entries_by_layer.values()
                for request_id, _, _ in transfer_entries
            }
        )
        transfer_start_time = time.perf_counter()
        ret = self.engine.batch_transfer_sync_read(session_id, src_list, dst_list, length_list)
        if ret < 0:
            raise RuntimeError(
                "Mooncake KV transfer failed for remote "
                f"PP/PCP/TP rank {remote_pp_rank}/{remote_pcp_rank}/{remote_tp_rank}, ret={ret}"
            )
        transfer_elapsed_ms = (time.perf_counter() - transfer_start_time) * 1000
        logger.info(
            "KV cache transfer for requests %s took %.2f ms (%d ranges, %d bytes). "
            "local_ip %s local_device_id %s remote_session_id %s. Address preparation %.2f ms",
            request_ids,
            transfer_elapsed_ms,
            len(length_list),
            sum(length_list),
            self.local_metadata.local_ip,
            self.tp_rank,
            session_id,
            plan_elapsed_ms,
        )

    @staticmethod
    def _validate_remote_metadata(
        metadata: MooncakeTransferMetadataGroups,
        expected_engine_id: str,
    ) -> None:
        if metadata.engine_id != expected_engine_id:
            raise ValueError(
                "Mooncake producer metadata engine ID mismatch: expected "
                f"{expected_engine_id!r}, got {metadata.engine_id!r}"
            )
        if not metadata.metadata_by_pp_rank:
            raise ValueError("Mooncake producer scheduler returned no PP metadata")
        expected_pp_ranks = set(range(metadata.pp_size))
        if set(metadata.metadata_by_pp_rank) != expected_pp_ranks:
            raise ValueError(
                "Mooncake producer scheduler returned incomplete PP ranks: "
                f"expected {sorted(expected_pp_ranks)}, got {sorted(metadata.metadata_by_pp_rank)}"
            )
        if metadata.pcp_size <= 0:
            raise ValueError(f"Mooncake producer returned invalid PCP size {metadata.pcp_size}")

        empty_pcp_ranks = [
            (pp_rank, pcp_rank)
            for pp_rank, pp_metadata in metadata.metadata_by_pp_rank.items()
            for pcp_rank, pcp_metadata in pp_metadata.metadata_by_pcp_rank.items()
            if not pcp_metadata.metadata_by_tp_rank
        ]
        if empty_pcp_ranks:
            raise ValueError(
                f"Mooncake producer scheduler returned no TP metadata for PP/PCP ranks {sorted(empty_pcp_ranks)}"
            )
        expected_pcp_ranks = set(range(metadata.pcp_size))
        invalid_pcp_layouts = {
            pp_rank: sorted(pp_metadata.metadata_by_pcp_rank)
            for pp_rank, pp_metadata in metadata.metadata_by_pp_rank.items()
            if set(pp_metadata.metadata_by_pcp_rank) != expected_pcp_ranks
        }
        if invalid_pcp_layouts:
            raise ValueError(
                "Mooncake producer scheduler returned incomplete PCP ranks: "
                f"expected {sorted(expected_pcp_ranks)}, got {invalid_pcp_layouts}"
            )
        expected_tp_ranks = set(range(metadata.tp_size))
        invalid_tp_ranks = {
            tp_rank
            for pp_metadata in metadata.metadata_by_pp_rank.values()
            for pcp_metadata in pp_metadata.metadata_by_pcp_rank.values()
            for tp_rank in pcp_metadata.metadata_by_tp_rank
            if tp_rank < 0 or tp_rank >= metadata.tp_size
        }
        if invalid_tp_ranks:
            raise ValueError(f"Mooncake producer scheduler returned invalid TP ranks {sorted(invalid_tp_ranks)}")
        incomplete_tp_layouts = {
            (pp_rank, pcp_rank): sorted(pcp_metadata.metadata_by_tp_rank)
            for pp_rank, pp_metadata in metadata.metadata_by_pp_rank.items()
            for pcp_rank, pcp_metadata in pp_metadata.metadata_by_pcp_rank.items()
            if set(pcp_metadata.metadata_by_tp_rank) != expected_tp_ranks
        }
        if incomplete_tp_layouts:
            raise ValueError(
                "Mooncake producer scheduler returned incomplete TP ranks: "
                f"expected {sorted(expected_tp_ranks)}, got {incomplete_tp_layouts}"
            )

    def _get_remote_metadata(
        self,
        remote_engine_id: str,
        remote_host: str,
        remote_port: int,
    ) -> MooncakeTransferMetadataGroups:
        cached_metadata = self.remote_metadata.get(remote_engine_id)
        if cached_metadata is not None:
            return cached_metadata

        path = make_zmq_path("tcp", remote_host, remote_port)
        with zmq_ctx(zmq.REQ, path) as sock:  # type: ignore[attr-defined]
            sock.setsockopt(zmq.SNDTIMEO, 1000)  # type: ignore[attr-defined]
            sock.setsockopt(zmq.RCVTIMEO, 1000)  # type: ignore[attr-defined]
            ensure_zmq_send(
                sock,
                self.encoder.encode(
                    (b"get_meta_msg", POOL_LOCAL_IDS_V1) if self.local_metadata.block_pool_ids else (b"get_meta_msg",)
                ),
                path,
            )
            metadata_bytes = ensure_zmq_recv(sock, path)

        if not metadata_bytes:
            raise RuntimeError(
                f"Mooncake producer scheduler returned no transfer metadata for engine {remote_engine_id!r} from {path}"
            )

        if metadata_bytes == POOL_LAYOUT_MISMATCH:
            raise ValueError(POOL_LAYOUT_MISMATCH.decode())
        transfer_metadata = self.decoder.decode(metadata_bytes)
        self._validate_remote_metadata(transfer_metadata, remote_engine_id)
        remote_tp_rank_groups, remote_layer_index_pairs = self._build_remote_transfer_layout(transfer_metadata)
        self.remote_metadata[remote_engine_id] = transfer_metadata
        self.remote_tp_rank_groups[remote_engine_id] = remote_tp_rank_groups
        self.remote_layer_index_pairs[remote_engine_id] = remote_layer_index_pairs
        logger.debug(
            "Mooncake remote transfer layout for engine %s: TP candidates=%s, layer index pairs=%s",
            remote_engine_id,
            remote_tp_rank_groups,
            remote_layer_index_pairs,
        )
        return transfer_metadata


class MooncakePullConnectorWorker(MooncakeBaseConnectorWorker):
    """Worker-side framework for Mooncake pull transfers."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, engine_id, kv_cache_config)
        self._recving_thread: MooncakePullRecvingThread | None = None

    def register_kv_caches(
        self,
        kv_caches: dict[str, torch.Tensor | list[torch.Tensor]],
    ) -> None:
        """Register caches and start the D-side pull execution thread."""
        super().register_kv_caches(kv_caches)
        if self.kv_transfer_config.is_kv_consumer:
            if not isinstance(self.xfer_handshake_metadata, MooncakeTransferMetadata):
                raise RuntimeError("Mooncake KV caches were registered without transfer metadata")
            ready_event = threading.Event()
            self._recving_thread = MooncakePullRecvingThread(
                engine=self.engine,
                vllm_config=self.vllm_config,
                kv_cache_config=self.kv_cache_config,
                kv_cache_specs=self.kv_cache_specs,
                layer_name_to_group_index=self.layer_name_to_group_index,
                layer_name_to_spec_index=self.layer_name_to_spec_index,
                local_metadata=self.xfer_handshake_metadata,
                tp_rank=self.tp_rank,
                tp_size=self.tp_size,
                pp_rank=self.pp_rank,
                pp_size=self.pp_size,
                dp_rank=self.dp_rank,
                dp_size=self.dp_size,
                pcp_rank=self.pcp_rank,
                pcp_size=self.pcp_size,
                dcp_rank=self.dcp_rank,
                dcp_size=self.dcp_size,
                device=torch.npu.current_device(),
                ready_event=ready_event,
            )
            self._recving_thread.start()
            if not ready_event.wait(timeout=10):
                raise RuntimeError("Timed out starting Mooncake pull receiving thread")
            if not self._recving_thread.is_alive():
                raise RuntimeError("Mooncake pull receiving thread failed to start")

    def start_load_kv(self, metadata: MooncakeConnectorMetadata) -> None:
        """Start the pull operations described by scheduler metadata."""
        if not metadata.requests:
            return
        if self.kv_transfer_config.is_kv_consumer:
            assert self._recving_thread is not None
            request_groups: dict[str, dict[str, ReqMeta]] = {}
            for request_id, request_metadata in metadata.requests.items():
                requests = request_groups.setdefault(request_metadata.remote_engine_id, {})
                requests[request_id] = request_metadata

            for remote_engine_id, requests in request_groups.items():
                self._recving_thread.add_requests(remote_engine_id, requests)

    def get_transfer_results(self) -> KVConnectorTransferResults:
        """Return completed receives, including their failure status."""
        return (
            self._recving_thread.get_and_clear_finished_requests()
            if self._recving_thread is not None
            else KVConnectorTransferResults()
        )

    def get_block_ids_with_load_errors(self) -> set[int]:
        """Return local block IDs whose pull operations failed."""
        if self._recving_thread is None:
            return set()
        return self._recving_thread.get_and_clear_invalid_block_ids()


__all__ = [
    "MooncakePullConnectorWorker",
    "MooncakePullRecvingThread",
]

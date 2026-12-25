"""DeepSeek V4-Flash DSA payload selection and A2 to A5 materialization."""

from __future__ import annotations

import math
from dataclasses import dataclass

import msgspec
import torch

from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.cache_schemas.deepseek_v4 import (
    DEEPSEEK_V4_FLASH_FP8_PACKED,
    DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.strategies.deepseek_v4_executor import (
    DSA_CANONICAL_KV_DIM,
    HETEROGENEOUS_STAGING_BATCH_BLOCKS,
    HETEROGENEOUS_STAGING_BUFFER_COUNT,
    DeepSeekV4CacheMaterializer,
    DeepSeekV4PeerPayload,
)
from vllm_ascend.distributed.kv_transfer.pd_heterogeneous.transfer_contract import (
    Bucket,
    CacheTransferStrategy,
    KVCacheTensorLayout,
    LayerPair,
    PeerLayout,
    Rank,
    TransferPlan,
    WorkerLayout,
)

INDEXER_KEY_DIM = 128
PACKED_KV_BYTES = 608


def _validate_rows(view: KVCacheTensorLayout, rows: int) -> int:
    if (
        len(view.shape) < 3
        or view.shape[1] != rows
        or any(view.stride[axis] != math.prod(view.shape[axis + 1 :]) for axis in range(1, len(view.shape)))
    ):
        raise ValueError(f"Invalid DSA row geometry for {view.name}")
    return math.prod(view.shape[2:])


def _select_payload(source, target, source_rows, target_rows, target_bases):
    name = source[0].name
    source_widths = [_validate_rows(view, source_rows) for view in source]
    target_widths = [_validate_rows(view, target_rows) for view in target]
    if "indexer.k_cache" in name:
        if (
            [view.dtype for view in source] != ["torch.int8", "torch.float16"]
            or source_widths != [INDEXER_KEY_DIM, 1]
            or len(target) not in (2, 3)
        ):
            raise ValueError(f"Invalid INT8 key/FP16 scale payload for {name}")
        if len(target) == 2:
            key, scale = target
            offset = target_bases[scale.region_index] + scale.offset - target_bases[key.region_index] - key.offset
            if (
                target_widths != [INDEXER_KEY_DIM, 1]
                or offset != target_rows * INDEXER_KEY_DIM
                or key.dtype != "torch.int8"
                or scale.dtype != "torch.float16"
                or key.stride[0] != scale.stride[0] * torch.float16.itemsize
            ):
                raise ValueError(f"Invalid packed indexer target for {name}")
        elif target_widths[2] < INDEXER_KEY_DIM:
            raise ValueError(f"Invalid packed indexer width for {name}")
        if not callable(getattr(torch.ops._C_ascend, "indexer_compress_epilog_v2", None)):
            raise RuntimeError("Missing indexer_compress_epilog_v2 kernel")
    elif all(view.dtype == "torch.float32" for view in source):
        for view, destination in zip(source, target, strict=True):
            if destination.dtype != view.dtype or view.shape[2:] != destination.shape[2:]:
                raise ValueError(f"Invalid FP32 compressor state for {name}")
    elif (
        len(source) == len(target) == 1
        and source[0].dtype == "torch.bfloat16"
        and source_widths == [DSA_CANONICAL_KV_DIM]
    ):
        if target[0].dtype == "torch.float8_e4m3fn" and target_widths == [PACKED_KV_BYTES]:
            if not callable(getattr(torch.ops.cann_ops_transformer, "kv_compress_epilog", None)):
                raise RuntimeError("Missing kv_compress_epilog kernel")
        elif target[0].dtype != "torch.bfloat16" or target_widths != source_widths:
            raise ValueError(f"Invalid DSA KV target for {name}")
    else:
        raise ValueError(f"Unsupported DSA payload for {name}")


@dataclass(frozen=True)
class DeepSeekV4TransferPlan(TransferPlan):
    peer: PeerLayout
    converter: DeepSeekV4CacheMaterializer
    payloads: dict[Rank, dict[LayerPair, DeepSeekV4PeerPayload]]

    def map_blocks(self, stage, pair, request):
        local_index, remote_index = pair
        local_group = self.peer.local.group_indices[local_index]
        remote_group = stage.group_indices[remote_index]
        local_ids = request.local_block_ids[local_group]
        remote_ids = request.remote_block_ids[remote_group]
        if not local_ids:
            return None
        if not remote_ids:
            raise ValueError(f"Missing source pages for DSA group {remote_group}")
        local_size = self.peer.local.layer_block_sizes[local_index]
        remote_size = stage.layer_block_sizes[remote_index]
        local_start = len(request.local_full_block_ids[local_group]) - len(local_ids)
        remote_start = max(0, (request.remote_num_prompt_tokens + remote_size - 1) // remote_size - len(remote_ids))
        if len(local_ids) == len(remote_ids) == 1 and not local_start:
            remote_start = 0
        start = max(local_start * local_size, remote_start * remote_size)
        if local_start < 0 or start % local_size or start % remote_size:
            raise ValueError("Unaligned DSA prefix or sliding-window boundary")
        local_ids = local_ids[start // local_size - local_start :]
        remote_ids = remote_ids[start // remote_size - remote_start :]
        if not local_ids or not remote_ids:
            raise ValueError("No overlapping physical DSA pages")
        if (
            min(local_ids) < 0
            or max(local_ids) >= self.peer.local.num_blocks
            or min(remote_ids) < 0
            or max(remote_ids) >= stage.num_blocks
        ):
            raise ValueError("DSA physical page ID is out of bounds")
        return local_ids, remote_ids

    def execute(self, pp_rank: int, pcp_rank: int, tp_rank: int, entries: Bucket) -> None:
        rank = pp_rank, pcp_rank, tp_rank
        stage = self.peer.remote.metadata_by_pp_rank[pp_rank]
        worker = stage.metadata_by_pcp_rank[pcp_rank].metadata_by_tp_rank[tp_rank]
        for spec_layers in entries.values():
            for pair, requests in spec_layers.items():
                payload = self.payloads[rank][pair]
                group = self.peer.local.group_indices[pair[0]]
                for request_id, local_ids, remote_ids in requests:
                    self.converter.transfer(
                        {
                            "remote_request_id": request_id,
                            "remote_host": worker.local_ip,
                            "local_block_ids": [
                                local_ids if group_index == group else []
                                for group_index in range(len(self.peer.target.group_sizes))
                            ],
                            "remote_block_ids": [
                                remote_ids if group_index == group else []
                                for group_index in range(len(self.peer.target.group_sizes))
                            ],
                        },
                        payload,
                    )


@dataclass(frozen=True)
class DeepSeekV4TransferStrategy(CacheTransferStrategy):
    """Describe DeepSeek V4-Flash cache conversion and plan construction."""

    target_kind: str = DEEPSEEK_V4_FLASH_FP8_PACKED
    converter_key: str = DEEPSEEK_V4_FLASH_INT8_BF16_TO_FP8

    def workspace(self, target: WorkerLayout) -> tuple[int, int]:
        row_bytes = DSA_CANONICAL_KV_DIM * torch.bfloat16.itemsize + INDEXER_KEY_DIM + torch.float16.itemsize
        return max(
            target.group_sizes
        ) * HETEROGENEOUS_STAGING_BATCH_BLOCKS * row_bytes, HETEROGENEOUS_STAGING_BUFFER_COUNT

    def create_converter(self, engine, caches, target, buffers):
        if not callable(getattr(engine, "batch_transfer_sync_read", None)):
            raise RuntimeError("DSA conversion requires synchronous Mooncake READ")
        return DeepSeekV4CacheMaterializer(engine, caches, target.group_sizes, buffers)

    def build_plan(self, peer: PeerLayout, converter: DeepSeekV4CacheMaterializer) -> DeepSeekV4TransferPlan:
        payloads = {}
        for rank, source in peer.sources.items():
            pp_rank, pcp_rank, tp_rank = rank
            stage = peer.remote.metadata_by_pp_rank[pp_rank]
            worker = stage.metadata_by_pcp_rank[pcp_rank].metadata_by_tp_rank[tp_rank]
            payloads[rank] = {}
            for pair in peer.pairs[pp_rank]:
                local_index, remote_index = pair
                name = stage.layer_names[remote_index]
                if name not in source.layers:
                    continue
                if (
                    len(peer.candidates[pp_rank][pair]) != 1
                    or stage.layer_dcp_sizes[remote_index] != 1
                    or peer.local.layer_dcp_sizes[local_index] != 1
                    or any(
                        scale != 1
                        for scale in stage.block_size_scales[remote_index] + peer.local.block_size_scales[local_index]
                    )
                ):
                    raise ValueError(f"DSA conversion requires a complete unsharded page for {name}")
                local_group = peer.local.group_indices[local_index]
                remote_group = stage.group_indices[remote_index]
                if local_group != remote_group:
                    raise ValueError(
                        f"DSA conversion requires matching local and remote KV group indices for {name}: "
                        f"local={local_group}, remote={remote_group}"
                    )
                source_rows = source.group_sizes[remote_group]
                target_rows = peer.target.group_sizes[local_group]
                components = source.layers[name]
                _select_payload(
                    components,
                    peer.target.layers[name],
                    source_rows,
                    target_rows,
                    peer.local.kv_caches_base_addr[local_index],
                )
                bases = worker.kv_caches_base_addr[remote_index]
                strides = stage.block_strides[remote_index]
                views = [msgspec.structs.replace(component, group_ids=[local_group]) for component in components]
                payloads[rank][pair] = DeepSeekV4PeerPayload(
                    bases, strides, views, source.group_sizes, worker.te_rpc_port
                )
        return DeepSeekV4TransferPlan(peer, converter, payloads)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import ctypes
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.utils import vllm_version_is

pytestmark = pytest.mark.skipif(vllm_version_is("0.34.0"), reason="Requires the native Core HiSparse allocator")
SLOT_BYTES = 1_704_352
PAGE_BYTES = 32 * 132


def _cache_groups(dtype):
    from vllm.config.cache import CacheConfig
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheGroup,
        KVCacheGroupRole,
        MLAAttentionSpec,
        SparseCacheRole,
    )

    source = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=256,
        head_size_v=0,
        dtype=torch.bfloat16,
        state_content_bytes=544,
        cache_role=SparseCacheRole.SPARSE,
    )
    index = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=132,
        dtype=dtype,
        tokens_per_state=4,
        block_stride_alignment=MultipleOf(128),
        cache_role=SparseCacheRole.INDEXER,
    )
    regular = AttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.bfloat16,
        page_size_padded=SLOT_BYTES,
        block_stride_alignment=544,
    )
    groups = [
        KVCacheGroup.from_layers({"qsa": FullAttentionManager.layer_config(source)}, host_resident=True),
        KVCacheGroup.from_layers(
            {f"layer{i}.indexer.compressed_key_cache": FullAttentionManager.layer_config(index) for i in range(12)},
            role=KVCacheGroupRole.HISPARSE_INDEXER,
        ),
        KVCacheGroup.from_layers({"regular": FullAttentionManager.layer_config(regular)}),
    ]
    cache_config = CacheConfig()
    cache_config.kv_cache_layout = "BLNHC"
    config = NS(
        speculative_config=None,
        parallel_config=NS(prefill_context_parallel_size=1, decode_context_parallel_size=1),
        cache_config=cache_config,
    )
    return groups, config


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8], ids=["a3-int8", "a5-fp8"])
def test_compact_indexer_layout_and_pull_bytes(dtype):
    from vllm.v1.hisparse.layout import _build_hisparse_kv_cache_tensors
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.utils import AttentionGroup, allocate_kv_cache

    from vllm_ascend.distributed.kv_transfer.kv_p2p.hisparse_pd import _HiSparsePDWorker
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_worker import MooncakeBaseConnectorWorker
    from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.pull_worker import MooncakePullRecvingThread
    from vllm_ascend.models.qwen4_exp.hisparse_indexer import (
        QSA_INDEXER_PAGE_TOKENS,
        CompactQSAHiSparseIndexerSpec,
        bind_compact_qsa_hisparse_indexer,
        compact_qsa_hisparse_indexer,
    )

    baseline, config = _cache_groups(dtype)
    groups = compact_qsa_hisparse_indexer(config, baseline)
    assert [group.block_size for group in groups] == [128, 256, 128]
    assert groups[0] is baseline[0] and groups[2] is baseline[2]
    assert groups[1].page_size_bytes == 12 * 2 * PAGE_BYTES

    num_blocks = 4
    group = groups[1]
    name, other_layer, *_ = group.layer_names
    spec = group.kv_cache_specs[name]
    assert isinstance(spec, CompactQSAHiSparseIndexerSpec)
    layout = config.cache_config.get_resolved_kv_cache_layout()
    backing = torch.full((num_blocks * SLOT_BYTES,), -1, dtype=torch.int8)
    tensors = _build_hisparse_kv_cache_tensors([group], num_blocks, backing.numel(), layout, SLOT_BYTES)
    cache_config = KVCacheConfig(num_blocks, tensors, [group])
    caches = allocate_kv_cache(cache_config, torch.device("cpu"), layout, [256], allocate=lambda _: backing)
    assert caches[name].shape == (num_blocks, 1, 64, 132)
    bind_compact_qsa_hisparse_indexer(cache_config, caches)

    attention = AttentionGroup(
        backend=NS(get_supported_kernel_block_sizes=lambda _: [QSA_INDEXER_PAGE_TOKENS]),
        layer_names=group.layer_names,
        kv_cache_spec=spec,
        kv_cache_group_id=0,
        kernel_block_size=128,
        kernel_block_table=torch.empty((1, 1, 6), dtype=torch.int32),
        kernel_block_offsets=torch.arange(2, dtype=torch.int32),
    )
    assert attention.backend.get_supported_kernel_block_sizes(spec) == [128]
    assert attention.map_to_kernel_block_table(torch.tensor([[2, 0, 3]], dtype=torch.int32)).tolist() == [
        [4, 5, 0, 1, 6, 7]
    ]
    assert attention.map_kv_cache_to_kernel_blocks(caches[name]) is caches[name]
    assert caches[name].shape == (2 * num_blocks, 1, 32, 132)
    assert caches[name].stride(0) == SLOT_BYTES // 2
    assert caches[other_layer][1].data_ptr() - caches[name][1].data_ptr() == 2 * PAGE_BYTES

    layer = NS(kv_cache=caches[name].transpose(1, 2))
    worker = _HiSparsePDWorker.__new__(_HiSparsePDWorker)
    worker._qsa = True
    worker.kv_cache_config = KVCacheConfig(
        num_blocks,
        [replace(tensors[0], layers=[name])],
        [replace(group, kv_cache_specs={name: spec})],
    )
    worker.vllm_config = NS(
        compilation_config=NS(static_forward_context={name: layer}),
        parallel_config=NS(cp_kv_cache_interleave_size=128),
    )
    worker.ascend_config = NS(kvpp_config=NS(size=1))
    worker.pcp_rank, worker.tp_rank, worker.tp_size = 0, 0, 2
    worker.engine_id, worker.te_rpc_port = "consumer", 9000
    worker.block_size, worker.side_channel_host, worker.handshake_port = 128, "127.0.0.1", 5000
    worker._register_transfer_buffers = MagicMock()
    transfer = {name: caches[name]}
    worker._prepare_destination_caches(transfer, {0})
    MooncakeBaseConnectorWorker.register_kv_caches(worker, transfer)
    metadata = worker.xfer_handshake_metadata
    widths = [PAGE_BYTES] if dtype == torch.int8 else [32 * 128, 32 * 4]
    assert metadata.layer_block_sizes == [256]
    assert metadata.block_lens == [widths]
    assert metadata.block_size_scales == [[2] * len(widths)]
    assert metadata.block_strides == [[SLOT_BYTES // 2] * len(widths)]

    thread = MooncakePullRecvingThread.__new__(MooncakePullRecvingThread)
    thread.dcp_size, thread.dcp_rank = 1, 0

    def map_pages(prompt, already_computed=0):
        return thread._compute_group_block_ids(
            request_id="request",
            remote_tp_rank_groups=[[0]],
            remote_dcp_size=1,
            spec_index=0,
            local_block_size=256,
            remote_block_size=1664,
            local_group_block_ids=[2, 1, 3],
            local_full_group_block_ids=[2, 1, 3],
            remote_group_block_ids=[0],
            local_num_prompt_tokens=prompt,
            remote_num_prompt_tokens=prompt,
            num_computed_tokens=already_computed,
            local_block_size_scale=2,
            remote_block_size_scale=13,
            spec=spec,
            selection_index=0,
            remote_interleave_size=128,
        )

    assert map_pages(513) == [(0, [4, 5, 2, 3], [0, 1, 2, 3])]
    assert map_pages(514, 256) == [(0, [2, 3, 6], [2, 3, 4])]
    _, destinations, sources = map_pages(514)[0]
    producer = torch.arange(13 * PAGE_BYTES, dtype=torch.int32).remainder_(251).to(torch.uint8).view(13, PAGE_BYTES)
    for dst, src in zip(destinations, sources, strict=True):
        offset = 0
        for base, stride, width in zip(metadata.kv_caches_base_addr[0], metadata.block_strides[0], widths, strict=True):
            ctypes.memmove(base + dst * stride, producer[src].data_ptr() + offset, width)
            offset += width
    for dst, src in zip(destinations, sources, strict=True):
        assert torch.equal(caches[name][dst].view(torch.uint8).reshape(-1), producer[src])
    assert torch.all(caches[name][7].view(torch.uint8) == 255)
    assert torch.all(caches[other_layer].view(torch.uint8) == 255)


def test_compact_indexer_falls_back_when_half_stride_cannot_fit():
    from vllm_ascend.models.qwen4_exp.hisparse_indexer import compact_qsa_hisparse_indexer

    groups, config = _cache_groups(torch.int8)
    # With no large regular pages, the compact group would increase the
    # smallest pool block and cannot use the old equal-half layout.
    small_pool = groups[:2]
    assert compact_qsa_hisparse_indexer(config, small_pool) is small_pool

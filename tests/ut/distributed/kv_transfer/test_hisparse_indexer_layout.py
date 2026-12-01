# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Page-internal K/scale packing and transfer into the original shared pool."""

import ctypes
from dataclasses import replace
from threading import Event
from types import SimpleNamespace as NS

import msgspec
import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.core import kv_cache_planning
from vllm.v1.kv_cache_interface import (
    HiSparseHotSpec,
    HiSparseResidentSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import base_worker, push_worker
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.base_scheduler import MooncakeMetadataThread
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.metadata import MooncakeTransferMetadataGroups
from vllm_ascend.hisparse.binding import (
    _bind_indexer_views,
    align_hisparse_indexer_specs,
    hisparse_indexer_transfer_views,
)
from vllm_ascend.worker.v2 import attn_utils


@pytest.fixture(
    params=[
        (torch.int8, torch.float16),
        (torch.float8_e4m3fn, torch.float32),
        (torch.bfloat16, None),
        (torch.float16, None),
    ],
    ids=["int8", "fp8", "bf16", "fp16"],
)
def indexer_spec(request):
    dtype, scale_dtype = request.param
    return AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=dtype,
        scale_dim=int(scale_dtype is not None),
        scale_dtype=scale_dtype or torch.int8,
        cache_sparse_li_c8=scale_dtype is not None,
    )


def _producer(monkeypatch, spec, layout, kernel_parts=1):
    names = ["indexer.0", "indexer.1"]
    blocks = 32
    runtime = NS(
        additional_config={},
        kv_transfer_config=None,
        model_config=NS(hf_config=NS()),
        parallel_config=NS(tensor_parallel_size=1, cp_kv_cache_interleave_size=1),
        cache_config=NS(cache_dtype="auto", get_resolved_kv_cache_layout=lambda: layout),
    )
    config = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_groups=[KVCacheGroupSpec(names, spec)],
        kv_cache_tensors=[
            KVCacheTensor(
                size=blocks * 2 * spec.page_size_bytes,
                layers=names,
                layer_stride=blocks * spec.page_size_bytes,
                block_stride=spec.page_size_bytes,
            )
        ],
    )
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils, "enable_sfa", lambda _: False)
    allocations = []

    def allocate(size, alignment, device):
        raw = torch.full((size,), 37, dtype=torch.int8, device=device)
        allocations.append(raw)
        return raw

    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", allocate)
    raw = attn_utils._allocate_kv_cache(config, {}, torch.device("cpu"))
    backend = NS(get_kv_cache_shape=lambda b, n, h, c: (b, n, h, c))
    caches = attn_utils._reshape_kv_cache_v2(
        attn_groups=[
            NS(kernel_block_size=None, kv_cache_group_id=0, kv_cache_spec=spec, layer_names=names, backend=backend)
        ],
        kv_cache_raw_tensors=raw,
        cache_dtype="auto",
        kernel_block_sizes=[spec.block_size // kernel_parts],
        shared_kv_cache_layers={},
        kv_cache_config=config,
    )
    assert sum(buf.numel() for buf in allocations) == blocks * 2 * spec.page_size_bytes
    return caches, allocations


@pytest.mark.parametrize("layout", list(KVCacheLayout))
def test_indexer_page_packing_selected_by_resolved_layout(monkeypatch, indexer_spec, layout):
    spec = indexer_spec
    caches, _ = _producer(monkeypatch, spec, layout)
    key, *scales = caches["indexer.0"]
    if not scales:
        assert key.is_contiguous()
        return
    (scale,) = scales
    key_page_bytes = key[0].nbytes
    if layout in (KVCacheLayout.BLHNC, KVCacheLayout.BLNHC):
        assert scale.data_ptr() == key.data_ptr() + key_page_bytes
        assert key.stride(0) * key.element_size() == spec.page_size_bytes
        assert scale.stride(0) * scale.element_size() == spec.page_size_bytes
        assert not key.is_contiguous() and not scale.is_contiguous()
    else:
        assert key.is_contiguous() and scale.is_contiguous()
        assert scale.data_ptr() == key.data_ptr() + key.nbytes


@pytest.mark.parametrize("layout", list(KVCacheLayout))
def test_indexer_transfer_components_selected_by_resolved_layout(monkeypatch, indexer_spec, layout):
    # Use identical tightly packed views to isolate the transfer metadata
    # policy from the allocator. Outside BLHNC/BLNHC, keep whole-page merging.
    packed, _ = _producer(monkeypatch, indexer_spec, KVCacheLayout.BLHNC)
    name = "indexer.0"
    caches = {name: packed[name]}
    runtime = attn_utils.get_current_vllm_config()
    runtime.cache_config.get_resolved_kv_cache_layout = lambda: layout
    runtime.model_config.hf_text_config = NS(model_type="glm_moe_dsa", index_topk=2048)
    config = KVCacheConfig(
        num_blocks=32,
        kv_cache_groups=[KVCacheGroupSpec([name], indexer_spec)],
        kv_cache_tensors=[
            KVCacheTensor(
                size=32 * indexer_spec.page_size_bytes,
                layers=[name],
                layer_stride=indexer_spec.page_size_bytes,
                block_stride=indexer_spec.page_size_bytes,
            )
        ],
    )
    monkeypatch.setattr(base_worker.global_te, "register_buffer", lambda *_: None)
    worker = _register_push_worker(runtime, config, caches, "p")
    metadata = worker.transfer_metadata
    separate = layout in (KVCacheLayout.BLHNC, KVCacheLayout.BLNHC)
    parts = caches[name]
    if separate:
        assert metadata.kv_caches_base_addr == [[part.data_ptr() for part in parts]]
        assert metadata.block_lens == [[part[0].nbytes for part in parts]]
        assert metadata.block_strides == [[part.stride(0) * part.element_size() for part in parts]]
    else:
        assert metadata.kv_caches_base_addr == [[parts[0].data_ptr()]]
        assert metadata.block_lens == [[indexer_spec.page_size_bytes]]
        assert metadata.block_strides == [[indexer_spec.page_size_bytes]]


@pytest.mark.parametrize("replicas", [1, 8])
@pytest.mark.parametrize("kernel_parts", [1, 2])
@pytest.mark.parametrize("layout", [KVCacheLayout.BLHNC, KVCacheLayout.BLNHC])
def test_block_outermost_indexer_kernel_pages(monkeypatch, indexer_spec, replicas, kernel_parts, layout):
    spec = replace(indexer_spec, block_size=256, sfa_dcp_replicated_indexer_size=replicas)
    caches, allocations = _producer(monkeypatch, spec, layout, kernel_parts)
    key, *scales = caches["indexer.0"]
    assert key.shape == (32 * replicas * kernel_parts, 256 // kernel_parts, 1, 128)
    if not scales:
        assert key.is_contiguous()
        return
    (scale,) = scales
    page_bytes = spec.page_size_bytes // (replicas * kernel_parts)
    assert key.stride(0) * key.element_size() == page_bytes
    assert scale.stride(0) * scale.element_size() == page_bytes
    assert scale.data_ptr() == key.data_ptr() + key[0].nbytes
    # The last K/scale pages must fit exactly inside the original allocation.
    last_end = scale[-1].data_ptr() + scale[-1].nbytes
    assert last_end == allocations[0].data_ptr() + allocations[0].nbytes


@pytest.mark.parametrize("layout", [KVCacheLayout.BLHNC, KVCacheLayout.BLNHC])
def test_pd_reordered_pages_preserve_shared_pool(monkeypatch, indexer_spec, layout):
    spec = align_hisparse_indexer_specs({"indexer": indexer_spec})["indexer"]
    producer, _ = _producer(monkeypatch, spec, layout)
    names = list(producer)
    resident_page = 128 * 656
    groups = [
        KVCacheGroupSpec(
            names, UniformTypeKVCacheSpecs.from_specs(dict.fromkeys(names, spec)), role="hisparse_indexer"
        ),
        KVCacheGroupSpec(["resident"], HiSparseResidentSpec(block_size=128, page_size=resident_page)),
        KVCacheGroupSpec(["hot"], HiSparseHotSpec(block_size=128, page_size=resident_page, blocks_per_request=1)),
    ]
    stride = kv_cache_planning._get_kv_cache_bytes_per_block(groups, layout)
    blocks = 32
    raw = torch.full((blocks * stride,), 37, dtype=torch.uint8)
    destination = {}
    contexts = {name: NS() for name in names}
    for index, name in enumerate(names):
        offset = index * spec.page_size_bytes
        shape = (blocks, 1, 128, spec.state_content_size_bytes // spec.dtype.itemsize)
        destination[name] = torch.as_strided(
            raw.view(spec.dtype),
            shape,
            (
                stride // spec.dtype.itemsize,
                spec.page_size_bytes // spec.dtype.itemsize,
                spec.state_content_size_bytes // spec.dtype.itemsize,
                1,
            ),
            storage_offset=offset // spec.dtype.itemsize,
        )
    _bind_indexer_views(destination, dict.fromkeys(names, spec), contexts)
    # Restored placement uses only the original N shared blocks, with no
    # second N-page indexer reservation or change to global block IDs.
    assert raw.nbytes == blocks * stride
    transfer_caches = {name: hisparse_indexer_transfer_views(destination[name], contexts[name]) for name in names}
    runtime = attn_utils.get_current_vllm_config()
    runtime.kv_transfer_config = KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_producer")
    runtime.model_config.hf_text_config = NS(model_type="glm_moe_dsa", index_topk=2048)
    monkeypatch.setattr(base_worker.global_te, "register_buffer", lambda *_: None)
    transfer_config = KVCacheConfig(
        num_blocks=blocks,
        kv_cache_groups=[KVCacheGroupSpec(names, spec)],
        kv_cache_tensors=[
            KVCacheTensor(size=raw.nbytes, layers=names, layer_stride=spec.page_size_bytes, block_stride=stride)
        ],
    )
    sender = _register_push_worker(runtime, transfer_config, producer, "p")
    receiver = _register_push_worker(runtime, transfer_config, transfer_caches, "d")
    handshake = MooncakeMetadataThread(
        "127.0.0.1", 9000, "d", {0: receiver.transfer_metadata}, 1, 1, 1, 1, False, Event()
    )
    remote = msgspec.msgpack.decode(handshake.encoded_metadata, type=MooncakeTransferMetadataGroups)
    expected = raw.clone()
    mapping = [(16, 6), (17, 30), (18, 9)]
    request = push_worker.LayerTransferRequest("request", (16, 17, 18), (6, 30, 9), 0, 3 * 128)
    for name in names:
        target_parts = transfer_caches[name]
        expected_writes = []
        for part_index, (source, target) in enumerate(zip(producer[name], target_parts, strict=True)):
            for source_page, target_page in mapping:
                values = source[source_page].view(torch.uint8)
                values.copy_(
                    (torch.arange(values.numel()).reshape(values.shape) + source_page + part_index * 19).to(torch.uint8)
                )
                src = source.data_ptr() + source_page * source.stride(0) * source.element_size()
                dst = target.data_ptr() + target_page * target.stride(0) * target.element_size()
                expected_writes.append((src, dst, values.numel()))
                start = dst - raw.data_ptr()
                expected[start : start + values.numel()].copy_(values.flatten())

        def copy(_session, sources, destinations, sizes, expected_writes=expected_writes):
            writes = list(zip(sources, destinations, sizes, strict=True))
            assert writes == expected_writes
            for src, dst, size in writes:
                ctypes.memmove(dst, src, size)
            return 0

        sender.engine = NS(batch_transfer_sync_write=copy)
        batch = push_worker.LayerTransferBatch(name, (0, 0, 0), remote, (request,), NS(synchronize=lambda: None))
        assert sender._execute_layer_transfer(batch) is None
    # Includes unused pages, other group-owned blocks, and all page padding.
    torch.testing.assert_close(raw, expected, atol=0, rtol=0)


def _register_push_worker(runtime, config, caches, engine_id):
    worker = push_worker.MooncakePushConnectorWorker.__new__(push_worker.MooncakePushConnectorWorker)
    worker.vllm_config = runtime
    worker.kv_cache_config = config
    worker.ascend_config = NS(kvpp_config=attn_utils.KVPPConfig.from_vllm_config(runtime))
    worker.block_size = config.kv_cache_groups[0].kv_cache_spec.block_size
    worker.tp_size = worker.pcp_size = worker.dcp_size = 1
    worker.tp_rank = worker.pcp_rank = 0
    worker.engine_id = engine_id
    worker.te_rpc_port = worker.handshake_port = 1
    worker.side_channel_host = "127.0.0.1"
    # Build the real handshake/stride metadata without starting network or NPU workers.
    base_worker.MooncakeBaseConnectorWorker.register_kv_caches(worker, caches)
    worker._layer_indices = {name: index for index, name in enumerate(worker.transfer_metadata.layer_names)}
    return worker


@pytest.mark.parametrize("layout", [KVCacheLayout.BLHNC, KVCacheLayout.BLNHC])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rope_dim", [0, 64], ids=["nope", "rope"])
def test_row_packed_main_transfer_to_layer_major_host(monkeypatch, layout, dtype, rope_dim):
    blocks, tokens, latent = 4, 128, 512
    names = ["main.0", "main.1"]
    width = latent + rope_dim
    spec = AscendMLAAttentionSpec(block_size=tokens, num_kv_heads=1, head_size=width, dtype=dtype)
    source = torch.arange(blocks * len(names) * tokens * width).reshape(blocks, len(names), tokens, 1, width)
    source = source.remainder(113).to(dtype)
    target = torch.full((len(names), blocks, tokens, 1, width), 37, dtype=dtype)
    producer = {
        name: (source[:, layer, ..., :latent], source[:, layer, ..., latent:]) for layer, name in enumerate(names)
    }
    consumer = {name: (target[layer],) for layer, name in enumerate(names)}
    runtime = NS(
        additional_config={},
        kv_transfer_config=KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_producer"),
        model_config=NS(hf_text_config=NS(model_type="glm_moe_dsa", index_topk=2048)),
        parallel_config=NS(tensor_parallel_size=1, cp_kv_cache_interleave_size=1),
        cache_config=NS(get_resolved_kv_cache_layout=lambda: layout),
    )

    def config(layer_stride, block_stride):
        return KVCacheConfig(
            num_blocks=blocks,
            kv_cache_groups=[KVCacheGroupSpec(names, spec)],
            kv_cache_tensors=[
                KVCacheTensor(size=source.nbytes, layers=names, layer_stride=layer_stride, block_stride=block_stride)
            ],
        )

    monkeypatch.setattr(base_worker.global_te, "register_buffer", lambda *_: None)
    sender = _register_push_worker(
        runtime, config(spec.page_size_bytes, len(names) * spec.page_size_bytes), producer, "p"
    )
    receiver = _register_push_worker(
        runtime, config(blocks * spec.page_size_bytes, spec.page_size_bytes), consumer, "d"
    )
    metadata = sender.transfer_metadata
    assert metadata.kv_caches_base_addr == [[source[:, layer].data_ptr()] for layer in range(len(names))]
    assert metadata.block_lens == [[spec.page_size_bytes]] * len(names)
    assert metadata.block_strides == [[len(names) * spec.page_size_bytes]] * len(names)
    assert metadata.block_shapes == [[(tokens, 1, width)]] * len(names)
    handshake = MooncakeMetadataThread(
        "127.0.0.1", 9000, "d", {0: receiver.transfer_metadata}, 1, 1, 1, 1, False, Event()
    )
    remote = msgspec.msgpack.decode(handshake.encoded_metadata, type=MooncakeTransferMetadataGroups)
    request = push_worker.LayerTransferRequest("request", (0, 2), (2, 0), 0, 2 * tokens)
    expected = target.clone()
    for layer, name in enumerate(names):
        expected[layer, 2] = source[0, layer]
        expected[layer, 0] = source[2, layer]
        addresses = [
            (
                source[source_block, layer].data_ptr(),
                target[layer, target_block].data_ptr(),
                spec.page_size_bytes,
            )
            for source_block, target_block in ((0, 2), (2, 0))
        ]

        def copy(_session, sources, destinations, sizes, addresses=addresses):
            writes = list(zip(sources, destinations, sizes, strict=True))
            assert writes == addresses
            for src, dst, size in writes:
                ctypes.memmove(dst, src, size)
            return 0

        sender.engine = NS(batch_transfer_sync_write=copy)
        batch = push_worker.LayerTransferBatch(name, (0, 0, 0), remote, (request,), NS(synchronize=lambda: None))
        assert sender._execute_layer_transfer(batch) is None
    torch.testing.assert_close(target, expected, rtol=0, atol=0)

#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

import queue
import threading
import time
import unittest
from copy import copy
from ctypes import addressof, c_ubyte, string_at
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, call, mock_open, patch
from uuid import uuid4

import numpy as np
import pytest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from tests.ut.distributed.ascend_store.cache_config_helpers import make_resolved_cache_config

# isort: split
import torch
from vllm.config.model import ModelConfig
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateCopyFuncCalculator
from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec

from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import (
    AscendStoreConnector,
    create_kv_pool_scheduler,
    create_kv_pool_worker,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.attention_fence import (
    attention_transfer_window,
    record_attention_load_kv,
    reset_attention_load_gate,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor, MemoryLocation
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.draft_host_mirror import (
    HiSparseDraftHostMirrorSaveHook,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import (
    KVCacheStoreRecvingThread,
    KVCacheStoreSendingThread,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
    KVCacheStoreLayerRecvingThread,
    KVCacheStoreLayerSendingThread,
    LayerBatchBuilder,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
    LayerBatchReqMeta,
    LayerBlockRange,
    LayerLoadTask,
    LayerTransferTask,
    SharedBlockData,
    get_partial_block_index,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.block_key import BlockKeyDataPlane
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import (
    LAYERWISE_READ_LEASE_TTL_MS,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker import LayerwiseKVPoolWorker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    ChunkedTokenDatabase,
    KeyMetadata,
    LoadSpec,
    ReqMeta,
    SchedulerGvaReadLease,
    StoreLookupResult,
    block_hash_to_str,
)
from vllm_ascend.models.glm54.cache_config import Glm54WindowCacheSpec


class TestSharedPoolConnector(unittest.TestCase):
    def test_pd_connector_callbacks_publish_tail(self):
        from vllm_ascend.distributed.kv_transfer.pd_pool.connector import LayerwisePoolConnector
        from vllm_ascend.distributed.kv_transfer.pd_pool.metadata import PoolPDMetadata, PoolPDRequest
        from vllm_ascend.distributed.kv_transfer.pd_pool.worker import PoolPDWorker

        from .test_shared_io import MemoryBackend
        from .test_shared_transfer import step, transfer

        for layerwise in (False, True):
            with self.subTest(layerwise=layerwise), patch.object(torch.npu, "Event", MagicMock):
                backend = MemoryBackend()
                execution, caches = transfer(backend, 2, 0, layerwise, True)
                connector = LayerwisePoolConnector.__new__(LayerwisePoolConnector)
                connector._mamba_state = None
                connector.worker = PoolPDWorker(SimpleNamespace(shared_pool=execution))
                metadata = PoolPDMetadata(step(), tails=[PoolPDRequest("p", 3, "prompt", [[1]], [])])
                connector.bind_connector_metadata(metadata)
                connector.start_load_kv(None)
                for owner in caches:
                    connector.wait_for_layer_load(owner)
                    connector.save_kv_layer(owner, None, None)
                connector.wait_for_save()
                assert len(backend.readable) == 2
                assert not backend.leases

    def test_mla_registration_uses_existing_main_indexer_bundle(self):
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        from vllm.v1.kv_cache_interface import KVCacheGroup

        from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_transfer import SharedPoolTransfer

        from .test_shared_io import MemoryBackend
        from .test_shared_mla import mla

        _, caches = mla(2, 0, True)
        main = AscendMLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.float32)
        indexer = AscendSFAIndexerCacheSpec(
            block_size=4, num_kv_heads=1, head_size=7, dtype=torch.int8, scale_dim=1, scale_dtype=torch.float32
        )
        groups = [
            KVCacheGroup.from_layers({"draft.layers.0": FullAttentionManager.layer_config(main)}),
            KVCacheGroup.from_layers({"model.layers.0.attn": FullAttentionManager.layer_config(main)}),
            KVCacheGroup.from_layers({"model.layers.0.indexer": FullAttentionManager.layer_config(indexer)}),
        ]
        worker = SimpleNamespace(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(enforce_eager=True),
                compilation_config=SimpleNamespace(
                    static_forward_context={"draft.layers.0": SimpleNamespace(is_draft_layer=True)}
                ),
                kv_transfer_config=SimpleNamespace(
                    kv_connector_extra_config={"store_tp_size": 4, "cache_prefix": "epoch", "use_layerwise": True}
                ),
            ),
            kv_cache_config=SimpleNamespace(kv_cache_groups=groups, num_blocks=3),
            m_store=MemoryBackend(),
            model_name="model",
            tp_size=2,
            tp_rank=0,
            hash_block_size=2,
            _as_cache_tuple=tuple,
        )
        transfer = SharedPoolTransfer(worker)
        transfer.register(caches)
        assert set(transfer.layouts) == {1, 2}
        assert transfer.layer_bundles == {"model.layers.0.attn": ("model.layers.0.attn", "model.layers.0.indexer")}
        transfer.close()

    def test_existing_connector_callbacks_drive_shared_objects(self):
        from .test_shared_io import MemoryBackend
        from .test_shared_transfer import saved_request, step, transfer

        for layerwise in (False, True):
            with self.subTest(layerwise=layerwise), patch.object(torch.npu, "Event", MagicMock):
                backend = MemoryBackend()
                execution, caches = transfer(backend, 2, 0, layerwise, True)
                connector = AscendStoreConnector.__new__(AscendStoreConnector)
                connector.shared_pool_enabled = True
                connector.use_layerwise = layerwise
                connector.can_put = True
                connector._mamba_state = None
                connector.connector_worker = SimpleNamespace(
                    shared_pool=execution,
                    start_load_kv=execution.start_load,
                )
                metadata = step(saved_request())
                connector.bind_connector_metadata(metadata)
                connector.start_load_kv(None)
                for owner, tensors in caches.items():
                    connector.wait_for_layer_load(owner)
                    connector.save_kv_layer(owner, tensors, None)
                connector.wait_for_save()
                self.assertEqual(len(backend.readable), 2)
                self.assertFalse(backend.leases)
                execution.close()


class TestDSparkPrefixRegistration(unittest.TestCase):
    def test_only_final_pipeline_stage_registers_draft_cache(self):
        for pp_rank in (0, 1):
            with self.subTest(pp_rank=pp_rank):
                worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
                worker._dspark_prefix_keys = MagicMock()
                worker._dspark_draft_layer_names = {"draft"}
                worker.pp_rank, worker.pp_size = pp_rank, 2
                worker.tp_rank = 0
                worker.block_size = worker.hash_block_size = 16
                worker.num_blocks = 4
                worker.original_block_size = [16]
                worker.m_store = MagicMock()
                worker.kv_cache_config = SimpleNamespace(
                    kv_cache_groups=[SimpleNamespace(layer_names=["target", "draft"])]
                )
                draft_caches = {"draft": MagicMock()}
                with patch(
                    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker.DSparkPrefixCache"
                ) as prefix_cache:
                    worker._register_dspark_prefix_cache(draft_caches)
                    if pp_rank == 0:
                        prefix_cache.assert_not_called()
                    else:
                        prefix_cache.assert_called_once_with(
                            worker._dspark_prefix_keys,
                            worker.m_store,
                            worker.tp_rank,
                            worker.block_size,
                            worker.hash_block_size,
                            worker._copy_dspark_prefix,
                        )
                        prefix_cache.return_value.register.assert_called_once_with(draft_caches, {"draft": 0}, [16], 4)


def start_patch(test: unittest.TestCase, *args, **kwargs):
    patcher = patch(*args, **kwargs)
    mocked = patcher.start()
    test.addCleanup(patcher.stop)
    return mocked


def make_worker(
    test: unittest.TestCase,
    *,
    kv_role="kv_producer",
    tp_rank=0,
    tp_size=1,
    num_kv_heads=1,
    num_layers=2,
    extra_config=None,
    use_layerwise=False,
    use_mla=False,
    use_sparse=False,
    enable_kv_events=False,
    num_hidden_layers=None,
    use_kvpp=False,
    pcp_size=1,
    pcp_rank=0,
    pp_size=1,
    pp_rank=0,
    dcp_size=1,
    dcp_rank=0,
    kv_cache_config=None,
    prefix_match_unit=None,
    layer_offset=0,
    pp_partition=None,
    cache_block_size=16,
    use_recoverssm=False,
    mamba_copy_funcs=None,
    enforce_eager=False,
    hybrid_without_prefix=False,
):
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker"
    # Worker behavior must not depend on the host's mounted driver. Backend
    # compatibility tests exercise the version gate separately.
    start_patch(test, f"{module}.open", mock_open(read_data="Version=26.1.0\n"), create=True)
    start_patch(test, f"{module}.get_tensor_model_parallel_rank", return_value=tp_rank)
    start_patch(test, f"{module}.get_tensor_model_parallel_world_size", return_value=tp_size)
    pp_group = SimpleNamespace(rank_in_group=pp_rank, cpu_group=object())
    start_patch(test, f"{module}.get_pp_group", return_value=pp_group)
    for name, size, rank in (("get_pcp_group", pcp_size, pcp_rank), ("get_dcp_group", dcp_size, dcp_rank)):
        start_patch(test, f"{module}.{name}", return_value=SimpleNamespace(world_size=size, rank_in_group=rank))
    importlib = start_patch(test, f"{module}.importlib")
    importlib.import_module.return_value = MagicMock()

    if use_layerwise:
        start_patch(
            test,
            f"{LayerwiseKVPoolWorker.__module__}.get_ascend_config",
            return_value=SimpleNamespace(kv_pool_get_merge_layers=1, kv_pool_range_debug=False),
        )

    config = MagicMock()
    config.num_hash_lookahead_tokens = 0
    config.model_config.model = "org/llama-7b"
    config.model_config.revision = None
    config.model_config.code_revision = None
    config.load_config = None
    config.parallel_config.cp_kv_cache_interleave_size = cache_block_size
    config.model_config.enforce_eager = enforce_eager
    config.model_config.max_model_len = 1024
    config.model_config.use_mla = use_mla
    config.model_config.hf_text_config = MagicMock(spec=[])
    if use_sparse:
        config.model_config.hf_text_config.index_topk = 32
    if num_hidden_layers is not None:
        config.model_config.hf_text_config.num_hidden_layers = num_hidden_layers
    config.model_config.get_num_layers.return_value = num_layers
    config.model_config.get_total_num_hidden_layers.return_value = num_layers * pp_size
    config.model_config.get_total_num_kv_heads.return_value = num_kv_heads
    config.parallel_config.data_parallel_rank = 0
    config.parallel_config.rank = (pp_rank * pcp_size + pcp_rank) * tp_size + tp_rank
    config.parallel_config.pipeline_parallel_size = pp_size
    config.model_config.get_layers_start_end_indices.return_value = (layer_offset, layer_offset + num_layers)
    config.parallel_config.tensor_parallel_size = tp_size
    config.parallel_config.prefill_context_parallel_size = pcp_size
    config.parallel_config.decode_context_parallel_size = dcp_size
    if pp_partition is not None:
        pcp_stride = tp_size * pcp_size
        config.parallel_config.pipeline_parallel_size = len(pp_partition)
        config.model_config.get_layers_start_end_indices.side_effect = lambda parallel: (
            sum(pp_partition[: parallel.rank // pcp_stride]),
            sum(pp_partition[: parallel.rank // pcp_stride + 1]),
        )
        config.model_config.get_total_num_hidden_layers.return_value = sum(pp_partition)
    if pp_partition is not None or ((use_layerwise or pcp_size > 1) and dcp_size > 1):
        config.model_config.compute_hash.return_value = "test-model-config"
        config.cache_config.compute_hash.return_value = "test-cache-config"
        # Exercise main's native hash protocol while retaining the release
        # fixture's mutable identity used by the topology-isolation assertions.
        config.model_config.compile_factors.side_effect = lambda: {"identity": config.model_config.compute_hash()}
        config.cache_config.compile_factors.side_effect = lambda: {"identity": config.cache_config.compute_hash()}
        config.cache_config.cache_dtype = "auto"
        config.attention_config.indexer_kv_dtype = "auto"
        config.speculative_config = None
    config.additional_config = {"enable_kvpp": use_kvpp}
    if hybrid_without_prefix:
        config.kv_transfer_config.kv_connector = "AscendStoreConnector"
        config.model_config.is_hybrid = True
        config.cache_config.enable_prefix_caching = False
    config.kv_transfer_config.kv_role = kv_role
    config.kv_transfer_config.kv_connector_extra_config = {
        "backend": "mooncake",
        **(extra_config or {}),
    }
    if kv_cache_config is not None:
        config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.cache_config.block_size = cache_block_size
    config.cache_config.prefix_cache_retention_interval = 0
    config.cache_config.prefix_match_unit = prefix_match_unit
    config.cache_config.prefix_cache_retention_interval = None
    config.cache_config.use_kda_recoverssm = use_recoverssm
    if use_recoverssm:
        model_cls = start_patch(test, f"{module}.get_model_cls").return_value
        if mamba_copy_funcs is None:
            model_cls.get_mamba_state_copy_funcs.side_effect = lambda mamba_types: {
                backend: MambaStateCopyFuncCalculator.kda_state_copy_func() for backend in mamba_types
            }
        else:
            model_cls.get_mamba_state_copy_funcs.return_value = mamba_copy_funcs
    config.kv_events_config = None
    if enable_kv_events:
        config.kv_events_config = MagicMock(enable_kv_cache_events=True)

    kv_cache_config = make_resolved_cache_config(config, kv_cache_config)
    if config.parallel_config.pipeline_parallel_size > 1 and not use_layerwise:
        # The default fixture gives every PP rank the same groups.
        def gather_groups(gathered, local_groups, *, group):
            assert group is pp_group.cpu_group
            gathered[:] = [local_groups] * len(gathered)

        with patch.object(torch.distributed, "all_gather_object", side_effect=gather_groups):
            return create_kv_pool_worker(config, use_layerwise=use_layerwise, kv_cache_config=kv_cache_config)
    return create_kv_pool_worker(config, use_layerwise=use_layerwise, kv_cache_config=kv_cache_config)


@pytest.mark.parametrize("retention_interval", [None, 0, 4096])
@pytest.mark.parametrize("partial_hits", [False, True])
def test_cache_coordinator_uses_kv_cache_config_retention_interval(retention_interval, partial_hits):
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import pool_worker

    worker = pool_worker.KVPoolWorker.__new__(pool_worker.KVPoolWorker)
    worker.kv_cache_config = SimpleNamespace(
        kv_cache_groups=[object()], prefix_cache_retention_interval=retention_interval
    )
    worker.use_hybrid = True
    worker.use_layerwise = False
    worker.enable_partial_hash_hits = partial_hits
    worker.use_eagle = True
    worker.cache_transfer_granularity = 16
    worker.hash_block_size = 16
    worker.grouped_block_size = [16]
    worker.kv_cache_group_families = ["mamba"]
    worker.num_hash_lookahead_tokens = 0
    with patch.object(pool_worker, "AscendStoreCoordinator") as coordinator_cls:
        coordinator = worker._build_cache_coordinator()
    assert coordinator is coordinator_cls.return_value
    assert coordinator_cls.call_args.args[0] is worker.kv_cache_config.kv_cache_groups
    assert coordinator_cls.call_args.kwargs["retention_interval"] == retention_interval
    assert coordinator_cls.call_args.kwargs["use_eagle"] is True


@pytest.mark.parametrize(
    "use_mla,num_layers", [(False, 1), (True, 3), (False, 3), (True, 1)], ids=["dense-1", "mla-3", "dense-3", "mla-1"]
)
# Verify MLA and non-MLA cache registration across layers without mutating inputs.
def test_register_all_layer_buffers_without_mutating_caller(use_mla, num_layers, request):
    test = unittest.TestCase()
    request.addfinalizer(test.doCleanups)
    worker = make_worker(
        test,
        use_mla=use_mla,
        num_layers=num_layers,
        use_layerwise=True,
        extra_config={"backend": "memcache"},
    )
    worker._transfer_threads_started = True
    caches = {
        f"model.layers.{index}.self_attn.attn": (
            torch.zeros((4, 16, 8)) if use_mla else (torch.zeros((4, 16, 1, 8)), torch.zeros((4, 16, 1, 8)))
        )
        for index in range(num_layers)
    }
    names = list(caches)
    expected_pointers = [tensor.data_ptr() for value in caches.values() for tensor in ((value,) if use_mla else value)]
    initialized = []
    registered = []
    worker.m_store.ensure_initialized.side_effect = lambda: initialized.append(True)
    worker.m_store.register_buffer.side_effect = lambda buffers: registered.append(list(buffers))
    worker.register_kv_caches(caches)
    assert list(caches) == names
    assert worker.group_num_layers == {0: num_layers}
    assert worker.group_kv_caches_base_addr[0] == expected_pointers
    assert initialized == [True]
    assert len(registered) == 1
    registered_pointers = [buffer.address for buffer in registered[0]]
    registered_sizes = [buffer.size_bytes for buffer in registered[0]]
    assert registered_pointers == expected_pointers
    assert registered_sizes == [4 * 16 * 8 * 4] * len(expected_pointers)


@pytest.mark.parametrize("dtype", [torch.int8, torch.bfloat16])
# Verify sparse MLA registration uses one head shard for each supported dtype.
def test_sparse_mla_registration_uses_single_head_shard(dtype, request):
    test = unittest.TestCase()
    request.addfinalizer(test.doCleanups)
    worker = make_worker(test, use_mla=True, use_sparse=True, tp_size=2)
    worker._transfer_threads_started = True
    caches = {f"model.layers.{layer}.self_attn.attn": torch.zeros((4, 16, 8), dtype=dtype) for layer in range(2)}
    registered = []
    worker.m_store.register_buffer.side_effect = lambda buffers: registered.append(list(buffers))
    worker.register_kv_caches(caches)
    assert worker.use_sparse
    assert worker.group_num_layers == {0: 2}
    assert worker.get_group_tp_size(0) == 1
    assert worker.group_kv_caches_base_addr[0] == [cache.data_ptr() for cache in caches.values()]
    assert [(buffer.address, buffer.size_bytes) for buffer in registered[0]] == [
        (cache.data_ptr(), cache.numel() * cache.element_size()) for cache in caches.values()
    ]


@pytest.mark.parametrize("hbm_hit_tokens,failed", [(0, False), (32, True)], ids=["load-all", "load-suffix-failure"])
# Verify synchronous loading reads the uncached suffix and records failed blocks.
def test_sync_load_only_reads_pool_suffix_and_tracks_failed_block(hbm_hit_tokens, failed, request):
    test = unittest.TestCase()
    request.addfinalizer(test.doCleanups)
    worker = make_worker(test, extra_config={"backend": "mooncake", "load_async": False})
    worker.token_database.set_group_buffers({0: [1000]}, {0: [160]})
    count = (48 - hbm_hit_tokens) // 16
    get_calls = []

    def get(keys, addresses, sizes):
        get_calls.append((list(keys), list(addresses), list(sizes)))
        return [0] * (count - 1) + [int(failed)]

    worker.m_store.get.side_effect = get
    req = ReqMeta(
        "sync-suffix",
        token_len_chunk=48,
        block_ids=[5, 7, 9],
        block_hashes=[b"a", b"b", b"c"],
        load_spec=LoadSpec(hbm_hit_tokens, 48, True, token_len=48),
    )
    metadata = AscendConnectorMetadata(set())
    metadata.add_request(req)
    worker.start_load_kv(metadata)
    assert len(get_calls) == 1
    keys, addresses, sizes = get_calls[0]
    assert len(keys) == count
    assert [key.rsplit("@", 1)[-1] for key in keys] == [value.hex() for value in [b"a", b"b", b"c"][-count:]]
    assert addresses == [[1000 + block * 160] for block in [5, 7, 9][-count:]]
    assert sizes == [[160]] * count
    errors = worker.get_block_ids_with_load_errors()
    assert errors == ({9} if failed else set())
    assert worker.get_block_ids_with_load_errors() == set()


class TestPCPPoolWorker(unittest.TestCase):
    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend."
        "MooncakeBackend.create_scheduler_client"
    )
    def test_capacity_only_hybrid_decode(self, _client):
        for block_size, hash_size in ((1792, 989184), (1536, 430080)):
            with self.subTest(block_size=block_size):
                attention = FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=4, dtype=torch.bfloat16)
                state = LegacyMambaSpec(
                    block_size=hash_size, shapes=((4,),), dtypes=(torch.float32,), mamba_cache_mode="none"
                )
                cache = SimpleNamespace(
                    kv_cache_groups=[KVCacheGroupSpec(["layer.0"], attention), KVCacheGroupSpec(["layer.1"], state)],
                    hash_block_size=hash_size,
                    cache_hit_alignment_tokens=hash_size,
                    prefix_cache_retention_interval=None,
                )
                worker = make_worker(
                    self,
                    kv_role="kv_consumer",
                    hybrid_without_prefix=True,
                    kv_cache_config=cache,
                    cache_block_size=block_size,
                    extra_config={"load_async": True},
                )
                scheduler = create_kv_pool_scheduler(worker.vllm_config, False, cache)
                self.assertIsNone(worker.cache_coordinator)
                self.assertIsNone(scheduler.cache_coordinator)
                self.assertEqual(worker.hash_block_size, hash_size)
                self.assertTrue(worker.load_async)
                self.assertTrue(scheduler.load_async)
                request = MagicMock(request_id="decode", block_hashes=[])
                self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (0, False))
                scheduler.update_state_after_alloc(request, MagicMock(), 0)
                self.assertIn("decode", scheduler._unfinished_requests)
                scheduled = SimpleNamespace(
                    req_id="decode",
                    num_computed_tokens=0,
                    block_ids=([1], [2]),
                    prompt_token_ids=[1],
                    prefill_token_ids=None,
                )
                output = SimpleNamespace(
                    preempted_req_ids={"old"},
                    finished_req_ids=set(),
                    scheduled_new_reqs=[scheduled],
                    scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
                    num_scheduled_tokens={"decode": 1},
                )
                meta = scheduler.build_connector_meta(output)
                self.assertEqual(meta.preempted_req_ids, {"old"})
                self.assertFalse(meta.requests)
                connector = AscendStoreConnector.__new__(AscendStoreConnector)
                connector.connector_worker = worker
                connector.use_layerwise = False
                connector.bind_connector_metadata(meta)
                connector.start_load_kv(SimpleNamespace())
                self.assertEqual(connector.get_finished({"decode"}), (set(), set()))
                output.finished_req_ids = {"decode"}
                output.preempted_req_ids = set()
                output.scheduled_new_reqs.clear()
                output.num_scheduled_tokens.clear()
                self.assertFalse(scheduler.build_connector_meta(output).requests)
                self.assertNotIn("decode", scheduler._unfinished_requests)
                self.assertNotIn("decode", scheduler._request_trackers)
                worker.m_store.ensure_initialized.assert_called_once()
                worker.m_store.get.assert_not_called()
                worker.m_store.put.assert_not_called()
                worker.shutdown()
                worker.m_store.close.assert_called_once()

    def test_discard_partial_chunks_false_is_accepted_by_scheduler_and_worker(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler

        for alignment in (4, 16):
            with (
                self.subTest(alignment=alignment),
                patch(
                    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend."
                    "MooncakeBackend.create_scheduler_client"
                ),
            ):
                spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=4, dtype=torch.bfloat16)
                cache = SimpleNamespace(
                    kv_cache_groups=[KVCacheGroupSpec(["layer.0"], spec)],
                    hash_block_size=4,
                    cache_hit_alignment_tokens=alignment,
                    prefix_cache_retention_interval=None,
                )
                worker = make_worker(self, kv_cache_config=cache, extra_config={"discard_partial_chunks": False})
                scheduler = KVPoolScheduler(worker.vllm_config, False, worker.kv_cache_config)
                self.assertEqual(scheduler.enable_partial_hash_hits, alignment == 4)
                self.assertEqual(worker.enable_partial_hash_hits, scheduler.enable_partial_hash_hits)

    def test_scheduler_and_worker_share_resolved_cache_policy(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import KVPoolScheduler

        for dcp, alignment, host_blocks in ((1, 4, None), (2, 4, None), (2, 32, None), (4, 64, None), (1, 4, 32)):
            with self.subTest(dcp=dcp, alignment=alignment, host_blocks=host_blocks):
                spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=4, dtype=torch.bfloat16)
                cache = SimpleNamespace(
                    kv_cache_groups=[KVCacheGroupSpec(["layer.0"], spec)],
                    hash_block_size=4,
                    cache_hit_alignment_tokens=alignment,
                    prefix_cache_retention_interval=None,
                    hisparse_host_num_blocks=host_blocks,
                )
                with patch(
                    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.build_pool_key_namespace",
                    return_value="test",
                ):
                    worker = make_worker(self, dcp_size=dcp, kv_cache_config=cache)
                with patch(
                    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.mooncake_backend."
                    "MooncakeBackend.create_scheduler_client"
                ):
                    scheduler = KVPoolScheduler(worker.vllm_config, False, worker.kv_cache_config)
                for field in (
                    "grouped_block_size",
                    "cacheable_group_ids",
                    "hash_block_size",
                    "lcm_block_size",
                    "cache_transfer_granularity",
                    "enable_partial_hash_hits",
                    "use_eagle",
                ):
                    self.assertEqual(getattr(scheduler, field), getattr(worker, field), field)
                self.assertEqual(
                    worker.enable_partial_hash_hits, host_blocks is None and alignment < worker.lcm_block_size
                )

    def test_partial_hits_follow_core_alignment(self):
        for alignment, layerwise, expected in ((32, False, True), (640, False, False), (32, True, False)):
            with self.subTest(alignment=alignment, layerwise=layerwise):
                spec = FullAttentionSpec(block_size=640, num_kv_heads=1, head_size=4, dtype=torch.bfloat16)
                cache = SimpleNamespace(
                    kv_cache_groups=[KVCacheGroupSpec(["layer.0"], spec)],
                    hash_block_size=32,
                    cache_hit_alignment_tokens=alignment,
                    prefix_cache_retention_interval=None,
                )
                worker = make_worker(self, kv_cache_config=cache, use_layerwise=layerwise)
                self.assertEqual(worker.enable_partial_hash_hits, expected)

    def test_hash_hits_use_core_geometry_and_keep_physical_pages(self):
        spec = FullAttentionSpec(block_size=640, num_kv_heads=1, head_size=4, dtype=torch.bfloat16)
        core_config = SimpleNamespace(
            kv_cache_groups=[KVCacheGroupSpec(["layer.0"], spec)],
            hash_block_size=32,
            cache_hit_alignment_tokens=32,
            prefix_cache_retention_interval=None,
        )
        worker = make_worker(
            self,
            cache_block_size=640,
            prefix_match_unit=16,
            kv_cache_config=core_config,
            extra_config={},
        )
        self.assertEqual(worker.hash_block_size, 32)
        self.assertEqual(worker.grouped_block_size, [640])
        self.assertEqual(worker.cache_transfer_granularity, 640)
        self.assertTrue(worker.enable_partial_hash_hits)
        self.assertFalse(worker.load_async)

    def test_pp_pcp_layer_range_uses_model_config(self):
        module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker"
        start_patch(self, f"{module}.get_tensor_model_parallel_rank", return_value=0)
        start_patch(self, f"{module}.get_tensor_model_parallel_world_size", return_value=1)
        start_patch(self, f"{module}.get_dcp_group", return_value=SimpleNamespace(world_size=1, rank_in_group=0))
        pp_group = start_patch(self, f"{module}.get_pp_group").return_value
        pcp_group = start_patch(self, f"{module}.get_pcp_group").return_value
        pcp_group.world_size = 16
        model = MagicMock(model="test/model", use_mla=False, hf_text_config=SimpleNamespace())
        model.get_total_num_hidden_layers.return_value = 78
        model.get_layers_start_end_indices.side_effect = ModelConfig.get_layers_start_end_indices.__get__(model)
        model.get_num_layers.side_effect = ModelConfig.get_num_layers.__get__(model)
        parallel = SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=1, prefill_context_parallel_size=16)
        ranges = [(0, 42), (42, 78)]
        with patch.dict("os.environ", {"VLLM_PP_LAYER_PARTITION": "42,36"}):
            for rank in range(64):
                with self.subTest(rank=rank):
                    parallel.rank = rank
                    pp_group.rank_in_group = (rank // 16) % 2
                    pcp_group.rank_in_group = rank % 16
                    worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
                    worker._init_parallelism_info(model, parallel)
                    start, end = ranges[pp_group.rank_in_group]
                    self.assertEqual((worker.pp_layer_offset, worker.pp_layer_end), (start, end))
                    self.assertEqual(worker.num_layers, end - start)
                    self.assertEqual(worker.total_layers, 78)

    def test_glm54_dcp_shards_main_but_replicates_window(self):
        common = dict(block_size=128, num_kv_heads=1, head_size=2, dtype=torch.bfloat16)
        main = AscendMLAAttentionSpec(**common, dcp_sharded=True)
        window = Glm54WindowCacheSpec(
            **common, kv_lora_rank=1, qk_rope_head_dim=1, sliding_window=128, dcp_sharded=False
        )
        groups = [KVCacheGroupSpec(["model.layers.0.attn"], main), KVCacheGroupSpec(["model.layers.1.window"], window)]
        worker = make_worker(
            self,
            use_layerwise=True,
            use_mla=True,
            tp_size=8,
            tp_rank=1,
            dcp_size=8,
            dcp_rank=1,
            cache_block_size=128,
            kv_cache_config=SimpleNamespace(num_blocks=32, kv_cache_groups=groups),
            extra_config={"backend": "memcache"},
        )

        # Rank 1 writes its Main shard, but not another copy of the Window.
        self.assertEqual(worker.grouped_block_size, [1024, 128])
        worker.group_block_len = {0: [32, 8], 1: [16, 4]}
        self.assertEqual(worker._data_plane.group_object_layout(0), (320, 40))
        self.assertEqual(worker._data_plane.group_object_layout(1), (20, 0))
        self.assertTrue(worker._is_layerwise_save_owner(0))
        self.assertFalse(worker._is_layerwise_save_owner(1))

    def test_pcp_allows_tp_replicas_but_keeps_dcp_save_leaders(self):
        for dcp_size, tp_rank, expected in ((1, 3, True), (2, 0, False), (2, 1, True), (2, 3, False)):
            with self.subTest(dcp_size=dcp_size, tp_rank=tp_rank):
                worker = make_worker(
                    self,
                    use_layerwise=True,
                    use_mla=True,
                    extra_config={"backend": "memcache"},
                    tp_size=4,
                    tp_rank=tp_rank,
                    pcp_size=2,
                    pcp_rank=1,
                    dcp_size=dcp_size,
                    dcp_rank=dcp_size - 1,
                )
                self.assertEqual(worker._is_layerwise_save_owner(0), expected)

    def test_stacked_pcp_dcp_hybrid_writers_match_scheduler_keys(self):
        """Verify stacked PCP+DCP writers match scheduler hit keys across hybrid groups."""
        attn_group = KVCacheGroup.from_layers(
            {
                "model.layers.0.attn": FullAttentionManager.layer_config(
                    AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
                )
            }
        )
        aux_specs = (
            (
                "sharded_mamba",
                "model.layers.1.state",
                MambaManager.layer_config(
                    MambaSpec(block_size=32, shapes=((8,),), dtypes=(torch.float32,), tp_replicated=False),
                    enable_prefix_caching=True,
                ),
            ),
            (
                "replicated_mamba",
                "model.layers.1.state",
                MambaManager.layer_config(
                    MambaSpec(block_size=32, shapes=((8,),), dtypes=(torch.float32,), tp_replicated=True),
                    enable_prefix_caching=True,
                ),
            ),
            (
                "draft_attn",
                "model.layers.1.draft",
                FullAttentionManager.layer_config(
                    AttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32, dcp_sharded=False)
                ),
            ),
        )
        hashes = ("h0", "h1", "h2", "h3")

        for plan_name, aux_layer, aux_cfg in aux_specs:
            plan = KVCacheConfig(
                num_blocks=8,
                kv_cache_tensors=[],
                kv_cache_groups=[attn_group, KVCacheGroup.from_layers({aux_layer: aux_cfg})],
            )
            for pcp_size, dcp_size in ((2, 2), (2, 4), (4, 4)):
                with self.subTest(plan=plan_name, pcp_size=pcp_size, dcp_size=dcp_size):
                    workers = [
                        make_worker(
                            self,
                            kv_cache_config=plan,
                            num_layers=2,
                            use_layerwise=True,
                            use_mla=True,
                            extra_config={"backend": "memcache"},
                            tp_size=2,
                            tp_rank=tp_rank,
                            pcp_size=pcp_size,
                            pcp_rank=pcp_rank,
                            dcp_size=dcp_size,
                            dcp_rank=pcp_rank if dcp_size == pcp_size else pcp_rank * 2 + tp_rank,
                        )
                        for pcp_rank in range(pcp_size)
                        for tp_rank in range(2)
                    ]
                    first = workers[0]
                    with patch.object(first.layerwise_backend, "create_scheduler_client", return_value=MagicMock()):
                        scheduler = create_kv_pool_scheduler(first.vllm_config, True, first.kv_cache_config)
                    for group_id in (0, 1):
                        uses_mask = group_id == 1 and plan_name != "sharded_mamba"
                        writer_keys: list[str] = []
                        for w in workers:
                            if not w._is_layerwise_save_owner(group_id):
                                continue
                            keys = [w._make_layerwise_full_key(group_id, h) for h in hashes]
                            mask = w._layerwise_save_mask(keys, group_id)
                            self.assertIsNotNone(mask) if uses_mask else self.assertIsNone(mask)
                            writer_keys.extend(
                                keys if mask is None else (k for k, owned in zip(keys, mask, strict=True) if owned)
                            )
                        expected_keys = [
                            key for h in hashes for key in scheduler._make_layerwise_hit_check_keys(group_id, h)
                        ]
                        self.assertCountEqual(writer_keys, expected_keys)

    def test_non_align_sharded_mamba_save_ownership_respects_write_role(self):
        spec = LegacyMambaSpec(block_size=16, shapes=((8,),), dtypes=(torch.float32,), mamba_cache_mode="all")
        plan = SimpleNamespace(kv_cache_groups=[KVCacheGroupSpec(["model.layers.0.attn"], spec)])
        for tp_size, tp_rank, pcp_size, pcp_rank in ((2, 1, 1, 0), (1, 0, 2, 1)):
            worker = make_worker(
                self,
                kv_cache_config=plan,
                num_layers=1,
                use_layerwise=True,
                use_mla=True,
                tp_size=tp_size,
                tp_rank=tp_rank,
                pcp_size=pcp_size,
                pcp_rank=pcp_rank,
            )
            self.assertFalse(worker.group_uses_align_state[0])
            for kv_role, save_decode_cache, expected in (
                ("kv_producer", False, True),
                ("kv_both", False, True),
                ("kv_consumer", False, False),
                ("kv_consumer", True, True),
            ):
                with self.subTest(tp_rank=tp_rank, pcp_rank=pcp_rank, role=kv_role, save_decode=save_decode_cache):
                    worker.kv_role = kv_role
                    worker.save_decode_cache = save_decode_cache
                    self.assertEqual(worker._is_layerwise_save_owner(0), expected)

    def test_single_mamba_group_uses_pcp_state_shards(self):
        plan = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["model.layers.0.attn"],
                    LegacyMambaSpec(
                        block_size=16,
                        shapes=((8,),),
                        dtypes=(torch.float32,),
                        mamba_cache_mode="align",
                    ),
                )
            ]
        )
        for use_layerwise in (False, True):
            with self.subTest(use_layerwise=use_layerwise):
                worker = make_worker(
                    self,
                    kv_cache_config=plan,
                    num_layers=1,
                    use_layerwise=use_layerwise,
                    pcp_size=2,
                    pcp_rank=1,
                )
                self.assertFalse(worker.use_hybrid)
                self.assertEqual(worker.sharded_mamba_group_ids, {0})
                self.assertEqual(worker.metadata[0].head_or_tp_rank, 0 if use_layerwise else 1)
                self.assertEqual(worker.get_group_tp_size(0), 2)

    def test_dspark_draft_pool_exclusion_requires_layerwise_reuse(self):
        target_names = [f"model.layers.{index}.attn" for index in range(4)]
        draft_names = [f"draft.layers.{index}.attn" for index in range(4, 6)]
        target = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=4, dtype=torch.int8)
        draft = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=4, dtype=torch.bfloat16)
        config = SimpleNamespace(
            num_blocks=2,
            prefix_cache_retention_interval=0,
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=target_names + draft_names,
                    kv_cache_spec=UniformTypeKVCacheSpecs(
                        block_size=16,
                        kv_cache_specs=dict.fromkeys(target_names, target) | dict.fromkeys(draft_names, draft),
                    ),
                ),
            ],
            dspark_draft_layer_names=tuple(draft_names),
        )
        # Match the actual shared, 2 MiB-aligned kernel cache allocation.
        alignment = 2 * 1024 * 1024
        backing = torch.zeros(alignment + 4096, dtype=torch.uint8)
        cursor = -backing.data_ptr() % alignment

        def cache(dtype):
            nonlocal cursor
            byte_count = 128 * torch.empty((), dtype=dtype).element_size()
            tensor = backing[cursor : cursor + byte_count].view(dtype).reshape(2, 16, 1, 4)
            cursor += byte_count
            return tensor

        caches = {
            name: (cache(spec.dtype), cache(spec.dtype))
            for names, spec in ((draft_names, draft), (target_names, target))
            for name in names
        }
        cases: list[tuple[bool, dict[str, object], bool]] = [
            (True, {"backend": "memcache", "layerwise_num_shared_buffers": 1}, True),
            (True, {"backend": "memcache"}, False),
            (True, {"backend": "memcache", "layerwise_num_shared_buffers": 6}, False),
            (True, {"backend": "memcache", "layerwise_independent_layers": "all"}, False),
            (True, {"backend": "mooncake"}, False),
            (False, {"backend": "memcache", "layerwise_num_shared_buffers": 1}, False),
        ]
        for use_layerwise, extra_config, reuse in cases:
            with self.subTest(use_layerwise=use_layerwise, extra_config=extra_config):
                config.kv_transfer_config = None
                if reuse:
                    layout = SimpleNamespace(
                        prefetch_layer_map={2: (1,), 3: (2,)},
                        has_layer_reuse=True,
                        num_prefetch_layers=1,
                        cache_layer_indices={name: layer for layer, name in enumerate(target_names + draft_names)},
                        reused_cache_names=frozenset(target_names[1:]),
                    )
                    config.kv_transfer_config = SimpleNamespace(
                        kv_connector_extra_config={"_layerwise_reuse_layout": layout}
                    )
                worker = make_worker(
                    self,
                    num_layers=4,
                    num_hidden_layers=4,
                    use_layerwise=use_layerwise,
                    extra_config=extra_config,
                    kv_cache_config=config,
                )
                self.assertEqual(worker.cacheable_group_ids, [0])
                self.assertEqual(getattr(worker, "layerwise_offload", False), reuse)
                self.assertEqual(getattr(worker, "prefetch_layer_map", {}), {2: (1,), 3: (2,)} if reuse else {})
                if use_layerwise:
                    expected_draft_start = 4 if not reuse else None
                    self.assertEqual(worker._dflash_draft_start_layer, expected_draft_start)
                if reuse:
                    self.assertEqual(worker._reused_layers_by_group, {0: {1, 2, 3}})
                worker._transfer_threads_started = True
                worker.register_kv_caches(caches)
                self.assertEqual(set(worker.kv_caches), set(target_names) if reuse else set(caches))
                self.assertEqual(worker.group_num_layers, {0: 4 if reuse else 6})
                self.assertTrue(set(draft_names) <= caches.keys())  # Caller-owned caches remain intact.

        # Adding same-spec draft layers must not turn a non-reused target
        # layout into scratch reuse: allocation keeps those draft pages private.
        config.kv_cache_groups = [
            KVCacheGroupSpec(layer_names=target_names + draft_names, kv_cache_spec=target),
        ]
        worker = make_worker(
            self,
            num_layers=4,
            num_hidden_layers=4,
            use_layerwise=True,
            extra_config={"backend": "memcache", "layerwise_num_shared_buffers": 3},
            kv_cache_config=config,
        )
        self.assertFalse(worker.layerwise_offload)
        self.assertEqual(worker._dspark_draft_layer_names, set())
        self.assertEqual(worker.num_layers, 6)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.threading.Event")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.KVCacheStoreRecvingThread")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.KVCacheStoreSendingThread")
    def test_replica_keys_geometry_and_thread_ownership(self, send_thread, recv_thread, event):
        for pcp_size, dcp_size in ((1, 1), (2, 1), (4, 1), (1, 2)):
            for pcp_rank in range(pcp_size):
                with self.subTest(pcp_size=pcp_size, pcp_rank=pcp_rank, dcp_size=dcp_size):
                    worker = make_worker(
                        self,
                        kv_role="kv_both",
                        pcp_size=pcp_size,
                        pcp_rank=pcp_rank,
                        dcp_size=dcp_size,
                        tp_size=dcp_size,
                        extra_config={"load_async": True},
                    )
                    self.assertEqual(worker.grouped_block_size, [16 * dcp_size])
                    self.assertEqual(worker.hash_block_size, 16 * dcp_size)
                    key = worker.token_database._make_key_by_hash("h0").to_string()
                    self.assertEqual(
                        key,
                        "llama-7b@dcp:0@head_or_tp_rank:0@pp_rank:0@group:0@cache_role:kv@cache_family:default@h0",
                    )
                    worker._start_kv_transfer_threads()
                    self.assertEqual(send_thread.call_args.args[5], pcp_rank)
                    self.assertEqual(send_thread.call_args.args[6], pcp_size)
                    self.assertEqual(recv_thread.call_args.args[3], worker.tp_rank)
                    self.assertIs(recv_thread.call_args.args[1], worker.token_database)
                    self.doCleanups()

        with self.subTest(layout="hisparse"):
            worker = make_worker(
                self,
                kv_role="kv_both",
                pcp_size=2,
                pcp_rank=1,
                tp_size=4,
                tp_rank=2,
                extra_config={"load_async": True},
            )
            worker.kv_cache_config.hisparse_host_num_blocks = 8
            worker._start_kv_transfer_threads()
            self.assertEqual(recv_thread.call_args.args[3], 6)


class TestDFlashLayerwiseKV(unittest.TestCase):
    def make_worker(
        self, kv_role="kv_both", reuse=False, dspark=False, separate_groups=False, backend="memcache", draft_names=None
    ):
        target_names = [f"model.layers.{layer}.attn" for layer in range(4)]
        if draft_names is None:
            draft_names = [f"draft.layers.{layer}.attn" for layer in range(4, 6)]
        spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32)
        plan = SimpleNamespace(
            kv_cache_groups=(
                [KVCacheGroupSpec(target_names, spec), KVCacheGroupSpec(draft_names, spec)]
                if separate_groups
                else [KVCacheGroupSpec(target_names + draft_names, spec)]
            ),
            prefix_cache_retention_interval=None,
        )
        setattr(plan, "dspark_draft_layer_names" if dspark else "dflash_draft_layer_names", tuple(draft_names))
        if reuse:
            layout = SimpleNamespace(
                prefetch_layer_map={2: (1,), 3: (2,)},
                has_layer_reuse=True,
                num_prefetch_layers=1,
                cache_layer_indices={name: layer for layer, name in enumerate(target_names + draft_names)},
                reused_cache_names=frozenset(target_names[1:]),
            )
            plan.kv_transfer_config = SimpleNamespace(kv_connector_extra_config={"_layerwise_reuse_layout": layout})
        worker = make_worker(
            self,
            num_layers=4,
            num_hidden_layers=4,
            use_layerwise=True,
            kv_role=kv_role,
            extra_config=(
                {"backend": "mooncake"}
                if backend == "mooncake"
                else {"backend": "memcache", "layerwise_num_shared_buffers": 6 if dspark else 1}
            ),
            kv_cache_config=plan,
        )
        worker.kv_recv_thread = MagicMock()
        worker.kv_send_thread = MagicMock(request_queue=queue.Queue())
        worker.layer_load_finished_events = [threading.Event() for _ in range(6)]
        worker.layer_save_finished_events = [threading.Event() for _ in range(6)]
        worker.sync_save_events = [MagicMock() for _ in range(6)]
        return worker

    def test_draft_layers_are_persistent_and_outside_target_reuse(self):
        worker = self.make_worker(reuse=True)
        self.assertEqual(worker.num_layers, 6)
        self.assertEqual(worker._dflash_draft_start_layer, 4)
        self.assertEqual(worker.prefetch_layer_map, {2: (1,), 3: (2,)})
        self.assertEqual(worker._reused_layers_by_group, {0: {1, 2, 3}})
        worker.layer_load_tasks = [[object()] for _ in range(6)]
        worker.current_layer = worker.next_layer_to_submit = 3
        worker._submit_ready_layer_loads()
        self.assertEqual([call.args[0].layer_id for call in worker.kv_recv_thread.add_request.call_args_list], [3])
        worker.current_layer = 4
        worker._submit_ready_layer_loads()
        self.assertEqual([call.args[0].layer_id for call in worker.kv_recv_thread.add_request.call_args_list], [3, 4])

    def test_draft_restore_and_save_follow_target_then_speculator(self):
        worker = self.make_worker()
        metadata = AscendConnectorMetadata(set())
        connector = AscendStoreConnector.__new__(AscendStoreConnector)
        connector.use_layerwise = connector.can_put = True
        connector.connector_worker = worker
        connector.has_connector_metadata = lambda: True
        connector._get_connector_metadata = lambda: metadata
        # Target hooks advance only through the four target layers.
        for layer in range(4):
            connector.save_kv_layer(f"model.layers.{layer}.attn", None, None)
        self.assertEqual(worker.current_layer, 4)
        order = []
        worker.external_slot_release_waiter = lambda layer: order.append(("restore", layer))
        connector.finish_forward()
        self.assertEqual(order, [("restore", 4), ("restore", 5)])
        self.assertEqual(worker.current_layer, 4)
        self.assertEqual([event.record.call_count for event in worker.sync_save_events], [1, 1, 1, 1, 0, 0])
        # Draft attention hooks must not transfer context KV a second time.
        for name in worker.dflash_draft_layer_names:
            connector.wait_for_layer_load(name)
            connector.save_kv_layer(name, None, None)
        self.assertEqual(worker.current_layer, 4)
        order.append(("speculator", None))
        with patch.object(
            worker, "_wait_for_final_layer_save", side_effect=lambda *args: order.append(("drain", None))
        ):
            connector.wait_for_save()
        self.assertEqual(order[-2:], [("speculator", None), ("drain", None)])
        self.assertEqual([event.record.call_count for event in worker.sync_save_events], [1] * 6)
        self.assertEqual(worker.current_layer, 6)
        connector.wait_for_save()
        self.assertEqual(order.count(("drain", None)), 1)

    def test_dspark_draft_save_follows_speculator(self):
        for backend in ("memcache", "mooncake"):
            with self.subTest(backend=backend):
                worker = self.make_worker(dspark=True, backend=backend)
                self.assertEqual(
                    worker.dflash_draft_layer_names, frozenset({"draft.layers.4.attn", "draft.layers.5.attn"})
                )
                self.assertEqual(worker._dspark_draft_layer_names, set())
                self.assertEqual(worker._dflash_draft_start_layer, 4)
                self.assertEqual(worker.num_layers, 6)
                metadata = AscendConnectorMetadata(set())
                connector = AscendStoreConnector.__new__(AscendStoreConnector)
                connector.use_layerwise = connector.can_put = True
                connector.connector_worker = worker
                connector.has_connector_metadata = lambda: True
                connector._get_connector_metadata = lambda metadata=metadata: metadata
                for layer in range(4):
                    connector.save_kv_layer(f"model.layers.{layer}.attn", None, None)
                self.assertEqual(worker.current_layer, 4)
                connector.finish_forward()
                self.assertEqual(worker.current_layer, 4)
                for name in worker.dflash_draft_layer_names:
                    connector.wait_for_layer_load(name)
                    connector.save_kv_layer(name, None, None)
                self.assertEqual(worker.current_layer, 4)
                if backend == "memcache":
                    self.assertEqual([event.record.call_count for event in worker.sync_save_events], [1, 1, 1, 1, 0, 0])
                with patch.object(worker, "_wait_for_final_layer_save") as drain:
                    connector.wait_for_save()  # Called after speculator.propose writes draft KV.
                    connector.wait_for_save()
                self.assertEqual(worker.current_layer, 6)
                if backend == "memcache":
                    self.assertEqual([event.record.call_count for event in worker.sync_save_events], [1] * 6)
                drain.assert_called_once()

    def test_dspark_draft_in_separate_group_saves_after_speculator(self):
        for backend in ("memcache", "mooncake"):
            with self.subTest(backend=backend):
                worker = self.make_worker(dspark=True, separate_groups=True, backend=backend)
                self.assertEqual(worker._groups_for_layerwise_transfer(3), [(0, 3)])
                self.assertEqual(worker._groups_for_layerwise_transfer(4), [(1, 0)])
                self.assertEqual(worker._groups_for_layerwise_transfer(5), [(1, 1)])
                worker.layer_save_tasks[4] = [LayerTransferTask(layer_id=4, block_ranges=[], group_id=1)]
                worker.layer_save_tasks[5] = [LayerTransferTask(layer_id=5, block_ranges=[], group_id=1)]
                metadata = AscendConnectorMetadata(set())
                for _ in range(4):
                    worker.save_kv_layer(metadata)
                self.assertEqual(worker.current_layer, 4)
                worker.load_dflash_draft_kv()
                if backend == "memcache":
                    self.assertEqual([event.record.call_count for event in worker.sync_save_events], [1, 1, 1, 1, 0, 0])
                worker.kv_send_thread.add_request.assert_not_called()
                with patch.object(worker, "_wait_for_final_layer_save") as drain:
                    worker.save_dflash_draft_kv(metadata)
                calls = worker.kv_send_thread.add_request.call_args_list
                self.assertEqual(
                    [(call.args[0][0].group_id, call.args[0][0].layer_id) for call in calls], [(1, 4), (1, 5)]
                )
                if backend == "memcache":
                    self.assertEqual([event.record.call_count for event in worker.sync_save_events], [1] * 6)
                self.assertEqual(worker.current_layer, 6)
                drain.assert_called_once()

    def test_dspark_swa_cache_defers_attention_callbacks(self):
        draft_names = [f"draft.layers.{layer}.self_attn.swa_cache" for layer in range(4, 6)]
        worker = self.make_worker(dspark=True, draft_names=draft_names)
        metadata = AscendConnectorMetadata(set())
        connector = AscendStoreConnector.__new__(AscendStoreConnector)
        connector.use_layerwise = connector.can_put = True
        connector.connector_worker = worker
        connector.has_connector_metadata = lambda: True
        connector._get_connector_metadata = lambda: metadata
        connector._loaded_layer = None
        connector._mamba_state = None
        for layer in range(4):
            connector.save_kv_layer(f"model.layers.{layer}.self_attn.attn", None, None)
        connector.finish_forward()
        with patch.object(worker, "wait_for_layer_load") as load:
            for name in draft_names:
                callback_name = name.removesuffix(".swa_cache") + ".attn"
                connector.wait_for_layer_load(callback_name)
                connector.save_kv_layer(callback_name, None, None)
            load.assert_not_called()
        self.assertEqual(worker.current_layer, 4)
        self.assertEqual([event.record.call_count for event in worker.sync_save_events], [1, 1, 1, 1, 0, 0])
        with patch.object(worker, "_wait_for_final_layer_save") as drain:
            connector.wait_for_save()
            connector.wait_for_save()
        self.assertEqual(worker.current_layer, 6)
        self.assertEqual([event.record.call_count for event in worker.sync_save_events], [1] * 6)
        drain.assert_called_once()

    def test_load_only_restores_draft_without_saving(self):
        worker = self.make_worker(kv_role="kv_consumer")
        worker.current_layer = worker.next_layer_to_submit = 4
        restored: list[int] = []
        worker.external_slot_release_waiter = restored.append
        worker.load_dflash_draft_kv()
        worker.save_dflash_draft_kv(AscendConnectorMetadata(set()))
        self.assertEqual(restored, [4, 5])
        self.assertFalse(worker._dflash_save_pending)
        self.assertTrue(all(event.record.call_count == 0 for event in worker.sync_save_events))

    def test_no_forward_skips_draft_transfers(self):
        worker = self.make_worker()
        with patch.object(worker, "wait_for_layer_load") as load:
            worker.load_dflash_draft_kv()
        load.assert_not_called()
        self.assertFalse(worker._dflash_save_pending)
        worker.current_layer = 1
        with self.assertRaisesRegex(RuntimeError, "Target KV hooks"):
            worker.load_dflash_draft_kv()

    def test_dspark_saves_after_propose_with_or_without_query_hooks(self):
        for num_speculative_tokens in (0, 7):
            with self.subTest(num_speculative_tokens=num_speculative_tokens):
                worker = self.make_worker(
                    dspark=True,
                    draft_names=[f"draft.layers.{layer}.self_attn.swa_cache" for layer in range(4, 6)],
                )
                sender = MagicMock(spec=KVCacheStoreLayerSendingThread)
                worker.kv_send_thread = sender
                sender.build_shared_data.return_value = SharedBlockData(
                    block_ids_arr=np.asarray([0, 1]),
                    block_gvas_arr=np.asarray([100, 200]),
                    req_ids=["r1"],
                    is_last_chunks=[True],
                    save_keys=["key0", "key1"],
                )
                metadata = AscendConnectorMetadata(set())
                connector = AscendStoreConnector.__new__(AscendStoreConnector)
                connector.use_layerwise = connector.can_put = True
                connector.connector_worker = worker
                connector._loaded_layer = None
                connector._mamba_state = None
                connector.has_connector_metadata = lambda: True
                connector._get_connector_metadata = MagicMock(return_value=metadata)
                worker.layer_save_tasks = [[LayerTransferTask(layer_id=layer, block_ranges=[])] for layer in range(6)]
                worker._build_shared_save_data()
                for layer in range(4):
                    connector.save_kv_layer(f"model.layers.{layer}.attn", None, None)
                connector.finish_forward()
                with patch.object(worker, "_wait_for_final_layer_save"):
                    if num_speculative_tokens:
                        # DSpark attention and its SWA cache use different names.
                        with patch.object(worker, "wait_for_layer_load") as load:
                            for layer in range(4, 6):
                                name = f"draft.layers.{layer}.self_attn.attn"
                                connector.wait_for_layer_load(name)
                                connector.save_kv_layer(name, None, None)
                            load.assert_not_called()
                    self.assertEqual(worker.kv_send_thread.add_request.call_count, 4)
                    connector.wait_for_save()
                    connector.wait_for_save()
                submitted = [call.args[0][0] for call in worker.kv_send_thread.add_request.call_args_list]
                self.assertEqual([task.layer_id for task in submitted], list(range(6)))
                self.assertEqual(submitted[-1].write_finish_keys, ["key0", "key1"])
                self.assertEqual([event.record.call_count for event in worker.sync_save_events], [1] * 6)
                # Exercise the actual sender publication path, mocking device I/O.
                order: list[str] = []
                sender.save_disabled = threading.Event()
                sender.sync_save_events = worker.sync_save_events
                sender.write_results = {}
                builder = MagicMock()
                builder.build_addrs.return_value = LayerBatchReqMeta(
                    req_ids=["r1"],
                    layer_id=0,
                    addr_array=np.asarray([10, 20]),
                    size_array=np.asarray([16, 16]),
                    gvas_array=np.asarray([100, 200]),
                )
                sender.group_builders = [builder]
                sender._batch_copy = MagicMock(side_effect=lambda *args, order=order: order.append("copy") or 0)
                sender.m_store = MagicMock()
                sender.m_store.batch_write_finish.side_effect = lambda *args, order=order: (
                    order.append("finish") or [0, 0]
                )
                for task in submitted:
                    self.assertTrue(KVCacheStoreLayerSendingThread._copy_gva_layers(sender, [task]))
                self.assertEqual(order, ["copy"] * 6 + ["finish"])
                sender.m_store.batch_write_finish.assert_called_once_with(["key0", "key1"], [0, 0])
                self.doCleanups()

    def test_dspark_companion_cache_keeps_draft_ownership(self):
        worker = self.make_worker(dspark=True)
        self.assertEqual(worker.dflash_draft_layer_indices, frozenset({4, 5}))
        worker.configure_dspark_prefix_cache(MagicMock())
        self.assertIsNone(worker._dflash_draft_start_layer)
        self.assertFalse(worker.dflash_draft_layer_indices)
        self.assertEqual(worker.num_layers, 4)

    def test_dspark_no_forward_and_load_only_do_not_save(self):
        worker = self.make_worker(kv_role="kv_consumer", dspark=True)
        with patch.object(worker, "wait_for_layer_load") as load:
            worker.load_dflash_draft_kv()
            load.assert_not_called()
        self.assertFalse(worker._dflash_save_pending)
        worker.current_layer = worker.next_layer_to_submit = 4
        restored: list[int] = []
        worker.external_slot_release_waiter = restored.append
        worker.load_dflash_draft_kv()
        worker.save_dflash_draft_kv(AscendConnectorMetadata(set()))
        self.assertEqual(restored, [4, 5])
        worker.kv_send_thread.add_request.assert_not_called()
        self.assertTrue(all(event.record.call_count == 0 for event in worker.sync_save_events))

    def test_dspark_reuse_keeps_draft_outside_ordinary_pool(self):
        worker = self.make_worker(dspark=True, reuse=True)
        self.assertIsNone(worker._dflash_draft_start_layer)
        self.assertFalse(worker.dflash_draft_layer_indices)
        self.assertEqual(worker.num_layers, 4)


class TestLayerwiseAttentionSave(unittest.TestCase):
    def test_memcache_early_save_uses_pp_local_tail_and_submits_once(self):
        full_spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32)
        gdn_spec = LegacyMambaSpec(
            block_size=16, shapes=((8,), (8,)), dtypes=(torch.float32, torch.float32), mamba_cache_mode="align"
        )
        cases = {
            # layer ID, tail spec, has save tasks, enters window, early save
            "non_tail": (0, full_spec, True, True, False),
            "tail_window": (1, full_spec, True, True, True),
            "tail_without_window": (1, full_spec, True, False, False),
            "tail_gdn": (1, gdn_spec, True, True, False),
            "tail_no_tasks": (1, full_spec, False, True, False),
        }
        for name, (layer_id, tail_spec, has_tasks, enters_window, early) in cases.items():
            with self.subTest(name=name):
                plan = SimpleNamespace(
                    kv_cache_groups=[
                        KVCacheGroupSpec(["model.layers.2.attn"], full_spec),
                        KVCacheGroupSpec(["model.layers.3.attn"], tail_spec),
                    ],
                    prefix_cache_retention_interval=None,
                )
                worker = make_worker(
                    self,
                    num_layers=2,
                    pp_rank=1,
                    pp_partition=(2, 2),
                    use_layerwise=True,
                    kv_cache_config=plan,
                    extra_config={"backend": "memcache"},
                    enforce_eager=True,
                )
                # Distinguish the PP transfer extent from the worker's total layer count.
                self.assertEqual(worker.layerwise_key_layers, 2)
                worker.num_layers = 3
                worker.current_layer = layer_id
                worker._attention_saved_layers = set()
                worker.sync_save_events = [MagicMock(), MagicMock()]
                worker.layer_load_finished_events = [threading.Event(), threading.Event()]
                worker.layer_save_finished_events = [threading.Event(), threading.Event()]
                worker.kv_recv_thread = MagicMock()
                worker.kv_send_thread = MagicMock()
                worker._submit_ready_layer_loads = MagicMock()
                worker._wait_for_final_layer_save = MagicMock()
                tasks = [SimpleNamespace(block_ranges=[])] if has_tasks else []
                worker.layer_save_tasks[layer_id] = tasks
                save_event = worker.sync_save_events[layer_id]

                with (
                    patch.object(torch.npu, "Event"),
                    patch.object(torch.npu, "current_stream"),
                    patch(
                        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker.reset_attention_load_gate",
                        reset_attention_load_gate,
                    ),
                ):
                    worker.wait_for_layer_load()
                    record_attention_load_kv()
                    save_event.record.assert_not_called()
                    worker.kv_send_thread.add_request.assert_not_called()
                    if enters_window:
                        with attention_transfer_window():
                            self.assertEqual(worker.kv_send_thread.add_request.call_count, int(early))
                    worker.save_kv_layer(AscendConnectorMetadata(set()))

                save_event.record.assert_called_once()
                if has_tasks:
                    worker.kv_send_thread.add_request.assert_called_once_with(tasks)
                else:
                    worker.kv_send_thread.add_request.assert_not_called()
                    self.assertTrue(worker.layer_save_finished_events[layer_id].is_set())
                worker._wait_for_final_layer_save.assert_not_called()
                self.assertEqual(worker._attention_saved_layers, {layer_id})
                worker.wait_for_previous_save()
                worker._wait_for_final_layer_save.assert_called_once_with(2)
                self.assertFalse(worker._attention_saved_layers)

    def make_worker(self):
        plan = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroupSpec(
                    [f"model.layers.{layer}.attn"],
                    FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32),
                )
                for layer in range(2)
            ],
            prefix_cache_retention_interval=None,
        )
        worker = make_worker(self, use_layerwise=True, kv_cache_config=plan)
        worker.kv_send_thread = MagicMock(request_queue=queue.Queue())
        worker.kv_recv_thread = MagicMock(request_queue=queue.Queue())
        return worker

    def test_block_key_put_starts_only_at_layer_save(self):
        worker = self.make_worker()
        worker.use_block_key_layerwise = True
        worker.block_key_hybrid = True
        worker.next_layer_to_submit = 1
        worker.layer_save_tasks[0] = [SimpleNamespace(block_ranges=[], layer_id=0)]
        worker.layer_load_finished_events = [threading.Event(), threading.Event()]
        worker.layer_save_finished_events = [threading.Event(), threading.Event()]
        worker.sync_save_events = [MagicMock(), MagicMock()]
        events = []
        worker.sync_save_events[0].record.side_effect = lambda: events.append("record")
        worker.kv_send_thread.add_request.side_effect = lambda _tasks: events.append("submit")
        with (
            patch.object(worker, "_submit_ready_layer_loads"),
            patch.object(worker, "_check_hybrid_load_errors"),
            patch.object(worker, "_finish_attention_window", side_effect=lambda: events.append("finish")),
        ):
            worker.wait_for_layer_load()
            self.assertEqual(events, [])
            self.assertEqual(worker.current_layer, 0)
            worker.save_kv_layer(AscendConnectorMetadata(set()))

        self.assertEqual(events, ["record", "submit", "finish"])
        self.assertIn(0, worker._attention_saved_layers)
        self.assertEqual(worker.current_layer, 1)

    def test_recurrent_layer_does_not_submit_before_layer_save(self):
        worker = self.make_worker()
        worker.block_key_hybrid = True
        worker._recurrent_layers = {0}
        worker.next_layer_to_submit = 1
        worker.layer_load_finished_events = [threading.Event(), threading.Event()]
        worker.layer_save_finished_events = [threading.Event(), threading.Event()]
        worker.sync_save_events = [MagicMock(), MagicMock()]
        with (
            patch.object(worker, "_submit_ready_layer_loads"),
            patch.object(worker, "_check_hybrid_load_errors"),
            patch.object(worker, "_finish_attention_window"),
        ):
            worker.wait_for_layer_load()
            self.assertNotIn(0, worker._attention_saved_layers)
            worker.save_kv_layer(AscendConnectorMetadata(set()))

        worker.sync_save_events[0].record.assert_called_once_with()
        self.assertIn(0, worker._attention_saved_layers)

    def test_gva_submits_at_layer_save_and_records_readiness(self):
        worker = self.make_worker()
        worker.use_layerwise_transfer = True
        worker.use_block_key_layerwise = False
        worker.block_key_hybrid = False
        worker.layer_save_tasks[0] = [SimpleNamespace(block_ranges=[], layer_id=0)]
        worker.layer_save_finished_events = [threading.Event(), threading.Event()]
        worker.sync_save_events = [MagicMock(), MagicMock()]
        worker.sync_save_events[0].record.assert_not_called()
        worker.kv_send_thread.add_request.assert_not_called()
        self.assertEqual(worker.current_layer, 0)
        worker.save_kv_layer(AscendConnectorMetadata(set()))
        worker.sync_save_events[0].record.assert_called_once_with()
        worker.kv_send_thread.add_request.assert_called_once_with(worker.layer_save_tasks[0])
        self.assertEqual(worker.current_layer, 1)

    def test_layer_save_without_put_records_readiness_before_completion(self):
        worker = self.make_worker()
        worker.block_key_hybrid = False
        worker.layer_save_tasks[0] = []
        worker.layer_save_finished_events = [threading.Event(), threading.Event()]
        worker.sync_save_events = [MagicMock(), MagicMock()]
        worker.sync_save_events[0].record.side_effect = lambda: self.assertFalse(
            worker.layer_save_finished_events[0].is_set()
        )

        worker.save_kv_layer(AscendConnectorMetadata(set()))

        worker.sync_save_events[0].record.assert_called_once_with()
        self.assertTrue(worker.layer_save_finished_events[0].is_set())
        worker.kv_send_thread.add_request.assert_not_called()
        self.assertEqual(worker.current_layer, 1)

    def test_gva_reuse_waits_for_put_completion_and_layer_end_event(self):
        receiver = object.__new__(KVCacheStoreLayerRecvingThread)
        receiver.layer_save_finished_events = [threading.Event()]
        calls = []
        receiver.sync_save_events = [MagicMock()]
        receiver.sync_save_events[0].synchronize.side_effect = lambda: calls.append("layer_end")
        receiver.external_slot_release_waiter = lambda _source: calls.append("release")
        receiver.save_failure_checker = None
        receiver._wait_for_event = MagicMock(side_effect=lambda event, *_: event.wait(0))
        load = LayerLoadTask((0,), [], 1)

        self.assertFalse(receiver._wait_for_reuse_saves(load))
        self.assertEqual(calls, [])
        receiver.layer_save_finished_events[0].set()
        self.assertTrue(receiver._wait_for_reuse_saves(load))
        self.assertEqual(calls, ["layer_end", "release"])

    def test_layer_save_submits_without_cache_written_notification(self):
        worker = self.make_worker()
        worker.block_key_hybrid = True
        worker.layer_save_finished_events = [threading.Event(), threading.Event()]
        worker.sync_save_events = [MagicMock(), MagicMock()]
        with patch.object(worker, "_finish_attention_window"):
            worker.save_kv_layer(AscendConnectorMetadata(set()))
        worker.sync_save_events[0].record.assert_called_once_with()
        self.assertIn(0, worker._attention_saved_layers)
        self.assertEqual(worker.current_layer, 1)

    def test_memcache_tail_save_starts_at_attention_window(self):
        cases = ((True, False, True), (True, True, True), (True, False, False), (False, False, True))
        for eager, recurrent, enters_window in cases:
            with self.subTest(eager=eager, recurrent=recurrent, enters_window=enters_window):
                worker = make_worker(
                    self, extra_config={"backend": "memcache"}, use_layerwise=True, enforce_eager=eager
                )
                worker._recurrent_layers = {1} if recurrent else set()
                worker.layer_load_finished_events = [threading.Event(), threading.Event()]
                worker.layer_save_finished_events = [threading.Event(), threading.Event()]
                worker.sync_save_events = [MagicMock(), MagicMock()]
                worker.kv_recv_thread = MagicMock()
                worker.kv_send_thread = MagicMock()
                worker._wait_for_final_layer_save = MagicMock()
                tasks = [[SimpleNamespace(block_ranges=[], layer_id=layer)] for layer in range(2)]
                worker.layer_save_tasks = tasks
                worker.kv_send_thread.add_request.side_effect = lambda tasks, events=worker.sync_save_events: events[
                    tasks[0].layer_id
                ].record.assert_called_once()
                meta = AscendConnectorMetadata(set())
                with (
                    patch.object(torch.npu, "Event"),
                    patch.object(torch.npu, "current_stream"),
                    patch(
                        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker.reset_attention_load_gate",
                        reset_attention_load_gate,
                    ),
                ):
                    for layer_id in range(2):
                        worker.wait_for_layer_load()
                        record_attention_load_kv()
                        self.assertEqual(worker.kv_send_thread.add_request.call_count, layer_id)
                        worker.sync_save_events[layer_id].record.assert_not_called()
                        if enters_window:
                            for _ in range(2):
                                with attention_transfer_window():
                                    early = layer_id == 1 and eager and not recurrent
                                    self.assertEqual(worker.kv_send_thread.add_request.call_count, layer_id + early)
                                    if early:
                                        worker.sync_save_events[layer_id].record.assert_called_once()
                        worker.save_kv_layer(meta)
                        self.assertEqual(worker.current_layer, layer_id + 1)
                        worker.sync_save_events[layer_id].record.assert_called_once()
                self.assertEqual(worker.kv_send_thread.add_request.call_args_list, [call(task) for task in tasks])
                self.doCleanups()

    def test_single_group_recurrent_layer_keeps_post_compute_save(self):
        plan = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["model.layers.7.attn"],
                    LegacyMambaSpec(
                        block_size=16,
                        shapes=((8,), (8,)),
                        dtypes=(torch.float32, torch.float32),
                        mamba_cache_mode="align",
                    ),
                )
            ]
        )
        plan.prefix_cache_retention_interval = None
        worker = make_worker(self, num_layers=1, use_layerwise=True, kv_cache_config=plan)
        worker.kv_recv_thread = MagicMock()
        worker.layer_load_finished_events = [threading.Event()]
        worker.wait_for_layer_load()
        self.assertFalse(worker.use_hybrid)
        self.assertEqual(worker._recurrent_layers, {0})

    def test_pp_maps_global_mamba_layer_to_local_post_compute_save(self):
        from vllm_ascend.core.kv_cache_compat import UniformTypeKVCacheSpecs

        full_spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32)
        mamba_spec = LegacyMambaSpec(
            block_size=16,
            shapes=((8,), (8,)),
            dtypes=(torch.float32, torch.float32),
            mamba_cache_mode="align",
        )
        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped):
                groups = []
                for layer, spec in zip((2, 3), (full_spec, mamba_spec), strict=True):
                    layer_name = f"model.layers.{layer}.attn"
                    group_spec = UniformTypeKVCacheSpecs.from_specs({layer_name: spec}) if wrapped else spec
                    groups.append(KVCacheGroupSpec([layer_name], group_spec))
                worker = make_worker(
                    self,
                    num_layers=2,
                    use_layerwise=True,
                    kv_cache_config=SimpleNamespace(
                        kv_cache_groups=groups,
                        hash_block_size=16,
                        cache_hit_alignment_tokens=16,
                        prefix_cache_retention_interval=None,
                    ),
                    pp_rank=1,
                    pp_partition=(2, 2),
                )
                worker.kv_recv_thread = MagicMock()
                worker.layer_load_finished_events = [threading.Event(), threading.Event()]
                worker.sync_save_events = [MagicMock(), MagicMock()]

                self.assertEqual(worker.pp_rank, 1)
                self.assertEqual(worker._global_to_local_layer, {2: 0, 3: 1})
                self.assertEqual(worker._recurrent_layers, {1})

                worker.wait_for_layer_load()

                worker.current_layer = 1
                worker.wait_for_layer_load()
                self.doCleanups()

    def test_backpressure_bounds_send_without_draining_prefetch(self):
        worker = self.make_worker()
        send_queue = worker.kv_send_thread.request_queue
        limit = worker.layerwise_backend.send_fence_backlog()
        for _ in range(limit + 1):
            send_queue.put(object())
        worker.kv_recv_thread.request_queue.put(object())
        finished = threading.Event()

        def fence():
            worker._finish_attention_window()
            finished.set()

        thread = threading.Thread(target=fence, daemon=True)
        thread.start()
        try:
            self.assertFalse(finished.wait(timeout=0.05))
            send_queue.get_nowait()
            send_queue.task_done()
            self.assertTrue(finished.wait(timeout=2))
            self.assertEqual(send_queue.unfinished_tasks, limit)
            self.assertEqual(worker.kv_recv_thread.request_queue.unfinished_tasks, 1)
        finally:
            while not send_queue.empty():
                send_queue.get_nowait()
                send_queue.task_done()
            thread.join(timeout=2)
        self.assertFalse(thread.is_alive())

    def test_empty_final_layer_still_waits_for_earlier_put(self):
        worker = self.make_worker()
        worker.current_layer = worker.num_layers - 1
        worker.sync_save_events = [MagicMock() for _ in range(worker.num_layers)]
        worker.layer_save_finished_events = [threading.Event() for _ in range(worker.num_layers)]
        send_queue = worker.kv_send_thread.request_queue
        send_queue.put(object())
        finished = threading.Event()
        worker.save_kv_layer(AscendConnectorMetadata(set()))
        self.assertEqual(worker._attention_saved_layers, {worker.num_layers - 1})

        def drain():
            worker.wait_for_previous_save()
            finished.set()

        thread = threading.Thread(target=drain, daemon=True)
        thread.start()
        try:
            self.assertFalse(finished.wait(timeout=0.05))
        finally:
            send_queue.get_nowait()
            send_queue.task_done()
            thread.join(timeout=2)
        self.assertTrue(finished.is_set())
        self.assertFalse(thread.is_alive())
        self.assertFalse(worker._attention_saved_layers)

    def test_send_failure_is_reported_at_attention_boundary(self):
        worker = self.make_worker()
        worker.kv_send_thread.raise_if_failed.side_effect = RuntimeError("send failed")
        with self.assertRaisesRegex(RuntimeError, "send failed"):
            worker._finish_attention_window()
        self.assertTrue(worker._layer_load_aborted.is_set())


class TestKVPPPoolWorker(unittest.TestCase):
    @patch.dict("os.environ", {"VLLM_PP_LAYER_PARTITION": "42,36"})
    def test_memcache_layerwise_prefix_hits_after_every_kvpp_owner_publishes(self):
        published: set[str] = set()
        block_hash = b"prefix"

        def publish(keys, statuses):
            published.update(keys)
            return statuses

        # Save PP0/PCP1 last so the scheduler can observe exactly one missing shard.
        stages = ((1, 42, 36), (0, 0, 42))
        for stage, start, num_layers in stages:
            names = [f"model.layers.{layer}.attn" for layer in range(start, start + num_layers)]
            spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32)
            caches = {name: torch.zeros((4, 16, 8)) for name in names}
            for rank in (0, 2, 3, 4, 5, 6, 7, 1):
                with self.subTest(stage=stage, rank=rank):
                    cache_config = SimpleNamespace(kv_cache_groups=[KVCacheGroupSpec(names, spec)], num_blocks=4)
                    worker = make_worker(
                        self,
                        use_mla=True,
                        use_kvpp=True,
                        pcp_rank=rank,
                        pcp_size=8,
                        pp_rank=stage,
                        pp_size=2,
                        pp_partition=[42, 36],
                        num_layers=num_layers,
                        kv_cache_config=cache_config,
                        use_layerwise=True,
                        extra_config={"backend": "memcache"},
                    )
                    self.addCleanup(worker.shutdown)
                    store = worker.m_store
                    store.batch_is_exist.side_effect = lambda keys: [int(key in published) for key in keys]
                    store.batch_alloc.return_value = [1 << 20]
                    store.store.batch_copy.return_value = 0
                    store.batch_write_finish.side_effect = publish
                    worker.register_kv_caches(caches)
                    request = ReqMeta(
                        req_id="req",
                        token_len_chunk=17,
                        save_end_token=16,
                        block_ids_by_group=[[1]],
                        block_ids_by_group_np=[np.asarray([1])],
                        block_hashes=[block_hash],
                        can_save=True,
                    )
                    metadata = AscendConnectorMetadata(preempted_req_ids=set())
                    metadata.add_request(request)
                    worker.prepare_layerwise_step(metadata)
                    if (stage, rank) == (0, 0):
                        self.assertFalse(worker.layer_save_tasks[6])  # PCP0 registers only layers 0 through 5.

                    if (stage, rank) == (0, 1):
                        with patch.object(worker.layerwise_backend, "create_scheduler_client", return_value=store):
                            scheduler = create_kv_pool_scheduler(worker.vllm_config, True, worker.kv_cache_config)
                        store.exists.side_effect = lambda keys: [int(key in published) for key in keys]
                        hit_request = SimpleNamespace(
                            request_id="hit", prompt_token_ids=[1] * 17, num_tokens=17, block_hashes=[block_hash]
                        )
                        self.assertEqual(len(published), 15)

                        # PCP1 owns layers 6 through 11 in PP0. Block publication until layer 11 is saved.
                        for _ in range(11):
                            worker.save_kv_layer(metadata)
                        events = worker.layer_save_finished_events
                        self.assertTrue(events[10].wait(timeout=5))
                        self.assertFalse(events[11].is_set())
                        store.batch_write_finish.assert_not_called()
                        self.assertEqual(scheduler.get_num_new_matched_tokens(hit_request, 0), (0, False))

                        worker.save_kv_layer(metadata)
                        self.assertTrue(events[11].wait(timeout=5))
                        self.assertFalse(events[41].is_set())
                        self.assertEqual(store.store.batch_copy.call_count, 6)
                        self.assertEqual(scheduler.get_num_new_matched_tokens(hit_request, 0), (16, False))
                        self.assertCountEqual(store.exists.call_args.args[0], published)

                    while worker.current_layer < num_layers:
                        worker.save_kv_layer(metadata)
                    worker.wait_for_previous_save()
                    owner_key = f"llama-7b@pp{stage}@{block_hash.hex()}@{rank}"
                    store.batch_write_finish.assert_called_once_with([owner_key], [0])
                    self.doCleanups()

    def test_load_completion_is_shared_and_reset_at_step_binding(self):
        worker = make_worker(self, tp_size=2, use_mla=True, use_kvpp=True, use_layerwise=True)
        worker._global_to_local_layer = {9: 0, 10: 1}
        worker.layer_load_tasks[0] = [MagicMock()]
        worker.layer_load_finished_events = [threading.Event(), threading.Event()]
        worker.layer_load_finished_events[0].set()
        worker.current_layer = 0
        worker.kv_recv_thread = MagicMock()
        worker.external_slot_release_waiter = None
        worker._submit_ready_layer_loads = MagicMock()
        worker._data_plane.finish_sessions = MagicMock()
        worker.wait_for_layer_load()
        # Both observers can see the same completion, in either order.
        worker.wait_for_layer_load_ready("model.layers.9.self_attn.attn")
        worker.wait_for_layer_load_ready("model.layers.9.self_attn.attn")
        self.assertTrue(worker.layer_load_finished_events[0].is_set())
        self.assertEqual(worker.current_layer, 0)
        # Non-owners have no tasks or signal to wait on.
        worker.wait_for_layer_load_ready("model.layers.10.self_attn.attn")
        worker.current_layer = 1
        worker._current_layerwise_last_chunk_req_ids = {"loaded-request"}
        worker.wait_for_layer_load()
        worker.kv_recv_thread.set_finished_request.assert_called_once_with("loaded-request")
        worker.process_layer_data = MagicMock()
        worker.prepare_layerwise_step(AscendConnectorMetadata(preempted_req_ids=set()))
        self.assertFalse(worker.layer_load_finished_events[0].is_set())
        self.assertEqual(worker.next_layer_to_submit, 0)

    def test_load_observer_surfaces_receive_failure(self):
        worker = make_worker(self, tp_size=2, use_mla=True, use_kvpp=True, use_layerwise=True)
        worker.layer_load_tasks[0] = [MagicMock()]
        worker.layer_load_finished_events = [threading.Event(), threading.Event()]
        worker.kv_recv_thread = MagicMock()
        worker.kv_recv_thread.raise_if_failed.side_effect = RuntimeError("receive failed")
        with self.assertRaisesRegex(RuntimeError, "receive failed"):
            worker.wait_for_layer_load_ready("model.layers.0.self_attn.attn")

    def test_load_observer_resolves_local_layer(self):
        cases: tuple[tuple[dict[int, int], int, bool], ...] = (
            ({9: 0, 10: 1}, 0, False),
            ({9: 0, 10: 1}, 11, False),
            ({}, 2, False),
            ({9: 2}, 9, False),
            ({9: -1}, 9, False),
            ({}, 1, True),
        )
        for mapping, physical_layer, local in cases:
            with self.subTest(mapping=mapping, physical_layer=physical_layer):
                worker = make_worker(self, tp_size=2, use_mla=True, use_kvpp=True, use_layerwise=True)
                worker._global_to_local_layer = mapping
                worker.layer_load_tasks = [[MagicMock()], [MagicMock()]]
                worker.layer_load_finished_events = [threading.Event(), threading.Event()]
                worker.layer_load_finished_events[1].set()
                worker.kv_recv_thread = MagicMock()
                if not local:
                    worker.kv_recv_thread.raise_if_failed.side_effect = RuntimeError("unexpected receive check")
                worker.wait_for_layer_load_ready(f"model.layers.{physical_layer}.self_attn.attn")
                if local:
                    worker.kv_recv_thread.raise_if_failed.assert_called()
                    self.assertTrue(worker.layer_load_finished_events[1].is_set())
                else:
                    worker.kv_recv_thread.raise_if_failed.assert_not_called()

    def test_load_observer_requires_initialized_dependencies(self):
        for missing in ("kv_recv_thread", "layer_load_finished_events"):
            with self.subTest(missing=missing):
                worker = make_worker(self, tp_size=2, use_mla=True, use_kvpp=True, use_layerwise=True)
                worker._global_to_local_layer = {9: 0}
                worker.layer_load_tasks[0] = [MagicMock()]
                worker.kv_recv_thread = MagicMock()
                setattr(worker, missing, None)
                with self.assertRaisesRegex(RuntimeError, f"{missing} is not initialized"):
                    worker.wait_for_layer_load_ready("model.layers.9.self_attn.attn")

    def test_pcp_registers_persistent_owner_layers_and_mtp(self):
        import torch

        from tests.ut.kvpp_utils import layer_name, make_kvpp_config

        names = [layer_name(index) for index in (9, 10, 11, 12, 17)]
        for pcp_rank in range(2):
            for tp_rank in range(2):
                with self.subTest(pcp_rank=pcp_rank, tp_rank=tp_rank):
                    worker = make_worker(
                        self,
                        tp_rank=tp_rank,
                        tp_size=2,
                        pcp_rank=pcp_rank,
                        pcp_size=2,
                        num_layers=18,
                        use_mla=True,
                        use_kvpp=True,
                    )
                    worker.vllm_config = make_kvpp_config(2)
                    worker.vllm_config.parallel_config.prefill_context_parallel_size = 2
                    worker._transfer_threads_started = True
                    caches = {name: torch.zeros((4, 16, 8)) for name in names}
                    worker.register_kv_caches(caches)
                    owner = pcp_rank * 2 + tp_rank
                    expected = [names[owner], names[-1]]
                    self.assertEqual(worker.kvpp_rank, owner)
                    self.assertEqual(worker.get_group_tp_size(0), 4)
                    self.assertEqual(worker.head_or_tp_rank, owner)
                    self.assertEqual(list(worker.kv_caches), expected)
                    self.assertEqual(worker.group_num_layers, {0: 2})
                    self.assertEqual(worker.num_layers, 18)
                    self.assertEqual(
                        worker.group_kv_caches_base_addr[0], [caches[name].data_ptr() for name in expected]
                    )
                    self.assertEqual(worker.grouped_block_size, [16])
                    self.assertEqual(worker.hash_block_size, 16)
                    key = worker.token_database._make_key_by_hash("h0").to_string()
                    self.assertIn(f"@head_or_tp_rank:{owner}@", key)
                    self.doCleanups()

    def test_pcp_lookup_requires_every_owner_across_pipeline_stages(self):
        worker = make_worker(self, tp_size=2, pcp_size=2, pp_size=2, pp_rank=1, use_mla=True, use_kvpp=True)
        self.assertEqual(worker.pp_rank, 1)
        for missing_shard in range(8):
            for missing_block in range(2):
                with self.subTest(missing_shard=missing_shard, missing_block=missing_block):
                    exists = [1] * 16
                    exists[missing_shard * 2 + missing_block] = 0
                    worker.m_store.exists.return_value = exists
                    self.assertEqual(worker.lookup_scheduler(32, ["h0", "h1"]), StoreLookupResult(missing_block * 16))
        worker.m_store.exists.return_value = [1] * 16
        self.assertEqual(worker.lookup_scheduler(32, ["h0", "h1"]), StoreLookupResult(32))
        keys = worker.m_store.exists.call_args.args[0]
        self.assertEqual(len(set(keys)), 16)
        for shard in range(8):
            shard_keys = keys[shard * 2 : shard * 2 + 2]
            self.assertTrue(all(f"@pp_rank:{shard // 4}@" in key for key in shard_keys))
            self.assertTrue(all(f"@head_or_tp_rank:{shard % 4}@" in key for key in shard_keys))

    def test_lookup_uses_projected_group_pp_owners(self):
        worker = make_worker(self, pp_size=4, pp_partition=[1, 1, 1, 1])
        worker.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(layer_names=["group.0"]),
                SimpleNamespace(layer_names=[]),
                SimpleNamespace(layer_names=[]),
            ]
        )
        worker.group_uses_align_state = [False, False, False]

        cpu_group = object()

        def gather(gathered, local_groups, *, group):
            self.assertEqual(local_groups, (True, False, False))
            self.assertIs(group, cpu_group)
            gathered[:] = [
                (True, False, False),
                (True, False, False),
                (True, True, True),
                (True, False, True),
            ]

        module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker"
        with (
            patch(f"{module}.get_pp_group", return_value=SimpleNamespace(cpu_group=cpu_group)),
            patch.object(torch.distributed, "all_gather_object", side_effect=gather),
        ):
            worker._group_pp_ranks = worker._collect_group_pp_ranks()

        key = "model@pp_rank:0@group:0@"
        keys_by_group = [worker._expand_lookup_keys_by_rank([key], group_id) for group_id in range(3)]
        self.assertEqual([len(keys) for keys in keys_by_group], [4, 1, 2])
        self.assertIn("@pp_rank:2@", keys_by_group[1][0])
        self.assertEqual({key.split("@pp_rank:")[1].split("@")[0] for key in keys_by_group[2]}, {"2", "3"})

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.threading.Event")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.KVCacheStoreRecvingThread")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.KVCacheStoreSendingThread")
    def test_pcp_owner_sends_all_blocks(self, send_thread, recv_thread, event):
        for pcp_rank in range(2):
            for tp_rank in range(2):
                with self.subTest(pcp_rank=pcp_rank, tp_rank=tp_rank):
                    worker = make_worker(
                        self,
                        tp_rank=tp_rank,
                        tp_size=2,
                        pcp_rank=pcp_rank,
                        pcp_size=2,
                        use_mla=True,
                        use_kvpp=True,
                        extra_config={"load_async": True},
                    )
                    worker._start_kv_transfer_threads()
                    # Layer owners are independent shards, so token striping
                    # over either PCP or replicated TP must be disabled.
                    self.assertEqual(send_thread.call_args.args[5:7], (0, 1))
                    self.assertEqual(send_thread.call_args.args[8], 1)
                    self.assertIs(recv_thread.call_args.args[1], worker.token_database)
                    self.doCleanups()

    def test_registers_persistent_layers_and_mtp(self):
        import torch

        from tests.ut.kvpp_utils import layer_name, make_kvpp_config

        for rank in (0, 1):
            with self.subTest(rank=rank):
                worker = make_worker(self, tp_rank=rank, tp_size=2, num_layers=18, use_mla=True, use_kvpp=True)
                worker.vllm_config = make_kvpp_config(2)
                worker._transfer_threads_started = True
                names = [layer_name(i) for i in (9, 10, 17)]
                caches = {name: torch.zeros((4, 16, 8)) for name in names}
                worker.register_kv_caches(caches)
                expected = [names[rank], names[2]]
                self.assertEqual(list(worker.kv_caches), expected)
                self.assertEqual(worker.group_num_layers, {0: 2})
                self.assertEqual(worker.num_layers, 18)
                self.assertEqual(worker.group_kv_caches_base_addr[0], [caches[name].data_ptr() for name in expected])
                self.assertEqual(worker.head_or_tp_rank, rank)
                self.assertEqual(worker.put_step, 1)

    def test_lookup_requires_every_tp_shard(self):
        worker = make_worker(self, tp_size=2, use_mla=True, use_kvpp=True)
        for exists, expected in (([1, 1, 1, 1], 32), ([1, 1, 1, 0], 16), ([1, 1, 0, 0], 0)):
            with self.subTest(exists=exists):
                worker.m_store.exists.return_value = exists
                self.assertEqual(worker.lookup_scheduler(32, ["h0", "h1"]), StoreLookupResult(expected))
                keys = worker.m_store.exists.call_args.args[0]
                self.assertEqual(len(keys), 4)
                self.assertTrue(all("@head_or_tp_rank:0" in key for key in keys[:2]))
                self.assertTrue(all("@head_or_tp_rank:1" in key for key in keys[2:]))


class _SparseSWAHitManager(SlidingWindowManager):
    """SWA manager: right-to-left search for a cached aligned segment tail."""

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes,
        max_length,
        kv_cache_group_ids,
        block_pool,
        kv_cache_spec=None,
        drop_eagle_block=False,
        alignment_tokens=16,
        block_size=None,
        **kwargs,
    ):
        if block_size is None:
            block_size = kv_cache_spec.block_size
        max_num_blocks = max_length // block_size
        for block_idx in range(max_num_blocks - 1, -1, -1):
            cached = block_pool.get_cached_block(block_hashes[block_idx], kv_cache_group_ids)
            if not cached:
                continue
            if (block_idx + 1) * block_size % alignment_tokens != 0:
                continue
            computed: tuple[list, ...] = tuple([] for _ in kv_cache_group_ids)
            return computed, (block_idx + 1) * block_size
        return tuple([] for _ in kv_cache_group_ids), 0


class TestShardedMambaLookup(unittest.TestCase):
    """Lookup expansion for head-sharded Mamba/KDA under PCP + DCP.

    Each rank writes one (head_or_tp_rank = idx, dcp_rank = idx % dcp_size)
    coordinate with idx = tp_rank * pcp_size + pcp_rank, so only the diagonal
    of the head x dcp grid ever exists in the pool. Expanding the full cross
    product demands phantom keys and fails the all-present hit check even
    when every written shard is stored (PR 24102 review).
    """

    @staticmethod
    def _key_coordinates(key: str) -> tuple[int, int]:
        head = int(key.split("@head_or_tp_rank:")[1].split("@")[0])
        dcp = int(key.split("@dcp:")[1].split("@")[0])
        return head, dcp

    def _make_kda_worker(self, tp_size, pcp_size, dcp_size):
        worker = make_worker(
            self,
            tp_size=tp_size,
            pcp_size=pcp_size,
            dcp_size=dcp_size,
            use_mla=True,
        )
        worker.sharded_mamba_group_ids = {0}
        worker.group_uses_align_state = [False]
        return worker

    def test_expand_covers_written_diagonal_only(self):
        # (tp, pcp, dcp, expected (head, dcp) pairs), hand-derived from the
        # grouping rule; covers the two layouts raised in PR 24102 review.
        layouts = [
            (1, 2, 2, {(0, 0), (1, 1)}),
            (2, 2, 4, {(0, 0), (1, 1), (2, 2), (3, 3)}),
            (2, 4, 4, {(0, 0), (1, 1), (2, 2), (3, 3), (4, 0), (5, 1), (6, 2), (7, 3)}),
            (2, 2, 1, {(0, 0), (1, 0), (2, 0), (3, 0)}),
        ]
        for tp_size, pcp_size, dcp_size, expected in layouts:
            with self.subTest(tp_size=tp_size, pcp_size=pcp_size, dcp_size=dcp_size):
                worker = self._make_kda_worker(tp_size, pcp_size, dcp_size)
                key = "model@dcp:0@head_or_tp_rank:0@pp_rank:0@group:0@cache_role:kv@hash0"
                expanded = worker._expand_lookup_keys_by_rank([key], 0)
                self.assertEqual({self._key_coordinates(k) for k in expanded}, expected)
                self.assertEqual(len(expanded), len(expected))

    def test_lookup_hits_when_all_written_shards_exist(self):
        # TP2/PCP2/DCP4 Kimi K3: the pool holds exactly the four written
        # shards. The legacy cross product queried 16 keys, 12 of them
        # permanently absent, and reported a miss for every block.
        worker = self._make_kda_worker(2, 2, 4)
        worker.m_store.exists.side_effect = lambda keys: [
            int(self._key_coordinates(key)[0] == self._key_coordinates(key)[1]) for key in keys
        ]
        # token_len covers two full transfer-granularity blocks (2 x 64).
        self.assertEqual(worker.lookup_scheduler(128, ["h0", "h1"]), StoreLookupResult(128))
        queried = worker.m_store.exists.call_args.args[0]
        self.assertEqual(len(queried), 8)  # 4 written coordinates x 2 blocks

    def test_mla_and_align_state_expansion_unchanged(self):
        # MLA under DCP: the head field is always 0; expansion stays one key
        # per dcp shard, exactly like the legacy cross product.
        worker = make_worker(self, tp_size=2, pcp_size=2, dcp_size=4, use_mla=True)
        key = "model@dcp:0@head_or_tp_rank:0@pp_rank:0@group:0@cache_role:kv@hash0"
        expanded = worker._expand_lookup_keys_by_rank([key], 0)
        self.assertEqual(
            {self._key_coordinates(k) for k in expanded},
            {(0, 0), (0, 1), (0, 2), (0, 3)},
        )
        # Align-state with dcp == pcp: the full tp x dcp grid really is
        # written, so the legacy expansion was already correct.
        worker = make_worker(self, tp_size=2, pcp_size=4, dcp_size=4, use_mla=True)
        worker.group_uses_align_state = [True]
        expanded = worker._expand_lookup_keys_by_rank([key], 0)
        self.assertEqual(
            {self._key_coordinates(k) for k in expanded},
            {(head, dcp) for head in range(2) for dcp in range(4)},
        )


class TestKVPoolWorkerHelpers(unittest.TestCase):
    """Test the pure helper methods on KVPoolWorker without full init."""

    def _make_worker_class(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

        return KVPoolWorker

    def test_check_all_layers_exists(self):
        cls = self._make_worker_class()
        cases = [
            ([1, 1, 1, 1, 1, 1], 3, [1, 1]),
            ([1, 1, 0, 1, 1, 1], 3, [0, 1]),
            ([0, 0, 0], 3, [0]),
        ]
        for exists, num_layers, expected in cases:
            with self.subTest(exists=exists):
                self.assertEqual(cls.check_all_layers_exists(None, exists, num_layers), expected)

    def test_uses_mamba_kv_cache_inside_uniform_group(self):
        import torch
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager
        from vllm.v1.kv_cache_interface import KVCacheGroup, MambaSpec

        cls = self._make_worker_class()
        mamba_spec = MambaSpec(block_size=384, shapes=((1,),), dtypes=(torch.float32,))
        group = KVCacheGroup.from_layers({"mamba.layer": MambaManager.layer_config(mamba_spec)})
        kv_cache_config = SimpleNamespace(kv_cache_groups=[group])

        self.assertTrue(cls._uses_mamba_kv_cache(True, kv_cache_config))

    def test_find_all_continuous_hit_positions(self):
        cls = self._make_worker_class()
        cases = [
            ([[1, 1, 0], [1, 0, 1]], [16, 32, 48], 3, [16]),
            ([[1, 1, 1], [1, 1, 1]], [16, 32, 48], 3, [16, 32, 48]),
            ([[0, 1], [1, 0]], [16, 32], 2, []),
            ([], [], 0, []),
        ]
        for exists, positions, count, expected in cases:
            with self.subTest(exists=exists):
                result = cls.find_all_continuous_hit_positions(exists, positions, count, 48, 16)
                self.assertEqual(result, expected)

    def test_find_all_discontinuous_hit_positions(self):
        cls = self._make_worker_class()
        positions = [16, 32, 48, 64, 80, 96]
        cases = [
            ([[0, 0, 1, 0, 0, 1], [0, 0, 1, 0, 0, 1]], 128, [48, 96]),
            ([[0, 0, 1, 0, 0, 1], [0, 0, 1, 0, 0, 0]], 128, [48]),
            ([[0, 0, 1, 0, 0, 1], [0, 0, 1, 0, 0, 1]], 64, [48]),
        ]
        for exists, token_len, expected in cases:
            with self.subTest(exists=exists, token_len=token_len):
                result = cls.find_all_discontinuous_hit_positions(exists, positions, 6, token_len, 16)
                self.assertEqual(result, expected)

    def test_wait_for_layer_load_fallback_waits_for_reuse(self):
        cls = LayerwiseKVPoolWorker
        worker = cls.__new__(cls)
        worker.pp_size = 1
        worker.use_block_key_layerwise = False
        worker._enable_early_tail_save = False
        worker.use_kvpp = False
        worker.current_layer = 0
        worker.num_layers = 1
        worker.layer_load_tasks = [[]]
        worker.prefetch_layer_map = {}
        worker.layer_load_finished_events = [threading.Event()]
        worker.kv_recv_thread = MagicMock()
        worker.external_slot_release_waiter = MagicMock()
        with patch.object(worker, "_submit_ready_layer_loads"):
            worker.wait_for_layer_load()

        worker.external_slot_release_waiter.assert_called_once_with(0)

    def test_partial_prefill_block_index_boundaries(self):
        self.assertEqual(get_partial_block_index(20, 16, 1, True), 1)
        self.assertEqual(get_partial_block_index(32, 16, 1, True), 1)
        self.assertIsNone(get_partial_block_index(32, 16, 2, True))
        self.assertIsNone(get_partial_block_index(20, 16, 1, False))

    def test_max_intersection_hit_position(self):
        cls = self._make_worker_class()
        cases = [
            ("single group", [[16, 32, 48]], 48),
            ("empty group", [], 0),
            ("multi group", [[16, 32, 48], [32, 48], [16, 32], [32, 48, 64]], 32),
        ]
        for name, hits, expected in cases:
            with self.subTest(name):
                self.assertEqual(expected, cls._max_intersection_hit_position(hits))

    def _make_sparse_swa_coordinator(self):
        import torch
        from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import AscendStoreCoordinator

        spec = AttentionSpec(block_size=128, num_kv_heads=1, head_size=1, dtype=torch.float32)
        group = KVCacheGroup.from_layers({"layer.0": _SparseSWAHitManager.layer_config(spec, sliding_window=256)})
        return AscendStoreCoordinator(
            [group],
            scheduler_block_size=256,
            hash_block_size=128,
            group_block_sizes=[128],
            group_cache_families=["c1"],
        )

    @staticmethod
    def _make_lookup_worker(cls, coordinator):
        worker = object.__new__(cls)
        worker.hash_block_size = 128
        worker.num_kv_cache_groups = 1
        worker.cache_coordinator = coordinator
        worker.m_store = MagicMock()
        worker.token_database = MagicMock()

        def process_token_key_strings(token_len, block_hashes, mask_num, kv_cache_group_id, chunk_mask):
            return [
                (start, start + 128, f"key{start // 128}", f"h{start // 128}".encode())
                for start in range(mask_num, token_len, 128)
                if chunk_mask is None or (start // 128 < len(chunk_mask) and chunk_mask[start // 128])
            ]

        worker.token_database.process_token_key_strings.side_effect = process_token_key_strings
        return worker

    def test_external_coordinator_lookup_uses_only_lookup_mask(self):
        cls = self._make_worker_class()
        worker = self._make_lookup_worker(cls, self._make_sparse_swa_coordinator())
        worker.m_store.exists.return_value = [1]

        with (
            patch.object(
                _SparseSWAHitManager,
                "reachable_block_mask",
                return_value=[False, True],
            ),
            patch.object(worker.cache_coordinator, "store_mask") as store_mask,
        ):
            hit = worker._lookup_with_coordinator(
                256,
                [b"h0", b"h1"],
                [0],
                include_all_ranks=False,
            )

        # Only the reachable tail block is queried; its presence covers the
        # whole segment, so the hit still spans the full token length.
        self.assertEqual(hit, StoreLookupResult(256))
        worker.m_store.exists.assert_called_once_with(["key1"])
        store_mask.assert_not_called()
        worker.token_database.process_tokens.assert_not_called()

    def test_external_coordinator_lookup_preserves_hbm_hits(self):
        cls = self._make_worker_class()
        worker = self._make_lookup_worker(cls, self._make_sparse_swa_coordinator())
        worker.m_store.exists.return_value = [1]

        with patch.object(
            _SparseSWAHitManager,
            "reachable_block_mask",
            return_value=[True, True],
        ):
            hit = worker._lookup_with_coordinator(
                256,
                [b"h0", b"h1"],
                [0],
                include_all_ranks=False,
                hbm_hit_tokens=128,
            )

        # The locally computed block is recognized without a query; only the
        # tail block beyond the HBM hit goes to the pool.
        self.assertEqual(hit, StoreLookupResult(256))
        worker.m_store.exists.assert_called_once_with(["key1"])

    def test_layerwise_multi_group_layout_includes_mtp(self):
        import torch
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
        from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup

        cls = LayerwiseKVPoolWorker
        worker = object.__new__(cls)
        worker.num_layers = 4
        worker.num_kv_cache_groups = 2
        worker.cacheable_group_ids = [0, 1]
        worker.hf_config = SimpleNamespace(num_hidden_layers=4)
        worker.use_layerwise_transfer = True
        worker._extra_config = {"layerwise_num_shared_buffers": 2}
        main_cfg = FullAttentionManager.layer_config(
            AttentionSpec(block_size=2, num_kv_heads=1, head_size=8, dtype=torch.float16)
        )
        indexer_cfg = FullAttentionManager.layer_config(
            AttentionSpec(block_size=2, num_kv_heads=1, head_size=4, dtype=torch.float16)
        )
        worker.kv_cache_config = SimpleNamespace(
            kv_cache_groups=[
                KVCacheGroup.from_layers(
                    dict.fromkeys(
                        [*(f"model.layers.{layer}.self_attn.attn" for layer in range(4)), "model.mtp.0.self_attn.attn"],
                        main_cfg,
                    )
                ),
                KVCacheGroup.from_layers(
                    dict.fromkeys(
                        (f"model.layers.{layer}.self_attn.indexer.k_cache" for layer in range(4)), indexer_cfg
                    )
                ),
            ]
        )

        main_names = worker.kv_cache_config.kv_cache_groups[0].layer_names
        worker.kv_cache_config.kv_transfer_config = SimpleNamespace(
            kv_connector_extra_config={
                "_layerwise_reuse_layout": SimpleNamespace(
                    prefetch_layer_map={3: (1,)},
                    has_layer_reuse=True,
                    num_prefetch_layers=2,
                    cache_layer_indices={name: layer for layer, name in enumerate(main_names)},
                    reused_cache_names=frozenset((main_names[1], main_names[3])),
                    restore_entries={3: (main_names[1],)},
                )
            }
        )
        worker._init_layerwise_config()

        self.assertIs(
            worker._layerwise_reuse_layout,
            worker.kv_cache_config.kv_transfer_config.kv_connector_extra_config["_layerwise_reuse_layout"],
        )
        self.assertEqual(worker.num_layers, 5)
        self.assertEqual(worker.physical_layer_to_group_layers[4], [(0, 4)])
        self.assertTrue(worker.layerwise_offload)
        self.assertEqual(worker._reused_layers_by_group, {0: {1, 3}})
        self.assertEqual(len(worker.layer_load_tasks), 5)
        self.assertEqual(len(worker.layer_save_tasks), 5)
        worker._register_entry_reads()
        self.assertEqual(worker._restore_sources_by_group, {0: {main_names[1]: [3]}})


class TestKVPoolWorkerInit(unittest.TestCase):
    """Test KVPoolWorker initialization with mocked dependencies."""

    def test_init_basic(self):
        worker = make_worker(self, num_layers=32, num_kv_heads=8)
        self.assertEqual(worker.block_size, 16)
        self.assertEqual(worker.num_layers, 32)
        self.assertFalse(worker.use_layerwise)
        self.assertFalse(worker.use_mla)
        self.assertEqual(worker.tp_rank, 0)

    def test_init_mla(self):
        worker = make_worker(self, use_mla=True, num_kv_heads=8)
        self.assertTrue(worker.use_mla)
        self.assertEqual(worker.num_kv_head, 1)

    def test_init_kv_head_less_than_tp(self):
        worker = make_worker(self, num_kv_heads=4, tp_rank=2, tp_size=8)
        self.assertEqual(worker.put_step, 2)
        self.assertEqual(worker.head_or_tp_rank, 1)

    def test_get_kv_events(self):
        event = object()
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                worker = make_worker(self, enable_kv_events=enabled)
                self.assertEqual(worker.get_kv_events(), [])
                worker.kv_send_thread = MagicMock()
                worker.kv_send_thread.get_kv_events.return_value = [event]
                self.assertEqual(worker.get_kv_events(), [event] if enabled else [])

    def test_consumer_partition_config(self):
        worker = make_worker(
            self,
            kv_role="kv_consumer",
            num_layers=32,
            num_hidden_layers=32,
            extra_config={
                "save_decode_cache": True,
                "prefill_pp_layer_partition": "16,16",
                "prefill_pp_size": "2",
            },
        )
        self.assertEqual(worker.token_database.partitions, [16, 16])


class TestKVPoolWorkerRegisterAndTransfer(unittest.TestCase):
    """Test register_kv_caches, start_load_kv, wait_for_save, get_finished, lookup_scheduler."""

    def test_register_kv_caches_non_mla(self):
        worker = make_worker(self)
        worker.kv_cache_config.num_blocks = 100
        fake_cache = MagicMock()
        fake_cache.shape = [100, 16, 8, 64]
        fake_cache.element_size.return_value = 2
        fake_cache.data_ptr.return_value = 10000
        kv_caches = {"layer.0": (fake_cache, fake_cache)}
        # init_store + register_buffer now happen directly in register_kv_caches
        # (no separate init_backend handshake). Mark threads as already started
        # so we only exercise the buffer-registration path.
        worker._transfer_threads_started = True
        worker.register_kv_caches(kv_caches)
        self.assertEqual(len(worker.group_kv_caches_base_addr[0]), 2)
        worker.m_store.register_buffer.assert_called_once()

    def test_registration_failure_does_not_start_transfers(self):
        worker = make_worker(self, kv_role="kv_both")
        worker.kv_cache_config.num_blocks = 100
        cache = MagicMock()
        cache.shape = [100, 16, 8, 64]
        cache.element_size.return_value = 2
        cache.data_ptr.return_value = 10000
        worker.m_store.register_buffer.side_effect = RuntimeError("registration failed")
        with patch.object(worker, "_start_kv_transfer_threads") as start:
            with self.assertRaisesRegex(RuntimeError, "registration failed"):
                worker.register_kv_caches({"layer.0": (cache, cache)})
            start.assert_not_called()

    def test_register_nope_cache_skips_empty_rope_view(self):
        # A NoPE RoPE view is empty but retains its parent's backing storage.
        # Registering its null data_ptr would corrupt the aligned region start.
        alignment = 2 * 1024 * 1024
        backing = torch.empty(alignment + 64, dtype=torch.uint8)
        offset = -backing.data_ptr() % alignment
        cache = backing[offset : offset + 64].view(4, 16)
        empty_rope = cache[:, :0]
        self.assertEqual(empty_rope.data_ptr(), 0)
        self.assertEqual(empty_rope.untyped_storage().data_ptr(), backing.data_ptr())

        for container in (tuple, list):
            with self.subTest(container=container):
                worker = make_worker(self)
                worker.use_hybrid = True
                group = worker.kv_cache_config.kv_cache_groups[0]
                group.kv_cache_specs = {"layer.0": next(iter(group.kv_cache_specs.values()))}
                worker._transfer_threads_started = True
                worker.register_kv_caches({"layer.0": container((cache, empty_rope))})

                worker.m_store.register_buffer.assert_called_once_with(
                    [BufferDescriptor(address=cache.data_ptr(), size_bytes=64)]
                )
                self.assertEqual(worker.kv_caches_base_addr, [cache.data_ptr()])
                self.assertEqual(worker.group_kv_caches_base_addr[0], [cache.data_ptr()])
                self.assertEqual(worker.group_block_len[0], [16])
                self.assertEqual(worker.group_block_stride[0], [16])

    def test_as_cache_tuple_empty_and_nonempty_tensors(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

        cache = torch.zeros(2, 4)
        empty = cache[:, :0]
        self.assertEqual(KVPoolWorker._as_cache_tuple(empty), ())
        self.assertEqual(KVPoolWorker._as_cache_tuple((empty,)), ())
        self.assertEqual(KVPoolWorker._as_cache_tuple([empty]), ())
        for value in (cache, (cache,), [cache], (empty, cache)):
            result = KVPoolWorker._as_cache_tuple(value)
            self.assertEqual(len(result), 1)
            self.assertIs(result[0], cache)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.KVCacheStoreRecvingThread")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.KVCacheStoreSendingThread")
    def test_transfer_threads_use_grouped_block_sizes(self, send_thread, recv_thread):
        worker = make_worker(self, kv_role="kv_both", extra_config={"backend": "mooncake", "load_async": True})
        worker.grouped_block_size = [128, 128, 128, 128, 8, 32]

        worker._start_kv_transfer_threads()

        self.assertEqual(send_thread.call_args.args[2], worker.grouped_block_size)
        self.assertEqual(recv_thread.call_args.args[2], worker.grouped_block_size)
        self.assertIsNone(send_thread.call_args.kwargs["worker"])
        self.assertIsNone(recv_thread.call_args.kwargs["worker"])
        for thread in (send_thread.return_value, recv_thread.return_value):
            thread.ready_event.wait.assert_called_once_with()
            thread.raise_if_failed.assert_called_once_with()

    def test_receive_startup_failure_releases_sender_and_allows_retry(self):
        worker = make_worker(self, kv_role="kv_both", extra_config={"backend": "mooncake", "load_async": True})
        worker.token_database.set_group_buffers({0: [1000]}, {0: [160]})
        error = RuntimeError("cannot bind receiver to device")
        worker.m_store.set_device.side_effect = [None, error]
        errors = []

        def start_threads():
            try:
                worker._start_kv_transfer_threads()
            except Exception as exc:
                errors.append(exc)

        registration = threading.Thread(target=start_threads, daemon=True)
        registration.start()
        try:
            registration.join(timeout=5)
            self.assertFalse(registration.is_alive(), "registration hung on the failed receiver")
            self.assertEqual(len(errors), 1)
            self.assertIs(errors[0].__cause__, error)
            self.assertFalse(worker._transfer_threads_started)
            self.assertFalse(worker.kv_send_thread.is_alive())
            self.assertFalse(worker.kv_recv_thread.is_alive())

            worker.m_store.set_device.side_effect = None
            worker._start_kv_transfer_threads()
            self.assertTrue(worker._transfer_threads_started)
            self.assertTrue(worker.kv_send_thread.is_alive())
            self.assertTrue(worker.kv_recv_thread.is_alive())
        finally:
            if registration.is_alive() and worker.kv_recv_thread is not None:
                worker.kv_recv_thread.ready_event.set()
                registration.join(timeout=5)
            worker.shutdown()

    def test_register_kv_caches_initializes_layerwise_memcache(self):
        worker = make_worker(self, extra_config={"backend": "memcache"}, use_layerwise=True)
        cache = torch.empty((4, 16, 2, 8), dtype=torch.float16)
        worker._transfer_threads_started = True

        worker.register_kv_caches({"layer.0": cache})

        worker.m_store.ensure_initialized.assert_called_once_with()
        worker.m_store.register_buffer.assert_called_once_with(
            [BufferDescriptor(address=cache.data_ptr(), size_bytes=cache.nbytes)]
        )

    def test_layerwise_shutdown_joins_threads_before_releasing_store(self):
        worker = make_worker(self, extra_config={"backend": "memcache"}, use_layerwise=True)
        lifecycle = MagicMock()
        worker.kv_send_thread = lifecycle.sender
        worker.kv_recv_thread = lifecycle.receiver
        worker.kv_send_thread.is_alive.return_value = True
        worker.kv_recv_thread.is_alive.return_value = True
        worker.m_store = lifecycle.store
        worker.m_store.batch_remove_lease.return_value = 0
        worker._step_load_keys.add("key")

        worker.shutdown()
        worker.shutdown()

        self.assertFalse(worker._step_load_keys)
        self.assertEqual(
            lifecycle.mock_calls,
            [
                call.sender.stop(),
                call.receiver.stop(),
                call.sender.is_alive(),
                call.sender.join(),
                call.receiver.is_alive(),
                call.receiver.join(),
                call.store.batch_remove_lease(["key"]),
                call.store.close(),
            ],
        )

    def test_start_load_kv_sync(self):
        load_spec = LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=16, can_load=True, token_len=16)
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            block_ids=[1],
            block_hashes=["h0"],
            load_spec=load_spec,
        )
        meta = AscendConnectorMetadata(set(), set())
        meta.add_request(req)
        for backend, role in product(("mooncake", "memcache"), ("kv_producer", "kv_both")):
            with self.subTest(backend=backend, role=role):
                worker = make_worker(self, kv_role=role, extra_config={"backend": backend, "load_async": False})
                operations = MagicMock()
                operations.get.return_value = [0]
                worker.m_store.get = operations.get
                # Setup token database
                worker.token_database.set_group_buffers({0: [1000, 2000]}, {0: [160]})
                with patch.object(torch.npu, "current_stream", return_value=operations):
                    worker.start_load_kv(meta)
                self.assertEqual(operations.method_calls, [call.synchronize(), call.get(ANY, ANY, ANY)])
                stats = worker.get_stats()
                self.assertEqual(stats.data["load_get_keys"], 1)
                self.assertEqual(len(stats.data["load_get_duration_seconds"]), 1)

    def test_start_load_kv_sync_uses_only_locally_projected_groups(self):
        worker = make_worker(self, extra_config={"load_async": False})
        worker.grouped_block_size = [16, 16]
        worker.m_store.get = MagicMock(return_value=[0])
        worker.token_database.set_group_buffers(
            {0: [1000], 1: []},
            {0: [160], 1: []},
        )
        req = ReqMeta(
            req_id="projected-empty-group",
            token_len_chunk=16,
            block_ids_by_group=[[1], [1]],
            block_hashes=["h0"],
            kv_cache_group_ids=[0, 1],
            load_spec=LoadSpec(0, 16, can_load=True, token_len=16),
        )
        meta = AscendConnectorMetadata(set())
        meta.add_request(req)

        worker.start_load_kv(meta)

        keys, addrs, sizes = worker.m_store.get.call_args.args
        self.assertEqual((len(keys), addrs, sizes), (1, [[1160]], [[160]]))

    def test_sync_load_failure_is_reported_by_worker(self):
        for ret in ([1], None):
            with self.subTest(ret=ret):
                worker = make_worker(self, extra_config={"backend": "mooncake", "load_async": False})
                worker.m_store.get = MagicMock(return_value=ret)
                worker.token_database.set_group_buffers({0: [1000]}, {0: [160]})
                req = ReqMeta(
                    req_id="r1",
                    token_len_chunk=16,
                    block_ids=[7],
                    block_hashes=["h0"],
                    load_spec=LoadSpec(0, 16, can_load=True, token_len=16),
                )
                meta = AscendConnectorMetadata(set())
                meta.add_request(req)
                worker.start_load_kv(meta)
                self.assertEqual(worker.get_block_ids_with_load_errors(), {7})
                self.assertEqual(worker.get_block_ids_with_load_errors(), set())

    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.KVCacheStoreRecvingThread.start",
        autospec=True,
    )
    def test_async_load_failure_is_reported_by_worker(self, start_thread):
        worker = make_worker(self, kv_role="kv_consumer", extra_config={"load_async": True})
        worker.m_store.get = MagicMock()
        worker.token_database.set_group_buffers({0: [1000]}, {0: [160]})
        worker.m_store.get.return_value = [1]
        start_thread.side_effect = lambda thread: thread.ready_event.set()
        worker._start_kv_transfer_threads()

        req = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            block_ids=[7],
            block_hashes=["h0"],
            load_spec=LoadSpec(0, 16, can_load=True, token_len=16),
        )
        meta = AscendConnectorMetadata(set())
        meta.add_request(req)
        worker.start_load_kv(meta)

        recv_thread = worker.kv_recv_thread
        recv_thread._handle_request(recv_thread.request_queue.get_nowait())
        stats = worker.get_stats()
        self.assertEqual(stats.data["load_get_keys"], 1)
        self.assertEqual(len(stats.data["load_get_duration_seconds"]), 1)
        self.assertEqual(worker.get_block_ids_with_load_errors(), {7})
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())

    def test_start_load_kv(self):
        cases = [
            (16, [0], ["h0"], LoadSpec(0, 16, True, token_len=16), False),
            (16, [1], ["h0"], LoadSpec(0, 16, True, token_len=16), True),
            (64, [99], ["h0", "h1", "h2", "h3"], LoadSpec(0, 64, True, token_len=64), True),
            (16, [1], ["h0"], None, False),
        ]
        for token_len, block_ids, hashes, load_spec, should_load in cases:
            with self.subTest(token_len=token_len, block_ids=block_ids, load_spec=load_spec):
                worker = make_worker(self)
                worker.m_store.get = MagicMock()
                worker.token_database.set_group_buffers({0: [1000]}, {0: [160]})
                req = ReqMeta(
                    req_id="r1",
                    token_len_chunk=token_len,
                    block_ids=block_ids,
                    block_hashes=hashes,
                    load_spec=load_spec,
                )
                meta = AscendConnectorMetadata(set())
                meta.add_request(req)
                worker.start_load_kv(meta)
                self.assertEqual(worker.m_store.get.called, should_load)
                if block_ids == [99]:
                    _, addrs, sizes = worker.m_store.get.call_args.args
                    self.assertEqual(addrs, [[1000 + 99 * 160]])
                    self.assertEqual(sizes, [[160]])

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.KVCacheStoreRecvingThread")
    def test_async_recv_thread_shares_invalid_block_state(self, recv_thread_cls):
        worker = make_worker(
            self,
            kv_role="kv_consumer",
            extra_config={"backend": "mooncake", "load_async": True},
        )
        worker._start_kv_transfer_threads()

        kwargs = recv_thread_cls.call_args.kwargs
        self.assertIs(kwargs["invalid_block_ids"], worker._invalid_block_ids)
        self.assertIs(
            kwargs["invalid_block_ids_lock"],
            worker._invalid_block_ids_lock,
        )
        kwargs["invalid_block_ids"].add(7)
        self.assertEqual(worker.get_block_ids_with_load_errors(), {7})

    def test_wait_for_save_submits_batch_without_draining_queue(self):
        worker = make_worker(self)
        worker.kv_send_thread = MagicMock(spec=KVCacheStoreSendingThread)
        worker.kv_send_thread.host_memory_group_ids = frozenset()
        worker.kv_send_thread.request_queue = MagicMock()
        save_batch = MagicMock()
        worker.kv_send_thread.add_save_batch.return_value = save_batch

        req = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            block_ids=[0],
            block_hashes=["h0"],
            can_save=True,
        )
        meta = AscendConnectorMetadata(set(), set())
        meta.add_request(req)
        module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker"
        with patch(f"{module}.torch.npu", create=True):
            worker.wait_for_save(meta)
        worker.kv_send_thread.raise_if_failed.assert_called_once_with()
        worker.kv_send_thread.add_save_batch.assert_called_once_with([req])
        worker.kv_send_thread.request_queue.join.assert_not_called()
        self.assertIs(worker._previous_save_batch, save_batch)

    def test_hisparse_waits_for_draft_host_bytes_before_bulk_save(self):
        from vllm.config import KVTransferConfig
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
        from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector

        from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import ascend_store_connector
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import MemcacheBackend
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse import draft_host_mirror

        trace: list[str | bytes] = []
        # Block 0 is the null block. PUT reads the two bytes in block 1.
        host_pages = (c_ubyte * 4)(0, 0, 37, 0)
        page_size = 2
        draft_byte = 91
        page_transfer = object()
        draft_ready_event = MagicMock()
        host_ready_event = object()
        compute_stream = MagicMock()
        send_event = MagicMock()
        mirror = SimpleNamespace(
            _draft_mirror_pending=True,
            _draft_layers=(1,),
            _dma_submitted=False,
            _post_forward_transfers=[page_transfer],
            host_write_event=host_ready_event,
        )

        def enqueue_mirror(layers, *, ready_event):
            self.assertEqual(layers, (1,))
            self.assertIs(ready_event, draft_ready_event)
            trace.append("enqueue draft copy")
            mirror._dma_submitted = True

        def wait_for_host(event):
            self.assertIs(event, host_ready_event)
            trace.append("wait for draft copy")

        def synchronize_save_event():
            if "wait for draft copy" in trace:
                host_pages[3] = draft_byte

        def put(keys, addrs, sizes, session_ids=None, *, memory_location):
            self.assertEqual(len(keys), 1)
            self.assertIs(memory_location, MemoryLocation.HOST)
            self.assertEqual(addrs, [[addressof(host_pages) + page_size]])
            self.assertEqual(sizes, [[page_size]])
            trace.append(string_at(addrs[0][0], sizes[0][0]))
            return [True]

        def initialize_hisparse(child, vllm_config, role, kv_cache_config):
            child.connector_worker = mirror

        draft_ready_event.record.side_effect = lambda stream: trace.append("record draft event")
        compute_stream.wait_event.side_effect = wait_for_host
        send_event.record.side_effect = lambda: trace.append("record save event")
        send_event.synchronize.side_effect = synchronize_save_event
        mirror._enqueue_row_dma = enqueue_mirror

        worker = make_worker(self)
        backend = MagicMock(spec=MemcacheBackend)
        backend.requires_exists_before_put = False
        backend.put.side_effect = put
        database = ChunkedTokenDatabase([KeyMetadata("model", 0, 0, 0, 0)], [16], None)
        database.set_group_buffers({0: [addressof(host_pages)]}, {0: [page_size]})
        sender = KVCacheStoreSendingThread(backend, database, 16, tp_rank=0, host_memory_group_ids=frozenset({0}))
        worker.kv_send_thread = sender

        def drain_sender():
            # Run the real sender jobs inline without starting an NPU thread.
            while not sender.request_queue.empty():
                sender._handle_request(sender.request_queue.get_nowait())

        mtp = SimpleNamespace(method="mtp")
        config = SimpleNamespace(
            kv_transfer_config=KVTransferConfig(
                kv_connector="MultiConnector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "connectors": [
                        {
                            "kv_connector": "HiSparseConnector",
                            "kv_role": "kv_both",
                            "kv_connector_module_path": HiSparseConnector.__module__,
                        },
                        {
                            "kv_connector": "AscendStoreConnector",
                            "kv_role": "kv_both",
                            "kv_connector_module_path": AscendStoreConnector.__module__,
                            "kv_connector_extra_config": {"backend": "memcache", "load_async": True},
                        },
                    ]
                },
            ),
            parallel_config=SimpleNamespace(nnodes=1, prefill_context_parallel_size=1, rank=1),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
            speculative_config=mtp,
            attention_config=SimpleNamespace(hisparse_config=SimpleNamespace(eager_host_mirror=True)),
        )
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        settings = Path(temp.name) / "worker.conf"
        settings.write_text(
            "ock.mmc.local_service.protocol=host_tcp\nock.mmc.local_service.dram.size=0GB\n", encoding="utf-8"
        )
        with (
            patch.dict("os.environ", {"MMC_LOCAL_CONFIG_PATH": str(settings)}),
            patch.object(HiSparseConnector, "__init__", initialize_hisparse),
            patch.object(ascend_store_connector, "create_kv_pool_worker", return_value=worker),
            patch.object(ascend_store_connector, "create_kv_pool_scheduler"),
            patch("vllm.distributed.parallel_state.get_node_count", return_value=1),
        ):
            connector = AscendMultiConnector(
                config, KVConnectorRole.WORKER, SimpleNamespace(hisparse_host_num_blocks=32)
            )
            for role, speculative_config, host_blocks in (
                (KVConnectorRole.WORKER, None, 32),
                (KVConnectorRole.SCHEDULER, mtp, 32),
                (KVConnectorRole.WORKER, mtp, None),
            ):
                with self.subTest(role=role, speculative_config=speculative_config, host_blocks=host_blocks):
                    inactive_config = copy(config)
                    inactive_config.speculative_config = speculative_config
                    inactive = AscendMultiConnector(
                        inactive_config, role, SimpleNamespace(hisparse_host_num_blocks=host_blocks)
                    )
                    self.assertIsNone(inactive._draft_host_mirror_save_hook)

        _, store = connector._connectors
        mirror_trace = ["record draft event", "enqueue draft copy", "wait for draft copy"]
        with (
            patch.object(draft_host_mirror.torch.accelerator, "current_stream", return_value=compute_stream),
            patch.object(draft_host_mirror.torch, "Event", return_value=draft_ready_event),
            patch.object(draft_host_mirror.torch, "npu", create=True) as npu,
            patch.object(sender.request_queue, "join", side_effect=drain_sender) as join,
        ):
            npu.Event.return_value = send_event
            # An empty draft step can save without another DMA. A later step must mirror fresh bytes.
            for step, new_draft_byte in enumerate((91, None, 113)):
                trace.clear()
                if new_draft_byte is not None:
                    draft_byte = new_draft_byte
                    mirror._draft_mirror_pending = True
                metadata = AscendConnectorMetadata(set(), set())
                metadata.add_request(
                    ReqMeta(f"r{step}", token_len_chunk=16, block_ids=[1], block_hashes=[f"h{step}"], can_save=True)
                )
                store.bind_connector_metadata(metadata)
                connector.wait_for_save()
                store.clear_connector_metadata()
                expected_mirror = mirror_trace if new_draft_byte is not None else []
                self.assertEqual(trace, [*expected_mirror, "record save event", bytes([37, draft_byte])])

        self.assertEqual(join.call_count, 3)
        self.assertEqual(draft_ready_event.record.call_args_list, [call(compute_stream), call(compute_stream)])
        self.assertFalse(mirror._draft_mirror_pending)
        self.assertFalse(mirror._dma_submitted)
        self.assertEqual(mirror._post_forward_transfers, [page_transfer])

    def test_hisparse_bulk_save_records_event_without_draft_dma(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse import draft_host_mirror as host_mirror

        worker = make_worker(self)
        worker.kv_send_thread = MagicMock(spec=KVCacheStoreSendingThread)
        worker.kv_send_thread.host_memory_group_ids = frozenset({0})
        worker.kv_send_thread.request_queue = MagicMock()
        for pending in (False, True):
            with self.subTest(pending=pending):
                mirror = SimpleNamespace(
                    _draft_mirror_pending=pending,
                    _draft_layers=(1,),
                    _enqueue_row_dma=MagicMock(),
                    _dma_submitted=False,
                    host_write_event=object(),
                )
                store = SimpleNamespace(has_pending_bulk_save=lambda: True)
                save_hook = HiSparseDraftHostMirrorSaveHook(mirror, [store])
                req = ReqMeta(req_id="r1", token_len_chunk=16, block_ids=[1], block_hashes=["h0"], can_save=True)
                meta = AscendConnectorMetadata(set(), set())
                meta.add_request(req)
                with (
                    patch.object(host_mirror.torch.accelerator, "current_stream") as current_stream,
                    patch.object(host_mirror.torch, "Event") as event,
                    patch.object(host_mirror.torch, "npu", create=True) as npu,
                ):
                    save_hook.flush_host_mirror_if_needed()
                    worker.wait_for_save(meta)

                if pending:
                    mirror._enqueue_row_dma.assert_called_once_with((1,), ready_event=event.return_value)
                    event.return_value.record.assert_called_once_with(current_stream.return_value)
                else:
                    mirror._enqueue_row_dma.assert_not_called()
                    current_stream.assert_not_called()
                current_stream.return_value.wait_event.assert_not_called()
                npu.Event.return_value.record.assert_called_once_with()
                self.assertIs(req.current_event, npu.Event.return_value)
                self.assertFalse(mirror._draft_mirror_pending)

    def test_hisparse_bulk_save_rejects_incompatible_core_worker(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.hisparse.draft_host_mirror import (
            finish_draft_host_mirror_for_save,
        )

        with self.assertRaisesRegex(RuntimeError, "requires Core's _draft_mirror_pending flag"):
            finish_draft_host_mirror_for_save(SimpleNamespace())
        missing_dma = SimpleNamespace(_draft_mirror_pending=True, _draft_layers=(1,))
        with self.assertRaisesRegex(RuntimeError, "requires Core's pending draft layers and row DMA hook"):
            finish_draft_host_mirror_for_save(missing_dma)
        self.assertTrue(missing_dma._draft_mirror_pending)
        enqueue = MagicMock()
        with self.assertRaisesRegex(RuntimeError, "requires Core's DMA submission flag and Host write event"):
            finish_draft_host_mirror_for_save(
                SimpleNamespace(_draft_mirror_pending=True, _draft_layers=(1,), _enqueue_row_dma=enqueue)
            )
        enqueue.assert_not_called()

    def test_wait_for_save_skip_non_save(self):
        worker = make_worker(self)
        worker.kv_send_thread = MagicMock(spec=KVCacheStoreSendingThread)
        worker.kv_send_thread.request_queue = MagicMock()

        req = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            block_ids=[0],
            block_hashes=["h0"],
            can_save=False,
        )
        meta = AscendConnectorMetadata(set(), set())
        meta.add_request(req)
        mirror = SimpleNamespace(_draft_mirror_pending=True)
        store = SimpleNamespace(has_pending_bulk_save=lambda: False)
        save_hook = HiSparseDraftHostMirrorSaveHook(mirror, [store])
        save_hook.flush_host_mirror_if_needed()
        worker.wait_for_save(meta)
        self.assertTrue(mirror._draft_mirror_pending)
        worker.kv_send_thread.raise_if_failed.assert_called_once_with()
        worker.kv_send_thread.add_save_batch.assert_not_called()
        worker.kv_send_thread.request_queue.join.assert_not_called()

    def test_drain_queued_saves_waits_until_queue_is_empty(self):
        worker = make_worker(self)
        request_queue: queue.Queue[str] = queue.Queue()
        request_queue.put("batch")
        send_thread = MagicMock(spec=KVCacheStoreSendingThread)
        send_thread.name = "KVCacheSendingThread"
        send_thread.request_queue = request_queue
        send_thread._fatal_error = None
        send_thread.is_alive.return_value = True
        entered = threading.Event()
        send_thread.raise_if_failed.side_effect = entered.set
        worker.kv_send_thread = send_thread

        done = threading.Event()

        def drain():
            worker.drain_queued_saves()
            done.set()

        threading.Thread(target=drain).start()
        self.assertTrue(entered.wait(2))
        request_queue.get()
        request_queue.task_done()
        self.assertTrue(done.wait(2))
        self.assertEqual(request_queue.unfinished_tasks, 0)

    def test_drain_queued_saves_raises_when_dead_thread_leaves_work(self):
        worker = make_worker(self)
        request_queue: queue.Queue[str] = queue.Queue()
        request_queue.put("batch")
        send_thread = MagicMock(spec=KVCacheStoreSendingThread)
        send_thread.name = "KVCacheSendingThread"
        send_thread.request_queue = request_queue
        send_thread._fatal_error = RuntimeError("put failed")
        send_thread.is_alive.return_value = False
        worker.kv_send_thread = send_thread

        with self.assertRaisesRegex(RuntimeError, "exited with"):
            worker.drain_queued_saves()

    def test_drain_queued_saves_raises_when_live_sender_stays_blocked(self):
        worker = make_worker(self)
        token_database = MagicMock()
        token_database.group_block_len = [[1]]
        send_thread = KVCacheStoreSendingThread(
            m_store=MagicMock(),
            token_database=token_database,
            block_size=16,
            tp_rank=0,
        )
        started = threading.Event()
        release = threading.Event()

        def blocked_put(_req_meta):
            started.set()
            release.wait()
            send_thread.request_queue.task_done()

        send_thread._handle_request = blocked_put
        worker.kv_send_thread = send_thread
        send_thread.start()
        try:
            send_thread.request_queue.put("batch")
            self.assertTrue(started.wait(2))
            with self.assertRaisesRegex(RuntimeError, "still blocked"):
                worker.drain_queued_saves(timeout=0.2)
            self.assertTrue(send_thread.is_alive())
            self.assertEqual(send_thread.request_queue.unfinished_tasks, 1)
        finally:
            release.set()
            send_thread.request_queue.put(None)
            send_thread.join(2)
        self.assertFalse(send_thread.is_alive())

    def test_drain_queued_saves_noop_without_store_send_thread(self):
        worker = make_worker(self)
        worker.kv_send_thread = None
        worker.drain_queued_saves()

        worker.kv_send_thread = MagicMock()
        worker.drain_queued_saves()
        worker.kv_send_thread.raise_if_failed.assert_not_called()

    def test_get_finished_producer_clears_request_level_completions(self):
        worker = make_worker(self, kv_role="kv_producer")

        send_thread = MagicMock()
        send_thread.get_and_clear_finished_requests.return_value = {"r1"}
        worker.kv_send_thread = send_thread

        meta = AscendConnectorMetadata(set(), set())
        done_s, done_r = worker.get_finished({"r1"}, meta)
        self.assertEqual(done_s, set())
        self.assertEqual(done_r, set())
        send_thread.get_and_clear_finished_requests.assert_called_once_with()

    def test_get_finished_consumer(self):
        worker = make_worker(self, kv_role="kv_consumer")
        meta = AscendConnectorMetadata(set(), set())
        done_s, done_r = worker.get_finished(set(), meta)
        self.assertEqual(done_s, set())

    def test_lookup_scheduler_hits_and_errors(self):
        cases = [
            ("all cached", [1, 1], StoreLookupResult(32), 32),
            ("partial", [1, 0], StoreLookupResult(16), 16),
            ("exception", Exception("fail"), StoreLookupResult(0), 0),
        ]
        for name, exists, expected_scheduler, expected_lookup in cases:
            with self.subTest(name):
                worker = make_worker(self)
                if isinstance(exists, Exception):
                    worker.m_store.exists.side_effect = exists
                else:
                    worker.m_store.exists.return_value = exists
                self.assertEqual(worker.lookup_scheduler(32, ["h0", "h1"], use_layerwise=False), expected_scheduler)
                self.assertEqual(worker.lookup(32, ["h0", "h1"], use_layerwise=False), expected_lookup)

    def test_lookup_layerwise(self):
        worker = make_worker(self, use_layerwise=True)
        worker.m_store.exists.return_value = [1, 1, 1, 1]
        for method in (worker.lookup, worker.lookup_scheduler):
            with self.subTest(method=method.__name__):
                expected = 32 if method == worker.lookup else StoreLookupResult(32)
                self.assertEqual(method(32, ["h0", "h1"], use_layerwise=True), expected)

    def test_lookup_scheduler_requires_every_shard(self):
        hashes = ["h0", "h1"]
        for dcp_size, num_heads, block_size in ((1, 2, 16), (2, 1, 32)):
            with self.subTest(dcp_size=dcp_size):
                workers = [
                    make_worker(
                        self,
                        tp_size=2,
                        tp_rank=rank,
                        num_kv_heads=num_heads,
                        dcp_size=dcp_size,
                        dcp_rank=rank % dcp_size,
                    )
                    for rank in range(2)
                ]
                # Start with the keys each worker actually produces for two blocks.
                tokens = 2 * block_size
                shards = [worker._build_lookup_keys(tokens, hashes, 0)[0] for worker in workers]
                stored = set(shards[0] + shards[1])
                self.assertEqual(len(stored), 4)
                reader = workers[0]
                reader.m_store.exists.side_effect = lambda keys, stored=stored: [int(key in stored) for key in keys]
                self.assertEqual(reader.lookup_scheduler(tokens, hashes), StoreLookupResult(tokens))
                stored.remove(shards[1][1])
                self.assertEqual(reader.lookup_scheduler(tokens, hashes), StoreLookupResult(block_size))


class TestKVPoolWorkerBuildConnectorWorkerMeta(unittest.TestCase):
    """Test build_connector_worker_meta method."""

    def _make_worker(self):
        return make_worker(self)

    def test_build_connector_worker_meta(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreSendingThread

        completed_events = {uuid4().int: 2}
        cases = [(False, None, None), (True, None, None), (True, {}, None), (True, completed_events, completed_events)]
        for use_mamba, events, expected in cases:
            with self.subTest(use_mamba=use_mamba, events=events):
                worker = self._make_worker()
                worker.use_mamba = use_mamba
                if events is not None:
                    worker.kv_send_thread = MagicMock(spec=KVCacheStoreSendingThread)
                    worker.kv_send_thread.get_completed_events.return_value = events
                else:
                    worker.kv_send_thread = None
                result = worker.build_connector_worker_meta()
                self.assertEqual(None if result is None else result.completed_events, expected)


class TestKVPoolWorkerGetFinishedAsync(unittest.TestCase):
    """Test get_finished with async recv thread."""

    def _make_worker(self, kv_role="kv_consumer"):
        return make_worker(self, kv_role=kv_role, extra_config={"load_async": True})

    def test_get_finished_async_recv_thread(self):
        worker = self._make_worker(kv_role="kv_consumer")
        worker.load_async = True

        recv_thread = MagicMock(spec=KVCacheStoreRecvingThread)
        recv_thread.get_and_clear_receive_results.return_value = ({"r1"}, {"r1"})
        worker.kv_recv_thread = recv_thread
        worker.kv_send_thread = None

        loading_req_ids = {"r1"}
        meta = AscendConnectorMetadata(set(), loading_req_ids=loading_req_ids)
        done_s, done_r = worker.get_finished(set(), meta)
        self.assertEqual(done_s, set())
        self.assertEqual(done_r, {"r1"})
        recv_thread.get_and_clear_receive_results.assert_called_once_with(loading_req_ids, set())
        self.assertEqual(worker.get_failed_requests(), {"r1"})
        recv_thread.get_and_clear_failed_requests.assert_not_called()

        recv_thread.reset_mock()
        recv_thread.get_and_clear_receive_results.return_value = (set(), set())
        meta = AscendConnectorMetadata({"r_preempted"}, loading_req_ids=set())
        worker.get_finished(set(), meta)
        recv_thread.get_and_clear_receive_results.assert_called_once_with(set(), {"r_preempted"})

    def test_get_finished_layerwise_send_thread(self):
        worker = self._make_worker(kv_role="kv_producer")
        worker.use_layerwise = True

        send_thread = MagicMock()
        send_thread.get_and_clear_finished_requests.return_value = set()
        worker.kv_send_thread = send_thread
        worker.kv_recv_thread = None

        meta = AscendConnectorMetadata(set())
        done_s, done_r = worker.get_finished(set(), meta)
        self.assertEqual(done_s, set())
        self.assertEqual(done_r, set())
        send_thread.get_and_clear_finished_requests.assert_called_once_with()


class TestKVPoolWorkerStartLoadKVAsync(unittest.TestCase):
    """Test start_load_kv with load_async=True."""

    def _make_worker(self):
        worker = make_worker(self, kv_role="kv_consumer", extra_config={"load_async": True})
        worker.load_async = True
        return worker

    def test_start_load_kv_async(self):
        worker = self._make_worker()
        recv_thread = MagicMock()
        worker.kv_recv_thread = recv_thread

        load_spec = LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=16, can_load=True, token_len=16)
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            block_ids=[0],
            block_hashes=["h0"],
            load_spec=load_spec,
        )
        meta = AscendConnectorMetadata(set())
        meta.add_request(req)
        worker.start_load_kv(meta)
        recv_thread.add_request.assert_called_once_with(req)

        recv_thread.reset_mock()
        worker = self._make_worker()
        worker.kv_recv_thread = recv_thread
        worker.start_load_kv(AscendConnectorMetadata(set()))
        recv_thread.add_request.assert_not_called()


class TestKVPoolWorkerProcessLayerData(unittest.TestCase):
    """Test process_layer_data and related layerwise methods."""

    def _make_worker(self):
        return make_worker(self, use_layerwise=True, extra_config={"backend": "memcache"})

    def _make_gva_worker(self, num_groups=1, *, dcp_size=1, dcp_rank=0):
        worker = make_worker(
            self,
            extra_config={"backend": "memcache"},
            use_layerwise=True,
            # Memcache uses per-rank DCP keys for TP=1 and PCP=DCP.
            pcp_size=dcp_size,
            pcp_rank=dcp_rank,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
            pp_partition=(2,) if dcp_size > 1 else None,
        )
        worker.layerwise_offload = True
        worker.num_kv_cache_groups = num_groups
        worker.cacheable_group_ids = list(range(num_groups))
        worker.group_uses_align_state = [False] * num_groups
        worker.metadata = worker.metadata * num_groups
        worker.grouped_block_size = worker.grouped_block_size * num_groups
        worker.kv_cache_group_families = ["default"] * num_groups
        worker.group_block_len = {group_id: [64] for group_id in range(num_groups)}
        worker.group_num_layers = {group_id: 1 for group_id in range(num_groups)}
        worker.page_size_bytes = 64
        worker.head_or_tp_rank = 0
        if num_groups > 1:
            # Re-bind the key layout so multi-group keys embed group_id
            # (model@group@hash@rank) exactly as production hybrid models
            # get at init. The worker was constructed with a single-group
            # config, so expand kv_cache_groups alongside grouped_block_size
            # before re-binding.
            worker.kv_cache_config.kv_cache_groups = list(worker.kv_cache_config.kv_cache_groups) * num_groups
            worker.layerwise_keys = worker.layerwise_backend.bind_layerwise_keys(
                vllm_config=worker.vllm_config,
                kv_cache_config=worker.kv_cache_config,
                model_name=worker.model_name,
                use_hybrid=True,
                grouped_block_size=worker.grouped_block_size,
            )
        worker.m_store = MagicMock()
        # Default save-path exists behavior: every key is missing from the
        # pool, so all candidate blocks are allocated and transferred.
        worker.m_store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
        return worker

    @staticmethod
    def _make_gva_request(num_groups=1, load_spec=None, can_save=None):
        block_ids_by_group = [[7 + group_id] for group_id in range(num_groups)]
        return ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            save_start_token=0,
            save_end_token=16,
            target_token_len=16,
            block_ids=block_ids_by_group[0],
            block_ids_by_group=block_ids_by_group,
            block_hashes=["h0"],
            can_save=can_save,
            load_spec=load_spec,
            block_ids_np=np.asarray(block_ids_by_group[0], dtype=np.int64),
            block_ids_by_group_np=[np.asarray(block_ids, dtype=np.int64) for block_ids in block_ids_by_group],
        )

    def _make_dspark_gva_worker(self, mixed):
        worker = self._make_gva_worker(num_groups=3)
        target_names = ["model.layers.0.attn", "model.layers.1.attn"]
        draft_names = ["draft.layers.2.attn", "draft.layers.3.attn"]
        spec = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=4, dtype=torch.bfloat16)
        worker.hf_config = SimpleNamespace(num_hidden_layers=2)
        worker.original_block_size = [16, 16, 16]
        worker.kv_cache_config = SimpleNamespace(
            num_blocks=16,
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=[target_names[0]] + ([draft_names[0]] if mixed else []), kv_cache_spec=spec
                ),
                KVCacheGroupSpec(layer_names=draft_names[1:] if mixed else draft_names, kv_cache_spec=spec),
                KVCacheGroupSpec(layer_names=[target_names[1]], kv_cache_spec=spec),
            ],
            dspark_draft_layer_names=tuple(draft_names),
        )
        return worker

    def test_paired_dspark_target_group_filter_preserves_mixed_groups_and_cacheability(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.dspark_prefix_cache import DSparkPrefixKeys

        for mixed in (False, True):
            for cacheable in ([0, 1, 2], [0, 1]):
                with self.subTest(mixed=mixed, cacheable=cacheable):
                    worker = self._make_dspark_gva_worker(mixed)
                    worker.cacheable_group_ids = cacheable.copy()
                    original_groups = worker.kv_cache_config.kv_cache_groups

                    worker.configure_dspark_prefix_cache(DSparkPrefixKeys("checkpoint", pp_size=1, tp_size=1))

                    self.assertEqual(worker.cacheable_group_ids, [group for group in cacheable if group != 1])
                    self.assertIs(worker.kv_cache_config.kv_cache_groups, original_groups)
                    self.assertEqual(worker.num_kv_cache_groups, 3)
                    self.assertEqual(worker.original_block_size, [16, 16, 16])
                    self.assertEqual(worker.grouped_block_size, [16, 16, 16])
                    self.assertEqual(worker.num_layers, 2)
                    self.assertTrue(
                        all(
                            group != 1
                            for groups in worker.physical_layer_to_group_layers.values()
                            for group, _ in groups
                        )
                    )

    def test_paired_dspark_gva_save_load_skips_only_draft_group_without_remapping_blocks(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.dspark_prefix_cache import DSparkPrefixKeys

        for mixed in (False, True):
            for paired in (False, True):
                with self.subTest(mixed=mixed, paired=paired):
                    worker = self._make_dspark_gva_worker(mixed)
                    if paired:
                        worker.configure_dspark_prefix_cache(DSparkPrefixKeys("checkpoint", pp_size=1, tp_size=1))
                    expected_groups = [0, 2] if paired else [0, 1, 2]
                    expected_keys = [f"llama-7b@{group}@h0@0" for group in expected_groups]
                    worker.m_store.batch_alloc.side_effect = lambda keys, sizes, ttl, session_ids=None: (
                        [101] * len(keys)
                    )
                    info = SimpleNamespace(size=lambda: 64, gva_list=lambda: [201])
                    worker.m_store.batch_get_key_info.side_effect = lambda keys, info=info, **kwargs: [info] * len(keys)
                    worker.m_store.batch_add_lease.side_effect = lambda keys, ttl: [0] * len(keys)

                    save = self._make_gva_request(num_groups=3, can_save=True)
                    worker._data_plane._alloc_gvas_for_save([save])
                    self.assertEqual(save.transfer.save_keys, expected_keys)
                    self.assertEqual(
                        [key for call in worker.m_store.batch_alloc.call_args_list for key in call.args[0]],
                        expected_keys,
                    )
                    for call in worker.m_store.batch_alloc.call_args_list:
                        self.assertEqual(call.args[3], ["r1"] * len(call.args[0]))
                    self.assertEqual(
                        [blocks.tolist() for blocks in save.transfer.block_ids_by_group_np], [[7], [8], [9]]
                    )
                    self.assertEqual(
                        [gvas.tolist() for gvas in save.transfer.block_gvas_by_group_np],
                        [[101], [0] if paired else [101], [101]],
                    )

                    load = self._make_gva_request(num_groups=3, load_spec=LoadSpec(0, 16, True))
                    worker._data_plane._prepare_load_gvas([load])
                    self.assertEqual(load.transfer.load_keys, expected_keys)
                    self.assertEqual(
                        [key for call in worker.m_store.batch_add_lease.call_args_list for key in call.args[0]],
                        expected_keys,
                    )
                    self.assertEqual(
                        [blocks.tolist() for blocks in load.transfer.block_ids_by_group_np], [[7], [8], [9]]
                    )
                    self.assertEqual(
                        [gvas.tolist() for gvas in load.transfer.load_block_gvas_by_group_np],
                        [[201], [] if paired else [201], [201]],
                    )
                    self.assertEqual(load.transfer.partial_load_gva_per_group, [0, 0, 0])

    def test_set_external_slot_release_waiter_gated_on_layerwise_transfer(self):
        waiter = MagicMock()

        worker = self._make_worker()
        worker.use_layerwise_transfer = False
        self.assertFalse(worker.set_external_slot_release_waiter(waiter))
        self.assertIsNone(worker.external_slot_release_waiter)

        worker.use_layerwise_transfer = True
        self.assertTrue(worker.set_external_slot_release_waiter(waiter))
        self.assertIs(worker.external_slot_release_waiter, waiter)

    def test_set_external_slot_release_waiter_updates_running_recv_thread(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
            KVCacheStoreLayerRecvingThread,
        )

        waiter = MagicMock()

        worker = self._make_worker()
        worker.use_layerwise_transfer = True
        worker.kv_recv_thread = MagicMock(spec=KVCacheStoreLayerRecvingThread)
        self.assertTrue(worker.set_external_slot_release_waiter(waiter))
        # A waiter registered after the receive thread started is handed
        # over to the thread directly, not just stored on the worker.
        self.assertIs(worker.kv_recv_thread.external_slot_release_waiter, waiter)

    def test_process_layer_data_empty_requests(self):
        worker = self._make_worker()
        worker.process_layer_data([])
        for layer_tasks in worker.layer_save_tasks:
            self.assertEqual(layer_tasks, [])
        for layer_tasks in worker.layer_load_tasks:
            self.assertEqual(layer_tasks, [])

    def test_layerwise_prefetch_window_advances_with_model_layer(self):
        """load(L) is submitted at model layer max(0, L - P), for every shard.

        A rank owns only part of the layers under KVPP. A window counted in
        local submissions skips the layers a rank does not own, so a rank that
        owns a late shard requests its whole partition during the first model
        layers: the transfer then runs at the front of the forward and competes
        with compute instead of overlapping the P layers before its consumer.
        """
        prefetch = 2
        for owned in ([0, 1, 2, 3, 4, 5, 6, 7], [5, 6, 7], [0, 1, 2]):
            with self.subTest(owned=owned):
                worker = make_worker(self, use_layerwise=True)
                worker.num_layers = 8
                worker.num_prefetch_layers = prefetch
                worker.current_layer = 0
                worker.next_layer_to_submit = 0
                worker.prefetch_layer_map = {}
                worker.layer_load_tasks = [[object()] if layer in owned else [] for layer in range(8)]
                recv_thread = MagicMock()
                worker.kv_recv_thread = recv_thread

                submitted_at: dict[int, int] = {}
                for model_layer in range(8):
                    worker.current_layer = model_layer
                    first_new = recv_thread.add_request.call_count
                    worker._submit_ready_layer_loads()
                    for call_index in range(first_new, recv_thread.add_request.call_count):
                        task = recv_thread.add_request.call_args_list[call_index].args[0]
                        self.assertNotIn(task.layer_id, submitted_at, "layer submitted twice")
                        submitted_at[task.layer_id] = model_layer

                self.assertEqual(set(submitted_at), set(owned))
                for layer_id in owned:
                    self.assertEqual(
                        submitted_at[layer_id],
                        max(0, layer_id - prefetch),
                        f"layer {layer_id} submitted at the wrong model layer",
                    )

    def test_empty_layerwise_step_reowns_task_lists(self):
        worker = self._make_worker()
        worker.use_layerwise = True
        worker.current_layer = worker.next_layer_to_submit = worker.num_layers
        worker.layerwise_retrievers = [object()]
        worker._attention_saved_layers = {0}
        worker.kv_send_thread = MagicMock()
        worker._wait_for_final_layer_save = MagicMock()
        old_save_tasks = worker.layer_save_tasks
        old_load_tasks = worker.layer_load_tasks

        worker.prepare_layerwise_step(AscendConnectorMetadata(set(), set()))

        self.assertEqual(worker.current_layer, 0)
        self.assertEqual(worker.next_layer_to_submit, 0)
        self.assertEqual(worker.layerwise_retrievers, [])
        self.assertEqual(worker._attention_saved_layers, set())
        for layer_id in range(worker.num_layers):
            self.assertIsNot(worker.layer_save_tasks[layer_id], old_save_tasks[layer_id])
            self.assertIsNot(worker.layer_load_tasks[layer_id], old_load_tasks[layer_id])

    def test_deferred_last_save_drains_when_next_step_binds(self):
        worker = make_worker(self, use_layerwise=True)
        worker._attention_saved_layers = {worker.num_layers - 1}
        worker.kv_send_thread = MagicMock()
        worker._wait_for_final_layer_save = MagicMock()

        worker.prepare_layerwise_step(AscendConnectorMetadata(set(), set()))

        worker._wait_for_final_layer_save.assert_called_once_with(worker.num_layers)
        self.assertFalse(worker._attention_saved_layers)

    def test_bound_layerwise_state_survives_deferred_start_and_mtp(self):
        for deferred in (False, True):
            for has_load in (False, True):
                with self.subTest(deferred=deferred, has_load=has_load):
                    self._check_bound_layerwise_step(deferred, has_load)

    def _check_bound_layerwise_step(self, deferred, has_load):
        # Two main-model layers plus one physical MTP layer. Later draft
        # forwards must not submit the same physical layer again.
        worker = make_worker(self, use_layerwise=True, num_layers=3)
        worker.layer_save_finished_events = [threading.Event() for _ in range(worker.num_layers)]
        worker.layer_load_finished_events = [threading.Event() for _ in range(worker.num_layers)]
        worker.sync_save_events = [MagicMock() for _ in range(worker.num_layers)]
        worker.kv_send_thread = MagicMock(request_queue=queue.Queue())
        worker.kv_recv_thread = MagicMock()
        worker.prefetch_layer_map = {}
        worker.use_block_key_layerwise = False
        worker.block_key_hybrid = False

        def prepare(requests, *, store_masks):
            for layer_id in range(worker.num_layers):
                worker.layer_save_tasks[layer_id] = [SimpleNamespace(block_ranges=[], layer_id=layer_id)]
                if has_load:
                    worker.layer_load_tasks[layer_id] = [object()]

        worker.process_layer_data = MagicMock(side_effect=prepare)

        def send(tasks):
            event = worker.layer_save_finished_events[tasks[0].layer_id]
            self.assertFalse(event.is_set(), "A stale completion event must not survive into the next step")
            event.set()

        worker.kv_send_thread.add_request.side_effect = send
        worker.kv_recv_thread.add_request.side_effect = lambda task: worker.layer_load_finished_events[
            task.layer_id
        ].set()
        connector = AscendStoreConnector.__new__(AscendStoreConnector)
        connector.use_layerwise = True
        connector.kv_role = "kv_producer"
        connector.save_decode_cache = False
        connector.can_put = True
        connector.connector_worker = worker
        connector._mamba_state = None

        for step in range(2):
            metadata = AscendConnectorMetadata(set())
            metadata.add_request(ReqMeta("request", token_len_chunk=16, block_ids=[1], block_hashes=[b"h0"]))
            connector.bind_connector_metadata(metadata)
            self.assertEqual(worker.current_layer, 0)
            self.assertEqual(worker.next_layer_to_submit, 0)
            self.assertEqual(worker._attention_saved_layers, set())
            self.assertTrue(all(not event.is_set() for event in worker.layer_save_finished_events))
            self.assertEqual(worker.process_layer_data.call_count, step + 1)
            current_tasks = worker.layer_save_tasks
            if not deferred:
                connector.start_load_kv(SimpleNamespace())
            for layer_id in range(worker.num_layers):
                if deferred and layer_id == worker.num_layers - 1:
                    # Deferred submission occurs between target and draft.
                    connector.start_load_kv(SimpleNamespace())
                    self.assertEqual(worker.current_layer, layer_id)
                    self.assertIs(worker.layer_save_tasks, current_tasks)
                connector.wait_for_layer_load(f"layers.{layer_id}")
                connector.save_kv_layer(f"layers.{layer_id}", None, None)
            for _ in range(2):
                connector.wait_for_layer_load("mtp")
                connector.save_kv_layer("mtp", None, None)
            self.assertEqual(worker.current_layer, worker.num_layers)
            self.assertEqual(worker.kv_send_thread.add_request.call_count, (step + 1) * worker.num_layers)
            self.assertEqual(
                worker.kv_recv_thread.add_request.call_count,
                (step + 1) * worker.num_layers if has_load else 0,
            )
            self.assertTrue(all(event.is_set() for event in worker.layer_save_finished_events))
            self.assertEqual(worker._attention_saved_layers, set(range(worker.num_layers)))

    def test_layerwise_load_is_prepared_before_next_save_allocation(self):
        worker = self._make_worker()
        worker.num_layers = 0
        call_order = []
        worker._data_plane._prepare_load_gvas = MagicMock(side_effect=lambda requests: call_order.append("load"))
        worker._data_plane._alloc_gvas_for_save = MagicMock(side_effect=lambda requests: call_order.append("save"))
        worker._build_shared_save_data = MagicMock()
        worker._build_shared_load_data = MagicMock()

        worker.process_layer_data([MagicMock()])

        self.assertEqual(call_order, ["load", "save"])

    def test_process_layer_data_reowns_task_lists_before_populating(self):
        worker = self._make_worker()
        old_save_tasks = worker.layer_save_tasks
        old_load_tasks = worker.layer_load_tasks
        save_marker = MagicMock()
        load_marker = MagicMock()
        worker._process_save_for_layer_batch = MagicMock(
            side_effect=lambda _requests, layer_id, *_args: worker.layer_save_tasks[layer_id].append(save_marker)
        )
        worker._process_load_for_layer_batch = MagicMock(
            side_effect=lambda _requests, layer_id, *_args: worker.layer_load_tasks[layer_id].append(load_marker)
        )
        worker._data_plane._prepare_load_gvas = MagicMock()
        worker._data_plane._alloc_gvas_for_save = MagicMock()
        worker._build_shared_save_data = MagicMock()
        worker._build_shared_load_data = MagicMock()

        worker.process_layer_data([MagicMock()])

        for layer_id in range(worker.num_layers):
            self.assertIsNot(worker.layer_save_tasks[layer_id], old_save_tasks[layer_id])
            self.assertIsNot(worker.layer_load_tasks[layer_id], old_load_tasks[layer_id])
            old_save_tasks[layer_id].clear()
            old_load_tasks[layer_id].clear()
            self.assertEqual(worker.layer_save_tasks[layer_id], [save_marker])
            self.assertEqual(worker.layer_load_tasks[layer_id], [load_marker])

    def test_build_shared_save_data_marks_last_actual_task(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
            KVCacheStoreLayerSendingThread,
        )

        worker = self._make_worker()
        worker.num_layers = 3
        worker.num_kv_cache_groups = 1
        first_task = LayerTransferTask(layer_id=0, block_ranges=[])
        last_task = LayerTransferTask(layer_id=1, block_ranges=[])
        worker.layer_save_tasks = [[first_task], [last_task], []]
        shared = SharedBlockData(
            block_ids_arr=np.asarray([0]),
            block_gvas_arr=np.asarray([100]),
            req_ids=["r1"],
            is_last_chunks=[True],
            save_keys=["k0"],
        )
        send_thread = object.__new__(KVCacheStoreLayerSendingThread)
        send_thread.build_shared_data = MagicMock(return_value=shared)
        worker.kv_send_thread = send_thread

        worker._build_shared_save_data()

        self.assertEqual(first_task.write_finish_keys, [])
        self.assertEqual(last_task.write_finish_keys, ["k0"])

    def test_process_save_for_layer_batch_skip_no_save(self):
        worker = self._make_worker()
        req = ReqMeta(req_id="r1", token_len_chunk=32, block_ids=[0, 1], block_hashes=["h0", "h1"], can_save=False)
        worker._process_save_for_layer_batch([req], 0)
        self.assertEqual(len(worker.layer_save_tasks[0]), 0)

    def test_process_save_for_layer_batch_skip_zero_range(self):
        worker = self._make_worker()
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            block_ids=[0, 1],
            block_hashes=["h0", "h1"],
            can_save=True,
            save_start_token=16,
            save_end_token=16,
        )
        worker._process_save_for_layer_batch([req], 0)
        self.assertEqual(len(worker.layer_save_tasks[0]), 0)

    def test_masked_block_runs_cached_across_layers(self):
        worker = self._make_worker()
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=48,
            block_ids=[0, 1, 2],
            block_hashes=["h0", "h1", "h2"],
            can_save=True,
            save_start_token=0,
            save_end_token=48,
        )
        req.transfer.store_masks = ([True, False, True],)

        worker._process_save_for_layer_batch([req], 0)
        worker._process_save_for_layer_batch([req], 1)

        expected_runs = [(0, 1), (2, 3)]
        for layer in (0, 1):
            runs = [(r.start_block, r.end_block) for r in worker.layer_save_tasks[layer][0].block_ranges]
            self.assertEqual(runs, expected_runs)
        self.assertEqual(len(worker._masked_runs_cache), 1)

        worker.process_layer_data([])
        self.assertEqual(worker._masked_runs_cache, {})

    def test_process_load_for_layer_batch_skips(self):
        for load_spec in (None, LoadSpec(0, 0, can_load=False, token_len=0)):
            with self.subTest(load_spec=load_spec):
                worker = self._make_worker()
                req = ReqMeta(
                    req_id="r1",
                    token_len_chunk=32,
                    block_ids=[0, 1],
                    block_hashes=["h0", "h1"],
                    load_spec=load_spec,
                )
                worker._process_load_for_layer_batch([req], 0)
                self.assertEqual(worker.layer_load_tasks[0], [])

    def test_reused_layer_loads_full_cached_prefix(self):
        worker = self._make_worker()
        worker.layerwise_offload = True
        worker._reused_layers_by_group = {0: {1}}
        request = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            block_ids=[0, 1],
            block_hashes=["h0", "h1"],
            load_spec=LoadSpec(
                vllm_cached_tokens=16,
                kvpool_cached_tokens=32,
                can_load=True,
                token_len=32,
            ),
        )

        worker._process_load_for_layer_batch([request], 0)
        worker._process_load_for_layer_batch([request], 1)

        independent_range = worker.layer_load_tasks[0][0].block_ranges[0]
        reused_range = worker.layer_load_tasks[1][0].block_ranges[0]
        self.assertEqual((independent_range.start_block, independent_range.end_block), (1, 2))
        self.assertEqual((reused_range.start_block, reused_range.end_block), (0, 2))

    def test_shared_load_data_preserves_layer_specific_blocks(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
            KVCacheStoreLayerRecvingThread,
            LayerBatchBuilder,
        )

        for case in ("prefix", "partial", "request", "group", "empty"):
            with self.subTest(case=case):
                worker = self._make_worker()
                worker.layerwise_offload = True
                worker.num_layers = 3
                worker.num_kv_cache_groups = 2
                request = ReqMeta(
                    req_id="r1",
                    token_len_chunk=32,
                    block_ids=[10, 11],
                    block_ids_np=np.asarray([10, 11]),
                    load_block_gvas_np=np.asarray([100, 200]),
                )
                request.transfer.partial_load_gva_per_group = [300, 400]
                other_request = ReqMeta(
                    req_id="r2",
                    token_len_chunk=32,
                    block_ids=[20, 21],
                    block_ids_np=np.asarray([20, 21]),
                    load_block_gvas_np=np.asarray([500, 600]),
                )
                # Start with the wider selection so subsequent builder calls
                # reuse scratch storage rather than allocate larger arrays.
                first = LayerTransferTask(0, [LayerBlockRange(request, 0, 2)])
                selected_request = other_request if case == "request" else request
                second = LayerTransferTask(
                    1,
                    [LayerBlockRange(selected_request, 1 if case == "prefix" else 0, 2)],
                    group_id=1 if case == "group" else 0,
                )
                if case == "partial":
                    first.block_ranges[0].end_block = 1
                    second.block_ranges[0].end_block = 1
                    second.block_ranges[0].partial_block_index = 1
                if case == "empty":
                    first.block_ranges = []
                third = LayerTransferTask(
                    2,
                    [
                        LayerBlockRange(r.request, r.start_block, r.end_block, r.partial_block_index)
                        for r in second.block_ranges
                    ],
                    group_id=second.group_id,
                )
                worker.layer_load_tasks = [[first], [second], [third]]
                database = SimpleNamespace(
                    group_block_len={0: [8, 8, 8], 1: [8, 8, 8]},
                    group_kv_caches_base_addr={0: [1000, 2000, 3000], 1: [4000, 5000, 6000]},
                    group_block_stride={},
                    group_layer_cache_entry_offsets={},
                )
                receiver = object.__new__(KVCacheStoreLayerRecvingThread)
                receiver.group_builders = {
                    group: LayerBatchBuilder(database, page_size_bytes=24, num_layers=3, group_id=group)
                    for group in range(2)
                }
                receiver.build_shared_data = MagicMock(wraps=receiver.build_shared_data)
                worker.kv_recv_thread = receiver

                worker._build_shared_load_data()

                expected_ids = [11] if case == "prefix" else [20, 21] if case == "request" else [10, 11]
                expected_gvas = [200] if case == "prefix" else [500, 600] if case == "request" else [100, 200]
                if case == "partial":
                    expected_gvas = [100, 300]
                np.testing.assert_array_equal(second.shared_block_data.block_ids_arr, expected_ids)
                np.testing.assert_array_equal(second.shared_block_data.block_gvas_arr, expected_gvas)
                self.assertIs(second.shared_block_data, third.shared_block_data)
                self.assertEqual(receiver.build_shared_data.call_count, 2)
                if case == "empty":
                    self.assertIsNone(first.shared_block_data)
                else:
                    self.assertIsNot(first.shared_block_data, second.shared_block_data)
                    np.testing.assert_array_equal(
                        first.shared_block_data.block_ids_arr, [10] if case == "partial" else [10, 11]
                    )
                    np.testing.assert_array_equal(
                        first.shared_block_data.block_gvas_arr, [100] if case == "partial" else [100, 200]
                    )

    def test_pcp_stagger_rotates_only_paired_shared_reads(self):
        worker = make_worker(
            self,
            use_layerwise=True,
            pcp_size=3,
            pcp_rank=2,
            enforce_eager=True,
            extra_config={"backend": "memcache"},
        )
        worker.kv_recv_thread = object.__new__(KVCacheStoreLayerRecvingThread)
        waiter = MagicMock()
        self.assertTrue(worker.set_external_slot_release_waiter(waiter))
        worker.layer_load_tasks = [[LayerTransferTask(i, [])] for i in range(worker.num_layers)]
        ids = np.array([7, 3, 1, 4, 6])
        gvas = ids * 100 + 42
        for leased in (False, True):
            with self.subTest(leased=leased):
                worker._uses_scheduler_lease = leased
                shared = SharedBlockData(ids, gvas, ["r1"], [True], load_keys=["lease"])
                worker.kv_recv_thread.build_shared_data = MagicMock(return_value=shared)
                worker._build_shared_load_data()

                worker.kv_recv_thread.build_shared_data.assert_called_once()
                for tasks in worker.layer_load_tasks:
                    self.assertIs(tasks[0].shared_block_data, shared)
                np.testing.assert_array_equal(shared.block_ids_arr, [4, 6, 7, 3, 1])
                np.testing.assert_array_equal(shared.block_gvas_arr, shared.block_ids_arr * 100 + 42)
                np.testing.assert_array_equal(ids, [7, 3, 1, 4, 6])
                self.assertEqual(shared.load_keys, ["lease"])
        # The receive thread waits at copy time, never during block selection.
        waiter.assert_not_called()

    def test_pcp_stagger_preserves_unsupported_reads(self):
        worker = make_worker(self, use_layerwise=True, pcp_size=2, pcp_rank=1, extra_config={"backend": "memcache"})
        for blocks in ([], [2], [2, 1, 2]):
            with self.subTest(blocks=blocks):
                ids = np.array(blocks, dtype=np.int64)
                gvas: np.ndarray = np.arange(len(ids)) + 100
                shared = SharedBlockData(ids, gvas, ["r1"], [True])
                worker._stagger_shared_read(shared)
                self.assertIs(shared.block_ids_arr, ids)
                self.assertIs(shared.block_gvas_arr, gvas)

    def test_pcp_stagger_skips_rank_zero_and_other_backends(self):
        for backend, size, rank in [("memcache", 1, 0), ("memcache", 2, 0), ("mooncake", 2, 1)]:
            with self.subTest(backend=backend, size=size, rank=rank):
                worker = make_worker(
                    self, use_layerwise=True, pcp_size=size, pcp_rank=rank, extra_config={"backend": backend}
                )
                self.assertFalse(worker._stagger_gva_reads)

    def test_shared_load_data_without_reuse_keeps_single_build_per_group(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
            KVCacheStoreLayerRecvingThread,
        )

        for has_shared_data in (False, True):
            with self.subTest(has_shared_data=has_shared_data):
                worker = self._make_worker()
                worker.layerwise_offload = False
                worker.num_layers = 2
                worker.num_kv_cache_groups = 3
                worker.layer_load_tasks = [
                    [LayerTransferTask(layer, [], group_id=group) for group in range(2)] for layer in range(2)
                ]
                shared = [
                    SharedBlockData(
                        block_ids_arr=np.asarray([group]),
                        block_gvas_arr=np.asarray([100 + group]),
                        req_ids=["r1"],
                        is_last_chunks=[True],
                    )
                    for group in range(2)
                ]
                original_ids = [data.block_ids_arr for data in shared]
                original_gvas = [data.block_gvas_arr for data in shared]
                receiver = object.__new__(KVCacheStoreLayerRecvingThread)
                receiver.build_shared_data = MagicMock(side_effect=shared if has_shared_data else [None, None])
                worker.kv_recv_thread = receiver

                worker._build_shared_load_data()

                self.assertEqual(receiver.build_shared_data.call_count, 2)
                for layer in range(2):
                    for group in range(2):
                        self.assertIs(
                            worker.layer_load_tasks[layer][group].shared_block_data,
                            shared[group] if has_shared_data else None,
                        )
                for group in range(2):
                    self.assertIs(shared[group].block_ids_arr, original_ids[group])
                    self.assertIs(shared[group].block_gvas_arr, original_gvas[group])

    def test_mtp_load_uses_safe_extent_not_store_skip_extent(self):
        worker = self._make_worker()
        worker.use_eagle = True
        worker.layerwise_offload = True
        worker.independent_layers = [0, 1]
        request = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            block_ids=[0, 1],
            block_hashes=["h0", "h1"],
            load_spec=LoadSpec(
                vllm_cached_tokens=16,
                kvpool_cached_tokens=16,
                can_load=True,
                kvpool_store_skip_tokens=32,
            ),
        )

        worker._process_load_for_layer_batch([request], 1)

        self.assertEqual(worker.layer_load_tasks[1], [])

    def test_mtp_gva_prepare_uses_safe_extent_not_store_skip_extent(self):
        worker = self._make_gva_worker()
        worker.use_eagle = True
        key_info = MagicMock()
        key_info.size.return_value = 64
        key_info.gva_list.return_value = [201]
        worker.m_store.batch_get_key_info.return_value = [key_info]
        worker.m_store.batch_add_lease.return_value = [0]
        request = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            block_ids_by_group=[[1, 2]],
            block_ids_by_group_np=[np.asarray([1, 2], dtype=np.int64)],
            block_hashes=["h0", "h1"],
            load_spec=LoadSpec(
                vllm_cached_tokens=16,
                kvpool_cached_tokens=16,
                can_load=True,
                kvpool_store_skip_tokens=32,
            ),
        )

        worker._data_plane._prepare_load_gvas([request])

        queried_keys = worker.m_store.batch_get_key_info.call_args.args[0]
        self.assertEqual(len(queried_keys), 1)

    def test_save_range_clamps_to_allocated_blocks(self):
        for offload in (False, True):
            for start_token in (768, 12288):
                with self.subTest(offload=offload, start_token=start_token):
                    worker = self._make_gva_worker()
                    worker.layerwise_offload = offload
                    worker.hash_block_size = 768
                    worker.grouped_block_size = [768]
                    worker.m_store.batch_alloc.side_effect = lambda keys, *args: [201] * len(keys)
                    request = ReqMeta(
                        req_id="save-clamp",
                        token_len_chunk=6144,
                        target_token_len=12672,
                        save_start_token=start_token,
                        save_end_token=12288,
                        can_save=True,
                        block_ids=list(range(1, 9)),
                        block_ids_by_group=[list(range(1, 9))],
                        block_ids_by_group_np=[np.arange(1, 9, dtype=np.int64)],
                        block_hashes=[b"h" + bytes([i]) for i in range(16)],
                        partial_block_index=16,
                    )
                    worker._data_plane._alloc_gvas_for_save([request])
                    worker._process_save_for_layer_batch([request], 0)
                    if start_token == 12288:
                        worker.m_store.batch_alloc.assert_not_called()
                        self.assertEqual(worker.layer_save_tasks[0], [])
                    else:
                        self.assertEqual(len(worker.m_store.batch_alloc.call_args.args[0]), 7)
                        ranges = worker.layer_save_tasks[0][0].block_ranges
                        self.assertEqual([(r.start_block, r.end_block) for r in ranges], [(1, 8)])
                        self.assertTrue(all(r.partial_block_index is None for r in ranges))
                        self.assertEqual(request.transfer.block_gvas_by_group_np[0].shape, (8,))
                        database = SimpleNamespace(
                            group_block_len={0: [64]},
                            group_kv_caches_base_addr={0: [1024]},
                            group_block_stride={0: [64]},
                            group_layer_cache_entry_offsets={0: [0, 1]},
                        )
                        builder = LayerBatchBuilder(database, page_size_bytes=64, num_layers=1)
                        task = worker.layer_save_tasks[0][0]
                        actual_ids, _ = builder._require_request_arrays(task.block_ranges[0], is_save=True)
                        self.assertIs(actual_ids, request.transfer.block_ids_by_group_np[0])
                        shared = builder.build_shared(task, is_save=True)
                        self.assertEqual(shared.block_ids_arr.tolist(), list(range(2, 9)))
                    self.assertEqual(request.transfer.partial_save_gva_per_group, [0])

    def test_oversized_load_plan_fails_only_affected_request(self):
        worker = self._make_gva_worker()
        worker.layerwise_offload = False
        worker.hash_block_size = 768
        worker.grouped_block_size = [768]
        bad = ReqMeta(
            req_id="stale-plan",
            token_len_chunk=5376,
            target_token_len=19000,
            block_ids=list(range(1, 9)),
            block_ids_by_group=[list(range(1, 9))],
            block_ids_by_group_np=[np.arange(1, 9, dtype=np.int64)],
            block_hashes=[b"h" + bytes([i]) for i in range(25)],
            load_spec=LoadSpec(768, 12288, True),
        )
        worker._data_plane._prepare_load_gvas([bad])
        self.assertFalse(bad.load_spec.can_load)
        self.assertFalse(bad.can_save)
        self.assertEqual(worker.get_block_ids_with_load_errors(), set(range(1, 9)))
        worker.m_store.batch_get_key_info.assert_not_called()
        worker._process_load_for_layer_batch([bad], 0)
        self.assertEqual(worker.layer_load_tasks[0], [])

        good = ReqMeta(
            req_id="healthy",
            token_len_chunk=768,
            target_token_len=768,
            block_ids=[777],
            block_ids_by_group=[[777]],
            block_ids_by_group_np=[np.asarray([777], dtype=np.int64)],
            block_hashes=[b"healthy"],
            load_spec=LoadSpec(0, 768, True),
        )
        info = SimpleNamespace(size=lambda: 64, gva_list=lambda: [201])
        worker.m_store.batch_get_key_info.return_value = [info]
        worker.m_store.batch_add_lease.return_value = [0]
        worker._data_plane._prepare_load_gvas([good])
        self.assertTrue(good.load_spec.can_load)
        self.assertEqual(good.transfer.load_block_gvas_by_group_np[0].tolist(), [201])
        self.assertNotIn(777, worker.get_block_ids_with_load_errors())

    def test_layerwise_load_uses_resident_gva_queried_under_lease(self):
        worker = self._make_gva_worker()
        address = 201

        def lease(keys, ttl):
            nonlocal address
            address = 301
            return [0]

        worker.m_store.batch_add_lease.side_effect = lease
        worker.m_store.batch_get_key_info.side_effect = lambda keys: [
            SimpleNamespace(size=lambda: 64, gva_list=lambda: [0, address])
        ]
        request = self._make_gva_request(load_spec=LoadSpec(0, 16, True))

        worker._data_plane._prepare_load_gvas([request])

        worker.m_store.batch_get_key_info.assert_called_once()
        self.assertIn(301, request.transfer.load_block_gvas_by_group_np[0])
        self.assertNotIn(201, request.transfer.load_block_gvas_by_group_np[0])
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())

    def test_layerwise_load_batches_groups_and_preserves_partial_destinations(self):
        worker = self._make_gva_worker(2)
        worker.grouped_block_size = [16, 32]
        worker._reused_layers_by_group = {0: {0}, 1: {1}}
        worker._snapshot_keys = {"grouped-load": {0: {2: "snapshot-group-0"}, 1: {1: "snapshot-group-1"}}}
        request = ReqMeta(
            req_id="grouped-load",
            token_len_chunk=16,
            target_token_len=56,
            block_ids=[7, 8, 9],
            block_ids_by_group=[[7, 8, 9], [10, 11]],
            block_ids_by_group_np=[np.asarray([7, 8, 9]), np.asarray([10, 11])],
            block_hashes=["h0", "h1"],
            load_spec=LoadSpec(0, 40, True, layerwise_previous_step=True),
        )
        pinned = [SimpleNamespace(size=lambda: 64, gva_list=lambda value=value: [value]) for value in range(301, 306)]
        public = [0, 1, 3]
        private = [2, 4]
        worker.m_store.batch_get_key_info.side_effect = [
            [pinned[index] for index in indices] for indices in (public, private)
        ]
        worker.m_store.batch_add_lease.side_effect = [[0] * 3, [0] * 2]

        worker._data_plane._prepare_load_gvas([request])

        self.assertEqual(worker.m_store.batch_get_key_info.call_count, 2)
        public_keys, partial_keys = [call.args[0] for call in worker.m_store.batch_add_lease.call_args_list]
        self.assertEqual(len(public_keys), 3)
        self.assertEqual(len(partial_keys), 2)
        keys = [*public_keys[:2], partial_keys[0], public_keys[2], partial_keys[1]]
        self.assertEqual(request.transfer.load_block_gvas_by_group_np[0].tolist(), [301, 302, 0])
        self.assertEqual(request.transfer.load_block_gvas_by_group_np[1].tolist(), [304, 0])
        self.assertEqual(request.transfer.partial_load_gva_per_group, [303, 305])
        self.assertEqual(request.transfer.load_keys, keys)
        self.assertEqual(worker._step_load_keys, set(keys))

    def test_ssd_load_rewarms_without_a_lease_and_queries_the_new_pinned_address(self):
        for first_status, final_status in ((-3101, 0), (-3102, 0), (-3101, -3101), (-1, 0)):
            with self.subTest(first_status=first_status, final_status=final_status):
                worker = self._make_gva_worker()
                store = worker.m_store
                resident = SimpleNamespace(size=lambda: 64, gva_list=lambda: [101])
                warmed = SimpleNamespace(size=lambda: 64, gva_list=lambda: [201])
                pinned = SimpleNamespace(size=lambda: 64, gva_list=lambda: [301])
                store.batch_add_lease.side_effect = [[0, first_status], [final_status]]
                store.batch_get_key_info.side_effect = [[resident, warmed], [pinned]]

                leased_ssd = first_status != -1 and final_status == 0
                self.assertEqual(
                    worker._data_plane._lease_load_gvas(["resident", "ssd"]), [101, 301 if leased_ssd else 0]
                )

                operations = [
                    call.batch_add_lease(["resident", "ssd"], LAYERWISE_READ_LEASE_TTL_MS),
                    call.batch_get_key_info(["resident", "ssd"]),
                ]
                if first_status != -1:
                    operations.append(call.batch_add_lease(["ssd"], LAYERWISE_READ_LEASE_TTL_MS))
                if leased_ssd:
                    operations.append(call.batch_get_key_info(["ssd"]))
                self.assertEqual(store.mock_calls, operations)
                self.assertEqual(worker._step_load_keys, {"resident", "ssd"} if leased_ssd else {"resident"})

    def test_scheduler_public_and_worker_private_snapshot_share_a_step(self):
        worker = self._make_gva_worker()
        worker._reused_layers_by_group = {0: {0}}
        request = self._make_multi_block_gva_request(["h0", "h1"])
        request.load_spec = LoadSpec(0, 24, True, layerwise_previous_step=True)
        worker._snapshot_keys = {request.req_id: {0: {1: "private-tail"}}}
        public = worker._make_layerwise_full_key(0, "h0")
        worker._scheduler_gva_read_lease = SchedulerGvaReadLease(0, {public: 401}, time.time() + 30)
        pinned = SimpleNamespace(size=lambda: 64, gva_list=lambda: [301])
        worker.m_store.batch_get_key_info.return_value = [pinned]
        worker.m_store.batch_add_lease.return_value = [0]

        worker._data_plane._prepare_load_gvas([request])

        self.assertEqual(request.transfer.load_block_gvas_by_group_np[0].tolist(), [401, 0])
        self.assertEqual(request.transfer.partial_load_gva_per_group, [301])
        worker.m_store.batch_add_lease.assert_called_once()
        self.assertEqual(worker.m_store.batch_add_lease.call_args.args[0], ["private-tail"])
        self.assertTrue(worker._uses_scheduler_lease)
        self.assertEqual(worker._step_load_keys, {"private-tail"})

    def test_layer_read_submits_all_addresses_in_one_sdk_call(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.kv_transfer import (
            KVCacheStoreLayerRecvingThread,
            LayerBatchBuilder,
        )
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import (
            LayerLoadTask,
            SharedBlockData,
        )

        shared = SharedBlockData(np.array([0, 1]), np.array([1000, 2000]), ["req"], [False])
        task = LayerTransferTask(0, [], shared_block_data=shared)
        receiver = KVCacheStoreLayerRecvingThread.__new__(KVCacheStoreLayerRecvingThread)
        database = SimpleNamespace(
            group_block_len={0: [2, 2]},
            group_kv_caches_base_addr={0: [10, 20]},
            group_block_stride={0: [2, 2]},
            group_layer_cache_entry_offsets={0: [0, 2]},
        )
        receiver.group_builders = [LayerBatchBuilder(database, 4, 1)]
        receiver.final_layer_id = 1
        receiver.load_disabled = threading.Event()
        receiver.layer_load_finished_events = [threading.Event()]
        receiver.external_slot_release_waiter = None
        receiver.m_store = MagicMock()
        batch_copy = receiver.m_store.store.batch_copy
        batch_copy.return_value = 0
        for uses_scheduler_lease, sdk_args in ((False, (1,)), (True, (1, 1))):
            with self.subTest(uses_scheduler_lease=uses_scheduler_lease):
                batch_copy.reset_mock()
                data = LayerLoadTask((), [task], 0, uses_scheduler_lease=uses_scheduler_lease)
                with patch.object(receiver, "_wait_for_reuse_saves", return_value=True):
                    self.assertTrue(receiver._copy_gva_layers(data))
                batch_copy.assert_called_once()
                gvas, addrs, sizes, *flags = batch_copy.call_args.args
                np.testing.assert_array_equal(gvas, [1000, 1002, 2000, 2002])
                np.testing.assert_array_equal(addrs, [10, 20, 12, 22])
                np.testing.assert_array_equal(sizes, [2, 2, 2, 2])
                self.assertEqual(tuple(flags), sdk_args)

    def test_scheduler_read_lease_uses_worker_lookup_only_for_missing_keys(self):
        for scheduler_hit in (True, False):
            with self.subTest(scheduler_hit=scheduler_hit):
                worker = self._make_gva_worker()
                request = self._make_gva_request(load_spec=LoadSpec(0, 16, True))
                key = worker._make_layerwise_full_key(0, "h0")
                worker._scheduler_gva_read_lease = SchedulerGvaReadLease(
                    0, {key: 401} if scheduler_hit else {}, time.time() + 30
                )
                resident = SimpleNamespace(size=lambda: 64, gva_list=lambda: [301])
                worker.m_store.batch_get_key_info.return_value = [resident]
                worker.m_store.batch_add_lease.return_value = [0]

                worker._data_plane._prepare_load_gvas([request])

                self.assertEqual(
                    request.transfer.load_block_gvas_by_group_np[0].tolist(), [401 if scheduler_hit else 301]
                )
                if not scheduler_hit:
                    worker.m_store.batch_get_key_info.assert_called_once_with([key])
                    worker.m_store.batch_add_lease.assert_called_once()
                    self.assertFalse(worker._uses_scheduler_lease)
                else:
                    worker.m_store.batch_get_key_info.assert_not_called()
                    worker.m_store.batch_add_lease.assert_not_called()
                    self.assertTrue(worker._uses_scheduler_lease)
                    meta = AscendConnectorMetadata(set())
                    meta.scheduler_gva_read_lease = worker._scheduler_gva_read_lease
                    worker.kv_recv_thread = MagicMock()
                    with patch.object(worker, "_drain_attention_transfers") as drain:
                        worker.get_finished(set(), meta)
                        drain.assert_called_once_with(full=True)
                    self.assertEqual(worker.build_connector_worker_meta().completed_events, {0: 1})
                    self.assertIsNone(worker.build_connector_worker_meta())
                    worker.m_store.batch_remove_lease.assert_not_called()

    def test_scheduler_read_lease_reports_each_step_once_in_completion_order(self):
        worker = self._make_gva_worker()
        steps = [AscendConnectorMetadata(set()), AscendConnectorMetadata(set())]
        for event_id, meta in enumerate(steps):
            meta.scheduler_gva_read_lease = SchedulerGvaReadLease(event_id, {"K1": 401}, time.time() + 30)
        for event_id in (1, 0):
            worker.get_finished(set(), steps[event_id])
            self.assertEqual(worker.build_connector_worker_meta().completed_events, {event_id: 1})
            worker.get_finished(set(), steps[event_id])
            self.assertIsNone(worker.build_connector_worker_meta())
        worker.m_store.batch_remove_lease.assert_not_called()

    def test_scheduler_read_lease_warns_and_keeps_scheduler_allocations(self):
        for expired in (False, True):
            with self.subTest(expired=expired):
                worker = self._make_gva_worker()
                request = self._make_gva_request(load_spec=LoadSpec(0, 16, True))
                key = worker._make_layerwise_full_key(0, "h0")
                deadline = 10_300
                worker._scheduler_gva_read_lease = SchedulerGvaReadLease(0, {key: 401}, deadline)

                with (
                    patch(
                        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva.time"
                    ) as clock,
                    patch(
                        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva.logger.warning"
                    ) as warning,
                ):
                    clock.time.return_value = deadline if expired else deadline - 1
                    worker._data_plane._prepare_load_gvas([request])

                clock.time.assert_called_once_with()
                clock.monotonic.assert_not_called()
                if expired:
                    warning.assert_called_once()
                else:
                    warning.assert_not_called()
                self.assertEqual(request.transfer.load_block_gvas_by_group_np[0].tolist(), [401])
                self.assertTrue(worker._uses_scheduler_lease)
                worker.m_store.batch_get_key_info.assert_not_called()
                worker.m_store.batch_add_lease.assert_not_called()

    def test_batched_load_unmatched_partial_fails_fast(self):
        worker = self._make_gva_worker(2)
        keys = ["group0-full", "group0-partial", "group1-full", "group1-partial"]
        worker.m_store.batch_get_key_info.return_value = [
            SimpleNamespace(size=lambda: 64, gva_list=lambda value=value: [value]) for value in (301, 0, 303, 0)
        ]
        worker.m_store.batch_add_lease.return_value = [0, -3101, 0, -3101]

        self.assertEqual(worker._data_plane._lease_load_gvas(keys), [301, 0, 303, 0])

        self.assertEqual(worker.m_store.batch_add_lease.call_count, 1)
        self.assertEqual(worker.m_store.batch_add_lease.call_args.args[0], keys)
        self.assertEqual(worker._step_load_keys, {"group0-full", "group1-full"})

    @staticmethod
    def _make_multi_block_gva_request(block_hashes):
        block_ids = list(range(7, 7 + len(block_hashes)))
        return ReqMeta(
            req_id="indexed-load",
            token_len_chunk=16 * len(block_hashes),
            target_token_len=16 * len(block_hashes),
            block_ids=block_ids,
            block_ids_by_group=[block_ids],
            block_ids_np=np.asarray(block_ids, dtype=np.int64),
            block_ids_by_group_np=[np.asarray(block_ids, dtype=np.int64)],
            block_hashes=block_hashes,
            load_spec=LoadSpec(0, 16 * len(block_hashes), True),
        )

    def test_layerwise_lease_refresh_scatters_one_pinned_address_to_duplicate_keys(self):
        worker = self._make_gva_worker()
        request = self._make_multi_block_gva_request(["h0", "h1", "h0"])
        pinned = [SimpleNamespace(size=lambda: 64, gva_list=lambda gva=gva: [gva]) for gva in (301, 302)]
        worker.m_store.batch_get_key_info.return_value = pinned
        worker.m_store.batch_add_lease.return_value = [0, 0]

        worker._data_plane._prepare_load_gvas([request])

        self.assertEqual(request.transfer.load_block_gvas_by_group_np[0].tolist(), [301, 302, 301])
        queried = worker.m_store.batch_get_key_info.call_args_list[0].args[0]
        self.assertEqual(queried, [worker._make_layerwise_full_key(0, name) for name in ("h0", "h1")])
        self.assertEqual(request.transfer.load_keys, [*queried, queried[0]])
        self.assertEqual(worker._step_load_keys, set(queried))

    def test_layerwise_step_shares_public_lease_and_isolates_a_missing_request(self):
        worker = self._make_gva_worker()
        first = self._make_multi_block_gva_request(["h0"])
        second = self._make_multi_block_gva_request(["h0"])
        second.req_id = "second"
        second.transfer.block_ids_by_group_np[0] = np.asarray([20])
        missing = self._make_multi_block_gva_request(["scheduler-hit", "missing"])
        missing.req_id = "missing"
        scheduler_key = worker._make_layerwise_full_key(0, "scheduler-hit")
        worker._scheduler_gva_read_lease = SchedulerGvaReadLease(0, {scheduler_key: 401}, time.time() + 30)
        pinned = SimpleNamespace(size=lambda: 64, gva_list=lambda: [301])
        worker.m_store.batch_get_key_info.return_value = [pinned, None]
        worker.m_store.batch_add_lease.return_value = [0, -1]
        shared_key = worker._make_layerwise_full_key(0, "h0")
        missing_key = worker._make_layerwise_full_key(0, "missing")

        worker._data_plane._prepare_load_gvas([first, second, missing])

        worker.m_store.batch_get_key_info.assert_called_once_with([shared_key, missing_key])
        worker.m_store.batch_add_lease.assert_called_once_with([shared_key, missing_key], LAYERWISE_READ_LEASE_TTL_MS)
        self.assertEqual(first.transfer.load_block_gvas_np.tolist(), [301])
        self.assertEqual(second.transfer.load_block_gvas_np.tolist(), [301])
        self.assertFalse(missing.load_spec.can_load)
        self.assertIsNone(missing.transfer.load_block_gvas_by_group_np)
        self.assertEqual(worker._step_load_keys, {shared_key})
        self.assertFalse(worker._uses_scheduler_lease)

    def test_layerwise_lease_refresh_has_linear_key_lookup_work(self):
        operations = {"eq": 0, "hash": 0}

        class CountedKey(str):
            def __eq__(self, other: object) -> bool:
                operations["eq"] += 1
                return str.__eq__(self, other)

            def __hash__(self) -> int:
                operations["hash"] += 1
                return str.__hash__(self)

        count = 128
        worker = self._make_gva_worker()
        request = self._make_multi_block_gva_request([f"h{index}" for index in range(count)])
        worker._make_layerwise_full_key = lambda group, block_hash: CountedKey(f"full@{group}@{block_hash}")
        pinned = [SimpleNamespace(size=lambda: 64, gva_list=lambda gva=gva: [gva]) for gva in range(2000, 2000 + count)]
        worker.m_store.batch_get_key_info.return_value = pinned
        worker.m_store.batch_add_lease.return_value = [0] * count
        operations["eq"] = operations["hash"] = 0

        worker._data_plane._prepare_load_gvas([request])
        lookup_work = sum(operations.values())

        self.assertEqual(request.transfer.load_block_gvas_by_group_np[0].tolist(), list(range(2000, 2000 + count)))
        self.assertEqual(request.transfer.load_keys, [f"full@0@h{index}" for index in range(count)])
        self.assertEqual(worker._step_load_keys, set(request.transfer.load_keys))
        worker.m_store.batch_get_key_info.assert_called_once()
        worker.m_store.batch_add_lease.assert_called_once()
        # Bound key operations rather than elapsed time or implementation details;
        # a separate linear scan for every refreshed block must fail this guard.
        self.assertLessEqual(lookup_work, 16 * count)

    def test_layerwise_lease_refresh_keeps_sparse_success_indices(self):
        worker = self._make_gva_worker()
        request = self._make_multi_block_gva_request(["h0", "h1", "h2"])
        pinned = [SimpleNamespace(size=lambda: 64, gva_list=lambda gva=gva: [gva]) for gva in (301, 302, 303)]
        worker.m_store.batch_get_key_info.return_value = pinned
        worker.m_store.batch_add_lease.return_value = [0, -1, 0]

        worker._data_plane._prepare_load_gvas([request])
        self.assertFalse(request.load_spec.can_load)

        queried = worker.m_store.batch_get_key_info.call_args_list[0].args[0]
        worker.m_store.batch_get_key_info.assert_called_once()
        self.assertEqual(worker._step_load_keys, {queried[0], queried[2]})
        self.assertIsNone(request.transfer.load_block_gvas_by_group_np)

    def test_layerwise_lease_refresh_rejects_malformed_metadata(self):
        for malformed in (None, [], [SimpleNamespace(size=lambda: 64, gva_list=lambda: [301])]):
            with self.subTest(malformed=malformed):
                worker = self._make_gva_worker()
                request = self._make_multi_block_gva_request(["h0", "h1"])
                worker.m_store.batch_get_key_info.return_value = malformed
                worker.m_store.batch_add_lease.return_value = [0, 0]

                worker._data_plane._prepare_load_gvas([request])

                self.assertFalse(request.load_spec.can_load)
                self.assertIsNone(request.transfer.load_block_gvas_by_group_np)
                queried = worker.m_store.batch_get_key_info.call_args.args[0]
                self.assertEqual(worker._step_load_keys, set(queried))

    def test_layerwise_leased_lookup_keeps_partial_index(self):
        worker = self._make_gva_worker()
        request = self._make_multi_block_gva_request(["h0", "h1", "unused"])
        request.block_hashes = ["h0", "h1"]
        request.target_token_len = 56
        request.load_spec = LoadSpec(40, 40, True, layerwise_previous_step=True)
        worker._reused_layers_by_group = {0: {1}}
        worker._snapshot_keys[request.req_id] = {0: {2: worker._make_layerwise_partial_key(request, 0, 2, 40)}}
        pinned = [SimpleNamespace(size=lambda: 64, gva_list=lambda gva=gva: [gva]) for gva in (301, 302, 303)]
        worker.m_store.batch_get_key_info.side_effect = [pinned[:2], pinned[2:]]
        worker.m_store.batch_add_lease.side_effect = [[0, 0], [0]]

        worker._data_plane._prepare_load_gvas([request])

        public_keys, partial_keys = [call.args[0] for call in worker.m_store.batch_add_lease.call_args_list]
        self.assertEqual(request.transfer.load_block_gvas_by_group_np[0].tolist(), [301, 302, 0])
        self.assertEqual(request.transfer.partial_load_gva_per_group, [303])
        self.assertEqual(worker._step_load_keys, set(public_keys + partial_keys))

    def test_full_pool_hit_uses_verified_extent(self):
        worker = self._make_gva_worker()
        worker.independent_layers = [0]
        key_info = MagicMock()
        key_info.size.return_value = 64
        key_info.gva_list.return_value = [201]
        worker.m_store.batch_get_key_info.return_value = [key_info]
        worker.m_store.batch_add_lease.return_value = [0]
        request = self._make_gva_request(
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=15,
                can_load=True,
                kvpool_store_skip_tokens=16,
            ),
            can_save=True,
        )

        worker._data_plane._prepare_load_gvas([request])
        worker._data_plane._alloc_gvas_for_save([request])
        worker._process_load_for_layer_batch([request], 1)
        worker._process_save_for_layer_batch([request], 1)

        queried_keys = worker.m_store.batch_get_key_info.call_args.args[0]
        self.assertEqual(len(queried_keys), 1)
        self.assertNotIn("@partial@", queried_keys[0])
        worker.m_store.batch_alloc.assert_not_called()
        load_range = worker.layer_load_tasks[1][0].block_ranges[0]
        self.assertEqual((load_range.start_block, load_range.end_block), (0, 1))
        self.assertIsNone(load_range.partial_block_index)
        self.assertEqual(worker.layer_save_tasks[1], [])

    def test_initial_offload_reads_only_pages_covering_the_adopted_endpoint(self):
        for endpoint, pool_hit, expected_blocks in ((0, 64, 0), (15, 16, 1), (16, 64, 1), (31, 64, 2)):
            with self.subTest(endpoint=endpoint, pool_hit=pool_hit):
                worker = self._make_gva_worker()
                worker._reused_layers_by_group = {0: {1}}
                worker._compute_reachable_load_masks = MagicMock(return_value=None)
                info = SimpleNamespace(size=lambda: 64, gva_list=lambda: [201])
                worker.m_store.batch_get_key_info.side_effect = lambda keys, info=info, **kwargs: [info] * len(keys)
                worker.m_store.batch_add_lease.side_effect = lambda keys, ttl: [0] * len(keys)
                request = self._make_multi_block_gva_request(["h0", "h1", "h2", "h3"])
                request.load_spec = LoadSpec(0, endpoint, True, kvpool_store_skip_tokens=pool_hit)

                worker._data_plane._prepare_load_gvas([request])
                worker._process_load_for_layer_batch([request], 1)

                worker._compute_reachable_load_masks.assert_called_once_with(request, endpoint)
                if expected_blocks:
                    self.assertEqual(len(request.transfer.load_keys), expected_blocks)
                    load_range = worker.layer_load_tasks[1][0].block_ranges[0]
                    self.assertEqual((load_range.start_block, load_range.end_block), (0, expected_blocks))
                    self.assertIsNone(load_range.partial_block_index)
                else:
                    worker.m_store.batch_get_key_info.assert_not_called()
                    self.assertEqual(worker.layer_load_tasks[1], [])

    def test_partial_prefill_is_saved_and_loaded_for_reused_layer(self):
        worker = make_worker(self, extra_config={"backend": "memcache"}, use_layerwise=True)
        worker.layerwise_offload = True
        worker._reused_layers_by_group = {0: {1}}
        worker.num_kv_cache_groups = 1
        worker.grouped_block_size = [16]
        worker.kv_cache_group_families = ["default"]
        worker.group_block_len = {0: [64]}
        worker.group_num_layers = {0: 1}
        worker.hash_block_size = 16
        worker.page_size_bytes = 64
        worker.head_or_tp_rank = 0
        worker.m_store = MagicMock()
        worker.m_store.batch_alloc.return_value = [101]

        save_request = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            save_start_token=16,
            save_end_token=16,
            target_token_len=20,
            num_prompt_tokens=32,
            block_ids=[1, 2],
            block_hashes=["h0"],
            can_save=True,
            block_ids_np=np.asarray([1, 2], dtype=np.int64),
            block_ids_by_group_np=[np.asarray([1, 2], dtype=np.int64)],
        )
        worker._data_plane._alloc_gvas_for_save([save_request])
        worker._process_save_for_layer_batch([save_request], 1)

        assert save_request.transfer.save_keys is not None
        partial_key = save_request.transfer.save_keys[0]
        self.assertIn("@partial@r1@0@1@20@", partial_key)
        self.assertEqual(save_request.transfer.partial_save_gva_per_group, [101])
        save_range = worker.layer_save_tasks[1][0].block_ranges[0]
        self.assertEqual(save_range.partial_block_index, 1)

        normal_info = MagicMock()
        normal_info.size.return_value = 64
        normal_info.gva_list.return_value = [201]
        partial_info = MagicMock()
        partial_info.size.return_value = 64
        partial_info.gva_list.return_value = [202]
        worker.m_store.batch_get_key_info.side_effect = [[normal_info], [partial_info]]
        worker.m_store.batch_add_lease.return_value = [0]

        load_request = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            target_token_len=24,
            num_prompt_tokens=32,
            block_ids=[1, 2],
            block_hashes=["h0"],
            load_spec=LoadSpec(
                vllm_cached_tokens=20,
                kvpool_cached_tokens=20,
                can_load=True,
                layerwise_previous_step=True,
            ),
            block_ids_np=np.asarray([1, 2], dtype=np.int64),
            block_ids_by_group_np=[np.asarray([1, 2], dtype=np.int64)],
        )
        worker._data_plane._prepare_load_gvas([load_request])
        worker._process_load_for_layer_batch([load_request], 0)
        worker._process_load_for_layer_batch([load_request], 1)

        queried_keys = worker.m_store.batch_get_key_info.call_args.args[0]
        self.assertIn(partial_key, queried_keys)
        self.assertEqual(load_request.transfer.partial_load_gva_per_group, [202])
        self.assertEqual(worker.layer_load_tasks[0], [])
        block_range = worker.layer_load_tasks[1][0].block_ranges[0]
        self.assertEqual(
            (
                block_range.start_block,
                block_range.end_block,
                block_range.partial_block_index,
            ),
            (0, 1, 1),
        )

    def test_layerwise_lease_failure_is_not_copied(self):
        worker = self._make_gva_worker()
        key_info = MagicMock()
        key_info.size.return_value = 64
        key_info.gva_list.return_value = [201]
        worker.m_store.batch_get_key_info.return_value = [key_info]
        worker.m_store.batch_add_lease.return_value = [-1]
        request = self._make_gva_request(
            load_spec=LoadSpec(
                vllm_cached_tokens=16,
                kvpool_cached_tokens=16,
                can_load=True,
            ),
        )

        worker._data_plane._prepare_load_gvas([request])

        self.assertFalse(request.load_spec.can_load)
        self.assertEqual(request.transfer.load_keys, [])
        self.assertEqual(worker.get_block_ids_with_load_errors(), {7})

    def test_partial_lease_failure_reports_request_without_retry(self):
        worker = self._make_gva_worker()
        worker._reused_layers_by_group = {0: {0}}
        full_info = MagicMock()
        full_info.size.return_value = 64
        full_info.gva_list.return_value = [201]
        partial_info = MagicMock()
        partial_info.size.return_value = 64
        partial_info.gva_list.return_value = [0]
        worker.m_store.batch_get_key_info.side_effect = [[full_info], [partial_info]]
        worker.m_store.batch_add_lease.side_effect = [
            [0],
            [-3101],
            [0],
        ]
        request = ReqMeta(
            req_id="r1",
            token_len_chunk=16,
            target_token_len=24,
            block_ids=[7, 8],
            block_hashes=["h0"],
            load_spec=LoadSpec(
                vllm_cached_tokens=20,
                kvpool_cached_tokens=20,
                can_load=True,
                layerwise_previous_step=True,
            ),
            block_ids_np=np.asarray([7, 8], dtype=np.int64),
            block_ids_by_group_np=[np.asarray([7, 8], dtype=np.int64)],
        )
        partial_key = worker._make_layerwise_partial_key(request, 0, 1, 20)
        worker._reused_layers_by_group = {0: {1}}
        worker._snapshot_keys[request.req_id] = {0: {1: partial_key}}
        worker._data_plane._prepare_load_gvas([request])

        full_key = worker._make_layerwise_full_key(0, "h0")
        self.assertEqual(
            worker.m_store.batch_add_lease.call_args_list,
            [call([full_key], LAYERWISE_READ_LEASE_TTL_MS), call([partial_key], LAYERWISE_READ_LEASE_TTL_MS)],
        )
        self.assertFalse(request.load_spec.can_load)
        self.assertFalse(request.transfer.load_keys)
        self.assertEqual(worker._step_load_keys, {full_key})

    def test_multi_group_load_failure_reports_request_and_releases_leases(self):
        worker = self._make_gva_worker(2)
        valid_info = MagicMock()
        valid_info.size.return_value = 64
        valid_info.gva_list.return_value = [201]
        missing_info = MagicMock()
        missing_info.size.return_value = 0
        missing_info.gva_list.return_value = []
        worker.m_store.batch_get_key_info.return_value = [valid_info, missing_info]
        worker.m_store.batch_add_lease.return_value = [0, -1]
        request = self._make_gva_request(
            num_groups=2,
            load_spec=LoadSpec(
                vllm_cached_tokens=16,
                kvpool_cached_tokens=16,
                can_load=True,
            ),
        )

        worker._data_plane._prepare_load_gvas([request])
        self.assertFalse(request.load_spec.can_load)
        self.assertFalse(request.can_save)
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())
        self.assertEqual(worker.get_failed_requests(), {request.req_id})
        self.assertEqual(worker.get_failed_requests(), set())
        group0_key = worker._make_layerwise_full_key(0, "h0")
        self.assertIn(group0_key, worker._step_load_keys)
        worker.kv_recv_thread = MagicMock()
        with patch.object(worker, "_drain_attention_transfers") as drain:

            def release(keys):
                drain.assert_called_once_with(full=True)
                return -1

            worker.m_store.batch_remove_lease.side_effect = release
            worker.get_finished(set(), AscendConnectorMetadata(set()))
            worker.get_finished(set(), AscendConnectorMetadata(set()))
        worker.m_store.batch_remove_lease.assert_called_once_with([group0_key])
        worker.m_store.batch_write_finish.assert_not_called()

    def test_worker_physical_layer_index_supports_mtp_layers_namespace(self):
        worker = self._make_worker()

        self.assertEqual(
            worker._extract_physical_layer_index(
                "mtp.layers.0.self_attn",
            ),
            worker.num_layers,
        )

    @staticmethod
    def _make_hash_save_request(block_hashes, num_groups=1, req_id="hash-save", *, block_size=16, first_block_id=1):
        block_ids: np.ndarray = np.arange(first_block_id, first_block_id + len(block_hashes), dtype=np.int64)
        return ReqMeta(
            req_id=req_id,
            token_len_chunk=block_size * len(block_hashes),
            save_start_token=0,
            save_end_token=block_size * len(block_hashes),
            target_token_len=block_size * len(block_hashes),
            block_hashes=block_hashes,
            can_save=True,
            block_ids_np=block_ids,
            block_ids_by_group_np=[block_ids.copy() for _ in range(num_groups)],
        )

    def test_temporary_cross_layer_saves_batch_non_padding_blocks(self):
        for limit, expected_sizes in [(0, [3]), (2, [2, 1])]:
            with self.subTest(limit=limit):
                worker = self._make_gva_worker()
                self.assertEqual(worker.layerwise_max_transfer_blocks, 0)
                worker.layerwise_max_transfer_blocks = limit
                request = self._make_hash_save_request([b"h0", b"h1", b"h2", b"h3"], first_block_id=0)
                worker.m_store.batch_alloc.side_effect = lambda keys, *_: [
                    100 + int(key.rsplit("/", 1)[-1]) for key in keys
                ]

                saved = worker._data_plane.allocate_temporary_saves([request], 0)

                self.assertEqual(saved.block_ids_arr.tolist(), [1, 2, 3])
                self.assertEqual(saved.block_gvas_arr.tolist(), [101, 102, 103])
                self.assertEqual(
                    [len(call.args[0]) for call in worker.m_store.batch_alloc.call_args_list], expected_sizes
                )

    def test_save_hash_conversion_empty_single_and_long_prompt(self):
        for count in (0, 1, 4, 4096):
            with self.subTest(blocks=count):
                worker = self._make_gva_worker()
                hashes = [index.to_bytes(32, "big") for index in range(count)]
                request = self._make_hash_save_request(hashes)
                worker.m_store.batch_alloc.side_effect = lambda keys, *_: list(range(101, 101 + len(keys)))
                with patch(
                    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva.block_hash_to_str",
                    wraps=block_hash_to_str,
                ) as convert:
                    worker._data_plane._alloc_gvas_for_save([request])
                self.assertEqual(convert.call_count, count)
                self.assertEqual(request.transfer.save_keys, [f"llama-7b@{value.hex()}@0" for value in hashes])
                self.assertEqual(request.transfer.block_gvas_np.tolist(), list(range(101, 101 + count)))
                if not count:
                    worker.m_store.batch_alloc.assert_not_called()

    def test_save_hash_conversion_preserves_dcp_keys(self):
        for num_groups, rank in product((1, 2), (0, 1)):
            with self.subTest(groups=num_groups, rank=rank):
                worker = self._make_gva_worker(num_groups, dcp_size=2, dcp_rank=rank)
                hashes = [b"h0", b"h1"]
                request = self._make_hash_save_request(hashes, num_groups, block_size=32)
                worker.m_store.batch_alloc.side_effect = lambda keys, *_: [101] * len(keys)
                worker._data_plane._alloc_gvas_for_save([request])

                group_tags = [""] if num_groups == 1 else ["@0", "@1"]
                expected = [f"llama-7b{tag}@{value.hex()}@0" for tag in group_tags for value in hashes]
                keys = request.transfer.save_keys
                self.assertEqual([key.split("@layout:")[0] for key in keys], expected)
                for key in keys:
                    self.assertTrue(key.endswith(f"@dcp_size:2@dcp_rank:{rank}"), key)

    def test_save_hash_conversion_shared_across_group_block_sizes(self):
        worker = self._make_gva_worker(3)
        worker.grouped_block_size = [16, 16, 32]
        hashes = [index.to_bytes(32, "big") for index in range(4)]
        request = self._make_hash_save_request(hashes, num_groups=3)
        request.transfer.block_ids_by_group_np[2] = np.asarray([20, 21], dtype=np.int64)
        worker.m_store.batch_alloc.side_effect = lambda keys, *_: list(range(101, 101 + len(keys)))
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva.block_hash_to_str",
            wraps=block_hash_to_str,
        ) as convert:
            worker._data_plane._alloc_gvas_for_save([request])
        self.assertEqual(convert.call_count, 4)
        expected = [
            [f"llama-7b@{group}@{value.hex()}@0" for value in values]
            for group, values in enumerate((hashes, hashes, hashes[1::2]))
        ]
        self.assertEqual([call.args[0] for call in worker.m_store.batch_alloc.call_args_list], expected)
        self.assertEqual(request.transfer.save_keys, [key for keys in expected for key in keys])
        self.assertEqual(
            [gvas.tolist() for gvas in request.transfer.block_gvas_by_group_np],
            [[101, 102, 103, 104]] * 2 + [[101, 102]],
        )

    def test_save_hash_conversion_does_not_hash_skipped_prefix(self):
        class SkippedHash(bytes):
            def __hash__(self):
                raise AssertionError("A skipped hash must not enter the conversion cache")

        worker = self._make_gva_worker()
        request = self._make_hash_save_request([SkippedHash(b"prefix")] * 4096 + [b"suffix"])
        request.save_start_token = 4096 * 16
        worker.m_store.batch_alloc.return_value = [101]
        worker._data_plane._alloc_gvas_for_save([request])
        self.assertEqual(request.transfer.save_keys, [worker._make_layerwise_full_key(0, b"suffix".hex())])
        self.assertEqual(request.transfer.block_gvas_by_group_np[0].tolist(), [0] * 4096 + [101])

    def test_save_hash_conversion_retains_backend_rank_and_layout_coordinates(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import LayerwiseKeyBuilder
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.memcache_backend import make_full_key

        worker = self._make_gva_worker(num_groups=2)
        worker.metadata = [SimpleNamespace(head_or_tp_rank=3), SimpleNamespace(head_or_tp_rank=7)]
        worker.pp_rank, worker.pcp_rank = 1, 2
        worker.dcp_size = 2  # PCP replicas must save when DCP shards their KV.
        worker.layerwise_keys = LayerwiseKeyBuilder(
            lambda group, value, rank, stage: make_full_key("layout", group, value, rank, 2, stage, 3),
            pp_size=3,
            pcp_size=4,
            pcp_sharded_group_ids={1},
        )
        request = self._make_hash_save_request([b"hash"], num_groups=2)
        expected = [worker._make_layerwise_full_key(group, b"hash".hex()) for group in range(2)]
        worker.m_store.batch_alloc.return_value = [101]
        worker._data_plane._alloc_gvas_for_save([request])
        self.assertEqual(request.transfer.save_keys, expected)
        self.assertEqual(expected, ["layout@0@pp1@68617368@3", "layout@1@pp1@68617368@7@pcp_size:4@pcp_rank:2"])

    def test_save_hash_conversion_shared_prefix_and_call_lifetime(self):
        worker = self._make_gva_worker()
        worker.m_store.batch_alloc.side_effect = lambda keys, *_: [101] * len(keys)
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva.block_hash_to_str",
            wraps=block_hash_to_str,
        ) as convert:
            for step in range(2):
                requests = [
                    self._make_hash_save_request([b"prefix", b"first"], req_id="first"),
                    self._make_hash_save_request([bytes(bytearray(b"prefix")), "second"], req_id="second"),
                ]
                worker._data_plane._alloc_gvas_for_save(requests)
                self.assertEqual(convert.call_count, 3 * (step + 1))
                self.assertEqual(
                    requests[0].transfer.save_keys, [f"llama-7b@{value.hex()}@0" for value in (b"prefix", b"first")]
                )
                self.assertEqual(requests[1].transfer.save_keys, ["llama-7b@second@0"])
                self.assertEqual(requests[1].transfer.block_gvas_np.tolist(), [0, 101])
        # Each step rechecks both requests and allocates their missing keys.
        self.assertEqual(worker.m_store.batch_is_exist.call_count, 4)
        self.assertEqual(worker.m_store.batch_alloc.call_count, 4)

    def test_save_hash_conversion_preserves_masks_and_committed_prefix(self):
        worker = self._make_gva_worker()
        request = self._make_hash_save_request([b"h0", b"h1", b"h2", b"h3"])
        request.transfer.store_masks = ([True, True, False, True],)
        request.load_spec = LoadSpec(0, 16, True)
        worker.m_store.batch_is_exist.side_effect = lambda keys: [1, 0]
        worker.m_store.batch_alloc.return_value = [103]
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva.block_hash_to_str",
            wraps=block_hash_to_str,
        ) as convert:
            worker._data_plane._alloc_gvas_for_save([request])
        self.assertEqual([call.args[0] for call in convert.call_args_list], [b"h1", b"h3"])
        self.assertEqual(worker.m_store.batch_is_exist.call_args.args[0], ["llama-7b@6831@0", "llama-7b@6833@0"])
        self.assertEqual(worker.m_store.batch_alloc.call_args.args[0], ["llama-7b@6833@0"])
        self.assertEqual(request.transfer.save_keys, ["llama-7b@6833@0"])
        self.assertEqual(request.transfer.block_gvas_np.tolist(), [0, 0, 0, 103])

    def test_save_hash_conversion_keeps_duplicate_key_allocation_order(self):
        worker = self._make_gva_worker()
        request = self._make_hash_save_request([b"h0", b"h1", bytes(bytearray(b"h0")), ""])
        # Idempotent allocation returns the same GVA for the duplicate key.
        worker.m_store.batch_alloc.return_value = [101, 102, 101, 103]
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva.block_hash_to_str",
            wraps=block_hash_to_str,
        ) as convert:
            worker._data_plane._alloc_gvas_for_save([request])
        self.assertEqual(convert.call_count, 3)
        expected = ["llama-7b@6830@0", "llama-7b@6831@0", "llama-7b@6830@0", "llama-7b@@0"]
        self.assertEqual(worker.m_store.batch_alloc.call_args.args[0], expected)
        self.assertEqual(request.transfer.save_keys, expected)
        self.assertEqual(request.transfer.block_gvas_np.tolist(), [101, 102, 101, 103])

    def test_save_hash_conversion_rechecks_shared_prefix_commit_state(self):
        worker = self._make_gva_worker()
        requests = [
            self._make_hash_save_request([b"prefix", b"first"], req_id="first"),
            self._make_hash_save_request([b"prefix", b"second"], req_id="second"),
        ]
        worker.m_store.batch_is_exist.side_effect = [[0, 0], [1, 0]]
        worker.m_store.batch_alloc.side_effect = [[101, 102], [103]]
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva.block_hash_to_str",
            wraps=block_hash_to_str,
        ) as convert:
            worker._data_plane._alloc_gvas_for_save(requests)
        self.assertEqual(convert.call_count, 3)
        self.assertEqual(worker.m_store.batch_is_exist.call_count, 2)
        self.assertEqual(requests[0].transfer.block_gvas_np.tolist(), [101, 102])
        self.assertEqual(requests[1].transfer.block_gvas_np.tolist(), [0, 103])
        self.assertEqual(requests[1].transfer.save_keys, ["llama-7b@7365636f6e64@0"])

    def test_save_hash_conversion_allocation_failure_stops_remaining_requests(self):
        for allocation in (None, [], [0, 102]):
            with self.subTest(allocation=allocation):
                worker = self._make_gva_worker()
                requests = [
                    self._make_hash_save_request([b"h0", b"h1"], req_id="first"),
                    self._make_hash_save_request([b"other"], req_id="second"),
                ]
                worker.m_store.batch_alloc.return_value = allocation
                with patch(
                    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva.block_hash_to_str",
                    wraps=block_hash_to_str,
                ) as convert:
                    worker._data_plane._alloc_gvas_for_save(requests)
                self.assertEqual(convert.call_count, 2)
                self.assertTrue(worker._save_disabled.is_set())
                self.assertTrue(
                    all(request.can_save is False and request.transfer.save_keys == [] for request in requests)
                )
                worker.m_store.batch_alloc.assert_called_once()
                worker.m_store.batch_delete.assert_not_called()

    def test_committed_blocks_are_skipped_and_missing_blocks_allocated(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import (
            LAYERWISE_READ_LEASE_TTL_MS,
        )

        worker = self._make_gva_worker()
        fresh_key = worker._make_layerwise_full_key(0, "h0")
        committed_key = worker._make_layerwise_full_key(0, "h1")
        worker.m_store.batch_is_exist.side_effect = lambda keys: [0 if key == fresh_key else 1 for key in keys]
        worker.m_store.batch_alloc.return_value = [202]
        request = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            save_start_token=0,
            save_end_token=32,
            target_token_len=32,
            num_prompt_tokens=32,
            block_ids=[7, 8],
            block_ids_by_group=[[7, 8]],
            block_hashes=["h0", "h1"],
            can_save=True,
            block_ids_np=np.asarray([7, 8], dtype=np.int64),
            block_ids_by_group_np=[np.asarray([7, 8], dtype=np.int64)],
        )

        worker._data_plane._alloc_gvas_for_save([request])

        # The committed block is skipped regardless of medium; only the
        # missing block is allocated fresh within this step and transferred.
        worker.m_store.batch_alloc.assert_called_once_with([fresh_key], [64], LAYERWISE_READ_LEASE_TTL_MS, ["r1"])
        self.assertEqual(request.transfer.save_keys, [fresh_key])
        self.assertNotIn(committed_key, request.transfer.save_keys)
        self.assertEqual(request.transfer.block_gvas_by_group_np[0].tolist(), [202, 0])

    def test_consumer_gva_decode_save_only_allocates_missing_ancestors_and_decode(self):
        worker = self._make_gva_worker()
        worker.kv_role = "kv_consumer"
        worker.save_decode_cache = True
        existing_key = worker._make_layerwise_full_key(0, "h0")
        missing_keys = [worker._make_layerwise_full_key(0, key) for key in ("h1", "h2")]
        worker.m_store.batch_is_exist.side_effect = lambda keys: [int(key == existing_key) for key in keys]
        worker.m_store.batch_alloc.return_value = [202, 203]
        request = ReqMeta(
            req_id="r1",
            token_len_chunk=48,
            save_start_token=0,
            save_end_token=48,
            target_token_len=48,
            num_prompt_tokens=32,
            block_ids=[7, 8, 9],
            block_ids_by_group=[[7, 8, 9]],
            block_hashes=["h0", "h1", "h2"],
            can_save=True,
            block_ids_np=np.asarray([7, 8, 9], dtype=np.int64),
            block_ids_by_group_np=[np.asarray([7, 8, 9], dtype=np.int64)],
        )

        worker._data_plane._alloc_gvas_for_save([request])

        self.assertEqual(worker.m_store.batch_alloc.call_args.args[0], missing_keys)
        self.assertEqual(request.transfer.block_gvas_by_group_np[0].tolist(), [0, 202, 203])

    def test_exists_check_failure_fails_open_and_transfers_all(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import (
            LAYERWISE_READ_LEASE_TTL_MS,
        )

        worker = self._make_gva_worker()
        key0 = worker._make_layerwise_full_key(0, "h0")
        key1 = worker._make_layerwise_full_key(0, "h1")
        worker.m_store.batch_is_exist.side_effect = RuntimeError("store unreachable")
        worker.m_store.batch_alloc.return_value = [202, 203]
        request = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            save_start_token=0,
            save_end_token=32,
            target_token_len=32,
            num_prompt_tokens=32,
            block_ids=[7, 8],
            block_ids_by_group=[[7, 8]],
            block_hashes=["h0", "h1"],
            can_save=True,
            block_ids_np=np.asarray([7, 8], dtype=np.int64),
            block_ids_by_group_np=[np.asarray([7, 8], dtype=np.int64)],
        )

        worker._data_plane._alloc_gvas_for_save([request])

        # Fail open: an unreadable pool costs bandwidth, never the blocks.
        worker.m_store.batch_alloc.assert_called_once_with(
            [key0, key1], [64, 64], LAYERWISE_READ_LEASE_TTL_MS, ["r1", "r1"]
        )
        self.assertEqual(request.transfer.block_gvas_by_group_np[0].tolist(), [202, 203])

    def test_allocation_sentinels_are_filtered_before_int64_conversion(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import MEMCACHE_SSD_HIT_GVA

        cases = (
            ([-3102, 0], [0, 0], True),
            ([202, 0], [202, 0], True),
            ([0, MEMCACHE_SSD_HIT_GVA], [0, 0], True),
            ([MEMCACHE_SSD_HIT_GVA, MEMCACHE_SSD_HIT_GVA], [0, 0], False),
            ([202, MEMCACHE_SSD_HIT_GVA], [202, 0], False),
            ([MEMCACHE_SSD_HIT_GVA, 203], [0, 203], False),
        )
        for gvas, expected, has_failure in cases:
            with self.subTest(gvas=gvas):
                worker = self._make_gva_worker()
                worker.m_store.batch_alloc.return_value = gvas
                request = ReqMeta(
                    req_id="r1",
                    token_len_chunk=32,
                    save_start_token=0,
                    save_end_token=32,
                    target_token_len=32,
                    num_prompt_tokens=32,
                    block_ids=[7, 8],
                    block_ids_by_group=[[7, 8]],
                    block_hashes=["h0", "h1"],
                    can_save=True,
                    block_ids_np=np.asarray([7, 8], dtype=np.int64),
                    block_ids_by_group_np=[np.asarray([7, 8], dtype=np.int64)],
                )

                with patch(
                    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva.logger"
                ) as logger:
                    worker._data_plane._alloc_gvas_for_save([request])

                if has_failure:
                    worker.m_store.batch_write_finish.assert_not_called()
                    self.assertFalse(request.can_save)
                    self.assertEqual(worker.get_block_ids_with_load_errors(), {7, 8})
                    continue
                self.assertEqual(request.transfer.block_gvas_by_group_np[0].dtype, np.dtype(np.int64))
                self.assertEqual(request.transfer.block_gvas_by_group_np[0].tolist(), expected)
                expected_keys = [
                    worker._make_layerwise_full_key(0, f"h{index}") for index, gva in enumerate(expected) if gva
                ]
                self.assertEqual(request.transfer.save_keys, expected_keys)
                self.assertEqual(logger.error.called, has_failure)

    def test_partial_allocation_sentinels_are_filtered(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva import MEMCACHE_SSD_HIT_GVA

        for gva in (-3102, 0, MEMCACHE_SSD_HIT_GVA):
            with self.subTest(gva=gva):
                worker = self._make_gva_worker()
                worker.m_store.batch_alloc.return_value = [gva]
                request = ReqMeta(
                    req_id="r1",
                    token_len_chunk=16,
                    save_start_token=16,
                    save_end_token=16,
                    target_token_len=20,
                    num_prompt_tokens=32,
                    block_ids=[0, 1],
                    block_ids_by_group=[[0, 1]],
                    block_hashes=["h0"],
                    can_save=True,
                    block_ids_np=np.asarray([0, 1], dtype=np.int64),
                    block_ids_by_group_np=[np.asarray([0, 1], dtype=np.int64)],
                )

                with patch(
                    "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.planes.gva.logger"
                ) as logger:
                    worker._data_plane._alloc_gvas_for_save([request])

                if gva <= 0:
                    self.assertFalse(request.can_save)
                    self.assertEqual(worker.get_block_ids_with_load_errors(), {1})
                self.assertEqual(request.transfer.partial_save_gva_per_group, [0])
                self.assertEqual(logger.error.called, gva <= 0)
                self.assertEqual(request.transfer.save_keys, [])

    def test_partial_prefill_tail_is_selected_for_reused_layer(self):
        worker = self._make_worker()
        worker.layerwise_offload = True
        worker._reused_layers_by_group = {0: {1}}
        request = ReqMeta(
            req_id="r1",
            token_len_chunk=32,
            save_start_token=32,
            save_end_token=32,
            target_token_len=34,
            num_prompt_tokens=48,
            block_ids=[0, 1, 2],
            block_hashes=["h0", "h1"],
            can_save=True,
            load_spec=LoadSpec(
                vllm_cached_tokens=33,
                kvpool_cached_tokens=33,
                can_load=True,
                layerwise_previous_step=True,
            ),
            partial_save_gva_per_group=[301],
            partial_load_gva_per_group=[302],
        )

        worker._process_save_for_layer_batch([request], 1)
        worker._process_load_for_layer_batch([request], 1)

        save_range = worker.layer_save_tasks[1][0].block_ranges[0]
        load_range = worker.layer_load_tasks[1][0].block_ranges[0]
        self.assertEqual(save_range.partial_block_index, 2)
        self.assertEqual(load_range.partial_block_index, 2)


class TestKVPoolWorkerTpMismatch(unittest.TestCase):
    """Tests for TP-asymmetric prefill/decode strided KV transfer.

    Scenario: decode node (tp2) stores KV, prefill node (tp4) loads/hits.
    Qwen3-8B GQA: num_kv_heads=8 -> decode tp2 holds 4 heads/rank, prefill tp4
    holds 2 heads/rank; effective_tp=4, decode num_sub_keys=2.
    """

    def _make_worker(
        self,
        *,
        tp_size=2,
        tp_rank=0,
        pcp_rank=0,
        pcp_size=1,
        kv_role="kv_consumer",
        extra_config=None,
        num_kv_heads=8,
        use_sparse=False,
        use_layerwise=False,
        use_mla=False,
    ):
        return make_worker(
            self,
            tp_size=tp_size,
            tp_rank=tp_rank,
            pcp_rank=pcp_rank,
            pcp_size=pcp_size,
            kv_role=kv_role,
            extra_config=extra_config,
            num_kv_heads=num_kv_heads,
            num_layers=36,
            num_hidden_layers=36,
            use_sparse=use_sparse,
            use_layerwise=use_layerwise,
            use_mla=use_mla,
        )

    def _make_strided_worker(self, tp_rank=0, *, pcp_rank=0, pcp_size=1):
        worker = self._make_worker(
            tp_rank=tp_rank,
            pcp_rank=pcp_rank,
            pcp_size=pcp_size,
            extra_config={"backend": "mooncake", "prefill_tp_size": 4},
        )
        worker.block_size = 4
        worker.group_kv_caches_base_addr = {0: [0]}
        worker.group_block_len = {0: [16]}
        worker.group_block_stride = {0: [16]}
        worker.sub_size_bytes = 2
        worker.token_database.block_size = [4]
        worker.token_database.hash_block_size = 4
        return worker

    def test_tp_mismatch_detected_decode_tp2_prefill_tp4(self):
        worker = self._make_worker(
            tp_size=2, kv_role="kv_consumer", extra_config={"backend": "mooncake", "prefill_tp_size": 4}, num_kv_heads=8
        )
        self.assertTrue(worker.tp_mismatch)
        self.assertEqual(worker.peer_tp_size, 4)
        self.assertEqual(worker.effective_tp_size, 4)
        self.assertEqual(worker.local_heads_per_rank, 4)
        self.assertEqual(worker.effective_heads_per_rank, 2)
        self.assertEqual(worker.num_sub_keys, 2)

    def test_tp_mismatch_detected_for_both_roles_and_tp_directions(self):
        cases = [
            ("kv_consumer", 2, "prefill_tp_size", 4, 2),
            ("kv_consumer", 4, "prefill_tp_size", 2, 1),
            ("kv_producer", 2, "decode_tp_size", 4, 2),
            ("kv_producer", 4, "decode_tp_size", 2, 1),
        ]
        for kv_role, local_tp, peer_key, peer_tp, expected_sub_keys in cases:
            with self.subTest(kv_role=kv_role, local_tp=local_tp, peer_tp=peer_tp):
                worker = self._make_worker(
                    tp_size=local_tp,
                    kv_role=kv_role,
                    extra_config={"backend": "mooncake", peer_key: peer_tp},
                    num_kv_heads=8,
                )
                self.assertTrue(worker.tp_mismatch)
                self.assertEqual(worker.effective_tp_size, 4)
                self.assertEqual(worker.num_sub_keys, expected_sub_keys)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.KVCacheStoreRecvingThread")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker.KVCacheStoreSendingThread")
    def test_transfer_threads_receive_worker_when_tp_mismatch(self, send_thread, recv_thread):
        worker = self._make_worker(
            tp_size=2,
            kv_role="kv_consumer",
            extra_config={
                "backend": "mooncake",
                "prefill_tp_size": 4,
                "save_decode_cache": True,
                "load_async": True,
            },
            num_kv_heads=8,
        )

        worker._start_kv_transfer_threads()

        self.assertIs(send_thread.call_args.kwargs["worker"], worker)
        self.assertIs(recv_thread.call_args.kwargs["worker"], worker)

    def test_start_load_kv_sync_dispatches_tp_mismatch_reader(self):
        worker = self._make_strided_worker()
        worker.grouped_block_size = [4]
        worker.m_store = MagicMock()
        worker._load_kv_tp_mismatch = MagicMock()
        load_spec = LoadSpec(
            vllm_cached_tokens=4,
            kvpool_cached_tokens=8,
            can_load=True,
            token_len=8,
        )
        request = ReqMeta(
            req_id="r1",
            token_len_chunk=8,
            block_ids_by_group=[[10, 11]],
            block_hashes=[b"h0", b"h1"],
            load_spec=load_spec,
        )
        metadata = AscendConnectorMetadata(set())
        metadata.add_request(request)

        worker.start_load_kv(metadata)

        worker._load_kv_tp_mismatch.assert_called_once_with(
            [b"h0", b"h1"],
            [10, 11],
            8,
            4,
        )
        worker.m_store.get.assert_not_called()

    def test_mooncake_layerwise_rejects_tp_mismatch(self):
        with self.assertRaisesRegex(ValueError, "TP mismatch"):
            self._make_worker(
                tp_size=2,
                kv_role="kv_consumer",
                extra_config={"backend": "mooncake", "prefill_tp_size": 4},
                num_kv_heads=8,
                use_layerwise=True,
            )

    def test_register_kv_caches_initializes_tp_mismatch_strides(self):
        worker = self._make_worker(
            tp_size=2, kv_role="kv_consumer", extra_config={"backend": "mooncake", "prefill_tp_size": 4}, num_kv_heads=8
        )
        worker.kv_cache_config.num_blocks = 100
        fake_cache = MagicMock()
        fake_cache.shape = [100, 16, 4, 64]
        fake_cache.__getitem__.return_value.numel.return_value = 16 * 4 * 64
        fake_cache.element_size.return_value = 2
        strides = (16 * 4 * 64, 4 * 64, 64, 1)
        fake_cache.stride.side_effect = lambda dim=None: strides if dim is None else strides[dim]
        fake_cache.data_ptr.return_value = 10000
        fake_cache.untyped_storage.return_value.data_ptr.return_value = 10000
        worker._transfer_threads_started = True

        worker.register_kv_caches({"layers.0": (fake_cache, fake_cache)})

        self.assertEqual(worker.per_token_bytes, 512)
        self.assertEqual(worker.sub_size_bytes, 256)

    def test_tp_mismatch_disabled(self):
        cases = [
            ({"backend": "mooncake"}, False),
            ({"backend": "mooncake", "prefill_tp_size": 2}, False),
            ({"backend": "mooncake", "prefill_tp_size": 4}, True),
        ]
        for extra_config, use_mla in cases:
            with self.subTest(extra_config=extra_config, use_mla=use_mla):
                worker = self._make_worker(extra_config=extra_config, use_mla=use_mla)
                self.assertFalse(worker.tp_mismatch)
                self.assertEqual(worker.num_sub_keys, 1)

    def test_tp_mismatch_rejects_incompatible_layouts(self):
        for options in ({"use_sparse": True}, {"use_layerwise": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self._make_worker(
                    extra_config={"backend": "mooncake", "prefill_tp_size": 4},
                    **options,
                )

    def test_build_strided_addrs_uses_stride(self):
        worker = self._make_worker(extra_config={"backend": "mooncake", "prefill_tp_size": 4}, num_kv_heads=8)
        # Simulate register_kv_caches outputs (group-0 dict structure).
        worker.block_size = 4
        worker.group_kv_caches_base_addr = {0: [1000]}
        worker.group_block_len = {0: [64]}  # bytes per block
        worker.group_block_stride = {0: [128]}  # padded stride (> block_len)
        worker.sub_size_bytes = 8
        addrs, sizes = worker._build_strided_addrs(block_id=2, token_count=3, sub_idx=1)
        # per_token_bytes = 64 // 4 = 16; block_base = 1000 + 2*128 = 1256
        # sub_idx=1 -> head_offset = 8
        # addrs = [1256+0*16+8, 1256+1*16+8, 1256+2*16+8] = [1264, 1280, 1296]
        self.assertEqual(addrs, [1264, 1280, 1296])
        self.assertEqual(sizes, [8, 8, 8])

    def test_build_tp_mismatch_keys_and_addrs(self):
        worker = self._make_strided_worker(tp_rank=1)

        keys, addrs, sizes, block_ids = worker._build_tp_mismatch_keys_and_addrs(
            block_hashes=[b"h0", b"h1"], block_ids=[10, 11], token_len=8, mask_num=0
        )
        self.assertEqual(len(keys), 4)
        self.assertEqual(len(addrs), 4)
        self.assertEqual(len(sizes), 4)
        self.assertEqual(len(block_ids), 4)
        self.assertIn("@head_or_tp_rank:2", keys[0])
        self.assertIn("@head_or_tp_rank:3", keys[1])

        keys, addrs, sizes, block_ids = worker._build_tp_mismatch_keys_and_addrs(
            block_hashes=[b"h0", b"h1"], block_ids=[10], token_len=8, mask_num=0
        )
        self.assertEqual(len(keys), 2)
        self.assertEqual(len(addrs), 2)
        self.assertEqual(len(sizes), 2)
        self.assertEqual(block_ids, [10, 10])
        self.assertTrue(keys[0].endswith(f"@{b'h1'.hex()}"))

    def test_tp_mismatch_pcp_write_ownership(self):
        for pcp_size, saved_offset in product((1, 2, 4), (0, 4)):
            for tp_rank in (0, 1):
                with self.subTest(pcp_size=pcp_size, tp_rank=tp_rank, saved_offset=saved_offset):
                    written = []
                    for pcp_rank in range(pcp_size):
                        worker = self._make_strided_worker(tp_rank, pcp_rank=pcp_rank, pcp_size=pcp_size)
                        worker.enable_kv_events = True
                        store = worker.m_store
                        store.exists.side_effect = lambda keys: [0] * len(keys)
                        store.put.side_effect = lambda keys, *_: [True] * len(keys)
                        sender = KVCacheStoreSendingThread(
                            store,
                            worker.token_database,
                            4,
                            tp_rank=tp_rank,
                            tp_size=2,
                            pcp_rank=pcp_rank,
                            pcp_size=pcp_size,
                            enable_kv_event=True,
                        )
                        worker.kv_send_thread = sender
                        req = ReqMeta(
                            req_id="r1",
                            token_len_chunk=8,
                            block_ids=[10, 11],
                            block_hashes=[b"h0", b"h1"],
                            token_ids=list(range(saved_offset, 8)),
                            save_start_token=saved_offset,
                            original_block_size=4,
                        )
                        sender.add_stored_request(req)
                        sender.record_saved_offset(req, saved_offset)
                        self.assertTrue(worker._store_kv_tp_mismatch(req))
                        events = sender.get_kv_events()
                        expected_blocks = [
                            i for i in range(2) if i % pcp_size == pcp_rank and (i + 1) * 4 > saved_offset
                        ]
                        if expected_blocks:
                            keys = store.put.call_args.args[0]
                            self.assertEqual(len(keys), 2 * len(expected_blocks))
                            self.assertEqual(store.put.call_args.args[3], ["r1"] * len(keys))
                            written.extend(keys)
                            self.assertEqual(len(events), len(expected_blocks))
                            for event, block_idx in zip(events, expected_blocks, strict=True):
                                self.assertEqual(
                                    event.block_hashes, [maybe_convert_block_hash(req.block_hashes[block_idx])]
                                )
                                self.assertEqual(
                                    event.parent_block_hash,
                                    maybe_convert_block_hash(req.block_hashes[block_idx - 1]) if block_idx else None,
                                )
                                self.assertEqual(event.token_ids, list(range(block_idx * 4, (block_idx + 1) * 4)))
                        else:
                            store.put.assert_not_called()
                            self.assertEqual(events, [])
                        self.assertTrue(sender.is_live_store_job(req))
                    expected_key_count = 2 * (2 - saved_offset // 4)
                    self.assertEqual(len(written), expected_key_count)
                    self.assertEqual(len(set(written)), expected_key_count)

    def test_load_kv_tp_mismatch_calls_backend_get(self):
        worker = self._make_strided_worker()
        worker.m_store = MagicMock()
        worker.m_store.get.return_value = [0]  # success

        worker._load_kv_tp_mismatch(block_hashes=[b"h0"], block_ids=[5], token_len=4, mask_num=0)
        worker.m_store.get.assert_called_once()
        stats = worker.get_stats()
        self.assertEqual(stats.data["load_get_keys"], len(worker.m_store.get.call_args.args[0]))
        self.assertEqual(len(stats.data["load_get_duration_seconds"]), 1)

    def test_tp_mismatch_get_orders_only_synchronous_prefill_reads(self):
        for backend, (role, load_async, expected_sync) in product(
            ("mooncake", "memcache"),
            (
                ("kv_producer", False, True),
                ("kv_both", False, True),
                ("kv_consumer", False, False),
                ("kv_producer", True, False),
            ),
        ):
            with self.subTest(backend=backend, role=role, load_async=load_async):
                worker = self._make_strided_worker()
                worker.backend_name = backend
                worker.kv_role = role
                worker.load_async = load_async
                operations = MagicMock()
                operations.get.side_effect = lambda keys, *_: [0] * len(keys)
                worker.m_store.get = operations.get

                with patch.object(torch.npu, "current_stream", return_value=operations):
                    worker._load_kv_tp_mismatch(block_hashes=[b"h0"], block_ids=[5], token_len=4, mask_num=0)

                expected = [call.synchronize()] if expected_sync else []
                self.assertEqual(operations.method_calls, [*expected, call.get(ANY, ANY, ANY)])

    def test_store_kv_tp_mismatch_skips_when_not_stored(self):
        worker = self._make_worker(extra_config={"backend": "mooncake", "prefill_tp_size": 4}, num_kv_heads=8)
        worker.m_store = MagicMock()
        worker.kv_send_thread = MagicMock(spec=KVCacheStoreSendingThread)
        worker.kv_send_thread.is_live_store_job.return_value = False
        req = ReqMeta(
            req_id="r1", token_len_chunk=4, block_ids_by_group=[[5]], block_hashes=[b"h0"], current_event=None
        )
        worker._store_kv_tp_mismatch(req)
        worker.m_store.put.assert_not_called()

    def test_store_kv_tp_mismatch_leaves_lifecycle_to_sending_thread(self):
        for put_error in (None, RuntimeError("put failed")):
            with self.subTest(put_error=put_error):
                worker = self._make_strided_worker()
                worker.m_store = MagicMock()
                worker.m_store.put.side_effect = put_error
                worker.enable_kv_events = False
                send_thread = MagicMock(spec=KVCacheStoreSendingThread)
                send_thread.is_live_store_job.return_value = True
                send_thread.get_saved_offset.return_value = 0
                # Production resolves sharding via the sending thread; this
                # worker is single-PCP so every block belongs to this rank.
                send_thread.block_write_sharding.return_value = (0, 1)
                send_thread.check_keys_exist.return_value = [0, 1]
                worker.kv_send_thread = send_thread
                req = ReqMeta(
                    req_id="r1",
                    token_len_chunk=4,
                    block_ids_by_group=[[5]],
                    block_hashes=[b"h0"],
                    current_event=None,
                )

                if put_error:
                    with self.assertRaises(RuntimeError):
                        worker._store_kv_tp_mismatch(req)
                else:
                    worker._store_kv_tp_mismatch(req)
                    self.assertEqual(len(worker.m_store.put.call_args.args[0]), 1)
                send_thread.finish_store_job.assert_not_called()

    def test_store_kv_tp_mismatch_events_follow_missing_blocks(self):
        worker = self._make_strided_worker()
        worker.m_store = MagicMock()
        worker.m_store.put.return_value = [True, True]
        worker.enable_kv_events = True
        send_thread = MagicMock(spec=KVCacheStoreSendingThread)
        send_thread.is_live_store_job.return_value = True
        send_thread.get_saved_offset.return_value = 0
        # Production resolves sharding via the sending thread; this worker is
        # single-PCP so every block belongs to this rank.
        send_thread.block_write_sharding.return_value = (0, 1)
        # Two sub-keys per block: block 0 exists, block 1 is missing.
        send_thread.check_keys_exist.return_value = [1, 1, 0, 0]
        send_thread.get_event_token_ids.side_effect = lambda req, start, end: req.get_event_token_ids(start, end)
        worker.kv_send_thread = send_thread
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=8,
            block_ids_by_group=[[5, 6]],
            block_hashes=[b"h0", b"h1"],
            token_ids=list(range(8)),
            original_block_size=4,
            store_job_id=1,
        )

        worker._store_kv_tp_mismatch(req)

        events = send_thread.update_kv_event.call_args.args[0]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].block_hashes, [maybe_convert_block_hash(b"h1")])
        self.assertEqual(events[0].parent_block_hash, maybe_convert_block_hash(b"h0"))
        self.assertEqual(events[0].token_ids, list(range(4, 8)))

    def test_store_kv_tp_mismatch_partial_put_emits_only_complete_blocks(self):
        worker = self._make_strided_worker()
        worker.m_store = MagicMock()
        worker.m_store.put.return_value = [True, False]
        worker.enable_kv_events = True
        send_thread = MagicMock(spec=KVCacheStoreSendingThread)
        send_thread.is_live_store_job.return_value = True
        send_thread.get_saved_offset.return_value = 0
        # Production resolves sharding via the sending thread; this worker is
        # single-PCP so every block belongs to this rank.
        send_thread.block_write_sharding.return_value = (0, 1)
        # One missing sub-key in each block; only block 0 is repaired.
        send_thread.check_keys_exist.return_value = [0, 1, 0, 1]
        send_thread.get_event_token_ids.side_effect = lambda req, start, end: req.get_event_token_ids(start, end)
        worker.kv_send_thread = send_thread
        req = ReqMeta(
            req_id="r1",
            token_len_chunk=8,
            block_ids_by_group=[[5, 6]],
            block_hashes=[b"h0", b"h1"],
            token_ids=list(range(8)),
            original_block_size=4,
            store_job_id=1,
        )

        with self.assertLogs("vllm", level="ERROR"):
            self.assertFalse(worker._store_kv_tp_mismatch(req))

        events = send_thread.update_kv_event.call_args.args[0]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].block_hashes, [maybe_convert_block_hash(b"h0")])

    def test_store_kv_tp_mismatch_skips_put_on_failed_existence_check(self):
        worker = self._make_strided_worker()
        worker.m_store, worker.enable_kv_events = MagicMock(), True
        worker.m_store.exists.return_value = [0, -900]
        sender = KVCacheStoreSendingThread(worker.m_store, worker.token_database, 4, tp_rank=0, enable_kv_event=True)
        worker.kv_send_thread = sender
        event = MagicMock()
        req = ReqMeta("r1", token_len_chunk=4, block_ids_by_group=[[5]], block_hashes=[b"h0"], current_event=event)
        sender.add_stored_request(req)

        with self.assertLogs("vllm", level="WARNING"):
            self.assertFalse(worker._store_kv_tp_mismatch(req))
        worker.m_store.put.assert_not_called()
        event.synchronize.assert_not_called()
        self.assertEqual(sender.get_kv_events(), [])


class TestKVPoolWorkerReachableMasks(unittest.TestCase):
    """Layerwise reachable-mask filtering on the save/load paths."""

    def _make_worker(self, **kwargs):
        worker = make_worker(self, extra_config={"backend": "memcache"}, use_layerwise=True, **kwargs)
        worker.layerwise_offload = True
        worker.num_kv_cache_groups = 1
        worker.grouped_block_size = [16]
        worker.kv_cache_group_families = ["default"]
        worker.group_block_len = {0: [64]}
        worker.group_num_layers = {0: 1}
        worker.hash_block_size = 16
        worker.page_size_bytes = 64
        worker.m_store = MagicMock()
        worker.m_store.batch_is_exist.side_effect = lambda keys: [0] * len(keys)
        return worker

    @staticmethod
    def _make_request(**overrides):
        block_ids = overrides.pop("block_ids", [10, 11, 12, 13])
        store_masks = overrides.pop("store_masks", None)
        load_masks = overrides.pop("load_masks", None)
        params = dict(
            req_id="r1",
            token_len_chunk=64,
            save_start_token=0,
            save_end_token=64,
            target_token_len=64,
            block_hashes=["h0", "h1", "h2", "h3"],
            can_save=True,
            block_ids=block_ids,
            block_ids_np=np.asarray(block_ids, dtype=np.int64),
            block_ids_by_group_np=[np.asarray(block_ids, dtype=np.int64)],
        )
        params.update(overrides)
        request = ReqMeta(**params)
        if store_masks is not None:
            request.transfer.store_masks = store_masks
        if load_masks is not None:
            request.transfer.load_masks = load_masks
        return request

    def test_window_save_limits_checkpoint_to_save_range(self):
        worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
        worker.hash_block_size = 16
        ids = np.asarray([10, 11, 12, 0, 14, 15, 16])
        checkpoint = [True, True, False, True, True, True]
        for start, end, previous_step, selected in (
            (16, 80, False, [3, 4, 5, 6]),  # External prefix clamps the save start.
            (16, 80, True, [1, 3, 4, 5, 6]),  # Continuation keeps its own save start.
            (0, 144, True, [0, 1, 3, 4, 5, 6]),  # Clip to the checkpoint and block table.
            (80, 80, True, [5, 6]),  # Empty save range still retains the live window.
        ):
            with self.subTest(start=start, end=end, previous_step=previous_step):
                request = self._make_request(
                    save_start_token=start,
                    save_end_token=end,
                    load_spec=LoadSpec(0, 32, True, layerwise_previous_step=previous_step),
                )
                masks = [checkpoint]
                worker._apply_sliding_window_masks(request, [(0, 16, ids, slice(5, 7))], masks, include_checkpoint=True)
                expected: np.ndarray = np.zeros(len(ids), dtype=np.bool_)
                expected[selected] = True
                np.testing.assert_array_equal(masks[0], expected)
                self.assertEqual(checkpoint, [True, True, False, True, True, True])

    def test_window_mask_without_checkpoint_or_on_load(self):
        worker = LayerwiseKVPoolWorker.__new__(LayerwiseKVPoolWorker)
        worker.hash_block_size = 16
        request = self._make_request(save_end_token=32)
        windows = [(0, 16, np.asarray([10, 0, 0, 13]), slice(2, 4))]
        for include_checkpoint, checkpoint, expected in (
            (True, None, [True, True, True, True]),
            (True, [], [False, False, True, True]),
            (False, [True] * 4, [False, False, True, True]),
        ):
            with self.subTest(include_checkpoint=include_checkpoint, checkpoint=checkpoint):
                masks = [checkpoint]
                worker._apply_sliding_window_masks(request, windows, masks, include_checkpoint=include_checkpoint)
                np.testing.assert_array_equal(masks[0], expected)

    def test_store_mask_preparation_preserves_publication_barrier_on_error(self):
        worker = self._make_worker()
        worker.tp_size = 2
        worker.pcp_size = 1
        request = self._make_request()
        metadata = AscendConnectorMetadata(set(), set())
        metadata.requests.append(request)
        worker._compute_reachable_store_masks = MagicMock(side_effect=ValueError("invalid store mask"))
        worker.process_layer_data = MagicMock()

        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_worker.get_tp_group"
        ) as get_tp_group:
            with self.assertRaisesRegex(ValueError, "invalid store mask"):
                worker.prepare_layerwise_step(metadata)
            get_tp_group.return_value.barrier.assert_called_once_with()

        worker.process_layer_data.assert_not_called()

    def test_compute_reachable_store_masks_fallbacks(self):
        worker = self._make_worker()
        request = self._make_request()
        self.assertIsNone(worker._compute_reachable_store_masks(request))

        worker.cache_coordinator = object()
        self.assertIsNone(worker._compute_reachable_store_masks(self._make_request(save_end_token=60)))

        worker.token_database.store_mask = MagicMock(side_effect=AssertionError("unaligned"))
        with self.assertRaisesRegex(RuntimeError, "Invalid pool store mask"):
            worker._compute_reachable_store_masks(request)

        expected = ([False, True],)
        worker.token_database.store_mask = MagicMock(return_value=expected)
        self.assertEqual(worker._compute_reachable_store_masks(request), expected)

    def test_aligned_prefill_chunk_preserves_real_recurrent_checkpoint(self):
        worker = self._make_worker()
        worker.block_key_hybrid = False
        worker.cache_coordinator = object()
        worker.cache_transfer_granularity = 4352
        worker.grouped_block_size = [4352]
        worker.hash_block_size = 4352
        worker.group_uses_align_state = [True]
        worker.m_store.batch_alloc.side_effect = lambda keys, *_: [101] * len(keys)
        for prompt, target, end, ids, original, expected in [
            (8705, 4352, 4352, [3], [False], [True]),  # Preserve an intermediate checkpoint.
            (8705, 4352, 4352, [0], [False], [False]),  # Never publish a null state.
            (8705, 8192, 4352, [3, 8], [False], [False]),  # State is past the save boundary.
            (8705, 8705, 8704, [3, 0, 8], [False, True], [False, False]),
            (8705, 8705, 8704, [0, 8, 9], [False, True], [False, True]),  # Keep the original mask.
            (None, 4352, 4352, [3], [False], [False]),  # No prompt length: no extra checkpoint.
        ]:
            with self.subTest(prompt=prompt, target=target, ids=ids):
                worker.token_database.store_mask = MagicMock(return_value=(original,))
                request = self._make_request(
                    block_ids=ids,
                    block_ids_by_group=[ids],
                    target_token_len=target,
                    save_end_token=end,
                    num_prompt_tokens=prompt,
                )
                request.transfer.store_masks = worker._compute_reachable_store_masks(request)
                worker._data_plane._alloc_gvas_for_save([request])
                allocated = request.transfer.block_gvas_by_group_np[0]
                np.testing.assert_array_equal(allocated[: len(expected)] > 0, expected)
                self.assertFalse(allocated[len(expected) :].any())

    def test_alloc_gvas_for_save_respects_store_mask(self):
        worker = self._make_worker(pcp_size=2, pcp_rank=1, dcp_size=2, dcp_rank=1, tp_size=2, tp_rank=1)
        worker.m_store.batch_alloc.return_value = [101, 103]
        request = self._make_request(store_masks=([False, True, False, True],))

        worker._data_plane._alloc_gvas_for_save([request])

        keys = worker.m_store.batch_alloc.call_args.args[0]
        self.assertEqual(keys, [worker._make_layerwise_full_key(0, h) for h in ("h1", "h3")])
        self.assertTrue(all(key.endswith("@dcp_size:2@dcp_rank:1") for key in keys))
        self.assertEqual(request.transfer.save_keys, keys)
        self.assertEqual(request.transfer.block_gvas_by_group_np[0].tolist(), [0, 101, 0, 103])

    def test_stacked_pcp_dcp_alloc_and_load_isolate_shards(self):
        """Verify stacked PCP+DCP save leaders populate a shared pool and all ranks load their shard's exact GVA."""
        for label, use_mla, num_kv_heads, put_step in (("mla", True, 1, 2), ("gqa", False, 8, 1)):
            with self.subTest(model=label):
                pool: dict[str, tuple[int, int]] = {}
                saved_by_shard: dict[tuple[int, int], tuple[str, int]] = {}
                workers: list[tuple[int, int, LayerwiseKVPoolWorker]] = []

                def fake_alloc(keys, sizes, _ttl, _sessions=None, *, pool=pool):
                    return [pool.setdefault(k, (s, 101 + len(pool)))[1] for k, s in zip(keys, sizes, strict=True)]

                def fake_info(keys, *, pool=pool, **_kw):
                    return [
                        SimpleNamespace(size=lambda s=e[0]: s, gva_list=lambda g=e[1]: [g])
                        if (e := pool.get(k)) is not None
                        else None
                        for k in keys
                    ]

                for pcp_rank, tp_rank in product(range(4), range(2)):
                    worker = self._make_worker(
                        use_mla=use_mla,
                        num_kv_heads=num_kv_heads,
                        tp_size=2,
                        tp_rank=tp_rank,
                        pcp_size=4,
                        pcp_rank=pcp_rank,
                        dcp_size=4,
                        dcp_rank=pcp_rank,
                    )
                    worker.m_store.batch_is_exist.side_effect = lambda ks, p=pool: [int(k in p) for k in ks]
                    worker.m_store.batch_alloc.side_effect = fake_alloc
                    worker.m_store.batch_add_lease.side_effect = lambda ks, _t, p=pool: [
                        0 if k in p else -1 for k in ks
                    ]
                    worker.m_store.batch_get_key_info.side_effect = fake_info

                    save_req = self._make_request(
                        save_end_token=16, target_token_len=16, block_hashes=["h0"], block_ids=[10]
                    )
                    worker._data_plane._alloc_gvas_for_save([save_req])
                    if tp_rank % put_step == pcp_rank % put_step:
                        worker.m_store.batch_alloc.assert_called_once()
                        keys, sizes = worker.m_store.batch_alloc.call_args.args[:2]
                        self.assertEqual(sizes, [64])
                        self.assertTrue(keys[0].endswith(f"@dcp_size:4@dcp_rank:{pcp_rank}"))
                        saved_by_shard[(tp_rank // put_step, pcp_rank)] = (keys[0], pool[keys[0]][1])
                    else:
                        worker.m_store.batch_alloc.assert_not_called()
                        self.assertEqual(save_req.transfer.save_keys, [])
                    workers.append((pcp_rank, tp_rank, worker))

                self.assertEqual(len(pool), 4 * (2 // put_step))
                for pcp_rank, tp_rank, worker in workers:
                    load_spec = LoadSpec(0, 16, True)
                    load_req = self._make_request(
                        can_save=False, target_token_len=16, block_hashes=["h0"], block_ids=[10], load_spec=load_spec
                    )
                    worker._data_plane._prepare_load_gvas([load_req])
                    expected_key, expected_gva = saved_by_shard[(tp_rank // put_step, pcp_rank)]
                    self.assertTrue(load_spec.can_load)
                    self.assertEqual(load_req.transfer.load_keys, [expected_key])
                    self.assertEqual(load_req.transfer.load_block_gvas_by_group_np[0].tolist(), [expected_gva])

    def test_alloc_gvas_for_save_without_mask_skips_null_blocks(self):
        worker = self._make_worker()
        worker.m_store.batch_alloc.return_value = [101, 103, 104]
        request = self._make_request(block_ids=[10, 0, 12, 13])

        worker._data_plane._alloc_gvas_for_save([request])

        keys = worker.m_store.batch_alloc.call_args.args[0]
        self.assertEqual(keys, ["llama-7b@h0@0", "llama-7b@h2@0", "llama-7b@h3@0"])
        self.assertEqual(request.transfer.block_gvas_by_group_np[0].tolist(), [101, 0, 103, 104])

    def test_pcp_allocates_masked_shared_prefix_and_partial_once(self):
        written: list[str] = []
        partial_key = "llama-7b@partial@r1@0@4@66@0"
        for rank in range(3):
            worker = self._make_worker(pcp_size=3, pcp_rank=rank)
            worker.m_store.batch_alloc.side_effect = lambda keys, *_: [101] * len(keys)
            worker.m_store.batch_is_exist.side_effect = lambda keys: [int("@h1@" in key) for key in keys]
            request = self._make_request(
                target_token_len=66,
                block_ids=[10, 11, 12, 13, 14],
                store_masks=([False, True, True, True],),
            )
            second = self._make_request(req_id="second", save_start_token=32)
            worker._data_plane._alloc_gvas_for_save([request, second])
            self.assertFalse(second.transfer.save_keys)
            keys = request.transfer.save_keys
            written.extend(key for call in worker.m_store.batch_alloc.call_args_list for key in call.args[0])
            gvas = request.transfer.block_gvas_by_group_np[0]
            self.assertEqual(np.flatnonzero(gvas).tolist(), [i for i in (2, 3) if f"llama-7b@h{i}@0" in keys])
            self.assertEqual(request.transfer.partial_save_gva_per_group[0] > 0, partial_key in keys)
            self.assertEqual(worker._snapshot_keys["r1"][0], {4: partial_key})
            # The shared keys are still unpublished when the next step starts at h2.
            worker._data_plane._alloc_gvas_for_save([second])
            self.assertEqual(second.transfer.save_keys, [key for key in keys if key != partial_key])
        self.assertCountEqual(written, ["llama-7b@h2@0", "llama-7b@h3@0", partial_key])

    def test_pcp_shares_writes_only_among_replicas_of_the_same_key(self):
        align = LegacyMambaSpec(
            block_size=16, shapes=((8,),), dtypes=(torch.float32,), mamba_cache_mode="align", tp_replicated=True
        )
        align_config = SimpleNamespace(kv_cache_groups=[KVCacheGroupSpec(["model.layers.0.state"], align)])
        for config, key_ranks in ((None, 2), (align_config, 4)):
            written = []
            for pcp_rank, tp_rank in product(range(2), range(4)):
                worker = self._make_worker(
                    pcp_size=2, pcp_rank=pcp_rank, tp_size=4, tp_rank=tp_rank, num_kv_heads=2, kv_cache_config=config
                )
                worker.layerwise_offload = False
                worker.m_store.batch_alloc.return_value = [101]
                requests = [
                    ReqMeta(h, 16, [[10]], [h], can_save=True, block_ids_by_group_np=[np.array([10])])
                    for h in ("h0", "h1", "h2", "h3")
                ]
                worker._data_plane._alloc_gvas_for_save(requests)
                keys = [key for req in requests for key in req.transfer.save_keys]
                self.assertTrue(keys)
                worker._data_plane._alloc_gvas_for_save(requests[::-1])
                self.assertEqual(keys, [key for req in requests for key in req.transfer.save_keys])
                written.extend(keys)
            self.assertCountEqual(written, [f"llama-7b@h{i}@{rank}" for rank in range(key_ranks) for i in range(4)])

    def test_alloc_gvas_shares_public_keys_but_keeps_private_snapshots(self):
        worker = self._make_worker()
        worker.m_store.batch_alloc.side_effect = [[101, 102, 103, 104], [105], [106]]
        requests = [
            self._make_request(req_id=req_id, target_token_len=66, block_ids=[10, 11, 12, 13, 14])
            for req_id in ("r1", "r2")
        ]

        worker._data_plane._alloc_gvas_for_save(requests)

        first, second = requests
        public, first_snapshot, second_snapshot = [call.args[0] for call in worker.m_store.batch_alloc.call_args_list]
        self.assertEqual(public, [f"llama-7b@h{index}@0" for index in range(4)])
        self.assertEqual(first.transfer.save_keys, public + first_snapshot)
        self.assertEqual(second.transfer.save_keys, second_snapshot)
        self.assertNotEqual(first_snapshot, second_snapshot)
        self.assertEqual(first.transfer.partial_save_gva_per_group, [105])
        self.assertEqual(second.transfer.partial_save_gva_per_group, [106])

    def test_process_save_for_layer_batch_splits_masked_runs(self):
        worker = self._make_worker()
        request = self._make_request(store_masks=([False, True, False, True],))

        worker._process_save_for_layer_batch([request], 0)

        ranges = worker.layer_save_tasks[0][0].block_ranges
        self.assertEqual(
            [(r.start_block, r.end_block, r.partial_block_index) for r in ranges],
            [(1, 2, None), (3, 4, None)],
        )

    def test_process_save_for_layer_batch_mask_and_partial_ride_last_run(self):
        worker = self._make_worker()
        request = self._make_request(
            save_end_token=64,
            target_token_len=66,
            block_ids=[10, 11, 12, 13, 14],
            store_masks=([False, True, False, True],),
        )

        worker._process_save_for_layer_batch([request], 0)

        ranges = worker.layer_save_tasks[0][0].block_ranges
        self.assertEqual(
            [(r.start_block, r.end_block, r.partial_block_index) for r in ranges],
            [(1, 2, None), (3, 4, 4)],
        )

    def test_process_save_for_layer_batch_fully_masked_skips_request(self):
        worker = self._make_worker()
        request = self._make_request(store_masks=([False, False, False, False],))

        worker._process_save_for_layer_batch([request], 0)

        self.assertEqual(worker.layer_save_tasks[0], [])

    def test_prepare_load_gvas_queries_only_masked_blocks(self):
        worker = self._make_worker()
        worker.cache_coordinator = object()
        worker.token_database.load_mask = MagicMock(return_value=([False, True, True, True],))
        key_info = MagicMock()
        key_info.size.return_value = 64
        key_info.gva_list.return_value = [201]
        worker.m_store.batch_get_key_info.side_effect = lambda keys: [key_info] * len(keys)
        worker.m_store.batch_add_lease.side_effect = lambda keys, ttl: [0] * len(keys)
        request = self._make_request(
            can_save=None,
            # The mask selects h2, but the request has no destination page for it.
            block_ids=[10, 11, 0, 13],
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=64,
                can_load=True,
            ),
        )

        worker._data_plane._prepare_load_gvas([request])

        queried_keys = worker.m_store.batch_get_key_info.call_args.args[0]
        self.assertEqual(queried_keys, ["llama-7b@h1@0", "llama-7b@h3@0"])
        self.assertEqual(request.transfer.load_masks, ([False, True, True, True],))
        self.assertEqual(request.transfer.load_block_gvas_by_group_np[0].tolist(), [0, 201, 0, 201])

    def test_restore_rotating_recurrent_state_from_previous_prefill_chunk(self):
        for cached_tokens, lookup_keys in (
            (31, ["private"]),
            (32, ["public"]),
            (32, ["public", "private"]),
        ):
            with self.subTest(cached_tokens=cached_tokens, lookup_keys=lookup_keys):
                worker = self._make_worker()
                worker.num_kv_cache_groups = 2
                worker.grouped_block_size = [16, 16]
                worker.group_uses_align_state = [False, True]
                worker.cacheable_group_ids = {0, 1}
                worker._reused_layers_by_group = {1: {0}}
                worker._make_layerwise_full_key = MagicMock(return_value="public")
                block_ids = [[10, 11], [20, 21]]
                request = self._make_request(
                    block_hashes=["h0", "h1"][: cached_tokens // 16],
                    block_ids_by_group=block_ids,
                    block_ids_by_group_np=[np.asarray(ids, dtype=np.int64) for ids in block_ids],
                    load_spec=LoadSpec(cached_tokens, cached_tokens, True, layerwise_previous_step=True),
                )
                worker._snapshot_keys[request.req_id] = {1: {1: "private"}}
                selected_key = lookup_keys[-1]
                available = {selected_key: SimpleNamespace(size=lambda: 64, gva_list=lambda: [201])}
                queries: list[list[str]] = []

                def lookup(keys, available=available, queries=queries, **_):
                    queries.append(list(keys))
                    return [available.get(key) for key in keys]

                worker.m_store.batch_get_key_info.side_effect = lookup
                worker.m_store.batch_add_lease.side_effect = lambda keys, ttl, available=available: [
                    0 if key in available else -1 for key in keys
                ]

                worker._data_plane._prepare_load_gvas([request])

                self.assertTrue(request.load_spec.can_load)
                self.assertEqual(queries, [[key] for key in lookup_keys])
                self.assertEqual(request.transfer.load_keys, [selected_key])
                self.assertEqual(request.transfer.load_block_gvas_by_group_np[0].tolist(), [])
                self.assertEqual(
                    request.transfer.load_block_gvas_by_group_np[1].tolist(), [0, 201 if cached_tokens == 32 else 0]
                )
                self.assertEqual(request.transfer.partial_load_gva_per_group, [0, 201 if cached_tokens == 31 else 0])

    def test_process_load_for_layer_batch_respects_load_mask(self):
        worker = self._make_worker()
        request = self._make_request(
            can_save=None,
            load_spec=LoadSpec(
                vllm_cached_tokens=0,
                kvpool_cached_tokens=64,
                can_load=True,
            ),
            load_masks=([False, True, False, True],),
            partial_load_gva_per_group=[0],
        )

        worker._process_load_for_layer_batch([request], 0)

        ranges = worker.layer_load_tasks[0][0].block_ranges
        self.assertEqual(
            [(r.start_block, r.end_block, r.partial_block_index) for r in ranges],
            [(1, 2, None), (3, 4, None)],
        )


class TestKVPoolWorkerResetStore(unittest.TestCase):
    def test_joins_send_queue_before_remove_all(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

        worker = KVPoolWorker.__new__(KVPoolWorker)
        order: list[str] = []
        send_queue = MagicMock()
        send_queue.join.side_effect = lambda: order.append("join")
        send_thread = MagicMock()
        send_thread.request_queue = send_queue
        worker.kv_send_thread = send_thread
        worker.m_store = MagicMock()
        worker.m_store.remove_all.side_effect = lambda: order.append("remove_all")

        worker.reset_store()

        self.assertEqual(order, ["join", "remove_all"])

    def test_remove_all_without_send_thread(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

        worker = KVPoolWorker.__new__(KVPoolWorker)
        worker.kv_send_thread = None
        worker.m_store = MagicMock()

        worker.reset_store()

        worker.m_store.remove_all.assert_called_once_with()


class TestLazyInitGate(unittest.TestCase):
    """Request lazy init for compressed, packed C8, and Qwen Flash Next models.

    Compressed models keep the #9771 request. Sparse-indexer models get it
    only when the packed C8 cache path is active (sparse + fp8/int8
    cache_dtype, the dtype-derived successor of v0.26's c8_enable_reshape_optim
    knob): that path plus an eager store setup is the fabric-memory hang, and
    deferring store setup is the remedy. Qwen Flash Next requests deferral
    by its exact architecture name even without a packed C8 cache. Other
    sparse models with non-C8 cache dtypes keep their existing eager behavior.
    """

    PW = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker"

    def _run_init_backend(
        self,
        use_compress: bool,
        use_sparse: bool,
        cache_dtype: str,
        architectures=None,
        *,
        role="kv_producer",
        a5=False,
        version="25.5.1",
        kv_cache_config=None,
    ) -> MagicMock:
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker

        worker = KVPoolWorker.__new__(KVPoolWorker)
        worker.backend = "mooncake"
        worker.backend_name = worker.backend
        worker.kv_cache_config = (
            kv_cache_config
            if kv_cache_config is not None
            else KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[])
        )
        worker.kv_role = role
        worker.use_compress = use_compress
        worker.use_sparse = use_sparse
        worker.hf_config = SimpleNamespace(architectures=architectures)
        worker.vllm_config = SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        )
        backend_cls = MagicMock()
        fake_module = SimpleNamespace(Backend=backend_cls)
        driver = mock_open(read_data=f"Innerversion=99.0.0\nVersion={version}\n")
        if isinstance(version, Exception):
            driver.side_effect = version
        with (
            patch(self.PW + ".is_950", return_value=a5),
            patch(self.PW + ".open", driver, create=True),
            patch(self.PW + ".backend_map", {"mooncake": {"path": "fake_backend", "name": "Backend"}}),
            patch(self.PW + ".importlib", SimpleNamespace(import_module=lambda _path: fake_module)),
        ):
            worker._init_backend(parallel_config=object(), extra_config={})
        if a5:
            driver.assert_not_called()
        else:
            driver.assert_called_once()
        return backend_cls

    def test_hisparse_reuses_standard_mooncake_backend_arguments(self):
        plain = self._run_init_backend(False, True, "fp8", a5=True)
        self.assertNotIn("use_hisparse", plain.call_args.kwargs)
        cache = SimpleNamespace(kv_cache_groups=[SimpleNamespace(role="hisparse_source")])
        mixed = self._run_init_backend(False, True, "fp8", a5=True, kv_cache_config=cache)
        self.assertEqual(mixed.call_args.kwargs, plain.call_args.kwargs)

    def test_old_hdk_rejects_decode_pool_even_for_dense_models(self):
        for version in ("26.0.rc2", "26.0.9", "26.1.rc1"):
            with self.subTest(version=version), self.assertRaisesRegex(AssertionError, "Decode KV pooling"):
                self._run_init_backend(False, False, "auto", role="kv_consumer", version=version)

    def test_a5_or_new_hdk_disables_lazy_init(self):
        for a5, version in ((True, "25.5.1"), (False, "26.1.0"), (False, "26.10.0")):
            with self.subTest(a5=a5, version=version):
                backend = self._run_init_backend(True, False, "auto", role="kv_consumer", a5=a5, version=version)
                self.assertFalse(backend.call_args.kwargs["lazy_init"])

    def test_unknown_driver_keeps_model_gate(self):
        for version in ("", OSError("driver unavailable")):
            with self.subTest(version=version):
                backend = self._run_init_backend(True, False, "auto", version=version)
                self.assertTrue(backend.call_args.kwargs["lazy_init"])

    def test_lazy_init_gate(self):
        cases: list[tuple[str, bool, bool, str, list[str] | None, bool]] = [
            # (id, use_compress, use_sparse, cache_dtype, architectures, expected lazy_init)
            ("dense model keeps eager init", False, False, "auto", None, False),
            ("compressed model defers", True, False, "auto", None, True),
            ("sparse packed-C8 int8 defers", False, True, "int8", None, True),
            ("sparse packed-C8 fp8 defers", False, True, "fp8", None, True),
            # Narrow gate: sparse alone (e.g. bf16 KV) does not reproduce the
            # eager-setup failure, so it must not request the deferral.
            ("sparse non-C8 keeps eager init", False, True, "auto", None, False),
        ]
        for use_sparse, cache_dtype in ((False, "auto"), (True, "auto"), (True, "bfloat16")):
            cases.append(
                (
                    f"qwen flash next defers (sparse={use_sparse}, dtype={cache_dtype})",
                    False,
                    use_sparse,
                    cache_dtype,
                    ["Qwen4ExpForConditionalGeneration"],
                    True,
                )
            )
        # Architecture match is exact, including list membership.
        for architectures in (
            None,
            [],
            ["Qwen4ExpForCausalLM"],
            ["Qwen4ExpForConditionalGenerationExtra"],
            ["LlamaForCausalLM"],
        ):
            cases.append((f"no lazy init for {architectures}", False, True, "auto", architectures, False))
        cases.append(
            (
                "matching architecture inside a list defers",
                False,
                False,
                "auto",
                ["OtherArchitecture", "Qwen4ExpForConditionalGeneration"],
                True,
            )
        )
        for name, use_compress, use_sparse, cache_dtype, architectures, expected in cases:
            with self.subTest(name):
                backend_cls = self._run_init_backend(
                    use_compress=use_compress,
                    use_sparse=use_sparse,
                    cache_dtype=cache_dtype,
                    architectures=architectures,
                )
                self.assertEqual(backend_cls.call_args.kwargs["lazy_init"], expected)


@pytest.fixture
def review_layerwise_worker(request):
    helper = TestKVPoolWorkerReachableMasks()
    request.addfinalizer(helper.doCleanups)
    return helper._make_worker()


@pytest.mark.parametrize("entry,batch_size", [("_filter_pool_existing_keys", 0), ("_pool_keys_missing", 2)])
def test_review_existing_key_filter_keeps_only_missing_states(review_layerwise_worker, entry, batch_size):
    worker = review_layerwise_worker
    worker.layerwise_max_transfer_blocks = batch_size
    states = {"committed": 1, "absent": 0, "failed": -1}
    worker.m_store = SimpleNamespace(
        requires_exists_before_put=True,
        exists=lambda keys: [states[key] for key in keys],
        batch_is_exist=lambda keys: [states[key] for key in keys],
    )

    assert set(getattr(worker, entry)(list(states))) == {"absent", "failed"}


@pytest.mark.parametrize("entry,states", [("_filter_pool_existing_keys", []), ("_pool_keys_missing", [1, 0, -1, 1])])
def test_review_save_exists_count_mismatch_fails_open(review_layerwise_worker, entry, states):
    worker = review_layerwise_worker
    worker.layerwise_max_transfer_blocks = 0
    worker.m_store = SimpleNamespace(
        requires_exists_before_put=True, exists=lambda keys: states, batch_is_exist=lambda keys: states
    )

    assert set(getattr(worker, entry)(["a", "b", "c"])) == {"a", "b", "c"}


@pytest.mark.parametrize(
    "path,saved_tokens,pool_tokens,store_skip_tokens",
    [("tasks", 32, 16, None), ("gva", 16, 32, None), ("block-key", 32, 16, 48)],
)
def test_review_save_start_preserves_saved_and_pool_prefix(
    review_layerwise_worker, path, saved_tokens, pool_tokens, store_skip_tokens
):
    worker = review_layerwise_worker
    worker.m_store = SimpleNamespace(
        batch_is_exist=lambda keys: [0] * len(keys),
        batch_alloc=lambda keys, sizes, lease_ttl_ms=0, session_ids=None: list(range(101, 101 + len(keys))),
        batch_put_start=lambda keys, sizes: [0] * len(keys),
    )
    request = TestKVPoolWorkerReachableMasks._make_request(
        save_start_token=saved_tokens,
        load_spec=LoadSpec(0, pool_tokens, can_load=True, kvpool_store_skip_tokens=store_skip_tokens),
    )
    first_block = max(saved_tokens, pool_tokens if store_skip_tokens is None else store_skip_tokens) // 16
    expected_keys = [worker._make_layerwise_full_key(0, f"h{index}") for index in range(first_block, 4)]

    if path == "tasks":
        worker._process_save_for_layer_batch([request], 0)
        ranges = worker.layer_save_tasks[0][0].block_ranges
        assert [(item.start_block, item.end_block) for item in ranges] == [(first_block, 4)]
    elif path == "gva":
        worker._data_plane._alloc_gvas_for_save([request])
        assert request.can_save
        assert request.transfer.save_keys == expected_keys
        assert request.transfer.block_gvas_by_group_np[0][:first_block].tolist() == [0] * first_block
    else:
        BlockKeyDataPlane(worker)._prepare_single_put_session(request)
        assert request.transfer.save_key_block_offset == first_block
        assert request.transfer.save_block_keys == expected_keys


if __name__ == "__main__":
    unittest.main()

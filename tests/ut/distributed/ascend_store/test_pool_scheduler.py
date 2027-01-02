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

import copy
import tempfile
import time
import unittest
from array import array
from contextlib import ExitStack
from dataclasses import replace
from threading import Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch
from uuid import UUID, uuid4

import pytest
import torch
from vllm import SamplingParams
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.utils.hashing import sha256
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import KVConnectorBlockState, NewRequestData
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.serial_utils import MsgpackEncoder
from zmq.constants import RCVTIMEO, REP
from zmq.error import Again, ZMQError
from zmq.sugar.context import Context

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from tests.ut.distributed.ascend_store.cache_config_helpers import make_resolved_cache_config
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    LegacyMLAAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.ascend_store_connector import (
    AscendStoreConnector,
    create_kv_pool_scheduler,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend import backend_map, get_backend_class
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.base import BatchResultShapeError
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import AscendStoreCoordinator
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.dspark_prefix_cache import DSparkPrefixKeys
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.in_flight_save_blocks import InFlightSaveBlockTracker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import KVCacheStoreRecvingThread
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.metadata import MEMCACHE_SSD_HIT_GVA
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler import LayerwiseKVPoolScheduler
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import RESP_ERR, get_zmq_rpc_path_lookup
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    AscendStoreKVConnectorWorkerMetadata,
    BoundaryPut,
    LoadSpec,
    ReqMeta,
    RequestTracker,
    StoreLookupResult,
    TailKeyBoundary,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler import (
    BaseKVPoolScheduler,
    KVPoolScheduler,
    LookupKeyClient,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker
from vllm_ascend.utils import vllm_version_is


@pytest.fixture(autouse=True)
def _mock_scheduler_clients():
    """Resolve real backend capabilities while mocking external store creation."""
    with ExitStack() as stack:
        for backend_name in backend_map:
            backend_class = get_backend_class(backend_name)
            assert backend_class is not None
            stack.enter_context(patch.object(backend_class, "create_scheduler_client"))
        yield


def test_layerwise_metadata_preserves_request_tables_and_skips_bulk_checkpoints():
    scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
    scheduler.use_scheduler_lookup = False
    scheduler._newly_allocated_req_ids = set()
    scheduler.use_block_key_layerwise = False
    scheduler.use_layerwise = True
    scheduler.kv_role = "kv_both"
    scheduler.can_put = True
    scheduler._async_loading_req_ids = set()
    req = ReqMeta(req_id="r1", token_len_chunk=32, can_save=True, block_hashes=[b"h"], block_ids_by_group=[[4]])
    scheduled = SimpleNamespace(req_id="r1", block_hashes=req.block_hashes)
    scheduler._unfinished_requests = {"r1": (scheduled, [[4]])}
    scheduler._request_trackers = {"r1": SimpleNamespace(prefill_end_tokens=32, num_prompt_tokens=32)}
    scheduler._finished_partial_tail_metas = {}
    scheduler.cache_coordinator = SimpleNamespace(mamba_group_ids={0})
    scheduler._process_new_request = MagicMock(return_value=req)
    state = KVConnectorBlockState(
        req_ids={"r1"}, resolve_block_ids=lambda _: ([9],), boundary_state_offloads={"r1": [(0, 7, 16)]}
    )
    output = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[scheduled],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        kv_connector_block_state=state,
    )

    metadata = scheduler.build_connector_meta(output)

    assert metadata.requests == [req]
    assert req.block_ids_by_group == [[4]]
    assert not req.boundary_puts


@pytest.mark.parametrize("tp_size,pcp_size", [(1, 4), (2, 1)])
def test_layerwise_state_lookup_keeps_tp_rank_separate_from_pcp_without_scratch_blocks(tp_size, pcp_size):
    scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
    scheduler.sharded_mamba_group_ids = {2}
    scheduler.tp_size = scheduler.put_step = tp_size
    scheduler.pcp_size = pcp_size
    scheduler.num_mamba_speculative_blocks_by_group = {}
    scheduler._finished_partial_tail_metas = {}
    scheduler.dspark_prefix_keys = None
    scheduler.layerwise_keys = SimpleNamespace(make_hit_check_keys=MagicMock(return_value=["state-key"]))

    assert scheduler._make_layerwise_hit_check_keys(2, "block-hash") == ["state-key"]
    scheduler.layerwise_keys.make_hit_check_keys.assert_called_once_with(2, "block-hash", tp_size)


def test_layerwise_declines_finished_partial_tail():
    scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)

    assert scheduler.register_finished_partial_tail(MagicMock(), ([1], [2]), [(1, 2, 64)]) is False


def test_layerwise_existence_probes_all_keys_once_and_folds_variable_width_blocks():
    scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
    probe = MagicMock(return_value=[1, 1, 0])
    scheduler.store_scheduler = SimpleNamespace(exists=probe)

    assert scheduler._query_layerwise_block_hits([]) == []
    assert scheduler._query_layerwise_block_hits([["a"], ["b", "c"]]) == [True, False]
    probe.assert_called_once_with(["a", "b", "c"])

    probe.return_value = [1, 1, -1]
    assert scheduler._query_layerwise_block_hits([["a"], ["b", "c"]]) == [True, False]
    probe.side_effect = BatchResultShapeError("invalid states")
    assert scheduler._query_layerwise_block_hits([["a"], ["b", "c"]]) == [False, False]


@pytest.mark.parametrize("dspark", [False, True])
def test_joint_prefix_keys_keep_target_keys_and_require_every_final_pp_draft_replica(dspark):
    scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
    scheduler.sharded_mamba_group_ids = set()
    target_keys = ["target-pp0-rank0", "target-pp1-rank0"]
    scheduler.layerwise_keys = SimpleNamespace(make_hit_check_keys=MagicMock(return_value=target_keys.copy()))
    scheduler.tp_size, scheduler.put_step = 4, 4
    scheduler.num_mamba_speculative_blocks_by_group = {}
    scheduler._finished_partial_tail_metas = {}
    scheduler.dspark_prefix_keys = DSparkPrefixKeys("draft-contract", pp_size=2, tp_size=4) if dspark else None
    scheduler.dspark_draft_only_group_ids = frozenset()

    keys = scheduler._make_layerwise_hit_check_keys(0, "block-hash")
    scheduler.layerwise_keys.make_hit_check_keys.assert_called_once_with(0, "block-hash", 1)
    expected_draft = [f"dspark-prefix-v1@draft-contract@pp1@tp{rank}@block-hash" for rank in range(4)] if dspark else []
    assert keys == target_keys + expected_draft
    scheduler.store_scheduler = SimpleNamespace(exists=MagicMock(return_value=[1] * len(keys)))
    assert scheduler._query_layerwise_block_hits([keys]) == [True]
    if dspark:
        for missing_rank in range(4):
            readable = [1] * len(keys)
            readable[len(target_keys) + missing_rank] = 0
            scheduler.store_scheduler.exists.return_value = readable
            assert scheduler._query_layerwise_block_hits([keys]) == [False]


@pytest.mark.parametrize("draft_only", [False, True])
def test_joint_prefix_draft_only_group_uses_companion_keys_without_losing_mixed_target_keys(draft_only):
    scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
    scheduler.sharded_mamba_group_ids = set()
    scheduler.layerwise_keys = SimpleNamespace(make_hit_check_keys=MagicMock(return_value=["target-group3"]))
    scheduler.tp_size, scheduler.put_step = 4, 4
    scheduler.num_mamba_speculative_blocks_by_group = {}
    scheduler._finished_partial_tail_metas = {}
    scheduler.dspark_prefix_keys = DSparkPrefixKeys("draft-contract", pp_size=2, tp_size=4)
    scheduler.dspark_draft_only_group_ids = frozenset({3}) if draft_only else frozenset()

    keys = scheduler._make_layerwise_hit_check_keys(3, "block-hash")
    draft_keys = scheduler.dspark_prefix_keys.make_hit_check_keys("block-hash")
    expected_keys = draft_keys if draft_only else ["target-group3", *draft_keys]
    assert keys == expected_keys
    if draft_only:
        scheduler.layerwise_keys.make_hit_check_keys.assert_not_called()
    else:
        scheduler.layerwise_keys.make_hit_check_keys.assert_called_once_with(3, "block-hash", 1)
    scheduler.store_scheduler = SimpleNamespace(exists=MagicMock(return_value=[1] * len(keys)))
    assert scheduler._query_layerwise_block_hits([keys]) == [True]
    for missing_key in range(len(keys)):
        readable = [1] * len(keys)
        readable[missing_key] = 0
        scheduler.store_scheduler.exists.return_value = readable
        assert scheduler._query_layerwise_block_hits([keys]) == [False]


@pytest.mark.parametrize("mode", ["dspark", "reuse"])
def test_prefix_lookup_rechecks_after_save_and_eviction(mode):
    scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
    scheduler.backend_name = "memcache"
    scheduler.sharded_mamba_group_ids = set()
    # A fresh key list per call: _make_layerwise_hit_check_keys extends the
    # returned list in place when dspark joint keys are active, so a shared
    # return_value would accumulate draft keys across lookups.
    scheduler.layerwise_keys = SimpleNamespace(make_hit_check_keys=MagicMock(side_effect=lambda *args: ["target"]))
    scheduler.tp_size, scheduler.put_step = 4, 4
    scheduler.num_mamba_speculative_blocks_by_group = {}
    scheduler._finished_partial_tail_metas = {}
    scheduler.dspark_prefix_keys = (
        DSparkPrefixKeys("draft-contract", pp_size=2, tp_size=4) if mode == "dspark" else None
    )
    scheduler.layerwise_offload = mode == "reuse"
    scheduler.dspark_draft_only_group_ids = frozenset({1})
    scheduler.hash_block_size = 16
    scheduler.grouped_block_size = [16, 16]
    scheduler.use_layerwise = True
    request = SimpleNamespace(request_id="request", block_hashes=["block-hash"])
    readable_keys: set[str] = set()
    scheduler.store_scheduler = SimpleNamespace(
        exists=MagicMock(side_effect=lambda keys: [int(key in readable_keys) for key in keys]),
    )

    assert scheduler._lookup_layerwise_contiguous(request, 16, 0) == 0
    draft_keys = scheduler.dspark_prefix_keys.make_hit_check_keys("block-hash") if scheduler.dspark_prefix_keys else []
    readable_keys.update(["target", *draft_keys])
    assert scheduler._lookup_layerwise_contiguous(request, 16, 0) == 16
    readable_keys.remove(draft_keys[-1] if draft_keys else "target")
    assert scheduler._lookup_layerwise_contiguous(request, 16, 0) == 0
    probe = scheduler.store_scheduler.exists
    assert probe.call_count == 6
    scheduler.dspark_prefix_keys = None
    scheduler.layerwise_offload = False
    # Without dspark/reuse key expansion the plain target key alone decides
    # the hit, and the store is re-probed on every lookup.
    assert scheduler._lookup_layerwise_contiguous(request, 16, 0) == (16 if mode == "dspark" else 0)
    assert probe.call_count == 8


@pytest.mark.parametrize("draft_first", [False, True])
@pytest.mark.parametrize("non_causal", [False, True])
@pytest.mark.parametrize("empty_pp_layers", [False, True])
def test_joint_prefix_group_ownership_survives_scheduler_conversion_and_empty_pp_layer_names(
    draft_first, non_causal, empty_pp_layers
):
    target = LegacyMLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
    # Ownership comes from is_draft, independently of the attention mask.
    target = replace(target, non_causal_multi_token_decode=non_causal)
    draft = replace(target, is_draft=True)
    layer_specs = {"draft": draft, "target": target} if draft_first else {"target": target, "draft": draft}
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="kimi_k3")),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
        speculative_config=SimpleNamespace(method="dspark"),
        kv_transfer_config=None,
    )
    result, original_groups = _plan_native_dspark_groups(config, layer_specs, target, draft, empty_pp_layers)
    assert result.dspark_draft_only_group_ids == (0, 3)
    from vllm.v1.engine.core import plan_kv_cache

    # Core constructs a fresh scheduler config without worker-specific attributes.
    scheduler_plan = replace(result, kv_cache_tensors=[])
    # The Ascend owner-map wrapper captures the upstream planner at import, so
    # patch that binding: patching the module attribute leaves the wrapper
    # calling the real planner.
    with patch(
        "vllm_ascend.patch.platform.patch_kv_cache_owner_map._OriginalPlanKVCache",
        return_value=(scheduler_plan, [result]),
    ):
        scheduler_config, _ = plan_kv_cache(config, [{}], [0], scheduler_plan.kv_cache_groups)
    assert scheduler_config.dspark_draft_only_group_ids == (0, 3)
    assert scheduler_config.kv_cache_groups[0].layer_names == []
    assert scheduler_config.kv_cache_groups[1].kv_cache_specs == ({} if empty_pp_layers else layer_specs)
    assert result.kv_cache_groups == original_groups

    # A mixed group must retain target keys even when this PP stage has no
    # local layers. A standalone draft group has no target object.
    scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
    scheduler.sharded_mamba_group_ids = set()
    scheduler.layerwise_keys = SimpleNamespace(
        make_hit_check_keys=MagicMock(side_effect=lambda group_id, *_: [f"target-group{group_id}"])
    )
    scheduler.tp_size, scheduler.put_step = 4, 4
    scheduler.num_mamba_speculative_blocks_by_group = {}
    scheduler._finished_partial_tail_metas = {}
    scheduler.dspark_prefix_keys = DSparkPrefixKeys("draft-contract", pp_size=2, tp_size=4)
    scheduler.dspark_draft_only_group_ids = frozenset(scheduler_config.dspark_draft_only_group_ids)
    draft_keys = scheduler.dspark_prefix_keys.make_hit_check_keys("block-hash")
    for group_id in (0, 3):
        assert scheduler._make_layerwise_hit_check_keys(group_id, "block-hash") == draft_keys
    scheduler.layerwise_keys.make_hit_check_keys.assert_not_called()
    for group_id in (1, 2):
        assert scheduler._make_layerwise_hit_check_keys(group_id, "block-hash") == [
            f"target-group{group_id}",
            *draft_keys,
        ]
    assert scheduler.layerwise_keys.make_hit_check_keys.call_count == 2


def _plan_legacy_dspark_groups(config, layer_specs, mixed, target, draft, empty_pp_layers):
    from vllm_ascend.core import kv_cache_config_builder

    kv_config = SimpleNamespace(
        num_blocks=4,
        hisparse_host_num_blocks=0,
        kv_cache_groups=[
            KVCacheGroupSpec([], draft, is_eagle_group=True),
            KVCacheGroupSpec([] if empty_pp_layers else list(layer_specs), mixed, is_eagle_group=True),
            KVCacheGroupSpec(["target-only"], target),
            KVCacheGroupSpec([], UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs={"draft": draft})),
        ],
    )
    original_groups = copy.deepcopy(kv_config.kv_cache_groups)
    with (
        patch.object(kv_cache_config_builder, "is_deepseek_v41_cache", return_value=False),
        patch.object(kv_cache_config_builder, "_get_glm5_next_cache_layout", return_value=None),
        patch.object(kv_cache_config_builder, "_is_deepseek_v4_groups", return_value=False),
        patch.object(
            kv_cache_config_builder.DefaultKVCacheConfigBuilder,
            "get_kv_cache_config_from_groups",
            return_value=kv_config,
        ),
    ):
        result = kv_cache_config_builder.get_ascend_kv_cache_config_from_groups(config, kv_config.kv_cache_groups, 0)
    return result, original_groups


def _plan_native_dspark_groups(config, layer_specs, target, draft, empty_pp_layers):
    from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup

    from tests.ut.kvpp_utils import make_layer_cache_configs
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    layer_configs = make_layer_cache_configs(
        {**layer_specs, "draft-only": draft, "target-only": target, "draft-hidden": draft}
    )
    groups = [
        KVCacheGroup.from_layers({"draft-only": layer_configs["draft-only"]}),
        KVCacheGroup.from_layers({name: layer_configs[name] for name in layer_specs}),
        KVCacheGroup.from_layers({"target-only": layer_configs["target-only"]}),
        KVCacheGroup.from_layers({"draft-hidden": layer_configs["draft-hidden"]}),
    ]
    builder = AscendKVCacheConfigBuilder()
    with patch.object(AscendKVCacheConfigBuilder, "_get_native_groups", return_value=groups):
        annotated = builder.get_kv_cache_groups(config, layer_configs)
    worker_names = {"target-only"} if empty_pp_layers else {"target-only", *layer_specs}
    projected = [group.for_layers(worker_names) for group in annotated]
    before = copy.deepcopy(projected)
    planned = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=projected)
    with patch.object(DefaultKVCacheConfigBuilder, "get_kv_cache_config_from_groups", return_value=planned):
        result = builder.get_kv_cache_config_from_groups(config, projected, 4)
    return result, before


def make_config(kv_role="kv_producer", extra_config=None, block_size=16):
    config = MagicMock()
    config.num_hash_lookahead_tokens = 0
    config.additional_config = {}
    config.kv_events_config = None
    config.kv_transfer_config.kv_role = kv_role
    config.kv_transfer_config.kv_connector_extra_config = extra_config or {}
    config.kv_transfer_config.get_from_extra_config.return_value = True
    config.parallel_config.data_parallel_rank = 0
    config.parallel_config.data_parallel_index = 0
    config.parallel_config.prefill_context_parallel_size = 1
    config.parallel_config.decode_context_parallel_size = 1
    config.parallel_config.max_dcp_size = 1
    config.parallel_config.tensor_parallel_size = 1
    config.parallel_config.pipeline_parallel_size = 1
    config.parallel_config.rank = 0
    config.parallel_config.world_size = 1
    config.cache_config.block_size = block_size
    config.cache_config.hash_block_size = block_size
    config.cache_config.prefix_match_unit = None
    config.cache_config.prefix_cache_retention_interval = None
    config.model_config.model = "org/llama-7b"
    config.model_config.use_mla = False
    config.model_config.hf_text_config = MagicMock(spec=[])
    config.model_config.get_total_num_kv_heads.return_value = 1
    config.model_config.get_num_layers.return_value = 2
    return config


def _make_rpc_config(*, block_size=16, load_async=False):
    """Use a worker-only lookup backend for tests that mock LookupKeyClient."""
    return make_config(block_size=block_size, extra_config={"backend": "yuanrong", "load_async": load_async})


@pytest.mark.parametrize("num_speculative_blocks", [None, 0, 3])
def test_mooncake_layerwise_accepts_aligned_recurrent_state(num_speculative_blocks):
    config = make_config(extra_config={"backend": "mooncake"})
    groups = [
        KVCacheGroupSpec(
            ["layer.0"], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
        )
    ]
    if num_speculative_blocks is not None:
        groups.append(
            KVCacheGroupSpec(
                ["layer.1"],
                LegacyMambaSpec(
                    shapes=((4,),),
                    dtypes=(torch.float32,),
                    block_size=16,
                    mamba_cache_mode="align",
                    num_speculative_blocks=num_speculative_blocks,
                ),
            )
        )
    kv_cache_config = MagicMock(kv_cache_groups=groups, hash_block_size=16, cache_hit_alignment_tokens=16)
    scheduler = create_kv_pool_scheduler(config, use_layerwise=True, kv_cache_config=kv_cache_config)
    assert scheduler.num_mamba_speculative_blocks_by_group == (
        {} if num_speculative_blocks is None else {1: num_speculative_blocks}
    )
    assert scheduler.sharded_mamba_group_ids == ({1} if num_speculative_blocks is not None else set())


class TestGetZmqRpcPathLookup(unittest.TestCase):
    def test_rpc_path(self):
        cases = [({}, 0, 0), ({"lookup_rpc_port": 5555}, 1, 5555), ({"mooncake_rpc_port": 6666}, 0, 6666)]
        for extra_config, rank, port in cases:
            with self.subTest(extra_config=extra_config, rank=rank):
                config = MagicMock()
                config.parallel_config.data_parallel_rank = rank
                config.parallel_config.data_parallel_index = rank
                config.kv_transfer_config.kv_connector_extra_config = extra_config
                result = get_zmq_rpc_path_lookup(config)
                self.assertIn(f"lookup_rpc_port_{port}", result)
                self.assertIn(f"dp_rank{rank}", result)

    def test_independent_dp_lookup_servers_bind_distinct_paths(self):
        """Two dense engines with compute DP rank zero need separate RPC servers."""
        module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key"
        with tempfile.TemporaryDirectory(prefix="kv-dp-") as rpc_dir, ExitStack() as stack:
            stack.enter_context(patch(f"{module}.envs.VLLM_RPC_BASE_PATH", rpc_dir))
            context = stack.enter_context(Context())
            paths = []
            for dp_index in range(2):
                config = SimpleNamespace(
                    parallel_config=SimpleNamespace(data_parallel_rank=0, data_parallel_index=dp_index),
                    kv_transfer_config=SimpleNamespace(kv_connector_extra_config={"lookup_rpc_port": "0"}),
                )
                paths.append(get_zmq_rpc_path_lookup(config))
            self.assertNotEqual(paths[0], paths[1])
            for path in paths:
                server = stack.enter_context(context.socket(REP))
                server.bind(path)


class TestKVPoolScheduler(unittest.TestCase):
    def test_retention_interval_comes_from_resolved_cache_config(self):
        for retention_interval in (None, 0, 4096):
            with self.subTest(retention_interval=retention_interval):
                config = self._make_config()
                config.cache_config.prefix_cache_retention_interval = retention_interval
                scheduler = KVPoolScheduler(
                    config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False
                )
                self.assertEqual(scheduler.retention_interval, retention_interval)

    def _make_config(self, kv_role="kv_producer", extra_config=None, block_size=16):
        return make_config(kv_role, extra_config, block_size)

    def _make_lookup_request(self, *, prompt_tokens=64, num_tokens=64, num_hashes=4):
        request = MagicMock()
        request.prompt_token_ids = list(range(prompt_tokens))
        request.num_tokens = num_tokens
        request.request_id = "r1"
        request.block_hashes = [b"h"] * num_hashes
        return request

    def test_hybrid_pool_access_still_requires_prefix_caching(self):
        state = LegacyMambaSpec(block_size=16, shapes=((4,),), dtypes=(torch.float32,), mamba_cache_mode="none")
        cache = MagicMock(kv_cache_groups=[KVCacheGroupSpec(["layer.0"], state)])
        for role, extra in (
            ("kv_both", {}),
            ("kv_both", {"enable_lookup": False}),
            ("kv_producer", {}),
            ("kv_consumer", {"enable_lookup": True}),
            ("kv_consumer", {"save_decode_cache": True}),
        ):
            with self.subTest(role=role, extra=extra):
                config = self._make_config(role, extra)
                config.kv_transfer_config.kv_connector = "AscendStoreConnector"
                config.model_config.is_hybrid = True
                config.cache_config.enable_prefix_caching = False
                with self.assertRaisesRegex(NotImplementedError, "requires prefix caching"):
                    KVPoolScheduler(config, False, cache)

    def test_enable_lookup_role_defaults_and_overrides(self):
        cases: tuple[tuple[str, dict[str, bool], bool], ...] = (
            ("kv_producer", {}, True),
            ("kv_both", {}, True),
            ("kv_consumer", {}, False),
            ("kv_producer", {"enable_lookup": False}, False),
            ("kv_consumer", {"enable_lookup": True}, True),
        )
        for role, extra_config, expected in cases:
            with self.subTest(role=role, extra_config=extra_config):
                config = self._make_config(role, extra_config)
                scheduler = KVPoolScheduler(
                    config, use_layerwise=False, kv_cache_config=make_resolved_cache_config(config)
                )
                self.assertEqual(scheduler.enable_lookup, expected)
                request = MagicMock(request_id="lookup", num_tokens=64, prompt_token_ids=list(range(64)))
                with patch.object(
                    scheduler, "_lookup_external_hit_tokens", return_value=StoreLookupResult(0)
                ) as lookup:
                    self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (0, False))
                if expected:
                    lookup.assert_called_once_with(request, 0, None)
                else:
                    lookup.assert_not_called()

    def test_layerwise_consumer_enable_lookup_controls_pool_probe(self):
        request = MagicMock(request_id="lookup", num_tokens=64, prompt_token_ids=list(range(64)))
        for enabled in (False, True):
            with self.subTest(enable_lookup=enabled):
                config = self._make_config("kv_consumer", {"backend": "memcache", "enable_lookup": enabled})
                scheduler = create_kv_pool_scheduler(
                    config, use_layerwise=True, kv_cache_config=make_resolved_cache_config(config)
                )
                with patch.object(
                    scheduler, "_lookup_external_hit_tokens", return_value=StoreLookupResult(0)
                ) as lookup:
                    self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (0, False))
                if enabled:
                    lookup.assert_called_once_with(request, 0, None)
                else:
                    lookup.assert_not_called()

    def test_pcp_cache_geometry_and_worker_count(self):
        for pcp_size, dcp_size in ((1, 1), (2, 1), (4, 1), (1, 2)):
            with self.subTest(pcp_size=pcp_size, dcp_size=dcp_size):
                config = self._make_config()
                config.parallel_config.prefill_context_parallel_size = pcp_size
                config.parallel_config.decode_context_parallel_size = dcp_size
                config.parallel_config.max_dcp_size = dcp_size
                config.parallel_config.tensor_parallel_size = 2
                config.parallel_config.world_size = 2 * pcp_size
                config.model_config.get_total_num_kv_heads.return_value = 2
                scheduler = KVPoolScheduler(
                    config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False
                )
                self.assertEqual(scheduler.grouped_block_size, [16 * dcp_size])
                self.assertEqual(scheduler.hash_block_size, 16 * dcp_size)
                self.assertEqual(scheduler._in_flight_save_blocks.expected_worker_count, 2 * pcp_size)

    def test_layerwise_rejects_unsupported_data_plane_before_backend_init(self):
        module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store"
        for backend_name, data_plane in (("unknown", None), ("yuanrong", None), ("yuanrong", "unsupported")):
            with self.subTest(backend=backend_name, data_plane=data_plane):
                config = self._make_config(extra_config={"backend": backend_name})
                backend = None if backend_name == "unknown" else SimpleNamespace(layerwise_data_plane=data_plane)
                with (
                    patch(f"{module}.layerwise.pool_scheduler.resolve_backend", return_value=(backend_name, backend)),
                    patch.object(BaseKVPoolScheduler, "__init__", return_value=None) as base_init,
                    self.assertRaisesRegex(ValueError, "does not support layerwise KV pooling"),
                ):
                    create_kv_pool_scheduler(
                        config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=True
                    )
                base_init.assert_not_called()

    def test_mooncake_layerwise_rejects_tp_mismatch(self):
        config = self._make_config(
            kv_role="kv_consumer",
            extra_config={"backend": "mooncake", "prefill_tp_size": 4},
        )
        config.parallel_config.tensor_parallel_size = 2
        config.model_config.get_total_num_kv_heads.return_value = 8

        with self.assertRaisesRegex(ValueError, "TP mismatch"):
            create_kv_pool_scheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=True)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_get_num_new_matched_tokens_early_returns(self, mock_client_cls):
        for role, block_size, token_count in [("kv_consumer", 16, 64), ("kv_producer", 64, 32)]:
            with self.subTest(role=role, block_size=block_size):
                scheduler = KVPoolScheduler(
                    self._make_config(role, block_size=block_size),
                    kv_cache_config=make_resolved_cache_config(self._make_config(role, block_size=block_size)),
                    use_layerwise=False,
                )
                request = MagicMock(prompt_token_ids=list(range(token_count)))
                self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (0, False))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_retain_mamba_blocks_for_save_excludes_speculative_tail(self, mock_client_cls):
        """Pin only explicit Mamba checkpoints, never positional scratch slots."""
        # Cover the UniformType wrapper path handled by _infer_mamba_groups.
        wrapped_mamba_spec = UniformTypeKVCacheSpecs.from_specs(
            {
                "layer.1": LegacyMambaSpec(
                    shapes=((4,),),
                    dtypes=(torch.float32,),
                    block_size=16,
                    mamba_cache_mode="align",
                    num_speculative_blocks=3,
                )
            }
        )
        assert wrapped_mamba_spec is not None
        hybrid_groups = [
            KVCacheGroupSpec(
                ["layer.0"], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
            ),
            KVCacheGroupSpec(["layer.1"], wrapped_mamba_spec),
            KVCacheGroupSpec(
                ["layer.2"],
                LegacyMambaSpec(shapes=((4,),), dtypes=(torch.float32,), block_size=16, mamba_cache_mode="align"),
            ),
        ]
        config = self._make_config(extra_config={"backend": "memcache"})
        config.speculative_config.num_speculative_tokens = 3
        config.scheduler_config.disable_hybrid_kv_cache_manager = False
        scheduler = KVPoolScheduler(
            config,
            use_layerwise=False,
            kv_cache_config=MagicMock(kv_cache_groups=hybrid_groups, hash_block_size=16, cache_hit_alignment_tokens=16),
        )
        self.assertEqual(scheduler.num_mamba_speculative_blocks_by_group, {1: 3, 2: 0})

        scheduler.bind_gpu_block_pool(MagicMock())
        scheduler._block_pool.blocks = {block_id: MagicMock(block_id=block_id) for block_id in range(1, 13)}
        # Group 1 has three speculative scratch blocks; group 2 has none even
        # though speculative decoding is enabled globally.
        req_meta = ReqMeta(
            req_id="r1",
            block_ids_by_group=[[13], [1, 2, 3, 4, 5, 6, 7, 8, 9], [10, 11, 12]],
            can_save=True,
            boundary_puts=[BoundaryPut(1, 6, 16), BoundaryPut(2, 12, 16)],
        )
        scheduler.retain_blocks_for_save(req_meta)

        touched = [block.block_id for block in scheduler._block_pool.touch.call_args[0][0]]
        self.assertEqual(touched, [6, 12])

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_swa_save_retains_live_blocks_until_all_workers_finish(self, mock_client_cls):
        groups = [
            KVCacheGroupSpec(
                ["layer.0"],
                SlidingWindowSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32, sliding_window=32),
            )
        ]
        config = self._make_config(extra_config={"backend": "memcache"})
        config.parallel_config.world_size = 2
        scheduler = KVPoolScheduler(
            config,
            use_layerwise=False,
            kv_cache_config=MagicMock(kv_cache_groups=groups, hash_block_size=16, cache_hit_alignment_tokens=16),
        )
        self.assertEqual(scheduler.swa_group_ids, {0})
        pool = MagicMock()
        pool.blocks = [object(), object(), object()]
        scheduler.bind_gpu_block_pool(pool)
        # A compact request table may omit a configured group.
        scheduler.swa_group_ids.add(1)
        empty = ReqMeta("empty", token_len_chunk=32, block_ids_by_group=[[0]], can_save=True)
        scheduler.retain_blocks_for_save(empty)
        self.assertIsNone(empty.event_id)
        pool.touch.assert_not_called()

        tracker_table = [[0, 1, 2]]
        request = ReqMeta("r1", token_len_chunk=48, can_save=True)
        meta = AscendConnectorMetadata(preempted_req_ids=set())
        meta.add_request(request)
        state = SimpleNamespace(get_block_ids=MagicMock(return_value=tracker_table))
        scheduler._apply_current_save_block_ids(meta, SimpleNamespace(kv_connector_block_state=state))
        scheduler.retain_blocks_for_save(request)
        tracker_table[0][:] = [0, 0, 3]
        self.assertEqual(request.block_ids_by_group, [[0, 1, 2]])
        pool.touch.assert_called_once_with(pool.blocks[1:])
        assert request.event_id is not None

        output = KVConnectorOutput(kv_connector_worker_meta=AscendStoreKVConnectorWorkerMetadata({request.event_id: 1}))
        scheduler.update_connector_output(output)
        pool.free_blocks.assert_not_called()
        scheduler.update_connector_output(output)
        pool.free_blocks.assert_called_once()
        self.assertCountEqual(pool.free_blocks.call_args.args[0], pool.blocks[1:])

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config.infer_cacheable_group_ids")
    def test_noncacheable_swa_group_is_not_retained(self, mock_cacheable_groups, mock_client_cls):
        mock_cacheable_groups.return_value = [0]
        groups = [
            KVCacheGroupSpec(
                ["layer.0"], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
            ),
            KVCacheGroupSpec(
                ["layer.1"],
                SlidingWindowSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32, sliding_window=32),
            ),
        ]
        scheduler = KVPoolScheduler(
            self._make_config(extra_config={"backend": "memcache"}),
            use_layerwise=False,
            kv_cache_config=MagicMock(kv_cache_groups=groups, hash_block_size=16, cache_hit_alignment_tokens=16),
        )
        self.assertEqual(scheduler.swa_group_ids, set())

    def test_mooncake_next_chunk_skips_only_complete_pool_hits(self):
        config = self._make_config(extra_config={"backend": "mooncake", "use_layerwise": True})
        scheduler = create_kv_pool_scheduler(
            config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=True
        )
        tokens = list(range(80))
        request = MagicMock(block_hashes=[b"a", b"b", b"c", b"d", b"e"], all_token_ids=tokens)
        for hit, prior, expected in ((32, 0, 48), (31, 0, 48), (16, 32, 48)):
            with self.subTest(hit=hit, prior=prior):
                tracker = RequestTracker(
                    "r1", 48, allocated_block_ids=[[1, 2, 3, 4, 5]], num_prompt_tokens=80, num_saved_tokens=prior
                )
                first = scheduler._build_req_meta(tracker, request, LoadSpec(0, hit, True), tokens, False)
                self.assertTrue(first.can_save)
                self.assertEqual(
                    first.load_spec.clamp_save_start(first.save_start_token // 16, 16), max(hit, prior) // 16
                )
                tracker.token_len = 80
                second = scheduler._build_req_meta(tracker, request, None, tokens, False)
                self.assertTrue(second.can_save)
                self.assertEqual((second.save_start_token, second.save_end_token), (expected, 80))

    def test_mooncake_layerwise_hit_requires_every_saving_rank(self):
        config = self._make_config(extra_config={"backend": "mooncake", "use_layerwise": True})
        config.parallel_config.tensor_parallel_size = 2
        config.model_config.get_total_num_kv_heads.return_value = 2
        scheduler = create_kv_pool_scheduler(
            config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=True
        )
        scheduler.store_scheduler.exists.return_value = [1, 1, 1, 0, 1, 1]
        request = MagicMock(request_id="r1", block_hashes=[b"h0", b"h1", b"h2"])

        hit_tokens = scheduler._lookup_block_key_contiguous(request, 48, 0)

        self.assertEqual(hit_tokens, 16)
        queried_keys = scheduler.store_scheduler.exists.call_args.args[0]
        self.assertEqual(len(queried_keys), 3 * 2)
        self.assertEqual(queried_keys[:2], ["llama-7b@6830@0", "llama-7b@6830@1"])

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_get_num_new_matched_tokens_hit(self, mock_client_cls):
        request = MagicMock(
            prompt_token_ids=list(range(64)),
            num_tokens=64,
            request_id="r1",
            block_hashes=[b"h"] * 4,
        )
        cases = [
            (48, 16, False, 32),
            (48, 0, True, 48),
            (64, 0, False, 63),
            (16, 32, False, 0),
        ]
        for lookup_hit, computed, load_async, expected in cases:
            with self.subTest(lookup_hit=lookup_hit, computed=computed, load_async=load_async):
                mock_client_cls.reset_mock()
                mock_client_cls.return_value.lookup.return_value = StoreLookupResult(lookup_hit)
                config = _make_rpc_config(load_async=load_async)
                scheduler = KVPoolScheduler(
                    config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False
                )
                need, is_async = scheduler.get_num_new_matched_tokens(request, computed)
                self.assertEqual((need, is_async), (expected, load_async and expected > 0))
                self.assertEqual("r1" in scheduler.load_specs, expected > 0)

        with self.subTest(backend="memcache"):
            mock_client_cls.reset_mock()
            config = self._make_config(extra_config={"backend": "memcache"})
            config.parallel_config.tensor_parallel_size = 2
            config.model_config.get_total_num_kv_heads.return_value = 2
            scheduler = KVPoolScheduler(config, False, make_resolved_cache_config(config))
            # One missing TP shard ends the prefix even when the next block is complete.
            scheduler.store_scheduler.exists.return_value = [1, 1, 1, 1, 1, 0, 1, 1]
            self.assertEqual(scheduler.get_num_new_matched_tokens(request, 16), (16, False))
            mock_client_cls.assert_not_called()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_retention_interval_does_not_skip_external_lookup(self, mock_client_cls):
        """A retained checkpoint can be reused before two retention intervals."""
        for use_eagle in (False, True):
            for token_count, lookup_hit in [(5083, 4096), (5083, 0), (4083, 0), (8275, 4096)]:
                with self.subTest(token_count=token_count, use_eagle=use_eagle):
                    mock_client_cls.reset_mock()
                    mock_client_cls.return_value.lookup.return_value = StoreLookupResult(lookup_hit)
                    config = _make_rpc_config(block_size=4096)
                    scheduler = KVPoolScheduler(config, False, make_resolved_cache_config(config))
                    scheduler.retention_interval = 4096
                    scheduler.use_eagle = use_eagle
                    request = MagicMock(
                        prompt_token_ids=list(range(token_count)),
                        num_tokens=token_count,
                        request_id="retained-prefix",
                        block_hashes=[b"h"] * (token_count // 4096),
                    )

                    self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (lookup_hit, False))
                    if token_count < scheduler.cache_transfer_granularity:
                        mock_client_cls.return_value.lookup.assert_not_called()
                    else:
                        mock_client_cls.return_value.lookup.assert_called_once()
                    if lookup_hit:
                        self.assertEqual(scheduler.load_specs[request.request_id].kvpool_cached_tokens, lookup_hit)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_mtp_retains_interior_hit_and_recomputes_prompt_tail(self, mock_client_cls):
        cases = [
            (4096, 4096, 0),
            (4097, 4096, 4096),
            (5083, 4096, 4096),
            (8192, 8192, 4096),
            (8193, 8192, 8192),
            (9083, 8192, 8192),
        ]
        for token_count, lookup_hit, expected in cases:
            with self.subTest(token_count=token_count):
                mock_client_cls.reset_mock()
                mock_client_cls.return_value.lookup.return_value = StoreLookupResult(lookup_hit)
                config = _make_rpc_config(block_size=4096)
                scheduler = KVPoolScheduler(config, False, make_resolved_cache_config(config))
                scheduler.use_eagle = True
                request = MagicMock(
                    prompt_token_ids=list(range(token_count)),
                    num_tokens=token_count,
                    request_id="mtp-prefix",
                    block_hashes=[b"h"] * (token_count // 4096),
                )

                self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (expected, False))
                if expected:
                    self.assertEqual(scheduler.load_specs[request.request_id].kvpool_cached_tokens, expected)
                    self.assertEqual(scheduler.load_specs[request.request_id].kvpool_store_skip_tokens, lookup_hit)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_get_num_new_matched_tokens_all_hit(self, mock_client_cls):
        config = _make_rpc_config()
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)
        # When external hit equals num_tokens, reduce by 1
        mock_client_cls.return_value.lookup.return_value = StoreLookupResult(64)

        request = self._make_lookup_request()

        need, _ = scheduler.get_num_new_matched_tokens(request, 0)
        self.assertEqual(need, 63)
        self.assertEqual(scheduler.load_specs["r1"].kvpool_cached_tokens, 63)
        self.assertEqual(scheduler.load_specs["r1"].kvpool_store_skip_tokens, 64)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_layerwise_mtp_hit_uses_safe_load_extent(self, mock_client_cls):
        scheduler = create_kv_pool_scheduler(
            self._make_config(block_size=16, extra_config={"backend": "memcache"}),
            kv_cache_config=make_resolved_cache_config(
                self._make_config(block_size=16, extra_config={"backend": "memcache"})
            ),
            use_layerwise=True,
        )
        scheduler.use_eagle = True
        scheduler.cache_transfer_granularity = 16
        scheduler._get_layerwise_hit_tokens = MagicMock(return_value=64)

        request = self._make_lookup_request()

        need, is_async = scheduler.get_num_new_matched_tokens(request, 48)

        self.assertEqual(need, 0)
        self.assertFalse(is_async)
        load_spec = scheduler.load_specs["r1"]
        self.assertEqual(load_spec.kvpool_cached_tokens, 48)
        self.assertEqual(load_spec.kvpool_store_skip_tokens, 64)
        self.assertTrue(load_spec.can_load)
        scheduler.update_state_after_alloc(request, MagicMock(), 0)
        self.assertTrue(load_spec.can_load)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_layerwise_mtp_hit_on_final_block_boundary_not_trimmed(self, mock_client_cls):
        scheduler = create_kv_pool_scheduler(
            self._make_config(block_size=16, extra_config={"backend": "memcache"}),
            kv_cache_config=make_resolved_cache_config(
                self._make_config(block_size=16, extra_config={"backend": "memcache"})
            ),
            use_layerwise=True,
        )
        scheduler.use_eagle = True
        scheduler.cache_transfer_granularity = 16
        scheduler._get_layerwise_hit_tokens = MagicMock(return_value=96)

        request = self._make_lookup_request(prompt_tokens=100, num_tokens=101, num_hashes=7)

        need, is_async = scheduler.get_num_new_matched_tokens(request, 0)

        # The hit (96) stops exactly on the final block's start boundary
        # ((101 - 1) // 16 * 16 = 96) and must be loaded as-is instead of
        # being trimmed back by one whole lcm block.
        self.assertEqual(need, 96)
        self.assertFalse(is_async)
        load_spec = scheduler.load_specs["r1"]
        self.assertEqual(load_spec.kvpool_cached_tokens, 96)
        self.assertEqual(load_spec.kvpool_store_skip_tokens, 96)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_get_num_new_matched_tokens_full_hbm_hit_skips_external_lookup(self, mock_client_cls):
        scheduler = KVPoolScheduler(
            self._make_config(block_size=16),
            kv_cache_config=make_resolved_cache_config(self._make_config(block_size=16)),
            use_layerwise=False,
        )
        request = self._make_lookup_request()

        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 64), (0, False))
        mock_client_cls.return_value.lookup.assert_not_called()
        scheduler.store_scheduler.exists.assert_not_called()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_update_state_after_alloc_no_load_spec(self, mock_client_cls):
        config = self._make_config()
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)
        request = MagicMock()
        request.request_id = "r1"
        blocks = MagicMock()
        scheduler.update_state_after_alloc(request, blocks, 0)
        self.assertIn("r1", scheduler._unfinished_requests)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_update_state_after_alloc_with_load(self, mock_client_cls):
        config = _make_rpc_config()
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)
        mock_client_cls.return_value.lookup.return_value = StoreLookupResult(32)

        request = self._make_lookup_request()

        scheduler.get_num_new_matched_tokens(request, 0)
        blocks = MagicMock()
        blocks.get_block_ids.return_value = [[0, 1]]
        scheduler.update_state_after_alloc(request, blocks, 32)
        self.assertTrue(scheduler.load_specs["r1"].can_load)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_update_state_after_alloc_zero_external(self, mock_client_cls):
        config = self._make_config(block_size=16)
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)

        scheduler.load_specs["r1"] = LoadSpec(0, 32, can_load=False)

        request = MagicMock()
        request.request_id = "r1"
        blocks = MagicMock()
        scheduler.update_state_after_alloc(request, blocks, 0)
        self.assertFalse(scheduler.load_specs["r1"].can_load)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_request_finished_early_returns(self, mock_client_cls):
        for role in ("kv_consumer", "kv_producer"):
            with self.subTest(role=role):
                scheduler = KVPoolScheduler(
                    self._make_config(kv_role=role),
                    kv_cache_config=make_resolved_cache_config(self._make_config(kv_role=role)),
                    use_layerwise=False,
                )
                result = scheduler.request_finished(MagicMock(request_id="r1"), [1, 2])
                self.assertEqual(result, (False, None))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_request_finished_frees_immediately(self, mock_client_cls):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import RequestTracker

        cases: tuple[tuple[bool, list[int], str], ...] = (
            # (tracker, blocks, description): no tracker means nothing was
            # saved, so there is nothing to send asynchronously
            (False, [1, 2], "no_tracker"),
            (True, [1, 2], "saved_tokens"),
            (True, [], "empty_blocks"),
        )
        for with_tracker, blocks, desc in cases:
            with self.subTest(case=desc):
                config = self._make_config()
                scheduler = KVPoolScheduler(
                    config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False
                )
                if with_tracker:
                    scheduler._request_trackers["r1"] = RequestTracker(
                        req_id="r1",
                        token_len=32,
                        allocated_block_ids=[0, 1],
                        num_saved_tokens=32,
                    )
                request = MagicMock()
                request.request_id = "r1"
                result = scheduler.request_finished(request, blocks)
                self.assertFalse(result[0])
                if not with_tracker:
                    self.assertEqual(result, (False, None))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_get_num_new_matched_tokens_async(self, mock_client_cls):
        config = _make_rpc_config(load_async=True)
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)
        mock_client_cls.return_value.lookup.return_value = StoreLookupResult(48)

        request = self._make_lookup_request()

        need, is_async = scheduler.get_num_new_matched_tokens(request, 0)
        self.assertEqual(need, 48)
        self.assertTrue(is_async)


class TestKVPoolSchedulerBuildMeta(unittest.TestCase):
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_shared_pool_prefix_survives_save_only_chunk(self, mock_client_cls):
        config = self._make_config()
        scheduler = KVPoolScheduler(config, False, make_resolved_cache_config(config))
        scheduler.shared_pool_enabled = True
        tracker = RequestTracker("r1", 48, allocated_block_ids=[[1, 2, 3, 4]])
        tokens = list(range(64))
        request = SimpleNamespace(block_hashes=[b"hash"] * 4, all_token_ids=tokens)
        first = scheduler._build_req_meta(tracker, request, LoadSpec(0, 32, True), tokens, False)
        self.assertFalse(first.can_save)
        self.assertEqual(first.shared_pool_prefix_end, 32)

        tracker.token_len = 64
        second = scheduler._build_req_meta(tracker, request, None, tokens, False)
        self.assertTrue(second.can_save)
        self.assertIsNone(second.load_spec)
        self.assertEqual(second.shared_pool_prefix_end, 32)

    @patch(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.get_shared_groups",
        return_value={"prefix_groups": [0], "target_groups": [0], "stateful": False},
    )
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_shared_pool_publishes_chunk_without_a_new_allocation(self, mock_client_cls, mock_groups):
        for shared in (False, True):
            with self.subTest(shared=shared):
                extra = {"store_tp_size": 4, "cache_prefix": "weights-v1"} if shared else {}
                config = self._make_config(extra_config=extra)
                scheduler = KVPoolScheduler(config, False, make_resolved_cache_config(config))
                self._set_running_chunk(scheduler)
                # The entire prompt was allocated already; the second chunk
                # completes another block without allocating a new one.
                scheduler._request_trackers["r1"].allocated_block_ids_by_group = [[1, 2, 3, 4]]
                meta = self._build_connector_meta(scheduler, self._make_running_chunk_output(None))
                if not shared:
                    self.assertEqual(meta.requests, [])
                    continue
                self.assertEqual(len(meta.requests), 1)
                self.assertEqual(meta.requests[0].save_start_token, 16)
                self.assertEqual(meta.requests[0].save_end_token, 32)
                self.assertFalse(meta.requests[0].is_last_chunk)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_prefill_fills_existing_tail_block(self, mock_client_cls):
        config = self._make_config()
        scheduler = KVPoolScheduler(config, False, make_resolved_cache_config(config))
        self._set_running_chunk(scheduler)
        request = scheduler._unfinished_requests["r1"][0]
        tracker = scheduler._request_trackers["r1"]
        tracker.allocated_block_ids = [1, 2, 3, 4]
        tracker.num_saved_tokens = 48
        tracker.token_len = 60
        tracker.token_ids = list(range(60))

        # Leave one slot free in the last block, then fill it without allocating.
        request.num_computed_tokens = 60
        output = self._make_running_chunk_output(None, 60)
        output.num_scheduled_tokens["r1"] = 3
        with patch.object(scheduler, "_process_running_cached_request") as process:
            self.assertEqual(self._build_connector_meta(scheduler, output).requests, [])
            process.assert_not_called()
        self.assertEqual(tracker.num_saved_tokens, 48)

        request.num_computed_tokens = 63
        output = self._make_running_chunk_output(None, 63)
        output.num_scheduled_tokens["r1"] = 1
        (save,) = self._build_connector_meta(scheduler, output).requests
        self.assertTrue(save.can_save)
        self.assertTrue(save.is_last_chunk)
        self.assertEqual((save.save_start_token, save.save_end_token), (48, 64))
        self.assertEqual(save.token_ids, list(range(48, 64)))

        request.num_computed_tokens = 64
        output = self._make_running_chunk_output(None, 64)
        output.num_scheduled_tokens["r1"] = 1
        with patch.object(scheduler, "_process_running_cached_request") as process:
            self.assertEqual(self._build_connector_meta(scheduler, output).requests, [])
            process.assert_not_called()

    def _build_connector_meta(self, scheduler, output, **kwargs):
        # Core offers current tables lazily after allocation, including updates
        # made while processing cached/new requests in this scheduler step.
        output.kv_connector_block_state = KVConnectorBlockState(
            req_ids={"r1"},
            resolve_block_ids=lambda req_id: tuple(scheduler._request_trackers[req_id].allocated_block_ids_by_group),
            boundary_state_offloads={},
        )
        return scheduler.build_connector_meta(output, **kwargs)

    def _make_config(self, kv_role="kv_producer", block_size=16, extra_config=None, num_layers=2):
        config = MagicMock()
        config.num_hash_lookahead_tokens = 0
        config.kv_transfer_config.kv_role = kv_role
        config.kv_transfer_config.kv_connector_extra_config = extra_config or {}
        config.kv_transfer_config.get_from_extra_config.return_value = True
        config.parallel_config.data_parallel_rank = 0
        config.parallel_config.data_parallel_index = 0
        config.parallel_config.prefill_context_parallel_size = 1
        config.parallel_config.decode_context_parallel_size = 1
        config.parallel_config.max_dcp_size = 1
        config.parallel_config.tensor_parallel_size = 1
        config.parallel_config.pipeline_parallel_size = 1
        config.parallel_config.rank = 0
        config.parallel_config.world_size = 1
        config.cache_config.block_size = block_size
        config.cache_config.hash_block_size = block_size
        config.cache_config.prefix_match_unit = None
        config.cache_config.prefix_cache_retention_interval = None
        # Concrete model_config values so KVPoolScheduler.__init__ int math
        # (num_kv_head < tp_size, get_num_layers, model name split, ...) works.
        config.model_config.model = "org/llama-7b"
        config.model_config.use_mla = False
        config.model_config.hf_text_config = MagicMock(spec=[])
        config.model_config.get_total_num_kv_heads.return_value = 1
        config.model_config.get_num_layers.return_value = num_layers
        return config

    def _set_running_chunk(self, scheduler):
        request = MagicMock()
        request.num_computed_tokens = 16
        request.num_prompt_tokens = 64
        request.prompt_token_ids = list(range(64))
        request.all_token_ids = list(range(64))
        request.block_hashes = [b"h0", b"h1", b"h2", b"h3"]
        scheduler._unfinished_requests["r1"] = (request, [[0]])
        scheduler._request_trackers["r1"] = RequestTracker(
            req_id="r1",
            token_len=16,
            allocated_block_ids=[0],
            num_saved_tokens=16,
            token_ids=list(range(16)),
            num_prompt_tokens=64,
        )

    @staticmethod
    def _make_offload_scheduler(config):
        spec = FullAttentionSpec(
            block_size=config.cache_config.block_size, num_kv_heads=1, head_size=4, dtype=torch.int8
        )
        group = KVCacheGroupSpec(["model.layers.0.attn"], spec)
        cache_config = KVCacheConfig(num_blocks=4, kv_cache_tensors=[], kv_cache_groups=[group])
        cache_config.kv_transfer_config = SimpleNamespace(
            kv_connector_extra_config={LAYERWISE_REUSE_BACKING_BYTES: 4096}
        )
        return create_kv_pool_scheduler(
            config, use_layerwise=True, kv_cache_config=make_resolved_cache_config(config, cache_config)
        )

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_offload_prefetches_external_hit_bound_and_consumes_once(self, mock_client_cls):
        for backend in ("memcache", "mooncake"):
            with self.subTest(backend=backend):
                config = self._make_config(
                    extra_config={"backend": backend, "layerwise_num_shared_buffers": 1},
                    block_size=1152,
                    num_layers=4,
                )
                scheduler = self._make_offload_scheduler(config)
                req = SimpleNamespace(
                    request_id="r1",
                    num_tokens=14912,
                    prompt_token_ids=range(14912),
                    get_max_cache_hit_length=lambda bound: 14911 if bound is None else min(14911, bound),
                    skip_reading_external_kv=False,
                )
                hit_fn_name = (
                    "_get_layerwise_hit_tokens" if backend == "memcache" else "_get_block_key_layerwise_hit_tokens"
                )
                probe = MagicMock(side_effect=[13824, 13824, 0])
                setattr(scheduler, hit_fn_name, probe)
                case_state = {"attempt": 0, "local": 0}

                def local_lookup(request, bound, *, probe=probe, case_state=case_state):
                    self.assertEqual(probe.call_count, case_state["attempt"] + 1)
                    return None, min(case_state["local"], bound), 0

                core = Scheduler.__new__(Scheduler)
                core.connector = AscendStoreConnector.__new__(AscendStoreConnector)
                core.connector.connector_scheduler = scheduler
                manager = SimpleNamespace(get_computed_blocks=local_lookup, block_pool=None)
                core.kv_cache_manager = manager
                core.connector.bind_kv_cache_manager(manager)
                # Binding the same manager a second time must be a no-op.
                wrapped = manager.get_computed_blocks
                core.connector.bind_kv_cache_manager(manager)
                self.assertIs(manager.get_computed_blocks, wrapped)

                for attempt, (local, expected, delta) in enumerate(
                    [(14848, 13824, 0), (11520, 11520, 2304), (13952, 0, 0)]
                ):
                    case_state["attempt"] = attempt
                    case_state["local"] = local
                    _, hit, _, diverged = core._get_local_prefix_cache_hit(req)
                    self.assertFalse(diverged)
                    self.assertEqual(hit, expected)
                    probe.assert_called_with(req, 13824, 0)
                    self.assertEqual(core.connector.get_num_new_matched_tokens(req, hit), (delta, False))
                    self.assertEqual(probe.call_count, attempt + 1)
                    if expected:
                        self.assertTrue(scheduler.load_specs["r1"].can_load)
                        self.assertEqual(scheduler.load_specs["r1"].kvpool_cached_tokens, 13824)
                    else:
                        self.assertNotIn("r1", scheduler.load_specs)

                req.skip_reading_external_kv = True
                self.assertEqual(core._get_local_prefix_cache_hit(req)[1], 0)
                self.assertEqual(core.connector.get_num_new_matched_tokens(req, 0), (0, False))
                self.assertEqual(probe.call_count, 3)

    def _make_running_chunk_output(self, new_block_ids, num_computed_tokens=16):
        sched_output = MagicMock()
        sched_output.finished_req_ids = set()
        sched_output.preempted_req_ids = set()
        sched_output.scheduled_new_reqs = []
        sched_output.num_scheduled_tokens = {"r1": 16}
        sched_output.scheduled_cached_reqs.req_ids = ["r1"]
        sched_output.scheduled_cached_reqs.new_block_ids = [new_block_ids]
        sched_output.scheduled_cached_reqs.num_computed_tokens = [num_computed_tokens]
        return sched_output

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_running_chunk_passes_computed_tokens_to_tracker(self, mock_client_cls):
        scheduler = KVPoolScheduler(
            self._make_config(), kv_cache_config=make_resolved_cache_config(self._make_config()), use_layerwise=False
        )
        request = MagicMock()
        request.num_computed_tokens = 128
        request.num_prompt_tokens = 256
        request.prompt_token_ids = list(range(256))
        request.all_token_ids = list(range(256))
        request.block_hashes = [b"h"] * 16
        scheduler._unfinished_requests["r1"] = (request, [[] for _ in range(4)])
        request_tracker = RequestTracker(
            req_id="r1",
            token_len=128,
            allocated_block_ids_by_group=[[] for _ in range(4)],
            num_prompt_tokens=256,
            prefill_end_tokens=256,
        )
        request_tracker.update = MagicMock()
        scheduler._request_trackers["r1"] = request_tracker
        new_block_ids = (
            [21, 22, 23, 24, 25, 26, 27, 28],
            [0, 0, 0, 0, 10, 11, 12, 29],
            [0, 0, 0, 0, 14, 15, 16, 30],
            [0, 0, 0, 0, 18, 19, 20, 31],
        )
        scheduler._build_req_meta = MagicMock(return_value=None)

        scheduler._process_running_cached_request(
            new_block_ids,
            "r1",
            0,
            MagicMock(num_computed_tokens=[128]),
            self._make_running_chunk_output(new_block_ids),
            False,
        )

        request_tracker.update.assert_called_once_with(new_block_ids, 128)

    def _new_request_step(self, config):
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)

        # Setup a request via update_state_after_alloc
        request = MagicMock()
        request.request_id = "r1"
        request.prompt_token_ids = list(range(32))
        request.num_tokens = 32
        request.num_computed_tokens = 0
        request.block_hashes = [b"h0", b"h1"]
        request.all_token_ids = list(range(32))
        blocks = MagicMock()
        blocks.get_block_ids.return_value = [[0, 1]]
        scheduler.update_state_after_alloc(request, blocks, 0)

        # Create scheduler output
        new_req_data = MagicMock()
        new_req_data.req_id = "r1"
        new_req_data.num_computed_tokens = 0
        new_req_data.block_ids = [0, 1]
        new_req_data.prompt_token_ids = list(range(32))
        new_req_data.prefill_token_ids = None

        sched_output = MagicMock()
        sched_output.finished_req_ids = set()
        sched_output.preempted_req_ids = set()
        sched_output.scheduled_new_reqs = [new_req_data]
        sched_output.num_scheduled_tokens = {"r1": 32}
        sched_output.scheduled_cached_reqs = MagicMock()
        sched_output.scheduled_cached_reqs.req_ids = []

        return scheduler, request, sched_output

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_build_connector_meta_new_req(self, mock_client_cls):
        scheduler, _, sched_output = self._new_request_step(self._make_config())
        meta = self._build_connector_meta(scheduler, sched_output)
        self.assertTrue(len(meta.requests) >= 1)

    def _make_async_load_output(self):
        # r1 is waiting for an async remote load, so it is not part of this
        # scheduler step and Core exposes no current block table for it.
        sched_output = MagicMock()
        sched_output.finished_req_ids = set()
        sched_output.preempted_req_ids = set()
        sched_output.scheduled_new_reqs = []
        sched_output.num_scheduled_tokens = {}
        sched_output.scheduled_cached_reqs.req_ids = []
        sched_output.scheduled_cached_reqs.new_block_ids = []
        sched_output.kv_connector_block_state = KVConnectorBlockState(
            req_ids=set(),
            resolve_block_ids=lambda req_id: None,
            boundary_state_offloads={},
        )
        return sched_output

    def _make_async_load_scheduler(self, can_load):
        config = self._make_config(kv_role="kv_consumer")
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)
        request = MagicMock()
        request.request_id = "r1"
        request.prompt_token_ids = list(range(32))
        request.num_prompt_tokens = 32
        request.num_computed_tokens = 0
        request.all_token_ids = list(range(32))
        request.block_hashes = [b"h0", b"h1"]
        scheduler._unfinished_requests["r1"] = (request, [[0, 1]])
        scheduler.load_specs["r1"] = LoadSpec(0, 32, can_load=can_load)
        return scheduler

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_async_load_without_loadable_spec_emits_no_save(self, mock_client_cls):
        # MultiConnector forwards external tokens only to the selected loader, so
        # a kv_consumer keeps a retained LoadSpec with can_load=False. That spec
        # must never turn into a save job: #21167 asserts every can_save meta has
        # a current Core block table, which an unscheduled request does not have.
        scheduler = self._make_async_load_scheduler(can_load=False)

        meta = scheduler.build_connector_meta(self._make_async_load_output())

        self.assertFalse(any(req.can_save for req in meta.requests))
        self.assertFalse(any(req.load_spec is not None for req in meta.requests))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_async_load_with_loadable_spec_still_dispatches_load(self, mock_client_cls):
        scheduler = self._make_async_load_scheduler(can_load=True)

        meta = scheduler.build_connector_meta(self._make_async_load_output())

        loads = [req for req in meta.requests if req.load_spec is not None]
        self.assertEqual(len(loads), 1)
        self.assertFalse(any(req.can_save for req in meta.requests))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_build_connector_meta_same_step_preempt_and_resume(self, mock_client_cls):
        config = self._make_config()
        config.use_v2_model_runner = True
        scheduler, request, sched_output = self._new_request_step(config)
        sched_output.preempted_req_ids = {"r1", "old"}
        scheduler._request_trackers["r1"] = MagicMock()
        scheduler._unfinished_requests["old"] = (MagicMock(), [[9]])
        scheduler._async_loading_req_ids.update({"r1", "old"})

        meta = self._build_connector_meta(scheduler, sched_output)
        self.assertTrue(len(meta.requests) >= 1)
        self.assertIs(scheduler._unfinished_requests["r1"][0], request)
        self.assertNotIn("old", scheduler._unfinished_requests)
        self.assertEqual(meta.preempted_req_ids, {"r1", "old"})
        self.assertEqual(meta.loading_req_ids, {"r1"})
        self.assertEqual(scheduler._request_trackers["r1"].allocated_block_ids_by_group, [[0, 1]])

        # A later preemption without another allocation must retire this state.
        sched_output.scheduled_new_reqs = []
        sched_output.num_scheduled_tokens = {}
        sched_output.kv_connector_block_state = None
        scheduler.build_connector_meta(sched_output)
        self.assertNotIn("r1", scheduler._unfinished_requests)
        self.assertNotIn("r1", scheduler._async_loading_req_ids)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_preempted_request_reallocated_for_async_load(self, mock_client_cls):
        scheduler, request, output = self._new_request_step(self._make_config())
        scheduler.load_async = True
        scheduler.load_specs["r1"] = LoadSpec(0, 32, can_load=False)
        blocks = MagicMock()
        blocks.get_block_ids.return_value = [[20, 21]]
        scheduler.update_state_after_alloc(request, blocks, 32)
        request.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        output.preempted_req_ids = {"r1"}
        output.scheduled_new_reqs = []
        output.num_scheduled_tokens = {}

        meta = self._build_connector_meta(scheduler, output)

        self.assertEqual(meta.loading_req_ids, {"r1"})
        self.assertEqual([req.req_id for req in meta.requests], ["r1"])
        self.assertTrue(meta.requests[0].load_spec.can_load)
        self.assertEqual(scheduler._unfinished_requests["r1"], (request, [[20, 21]]))
        self.assertEqual(scheduler._request_trackers["r1"].allocated_block_ids_by_group, [[20, 21]])

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_new_request_uses_full_mrv2_reprefill_range(self, mock_client_cls):
        config = self._make_config()
        config.kv_events_config = MagicMock(enable_kv_cache_events=True)
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)
        request = MagicMock(
            request_id="r1",
            prompt_token_ids=list(range(32)),
            all_token_ids=list(range(48)),
            block_hashes=[b"h0", b"h1", b"h2"],
        )
        scheduler._unfinished_requests["r1"] = (request, [[0, 1, 2]])
        new_request = MagicMock(
            req_id="r1",
            num_computed_tokens=0,
            block_ids=[0, 1, 2],
            prompt_token_ids=list(range(32)),
            prefill_token_ids=list(range(48)),
        )
        output = MagicMock(num_scheduled_tokens={"r1": 48})

        scheduler._process_new_request(new_request, output, force_skip_save=False)

        tracker = scheduler._request_trackers["r1"]
        self.assertEqual(tracker.prefill_end_tokens, 48)
        self.assertEqual(tracker.token_ids, list(range(48)))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_new_request_propagates_session_id_to_tracker(self, mock_client_cls):
        config = self._make_config()
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)
        request = MagicMock(
            request_id="turn-2",
            session_id="conversation-A",
            prompt_token_ids=list(range(32)),
            all_token_ids=list(range(32)),
            block_hashes=[b"h0", b"h1"],
        )
        scheduler._unfinished_requests["turn-2"] = (request, [[0, 1]])
        # scheduled_new_reqs carries NewRequestData, which has no session_id.
        request_fields = dict(
            req_id="turn-2",
            prompt_token_ids=list(range(32)),
            mm_features=[],
            sampling_params=None,
            pooling_params=None,
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=list(range(32)),
        )
        if vllm_version_is("0.36.0"):
            new_request = NewRequestData(**request_fields, block_ids=([0, 1],))
        else:
            new_request = NewRequestData(**request_fields, packed_block_ids=(array("i", [0, 1]),))
        output = MagicMock(num_scheduled_tokens={"turn-2": 32})

        scheduler._process_new_request(new_request, output, force_skip_save=False)

        self.assertEqual(scheduler._request_trackers["turn-2"].session_id, "conversation-A")

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_async_load_propagates_session_id_to_tracker(self, mock_client_cls):
        config = self._make_config()
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)
        request = MagicMock(
            request_id="turn-2",
            session_id="conversation-A",
            prompt_token_ids=list(range(32)),
            block_hashes=[b"h0", b"h1"],
        )
        scheduler.load_specs["turn-2"] = LoadSpec(0, 16, can_load=True)

        req_meta = scheduler._process_async_load_request("turn-2", request, [[0, 1]])

        self.assertEqual(req_meta.session_id, "conversation-A")
        self.assertEqual(scheduler._request_trackers["turn-2"].session_id, "conversation-A")

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_boundary_state_offload_keeps_session_affinity(self, mock_client_cls):
        config = self._make_config()
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)
        scheduler.can_put = True
        scheduler.cache_coordinator = SimpleNamespace(mamba_group_ids={1})
        request = MagicMock(request_id="turn-2", session_id="conversation-A", block_hashes=[b"h0"])
        scheduler._unfinished_requests["turn-2"] = (request, [[1]])
        scheduler._request_trackers["turn-2"] = RequestTracker(
            req_id="turn-2",
            token_len=16,
            allocated_block_ids_by_group=[[1]],
            prefill_end_tokens=32,
        )
        meta = AscendConnectorMetadata(preempted_req_ids=set())

        scheduler._handle_boundary_state_offloads({"turn-2": [(1, 1, 16)]}, meta)

        self.assertEqual([req.session_id for req in meta.requests], ["conversation-A"])

    def test_finished_partial_tail_keeps_session_affinity(self):
        scheduler = KVPoolScheduler.__new__(KVPoolScheduler)
        scheduler.can_put = True
        scheduler.grouped_block_size = [16, 16]
        scheduler.cacheable_group_ids = []
        scheduler.cache_coordinator = SimpleNamespace(
            mamba_group_ids={1},
            eagle_proof_margin_by_group={},
            lcm_block_size=16,
            num_hash_lookahead_tokens=0,
            hash_block_size=16,
            use_eagle=False,
        )
        scheduler._in_flight_save_blocks = InFlightSaveBlockTracker(expected_worker_count=1)
        scheduler._block_pool = SimpleNamespace(blocks=[MagicMock() for _ in range(4)], touch=MagicMock())
        scheduler._finished_partial_tail_metas = {}
        scheduler._request_trackers = {}
        scheduler._request_trackers["turn-2"] = RequestTracker(
            req_id="turn-2",
            token_len=32,
            allocated_block_ids_by_group=[[1], [2]],
            prefill_end_tokens=32,
        )
        request = MagicMock(
            request_id="turn-2",
            session_id="conversation-A",
            num_prompt_tokens=32,
            num_computed_tokens=32,
            block_hashes=[b"h0", b"h1"],
        )

        scheduler.register_finished_partial_tail(request, ([1], [2]), [(1, 2, 16)])

        self.assertEqual(scheduler._finished_partial_tail_metas["turn-2"].session_id, "conversation-A")

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_consumer_decode_boundary_backfills_missing_prefix(self, mock_client_cls):
        config = self._make_config(
            kv_role="kv_consumer",
            extra_config={"save_decode_cache": True},
        )
        config.kv_events_config = MagicMock(enable_kv_cache_events=True)
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)
        request = MagicMock(
            num_computed_tokens=47,
            num_prompt_tokens=35,
            prompt_token_ids=list(range(35)),
            all_token_ids=list(range(48)),
            block_hashes=[b"h0", b"h1", b"h2"],
        )
        scheduler._unfinished_requests["r1"] = (request, [[0, 1, 2]])
        scheduler._request_trackers["r1"] = RequestTracker(
            req_id="r1",
            token_len=47,
            allocated_block_ids=[0, 1, 2],
            num_saved_tokens=0,
            token_ids=list(range(47)),
            num_prompt_tokens=35,
            prefill_end_tokens=35,
        )
        output = self._make_running_chunk_output([], num_computed_tokens=47)
        output.num_scheduled_tokens = {"r1": 1}

        meta = self._build_connector_meta(scheduler, output)

        self.assertEqual(len(meta.requests), 1)
        req_meta = meta.requests[0]
        self.assertTrue(req_meta.can_save)
        self.assertEqual((req_meta.save_start_token, req_meta.save_end_token), (0, 48))
        self.assertEqual(req_meta.token_ids, list(range(48)))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_pd_consumer_skips_published_prompt_and_saves_completed_tail(self, mock_client_cls):
        config = self._make_config(kv_role="kv_consumer", extra_config={"save_decode_cache": True})
        scheduler = KVPoolScheduler(config, False, make_resolved_cache_config(config))
        request = MagicMock(
            request_id="r1",
            prompt_token_ids=list(range(35)),
            block_hashes=[b"h0", b"h1"],
            all_token_ids=list(range(36)),
        )
        scheduler._unfinished_requests["r1"] = (request, [[1, 2, 3]])
        new = MagicMock(
            req_id="r1",
            prompt_token_ids=request.prompt_token_ids,
            prefill_token_ids=None,
            num_computed_tokens=34,
            block_ids=[1, 2, 3],
        )
        output = self._make_running_chunk_output([])
        output.scheduled_cached_reqs.req_ids = []
        output.scheduled_new_reqs = [new]
        output.num_scheduled_tokens = {"r1": 1}

        meta = self._build_connector_meta(scheduler, output, writeback_starts={"r1": 34})
        self.assertFalse(meta.requests)
        self.assertEqual(scheduler._request_trackers["r1"].num_saved_tokens, 32)

        output = self._make_running_chunk_output([], num_computed_tokens=35)
        output.num_scheduled_tokens = {"r1": 1}
        request.num_computed_tokens = 35
        self.assertFalse(self._build_connector_meta(scheduler, output).requests)

        request.num_computed_tokens = 47
        request.all_token_ids = list(range(48))
        request.block_hashes.append(b"h2")
        output = self._make_running_chunk_output([], num_computed_tokens=47)
        output.num_scheduled_tokens = {"r1": 1}
        meta = self._build_connector_meta(scheduler, output)
        self.assertEqual(len(meta.requests), 1)
        self.assertEqual((meta.requests[0].save_start_token, meta.requests[0].save_end_token), (32, 48))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_layerwise_consumer_skips_pd_prefill_until_decode(self, mock_client_cls):
        config = self._make_config(
            kv_role="kv_consumer",
            extra_config={"backend": "memcache", "save_decode_cache": True},
        )
        scheduler = create_kv_pool_scheduler(
            config, use_layerwise=True, kv_cache_config=make_resolved_cache_config(config)
        )
        request = MagicMock(
            num_computed_tokens=16,
            num_prompt_tokens=32,
            prompt_token_ids=list(range(32)),
            all_token_ids=list(range(48)),
            block_hashes=[b"h0", b"h1", b"h2"],
        )
        scheduler._unfinished_requests["r1"] = (request, [[0, 1, 2]])
        scheduler._request_trackers["r1"] = RequestTracker(
            req_id="r1",
            token_len=16,
            allocated_block_ids=[0, 1, 2],
            num_saved_tokens=0,
            num_prompt_tokens=32,
            prefill_end_tokens=32,
        )

        # The received Prefill KV is not scheduled for a Pool write.
        prefill_output = self._make_running_chunk_output([], num_computed_tokens=16)
        prefill_output.num_scheduled_tokens = {"r1": 16}
        assert self._build_connector_meta(scheduler, prefill_output).requests == []
        assert scheduler._request_trackers["r1"].num_saved_tokens == 0

        # The first complete Decode block schedules both the new block and
        # any missing Prefill ancestors for worker-side existence checks.
        request.num_computed_tokens = 47
        decode_output = self._make_running_chunk_output([], num_computed_tokens=47)
        decode_output.num_scheduled_tokens = {"r1": 1}
        metadata = self._build_connector_meta(scheduler, decode_output)
        assert len(metadata.requests) == 1
        assert metadata.requests[0].can_save
        assert (metadata.requests[0].save_start_token, metadata.requests[0].save_end_token) == (0, 48)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_consumer_does_not_save_unaccepted_speculative_tokens(self, mock_client_cls):
        scheduler = KVPoolScheduler(
            self._make_config(kv_role="kv_consumer", extra_config={"save_decode_cache": True}),
            kv_cache_config=make_resolved_cache_config(
                self._make_config(kv_role="kv_consumer", extra_config={"save_decode_cache": True})
            ),
            use_layerwise=False,
        )
        request = MagicMock(
            num_computed_tokens=47,
            num_prompt_tokens=32,
            prompt_token_ids=list(range(32)),
            all_token_ids=list(range(47)),
            block_hashes=[b"h0", b"h1", b"h2"],
        )
        scheduler._unfinished_requests["r1"] = (request, [[0, 1, 2]])
        scheduler._request_trackers["r1"] = RequestTracker(
            req_id="r1",
            token_len=47,
            allocated_block_ids=[0, 1, 2],
            num_saved_tokens=0,
            num_prompt_tokens=32,
            prefill_end_tokens=32,
            token_ids=list(range(47)),
        )
        output = self._make_running_chunk_output([], num_computed_tokens=47)
        output.num_scheduled_tokens = {"r1": 4}

        meta = self._build_connector_meta(scheduler, output)

        self.assertEqual(len(meta.requests), 1)
        self.assertEqual(meta.requests[0].save_end_token, 32)
        self.assertEqual(meta.requests[0].target_token_len, 47)
        self.assertEqual(scheduler._request_trackers["r1"].token_len, 47)
        self.assertEqual(meta.requests[0].token_ids, list(range(32)))

        # A committed token fills the next block on a later step; drafts still
        # must not advance the save target beyond the known request history.
        request.all_token_ids = list(range(48))
        meta = self._build_connector_meta(scheduler, output)
        self.assertEqual(len(meta.requests), 1)
        self.assertEqual(meta.requests[0].save_end_token, 48)
        self.assertEqual(meta.requests[0].target_token_len, 48)
        self.assertEqual(meta.requests[0].token_ids, list(range(32, 48)))

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_running_chunk_reloads_prefix_with_layer_reuse(self, mock_client_cls):
        for backend in ("memcache", "mooncake"):
            with self.subTest(backend=backend):
                config = self._make_config(
                    extra_config={
                        "backend": backend,
                        "layerwise_num_shared_buffers": 1,
                    },
                    num_layers=4,
                )
                scheduler = self._make_offload_scheduler(config)
                self._set_running_chunk(scheduler)
                request, _ = scheduler._unfinished_requests["r1"]
                # Verifier rows past the known input must not extend the saved checkpoint.
                request.all_token_ids = range(32)
                output = self._make_running_chunk_output([])
                output.num_scheduled_tokens["r1"] = 19

                meta = self._build_connector_meta(scheduler, output)

                self.assertTrue(scheduler.layerwise_offload)
                self.assertEqual(len(meta.requests), 1)
                self.assertEqual(meta.requests[0].target_token_len, 32)
                self.assertEqual(meta.snapshot_batch_id is not None, backend == "mooncake")
                load_spec = meta.requests[0].load_spec
                self.assertIsNotNone(load_spec)
                self.assertEqual(load_spec.vllm_cached_tokens, 16)
                self.assertEqual(load_spec.kvpool_cached_tokens, 16)
                self.assertTrue(load_spec.can_load)
                self.assertTrue(load_spec.layerwise_previous_step)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_running_prefill_preserves_partial_block_with_layer_reuse(self, mock_client_cls):
        config = self._make_config(
            extra_config={
                "backend": "memcache",
                "layerwise_num_shared_buffers": 1,
            },
            num_layers=4,
        )
        scheduler = self._make_offload_scheduler(config)
        request = MagicMock()
        request.num_computed_tokens = 32
        request.num_prompt_tokens = 48
        request.prompt_token_ids = list(range(48))
        request.all_token_ids = request.prompt_token_ids
        request.block_hashes = [b"h0", b"h1"]
        scheduler._unfinished_requests["r1"] = (request, [[0, 1, 2]])
        scheduler._request_trackers["r1"] = RequestTracker(
            req_id="r1",
            token_len=32,
            allocated_block_ids=[0, 1, 2],
            num_saved_tokens=32,
            token_ids=list(range(32)),
            num_prompt_tokens=48,
        )
        sched_output = self._make_running_chunk_output([])
        sched_output.num_scheduled_tokens = {"r1": 1}

        meta = self._build_connector_meta(scheduler, sched_output)

        self.assertEqual(len(meta.requests), 1)
        request_meta = meta.requests[0]
        self.assertTrue(request_meta.can_save)
        self.assertEqual(request_meta.save_start_token, 32)
        self.assertEqual(request_meta.save_end_token, 32)
        self.assertEqual(request_meta.target_token_len, 33)
        self.assertIsNotNone(request_meta.load_spec)
        self.assertEqual(request_meta.load_spec.kvpool_cached_tokens, 32)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_running_chunk_keeps_prefix_in_hbm_without_layer_reuse(self, mock_client_cls):
        config = self._make_config(
            extra_config={
                "backend": "memcache",
                "layerwise_num_shared_buffers": 4,
            },
            num_layers=4,
        )
        scheduler = create_kv_pool_scheduler(
            config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=True
        )
        self._set_running_chunk(scheduler)

        meta = self._build_connector_meta(scheduler, self._make_running_chunk_output([1]))

        self.assertFalse(scheduler.layerwise_offload)
        self.assertEqual(len(meta.requests), 1)
        self.assertIsNone(meta.requests[0].load_spec)
        self.assertEqual(meta.requests[0].computed_prefix_tokens, 16)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_build_connector_meta_finished_req(self, mock_client_cls):
        cases: tuple[tuple[set[str], set[str], str], ...] = (
            # (finished_req_ids, preempted_req_ids, description)
            ({"r1"}, set(), "finished_req"),
            (set(), {"r1"}, "preempted_req"),
        )
        for finished_req_ids, preempted_req_ids, desc in cases:
            with self.subTest(case=desc):
                config = self._make_config()
                scheduler = KVPoolScheduler(
                    config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False
                )

                from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import RequestTracker

                scheduler._request_trackers["r1"] = RequestTracker(
                    req_id="r1",
                    token_len=32,
                    allocated_block_ids=[0, 1],
                )
                scheduler._unfinished_requests["r1"] = (MagicMock(), [0, 1])

                sched_output = MagicMock()
                sched_output.finished_req_ids = finished_req_ids
                sched_output.preempted_req_ids = preempted_req_ids
                sched_output.scheduled_new_reqs = []
                sched_output.num_scheduled_tokens = {}
                sched_output.scheduled_cached_reqs = MagicMock()
                sched_output.scheduled_cached_reqs.req_ids = []

                _meta = self._build_connector_meta(scheduler, sched_output)
                self.assertNotIn("r1", scheduler._request_trackers)


@pytest.mark.parametrize(
    ("unfinished_ids", "new_ids", "cached_ids", "expected_ids"),
    [
        (["b", "new", "cached", "both", "a"], [], [], ["b", "new", "cached", "both", "a"]),
        (["b", "new", "cached", "both", "a"], ["new", "new", "both"], ["cached", "cached", "both"], ["b", "a"]),
        (["b", "new", "cached", "both", "a"], ["a"], [], ["b", "new", "cached", "both"]),
        (["b", "new", "cached", "both", "a"], [], ["b"], ["new", "cached", "both", "a"]),
        ([], ["new", "new"], ["cached", "new"], []),
    ],
)
def test_connector_metadata_preserves_unscheduled_request_order(unfinished_ids, new_ids, cached_ids, expected_ids):
    scheduler = KVPoolScheduler.__new__(KVPoolScheduler)
    scheduler.enable_partial_hash_hits = False
    scheduler.use_layerwise = False
    scheduler.num_mamba_speculative_blocks_by_group = {}
    scheduler._finished_partial_tail_metas = {}
    scheduler.kv_role = "kv_both"
    scheduler.can_put = False
    scheduler._request_trackers = {}
    scheduler._unfinished_requests = {req_id: (SimpleNamespace(request_id=req_id), []) for req_id in unfinished_ids}
    scheduler._preempted_req_ids = set()
    scheduler._newly_allocated_req_ids = set()
    scheduler._async_loading_req_ids = set()
    scheduler._process_new_request = MagicMock(return_value=None)
    scheduler._process_async_load_request = MagicMock(
        side_effect=lambda req_id, *_: SimpleNamespace(req_id=req_id, can_save=False)
    )
    scheduler.retain_blocks_for_save = MagicMock()
    output = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[SimpleNamespace(req_id=req_id) for req_id in new_ids],
        scheduled_cached_reqs=SimpleNamespace(req_ids=cached_ids),
    )

    metadata = scheduler.build_connector_meta(output)

    assert [request.req_id for request in metadata.requests] == expected_ids
    assert [call.args[0] for call in scheduler._process_async_load_request.call_args_list] == expected_ids
    assert list(scheduler._unfinished_requests) == unfinished_ids


@pytest.mark.parametrize("cleared_by", ["already-empty", "finished", "preempted", "scheduled-new"])
def test_connector_metadata_without_pending_requests_does_not_scan_cached_ids(cleared_by):
    class UnusedCachedIds(list[str]):
        def __iter__(self):
            raise AssertionError("No cached-ID scan is needed without unfinished requests")

    scheduler = KVPoolScheduler.__new__(KVPoolScheduler)
    scheduler.enable_partial_hash_hits = False
    scheduler.use_layerwise = False
    scheduler.num_mamba_speculative_blocks_by_group = {}
    scheduler._finished_partial_tail_metas = {}
    scheduler.kv_role = "kv_both"
    scheduler.can_put = False
    scheduler.load_specs = {}
    scheduler._request_trackers = {}
    scheduler._unfinished_requests = {} if cleared_by == "already-empty" else {"retired": (None, [])}
    scheduler._preempted_req_ids = set()
    scheduler._newly_allocated_req_ids = set()
    scheduler._async_loading_req_ids = set()
    scheduler._process_new_request = MagicMock(return_value=None)
    scheduler._process_async_load_request = MagicMock()
    output = SimpleNamespace(
        finished_req_ids={"retired"} if cleared_by == "finished" else set(),
        preempted_req_ids={"retired"} if cleared_by == "preempted" else set(),
        scheduled_new_reqs=[SimpleNamespace(req_id="retired")] if cleared_by == "scheduled-new" else [],
        scheduled_cached_reqs=SimpleNamespace(req_ids=UnusedCachedIds(f"cached-{index}" for index in range(512))),
    )

    metadata = scheduler.build_connector_meta(output)

    assert metadata.requests == []
    assert scheduler._unfinished_requests == ({"retired": (None, [])} if cleared_by == "scheduled-new" else {})
    scheduler._process_async_load_request.assert_not_called()
    assert metadata.preempted_req_ids == output.preempted_req_ids


def test_connector_metadata_filter_has_linear_key_lookup_work():
    operations = {"eq": 0, "hash": 0}

    class CountedRequestId(str):
        def __eq__(self, other: object) -> bool:
            operations["eq"] += 1
            return str.__eq__(self, other)

        def __hash__(self) -> int:
            operations["hash"] += 1
            return str.__hash__(self)

    count = 128
    request_ids = [CountedRequestId(f"request-{index}") for index in range(count)]
    # Equal, distinct strings avoid identity shortcuts during membership checks.
    cached_ids = [CountedRequestId(f"request-{index}") for index in range(count)]
    pending_ids = ["pending-b", "pending-a"]
    scheduler = KVPoolScheduler.__new__(KVPoolScheduler)
    scheduler.enable_partial_hash_hits = False
    scheduler.use_layerwise = False
    scheduler.num_mamba_speculative_blocks_by_group = {}
    scheduler._finished_partial_tail_metas = {}
    scheduler.kv_role = "kv_both"
    scheduler.can_put = False
    scheduler._request_trackers = {}
    scheduler._unfinished_requests = {req_id: (None, []) for req_id in request_ids + pending_ids}
    scheduler._preempted_req_ids = set()
    scheduler._newly_allocated_req_ids = set()
    scheduler._async_loading_req_ids = set()
    scheduler._process_async_load_request = MagicMock(
        side_effect=lambda req_id, *_: SimpleNamespace(req_id=req_id, can_save=False)
    )
    scheduler.retain_blocks_for_save = MagicMock()
    output = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=cached_ids),
    )
    operations["eq"] = operations["hash"] = 0

    metadata = scheduler.build_connector_meta(output)
    lookup_work = sum(operations.values())

    assert [request.req_id for request in metadata.requests] == pending_ids
    assert [call.args[0] for call in scheduler._process_async_load_request.call_args_list] == pending_ids
    # Allow incidental linear bookkeeping without relying on a container type
    # or wall-clock threshold. Repeated prefix scans exceed this generous bound.
    assert lookup_work <= 16 * (count + len(pending_ids))


class TestLookupKeyClient(unittest.TestCase):
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.make_zmq_socket")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.zmq.Context")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.MsgpackEncoder")
    def test_lookup(self, mock_encoder_cls, mock_context_cls, mock_make_socket):
        config = MagicMock()
        config.parallel_config.data_parallel_rank = 0
        config.parallel_config.data_parallel_index = 0
        config.kv_transfer_config.kv_connector_extra_config = {}

        mock_socket = MagicMock()
        mock_make_socket.return_value = mock_socket
        mock_socket.recv_multipart.return_value = MsgpackEncoder().encode((32, ()))
        mock_encoder_cls.return_value.encode.side_effect = [[b"hashes"], [b"groups"]]

        client = LookupKeyClient(config)
        self.assertEqual(client.lookup(64, [b"\\xaa\\xbb"], hbm_hit_tokens=16), StoreLookupResult(32))
        mock_socket.send_multipart.assert_called_once()
        frames = mock_socket.send_multipart.call_args.args[0]
        self.assertEqual(frames[0], b"lookup")
        self.assertEqual(int.from_bytes(frames[1], "big"), 64)
        self.assertEqual(int.from_bytes(frames[3], "big"), 16)
        client.close()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.make_zmq_socket")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.zmq.Context")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.MsgpackEncoder")
    def test_lookup_zmq_error_returns_zero_and_closes_client(
        self, mock_encoder_cls, mock_context_cls, mock_make_socket
    ):
        config = MagicMock()
        config.parallel_config.data_parallel_rank = 0
        config.parallel_config.data_parallel_index = 0
        config.kv_transfer_config.kv_connector_extra_config = {}

        mock_socket = MagicMock()
        mock_make_socket.return_value = mock_socket
        mock_socket.recv_multipart.side_effect = ZMQError("timeout")
        mock_encoder_cls.return_value.encode.side_effect = [[b"hashes"], [b"groups"]]

        client = LookupKeyClient(config)
        self.assertEqual(client.lookup(64, [b"\\xaa\\xbb"], hbm_hit_tokens=16), StoreLookupResult(0))
        self.assertTrue(client.closed)
        mock_socket.close.assert_called_once_with(linger=0)
        client.ctx.term.assert_called_once_with()
        self.assertEqual(client.lookup(64, []), StoreLookupResult(0))
        mock_socket.send_multipart.assert_called_once()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.make_zmq_socket")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.zmq.Context")
    def test_socket_sets_receive_timeout(self, mock_context_cls, mock_make_socket):
        config = MagicMock()
        config.parallel_config.data_parallel_rank = 0
        config.parallel_config.data_parallel_index = 0
        config.kv_transfer_config.kv_connector_extra_config = {}

        mock_socket = MagicMock()
        mock_make_socket.return_value = mock_socket

        LookupKeyClient(config)
        mock_socket.setsockopt.assert_called_once_with(RCVTIMEO, 1000)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_lookup_failure_rebuilds_client(self, mock_client_cls):
        config = _make_rpc_config()
        scheduler = KVPoolScheduler(config, False, make_resolved_cache_config(config))
        request = MagicMock(
            prompt_token_ids=list(range(64)),
            num_tokens=64,
            request_id="r1",
            block_hashes=[b"h"] * 4,
        )

        first_client = MagicMock()
        first_client.closed = True
        first_client.lookup.return_value = StoreLookupResult(0)
        second_client = MagicMock()
        second_client.closed = False
        second_client.lookup.return_value = StoreLookupResult(32)
        mock_client_cls.side_effect = [first_client, second_client]

        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (0, False))
        self.assertIs(scheduler.client, first_client)
        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (32, False))
        self.assertIs(scheduler.client, second_client)
        self.assertEqual(mock_client_cls.call_count, 2)

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.make_zmq_socket")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.zmq.Context")
    def test_close_is_idempotent_and_terminates_context(self, mock_context_cls, mock_make_socket):
        config = MagicMock()
        config.parallel_config.data_parallel_rank = 0
        config.parallel_config.data_parallel_index = 0
        config.kv_transfer_config.kv_connector_extra_config = {}

        mock_socket = MagicMock()
        mock_make_socket.return_value = mock_socket

        client = LookupKeyClient(config)
        client.close()
        client.close()
        self.assertTrue(client.closed)
        mock_socket.close.assert_called_once_with(linger=0)
        client.ctx.term.assert_called_once_with()

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.make_zmq_socket")
    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.zmq")
    def test_reset_ack(self, mock_zmq, mock_make_socket):
        cases = (
            # (recv_reply, expected_result, description)
            (b"\x01", True, "ack"),
            (b"\x00", False, "nack"),
        )
        for recv_reply, expected_result, desc in cases:
            with self.subTest(case=desc):
                config = MagicMock()
                config.parallel_config.data_parallel_rank = 0
                config.kv_transfer_config.kv_connector_extra_config = {}
                mock_socket = MagicMock()
                mock_make_socket.return_value = mock_socket
                mock_socket.recv.return_value = recv_reply

                client = LookupKeyClient(config)
                self.assertEqual(client.reset(), expected_result)
                if desc == "ack":
                    mock_socket.send.assert_called_once_with(b"reset")


class TestKVPoolSchedulerResetStore(unittest.TestCase):
    def _scheduler(self):
        scheduler = KVPoolScheduler.__new__(KVPoolScheduler)
        scheduler.backend_name = "mooncake"
        scheduler.use_layerwise = False
        scheduler.vllm_config = MagicMock()
        scheduler.client = MagicMock()
        scheduler.client.reset.return_value = True
        scheduler._in_flight_save_blocks = InFlightSaveBlockTracker(1)
        scheduler._async_loading_req_ids = set()
        scheduler._block_pool = None
        return scheduler

    def _bind_pool(self, scheduler, used: int):
        pool = MagicMock()
        pool.num_gpu_blocks = used + 10
        pool.get_num_free_blocks.return_value = 10
        scheduler._block_pool = pool

    def test_reset_store_acks(self):
        scheduler = self._scheduler()
        self.assertTrue(scheduler.reset_store())
        scheduler.client.reset.assert_called_once_with()

    def test_reset_store_nack(self):
        scheduler = self._scheduler()
        scheduler.client.reset.return_value = False
        self.assertFalse(scheduler.reset_store())

    def test_reset_store_rpc_error(self):
        scheduler = self._scheduler()
        scheduler.client.reset.side_effect = RuntimeError("zmq")
        self.assertFalse(scheduler.reset_store())

    def test_reset_store_rejects_inflight_sends(self):
        scheduler = self._scheduler()
        tracker = scheduler._in_flight_save_blocks
        event_id = uuid4().int
        tracker.sending_events = {event_id: 0}
        tracker.sending_blocks = {event_id: [10, 11]}
        self.assertFalse(scheduler.reset_store())
        scheduler.client.reset.assert_not_called()
        self.assertEqual(tracker.sending_events, {event_id: 0})
        self.assertEqual(tracker.sending_blocks, {event_id: [10, 11]})

    def test_reset_store_rejects_loading_while_blocks_held(self):
        scheduler = self._scheduler()
        scheduler._async_loading_req_ids = {"req"}
        self._bind_pool(scheduler, used=21)
        self.assertFalse(scheduler.reset_store())
        scheduler.client.reset.assert_not_called()
        self.assertEqual(scheduler._async_loading_req_ids, {"req"})

    def test_reset_store_clears_stale_ids_when_blocks_free(self):
        scheduler = self._scheduler()
        scheduler._async_loading_req_ids = {"loading"}
        self._bind_pool(scheduler, used=1)
        self.assertTrue(scheduler.reset_store())
        scheduler.client.reset.assert_called_once_with()
        self.assertEqual(scheduler._async_loading_req_ids, set())

    def test_reset_store_rejects_loading_without_block_pool(self):
        scheduler = self._scheduler()
        scheduler._async_loading_req_ids = {"req"}
        self.assertIsNone(scheduler._block_pool)
        self.assertFalse(scheduler.reset_store())
        scheduler.client.reset.assert_not_called()


class TestKVPoolSchedulerFloorGranularity(unittest.TestCase):
    """Test _floor_to_cache_transfer_granularity."""

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_floor(self, mock_client_cls):
        scheduler = KVPoolScheduler(
            make_config(), kv_cache_config=make_resolved_cache_config(make_config()), use_layerwise=False
        )
        scheduler.cache_transfer_granularity = 16
        self.assertEqual(scheduler._floor_to_cache_transfer_granularity(33), 32)
        self.assertEqual(scheduler._floor_to_cache_transfer_granularity(16), 16)
        self.assertEqual(scheduler._floor_to_cache_transfer_granularity(15), 0)


class TestKVPoolSchedulerUpdateFinished(unittest.TestCase):
    """Test receive completion cleanup through the connector output."""

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def _make_scheduler(self, mock_client_cls):
        return KVPoolScheduler(
            make_config(), kv_cache_config=make_resolved_cache_config(make_config()), use_layerwise=False
        )

    def test_update_finished(self):
        cases = [
            ({"r1", "r2"}, {"r1"}, {"r2"}),
            ({"r1"}, None, {"r1"}),
        ]
        for initial, finished, expected in cases:
            with self.subTest(finished=finished):
                scheduler = self._make_scheduler()
                scheduler._async_loading_req_ids = initial
                scheduler.update_connector_output(KVConnectorOutput(finished_recving=finished))
                self.assertEqual(scheduler._async_loading_req_ids, expected)


@pytest.mark.parametrize(
    ("hisparse", "finished", "should_recompute"),
    [(True, False, True), (False, False, True), (True, True, False)],
    ids=["hisparse-recompute", "ordinary-store", "late-abort"],
)
def test_failed_hisparse_import_skips_repeated_get(hisparse, finished, should_recompute):
    backend = "memcache" if hisparse else "yuanrong"
    config = make_config(kv_role="kv_both", extra_config={"backend": backend, "load_async": True})
    cache = make_resolved_cache_config(config)
    if hisparse:
        cache.hisparse_host_num_blocks = 8
    scheduler = KVPoolScheduler(config, use_layerwise=False, kv_cache_config=cache)
    scheduler.client = MagicMock(closed=False)
    scheduler.client.lookup.return_value = StoreLookupResult(256)
    request = SimpleNamespace(
        request_id="req",
        num_tokens=512,
        prompt_token_ids=list(range(512)),
        block_hashes=[b"key"] * 32,
        is_finished=MagicMock(return_value=False),
    )
    assert scheduler.get_num_new_matched_tokens(request, 0) == (256, True)
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([1],)
    scheduler.update_state_after_alloc(request, blocks, 256)
    if finished:
        request.is_finished.return_value = True
        scheduler.request_finished_all_groups(request, ([1],))

    scheduler.update_connector_output(KVConnectorOutput(finished_recving={"req"}, failed_recving={"req"}))
    assert not scheduler._async_loading_req_ids
    if should_recompute:
        for _ in range(3):
            assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
        scheduler.client.lookup.assert_called_once()
        assert request.request_id not in scheduler.load_specs
        peer_request = SimpleNamespace(**vars(request))
        peer_request.request_id = "peer"
        assert scheduler.get_num_new_matched_tokens(peer_request, 0) == (256, True)
        scheduler.request_finished_all_groups(request, ([1],))
    assert not scheduler._failed_external_load_req_ids
    # The failure record is scoped to that request's lifetime.
    assert scheduler.get_num_new_matched_tokens(request, 0) == (256, True)


def test_failed_single_group_load_skips_repeated_get():
    """The ordinary store fails a one-group load through the per-block channel.
    A key stays visible to lookup while its GET fails, and Core reschedules the
    request with zero computed tokens right after: the same hit must not be
    offered again, or the request reloads and fails every step."""
    config = make_config()
    config.kv_transfer_config.kv_connector_extra_config["load_async"] = True
    scheduler = KVPoolScheduler(config, use_layerwise=False, kv_cache_config=make_resolved_cache_config(config))
    scheduler.client = MagicMock(closed=False)
    scheduler.client.lookup.return_value = StoreLookupResult(256)
    request = SimpleNamespace(
        request_id="req",
        num_tokens=512,
        prompt_token_ids=list(range(512)),
        block_hashes=[b"key"] * 32,
        is_finished=MagicMock(return_value=False),
    )
    assert scheduler.get_num_new_matched_tokens(request, 0) == (256, True)
    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([1, 2, 3, 4],)
    scheduler.update_state_after_alloc(request, blocks, 256)

    # A block of another request fails first: this request keeps its hit.
    scheduler.update_connector_output(KVConnectorOutput(invalid_block_ids={99}))
    assert scheduler.get_num_new_matched_tokens(request, 0) == (256, True)
    assert scheduler.get_num_new_matched_tokens(request, 0) == (256, True)

    # The load of this request's block 3 fails and the receive completes.
    scheduler.update_connector_output(KVConnectorOutput(finished_recving={"req"}, invalid_block_ids={3}))
    assert not scheduler._async_loading_req_ids
    assert scheduler._failed_external_load_req_ids == {"req"}
    lookups = scheduler.client.lookup.call_count
    for _ in range(3):
        assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert scheduler.client.lookup.call_count == lookups

    # Another request with the same prompt is still served from the store.
    peer_request = SimpleNamespace(**vars(request))
    peer_request.request_id = "peer"
    assert scheduler.get_num_new_matched_tokens(peer_request, 0) == (256, True)

    # The record dies with the request.
    scheduler.request_finished_all_groups(request, ([1, 2, 3, 4],))
    assert not scheduler._failed_external_load_req_ids
    assert scheduler.get_num_new_matched_tokens(request, 0) == (256, True)


def _make_async_scheduler(layout: str, *, block_size: int = 16, hit: int = 256, load_async: bool = True):
    config = make_config(kv_role="kv_both", extra_config={"load_async": load_async}, block_size=block_size)
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    attention = lambda: FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32)
    if layout == "single":
        groups = [KVCacheGroupSpec(["layer.0"], attention())]
    elif layout == "two_attention":
        groups = [KVCacheGroupSpec(["layer.0"], attention()), KVCacheGroupSpec(["layer.1"], attention())]
    elif layout == "attention_mamba":
        groups = [
            KVCacheGroupSpec(["layer.0"], attention()),
            KVCacheGroupSpec(
                ["layer.1"],
                LegacyMambaSpec(
                    shapes=((4,),),
                    dtypes=(torch.float32,),
                    block_size=block_size,
                    mamba_cache_mode="align",
                ),
            ),
        ]
    else:
        raise AssertionError(layout)
    plan = KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)
    scheduler = KVPoolScheduler(
        config,
        use_layerwise=False,
        kv_cache_config=make_resolved_cache_config(config, plan),
    )
    scheduler.client = MagicMock(closed=False)
    scheduler.client.lookup.return_value = StoreLookupResult(hit_length=hit)
    return scheduler


def _make_async_request(request_id: str, *, num_tokens: int = 128, num_hashes: int = 16):
    return SimpleNamespace(
        request_id=request_id,
        num_tokens=num_tokens,
        prompt_token_ids=list(range(num_tokens)),
        block_hashes=[b"h"] * num_hashes,
        is_finished=MagicMock(return_value=False),
    )


def _scheduler_output(*, finished=(), preempted=()):
    return SimpleNamespace(
        finished_req_ids=set(finished),
        preempted_req_ids=set(preempted),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        kv_connector_block_state=None,
    )


def _blocks(*groups: list[int]) -> MagicMock:
    blocks = MagicMock()
    blocks.get_block_ids.return_value = tuple(groups)
    return blocks


@pytest.mark.parametrize("layout", ["two_attention", "attention_mamba"])
def test_multi_group_failed_recving_blocks_only_failed_request(layout):
    scheduler = _make_async_scheduler(layout)
    request = _make_async_request("req")
    peer = _make_async_request("peer")
    assert scheduler.get_num_new_matched_tokens(request, 0) == (256, True)
    scheduler.update_state_after_alloc(request, _blocks([1, 2, 3, 4], [5, 6, 7, 8]), 256)
    assert scheduler.get_num_new_matched_tokens(peer, 0) == (256, True)
    scheduler.update_state_after_alloc(peer, _blocks([9, 10, 11, 12], [13, 14, 15, 16]), 256)
    assert scheduler._async_load_destination_blocks == {}

    scheduler.update_connector_output(KVConnectorOutput(failed_recving={"req"}, finished_recving={"req"}))
    assert scheduler._failed_external_load_req_ids == {"req"}
    assert "req" not in scheduler._async_loading_req_ids
    assert "peer" in scheduler._async_loading_req_ids

    lookups = scheduler.client.lookup.call_count
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert scheduler.client.lookup.call_count == lookups
    scheduler.update_connector_output(KVConnectorOutput(finished_recving={"peer"}))
    assert scheduler._failed_external_load_req_ids == {"req"}

    fresh = _make_async_request("fresh")
    assert scheduler.get_num_new_matched_tokens(fresh, 0) == (256, True)
    scheduler.request_finished_all_groups(request, ([1, 2, 3, 4], [5, 6, 7, 8]))
    assert scheduler._failed_external_load_req_ids == set()
    assert scheduler.get_num_new_matched_tokens(request, 0) == (256, True)


def test_failed_recving_without_finished_keeps_marker_until_request_end():
    scheduler = _make_async_scheduler("two_attention")
    request = _make_async_request("req")
    assert scheduler.get_num_new_matched_tokens(request, 0) == (256, True)
    scheduler.update_state_after_alloc(request, _blocks([1, 2, 3, 4], [5, 6, 7, 8]), 256)

    scheduler.update_connector_output(KVConnectorOutput(failed_recving={"req"}))
    assert scheduler._failed_external_load_req_ids == {"req"}
    assert "req" in scheduler._async_loading_req_ids
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    scheduler.update_connector_output(KVConnectorOutput(finished_recving={"req"}))
    assert scheduler._failed_external_load_req_ids == {"req"}
    assert not scheduler._async_loading_req_ids
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)

    scheduler.request_finished(request, [1, 2, 3, 4])
    assert not scheduler._failed_external_load_req_ids
    assert scheduler.get_num_new_matched_tokens(request, 0) == (256, True)


def test_single_group_destination_range_and_null_sentinel():
    scheduler = _make_async_scheduler("single", hit=80)
    request = _make_async_request("req")
    assert scheduler.get_num_new_matched_tokens(request, 32) == (48, True)
    # Local prefix blocks 10, 11; destination slice index 2..4 is [0, 12, 13];
    # blocks 14 and 15 are beyond the external hit.
    scheduler.update_state_after_alloc(request, _blocks([10, 11, 0, 12, 13, 14, 15]), 48)
    assert scheduler._async_load_destination_blocks["req"] == {12, 13}

    for invalid in ({NULL_BLOCK_ID}, {10, 11, 14, 15, 99}):
        scheduler.update_connector_output(KVConnectorOutput(invalid_block_ids=invalid))
        assert not scheduler._failed_external_load_req_ids

    scheduler.update_connector_output(
        KVConnectorOutput(finished_recving={"req"}, invalid_block_ids={NULL_BLOCK_ID, 13})
    )
    assert scheduler._failed_external_load_req_ids == {"req"}
    assert scheduler._async_load_destination_blocks == {}
    lookups = scheduler.client.lookup.call_count
    assert scheduler.get_num_new_matched_tokens(request, 32) == (0, False)
    assert scheduler.client.lookup.call_count == lookups
    scheduler.request_finished(request, [10, 11, 0, 12, 13, 14, 15])
    assert scheduler.get_num_new_matched_tokens(request, 32) == (48, True)


@pytest.mark.parametrize(
    ("computed,hit,expected,excluded"),
    [
        (32, 79, {12, 13, 14}, {11, 15}),
        (33, 81, {12, 13, 14, 15}, {11, 16}),
    ],
)
def test_single_group_partial_and_full_hit_minus_one_boundaries(computed, hit, expected, excluded):
    scheduler = _make_async_scheduler("single", hit=hit)
    request = _make_async_request("req")
    assert scheduler.get_num_new_matched_tokens(request, computed) == (hit - computed, True)
    scheduler.update_state_after_alloc(request, _blocks([10, 11, 12, 13, 14, 15, 16]), hit - computed)
    assert scheduler._async_load_destination_blocks["req"] == expected
    scheduler.update_connector_output(KVConnectorOutput(invalid_block_ids=excluded))
    assert not scheduler._failed_external_load_req_ids
    scheduler.update_connector_output(KVConnectorOutput(invalid_block_ids={max(expected)}))
    assert scheduler._failed_external_load_req_ids == {"req"}


def test_shared_local_prefix_does_not_mark_healthy_peer():
    scheduler = _make_async_scheduler("single", hit=80)
    request = _make_async_request("req")
    peer = _make_async_request("peer")
    for item, blocks in ((request, [9, 30, 31, 32, 33]), (peer, [9, 40, 41, 42, 43])):
        assert scheduler.get_num_new_matched_tokens(item, 32) == (48, True)
        scheduler.update_state_after_alloc(item, _blocks(blocks), 48)
    assert scheduler._async_load_destination_blocks == {"req": {31, 32, 33}, "peer": {41, 42, 43}}

    scheduler.update_connector_output(KVConnectorOutput(invalid_block_ids={9, 33}))
    assert scheduler._failed_external_load_req_ids == {"req"}
    assert "peer" in scheduler._async_load_destination_blocks
    scheduler.update_connector_output(KVConnectorOutput(finished_recving={"peer"}))
    assert scheduler._failed_external_load_req_ids == {"req"}
    assert scheduler.get_num_new_matched_tokens(peer, 32) == (48, True)


def test_zero_external_allocation_and_sync_load_have_no_destination_record():
    scheduler = _make_async_scheduler("single", hit=32)
    request = _make_async_request("req")
    assert scheduler.get_num_new_matched_tokens(request, 32) == (0, False)
    scheduler.update_state_after_alloc(request, _blocks([1, 2, 3, 4]), 0)
    scheduler.update_connector_output(KVConnectorOutput(invalid_block_ids={1, 2, 3, 4}))
    assert scheduler._async_load_destination_blocks == {}
    assert not scheduler._failed_external_load_req_ids

    sync = _make_async_scheduler("single", hit=80, load_async=False)
    sync_request = _make_async_request("sync")
    assert sync.get_num_new_matched_tokens(sync_request, 32) == (48, False)
    sync.update_state_after_alloc(sync_request, _blocks([10, 11, 12, 13, 14, 15]), 48)
    sync.update_connector_output(KVConnectorOutput(invalid_block_ids={12, 13}))
    assert sync._async_load_destination_blocks == {}
    assert not sync._failed_external_load_req_ids


@pytest.mark.parametrize("termination", ["build", "request_finished", "request_finished_all_groups"])
def test_failure_marker_cleanup_all_termination_paths(termination):
    scheduler = _make_async_scheduler("single", hit=80)
    request = _make_async_request("req")
    assert scheduler.get_num_new_matched_tokens(request, 32) == (48, True)
    scheduler.update_state_after_alloc(request, _blocks([10, 11, 12, 13, 14, 15]), 48)
    scheduler.update_connector_output(KVConnectorOutput(invalid_block_ids={14}))
    assert scheduler._failed_external_load_req_ids == {"req"}
    assert scheduler._async_load_destination_blocks["req"] == {12, 13, 14}

    if termination == "build":
        scheduler.build_connector_meta(_scheduler_output(finished={"req"}))
    elif termination == "request_finished":
        scheduler.request_finished(request, [10, 11, 12, 13, 14, 15])
    else:
        scheduler.request_finished_all_groups(request, ([10, 11, 12, 13, 14, 15],))
    assert not scheduler._failed_external_load_req_ids
    assert scheduler._async_load_destination_blocks == {}
    assert scheduler.get_num_new_matched_tokens(request, 32) == (48, True)


def test_preemption_keeps_marker_and_discards_old_destination():
    scheduler = _make_async_scheduler("single", hit=80)
    request = _make_async_request("req")
    assert scheduler.get_num_new_matched_tokens(request, 32) == (48, True)
    scheduler.update_state_after_alloc(request, _blocks([10, 11, 12, 13, 14, 15]), 48)
    scheduler.build_connector_meta(_scheduler_output())
    scheduler.update_connector_output(KVConnectorOutput(invalid_block_ids={14}))
    assert scheduler._failed_external_load_req_ids == {"req"}
    assert scheduler._async_load_destination_blocks["req"] == {12, 13, 14}

    scheduler.build_connector_meta(_scheduler_output(preempted={"req"}))
    assert scheduler._failed_external_load_req_ids == {"req"}
    assert scheduler._async_load_destination_blocks == {}
    assert scheduler.get_num_new_matched_tokens(request, 32) == (0, False)
    scheduler.request_finished(request, [10, 11, 12, 13, 14, 15])
    assert scheduler.get_num_new_matched_tokens(request, 32) == (48, True)


def test_same_step_preempt_readmit_preserves_new_destination():
    scheduler = _make_async_scheduler("single", hit=80)
    request = _make_async_request("req")
    assert scheduler.get_num_new_matched_tokens(request, 32) == (48, True)
    scheduler.update_state_after_alloc(request, _blocks([10, 11, 12, 13, 14, 15]), 48)
    assert scheduler._async_load_destination_blocks["req"] == {12, 13, 14}
    assert scheduler.get_num_new_matched_tokens(request, 32) == (48, True)
    scheduler.update_state_after_alloc(request, _blocks([20, 21, 22, 23, 24, 25]), 48)
    assert scheduler._async_load_destination_blocks["req"] == {22, 23, 24}

    scheduler.build_connector_meta(_scheduler_output(preempted={"req"}))
    assert scheduler._async_load_destination_blocks["req"] == {22, 23, 24}
    scheduler.update_connector_output(KVConnectorOutput(invalid_block_ids={14}))
    assert not scheduler._failed_external_load_req_ids
    scheduler.update_connector_output(KVConnectorOutput(invalid_block_ids={24}))
    assert scheduler._failed_external_load_req_ids == {"req"}


def test_abort_late_failure_does_not_resurrect_marker():
    scheduler = _make_async_scheduler("single", hit=80)
    request = _make_async_request("req")
    assert scheduler.get_num_new_matched_tokens(request, 32) == (48, True)
    scheduler.update_state_after_alloc(request, _blocks([10, 11, 12, 13, 14, 15]), 48)
    scheduler.build_connector_meta(_scheduler_output(finished={"req"}))
    assert not scheduler._failed_external_load_req_ids
    assert scheduler._async_load_destination_blocks == {}

    scheduler.update_connector_output(
        KVConnectorOutput(failed_recving={"req"}, finished_recving={"req"}, invalid_block_ids={14})
    )
    assert not scheduler._failed_external_load_req_ids
    assert scheduler._async_load_destination_blocks == {}
    healthy = _make_async_request("healthy")
    assert scheduler.get_num_new_matched_tokens(healthy, 32) == (48, True)
    scheduler.update_state_after_alloc(healthy, _blocks([30, 31, 32, 33, 34, 35]), 48)
    scheduler.update_connector_output(KVConnectorOutput(finished_recving={"healthy"}))
    assert not scheduler._failed_external_load_req_ids


def test_tp_aggregation_failure_marks_only_active_request():
    scheduler = _make_async_scheduler("two_attention")
    request = _make_async_request("req")
    peer = _make_async_request("peer")
    for item, blocks in ((request, ([1, 2, 3, 4], [5, 6, 7, 8])), (peer, ([9, 10, 11, 12], [13, 14, 15, 16]))):
        assert scheduler.get_num_new_matched_tokens(item, 0) == (256, True)
        scheduler.update_state_after_alloc(item, _blocks(*blocks), 256)
    aggregator = KVOutputAggregator(expected_finished_count=2)
    outputs = [
        SimpleNamespace(kv_connector_output=KVConnectorOutput(failed_recving={"req"}, finished_recving={"req"})),
        SimpleNamespace(kv_connector_output=KVConnectorOutput(finished_recving={"req"})),
    ]
    completed = aggregator.aggregate(outputs).kv_connector_output
    scheduler.update_connector_output(completed)
    assert scheduler._failed_external_load_req_ids == {"req"}
    assert "peer" in scheduler._async_loading_req_ids


def test_reset_store_clears_failed_marker_after_preconditions_hold():
    scheduler = _make_async_scheduler("single", hit=80)
    request = _make_async_request("req")
    assert scheduler.get_num_new_matched_tokens(request, 32) == (48, True)
    scheduler.update_state_after_alloc(request, _blocks([10, 11, 12, 13, 14, 15]), 48)
    scheduler.update_connector_output(KVConnectorOutput(finished_recving={"req"}, invalid_block_ids={14}))
    assert scheduler._failed_external_load_req_ids == {"req"}
    scheduler.client.reset = MagicMock(return_value=True)
    assert scheduler.reset_store()
    assert not scheduler._failed_external_load_req_ids
    assert scheduler._async_load_destination_blocks == {}


@patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
def test_abort_after_deferred_load_is_released_before_worker_dispatch(_):
    config = make_config(kv_role="kv_both", extra_config={"load_async": True})
    store = KVPoolScheduler(config, use_layerwise=False, kv_cache_config=make_resolved_cache_config(config))
    request = MagicMock(request_id="req", status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    request.is_finished.side_effect = lambda: RequestStatus.is_finished(request.status)
    store.load_specs["req"] = LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=16, can_load=False)

    core = Scheduler.__new__(Scheduler)
    core.connector = store
    core.requests = {"req": request}
    core.deferred_loads = {"req": (2, 16, 0, 0)}
    core.processed_step_seq = 2
    core.connector_prefix_cache_stats = None
    core.kv_cache_manager = MagicMock()
    core.kv_cache_manager.get_blocks.return_value.get_block_ids.return_value = ([1],)
    core.defer_block_free = False
    core.waiting = core.kv_holding_waiting = core.async_kv_waiting = MagicMock()
    core.deferred_waiting = set()
    core.finished_recving_kv_req_ids = set()
    core.failed_recving_kv_req_ids = set()
    core._aborted_kv_loads = set()
    core._kv_transfer_req_ids = set()
    core.aux_output_connector = core.ec_connector = None
    core._inflight_prefills = set()
    core._unreserve_parked = core._set_kv_fetch_stage = MagicMock()
    core._connector_finished = lambda req: store.request_finished_all_groups(req, ([1],))
    core.encoder_cache_manager = MagicMock()
    core._pending_encoder_input_ids = {}
    core.finished_req_ids = set()
    core.finished_req_ids_dict = None
    core.get_request_counts = lambda: (0, 0)

    core._drain_deferred_loads()
    assert not core.deferred_loads
    assert store.load_specs["req"].can_load
    core.finish_requests("req", RequestStatus.FINISHED_ABORTED)
    assert "req" in core.requests
    core.kv_cache_manager.free.assert_not_called()
    output = SimpleNamespace(
        finished_req_ids=core.finished_req_ids,
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
    )
    meta = store.build_connector_meta(output)
    core.finished_req_ids.clear()
    assert not meta.requests
    assert meta.cancelled_load_req_ids == {"req"}
    assert not store.load_specs
    assert core.has_finished_requests()

    worker = KVPoolWorker.__new__(KVPoolWorker)
    worker.kv_recv_thread = MagicMock(spec=KVCacheStoreRecvingThread)
    worker.kv_recv_thread.get_and_clear_receive_results.return_value = (set(), set())
    worker.kv_send_thread = None
    worker.load_async = True
    worker.use_layerwise = False
    worker.tp_rank = 0
    worker._failed_requests = set()
    worker._invalid_block_ids_lock = Lock()
    aggregator = KVOutputAggregator(expected_finished_count=2)
    for rank in range(2):
        worker.start_load_kv(meta)
        _, finished = worker.get_finished(set(), meta)
        worker_output = KVConnectorOutput(finished_recving=finished, failed_recving=worker.get_failed_requests())
        completed = aggregator.aggregate([SimpleNamespace(kv_connector_output=worker_output)]).kv_connector_output
        core._update_from_kv_xfer_finished(completed)
        if rank == 0:
            assert "req" in core.requests
            core.kv_cache_manager.free.assert_not_called()

    worker.kv_recv_thread.add_request.assert_not_called()
    assert completed.finished_recving == completed.failed_recving == {"req"}
    core.kv_cache_manager.free.assert_called_once_with(request)
    assert not core._aborted_kv_loads
    assert not core.has_finished_requests()
    assert "req" not in core.requests
    next_meta = store.build_connector_meta(output)
    assert not next_meta.loading_req_ids
    assert not next_meta.cancelled_load_req_ids


class TestKVPoolSchedulerUpdateConnectorOutput(unittest.TestCase):
    """Test update_connector_output."""

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def _make_scheduler(self, mock_client_cls, pcp_size=1):
        config = make_config()
        config.parallel_config.prefill_context_parallel_size = pcp_size
        config.parallel_config.world_size = 2 * pcp_size
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)
        scheduler.bind_gpu_block_pool(MagicMock())
        return scheduler

    def test_completed_event_frees_blocks(self):
        for pcp_size in (1, 2, 4):
            with self.subTest(pcp_size=pcp_size):
                scheduler = self._make_scheduler(pcp_size=pcp_size)
                tracker = scheduler._in_flight_save_blocks
                event_id = uuid4().int
                tracker.sending_events = {event_id: 0}
                tracker.sending_blocks = {event_id: [10, 20]}
                output = KVConnectorOutput(kv_connector_worker_meta=AscendStoreKVConnectorWorkerMetadata({event_id: 1}))
                for _ in range(2 * pcp_size - 1):
                    scheduler.update_connector_output(output)
                    scheduler._block_pool.free_blocks.assert_not_called()
                    self.assertIn(event_id, tracker.sending_blocks)
                scheduler.update_connector_output(output)
                scheduler._block_pool.free_blocks.assert_called_once()
                self.assertNotIn(event_id, tracker.sending_blocks)

    def test_sync_swa_blocks_uses_current_request_table(self):
        scheduler = self._make_scheduler()
        scheduler.swa_group_ids = {0}
        scheduler._kv_cache_manager = MagicMock()
        scheduler._kv_cache_manager.get_block_ids.return_value = ([0, 2, 3],)
        tracker = RequestTracker("r1", token_len=48, allocated_block_ids_by_group=[[1, 2, 3]])

        scheduler._sync_swa_block_ids(tracker)

        self.assertEqual(tracker.allocated_block_ids_by_group, [[0, 2, 3]])
        scheduler._kv_cache_manager.get_block_ids.assert_called_once_with("r1")

    def test_store_job_pins_mamba_blocks_without_hybrid_lookup(self):
        scheduler = self._make_scheduler()
        scheduler.use_hybrid = False
        scheduler.enable_partial_hash_hits = False
        scheduler.num_mamba_speculative_blocks_by_group = {0: 1}
        scheduler._block_pool.blocks = [MagicMock() for _ in range(4)]
        req_meta = ReqMeta(
            "r1", block_ids_by_group=[[0, 1, 2, 3]], can_save=True, boundary_puts=[BoundaryPut(0, 2, 16)]
        )

        scheduler.retain_blocks_for_save(req_meta)

        scheduler._block_pool.touch.assert_called_once_with(scheduler._block_pool.blocks[2:3])

    def test_store_job_pins_mamba_blocks_until_all_workers_finish(self):
        scheduler = self._make_scheduler()
        scheduler.use_hybrid = True
        scheduler.num_mamba_speculative_blocks_by_group = {0: 1}
        scheduler._block_pool.blocks = [MagicMock() for _ in range(4)]
        req_meta = ReqMeta(
            "r1",
            token_len_chunk=16,
            block_ids_by_group=[[0, 1, 2, 3]],
            block_hashes=[b"h0"],
            can_save=True,
            boundary_puts=[BoundaryPut(0, 2, 16)],
        )

        scheduler.retain_blocks_for_save(req_meta)

        event_id = req_meta.event_id
        assert event_id is not None
        self.assertGreaterEqual(event_id, 0)
        self.assertLess(event_id, 1 << 128)
        # Neither the null block nor speculative scratch may be pinned.
        pinned_blocks = scheduler._block_pool.blocks[2:3]
        scheduler._block_pool.touch.assert_called_once_with(pinned_blocks)
        self.assertEqual(scheduler._in_flight_save_blocks.sending_blocks, {event_id: [2]})
        self.assertTrue(scheduler.has_pending_push_work())

        output = KVConnectorOutput(kv_connector_worker_meta=AscendStoreKVConnectorWorkerMetadata({event_id: 1}))
        scheduler.update_connector_output(output)
        scheduler._block_pool.free_blocks.assert_not_called()
        self.assertTrue(scheduler.has_pending_push_work())
        scheduler.update_connector_output(output)
        self.assertFalse(scheduler.has_pending_push_work())
        scheduler._block_pool.free_blocks.assert_called_once_with(list(reversed(pinned_blocks)))

    def test_pending_block_frees_require_saves_to_hold_all_references(self):
        scheduler = self._make_scheduler()
        connector = object.__new__(AscendStoreConnector)
        connector.connector_scheduler = scheduler
        pool = BlockPool(num_gpu_blocks=2, enable_caching=False, hash_block_size=16)
        scheduler.bind_gpu_block_pool(pool)
        blocks = pool.get_new_blocks(1)
        block_id = blocks[0].block_id
        events = {}
        for req_id in ("r1", "r2"):
            meta = ReqMeta(
                req_id, block_ids_by_group=[[block_id]], can_save=True, boundary_puts=[BoundaryPut(0, block_id, 16)]
            )
            scheduler.retain_blocks_for_save(meta)
            assert meta.event_id is not None
            events[meta.event_id] = 1

        # A running request still holds the block, so waiting cannot help.
        self.assertTrue(connector.has_pending_push_work())
        self.assertFalse(connector.has_pending_block_frees())
        pool.free_blocks(blocks)
        self.assertTrue(connector.has_pending_block_frees())

        output = KVConnectorOutput(kv_connector_worker_meta=AscendStoreKVConnectorWorkerMetadata(events))
        scheduler.update_connector_output(output)
        self.assertEqual(pool.get_num_free_blocks(), 0)
        self.assertTrue(connector.has_pending_block_frees())
        scheduler.update_connector_output(output)
        self.assertEqual(pool.get_num_free_blocks(), 1)
        self.assertFalse(connector.has_pending_block_frees())
        self.assertFalse(connector.has_pending_push_work())

    def test_colliding_save_event_ids_are_retried(self):
        scheduler = self._make_scheduler()
        scheduler.use_hybrid = True
        scheduler.num_speculative_blocks_by_group = {0: 1}
        scheduler._block_pool.blocks = [MagicMock() for _ in range(5)]
        first = ReqMeta("r1", block_ids_by_group=[[1, 2]], can_save=True, boundary_puts=[BoundaryPut(0, 1, 16)])
        second = ReqMeta("r1", block_ids_by_group=[[3, 4]], can_save=True, boundary_puts=[BoundaryPut(0, 3, 32)])
        first_uuid = UUID("ffffffff-5566-4788-99aa-bbccddeeff01")
        second_uuid = UUID("ffffffff-5566-4788-99aa-bbccddeeff02")
        with patch(
            "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.in_flight_save_blocks.uuid.uuid4",
            side_effect=[first_uuid, first_uuid, first_uuid, second_uuid],
        ):
            scheduler.retain_blocks_for_save(first)
            scheduler.retain_blocks_for_save(second)

        first_event_id = first_uuid.int
        second_event_id = second_uuid.int
        self.assertEqual(first.event_id, first_event_id)
        self.assertEqual(second.event_id, second_event_id)
        worker_meta = AscendStoreKVConnectorWorkerMetadata({second_event_id: 1})
        scheduler.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=worker_meta.aggregate(worker_meta))
        )

        scheduler._block_pool.free_blocks.assert_called_once_with([scheduler._block_pool.blocks[3]])
        self.assertEqual(scheduler._in_flight_save_blocks.sending_blocks, {first_event_id: [1]})
        self.assertTrue(scheduler.has_pending_push_work())

    def test_invalid_event_id(self):
        scheduler = self._make_scheduler()
        scheduler._in_flight_save_blocks.sending_events = {}
        scheduler._in_flight_save_blocks.sending_blocks = {}

        meta = AscendStoreKVConnectorWorkerMetadata({uuid4().int: 1})
        output = MagicMock()
        output.kv_connector_worker_meta = meta
        scheduler.update_connector_output(output)
        # No crash, no free
        scheduler._block_pool.free_blocks.assert_not_called()

    def test_non_ascend_meta_ignored(self):
        scheduler = self._make_scheduler()
        output = MagicMock()
        output.kv_connector_worker_meta = MagicMock()  # Not AscendStoreKVConnectorWorkerMetadata
        scheduler.update_connector_output(output)
        scheduler._block_pool.free_blocks.assert_not_called()

    def test_finished_request_keeps_receive_registration_until_completion(self):
        scheduler = self._make_scheduler()
        scheduler._block_pool = None
        scheduler._async_loading_req_ids = {"r1", "other"}
        request = SimpleNamespace(request_id="r1")
        self.assertEqual(scheduler.request_finished(request, [1]), (False, None))
        output = SimpleNamespace(
            finished_req_ids={"r1"},
            preempted_req_ids=set(),
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        )

        metadata = scheduler.build_connector_meta(output)
        self.assertEqual(metadata.loading_req_ids, {"r1", "other"})
        self.assertFalse(metadata.cancelled_load_req_ids)
        scheduler.update_connector_output(KVConnectorOutput(finished_recving={"r1"}))
        output.finished_req_ids.clear()
        self.assertEqual(scheduler.build_connector_meta(output).loading_req_ids, {"other"})

    def test_receive_completion_cleans_only_reported_registrations(self):
        for completed in (None, set(), {"r1"}, {"r1", "r2"}):
            with self.subTest(completed=completed):
                scheduler = self._make_scheduler()
                scheduler._block_pool = None
                scheduler._async_loading_req_ids = {"r1", "r2"}
                scheduler.update_connector_output(KVConnectorOutput(finished_recving=completed))
                self.assertEqual(scheduler._async_loading_req_ids, {"r1", "r2"} - (completed or set()))

    def test_preempted_request_still_clears_receive_registration(self):
        scheduler = self._make_scheduler()
        scheduler._async_loading_req_ids = {"r1", "other"}
        output = SimpleNamespace(
            finished_req_ids=set(),
            preempted_req_ids={"r1"},
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
        )
        self.assertEqual(scheduler.build_connector_meta(output).loading_req_ids, {"other"})

    def test_receive_completion_preserves_pending_send_events(self):
        scheduler = self._make_scheduler()
        scheduler._async_loading_req_ids = {"r1"}
        tracker = scheduler._in_flight_save_blocks
        event_id = uuid4().int
        tracker.sending_events = {event_id: 1}
        tracker.sending_blocks = {event_id: [1, 2, 3]}
        scheduler.update_connector_output(KVConnectorOutput(finished_recving={"r1"}))
        self.assertFalse(scheduler._async_loading_req_ids)
        self.assertEqual(tracker.sending_events, {event_id: 1})
        self.assertEqual(tracker.sending_blocks, {event_id: [1, 2, 3]})
        scheduler._block_pool.free_blocks.assert_not_called()


class TestKVPoolSchedulerRequestFinishedAllGroups(unittest.TestCase):
    """Test request_finished_all_groups."""

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def _make_scheduler(self, mock_client_cls, kv_role="kv_producer"):
        return KVPoolScheduler(
            make_config(kv_role), kv_cache_config=make_resolved_cache_config(make_config(kv_role)), use_layerwise=False
        )

    def test_consumer_no_put(self):
        scheduler = self._make_scheduler(kv_role="kv_consumer")
        request = MagicMock()
        request.request_id = "r1"
        delay, extra = scheduler.request_finished_all_groups(request, ([1, 2],))
        self.assertFalse(delay)

    def test_tracker_branches_do_not_delay(self):
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import RequestTracker

        cases: tuple[tuple[str, RequestTracker | None, list[int]], ...] = (
            # (description, tracker, blocks)
            ("missing tracker", None, [1, 2]),
            (
                "tracker without saved tokens",
                RequestTracker("r1", 32, allocated_block_ids=[0, 1], num_saved_tokens=0),
                [1, 2],
            ),
            (
                "saved tokens free immediately",
                RequestTracker("r1", 32, allocated_block_ids=[0, 1], num_saved_tokens=32),
                [1, 2],
            ),
            (
                "saved tokens with empty blocks",
                RequestTracker("r1", 32, allocated_block_ids=[0, 1], num_saved_tokens=32),
                [],
            ),
        )
        for desc, tracker, blocks in cases:
            with self.subTest(case=desc):
                scheduler = self._make_scheduler()
                if tracker is not None:
                    scheduler._request_trackers["r1"] = tracker
                request = MagicMock(request_id="r1" if tracker is not None else "r_nonexist")
                delay, _ = scheduler.request_finished_all_groups(request, (blocks,))
                self.assertFalse(delay)


class TestKVPoolSchedulerMambaGroups(unittest.TestCase):
    """Test Mamba group discovery."""

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def test_no_config(self, mock_client_cls):
        config = MagicMock()
        config.kv_transfer_config.kv_role = "kv_producer"
        config.kv_transfer_config.kv_connector_extra_config = {}
        config.kv_transfer_config.get_from_extra_config.return_value = True
        config.parallel_config.data_parallel_rank = 0
        config.parallel_config.data_parallel_index = 0
        config.parallel_config.prefill_context_parallel_size = 1
        config.parallel_config.decode_context_parallel_size = 1
        config.parallel_config.max_dcp_size = 1
        config.parallel_config.tensor_parallel_size = 1
        config.parallel_config.pipeline_parallel_size = 1
        config.parallel_config.rank = 0
        config.parallel_config.world_size = 1
        config.cache_config.block_size = 16
        config.cache_config.hash_block_size = 16
        config.cache_config.prefix_match_unit = None
        # Concrete model_config values so KVPoolScheduler.__init__ int math
        # (num_kv_head < tp_size, get_num_layers, model name split, ...) works.
        config.model_config.model = "org/llama-7b"
        config.model_config.use_mla = False
        config.model_config.hf_text_config = MagicMock(spec=[])
        config.model_config.get_total_num_kv_heads.return_value = 1
        config.model_config.get_num_layers.return_value = 2
        scheduler = KVPoolScheduler(config, kv_cache_config=make_resolved_cache_config(config), use_layerwise=False)
        self.assertEqual(scheduler._infer_mamba_groups(), {})
        self.assertEqual(scheduler.num_mamba_speculative_blocks_by_group, {})


class TestKVPoolSchedulerGetLayerwiseHitTokens(unittest.TestCase):
    """Test _get_layerwise_hit_tokens."""

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def _make_scheduler(self, mock_client_cls):
        return create_kv_pool_scheduler(
            make_config(extra_config={"backend": "memcache"}),
            kv_cache_config=make_resolved_cache_config(make_config(extra_config={"backend": "memcache"})),
            use_layerwise=True,
        )

    def test_layerwise_hit_tokens(self):
        cases = [
            (2, [True, True], 32, 0, 32),
            (2, [True, False], 32, 0, 16),
            (1, [False], 16, 0, 0),
            (4, [True, True], 64, 32, 64),
        ]
        for hash_count, hits, token_count, computed_tokens, expected in cases:
            with self.subTest(hits=hits, computed_tokens=computed_tokens):
                scheduler = self._make_scheduler()
                scheduler.store_scheduler.exists.return_value = list(map(int, hits))
                request = MagicMock()
                request.block_hashes = [b"\xaa"] * hash_count
                result = scheduler._get_layerwise_hit_tokens(request, token_count, computed_tokens)
                self.assertEqual(result, expected)


class TestKVPoolSchedulerUpdateStateAfterAllocBranches(unittest.TestCase):
    """Test update_state_after_alloc additional branches."""

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def _make_scheduler(self, mock_client_cls, extra_config=None):
        return KVPoolScheduler(
            make_config(extra_config=extra_config),
            kv_cache_config=make_resolved_cache_config(make_config(extra_config=extra_config)),
            use_layerwise=False,
        )

    def test_async_adds_loading_req(self):
        scheduler = self._make_scheduler(extra_config={"load_async": True})
        scheduler.load_specs["r1"] = LoadSpec(0, 32, can_load=True)

        request = MagicMock()
        request.request_id = "r1"
        blocks = MagicMock()
        blocks.get_block_ids.return_value = [[0, 1]]
        scheduler.update_state_after_alloc(request, blocks, 32)
        self.assertIn("r1", scheduler._async_loading_req_ids)

    def test_zero_external_tokens(self):
        scheduler = self._make_scheduler()
        scheduler.update_state_after_alloc(MagicMock(request_id="missing"), MagicMock(), 0)
        self.assertNotIn("missing", scheduler.load_specs)

        scheduler = create_kv_pool_scheduler(
            make_config(extra_config={"backend": "memcache"}),
            kv_cache_config=make_resolved_cache_config(make_config(extra_config={"backend": "memcache"})),
            use_layerwise=True,
        )
        scheduler._get_layerwise_hit_tokens = MagicMock(return_value=32)
        request = MagicMock(
            request_id="r1",
            prompt_token_ids=list(range(64)),
            num_tokens=64,
            block_hashes=[b"h"] * 4,
        )
        self.assertEqual(scheduler.get_num_new_matched_tokens(request, 32), (0, False))
        load_spec = scheduler.load_specs["r1"]
        self.assertTrue(load_spec.can_load)
        scheduler.update_state_after_alloc(request, MagicMock(), 0)
        self.assertIs(scheduler.load_specs["r1"], load_spec)
        self.assertTrue(load_spec.can_load)


class TestKVPoolSchedulerLayerwiseReachableLookup(unittest.TestCase):
    """_get_layerwise_hit_tokens with the reachability coordinator.

    Mirrors the DSV4 layout: a full-attention group plus a sliding-window
    group whose pooled blocks are stored sparsely (segment tails only).
    """

    def _make_coordinator(self):
        return AscendStoreCoordinator(
            [
                KVCacheGroupSpec(
                    ["layer.0"],
                    FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32),
                ),
                KVCacheGroupSpec(
                    ["layer.1"],
                    SlidingWindowSpec(
                        block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32, sliding_window=16
                    ),
                ),
            ],
            scheduler_block_size=32,
            hash_block_size=16,
            group_block_sizes=[16, 16],
            group_cache_families=["default", "c1"],
        )

    @patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
    def _make_scheduler(self, mock_client_cls, enable_scheduler_lease=False, executor_backend="mp"):
        coordinator = self._make_coordinator()
        # Layout identity is bound during construction, just as in production.
        config = make_config(extra_config={"backend": "memcache"})
        if enable_scheduler_lease:
            config.kv_transfer_config.kv_connector_extra_config["use_scheduler_lookup"] = True
        config.parallel_config.distributed_executor_backend = executor_backend
        config.parallel_config.world_size = 2
        config.scheduler_config.disable_hybrid_kv_cache_manager = False
        memcache = get_backend_class("memcache")
        memcache.create_scheduler_client.return_value.store = object()
        with patch.object(BaseKVPoolScheduler, "_build_cache_coordinator", return_value=coordinator):
            scheduler = create_kv_pool_scheduler(
                config,
                use_layerwise=True,
                kv_cache_config=make_resolved_cache_config(
                    config, SimpleNamespace(kv_cache_groups=coordinator.kv_cache_groups)
                ),
            )
        return scheduler

    def test_scheduler_read_lease_is_disabled_by_default(self):
        scheduler = self._make_scheduler()
        meta = AscendConnectorMetadata(set())
        with (
            patch.object(BaseKVPoolScheduler, "build_connector_meta", return_value=meta),
            patch.object(scheduler, "_prepare_scheduler_read_lease") as prepare_lease,
        ):
            scheduler.build_connector_meta(MagicMock())
        prepare_lease.assert_not_called()

    def test_scheduler_read_lease_propagates_key_build_errors(self):
        scheduler = self._make_scheduler(enable_scheduler_lease=True)
        with (
            patch.object(scheduler, "_scheduler_read_keys", side_effect=ValueError("invalid block metadata")),
            self.assertRaisesRegex(ValueError, "invalid block metadata"),
        ):
            scheduler._prepare_scheduler_read_lease(AscendConnectorMetadata(set()))
        scheduler.store_scheduler.batch_get_key_info.assert_not_called()
        scheduler.store_scheduler.batch_add_lease.assert_not_called()

    def test_scheduler_read_lease_filters_key_info_like_worker(self):
        scheduler = self._make_scheduler(enable_scheduler_lease=True)
        store = scheduler.store_scheduler
        lookup_keys = ["missing", "empty", "negative_size", "zero_gva", "ssd", "resident"]
        largest_non_sentinel_gva = MEMCACHE_SSD_HIT_GVA - 1
        store.batch_get_key_info.return_value = [
            None,
            SimpleNamespace(size=lambda: 0),
            SimpleNamespace(size=lambda: -1),
            SimpleNamespace(size=lambda: 64, gva_list=lambda: [0]),
            SimpleNamespace(size=lambda: 64, gva_list=lambda: [MEMCACHE_SSD_HIT_GVA]),
            SimpleNamespace(size=lambda: 64, gva_list=lambda: [0, MEMCACHE_SSD_HIT_GVA, largest_non_sentinel_gva, 1]),
        ]
        store.batch_add_lease.return_value = [0]
        with patch.object(scheduler, "_scheduler_read_keys", return_value=lookup_keys):
            lease = scheduler._prepare_scheduler_read_lease(AscendConnectorMetadata(set()))
        store.batch_get_key_info.assert_called_once_with(lookup_keys)
        store.batch_add_lease.assert_called_once_with(["resident"], 300_000)
        self.assertEqual(lease.key_gva_map, {"resident": largest_non_sentinel_gva})

    def test_scheduler_read_lease_keeps_public_keys_in_mixed_prefill_steps(self):
        scheduler = self._make_scheduler(enable_scheduler_lease=True)
        scheduler.layerwise_offload = True
        prefix_hash = b"\x01" * 32
        restore_hash = b"\x03" * 32
        meta = AscendConnectorMetadata(set())
        meta.requests = [
            ReqMeta("prefix-hit", token_len_chunk=16, block_hashes=[prefix_hash], load_spec=LoadSpec(0, 16, True)),
            ReqMeta(
                "prefill-restore",
                token_len_chunk=17,
                block_hashes=[restore_hash],
                load_spec=LoadSpec(0, 17, True, layerwise_previous_step=True),
            ),
        ]
        keys = scheduler._scheduler_read_keys(meta)
        (prefix_key,) = scheduler._make_layerwise_hit_check_keys(0, prefix_hash.hex())
        (restore_key,) = scheduler._make_layerwise_hit_check_keys(0, restore_hash.hex())
        self.assertIn(prefix_key, keys)
        self.assertIn(restore_key, keys)

    def test_scheduler_read_lease_deduplicates_keys_and_waits_for_all_ranks(self):
        scheduler = self._make_scheduler(enable_scheduler_lease=True)
        self.assertTrue(scheduler.use_scheduler_lookup)
        block_hashes = [b"\x01" * 32, b"\x02" * 32]
        requests = [
            ReqMeta(req_id=req_id, token_len_chunk=32, block_hashes=block_hashes, load_spec=LoadSpec(0, 32, True))
            for req_id in ("r1", "r2")
        ]
        meta = AscendConnectorMetadata(set())
        meta.requests = requests
        expected_keys = scheduler._scheduler_read_keys(meta)
        self.assertTrue(expected_keys)
        single_request_meta = AscendConnectorMetadata(set())
        single_request_meta.add_request(requests[0])
        self.assertEqual(expected_keys, scheduler._scheduler_read_keys(single_request_meta))
        pinned = SimpleNamespace(size=lambda: 64, gva_list=lambda: [201])
        store = scheduler.store_scheduler
        store.batch_get_key_info.return_value = [pinned] * len(expected_keys)
        store.batch_add_lease.return_value = [0] * len(expected_keys)
        store.batch_remove_lease.return_value = 0
        store.exists.return_value = [1] * len(expected_keys)

        self.assertEqual(scheduler._query_layerwise_block_hits([expected_keys]), [True])

        with patch.object(BaseKVPoolScheduler, "build_connector_meta", return_value=meta):
            self.assertIs(scheduler.build_connector_meta(MagicMock()), meta)
        lease = meta.scheduler_gva_read_lease
        self.assertIsNotNone(lease)
        self.assertEqual(lease.key_gva_map, dict.fromkeys(expected_keys, 201))
        self.assertEqual(
            store.mock_calls,
            [
                call.exists(expected_keys),
                call.batch_get_key_info(expected_keys),
                call.batch_add_lease(expected_keys, 300_000),
            ],
        )
        overlapping_meta = AscendConnectorMetadata(set())
        overlapping_meta.add_request(
            ReqMeta(
                "overlap",
                token_len_chunk=32,
                block_hashes=[block_hashes[0], b"\x03" * 32],
                load_spec=LoadSpec(0, 32, True),
            )
        )
        overlapping_keys = scheduler._scheduler_read_keys(overlapping_meta)
        self.assertTrue(set(overlapping_keys).intersection(expected_keys))
        self.assertTrue(set(overlapping_keys).difference(expected_keys))
        store.batch_add_lease.reset_mock()
        store.batch_get_key_info.reset_mock()
        store.batch_add_lease.return_value = [0] * len(overlapping_keys)
        store.batch_get_key_info.return_value = [pinned] * len(overlapping_keys)
        second = scheduler._prepare_scheduler_read_lease(overlapping_meta)
        self.assertEqual(list(second.key_gva_map), overlapping_keys)
        store.batch_get_key_info.assert_called_once_with(overlapping_keys)
        store.batch_add_lease.assert_called_once_with(overlapping_keys, 300_000)

        completed = KVConnectorOutput(
            kv_connector_worker_meta=AscendStoreKVConnectorWorkerMetadata({lease.event_id: 1})
        )
        scheduler.update_connector_output(completed)
        store.batch_remove_lease.assert_not_called()
        second_done = KVConnectorOutput(
            kv_connector_worker_meta=AscendStoreKVConnectorWorkerMetadata({second.event_id: 2})
        )
        scheduler.update_connector_output(second_done)
        store.batch_remove_lease.assert_called_once_with(overlapping_keys)
        scheduler.update_connector_output(second_done)
        scheduler.update_connector_output(completed)
        self.assertEqual(store.batch_remove_lease.call_args_list, [call(overlapping_keys), call(expected_keys)])

    def test_scheduler_read_lease_does_not_remove_an_unconfirmed_overlapping_pin(self):
        scheduler = self._make_scheduler(enable_scheduler_lease=True)
        store = scheduler.store_scheduler
        store.batch_get_key_info.return_value = [SimpleNamespace(size=lambda: 64, gva_list=lambda: [401])]
        store.batch_add_lease.side_effect = [[0], [], RuntimeError("add failed"), [-1]]
        meta = AscendConnectorMetadata(set())
        with patch.object(scheduler, "_scheduler_read_keys", return_value=["K1"]):
            first = scheduler._prepare_scheduler_read_lease(meta)
            for _ in range(3):
                self.assertIsNone(scheduler._prepare_scheduler_read_lease(meta))
        store.batch_remove_lease.assert_not_called()
        scheduler.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=AscendStoreKVConnectorWorkerMetadata({first.event_id: 2}))
        )
        store.batch_remove_lease.assert_called_once_with(["K1"])

    def test_scheduler_read_lease_ignores_expired_completion_during_reacquire(self):
        scheduler = self._make_scheduler(enable_scheduler_lease=True)
        store = scheduler.store_scheduler
        store.batch_get_key_info.return_value = [SimpleNamespace(size=lambda: 64, gva_list=lambda: [401])]
        store.batch_add_lease.return_value = [0]
        meta = AscendConnectorMetadata(set())
        with (
            patch.object(scheduler, "_scheduler_read_keys", return_value=["K1"]),
            patch.object(time, "monotonic") as clock,
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler.logger.warning"
            ) as warn,
        ):
            clock.return_value = 0
            first = scheduler._prepare_scheduler_read_lease(meta)
            clock.return_value = 299
            second = scheduler._prepare_scheduler_read_lease(meta)
            clock.return_value = 301
            scheduler.update_connector_output(
                KVConnectorOutput(kv_connector_worker_meta=AscendStoreKVConnectorWorkerMetadata({first.event_id: 2}))
            )
            store.batch_remove_lease.assert_not_called()
            warn.assert_called_once()
            self.assertEqual(warn.call_args.args[1:], (first.event_id, 1))
            scheduler.update_connector_output(
                KVConnectorOutput(kv_connector_worker_meta=AscendStoreKVConnectorWorkerMetadata({second.event_id: 2}))
            )
            store.batch_remove_lease.assert_called_once_with(["K1"])

    def test_scheduler_read_lease_warns_once_for_missing_completion(self):
        scheduler = self._make_scheduler(enable_scheduler_lease=True)
        scheduler._scheduler_read_leases[7] = (["K1"], 1, 300)
        meta = AscendConnectorMetadata(set())
        with (
            patch.object(time, "monotonic", return_value=301),
            patch(
                "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.pool_scheduler.logger.warning"
            ) as warn,
        ):
            scheduler._prepare_scheduler_read_lease(meta)
            scheduler.update_connector_output(
                KVConnectorOutput(kv_connector_worker_meta=AscendStoreKVConnectorWorkerMetadata({7: 1}))
            )
            warn.assert_called_once()
            self.assertEqual(warn.call_args.args[1:], (7, 1, 1))
        scheduler.store_scheduler.batch_remove_lease.assert_not_called()

    def test_scheduler_lookup_is_disabled_for_external_launcher(self):
        scheduler = self._make_scheduler(enable_scheduler_lease=True, executor_backend="external_launcher")
        self.assertFalse(scheduler.use_scheduler_lookup)

    def test_scheduler_read_lease_uses_wall_clock_for_expiry_warnings(self):
        scheduler = self._make_scheduler(enable_scheduler_lease=True)
        store = scheduler.store_scheduler
        store.batch_get_key_info.return_value = [SimpleNamespace(size=lambda: 64, gva_list=lambda: [401])]
        store.batch_add_lease.return_value = [0]
        with (
            patch.object(scheduler, "_scheduler_read_keys", return_value=["block"]),
            patch.object(time, "time", return_value=10_000),
        ):
            lease = scheduler._prepare_scheduler_read_lease(AscendConnectorMetadata(set()))
        self.assertEqual(lease.copy_deadline, 10_300)

    def test_scheduler_read_lease_handles_existence_probe_errors(self):
        scheduler = self._make_scheduler(enable_scheduler_lease=True)
        store = scheduler.store_scheduler
        for statuses, expected in ((None, [False, False]), ([1], [False, False]), ([1, -1], [True, False])):
            with self.subTest(statuses=statuses):
                store.exists.return_value = statuses
                self.assertEqual(scheduler._query_layerwise_block_hits([["block0"], ["block1"]]), expected)
        store.batch_is_readable.assert_not_called()
        store.batch_get_key_info.assert_not_called()

    def _stub_pool(self, scheduler, num_blocks: int, pool_layout: dict[int, list[int]]):
        """Mock readability so a block exists iff it is in pool_layout.

        Layerwise hit-check keys use the multi-group format model@group@hash@rank,
        so the stub decodes the group and block index from each key.
        """
        hash_hex_by_idx = {f"{idx:02x}" * 32: idx for idx in range(num_blocks)}

        def is_readable(keys):
            states = []
            for key in keys:
                parts = key.split("@")
                group_id = int(parts[1])
                block_idx = hash_hex_by_idx[parts[2]]
                states.append(int(block_idx in pool_layout.get(group_id, [])))
            return states

        scheduler.store_scheduler.exists.side_effect = is_readable

    @staticmethod
    def _request(num_blocks: int):
        request = MagicMock(skip_reading_external_kv=False)
        request.request_id = "r1"
        request.block_hashes = [bytes([idx]) * 32 for idx in range(num_blocks)]
        return request

    def test_sparse_swa_storage_still_yields_full_hit(self):
        scheduler = self._make_scheduler()
        # 64 tokens = 4 blocks per group. The SWA group only stores the tail
        # of each 32-token segment (block 1 and block 3); the full-attention
        # group stores everything.
        self._stub_pool(scheduler, 4, {0: [0, 1, 2, 3], 1: [1, 3]})

        hit = scheduler._get_layerwise_hit_tokens(self._request(4), 64, 0)

        self.assertEqual(hit, 64)
        queried_keys = scheduler.store_scheduler.exists.call_args_list
        # Only the 4 FA keys + 2 sparsely-stored SWA keys are queried.
        self.assertEqual(sum(len(call.args[0]) for call in queried_keys), 6)

    def test_hit_stops_where_stored_tail_is_missing(self):
        scheduler = self._make_scheduler()
        # SWA group stored block 1 (tail of the first segment) but block 3
        # (tail of the second segment) is missing -> hit cannot extend past
        # the first 32 tokens.
        self._stub_pool(scheduler, 4, {0: [0, 1, 2, 3], 1: [1]})

        hit = scheduler._get_layerwise_hit_tokens(self._request(4), 64, 0)

        self.assertEqual(hit, 32)

    def test_mtp_lookup_checks_the_checkpoint_before_the_final_block(self):
        for offload in (False, True):
            for state_blocks, expected in (([3], 0), ([1, 3], 32)):
                with self.subTest(offload=offload, state_blocks=state_blocks):
                    scheduler = self._make_scheduler()
                    scheduler.layerwise_offload = offload
                    scheduler.use_eagle = True
                    scheduler.lcm_block_size = scheduler.cache_coordinator.lcm_block_size
                    request = self._request(4)
                    request.prompt_token_ids = list(range(64))
                    request.num_tokens = 64
                    self._stub_pool(scheduler, 4, {0: [0, 1, 2, 3], 1: state_blocks})

                    self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (expected, False))
                    if expected:
                        load = scheduler.load_specs[request.request_id]
                        self.assertEqual(load.kvpool_cached_tokens, expected)
                        self.assertEqual(load.pool_hit_tokens, expected)
                    else:
                        self.assertNotIn(request.request_id, scheduler.load_specs)

    def test_hbm_prefix_is_not_queried_and_pool_tail_can_extend_hit(self):
        for local in (16, 24, 32, 64):
            with self.subTest(local=local):
                scheduler = self._make_scheduler()
                scheduler.store_scheduler.reset_mock()
                self._stub_pool(scheduler, 4, {0: [1, 2, 3], 1: [1, 3]})

                self.assertEqual(scheduler._get_layerwise_hit_tokens(self._request(4), 64, local), 64)
                for call in scheduler.store_scheduler.exists.call_args_list:
                    for key in call.args[0]:
                        block_idx = int(key.split("@")[2][:2], 16)
                        self.assertGreaterEqual(block_idx, local // 16)
                if local == 64:
                    scheduler.store_scheduler.exists.assert_not_called()

    def test_missing_pool_tail_preserves_hbm_prefix(self):
        scheduler = self._make_scheduler()
        self._stub_pool(scheduler, 4, {})

        self.assertEqual(scheduler._get_layerwise_hit_tokens(self._request(4), 64, 32), 32)

    def test_layer_reuse_still_queries_locally_computed_prefix(self):
        scheduler = self._make_scheduler()
        scheduler.layerwise_offload = True
        self._stub_pool(scheduler, 4, {})

        self.assertEqual(scheduler._get_layerwise_hit_tokens(self._request(4), 64, 64), 0)
        self.assertEqual(scheduler.store_scheduler.exists.call_count, 2)
        scheduler.store_scheduler.batch_is_readable.assert_not_called()

    def test_partial_group_block_is_still_queried(self):
        scheduler = self._make_scheduler()
        scheduler.grouped_block_size = [16, 32]
        scheduler.cache_coordinator = MagicMock()

        def find_hits(hashes, token_len, query, **kwargs):
            self.assertEqual(kwargs["hbm_hit_tokens"], 24)
            query(0, hashes, None)
            query(1, [hashes[1], hashes[3]], None)
            return 0

        scheduler.cache_coordinator.find_reachable_hit_tokens.side_effect = find_hits
        self._stub_pool(scheduler, 4, {})
        scheduler._get_layerwise_hit_tokens(self._request(4), 64, 24)
        calls = scheduler.store_scheduler.exists.call_args_list
        self.assertEqual([len(call.args[0]) for call in calls], [3, 2])

    def test_contiguous_lookup_skips_hbm_prefix_without_layer_reuse(self):
        for local, pooled, expected in ((32, [], 32), (16, [1], 32), (24, [1], 32)):
            with self.subTest(local=local):
                scheduler = self._make_scheduler()
                scheduler.store_scheduler.reset_mock()
                scheduler.cache_coordinator = None
                scheduler.grouped_block_size = [16]
                self._stub_pool(scheduler, 2, {0: pooled})

                self.assertEqual(scheduler._get_layerwise_hit_tokens(self._request(2), 32, local), expected)
                for call in scheduler.store_scheduler.exists.call_args_list:
                    self.assertTrue(all(int(key.split("@")[2][:2], 16) >= local // 16 for key in call.args[0]))
                if local == 32:
                    scheduler.store_scheduler.exists.assert_not_called()

    def test_no_pooled_blocks_returns_zero(self):
        scheduler = self._make_scheduler()
        self._stub_pool(scheduler, 2, {})

        hit = scheduler._get_layerwise_hit_tokens(self._request(2), 32, 0)

        self.assertEqual(hit, 0)

    def test_without_coordinator_falls_back_to_contiguous(self):
        scheduler = self._make_scheduler()
        scheduler.cache_coordinator = None
        scheduler.store_scheduler.exists.side_effect = lambda keys: [1, 0][: len(keys)]

        hit = scheduler._get_layerwise_hit_tokens(self._request(2), 32, 0)

        self.assertEqual(hit, 16)


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("second_hit", [0, 768])
def test_layerwise_retry_discards_stale_load_spec(second_hit):
    scheduler = create_kv_pool_scheduler(
        make_config(block_size=768, extra_config={"backend": "memcache"}),
        kv_cache_config=make_resolved_cache_config(make_config(block_size=768, extra_config={"backend": "memcache"})),
        use_layerwise=True,
    )
    scheduler._get_layerwise_hit_tokens = MagicMock(side_effect=[12288, second_hit])
    request = SimpleNamespace(
        request_id="retry", prompt_token_ids=list(range(19000)), num_tokens=19000, block_hashes=[b"h"] * 25
    )
    assert scheduler.get_num_new_matched_tokens(request, 768) == (11520, False)
    previous = scheduler.load_specs[request.request_id]
    assert scheduler.get_num_new_matched_tokens(request, 0 if second_hit == 0 else 768) == (0, False)
    if second_hit == 0:
        assert request.request_id not in scheduler.load_specs
    else:
        assert scheduler.load_specs[request.request_id] is not previous
        assert scheduler.load_specs[request.request_id].kvpool_cached_tokens == 768

    scheduler.update_state_after_alloc(request, MagicMock(), 0)
    scheduler._build_req_meta = MagicMock()
    scheduled = SimpleNamespace(
        req_id=request.request_id,
        num_computed_tokens=0,
        block_ids=[list(range(1, 9))],
        prompt_token_ids=request.prompt_token_ids,
        prefill_token_ids=None,
    )
    scheduler._process_new_request(scheduled, SimpleNamespace(num_scheduled_tokens={request.request_id: 5376}), False)
    load_spec = scheduler._build_req_meta.call_args.args[2]
    assert load_spec is None or load_spec.kvpool_cached_tokens <= 768


@pytest.mark.parametrize(
    ("local_start", "pool_end", "expected", "load_async"),
    [(0, 672, 672, None), (640, 640, 0, True), (640, 1888, 1248, False), (672, 1888, 1216, True)],
)
def test_hash_hit_preserves_subpage_boundary_and_local_apc(local_start, pool_end, expected, load_async):
    extra_config = {"backend": "memcache"}
    if load_async is not None:
        extra_config["load_async"] = load_async
    config = make_config(block_size=640, extra_config=extra_config)
    config.cache_config.prefix_match_unit = 16
    group = KVCacheGroupSpec(
        ["attn"], FullAttentionSpec(block_size=640, num_kv_heads=1, head_size=1, dtype=torch.float32)
    )
    geometry = SimpleNamespace(
        kv_cache_groups=[group], hash_block_size=32, cache_hit_alignment_tokens=32, prefix_cache_retention_interval=None
    )
    scheduler = KVPoolScheduler(config, use_layerwise=False, kv_cache_config=geometry)
    assert scheduler.hash_block_size == 32
    assert scheduler.cache_transfer_granularity == 640
    tail_boundaries = (TailKeyBoundary(0, 1920),)
    scheduler._lookup_external_hit_tokens = MagicMock(return_value=StoreLookupResult(pool_end, tail_boundaries))
    request = SimpleNamespace(request_id="tail", num_tokens=1920)
    scheduler.load_specs["tail"] = LoadSpec(640, 1920, True)
    assert scheduler.load_async is (load_async is True)
    assert scheduler.get_num_new_matched_tokens(request, local_start) == (expected, expected > 0 and load_async is True)
    scheduler._lookup_external_hit_tokens.assert_called_once_with(request, local_start, None)
    if expected:
        blocks = MagicMock()
        blocks.get_block_ids.return_value = (list(range(1, 1 + (local_start + expected) // 640)),)
        scheduler.update_state_after_alloc(request, blocks, expected)
        load_spec = scheduler.load_specs["tail"]
        assert load_spec.vllm_cached_tokens == local_start
        assert load_spec.kvpool_cached_tokens == local_start + expected
        assert load_spec.can_load
        assert load_spec.tail_key_boundaries == tail_boundaries
    else:
        assert "tail" not in scheduler.load_specs


@pytest.mark.parametrize("early_return", ["consumer", "short_prompt", "local_hit"])
def test_lookup_early_return_discards_stale_load_spec(early_return):
    scheduler = KVPoolScheduler(
        make_config(), kv_cache_config=make_resolved_cache_config(make_config()), use_layerwise=False
    )
    scheduler.load_specs["retry"] = LoadSpec(768, 12288, True, tail_key_boundaries=(TailKeyBoundary(0, 12288),))
    request = SimpleNamespace(request_id="retry", prompt_token_ids=list(range(32)), num_tokens=32)
    local_tokens = 0
    if early_return == "consumer":
        scheduler.kv_role = "kv_consumer"
        scheduler.enable_lookup = False
    elif early_return == "short_prompt":
        request.prompt_token_ids = [1]
    else:
        local_tokens = 32
    assert scheduler.get_num_new_matched_tokens(request, local_tokens) == (0, False)
    assert request.request_id not in scheduler.load_specs


@pytest.mark.parametrize("boundaries", [(), (TailKeyBoundary(0, 36), TailKeyBoundary(1, 32))])
@patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.make_zmq_socket")
@patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.zmq.Context")
def test_lookup_returns_length_and_tail_boundaries(mock_context_cls, mock_make_socket, boundaries):
    config = MagicMock()
    config.parallel_config.data_parallel_rank = 0
    config.parallel_config.data_parallel_index = 0
    config.kv_transfer_config.kv_connector_extra_config = {}
    socket = mock_make_socket.return_value
    socket.recv_multipart.side_effect = [[RESP_ERR], MsgpackEncoder().encode((32, boundaries))]
    client = LookupKeyClient(config)
    try:
        assert client.lookup(48, [b"hash"], [0, 1]) == StoreLookupResult(0)
        assert client.lookup(48, [b"hash"], [0, 1], hbm_hit_tokens=16) == StoreLookupResult(32, boundaries)
    finally:
        client.close()


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("lookahead", [0, 1])
@patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient")
def test_bulk_lookup_passes_result_directly_to_load_spec(mock_client_cls, partial, lookahead):
    config = _make_rpc_config()
    config.num_hash_lookahead_tokens = lookahead
    cache = make_resolved_cache_config(config)
    if partial:
        config.scheduler_config.disable_hybrid_kv_cache_manager = False
        cache.kv_cache_groups.append(
            KVCacheGroupSpec(
                ["model.layers.mamba"],
                LegacyMambaSpec(shapes=((4,),), dtypes=(torch.float32,), block_size=16, mamba_cache_mode="align"),
            )
        )
        cache.hash_block_size = cache.cache_hit_alignment_tokens = 4
    scheduler = KVPoolScheduler(config, use_layerwise=False, kv_cache_config=cache)
    client = mock_client_cls.return_value
    client.closed = False
    boundaries = (TailKeyBoundary(0, 36),) if partial else ()
    client.lookup.return_value = StoreLookupResult(32, boundaries)
    request = SimpleNamespace(request_id="lookup", prompt_token_ids=list(range(48)), num_tokens=48, block_hashes=[])

    result = scheduler._lookup_external_hit_tokens(request, 16)
    assert result == StoreLookupResult(32, boundaries)
    assert scheduler.get_num_new_matched_tokens(request, 16) == (16, False)
    assert scheduler.load_specs["lookup"].tail_key_boundaries == boundaries

    client.lookup.return_value = StoreLookupResult(0)
    assert scheduler.get_num_new_matched_tokens(request, 16) == (0, False)
    assert "lookup" not in scheduler.load_specs


@pytest.mark.parametrize("mtp", [False, True])
def test_shared_hybrid_lookup_keeps_worker_owned_keys(mtp):
    config = make_config(extra_config={"backend": "memcache", "store_tp_size": 1})
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    if mtp:
        config.kv_transfer_config.kv_connector = "LayerwisePoolConnector"
        config.speculative_config.method = "mtp"
        config.num_prefill_lookahead_tokens = 1
    cache = make_resolved_cache_config(config)
    cache.kv_cache_groups.append(
        KVCacheGroupSpec(
            ["state"], LegacyMambaSpec(shapes=((4,),), dtypes=(torch.float32,), block_size=16, mamba_cache_mode="align")
        )
    )
    groups = {"prefix_groups": [0, 1], "target_groups": [0, 1], "stateful": True}
    with patch(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.get_shared_groups", return_value=groups
    ):
        scheduler = KVPoolScheduler(config, False, cache)
    assert scheduler.cache_coordinator is not None
    client = MagicMock(closed=False)
    client.lookup.return_value = StoreLookupResult(32)
    scheduler.client = client
    tokens = list(range(64))
    request = SimpleNamespace(
        request_id="shared",
        num_tokens=64,
        prompt_token_ids=tokens,
        all_token_ids=tokens,
        block_hashes=[b"h"] * 4,
        mm_features=[],
        prompt_embeds=None,
    )
    assert scheduler.get_num_new_matched_tokens(request, 16) == (16, False)
    kwargs = {"draft_suffixes": [16, 32, 48]} if mtp else {}
    client.lookup.assert_called_once_with(63, request.block_hashes, [0, 1], hbm_hit_tokens=16, **kwargs)
    assert scheduler.load_specs["shared"].pool_hit_tokens == 32


@pytest.mark.parametrize("block_key", [False, True])
def test_layerwise_lookup_returns_result_without_tail_boundaries(block_key):
    scheduler = LayerwiseKVPoolScheduler.__new__(LayerwiseKVPoolScheduler)
    scheduler.layerwise_offload = False
    scheduler.use_block_key_layerwise = block_key
    scheduler.use_layerwise_transfer = not block_key
    scheduler.vllm_config = SimpleNamespace(num_hash_lookahead_tokens=0)
    scheduler.use_eagle = False
    scheduler.cacheable_group_ids = [0]
    scheduler.original_block_size = [16]
    scheduler.cache_transfer_granularity = 16
    scheduler._get_block_key_layerwise_hit_tokens = MagicMock(return_value=32)
    scheduler._get_layerwise_hit_tokens = MagicMock(return_value=32)
    request = SimpleNamespace(prompt_token_ids=list(range(48)))

    assert scheduler._lookup_external_hit_tokens(request, 16) == StoreLookupResult(32)
    selected = scheduler._get_block_key_layerwise_hit_tokens if block_key else scheduler._get_layerwise_hit_tokens
    selected.assert_called_once_with(request, 48, 16)


@pytest.mark.parametrize("pool_hit_tokens", [832, 896])
def test_layerwise_partial_tail_preserves_zero_external_load(pool_hit_tokens):
    scheduler = create_kv_pool_scheduler(
        make_config(block_size=256, extra_config={"backend": "memcache"}),
        kv_cache_config=make_resolved_cache_config(make_config(block_size=256, extra_config={"backend": "memcache"})),
        use_layerwise=True,
    )
    scheduler._get_layerwise_hit_tokens = MagicMock(return_value=pool_hit_tokens)
    request = SimpleNamespace(
        request_id="partial-tail", prompt_token_ids=list(range(2048)), num_tokens=2048, block_hashes=[b"h"] * 8
    )
    actual_local_tokens = 896
    partial_tail = actual_local_tokens % 256
    aligned_local_tokens = actual_local_tokens - partial_tail
    external_tokens, load_async = scheduler.get_num_new_matched_tokens(request, aligned_local_tokens)
    assert external_tokens == pool_hit_tokens - aligned_local_tokens
    assert 0 < external_tokens <= partial_tail
    assert not load_async

    # The scheduler keeps the longer/equal local partial tail and adopts no
    # external tokens. Layerwise loading must retain its original semantics.
    admitted_external_tokens = 0 if external_tokens <= partial_tail else external_tokens
    scheduler.update_state_after_alloc(request, MagicMock(), admitted_external_tokens)
    load_spec = scheduler.load_specs[request.request_id]
    assert load_spec.vllm_cached_tokens == aligned_local_tokens
    assert load_spec.kvpool_cached_tokens == pool_hit_tokens
    assert load_spec.can_load


@pytest.mark.parametrize(("use_layerwise", "expected_can_save"), [(True, True), (False, False)])
def test_partial_hit_save_policy_for_layerwise_vs_async_bulk(use_layerwise, expected_can_save):
    config = make_config(extra_config={"backend": "mooncake"})
    scheduler = create_kv_pool_scheduler(
        config, use_layerwise=use_layerwise, kv_cache_config=make_resolved_cache_config(config)
    )
    tracker = RequestTracker(req_id="partial-hit", token_len=64, allocated_block_ids=[[1, 2, 3, 4]], num_saved_tokens=0)
    request = SimpleNamespace(block_hashes=[b"h0", b"h1", b"h2", b"h3"], all_token_ids=list(range(64)))
    load_spec = LoadSpec(vllm_cached_tokens=0, kvpool_cached_tokens=16, can_load=True, kvpool_store_skip_tokens=16)

    meta = scheduler._build_req_meta(tracker, request, load_spec, list(range(64)), skip_save=False)
    assert meta is not None
    assert meta.can_save is expected_can_save
    if expected_can_save:
        assert (meta.save_start_token, meta.save_end_token) == (0, 64)
        assert load_spec.clamp_save_start(0, 16) == 1


# Verify RPC transport failures close resources and prevent a second send on a failed client.
@pytest.mark.parametrize(
    "stage,timeout", [("send_multipart", True), ("recv", False)], ids=["send-timeout", "recv-error"]
)
def test_lookup_transport_failure_closes_and_short_circuits(stage, timeout):
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key"
    with patch(f"{module}.zmq.Context"), patch(f"{module}.make_zmq_socket") as make_socket:
        client = LookupKeyClient(make_config())
        client.encoder = MagicMock()
        client.encoder.encode.side_effect = [[b"hash"], [b"group"]]
        socket = make_socket.return_value
        sent = []
        received = []
        closed = []
        terminated = []

        def send_multipart(*args, **kwargs):
            sent.append((args, kwargs))
            if stage == "send_multipart":
                raise Again() if timeout else ZMQError("transport failed")

        def recv(*args):
            received.append(args)
            if stage == "recv":
                raise Again() if timeout else ZMQError("transport failed")
            return MsgpackEncoder().encode((0, ()))

        socket.send_multipart.side_effect = send_multipart
        socket.recv_multipart.side_effect = recv
        socket.close.side_effect = lambda **kwargs: closed.append(kwargs)
        client.ctx.term.side_effect = lambda: terminated.append(True)
        assert client.lookup(32, [b"a"]) == StoreLookupResult(0)
        assert client.closed
        assert client.lookup(32, [b"a"]) == StoreLookupResult(0)
        client.close()
        assert len(sent) == 1
        assert len(received) == (stage == "recv")
        assert closed == [{"linger": 0}]
        assert terminated == [True]


# Verify unsigned wire values are validated before sending.
@pytest.mark.parametrize("field,value", [("token_len", -1)])
def test_lookup_rejects_invalid_uint32_before_send(field, value, request):
    module = "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key"
    with patch(f"{module}.zmq.Context"), patch(f"{module}.make_zmq_socket"):
        client = LookupKeyClient(make_config())
        client.encoder = MagicMock()
        client.encoder.encode.side_effect = [[b"hash"], [b"group"]]
        sent = []
        received = []
        client.socket.send_multipart.side_effect = lambda *args: sent.append(args)
        client.socket.recv_multipart.side_effect = lambda: received.append(True)
        request.addfinalizer(client.close)
        kwargs = {"token_len": 32, "hbm_hit_tokens": 0, field: value}
        with pytest.raises(OverflowError):
            client.lookup(block_hashes=[b"a"], **kwargs)
        assert sent == []
        assert received == []


# Verify a preempted request rebuilds its full block table, then appends only running deltas.
def test_preempt_resume_rebuilds_table_before_running_delta():
    with patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient"):
        config = make_config()
        scheduler = KVPoolScheduler(config, use_layerwise=False, kv_cache_config=make_resolved_cache_config(config))
        request = SimpleNamespace(
            request_id="resumed",
            num_computed_tokens=0,
            num_prompt_tokens=32,
            prompt_token_ids=list(range(32)),
            all_token_ids=list(range(32)),
            block_hashes=[b"a", b"b"],
        )
        scheduler.update_state_after_alloc(request, MagicMock(), 0)
        scheduler._request_trackers["resumed"] = RequestTracker(
            "resumed",
            token_len=16,
            allocated_block_ids=[1],
            num_saved_tokens=16,
        )
        output = SimpleNamespace(
            finished_req_ids=set(),
            preempted_req_ids={"resumed"},
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[]),
            num_scheduled_tokens={},
            kv_connector_block_state=KVConnectorBlockState(
                req_ids={"resumed"}, resolve_block_ids=lambda _: ([10, 11],), boundary_state_offloads={}
            ),
        )
        assert scheduler.build_connector_meta(output).preempted_req_ids == {"resumed"}
        scheduler.update_state_after_alloc(request, MagicMock(), 0)
        output.preempted_req_ids = set()
        output.num_scheduled_tokens = {"resumed": 16}
        output.scheduled_new_reqs = [
            SimpleNamespace(
                req_id="resumed",
                num_computed_tokens=0,
                block_ids=([10, 11],),
                prompt_token_ids=list(range(32)),
                prefill_token_ids=None,
            )
        ]
        metadata = scheduler.build_connector_meta(output)
        req_meta = metadata.requests[0]
        assert req_meta.block_ids == [10, 11]
        assert req_meta.block_hashes == [b"a", b"b"]
        assert list(zip(req_meta.block_hashes, req_meta.block_ids)) == [(b"a", 10), (b"b", 11)]
        assert req_meta.save_start_token == 0
        request.num_computed_tokens = 16
        output.scheduled_new_reqs = []
        output.scheduled_cached_reqs = SimpleNamespace(
            req_ids=["resumed"],
            new_block_ids=[([12],)],
            num_computed_tokens=[16],
        )
        output.kv_connector_block_state = KVConnectorBlockState(
            req_ids={"resumed"}, resolve_block_ids=lambda _: ([10, 11, 12],), boundary_state_offloads={}
        )
        metadata = scheduler.build_connector_meta(output)
        req_meta = metadata.requests[0]
        assert req_meta.block_ids == [10, 11, 12]
        assert req_meta.block_hashes == [b"a", b"b"]
        assert list(zip(req_meta.block_hashes, req_meta.block_ids)) == [(b"a", 10), (b"b", 11)]
        assert req_meta.save_start_token == 16


@pytest.mark.parametrize(
    "phase,save_decode_cache", [("chunked", True), ("decode", False)], ids=["chunked-save", "decode-skip"]
)
def test_cached_request_metadata_preserves_delta_and_decode_save_policy(phase, save_decode_cache):
    with patch("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_scheduler.LookupKeyClient"):
        config = make_config(extra_config={"save_decode_cache": save_decode_cache})
        scheduler = KVPoolScheduler(config, False, kv_cache_config=make_resolved_cache_config(config))
    prompt_tokens = 64 if phase == "chunked" else 32
    request = SimpleNamespace(
        request_id="cached",
        num_computed_tokens=32,
        num_prompt_tokens=prompt_tokens,
        prompt_token_ids=list(range(prompt_tokens)),
        all_token_ids=list(range(64)),
        block_hashes=[b"a", b"b", b"c", b"d"],
    )
    scheduler.update_state_after_alloc(request, MagicMock(), 0)
    scheduler._request_trackers[request.request_id] = RequestTracker(
        request.request_id,
        token_len=32,
        allocated_block_ids=[5, 7],
        num_saved_tokens=32,
        num_prompt_tokens=prompt_tokens,
        prefill_end_tokens=prompt_tokens,
    )
    output = SimpleNamespace(
        finished_req_ids=set(),
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[request.request_id], new_block_ids=[([9],)], num_computed_tokens=[32]
        ),
        num_scheduled_tokens={request.request_id: 16},
        kv_connector_block_state=KVConnectorBlockState(
            req_ids={request.request_id}, resolve_block_ids=lambda _: ([5, 7, 9],), boundary_state_offloads={}
        ),
    )
    metadata = scheduler.build_connector_meta(output)
    if phase == "decode" and not save_decode_cache:
        assert metadata.requests == []
    else:
        assert len(metadata.requests) == 1
        result = metadata.requests[0]
        assert result.req_id == request.request_id
        assert result.block_ids == [5, 7, 9]
        assert result.block_hashes[:3] == [b"a", b"b", b"c"]
        assert (result.save_start_token, result.save_end_token) == (32, 48)
        assert result.target_token_len == 48
        assert result.can_save


@pytest.fixture
def contiguous_review_scheduler():
    config = make_config(extra_config={"backend": "memcache"})
    scheduler = create_kv_pool_scheduler(config, use_layerwise=True, kv_cache_config=make_resolved_cache_config(config))
    scheduler.cache_coordinator = None
    scheduler.layerwise_max_transfer_blocks = 0
    return scheduler


@pytest.mark.parametrize("entry", ["_lookup_layerwise_contiguous", "_lookup_block_key_contiguous"])
def test_review_contiguous_hit_stops_before_hit_after_hole(contiguous_review_scheduler, entry):
    scheduler = contiguous_review_scheduler
    scheduler.layerwise_offload = False
    request = SimpleNamespace(request_id="hole", block_hashes=[b"a", b"b", b"c"])
    readable = set()
    for block_hash in (b"a", b"c"):
        readable.update(scheduler._make_layerwise_hit_check_keys(0, block_hash.hex()))
    scheduler.store_scheduler = SimpleNamespace(exists=lambda keys: [int(key in readable) for key in keys])

    assert getattr(scheduler, entry)(request, 48, 0) == 16


def test_review_layer_reuse_rechecks_evicted_early_prefix(contiguous_review_scheduler):
    scheduler = contiguous_review_scheduler
    scheduler.layerwise_offload = True
    scheduler.cache_coordinator = AscendStoreCoordinator(
        [
            KVCacheGroupSpec(
                ["layer.0"], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float32)
            )
        ],
        scheduler_block_size=16,
        hash_block_size=16,
        group_block_sizes=[16],
        group_cache_families=["default"],
    )
    local_tokens = 16
    request = SimpleNamespace(request_id="reused", block_hashes=[b"a", b"b", b"c"])
    # Later blocks exist, but block zero was evicted despite local progress.
    readable = set()
    for block_hash in (b"b", b"c"):
        readable.update(scheduler._make_layerwise_hit_check_keys(0, block_hash.hex()))
    scheduler.store_scheduler = SimpleNamespace(exists=lambda keys: [int(key in readable) for key in keys])

    assert scheduler._get_layerwise_hit_tokens(request, 48, local_tokens) == 0


def test_review_readability_count_mismatch_is_a_miss(contiguous_review_scheduler):
    scheduler = contiguous_review_scheduler
    scheduler.store_scheduler = SimpleNamespace(exists=lambda keys: [1])

    assert scheduler._query_layerwise_block_hits([["a"], ["b"], ["c"]]) == [False] * 3


def _make_hybrid_lookup_scheduler(mode, family, lookahead):
    config = make_config(extra_config={"backend": "memcache" if mode.startswith("memcache") else "mooncake"})
    if mode == "bulk":
        # No PP ownership metadata is available, so lookup runs on the worker.
        config.parallel_config.pipeline_parallel_size = 2
        config.parallel_config.world_size = 2
    config.scheduler_config.disable_hybrid_kv_cache_manager = False
    config.num_hash_lookahead_tokens = lookahead
    state_spec = (
        LegacyMambaSpec(block_size=16, shapes=((4,),), dtypes=(torch.float32,), mamba_cache_mode="align")
        if family == "mamba"
        else SlidingWindowSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32, sliding_window=16)
    )
    groups = [
        KVCacheGroupSpec(
            ["layer.0"], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
        ),
        KVCacheGroupSpec(["layer.1"], state_spec),
    ]
    cache = KVCacheConfig(num_blocks=16, kv_cache_tensors=[], kv_cache_groups=groups)
    if mode == "memcache_offload":
        cache.kv_transfer_config = SimpleNamespace(kv_connector_extra_config={LAYERWISE_REUSE_BACKING_BYTES: 4096})
    return create_kv_pool_scheduler(
        config, use_layerwise=mode != "bulk", kv_cache_config=make_resolved_cache_config(config, cache)
    )


@pytest.mark.parametrize("discard_partial_chunks,expected_limit", [(True, 64), (False, 65)])
def test_bulk_lookup_limit_for_partial_final_page(discard_partial_chunks, expected_limit):
    scheduler = _make_hybrid_lookup_scheduler("bulk", "mamba", lookahead=0)
    scheduler._discard_partial_chunks = discard_partial_chunks
    scheduler.client = MagicMock(closed=False)
    scheduler.client.lookup.return_value = StoreLookupResult(64)
    tokens = list(range(66))
    request = SimpleNamespace(
        request_id="partial-page",
        num_tokens=len(tokens),
        prompt_token_ids=tokens,
        block_hashes=[bytes([i]) * 32 for i in range(4)],
    )

    assert scheduler.get_num_new_matched_tokens(request, 0) == (64, False)
    scheduler.client.lookup.assert_called_once_with(expected_limit, request.block_hashes, [0, 1], hbm_hit_tokens=0)


@pytest.mark.parametrize("mode", ["bulk", "mooncake_layerwise", "memcache_layerwise", "memcache_offload"])
@pytest.mark.parametrize("lookahead", [0, 1])
@pytest.mark.parametrize("family", ["mamba", "swa"])
@pytest.mark.parametrize(
    "snapshots,local_tokens,prompt_tokens,expected",
    [
        ({3}, 0, 64, 0),
        ({1, 3}, 0, 64, 32),
        ({2, 3}, 0, 64, 48),
        ({0, 3}, 16, 64, 16),
        ({1, 3}, 16, 64, 32),
        ({3}, 48, 64, 48),
        ({3}, 0, 65, 64),
        (None, 0, 64, 0),
        (None, 16, 64, 16),
    ],
)
def test_hybrid_lookup_loads_only_reachable_prefixes(
    mode, lookahead, family, snapshots, local_tokens, prompt_tokens, expected
):
    """A full hit must not turn into a load of a missing predecessor state."""
    scheduler = _make_hybrid_lookup_scheduler(mode, family, lookahead)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256, lookahead)
    request = Request(
        request_id="sparse-state",
        prompt_token_ids=list(range(prompt_tokens)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
    )
    # The longer producer can hash the page ending at 64 even with lookahead.
    producer = Request(
        request_id="producer",
        prompt_token_ids=list(range(80)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
    )
    hashes = producer.block_hashes
    coordinator = scheduler.cache_coordinator
    assert isinstance(coordinator, AscendStoreCoordinator)
    if snapshots is None:
        # Use the current save policy, not an arbitrary missing-key layout:
        # The producer retains the 64-token checkpoint but not the one at 48.
        # Its exact 64-token consumer must not load a nonexistent 48-token state.
        coordinator.retention_interval = 0
        masks = coordinator.store_mask(len(hashes) * 16, num_prompt_tokens=producer.num_tokens)
        stored = {group: {h for h, keep in zip(hashes, mask) if keep} for group, mask in enumerate(masks)}
        assert hashes[3] in stored[1]
        assert hashes[2] not in stored[1]
    else:
        stored = {0: set(hashes), 1: {hashes[i] for i in snapshots}}

    if mode == "bulk":
        # Replace only the lookup transport; use the production coordinator and
        # vLLM cache managers to resolve the sparse store's reachable prefixes.
        def lookup(token_len, block_hashes, group_ids, *, hbm_hit_tokens):
            assert group_ids == [0, 1]
            hit = coordinator.find_reachable_hit_tokens(
                block_hashes,
                token_len,
                lambda group_id, group_hashes, mask: [
                    h for i, h in enumerate(group_hashes) if h in stored[group_id] and (mask is None or mask[i])
                ],
                hbm_hit_tokens=hbm_hit_tokens,
            )

            return StoreLookupResult(hit)

        client = MagicMock(closed=False)
        scheduler.client = client

        client.lookup.side_effect = lookup
    else:
        assert isinstance(scheduler, LayerwiseKVPoolScheduler)
        readable_keys = {
            key
            for group_id, group_hashes in stored.items()
            for block_hash in group_hashes
            for key in scheduler._make_layerwise_hit_check_keys(group_id, block_hash.hex())
        }
        scheduler.store_scheduler.exists.side_effect = lambda keys: [int(key in readable_keys) for key in keys]

    with patch.object(coordinator, "find_reachable_hit_tokens", wraps=coordinator.find_reachable_hit_tokens) as lookup:
        hit, is_async = scheduler.get_num_new_matched_tokens(request, local_tokens)
    if mode.startswith("memcache"):
        lookup.assert_called_once()
    if mode == "memcache_offload" and family == "mamba" and prompt_tokens == 64:
        assert lookup.call_args.args[1] == 48
    assert hit == expected - local_tokens
    assert not is_async
    if hit:
        load = scheduler.load_specs[request.request_id]
        assert load.kvpool_cached_tokens == expected
        assert request.block_hashes[expected // 16 - 1] in stored[1]
        assert load.vllm_cached_tokens == local_tokens
    if mode == "bulk":
        if local_tokens < scheduler._floor_to_cache_transfer_granularity(prompt_tokens - 1):
            client.lookup.assert_called_once()
        if not hit:
            assert request.request_id not in scheduler.load_specs
        else:
            assert load.kvpool_store_skip_tokens == 0
    elif mode == "mooncake_layerwise":
        assert scheduler.store_scheduler.exists.call_count == 2
    if mode == "bulk" and prompt_tokens == 64 and local_tokens == 0:
        blocks = MagicMock()
        blocks.get_block_ids.return_value = ([1, 2, 3, 4], [5, 6, 7, 8])
        scheduler.update_state_after_alloc(request, blocks, hit)
        new_req = SimpleNamespace(
            req_id=request.request_id,
            block_ids=([1, 2, 3, 4], [5, 6, 7, 8]),
            prompt_token_ids=request.prompt_token_ids,
            prefill_token_ids=request.prompt_token_ids,
            num_computed_tokens=hit,
        )
        output = SimpleNamespace(num_scheduled_tokens={request.request_id: 64 - hit})
        meta = scheduler._process_new_request(new_req, output, False)
        if hit:
            worker = KVPoolWorker.__new__(KVPoolWorker)
            worker.group_uses_align_state = [False, family == "mamba"]
            worker.kv_recv_thread = MagicMock()
            worker.load_async = True
            worker.cache_transfer_granularity = 16
            assert meta is not None and meta.load_spec is not None
            metadata = AscendConnectorMetadata(set())
            metadata.add_request(meta)
            worker.start_load_kv(metadata)
            worker.kv_recv_thread.add_request.assert_called_once_with(meta)
            assert meta.load_spec.token_len == expected
        else:
            assert meta is not None and meta.can_save and meta.load_spec is None
            assert request.request_id not in scheduler._async_loading_req_ids

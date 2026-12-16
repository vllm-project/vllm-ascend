# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pool PD wire contracts; runnable with unittest without vLLM or an NPU."""

import importlib.util
import json
import logging
import pickle
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

_PD_POOL = Path(__file__).resolve().parents[4] / "vllm_ascend/distributed/kv_transfer/pd_pool"
_PARALLEL_SPEC = importlib.util.spec_from_file_location("pool_pd_parallel_under_test", _PD_POOL / "parallel.py")
_PARALLEL = importlib.util.module_from_spec(_PARALLEL_SPEC)
sys.modules[_PARALLEL_SPEC.name] = _PARALLEL
_PARALLEL_SPEC.loader.exec_module(_PARALLEL)
PoolPDParallelConfig = _PARALLEL.PoolPDParallelConfig


def load_scheduler():
    dependencies = {"vllm_ascend.distributed.kv_transfer.pd_pool.parallel": _PARALLEL}

    def module(name, **attributes):
        result = ModuleType(name)
        result.__dict__.update(attributes)
        dependencies[name] = result

    module("vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key", get_shared_groups=MagicMock())
    module("vllm.logger", logger=logging.getLogger(__name__))
    module("vllm.v1.request", RequestStatus=SimpleNamespace(FINISHED_LENGTH_CAPPED="finished"))
    module(
        "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.utils",
        truncate_request_for_prefill=MagicMock(),
    )
    module(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.shared_mtp",
        draft_key_suffixes=MagicMock(return_value=[]),
    )
    module(
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        KVConnectorMetadata=object,
    )
    module("cbor2", dumps=MagicMock())
    module("vllm.utils.hashing", sha256_cbor=MagicMock(return_value=b"digest"))
    module("vllm.v1.core.kv_cache_utils", generate_block_hash_extra_keys=MagicMock(return_value=(None, 0)))
    module(
        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata",
        AscendConnectorMetadata=object,
    )
    metadata_spec = importlib.util.spec_from_file_location("pool_pd_metadata_under_test", _PD_POOL / "metadata.py")
    metadata = importlib.util.module_from_spec(metadata_spec)
    sys.modules[metadata_spec.name] = metadata
    dependencies["vllm_ascend.distributed.kv_transfer.pd_pool.metadata"] = metadata
    spec = importlib.util.spec_from_file_location("pool_pd_scheduler_under_test", _PD_POOL / "scheduler.py")
    scheduler = importlib.util.module_from_spec(spec)
    with patch.dict("sys.modules", dependencies):
        metadata_spec.loader.exec_module(metadata)
        spec.loader.exec_module(scheduler)
    return scheduler


class TestPoolPDParallelConfig(unittest.TestCase):
    def test_supported_process_topologies_round_trip(self):
        for tp, pcp, dcp in ((8, 1, 1), (8, 1, 4), (2, 4, 1), (2, 4, 4), (2, 4, 8)):
            with self.subTest(tp=tp, pcp=pcp, dcp=dcp):
                config = PoolPDParallelConfig(tp, pcp, dcp, 128)
                wire = json.loads(json.dumps(config.to_wire()))
                self.assertEqual(PoolPDParallelConfig.from_wire(wire), config)
                self.assertEqual(pickle.loads(pickle.dumps(config)), config)

    def test_invalid_or_ambiguous_wire_is_rejected(self):
        wire = PoolPDParallelConfig(8).to_wire()
        invalid = [None, [], {}, {**wire, "extra": 1}, {k: v for k, v in wire.items() if k != "version"}]
        for field in wire:
            for value in (True, False, 0, -1, "1", 1.0, None):
                invalid.append({**wire, field: value})
        invalid.append({**wire, "version": 2})
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                PoolPDParallelConfig.from_wire(value)

    def test_impossible_dcp_groups_are_rejected(self):
        for tp, pcp, dcp in ((4, 1, 3), (2, 4, 2), (2, 4, 16)):
            with self.subTest(tp=tp, pcp=pcp, dcp=dcp), self.assertRaises(ValueError):
                PoolPDParallelConfig(tp, pcp, dcp)

    def test_snapshot_does_not_alias_wire(self):
        wire = PoolPDParallelConfig(8, interleave_size=128).to_wire()
        snapshot = PoolPDParallelConfig.from_wire(wire)
        wire["tp_size"] = 4
        self.assertEqual(snapshot.tp_size, 8)
        with self.assertRaises(FrozenInstanceError):
            snapshot.tp_size = 4
        config = SimpleNamespace(
            tensor_parallel_size=8,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            cp_kv_cache_interleave_size=128,
        )
        self.assertEqual(PoolPDParallelConfig.from_parallel_config(config), snapshot)

    def test_legacy_and_existing_tp_resharding_remain_compatible(self):
        local = PoolPDParallelConfig(4)
        self.assertIsNone(local.validate_receive({}))
        source = PoolPDParallelConfig(8, interleave_size=128)
        self.assertEqual(local.validate_receive({"pool_pd_store_tp": 8, "pool_pd_parallel": source.to_wire()}), source)
        # Physical TP and logical Store TP are distinct. Shared layouts can
        # subdivide one local head slice into multiple Store shards.
        self.assertEqual(local.validate_receive({"pool_pd_store_tp": 8, "pool_pd_parallel": local.to_wire()}), local)

    def test_cp_mapping_cannot_be_enabled_by_metadata(self):
        local = PoolPDParallelConfig(4)
        for source in (PoolPDParallelConfig(4, 2), PoolPDParallelConfig(4, dcp_size=2)):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "mapping is not implemented"):
                local.validate_receive({"pool_pd_store_tp": 4, "pool_pd_parallel": source.to_wire()})
        with self.assertRaisesRegex(ValueError, "requires producer"):
            PoolPDParallelConfig(4, 2).validate_receive({})
        with self.assertRaisesRegex(ValueError, "Store TP"):
            local.validate_receive({"pool_pd_store_tp": 6, "pool_pd_parallel": local.to_wire()})
        for store_tp in (True, 1.0, "1", None):
            with self.subTest(store_tp=store_tp), self.assertRaisesRegex(ValueError, "Store TP"):
                PoolPDParallelConfig().validate_receive(
                    {"pool_pd_store_tp": store_tp, "pool_pd_parallel": PoolPDParallelConfig().to_wire()}
                )

    def test_plain_replica_capability_allows_independent_pcp(self):
        local = PoolPDParallelConfig(2)
        for size in (2, 3, 4):
            source = PoolPDParallelConfig(4, size, interleave_size=128)
            params = {"pool_pd_store_tp": 4, "pool_pd_parallel": source.to_wire()}
            with self.subTest(pcp=size):
                self.assertEqual(local.validate_receive(params, allow_producer_pcp=True), source)
                with self.assertRaises(ValueError):
                    local.validate_receive(params)
                for destination in (PoolPDParallelConfig(2, 2), PoolPDParallelConfig(2, 3)):
                    self.assertEqual(destination.validate_receive(params, allow_producer_pcp=True), source)
                    with self.assertRaises(ValueError):
                        destination.validate_receive(params)
                with self.assertRaises(ValueError):
                    PoolPDParallelConfig(2, dcp_size=2).validate_receive(params, allow_producer_pcp=True)
        source = PoolPDParallelConfig(4, 2, 2)
        with self.assertRaises(ValueError):
            local.validate_receive(
                {"pool_pd_store_tp": 4, "pool_pd_parallel": source.to_wire()}, allow_producer_pcp=True
            )

    def test_producer_pcp_store_tp_is_physical_tp_not_pcp_world_size(self):
        source = PoolPDParallelConfig(4, 2)
        with self.assertRaisesRegex(ValueError, "equal producer TP"):
            PoolPDParallelConfig(2).validate_receive(
                {"pool_pd_store_tp": 8, "pool_pd_parallel": source.to_wire()}, allow_producer_pcp=True
            )
        with self.assertRaisesRegex(ValueError, "Store TP"):
            PoolPDParallelConfig(8).validate_receive(
                {"pool_pd_store_tp": 4, "pool_pd_parallel": source.to_wire()}, allow_producer_pcp=True
            )


class TestPoolPDParallelHandoff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scheduler_module = load_scheduler()
        cls.scheduler_type = cls.scheduler_module.PoolPDScheduler

    def request(self, rid, source=None):
        params = {
            "do_remote_prefill": True,
            "pool_pd_protocol": self.scheduler_module.POOL_PD_PROTOCOL,
            "remote_num_prompt_tokens": 3,
        }
        if source is not None:
            params.update(pool_pd_store_tp=source.tp_size, pool_pd_parallel=source.to_wire())
        return SimpleNamespace(request_id=rid, prompt_token_ids=[1, 2, 3], kv_transfer_params=params, block_hashes=[])

    def test_handoff_is_per_request_and_forwarded_to_worker(self):
        scheduler = self.scheduler_type(MagicMock(), local_tp=4, store_tp=8)
        a, b = PoolPDParallelConfig(8), PoolPDParallelConfig(8, interleave_size=128)
        first, second = self.request("a", a), self.request("b", b)
        for request in (first, second):
            self.assertEqual(scheduler.get_num_new_matched_tokens(request, 0), (2, True))
        first.kv_transfer_params["pool_pd_parallel"]["interleave_size"] = 64
        blocks = SimpleNamespace(get_block_ids=lambda: [[1]], get_unhashed_block_ids_all_groups=lambda: [[1]])
        for request in (first, second):
            scheduler.update_state_after_alloc(request, blocks, 2)
        self.assertEqual(scheduler.receives["a"].producer_parallel, a)
        self.assertEqual(scheduler.receives["b"].producer_parallel, b)
        self.assertEqual(scheduler.parallel_config, PoolPDParallelConfig(4))
        metadata = self.scheduler_module.PoolPDMetadata(None, list(scheduler.receives.values()))
        restored = pickle.loads(pickle.dumps(metadata))
        self.assertEqual([r.producer_parallel for r in restored.receives], [a, b])

    def test_producer_sends_a_fresh_wire_descriptor(self):
        parallel = PoolPDParallelConfig(8, interleave_size=128)
        scheduler = self.scheduler_type(MagicMock(), local_tp=8, parallel_config=parallel)
        request = self.request("p")
        request.status = "finished"
        request.kv_transfer_params = {"do_remote_decode": True}
        scheduler.tail_scheduled.add("p")
        _, handoff = scheduler.request_finished(request, [[1]])
        self.assertEqual(PoolPDParallelConfig.from_wire(handoff["pool_pd_parallel"]), parallel)
        handoff["pool_pd_parallel"]["tp_size"] = 4
        self.assertEqual(scheduler.parallel_config, parallel)
        self.assertEqual(scheduler._request(request, [[1]]).producer_parallel, parallel)

    def test_invalid_layout_is_rejected_before_remote_admission(self):
        scheduler = self.scheduler_type(MagicMock(), local_tp=4)
        request = self.request("bad", PoolPDParallelConfig(4, dcp_size=2))
        with self.assertRaisesRegex(ValueError, "mapping is not implemented"):
            scheduler.get_num_new_matched_tokens(request, 0)
        self.assertNotIn("bad", scheduler.matches)
        self.assertNotIn("bad", scheduler.producer_parallel)
        scheduler.pool.update_state_after_alloc.assert_not_called()

    def test_consumer_pcp_defers_release_until_aggregated_completion(self):
        for failed in (False, True):
            with self.subTest(failed=failed):
                scheduler = self.scheduler_type(
                    MagicMock(),
                    local_tp=4,
                    parallel_config=PoolPDParallelConfig(4, 2),
                    pcp_compatible=True,
                    pcp_handoff_schema="logical",
                    handoff_schema="destination-physical",
                )
                req = self.request("d", PoolPDParallelConfig(4))
                req.kv_transfer_params.update(
                    pool_pd_store_tp=4, pool_pd_pcp_schema="logical", pool_pd_schema="source-physical"
                )
                self.assertEqual(scheduler.get_num_new_matched_tokens(req, 0), (2, True))
                blocks = SimpleNamespace(get_block_ids=lambda: [[1]], get_unhashed_block_ids_all_groups=lambda: [[1]])
                scheduler.update_state_after_alloc(req, blocks, 2)
                received = scheduler.receives.pop("d")
                self.assertIsNone(received.load_error)
                self.assertFalse(scheduler.releases)
                scheduler.update_connector_output(SimpleNamespace(finished_recving=set(), failed_recving=set()))
                self.assertFalse(scheduler.releases)
                scheduler.update_connector_output(
                    SimpleNamespace(finished_recving={"d"}, failed_recving={"d"} if failed else set())
                )
                self.assertIs(scheduler.releases["d"], received)
                self.assertFalse(scheduler.pending_pcp_handoffs)
                scheduler.releases.clear()
                scheduler.update_connector_output(SimpleNamespace(finished_recving={"d"}, failed_recving=set()))
                self.assertFalse(scheduler.releases)

    def test_pcp_handoff_requires_registered_local_capability_and_matching_schema(self):
        source = PoolPDParallelConfig(4, 2)
        for capability, schema in ((False, "schema"), (True, None), (True, "other")):
            scheduler = self.scheduler_type(
                MagicMock(), local_tp=2, store_tp=4, handoff_schema="schema", pcp_replica_compatible=capability
            )
            req = self.request("rejected", source)
            if schema is not None:
                req.kv_transfer_params["pool_pd_schema"] = schema
            with self.subTest(capability=capability, schema=schema), self.assertRaises(ValueError):
                scheduler.get_num_new_matched_tokens(req, 0)
            self.assertNotIn(req.request_id, scheduler.matches)
            self.assertNotIn(req.request_id, scheduler.producer_parallel)
            scheduler.pool.update_state_after_alloc.assert_not_called()

    def test_producer_pcp_schema_is_checked_even_for_a_complete_local_hit(self):
        scheduler = self.scheduler_type(
            MagicMock(), local_tp=2, store_tp=4, handoff_schema="schema", pcp_replica_compatible=True
        )
        req = self.request("hit", PoolPDParallelConfig(4, 2))
        req.kv_transfer_params["pool_pd_schema"] = "wrong"
        with self.assertRaisesRegex(ValueError, "matching registered"):
            scheduler.get_num_new_matched_tokens(req, 2)
        self.assertNotIn("hit", scheduler.matches)

    def test_producer_pcp_uses_per_request_source_and_preserves_release_on_local_hit(self):
        scheduler = self.scheduler_type(
            MagicMock(), local_tp=2, store_tp=4, handoff_schema="schema", pcp_replica_compatible=True
        )
        blocks = SimpleNamespace(get_block_ids=lambda: [[1]], get_unhashed_block_ids_all_groups=lambda: [[1]])
        for size, local in ((2, 0), (3, 2)):
            source = PoolPDParallelConfig(4, size)
            req = self.request(f"pcp{size}", source)
            req.kv_transfer_params["pool_pd_schema"] = "schema"
            self.assertEqual(scheduler.get_num_new_matched_tokens(req, local), (2 - local, local == 0))
            scheduler.update_state_after_alloc(req, blocks, 2 - local)
            pending = scheduler.receives if local == 0 else scheduler.releases
            self.assertEqual(pending[req.request_id].producer_parallel, source)
        self.assertEqual(scheduler.parallel_config, PoolPDParallelConfig(2))

    def test_local_producer_pcp_requires_worker_verified_schema(self):
        for capability, schema in ((False, "schema"), (True, None)):
            with self.subTest(capability=capability, schema=schema), self.assertRaisesRegex(ValueError, "registered"):
                self.scheduler_type(
                    MagicMock(),
                    local_tp=4,
                    parallel_config=PoolPDParallelConfig(4, 2),
                    handoff_schema=schema,
                    pcp_replica_compatible=capability,
                )
        scheduler = self.scheduler_type(
            MagicMock(),
            local_tp=4,
            parallel_config=PoolPDParallelConfig(4, 2),
            handoff_schema="schema",
            pcp_replica_compatible=True,
        )
        req = self.request("p")
        req.status, req.kv_transfer_params = "finished", {"do_remote_decode": True}
        scheduler.tail_scheduled.add("p")
        _, params = scheduler.request_finished(req, [[1]])
        self.assertEqual(params["pool_pd_parallel"]["pcp_size"], 2)
        self.assertEqual(params["pool_pd_schema"], "schema")

    def test_legacy_and_zero_copy_hit_keep_release_metadata(self):
        scheduler = self.scheduler_type(MagicMock(), local_tp=4, store_tp=8)
        legacy = self.request("legacy")
        scheduler.get_num_new_matched_tokens(legacy, 0)
        self.assertIsNone(scheduler._request(legacy, [[1]]).producer_parallel)
        source = PoolPDParallelConfig(8)
        hit = self.request("hit", source)
        self.assertEqual(scheduler.get_num_new_matched_tokens(hit, 2), (0, False))
        blocks = SimpleNamespace(get_block_ids=lambda: [[1]])
        scheduler.update_state_after_alloc(hit, blocks, 0)
        self.assertEqual(scheduler.releases["hit"].producer_parallel, source)

    def test_glm_pcp_logical_schema_admits_stateful_mtp_and_checks_local_hits(self):
        scheduler = self.scheduler_type(
            MagicMock(),
            local_tp=2,
            store_tp=4,
            need_truncate=True,
            mtp_tokens=3,
            transfer_mtp=True,
            handoff_schema="D-physical",
            pcp_compatible=True,
            pcp_handoff_schema="logical",
        )
        blocks = SimpleNamespace(get_block_ids=lambda: [[1]], get_unhashed_block_ids_all_groups=lambda: [[1]])
        for size, local in ((2, 0), (3, 2)):
            source = PoolPDParallelConfig(4, size)
            req = self.request(f"glm{size}", source)
            req.kv_transfer_params.update(
                pool_pd_protocol=scheduler.handoff_protocol,
                pool_pd_mtp_tokens=3,
                pool_pd_schema=f"P-physical-pcp{size}",
                pool_pd_pcp_schema="logical",
            )
            self.assertEqual(scheduler.get_num_new_matched_tokens(req, local), (2 - local, local == 0))
            scheduler.update_state_after_alloc(req, blocks, 2 - local)
            pending = scheduler.receives if local == 0 else scheduler.releases
            self.assertEqual(pending[req.request_id].producer_parallel, source)
            self.assertIsNone(pending[req.request_id].load_error)
        for wrong in (None, "different-components"):
            req = self.request("bad", PoolPDParallelConfig(4, 2))
            req.kv_transfer_params.update(
                pool_pd_protocol=scheduler.handoff_protocol,
                pool_pd_mtp_tokens=3,
                pool_pd_pcp_schema=wrong,
            )
            with self.subTest(schema=wrong), self.assertRaisesRegex(ValueError, "matching registered"):
                scheduler.get_num_new_matched_tokens(req, 2)
        req.kv_transfer_params["pool_pd_pcp_schema"] = "logical"
        del req.kv_transfer_params["pool_pd_parallel"]
        with self.assertRaisesRegex(ValueError, "producer parallel"):
            scheduler.get_num_new_matched_tokens(req, 2)

    def test_glm_pcp_producer_emits_both_physical_and_logical_schemas(self):
        scheduler = self.scheduler_type(
            MagicMock(),
            local_tp=4,
            parallel_config=PoolPDParallelConfig(4, 2),
            handoff_schema="physical",
            need_truncate=True,
            transfer_mtp=True,
            mtp_tokens=3,
            pcp_compatible=True,
            pcp_handoff_schema="logical",
        )
        req = self.request("p")
        req.status, req.kv_transfer_params = "finished", {"do_remote_decode": True}
        scheduler.tail_scheduled.add("p")
        _, params = scheduler.request_finished(req, [[1]])
        self.assertEqual(params["pool_pd_pcp_schema"], "logical")
        self.assertEqual(params["pool_pd_schema"], "physical")
        self.assertEqual(params["pool_pd_mtp_tokens"], 3)

    def test_finished_and_preempted_requests_release_only_their_snapshots(self):
        scheduler = self.scheduler_type(MagicMock(), local_tp=4, store_tp=8)
        source = PoolPDParallelConfig(8)
        for rid in ("finished", "preempted", "active"):
            scheduler.get_num_new_matched_tokens(self.request(rid, source), 0)
        scheduler.pool.build_connector_meta.return_value = SimpleNamespace(requests=[])
        output = SimpleNamespace(
            finished_req_ids={"finished"}, preempted_req_ids={"preempted"}, num_scheduled_tokens={}
        )
        scheduler.build_connector_meta(output)
        self.assertEqual(scheduler.producer_parallel, {"active": source})
        # A rescheduled request gets its current handoff, not its prior source.
        replacement = PoolPDParallelConfig(8, interleave_size=128)
        scheduler.get_num_new_matched_tokens(self.request("preempted", replacement), 0)
        self.assertEqual(scheduler.producer_parallel["preempted"], replacement)


if __name__ == "__main__":
    unittest.main()

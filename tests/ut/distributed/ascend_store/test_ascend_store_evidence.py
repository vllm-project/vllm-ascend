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
"""Structured KV recovery evidence producer for AscendStore (repair policy).

The producer contract: real blockwise store-GET outcomes are mapped, per
attempt and per transfer generation, into the structured failure reports
and terminal per-rank attestations the v1 scheduler's evidence gates
consume (kv_load_failure_policy="repair"). Drives the REAL blockwise load
paths (KVPoolWorker.start_load_kv sync and KVCacheStoreRecvingThread async)
with realistic per-key AscendStore result semantics (mooncake: int >= 0
success, < 0 failure e.g. OBJECT_NOT_FOUND -704, FILE_READ_FAIL -1102;
memcache: 0 ok / !=0 fail; yuanrong: 0 ok / 1 fail; None = the backend
caught an exception => whole batch failed), the real EvidenceBuffer
lifecycle, and the real worker getters.

Scheduler-distinguishable states pinned by these tests:
(1) fully healthy transfer; (2) completed with known failures;
(3) incomplete; (4) missing rank evidence; (5) stale results.
Each test names the state(s) it pins.
"""

import threading
import unittest
from unittest.mock import MagicMock, patch

# isort: off
import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

# The PR1-3 evidence contract classes. Under the mocked-vllm UT
# environment the real dataclasses are injected by the helper below with
# the VERBATIM v1 semantics (well_formed / certifies_content), so the
# accounting arithmetic this suite pins matches the real battery. Under a
# real PR1-3 core the classes are already present and identical.
import tests.ut.distributed.ascend_store._evidence_contract as _contract  # noqa: E402

_contract.install()

# isort: on
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.evidence import (  # noqa: E402
    AscendStoreAttemptEvidence,
    EvidenceBuffer,
    contract_available,
    evidence_enabled,
    validate_evidence_certification,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.kv_transfer import (  # noqa: E402
    KVCacheStoreRecvingThread,
    record_failed_blocks,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (  # noqa: E402
    AscendConnectorMetadata,
    ChunkedTokenDatabase,
    KeyMetadata,
    LoadSpec,
    ReqMeta,
)

BLOCK = 16
LAYERS = 4
N_BLOCKS = 4
TOKEN_LEN = N_BLOCKS * BLOCK

# Realistic per-key AscendStore result codes.
RC_OBJECT_NOT_FOUND = -704  # mooncake: key absent (missing object)
RC_FILE_READ_FAIL = -1102  # mooncake: EIO-class disk read failure


class RcStore:
    """Returns caller-configured per-key rc lists from the batch GET,
    one consumed list per call (realistic per-key semantics). None is
    returned when the configured entry is None (backend exception).
    """

    def __init__(self, rcs):
        self.rcs = list(rcs)
        self.get_calls = []

    def set_device(self):
        pass

    def register_buffer(self, ptrs, lengths):
        pass

    def get(self, keys, addrs, sizes):
        self.get_calls.append(list(keys))
        out = self.rcs[: len(keys)]
        self.rcs = self.rcs[len(keys) :]
        if out and out[0] is None:
            return None
        return out


class ExplodingStore:
    def set_device(self):
        pass

    def register_buffer(self, ptrs, lengths):
        pass

    def get(self, keys, addrs, sizes):
        raise RuntimeError("store exploded")


def make_attempt(req_id="r1", gen=1, layers=LAYERS, block_size=BLOCK, extent=TOKEN_LEN, mode="content"):
    return AscendStoreAttemptEvidence(
        req_id=req_id,
        transfer_generation=gen,
        num_layers=layers,
        block_size=block_size,
        restored_extent=extent,
        certification_mode=mode,
    )


def fill_attempt(ev, n=N_BLOCKS, failed=()):
    """Mark n expected blocks (physical ids 100+idx), fail the given
    logical indices, load the rest."""
    for i in range(n):
        ev.note_expected_block(i)
        ev.block_ids[i] = 100 + i
        ev.note_block_outcome(i, i not in failed)
    return ev


class TestAttemptEvidenceAccounting(unittest.TestCase):
    """Cell accounting, report geometry, certification honesty."""

    def test_healthy_attempt_attestation_is_complete_and_certified(self):
        # [1] fully healthy transfer: expected == loaded, failed == 0.
        ev = fill_attempt(make_attempt())
        ev.finalize()
        att = ev.to_attestation()
        self.assertTrue(att.terminal)
        self.assertTrue(att.well_formed())
        self.assertTrue(att.certifies_content())
        self.assertEqual(att.expected_objects, N_BLOCKS * LAYERS)
        self.assertEqual(att.loaded_objects, N_BLOCKS * LAYERS)
        self.assertEqual(att.failed_objects, 0)
        self.assertEqual(att.certified_objects, att.loaded_objects)
        self.assertEqual(att.transfer_generation, 1)

    def test_missing_object_single_region_report(self):
        # [2] completed with known failures: exactly one failed block.
        ev = fill_attempt(make_attempt(), failed=(2,))
        ev.finalize()
        att = ev.to_attestation()
        rep = ev.to_failure_report()
        self.assertTrue(att.well_formed())
        # Reconciliation: failed == one block x all layers.
        self.assertEqual(att.failed_objects, 1 * LAYERS)
        self.assertEqual(att.loaded_objects, 3 * LAYERS)
        self.assertEqual(rep.failed_block_ids, [102])
        self.assertEqual(rep.token_span, (32, 48))
        self.assertEqual(rep.rollback_boundary, 32)  # contiguous prefix
        self.assertEqual(rep.observed_failed_layers, list(range(LAYERS)))
        self.assertEqual(rep.restored_extent, TOKEN_LEN)
        self.assertEqual(rep.transfer_generation, 1)
        self.assertTrue(rep.healthy_above_span)

    def test_hole_below_failure_forces_full_recompute_rollback(self):
        # [2] a never-loaded block below the failure is a hole: rollback 0.
        ev = make_attempt()
        for i in range(N_BLOCKS):
            ev.note_expected_block(i)
            ev.block_ids[i] = 100 + i
        ev.note_block_outcome(0, True)
        # block 1 never loaded (e.g. masked out): not in loaded set
        ev.note_block_outcome(2, False)
        ev.note_block_outcome(3, True)
        ev.finalize()
        rep = ev.to_failure_report()
        self.assertEqual(rep.rollback_boundary, 0)

    def test_report_preserves_local_prefix_before_external_failure(self):
        # [2] mixed local+external hit: blocks below the attempt's delta
        # start are the request's LOCAL prefix (vllm_cached_tokens), never
        # enumerated as external blocks. The logical indices are
        # request-absolute, so the failure geometry lands above the local
        # prefix and the rollback keeps the healthy local blocks (plus the
        # contiguously loaded external blocks) outside the repair write set
        # -- mirroring the upstream mooncake producer's local-prefix fix.
        local_prefix_blocks = 2
        ev = make_attempt(extent=6 * BLOCK)
        for i in range(local_prefix_blocks, 6):
            ev.note_expected_block(i)
            ev.block_ids[i] = 100 + i
        ev.note_block_outcome(local_prefix_blocks, True)
        ev.note_block_outcome(local_prefix_blocks + 1, False)
        for i in range(local_prefix_blocks + 2, 6):
            ev.note_block_outcome(i, True)
        ev.finalize()
        rep = ev.to_failure_report()
        att = ev.to_attestation()
        self.assertIsNotNone(rep)
        self.assertEqual(rep.token_span, (3 * BLOCK, 4 * BLOCK))
        self.assertEqual(rep.rollback_boundary, 3 * BLOCK)
        self.assertEqual(rep.failed_block_ids, [103])
        self.assertEqual(rep.restored_extent, 6 * BLOCK)
        # Attestation cells cover the EXTERNAL set only: 4 blocks x layers.
        self.assertEqual(att.expected_objects, 4 * LAYERS)
        self.assertEqual(att.failed_objects, 1 * LAYERS)
        self.assertTrue(att.well_formed())

    def test_multi_block_failure_not_representable(self):
        # [2] v1 supports exactly one region: no report, honest attestation.
        ev = fill_attempt(make_attempt(), failed=(0, 3))
        ev.finalize()
        self.assertIsNone(ev.to_failure_report())
        att = ev.to_attestation()
        self.assertEqual(att.failed_objects, 2 * LAYERS)
        self.assertTrue(att.well_formed())

    def test_unaligned_final_block_not_representable(self):
        # [2] restored_extent inside the failed block's span: padding would
        # claim content the attempt never vouched for.
        ev = fill_attempt(make_attempt(extent=50), failed=(3,))
        ev.finalize()
        self.assertIsNone(ev.to_failure_report())

    def test_non_terminal_attempt_never_reports(self):
        # [3] incomplete: no terminal attestation is emitted (stays buffered).
        ev = fill_attempt(make_attempt(), failed=(1,))
        att = ev.to_attestation()
        self.assertFalse(att.terminal)
        self.assertTrue(att.well_formed())

    def test_failed_block_without_physical_id_not_representable(self):
        # [4] a failed block Core cannot map to the request's table.
        ev = fill_attempt(make_attempt(), failed=(1,))
        del ev.block_ids[1]
        ev.finalize()
        self.assertIsNone(ev.to_failure_report())

    def test_certification_none_fails_closed(self):
        # [2] honest "we could not verify" never certifies content.
        ev = fill_attempt(make_attempt(mode="none"))
        ev.finalize()
        att = ev.to_attestation()
        self.assertEqual(att.certification, "none")
        self.assertEqual(att.certified_objects, 0)
        self.assertFalse(att.certifies_content())
        rep_shape = fill_attempt(make_attempt(mode="none"), failed=(1,))
        rep_shape.finalize()
        rep = rep_shape.to_failure_report()
        self.assertFalse(rep.healthy_above_span)

    def test_sha256_mode_rejected_at_configuration(self):
        with self.assertRaises(ValueError):
            validate_evidence_certification("sha256")
        self.assertEqual(validate_evidence_certification("none"), "none")
        self.assertEqual(validate_evidence_certification("content"), "content")

    def test_vacuous_attempt_never_certifies(self):
        # [4] expected set empty: no object to vouch for.
        ev = make_attempt()
        ev.finalize()
        att = ev.to_attestation()
        self.assertEqual(att.expected_objects, 0)
        self.assertFalse(att.certifies_content())

    def test_unattempted_tail_is_expected_and_failed(self):
        # The attempt promised blocks 0..3 but only blocks 0..2 produced a
        # GET (the tail key was not attempted). The expected set still covers
        # the promise, the tail is failed (never silently dropped from the
        # expected set), and no report is invented for a block with no
        # captured physical id -- the scheduler fails the delivery closed.
        ev = make_attempt()
        fill_attempt(ev, n=3)
        ev.note_promised_range(0, 4)
        ev.finalize()
        att = ev.to_attestation()
        self.assertTrue(att.well_formed())
        self.assertEqual(att.expected_objects, 4 * LAYERS)
        self.assertEqual(att.loaded_objects, 3 * LAYERS)
        self.assertEqual(att.failed_objects, LAYERS)
        self.assertIsNone(ev.to_failure_report())


class TestEvidenceBufferGenerations(unittest.TestCase):
    """Generation isolation and cleanup."""

    def _buffered(self, gen, terminal=False):
        ev = make_attempt(gen=gen)
        ev.terminal = terminal
        return ev

    def test_stale_generation_registration_rejected(self):
        # [5] stale results: an old attempt's late registration cannot
        # clobber the current attempt's evidence.
        buf = EvidenceBuffer()
        buf.start_attempt(self._buffered(2))
        buf.start_attempt(self._buffered(1))
        self.assertEqual(buf.get_attempt("r1").transfer_generation, 2)

    def test_identityless_registration_cannot_replace_identified(self):
        buf = EvidenceBuffer()
        buf.start_attempt(self._buffered(3))
        buf.start_attempt(self._buffered(None))
        self.assertEqual(buf.get_attempt("r1").transfer_generation, 3)

    def test_terminal_evidence_survives_newer_inflight_attempt(self):
        # [1/5] drain both: the older terminal attempt's evidence is kept.
        buf = EvidenceBuffer()
        buf.start_attempt(self._buffered(1, terminal=True))
        buf.start_attempt(self._buffered(2))
        drained = buf.drain_terminal()
        self.assertEqual({e.transfer_generation for e in drained}, {1})
        self.assertEqual(buf.get_attempt("r1").transfer_generation, 2)

    def test_drop_releases_request(self):
        # [3] cancellation: preempted requests leave no stale evidence.
        buf = EvidenceBuffer()
        buf.start_attempt(self._buffered(1))
        buf.drop("r1")
        self.assertIsNone(buf.get_attempt("r1"))

    def test_drop_if_identity_is_identity_aware(self):
        # [4] a crashed handler drops only its own attempt's entry, never
        # a newer attempt's registered evidence.
        buf = EvidenceBuffer()
        buf.start_attempt(self._buffered(2))
        buf.drop_if_identity("r1", 1)  # old identity: no-op
        self.assertIsNotNone(buf.get_attempt("r1"))
        buf.drop_if_identity("r1", None)  # identity-less: no-op on 2
        self.assertIsNotNone(buf.get_attempt("r1"))
        buf.drop_if_identity("r1", 2)  # own identity: dropped
        self.assertIsNone(buf.get_attempt("r1"))

    def test_concurrent_attempts_kept_separate(self):
        # [1/2] concurrent requests cannot mix evidence.
        buf = EvidenceBuffer()
        ev_a = fill_attempt(make_attempt(req_id="r-a", gen=1))
        ev_b = fill_attempt(make_attempt(req_id="r-b", gen=2), failed=(0,))
        buf.start_attempt(ev_a)
        buf.start_attempt(ev_b)
        ev_a.finalize()
        ev_b.finalize()
        drained = buf.drain_terminal()
        by_req = {e.req_id: e for e in drained}
        self.assertEqual(by_req["r-a"].failed_cells, 0)
        self.assertEqual(by_req["r-b"].failed_cells, LAYERS)

    def test_terminal_registration_preserves_terminal_existing(self):
        # [review F-1] existing TERMINAL + incoming TERMINAL: the old code
        # silently overwrote the completed evidence. Both attempts must
        # survive -- each in its own channel -- and one drain delivers both.
        buf = EvidenceBuffer()
        old = self._buffered(1, terminal=True)
        buf.start_attempt(old)
        new = self._buffered(2, terminal=True)
        buf.start_attempt(new)
        self.assertIs(buf.get_attempt("r1"), new)
        drained = buf.drain_terminal()
        self.assertEqual({e.transfer_generation for e in drained}, {1, 2})
        self.assertIsNone(buf.get_attempt("r1"))

    def test_nonterminal_existing_replaced_by_terminal_incoming(self):
        # [review F-1] existing NON-TERMINAL + incoming TERMINAL: the old
        # entry holds no completed evidence (its generation is superseded
        # and can no longer authorize anything); replacement loses nothing.
        buf = EvidenceBuffer()
        old = self._buffered(1)
        buf.start_attempt(old)
        new = self._buffered(2, terminal=True)
        buf.start_attempt(new)
        self.assertIs(buf.get_attempt("r1"), new)
        drained = buf.drain_terminal()
        self.assertEqual({e.transfer_generation for e in drained}, {2})

    def test_stale_terminal_registration_not_preserved(self):
        # [review F-1, stale guard] an OLDER generation registering after a
        # NEWER one is rejected BEFORE the preserve branch: the stale
        # attempt must not sneak into the drain-ready list either.
        buf = EvidenceBuffer()
        buf.start_attempt(self._buffered(2))
        buf.start_attempt(self._buffered(1, terminal=True))
        self.assertEqual(buf.get_attempt("r1").transfer_generation, 2)
        self.assertEqual(buf.drain_terminal(), [])

    def test_identityless_terminal_cannot_replace_identified(self):
        # [review F-1, identity guard] an identity-less attempt never
        # replaces an identified one -- even when the incoming is terminal
        # and the identified entry is the one being protected.
        buf = EvidenceBuffer()
        buf.start_attempt(self._buffered(3, terminal=True))
        buf.start_attempt(self._buffered(None, terminal=True))
        self.assertEqual(buf.get_attempt("r1").transfer_generation, 3)
        drained = buf.drain_terminal()
        self.assertEqual({e.transfer_generation for e in drained}, {3})

    def test_repeated_preserves_all_delivered_by_single_drain(self):
        # [review F-1, accumulation edge] multiple terminal generations
        # displaced before a drain all reach that one drain; the live slot
        # keeps only the newest (non-terminal) attempt.
        buf = EvidenceBuffer()
        buf.start_attempt(self._buffered(1, terminal=True))
        buf.start_attempt(self._buffered(2, terminal=True))
        buf.start_attempt(self._buffered(3))
        drained = buf.drain_terminal()
        self.assertEqual({e.transfer_generation for e in drained}, {1, 2})
        self.assertEqual(buf.get_attempt("r1").transfer_generation, 3)

    def test_drain_delivers_each_attempt_exactly_once(self):
        # [review F-1, exactly-once] the second drain returns nothing:
        # a preserved attempt lives in exactly one container, and the
        # drain empties both -- no double delivery of reports or
        # attestations is possible.
        buf = EvidenceBuffer()
        first = self._buffered(1, terminal=True)
        buf.start_attempt(first)
        buf.start_attempt(self._buffered(2, terminal=True))
        drained_once = buf.drain_terminal()
        drained_again = buf.drain_terminal()
        self.assertEqual(len(drained_once), 2)
        self.assertEqual(len({id(e) for e in drained_once}), 2)
        self.assertEqual(drained_again, [])
        self.assertIsNone(buf.get_attempt("r1"))

    def test_preserved_evidence_keeps_own_generation_for_partition(self):
        # [review F-1, no stale certification] the preserved attempt keeps
        # its OWN generation (never inherits the newer one), so the
        # scheduler's identity partition can drop it as stale and only the
        # current generation's evidence can certify anything.
        buf = EvidenceBuffer()
        old = fill_attempt(make_attempt(gen=1))
        old.finalize()
        buf.start_attempt(old)
        new = fill_attempt(make_attempt(gen=2))
        new.finalize()
        buf.start_attempt(new)
        drained = buf.drain_terminal()
        by_gen = {e.transfer_generation: e for e in drained}
        self.assertEqual(set(by_gen), {1, 2})
        current_gen = 2
        current = by_gen[current_gen]
        att = current.to_attestation()
        self.assertTrue(att.terminal and att.certifies_content())
        stale_att = by_gen[1].to_attestation()
        self.assertEqual(stale_att.transfer_generation, 1)
        # Core's partition rule (scheduler identity check): only evidence
        # whose generation equals the request's latest attempt counts.
        self.assertEqual(
            [e for e in drained if e.transfer_generation == current_gen],
            [current],
        )


class TestEvidenceGates(unittest.TestCase):
    """Activation gates: everything except the exact supported layout keeps
    the legacy flat channels (#9701) untouched."""

    def _ok_kwargs(self):
        return dict(
            contract_importable=True,
            num_prefix_cacheable_groups=1,
            num_kv_cache_groups=1,
            use_hybrid=False,
            use_layerwise=False,
        )

    def test_only_repair_policy_activates(self):
        kw = self._ok_kwargs()
        self.assertTrue(evidence_enabled("repair", **kw))
        for policy in ("fail", "recompute", None):
            self.assertFalse(evidence_enabled(policy, **kw))

    def test_unsupported_layouts_stay_off(self):
        kw = self._ok_kwargs()
        for overrides in (
            {"use_layerwise": True},
            {"tp_mismatch": True},
            {"use_kvpp": True},
            {"use_hybrid": True},
            {"group_uses_align_state": True},
            {"num_kv_cache_groups": 2},
            {"num_prefix_cacheable_groups": 2},
            {"dcp_size": 2},
            {"pcp_size": 2},
            {"pp_size": 2},
        ):
            with self.subTest(overrides=overrides):
                self.assertFalse(evidence_enabled("repair", **{**kw, **overrides}))

    def test_explicit_repair_without_contract_fails_closed(self):
        # An EXPLICIT repair policy against a Core without the structured
        # evidence contract must fail closed at init, never silently fall
        # back to flat channels that cannot prove content identity.
        kw = self._ok_kwargs()
        kw["contract_importable"] = False
        with self.assertRaises(RuntimeError) as ctx:
            evidence_enabled("repair", **kw)
        self.assertIn("repair", str(ctx.exception))
        self.assertIn("evidence contract", str(ctx.exception))

    def test_default_policies_ignore_missing_contract(self):
        # The default fail/recompute policies import and run against a Core
        # without the contract: no raise, evidence stays off (legacy flat).
        kw = self._ok_kwargs()
        kw["contract_importable"] = False
        for policy in ("fail", "recompute", None):
            with self.subTest(policy=policy):
                self.assertFalse(evidence_enabled(policy, **kw))

    def test_contract_available_matches_environment(self):
        # Under this suite the stand-in contract is installed, so the
        # import guard sees a usable contract.
        self.assertTrue(contract_available())

    def test_worker_wiring_uses_contract_availability(self):
        """The pool worker's evidence activation must follow the actual
        contract availability (not a hardcoded True): an explicit repair
        policy without the contract fails closed at worker init, while the
        default fail/recompute policies still construct with the legacy
        flat failure channels.
        """
        from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
        from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import (
            pool_worker as pw_mod,
        )

        with patch.object(pw_mod, "contract_available", return_value=False):
            with self.assertRaises(RuntimeError):
                make_worker(
                    self,
                    kv_role="kv_consumer",
                    extra_config={"backend": "mooncake", "load_async": False},
                    num_hidden_layers=LAYERS,
                    kv_load_failure_policy="repair",
                )
            for policy in ("fail", "recompute"):
                with self.subTest(policy=policy):
                    worker = make_worker(
                        self,
                        kv_role="kv_consumer",
                        extra_config={"backend": "mooncake", "load_async": False},
                        num_hidden_layers=LAYERS,
                        kv_load_failure_policy=policy,
                    )
                    self.assertIsNone(worker.evidence_buffer)


class _WorkerHarnessMixin:
    """Builds a blockwise KVPoolWorker with the evidence path ACTIVE."""

    def _make_evidence_worker(self, extra_config=None):
        from tests.ut.distributed.ascend_store.test_pool_worker import make_worker

        worker = make_worker(
            self,  # type: ignore[arg-type]
            kv_role="kv_consumer",
            extra_config={"backend": "mooncake", "load_async": False, **(extra_config or {})},
            num_hidden_layers=LAYERS,
            kv_load_failure_policy="repair",
        )
        worker.kv_cache_config = None
        worker.m_store = MagicMock()
        return worker

    def _req(self, req_id="r1", gen=1, n=N_BLOCKS):
        load_spec = LoadSpec(
            vllm_cached_tokens=0,
            kvpool_cached_tokens=n * BLOCK,
            can_load=True,
            transfer_generation=gen,
        )
        return ReqMeta(
            req_id=req_id,
            token_len_chunk=n * BLOCK,
            block_ids=[100 + i for i in range(n)],
            block_hashes=[f"h{i}" for i in range(n)],
            load_spec=load_spec,
        )

    def _meta(self, reqs):
        meta = AscendConnectorMetadata(set(), set())
        for req in reqs:
            meta.add_request(req)
        return meta


class TestSyncLoadEvidence(_WorkerHarnessMixin, unittest.TestCase):
    """KVPoolWorker.start_load_kv (sync blockwise path) with an active
    evidence path: realistic GET result folding and flat-channel
    suppression."""

    def test_healthy_sync_load_attests_and_suppresses_flat_channel(self):
        # [1] healthy transfer: terminal attestation, no invalid blocks.
        worker = self._make_evidence_worker()
        self.assertIsNotNone(worker.evidence_buffer)
        worker.m_store.get = MagicMock(return_value=[0] * N_BLOCKS)
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        worker.start_load_kv(self._meta([self._req()]))
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())
        self.assertEqual(worker.get_load_failure_reports(), [])
        attestations = worker.get_load_attestations()
        self.assertEqual(len(attestations), 1)
        att = attestations[0]
        self.assertTrue(att.terminal and att.well_formed())
        self.assertEqual(att.loaded_objects, N_BLOCKS * LAYERS)
        self.assertEqual(att.failed_objects, 0)
        # Drained exactly once.
        self.assertEqual(worker.get_load_attestations(), [])

    def test_missing_object_sync_load_single_region_report(self):
        # [2] one object missing: report names the block, all layers.
        worker = self._make_evidence_worker()
        worker.m_store.get = MagicMock(return_value=[0, 0, RC_OBJECT_NOT_FOUND, 0])
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        worker.start_load_kv(self._meta([self._req()]))
        # Flat channel suppressed under the evidence path.
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())
        (report,) = worker.get_load_failure_reports()
        self.assertEqual(report.failed_block_ids, [102])
        self.assertEqual(report.token_span, (32, 48))
        self.assertEqual(report.rollback_boundary, 32)
        (att,) = worker.get_load_attestations()
        self.assertEqual(att.failed_objects, LAYERS)

    def test_whole_batch_exception_fails_all_expected_blocks(self):
        # [3] backend caught an exception: every expected block failed;
        # unrepresentable (multi-block) -> no report; flat channel
        # suppressed.
        worker = self._make_evidence_worker()
        worker.m_store.get = MagicMock(return_value=None)
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        worker.start_load_kv(self._meta([self._req()]))
        self.assertEqual(worker.get_load_failure_reports(), [])
        (att,) = worker.get_load_attestations()
        self.assertEqual(att.failed_objects, N_BLOCKS * LAYERS)
        self.assertEqual(att.loaded_objects, 0)
        self.assertTrue(att.well_formed())
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())

    def test_sync_unattempted_tail_fails_closed(self):
        # A claimed tail block with no hashed key is not attempted: it stays
        # in the expected set as failed, so the attestation cannot look
        # healthy and no report is invented for it.
        worker = self._make_evidence_worker()
        worker.m_store.get = MagicMock(return_value=[0] * (N_BLOCKS - 1))
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        req = self._req()
        req.block_hashes = req.block_hashes[:-1]
        worker.start_load_kv(self._meta([req]))
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())
        self.assertEqual(worker.get_load_failure_reports(), [])
        (att,) = worker.get_load_attestations()
        self.assertTrue(att.well_formed())
        self.assertEqual(att.expected_objects, N_BLOCKS * LAYERS)
        self.assertEqual(att.loaded_objects, (N_BLOCKS - 1) * LAYERS)
        self.assertEqual(att.failed_objects, LAYERS)

    def test_whole_batch_exception_with_partial_hash_hits_keeps_the_evidence_fold(self):
        # [3'] main's fine-grained prefix matching (#21167) turns on
        # enable_partial_hash_hits and widens the flat whole-batch predicate;
        # the evidence path folds the failure before that predicate runs.
        worker = self._make_evidence_worker()
        worker.enable_partial_hash_hits = True
        worker.m_store.get = MagicMock(return_value=None)
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        worker.start_load_kv(self._meta([self._req()]))
        self.assertEqual(worker.get_load_failure_reports(), [])
        self.assertEqual(worker.get_block_ids_with_load_errors(), set())
        (att,) = worker.get_load_attestations()
        self.assertEqual(att.failed_objects, N_BLOCKS * LAYERS)
        self.assertTrue(att.well_formed())

    def test_corrupted_object_same_fold_as_missing(self):
        # [2] EIO-class rc on one key: identical single-region fold.
        worker = self._make_evidence_worker()
        worker.m_store.get = MagicMock(return_value=[RC_FILE_READ_FAIL, 0, 0, 0])
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        worker.start_load_kv(self._meta([self._req()]))
        (report,) = worker.get_load_failure_reports()
        self.assertEqual(report.failed_block_ids, [100])
        self.assertEqual(report.rollback_boundary, 0)  # first block failed

    def test_multiple_requests_one_step_drain_both(self):
        # [1/2] multiple GET batches: per-request attempts stay separate.
        worker = self._make_evidence_worker()
        worker.m_store.get = MagicMock(side_effect=[[0] * N_BLOCKS, [0, 0, 0, RC_OBJECT_NOT_FOUND]])
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        worker.start_load_kv(
            self._meta(
                [
                    self._req(req_id="r-a", gen=1),
                    self._req(req_id="r-b", gen=2),
                ]
            )
        )
        reports = worker.get_load_failure_reports()
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0].request_id, "r-b")
        self.assertEqual(len(worker.get_load_attestations()), 2)

    def test_retry_success_new_generation(self):
        # [5->1] retry with a NEW generation succeeds: the old attempt's
        # evidence is superseded, the new one attests healthy.
        worker = self._make_evidence_worker()
        worker.m_store.get = MagicMock(side_effect=[[0, 0, RC_OBJECT_NOT_FOUND, 0], [0] * N_BLOCKS])
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        worker.start_load_kv(self._meta([self._req(gen=1)]))
        (rep1,) = worker.get_load_failure_reports()
        worker.get_load_attestations()
        self.assertEqual(rep1.transfer_generation, 1)
        worker.start_load_kv(self._meta([self._req(gen=2)]))
        self.assertEqual(worker.get_load_failure_reports(), [])
        (att2,) = worker.get_load_attestations()
        self.assertEqual(att2.transfer_generation, 2)
        self.assertEqual(att2.failed_objects, 0)

    def test_retry_failure_new_generation_fresh_failure(self):
        # [2] a genuine repeated failure carries a NEW generation.
        worker = self._make_evidence_worker()
        worker.m_store.get = MagicMock(side_effect=[[RC_OBJECT_NOT_FOUND, 0, 0, 0], [RC_OBJECT_NOT_FOUND, 0, 0, 0]])
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        worker.start_load_kv(self._meta([self._req(gen=1)]))
        (rep1,) = worker.get_load_failure_reports()
        worker.get_load_attestations()
        worker.start_load_kv(self._meta([self._req(gen=2)]))
        (rep2,) = worker.get_load_failure_reports()
        self.assertEqual(rep2.transfer_generation, 2)
        self.assertEqual(rep1.transfer_generation, 1)

    def test_get_finished_drops_preempted_and_finished_evidence(self):
        # [3] cancellation/preemption cleanup: finished and preempted
        # requests leave no stale buffered evidence.
        worker = self._make_evidence_worker()
        ev = make_attempt(gen=1)
        worker.evidence_buffer.start_attempt(ev)
        # An unrelated finished request and the evidence-holding request
        # both being preempted must drop the buffered evidence.
        meta = AscendConnectorMetadata(preempted_req_ids={"r1", "r2"}, loading_req_ids=set())
        worker.get_finished({"r3"}, meta)
        self.assertIsNone(worker.evidence_buffer.get_attempt("r1"))

    def test_no_identity_attempt_keeps_flat_channel(self):
        # [4] a load spec without a generation (unscheduled attempt)
        # never enters the evidence path: the flat channel owns it.
        worker = self._make_evidence_worker()
        worker.m_store.get = MagicMock(return_value=[RC_OBJECT_NOT_FOUND, 0, 0, 0])
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        worker.start_load_kv(self._meta([self._req(gen=None)]))
        self.assertEqual(worker.get_block_ids_with_load_errors(), {100})
        self.assertEqual(worker.get_load_failure_reports(), [])
        self.assertEqual(worker.get_load_attestations(), [])

    def test_memcache_backend_forced_none_certification(self):
        # [2] the memcache store exposes no service-side write-once
        # binding (client-side exists-filter only; no atomic-visibility
        # contract on the blockwise put), so it can never claim "content"
        # -- underclaim rather than overclaim.
        worker = self._make_evidence_worker(extra_config={"backend": "memcache", "evidence_certification": "content"})
        self.assertIsNotNone(worker.evidence_buffer)
        self.assertEqual(worker._evidence_certification, "none")

    def test_yuanrong_backend_forced_none_certification(self):
        # [2] yuanrong re-PUTs unconditionally: binding not write-once.
        worker = self._make_evidence_worker(extra_config={"backend": "yuanrong", "evidence_certification": "content"})
        self.assertIsNotNone(worker.evidence_buffer)
        self.assertEqual(worker._evidence_certification, "none")

    def test_mooncake_backend_keeps_configured_content(self):
        # [2] the mooncake store carries the documented store-trust
        # assumption (same wrapper and claim as the upstream producer).
        worker = self._make_evidence_worker()  # backend: mooncake
        self.assertEqual(worker._evidence_certification, "content")

    def test_gate_reads_current_tp_mismatch_state(self):
        # [F-4] the gate must observe the CURRENT tp_mismatch state (set by
        # _init_key_head_config BEFORE the gate runs in __init__): a
        # tp_mismatch worker under the repair policy must come up with the
        # evidence path OFF -- the flat channels own the outcome.
        worker = self._make_evidence_worker()
        self.assertIsNotNone(worker.evidence_buffer)
        worker.tp_mismatch = True
        worker._init_evidence_path(worker.vllm_config, False)
        self.assertIsNone(worker.evidence_buffer)
        self.assertEqual(worker._evidence_certification, "none")

    def test_missing_num_hidden_layers_refuses_loudly(self):
        # [F-5] the evidence layer count is the TARGET model's
        # hf_config.num_hidden_layers -- the exact bound Core's report
        # battery enforces. A model config that lacks the attribute cannot
        # produce honest evidence: a fallback to the worker's own
        # num_layers would count EAGLE/MTP draft layers and every report
        # would be rejected as malformed (fail-closed but confusing).
        # Refuse loudly instead.
        from tests.ut.distributed.ascend_store.test_pool_worker import make_worker

        # The shared harness's hf_text_config is MagicMock(spec=[]): the
        # num_hidden_layers attribute is genuinely absent (no synthesized
        # fallback), which is exactly the unsupported-config shape.
        with self.assertRaises(ValueError) as ctx:
            make_worker(
                self,
                kv_role="kv_consumer",
                extra_config={"backend": "mooncake", "load_async": False},
                kv_load_failure_policy="repair",
            )
        self.assertIn("num_hidden_layers", str(ctx.exception))
        self.assertIn("repair", str(ctx.exception))


class TestAsyncLoadEvidence(_WorkerHarnessMixin, unittest.TestCase):
    """KVCacheStoreRecvingThread (async blockwise path) with an active
    evidence path."""

    def _make_thread(self, store):
        # PRODUCTION wiring (Phase-2 F-1): the recv thread receives a worker
        # ONLY on the tp_mismatch path, which the evidence gate refuses, so
        # an evidence-active deployment ALWAYS runs with worker=None. The
        # evidence accounting facts are the thread's EXPLICIT constructor
        # parameters -- never read through a worker object.
        db = ChunkedTokenDatabase([KeyMetadata("m", 0, 0, 0)], [BLOCK], None)
        db.set_group_buffers({0: [1000]}, {0: [BLOCK]}, group_num_layers={0: LAYERS})
        buf = EvidenceBuffer()
        thread = KVCacheStoreRecvingThread(
            m_store=store,
            token_database=db,
            block_size=BLOCK,
            tp_rank=0,
            ready_event=threading.Event(),
            invalid_block_ids=set(),
            invalid_block_ids_lock=threading.Lock(),
            evidence_buffer=buf,
            evidence_num_layers=LAYERS,
            evidence_certification="content",
        )
        return thread, buf

    def _req(self, req_id="r1", gen=1, n=None):  # type: ignore[override, arg-type]
        load_spec = LoadSpec(
            vllm_cached_tokens=0,
            kvpool_cached_tokens=TOKEN_LEN,
            can_load=True,
            transfer_generation=gen,
        )
        load_spec.token_len = TOKEN_LEN
        return ReqMeta(
            req_id=req_id,
            token_len_chunk=TOKEN_LEN,
            block_ids=[100 + i for i in range(N_BLOCKS)],
            block_hashes=[f"h{i}" for i in range(N_BLOCKS)],
            load_spec=load_spec,
        )

    def test_async_healthy_completion(self):
        # [1] healthy async: terminal attestation after the finished signal.
        store = RcStore([0] * N_BLOCKS)
        thread, buf = self._make_thread(store)
        thread.request_queue.put(self._req())
        thread._handle_request(self._req())
        self.assertIn("r1", thread.get_and_clear_finished_requests())
        (ev,) = buf.drain_terminal()
        att = ev.to_attestation()
        self.assertTrue(att.terminal)
        self.assertEqual(att.loaded_objects, N_BLOCKS * LAYERS)
        self.assertEqual(att.failed_objects, 0)

    def test_async_production_wiring_healthy_delivery_non_vacuous(self):
        # [1] E Phase-2 F-1 regression: the FULL production wiring. The recv
        # thread receives a worker ONLY on the tp_mismatch path, which the
        # evidence gate refuses -- so in every evidence-active deployment
        # the thread runs with worker=None and the accounting facts must
        # flow through the EXPLICIT constructor parameters. A healthy async
        # delivery must yield a NON-vacuous, certified terminal attestation:
        # Core's completeness gate counts only expected_objects >= 1 with
        # certifies_content() (E's b1-repro.py shape: blocks x 0 layers +
        # "none" never authorizes anything).
        worker = self._make_evidence_worker(extra_config={"load_async": True})
        worker.m_store.get = MagicMock(return_value=[0] * N_BLOCKS)
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        with patch.object(KVCacheStoreRecvingThread, "start", autospec=True) as start_mock:
            start_mock.side_effect = lambda thread: thread.ready_event.set()
            worker._start_kv_transfer_threads()
        thread = worker.kv_recv_thread
        self.assertIsNotNone(thread)
        self.assertIsNone(thread.worker)  # production: worker=None here
        self.assertEqual(thread._evidence_num_layers, LAYERS)
        self.assertEqual(thread._evidence_certification, "content")
        req = self._req()
        thread.request_queue.put(req)
        thread._handle_request(req)
        (ev,) = worker.evidence_buffer.drain_terminal()
        att = ev.to_attestation()
        self.assertTrue(att.terminal)
        self.assertEqual(att.expected_objects, N_BLOCKS * LAYERS)
        self.assertEqual(att.certified_objects, N_BLOCKS * LAYERS)
        self.assertEqual(att.certification, "content")
        self.assertTrue(att.certifies_content())

    def test_async_per_key_failure_report(self):
        # [2] missing object mid-batch: single-region report; the flat
        # channel stays untouched.
        store = RcStore([0, 0, RC_OBJECT_NOT_FOUND, 0])
        thread, buf = self._make_thread(store)
        thread.request_queue.put(self._req())
        thread._handle_request(self._req())
        (ev,) = buf.drain_terminal()
        rep = ev.to_failure_report()
        self.assertEqual(rep.failed_block_ids, [102])
        self.assertEqual(thread._invalid_block_ids, set())

    def test_async_whole_batch_exception_fails_all(self):
        # [3] backend exception: every expected block failed honestly.
        store = RcStore([None])
        thread, buf = self._make_thread(store)
        thread.request_queue.put(self._req())
        thread._handle_request(self._req())
        (ev,) = buf.drain_terminal()
        att = ev.to_attestation()
        self.assertEqual(att.failed_objects, N_BLOCKS * LAYERS)
        self.assertEqual(att.loaded_objects, 0)

    def test_async_unattempted_tail_fails_closed(self):
        # The async path accounts for the same complete promise: an
        # unattempted tail block is expected-and-failed, not omitted.
        store = RcStore([0] * (N_BLOCKS - 1))
        thread, buf = self._make_thread(store)
        req = self._req()
        req.block_hashes = req.block_hashes[:-1]
        thread.request_queue.put(req)
        thread._handle_request(req)
        (ev,) = buf.drain_terminal()
        att = ev.to_attestation()
        self.assertTrue(att.well_formed())
        self.assertEqual(att.expected_objects, N_BLOCKS * LAYERS)
        self.assertEqual(att.loaded_objects, (N_BLOCKS - 1) * LAYERS)
        self.assertEqual(att.failed_objects, LAYERS)
        self.assertIsNone(ev.to_failure_report())

    def test_async_exception_handler_drops_identity_matched_evidence(self):
        # [3/4] exception during cleanup: the crashed attempt's entry is
        # dropped; the delivery later fails closed on the missing
        # attestation, never by inheriting a fresh identity.
        store = ExplodingStore()
        thread, buf = self._make_thread(store)
        req = self._req(gen=5)
        try:
            thread.request_queue.put(req)
            # run() takes the item before dispatching it.
            assert thread.request_queue.get() is req
            thread._handle_request(req)
        except RuntimeError:
            thread._handle_request_exception(req)
        self.assertIsNone(buf.get_attempt("r1"))

    def test_async_crash_cannot_destroy_newer_attempt(self):
        # [5] late async completion of an older attempt must not clobber
        # the newer attempt's registered evidence.
        store = ExplodingStore()
        thread, buf = self._make_thread(store)
        old_req = self._req(gen=1)
        newer = make_attempt(gen=2)
        buf.start_attempt(newer)
        try:
            thread.request_queue.put(old_req)
            # run() takes the item before dispatching it.
            assert thread.request_queue.get() is old_req
            thread._handle_request(old_req)
        except RuntimeError:
            thread._handle_request_exception(old_req)
        self.assertEqual(buf.get_attempt("r1").transfer_generation, 2)

    def test_async_stale_evidence_cannot_clobber_newer_delivery(self):
        # [5] a stale terminal attempt registering AFTER a newer in-flight
        # attempt is rejected by the buffer.
        buf = EvidenceBuffer()
        newer = make_attempt(gen=2)
        buf.start_attempt(newer)
        old = fill_attempt(make_attempt(gen=1), failed=(1,))
        old.finalize()
        buf.start_attempt(old)  # late registration of a stale attempt
        current = buf.get_attempt("r1")
        self.assertEqual(current.transfer_generation, 2)
        self.assertFalse(current.terminal)

    def test_async_vacuous_attempt_finalizes_terminal(self):
        # [4] empty expected set: terminal but vacuous (never counts
        # toward the completeness gate).
        store = RcStore([])
        thread, buf = self._make_thread(store)
        load_spec = LoadSpec(
            vllm_cached_tokens=0,
            kvpool_cached_tokens=0,
            can_load=True,
            transfer_generation=1,
        )
        load_spec.token_len = 0
        req = ReqMeta(
            req_id="r-empty",
            token_len_chunk=0,
            block_ids=[],
            block_hashes=[],
            load_spec=load_spec,
        )
        thread.request_queue.put(req)
        thread._handle_request(req)
        (ev,) = buf.drain_terminal()
        att = ev.to_attestation()
        self.assertTrue(att.terminal)
        self.assertEqual(att.expected_objects, 0)
        self.assertFalse(att.certifies_content())

    def test_async_malformed_result_length_fails_all(self):
        # [3] a wrong-shaped backend result makes per-block accounting
        # impossible: every expected block fails honestly.
        store = RcStore([0, 0])  # 2 results for 4 keys
        thread, buf = self._make_thread(store)
        thread.request_queue.put(self._req())
        thread._handle_request(self._req())
        (ev,) = buf.drain_terminal()
        att = ev.to_attestation()
        self.assertEqual(att.failed_objects, N_BLOCKS * LAYERS)
        self.assertEqual(att.loaded_objects, 0)

    def test_async_empty_and_long_result_length_fail_all(self):
        # [3] neither an absent nor an overlong result array may attest any
        # loaded block: every expected block fails honestly.
        class RawResultStore:
            def __init__(self, result):
                self.result = result

            def set_device(self):
                pass

            def get(self, keys, addrs, sizes):
                return self.result

        for result in ([], [0] * (N_BLOCKS + 1)):
            with self.subTest(result=result):
                thread, buf = self._make_thread(RawResultStore(result))
                thread.request_queue.put(self._req())
                thread._handle_request(self._req())
                (ev,) = buf.drain_terminal()
                att = ev.to_attestation()
                self.assertEqual(att.failed_objects, N_BLOCKS * LAYERS)
                self.assertEqual(att.loaded_objects, 0)
                self.assertIsNone(ev.to_failure_report())

    def test_async_retry_failure_keeps_generations_separate(self):
        # [2/5] retry -> failure with a fresh generation.
        store = RcStore([0, 0, RC_OBJECT_NOT_FOUND, 0])
        thread, buf = self._make_thread(store)
        thread.request_queue.put(self._req(gen=1))
        thread._handle_request(self._req(gen=1))
        buf.drain_terminal()
        store2 = RcStore([RC_OBJECT_NOT_FOUND, 0, 0, 0])
        thread.m_store = store2
        retry_req = self._req(gen=2)
        thread.request_queue.put(retry_req)
        thread._handle_request(retry_req)
        (ev,) = buf.drain_terminal()
        rep = ev.to_failure_report()
        self.assertEqual(rep.transfer_generation, 2)
        self.assertEqual(rep.failed_block_ids, [100])


class TestFlatChannelCompatibility(_WorkerHarnessMixin, unittest.TestCase):
    """#9701 byte-identity when the evidence path is INACTIVE."""

    def _make_worker(self, policy=None):
        from tests.ut.distributed.ascend_store.test_pool_worker import make_worker

        worker = make_worker(
            self,
            kv_role="kv_consumer",
            extra_config={"backend": "mooncake", "load_async": False},
            kv_load_failure_policy=policy,
        )
        worker.kv_cache_config = None
        worker.m_store = MagicMock()
        return worker

    def _req(self, req_id="r1", gen=1, n=N_BLOCKS):  # type: ignore[override]
        load_spec = LoadSpec(
            vllm_cached_tokens=0,
            kvpool_cached_tokens=n * BLOCK,
            can_load=True,
        )
        return ReqMeta(
            req_id="r1",
            token_len_chunk=n * BLOCK,
            block_ids=[100 + i for i in range(n)],
            block_hashes=[f"h{i}" for i in range(n)],
            load_spec=load_spec,
        )

    def test_fail_policy_reports_invalid_blocks_exactly_as_before(self):
        # [2] default policy: per-block failures land in the flat channel.
        worker = self._make_worker(policy="fail")
        worker.m_store.get = MagicMock(return_value=[0, 0, RC_OBJECT_NOT_FOUND, 0])
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        worker.start_load_kv(self._meta([self._req()]))
        self.assertEqual(worker.get_block_ids_with_load_errors(), {102})
        self.assertIsNone(worker.evidence_buffer)

    def test_recompute_policy_same_flat_behavior(self):
        worker = self._make_worker(policy="recompute")
        worker.m_store.get = MagicMock(return_value=[0, 0, RC_OBJECT_NOT_FOUND, 0])
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        worker.start_load_kv(self._meta([self._req()]))
        self.assertEqual(worker.get_block_ids_with_load_errors(), {102})
        self.assertIsNone(worker.evidence_buffer)

    def test_mocked_config_default_keeps_flat_channel(self):
        # A config object without the policy attribute (older vLLM) reads
        # as not-repair: flat channel, no evidence buffer.
        worker = self._make_worker()
        worker.m_store.get = MagicMock(return_value=[0, 0, RC_OBJECT_NOT_FOUND, 0])
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        worker.start_load_kv(self._meta([self._req()]))
        self.assertEqual(worker.get_block_ids_with_load_errors(), {102})
        self.assertIsNone(worker.evidence_buffer)

    def test_whole_batch_failure_with_partial_hash_hits_fails_the_request(self):
        # main's #21167 widened the flat whole-batch predicate with
        # enable_partial_hash_hits at the call site this PR replaced by
        # _record_load_get_outcome; the helper carries the same predicate:
        # a backend without per-request failure semantics still fails the
        # whole request instead of only reporting per-block errors.
        worker = self._make_worker(policy="fail")
        worker.enable_partial_hash_hits = True
        worker.m_store.get = MagicMock(return_value=None)
        worker.token_database.set_group_buffers({0: [1000]}, {0: [BLOCK]})
        request = self._req()
        request.can_save = True

        worker.start_load_kv(self._meta([request]))

        self.assertFalse(request.can_save)
        self.assertTrue(worker._save_disabled.is_set())
        self.assertEqual(worker.get_block_ids_with_load_errors(), set(request.block_ids))

    def test_hybrid_layout_with_repair_policy_stays_flat(self):
        # Unsupported layout under repair: evidence off (the worker's gate
        # already ran at construction with the mocked config's facts; pin
        # the pure gate decision here).
        self.assertFalse(
            evidence_enabled(
                "repair",
                contract_importable=True,
                num_prefix_cacheable_groups=1,
                num_kv_cache_groups=2,
                use_hybrid=True,
                use_layerwise=False,
            )
        )


class TestRecordFailedBlocks(unittest.TestCase):
    def test_per_key_codes(self):
        self.assertEqual(record_failed_blocks([1, 2, 3], [0, -704, 0]), {2})
        self.assertEqual(record_failed_blocks([1, 2], [1, 1]), {1, 2})


if __name__ == "__main__":
    unittest.main()

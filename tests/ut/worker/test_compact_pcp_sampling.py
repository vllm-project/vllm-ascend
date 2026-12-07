# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.pcp_manager import PCPManager

from vllm_ascend.worker.v2.model_runner import GPUModelRunner, NPUModelRunner
from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


def _cpu_copy(value, device=None):
    return torch.as_tensor(value).clone()


def _manager(rank, world, dcp=1, sharded=False):
    manager = AscendPCPManager.__new__(AscendPCPManager)
    manager.pcp_rank, manager.pcp_world_size = rank, world
    manager.dcp_world_size, manager.shard_decode_requests = dcp, sharded
    manager.device = torch.device("cpu")
    manager.vllm_config = NS(speculative_config=None, parallel_config=NS(pcp_shard_decode_requests=sharded))
    return manager


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("dcp,sharded", [(1, False), (1, True), (2, False)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "lengths,prefills",
    [
        ([6, 37, 5, 129], [False, True, True, True]),
        ([257], [True]),
        ([3, 65, 2, 131, 33], [True] * 5),
        ([1, 2, 6, 257], [False, False, False, True]),
    ],
)
def test_compact_matches_dense_restore(monkeypatch, world, dcp, sharded, dtype, lengths, prefills):
    monkeypatch.setattr("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", _cpu_copy)
    monkeypatch.setattr("vllm_ascend.worker.v2.pcp_manager.async_copy_to_gpu", _cpu_copy)
    lengths, prefills = np.array(lengths, dtype=np.int32), np.array(prefills, dtype=bool)
    query = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    logits_np = np.concatenate(
        [
            np.arange(query[i + 1] - (1 if prefills[i] else min(6, lengths[i])), query[i + 1])
            for i in range(lengths.size)
        ]
    )
    logits_indices = torch.from_numpy(logits_np.astype(np.int64))
    logit_counts = np.array([1 if prefills[i] else min(6, length) for i, length in enumerate(lengths)])
    cu_logits = np.concatenate(([0], np.cumsum(logit_counts))).astype(np.int32)
    rows = int(query[-1])
    expected_global = (torch.arange(rows * 7).reshape(-1, 7) % 127 - 63).to(dtype)
    managers, hidden_by_rank = [], []
    for rank in range(world):
        manager = _manager(rank, world, dcp, sharded)
        _, counts = manager._build_batch_layout(lengths, np.zeros_like(lengths), prefills, query)
        width = max(counts) + 3
        padded_query = np.concatenate((query, [query[-1] + 7])).astype(np.int32)
        segments, _ = manager._build_batch_layout(lengths, np.zeros_like(lengths), prefills, padded_query, width)
        hidden = torch.full((width, 14), -1000.0 - rank, dtype=dtype)[:, ::2]
        for segment in segments[rank]:
            hidden[segment.rank_local_batch_slice] = expected_global[segment.global_batch_slice]
        manager._global_batch = NS(
            num_reqs=lengths.size,
            query_start_loc_np=padded_query,
            cu_num_logits_np=cu_logits,
            logits_indices=logits_indices,
        )
        assert manager.prepare_sample_restore(width)
        managers.append(manager)
        hidden_by_rank.append(hidden)
    dense = torch.cat(hidden_by_rank)[managers[0]._hidden_restore_idx[:rows]]
    expected = dense[logits_indices]
    torch.testing.assert_close(expected, expected_global[logits_indices], rtol=0, atol=0)
    gathered_rows = managers[0]._hidden_restore_idx[logits_indices]
    expected_packed_width = logits_indices.numel()
    packed_by_rank = [hidden.index_select(0, gathered_rows % width) for hidden in hidden_by_rank]
    gathered = torch.cat(packed_by_rank)
    for rank, (manager, hidden) in enumerate(zip(managers, hidden_by_rank)):
        original = hidden.clone()

        def all_gather(value, dim, rank=rank):
            assert value.is_contiguous() and dim == 0 and value.shape == (expected_packed_width, 7)
            torch.testing.assert_close(value, packed_by_rank[rank], rtol=0, atol=0)
            return gathered

        monkeypatch.setattr("vllm_ascend.worker.v2.pcp_manager.get_pcp_group", lambda: NS(all_gather=all_gather))
        actual = manager.restore_sample_hidden_states(hidden, logits_indices)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(hidden, original, rtol=0, atol=0)


def _runner(dspark=False):
    batch = NS(
        has_prefill=True,
        is_prefilling_np=np.array([True, False]),
        is_dummy=False,
        num_draft_tokens=10 if dspark else 0,
        num_reqs=2,
        logits_indices=torch.tensor(list(range(8, 14)) + list(range(21, 27))) if dspark else torch.tensor([8, 21]),
        idx_mapping_np=np.array([3, 1]),
    )
    manager = NS(
        _hidden_restore_idx=torch.arange(40),
        dcp_world_size=1,
        _is_draft_prefill_sharded=False,
        global_batch=batch,
        _global_batch=batch,
        compact_sampling_enabled=False,
        prepare_sample_restore=lambda width: True,
    )
    return NS(
        pcp_manager=manager,
        prompt_logprobs_worker=NS(uses_prompt_logprobs=np.zeros(4, dtype=bool), token_id_scores={}),
        is_last_pp_rank=True,
        use_pp=False,
        speculative_config=NS(method="dspark") if dspark else None,
        speculator=AscendDSparkSpeculator.__new__(AscendDSparkSpeculator) if dspark else None,
        num_speculative_steps=5 if dspark else 0,
        batch_sharder=None,
        adaptive_verification=None,
        execute_model_state=NS(
            hidden_states=torch.randn(40, 7), aux_hidden_states=[torch.randn(40, 7)] if dspark else None
        ),
    )


@pytest.mark.parametrize("dspark", [False, True])
@pytest.mark.parametrize(
    "blocked",
    [
        "none_state",
        "pp",
        "non_last",
        "batch_sharder",
        "no_worker",
        "prompt_logprobs",
        "fixed_ids",
        "dummy",
        "decode",
        "empty_logits",
        "no_restore",
        "lmhead",
        "dcp",
        "sharded_draft",
        "adaptive",
        "other_speculator",
        "cached_prefill_decode",
        "none_hidden",
        "unsupported_dtype",
        "no_manager",
    ],
)
def test_full_restore_consumers_are_excluded(monkeypatch, dspark, blocked):
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.AscendInputBatch", NS)
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: blocked == "lmhead")
    runner = _runner(dspark)
    state, batch = runner.execute_model_state, runner.pcp_manager.global_batch
    changes = {
        "cached_prefill_decode": (batch, "prefill_runs_as_decode_np", np.array([True, False])),
        "none_hidden": (state, "hidden_states", None),
        "unsupported_dtype": (state, "hidden_states", torch.ones(40, 7, dtype=torch.int64)),
        "no_manager": (runner, "pcp_manager", None),
        "pp": (runner, "use_pp", True),
        "non_last": (runner, "is_last_pp_rank", False),
        "batch_sharder": (runner, "batch_sharder", NS()),
        "no_worker": (runner, "prompt_logprobs_worker", None),
        "no_restore": (runner.pcp_manager, "_hidden_restore_idx", None),
        "dummy": (batch, "is_dummy", True),
        "decode": (batch, "has_prefill", False),
        "empty_logits": (batch, "logits_indices", torch.empty(0, dtype=torch.int64)),
        "dcp": (runner.pcp_manager, "dcp_world_size", 2),
        "sharded_draft": (runner.pcp_manager, "_is_draft_prefill_sharded", True),
        "adaptive": (runner, "adaptive_verification", NS()),
        "other_speculator": (runner, "speculator", NS()),
    }
    if blocked in changes:
        obj, key, value = changes[blocked]
        setattr(obj, key, value)
    elif blocked == "none_state":
        state = None
    elif blocked == "prompt_logprobs":
        runner.prompt_logprobs_worker.uses_prompt_logprobs[3] = True
    elif blocked == "fixed_ids":
        runner.prompt_logprobs_worker.token_id_scores["other"] = NS()
    assert not NPUModelRunner._can_use_compact_pcp_sampling(runner, state)


@pytest.mark.parametrize("missing", [None, []])
def test_dspark_requires_full_auxiliary_states(monkeypatch, missing):
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.AscendInputBatch", NS)
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: False)
    runner = _runner(True)
    runner.execute_model_state.aux_hidden_states = missing
    assert not NPUModelRunner._can_use_compact_pcp_sampling(runner, runner.execute_model_state)


@pytest.mark.parametrize("invalid_batch", [None, object()])
def test_compact_sampling_falls_back_without_global_ascend_batch(monkeypatch, invalid_batch):
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.AscendInputBatch", NS)
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: False)
    runner = _runner()
    runner.pcp_manager._global_batch = invalid_batch
    assert not NPUModelRunner._can_use_compact_pcp_sampling(runner, runner.execute_model_state)


@pytest.mark.parametrize("dspark", [False, True])
def test_compact_sample_preserves_global_metadata(monkeypatch, dspark):
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.AscendInputBatch", NS)
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: False)
    runner = _runner(dspark)
    assert NPUModelRunner._can_use_compact_pcp_sampling(runner, runner.execute_model_state)
    batch = runner.pcp_manager.global_batch
    original_indices = batch.logits_indices.clone()
    num_logits = batch.logits_indices.numel()
    hidden, logits = torch.randn(num_logits, 7), torch.randn(num_logits, 11)
    result = NS(num_sampled=torch.ones(2), num_rejected=torch.zeros(2))
    seen = []

    def compute(value):
        assert value is hidden
        return logits

    def sample(value, metadata, *args):
        assert value is logits and metadata is batch
        seen.append(metadata)
        return result

    runner.pcp_manager.compact_sampling_enabled = True
    runner.model_state, runner.sampler = NS(compute_sample_logits=compute), sample
    runner.model = NS(compute_logits=compute)
    runner.rejection_sampler = sample
    if dspark:
        runner.speculator.draft_logits = None
    out = NPUModelRunner.sample(runner, hidden, batch, None)
    assert out[0] is result and seen == [batch]
    torch.testing.assert_close(batch.logits_indices, original_indices)


def test_dspark_context_reads_auxiliary_states():
    speculator = AscendDSparkSpeculator.__new__(AscendDSparkSpeculator)
    aux = [torch.randn(17, 4), torch.randn(17, 4)]
    speculator.hidden_states = torch.empty(17, 4)
    speculator.model = NS(combine_hidden_states=lambda x: x[:, :4] + x[:, 4:])
    speculator._store_hidden_states(17, torch.empty(0, 4), aux)
    torch.testing.assert_close(speculator.hidden_states, aux[0] + aux[1])


@pytest.mark.parametrize("sharded_draft", [False, True])
def test_full_restore_handoff_is_preserved(monkeypatch, sharded_draft):
    manager = _manager(0, 2)
    manager._global_batch, manager._is_draft_prefill_sharded = NS(), sharded_draft
    manager.compact_sampling_enabled = False
    hidden, aux, seen = torch.randn(5, 7), [torch.randn(5, 7)], []

    def restore(self, value, states):
        seen.append((value, states))
        return value, states, self._global_batch

    monkeypatch.setattr(PCPManager, "restore_for_sampling", restore)
    result = manager.restore_for_sampling(hidden, aux)
    assert result[0] is hidden and result[1] is aux and result[2] is manager._global_batch
    assert seen[0][0] is hidden and seen[0][1] is (None if sharded_draft else aux)


def test_compact_handoff_restores_full_auxiliary_states(monkeypatch):
    manager = _manager(0, 2)
    manager._global_batch, manager.compact_sampling_enabled = NS(logits_indices=torch.tensor([10])), True
    compact, aux, seen = torch.randn(1, 7), [torch.randn(12, 7)], []
    monkeypatch.setattr(manager, "restore_sample_hidden_states", lambda value, rows: compact)

    def restore(value):
        seen.append(value)
        return value + 1

    monkeypatch.setattr(manager, "restore_hidden_states", restore)
    result = manager.restore_for_sampling(torch.randn(12, 7), aux)
    assert result[0] is compact and result[2] is manager._global_batch and seen[0] is aux[0]
    torch.testing.assert_close(result[1][0], aux[0] + 1)


def test_sampling_failure_clears_compact_state(monkeypatch):
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: False)
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.__dict__.update(_runner(True).__dict__)

    def fail(self, grammar_output):
        assert self.pcp_manager.compact_sampling_enabled
        raise RuntimeError("sample failed")

    monkeypatch.setattr(GPUModelRunner, "sample_tokens", fail, raising=False)
    with pytest.raises(RuntimeError, match="sample failed"):
        inspect.unwrap(NPUModelRunner.sample_tokens)(runner, None)
    assert not runner.pcp_manager.compact_sampling_enabled


def test_sampling_success_clears_compact_state(monkeypatch):
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: False)
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.__dict__.update(_runner(True).__dict__)
    finalized = []
    runner._finalize_dump_data = lambda: finalized.append(True)
    output = object()

    def sample(self, grammar_output):
        assert self.pcp_manager.compact_sampling_enabled
        return output

    def record_source_ready(self):
        assert not self.pcp_manager.compact_sampling_enabled

    monkeypatch.setattr(GPUModelRunner, "sample_tokens", sample, raising=False)
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.model_runner.d2h_record_source_ready", record_source_ready, raising=False
    )
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.model_runner.HostMirrorConnector", type("HostMirror", (), {}), raising=False
    )
    assert inspect.unwrap(NPUModelRunner.sample_tokens)(runner, None) is output
    assert not runner.pcp_manager.compact_sampling_enabled
    assert finalized == [True]


def _prepare_batch(manager, monkeypatch, lengths, prefills, logit_counts, padding=0):
    monkeypatch.setattr("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", _cpu_copy)
    monkeypatch.setattr("vllm_ascend.worker.v2.pcp_manager.async_copy_to_gpu", _cpu_copy)
    lengths = np.array(lengths, dtype=np.int32)
    query = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    cu = np.concatenate(([0], np.cumsum(logit_counts))).astype(np.int32)
    logits = (
        np.concatenate(
            [np.arange(query[i + 1] - count, query[i + 1], dtype=np.int64) for i, count in enumerate(logit_counts)]
        )
        if logit_counts
        else np.empty(0, dtype=np.int64)
    )
    _, counts = manager._build_batch_layout(lengths, np.zeros_like(lengths), np.array(prefills), query)
    width = max(counts) + padding
    manager._build_batch_layout(lengths, np.zeros_like(lengths), np.array(prefills), query, width)
    manager._global_batch = NS(
        num_reqs=lengths.size,
        query_start_loc_np=query,
        cu_num_logits_np=cu,
        logits_indices=torch.from_numpy(logits),
    )
    return width


@pytest.mark.parametrize(
    "invalid",
    [
        "empty",
        "no_savings",
        "width_changed",
        "missing_layout",
        "missing_batch",
        "missing_restore",
    ],
)
def test_invalid_or_unprofitable_plan_clears_indices(monkeypatch, invalid):
    manager = _manager(0, 2)
    width = _prepare_batch(manager, monkeypatch, [129, 6], [True, False], [1, 6], padding=3)
    assert manager.prepare_sample_restore(width)
    batch = manager._global_batch
    if invalid == "empty":
        batch.logits_indices = torch.empty(0, dtype=torch.int64)
    elif invalid == "no_savings":
        width = _prepare_batch(manager, monkeypatch, [1, 1], [False, False], [1, 1])
    elif invalid == "width_changed":
        width += 1
    elif invalid == "missing_layout":
        manager._sample_layout_width = 0
    elif invalid == "missing_batch":
        manager._global_batch = None
    elif invalid == "missing_restore":
        manager._hidden_restore_idx = None
    assert not manager.prepare_sample_restore(width)
    assert manager._sample_local_row_idx is None and manager._sample_restore_idx is None


def test_plan_uses_device_buffers_without_new_h2d(monkeypatch):
    manager = _manager(0, 2)
    width = _prepare_batch(manager, monkeypatch, [129, 6], [True, False], [1, 6])

    def upload(value, device=None):
        raise AssertionError("compact planning must not upload new indices")

    monkeypatch.setattr("vllm_ascend.worker.v2.pcp_manager.async_copy_to_gpu", upload)
    # The new path consumes actual device logits_indices and does not
    # reconstruct a suffix from CPU query/logits metadata.
    del manager._global_batch.query_start_loc_np
    del manager._global_batch.cu_num_logits_np
    assert manager.prepare_sample_restore(width)
    index_ptr = manager._sample_index_buffer.data_ptr()
    position_ptr = manager._sample_positions.data_ptr()
    assert manager.prepare_sample_restore(width)
    assert manager._sample_index_buffer.data_ptr() == index_ptr
    assert manager._sample_positions.data_ptr() == position_ptr
    assert (
        manager._sample_local_row_idx.untyped_storage().data_ptr()
        == manager._sample_restore_idx.untyped_storage().data_ptr()
    )
    manager._build_batch_layout(np.array([4]), np.array([0]), np.array([True]), np.array([0, 4]))
    assert manager._sample_local_row_idx is None and manager._sample_restore_idx is None


def test_fixed_width_falls_back_when_logits_rows_do_not_reduce_communication(monkeypatch):
    manager = _manager(0, 2, sharded=True)
    width = _prepare_batch(manager, monkeypatch, [6, 6, 6, 6, 4], [False] * 4 + [True], [6, 6, 6, 6, 1])
    assert manager._global_batch.logits_indices.numel() >= width
    assert not manager.prepare_sample_restore(width)


def test_zero_logit_request_does_not_add_a_spurious_row(monkeypatch):
    manager = _manager(0, 2)
    width = _prepare_batch(manager, monkeypatch, [129, 4], [True, True], [1, 0])
    assert manager.prepare_sample_restore(width)
    assert manager._sample_restore_idx.numel() == 1


@pytest.mark.parametrize("sharded", [False, True])
def test_device_indices_follow_actual_logits_and_refresh_at_same_shape(monkeypatch, sharded):
    world, hidden_size = 4, 3
    lengths = np.array([129, 6], dtype=np.int32)
    query = np.array([0, 129, 135], dtype=np.int32)
    global_hidden = torch.arange(135 * hidden_size).reshape(135, hidden_size).float()
    managers, local_states = [], []
    for rank in range(world):
        manager = _manager(rank, world, sharded=sharded)
        width = _prepare_batch(manager, monkeypatch, lengths, [True, False], [1, 6])
        segments, _ = manager._build_batch_layout(lengths, np.zeros_like(lengths), np.array([True, False]), query)
        hidden = torch.full((width, hidden_size), -1.0)
        for segment in segments[rank]:
            hidden[segment.rank_local_batch_slice] = global_hidden[segment.global_batch_slice]
        managers.append(manager)
        local_states.append(hidden)
    pointers = []
    for step, selected in enumerate([[64, 0, 5, 130, 129, 64], [1, 134, 7, 63, 4, 128]]):
        logits = torch.tensor(selected)
        rows = managers[0]._hidden_restore_idx[logits]
        gathered = torch.cat([hidden[rows % width] for hidden in local_states])
        monkeypatch.setattr(
            "vllm_ascend.worker.v2.pcp_manager.get_pcp_group",
            lambda gathered=gathered: NS(all_gather=lambda value, dim: gathered),
        )
        for rank, (manager, hidden) in enumerate(zip(managers, local_states)):
            manager._global_batch.logits_indices = logits
            assert manager.prepare_sample_restore(width)
            actual = manager.restore_sample_hidden_states(hidden, logits)
            torch.testing.assert_close(actual, global_hidden[logits], rtol=0, atol=0)
            if step == 0:
                pointers.append(manager._sample_index_buffer.data_ptr())
            else:
                assert manager._sample_index_buffer.data_ptr() == pointers[rank]


def test_device_index_capacity_grows_and_reuses(monkeypatch):
    manager = _manager(0, 4)
    manager._ensure_sample_index_buffers(2)
    original = manager._sample_index_buffer.data_ptr()
    manager._ensure_sample_index_buffers(1)
    assert manager._sample_index_buffer.data_ptr() == original
    manager._ensure_sample_index_buffers(9)
    assert manager._sample_index_capacity >= 9
    torch.testing.assert_close(manager._sample_positions, torch.arange(manager._sample_index_capacity))
    original = manager._sample_index_buffer.data_ptr()
    manager._ensure_sample_index_buffers(4)
    assert manager._sample_index_buffer.data_ptr() == original


def test_prepare_reuses_allocated_device_storage(monkeypatch):
    manager = _manager(0, 4)
    width = _prepare_batch(manager, monkeypatch, [129, 6], [True, False], [1, 6])
    assert manager.prepare_sample_restore(width)

    def fail(*args, **kwargs):
        raise AssertionError("compact index scratch must be reused")

    monkeypatch.setattr(torch, "empty", fail)
    monkeypatch.setattr(torch, "arange", fail)
    assert manager.prepare_sample_restore(width)


def test_sampling_uses_full_restore_when_plan_is_not_profitable(monkeypatch):
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: False)
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.__dict__.update(_runner(True).__dict__)
    runner.pcp_manager.prepare_sample_restore = lambda width: False

    def stop(self, grammar_output):
        assert not self.pcp_manager.compact_sampling_enabled
        raise RuntimeError("full path selected")

    monkeypatch.setattr(GPUModelRunner, "sample_tokens", stop, raising=False)
    with pytest.raises(RuntimeError, match="full path selected"):
        inspect.unwrap(NPUModelRunner.sample_tokens)(runner, None)


def test_compact_uses_model_state_logits_entrypoint(monkeypatch):
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: False)
    runner = _runner(True)
    runner.pcp_manager.compact_sampling_enabled = True
    hidden, logits = torch.randn(12, 7), torch.randn(12, 11)
    calls = []

    def compute_state(value):
        assert value is hidden
        calls.append(value)
        return logits

    runner.model_state = NS(compute_sample_logits=compute_state)
    runner.speculator.draft_logits = None
    output = NS(num_sampled=torch.ones(2), num_rejected=torch.zeros(2))

    def reject(value, metadata, draft_logits):
        assert value is logits and metadata is runner.pcp_manager.global_batch and draft_logits is None
        return output

    runner.rejection_sampler = reject
    result = NPUModelRunner.sample(runner, hidden, runner.pcp_manager.global_batch, None)
    assert result[0] is output and len(calls) == 1


def test_compact_preserves_grammar_and_rejection_inputs(monkeypatch):
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: False)
    runner = _runner(True)
    runner.pcp_manager.compact_sampling_enabled = True
    hidden, logits = torch.randn(12, 7), torch.randn(12, 11)
    runner.model_state = NS(compute_sample_logits=lambda value: logits)
    batch = runner.pcp_manager.global_batch
    original_indices = batch.logits_indices.clone()
    applied = []
    grammar = NS(structured_output_request_ids=["r0", "r1"], grammar_bitmask=object())

    def apply(value, metadata, request_ids, bitmask):
        assert value is logits and metadata is batch and bitmask is grammar.grammar_bitmask
        applied.append(request_ids)

    runner.structured_outputs_worker = NS(apply_grammar_bitmask=apply)
    runner.speculator.draft_logits = object()
    output = NS(num_sampled=torch.ones(2), num_rejected=torch.zeros(2))

    def reject(value, metadata, draft_logits):
        assert value is logits and metadata is batch and draft_logits is runner.speculator.draft_logits
        return output

    runner.rejection_sampler = reject
    result = NPUModelRunner.sample(runner, hidden, batch, grammar)
    assert result[0] is output and applied == [grammar.structured_output_request_ids]
    torch.testing.assert_close(batch.logits_indices, original_indices)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import inspect
from types import MethodType
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.v1.worker.gpu.model_states.interface import ModelState

from vllm_ascend.worker.v2.model_runner import GPUModelRunner, NPUModelRunner
from vllm_ascend.worker.v2.pcp_manager import AscendPCPManager
from vllm_ascend.worker.v2.spec_decode.dspark.speculator import AscendDSparkSpeculator


def _cpu_copy(value, device=None, out=None):
    result = torch.as_tensor(value)
    if out is not None:
        out.copy_(result)
        return out
    return result.clone()


def _manager(rank=0, world=2, sharded=False):
    manager = AscendPCPManager.__new__(AscendPCPManager)
    manager.pcp_rank, manager.pcp_world_size = rank, world
    manager.dcp_world_size, manager.shard_decode_requests = 1, sharded
    manager.device = torch.device("cpu")
    manager.vllm_config = NS(speculative_config=None, parallel_config=NS(pcp_shard_decode_requests=sharded))
    return manager


@pytest.mark.parametrize(
    "world,sharded,dtype,lengths,prefills,selected",
    [
        (2, False, torch.float16, [129], [True], [128]),
        (4, False, torch.bfloat16, [6, 129, 5], [False, True, True], [134, 0, 5, 3, 134]),
        (4, True, torch.bfloat16, [6, 129, 5], [False, True, True], [0, 1, 2, 3, 4, 5, 134, 139]),
        (8, False, torch.float32, [257], [True], [256]),
        (8, True, torch.float16, [6, 257, 2], [False, True, True], [0, 5, 262, 264]),
    ],
    ids=["pcp2-single", "pcp4-replicated", "pcp4-sharded", "pcp8-single", "pcp8-sharded"],
)
def test_compact_restore_matches_dense(monkeypatch, world, sharded, dtype, lengths, prefills, selected):
    """Use actual PCP layouts, but simulate the rank-major collective on CPU."""
    monkeypatch.setattr("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", _cpu_copy)
    monkeypatch.setattr("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", _cpu_copy)
    lengths = np.array(lengths, dtype=np.int32)
    prefills = np.array(prefills, dtype=bool)
    query = np.concatenate(([0], np.cumsum(lengths))).astype(np.int32)
    rows = int(query[-1])
    # Unique row IDs stay distinguishable even in BF16.
    ids = torch.arange(rows)
    expected_global = torch.stack((ids % 127, ids // 127, -(ids % 127)), dim=1).to(dtype)
    managers, local_states = [], []
    for rank in range(world):
        manager = _manager(rank, world, sharded)
        _, counts = manager._build_batch_layout(lengths, np.zeros_like(lengths), prefills, query)
        width = max(counts) + 3
        padded_query = np.concatenate((query, [rows + 7])).astype(np.int32)
        segments, _ = manager._build_batch_layout(lengths, np.zeros_like(lengths), prefills, padded_query, width)
        hidden = torch.full((width, 6), -1000.0 - rank, dtype=dtype)[:, ::2]
        for segment in segments[rank]:
            hidden[segment.rank_local_batch_slice] = expected_global[segment.global_batch_slice]
        manager._global_batch = NS()
        managers.append(manager)
        local_states.append(hidden)

    dense = torch.cat(local_states)[managers[0]._hidden_restore_idx[:rows]]
    torch.testing.assert_close(dense, expected_global, rtol=0, atol=0)

    def unexpected_upload(*args, **kwargs):
        pytest.fail("compact sampling must not upload indices")

    # Change the selected rows at the same shape: index contents must refresh,
    # while the scratch allocation remains reusable.
    buffers = []
    with monkeypatch.context() as m:
        m.setattr("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", unexpected_upload)
        m.setattr("vllm_ascend.worker.v2.pcp_manager.async_tensor_h2d", unexpected_upload)
        for step, indices in enumerate((selected, [(i + 1) % rows for i in selected])):
            logits = torch.tensor(indices)
            gathered_rows = managers[0]._hidden_restore_idx[logits]
            packed_by_rank = [hidden[gathered_rows % width] for hidden in local_states]
            gathered = torch.cat(packed_by_rank)
            for rank, (manager, hidden) in enumerate(zip(managers, local_states)):
                manager._global_batch.logits_indices = logits
                assert manager.prepare_sample_restore(width)
                original = hidden.clone()

                def all_gather(value, dim, rank=rank):
                    assert dim == 0 and value.is_contiguous()
                    assert value.shape == (len(indices), hidden.shape[1])
                    torch.testing.assert_close(value, packed_by_rank[rank], rtol=0, atol=0)
                    return gathered

                m.setattr("vllm_ascend.worker.v2.pcp_manager.get_pcp_group", lambda: NS(all_gather=all_gather))
                actual = manager.restore_sample_hidden_states(hidden, logits)
                torch.testing.assert_close(actual, dense[logits], rtol=0, atol=0)
                torch.testing.assert_close(hidden, original, rtol=0, atol=0)
                if step == 0:
                    buffers.append(manager._sample_index_buffer)
                else:
                    assert manager._sample_index_buffer is buffers[rank]


def _plan_manager():
    manager = _manager()
    manager._sample_layout_width = 8
    manager._hidden_restore_idx = torch.arange(16)
    manager._global_batch = NS(logits_indices=torch.tensor([0, 3]))
    assert manager.prepare_sample_restore(8)
    return manager


@pytest.mark.parametrize("invalid", ["empty", "equal_width", "larger", "width_changed", "no_batch", "no_restore"])
def test_invalid_plan_clears_indices(invalid):
    manager = _plan_manager()
    width = 8
    if invalid == "empty":
        manager._global_batch.logits_indices = torch.empty(0, dtype=torch.int64)
    elif invalid in ("equal_width", "larger"):
        manager._global_batch.logits_indices = torch.arange(8 if invalid == "equal_width" else 9)
    elif invalid == "width_changed":
        width += 1
    elif invalid == "no_batch":
        manager._global_batch = None
    elif invalid == "no_restore":
        manager._hidden_restore_idx = None
    assert not manager.prepare_sample_restore(width)
    assert manager._sample_local_row_idx is None
    assert manager._sample_restore_idx is None
    assert manager._sample_local_width == 0


def test_plan_buffer_growth_and_layout_reset(monkeypatch):
    manager = _plan_manager()
    original = manager._sample_index_buffer
    manager._global_batch.logits_indices = torch.arange(5)
    assert manager.prepare_sample_restore(8)
    grown = manager._sample_index_buffer
    assert grown is not original and manager._sample_index_capacity >= 5
    manager._global_batch.logits_indices = torch.arange(3)
    assert manager.prepare_sample_restore(8)
    assert manager._sample_index_buffer is grown
    monkeypatch.setattr("vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d", _cpu_copy)
    manager._build_batch_layout(np.array([4]), np.array([0]), np.array([True]), np.array([0, 4]))
    assert manager._sample_local_row_idx is None and manager._sample_restore_idx is None


@pytest.mark.parametrize("aux_count", [0, 2])
def test_compact_restore_preserves_full_auxiliary_states(monkeypatch, aux_count):
    manager = _manager()
    manager._sample_layout_width = 4
    manager._hidden_restore_idx = torch.tensor([0, 4, 1, 5, 2, 6])
    batch = NS(logits_indices=torch.tensor([3]), num_tokens=6, num_tokens_after_padding=6)
    manager._global_batch = batch
    manager.compact_sampling_enabled = True
    assert manager.prepare_sample_restore(4)
    main = torch.arange(16).reshape(2, 4, 2).float()
    aux = [main + 100 * (i + 1) for i in range(aux_count)]
    remaining = iter(aux)

    def gather_main(value, dim):
        torch.testing.assert_close(value, main[0, 1:2])
        assert dim == 0
        return main[:, 1].reshape(2, 2)

    def gather_aux(value, dim):
        layer = next(remaining)
        torch.testing.assert_close(value, layer[0])
        assert dim == 0
        return layer.reshape(8, 2)

    monkeypatch.setattr("vllm_ascend.worker.v2.pcp_manager.get_pcp_group", lambda: NS(all_gather=gather_main))
    monkeypatch.setattr("vllm.v1.worker.gpu.pcp_manager.get_pcp_group", lambda: NS(all_gather=gather_aux))
    restored, restored_aux, sampling_batch = manager.restore_for_sampling(
        main[0], [layer[0] for layer in aux] if aux else None
    )
    torch.testing.assert_close(restored, main[1, 1:2], rtol=0, atol=0)
    if aux:
        assert len(restored_aux) == aux_count
        for actual, layer in zip(restored_aux, aux):
            torch.testing.assert_close(actual, layer.reshape(8, 2)[manager._hidden_restore_idx], rtol=0, atol=0)
        assert next(remaining, None) is None
    else:
        assert restored_aux is None
    assert sampling_batch is batch and manager._sampling_global_batch is batch


@pytest.fixture
def runner_factory(monkeypatch):
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.AscendInputBatch", NS)
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: False)
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.d2h_record_source_ready", lambda self: None)

    def make(dspark=False):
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
            prepare_sample_restore=Mock(return_value=True),
        )
        model_state = NS()
        select = getattr(ModelState, "select_sample_hidden_states", None)
        if select is not None:
            model_state.select_sample_hidden_states = MethodType(select, model_state)
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.__dict__.update(
            pcp_manager=manager,
            model_state=model_state,
            masked_token_ids=None,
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
            _finalize_dump_data=Mock(),
        )
        return runner

    return make


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("runner", "use_pp", True),
        ("runner", "is_last_pp_rank", False),
        ("runner", "pcp_manager", None),
        ("runner", "batch_sharder", NS()),
        ("runner", "adaptive_verification", NS()),
        ("runner", "prompt_logprobs_worker", None),
        ("state_arg", "", None),
        ("manager", "_global_batch", None),
        ("manager", "_global_batch", object()),
        ("manager", "_hidden_restore_idx", None),
        ("manager", "dcp_world_size", 2),
        ("manager", "_is_draft_prefill_sharded", True),
        ("batch", "is_dummy", True),
        ("batch", "has_prefill", False),
        ("batch", "prefill_runs_as_decode_np", np.array([True, False])),
        ("batch", "num_reqs", 0),
        ("batch", "logits_indices", torch.empty(0, dtype=torch.int64)),
        ("state", "hidden_states", None),
        ("state", "hidden_states", torch.ones(40, 7, dtype=torch.int64)),
        ("worker", "uses_prompt_logprobs", np.array([False, False, False, True])),
        ("worker", "token_id_scores", {"r0": NS()}),
        ("model_state", "select_sample_hidden_states", lambda hidden, batch: hidden),
        ("runner", "speculator", NS()),
    ],
)
def test_compact_sampling_rejects_incompatible_batches(runner_factory, target, field, value):
    runner = runner_factory()
    state = runner.execute_model_state
    assert runner._can_use_compact_pcp_sampling(state)
    targets = {
        "runner": runner,
        "manager": runner.pcp_manager,
        "batch": runner.pcp_manager.global_batch,
        "state": state,
        "worker": runner.prompt_logprobs_worker,
        "model_state": runner.model_state,
    }
    if target == "state_arg":
        state = None
    else:
        setattr(targets[target], field, value)
    assert not runner._can_use_compact_pcp_sampling(state)


@pytest.mark.parametrize("missing", [None, []])
def test_dspark_requires_auxiliary_states(runner_factory, missing):
    runner = runner_factory(dspark=True)
    assert runner._can_use_compact_pcp_sampling(runner.execute_model_state)
    runner.execute_model_state.aux_hidden_states = missing
    assert not runner._can_use_compact_pcp_sampling(runner.execute_model_state)


def test_lmhead_tp_excludes_compact_sampling(runner_factory, monkeypatch):
    runner = runner_factory()
    assert runner._can_use_compact_pcp_sampling(runner.execute_model_state)
    monkeypatch.setattr("vllm_ascend.worker.v2.model_runner.lmhead_tp_enable", lambda: True)
    assert not runner._can_use_compact_pcp_sampling(runner.execute_model_state)


@pytest.mark.parametrize("dspark", [False, True])
def test_compact_sampling_matches_dense_sampler_inputs(runner_factory, dspark):
    runner = runner_factory(dspark)
    manager = runner.pcp_manager
    batch = manager.global_batch
    assert runner._can_use_compact_pcp_sampling(runner.execute_model_state)
    original_indices = batch.logits_indices.clone()
    full_hidden = torch.randn(40, 7)
    full_hidden[:, 2] = 1e4
    runner.masked_token_ids = torch.tensor([2])
    runner.model_state.compute_sample_logits = lambda hidden: hidden.clone()
    grammar = NS(structured_output_request_ids=["r0", "r1"], grammar_bitmask=object())
    seen = []

    def apply_grammar(logits, metadata, request_ids, bitmask):
        assert metadata is batch
        assert request_ids == grammar.structured_output_request_ids and bitmask is grammar.grammar_bitmask
        logits[:, 3] = float("-inf")

    def sample(logits, metadata, *draft_logits):
        assert metadata is batch
        assert draft_logits == ((runner.speculator.draft_logits,) if dspark else ())
        assert torch.isneginf(logits[:, [2, 3]]).all()
        seen.append(logits.clone())
        return NS(
            sampled_token_ids=logits.argmax(dim=-1),
            num_sampled=torch.ones(batch.num_reqs),
            num_rejected=torch.zeros(batch.num_reqs),
        )

    runner.structured_outputs_worker = NS(apply_grammar_bitmask=apply_grammar)
    runner.sampler = Mock(side_effect=sample)
    runner.rejection_sampler = Mock(side_effect=sample)
    if dspark:
        runner.speculator.draft_logits = object()
    dense, _, _ = runner.sample(full_hidden, batch, grammar)
    manager.compact_sampling_enabled = True
    compact, _, _ = runner.sample(full_hidden[batch.logits_indices], batch, grammar)
    torch.testing.assert_close(seen[0], seen[1], rtol=0, atol=0)
    torch.testing.assert_close(dense.sampled_token_ids, compact.sampled_token_ids)
    torch.testing.assert_close(dense.num_sampled, compact.num_sampled)
    torch.testing.assert_close(dense.num_rejected, compact.num_rejected)
    torch.testing.assert_close(batch.logits_indices, original_indices)
    assert runner.rejection_sampler.call_count == (2 if dspark else 0)
    assert runner.sampler.call_count == (0 if dspark else 2)


def test_sampling_mode_is_scoped_to_each_batch(runner_factory, monkeypatch):
    runner = runner_factory(dspark=True)
    manager, observed = runner.pcp_manager, []
    batch = manager.global_batch
    output = object()

    def sample(self, grammar_output):
        observed.append(manager.compact_sampling_enabled)
        return output

    monkeypatch.setattr(GPUModelRunner, "sample_tokens", sample)
    # Real prefill, pure decode, unprofitable plan, real prefill, prompt scoring.
    for prefill, profitable, prompt_logprobs in (
        (True, True, False),
        (False, True, False),
        (True, False, False),
        (True, True, False),
        (True, True, True),
    ):
        batch.has_prefill = prefill
        batch.is_prefilling_np = np.array([prefill, False])
        runner.prompt_logprobs_worker.uses_prompt_logprobs[3] = prompt_logprobs
        manager.prepare_sample_restore.return_value = profitable
        assert inspect.unwrap(NPUModelRunner.sample_tokens)(runner, None) is output
        assert not manager.compact_sampling_enabled
        assert runner._lmhead_pad_size is None
    assert observed == [True, False, False, True, False]
    assert manager.prepare_sample_restore.call_count == 3


@pytest.mark.parametrize("failure", ["prepare", "sample"])
def test_sampling_failure_clears_state(runner_factory, monkeypatch, failure):
    runner = runner_factory(dspark=True)
    manager = runner.pcp_manager
    runner._lmhead_pad_size = 99
    if failure == "prepare":
        manager.prepare_sample_restore.side_effect = RuntimeError("prepare failed")

    def sample(self, grammar_output):
        assert failure == "sample" and manager.compact_sampling_enabled
        raise RuntimeError("sample failed")

    monkeypatch.setattr(GPUModelRunner, "sample_tokens", sample)
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        inspect.unwrap(NPUModelRunner.sample_tokens)(runner, None)
    assert not manager.compact_sampling_enabled
    assert runner._lmhead_pad_size is None

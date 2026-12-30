# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts that do not require compiling the Verify operator."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch
from vllm.v1.worker import workspace

from vllm_ascend.ops.tilelang.kimi import kda_recoverssm as verify


@pytest.fixture
def case(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.npu, "get_device_properties", lambda _device: SimpleNamespace(cube_core_num=4))
    workspace.reset_workspace_manager()
    workspace.init_workspace_manager(torch.device("cpu"))
    owner = verify.KDAParallelVerify(3, 3, 4, torch.device("cpu"))
    q, k, v = torch.empty(1, 7, 9, 128, dtype=torch.bfloat16).split(3, dim=2)
    shape = (3, 3, 4, 128)
    values = dict(
        q=q,
        k=k,
        v=v,
        raw_g=torch.empty_like(q),
        raw_beta=torch.empty(1, 7, 3, dtype=q.dtype),
        A_log=torch.zeros(3),
        dt_bias=torch.zeros(384),
        lower_bound=-5.0,
        checkpoint_state=torch.empty(5, 3, 128, 128),
        correction_cache=torch.empty(shape),
        kg_cache=torch.empty(3, 3, 4, 256, dtype=q.dtype),
        query_start_loc=torch.tensor([0, 4, 7], dtype=torch.int32),
        state_indices=torch.ones(2, 4, dtype=torch.int32)[:, 0],
        spec_query_len=4,
        out=torch.empty_like(v),
        decay_cache=torch.empty(shape, dtype=q.dtype),
        normalized_key_cache=torch.empty(shape, dtype=q.dtype),
    )
    setattr(values["correction_cache"], verify.VERIFY_OWNER_ATTRIBUTE, owner)
    owner.kernel = Mock(layout=owner.layout(values["checkpoint_state"]))
    yield owner, values
    workspace.reset_workspace_manager()


def test_mixed_projection_strided_beta_launches_without_copy(case):
    owner, values = case
    bfg = torch.empty(1, 7, owner.heads * (1 + 2 * verify.HEAD_DIM), dtype=torch.bfloat16)
    beta = bfg[..., : owner.heads]
    assert not beta.is_contiguous()
    values["raw_beta"] = beta

    assert verify.kda_recoverssm_verify(**values) is values["out"]
    launch = owner.kernel.executor.return_value
    launch.assert_called_once()
    assert launch.call_args.args[4] is beta


@pytest.mark.parametrize("record_dtype", [torch.bfloat16, torch.float32])
def test_verify_reuses_warmup_key_across_batches(case, monkeypatch, record_dtype):
    owner, values = case
    for name in ("decay_cache", "normalized_key_cache"):
        values[name] = torch.empty_like(values[name], dtype=record_dtype)
    # The fixture's 3 x 3 tasks sit below the defer floor; lift it so the fused keys register.
    monkeypatch.setattr("vllm_ascend.ops.triton.kda.recoverssm.DEFER_MIN_TASKS", 1)
    owner.register_warmup(bounded=False, record_dtype=record_dtype)
    keys = tuple(
        verify.VerifyCompileKey(True, stride, owner.heads * verify.HEAD_DIM, False, record_dtype)
        for stride in (1, owner.window)
    )
    registered = owner.kernel.register_warmup.call_args.args[0]
    # The stock keys stay batch-less; the fused keys are one set per batch.
    assert tuple(key for key in registered if not key.replay) == keys
    assert {key.batch for key in registered if key.replay} == set(range(1, owner.capacity + 1))
    assert {key.capacity for key in registered if key.replay} == {owner.capacity}

    # Split the same seven tokens into two and three requests.
    values["lower_bound"] = None
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    values["query_start_loc"] = torch.tensor([0, 4, 6, 7], dtype=torch.int32)
    values["state_indices"] = torch.ones(3, owner.window, dtype=torch.int32)[:, 0]
    assert verify.kda_recoverssm_verify(**values) is values["out"]
    assert owner.kernel.executor.call_args_list == [call(keys[1])] * 2


def test_warmup_skips_replay_keys_outside_the_defer_gate(case):
    owner, _ = case
    # 3 rows x 3 heads can never defer, so the per-batch fused kernels are not compiled.
    owner.register_warmup(bounded=False, record_dtype=torch.bfloat16)
    assert not [key for key in owner.kernel.register_warmup.call_args.args[0] if key.replay]


@pytest.mark.parametrize("batch", [0, 4])
def test_dynamic_batch_outside_capacity_skips_executor(case, batch):
    owner, values = case
    values["state_indices"] = torch.ones(batch, dtype=torch.int32)
    values["query_start_loc"] = torch.arange(batch + 1, dtype=torch.int32)
    assert verify._launch_kda_recoverssm_verify(**values, owner=owner) is None


def test_staged_replay_is_sliced_to_the_batch_and_never_falls_back(case, monkeypatch):
    owner, values = case
    # The context sizes its plan for the request capacity, not this step's batch.
    replay = SimpleNamespace(
        staged=True,
        rows=torch.arange(8, dtype=torch.int32),
        lens=torch.ones(8, dtype=torch.int32),
    )
    context = SimpleNamespace(deferred_replay=replay)
    monkeypatch.setattr(verify.KDARecoverSSMCommitContext, "find_for_checkpoint", lambda _state: context)
    launch = Mock(return_value=values["out"])
    fallback = Mock(side_effect=AssertionError("A staged replay must not fall back"))
    monkeypatch.setattr(verify, "_launch_kda_recoverssm_verify", launch)
    monkeypatch.setattr(verify, "_fallback_verify", fallback)

    assert verify.kda_recoverssm_verify(**values) is values["out"]
    kwargs = launch.call_args.kwargs
    assert kwargs["record_indices"].tolist() == [0, 1]
    assert kwargs["replay_commit_lens"].tolist() == [1, 1]

    # Dropping the pending rows silently would corrupt the checkpoint, so an unusable fused verify is an error.
    launch.return_value = None
    with pytest.raises(RuntimeError, match="replay is staged"):
        verify.kda_recoverssm_verify(**values)
    fallback.assert_not_called()


def test_deferred_replay_tracks_whether_a_slot_may_hold_pending():
    context = SimpleNamespace(
        commit_lens=torch.zeros(4, dtype=torch.int32),
        checkpoints=[torch.zeros(3, 1, 128, 128)],
        correction_caches=[],
    )
    replay = verify.KDADeferredReplay(context)
    states = torch.tensor([0, 1], dtype=torch.int32)

    replay.stage(2, None, states, torch.ones(2, dtype=torch.int32))
    assert not replay.pending_possible
    context.commit_lens[1] = 3
    replay.stage(2, None, states, torch.tensor([1, 0], dtype=torch.int32))
    assert replay.pending_possible
    replay.gate_commit(2, states, False)
    # Only the deferred row booked a window; a kept checkpoint folds it, a rebuilt one drops it.
    lens, rows = replay.pending_plan(states, torch.tensor([False, True]))
    assert lens.tolist() == [0, 3] and rows.tolist() == [0, 1]
    assert replay.pending_plan(states, torch.tensor([False, False]))[0].tolist() == [0, 0]
    # Departed slots drop their window with their request.
    replay.clear_request_slots(states[1:])
    assert replay.pending_plan(states, torch.ones(2, dtype=torch.bool))[0].tolist() == [0, 0]
    # An all-eager step does not clear the flag: a slot outside it may still hold a count.
    replay.stage(2, None, states, None)
    assert replay.pending_possible
    replay.stage(2, None, states, torch.ones(2, dtype=torch.int32))
    assert replay.pending_possible


@pytest.mark.parametrize("record_dtype", [torch.bfloat16, torch.float32])
def test_deferred_replay_is_ready_for_serving_record_dtypes(monkeypatch, record_dtype):
    # Serving allocates FP32 Verify records; the plan must not gate the fused replay out for them.
    monkeypatch.setattr(verify, "HAS_TILELANG", True)
    monkeypatch.setattr(verify, "is_950", lambda: True)
    correction = SimpleNamespace(**{verify.VERIFY_OWNER_ATTRIBUTE: SimpleNamespace(kernel=object())})
    context = SimpleNamespace(
        commit_lens=torch.zeros(4, dtype=torch.int32),
        checkpoints=[torch.zeros(3, 1, 128, 128)],
        decay_caches=[torch.zeros(1, dtype=record_dtype)],
        correction_caches=[correction],
    )
    assert verify.KDADeferredReplay(context).ready

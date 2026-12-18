# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts for request-indexed RecoverSSM records."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.ops import kda_recoverssm as plan_ops
from vllm_ascend.ops.triton.kda import recoverssm


class RecordingKernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def make_layer(*, pages=11, rows=4, heads=2, dim=4, capacity=4, verify_dtype=torch.bfloat16):
    conv = torch.zeros(pages, 3 * heads * dim, capacity + 2, dtype=torch.bfloat16)
    state = torch.zeros(pages, heads, dim, dim)
    correction = torch.zeros(rows, heads, capacity, dim)
    key_gate = torch.zeros(rows, heads, capacity, 2 * dim, dtype=torch.bfloat16)
    decay_cache, normalized_key_cache = recoverssm.allocate_kda_verify_caches(key_gate, dtype=verify_dtype)
    records = SimpleNamespace(
        correction=correction, key_gate=key_gate, decay_cache=decay_cache, normalized_key_cache=normalized_key_cache
    )
    return SimpleNamespace(
        kv_cache=(conv, state),
        recoverssm_records=records,
        A_log=torch.zeros(heads),
        dt_bias=torch.zeros(heads * dim),
        gate_lower_bound=-5.0,
        local_num_heads=heads,
        head_dim=dim,
    )


@pytest.fixture(autouse=True)
def device_helpers(monkeypatch):
    monkeypatch.setattr(
        recoverssm,
        "triton",
        SimpleNamespace(next_power_of_2=lambda x: 1 << (x - 1).bit_length(), cdiv=lambda x, y: (x + y - 1) // y),
    )
    monkeypatch.setattr(recoverssm, "tl", SimpleNamespace(bfloat16=object(), float32=object()))
    monkeypatch.setattr(plan_ops, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(plan_ops, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(recoverssm, "is_950", lambda: False)
    monkeypatch.setattr(recoverssm, "get_ub_size_bytes", lambda: 192 * 1024)
    monkeypatch.setattr(recoverssm, "get_vectorcore_num", lambda: 8)


def test_context_binds_request_records_and_detects_rebinding():
    layers = [make_layer() for _ in range(2)]
    context = plan_ops.KDARecoverSSMCommitContext.create(layers, spec_query_len=4, max_num_reqs=4)
    assert context.is_bound_to(layers)
    assert context.correction_caches[0] is layers[0].recoverssm_records.correction
    assert context.decay_base_addrs.tolist() == [layer.recoverssm_records.decay_cache.data_ptr() for layer in layers]
    assert context.normalized_key_base_addrs.tolist() == [
        layer.recoverssm_records.normalized_key_cache.data_ptr() for layer in layers
    ]
    old = layers[0].kv_cache
    layers[0].kv_cache = (old[0].clone(), *old[1:])
    assert not context.is_bound_to(layers)
    layers[0].kv_cache = old
    layers[0].recoverssm_records.key_gate = layers[0].recoverssm_records.key_gate.clone()
    assert not context.is_bound_to(layers)


@pytest.mark.parametrize("key_gate_dtype", [torch.float16, torch.bfloat16])
def test_context_binds_normalized_key_record(monkeypatch, key_gate_dtype):
    monkeypatch.setattr(recoverssm, "is_950", lambda: True)
    layers = [make_layer(), make_layer()]
    for layer in layers:
        records = layer.recoverssm_records
        records.key_gate = records.key_gate.to(key_gate_dtype)
        records.decay_cache, records.normalized_key_cache = recoverssm.allocate_kda_verify_caches(records.key_gate)
        assert records.normalized_key_cache.shape == records.correction.shape
        assert records.normalized_key_cache.dtype == records.decay_cache.dtype == torch.bfloat16
        assert records.normalized_key_cache.data_ptr() != records.decay_cache.data_ptr()
    context = plan_ops.KDARecoverSSMCommitContext.create(layers, spec_query_len=4, max_num_reqs=4)
    assert context.decay_base_addrs.tolist() == [layer.recoverssm_records.decay_cache.data_ptr() for layer in layers]
    assert context.normalized_key_base_addrs.tolist() == [
        layer.recoverssm_records.normalized_key_cache.data_ptr() for layer in layers
    ]
    assert context.is_bound_to(layers)
    records = layers[1].recoverssm_records
    records.normalized_key_cache = records.normalized_key_cache.clone()
    assert not context.is_bound_to(layers)


def test_context_rejects_mixed_layout_and_insufficient_scratch():
    layer = make_layer()
    layer.kv_cache = (*layer.kv_cache, torch.zeros(1))
    with pytest.raises(ValueError, match="convolution and checkpoint caches"):
        plan_ops.KDARecoverSSMCommitContext.create([make_layer(), layer], spec_query_len=4, max_num_reqs=4)
    with pytest.raises(ValueError, match="record capacity"):
        plan_ops.KDARecoverSSMCommitContext.create([make_layer(rows=2)], spec_query_len=4, max_num_reqs=4)
    with pytest.raises(ValueError, match="record buffers need contiguous"):
        plan_ops.KDARecoverSSMCommitContext.create(
            [make_layer(), make_layer(verify_dtype=torch.float32)], spec_query_len=4, max_num_reqs=4
        )


@pytest.mark.parametrize("is_a5", [False, True])
@pytest.mark.parametrize("verify_dtype", [torch.bfloat16, torch.float32])
def test_verify_accepts_raw_beta_and_request_records(monkeypatch, verify_dtype, is_a5):
    monkeypatch.setattr(recoverssm, "is_950", lambda: is_a5)
    layer = make_layer(verify_dtype=verify_dtype)
    records = layer.recoverssm_records
    q = torch.randn(1, 5, 2, 4, dtype=torch.bfloat16)
    beta = torch.randn(1, 5, 2, dtype=q.dtype)
    offsets = torch.tensor([0, 3, 5], dtype=torch.int32)
    indices = torch.tensor([7, 3], dtype=torch.int32)
    kernel = RecordingKernel()
    monkeypatch.setattr(recoverssm, "_kda_recoverssm_verify_kernel", kernel)
    out = recoverssm.kda_recoverssm_verify(
        q,
        q,
        q,
        q,
        beta,
        layer.A_log,
        layer.dt_bias,
        -5.0,
        layer.kv_cache[1],
        records.correction,
        records.key_gate,
        offsets,
        indices,
        4,
        decay_cache=records.decay_cache,
        normalized_key_cache=records.normalized_key_cache,
    )
    assert out.shape == q.shape
    assert len(kernel.calls) == 1
    assert kernel.calls[0][1][4] is beta
    assert kernel.calls[0][2]["decay_cache_ptr"].dtype == verify_dtype
    assert kernel.calls[0][2]["normalized_key_cache_ptr"].dtype == verify_dtype


@pytest.mark.parametrize("is_a5", [False, True])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("verify_dtype", [torch.bfloat16, torch.float32])
def test_commit_launches_for_request_records(monkeypatch, verify_dtype, is_a5, align):
    monkeypatch.setattr(recoverssm, "is_950", lambda: is_a5)
    layers = [make_layer(verify_dtype=verify_dtype)]
    context = plan_ops.KDARecoverSSMCommitContext.create(layers, spec_query_len=4, max_num_reqs=4)
    plan, compact = Mock(), Mock()
    commit = RecordingKernel()
    monkeypatch.setattr(plan_ops, "prepare_commit_plan", plan)
    monkeypatch.setattr(plan_ops, "compact_conv_state", compact)
    monkeypatch.setattr(recoverssm, "_commit_kda_state_kernel", commit)
    align_metadata = {}
    if align:
        align_metadata = {
            "block_table": torch.tensor([[7, 8], [3, 4]], dtype=torch.int32),
            "num_computed_tokens": torch.tensor([3, 3], dtype=torch.int32),
            "mamba_block_size": 4,
        }
    context.commit(
        torch.tensor([2, 1], dtype=torch.int32),
        torch.tensor([7, 3], dtype=torch.int32),
        torch.tensor([0, 3, 5], dtype=torch.int32),
        **align_metadata,
    )
    plan.assert_called_once()
    compact.assert_called_once()
    expected_dtype = recoverssm.tl.float32 if verify_dtype == torch.float32 else recoverssm.tl.bfloat16
    expected_launches = [False, True] if align else [False]
    assert [kwargs["ALIGN_MODE"] for _, _, kwargs in commit.calls] == expected_launches
    for grid, _, kwargs in commit.calls:
        assert kwargs["VERIFY_RECORD_DTYPE"] is expected_dtype
        if is_a5:
            assert grid == (8,)
            assert kwargs["batch"] == 2
        else:
            assert "batch" not in kwargs


@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("launch", [False, True])
def test_glm_tilelang_commit_only_handles_ordinary_rows(monkeypatch, align, launch):
    monkeypatch.setattr(recoverssm, "is_950", lambda: True)
    monkeypatch.setattr(plan_ops, "prepare_commit_plan", Mock())
    monkeypatch.setattr(plan_ops, "compact_conv_state", Mock())
    fallback = RecordingKernel()
    monkeypatch.setattr(recoverssm, "_commit_kda_state_kernel", fallback)
    layer = make_layer(dim=128, capacity=6, verify_dtype=torch.float32)
    tilelang = Mock(return_value=launch)
    tilelang.supports.return_value = True
    setattr(layer.recoverssm_records.correction, plan_ops.TILELANG_COMMIT_ATTRIBUTE, tilelang)
    context = plan_ops.KDARecoverSSMCommitContext.create([layer], spec_query_len=6, max_num_reqs=4)
    metadata = {}
    if align:
        metadata = {
            "block_table": torch.tensor([[7, 8], [3, 4]], dtype=torch.int32),
            "num_computed_tokens": torch.tensor([7, 3], dtype=torch.int32),
            "mamba_block_size": 8,
        }
    pages = torch.tensor([7, 3], dtype=torch.int32)
    context.commit(
        torch.tensor([2, 1], dtype=torch.int32), pages, torch.tensor([0, 3, 5], dtype=torch.int32), **metadata
    )
    plan_ops.prepare_commit_plan.assert_called_once()
    plan_ops.compact_conv_state.assert_called_once()
    tilelang.assert_called_once_with(context, pages, context.state_commit_lens if align else context.commit_lens)
    expected = ([] if launch else [False]) + ([True] if align else [])
    assert [kwargs["ALIGN_MODE"] for _, _, kwargs in fallback.calls] == expected


def test_commit_rebind_and_launch_failure_do_not_repeat_state_writes(monkeypatch):
    layer = make_layer(dim=128, capacity=6, verify_dtype=torch.float32)
    kernel = Mock(side_effect=RuntimeError("launch failed"))
    kernel.supports.return_value = True
    correction = layer.recoverssm_records.correction
    setattr(correction, plan_ops.TILELANG_COMMIT_ATTRIBUTE, kernel)
    context = plan_ops.KDARecoverSSMCommitContext.create([layer], spec_query_len=6, max_num_reqs=4)
    assert context.is_bound_to([layer])
    monkeypatch.setattr(plan_ops, "prepare_commit_plan", Mock())
    monkeypatch.setattr(plan_ops, "compact_conv_state", Mock())
    monkeypatch.setattr(recoverssm, "commit_kda_state", Mock())
    ids = torch.ones(2, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="launch failed"):
        context.commit(ids, ids, torch.arange(3, dtype=torch.int32))
    kernel.assert_called_once()
    recoverssm.commit_kda_state.assert_not_called()
    delattr(correction, plan_ops.TILELANG_COMMIT_ATTRIBUTE)
    assert not context.is_bound_to([layer])

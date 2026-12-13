# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts for request-indexed RecoverSSM records."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.kimi_k3.hisparse_commit import HiSparseKDACommitBatcher
from vllm_ascend.ops.triton.kda import recoverssm


class RecordingKernel:
    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def make_layer(*, pages=11, rows=4, heads=2, dim=4, capacity=4):
    conv = torch.zeros(pages, 3 * heads * dim, capacity + 2, dtype=torch.bfloat16)
    state = torch.zeros(pages, heads, dim, dim)
    correction = torch.zeros(rows, heads, capacity, dim)
    key_gate = torch.zeros(rows, heads, capacity, 2 * dim, dtype=torch.bfloat16)
    decay_cache, normalized_key_cache = recoverssm.allocate_kda_verify_caches(key_gate)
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
    monkeypatch.setattr(recoverssm, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(recoverssm, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(recoverssm, "is_950", lambda: False)
    monkeypatch.setattr(recoverssm, "get_ub_size_bytes", lambda: 192 * 1024)


def test_context_binds_request_records_and_detects_rebinding():
    layers = [make_layer() for _ in range(2)]
    context = recoverssm.KDARecoverSSMCommitContext.create(layers, spec_query_len=4, max_num_reqs=4)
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
    context = recoverssm.KDARecoverSSMCommitContext.create(layers, spec_query_len=4, max_num_reqs=4)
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
        recoverssm.KDARecoverSSMCommitContext.create([make_layer(), layer], spec_query_len=4, max_num_reqs=4)
    with pytest.raises(ValueError, match="record capacity"):
        recoverssm.KDARecoverSSMCommitContext.create([make_layer(rows=2)], spec_query_len=4, max_num_reqs=4)


def test_verify_accepts_raw_beta_and_request_records(monkeypatch):
    layer = make_layer()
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


def test_commit_launches_for_request_records(monkeypatch):
    context = recoverssm.KDARecoverSSMCommitContext.create([make_layer()], spec_query_len=4, max_num_reqs=4)
    plan, compact = Mock(), Mock()
    commit = RecordingKernel()
    monkeypatch.setattr(recoverssm, "prepare_commit_plan", plan)
    monkeypatch.setattr(recoverssm, "compact_conv_state", compact)
    monkeypatch.setattr(recoverssm, "_commit_kda_state_kernel", commit)
    context.commit(
        torch.tensor([2, 1], dtype=torch.int32),
        torch.tensor([7, 3], dtype=torch.int32),
        torch.tensor([0, 3, 5], dtype=torch.int32),
    )
    plan.assert_called_once()
    compact.assert_called_once()
    assert len(commit.calls) == 1


@dataclass
class _Metadata:
    recoverssm_context: object
    recoverssm_commit: object
    num_spec_decodes: int = 2
    num_prefills: int = 0
    num_decodes: int = 0


def _batch(groups):
    layers = {}
    metadata = {}
    attention = []
    for i, width in enumerate(groups):
        names = [f"kda.{i}.{j}" for j in range(width)]
        layers.update({name: make_layer() for name in names})
        context = recoverssm.KDARecoverSSMCommitContext.create(
            [layers[name] for name in names], spec_query_len=4, max_num_reqs=4
        )
        commit = SimpleNamespace(
            align=None,
            request_indices=None,
            state_indices=torch.tensor([[i % 8 + 1, 0], [0, 0], [-1, -1]], dtype=torch.int32),
        )
        metadata.update(dict.fromkeys(names, _Metadata(context, commit)))
        attention.append([SimpleNamespace(layer_names=names)])
    return HiSparseKDACommitBatcher(layers), metadata, attention


@pytest.mark.parametrize("groups", [(1, 2, 1), (1,) * 69])
def test_hisparse_commit_retains_physical_pages_and_record_order(groups, monkeypatch):
    batcher, metadata, attention = _batch(groups)
    view = batcher.prepare(metadata, attention)
    leader = view["kda.0.0"].recoverssm_context
    assert sum(m is not None for m in view.values()) == 1
    assert all(m is not None for m in metadata.values())
    assert leader.context.is_bound_to(list(batcher.forward_context.values()))
    assert leader.context.commit_lens.numel() == 4 * sum(groups)
    # Inputs can change between metadata production and the sampling callback.
    metadata["kda.1.0"].recoverssm_commit.state_indices[1, 0] = 9
    plan, compact, commit = Mock(), Mock(), RecordingKernel()
    monkeypatch.setattr(recoverssm, "prepare_commit_plan", plan)
    monkeypatch.setattr(recoverssm, "compact_conv_state", compact)
    monkeypatch.setattr(recoverssm, "_commit_kda_state_kernel", commit)
    leader.commit(torch.tensor([4, 0]), torch.tensor([1, 0]), torch.tensor([0, 4, 8]))
    plan.assert_called_once()
    compact.assert_called_once()
    pages = plan.call_args.args[1]
    assert pages is compact.call_args.args[5]
    assert pages.tolist() == [
        [i % 8 + 1 for i, width in enumerate(groups) for _ in range(width)],
        [9 if i == 1 else 0 for i, width in enumerate(groups) for _ in range(width)],
    ]
    assert len(commit.calls) == 1 and commit.calls[0][2]["PER_LAYER"]
    again = batcher.prepare(metadata, attention)["kda.0.0"].recoverssm_context
    assert again.context is leader.context
    assert again.scratch is leader.scratch


@pytest.mark.parametrize("reason", ["align", "mixed", "pcp", "prefill", "batch", "missing", "bounds"])
def test_hisparse_unsafe_batches_use_original_metadata(reason):
    batcher, metadata, attention = _batch([1, 1])
    item = metadata["kda.1.0"]
    if reason == "align":
        item.recoverssm_commit.align = object()
    elif reason == "mixed":
        item.recoverssm_commit.request_indices = torch.tensor([1, 0])
    elif reason == "pcp":
        item.pcp_context = object()
    elif reason == "prefill":
        item.num_prefills = 1
    elif reason == "batch":
        item.num_spec_decodes = 1
    elif reason == "missing":
        item.recoverssm_commit = None
    elif reason == "bounds":
        batcher.forward_context["kda.1.0"].gate_lower_bound = -4.0
    assert batcher.prepare(metadata, attention) is metadata


def test_hisparse_commit_rebinds_and_rejects_unsafe_plan():
    batcher, metadata, attention = _batch([1, 1])
    before = batcher.prepare(metadata, attention)["kda.0.0"].recoverssm_context.context
    layer = batcher.forward_context["kda.1.0"]
    layer.kv_cache = tuple(t.clone() for t in layer.kv_cache)
    metadata["kda.1.0"].recoverssm_context = recoverssm.KDARecoverSSMCommitContext.create(
        [layer], spec_query_len=4, max_num_reqs=4
    )
    after = batcher.prepare(metadata, attention)["kda.0.0"].recoverssm_context.context
    assert after is not before and after.checkpoints[1] is layer.kv_cache[1]
    for invalid in (torch.zeros(2, 3).int(), torch.zeros(2, 2).int().T, torch.zeros(5, 2).int()):
        with pytest.raises(ValueError):
            after.commit(torch.ones(2), invalid, torch.arange(3))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contracts for request-indexed RecoverSSM records."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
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
    records = SimpleNamespace(correction=correction, key_gate=key_gate, decay_cache=None, normalized_key_cache=None)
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
    assert context.decay_base_addrs is None
    assert context.normalized_key_base_addrs is None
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
    )
    assert out.shape == q.shape
    assert len(kernel.calls) == 1
    assert kernel.calls[0][1][4] is beta


@pytest.mark.parametrize(
    "device_type,batch,heads,tokens_per_request,registered,allow_native,expected_native",
    [
        pytest.param(AscendDeviceType.A3, 1, 6, 4, True, True, True, id="eligible-min-batch"),
        pytest.param(AscendDeviceType.A3, 32, 6, 4, True, True, True, id="eligible-max-batch"),
        pytest.param(AscendDeviceType.A2, 10, 6, 4, True, True, False, id="unsupported-hardware"),
        pytest.param(AscendDeviceType.A3, 10, 6, 4, False, True, False, id="operator-unavailable"),
        pytest.param(AscendDeviceType.A3, 9, 6, 4, True, True, True, id="eligible-small-batch"),
        pytest.param(AscendDeviceType.A3, 33, 6, 4, True, True, False, id="large-batch"),
        pytest.param(AscendDeviceType.A3, 10, 8, 4, True, True, False, id="unsupported-heads"),
        pytest.param(AscendDeviceType.A3, 1, 6, 3, True, True, False, id="partial-window"),
        pytest.param(AscendDeviceType.A3, 10, 6, 4, True, False, False, id="triton-only-caller"),
    ],
)
def test_a3_verify_dispatch(
    monkeypatch, device_type, batch, heads, tokens_per_request, registered, allow_native, expected_native
):
    device = SimpleNamespace(type="npu")

    def tensor(*shape, dtype=torch.bfloat16):
        meta = torch.empty(shape, dtype=dtype, device="meta")
        return Mock(wraps=meta, device=device, dtype=meta.dtype, shape=meta.shape, ndim=meta.ndim)

    native = Mock()
    namespace = SimpleNamespace(a3_kda_verify=native) if registered else SimpleNamespace()
    monkeypatch.setattr(torch.ops, "_C_ascend", namespace)
    monkeypatch.setattr(recoverssm, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    triton_kernel = RecordingKernel()
    monkeypatch.setattr(recoverssm, "_kda_recoverssm_verify_kernel", triton_kernel)

    head_dim, window = 128, 4
    tokens = batch * tokens_per_request
    q = tensor(1, tokens, heads, head_dim)
    out = tensor(1, tokens, heads, head_dim)
    result = recoverssm.kda_recoverssm_verify(
        q,
        q,
        q,
        q,
        tensor(1, tokens, heads),
        tensor(heads, dtype=torch.float32),
        tensor(heads, head_dim, dtype=torch.float32),
        -5.0,
        tensor(batch + 1, heads, head_dim, head_dim, dtype=torch.float32),
        tensor(batch, heads, window, head_dim, dtype=torch.float32),
        tensor(batch, heads, window, 2 * head_dim),
        tensor(batch + 1, dtype=torch.int32),
        tensor(batch, dtype=torch.int32),
        window,
        out,
        allow_a3_fused=allow_native,
    )

    assert result is out
    assert native.call_count == int(expected_native)
    assert len(triton_kernel.calls) == int(not expected_native)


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

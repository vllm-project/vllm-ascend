# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend selection does not initialize an NPU."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp import recoverssm as provider
from vllm_ascend.models.qwen4_exp.recoverssm import bind_commit


def test_invalid_provider_is_rejected_before_optional_import():
    with pytest.raises(ValueError, match="Unknown GDN"):
        provider.load_gdn_recoverssm_backend("missing")


def test_disabled_layer_does_not_load_backend(monkeypatch):
    load = Mock(side_effect=AssertionError("disabled"))
    monkeypatch.setattr(provider, "load_gdn_recoverssm_backend", load)
    provider.initialize_gdn_recoverssm_backend(SimpleNamespace(use_gdn_recoverssm=False))
    load.assert_not_called()


@pytest.mark.parametrize("heads", [(16, 32), (16, 48), (16, 64)])
def test_model_sizes_share_verify_binding(monkeypatch, heads):
    import vllm_ascend.ascend_config as config

    verify = Mock()
    load = Mock(return_value=provider.GDNRecoverSSMOps(verify))
    monkeypatch.setattr(provider, "load_gdn_recoverssm_backend", load)
    monkeypatch.setattr(config, "get_ascend_config", lambda: SimpleNamespace(gdn_recoverssm_backend="tilelang"))
    layer = SimpleNamespace(
        use_gdn_recoverssm=True, head_k_dim=128, head_v_dim=128, num_k_heads=heads[0], num_v_heads=heads[1]
    )
    provider.initialize_gdn_recoverssm_backend(layer)
    assert layer._gdn_recoverssm_verify is verify
    load.assert_called_once_with("tilelang")


def test_tilelang_rejects_unsupported_device(monkeypatch):
    from vllm_ascend.device import device_config

    monkeypatch.setattr(device_config, "is_950", lambda: False)
    with pytest.raises(ValueError, match="requires Ascend A5"):
        provider.load_gdn_recoverssm_backend("tilelang")


def context():
    capacity, pages, hv, window = 8, 7, 4, 4
    storage = torch.empty(6, capacity, dtype=torch.int32)
    return SimpleNamespace(
        layer_caches=[
            SimpleNamespace(
                checkpoint=torch.empty(pages, hv, 128, 128),
                replay=torch.empty(pages, hv, window, 257),
                conv=torch.empty(pages, 512, 6, dtype=torch.bfloat16),
            )
        ],
        commit_plan=SimpleNamespace(capacity=capacity, commit_lens=storage[0]),
        spec_query_len=window,
        conv_history_len=3,
        conv_shared_dim_stride=6,
        _state_commit_cache_address_stride_table=torch.ones(2, 2, 1, dtype=torch.int64),
        _conv_cache_address_stride_table=torch.ones(4, 1, dtype=torch.int64),
    )


@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
@pytest.mark.parametrize("commit_conv", [False, True])
def test_commit_reuses_storage_and_submits_once(monkeypatch, align, mapped, commit_conv):
    events = []
    plan_factory = Mock(return_value=lambda *a: events.append(("plan", a)))
    state_factory = Mock(return_value=lambda *a: events.append(("commit", a)))
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.tilelang_recoverssm.commit_kernel",
        SimpleNamespace(compiled_plan=plan_factory, compiled_commit=state_factory),
    )
    ctx = context()
    submit = bind_commit(ctx)
    indices = torch.tensor([1, 4, 0], dtype=torch.int32)
    offsets = torch.tensor([0, 4, 8, 8], dtype=torch.int32)
    accepted = torch.tensor([0, 2, 4], dtype=torch.int32)
    mapping = torch.tensor([1, 0, 2], dtype=torch.int32) if mapped else None
    table = torch.tensor([[1, 2], [4, 5], [0, 0]], dtype=torch.int32) if align else None
    computed = torch.tensor([1022, 1023, 0], dtype=torch.int32) if align else None
    for _ in range(2):
        submit(accepted, indices, offsets, mapping, table, computed, 1024 if align else None, commit_conv)
    assert [name for name, _ in events] == ["plan", "commit", "plan", "commit"]
    assert events[1][1][0] is events[3][1][0]
    assert events[0][1][-1] is events[2][1][-1]
    assert events[0][1][0].data_ptr() == accepted.data_ptr()
    assert events[1][1][2].data_ptr() == indices.data_ptr()
    assert state_factory.call_args.args[13:15] == (align, commit_conv)
    assert plan_factory.call_args.args[-2:] == (mapped, align)


def test_empty_commit_does_not_import_or_launch(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.tilelang_recoverssm.commit_kernel", None)
    bind_commit(context())(torch.empty(0), torch.empty(0, dtype=torch.int32), torch.zeros(1, dtype=torch.int32))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend selection does not initialize an NPU."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.models import qwen_gdn_recoverssm_backend as provider


def test_invalid_provider_is_rejected_before_optional_import():
    with pytest.raises(ValueError, match="Unknown GDN"):
        provider.load_gdn_recoverssm_backend("missing")


def test_disabled_layer_does_not_load_backend(monkeypatch):
    load = Mock(side_effect=AssertionError("disabled"))
    monkeypatch.setattr(provider, "load_gdn_recoverssm_backend", load)
    provider.initialize_gdn_recoverssm_backend(SimpleNamespace(use_gdn_recoverssm=False))
    load.assert_not_called()


@pytest.mark.parametrize("heads", [(16, 48)])
def test_model_sizes_share_verify_binding(monkeypatch, heads):
    import vllm_ascend.ascend_config as config

    verify = Mock()
    binder = Mock()
    load = Mock(return_value=provider.GDNRecoverSSMOps(verify, binder))
    monkeypatch.setattr(provider, "load_gdn_recoverssm_backend", load)
    monkeypatch.setattr(config, "get_ascend_config", lambda: SimpleNamespace(gdn_recoverssm_backend="tilelang"))
    layer = SimpleNamespace(
        use_gdn_recoverssm=True,
        vllm_config=object(),
        head_k_dim=128,
        head_v_dim=128,
        num_k_heads=heads[0],
        num_v_heads=heads[1],
    )
    provider.initialize_gdn_recoverssm_backend(layer)
    assert layer._gdn_recoverssm_verify is verify
    assert layer._gdn_recoverssm_bind_commit is binder
    load.assert_called_once_with("tilelang")


def test_plan_storage_owns_all_rows():
    from vllm_ascend.attention.recoverssm_gdn import GDNRecoverSSMCommitPlan

    plan = GDNRecoverSSMCommitPlan.allocate(8, "cpu")
    assert plan.storage.shape == (6, 8)
    assert plan.storage.is_contiguous()
    plan.commit_lens.fill_(3)
    assert plan.storage[0].tolist() == [3] * 8
    assert plan.state_commit_lens.untyped_storage().data_ptr() == plan.storage.untyped_storage().data_ptr()


def test_tilelang_rejects_unsupported_device(monkeypatch):
    from vllm_ascend.device import device_config
    from vllm_ascend.device.hardware import AscendDeviceType

    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    with pytest.raises(ValueError, match="requires Ascend A3 or A5"):
        provider.load_gdn_recoverssm_backend("tilelang")


def test_tilelang_selects_a3_backend_on_a3(monkeypatch):
    import sys

    from vllm_ascend.device import device_config
    from vllm_ascend.device.hardware import AscendDeviceType

    verify_step = Mock()
    monkeypatch.setattr(device_config, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    monkeypatch.setitem(sys.modules, "tilelang", SimpleNamespace(language=object()))
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.tilelang_recoverssm_a3.backend",
        SimpleNamespace(verify_step=verify_step),
    )
    ops = provider.load_gdn_recoverssm_backend("tilelang")
    assert ops.verify is verify_step
    assert ops.bind_commit.func is provider.bind_commit
    assert ops.bind_commit.keywords["binder"].__module__.endswith("recovery")


@pytest.mark.parametrize("hv", [8, 16])
def test_a3_binding_keeps_pooled_pitch_and_reuses_descriptors(monkeypatch, hv):
    import torch
    from vllm_ascend.ops.tilelang_recoverssm_a3 import recovery

    from vllm_ascend.attention import recoverssm_gdn as contexts

    monkeypatch.setattr(contexts, "is_conv_state_dim_first", lambda: False)
    calls = Mock()
    monkeypatch.setattr(recovery, "commit", calls)
    channels = (hv + hv // 2) * 128
    state = torch.empty(3, hv * 16384 + 128)[:, : hv * 16384].view(3, hv, 128, 128)
    replay = torch.empty(3, hv * 1028 + 64)[:, : hv * 1028].view(3, hv, 4, 257)
    layer = SimpleNamespace(
        kv_cache=[torch.empty(3, 6, channels, dtype=torch.bfloat16), state, replay], num_k_heads=hv // 4, tp_size=1
    )
    ctx = contexts.GDNRecoverSSMCommitContext.create(
        [layer],
        spec_query_len=4,
        max_num_reqs=8,
        bind_commit=partial(provider.bind_commit, binder=recovery.bind_commit),
    )
    counts, indices = torch.tensor([2, 4], dtype=torch.int32), torch.tensor([1, 2], dtype=torch.int32)
    offsets = torch.tensor([0, 4, 8], dtype=torch.int32)
    ctx.commit(counts, indices, offsets)
    ctx.commit(counts, indices, offsets)
    first, second = calls.call_args_list
    assert first.kwargs["checkpoint"] is state
    assert first.kwargs["replay"] is replay
    assert state.stride(0) > hv * 16384
    assert first.kwargs["conv_table"] is second.kwargs["conv_table"]
    assert first.kwargs["plan_rows"] is second.kwargs["plan_rows"]
    assert first.kwargs["state_table"] is second.kwargs["state_table"]


def test_a3_binding_rejects_bf16_before_first_request():
    import torch
    from vllm_ascend.ops.tilelang_recoverssm_a3 import recovery

    with pytest.raises(ValueError, match="FP32"):
        recovery.bind_commit(
            plan=None,
            state_table=None,
            conv_table=None,
            checkpoint=torch.empty(1, 8, 128, 128, dtype=torch.bfloat16),
            replay=torch.empty(1),
            conv=None,
            window=4,
            history=3,
        )

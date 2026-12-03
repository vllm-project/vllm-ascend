# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend selection does not initialize an NPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.ops import gdn_recoverssm_backend as provider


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
    binder = Mock()
    load = Mock(return_value=provider.GDNRecoverSSMOps(verify, binder))
    monkeypatch.setattr(provider, "load_gdn_recoverssm_backend", load)
    monkeypatch.setattr(config, "get_ascend_config", lambda: SimpleNamespace(gdn_recoverssm_backend="tilelang"))
    layer = SimpleNamespace(
        use_gdn_recoverssm=True, head_k_dim=128, head_v_dim=128, num_k_heads=heads[0], num_v_heads=heads[1]
    )
    provider.initialize_gdn_recoverssm_backend(layer)
    assert layer._gdn_recoverssm_verify is verify
    assert layer._gdn_recoverssm_bind_commit is binder
    load.assert_called_once_with("tilelang")


def test_bind_commit_rejects_non_contiguous_plan_rows():
    import torch

    ctx = SimpleNamespace(
        layer_caches=[
            SimpleNamespace(
                checkpoint=torch.empty(2, 4, 128, 128),
                replay=torch.empty(2, 4, 4, 257),
                conv=torch.empty(2, 512, 6, dtype=torch.bfloat16),
            )
        ],
        commit_plan=SimpleNamespace(
            capacity=4,
            commit_lens=torch.empty(4, dtype=torch.int32),
            state_commit_lens=torch.empty(4, dtype=torch.int32),
        ),
        spec_query_len=4,
        conv_history_len=3,
        conv_shared_dim_stride=6,
        _state_commit_cache_address_stride_table=torch.ones(2, 2, 1, dtype=torch.int64),
        _conv_cache_address_stride_table=torch.ones(4, 1, dtype=torch.int64),
    )
    with pytest.raises(ValueError, match="contiguous"):
        provider.bind_commit(ctx)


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
    monkeypatch.setitem(
        sys.modules,
        "vllm_ascend.ops.tilelang_recoverssm_a3.backend",
        SimpleNamespace(verify_step=verify_step),
    )
    ops = provider.load_gdn_recoverssm_backend("tilelang")
    assert ops.verify is verify_step
    assert ops.bind_commit is provider.bind_commit_a3

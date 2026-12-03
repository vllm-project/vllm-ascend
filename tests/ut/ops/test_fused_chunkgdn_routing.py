# SPDX-License-Identifier: Apache-2.0
"""Worker, batch and graph dispatch for the A3 prefill kernel."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend.attention import gdn
from vllm_ascend.ops.tilelang.gdn import integration


@pytest.mark.parametrize(
    ("role", "eager", "pcp", "hardware_supports_fusion", "enabled"),
    [
        (None, True, 1, True, True),
        ("kv_producer", True, 1, True, True),
        ("kv_both", True, 1, True, True),
        ("kv_consumer", True, 1, True, False),
        ("kv_producer", False, 1, True, True),
        ("kv_producer", True, 2, True, False),
        ("kv_producer", True, 1, False, False),
    ],
)
def test_fused_prefill_worker_mode(monkeypatch, role, eager, pcp, hardware_supports_fusion, enabled):
    config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=eager),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
        kv_transfer_config=None if role is None else SimpleNamespace(is_kv_producer=role in ("kv_producer", "kv_both")),
    )
    profile = SimpleNamespace(supports=lambda capability: hardware_supports_fusion)
    monkeypatch.setattr(integration, "get_current_hardware_profile", lambda: profile)
    assert integration.can_use_fused_prefill_mode(config) is enabled


@pytest.fixture
def fused_layer(monkeypatch):
    layer = SimpleNamespace(vllm_config=object(), _ascend_internal_checkpoint_enabled=False, _exports_checkpoints=False)
    monkeypatch.setattr(integration, "can_use_fused_prefill_mode", lambda config: True)
    monkeypatch.setattr(integration, "find_layer_bundle", lambda layer: "bundle")
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: False)
    return layer


def _prefill(prefills=1, decodes=0, spec_decodes=0, checkpoint=None):
    return SimpleNamespace(
        num_prefills=prefills, num_decodes=decodes, num_spec_decodes=spec_decodes, checkpoint=checkpoint
    )


@pytest.mark.parametrize(
    ("capable", "exports", "boundary", "enabled"),
    [
        (False, False, False, True),
        (True, False, False, True),  # Scheduler split the prefill; no intermediate page is owned.
        (True, True, True, False),  # Export the true intermediate conv and recurrent states.
        (True, True, False, False),  # A cache-hit continuation must use the same recurrence.
        (True, False, True, False),  # Never consume unexpected pending export metadata.
    ],
)
def test_fused_prefill_checkpoint_routing(fused_layer, capable, exports, boundary, enabled):
    fused_layer._ascend_internal_checkpoint_enabled = capable
    fused_layer._exports_checkpoints = exports
    meta = _prefill(checkpoint=object() if boundary else None)
    assert (
        gdn._can_run_fused_prefill(fused_layer, meta, head_sharded_pcp=False, graph_mode=CUDAGraphMode.NONE) is enabled
    )


@pytest.mark.parametrize(
    ("mode", "capturing", "enabled"),
    [
        (CUDAGraphMode.NONE, False, True),
        (CUDAGraphMode.PIECEWISE, False, True),
        (CUDAGraphMode.PIECEWISE, True, False),
        (CUDAGraphMode.FULL, False, False),
        (CUDAGraphMode.NONE, True, False),
    ],
)
def test_only_runs_outside_captured_regions(fused_layer, monkeypatch, mode, capturing, enabled):
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: capturing)
    assert gdn._can_run_fused_prefill(fused_layer, _prefill(), head_sharded_pcp=False, graph_mode=mode) is enabled


@pytest.mark.parametrize(
    ("mode", "metadata", "enabled"),
    [
        (CUDAGraphMode.NONE, {"gdn": _prefill()}, True),
        (CUDAGraphMode.NONE, {"gdn": _prefill(0, 1)}, False),
        (CUDAGraphMode.NONE, {}, False),
        (CUDAGraphMode.NONE, None, False),
        (CUDAGraphMode.PIECEWISE, {"gdn": _prefill()}, False),
    ],
)
def test_only_eager_pure_prefill_can_fuse_output_norm(fused_layer, monkeypatch, mode, metadata, enabled):
    fused_layer.prefix = "gdn"
    context = SimpleNamespace(cudagraph_runtime_mode=mode, attn_metadata=metadata)
    monkeypatch.setattr(gdn, "get_forward_context", lambda: context)
    assert gdn._can_fuse_eager_norm(fused_layer, pcp_group=None) is enabled


def test_fused_prefill_declines_profile_pcp_decode_and_missing_bundle(fused_layer, monkeypatch):
    kwargs = dict(head_sharded_pcp=False, graph_mode=CUDAGraphMode.PIECEWISE)
    find = Mock(return_value=None)
    monkeypatch.setattr(integration, "find_layer_bundle", find)
    assert not gdn._can_run_fused_prefill(fused_layer, None, **kwargs)
    assert not gdn._can_run_fused_prefill(
        fused_layer, _prefill(), head_sharded_pcp=True, graph_mode=CUDAGraphMode.PIECEWISE
    )
    for prefills, decodes, spec_decodes in ((0, 1, 0), (1, 1, 0), (1, 0, 1), (0, 0, 0)):
        assert not gdn._can_run_fused_prefill(fused_layer, _prefill(prefills, decodes, spec_decodes), **kwargs)
    find.assert_not_called()
    assert not gdn._can_run_fused_prefill(fused_layer, _prefill(), **kwargs)
    find.assert_called_once_with(fused_layer)

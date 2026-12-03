# SPDX-License-Identifier: Apache-2.0
"""Mode and per-layer dispatch for the optional A3 prefill kernel."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.attention import gdn
from vllm_ascend.attention.gdn_config import configure_gdn_prefill
from vllm_ascend.ops.tilelang.gdn import integration


def _fused_vllm_config():
    config = SimpleNamespace(
        additional_config={"gdn_prefill_config": {"backend": "tilelang_fused", "artifact_dir": "bundle"}},
        kernel_config=SimpleNamespace(),
    )
    configure_gdn_prefill(config)
    return config


@pytest.mark.parametrize(
    ("role", "eager", "pcp", "hardware_supports_fusion", "enabled"),
    [
        (None, True, 1, True, True),
        ("kv_producer", True, 1, True, True),
        ("kv_both", True, 1, True, True),
        ("kv_consumer", True, 1, True, False),
        ("kv_producer", False, 1, True, False),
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
def test_fused_prefill_checkpoint_routing(monkeypatch, capable, exports, boundary, enabled):
    model = SimpleNamespace(
        prefix="linear_attn",
        vllm_config=_fused_vllm_config(),
        _ascend_internal_checkpoint_enabled=capable,
        _exports_checkpoints=exports,
    )
    prefill = SimpleNamespace(
        num_prefills=1, num_decodes=0, num_spec_decodes=0, checkpoint=object() if boundary else None
    )
    context = SimpleNamespace(attn_metadata={model.prefix: prefill})
    monkeypatch.setattr(integration, "can_use_fused_prefill_mode", lambda vllm_config: True)
    monkeypatch.setattr(gdn, "get_forward_context", lambda: context)
    assert gdn._can_run_fused_prefill(model, None) is enabled


def test_fused_prefill_declines_graph_profile_and_decode(monkeypatch):
    model = SimpleNamespace(prefix="target", vllm_config=SimpleNamespace(kernel_config=SimpleNamespace()))
    context = SimpleNamespace(attn_metadata=None)
    worker_mode = Mock(return_value=False)
    read_context = Mock(return_value=context)
    monkeypatch.setattr(gdn, "get_forward_context", read_context)
    monkeypatch.setattr(integration, "can_use_fused_prefill_mode", worker_mode)
    assert not gdn._can_run_fused_prefill(model, None)
    worker_mode.assert_not_called()
    model.vllm_config = _fused_vllm_config()
    assert not gdn._can_run_fused_prefill(model, object())  # head-sharded PCP layer
    worker_mode.assert_not_called()
    assert not gdn._can_run_fused_prefill(model, None)
    read_context.assert_not_called()  # Graph execution never reads per-batch Python metadata here.

    worker_mode.return_value = True
    assert not gdn._can_run_fused_prefill(model, None)
    context.attn_metadata = {}
    assert not gdn._can_run_fused_prefill(model, None)
    for prefills, decodes, spec_decodes in ((0, 1, 0), (1, 1, 0), (1, 0, 1), (0, 0, 0)):
        context.attn_metadata[model.prefix] = SimpleNamespace(
            num_prefills=prefills, num_decodes=decodes, num_spec_decodes=spec_decodes, checkpoint=None
        )
        assert not gdn._can_run_fused_prefill(model, None)

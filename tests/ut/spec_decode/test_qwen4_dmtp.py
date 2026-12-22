# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def dmtp_module():
    pytest.importorskip("vllm.v1.worker.gpu.spec_decode.dmtp.speculator")
    from vllm_ascend.worker.v2.spec_decode.dmtp import speculator

    return speculator


@pytest.mark.parametrize("padded_tokens", [3, 8])
def test_native_mtp_reuses_target_qsa_metadata(dmtp_module, monkeypatch, padded_tokens):
    native = SimpleNamespace(
        attn_layer_names={"native.attn", "native.raw_key_cache", "native.compressed_key_cache"},
        input_ids=torch.full((8,), 42),
        positions=torch.full((8,), 42),
        hidden=torch.ones(8, 4),
        forward=Mock(return_value=torch.ones(2, 2)),
    )
    speculator = object.__new__(dmtp_module.AscendDMTPSpeculator)
    speculator.native_mtp = native
    speculator.vllm_config = object()
    batch = SimpleNamespace(
        num_tokens=3,
        num_reqs=2,
        num_tokens_after_padding=padded_tokens,
        positions=torch.arange(8),
        is_padding=torch.arange(8) >= 3,
    )
    metadata = {name: object() for name in native.attn_layer_names}
    slots = {name: torch.arange(padded_tokens) for name in native.attn_layer_names}
    forward_context = Mock(return_value=nullcontext())
    monkeypatch.setattr(dmtp_module, "set_forward_context", forward_context)

    result = speculator._forward_native(batch, metadata, slots)

    torch.testing.assert_close(result, torch.ones(2, 2))
    native.forward.assert_called_once_with(2, padded_tokens)
    assert forward_context.call_args.args[0] is metadata
    assert forward_context.call_args.kwargs["slot_mapping"] is slots
    assert forward_context.call_args.kwargs["num_tokens"] == padded_tokens
    torch.testing.assert_close(native.input_ids[:3], torch.full((3,), 42))
    torch.testing.assert_close(native.input_ids[3:padded_tokens], torch.zeros(padded_tokens - 3, dtype=torch.long))
    torch.testing.assert_close(native.positions[3:padded_tokens], batch.positions[3:padded_tokens])
    torch.testing.assert_close(native.hidden[3:padded_tokens], torch.zeros(padded_tokens - 3, 4))

    metadata.pop("native.raw_key_cache")
    with pytest.raises(RuntimeError, match="native.raw_key_cache"):
        speculator._forward_native(batch, metadata, slots)


def test_native_mtp_requires_target_cache_groups(dmtp_module):
    speculator = object.__new__(dmtp_module.AscendDMTPSpeculator)
    speculator.native_mtp = SimpleNamespace(attn_layer_names={"native.attn", "native.raw_key_cache"})
    groups = [[SimpleNamespace(layer_names=["target.attn", "native.attn", "native.raw_key_cache"])]]
    speculator._init_native_attn_groups(None, groups, [])
    groups[0][0].layer_names.remove("native.raw_key_cache")
    with pytest.raises(RuntimeError, match="native.raw_key_cache"):
        speculator._init_native_attn_groups(None, groups, [])


def test_native_mtp_uses_target_model_config(dmtp_module):
    from vllm_ascend.models.qwen4_exp.mtp import _make_draft_vllm_config

    target = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="auto"),
        speculative_config=SimpleNamespace(
            custom_method="dmtp",
            draft_model_config=SimpleNamespace(architectures=["DFlash2Qwen4DMTPDraftModel"]),
            target_model_config=object(),
        ),
    )
    assert _make_draft_vllm_config(target, 32, 1) is target

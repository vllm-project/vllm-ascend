# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from vllm.lora.layers.base import BaseLayerWithLoRA

from vllm_ascend.lora.dsa import (
    dsa_prolog_has_active_lora,
    is_npu_stream_capturing,
    layer_needs_lora_path,
)
from vllm_ascend.lora.fused_moe import should_use_unfused_quant_moe_for_lora
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts
from vllm_ascend.quantization.quant_type import QuantType


class _DummyLoRALayer(BaseLayerWithLoRA):
    def __init__(self, *, no_lora: bool):
        self.punica_wrapper = SimpleNamespace(no_lora=no_lora)


def _patch_capturing(monkeypatch: pytest.MonkeyPatch, value) -> None:
    npu_ns = getattr(torch, "npu", None)
    if npu_ns is None:
        monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: value), raising=False)
    else:
        monkeypatch.setattr(npu_ns, "is_current_stream_capturing", lambda: value, raising=False)


def test_is_npu_stream_capturing_ignores_magicmock(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_capturing(monkeypatch, MagicMock())
    assert is_npu_stream_capturing() is False
    _patch_capturing(monkeypatch, True)
    assert is_npu_stream_capturing() is True
    _patch_capturing(monkeypatch, False)
    assert is_npu_stream_capturing() is False


@pytest.mark.parametrize(
    ("no_lora", "capturing", "expected"),
    [
        (True, False, False),
        (False, False, True),
        (True, True, True),
    ],
)
def test_dsa_prolog_and_layer_dynamic_lora_gate(
    monkeypatch: pytest.MonkeyPatch,
    no_lora: bool,
    capturing: bool,
    expected: bool,
) -> None:
    _patch_capturing(monkeypatch, capturing)
    wrapped = _DummyLoRALayer(no_lora=no_lora)
    attn = SimpleNamespace(wq_a=wrapped, wq_b=None, wkv=None, indexer=None)
    assert layer_needs_lora_path(wrapped) is expected
    assert dsa_prolog_has_active_lora(attn) is expected


@pytest.mark.parametrize(
    ("no_lora", "capturing", "dp_size", "expected"),
    [
        (True, False, 1, False),
        (False, False, 1, True),
        (True, True, 1, True),
        (True, False, 2, True),
    ],
)
def test_should_use_unfused_quant_moe_dynamic_gate(
    monkeypatch: pytest.MonkeyPatch,
    no_lora: bool,
    capturing: bool,
    dp_size: int,
    expected: bool,
) -> None:
    _patch_capturing(monkeypatch, capturing)
    ctx = SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=no_lora), dp_size=dp_size)
    assert should_use_unfused_quant_moe_for_lora(ctx, QuantType.W4A8) is expected
    assert should_use_unfused_quant_moe_for_lora(ctx, QuantType.W8A8) is expected
    assert should_use_unfused_quant_moe_for_lora(None, QuantType.W4A8) is False


@pytest.mark.parametrize(
    ("no_lora", "capturing", "expected"),
    [
        (True, False, False),
        (False, False, True),
        (True, True, True),
    ],
)
def test_shared_experts_needs_lora_linear_path(
    monkeypatch: pytest.MonkeyPatch,
    no_lora: bool,
    capturing: bool,
    expected: bool,
) -> None:
    _patch_capturing(monkeypatch, capturing)
    se: Any = AscendSharedExperts.__new__(AscendSharedExperts)
    se.layer = SimpleNamespace(gate_up_proj=_DummyLoRALayer(no_lora=no_lora), down_proj=None, expert_gate=None)
    se.lora_context = SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=no_lora))
    # Static check stays True so unsupported topologies still fail fast.
    assert se._force_lora_linear_path is True
    assert se._needs_lora_linear_path is expected


@pytest.mark.parametrize(
    ("no_lora", "capturing", "dp_size", "expected"),
    [
        (True, False, 1, True),
        (False, False, 1, False),
        (True, True, 1, False),
        (True, False, 2, False),
    ],
)
def test_dsa_v1_multistream_overlap_dynamic_gate(
    monkeypatch: pytest.MonkeyPatch,
    no_lora: bool,
    capturing: bool,
    dp_size: int,
    expected: bool,
) -> None:
    from vllm_ascend.attention.dsa_v1 import AscendDSAImpl

    _patch_capturing(monkeypatch, capturing)
    impl: Any = AscendDSAImpl.__new__(AscendDSAImpl)
    impl.multistream_dsv4_dsa_overlap = True
    impl.vllm_config = SimpleNamespace(
        lora_config=object(),
        parallel_config=SimpleNamespace(data_parallel_size=dp_size),
    )
    impl.wq_a = _DummyLoRALayer(no_lora=no_lora)
    impl.wq_b = None
    impl.wkv = None
    impl.indexer = None
    assert impl._overlap_enabled() is expected

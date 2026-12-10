# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""CPU unit tests for small-M UB-resident MoE routing guards and AllGather dispatch."""

from __future__ import annotations

from functools import partial
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.fused_moe.dataclass.token_dispatcher import MoEAllGatherCombineMetadata
from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithAllGather
from vllm_ascend.ops.triton import moe_small_m_routing as mod


def _fake_tensor(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype = torch.bfloat16,
    device_type: str = "npu",
    contiguous: bool = True,
) -> MagicMock:
    t = MagicMock(spec=torch.Tensor)
    t.shape = torch.Size(shape)
    t.ndim = len(shape)
    t.dtype = dtype
    t.device = SimpleNamespace(type=device_type)
    t.stride.return_value = 1 if contiguous else 2
    t.is_contiguous.return_value = contiguous
    return t


def _set_routing_profile(monkeypatch: pytest.MonkeyPatch, chip: AscendDeviceType, *, invariant: bool = False) -> None:
    monkeypatch.setattr(mod, "HAS_TRITON", True)
    monkeypatch.setattr(mod, "_is_super_kernel_enabled", lambda: False)
    monkeypatch.setattr(mod.envs, "VLLM_BATCH_INVARIANT", invariant)
    monkeypatch.setattr(mod, "get_current_hardware_profile", partial(get_hardware_profile, chip))


def test_init_routing_guards_dual_chip_and_quant_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    base_kwargs: dict[str, Any] = {
        "expert_map": None,
        "global_redundant_expert_num": 0,
        "num_experts": 256,
        "num_local_experts": 256,
        "quant_mode": -1,
        "dynamic_scale": None,
        "has_lora_active": False,
    }
    cases: tuple[tuple[AscendDeviceType, int, int, dict[str, Any], bool, bool], ...] = (
        (AscendDeviceType.A5, 16, 2048, {}, False, True),
        (AscendDeviceType.A5, 16, 2048, {"quant_mode": 1}, False, True),
        (AscendDeviceType.A5, 16, 2048, {"quant_mode": 3}, False, False),
        (AscendDeviceType.A5, 4, 4096, {"quant_mode": 1}, False, False),
        (AscendDeviceType.A5, 4, 4096, {"quant_mode": -1}, False, True),
        (AscendDeviceType.A5, 16, 2048, {"has_lora_active": True}, False, False),
        (AscendDeviceType.A5, 16, 2048, {"num_local_experts": 128}, False, False),
        (AscendDeviceType.A5, 17, 2048, {}, False, False),
        (AscendDeviceType.A2, 16, 2048, {}, False, False),
        (AscendDeviceType.A2, 8, 2048, {}, False, True),
        (AscendDeviceType.A2, 8, 2048, {"quant_mode": 1}, False, True),
        (AscendDeviceType.A3, 8, 2048, {}, False, False),
        (AscendDeviceType._310P, 8, 2048, {}, False, False),
        (AscendDeviceType.A2, 8, 2048, {}, True, False),
    )
    for chip, tokens, width, overrides, invariant, expected in cases:
        _set_routing_profile(monkeypatch, chip, invariant=invariant)
        x = _fake_tensor((tokens, width))
        ids = _fake_tensor((tokens, 8), dtype=torch.int32)
        eligible = mod.can_use_small_m_moe_init_routing(x, ids, **{**base_kwargs, **overrides})
        assert eligible is expected, (chip, tokens, width, overrides, invariant)


def test_unpermute_guards_a5_m8_and_disabled_on_a2(monkeypatch: pytest.MonkeyPatch) -> None:
    perm8 = _fake_tensor((64, 2048))
    idx8 = _fake_tensor((64,), dtype=torch.int32)
    probs8 = _fake_tensor((8, 8))
    for chip, expected in (
        (AscendDeviceType.A5, True),
        (AscendDeviceType.A2, False),
        (AscendDeviceType.A3, False),
        (AscendDeviceType._310P, False),
    ):
        _set_routing_profile(monkeypatch, chip)
        eligible = mod.can_use_small_m_moe_token_unpermute(
            perm8,
            idx8,
            probs8,
            num_experts=256,
            num_local_experts=256,
            has_lora_active=False,
        )
        assert eligible is expected, chip


@pytest.mark.parametrize(
    ("num_tokens", "ids_tokens", "hidden_size", "top_k", "num_experts", "quant_mode", "match"),
    [
        (2, 1, 2048, 8, 256, -1, "Routing input mismatch or out of bounds"),
        (4, 4, 0, 8, 256, -1, "Routing input mismatch or out of bounds"),
        (4, 4, 2048, 0, 256, -1, "Routing input mismatch or out of bounds"),
        (4, 4, 2048, mod.SMALL_M_MAX_TOPK + 1, 256, -1, "Routing input mismatch or out of bounds"),
        (mod.SMALL_M_MAX_TOKENS + 1, mod.SMALL_M_MAX_TOKENS + 1, 2048, 8, 256, -1, "Routing input mismatch"),
        (17, 17, 2048, 16, 256, -1, "Routing input mismatch or out of bounds"),
        (4, 4, 2048, 8, mod.SMALL_M_MAX_EXPERTS + 1, -1, "Routing input mismatch or out of bounds"),
        (4, 4, 4096, 8, 256, 1, "Unsupported quant_mode"),
        (4, 4, 2048, 8, 256, 3, "Unsupported quant_mode"),
    ],
)
def test_routing_shape_validation_boundaries(
    num_tokens: int, ids_tokens: int, hidden_size: int, top_k: int, num_experts: int, quant_mode: int, match: str
) -> None:
    x = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16)
    ids = torch.empty((ids_tokens, top_k), dtype=torch.int32)
    with pytest.raises(ValueError, match=match):
        mod.small_m_moe_init_routing(x, ids, num_experts=num_experts, quant_mode=quant_mode)

    # Unpermute rejects mismatched/non-1D sorted_indices and zero hidden_size.
    for perm_shape, idx_shape in (((8, 2048), (7,)), ((8, 2048), (8, 1)), ((8, 0), (8,))):
        with pytest.raises(ValueError, match="Unpermute input mismatch or out of bounds"):
            mod.small_m_moe_token_unpermute(
                torch.empty(perm_shape, dtype=torch.bfloat16),
                torch.empty(idx_shape, dtype=torch.int32),
                torch.empty((1, 8), dtype=torch.bfloat16),
            )


def test_allgather_token_combine_routes_to_small_m_triton_when_eligible() -> None:
    dispatcher = object.__new__(TokenDispatcherWithAllGather)
    dispatcher.num_experts = 256
    dispatcher.num_experts_local = 256
    dispatcher.lora_context = None

    hidden = torch.randn((8, 16), dtype=torch.bfloat16)
    idx = torch.arange(8, dtype=torch.int32)
    weights = torch.ones((1, 8), dtype=torch.float32)
    meta = MoEAllGatherCombineMetadata(
        topk_weights=weights,
        expanded_row_idx=idx,
        restore_shape=torch.Size((1, 16)),
    )
    expected = torch.randn((1, 16), dtype=torch.bfloat16)

    with (
        patch("vllm_ascend.ops.fused_moe.token_dispatcher.can_use_small_m_moe_token_unpermute", return_value=True),
        patch(
            "vllm_ascend.ops.fused_moe.token_dispatcher.small_m_moe_token_unpermute", return_value=expected
        ) as mock_triton,
        patch("vllm_ascend.ops.fused_moe.token_dispatcher.DeviceOperator.npu_moe_token_unpermute") as mock_aclnn,
    ):
        out = dispatcher.token_combine(hidden, meta)

    assert out is expected
    mock_triton.assert_called_once()
    mock_aclnn.assert_not_called()


def test_kernel_cache_count_counts_compiled_variants_in_triton_device_caches() -> None:
    """Verify _kernel_cache_count reads entry[0] on Triton 3.6.0.post2 5-tuple caches."""
    import importlib
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    with patch.dict(sys.modules, {"torch_npu": MagicMock()}):
        npu_test_mod = importlib.import_module(
            "tests.e2e.nightly.single_node.ops.singlecard_ops.triton.test_moe_small_m_routing_npu"
        )

    compiled = {"v0": object()}
    kernel_v36 = SimpleNamespace(device_caches={0: (compiled, None, None, None, None)})
    before = npu_test_mod._kernel_cache_count(kernel_v36)
    assert before == 1 and before > 0

    compiled["v1"] = object()
    after = npu_test_mod._kernel_cache_count(kernel_v36)
    assert after == 2 and after != before

    kernel_legacy = SimpleNamespace(cache={0: {"a": object(), "b": object()}})
    assert npu_test_mod._kernel_cache_count(kernel_legacy) == 2

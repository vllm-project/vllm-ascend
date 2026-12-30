# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Warmup registry integration tests for MoeLoraW13FusedKernel."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.model_executor.warmup.kernel_warmup import kernel_warmup
from vllm_ascend.ops.triton import moe_lora_w13
from vllm_ascend.utils import AscendDeviceType


def test_kernel_warmup_registers_moe_lora_w13_from_moe_config_swiglu_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify kernel_warmup discovers module.moe_config.swiglu_limit and registers W13 warmup keys."""
    registry = make_registry()
    moe_mod = SimpleNamespace(
        local_num_experts=48,
        moe_config=SimpleNamespace(swiglu_limit=7.0),
        _ascend_moe_lora_context=SimpleNamespace(
            w13_lora_a_stacked=(torch.zeros((1, 48, 8, 7168), dtype=torch.bfloat16),),
            w13_lora_b_stacked=(torch.zeros((1, 48, 4096, 8), dtype=torch.bfloat16),),
        ),
    )
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(enable_jit_warmup=True),
        lora_config=SimpleNamespace(max_lora_rank=8),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    worker = SimpleNamespace(
        vllm_config=config,
        model_runner=SimpleNamespace(
            vllm_config=config,
            jit_warmup_registry=registry,
            model=SimpleNamespace(modules=lambda: [moe_mod]),
        ),
    )

    calls: list[dict[str, object]] = []
    fake_kernel = SimpleNamespace(register_warmup=lambda **kw: calls.append(kw))
    monkeypatch.setattr(moe_lora_w13, "_MOE_LORA_W13_KERNEL", fake_kernel)
    monkeypatch.setattr(moe_lora_w13, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    with (
        patch("vllm_ascend.model_executor.warmup.kernel_warmup.HAS_TRITON", True),
        patch("vllm_ascend.ops.triton.paged_mqa_rows.register_paged_mqa_rows_warmup"),
        patch("vllm_ascend.model_executor.warmup.kernel_warmup._register_dcp_warmup"),
        patch("vllm_ascend.model_executor.warmup.kernel_warmup._register_dspark_swa_indices_warmup", return_value=0),
        patch("vllm_ascend.model_executor.warmup.kernel_warmup._prune_unlaunchable_registrations", return_value=0),
        patch.object(registry, "warmup", Mock()),
    ):
        kernel_warmup(worker)  # type: ignore[arg-type]

    assert len(calls) == 1
    assert calls[0]["inter_size"] == 2048
    assert calls[0]["num_local_experts"] == 48
    assert calls[0]["ranks"] == (1, 2, 4, 8)
    assert calls[0]["has_limit_variants"] == (False, True)

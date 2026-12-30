# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.lora import quant_moe
from vllm_ascend.lora.lora_ops import bgmv_expand_slice, bgmv_shrink
from vllm_ascend.ops.triton.moe_lora_w13 import _moe_lora_w13_fused_swiglu_quant_fake


def test_w13_fused_fake_impl_shapes_and_dtypes() -> None:
    num_rows, hidden_size, inter_size, rank = 12, 64, 32, 8
    x = torch.zeros((num_rows, hidden_size), dtype=torch.bfloat16)
    gate_up = torch.zeros((num_rows, inter_size * 2), dtype=torch.bfloat16)
    a0 = torch.zeros((4, rank, hidden_size), dtype=torch.bfloat16)
    b0 = torch.zeros((4, inter_size, rank), dtype=torch.bfloat16)
    idx = torch.zeros((num_rows,), dtype=torch.int64)
    gl = torch.tensor([6, 12], dtype=torch.int32)

    act, q, scale = _moe_lora_w13_fused_swiglu_quant_fake(x, gate_up, a0, a0, b0, b0, idx, idx, gl, 0, 0.0, True)
    assert act.shape == (num_rows, inter_size)
    assert act.dtype == torch.bfloat16
    assert q.shape == (num_rows, inter_size)
    assert q.dtype == torch.int8
    assert scale.shape == (num_rows,)
    assert scale.dtype == torch.float32


@pytest.mark.parametrize("slices", [1, 2])
def test_try_fused_w13_dispatches_1slice_and_2slice(monkeypatch: pytest.MonkeyPatch, slices: int) -> None:
    num_rows, hidden_size, inter_size, rank, num_experts = 16, 64, 32, 8, 2
    x = torch.randn((num_rows, hidden_size), dtype=torch.bfloat16)
    gate_up = torch.randn((num_rows, inter_size * 2), dtype=torch.bfloat16)
    group_list = torch.tensor([8, 16], dtype=torch.int32)
    expert_per_row = torch.cat([torch.zeros(8, dtype=torch.int64), torch.ones(8, dtype=torch.int64)])
    lora_per_row = torch.cat([torch.zeros(12, dtype=torch.int64), torch.full((4,), -1, dtype=torch.int64)])

    w13_a: tuple[torch.Tensor, ...]
    w13_b: tuple[torch.Tensor, ...]
    if slices == 1:
        w13_a = (torch.randn((1, num_experts, rank, hidden_size), dtype=torch.bfloat16),)
        w13_b = (torch.randn((1, num_experts, inter_size * 2, rank), dtype=torch.bfloat16),)
    else:
        w13_a = (
            torch.randn((1, num_experts, rank, hidden_size), dtype=torch.bfloat16),
            torch.randn((1, num_experts, rank, hidden_size), dtype=torch.bfloat16),
        )
        w13_b = (
            torch.randn((1, num_experts, inter_size, rank), dtype=torch.bfloat16),
            torch.randn((1, num_experts, inter_size, rank), dtype=torch.bfloat16),
        )

    lora_ctx = SimpleNamespace(
        fully_sharded=False,
        tp_size=1,
        top_k=8,
        punica_wrapper=SimpleNamespace(
            _use_torch_ops=False,
            bgmv_shrink=bgmv_shrink,
            bgmv_expand_slice=bgmv_expand_slice,
        ),
        w13_lora_a_stacked=w13_a,
        w13_lora_b_stacked=w13_b,
        adapter_enabled=torch.tensor([1], dtype=torch.int64),
    )

    captured: dict[str, tuple] = {}

    def _fake_op(*args):
        captured["args"] = args
        return (
            torch.zeros((num_rows, inter_size), dtype=torch.bfloat16),
            torch.zeros((num_rows, inter_size), dtype=torch.int8),
            torch.zeros((num_rows,), dtype=torch.float32),
        )

    # CPU tensor must fall back cleanly when device check is unpatched.
    assert (
        quant_moe._try_fused_w13_swiglu_quant(lora_ctx, x, gate_up, (expert_per_row, lora_per_row), group_list, 0, 0.0)
        is None
    )

    monkeypatch.setattr(quant_moe, "_is_w13_triton_device_ready", lambda _t: True)
    monkeypatch.setattr(quant_moe, "_ensure_w13_triton_op", lambda: None)
    monkeypatch.setattr(torch.ops.vllm, "moe_lora_w13_fused_swiglu_quant", _fake_op, raising=False)

    res = quant_moe._try_fused_w13_swiglu_quant(
        lora_ctx, x, gate_up, (expert_per_row, lora_per_row), group_list, 0, 7.0
    )
    assert res is not None
    act, q, scale = res
    assert act.shape == (num_rows, inter_size)
    assert q.shape == (num_rows, inter_size)
    assert scale.shape == (num_rows,)

    args = captured["args"]
    # args[-1] is shared_a: True for 1-slice 3D, False for distinct 2-slice 2D.
    assert args[-1] is (slices == 1)
    assert args[-2] == 7.0
    shrink_idx = args[6]
    assert torch.equal(shrink_idx[:8], torch.zeros(8, dtype=torch.int64))
    assert torch.equal(shrink_idx[8:12], torch.ones(4, dtype=torch.int64))
    assert torch.equal(shrink_idx[12:], torch.full((4,), -1, dtype=torch.int64))

    # Large prefill (est_tokens > 160) must fall back to avoid vector-loop TTFT regression.
    big_rows = 161 * 8
    big_x = torch.zeros((big_rows, hidden_size), dtype=torch.bfloat16)
    big_gu = torch.zeros((big_rows, inter_size * 2), dtype=torch.bfloat16)
    big_exp = torch.zeros((big_rows,), dtype=torch.int64)
    big_lora = torch.zeros((big_rows,), dtype=torch.int64)
    assert (
        quant_moe._try_fused_w13_swiglu_quant(lora_ctx, big_x, big_gu, (big_exp, big_lora), group_list, 0, 0.0) is None
    )


@pytest.mark.parametrize(("swiglu_limit", "expected_limits"), [(0.0, (False,)), (7.0, (False, True))])
def test_register_moe_lora_w13_warmup_from_runner(
    monkeypatch: pytest.MonkeyPatch,
    swiglu_limit: float,
    expected_limits: tuple[bool, ...],
) -> None:
    from vllm_ascend.ops.triton import moe_lora_w13
    from vllm_ascend.utils import AscendDeviceType

    calls: list[dict[str, object]] = []
    fake_kernel = SimpleNamespace(register_warmup=lambda **kw: calls.append(kw))
    monkeypatch.setattr(moe_lora_w13, "_MOE_LORA_W13_KERNEL", fake_kernel)
    monkeypatch.setattr(moe_lora_w13, "get_ascend_device_type", lambda: AscendDeviceType.A3)

    # Mirror real AscendRoutedExperts, which stores swiglu_limit on module.moe_config.
    moe_mod = SimpleNamespace(
        local_num_experts=48,
        moe_config=SimpleNamespace(swiglu_limit=swiglu_limit),
        _ascend_moe_lora_context=SimpleNamespace(
            w13_lora_a_stacked=(torch.zeros((1, 48, 8, 7168), dtype=torch.bfloat16),),
            w13_lora_b_stacked=(torch.zeros((1, 48, 4096, 8), dtype=torch.bfloat16),),
        ),
    )
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            lora_config=SimpleNamespace(max_lora_rank=8),
            model_config=SimpleNamespace(dtype=torch.bfloat16),
        ),
        model=SimpleNamespace(modules=lambda: [moe_mod]),
    )
    assert moe_lora_w13.register_moe_lora_w13_warmup_from_runner(runner) == 1
    assert len(calls) == 1
    assert calls[0]["inter_size"] == 2048
    assert calls[0]["num_local_experts"] == 48
    assert calls[0]["ranks"] == (1, 2, 4, 8)
    assert calls[0]["has_limit_variants"] == expected_limits


def test_try_fused_w13_reuses_precomputed_indices_without_rebuild(monkeypatch) -> None:
    from vllm_ascend.lora import quant_moe

    captured: dict[str, torch.Tensor] = {}

    def _fake_op(x, gate_up, a0, a1, b0, b1, shrink_idx, expand_idx, gl, gl_type, swiglu_limit, shared_a):
        captured["shrink_idx"] = shrink_idx
        captured["expand_idx"] = expand_idx
        return x, x.to(torch.int8), torch.ones((x.shape[0],), dtype=torch.float32)

    monkeypatch.setattr(quant_moe, "_is_w13_triton_device_ready", lambda _t: True)
    monkeypatch.setattr(quant_moe, "_has_default_punica_moe_ops", lambda _pw: True)
    monkeypatch.setattr(quant_moe, "_ensure_w13_triton_op", lambda: None)
    monkeypatch.setattr(quant_moe.torch.ops.vllm, "moe_lora_w13_fused_swiglu_quant", _fake_op, raising=False)

    num_rows, hidden, inter, experts, rank = 6, 32, 64, 4, 8
    per_expert_idx = torch.tensor([0, 1, 2, 3, -1, 1], dtype=torch.int64)
    ctx = SimpleNamespace(
        fully_sharded=False,
        tp_size=1,
        top_k=2,
        punica_wrapper=SimpleNamespace(),
        w13_lora_a_stacked=(torch.zeros((1, experts, rank, hidden), dtype=torch.bfloat16),),
        w13_lora_b_stacked=(torch.zeros((1, experts, 2 * inter, rank), dtype=torch.bfloat16),),
        adapter_enabled=torch.tensor([1], dtype=torch.int64),
        precomputed_moe_lora_indices=(per_expert_idx, None, None, experts),
    )
    # Simulate write_expert_lora=False where expert_out == lora_out == per_expert_idx.
    res = quant_moe._try_fused_w13_swiglu_quant(
        ctx,
        torch.zeros((num_rows, hidden), dtype=torch.bfloat16),
        torch.zeros((num_rows, 2 * inter), dtype=torch.bfloat16),
        (per_expert_idx, per_expert_idx),
        torch.tensor([2, 2, 1, 1], dtype=torch.int64),
        1,
        0.0,
    )
    assert res is not None
    assert captured["shrink_idx"] is per_expert_idx
    assert captured["expand_idx"] is per_expert_idx

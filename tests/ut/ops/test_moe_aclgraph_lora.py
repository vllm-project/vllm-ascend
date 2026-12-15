# SPDX-License-Identifier: Apache-2.0
"""Unit tests for generic MoE/EP and ACLGraph LoRA compatibility on Ascend."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import vllm.lora.utils
from vllm.config import LoRAConfig, VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA

from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
from vllm_ascend.ascend_forward_context import MoECommType, select_ep_lora_moe_comm_type, select_moe_comm_method
from vllm_ascend.device.hardware_profile import MoECommPolicy
from vllm_ascend.lora.fused_moe import (
    AscendFusedMoE3DWithLoRA,
    AscendFusedMoEWithLoRA,
    _recover_moe_lora_routing_all2all,
    _recover_moe_lora_routing_allgather,
    all2all_lora_indices,
    postprocess_lora_indices,
    preprocess_lora_indices,
)
from vllm_ascend.lora.utils import AscendGateLinearWithLoRA, refresh_all_lora_classes
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.gate_linear import AscendGateLinear
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAll2All, PrepareAndFinalizeWithAllGather
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts, SharedExpertMLPPath
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import clear_enable_sp


class _DummyLoRALinear(BaseLayerWithLoRA):
    def __init__(self, base_layer: torch.nn.Linear, delta: torch.Tensor) -> None:
        super().__init__()
        self.base_layer = base_layer
        self._delta = delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + x @ self._delta.t()


class _DummyMoERunner(torch.nn.Module):
    def __init__(self, dp_size: int, expert_placement_strategy: str = "linear") -> None:
        super().__init__()
        self.moe_config = SimpleNamespace(
            dp_size=dp_size,
            is_act_and_mul=True,
            hidden_dim=16,
            num_local_experts=2,
            num_experts=4,
            intermediate_size_per_partition=8,
            moe_parallel_config=SimpleNamespace(tp_size=1, tp_rank=0, ep_rank=0, use_ep=True),
        )
        self.expert_placement_strategy = expert_placement_strategy
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.lora_context_set: Any = None

    def set_lora_context(self, lora_context: Any) -> None:
        self.lora_context_set = lora_context

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2.0


def test_ascend_config_disables_shared_expert_dp_under_lora(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    try:
        clear_ascend_config()
        clear_enable_sp()
        vc = VllmConfig()
        vc.parallel_config.tensor_parallel_size = 2
        vc.parallel_config.data_parallel_size = 2
        vc.parallel_config.enable_expert_parallel = True
        vc.additional_config = {"enable_shared_expert_dp": True}
        vc.lora_config = LoRAConfig(max_loras=1, max_lora_rank=8)
        with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
            assert init_ascend_config(vc).enable_shared_expert_dp is False
    finally:
        clear_ascend_config()
        clear_enable_sp()


def test_shared_expert_and_router_gate_lora_bypass_quant_and_fp32_shortcuts() -> None:
    base_gu = torch.nn.Linear(16, 32, bias=False)
    base_gu.weight_scale = torch.ones(32)  # type: ignore[attr-defined]
    base_gu.output_size_per_partition = 128  # type: ignore[attr-defined]
    base_down = torch.nn.Linear(16, 16, bias=False)
    base_down.weight_scale = torch.ones(16)  # type: ignore[attr-defined]

    se = object.__new__(AscendSharedExperts)
    se.lora_context = None
    se.quant_type = QuantType.W8A8
    se.multistream_overlap = True
    se._a8_int_fused_activation_supported = True
    se.layer = SimpleNamespace(gate_up_proj=_DummyLoRALinear(base_gu, torch.zeros(32, 16)), down_proj=base_down)
    assert se._select_mlp_path() is SharedExpertMLPPath.LINEAR_WRAPPER
    x = torch.randn(2, 16)
    assert se._prepare_linear_input_for_overlap(se.layer.gate_up_proj, x) is x
    se.quant_type = QuantType.W8A8MXFP
    assert se._can_fuse_w8a8_mxfp_activation(torch.randn(2, 32, dtype=torch.bfloat16)) is False

    # The real manager must preserve the gate alias for all target filters on both pins.
    from vllm.lora.layers import ReplicatedLinearWithLoRA
    from vllm.lora.model_manager import DEFAULT_LANGUAGE_WRAPPER_KEY, LoRAModelManager
    from vllm.model_executor.custom_op import op_registry_oot
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from vllm_ascend.ops.linear import AscendReplicatedLinear

    class _SimplePunica:
        def __init__(self) -> None:
            self.no_lora = False
            self.calls = 0

        def add_lora_linear(self, y, x, lora_a_stacked, lora_b_stacked, scale, _slices, **_kw):
            # Mirror Ascend bgmv_expand/sgmv_expand TORCH_CHECK(kHalf || kBFloat16).
            assert y.dtype in (torch.float16, torch.bfloat16), f"only support half and bf16, got {y.dtype}"
            assert x.dtype in (torch.float16, torch.bfloat16), f"only support half and bf16, got {x.dtype}"
            self.calls += 1
            delta = (x.float() @ lora_a_stacked[0][0, 0].float().t()) @ lora_b_stacked[0][0, 0].float().t()
            y.add_(delta.to(y.dtype) * scale)
            return y

    def _make_gate_model():
        real_gate = object.__new__(AscendGateLinear)
        torch.nn.Module.__init__(real_gate)
        real_gate.input_size = 8
        real_gate.output_size = 4
        real_gate.output_size_per_partition = 4
        real_gate.tp_size = 1
        real_gate.tp_rank = 0
        real_gate.params_dtype = torch.float32
        real_gate.weight = torch.nn.Parameter(torch.full((4, 8), 0.2501234, dtype=torch.float32))
        real_gate.weight_fp32 = real_gate.weight.detach()  # type: ignore[attr-defined]
        real_gate.bias = None
        real_gate.skip_bias_add = False
        real_gate.return_bias = True
        real_gate.is_unquantized = True
        real_gate.out_dtype = torch.float32
        real_gate.quant_method = UnquantizedLinearMethod()

        runner = object.__new__(AscendMoERunner)
        torch.nn.Module.__init__(runner)
        runner.gate = real_gate
        runner.w2_weight = torch.nn.Parameter(torch.empty((4, 8, 4), dtype=torch.bfloat16))
        runner.hidden_size = 8
        runner.intermediate_size_per_partition = 4
        runner.layer_name = "model.layers.0.mlp.experts"
        runner.moe_config = SimpleNamespace(
            dp_size=2,
            num_experts=4,
            num_local_experts=4,
            is_act_and_mul=True,
            is_lora_enabled=True,
            moe_parallel_config=SimpleNamespace(tp_size=1, tp_rank=0, ep_size=1, ep_rank=0, use_ep=False),
        )
        model = torch.nn.Module()
        model.config = None
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        mlp = torch.nn.Module()
        model.model.layers[0].mlp = mlp
        mlp.gate = real_gate
        mlp.experts = runner
        return model, mlp, real_gate, runner

    cases = (
        (None, True),
        (["gate", "experts"], True),
        (["model.layers.0.mlp.gate", "experts"], True),
        (["model.layers.0.mlp.gate"], False),
        (["model.layers.0.mlp.gate", "model.layers.0.mlp.experts.gate"], False),
    )
    gx = torch.ones((2, 8), dtype=torch.bfloat16)
    lora_a = torch.ones((8, 8), dtype=torch.bfloat16)
    lora_b = torch.full((4, 8), 0.25, dtype=torch.bfloat16)
    lora_delta = (gx.float() @ lora_a.float().t()) @ lora_b.float().t()
    assert lora_delta.abs().sum().item() > 0

    for target_modules, expect_moe_wrapped in cases:
        model, mlp, real_gate, runner = _make_gate_model()
        simple_punica = _SimplePunica()
        with (
            patch.dict(op_registry_oot, ReplicatedLinear=AscendReplicatedLinear, GateLinear=AscendGateLinear),
            patch.object(vllm.lora.utils, "_all_lora_classes", vllm.lora.utils._all_lora_classes),
        ):
            refresh_all_lora_classes()
            lora_cfg = LoRAConfig(
                max_loras=1, max_lora_rank=8, lora_dtype=torch.bfloat16, target_modules=target_modules
            )
            assert not ReplicatedLinearWithLoRA.can_replace_layer(real_gate, lora_cfg, [], model_config=None)

            manager = object.__new__(LoRAModelManager)
            manager.model = model
            manager.lora_config = lora_cfg
            manager.supported_lora_modules = ["gate", "experts"]
            manager.supported_modules_to_save = set()
            manager.packed_modules_mapping = {}
            manager._is_3d_moe_model = False
            manager._is_non_gated_moe = False
            manager.modules = {}
            manager.supports_mm = False
            manager.punica_wrapper_mapping = {DEFAULT_LANGUAGE_WRAPPER_KEY: simple_punica}
            manager._create_lora_modules()

            assert isinstance(mlp.gate, AscendGateLinearWithLoRA)
            assert isinstance(mlp.gate, BaseLayerWithLoRA)
            assert "model.layers.0.mlp.gate" in manager.modules
            assert "model.layers.0.mlp.experts.gate" not in manager.modules
            assert runner.gate is mlp.gate
            if isinstance(mlp.experts, AscendFusedMoEWithLoRA):
                assert mlp.experts.base_layer is runner
                assert mlp.experts.gate is mlp.gate
                assert mlp.experts.base_layer.gate is mlp.gate
            else:
                assert mlp.experts is runner
                assert not expect_moe_wrapped

        mlp.gate.set_lora(0, lora_a, lora_b)
        base_logits = torch.nn.functional.linear(gx.float(), real_gate.weight)
        expected = base_logits + lora_delta
        assert expected.dtype == torch.float32
        out_linear = runner._apply_router_linear(gx)
        assert out_linear.dtype == torch.float32
        torch.testing.assert_close(out_linear, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(runner._compute_router_logits(gx, gx), expected, atol=1e-6, rtol=1e-6)

        # Verify 3D inputs and no_lora fast path preserve fp32 router logits.
        out_3d, _ = mlp.gate(gx.unsqueeze(0))
        assert out_3d.shape == (1, 2, 4) and out_3d.dtype == torch.float32
        torch.testing.assert_close(out_3d.squeeze(0), expected, atol=1e-6, rtol=1e-6)

        calls_before = simple_punica.calls
        simple_punica.no_lora = True
        out_no_lora, _ = mlp.gate(gx)
        assert simple_punica.calls == calls_before
        assert out_no_lora.dtype == torch.float32
        torch.testing.assert_close(out_no_lora, base_logits, atol=1e-6, rtol=1e-6)
        simple_punica.no_lora = False

        # Verify fp16/bf16 out_dtype delegates directly without extra cast.
        real_gate.out_dtype = torch.bfloat16
        out_bf16, _ = mlp.gate(gx)
        assert out_bf16.dtype == torch.bfloat16
        torch.testing.assert_close(out_bf16, (base_logits.to(torch.bfloat16) + lora_delta.to(torch.bfloat16)))
        real_gate.out_dtype = torch.float32


def test_prepare_allgather_ep_group_skips_dynamic_quant_only_when_lora_active() -> None:
    prep = object.__new__(PrepareAndFinalizeWithAllGather)
    prep.dynamic_mx_quant_scale_alg = 0
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    logits = torch.randn(2, 4, dtype=torch.bfloat16)

    lora_ctx = SimpleNamespace(punica_wrapper=SimpleNamespace(no_lora=False))
    prep.set_lora_context(lora_ctx)
    with (
        patch("vllm_ascend.ops.fused_moe.prepare_finalize.torch_npu") as mock_npu,
        patch(
            "vllm_ascend.ops.fused_moe.prepare_finalize.torch.ops.vllm.maybe_all_gather_and_maybe_unpad",
            side_effect=lambda t: t,
        ),
    ):
        for qtype in (QuantType.W8A8, QuantType.W8A8MXFP, QuantType.W4A8MXFP, QuantType.W4A4MXFP):
            out = prep._prepare_with_ep_group(x, logits, qtype)
            assert out.pertoken_scale is None
        mock_npu.npu_dynamic_quant.assert_not_called()
        mock_npu.npu_dynamic_mx_quant.assert_not_called()

        # A base-only batch must still quantize after an active batch.
        lora_ctx.punica_wrapper.no_lora = True
        fake_scale = torch.ones(2, dtype=torch.float32)
        mock_npu.npu_dynamic_quant.return_value = (x.to(torch.int8), fake_scale)
        out = prep._prepare_with_ep_group(x, logits, QuantType.W8A8)
        assert out.pertoken_scale is fake_scale
        mock_npu.npu_dynamic_quant.assert_called_once()


def test_ep_lora_selects_allgather_under_aclgraph_and_recovers_ep_routing() -> None:
    def _make_ep_cfg(mode, *, dp_size=1, enable_ep=True, lora=True):
        return SimpleNamespace(
            lora_config=object() if lora else None,
            compilation_config=SimpleNamespace(cudagraph_mode=mode) if mode is not None else None,
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                enable_expert_parallel=enable_ep,
                tensor_parallel_size=2 // dp_size,
                data_parallel_size=dp_size,
                world_size_across_dp=2,
                pipeline_parallel_size=1,
            ),
            model_config=SimpleNamespace(is_moe=True),
            speculative_config=SimpleNamespace(draft_model_config=object()),
        )

    ep_dp2_cfg = _make_ep_cfg(CUDAGraphMode.FULL_DECODE_ONLY, dp_size=2)
    tp_cfg = _make_ep_cfg(CUDAGraphMode.FULL_DECODE_ONLY, enable_ep=False)
    no_lora_cfg = _make_ep_cfg(CUDAGraphMode.NONE, lora=False)

    with (
        patch("vllm_ascend.ascend_forward_context.is_moe_model", return_value=True),
        patch("vllm_ascend.ascend_forward_context.is_drafter_moe_model", return_value=True),
        patch("vllm_ascend.ascend_forward_context.get_ep_group", return_value=SimpleNamespace(world_size=2)),
        patch("vllm_ascend.ascend_forward_context.get_standard_mc2_capacity", return_value=128),
        patch(
            "vllm_ascend.ascend_forward_context.get_current_hardware_profile",
            return_value=SimpleNamespace(moe_comm_policy=MoECommPolicy.ALLGATHER),
        ),
    ):
        for mode, expected in (
            (CUDAGraphMode.NONE, MoECommType.ALLTOALL),
            (None, MoECommType.ALLTOALL),
            (CUDAGraphMode.PIECEWISE, MoECommType.ALLGATHER),
            (CUDAGraphMode.FULL, MoECommType.ALLGATHER),
            (CUDAGraphMode.FULL_DECODE_ONLY, MoECommType.ALLGATHER),
            (CUDAGraphMode.FULL_AND_PIECEWISE, MoECommType.ALLGATHER),
        ):
            cfg = _make_ep_cfg(mode)
            assert select_ep_lora_moe_comm_type(cfg) is expected, mode
            assert select_moe_comm_method(8, cfg) is expected, mode
            assert select_moe_comm_method(8, cfg, is_draft_model=True) is expected, mode

        assert select_ep_lora_moe_comm_type(ep_dp2_cfg) is None
        assert select_moe_comm_method(8, ep_dp2_cfg) is MoECommType.ALLGATHER
        assert select_ep_lora_moe_comm_type(tp_cfg) is None
        assert select_ep_lora_moe_comm_type(no_lora_cfg) is None

    # EP ALLGATHER routing recovery subtracts ep_rank * local_num_experts, masks
    # dropped rows (expanded_row_idx < 0), and masks out-of-bounds orig_token rows to -1.
    ctx = SimpleNamespace(
        top_k=2,
        use_ep=True,
        ep_rank=1,
        local_num_experts=2,
        punica_wrapper=SimpleNamespace(token_lora_indices=torch.tensor([0, 1], dtype=torch.long)),
    )
    topk_ids = torch.tensor([[0, 3], [2, 1], [3, 2]], dtype=torch.int32)
    expanded_row_idx = torch.tensor([-1, 1, 0, -1, 2, -1], dtype=torch.int32)
    expert_per_row, lora_per_row = _recover_moe_lora_routing_allgather(ctx, expanded_row_idx, topk_ids)
    assert expert_per_row[:2].tolist() == [0, 1]
    assert lora_per_row.tolist() == [1, 0, -1, -1, -1, -1]


@pytest.mark.parametrize("wrapper_cls", [AscendFusedMoEWithLoRA, AscendFusedMoE3DWithLoRA])
def test_dp_gt1_moe_lora_guard_allows_attention_only_and_rejects_routed_weights(wrapper_cls) -> None:
    lora_cfg = LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=torch.bfloat16)
    lora_cfg.max_expert_lora_rank = 4
    base_layer = _DummyMoERunner(dp_size=2)
    wrapper = wrapper_cls(base_layer)
    assert wrapper._dp_passthrough_guard is True
    assert wrapper.use_ep is False
    assert wrapper.ep_rank == 0
    assert wrapper.local_num_experts == 4

    # Zero-byte shape stubs support dummy warmup without reserving HBM while
    # preserving global_num_experts in dim 1 so 3D EP slicing never drops experts 2..3.
    wrapper.create_lora_weights(max_loras=1, lora_config=lora_cfg)
    assert all(t.numel() == 0 for t in wrapper.lora_a_stacked)
    assert all(t.numel() == 0 for t in wrapper.w13_lora_a_stacked)
    assert wrapper.w13_lora_a_stacked[0].shape == (1, 4, 0, 16)
    assert wrapper.w2_lora_a_stacked[0].shape == (1, 4, 0, 8)
    assert wrapper.lora_a_stacked[0].shape[-1] == 16
    assert wrapper.expert_lora_slot_rank == 4
    if wrapper_cls is AscendFusedMoE3DWithLoRA:
        assert wrapper.w13_input_size == 16
        assert wrapper.w13_output_size == 16

    # Mapping and attention-only/dummy reset & zero-weight warmup pass through cleanly.
    wrapper.set_mapping(SimpleNamespace(no_lora=False))
    assert base_layer.lora_context_set is None
    wrapper.reset_lora(0)
    zero_a = [torch.zeros(4, 4, 16, dtype=torch.bfloat16)]
    zero_b = [torch.zeros(4, 8, 4, dtype=torch.bfloat16)]
    wrapper.set_lora(0, zero_a, zero_b)
    x = torch.ones(2, 16)
    torch.testing.assert_close(wrapper(x), x * 2.0)

    # Sparse adapter with non-zero weights ONLY on expert 3 (which would sit on EP rank 1)
    # must fail fast on EVERY EP rank (no rank-local divergence or dropped upper experts).
    sparse_a = torch.zeros(4, 4, 16, dtype=torch.bfloat16)
    sparse_a[3].fill_(1.0)
    for ep_rank in (0, 1):
        rank_runner = _DummyMoERunner(dp_size=2)
        rank_runner.moe_config.moe_parallel_config.ep_rank = ep_rank
        rank_wrapper = wrapper_cls(rank_runner)
        rank_wrapper.create_lora_weights(max_loras=1, lora_config=lora_cfg)
        n_exp = rank_wrapper.w13_lora_a_stacked[0].shape[1]
        start = rank_wrapper.ep_rank * n_exp
        sliced_a = [sparse_a[start : start + n_exp]]
        with pytest.raises(ValueError, match="Routed-expert MoE LoRA is not supported when data_parallel_size > 1"):
            rank_wrapper.set_lora(0, sliced_a, zero_b)

    classes = (FusedMoEWithLoRA, FusedMoE3DWithLoRA, *vllm.lora.utils._all_lora_classes)
    with patch.object(vllm.lora.utils, "_all_lora_classes", classes):
        refresh_all_lora_classes()
        assert FusedMoEWithLoRA not in vllm.lora.utils._all_lora_classes
        assert FusedMoE3DWithLoRA not in vllm.lora.utils._all_lora_classes
        assert AscendFusedMoEWithLoRA in vllm.lora.utils._all_lora_classes
        assert AscendFusedMoE3DWithLoRA in vllm.lora.utils._all_lora_classes

    # DP > 1 passthrough must still enforce linear expert placement under real EP.
    bad_runner = _DummyMoERunner(dp_size=2, expert_placement_strategy="round_robin")
    with pytest.raises(ValueError, match=r"expert_placement_strategy='linear'.*--expert-placement-strategy linear"):
        wrapper_cls(bad_runner)


def test_all2all_prepare_replace_allreduce_populates_sp_lora_indices_and_empty_rank() -> None:
    def _prepare(rank, indices, rows):
        prep = object.__new__(PrepareAndFinalizeWithAll2All)
        prep.moe_config = SimpleNamespace(dp_size=1)  # type: ignore[assignment]
        prep.tp_size = 2
        prep.tp_rank = rank
        ctx = SimpleNamespace(local_num_experts=2, punica_wrapper=SimpleNamespace(token_lora_indices=indices))
        prep.set_lora_context(ctx)
        prep.prepare(
            torch.randn(rows, 4, dtype=torch.bfloat16),
            torch.randn(rows, 4, dtype=torch.bfloat16),
            replace_allreduce=True,
        )
        return ctx

    # Uniform FlashComm1 SP with tail padding (3 valid tokens padded to 4 across TP=2) masks tail as -1.
    dp_meta_pad = SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([3], dtype=torch.int32))
    token_indices = torch.tensor([0, 1, 2, 9, 9], dtype=torch.long)
    for rank, expected in ((0, [0, 1]), (1, [2, -1])):
        with (
            patch("vllm_ascend.ops.fused_moe.prepare_finalize.is_forward_context_available", return_value=True),
            patch(
                "vllm_ascend.ops.fused_moe.prepare_finalize.get_forward_context",
                return_value=SimpleNamespace(dp_metadata=dp_meta_pad),
            ),
        ):
            ctx = _prepare(rank, token_indices, 2)
        assert ctx.split_lora_indices.tolist() == expected

    # 1) Empty sending rank (0 local tokens sent, 2 received from peer)
    ctx_empty = _prepare(1, torch.tensor([0, 1], dtype=torch.long), 0)
    assert ctx_empty.split_lora_indices.shape == (0,)
    preprocess_lora_indices(
        ctx_empty,
        topk_ids=torch.empty((0, 1), dtype=torch.int32),
        reversed_permutation_mapping=torch.empty((0,), dtype=torch.int32),
    )
    assert ctx_empty.permuted_lora_indices.shape == (0,)
    with patch(
        "vllm_ascend.ops.fused_moe.moe_utils.async_all_to_all",
        return_value=(None, torch.tensor([0, 1], dtype=torch.long), SimpleNamespace(wait=lambda: None)),
    ):
        all2all_lora_indices(ctx_empty, output_splits=[2, 0], input_splits=[0, 0], ep_group=MagicMock())
    postprocess_lora_indices(ctx_empty, reversed_permutation_mapping=torch.tensor([1, 0], dtype=torch.int32))
    expert_per_row, lora_per_row = _recover_moe_lora_routing_all2all(
        ctx_empty,
        group_list=torch.tensor([1, 1], dtype=torch.int32),
    )
    assert expert_per_row.tolist() == [0, 1]
    assert lora_per_row.tolist() == [1, 0]

    # 2) True empty receiving rank (2 local tokens sent, 0 received from peers)
    ctx_zero_recv = SimpleNamespace(
        local_num_experts=2,
        permuted_lora_indices=torch.tensor([0, 1], dtype=torch.long),
    )
    with patch(
        "vllm_ascend.ops.fused_moe.moe_utils.async_all_to_all",
        return_value=(None, torch.empty((0,), dtype=torch.long), SimpleNamespace(wait=lambda: None)),
    ):
        all2all_lora_indices(ctx_zero_recv, output_splits=[0, 0], input_splits=[2, 0], ep_group=MagicMock())
    postprocess_lora_indices(ctx_zero_recv, reversed_permutation_mapping=torch.empty((0,), dtype=torch.int32))
    empty_experts, empty_loras = _recover_moe_lora_routing_all2all(
        ctx_zero_recv,
        group_list=torch.tensor([0, 0], dtype=torch.int32),
    )
    assert empty_experts.numel() == 0
    assert empty_loras.numel() == 0

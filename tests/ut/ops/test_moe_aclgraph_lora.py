# SPDX-License-Identifier: Apache-2.0
"""Focused dual-baseline unit tests for EP MoE ACLGraph & shared-expert LoRA guards."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
import torch
from vllm.config import LoRAConfig, VllmConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.lora.layers.base import BaseLayerWithLoRA

from vllm_ascend.ascend_config import clear_ascend_config, init_ascend_config
from vllm_ascend.ascend_forward_context import MoECommType, select_draft_moe_comm_routes, select_moe_comm_method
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
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.prepare_finalize import PrepareAndFinalizeWithAll2All, PrepareAndFinalizeWithAllGather
from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts, SharedExpertMLPPath
from vllm_ascend.platform import _setup_compile_backend, _validate_full_graph_ep_lora
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import clear_enable_sp


class _DummyLoRALinear(BaseLayerWithLoRA):
    def __init__(self, base_layer: torch.nn.Linear, delta: torch.Tensor) -> None:
        super().__init__()
        self.base_layer = base_layer
        self._delta = delta

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return self.base_layer(x) + x @ self._delta.t(), None


def _make_moe_runner(
    *,
    num_experts: int = 8,
    dp_size: int = 1,
    ep_size: int = 2,
    ep_rank: int = 0,
    tp_size: int = 1,
    use_ep: bool = True,
    placement: str = "linear",
) -> AscendMoERunner:
    num_local = num_experts // ep_size if use_ep else num_experts
    runner = object.__new__(AscendMoERunner)
    torch.nn.Module.__init__(runner)
    w2_param = torch.nn.Parameter(torch.empty((num_local, 16, 8), dtype=torch.bfloat16))
    runner.w2_weight = w2_param
    runner.hidden_size = 16
    runner.intermediate_size_per_partition = 8
    runner.routed_experts = SimpleNamespace(  # type: ignore[assignment]
        expert_map_manager=SimpleNamespace(placement_strategy=placement),
        _ascend_moe_lora_context=None,
        w2_weight=w2_param,
    )
    runner.ascend_shared_experts = None
    runner.moe_config = SimpleNamespace(
        dp_size=dp_size,
        num_experts=num_experts,
        num_local_experts=num_local,
        hidden_dim=16,
        intermediate_size_per_partition=8,
        experts_per_token=2,
        is_act_and_mul=True,
        is_lora_enabled=True,
        moe_parallel_config=SimpleNamespace(
            tp_size=1 if use_ep else tp_size * dp_size,
            tp_rank=0,
            ep_size=ep_size,
            ep_rank=ep_rank,
            dp_size=dp_size,
            use_ep=use_ep,
            all2all_backend="flashinfer_all2allv",
        ),
    )
    return runner


def test_ascend_config_disables_shared_expert_dp_under_lora(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    try:
        clear_ascend_config()
        clear_enable_sp()
        vc = VllmConfig()
        vc.parallel_config.tensor_parallel_size = 2
        vc.parallel_config.data_parallel_size = 2
        vc.parallel_config.enable_expert_parallel = True
        vc.additional_config = {"enable_shared_expert_dp": True, "mix_placement": True}
        vc.lora_config = LoRAConfig(max_loras=1, max_lora_rank=8)
        with patch("vllm_ascend.platform.NPUPlatform.check_and_update_config"):
            ascend_cfg = init_ascend_config(vc)
            assert ascend_cfg.enable_shared_expert_dp is False
        # After shared-expert DP auto-disable removes the conflict, startup still rejects mix_placement under EP LoRA.
        vc.model_config = SimpleNamespace(  # type: ignore[assignment]
            is_moe=True, enforce_eager=True, get_num_experts=lambda: 256
        )
        vc.parallel_config.expert_placement_strategy = "linear"
        with pytest.raises(ValueError, match="mix_placement"):
            _validate_full_graph_ep_lora(vc, ascend_cfg)
    finally:
        clear_ascend_config()
        clear_enable_sp()


def test_shared_expert_only_lora_bypasses_quant_and_preserves_delta() -> None:
    base_gu = torch.nn.Linear(16, 32, bias=False)
    torch.nn.init.zeros_(base_gu.weight)
    base_gu.weight_scale = torch.ones(32)  # type: ignore[attr-defined]
    base_gu.output_size_per_partition = 128  # type: ignore[attr-defined]
    base_down = torch.nn.Linear(32, 16, bias=False)
    torch.nn.init.zeros_(base_down.weight)
    base_down.weight_scale = torch.ones(16)  # type: ignore[attr-defined]
    delta_gu = torch.full((32, 16), 0.25)
    delta_down = torch.full((16, 32), 0.125)

    se = object.__new__(AscendSharedExperts)
    se.lora_context = None
    se.quant_type = QuantType.W8A8
    se.multistream_overlap = True
    se._a8_int_fused_activation_supported = True
    se.layer = SimpleNamespace(
        gate_up_proj=_DummyLoRALinear(base_gu, delta_gu),
        act_fn=torch.nn.Identity(),
        down_proj=_DummyLoRALinear(base_down, delta_down),
    )
    assert se._select_mlp_path() is SharedExpertMLPPath.LINEAR_WRAPPER
    x = torch.ones(2, 16)
    assert se._prepare_linear_input_for_overlap(se.layer.gate_up_proj, x) is x
    gate_up = se.part1(x)
    torch.testing.assert_close(gate_up, torch.full((2, 32), 4.0))
    out = se.part2(x, se.apply_activation(gate_up))
    torch.testing.assert_close(out, torch.full((2, 16), 16.0))
    se.quant_type = QuantType.W8A8MXFP
    assert se._can_fuse_w8a8_mxfp_activation(torch.randn(2, 32, dtype=torch.bfloat16)) is False


def test_ep_lora_wrapper_guards_and_dual_baseline_context() -> None:
    # 1. Fail fast on DP > 1, uneven EP experts, non-linear placement, and routed TP > 1 fully_sharded_loras.
    with pytest.raises(ValueError, match="data_parallel_size > 1"):
        AscendFusedMoEWithLoRA(_make_moe_runner(dp_size=2, ep_size=2, use_ep=True))

    with (
        patch("vllm_ascend.lora.fused_moe.get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)),
        pytest.raises(ValueError, match="evenly divisible by ep_size"),
    ):
        AscendFusedMoEWithLoRA(_make_moe_runner(num_experts=5, dp_size=1, ep_size=2, use_ep=True))

    with (
        patch("vllm_ascend.lora.fused_moe.get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)),
        pytest.raises(ValueError, match="expert_placement_strategy='linear'"),
    ):
        AscendFusedMoEWithLoRA(_make_moe_runner(dp_size=1, ep_size=2, use_ep=True, placement="round_robin"))

    fs_cfg = LoRAConfig(max_loras=2, max_lora_rank=16, lora_dtype=torch.bfloat16, fully_sharded_loras=True)
    for cls in (AscendFusedMoEWithLoRA, AscendFusedMoE3DWithLoRA):
        for num_exp, ep_sz, tp_sz, use_ep in ((4, 1, 2, False), (8, 2, 2, True)):
            with patch(
                "vllm_ascend.lora.fused_moe.get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)
            ):
                wrapper_fs = cls(
                    _make_moe_runner(num_experts=num_exp, dp_size=1, ep_size=ep_sz, tp_size=tp_sz, use_ep=use_ep)
                )
            with pytest.raises(ValueError, match="fully_sharded_loras=True"):
                wrapper_fs.create_lora_weights(2, fs_cfg, SimpleNamespace(architectures=["Qwen4MoeForCausalLM"]))

    # 2. DP=1 EP wrapper publishes local_expert_start via explicit vllm_version_is("0.35.0") branching.
    runner = _make_moe_runner(num_experts=8, dp_size=1, ep_size=2, ep_rank=1, use_ep=True)
    with patch("vllm_ascend.lora.fused_moe.get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)):
        wrapper = AscendFusedMoEWithLoRA(runner)
    wrapper.create_lora_weights(2, LoRAConfig(max_loras=2, max_lora_rank=8, lora_dtype=torch.bfloat16))
    fake_punica = SimpleNamespace(no_lora=False, token_lora_indices=torch.tensor([0, 1], dtype=torch.long))
    wrapper.set_mapping(fake_punica)
    ctx = runner.routed_experts._ascend_moe_lora_context
    assert ctx is not None
    assert ctx.use_ep is True and ctx.ep_rank == 1 and ctx.dp_size == 1 and ctx.local_expert_start == 4
    assert ctx.punica_wrapper is fake_punica

    # Verify main-pin branch consumes self.local_expert_range.start (distinct from ep_rank * local_num_experts).
    with (
        patch("vllm_ascend.lora.fused_moe.vllm_version_is", return_value=False),
        patch.object(AscendFusedMoEWithLoRA, "local_expert_range", new_callable=PropertyMock, create=True) as mock_rng,
    ):
        mock_rng.return_value = range(6, 10)
        assert wrapper._build_lora_context().local_expert_start == 6
    with patch("vllm_ascend.lora.fused_moe.vllm_version_is", return_value=True):
        assert wrapper._build_lora_context().local_expert_start == 4


def test_runtime_aclgraph_moe_comm_policy_and_ep_lora_validation(monkeypatch) -> None:
    def _make_cfg(*, dp_size: int = 1):
        return SimpleNamespace(
            lora_config=SimpleNamespace(),
            compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY),
            parallel_config=SimpleNamespace(
                prefill_context_parallel_size=1,
                enable_expert_parallel=True,
                tensor_parallel_size=2 // dp_size,
                data_parallel_size=dp_size,
                world_size_across_dp=2,
                pipeline_parallel_size=1,
            ),
            model_config=SimpleNamespace(is_moe=True, enforce_eager=False),
            speculative_config=SimpleNamespace(draft_model_config=object()),
        )

    capturing = False
    monkeypatch.setattr("vllm_ascend.ascend_forward_context.torch.npu.is_current_stream_capturing", lambda: capturing)
    dp1_cfg, dp2_cfg = _make_cfg(dp_size=1), _make_cfg(dp_size=2)
    with (
        patch("vllm_ascend.ascend_forward_context.is_moe_model", return_value=True),
        patch("vllm_ascend.ascend_forward_context.is_drafter_moe_model", return_value=True),
        patch("vllm_ascend.ascend_forward_context.get_ep_group", return_value=SimpleNamespace(world_size=2)),
        patch("vllm_ascend.ascend_forward_context.get_standard_mc2_capacity", return_value=512),
        patch("vllm_ascend.ascend_forward_context.use_cann_megamoe", return_value=False),
        patch("vllm_ascend.ascend_forward_context.get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=0)),
        patch(
            "vllm_ascend.ascend_forward_context.get_current_hardware_profile",
            return_value=SimpleNamespace(moe_comm_policy=MoECommPolicy.FUSED_OR_CAPACITY, supports=lambda _cap: False),
        ),
    ):
        assert select_moe_comm_method(8, dp1_cfg) == MoECommType.ALLTOALL
        for mode, is_cap, expected in (
            (CUDAGraphMode.NONE, False, MoECommType.ALLTOALL),
            (CUDAGraphMode.PIECEWISE, True, MoECommType.ALLTOALL),
            (CUDAGraphMode.FULL, False, MoECommType.ALLGATHER),
            (CUDAGraphMode.NONE, True, MoECommType.ALLGATHER),
        ):
            capturing = is_cap
            assert select_moe_comm_method(8, dp1_cfg, cudagraph_runtime_mode=mode) == expected
            assert select_draft_moe_comm_routes(8, dp1_cfg, cudagraph_runtime_mode=mode) == (expected, {})

        capturing = False
        assert select_moe_comm_method(512, dp2_cfg, cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE) == MoECommType.MC2
        assert (
            select_moe_comm_method(1024, dp2_cfg, cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE)
            == MoECommType.ALLTOALL
        )
        assert select_moe_comm_method(1024, dp2_cfg, cudagraph_runtime_mode=CUDAGraphMode.FULL) == MoECommType.ALLGATHER

        no_lora_cfg = _make_cfg(dp_size=1)
        no_lora_cfg.lora_config = None
        monkeypatch.setattr(
            "vllm_ascend.ascend_forward_context.torch.npu.is_current_stream_capturing",
            MagicMock(side_effect=AssertionError("must not query stream capture without LoRA")),
        )
        assert select_moe_comm_method(8, no_lora_cfg, cudagraph_runtime_mode=CUDAGraphMode.NONE) == MoECommType.MC2

    # DP > 1 attention-only LoRA must never select FUSED_MC2 across any hardware policy (even with enable_fused_mc2=1
    # or deepgemm_mega_moe), avoiding legacy dispatch_ffn_combine crashes on MXFP / swigluoai_uninterleave weights.
    dp2_cfg.model_config.get_num_experts = lambda: 8
    dp2_cfg.model_config.hf_text_config = SimpleNamespace(num_experts_per_tok=2)
    for policy, expected_dp2 in (
        (MoECommPolicy.CAPACITY_AND_EXPERT_DENSITY, MoECommType.ALLGATHER),
        (MoECommPolicy.FUSED_OR_CAPACITY, MoECommType.MC2),
        (MoECommPolicy.CAPACITY_AND_WORLD_SIZE, MoECommType.MC2),
    ):
        with (
            patch("vllm_ascend.ascend_forward_context.is_moe_model", return_value=True),
            patch(
                "vllm_ascend.ascend_forward_context.get_ep_group",
                return_value=SimpleNamespace(world_size=2, _deepgemm_supported=True),
            ),
            patch("vllm_ascend.ascend_forward_context.get_standard_mc2_capacity", return_value=512),
            patch("vllm_ascend.ascend_forward_context.is_deepgemm_mega_moe_requested", return_value=True),
            patch("vllm_ascend.ascend_forward_context.is_mega_moe_supported", return_value=True),
            patch(
                "vllm_ascend.ascend_forward_context.get_ascend_config",
                return_value=SimpleNamespace(enable_fused_mc2=1),
            ),
            patch(
                "vllm_ascend.ascend_forward_context.get_current_hardware_profile",
                return_value=SimpleNamespace(moe_comm_policy=policy, supports=lambda _cap: True),
            ),
        ):
            assert select_moe_comm_method(8, dp2_cfg, cudagraph_runtime_mode=CUDAGraphMode.PIECEWISE) == expected_dp2

    # Startup layout validation across eager, PIECEWISE, and FULL modes (including DP > 1 attention-only targets).
    for tp, dp, pcp, sp, placement, mixed, fused_mc2, num_exp, eager, gmode, err in (
        (2, 1, 1, False, "linear", False, 0, 8, False, CUDAGraphMode.FULL_DECODE_ONLY, None),
        (2, 1, 1, True, "linear", False, 0, 8, False, CUDAGraphMode.FULL_DECODE_ONLY, "enable_flashcomm1"),
        (
            1,
            1,
            2,
            False,
            "linear",
            False,
            0,
            8,
            False,
            CUDAGraphMode.FULL_DECODE_ONLY,
            "--prefill-context-parallel-size",
        ),
        (2, 1, 1, False, "round_robin", False, 0, 8, False, CUDAGraphMode.FULL_DECODE_ONLY, "linear"),
        (2, 1, 1, False, "linear", True, 0, 8, False, CUDAGraphMode.FULL_DECODE_ONLY, "mix_placement"),
        (2, 1, 1, False, "linear", False, 0, 5, True, CUDAGraphMode.NONE, "evenly divisible"),
        (2, 1, 1, False, "linear", False, 0, 5, False, CUDAGraphMode.PIECEWISE, "evenly divisible"),
        (2, 1, 1, False, "linear", False, 0, 5, False, CUDAGraphMode.FULL_DECODE_ONLY, "evenly divisible"),
        (1, 1, 1, False, "linear", False, 0, 5, True, CUDAGraphMode.NONE, None),
        (1, 3, 1, False, "linear", False, 0, 8, False, CUDAGraphMode.FULL_DECODE_ONLY, "evenly divisible"),
        (1, 3, 1, False, "linear", False, 0, 9, False, CUDAGraphMode.FULL_DECODE_ONLY, None),
        (2, 2, 1, True, "linear", False, 0, 8, False, CUDAGraphMode.FULL_DECODE_ONLY, None),
        (2, 2, 1, False, "linear", False, 1, 8, False, CUDAGraphMode.FULL_DECODE_ONLY, "enable_fused_mc2"),
        (2, 2, 1, True, "round_robin", False, 0, 8, True, CUDAGraphMode.NONE, "linear"),
        (2, 2, 1, False, "linear", True, 0, 256, True, CUDAGraphMode.NONE, "mix_placement"),
    ):
        cfg = SimpleNamespace(
            lora_config=SimpleNamespace(target_modules=["q_proj"]),
            model_config=SimpleNamespace(is_moe=True, enforce_eager=eager, get_num_experts=lambda n=num_exp: n),
            parallel_config=SimpleNamespace(
                enable_expert_parallel=True,
                tensor_parallel_size=tp,
                data_parallel_size=dp,
                prefill_context_parallel_size=pcp,
                use_sequence_parallel_moe=sp,
                expert_placement_strategy=placement,
            ),
            compilation_config=SimpleNamespace(cudagraph_mode=gmode),
        )
        ascend_cfg = SimpleNamespace(mix_placement=mixed, enable_fused_mc2=fused_mc2)
        with patch("vllm.compilation.breakable_cudagraph.is_breakable_cudagraph_enabled", return_value=False):
            if err:
                with pytest.raises(ValueError, match=err):
                    _validate_full_graph_ep_lora(cfg, ascend_cfg)  # type: ignore[arg-type]
            else:
                _validate_full_graph_ep_lora(cfg, ascend_cfg)  # type: ignore[arg-type]

    # FX PIECEWISE splits MoE ops across DP=1 & DP>1; Breakable PIECEWISE/FULL_AND_PIECEWISE are rejected.
    def _run_compile(cfg: VllmConfig, *, breakable: bool) -> None:
        with (
            patch("vllm_ascend.platform.is_moe_model", return_value=True),
            patch("vllm.compilation.breakable_cudagraph.is_breakable_cudagraph_enabled", return_value=breakable),
            patch("vllm_ascend.platform.pad_num_tokens", side_effect=lambda n, *_a, **_kw: n),
            patch.object(cfg, "_set_cudagraph_sizes"),
        ):
            _setup_compile_backend(cfg, compile_backend="eager", enable_shared_expert_dp=False)

    for tp_sz, dp_sz in ((2, 1), (1, 2)):
        pw_cfg = VllmConfig()
        pw_cfg.model_config = SimpleNamespace(enforce_eager=False, is_moe=True, get_num_experts=lambda: 8)  # type: ignore[assignment]
        pw_cfg.lora_config = LoRAConfig(max_loras=1, max_lora_rank=8)
        pw_cfg.parallel_config.enable_expert_parallel = True
        pw_cfg.parallel_config.tensor_parallel_size = tp_sz
        pw_cfg.parallel_config.data_parallel_size = dp_sz
        pw_cfg.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
        pw_cfg.compilation_config.mode = CompilationMode.VLLM_COMPILE
        pw_cfg.compilation_config.splitting_ops = None
        _run_compile(pw_cfg, breakable=False)
        assert pw_cfg.compilation_config.cudagraph_mode == CUDAGraphMode.PIECEWISE
        assert pw_cfg.compilation_config.splitting_ops is not None
        for op in ("vllm::moe_forward", "vllm::moe_forward_shared", "vllm::ascend_moe_forward_shared_sp"):
            assert op in pw_cfg.compilation_config.splitting_ops

        for bad_mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_AND_PIECEWISE):
            pw_cfg.compilation_config.cudagraph_mode = bad_mode
            with pytest.raises(ValueError, match="Breakable PIECEWISE ACLGraph capture is not supported"):
                _run_compile(pw_cfg, breakable=True)
            with (
                patch("vllm.compilation.breakable_cudagraph.is_breakable_cudagraph_enabled", return_value=True),
                pytest.raises(ValueError, match="Breakable PIECEWISE ACLGraph capture is not supported"),
            ):
                _validate_full_graph_ep_lora(pw_cfg, SimpleNamespace(mix_placement=False))  # type: ignore[arg-type]

        pw_cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        with patch.object(
            type(pw_cfg.parallel_config), "use_sequence_parallel_moe", new_callable=PropertyMock, return_value=False
        ):
            _run_compile(pw_cfg, breakable=True)
            with patch("vllm.compilation.breakable_cudagraph.is_breakable_cudagraph_enabled", return_value=True):
                _validate_full_graph_ep_lora(pw_cfg, SimpleNamespace(mix_placement=False))  # type: ignore[arg-type]


def test_allgather_ep_routing_recovery_bounds_and_replay_padding() -> None:
    ctx_remote = SimpleNamespace(
        use_ep=True,
        top_k=2,
        ep_rank=1,
        local_num_experts=2,
        dp_size=1,
        punica_wrapper=SimpleNamespace(token_lora_indices=torch.tensor([1, 0], dtype=torch.long)),
    )
    experts, slots = _recover_moe_lora_routing_allgather(
        ctx_remote, torch.tensor([-1, -1, 0, 1], dtype=torch.int32), torch.tensor([[0, 1], [1, 4]], dtype=torch.int32)
    )
    assert experts.tolist() == [0, 0, 0, 0] and slots.tolist() == [-1, -1, -1, -1]

    token_slots = torch.tensor([1, 0], dtype=torch.long)
    ctx_replay = SimpleNamespace(
        use_ep=True,
        top_k=1,
        ep_rank=1,
        local_num_experts=2,
        dp_size=1,
        punica_wrapper=SimpleNamespace(token_lora_indices=token_slots),
    )
    with (
        patch("vllm_ascend.lora.fused_moe.is_forward_context_available", return_value=True),
        patch(
            "vllm_ascend.lora.fused_moe.get_forward_context",
            return_value=SimpleNamespace(is_padding=torch.tensor([False, True])),
        ),
    ):
        local_exp, replay_slots = _recover_moe_lora_routing_allgather(
            ctx_replay, torch.tensor([1, 0], dtype=torch.int32), torch.tensor([[3], [2]], dtype=torch.int32)
        )
    assert local_exp.tolist() == [0, 1] and replay_slots.tolist() == [-1, 1] and token_slots.tolist() == [1, 0]

    ctx_dp2 = SimpleNamespace(
        use_ep=True,
        top_k=2,
        ep_rank=1,
        local_num_experts=2,
        dp_size=2,
        punica_wrapper=SimpleNamespace(token_lora_indices=torch.tensor([1], dtype=torch.long)),
    )
    with pytest.raises(ValueError, match="DP > 1"):
        _recover_moe_lora_routing_allgather(
            ctx_dp2, torch.tensor([1, -1, 0, -1], dtype=torch.int32), torch.tensor([[3, 0], [2, 1]], dtype=torch.int32)
        )
    with pytest.raises(ValueError, match="routing length mismatch"):
        _recover_moe_lora_routing_allgather(
            ctx_replay, torch.tensor([0, 1, 2], dtype=torch.int32), torch.tensor([[3], [2]], dtype=torch.int32)
        )


def test_prepare_allgather_ep_group_skips_dynamic_quant_only_when_lora_active() -> None:
    """Helper-level coverage of PrepareAndFinalizeWithAllGather._prepare_with_ep_group (SP AllGather path)."""
    prep = object.__new__(PrepareAndFinalizeWithAllGather)
    prep.moe_config = SimpleNamespace(is_sequence_parallel=True)  # type: ignore[assignment]
    prep.dynamic_mx_quant_scale_alg = 0
    x, logits = torch.randn(2, 8, dtype=torch.bfloat16), torch.randn(2, 4, dtype=torch.bfloat16)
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
            assert prep.prepare(x, logits, quant_type=qtype).pertoken_scale is None
        mock_npu.npu_dynamic_quant.assert_not_called()
        mock_npu.npu_dynamic_mx_quant.assert_not_called()

        lora_ctx.punica_wrapper.no_lora = True
        fake_scale = torch.ones(2, dtype=torch.float32)
        mock_npu.npu_dynamic_quant.return_value = (x.to(torch.int8), fake_scale)
        assert prep.prepare(x, logits, quant_type=QuantType.W8A8).pertoken_scale is fake_scale
        mock_npu.npu_dynamic_quant.assert_called_once()


def test_all2all_prepare_sp_bucket_padding_and_empty_ranks() -> None:
    def _prepare(
        rank: int,
        indices: torch.Tensor,
        rows: int,
        fc: Any,
        *,
        replace_allreduce: bool = True,
        dp_rank: int = 0,
    ):
        prep = object.__new__(PrepareAndFinalizeWithAll2All)
        prep.moe_config = SimpleNamespace(dp_size=1, dp_rank=dp_rank)  # type: ignore[assignment]
        prep.tp_size, prep.tp_rank = 2, rank
        ctx = SimpleNamespace(local_num_experts=2, punica_wrapper=SimpleNamespace(token_lora_indices=indices))
        prep.set_lora_context(ctx)
        with (
            patch("vllm_ascend.lora.fused_moe.is_forward_context_available", return_value=fc is not None),
            patch("vllm_ascend.lora.fused_moe.get_forward_context", return_value=fc),
        ):
            prep.prepare(
                torch.randn(rows, 4, dtype=torch.bfloat16),
                torch.randn(rows, 4, dtype=torch.bfloat16),
                replace_allreduce=replace_allreduce,
            )
        return ctx

    # SP tail masking via dp_metadata (indexed by dp_rank) and num_tokens.
    tok = torch.tensor([0, 1, 2, 9, 9], dtype=torch.long)
    for fc, dpr in (
        (SimpleNamespace(dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([3])), is_padding=None), 0),
        (
            SimpleNamespace(
                dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([1, 3])), is_padding=None
            ),
            1,
        ),
        (SimpleNamespace(dp_metadata=None, num_tokens=3, is_padding=None), 0),
    ):
        assert _prepare(0, tok, 2, fc, dp_rank=dpr).split_lora_indices.tolist() == [0, 1]
        assert _prepare(1, tok, 2, fc, dp_rank=dpr).split_lora_indices.tolist() == [2, -1]

    # Non-SP bucket padding (3 -> 4) and is_padding masking before TP split.
    assert _prepare(1, torch.tensor([0, 1, -1]), 4, None, replace_allreduce=False).split_lora_indices.tolist() == [
        -1,
        -1,
    ]
    fc_pad = SimpleNamespace(is_padding=torch.tensor([False, False, True, False]))
    assert _prepare(1, torch.tensor([0, 1, 0, 1]), 4, fc_pad, replace_allreduce=False).split_lora_indices.tolist() == [
        -1,
        1,
    ]

    # Empty send/receive rank guards.
    ctx_empty = _prepare(1, torch.tensor([0, 1], dtype=torch.long), 0, None)
    preprocess_lora_indices(
        ctx_empty, topk_ids=torch.empty((0, 1), dtype=torch.int32), reversed_permutation_mapping=torch.empty((0,))
    )
    assert ctx_empty.permuted_lora_indices.shape == (0,)
    with patch(
        "vllm_ascend.ops.fused_moe.moe_utils.async_all_to_all",
        return_value=(None, torch.tensor([0, 1], dtype=torch.long), SimpleNamespace(wait=lambda: None)),
    ):
        all2all_lora_indices(ctx_empty, output_splits=[2, 0], input_splits=[0, 0], ep_group=MagicMock())
    postprocess_lora_indices(ctx_empty, reversed_permutation_mapping=torch.tensor([1, 0], dtype=torch.int32))
    exp, loras = _recover_moe_lora_routing_all2all(ctx_empty, group_list=torch.tensor([1, 1], dtype=torch.int32))
    assert exp.tolist() == [0, 1] and loras.tolist() == [1, 0]

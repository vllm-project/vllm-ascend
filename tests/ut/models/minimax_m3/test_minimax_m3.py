# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.config import CompilationMode

from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.models.minimax_m3 import (
    MiniMaxM3Attention,
    MiniMaxM3MoE,
    _get_rope_parameters,
    _sparse_attention_layer_ids,
)
from vllm_ascend.models.minimax_m3.minimax_m3 import (
    _MMRS_MAX_TOKENS,
    _MMRS_MIN_TOKENS,
    MiniMaxM3DecoderLayer,
    MiniMaxM3MLP,
    MiniMaxM3Model,
    MiniMaxM3SwiGLUOAI,
)
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.utils import AscendDeviceType


class _FakeQKVProj(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        num_tokens = hidden_states.shape[0]
        qkv = torch.arange(
            num_tokens * 6,
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        ).reshape(num_tokens, 6)
        return qkv, None


class _IdentityRotary(nn.Module):
    def forward(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return q, k


class _AssertContiguousAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.saw_contiguous_v = False

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        self.saw_contiguous_v = v.is_contiguous()
        if not self.saw_contiguous_v:
            raise AssertionError(f"Expected contiguous v, got stride {v.stride()}")
        return q + k + v


class _FakeOProj(nn.Module):
    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        return hidden_states, None


def _make_attention() -> MiniMaxM3Attention:
    attention = MiniMaxM3Attention.__new__(MiniMaxM3Attention)
    nn.Module.__init__(attention)
    attention.q_size = 2
    attention.kv_size = 2
    attention.head_dim = 2
    attention.qkv_proj = _FakeQKVProj()
    attention.q_norm = nn.Identity()
    attention.k_norm = nn.Identity()
    attention.rotary_emb = _IdentityRotary()
    attention.attn = _AssertContiguousAttention()
    attention.o_proj = _FakeOProj()
    return attention


class _PairNorm(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return hidden_states
        return hidden_states, residual


class _RecordingAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.input_shapes: list[torch.Size] = []

    def forward(
        self,
        *,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        del positions
        self.input_shapes.append(hidden_states.shape)
        return hidden_states


def _make_decoder_layer(*, use_sequence_parallel: bool, is_moe: bool = True) -> MiniMaxM3DecoderLayer:
    layer = MiniMaxM3DecoderLayer.__new__(MiniMaxM3DecoderLayer)
    nn.Module.__init__(layer)
    layer.use_sequence_parallel = use_sequence_parallel
    layer.is_layer_sparse = is_moe
    layer.input_layernorm = _PairNorm()
    layer.post_attention_layernorm = _PairNorm()
    layer.self_attn = _RecordingAttention()
    if is_moe:
        layer.block_sparse_moe = nn.Identity()
    else:
        layer.mlp = nn.Identity()
    return layer


class TestMiniMaxM3Modeling(unittest.TestCase):
    def test_mmrs_token_limits(self):
        self.assertEqual(_MMRS_MIN_TOKENS, 256)
        self.assertEqual(_MMRS_MAX_TOKENS, 16384)

    def test_pp_auxiliary_states_match_unsplit_target(self):
        from vllm.v1.worker.gpu.pp_utils import PPHandler

        class TargetLayer(nn.Module):
            use_sequence_parallel = False

            def forward(self, positions, hidden, residual, input_is_sequence_parallel=False):
                return hidden + 1, hidden * 10

        module = "vllm_ascend.models.minimax_m3.minimax_m3"

        def run(cuts):
            incoming = None
            for stage, (start, end) in enumerate(zip(cuts, cuts[1:])):
                group = SimpleNamespace(
                    world_size=len(cuts) - 1, is_first_rank=stage == 0, is_last_rank=stage == len(cuts) - 2
                )
                model = MiniMaxM3Model.__new__(MiniMaxM3Model)
                nn.Module.__init__(model)
                model.start_layer, model.end_layer = start, end
                model.layers = nn.ModuleList([TargetLayer() for _ in range(6)])
                model._enable_eagle3_aux_hidden_states = True
                model.embed_input_ids = lambda ids: torch.ones(2, 3)
                model.norm = lambda hidden, residual: (hidden + residual, None)
                with (
                    patch(f"{module}.get_pp_group", return_value=group),
                    patch(f"{module}.is_forward_context_available", return_value=False),
                    patch("vllm.distributed.parallel_state.get_pp_group", return_value=group),
                    patch("vllm.distributed.parallel_state.model_parallel_is_initialized", return_value=True),
                ):
                    model.set_aux_hidden_state_layers((0, 1, 2, 4, 6))
                    handler = SimpleNamespace()
                    PPHandler.configure_aux_hidden_state_relay(handler, SimpleNamespace(model=model))
                    output = model.forward(
                        torch.zeros(2, dtype=torch.long) if group.is_first_rank else None, torch.arange(2), incoming
                    )
                    if not group.is_last_rank:
                        incoming = PPHandler.relay_aux_hidden_states(handler, incoming, output)
                    elif hasattr(PPHandler, "add_upstream_aux_hidden_states"):
                        # vLLM main merges the earlier stages' slots in the runner.
                        return PPHandler.add_upstream_aux_hidden_states(handler, incoming, output)
                    else:
                        # v0.34.0 already collects them through the model's forward.
                        return output

        expected = run((0, 6))
        for cuts in ((0, 2, 4, 6), (0, 0, 3, 6), (0, 3, 6, 6)):
            actual = run(cuts)
            torch.testing.assert_close(actual, expected)
            self.assertEqual(len(actual[1]), 5)

    def test_dspark_receives_residual_added_auxiliary_states(self):
        class _TargetLayer(nn.Module):
            use_sequence_parallel = False

            def forward(self, positions, hidden_states, residual, input_is_sequence_parallel=False):
                return hidden_states + 1, hidden_states * 10

        module = "vllm_ascend.models.minimax_m3.minimax_m3"
        text_config = SimpleNamespace(vocab_size=16, hidden_size=4, num_hidden_layers=6, rms_norm_eps=1e-6)
        for method in (None, "eagle3", "dspark"):
            config = SimpleNamespace(
                model_config=SimpleNamespace(hf_text_config=text_config),
                cache_config=None,
                quant_config=None,
                speculative_config=SimpleNamespace(method=method) if method else None,
                compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
            )
            with (
                self.subTest(method=method),
                patch(f"{module}.get_pp_group", return_value=SimpleNamespace(is_first_rank=True, is_last_rank=True)),
                patch(f"{module}.VocabParallelEmbedding", return_value=nn.Embedding(16, 4)),
                patch(f"{module}.make_layers", return_value=(0, 6, nn.ModuleList([_TargetLayer() for _ in range(6)]))),
                patch(f"{module}.GemmaRMSNorm", return_value=_PairNorm()),
                patch(f"{module}.make_pp_empty_intermediate_tensors"),
            ):
                model = MiniMaxM3Model(vllm_config=config)
                model.set_aux_hidden_state_layers((1, 2, 3, 4, 5, 6))
                result = model.forward(None, torch.arange(2), None, inputs_embeds=torch.ones(2, 4))

                if method is None:
                    self.assertIsInstance(result, torch.Tensor)
                else:
                    hidden, auxiliary = result
                    self.assertEqual(len(auxiliary), 6)
                    torch.testing.assert_close(hidden, torch.full((2, 4), 7.0))
                    for index, state in enumerate(auxiliary):
                        torch.testing.assert_close(state, torch.full((2, 4), 12.0 + 11 * index))

    @patch("vllm_ascend.models.minimax_m3.minimax_m3.sp_shard")
    def test_decoder_enters_sequence_parallel(
        self,
        shard: Mock,
    ) -> None:
        layer = _make_decoder_layer(use_sequence_parallel=True)
        hidden_states = torch.arange(6, dtype=torch.float32).reshape(3, 2)
        residual = hidden_states + 10
        shard.side_effect = lambda value: torch.nn.functional.pad(value, (0, 0, 0, 1))[:2]

        output, output_residual = layer(
            positions=torch.arange(3),
            hidden_states=hidden_states,
            residual=residual,
        )

        # The O-projection custom op owns the hidden-states ReduceScatter on
        # every path, so the decoder only shards the residual.
        shard.assert_called_once()
        torch.testing.assert_close(shard.call_args.args[0], residual)
        self.assertEqual(layer.self_attn.input_shapes, [torch.Size([3, 2])])
        self.assertEqual(output.shape, torch.Size([3, 2]))
        self.assertEqual(output_residual.shape, torch.Size([2, 2]))

    @patch("vllm_ascend.models.minimax_m3.minimax_m3.sp_all_gather")
    def test_consecutive_moe_keeps_residual_sharded(
        self,
        all_gather: Mock,
    ) -> None:
        layer = _make_decoder_layer(use_sequence_parallel=True)
        hidden_states = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        residual = hidden_states + 10
        all_gather.side_effect = lambda value: torch.cat((value, value + 100), dim=0)

        output, output_residual = layer(
            positions=torch.arange(3),
            hidden_states=hidden_states,
            residual=residual,
            input_is_sequence_parallel=True,
        )

        # Only the normalized attention input is gathered. The residual stays
        # sharded and the O-projection owns the hidden ReduceScatter.
        all_gather.assert_called_once()
        self.assertEqual(layer.self_attn.input_shapes, [torch.Size([3, 2])])
        torch.testing.assert_close(output_residual, residual)
        self.assertEqual(output.shape, torch.Size([3, 2]))

    @patch("vllm_ascend.models.minimax_m3.minimax_m3.sp_all_gather")
    def test_dense_decoder_keeps_sequence_parallel_region(
        self,
        all_gather: Mock,
    ) -> None:
        layer = _make_decoder_layer(use_sequence_parallel=True, is_moe=False)
        hidden_states = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        residual = hidden_states + 10
        all_gather.side_effect = lambda value: torch.cat((value, value + 100), dim=0)

        output, output_residual = layer(
            positions=torch.arange(3),
            hidden_states=hidden_states,
            residual=residual,
            input_is_sequence_parallel=True,
        )

        all_gather.assert_called_once()
        self.assertEqual(layer.self_attn.input_shapes, [torch.Size([3, 2])])
        self.assertEqual(output.shape, torch.Size([3, 2]))
        self.assertEqual(output_residual.shape, torch.Size([2, 2]))

    @patch("vllm_ascend.models.minimax_m3.minimax_m3.sp_reduce_scatter")
    @patch("vllm_ascend.models.minimax_m3.minimax_m3.sp_all_gather")
    def test_dense_mlp_gathers_and_scatters_sequence_shards(
        self,
        all_gather: Mock,
        reduce_scatter: Mock,
    ) -> None:
        class _Linear(nn.Module):
            def forward(self, value):
                return value + 1, None

        mlp = MiniMaxM3MLP.__new__(MiniMaxM3MLP)
        nn.Module.__init__(mlp)
        mlp.is_sequence_parallel = True
        mlp.gate_up_proj = _Linear()
        mlp.act_fn = nn.Identity()
        mlp.down_proj = _Linear()
        hidden_states = torch.arange(4, dtype=torch.float32).reshape(2, 2)
        all_gather.side_effect = lambda value: torch.cat((value, value + 100), dim=0)
        reduce_scatter.side_effect = lambda value: value[:2]

        output = mlp(hidden_states)

        all_gather.assert_called_once_with(hidden_states)
        reduce_scatter.assert_called_once()
        torch.testing.assert_close(output, hidden_states + 2)

    @patch("vllm_ascend.models.minimax_m3.minimax_m3.sp_all_gather")
    @patch("vllm_ascend.models.minimax_m3.minimax_m3.get_pp_group")
    def test_pipeline_boundary_restores_full_token_layout(
        self,
        get_pp_group: Mock,
        all_gather: Mock,
    ) -> None:
        class _SequenceParallelLayer(nn.Module):
            use_sequence_parallel = True

            def forward(self, positions, hidden_states, residual, input_is_sequence_parallel=False):
                del positions, input_is_sequence_parallel
                return hidden_states[:2], hidden_states[:2] if residual is None else residual[:2]

        model = MiniMaxM3Model.__new__(MiniMaxM3Model)
        nn.Module.__init__(model)
        model.do_not_compile = True
        model.start_layer = 0
        model.end_layer = 1
        model.layers = nn.ModuleList([_SequenceParallelLayer()])
        model.aux_hidden_state_layers = set()
        model._maybe_add_hidden_state = MethodType(lambda self, states, *_args: states, model)
        get_pp_group.return_value = SimpleNamespace(is_first_rank=True, is_last_rank=False)
        all_gather.side_effect = lambda value: torch.cat((value, value + 100), dim=0)

        output = model(
            input_ids=None,
            positions=torch.arange(3),
            intermediate_tensors=None,
            inputs_embeds=torch.arange(6, dtype=torch.float32).reshape(3, 2),
        )

        self.assertEqual(all_gather.call_count, 2)
        self.assertEqual(output["hidden_states"].shape, torch.Size([3, 2]))
        self.assertEqual(output["residual"].shape, torch.Size([3, 2]))

    def test_mxfp8_swiglu_uses_small_ops_then_dynamic_quant(self) -> None:
        activation = MiniMaxM3SwiGLUOAI(
            alpha=1.702,
            beta=1.0,
            limit=7.0,
            use_mx_quant=True,
        )
        gate_up = torch.tensor(
            [[-2.0, 8.0, -9.0, 3.0]],
            dtype=torch.bfloat16,
        )
        quantized = torch.randn(1, 2)
        output_scale = torch.randn(1, 1)

        with patch.object(
            DeviceOperator,
            "npu_dynamic_quant",
            return_value=(quantized, output_scale),
        ) as dynamic_quant:
            output, actual_scale = activation(gate_up)

        gate = gate_up[..., :2].clamp(max=7.0)
        up = gate_up[..., 2:].clamp(min=-7.0, max=7.0)
        expected_activation = gate * torch.sigmoid(1.702 * gate) * (up + 1.0)
        actual_activation = dynamic_quant.call_args.args[0]
        torch.testing.assert_close(actual_activation, expected_activation)
        self.assertEqual(dynamic_quant.call_args.kwargs["act_quant_type"], torch.float8_e4m3fn)
        self.assertTrue(dynamic_quant.call_args.kwargs["use_mxfp_quant"])
        self.assertIs(output, quantized)
        self.assertIs(actual_scale, output_scale)

    def test_mxfp8_swiglu_uses_fused_op_on_aligned_bfloat16(self) -> None:
        activation = MiniMaxM3SwiGLUOAI(
            alpha=1.702,
            beta=1.0,
            limit=7.0,
            use_mx_quant=True,
            fused_mx_quant_scale_alg=0,
        )
        gate_up = torch.randn(4, 256, dtype=torch.bfloat16)
        quantized = torch.zeros(4, 128, dtype=torch.float8_e4m3fn)
        raw_scale_2d = torch.arange(16, dtype=torch.uint8).reshape(4, 4)
        module = MiniMaxM3SwiGLUOAI.__module__

        with (
            patch(
                f"{module}.torch_npu.npu_swiglu_mx_quant",
                return_value=(quantized, raw_scale_2d),
                create=True,
            ) as fused_op,
            patch.object(
                DeviceOperator,
                "npu_dynamic_quant",
                side_effect=AssertionError("unexpected fallback to npu_dynamic_quant"),
            ),
        ):
            output, actual_scale = activation(gate_up)

        fused_op.assert_called_once_with(
            gate_up,
            activate_left=True,
            swiglu_mode=2,
            clamp_limit=7.0,
            glu_alpha=1.702,
            glu_bias=1.0,
            dst_type=torch.float8_e4m3fn,
            scale_alg=0,
        )
        self.assertIs(output, quantized)
        self.assertEqual(actual_scale.shape, torch.Size([4, 2, 2]))
        torch.testing.assert_close(actual_scale, raw_scale_2d.reshape(4, 2, 2))

        raw_scale_3d = torch.arange(16, dtype=torch.uint8).reshape(4, 2, 2)
        with patch(
            f"{module}.torch_npu.npu_swiglu_mx_quant",
            return_value=(quantized, raw_scale_3d),
            create=True,
        ):
            _, actual_scale_3d = activation(gate_up)
        self.assertIs(actual_scale_3d, raw_scale_3d)

    def test_mxfp8_swiglu_fused_fallbacks_preserve_dynamic_quant(self) -> None:
        module = MiniMaxM3SwiGLUOAI.__module__
        cases = [
            ("non_2d", torch.randn(1, 2, 256, dtype=torch.bfloat16), 1),
            ("non_bfloat16", torch.randn(2, 256, dtype=torch.float16), 1),
            ("unaligned_width", torch.randn(2, 130, dtype=torch.bfloat16), 1),
            ("empty_tokens", torch.empty(0, 128, dtype=torch.bfloat16), 1),
            ("zero_width", torch.empty(2, 0, dtype=torch.bfloat16), 1),
            ("fusion_disallowed", torch.randn(2, 256, dtype=torch.bfloat16), None),
        ]
        for case_name, gate_up, scale_alg in cases:
            with self.subTest(case=case_name):
                activation = MiniMaxM3SwiGLUOAI(
                    alpha=1.702,
                    beta=1.0,
                    limit=7.0,
                    use_mx_quant=True,
                    fused_mx_quant_scale_alg=scale_alg,
                )
                quantized = torch.zeros(gate_up.shape[:-1] + (gate_up.shape[-1] // 2,), dtype=torch.float8_e4m3fn)
                scale = torch.ones(gate_up.shape[:-1] + (1, 2), dtype=torch.uint8)
                with (
                    patch(f"{module}.torch_npu.npu_swiglu_mx_quant", create=True) as fused_op,
                    patch.object(
                        DeviceOperator,
                        "npu_dynamic_quant",
                        return_value=(quantized, scale),
                    ) as dynamic_quant,
                ):
                    output, actual_scale = activation(gate_up)
                fused_op.assert_not_called()
                dynamic_quant.assert_called_once()
                self.assertIs(output, quantized)
                self.assertIs(actual_scale, scale)

    def test_mlp_pads_mxfp8_activation_before_down_proj_quantization(self) -> None:
        model_module = MiniMaxM3MLP.__module__
        scheme = AscendW8A8MXFP8DynamicLinearMethod.__new__(AscendW8A8MXFP8DynamicLinearMethod)
        scheme.group_size = 32
        scheme.dynamic_mx_quant_scale_alg = 1
        quant_method = SimpleNamespace(quant_method=scheme)
        gate_up = torch.randn(2, 96, dtype=torch.bfloat16)
        gate_up_proj = Mock(return_value=(gate_up, None), quant_method=quant_method)
        down_proj = Mock(
            quant_method=quant_method,
            input_size_per_partition=48,
            mxfp8_tp_padding=(16, 0),
            weight=torch.empty(64, 64, dtype=torch.float8_e4m3fn),
            weight_scale=torch.empty(1, 64, 2, dtype=torch.uint8),
        )
        down_proj.side_effect = lambda x: (scheme.apply(down_proj, x), None)
        config = PretrainedConfig(
            hidden_size=64,
            intermediate_size=96,
            hidden_act="swigluoai",
            swiglu_alpha=1.702,
            swiglu_limit=7.0,
        )
        quantized_x = torch.empty(2, 64, dtype=torch.float8_e4m3fn)
        scale = torch.empty(2, 1, 2, dtype=torch.uint8)
        projected = torch.empty(2, 64, dtype=torch.bfloat16)

        with (
            patch(f"{model_module}.get_ascend_device_type", return_value=AscendDeviceType.A5),
            patch(f"{model_module}.MergedColumnParallelLinear", return_value=gate_up_proj),
            patch(f"{model_module}.RowParallelLinear", return_value=down_proj),
            patch(f"{model_module}.torch_npu.npu_swiglu_mx_quant", create=True) as fused_op,
            patch.object(DeviceOperator, "npu_dynamic_quant") as activation_quant,
            patch(f"{scheme.__module__}.torch_npu") as down_npu,
        ):
            down_npu.npu_dynamic_mx_quant.return_value = (quantized_x, scale)
            down_npu.npu_quant_matmul.return_value = projected
            output = MiniMaxM3MLP(config)(torch.empty(2, 64, dtype=torch.bfloat16))

        self.assertIs(output, projected)
        fused_op.assert_not_called()
        activation_quant.assert_not_called()
        down_proj.assert_called_once()
        activated = down_proj.call_args.args[0]
        self.assertIsInstance(activated, torch.Tensor)
        self.assertEqual(activated.shape, (2, 48))
        self.assertEqual(activated.dtype, torch.bfloat16)
        down_npu.npu_dynamic_mx_quant.assert_called_once()
        padded = down_npu.npu_dynamic_mx_quant.call_args.args[0]
        self.assertEqual(padded.shape, (2, 64))
        torch.testing.assert_close(padded[:, :16], torch.zeros_like(padded[:, :16]))
        torch.testing.assert_close(padded[:, 16:], activated)

    def test_mlp_wires_mxfp8_swiglu_fusion_settings_from_down_proj(self) -> None:
        module = MiniMaxM3MLP.__module__
        scheme_cls = type("AscendW8A8MXFP8DynamicLinearMethod", (), {})

        def make_scheme(group_size: int = 32, scale_alg: int = 1):
            scheme = scheme_cls()
            scheme.group_size = group_size
            scheme.dynamic_mx_quant_scale_alg = scale_alg
            return scheme

        class _FakeMergedLinear(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.quant_method = SimpleNamespace(quant_method=make_scheme())

        class _FakeRowLinear(nn.Module):
            pass

        config = PretrainedConfig(
            hidden_size=512,
            intermediate_size=1536,
            hidden_act="swigluoai",
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
            swiglu_limit=7.0,
        )

        for input_size_per_partition, tp_rank, group_size, expected_allow in [
            (1536, 0, 32, True),
            (48, 0, 32, False),
            (1536, 0, 64, False),
        ]:

            def _init_row(
                self_mod,
                *args,
                _sz=input_size_per_partition,
                _rk=tp_rank,
                _gs=group_size,
                **kwargs,
            ):
                nn.Module.__init__(self_mod)
                self_mod.input_size_per_partition = _sz
                self_mod.tp_rank = _rk
                self_mod.quant_method = SimpleNamespace(quant_method=make_scheme(group_size=_gs))

            with (
                self.subTest(
                    input_size_per_partition=input_size_per_partition,
                    tp_rank=tp_rank,
                    group_size=group_size,
                ),
                patch(f"{module}.get_ascend_device_type", return_value=AscendDeviceType.A5),
                patch(f"{module}.MergedColumnParallelLinear", _FakeMergedLinear),
                patch(f"{module}.RowParallelLinear", _FakeRowLinear),
                patch.object(_FakeRowLinear, "__init__", _init_row),
            ):
                mlp = MiniMaxM3MLP(config=config)
                self.assertTrue(mlp.act_fn.use_mx_quant)
                self.assertEqual(mlp.act_fn.fused_mx_quant_scale_alg, 1 if expected_allow else None)

    def test_moe_passes_swigluoai_config_during_construction(self) -> None:
        config = PretrainedConfig(
            hidden_size=64,
            intermediate_size=32,
            num_local_experts=8,
            num_experts_per_tok=2,
            scoring_func="sigmoid",
            n_shared_experts=1,
            use_routing_bias=False,
            routed_scaling_factor=1.0,
            swiglu_limit=7.0,
            swiglu_alpha=1.702,
            swiglu_beta=1.0,
        )
        gate = nn.Identity()
        gate.out_dtype = torch.float32
        experts = nn.Identity()
        experts.moe_config = Mock()
        parallel_config = Mock()
        parallel_config.enable_eplb = False
        parallel_config.eplb_config.num_redundant_experts = 0
        ep_group = Mock()
        ep_group.device_group.size.return_value = 1
        ep_group.rank_in_group = 0

        with (
            patch(
                "vllm_ascend.models.minimax_m3.minimax_m3.get_tensor_model_parallel_world_size",
                return_value=1,
            ),
            patch(
                "vllm_ascend.models.minimax_m3.minimax_m3.get_ep_group",
                return_value=ep_group,
            ),
            patch(
                "vllm_ascend.models.minimax_m3.minimax_m3.MiniMaxM3MLP",
                return_value=nn.Identity(),
            ),
            patch(
                "vllm_ascend.models.minimax_m3.minimax_m3.GateLinear",
                return_value=gate,
            ),
            patch(
                "vllm_ascend.models.minimax_m3.minimax_m3.FusedMoEFactory",
                return_value=experts,
            ) as fused_moe,
        ):
            MiniMaxM3MoE(
                config=config,
                parallel_config=parallel_config,
                prefix="model.layers.0.block_sparse_moe",
                is_sequence_parallel=True,
            )

        kwargs = fused_moe.call_args.kwargs
        self.assertTrue(kwargs["is_sequence_parallel"])
        self.assertEqual(kwargs["activation"], "swigluoai_uninterleave")
        self.assertEqual(kwargs["swiglu_alpha"], config.swiglu_alpha)
        self.assertEqual(kwargs["swiglu_beta"], config.swiglu_beta)

    def test_attention_makes_value_states_contiguous(self) -> None:
        attention = _make_attention()
        hidden_states = torch.zeros(3, 4)
        positions = torch.arange(3)

        output = attention(positions=positions, hidden_states=hidden_states)

        self.assertTrue(attention.attn.saw_contiguous_v)
        self.assertEqual(output.shape, (3, 2))

    def test_sparse_attention_layer_ids_ignores_missing_config(self) -> None:
        self.assertEqual(_sparse_attention_layer_ids(PretrainedConfig()), set())

        config = PretrainedConfig(sparse_attention_config={"sparse_attention_freq": [0, 1, 0, 2]})

        self.assertEqual(_sparse_attention_layer_ids(config), {1, 3})

    def test_decoder_uses_transformers_layer_types(self) -> None:
        self._assert_decoder_uses_transformers_layer_types()

    def test_decoder_uses_transformers_layer_types_with_empty_legacy_config(self) -> None:
        self._assert_decoder_uses_transformers_layer_types(sparse_attention_config={})

    def _assert_decoder_uses_transformers_layer_types(self, **config_overrides) -> None:
        config = PretrainedConfig(
            hidden_size=16,
            num_attention_heads=4,
            num_key_value_heads=4,
            rotary_dim=4,
            rms_norm_eps=1e-6,
            dense_intermediate_size=32,
            mlp_layer_types=["dense", "sparse"],
            layer_types=["full_attention", "minimax_m3_sparse"],
            index_n_heads=4,
            index_head_dim=8,
            index_topk_blocks=16,
            index_block_size=128,
            index_local_blocks=1,
            **config_overrides,
        )
        module = MiniMaxM3DecoderLayer.__module__
        with (
            patch(f"{module}.MiniMaxM3Attention") as attention,
            patch(f"{module}.MiniMaxM3SparseAttention") as sparse_attention,
            patch(f"{module}.MiniMaxM3MLP") as mlp,
            patch(f"{module}.MiniMaxM3MoE") as moe,
            patch(f"{module}.GemmaRMSNorm", return_value=nn.Identity()),
        ):
            for layer_id in range(2):
                layer = MiniMaxM3DecoderLayer(
                    config=config,
                    prefix=f"model.layers.{layer_id}",
                    model_config=Mock(),
                    cache_config=None,
                    quant_config=None,
                    parallel_config=SimpleNamespace(use_sequence_parallel_moe=False),
                )
                self.assertEqual(layer.is_layer_sparse, layer_id == 1)

        attention.assert_called_once()
        sparse_attention.assert_called_once()
        mlp.assert_called_once()
        moe.assert_called_once()
        self.assertEqual(mlp.call_args.kwargs["prefix"], "model.layers.0.mlp")
        self.assertEqual(moe.call_args.kwargs["prefix"], "model.layers.1.block_sparse_moe")
        self.assertTrue(sparse_attention.call_args.kwargs["disable_index_value"])
        self.assertEqual(sparse_attention.call_args.kwargs["sparse_cfg"]["sparse_index_dim"], 8)

    def test_rope_parameters_are_copied_from_config(self) -> None:
        config = PretrainedConfig(
            rope_parameters={
                "rope_theta": 1000000,
                "partial_rotary_factor": 0.5,
            }
        )

        rope_parameters = _get_rope_parameters(config)
        assert rope_parameters is not None
        rope_parameters["partial_rotary_factor"] = 1.0

        self.assertEqual(config.rope_parameters["partial_rotary_factor"], 0.5)


if __name__ == "__main__":
    unittest.main()

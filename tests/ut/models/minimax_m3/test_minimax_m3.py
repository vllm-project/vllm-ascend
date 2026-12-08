# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from __future__ import annotations

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn
from transformers import PretrainedConfig
from vllm.config import CompilationConfig, CompilationMode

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
    MiniMaxM3SparseAttention,
    MiniMaxM3SwiGLUOAI,
)


def test_c8_key_scales_follow_physical_page_stride():
    raw = torch.zeros(3, 20)
    cache = raw.as_strided((3, 2, 4, 1), (20, 4, 1, 1), storage_offset=8)
    slots = torch.tensor([0, -1, 5, 11])
    scales = torch.arange(1, 9, dtype=torch.float32)
    key = torch.zeros(4, 2, 2)
    layer = SimpleNamespace(head_dim=2, num_kv_heads=2, int8_v_scale=torch.ones(2, 2))

    def scatter(destination, indices, updates):
        rows = indices.flatten()
        valid = rows >= 0
        destination[rows[valid]] = updates[valid]

    with (
        patch(
            "vllm_ascend.models.minimax_m3.minimax_m3.torch_npu.npu_dynamic_quant",
            return_value=(key.to(torch.int8), scales),
            create=True,
        ),
        patch.object(torch.ops._C_ascend, "npu_scatter_nd_update_sk", side_effect=scatter, create=True),
    ):
        MiniMaxM3SparseAttention._quantize_kv_int8(layer, key, key, cache, slots)

    expected = torch.zeros_like(raw)
    expected[[0, 0, 1, 1, 2, 2], [8, 12, 9, 13, 11, 15]] = scales[[0, 1, 4, 5, 6, 7]]
    torch.testing.assert_close(raw, expected)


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
    def test_dspark_last_stage_loads_target_embedding(self):
        pp = SimpleNamespace(world_size=4, is_first_rank=False, is_last_rank=True)
        config = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_text_config=PretrainedConfig(
                    vocab_size=4, hidden_size=2, num_hidden_layers=4, rms_norm_eps=1e-6, num_local_experts=0
                )
            ),
            cache_config=None,
            compilation_config=CompilationConfig(mode=CompilationMode.NONE),
            quant_config=None,
            speculative_config=SimpleNamespace(
                method="dspark",
                uses_target_hidden_states=True,
                draft_model_config=SimpleNamespace(may_use_target_embed=True),
            ),
        )
        module = "vllm_ascend.models.minimax_m3.minimax_m3"
        with (
            patch(f"{module}.get_pp_group", return_value=pp),
            patch("vllm.distributed.parallel_state.get_pp_group", return_value=pp),
            patch(f"{module}.make_layers", return_value=(3, 4, nn.ModuleList())),
            patch(f"{module}.VocabParallelEmbedding", return_value=nn.Embedding(4, 2)),
            patch(f"{module}.GemmaRMSNorm", return_value=nn.Identity()),
            patch.object(MiniMaxM3Model, "get_expert_mapping", return_value=[]),
        ):
            model = MiniMaxM3Model(vllm_config=config)
            weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
            assert model.load_weights([("embed_tokens.weight", weight)]) == {"embed_tokens.weight"}
            torch.testing.assert_close(model.embed_tokens.weight, weight)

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


def test_minimax_m3_unified_kv_cache_bf16_mixed(monkeypatch) -> None:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

    import vllm_ascend.worker.v2.attn_utils as attn_utils
    from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
    from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
    from vllm_ascend.models.minimax_m3.msa_m3 import (
        AscendMiniMaxM3DenseBackend,
        AscendMiniMaxM3IndexerBackend,
        AscendMiniMaxM3SparseBackend,
    )

    num_blocks = 2
    dense_spec = FullAttentionSpec(block_size=256, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
    sparse_spec = FullAttentionSpec(block_size=256, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
    indexer_spec = AscendSFAIndexerCacheSpec(
        block_size=256, num_kv_heads=1, head_size=128, dtype=torch.bfloat16, scale_dim=0
    )
    backing_size = num_blocks * (
        dense_spec.page_size_bytes + sparse_spec.page_size_bytes + indexer_spec.page_size_bytes
    )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=backing_size,
                layers=["dense.0"],
                layer_stride=num_blocks * dense_spec.page_size_bytes,
                block_stride=dense_spec.page_size_bytes,
                offset=0,
            ),
            KVCacheTensor(
                size=backing_size,
                layers=["sparse.0"],
                layer_stride=num_blocks * sparse_spec.page_size_bytes,
                block_stride=sparse_spec.page_size_bytes,
                offset=num_blocks * dense_spec.page_size_bytes,
            ),
            KVCacheTensor(
                size=backing_size,
                layers=["sparse.0.indexer"],
                layer_stride=num_blocks * indexer_spec.page_size_bytes,
                block_stride=indexer_spec.page_size_bytes,
                offset=num_blocks * (dense_spec.page_size_bytes + sparse_spec.page_size_bytes),
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(["dense.0"], dense_spec),
            KVCacheGroupSpec(["sparse.0"], sparse_spec),
            KVCacheGroupSpec(["sparse.0.indexer"], indexer_spec),
        ],
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="minimax_m3"),
            hf_text_config=SimpleNamespace(model_type="minimax_m3_text"),
        ),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        additional_config={},
        kv_transfer_config=None,
    )
    backend_map = {
        "dense.0": AscendMiniMaxM3DenseBackend,
        "sparse.0": AscendMiniMaxM3SparseBackend,
        "sparse.0.indexer": AscendMiniMaxM3IndexerBackend,
    }
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(
        attn_utils,
        "get_layers_from_vllm_config",
        lambda *_: {n: SimpleNamespace(get_attn_backend=lambda b=b: b, num_heads=1) for n, b in backend_map.items()},
    )
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda *_: {})

    caches = attn_utils.allocate_kv_cache_main(config, torch.device("cpu"), None, [128, 128, 128])
    storages = {t.untyped_storage().data_ptr() for parts in caches.values() for t in parts}
    assert len(storages) == 1

    dk, dv = caches["dense.0"]
    assert dk.shape == (4, 128, 2, 128)
    assert dv.data_ptr() == dk.data_ptr() + dk[0].nbytes

    sk, sv = caches["sparse.0"]
    assert sk.shape == (4, 128, 2, 128)
    assert sk.is_contiguous() and sv.is_contiguous()
    assert sv.data_ptr() == sk.data_ptr() + sk.nbytes

    (idx_k,) = caches["sparse.0.indexer"]
    assert idx_k.shape == (4, 128, 128)
    assert idx_k.is_contiguous()


def test_minimax_m3_unified_kv_cache_int8_c8(monkeypatch) -> None:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor

    import vllm_ascend.worker.v2.attn_utils as attn_utils
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
    from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, KVCacheGroupSpec
    from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
    from vllm_ascend.models.minimax_m3.msa_m3 import (
        AscendMiniMaxM3IndexerBackend,
        AscendMiniMaxM3SparseBackend,
    )

    num_blocks = 2
    dense_spec = FullAttentionSpec(block_size=256, num_kv_heads=2, head_size=128, dtype=torch.bfloat16)
    sparse_spec = FullAttentionSpec(
        block_size=256, num_kv_heads=2, head_size=128, dtype=torch.int8, state_content_bytes=260
    )
    indexer_spec = AscendSFAIndexerCacheSpec(
        block_size=256, num_kv_heads=1, head_size=128, dtype=torch.int8, scale_dim=1, scale_dtype=torch.float32
    )
    backing_size = num_blocks * (
        dense_spec.page_size_bytes + sparse_spec.page_size_bytes + indexer_spec.page_size_bytes
    )
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[
            KVCacheTensor(
                size=backing_size,
                layers=["dense.0"],
                layer_stride=num_blocks * dense_spec.page_size_bytes,
                block_stride=dense_spec.page_size_bytes,
                offset=0,
            ),
            KVCacheTensor(
                size=backing_size,
                layers=["sparse.0"],
                layer_stride=num_blocks * sparse_spec.page_size_bytes,
                block_stride=sparse_spec.page_size_bytes,
                offset=num_blocks * dense_spec.page_size_bytes,
            ),
            KVCacheTensor(
                size=backing_size,
                layers=["sparse.0.indexer"],
                layer_stride=num_blocks * indexer_spec.page_size_bytes,
                block_stride=indexer_spec.page_size_bytes,
                offset=num_blocks * (dense_spec.page_size_bytes + sparse_spec.page_size_bytes),
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(["dense.0"], dense_spec),
            KVCacheGroupSpec(["sparse.0"], sparse_spec),
            KVCacheGroupSpec(["sparse.0.indexer"], indexer_spec),
        ],
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="minimax_m3"),
            hf_text_config=SimpleNamespace(model_type="minimax_m3_text"),
        ),
        cache_config=SimpleNamespace(cache_dtype="int8"),
        additional_config={},
        kv_transfer_config=None,
    )
    backend_map = {
        "dense.0": AscendAttentionBackend,
        "sparse.0": AscendMiniMaxM3SparseBackend,
        "sparse.0.indexer": AscendMiniMaxM3IndexerBackend,
    }
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: vllm_config)
    monkeypatch.setattr(
        attn_utils,
        "get_layers_from_vllm_config",
        lambda *_: {n: SimpleNamespace(get_attn_backend=lambda b=b: b, num_heads=1) for n, b in backend_map.items()},
    )
    monkeypatch.setattr(attn_utils, "get_shared_kv_cache_layers", lambda *_: {})

    caches = attn_utils.allocate_kv_cache_main(config, torch.device("cpu"), None, [128, 128, 128])
    storages = {t.untyped_storage().data_ptr() for parts in caches.values() for t in parts}
    assert len(storages) == 1

    sk, sv, sk_scale = caches["sparse.0"]
    assert sk.shape == (4, 128, 2, 128)
    assert sv.shape == (4, 128, 2, 128)
    assert sk_scale.shape == (4, 2, 128, 1)
    assert sk_scale.dtype is torch.float32
    assert sk_scale.stride(0) * 4 == sparse_spec.page_size_bytes // 2

    idx_k, idx_scale = caches["sparse.0.indexer"]
    assert idx_k.shape == (4, 128, 128)
    assert idx_scale.shape == (4, 128, 1)
    assert idx_k.is_contiguous() and idx_scale.is_contiguous()
    assert idx_k.view(-1, idx_k.shape[-1]).shape == (512, 128)
    assert idx_scale.view(-1, idx_scale.shape[-1]).shape == (512, 1)

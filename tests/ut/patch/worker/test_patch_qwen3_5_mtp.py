# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.sequence import IntermediateTensors

from vllm_ascend.patch.worker import patch_qwen3_5


@pytest.mark.skipif(
    not hasattr(patch_qwen3_5, "_gdn_init_with_packed_weight"),
    reason="The 310P branch intentionally does not install packed GDN weights.",
)
@pytest.mark.parametrize("checkpoint_enabled", [False, True])
def test_standard_gdn_constructor_registers_packed_weight_after_base_init(checkpoint_enabled: bool):
    def fake_original_init(layer, *args, **kwargs):
        del args, kwargs
        torch.nn.Module.__init__(layer)
        layer.model_config = SimpleNamespace(dtype=torch.bfloat16)
        # Match the packed Qwen3.5 layout set by the real base constructor.
        layer.gqa_interleaved_layout = False
        layer.key_dim = 2048
        layer.value_dim = 4096
        layer.num_v_heads = 32
        layer.head_v_dim = 128
        layer.tp_size = 2
        layer.in_proj_ba = SimpleNamespace(params_dtype=torch.bfloat16)
        layer.out_proj = SimpleNamespace()
        # The real base constructor sets this before checkpoint initialization.
        # This packed-weight test uses the non-checkpoint cache mode.
        layer.vllm_config = SimpleNamespace(
            model_config=layer.model_config,
            cache_config=SimpleNamespace(enable_prefix_caching=False, mamba_cache_mode="none", use_replayssm=False),
            speculative_config=None,
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=[]),
        )
        layer.conv1d = torch.nn.Module()
        layer.conv1d.weight = torch.nn.Parameter(torch.empty(6, 1, 4))
        layer.conv1d.quant_method = SimpleNamespace(process_weights_after_loading=lambda _layer: None)

    with (
        patch.object(patch_qwen3_5, "_GDN_ORIGINAL_INIT", fake_original_init),
        patch(
            "vllm_ascend.ops.gdn_checkpoint.get_ascend_config",
            return_value=SimpleNamespace(gdn_internal_prefill_checkpoints=checkpoint_enabled),
        ),
    ):
        layer = object.__new__(patch_qwen3_5._GDN_PATCH_TARGET)
        patch_qwen3_5._gdn_init_with_packed_weight(layer)

    packed = layer.conv1d.get_parameter("ascend_conv1d_weight")
    assert isinstance(packed, torch.nn.Parameter)
    assert packed.shape == (4, 6)
    assert packed.dtype == torch.bfloat16
    assert not packed.requires_grad
    assert not getattr(layer, "_ascend_internal_checkpoint_enabled", False)


def test_qwen3_5_text_attention_uses_standard_rope():
    attention = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_5_moe_text"),
        rotary_emb=SimpleNamespace(),
    )
    assert not patch_qwen3_5._uses_multimodal_rope(attention)


def test_qwen3_5_multimodal_attention_uses_mrope():
    attention = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_5_moe"),
        rotary_emb=SimpleNamespace(mrope_section=[11, 11, 10]),
    )
    assert patch_qwen3_5._uses_multimodal_rope(attention)


def test_qwen3_5_attention_inline_rope_gather_uses_positions_and_raw_weights():
    num_heads, num_kv_heads, head_dim, rotary_dim, num_tokens = 2, 1, 8, 4, 3
    qkv = torch.randn(num_tokens, (num_heads * 2 + 2 * num_kv_heads) * head_dim, dtype=torch.bfloat16)
    positions = torch.tensor([0, 1, 2], dtype=torch.int64)
    q_weight = torch.randn(head_dim, dtype=torch.bfloat16)
    k_weight = torch.randn(head_dim, dtype=torch.bfloat16)
    cache = torch.randn(16, rotary_dim, dtype=torch.bfloat16)

    attention = patch_qwen3_5.AscendQwen3NextAttention.__new__(patch_qwen3_5.AscendQwen3NextAttention)
    attention.config = SimpleNamespace(model_type="qwen3_5_text", rms_norm_eps=1e-6)
    attention.num_heads = num_heads
    attention.num_kv_heads = num_kv_heads
    attention.head_dim = head_dim
    attention.attn_output_gate = True
    attention.qkv_proj = lambda _: (qkv, None)
    attention.q_norm = SimpleNamespace(weight=q_weight)
    attention.k_norm = SimpleNamespace(weight=k_weight)
    attention.rotary_emb = SimpleNamespace(
        mrope_section=[1, 1, 0],
        mrope_interleaved=False,
        rotary_dim=rotary_dim,
        cos_sin_cache=cache,
        _match_cos_sin_cache_dtype=lambda _: cache,
    )
    attention.attn = lambda q, k, v: q
    attention.o_proj = lambda x: (x, None)

    recorded = {}

    def fake_fused_op(**kwargs):
        recorded.update(kwargs)
        q = torch.zeros(num_tokens, num_heads * head_dim, dtype=torch.bfloat16)
        k = torch.zeros(num_tokens, num_kv_heads * head_dim, dtype=torch.bfloat16)
        v = torch.zeros(num_tokens, num_kv_heads * head_dim, dtype=torch.bfloat16)
        gate = torch.zeros(num_tokens, num_heads * head_dim, dtype=torch.bfloat16)
        return q, k, v, gate

    with patch.object(torch.ops.vllm, "triton_split_qkv_rmsnorm_mrope", side_effect=fake_fused_op, create=True):
        patch_qwen3_5.AscendQwen3NextAttention.forward(attention, positions, torch.empty(num_tokens, 1))

    assert recorded["cos_sin"] is cache
    assert recorded["positions"] is positions
    assert recorded["q_weight"] is q_weight
    assert recorded["k_weight"] is k_weight


def test_qwen3_5_attention_inline_rope_gather_falls_back_on_fp16():
    num_heads, num_kv_heads, head_dim, rotary_dim, num_tokens = 2, 1, 8, 4, 3
    qkv = torch.randn(num_tokens, (num_heads * 2 + 2 * num_kv_heads) * head_dim, dtype=torch.float16)
    positions = torch.tensor([0, 1, 2], dtype=torch.int64)
    q_weight = torch.randn(head_dim, dtype=torch.float16)
    k_weight = torch.randn(head_dim, dtype=torch.float16)
    cache = torch.randn(16, rotary_dim, dtype=torch.float16)

    attention = patch_qwen3_5.AscendQwen3NextAttention.__new__(patch_qwen3_5.AscendQwen3NextAttention)
    attention.config = SimpleNamespace(model_type="qwen3_5_text", rms_norm_eps=1e-6)
    attention.num_heads = num_heads
    attention.num_kv_heads = num_kv_heads
    attention.head_dim = head_dim
    attention.attn_output_gate = True
    attention.qkv_proj = lambda _: (qkv, None)
    attention.q_norm = SimpleNamespace(weight=q_weight)
    attention.k_norm = SimpleNamespace(weight=k_weight)
    attention.rotary_emb = SimpleNamespace(
        mrope_section=[1, 1, 0],
        mrope_interleaved=False,
        rotary_dim=rotary_dim,
        cos_sin_cache=cache,
        _match_cos_sin_cache_dtype=lambda _: cache,
    )
    attention.attn = lambda q, k, v: q
    attention.o_proj = lambda x: (x, None)

    recorded = {}

    def fake_fused_op(**kwargs):
        recorded.update(kwargs)
        q = torch.zeros(num_tokens, num_heads * head_dim, dtype=torch.float16)
        k = torch.zeros(num_tokens, num_kv_heads * head_dim, dtype=torch.float16)
        v = torch.zeros(num_tokens, num_kv_heads * head_dim, dtype=torch.float16)
        gate = torch.zeros(num_tokens, num_heads * head_dim, dtype=torch.float16)
        return q, k, v, gate

    with patch.object(torch.ops.vllm, "triton_split_qkv_rmsnorm_mrope", side_effect=fake_fused_op, create=True):
        patch_qwen3_5.AscendQwen3NextAttention.forward(attention, positions, torch.empty(num_tokens, 1))

    assert "positions" not in recorded
    assert recorded["cos_sin"].shape == (3, num_tokens, rotary_dim)


@pytest.mark.skipif(
    patch_qwen3_5.Qwen3_5MultiTokenPredictor is None,
    reason="Qwen3.5 MTP model is not available in this vLLM version.",
)
def test_qwen3_5_mtp_forward_uses_local_inputs_on_last_pp_rank():
    predictor = patch_qwen3_5.Qwen3_5MultiTokenPredictor.__new__(patch_qwen3_5.Qwen3_5MultiTokenPredictor)
    predictor.num_mtp_layers = 2
    predictor.embed_input_ids = MagicMock(return_value=torch.ones(2, 4))
    predictor.pre_fc_norm_embedding = MagicMock(side_effect=lambda x: x + 1)
    predictor.pre_fc_norm_hidden = MagicMock(side_effect=lambda x: x + 2)
    predictor.fc = MagicMock(side_effect=lambda x: x[:, :4] + x[:, 4:])
    layer0 = MagicMock(return_value=(torch.full((2, 4), 3.0), torch.full((2, 4), 4.0)))
    layer1 = MagicMock(return_value=(torch.full((2, 4), 5.0), torch.full((2, 4), 6.0)))
    layer1.use_attn_reduce_scatter_for_moe = False
    predictor.layers = [layer0, layer1]
    predictor.norm = MagicMock(return_value=(torch.full((2, 4), 7.0), None))

    with patch(
        "vllm_ascend.patch.worker.patch_qwen3_5.get_pp_group",
        return_value=SimpleNamespace(is_last_rank=True),
    ):
        output = predictor.forward(
            input_ids=torch.tensor([1, 2]),
            positions=torch.tensor([0, 1]),
            hidden_states=torch.zeros(2, 4),
            intermediate_tensors=IntermediateTensors({"hidden_states": torch.full((2, 4), 99.0)}),
            spec_step_idx=3,
        )

    predictor.embed_input_ids.assert_called_once()
    layer1.assert_called_once()
    predictor.norm.assert_called_once()
    assert torch.equal(output, torch.full((2, 4), 7.0))


@pytest.mark.skipif(
    patch_qwen3_5.Qwen3_5MultiTokenPredictor is None,
    reason="Qwen3.5 MTP model is not available in this vLLM version.",
)
def test_qwen3_5_mtp_forward_returns_intermediate_tensors_on_non_last_pp_rank():
    predictor = patch_qwen3_5.Qwen3_5MultiTokenPredictor.__new__(patch_qwen3_5.Qwen3_5MultiTokenPredictor)
    predictor.num_mtp_layers = 1
    predictor.embed_input_ids = MagicMock(return_value=torch.ones(1, 4))
    predictor.pre_fc_norm_embedding = MagicMock(side_effect=lambda x: x)
    predictor.pre_fc_norm_hidden = MagicMock(side_effect=lambda x: x)
    predictor.fc = MagicMock(side_effect=lambda x: x[:, :4])
    predictor.layers = [MagicMock(return_value=(torch.full((1, 4), 3.0), torch.full((1, 4), 4.0)))]
    predictor.norm = MagicMock()

    with (
        patch(
            "vllm_ascend.patch.worker.patch_qwen3_5.get_pp_group",
            return_value=SimpleNamespace(is_last_rank=False),
        ),
        patch(
            "vllm.model_executor.models.utils.sequence_parallel_chunk",
            side_effect=lambda x: x,
        ),
        patch(
            "vllm_ascend.patch.worker.patch_qwen3_5.sequence_parallel_chunk",
            side_effect=lambda x: x,
            create=True,
        ),
    ):
        output = predictor.forward(
            input_ids=torch.tensor([1]),
            positions=torch.tensor([0]),
            hidden_states=torch.zeros(1, 4),
        )

    assert isinstance(output, IntermediateTensors)
    assert torch.equal(output["hidden_states"], torch.full((1, 4), 3.0))
    assert torch.equal(output["residual"], torch.full((1, 4), 4.0))
    predictor.norm.assert_not_called()

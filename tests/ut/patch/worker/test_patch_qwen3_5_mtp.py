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


@pytest.mark.skipif(
    patch_qwen3_5.Qwen3_5MTP is None
    or not patch_qwen3_5.get_current_hardware_profile().supports(
        patch_qwen3_5.HardwareCapability.STANDARD_WORKER_PATCHES
    ),
    reason="The standard Qwen3.5 MTP worker patch is unavailable.",
)
def test_qwen3_5_prepares_target_only_with_quarot_buffers():
    draft = SimpleNamespace(model=SimpleNamespace())
    prepare = patch_qwen3_5.Qwen3_5MTP.prepare_target_hidden_states
    hidden = torch.arange(64, dtype=torch.float32).reshape(2, 32)
    assert prepare(draft, hidden) is hidden

    rotation = torch.eye(32).roll(3, 0)
    gamma = torch.linspace(0.5, 1.5, 32)
    draft.model.quarot_mtp_target = (rotation.T @ torch.diag(gamma) @ rotation).unsqueeze(0)
    torch.testing.assert_close(prepare(draft, hidden @ rotation), (hidden * gamma) @ rotation)


@pytest.mark.skipif(
    patch_qwen3_5.Qwen3_5MultiTokenPredictor is None,
    reason="Qwen3.5 MTP model is not available in this vLLM version.",
)
@pytest.mark.parametrize("sequence_parallel", [False, True])
def test_qwen3_5_quarot_keeps_head_and_feedback_aligned(sequence_parallel):
    # Three tokens span two ranks with one padding row on the second rank.
    hidden = torch.arange(1, 193, dtype=torch.float32).reshape(3, 64)
    gamma = torch.linspace(0.5, 1.5, 64)
    norm = SimpleNamespace(variance_epsilon=1e-6)
    expected = torch.nn.functional.rms_norm(hidden, (64,), eps=norm.variance_epsilon)
    logits_blocks = torch.diag_embed(gamma.reciprocal().reshape(2, 32))
    layer = MagicMock(side_effect=lambda **kwargs: (kwargs["hidden_states"], None))
    layer.use_attn_reduce_scatter_for_moe = sequence_parallel
    predictor = SimpleNamespace(
        num_mtp_layers=1,
        layers=[layer],
        pre_fc_norm_embedding=torch.nn.Identity(),
        pre_fc_norm_hidden=torch.nn.Identity(),
        fc=lambda x: x[:, 64:],
        norm=norm,
        quarot_mtp_output=torch.cat((logits_blocks, torch.eye(32).expand(2, -1, -1)), dim=-1),
    )

    def gather(local, dim):
        peer = torch.cat((expected[2:] / gamma, expected[2:]), dim=-1)
        return torch.cat((local, peer, torch.zeros_like(peer)), dim=dim)

    with (
        patch.object(patch_qwen3_5, "get_pp_group", return_value=SimpleNamespace(is_last_rank=True)),
        patch("vllm.model_executor.models.utils.sequence_parallel_chunk", side_effect=lambda x: x[:2]),
        patch.object(patch_qwen3_5, "tensor_model_parallel_all_gather", side_effect=gather) as all_gather,
    ):
        logits, feedback = patch_qwen3_5.qwen3_5_mtp_forward(
            predictor, torch.arange(3), torch.arange(3), hidden, inputs_embeds=torch.zeros_like(hidden)
        )

    assert all_gather.call_count == int(sequence_parallel)
    torch.testing.assert_close(logits, expected / gamma)
    torch.testing.assert_close(feedback, expected)

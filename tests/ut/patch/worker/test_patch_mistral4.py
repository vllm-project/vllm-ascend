from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.models.interfaces import SupportsMultiModal
from vllm.model_executor.models.mistral_large_3_eagle import (
    EagleMistralLarge3ForCausalLM,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import MLAAttentionSpec

from vllm_ascend.patch.worker import patch_mistral4
from vllm_ascend.patch.worker.patch_mistral4 import (
    _dequantize_fp8_weight,
    _fp8_dequant_weight_iter,
)
from vllm_ascend.utils import vllm_version_is

if not vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import KVCacheLayerConfig


def test_dequantize_scalar_and_expert_scales() -> None:
    dense = torch.tensor([[1.0, -2.0]], dtype=torch.float8_e4m3fn)
    dense_result = _dequantize_fp8_weight(dense, torch.tensor(0.5, dtype=torch.bfloat16))
    torch.testing.assert_close(dense_result, torch.tensor([[0.5, -1.0]], dtype=torch.bfloat16))

    experts = torch.ones((2, 2, 2), dtype=torch.float8_e4m3fn)
    scales = torch.tensor([2.0, 3.0], dtype=torch.bfloat16).view(2, 1, 1)
    expert_result = _dequantize_fp8_weight(experts, scales)
    torch.testing.assert_close(expert_result[0], torch.full((2, 2), 2.0, dtype=torch.bfloat16))
    torch.testing.assert_close(expert_result[1], torch.full((2, 2), 3.0, dtype=torch.bfloat16))


def test_dequant_iterator_pairs_weights_and_skips_activation_scales() -> None:
    weight = torch.ones((2, 2), dtype=torch.float8_e4m3fn)
    converted = dict(
        _fp8_dequant_weight_iter(
            [
                ("layer.weight", weight),
                ("layer.activation_scale", torch.tensor(4.0)),
                ("layer.weight_scale_inv", torch.tensor(0.25)),
            ]
        )
    )

    assert set(converted) == {"layer.weight"}
    torch.testing.assert_close(
        converted["layer.weight"],
        torch.full((2, 2), 0.25, dtype=torch.bfloat16),
    )


def test_dequant_iterator_accepts_mistral3_mapped_scale_names() -> None:
    weight = torch.ones((2, 2), dtype=torch.float8_e4m3fn)
    converted = dict(
        _fp8_dequant_weight_iter(
            [
                ("layer.weight_scale", torch.tensor(0.5)),
                ("layer.input_scale", torch.tensor(4.0)),
                ("layer.weight", weight),
            ]
        )
    )

    assert set(converted) == {"layer.weight"}
    torch.testing.assert_close(
        converted["layer.weight"],
        torch.full((2, 2), 0.5, dtype=torch.bfloat16),
    )


def test_dequant_iterator_accepts_mistral_native_eagle_scale_names() -> None:
    weight = torch.ones((2, 2), dtype=torch.float8_e4m3fn)
    converted = list(
        _fp8_dequant_weight_iter(
            [
                ("eagle_linear.qscale_act", torch.tensor(4.0)),
                ("eagle_linear.qscale_weight", torch.tensor(0.5)),
                ("eagle_linear.weight", weight),
                ("layers.0.attention_norm.weight", torch.ones(2)),
            ],
            "Mistral native EAGLE",
        )
    )

    assert [name for name, _ in converted] == [
        "eagle_linear.weight",
        "layers.0.attention_norm.weight",
    ]
    torch.testing.assert_close(
        converted[0][1],
        torch.full((2, 2), 0.5, dtype=torch.bfloat16),
    )


def test_mistral_native_eagle_names_reach_model_parameters() -> None:
    mapper = EagleMistralLarge3ForCausalLM.hf_to_vllm_mapper
    mapped = [
        mapper.map_name(weight_name)
        for weight_name, _ in _fp8_dequant_weight_iter(
            [
                (
                    "layers.0.attention.wq_a.weight",
                    torch.ones((2, 2), dtype=torch.float8_e4m3fn),
                ),
                ("layers.0.attention.wq_a.qscale_weight", torch.tensor(0.5)),
                (
                    "eagle_linear.weight",
                    torch.ones((2, 2), dtype=torch.float8_e4m3fn),
                ),
                ("eagle_linear.qscale_weight", torch.tensor(0.25)),
            ],
            "Mistral native EAGLE",
        )
    ]

    assert mapped == [
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.fc.weight",
    ]


def test_dequant_iterator_rejects_unpaired_weight() -> None:
    weight = torch.ones((2, 2), dtype=torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="Unpaired Mistral 4"):
        list(_fp8_dequant_weight_iter([("layer.weight", weight)]))


def test_dequant_iterator_rejects_unpaired_native_eagle_scale() -> None:
    with pytest.raises(ValueError, match="Unpaired Mistral native EAGLE"):
        list(
            _fp8_dequant_weight_iter(
                [("eagle_linear.qscale_weight", torch.tensor(0.5))],
                "Mistral native EAGLE",
            )
        )


def test_eagle_loader_restores_mla_loader_state(monkeypatch) -> None:
    draft_model = SimpleNamespace(
        vllm_config=SimpleNamespace(
            parallel_config=SimpleNamespace(eplb_config=SimpleNamespace(num_redundant_experts=0))
        )
    )
    eagle = SimpleNamespace(quant_config=None, model=draft_model)
    platform = SimpleNamespace(device_name="npu")

    def original_load_weights(candidate, weights):
        assert candidate.model.use_mha is False
        assert candidate.model.num_redundant_experts == 0
        converted = dict(weights)
        assert converted["eagle_linear.weight"].dtype == torch.bfloat16
        return {"model.fc.weight"}

    monkeypatch.setattr(patch_mistral4, "current_platform", platform)
    monkeypatch.setattr(
        patch_mistral4,
        "_ORIGINAL_EAGLE_LOAD_WEIGHTS",
        original_load_weights,
    )

    loaded = patch_mistral4._patched_eagle_load_weights(
        eagle,
        [
            (
                "eagle_linear.weight",
                torch.ones((2, 2), dtype=torch.float8_e4m3fn),
            ),
            ("eagle_linear.qscale_weight", torch.tensor(0.5)),
        ],
    )

    assert loaded == {"model.fc.weight"}


def test_mistral_eagle_init_marks_only_256_rank_draft_mla(monkeypatch) -> None:
    draft_attn = patch_mistral4.MLAAttention.__new__(patch_mistral4.MLAAttention)
    torch.nn.Module.__init__(draft_attn)
    draft_attn.kv_lora_rank = 256
    draft_attn.qk_nope_head_dim = 64
    draft_attn.qk_rope_head_dim = 64
    draft_attn.v_head_dim = 128
    draft_attn.impl = SimpleNamespace()

    supported_attn = patch_mistral4.MLAAttention.__new__(patch_mistral4.MLAAttention)
    torch.nn.Module.__init__(supported_attn)
    supported_attn.kv_lora_rank = 512
    supported_attn.qk_nope_head_dim = 128
    supported_attn.qk_rope_head_dim = 64
    supported_attn.v_head_dim = 128
    supported_attn.impl = SimpleNamespace()

    draft_model = torch.nn.Module()
    draft_model.add_module("draft_attn", draft_attn)
    draft_model.add_module("supported_attn", supported_attn)
    eagle = SimpleNamespace()

    def original_init(candidate, *, vllm_config, prefix=""):
        candidate.model = draft_model

    monkeypatch.setattr(patch_mistral4, "_ORIGINAL_EAGLE_INIT", original_init)
    monkeypatch.setattr(
        patch_mistral4,
        "current_platform",
        SimpleNamespace(device_name="npu"),
    )

    patch_mistral4._patched_eagle_init(
        eagle,
        vllm_config=SimpleNamespace(),
    )

    assert draft_attn.impl.kv_cache_lora_rank == 512
    assert draft_attn.impl.prefill_qk_head_dim == 128
    assert not hasattr(supported_attn.impl, "kv_cache_lora_rank")
    assert not hasattr(supported_attn.impl, "prefill_qk_head_dim")


def _mla_layers() -> tuple[SimpleNamespace, SimpleNamespace]:
    """A padded EAGLE draft MLA layer and a target layer without padding."""
    return (
        SimpleNamespace(
            kv_lora_rank=256,
            qk_rope_head_dim=64,
            impl=SimpleNamespace(kv_cache_lora_rank=512),
        ),
        SimpleNamespace(
            kv_lora_rank=256,
            qk_rope_head_dim=64,
            impl=SimpleNamespace(),
        ),
    )


def _mla_spec() -> MLAAttentionSpec:
    return MLAAttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=320,
        dtype=torch.bfloat16,
        cache_dtype_str="auto",
    )


@pytest.mark.skipif(
    not vllm_version_is("0.34.0"),
    reason="Only vLLM v0.34.0 publishes MLA specs through get_kv_cache_spec",
)
def test_mistral_eagle_mla_spec_uses_padded_physical_rank(monkeypatch) -> None:
    original_spec = _mla_spec()
    monkeypatch.setattr(
        patch_mistral4,
        "_ORIGINAL_MLA_GET_KV_CACHE_SPEC",
        lambda _self, _config: original_spec,
    )
    draft_attn, target_attn = _mla_layers()

    draft_spec = patch_mistral4._patched_mla_get_kv_cache_spec(
        draft_attn,
        SimpleNamespace(),
    )
    target_spec = patch_mistral4._patched_mla_get_kv_cache_spec(
        target_attn,
        SimpleNamespace(),
    )

    assert draft_spec.head_size == 576
    assert target_spec is original_spec


@pytest.mark.skipif(
    vllm_version_is("0.34.0"),
    reason="Only vLLM main publishes MLA specs through get_kv_cache_config",
)
def test_mistral_eagle_kv_cache_config_uses_padded_physical_rank(
    monkeypatch,
) -> None:
    original_config = KVCacheLayerConfig(
        FullAttentionManager.config(),
        _mla_spec(),
        is_draft=True,
    )
    monkeypatch.setattr(
        patch_mistral4,
        "_ORIGINAL_MLA_GET_KV_CACHE_CONFIG",
        lambda _self, _config: original_config,
    )
    draft_attn, target_attn = _mla_layers()

    draft_config = patch_mistral4._patched_mla_get_kv_cache_config(
        draft_attn,
        SimpleNamespace(),
    )
    target_config = patch_mistral4._patched_mla_get_kv_cache_config(
        target_attn,
        SimpleNamespace(),
    )

    assert draft_config.spec.head_size == 576
    assert draft_config.manager_config is original_config.manager_config
    assert draft_config.is_draft
    assert target_config is original_config


def test_eagle_multimodal_embedding_interface_is_complete() -> None:
    assert EagleMistralLarge3ForCausalLM._embed_text_input_ids is SupportsMultiModal._embed_text_input_ids
    assert EagleMistralLarge3ForCausalLM._has_oov_mm_tokens is False

    class DummyLanguageModel(torch.nn.Module):
        def embed_input_ids(self, input_ids):
            return input_ids.to(torch.float32).unsqueeze(-1)

    eagle = EagleMistralLarge3ForCausalLM.__new__(EagleMistralLarge3ForCausalLM)
    torch.nn.Module.__init__(eagle)
    eagle.model = DummyLanguageModel()

    torch.testing.assert_close(
        eagle.embed_input_ids(torch.tensor([1, 2])),
        torch.tensor([[1.0], [2.0]]),
    )


def test_quantized_mistral4_bypasses_fp8_dequant_iter(monkeypatch) -> None:
    received: list[tuple[str, torch.Tensor]] = []

    def fake_original_load_weights(_self, weights):
        received.extend(weights)
        return {name for name, _ in received}

    monkeypatch.setattr(patch_mistral4, "current_platform", SimpleNamespace(device_name="npu"))
    monkeypatch.setattr(patch_mistral4, "_ORIGINAL_LOAD_WEIGHTS", fake_original_load_weights)

    model = SimpleNamespace(quant_config=object())
    int8_weight = torch.zeros((4, 4), dtype=torch.int8)
    int8_scale = torch.ones((4, 1), dtype=torch.float32)
    sample_weights = [
        ("layers.0.mlp.experts.0.gate_proj.weight", int8_weight),
        ("layers.0.mlp.experts.0.gate_proj.weight_scale", int8_scale),
    ]

    loaded = patch_mistral4._patched_load_weights(model, sample_weights)

    assert loaded == {
        "layers.0.mlp.experts.0.gate_proj.weight",
        "layers.0.mlp.experts.0.gate_proj.weight_scale",
    }
    assert received[0][1].dtype == torch.int8
    assert received[1][0].endswith(".weight_scale")


def test_mistral4_target_mla_layers_pad_to_512_and_skip_missing_impl(monkeypatch) -> None:
    mla_cls = patch_mistral4.MLAAttention
    attn = mla_cls.__new__(mla_cls)
    torch.nn.Module.__init__(attn)
    attn.kv_lora_rank = 256
    attn.qk_rope_head_dim = 64
    attn.qk_nope_head_dim = 64
    attn.v_head_dim = 128
    attn.impl = SimpleNamespace()

    attn_no_impl = mla_cls.__new__(mla_cls)
    torch.nn.Module.__init__(attn_no_impl)
    attn_no_impl.kv_lora_rank = 256
    attn_no_impl.qk_rope_head_dim = 64
    attn_no_impl.qk_nope_head_dim = 64
    attn_no_impl.v_head_dim = 128
    attn_no_impl.impl = None

    class DummyTarget(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer0 = attn
            self.layer1 = attn_no_impl

    monkeypatch.setattr(patch_mistral4, "current_platform", SimpleNamespace(device_name="npu"))
    monkeypatch.setattr(patch_mistral4, "_ORIGINAL_MISTRAL4_INIT", lambda _self, **_kwargs: None)

    target = DummyTarget()
    patch_mistral4._patched_mistral4_init(target, vllm_config=SimpleNamespace())

    assert attn.impl.kv_cache_lora_rank == 512
    assert attn.impl.prefill_qk_head_dim == 128
    assert attn_no_impl.impl is None

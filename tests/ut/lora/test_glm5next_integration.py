# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash text adapter registration and exclusions."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from torch import nn
from vllm.lora.layers import ReplicatedLinearWithLoRA
from vllm.lora.lora_model import LoRAModel
from vllm.lora.model_manager import LoRAModelManager

from vllm_ascend.lora.utils import finalize_mla_lora
from vllm_ascend.models.glm5next.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration, Glm5NextModel


@pytest.mark.parametrize("sharded,sp,error", [(True, False, "fully sharded"), (False, True, "sequence parallelism")])
def test_unsupported_layouts_fail_before_allocation(sharded, sp, error):
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace()),
        lora_config=SimpleNamespace(fully_sharded_loras=sharded),
        parallel_config=SimpleNamespace(use_sequence_parallel_moe=sp),
    )
    with (
        patch("vllm_ascend.models.glm5next.model._validate_supported_config"),
        pytest.raises(NotImplementedError, match=error),
    ):
        Glm5NextModel(vllm_config=config)


@pytest.mark.parametrize("cls", [Glm5NextForCausalLM, Glm5NextForConditionalGeneration])
def test_text_targets(cls):
    assert cls.supports_lora
    assert cls.embedding_modules == {"lm_head": "output_embeddings"}
    packed = cls.packed_modules_mapping
    assert packed["gate_up_proj"] == ["gate_proj", "up_proj"]
    assert packed["in_proj_qkvbfg_a"] == ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"]
    assert packed["fused_qkv_a_proj"] == ["q_a_proj", "kv_a_proj_with_mqa"]
    assert "wk_weights_proj" not in packed


def test_multimodal_lm_head_uses_decoder_punica():
    model = object.__new__(Glm5NextForConditionalGeneration)
    mapping = model.get_mm_mapping()
    punica = object()
    manager = SimpleNamespace(
        supports_mm=True, supported_modules_to_save=set(), punica_wrapper_mapping={mapping.language_model[0]: punica}
    )
    for name in ["language_model.model.layers.0.self_attn.o_proj", "language_model.lm_head"]:
        assert LoRAModelManager._get_punica_wrapper(manager, name) is punica


def test_auto_discovered_indexer_is_excluded_before_adapter_loading():
    model = nn.Module()
    model.excluded_lora_module_suffixes = Glm5NextForConditionalGeneration.excluded_lora_module_suffixes
    model.indexer = nn.Module()
    model.indexer.impl = nn.Module()
    base = nn.Linear(8, 8)
    wrapper = object.__new__(ReplicatedLinearWithLoRA)
    nn.Module.__init__(wrapper)
    wrapper.base_layer = base
    model.indexer.wq_b = model.indexer.impl.wq_b = wrapper
    model.lora_manager = manager = SimpleNamespace(
        supported_lora_modules=["o_proj", "wq_b", "wk_weights_proj"],
        modules={"indexer.wq_b": wrapper},
        unsupported_lora_modules=set(),
    )
    finalize_mla_lora(model, pp_group=None)
    assert model.indexer.wq_b is model.indexer.impl.wq_b is base
    assert not manager.modules
    assert manager.supported_lora_modules == ["o_proj"]
    for target in ("wq_b", "wk_weights_proj", "wk", "weights_proj"):
        with pytest.raises(ValueError, match=target):
            LoRAModel._validate_lora_modules(
                [f"base_model.model.indexer.{target}.lora_A.weight"],
                set(manager.supported_lora_modules),
                SimpleNamespace(modules_to_save=None),
                None,
                None,
                manager.unsupported_lora_modules,
            )

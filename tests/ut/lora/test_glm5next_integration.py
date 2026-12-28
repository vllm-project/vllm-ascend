# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash text adapter registration and exclusions."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn
from vllm.config import LoRAConfig
from vllm.lora.layers import ReplicatedLinearWithLoRA
from vllm.lora.lora_model import LoRAModel
from vllm.lora.model_manager import LoRAModelManager
from vllm.lora.peft_helper import PEFTHelper
from vllm.model_executor.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear

from vllm_ascend.lora.utils import AscendColumnParallelLinearWithLoRA, AscendVariableSliceWithLoRA, finalize_mla_lora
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
    assert packed["fused_qkv_a_proj"] == ["q_a_proj", "kv_a_proj_with_mqa"]
    assert "wk_weights_proj" not in packed


@pytest.mark.parametrize(
    "cls,hf_root,runtime_root",
    [
        (Glm5NextForCausalLM, "model", "model"),
        (Glm5NextForConditionalGeneration, "model.language_model", "language_model.model"),
    ],
)
def test_kda_adapter_activation(cls, hf_root, runtime_root):
    # Use distinct PEFT weights to catch both missing and reordered KDA slices.
    targets = ["q_proj", "k_proj", "v_proj", "b_proj", "forget_gate.f_a_proj", "g_a_proj", "forget_gate.f_b_proj"]
    widths = [4, 4, 4, 1, 4, 4, 4]
    config = LoRAConfig(max_loras=1, max_cpu_loras=1, max_lora_rank=8, lora_dtype=torch.float32)
    rank = config.max_lora_rank
    tensors = {}
    for i, (name, width) in enumerate(zip(targets, widths), 1):
        key = f"base_model.model.{hf_root}.layers.0.self_attn.{name}"
        tensors[f"{key}.lora_A.weight"] = torch.full((rank, 4), float(i))
        tensors[f"{key}.lora_B.weight"] = torch.full((width, rank), float(-i))

    # Skip distributed layer construction, but allocate the actual Ascend LoRA buffers.
    def cpu_layer(base_cls, wrapper_cls, sizes):
        base = object.__new__(base_cls)
        nn.Module.__init__(base)
        base.input_size, base.tp_size, base.tp_rank = 4, 1, 0
        base.output_sizes, base.output_size_per_partition = sizes, sum(sizes)
        base.weight = nn.Parameter(torch.zeros(sum(sizes), base.input_size))
        with patch("vllm.lora.layers.base_linear.current_platform.is_cuda_alike", return_value=False):
            layer = wrapper_cls(base)
            layer.create_lora_weights(1, config)
        return layer

    fused = cpu_layer(MergedColumnParallelLinear, AscendVariableSliceWithLoRA, widths[:-1])
    f_b = cpu_layer(ColumnParallelLinear, AscendColumnParallelLinearWithLoRA, widths[-1:])
    prefix = f"{runtime_root}.layers.0.self_attn"
    manager = object.__new__(LoRAModelManager)
    manager.lora_config = config
    manager.is_pooling_model = False
    manager._enable_mixed_moe_lora_format = False
    manager.supports_mm = cls is Glm5NextForConditionalGeneration
    if manager.supports_mm:
        manager.mm_mapping = object.__new__(cls).get_mm_mapping()
    manager._registered_adapters = {}
    manager._active_adapters = {}
    manager.lora_index_to_id = [None]
    manager.modules = {f"{prefix}.in_proj_qkvbfg_a": fused, f"{prefix}.f_b_proj": f_b}
    manager.packed_modules_mapping = cls.packed_modules_mapping
    manager.packed_modules = {}
    manager._register_packed_modules(f"{prefix}.in_proj_qkvbfg_a", fused)

    mapper = getattr(cls, "hf_to_vllm_mapper", None)
    with patch("vllm.lora.lora_model.PIN_MEMORY", False), patch("vllm.lora.model_manager.PIN_MEMORY", False):
        adapter = LoRAModel.from_lora_tensors(
            1,
            tensors,
            PEFTHelper(r=rank, lora_alpha=rank, target_modules=targets),
            device="cpu",
            weights_mapper=mapper.get_rename_mapper() if mapper else None,
            expected_lora_modules={name.split(".")[-1] for name in targets},
        )
        manager.add_adapter(adapter)
        manager.activate_adapter(adapter.id)

    for i, name in enumerate(targets):
        layer, slot = (fused, i) if i < fused.n_slices else (f_b, 0)
        key = f"base_model.model.{hf_root}.layers.0.self_attn.{name}"
        torch.testing.assert_close(layer.lora_a_stacked[slot][0, 0], tensors[f"{key}.lora_A.weight"])
        torch.testing.assert_close(layer.lora_b_stacked[slot][0, 0], tensors[f"{key}.lora_B.weight"])
    torch.testing.assert_close(f_b.lora_b_packed[0, 0], f_b.lora_b_stacked[0][0, 0].T)


def test_multimodal_lm_head_uses_decoder_punica():
    model = object.__new__(Glm5NextForConditionalGeneration)
    mapping = model.get_mm_mapping()
    punica = object()
    manager = SimpleNamespace(
        supports_mm=True, supported_modules_to_save=set(), punica_wrapper_mapping={mapping.language_model[0]: punica}
    )
    for name in ["language_model.model.layers.0.self_attn.o_proj", "language_model.lm_head"]:
        assert LoRAModelManager._get_punica_wrapper(manager, name) is punica


def test_auto_discovered_conv_and_indexer_are_excluded_before_adapter_loading():
    model = nn.Module()
    model.excluded_lora_module_suffixes = Glm5NextForConditionalGeneration.excluded_lora_module_suffixes
    model.indexer = nn.Module()
    model.indexer.impl = nn.Module()
    base = nn.Linear(8, 8)
    wrapper = object.__new__(ReplicatedLinearWithLoRA)
    nn.Module.__init__(wrapper)
    wrapper.base_layer = base
    model.indexer.wq_b = model.indexer.impl.wq_b = wrapper
    conv = nn.Linear(4, 8)
    model.conv1d = object.__new__(AscendColumnParallelLinearWithLoRA)
    nn.Module.__init__(model.conv1d)
    model.conv1d.base_layer = conv
    model.lora_manager = manager = SimpleNamespace(
        supported_lora_modules=["o_proj", "conv1d", "wq_b", "wk_weights_proj"],
        modules={"indexer.wq_b": wrapper, "conv1d": model.conv1d},
        unsupported_lora_modules=set(),
    )
    finalize_mla_lora(model, pp_group=None)
    assert model.indexer.wq_b is model.indexer.impl.wq_b is base
    assert model.conv1d is conv
    assert not manager.modules
    assert manager.supported_lora_modules == ["o_proj"]
    for target in ("conv1d", "indexer.wq_b", "indexer.wk_weights_proj", "indexer.wk", "indexer.weights_proj"):
        with pytest.raises(ValueError, match=target.split(".")[-1]):
            LoRAModel._validate_lora_modules(
                [f"base_model.model.model.layers.0.self_attn.{target}.lora_A.weight"],
                set(manager.supported_lora_modules),
                SimpleNamespace(modules_to_save=None),
                None,
                None,
                manager.unsupported_lora_modules,
            )

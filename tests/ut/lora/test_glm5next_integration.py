# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash checkpoint loading and text LoRA integration."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import vllm.lora.utils as lora_utils
from safetensors.torch import save_file
from torch import nn
from transformers import PretrainedConfig
from vllm.config import LoRAConfig
from vllm.lora.request import LoRARequest
from vllm.lora.worker_manager import WorkerLoRAManager
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.linear import ColumnParallelLinear, MergedColumnParallelLinear

from vllm_ascend.lora.utils import finalize_mla_lora, refresh_all_lora_classes
from vllm_ascend.models.glm5next.model import Glm5NextForCausalLM, Glm5NextForConditionalGeneration, Glm5NextModel


def _model_with_attention(cls, attn):
    """Keep the real model entry point and one decoder block without allocating the full model."""
    model = object.__new__(cls)
    nn.Module.__init__(model)
    model.config = PretrainedConfig()
    block = nn.ModuleDict({"self_attn": attn})
    decoder = nn.ModuleDict({"layers": nn.ModuleList([block])})
    if cls is Glm5NextForConditionalGeneration:
        model.language_model = nn.ModuleDict({"model": decoder})
    else:
        model.model = decoder
    return model


def _projection(*widths: int) -> ColumnParallelLinear:
    # Only skip distributed construction. The manager selects and initializes the LoRA wrapper.
    cls = MergedColumnParallelLinear if len(widths) > 1 else maybe_get_oot_by_class(ColumnParallelLinear)
    layer = object.__new__(cls)
    nn.Module.__init__(layer)
    layer.input_size, layer.tp_size, layer.tp_rank = 8, 1, 0
    layer.output_sizes = list(widths)
    layer.output_size_per_partition = sum(widths)
    layer.weight = nn.Parameter(torch.zeros(sum(widths), layer.input_size))
    return layer


def _make_worker(model) -> WorkerLoRAManager:
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=model.config, get_vocab_size=lambda: 16, is_encoder_decoder=False),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=8),
        parallel_config=SimpleNamespace(enable_expert_parallel=False),
        lora_config=LoRAConfig(max_lora_rank=8, lora_dtype=torch.float32),
    )
    worker = WorkerLoRAManager(config, torch.device("cpu"), model.embedding_modules)
    with (
        patch.object(lora_utils, "_all_lora_classes", lora_utils._all_lora_classes),
        patch("vllm.lora.model_manager.get_punica_wrapper"),
        patch("vllm.lora.layers.base_linear.current_platform.is_cuda_alike", return_value=False),
    ):
        refresh_all_lora_classes()
        worker.create_lora_manager(model, config)
    finalize_mla_lora(model, pp_group=None)
    return worker


def _load_adapter(worker, path, root: str, projections: dict[str, int]):
    config = {"r": 8, "lora_alpha": 8, "target_modules": list(projections)}
    (path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors = {}
    factors = []
    for i, (name, width) in enumerate(projections.items(), 1):
        key = f"base_model.model.{root}.layers.0.self_attn.{name}"
        a = torch.full((8, 8), float(i))
        b = torch.arange(width * 8, dtype=torch.float32).reshape(width, 8) + i
        tensors[f"{key}.lora_A.weight"], tensors[f"{key}.lora_B.weight"] = a, b
        factors.append((a, b))
    save_file(tensors, str(path / "adapter_model.safetensors"))
    with patch("vllm.lora.lora_model.PIN_MEMORY", False), patch("vllm.lora.model_manager.PIN_MEMORY", False):
        worker.add_adapter(LoRARequest("kda", 1, str(path)))
    return factors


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


@pytest.mark.parametrize(
    "cls,head_path", [(Glm5NextForCausalLM, "lm_head"), (Glm5NextForConditionalGeneration, "language_model.lm_head")]
)
def test_text_targets_and_head_routing(cls, head_path):
    attn = nn.ModuleDict({"o_proj": _projection(8)})
    model = _model_with_attention(cls, attn)
    _make_worker(model)
    assert model.embedding_modules == {"lm_head": "output_embeddings"}
    assert model.lora_manager._get_punica_wrapper(head_path) is attn.o_proj.punica_wrapper
    packed = model.lora_manager.packed_modules_mapping
    assert packed["gate_up_proj"] == ["gate_proj", "up_proj"]
    assert packed["fused_qkv_a_proj"] == ["q_a_proj", "kv_a_proj_with_mqa"]


def test_text_checkpoint_flattens_forget_gate():
    attn = nn.ModuleDict({"f_b_proj": nn.Linear(8, 8, bias=False)})
    model = _model_with_attention(Glm5NextForCausalLM, attn)
    weight = torch.arange(64, dtype=torch.float32).reshape(8, 8)
    model.load_weights([("model.layers.0.self_attn.forget_gate.f_b_proj.weight", weight)])
    torch.testing.assert_close(attn.f_b_proj.weight, weight)


@pytest.mark.parametrize(
    "cls,hf_root",
    [(Glm5NextForCausalLM, "model"), (Glm5NextForConditionalGeneration, "model.language_model")],
)
def test_kda_adapter_activation(tmp_path, cls, hf_root):
    inputs = {"q_proj": 8, "k_proj": 8, "v_proj": 8, "b_proj": 1, "forget_gate.f_a_proj": 8, "g_a_proj": 8}
    attn = nn.Module()
    attn.in_proj_qkvbfg_a = _projection(*inputs.values())
    attn.in_proj_qkvbfg_a.replicated_shard_ids = (4, 5)
    attn.f_b_proj = _projection(8)
    worker = _make_worker(_model_with_attention(cls, attn))
    expected = _load_adapter(worker, tmp_path, hf_root, {**inputs, "forget_gate.f_b_proj": 8})

    # The six packed inputs and the separate output must keep their checkpoint order.
    fused, output = attn.in_proj_qkvbfg_a, attn.f_b_proj
    factors_a = (*fused.lora_a_stacked, *output.lora_a_stacked)
    factors_b = (*fused.lora_b_stacked, *output.lora_b_stacked)
    for (a, b), actual_a, actual_b in zip(expected, factors_a, factors_b, strict=True):
        torch.testing.assert_close(actual_a[0, 0], a)
        torch.testing.assert_close(actual_b[0, 0], b)
    torch.testing.assert_close(output.lora_b_packed[0, 0], output.lora_b_stacked[0][0, 0].T)


@pytest.mark.parametrize(
    "target", ["conv1d", "indexer.wq_b", "indexer.wk_weights_proj", "indexer.wk", "indexer.weights_proj"]
)
def test_excluded_projections_are_restored_and_rejected(tmp_path, target):
    conv, query = _projection(8), _projection(8)
    indexer = nn.ModuleDict({"wq_b": query, "wk_weights_proj": _projection(8)})
    indexer.impl = nn.ModuleDict({"wq_b": query})
    attn = nn.ModuleDict({"conv1d": conv, "indexer": indexer})
    model = _model_with_attention(Glm5NextForConditionalGeneration, attn)
    worker = _make_worker(model)
    assert attn.conv1d is conv
    assert indexer.wq_b is indexer.impl.wq_b is query
    assert not model.lora_manager.modules
    with pytest.raises(ValueError, match=target.split(".")[-1]):
        _load_adapter(worker, tmp_path, "model.language_model", {target: 8})

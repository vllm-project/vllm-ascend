# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.

import json
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import vllm.lora.utils as lora_utils
import vllm.model_executor.layers.linear as lin
from safetensors.torch import save_file
from torch import nn
from transformers import PretrainedConfig
from vllm.config import LoRAConfig
from vllm.lora.layers import MergedColumnParallelLinearWithLoRA
from vllm.lora.layers.custom_layer import Glm5NextIndexerWkWeightsWithLoRA
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.model_manager import LoRAModelManager, LRUCacheLoRAModelManager
from vllm.lora.ops.torch_ops import bgmv_expand, bgmv_expand_slice, bgmv_shrink
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.lora.request import LoRARequest
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.models.deepseek_v2 import DeepSeekV2FusedQkvAProjLinear
from vllm.model_executor.models.interfaces import SupportsLoRA
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.models.glm5next.common.attention import Glm5NextIndexerWkWeightsLinear

from vllm_ascend.attention.utils import mark_fused_preprocess_lora_unsupported
from vllm_ascend.lora.fused_moe import AscendFusedMoE3DWithLoRA, AscendFusedMoEWithLoRA, uses_precast_router_weight
from vllm_ascend.lora.lora_ops import _LORA_WRAPPER_IDS, _LORA_WRAPPERS
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.lora.utils import (
    AscendColumnParallelLinearWithLoRA,
    AscendGateLinearWithLoRA,
    AscendLoRAValidation,
    AscendMergedColumnParallelLinearWithLoRA,
    AscendMergedQKVParallelLinearWithLoRA,
    AscendReplicatedLinearWithLoRA,
    AscendRowParallelLinearWithLoRA,
    AscendUnshardedMergedSubclassWithLoRA,
    AscendVariableSliceWithLoRA,
    GateLinear,
    install_dp_moe_lora_load_guard,
    refresh_all_lora_classes,
    register_lora_wrappers,
)
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.gate_linear import AscendGateLinear
from vllm_ascend.ops.linear import (
    AscendColumnParallelLinear,
    AscendMergedColumnParallelLinear,
    AscendRowParallelLinear,
)
from vllm_ascend.ops.linear_op import OProjRowParallelOp
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def test_kda_lora_load_preserves_replicated_b() -> None:
    """Keep replicated KDA B rows intact through upstream weight loading."""
    tp_size, tp_rank, rank, input_size = 4, 3, 8, 4
    source_sizes = (8, 8, 8, 4, 4, 4)
    replicated = (4, 5)
    # KDA scales replicated output_sizes so the upstream TP division retains
    # their complete width on every rank. Avoid distributed layer allocation.
    base = object.__new__(MergedColumnParallelLinear)
    nn.Module.__init__(base)
    base.input_size, base.tp_size, base.tp_rank = input_size, tp_size, tp_rank
    base.replicated_shard_ids = replicated
    base.output_sizes = [size * tp_size if i in replicated else size for i, size in enumerate(source_sizes)]
    base.output_size_per_partition = sum(base.output_sizes) // tp_size
    base.weight = nn.Parameter(torch.zeros(base.output_size_per_partition, input_size))
    config = LoRAConfig(max_loras=1, max_lora_rank=rank, lora_dtype=torch.float32)
    with patch("vllm.lora.layers.base_linear.current_platform.is_cuda_alike", return_value=False):
        wrapper = AscendVariableSliceWithLoRA(base)
        wrapper.create_lora_weights(1, config)
    a = [torch.full((rank, input_size), float(i + 1)) for i in range(len(source_sizes))]
    b = [
        torch.arange(size * rank, dtype=torch.float32).reshape(size, rank) + (i + 1) * 1000
        for i, size in enumerate(source_sizes)
    ]

    wrapper.set_lora(0, a, b)

    for i, source in enumerate(b):
        expected = source if i in replicated else source.chunk(tp_size)[tp_rank]
        torch.testing.assert_close(wrapper.lora_b_stacked[i][0, 0], expected, rtol=0, atol=0)
        torch.testing.assert_close(wrapper.lora_a_stacked[i][0, 0], a[i], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("kind", "fully_sharded", "tp_size", "expected_replace"),
    [
        ("kda", False, 2, True),
        ("mla", False, 1, True),
        ("mla", True, 1, True),
        ("mla", True, 2, False),
        ("kda", True, 2, False),
        ("indexer", False, 1, True),
    ],
)
def test_fused_subclasses_get_lora_wrapper(
    kind: str, fully_sharded: bool, tp_size: int, expected_replace: bool
) -> None:
    # These projections derive from the core class, not the platform's
    # separately registered OOT replacement. Keep their CPU weights real.
    if kind == "kda":
        source_type = type("KDAProjection", (MergedColumnParallelLinear,), {})
    elif kind == "mla":
        source_type = DeepSeekV2FusedQkvAProjLinear
    else:
        source_type = Glm5NextIndexerWkWeightsLinear
    platform_type = type("PlatformMerged", (MergedColumnParallelLinear,), {})
    base: MergedColumnParallelLinear = object.__new__(source_type)
    nn.Module.__init__(base)
    base.input_size = 4
    base.tp_size, base.tp_rank = tp_size, tp_size - 1
    if kind == "kda":
        base.replicated_shard_ids = (4, 5)
        base.output_sizes = [8, 8, 8, 2, 8, 8]
        targets = ["q_proj", "k_proj", "v_proj", "b_proj", "f_a_proj", "g_a_proj"]
        expected_type = AscendVariableSliceWithLoRA
    elif kind == "mla":
        base.output_sizes = [6, 4]
        targets = ["q_a_proj", "kv_a_proj_with_mqa"]
        expected_type = AscendUnshardedMergedSubclassWithLoRA
    else:
        base.output_sizes = [6, 4]
        targets = ["wk", "weights_proj"]
        expected_type = Glm5NextIndexerWkWeightsWithLoRA
    base.output_size_per_partition = sum(base.output_sizes) // base.tp_size
    base.weight = nn.Parameter(torch.zeros(base.output_size_per_partition, base.input_size))
    assert isinstance(base, MergedColumnParallelLinear)
    assert not isinstance(base, platform_type)
    config = LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=torch.float32, fully_sharded_loras=fully_sharded)
    original = lora_utils._all_lora_classes
    try:
        refresh_all_lora_classes()
        with (
            patch(
                "vllm.lora.layers.column_parallel_linear.maybe_get_oot_by_class",
                side_effect=lambda cls: platform_type if cls is MergedColumnParallelLinear else cls,
            ),
            patch(
                "vllm_ascend.lora.utils.maybe_get_oot_by_class",
                side_effect=lambda cls: platform_type if cls is MergedColumnParallelLinear else cls,
            ),
            patch("vllm.lora.layers.base_linear.current_platform.is_cuda_alike", return_value=False),
        ):
            if not expected_replace:
                # Leave sharded layouts to their existing wrappers.
                assert not expected_type.can_replace_layer(
                    source_layer=base, lora_config=config, packed_modules_list=targets
                )
                return
            wrapper = lora_utils.from_layer(base, 1, config, targets)
        assert isinstance(wrapper, expected_type)
        assert wrapper.base_layer is base
        assert wrapper.output_slices == tuple(size // base.tp_size for size in base.output_sizes)
        for size, a, b in zip(wrapper.output_slices, wrapper.lora_a_stacked, wrapper.lora_b_stacked):
            assert a.shape == (1, 1, config.max_lora_rank, base.input_size)
            assert b.shape == (1, 1, size, config.max_lora_rank)
            assert a.device == b.device == torch.device("cpu")
    finally:
        lora_utils._all_lora_classes = original


def test_refresh_all_lora_classes_prepends_ascend_wrappers() -> None:
    class EarlierWrapper(AscendColumnParallelLinearWithLoRA):
        pass

    sentinel = object()
    original = lora_utils._all_lora_classes
    try:
        lora_utils._all_lora_classes = (FusedMoEWithLoRA, sentinel, FusedMoE3DWithLoRA)
        refresh_all_lora_classes()
        classes = list(lora_utils._all_lora_classes)
        expected_prefix = [
            AscendLoRAValidation,
            AscendVariableSliceWithLoRA,
            AscendUnshardedMergedSubclassWithLoRA,
            AscendRowParallelLinearWithLoRA,
            AscendColumnParallelLinearWithLoRA,
            AscendMergedColumnParallelLinearWithLoRA,
            AscendMergedQKVParallelLinearWithLoRA,
            AscendReplicatedLinearWithLoRA,
            AscendGateLinearWithLoRA,
            AscendFusedMoEWithLoRA,
            AscendFusedMoE3DWithLoRA,
        ]
        assert classes[: len(expected_prefix)] == expected_prefix
        assert classes[-1] is sentinel
        register_lora_wrappers(*expected_prefix)
        assert lora_utils._all_lora_classes == tuple(classes)
        # Model-specific registration must never get ahead of validation.
        for wrappers in ((EarlierWrapper,), (EarlierWrapper, AscendLoRAValidation), (EarlierWrapper,)):
            register_lora_wrappers(*wrappers)
            classes = list(lora_utils._all_lora_classes)
            assert classes[:2] == [AscendLoRAValidation, EarlierWrapper]
            assert classes.count(AscendLoRAValidation) == 1
            assert classes.count(EarlierWrapper) == 1
            refresh_all_lora_classes()
            classes = list(lora_utils._all_lora_classes)
            assert classes[: len(expected_prefix)] == expected_prefix
            assert classes.count(AscendLoRAValidation) == 1
            assert classes.count(EarlierWrapper) == 1
            assert classes[-1] is sentinel
        # Upstream model_manager still matches the GPU class names.
        assert AscendFusedMoEWithLoRA.__name__ == "FusedMoEWithLoRA"
        assert AscendFusedMoE3DWithLoRA.__name__ == "FusedMoE3DWithLoRA"
    finally:
        lora_utils._all_lora_classes = original


@pytest.mark.parametrize(
    "finegrained_tp,target_modules,expect_error",
    [
        pytest.param(True, ["o_proj"], True, id="finegrained-o-proj-selected"),
        pytest.param(True, ["q_b_proj"], False, id="finegrained-o-proj-excluded"),
        pytest.param(False, ["o_proj"], False, id="regular-tp-o-proj-selected"),
    ],
)
def test_o_proj_lora_tp_compatibility(monkeypatch, finegrained_tp, target_modules, expect_error) -> None:
    monkeypatch.setattr(lora_utils, "_all_lora_classes", lora_utils._all_lora_classes)
    refresh_all_lora_classes()
    with (
        torch.device("cpu"),
        patch("vllm_ascend.ops.linear.get_parallel_op", return_value=(None, 0, 2)),
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=2),
    ):
        layer = AscendRowParallelLinear(8, 8, bias=False, params_dtype=torch.float32, prefix="attn.o_proj")
    layer.custom_op = OProjRowParallelOp(layer) if finegrained_tp else None
    model = nn.Module()
    model.config = PretrainedConfig()
    model.supports_lora = True
    model.embed_input_ids = nn.Identity()
    model.packed_modules_mapping = {}
    model.embedding_modules = {}
    model.attn = nn.Module()
    model.attn.o_proj = layer
    lora_config = LoRAConfig(
        max_loras=1,
        max_cpu_loras=1,
        max_lora_rank=8,
        lora_dtype=torch.float32,
        target_modules=target_modules,
    )
    config = SimpleNamespace(parallel_config=SimpleNamespace(enable_expert_parallel=False))
    expected = (
        pytest.raises(ValueError, match="LoRA on o_proj.*oproj_tensor_parallel_size > 1")
        if expect_error
        else nullcontext()
    )
    with (
        patch("vllm.lora.model_manager.get_punica_wrapper"),
        patch("vllm_ascend.lora.utils.maybe_get_oot_by_class", return_value=type(layer)),
        patch("vllm.envs.VLLM_LORA_ENABLE_DUAL_STREAM", False, create=True),
        expected,
    ):
        manager = LoRAModelManager(
            model=model,
            max_num_seqs=1,
            max_num_batched_tokens=8,
            vocab_size=16,
            lora_config=lora_config,
            device=torch.device("cpu"),
            vllm_config=config,
        )

    if expect_error:
        assert model.attn.o_proj is layer
    elif finegrained_tp:
        assert model.attn.o_proj is layer
        assert not manager.modules
    else:
        wrapper = model.attn.o_proj
        assert isinstance(wrapper, AscendRowParallelLinearWithLoRA)
        assert wrapper.base_layer is layer
        assert wrapper.tp_size == layer.tp_size
        assert manager.modules == {"attn.o_proj": wrapper}


@pytest.mark.parametrize(
    "target_modules,max_loras,fully_sharded,affected,early_selector",
    [
        pytest.param(["q_b_proj"], 1, False, "q_b_proj", False, id="query"),
        pytest.param(["attn.q_b_proj"], 1, False, "q_b_proj", False, id="full-path"),
        pytest.param(["q_a_proj"], 1, False, "fused_qkv_a_proj.*q_a_proj", False, id="packed-query-input"),
        pytest.param(
            ["kv_a_proj_with_mqa"], 1, False, "fused_qkv_a_proj.*kv_a_proj_with_mqa", False, id="packed-kv-input"
        ),
        pytest.param(["fused_qkv_a_proj"], 1, False, "fused_qkv_a_proj", False, id="packed-parent"),
        pytest.param(None, 1, False, "q_b_proj", False, id="unrestricted"),
        pytest.param(["q_b_proj"], 2, False, "q_b_proj", False, id="multiple-slots"),
        pytest.param(["q_b_proj"], 1, True, "q_b_proj", False, id="fully-sharded"),
        pytest.param(["o_proj"], 1, False, None, False, id="output-only"),
        pytest.param(["q_a_proj"], 1, False, "fused_qkv_a_proj.*q_a_proj", True, id="early-wrapper-marked"),
        pytest.param(
            ["q_a_proj"], 1, True, "fused_qkv_a_proj.*q_a_proj", True, id="early-wrapper-marked-fully-sharded"
        ),
        pytest.param(["q_a_proj"], 1, False, None, True, id="early-wrapper-native"),
        pytest.param(["q_a_proj"], 1, True, None, True, id="early-wrapper-native-fully-sharded"),
    ],
)
def test_fused_preprocess_lora_target_compatibility(
    monkeypatch, target_modules, max_loras, fully_sharded, affected, early_selector
) -> None:
    # DeepSeek-style fused-A derives from the core class, not its OOT replacement.
    class UnshardedMergedProjection(MergedColumnParallelLinear):
        pass

    selector_calls = []

    class EarlierMergedWrapper(MergedColumnParallelLinearWithLoRA):
        @classmethod
        def can_replace_layer(cls, source_layer, lora_config, packed_modules_list, model_config=None):
            selector_calls.append(source_layer)
            # Match the TP=1 subclass eligibility introduced by #25051.
            return (
                isinstance(source_layer, MergedColumnParallelLinear)
                and type(source_layer) is not MergedColumnParallelLinear
                and len(packed_modules_list) == 2
                and source_layer.tp_size == 1
            )

    monkeypatch.setattr(lora_utils, "_all_lora_classes", lora_utils._all_lora_classes)
    refresh_all_lora_classes()
    if early_selector:
        register_lora_wrappers(EarlierMergedWrapper)
    model = nn.Module()
    model.config = PretrainedConfig()
    model.supports_lora = True
    model.embed_input_ids = nn.Identity()
    model.packed_modules_mapping = {"fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"]}
    model.embedding_modules = {}
    model.attn = nn.Module()
    with (
        torch.device("cpu"),
        patch("vllm_ascend.ops.linear.get_parallel_op", return_value=(None, 0, 1)),
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1),
    ):
        model.attn.q_b_proj = AscendColumnParallelLinear(
            8, 8, bias=False, params_dtype=torch.float32, prefix="attn.q_b_proj"
        )
        fused_projection_cls = UnshardedMergedProjection if early_selector else AscendMergedColumnParallelLinear
        model.attn.fused_qkv_a_proj = fused_projection_cls(
            8, [4, 4], bias=False, params_dtype=torch.float32, disable_tp=True, prefix="attn.fused_qkv_a_proj"
        )
        model.attn.o_proj = AscendRowParallelLinear(8, 8, bias=False, params_dtype=torch.float32, prefix="attn.o_proj")
    impl = SimpleNamespace(
        fused_qkv_a_proj=model.attn.fused_qkv_a_proj,
        q_proj=model.attn.q_b_proj,
        o_proj=model.attn.o_proj,
    )
    if not early_selector or affected is not None:
        mark_fused_preprocess_lora_unsupported(impl, "MLA PROLOG_V3")
    original_output_projection = model.attn.o_proj
    original_fused_projection = model.attn.fused_qkv_a_proj
    lora_config = LoRAConfig(
        max_loras=max_loras,
        max_cpu_loras=max_loras,
        max_lora_rank=8,
        lora_dtype=torch.float32,
        fully_sharded_loras=fully_sharded,
        target_modules=target_modules,
    )
    expected = pytest.raises(ValueError, match=f"LoRA on .*{affected}.*MLA PROLOG_V3") if affected else nullcontext()
    with (
        patch("vllm.lora.model_manager.get_punica_wrapper"),
        patch("vllm.envs.VLLM_LORA_ENABLE_DUAL_STREAM", False, create=True),
        expected,
    ):
        manager = LoRAModelManager(
            model=model,
            max_num_seqs=1,
            max_num_batched_tokens=8,
            vocab_size=16,
            lora_config=lora_config,
            device=torch.device("cpu"),
            vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(enable_expert_parallel=False)),
        )
    if early_selector:
        if affected is not None:
            assert not selector_calls
            assert model.attn.fused_qkv_a_proj is original_fused_projection
        else:
            wrapper = model.attn.fused_qkv_a_proj
            assert type(wrapper) is EarlierMergedWrapper
            assert wrapper.base_layer is original_fused_projection
            assert manager.modules == {"attn.fused_qkv_a_proj": wrapper}
            assert selector_calls == [original_fused_projection]
    elif affected is None:
        assert isinstance(model.attn.o_proj, AscendRowParallelLinearWithLoRA)
        assert model.attn.o_proj.base_layer is original_output_projection
        assert manager.modules == {"attn.o_proj": model.attn.o_proj}
        assert model.attn.q_b_proj is impl.q_proj
        assert model.attn.fused_qkv_a_proj is impl.fused_qkv_a_proj


def _make_kv_b_runner(monkeypatch, deployment_targets=None, *, model_kind="text", use_pp=False):
    class TinyModel(nn.Module, SupportsLoRA):
        supports_tower_connector_lora = False

        def get_mm_mapping(self):
            return MultiModelKeys(language_model=["language_model"])

    monkeypatch.setattr(lora_utils, "_all_lora_classes", lora_utils._all_lora_classes)
    refresh_all_lora_classes()
    model = TinyModel()
    model.config = PretrainedConfig()
    model.embed_input_ids = nn.Identity()
    attn = nn.Module()
    if model_kind == "multimodal":
        model.supports_multimodal = True
        model.language_model = nn.Module()
        model.language_model.model = nn.Module()
        model.language_model.model.attn = attn
        model_prefix = "language_model.model."
    elif model_kind == "pooling":
        model.model = nn.Module()
        model.model.attn = attn
        model.pooler = SimpleNamespace(get_supported_tasks=lambda: ("embed",))
        model_prefix = "model."
    else:
        model.attn = attn
        model_prefix = ""
    with (
        torch.device("cpu"),
        patch("vllm_ascend.ops.linear.get_parallel_op", return_value=(None, 0, 1)),
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1),
    ):
        for name in ("q_b_proj", "kv_b_proj", "o_proj"):
            layer_cls = AscendRowParallelLinear if name == "o_proj" else AscendColumnParallelLinear
            layer = layer_cls(8, 8, bias=False, params_dtype=torch.float32, prefix=f"{model_prefix}attn.{name}")
            attn.add_module(name, layer)
    # Ascend's shared MLA/SFA wrapper marks KV-B before manager construction.
    attn.kv_b_proj._ascend_mla_absorbed_kv_b = True
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=model.config, get_vocab_size=lambda: 16, is_encoder_decoder=False),
        scheduler_config=SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=8),
        parallel_config=SimpleNamespace(enable_expert_parallel=False),
        lora_config=LoRAConfig(
            max_loras=1, max_cpu_loras=1, max_lora_rank=8, lora_dtype=torch.float32, target_modules=deployment_targets
        ),
    )
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.use_pp = use_pp
    if model_kind == "pooling":
        config.model_config.get_pooling_task = lambda tasks: "embed"
    with (
        patch("vllm.lora.model_manager.is_pooling_model", return_value=model_kind == "pooling"),
        patch("vllm.lora.model_manager.get_punica_wrapper"),
        patch("vllm.envs.VLLM_LORA_ENABLE_DUAL_STREAM", False, create=True),
    ):
        model = runner.load_lora_model(model, config, torch.device("cpu"))
    return runner, model.lora_manager, model_prefix


def _write_projection_adapter(path, modules, *, targets=None, scale=1.0):
    targets = targets or [name.rsplit(".", 1)[-1] for name in modules]
    (path / "adapter_config.json").write_text(
        json.dumps({"r": 8, "lora_alpha": 8, "target_modules": targets}), encoding="utf-8"
    )
    tensors = {}
    for name in modules:
        for matrix, value in (("A", 0.125), ("B", 0.25)):
            tensors[f"base_model.model.{name}.lora_{matrix}.weight"] = torch.full((8, 8), value * scale)
    save_file(tensors, str(path / "adapter_model.safetensors"))


@pytest.mark.parametrize(
    "deployment_targets,payload,declared_targets,model_kind,adapter_prefix",
    [
        pytest.param(None, ("q_b_proj", "kv_b_proj"), None, "text", "", id="suffix-kv-b"),
        pytest.param(
            ["attn.q_b_proj", "attn.kv_b_proj"],
            ("q_b_proj", "kv_b_proj"),
            ("attn.q_b_proj", "attn.kv_b_proj"),
            "text",
            "",
            id="full-path-kv-b",
        ),
        pytest.param(None, ("q_b_proj",), ("q_b_proj", "kv_b_proj"), "text", "", id="query-only-actual-weights"),
        pytest.param(None, ("o_proj",), None, "text", "", id="output-only"),
        pytest.param(
            ["attn.q_b_proj"], ("q_b_proj", "kv_b_proj"), ("q_b_proj",), "text", "", id="excluded-kv-b-actual-weights"
        ),
        pytest.param(None, ("q_b_proj", "kv_b_proj"), None, "multimodal", "language_model.model.", id="mm-kv-b"),
        pytest.param(None, ("q_b_proj", "kv_b_proj"), None, "multimodal", "model.", id="text-only-kv-b"),
        pytest.param(None, ("q_b_proj",), None, "multimodal", "language_model.model.", id="mm-query"),
        pytest.param(None, ("q_b_proj",), None, "multimodal", "model.", id="text-only-query"),
        pytest.param(None, ("q_b_proj", "kv_b_proj"), None, "pooling", "model.", id="pooling-canonical-kv-b"),
        pytest.param(None, ("q_b_proj", "kv_b_proj"), None, "pooling", "", id="pooling-unprefixed-kv-b"),
        pytest.param(None, ("q_b_proj",), None, "pooling", "", id="pooling-unprefixed-query"),
    ],
)
def test_absorbed_kv_b_adapter_loading(
    monkeypatch, tmp_path, deployment_targets, payload, declared_targets, model_kind, adapter_prefix
):
    """Reject absorbed KV-B weights under every name used for adapter activation."""

    runner, manager, model_prefix = _make_kv_b_runner(monkeypatch, deployment_targets, model_kind=model_kind)
    # Registration is complete before the first load, without .base_layer paths.
    blocked = {f"{model_prefix}attn.kv_b_proj"}
    if model_kind == "multimodal":
        blocked.add("model.attn.kv_b_proj")
    elif model_kind == "pooling":
        blocked.add("attn.kv_b_proj")
    assert manager.unsupported_lora_modules == blocked

    modules = [f"{adapter_prefix}attn.{name}" for name in payload]
    _write_projection_adapter(tmp_path, modules, targets=declared_targets)
    request = LoRARequest("absorbed-kv-b-check", 1, str(tmp_path))
    expected = (
        pytest.raises(ValueError, match=r"attn\.kv_b_proj.*not a LoRA layer")
        if "kv_b_proj" in payload
        else nullcontext()
    )
    with patch("vllm.lora.lora_model.PIN_MEMORY", False), expected:
        loaded = runner.lora_manager._load_adapter(request)
    assert not manager.list_adapters()
    if "kv_b_proj" not in payload:
        assert set(loaded.loras) == set(modules)
        for name in payload:
            weights = manager._get_lora_layer_weights(loaded, f"{model_prefix}attn.{name}")
            assert weights is loaded.loras[f"{adapter_prefix}attn.{name}"]
            assert torch.count_nonzero(weights.lora_a) > 0
            assert torch.count_nonzero(weights.lora_b) > 0


def test_remote_kv_b_rejection_preserves_active_adapter(monkeypatch, tmp_path):
    """A KV-B update on another PP stage must not replace local Q weights."""
    pp_group = SimpleNamespace(world_size=2, cpu_group=object())

    def gather_names(per_stage, local_names, group):
        assert group is pp_group.cpu_group
        assert local_names == {"attn.kv_b_proj"}
        per_stage[:] = [local_names, {"remote.attn.kv_b_proj"}]

    with (
        patch("vllm_ascend.worker.v2.model_runner.get_pp_group", return_value=pp_group),
        patch("torch.distributed.all_gather_object", side_effect=gather_names),
    ):
        runner, manager, _ = _make_kv_b_runner(monkeypatch, use_pp=True)

    request = LoRARequest("query", 1, str(tmp_path))
    with patch("vllm.lora.lora_model.PIN_MEMORY", False):
        _write_projection_adapter(tmp_path, ["attn.q_b_proj"])
        runner.add_lora(request)
        original = manager.get_adapter(1)
        active_q = manager.modules["attn.q_b_proj"].lora_a_stacked[0]
        before = active_q.clone()
        assert torch.count_nonzero(before)

        _write_projection_adapter(tmp_path, ["attn.q_b_proj", "remote.attn.kv_b_proj"], scale=2.0)
        with pytest.raises(ValueError, match=r"remote\.attn\.kv_b_proj.*not a LoRA layer"):
            runner.add_lora(LoRARequest("query", 1, str(tmp_path), load_inplace=True))
        runner.add_lora(request)
        assert manager.get_adapter(1) is original
        torch.testing.assert_close(active_q, before)


def _lin(base_cls, prefix: str, i: int = 8, o: int = 8, **kw) -> torch.nn.Module:
    lyr = object.__new__(maybe_get_oot_by_class(base_cls))
    torch.nn.Module.__init__(lyr)
    d: dict[str, Any] = dict(input_size=i, output_size=o, input_size_per_partition=i, output_size_per_partition=o)
    d |= {"tp_size": 1, "tp_rank": 0, "output_partition_sizes": [o], "skip_bias_add": False, "return_bias": False}
    d |= {"gather_output": False, "reduce_results": True, "bias": None, "prefix": prefix, "quant_method": None}
    lyr.__dict__.update(d, **kw)
    lyr.weight = torch.nn.Parameter(torch.zeros(o, i, dtype=torch.bfloat16))
    return lyr


def _model(*, dp: int = 1, tp: int = 1, with_gate: bool = False) -> torch.nn.Module:
    class _M(torch.nn.Module, SupportsLoRA):
        config, is_3d_moe_weight, is_non_gated_moe = None, False, False
        embedding_modules: dict[str, str] = {}
        packed_modules_mapping: dict[str, list[str]] = {}
        lora_skip_prefixes: list[str] = []
        get_expert_mapping = lambda s: [("experts.0.w1", "experts.0.gate_proj.", 0, "w1")]

    m, pfx = _M(), "model.layers.0"
    l0, l0.self_attn, l0.mlp = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
    l0.self_attn.wq_a = _lin(lin.ReplicatedLinear, f"{pfx}.self_attn.wq_a")
    l0.mlp.shared_experts = sh = torch.nn.Module()
    sh.down_proj = _lin(lin.ReplicatedLinear, f"{pfx}.mlp.shared_experts.down_proj", 4, 6)
    moe = object.__new__(maybe_get_oot_by_class(MoERunner))
    torch.nn.Module.__init__(moe)
    par = SimpleNamespace(tp_size=tp, tp_rank=0, ep_rank=0, ep_size=1, use_ep=False)
    mc: dict[str, Any] = dict(dp_size=dp, tp_size=tp, hidden_dim=4, num_local_experts=2, num_experts=2)
    mc |= dict(experts_per_token=1, intermediate_size_per_partition=4, is_act_and_mul=True, is_lora_enabled=True)
    moe.moe_config = SimpleNamespace(**mc, moe_parallel_config=par)
    moe.routed_experts = SimpleNamespace(quant_method=SimpleNamespace(is_monolithic=False))
    moe._shared_experts, moe.set_lora_context, l0.mlp.experts = sh, MagicMock(), moe
    if with_gate:
        qm = SimpleNamespace(apply=lambda lyr, x, bias=None: torch.nn.functional.linear(x, lyr.weight, bias))
        g = _lin(AscendGateLinear, f"{pfx}.mlp.gate", is_unquantized=True, out_dtype=torch.float32, quant_method=qm)
        g.weight, g.weight_fp32 = torch.nn.Parameter(torch.eye(8)), torch.eye(8)
        l0.mlp.gate = moe.gate = moe._gate = g
    m.model = torch.nn.Module()
    m.model.layers = torch.nn.ModuleList([l0])
    return m


def _mgr(m, p, ml=1, r=8, **kw):
    cfg = LoRAConfig(max_loras=ml, max_lora_rank=r, lora_dtype=torch.bfloat16, max_cpu_loras=2, **kw)
    par = SimpleNamespace(enable_expert_parallel=False)
    vcfg = SimpleNamespace(lora_config=cfg, is_lora_enabled=True, parallel_config=par, model_config=None)
    with patch("vllm.lora.model_manager.get_punica_wrapper", return_value=p):
        return LRUCacheLoRAModelManager(m, 2, 16, 32, cfg, torch.device("cpu"), vllm_config=vcfg)


def test_dp_unsupported_filtering_and_gate_fp32_sp_lora(monkeypatch) -> None:
    p = object.__new__(PunicaWrapperNPU)
    PunicaWrapperBase.__init__(p, 16, 2, "cpu")
    pd = {"_single_lora_slot": False, "_single_lora_mask": None, "_token_lora_indices": torch.tensor([0, -1])}
    pd |= {"no_lora": False, "is_prefill": False, "_use_torch_ops": True, "_max_num_batched_tokens": 8}
    pd |= {"_lora_shrink_buffers": {}, "_wrapper_id": next(_LORA_WRAPPER_IDS), "bgmv_shrink": bgmv_shrink}
    p.__dict__.update(pd, bgmv_expand=bgmv_expand, bgmv_expand_slice=bgmv_expand_slice)
    _LORA_WRAPPERS[p._wrapper_id] = p
    req = lambda i, *ks: SimpleNamespace(loaded_model=SimpleNamespace(id=i, loras=dict.fromkeys(ks, object())))

    def guard(mgr):
        w = SimpleNamespace(_adapter_manager=mgr, _load_adapter=lambda r: r.loaded_model)
        install_dp_moe_lora_load_guard(w)
        return w

    orig, pfx = lora_utils._all_lora_classes, "model.layers.0"
    monkeypatch.setattr("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported", lambda *a, **k: None)
    monkeypatch.setattr("vllm_ascend.lora.fused_moe._get_lora_device", lambda *a, **k: torch.device("cpu"))
    try:
        refresh_all_lora_classes()
        g_col = next(
            c for c in lora_utils._all_lora_classes if c.__name__.endswith("GuardedColumnParallelLinearWithLoRA")
        )
        c_ok = _lin(lin.ColumnParallelLinear, f"{pfx}.self_attn.wq_a")
        c_bad = _lin(lin.ColumnParallelLinear, f"{pfx}.self_attn.wo_a", _ascend_dsa_n_local_groups=2)
        c2 = LoRAConfig(max_loras=2, max_lora_rank=8, lora_dtype=torch.bfloat16)
        assert g_col.can_replace_layer(c_ok, c2, [], None) and not g_col.can_replace_layer(c_bad, c2, [], None)
        assert g_col.can_replace_layer(source_layer=c_ok, lora_config=c2, packed_modules_list=[], model_config=None)
        m, exp = _model(dp=2), {f"{pfx}.self_attn.wq_a", f"{pfx}.mlp.shared_experts.down_proj"}
        mgr = _mgr(m, p)
        assert set(mgr.modules) == exp and all(isinstance(mgr.modules[k], AscendReplicatedLinearWithLoRA) for k in exp)
        m.model.layers[0].mlp.experts.set_lora_context.assert_not_called()
        wm = guard(mgr)
        assert wm._load_adapter(req(1, *exp)).id == 1
        for bad in (f"{pfx}.mlp.experts.0.gate_proj", f"{pfx}.mlp.experts", f"{pfx}.mlp.experts.base_layer"):
            with pytest.raises(NotImplementedError, match="data_parallel_size > 1"):
                wm._load_adapter(req(2, f"{pfx}.self_attn.wq_a", bad))
        cases: tuple[tuple[str | None, Any, dict[str, Any], bool, int, bool, str], ...] = (
            ("wo_a", lin.ColumnParallelLinear, {"_ascend_dsa_n_local_groups": 2}, False, 1, False, "wo_a"),
            ("wo_b", lin.RowParallelLinear, {"_ascend_dsa_wo_b": True}, True, 1, False, "wo_b"),
            (None, None, {}, False, 2, True, "fully-sharded-loras"),
        )
        for attr, cls, extra, otp, tp, fs, match in cases:
            mc_m = _model(dp=1, tp=tp)
            bad = f"{pfx}.self_attn.{attr}" if attr else f"{pfx}.mlp.experts.0.gate_proj"
            if attr:
                setattr(mc_m.model.layers[0].self_attn, attr, _lin(cls, bad, **extra))
            monkeypatch.setattr("vllm_ascend.lora.utils.oproj_tp_enable", lambda v=otp: v)
            mc = _mgr(mc_m, p, ml=1, r=16, fully_sharded_loras=fs)
            assert f"{pfx}.self_attn.wq_a" in mc.modules and (bad if attr else f"{pfx}.mlp.experts") not in mc.modules
            with pytest.raises(NotImplementedError, match=match):
                guard(mc)._load_adapter(req(2, f"{pfx}.self_attn.wq_a", bad))

        monkeypatch.setattr("vllm_ascend.lora.utils.oproj_tp_enable", lambda: False)
        with patch("vllm_ascend.lora.fused_moe.is_310p", return_value=True):
            m_310 = _model(dp=1, tp=1)
            mgr_310 = _mgr(m_310, p, ml=1)
            assert set(mgr_310.modules) == exp
            m_310.model.layers[0].mlp.experts.set_lora_context.assert_not_called()
            wm_310 = guard(mgr_310)
            assert wm_310._load_adapter(req(1, *exp)).id == 1
            for bad in (f"{pfx}.mlp.experts.0.gate_proj", f"{pfx}.mlp.experts", f"{pfx}.mlp.experts.base_layer"):
                with pytest.raises(NotImplementedError, match="Atlas 300I Duo"):
                    wm_310._load_adapter(req(2, f"{pfx}.self_attn.wq_a", bad))

        _oot = lambda c: AscendGateLinear if c is GateLinear else maybe_get_oot_by_class(c)
        monkeypatch.setattr("vllm_ascend.lora.utils.maybe_get_oot_by_class", _oot)
        mg, x = _model(with_gate=True), torch.zeros(2, 8, dtype=torch.bfloat16)
        x[0, 0] = x[1, 1] = 1.0
        p._single_lora_mask = torch.tensor([[1.0], [0.0]], dtype=torch.bfloat16)
        mgr_g = _mgr(mg, p, ml=1)
        guard(mgr_g)
        w, runner = mgr_g.modules[f"{pfx}.mlp.gate"], mg.model.layers[0].mlp.experts.base_layer
        assert AscendGateLinearWithLoRA.can_replace_layer(w.base_layer, LoRAConfig(max_loras=2, max_lora_rank=8), [])
        assert isinstance(w, AscendReplicatedLinearWithLoRA) and runner.gate is w and runner._gate is w
        assert not uses_precast_router_weight(w)
        w.set_lora(0, torch.ones(8, 8, dtype=torch.bfloat16), torch.full((8, 8), 0.25, dtype=torch.bfloat16))
        e0, e1, e2 = torch.full((8,), 2.0), torch.zeros(8), torch.zeros(8)
        e0[0], e1[1], e2[2] = 3.0, 1.0, 1.0
        out = AscendMoERunner._compute_router_logits(runner, x, x)
        assert out.dtype == torch.float32
        torch.testing.assert_close(out, torch.stack((e0, e1)))
        p._single_lora_mask = torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.bfloat16)
        p._token_lora_indices, fx = torch.tensor([0, -1, -1]), torch.zeros(4, 8, dtype=torch.bfloat16)
        fx[0, 0] = fx[1, 1] = fx[2, 2] = 1.0
        runner.moe_config.is_sequence_parallel = True
        with (
            patch("vllm_ascend.lora.fused_moe.tensor_model_parallel_all_gather", return_value=fx) as m_ag,
            patch("vllm_ascend.lora.fused_moe._EXTRA_CTX", SimpleNamespace(num_tokens=3)),
        ):
            for r, sh, er in ((0, fx[:2], (e0, e1)), (1, fx[2:], (e2, torch.zeros(8)))):
                runner.moe_config.tp_group = SimpleNamespace(world_size=2, rank_in_group=r)
                torch.testing.assert_close(AscendMoERunner._compute_router_logits(runner, sh, sh), torch.stack(er))
            assert AscendMoERunner._apply_router_linear(runner, fx[2:], gathered_input=fx).shape == (2, 8)
            assert m_ag.call_count == 2
            # Pure-base batches/graphs (no_lora=True) and inactive-gate LoRA batches bypass SP all_gather.
            p.no_lora = True
            torch.testing.assert_close(
                AscendMoERunner._compute_router_logits(runner, fx[2:], fx[2:]),
                torch.stack((e2, torch.zeros(8))),
            )
            p.no_lora = False
            w.reset_lora(0)
            torch.testing.assert_close(
                AscendMoERunner._compute_router_logits(runner, fx[2:], fx[2:]),
                torch.stack((e2, torch.zeros(8))),
            )
            assert m_ag.call_count == 2
            # Multi-slot & fully-sharded AscendGateLinearWithLoRA track _lora_slots:
            # active slot 0 (wq_a only) skips SP all_gather, active slot 1 (gate) or graph capture runs it.
            for fs in (False, True):
                mg2 = _model(with_gate=True)
                mgr_g2 = _mgr(mg2, p, ml=2, fully_sharded_loras=fs)
                guard(mgr_g2)
                wg2 = mgr_g2.modules[f"{pfx}.mlp.gate"]
                run2 = mg2.model.layers[0].mlp.experts.base_layer
                run2.moe_config.is_sequence_parallel = True
                run2.moe_config.tp_group = SimpleNamespace(world_size=2, rank_in_group=1)
                assert isinstance(wg2, AscendGateLinearWithLoRA) and wg2._lora_slots == set()
                wg2.set_lora(1, torch.ones(8, 8, dtype=torch.bfloat16), torch.full((8, 8), 0.25, dtype=torch.bfloat16))
                assert wg2._lora_slots == {1}
                p.active_lora_slots, p._token_lora_indices = {0}, torch.tensor([0, 0, 0])
                before = m_ag.call_count
                torch.testing.assert_close(
                    AscendMoERunner._compute_router_logits(run2, fx[2:], fx[2:]),
                    torch.stack((e2, torch.zeros(8))),
                )
                assert m_ag.call_count == before
                with patch("vllm_ascend.lora.lora_ops._lora_is_capturing", return_value=True):
                    AscendMoERunner._compute_router_logits(run2, fx[2:], fx[2:])
                assert m_ag.call_count == before + 1
                p.active_lora_slots, p._token_lora_indices = {1}, torch.tensor([1, 1, 1])
                AscendMoERunner._compute_router_logits(run2, fx[2:], fx[2:])
                assert m_ag.call_count == before + 2
                wg2.reset_lora(1)
                assert wg2._lora_slots == set()
    finally:
        lora_utils._all_lora_classes = orig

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
from unittest.mock import patch

import pytest
import torch
import vllm.lora.utils as lora_utils
from safetensors.torch import save_file
from torch import nn
from transformers import PretrainedConfig
from vllm.config import LoRAConfig
from vllm.lora.layers import MergedColumnParallelLinearWithLoRA
from vllm.lora.layers.custom_layer import Glm5NextIndexerWkWeightsWithLoRA
from vllm.lora.model_manager import LoRAModelManager
from vllm.lora.request import LoRARequest
from vllm.model_executor.layers.linear import MergedColumnParallelLinear
from vllm.model_executor.models.deepseek_v2 import DeepSeekV2FusedQkvAProjLinear
from vllm.model_executor.models.interfaces import SupportsLoRA
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.models.glm5next.common.attention import Glm5NextIndexerWkWeightsLinear

from vllm_ascend.attention.utils import mark_fused_preprocess_lora_unsupported
from vllm_ascend.lora.fused_moe import AscendFusedMoE3DWithLoRA, AscendFusedMoEWithLoRA
from vllm_ascend.lora.utils import (
    AscendColumnParallelLinearWithLoRA,
    AscendGateLinearWithLoRA,
    AscendLoRAValidation,
    AscendMergedColumnParallelLinearWithLoRA,
    AscendMergedQKVParallelLinearWithLoRA,
    AscendReplicatedLinearWithLoRA,
    AscendRowParallelLinearWithLoRA,
    AscendUnshardedMergedSubclassWithLoRA,
    AscendUnshardedVariableSliceWithLoRA,
    AscendVariableSliceWithLoRA,
    refresh_all_lora_classes,
    register_lora_wrappers,
)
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
        lora_utils._all_lora_classes = (sentinel,)
        refresh_all_lora_classes()
        classes = list(lora_utils._all_lora_classes)
        expected_prefix = [
            AscendLoRAValidation,
            AscendVariableSliceWithLoRA,
            AscendUnshardedVariableSliceWithLoRA,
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

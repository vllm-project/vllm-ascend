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

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import vllm.lora.utils as lora_utils
import vllm.model_executor.layers.linear as lin
from vllm.config import LoRAConfig
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.model_manager import LRUCacheLoRAModelManager
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.models import SupportsLoRA

import vllm_ascend.lora.utils as au
from vllm_ascend.lora.fused_moe import AscendFusedMoE3DWithLoRA, AscendFusedMoEWithLoRA
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU


def _base_replicated(prefix: str, in_dim: int = 8, out_dim: int = 8) -> torch.nn.Module:
    layer = object.__new__(maybe_get_oot_by_class(lin.ReplicatedLinear))
    torch.nn.Module.__init__(layer)
    layer.__dict__.update(
        input_size=in_dim,
        output_size=out_dim,
        input_size_per_partition=in_dim,
        output_partition_sizes=[out_dim],
        tp_size=1,
        tp_rank=0,
        skip_bias_add=False,
        return_bias=False,
        bias=None,
        prefix=prefix,
        quant_method=None,
    )
    layer.weight = torch.nn.Parameter(torch.zeros(out_dim, in_dim, dtype=torch.bfloat16))
    return layer


def _fake_moe_model(*, dp_size: int = 1, multimodal: bool = False) -> torch.nn.Module:
    class _FakeModel(torch.nn.Module, SupportsLoRA):
        config = None
        is_3d_moe_weight = is_non_gated_moe = False
        embedding_modules: dict[str, str] = {}
        packed_modules_mapping: dict[str, list[str]] = {}
        lora_skip_prefixes: list[str] = []

        def get_mm_mapping(self):
            return SimpleNamespace(language_model=("language_model.",), tower_model=(), connector=())

        def get_expert_mapping(self):
            return [("experts.0.w1", "experts.0.gate_proj.", 0, "w1")]

    model, pfx = _FakeModel(), "language_model.model.layers.0" if multimodal else "model.layers.0"
    l0, l0.self_attn, l0.mlp = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
    l0.self_attn.wq_a = _base_replicated(f"{pfx}.self_attn.wq_a")
    l0.mlp.shared_experts = sh = torch.nn.Module()
    sh.down_proj = _base_replicated(f"{pfx}.mlp.shared_experts.down_proj", 4, 6)
    moe = object.__new__(maybe_get_oot_by_class(MoERunner))
    torch.nn.Module.__init__(moe)
    moe.moe_config = SimpleNamespace(
        dp_size=dp_size,
        hidden_dim=4,
        num_local_experts=2,
        num_experts=2,
        intermediate_size_per_partition=4,
        experts_per_token=1,
        is_act_and_mul=True,
        is_lora_enabled=True,
        moe_parallel_config=SimpleNamespace(tp_size=1, tp_rank=0, ep_rank=0, use_ep=False),
    )
    moe.routed_experts = SimpleNamespace(quant_method=SimpleNamespace(is_monolithic=False))
    moe._shared_experts, moe.set_lora_context, l0.mlp.experts = sh, MagicMock(), moe
    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList([l0])
    if multimodal:
        model.language_model = torch.nn.Module()
        model.language_model.model = inner
    else:
        model.model = inner
    return model


def test_refresh_all_lora_classes_prepends_ascend_wrappers() -> None:
    sentinel, original = object(), lora_utils._all_lora_classes
    try:
        lora_utils._all_lora_classes = (FusedMoEWithLoRA, sentinel, FusedMoE3DWithLoRA)
        au.refresh_all_lora_classes()
        classes = list(lora_utils._all_lora_classes)
        expected = [
            au.AscendReplicatedLinearWithLoRA,
            au.AscendRowParallelLinearWithLoRA,
            au.AscendColumnParallelLinearWithLoRA,
            au.AscendMergedColumnParallelLinearWithLoRA,
            au.AscendMergedQKVParallelLinearWithLoRA,
            AscendFusedMoEWithLoRA,
            AscendFusedMoE3DWithLoRA,
        ]
        assert classes == [*expected, sentinel]
        assert AscendFusedMoEWithLoRA.__name__ == "FusedMoEWithLoRA"
        assert AscendFusedMoE3DWithLoRA.__name__ == "FusedMoE3DWithLoRA"
    finally:
        lora_utils._all_lora_classes = original


def _cpu_punica():
    punica = object.__new__(PunicaWrapperNPU)
    PunicaWrapperBase.__init__(punica, 16, 2, "cpu")
    punica._single_lora_mask = None
    return punica


def _mgr(model, cfg, punica):
    vcfg = SimpleNamespace(
        lora_config=cfg,
        is_lora_enabled=True,
        parallel_config=SimpleNamespace(enable_expert_parallel=False),
        model_config=None,
    )
    with patch("vllm.lora.model_manager.get_punica_wrapper", return_value=punica):
        return LRUCacheLoRAModelManager(model, 2, 16, 32, cfg, torch.device("cpu"), vllm_config=vcfg)


def _req(aid: int, *keys: str):
    return SimpleNamespace(loaded_model=SimpleNamespace(id=aid, loras=dict.fromkeys(keys, object())))


def _guarded_worker(manager):
    worker = SimpleNamespace(_adapter_manager=manager, _load_adapter=lambda req: req.loaded_model)
    au.install_dp_moe_lora_load_guard(worker)
    return worker


def test_dp_gt1_skips_moe_wrapping_and_rejects_expert_adapters() -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    punica = _cpu_punica()
    cfg = LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=torch.bfloat16, max_cpu_loras=2)
    original = lora_utils._all_lora_classes
    try:
        au.refresh_all_lora_classes()
        model = _fake_moe_model(dp_size=2)
        mgr = _mgr(model, cfg, punica)
        expected_mods = {"model.layers.0.self_attn.wq_a", "model.layers.0.mlp.shared_experts.down_proj"}
        assert set(mgr.modules) == expected_mods
        assert all(isinstance(mgr.modules[k], au.AscendReplicatedLinearWithLoRA) for k in expected_mods)
        model.model.layers[0].mlp.experts.set_lora_context.assert_not_called()

        dummy = mgr.create_dummy_lora(1, 4, model.embedding_modules)
        assert set(dummy.loras) == expected_mods and mgr.add_adapter(dummy) and mgr.activate_adapter(1)

        wm = _guarded_worker(mgr)
        assert wm._load_adapter(_req(1, *expected_mods)).id == 1
        for bad in (
            "model.layers.0.mlp.experts.0.gate_proj",
            "model.layers.0.mlp.experts",
            "model.layers.0.mlp.experts.base_layer",
        ):
            with pytest.raises(NotImplementedError, match="data_parallel_size > 1"):
                wm._load_adapter(_req(2, "model.layers.0.self_attn.wq_a", bad))

        mm_wm = _guarded_worker(
            SimpleNamespace(
                model=_fake_moe_model(dp_size=2, multimodal=True),
                modules={"language_model.model.layers.0.self_attn.wq_a": object()},
                _get_text_lora_names=lambda n: ["model.layers.0.mlp.experts"] if n.endswith("experts") else [],
            )
        )
        with pytest.raises(NotImplementedError, match="data_parallel_size > 1"):
            mm_wm._load_adapter(_req(5, "model.layers.0.mlp.experts.0.gate_proj"))

        def _dp1_load(req):
            return req.loaded_model

        dp1_wm = SimpleNamespace(
            _adapter_manager=SimpleNamespace(model=_fake_moe_model(dp_size=1), modules={}), _load_adapter=_dp1_load
        )
        au.install_dp_moe_lora_load_guard(dp1_wm)
        assert dp1_wm._load_adapter is _dp1_load

        with pytest.raises(ValueError, match="experts"):
            _mgr(
                _fake_moe_model(dp_size=2),
                LoRAConfig(
                    max_loras=1, max_lora_rank=8, lora_dtype=torch.bfloat16, max_cpu_loras=2, target_modules=["experts"]
                ),
                punica,
            )

        runner = object.__new__(NPUModelRunner)
        runner.lora_manager = SimpleNamespace(marker="wm")
        with (
            patch.object(GPUModelRunner, "load_lora_model", return_value="m") as sup,
            patch("vllm_ascend.lora.utils.install_dp_moe_lora_load_guard") as guard,
        ):
            assert runner.load_lora_model("m", SimpleNamespace(), torch.device("cpu")) == "m"
        sup.assert_called_once()
        guard.assert_called_once_with(runner.lora_manager)
    finally:
        lora_utils._all_lora_classes = original


def test_unsupported_wo_a_skips_wrapping_allows_wq_a_and_rejects_wo_a_adapter() -> None:
    punica = _cpu_punica()

    def _col_wo_a(prefix: str, n_local_groups: int) -> torch.nn.Module:
        layer = object.__new__(maybe_get_oot_by_class(lin.ColumnParallelLinear))
        torch.nn.Module.__init__(layer)
        layer.__dict__.update(
            input_size=8,
            output_size=8,
            output_size_per_partition=8,
            output_partition_sizes=[8],
            tp_size=1,
            tp_rank=0,
            skip_bias_add=False,
            return_bias=False,
            gather_output=False,
            bias=None,
            prefix=prefix,
            quant_method=None,
            _ascend_dsa_n_local_groups=n_local_groups,
        )
        layer.weight = torch.nn.Parameter(torch.zeros(8, 8, dtype=torch.bfloat16))
        return layer

    original = lora_utils._all_lora_classes
    try:
        au.refresh_all_lora_classes()
        for max_loras, fully_sharded in ((1, False), (2, False), (1, True)):
            model = _fake_moe_model(dp_size=1)
            model.model.layers[0].self_attn.wo_a = _col_wo_a("model.layers.0.self_attn.wo_a", n_local_groups=2)
            cfg = LoRAConfig(
                max_loras=max_loras,
                max_lora_rank=8,
                lora_dtype=torch.bfloat16,
                max_cpu_loras=2,
                fully_sharded_loras=fully_sharded,
            )
            with (
                patch("vllm_ascend.lora.utils.oproj_tp_enable", return_value=False),
                patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
                patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
            ):
                mgr = _mgr(model, cfg, punica)
                assert "model.layers.0.self_attn.wq_a" in mgr.modules
                assert "model.layers.0.self_attn.wo_a" not in mgr.modules

                wm = _guarded_worker(mgr)
                assert wm._load_adapter(_req(1, "model.layers.0.self_attn.wq_a")).id == 1
                with pytest.raises(NotImplementedError, match="wo_a"):
                    wm._load_adapter(_req(2, "model.layers.0.self_attn.wq_a", "model.layers.0.self_attn.wo_a"))
    finally:
        lora_utils._all_lora_classes = original

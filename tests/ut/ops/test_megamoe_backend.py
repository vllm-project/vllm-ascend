# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for kernel_config.moe_backend='deep_gemm_mega_moe' W8A8 validation."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest
from pydantic import ConfigDict, ValidationError
from pydantic.dataclasses import dataclass


@pytest.fixture
def selection():
    root = Path(__file__).resolve().parents[3]
    source = root / "vllm_ascend/ascend_config.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    helpers = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name
        in {"_get_requested_moe_backend", "is_optimized_deepgemm_mega_moe_requested", "is_deepgemm_mega_moe_requested"}
    ]
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendConfig")
    cls.body = [
        node
        for node in cls.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id in ("enable_fused_mc2", "megamoe_shared_expert_fusion")
    ]
    cls.decorator_list = [
        ast.Call(
            func=ast.Name(id="dataclass", ctx=ast.Load()),
            args=[],
            keywords=[
                ast.keyword(
                    arg="config",
                    value=ast.Call(
                        func=ast.Name(id="ConfigDict", ctx=ast.Load()),
                        args=[],
                        keywords=[ast.keyword(arg="extra", value=ast.Constant(value="forbid"))],
                    ),
                )
            ],
        )
    ]
    module = ast.fix_missing_locations(ast.Module(body=[*helpers, cls], type_ignores=[]))
    namespace: dict[str, Any] = {
        "ConfigDict": ConfigDict,
        "dataclass": dataclass,
        "VllmConfig": Any,
        "_INIT_VLLM_CONFIG": None,
    }
    exec(compile(module, str(source), "exec"), namespace)

    hardware = Mock()
    hardware.supports.return_value = True
    bf16 = object()
    spec = importlib.util.spec_from_file_location(
        "deepinfer_w8a8_validation_under_test", root / "vllm_ascend/ops/fused_moe/deepinfer_megamoe.py"
    )
    assert spec is not None and spec.loader is not None
    adapter: Any = importlib.util.module_from_spec(spec)
    deps = {
        "torch": SimpleNamespace(bfloat16=bf16),
        "torch_npu": MagicMock(),
        "vllm_ascend.device.hardware_profile": SimpleNamespace(
            HardwareCapability=SimpleNamespace(CANN_MEGAMOE_MXFP=object()),
            get_current_hardware_profile=lambda: hardware,
        ),
        "vllm_ascend.distributed.parallel_state": MagicMock(),
        "vllm_ascend.third_party.deepgemm": SimpleNamespace(load_deepgemm_for_megamoe=MagicMock()),
    }
    with patch.dict("sys.modules", deps):
        spec.loader.exec_module(adapter)

    vc = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        model_config=SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(),
            dtype=bf16,
            enable_sleep_mode=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            enable_expert_parallel=True,
            enable_eplb=False,
            expert_placement_strategy="linear",
        ),
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer", kv_connector="MooncakeConnectorV2"),
        lora_config=None,
    )
    yield namespace["is_deepgemm_mega_moe_requested"], namespace["AscendConfig"](), adapter, vc, hardware


@pytest.mark.parametrize(
    ("moe_backend", "expected"),
    [
        ("deep_gemm_mega_moe", True),
        ("auto", False),
        (None, False),
    ],
)
def test_kernel_config_moe_backend_predicate(selection, moe_backend, expected):
    is_requested, _, _, vc, _ = selection
    vc.kernel_config.moe_backend = moe_backend
    assert is_requested(vc) is expected


def test_megamoe_backend_is_rejected_in_additional_config(selection):
    _, config, _, _, _ = selection
    with pytest.raises(ValidationError):
        type(config)(megamoe_backend="deepinfer")


@pytest.mark.parametrize(
    "architecture", ["GlmMoeDsaForCausalLM", "Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"]
)
def test_supported_glm_architectures_pass(selection, architecture):
    _, _, adapter, vc, _ = selection
    vc.model_config.architectures = [architecture]
    adapter.validate_w8a8_config(vc)


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "glm5_next", "glm5_next_text"])
def test_supported_glm_hf_model_types_pass(selection, model_type):
    _, _, adapter, vc, _ = selection
    vc.model_config.architectures = []
    vc.model_config.hf_text_config.model_type = model_type
    adapter.validate_w8a8_config(vc)


@pytest.mark.parametrize("architecture", ["Glm4MoeForCausalLM", "DeepseekV3ForCausalLM", "UnknownForCausalLM"])
def test_unqualified_architectures_are_defensively_rejected(selection, architecture):
    _, _, adapter, vc, _ = selection
    vc.model_config.architectures = [architecture]
    with pytest.raises(ValueError, match="GLM-5.2/5.3 and GLM-5.3-Flash"):
        adapter.validate_w8a8_config(vc)


def test_valid_w8a8_prefill_and_standalone_configs_pass(selection):
    _, _, adapter, vc, _ = selection
    adapter.validate_w8a8_config(vc)
    vc.kv_transfer_config = None
    adapter.validate_w8a8_config(vc)


@pytest.mark.parametrize(
    ("section", "field", "value", "match"),
    [
        ("model_config", "dtype", "float16", "BF16"),
        ("model_config", "enable_sleep_mode", True, "sleep mode"),
        ("parallel_config", "tensor_parallel_size", 2, "tensor_parallel_size=1"),
        ("parallel_config", "enable_expert_parallel", False, "enable_expert_parallel=True"),
        ("parallel_config", "enable_eplb", True, "without EPLB"),
        ("parallel_config", "expert_placement_strategy", "round_robin", "linear expert placement"),
        ("kv_transfer_config", "kv_role", "kv_consumer", "prefill or standalone"),
        ("kv_transfer_config", "kv_connector", "DecodeBenchConnector", "prefill or standalone"),
        ("root", "lora_config", object(), "MoE LoRA"),
    ],
)
def test_unsupported_w8a8_configs_fail_fast(selection, section, field, value, match):
    _, _, adapter, vc, _ = selection
    target = vc if section == "root" else getattr(vc, section)
    setattr(target, field, value)
    with pytest.raises(ValueError, match=match):
        adapter.validate_w8a8_config(vc)


def test_unsupported_hardware_fails_fast(selection):
    _, _, adapter, vc, hardware = selection
    hardware.supports.return_value = False
    with pytest.raises(ValueError, match="Ascend 950 MXFP"):
        adapter.validate_w8a8_config(vc)

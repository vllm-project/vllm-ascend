# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check FP4 clipped-SiLU dispatch without importing device libraries."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/quantization/methods/w4a4/w4a4_mxfp4.py"


def load_methods():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name.endswith("DynamicFusedMoEMethod"))
    names = {"_apply_clamped_silu_quant", "apply_gmm1_act_quant", "__init__"}
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    config = SimpleNamespace(
        quant_config=SimpleNamespace(quant_description={"group_size": 32}),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="hy_v4_flash")),
    )
    namespace = {
        "torch_npu": SimpleNamespace(npu_swiglu_mx_quant=Mock(return_value=("packed-fp4", "scale"))),
        "MoEActivation": SimpleNamespace(SILU="silu"),
        "MAX_SWIGLU_MX_QUANT_GROUPS": 256,
        "cumsum_group_list": Mock(return_value="token-counts"),
        "maybe_normalize_mxfp_scale_layout": Mock(return_value="normalized-scale"),
        "require_mx_weight_format": Mock(),
        "WeightFormat": SimpleNamespace(MXFP4="fp4"),
        "get_current_vllm_config": lambda: config,
    }
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *methods],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace, config


@pytest.mark.parametrize(
    "enabled,group_size,model_type,expected",
    [
        (True, 32, "hy_v4_flash", True),
        (False, 32, "hy_v4_flash", False),
        (True, 64, "hy_v4_flash", False),
        (True, 32, "other", False),
    ],
)
def test_clamp_capability_is_scoped(monkeypatch, enabled, group_size, model_type, expected):
    ns, config = load_methods()
    config.quant_config.quant_description["group_size"] = group_size
    config.model_config.hf_text_config.model_type = model_type
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.models.hy_v4_flash.config", SimpleNamespace(uses_prefill_ops=lambda _: enabled)
    )
    method = SimpleNamespace()
    ns["__init__"](method)
    assert method.fused_clamped_silu is expected


@pytest.mark.parametrize("group_type", [0, 1])
def test_clipped_path_preserves_fp4_and_limit(group_type):
    ns, _ = load_methods()
    method = SimpleNamespace(
        fused_clamped_silu=True, act_quant_type="fp4-e2m1", apply_gmm1=Mock(return_value="gate-up")
    )
    method._apply_clamped_silu_quant = lambda inp, x: ns["_apply_clamped_silu_quant"](method, inp, x)
    inp = SimpleNamespace(
        activation="silu", swiglu_limit=10.0, group_list_type=group_type, group_list=SimpleNamespace(shape=(64,))
    )
    assert ns["apply_gmm1_act_quant"](method, inp) == ("packed-fp4", "normalized-scale")
    method.apply_gmm1.assert_called_once_with(inp)
    ns["torch_npu"].npu_swiglu_mx_quant.assert_called_once_with(
        "gate-up",
        group_index="token-counts",
        group_mode=0,
        activate_left=True,
        dst_type="fp4-e2m1",
        scale_alg=0,
        swiglu_mode=2,
        clamp_limit=10.0,
        glu_alpha=1.0,
        glu_bias=0.0,
    )
    ns["cumsum_group_list"].assert_called_once_with(inp.group_list, group_type, 1)


@pytest.mark.parametrize("group_type,groups", [(2, 64), (0, 257)])
def test_unsupported_group_layout_keeps_clamped_fallback(monkeypatch, group_type, groups):
    ns, _ = load_methods()
    activation = Mock(return_value="clamped-activation")
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.fused_moe.moe_mlp", SimpleNamespace(_unified_apply_activation=activation)
    )
    method = SimpleNamespace(apply_act_quant=Mock(return_value=("fp4", "scale")))
    inp = SimpleNamespace(group_list_type=group_type, group_list=SimpleNamespace(shape=(groups,)))
    assert ns["_apply_clamped_silu_quant"](method, inp, "gate-up") == ("fp4", "scale")
    activation.assert_called_once_with(inp, "gate-up", method)
    method.apply_act_quant.assert_called_once_with(inp, "clamped-activation")
    ns["torch_npu"].npu_swiglu_mx_quant.assert_not_called()

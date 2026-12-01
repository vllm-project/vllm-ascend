# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for GDN model registration and shared warmup/runtime launches."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry
from vllm_ascend.ops.triton.fla import fused_gdn_prepare as ops


def layer(tp=2, maximum=4096, dtype=torch.bfloat16, ba_dtype=None):
    config = make_mock_vllm_config(dtype=dtype, max_num_batched_tokens=maximum)
    return SimpleNamespace(
        vllm_config=config,
        key_dim=2048,
        value_dim=4096,
        num_v_heads=32,
        head_v_dim=128,
        tp_size=tp,
        gqa_interleaved_layout=False,
        in_proj_ba=SimpleNamespace(params_dtype=ba_dtype or dtype),
        out_proj=SimpleNamespace(),
    )


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_keys_cover_runtime_thresholds_without_duplicate_tiles(tp, dtype):
    model = layer(tp=tp, maximum=32768, dtype=dtype, ba_dtype=torch.float32)
    owner = ops.GdnPrepareKernel()
    keys = owner.get_warmup_keys(model)
    warmed = {ops._prepare_config(k.tokens, k.width, k.heads * k.dim, k.dtype) for k in keys}
    assert len(keys) == len(warmed)
    assert all(k.ba_dtype == torch.float32 for k in keys)
    for tokens in (1, 15, 16, 17, 1023, 1024, 1025, 8191, 8192, 8193, 32768):
        assert ops._prepare_config(tokens, 8192 // tp, 4096 // tp, dtype) in warmed


def test_scheduler_capture_and_pcp_bounds_limit_keys():
    owner = ops.GdnPrepareKernel()
    model = layer(tp=4, maximum=15)
    assert [k.tokens for k in owner.get_warmup_keys(model)] == [1]
    model.vllm_config.compilation_config.cudagraph_capture_sizes = [16, 4096]
    assert [k.tokens for k in owner.get_warmup_keys(model)] == [1, 16]
    model.out_proj.pcp_group = SimpleNamespace(world_size=2)
    assert [k.tokens for k in owner.get_warmup_keys(model)] == [1, 16, 8192]


@pytest.mark.parametrize("case", ["separate", "interleaved", "replicated", "heads", "dtype"])
def test_unsupported_model_paths_have_no_keys(case):
    model = layer()
    if case == "separate":
        model.in_proj_qkv = object()
    elif case == "interleaved":
        model.gqa_interleaved_layout = True
    elif case == "replicated":
        model.disable_tp_for_ba_proj = True
    elif case == "heads":
        model.num_v_heads = 4096
    else:
        model.vllm_config.model_config.dtype = torch.int8
    assert ops.GdnPrepareKernel().get_warmup_keys(model) == []


def test_model_initializer_registers_only_in_active_window():
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/worker/patch_qwen3_5.py"
    nodes = [
        n
        for n in ast.walk(ast.parse(source.read_text()))
        if isinstance(n, ast.FunctionDef) and n.name == "_gdn_init_with_packed_weight"
    ]
    node = next(
        n for n in nodes if any(isinstance(x, ast.Name) and x.id == "initialize_gdn_checkpoints" for x in ast.walk(n))
    )
    node.decorator_list = []
    scope = {
        name: Mock()
        for name in (
            "_GDN_ORIGINAL_INIT",
            "initialize_packed_conv_weight",
            "initialize_gdn_checkpoints",
            "_uses_gdn_recoverssm",
        )
    }
    scope["register_gdn_prepare_warmup"] = ops.register_gdn_prepare_warmup
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), scope)
    model = layer()
    owner = ops.GdnPrepareKernel()
    registry = make_registry(model.vllm_config)
    with patch.object(ops, "_GDN_PREPARE_KERNEL", owner), patch.object(owner, "get_warmup_keys") as expand:
        scope["_gdn_init_with_packed_weight"](model)
        assert len(registry) == 0
        with registry.activate():
            scope["_gdn_init_with_packed_weight"](model)
            scope["_gdn_init_with_packed_weight"](model)
        assert len(registry) == 1
        assert len(registry._registrations[owner]) == 1
        expand.assert_not_called()


@pytest.mark.parametrize("tp", [2, 8])
def test_compile_metadata_matches_runtime_launches(tp):
    owner = ops.GdnPrepareKernel()
    kernel = Mock()
    kernel.arg_names = list(ops.fused_gdn_prepare_kernel.arg_names)
    kernel.__getitem__ = Mock(return_value=Mock())
    owner.kernel = kernel
    keys = owner.get_warmup_keys(layer(tp=tp, maximum=32768))
    with patch.object(torch, "empty", side_effect=AssertionError("warmup must not allocate payloads")):
        for key in keys:
            inputs = owner.warmup_inputs(key)
            assert isinstance(inputs["mixed_qkvz"], TritonWarmupTensor)
            owner.compile(key)
    kernel.__getitem__.assert_not_called()
    assert kernel.warmup.call_count == len(keys)
    compile_fields = (
        "QKVZ_ROW_STRIDE",
        "BA_ROW_STRIDE",
        "QKV_WIDTH",
        "BA_WIDTH",
        "CORE_WIDTH",
        "BLOCK_ROWS",
        "BLOCK_COLS",
        "BLOCK_CORE",
        "BLOCK_HEADS",
    )

    def bound(call):
        return dict(zip(kernel.arg_names, call.args)) | call.kwargs

    warmed = {tuple(bound(c)[n] for n in compile_fields) for c in kernel.warmup.call_args_list}
    for tokens in (1, 4, 16, 17, 1024, 8192, 8193):
        inputs = owner.warmup_inputs(keys[0])
        inputs["num_tokens"] = tokens
        owner(**inputs)
        launch = bound(kernel.__getitem__.return_value.call_args)
        assert tuple(launch[n] for n in compile_fields) in warmed
        assert launch["num_tokens"] == tokens

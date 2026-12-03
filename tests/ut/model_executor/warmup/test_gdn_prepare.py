# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for GDN model registration and shared warmup/runtime launches."""

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.model_executor.layers.mamba import mamba_mixer2
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry
from vllm_ascend.attention import gdn
from vllm_ascend.ops import head_parallel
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


def descriptor(tp=2, maximum=4096, dtype=torch.bfloat16, ba_dtype=None):
    return ops.GdnPrepareWarmupDescriptor(
        width=8192 // tp,
        heads=32 // tp,
        dim=128,
        dtype=dtype,
        ba_dtype=ba_dtype or dtype,
        max_tokens=maximum,
    )


def model_warmup_scope():
    source = Path(__file__).resolve().parents[4] / "vllm_ascend/patch/worker/patch_qwen3_5.py"
    nodes = [n for n in ast.walk(ast.parse(source.read_text())) if isinstance(n, ast.FunctionDef)]
    gdn_source = source.parents[2] / "attention/gdn.py"
    descriptor_node = next(
        n
        for n in ast.parse(gdn_source.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "gdn_prepare_warmup_descriptor"
    )
    initializer_node = next(
        n
        for n in nodes
        if n.name == "_gdn_init_with_packed_weight"
        and any(isinstance(x, ast.Name) and x.id == "initialize_gdn_checkpoints" for x in ast.walk(n))
    )
    initializer_node.decorator_list = []
    scope: dict[str, Any] = {
        name: Mock()
        for name in (
            "_GDN_ORIGINAL_INIT",
            "initialize_packed_conv_weight",
            "initialize_gdn_checkpoints",
            "_uses_gdn_recoverssm",
        )
    }
    scope["GdnPrepareWarmupDescriptor"] = ops.GdnPrepareWarmupDescriptor
    scope["register_gdn_prepare_warmup"] = ops.register_gdn_prepare_warmup
    exec(compile(ast.Module(body=[descriptor_node, initializer_node], type_ignores=[]), str(source), "exec"), scope)
    return scope


@pytest.mark.parametrize("tp", [1, 2, 8])
def test_model_descriptor_carries_tp_local_projection_metadata(tp):
    model = layer(tp=tp, dtype=torch.float16, ba_dtype=torch.float32)
    describe = model_warmup_scope()["gdn_prepare_warmup_descriptor"]
    assert describe(model) == descriptor(tp=tp, dtype=torch.float16, ba_dtype=torch.float32)


@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_keys_cover_runtime_thresholds_without_duplicate_tiles(tp, dtype):
    owner = ops.GdnPrepareKernel()
    keys = owner.get_warmup_keys(descriptor(tp=tp, maximum=32768, dtype=dtype, ba_dtype=torch.float32))
    warmed = {ops._prepare_config(k.tokens, k.width, k.heads * k.dim, k.dtype) for k in keys}
    assert len(keys) == len(warmed)
    assert all(k.ba_dtype == torch.float32 for k in keys)
    for tokens in (1, 15, 16, 17, 1023, 1024, 1025, 8191, 8192, 8193, 32768):
        assert ops._prepare_config(tokens, 8192 // tp, 4096 // tp, dtype) in warmed


def test_scheduler_capture_and_pcp_bounds_limit_keys():
    owner = ops.GdnPrepareKernel()
    model = layer(tp=4, maximum=15)
    describe = model_warmup_scope()["gdn_prepare_warmup_descriptor"]
    assert [k.tokens for k in owner.get_warmup_keys(describe(model))] == [1]
    model.vllm_config.compilation_config.cudagraph_capture_sizes = [16, 4096]
    assert [k.tokens for k in owner.get_warmup_keys(describe(model))] == [1, 16]
    model.out_proj.pcp_group = SimpleNamespace(world_size=2)
    assert [k.tokens for k in owner.get_warmup_keys(describe(model))] == [1, 16, 8192]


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
    descriptor = model_warmup_scope()["gdn_prepare_warmup_descriptor"](model)
    if case in ("separate", "interleaved", "replicated"):
        assert descriptor is None
    else:
        assert descriptor is not None
        assert ops.GdnPrepareKernel().get_warmup_keys(descriptor) == []


def test_model_initializer_registers_only_in_active_window():
    scope = model_warmup_scope()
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
@pytest.mark.parametrize("plain_kernel", [False, True])
def test_compile_metadata_matches_runtime_launches(tp, plain_kernel, monkeypatch):
    if plain_kernel:
        source_kernel = ops.fused_gdn_prepare_kernel
        monkeypatch.setattr(ops, "fused_gdn_prepare_kernel", getattr(source_kernel, "fn", source_kernel))
    owner = ops.GdnPrepareKernel()
    keys = owner.get_warmup_keys(descriptor(tp=tp, maximum=32768))
    assert_compile_metadata_matches_runtime_launches(owner, keys)


def assert_compile_metadata_matches_runtime_launches(owner, keys, tokens_to_check=(1, 4, 16, 17, 1024, 8192, 8193)):
    kernel = Mock()
    # CPU-only environments can leave @triton.jit as a plain Python function.
    source_kernel = ops.fused_gdn_prepare_kernel
    kernel.arg_names = list(inspect.signature(getattr(source_kernel, "fn", source_kernel)).parameters)
    kernel.__getitem__ = Mock(return_value=Mock())
    owner.kernel = kernel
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
    for tokens in tokens_to_check:
        inputs = owner.warmup_inputs(keys[0])
        inputs["num_tokens"] = tokens
        owner(**inputs)
        launch = bound(kernel.__getitem__.return_value.call_args)
        assert tuple(launch[n] for n in compile_fields) in warmed
        assert launch["num_tokens"] == tokens


@pytest.mark.parametrize("tp,pcp,model_type", [(1, 2, "qwen4_exp"), (2, 4, "qwen4_exp_text")])
def test_qwen4_pcp_registers_final_layout_and_matches_runtime_launches(tp, pcp, model_type, monkeypatch):
    model = layer(tp=tp, maximum=4096)
    model.vllm_config.model_config.hf_text_config.model_type = model_type
    parallel = model.vllm_config.parallel_config
    parallel.tensor_parallel_size = tp
    parallel.prefill_context_parallel_size = pcp
    # Capture sizes, followed by PCP gathering, make the four-row tile reachable.
    model.vllm_config.compilation_config.cudagraph_capture_sizes = [8192]
    model.prefix = "model.layers.0.linear_attn"
    model.hidden_size = 128
    model.conv_kernel_size = 4
    model.quant_config = None
    model.dt_bias = torch.zeros(32)
    model.A_log = torch.zeros(32)
    model.out_proj.reduce_results = True
    scope = model_warmup_scope()
    owner = ops.GdnPrepareKernel()
    registry = make_registry(model.vllm_config)

    def projection(*args, **kwargs):
        return SimpleNamespace(
            weight=SimpleNamespace(data=torch.empty(1, 1)),
            params_dtype=torch.bfloat16,
            pcp_group=SimpleNamespace(world_size=pcp),
        )

    monkeypatch.setattr(head_parallel, "get_head_parallel_size", lambda _: tp * pcp)
    monkeypatch.setattr(head_parallel, "get_head_parallel_rank", lambda: 0)
    for name in ("HeadParallelColumnLinear", "HeadParallelMergedColumnLinear", "HeadParallelRowLinear"):
        monkeypatch.setattr(head_parallel, name, projection)
    monkeypatch.setattr(mamba_mixer2, "mamba_v2_sharded_weight_loader", lambda *args: Mock())
    monkeypatch.setattr(gdn, "initialize_packed_conv_weight", Mock())
    monkeypatch.setattr(ops, "_GDN_PREPARE_KERNEL", owner)
    with registry.activate():
        scope["_gdn_init_with_packed_weight"](model)
        assert len(registry) == 0  # The base constructor has not sharded the heads.
        gdn.shard_gdn_heads_over_pcp(model, parallel)
    assert len(registry) == 1
    final_descriptor = gdn.gdn_prepare_warmup_descriptor(model)
    assert final_descriptor == descriptor(tp=tp * pcp, maximum=8192 * pcp)
    assert registry._registrations[owner] == [((final_descriptor,), {})]
    registered_descriptor = registry._registrations[owner][0][0][0]
    keys = owner.get_warmup_keys(registered_descriptor)
    assert {key.width for key in keys} == {8192 // (tp * pcp)}
    assert {key.heads for key in keys} == {32 // (tp * pcp)}
    gathered_counts = (pcp, 4 * pcp, 16 * pcp, 1024 * pcp, 8192, 8193, 8192 * pcp)
    assert_compile_metadata_matches_runtime_launches(owner, keys, gathered_counts)

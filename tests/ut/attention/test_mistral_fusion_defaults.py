# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise production fusion selection without loading NPU dependencies."""

import ast
import sys
from enum import Enum
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]


class GraphMode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


def load_method(relative, class_name, method_name, scope):
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    exec(compile(module, str(ROOT / relative), "exec"), scope)
    return scope[method_name]


@pytest.mark.parametrize(
    "mode,prefills,decode_tokens,use_rope,query_eligible,key_eligible",
    [
        (GraphMode.FULL, 0, 1, True, True, True),
        (GraphMode.NONE, 0, 1, True, True, False),
        (GraphMode.PIECEWISE, 0, 1, True, True, False),
        (GraphMode.FULL, 1, 1, True, False, False),
        (GraphMode.FULL, 1, 0, True, False, False),
        (GraphMode.FULL, 0, 0, True, False, False),
        (GraphMode.FULL, 0, 1, False, False, False),
        (GraphMode.FULL, 0, 1, None, False, False),
    ],
)
def test_query_and_key_workload_eligibility(mode, prefills, decode_tokens, use_rope, query_eligible, key_eligible):
    decide = load_method(
        "vllm_ascend/attention/sfa_v1.py",
        "AscendSFAImpl",
        "_use_mistral_decode_fusion",
        {
            "get_forward_context": lambda: SimpleNamespace(cudagraph_runtime_mode=mode),
            "CUDAGraphMode": GraphMode,
        },
    )
    impl = SimpleNamespace()
    if use_rope is not None:
        impl.mistral_use_rope = use_rope
    metadata = SimpleNamespace(num_prefills=prefills, num_decode_tokens=decode_tokens)
    assert decide(impl, metadata) is query_eligible
    assert decide(impl, metadata, graph_only=True) is key_eligible

    # Execute the real K caller as well: the policy must reach its dispatch.
    fused = Mock(return_value=("key", "content"))
    caller = load_method(
        "vllm_ascend/attention/sfa_v1.py",
        "AscendSFAImpl",
        "_exec_kv_local",
        {"torch": torch, "M": object, "custom_kv_rmsnorm_rope": fused},
    )
    impl._use_mistral_decode_fusion = MethodType(decide, impl)
    impl.qk_rope_head_dim = 64
    impl.kv_lora_rank = 512
    impl.num_kv_heads = 1
    impl.enable_sparse_sfa_c8 = True
    impl.enable_sparse_sfa_turboquant = False
    impl.kv_a_layernorm = SimpleNamespace(weight=torch.ones(512), variance_epsilon=1e-5)
    impl.c8_cache_dtype = torch.float8_e4m3fn
    impl.sfa_qsfa_tile_size = 128
    impl.use_rope = bool(use_rope)
    assert caller(impl, torch.zeros(1, 576), None, None, (), torch.zeros(1), metadata) == ("key", "content")
    assert fused.call_args.kwargs["try_fused_k_rope"] is key_eligible


@pytest.mark.parametrize(
    "dcp,pcp,sparse,cache_dtype,rope_dim,ssmax_kind,expected",
    [
        (1, False, True, torch.float8_e4m3fn, 64, "plain", True),
        (2, False, True, torch.float8_e4m3fn, 64, "plain", False),
        (1, True, True, torch.float8_e4m3fn, 64, "plain", False),
        (1, False, False, torch.float8_e4m3fn, 64, "plain", False),
        (1, False, True, torch.bfloat16, 64, "plain", False),
        (1, False, True, torch.float8_e4m3fn, 32, "plain", False),
        (1, False, True, torch.float8_e4m3fn, 64, "none", False),
        (1, False, True, torch.float8_e4m3fn, 64, "fused", False),
    ],
)
def test_indexer_default_preserves_existing_eligibility(dcp, pcp, sparse, cache_dtype, rope_dim, ssmax_kind, expected):
    class Backend:
        def __init__(self, _indexer, dimension):
            self.enable_sparse_li_c8 = sparse
            self.c8_k_cache_dtype = cache_dtype
            self.qk_rope_head_dim = dimension
            self.use_pcp = pcp

    relative = "vllm_ascend/models/mistral_large4.py"
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    cls = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "AscendMistralIndexerBackend"
    )
    cls.bases = [ast.Name(id="Backend", ctx=ast.Load())]
    cls.body = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__"]
    cls.decorator_list = []
    scope = {
        "Backend": Backend,
        "AscendMistralIndexer": object,
        "torch": torch,
        "get_current_vllm_config": lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=dcp)
        ),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), relative, "exec"), scope)
    ssmax = None if ssmax_kind == "none" else SimpleNamespace(fused=ssmax_kind == "fused")
    backend = scope["AscendMistralIndexerBackend"](
        SimpleNamespace(q_input_norm=None, ssmax=ssmax, indexer_use_rope=True), rope_dim
    )
    assert backend._enable_indexer_query_fusion is expected


def test_indexer_falls_back_when_device_declines_fusion():
    fused = Mock(return_value=None)
    relative = "vllm_ascend/models/mistral_large4.py"
    project = load_method(
        relative,
        "AscendMistralIndexerBackend",
        "_project_query_and_weights",
        {"torch": torch, "DeviceOperator": SimpleNamespace(try_mistral_indexer_query=fused)},
    )
    query = torch.zeros(3, 32, 128)
    weights = torch.zeros(3, 32)
    logs = torch.arange(3, dtype=torch.float32)
    scaled = query + 1
    rotated = scaled + 1
    backend = SimpleNamespace(
        _enable_indexer_query_fusion=True,
        ssmax=Mock(return_value=scaled),
        log_positions=logs,
        _step_log_positions=Mock(return_value=logs),
        q_input_norm=lambda x: x,
        wq_b=lambda x: (query.flatten(1), None),
        n_head=32,
        head_dim=128,
        apply_indexer_rope=Mock(return_value=rotated),
    )
    scale = load_method(relative, "AscendMistralIndexerBackend", "_scale_indexer_query", {"torch": torch})
    backend._scale_indexer_query = MethodType(scale, backend)

    actual, actual_weights = project(backend, query, query, query, query, weights)

    fused.assert_called_once()
    backend.ssmax.assert_called_once()
    assert backend.ssmax.call_args.args[1] is logs
    backend.apply_indexer_rope.assert_called_once_with(scaled, query, query)
    assert actual is rotated
    assert actual_weights is weights


@pytest.mark.parametrize(
    "adaptor_name,has_triton,expected",
    [
        ("BaseDeviceAdaptor", True, False),
        ("Ascend310PDeviceAdaptor", True, False),
        ("A5DeviceAdaptor", False, False),
        ("A5DeviceAdaptor", True, True),
    ],
)
def test_mistral_device_operator_dispatch(monkeypatch, adaptor_name, has_triton, expected):
    wrappers = {
        "try_mistral_mla_query": ("mla_q", "try_ssmax_split_rope", 6),
        "try_mistral_mla_key_rope": ("mla_k_rope", "try_slice_k_rope", 3),
        "try_mistral_indexer_query": ("indexer_q", "try_fused_indexer_query", 7),
    }
    path = ROOT / "vllm_ascend/device/device_op.py"
    adaptors: list[ast.stmt] = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef) and node.name in (
            "BaseDeviceAdaptor",
            "A5DeviceAdaptor",
            "Ascend310PDeviceAdaptor",
        ):
            node.body = [
                member for member in node.body if isinstance(member, ast.FunctionDef) and member.name in wrappers
            ] or [ast.Pass()]
            adaptors.append(node)
    scope = {"torch": torch, "HAS_TRITON": has_triton}
    exec(compile(ast.fix_missing_locations(ast.Module(body=adaptors, type_ignores=[])), str(path), "exec"), scope)
    adaptor = scope[adaptor_name]

    for method, (module, wrapper, arg_count) in wrappers.items():
        fused = object()
        kernel = Mock(side_effect=[fused, None])
        monkeypatch.setitem(
            sys.modules, f"vllm_ascend.ops.triton.mistral.{module}", SimpleNamespace(**{wrapper: kernel})
        )
        args = tuple(object() for _ in range(arg_count))
        execute = getattr(adaptor, method)
        if expected:
            assert execute(*args) is fused
            kernel.assert_called_once_with(*args)
            assert execute(*args) is None
        else:
            assert execute(*args) is None
            kernel.assert_not_called()

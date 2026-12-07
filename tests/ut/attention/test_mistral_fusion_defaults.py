# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise production fusion selection without loading NPU dependencies."""

from __future__ import annotations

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
    "mode,query_available,key_available,prefills,decode_tokens,use_rope,query_fused,key_fused",
    [
        (GraphMode.FULL, True, True, 0, 1, True, True, True),
        (GraphMode.NONE, True, True, 0, 1, True, True, False),
        (GraphMode.PIECEWISE, True, True, 0, 1, True, True, False),
        (GraphMode.FULL, False, False, 0, 1, True, False, False),
        (GraphMode.FULL, True, False, 0, 1, True, True, False),
        (GraphMode.FULL, False, True, 0, 1, True, False, True),
        (GraphMode.FULL, True, True, 1, 1, True, False, False),
        (GraphMode.FULL, True, True, 1, 0, True, False, False),
        (GraphMode.FULL, True, True, 0, 0, True, False, False),
        (GraphMode.FULL, True, True, 0, 1, False, False, False),
        (GraphMode.FULL, True, True, 0, 1, None, False, False),
    ],
)
def test_query_and_key_preserve_native_fallbacks(
    mode, query_available, key_available, prefills, decode_tokens, use_rope, query_fused, key_fused
):
    decide = load_method(
        "vllm_ascend/attention/sfa_v1.py",
        "AscendSFAImpl",
        "_select_mistral_decode_fusion",
        {
            "get_forward_context": lambda: SimpleNamespace(cudagraph_runtime_mode=mode),
            "CUDAGraphMode": GraphMode,
        },
    )
    query_op = Mock()
    key_op = Mock()
    impl = SimpleNamespace(mistral_mla_key_rope_op=key_op if key_available else None)
    if use_rope is not None:
        impl.mistral_use_rope = use_rope
    metadata = SimpleNamespace(num_prefills=prefills, num_decode_tokens=decode_tokens)
    assert decide(impl, query_op if query_available else None, metadata) is (query_op if query_fused else None)
    assert decide(impl, impl.mistral_mla_key_rope_op, metadata, graph_only=True) is (key_op if key_fused else None)

    # Execute the real K caller as well: the policy must reach its dispatch.
    fused = Mock(return_value=("key", "content"))
    caller = load_method(
        "vllm_ascend/attention/sfa_v1.py",
        "AscendSFAImpl",
        "_exec_kv_local",
        {"torch": torch, "M": object, "custom_kv_rmsnorm_rope": fused},
    )
    impl._select_mistral_decode_fusion = MethodType(decide, impl)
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
    assert fused.call_args.kwargs["fused_k_rope_op"] is (key_op if key_fused else None)


@pytest.mark.parametrize(
    "op_available,dcp,pcp,sparse,cache_dtype,rope_dim,ssmax_kind,expected",
    [
        (True, 1, False, True, torch.float8_e4m3fn, 64, "plain", True),
        (False, 1, False, True, torch.float8_e4m3fn, 64, "plain", False),
        (True, 2, False, True, torch.float8_e4m3fn, 64, "plain", False),
        (True, 1, True, True, torch.float8_e4m3fn, 64, "plain", False),
        (True, 1, False, False, torch.float8_e4m3fn, 64, "plain", False),
        (True, 1, False, True, torch.bfloat16, 64, "plain", False),
        (True, 1, False, True, torch.float8_e4m3fn, 32, "plain", False),
        (True, 1, False, True, torch.float8_e4m3fn, 64, "none", False),
        (True, 1, False, True, torch.float8_e4m3fn, 64, "fused", False),
    ],
)
def test_indexer_default_preserves_existing_eligibility(
    op_available, dcp, pcp, sparse, cache_dtype, rope_dim, ssmax_kind, expected
):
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
    kernel = Mock()
    scope = {
        "Backend": Backend,
        "AscendMistralIndexer": object,
        "torch": torch,
        "DeviceOperator": SimpleNamespace(get_mistral_indexer_query_op=lambda: kernel if op_available else None),
        "get_current_vllm_config": lambda: SimpleNamespace(
            parallel_config=SimpleNamespace(decode_context_parallel_size=dcp)
        ),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), relative, "exec"), scope)
    ssmax = None if ssmax_kind == "none" else SimpleNamespace(fused=ssmax_kind == "fused")
    backend = scope["AscendMistralIndexerBackend"](
        SimpleNamespace(q_input_norm=None, ssmax=ssmax, indexer_use_rope=True), rope_dim
    )
    assert backend._fused_query_op is (kernel if expected else None)


@pytest.mark.parametrize("op_available, accepts_input", [(False, False), (True, False), (True, True)])
def test_indexer_query_preserves_fallback_paths(op_available, accepts_input):
    project = load_method(
        "vllm_ascend/models/mistral_large4.py", "AscendMistralIndexerBackend", "_project_query_and_weights", {}
    )
    projected_query = torch.zeros((1, 32, 128))
    fused_outputs = (object(), object())
    kernel = Mock(return_value=fused_outputs if accepts_input else None)
    backend = SimpleNamespace(
        _fused_query_op=kernel if op_available else None,
        ssmax=SimpleNamespace(s=object(), b=object()),
        log_positions=object(),
        n_head=32,
        head_dim=128,
        project_query=Mock(return_value=object()),
        q_input_norm=Mock(),
        wq_b=Mock(return_value=(projected_query,)),
        _step_log_positions=Mock(return_value=object()),
        _scale_indexer_query=Mock(),
        apply_indexer_rope=Mock(return_value=object()),
    )
    q_c, hidden_states, cos, sin, weights = (object() for _ in range(5))
    actual = project(backend, q_c, hidden_states, cos, sin, weights)

    if not op_available:
        backend.project_query.assert_called_once_with(q_c, hidden_states, cos, sin)
        backend.wq_b.assert_not_called()
        kernel.assert_not_called()
        assert actual == (backend.project_query.return_value, weights)
        return

    assert actual == (fused_outputs if accepts_input else (backend.apply_indexer_rope.return_value, weights))
    backend.project_query.assert_not_called()
    backend.wq_b.assert_called_once()
    kernel.assert_called_once()
    assert backend.apply_indexer_rope.called is not accepts_input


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
        "get_mistral_mla_query_op": ("mla_q", "try_ssmax_split_rope"),
        "get_mistral_mla_key_rope_op": ("mla_k_rope", "try_slice_k_rope"),
        "get_mistral_indexer_query_op": ("indexer_q", "try_fused_indexer_query"),
    }
    path = ROOT / "vllm_ascend/device/device_op.py"
    adaptors = []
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
    for method, (module, wrapper) in wrappers.items():
        kernel = Mock()
        monkeypatch.setitem(
            sys.modules, f"vllm_ascend.ops.triton.mistral.{module}", SimpleNamespace(**{wrapper: kernel})
        )
        assert getattr(adaptor, method)() is (kernel if expected else None)
        kernel.assert_not_called()

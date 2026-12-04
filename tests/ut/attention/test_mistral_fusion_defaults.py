# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise production fusion selection without importing device operators."""

import ast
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
    "mode,hardware,has_triton,prefills,decode_tokens,use_rope,query_fused,key_fused",
    [
        (GraphMode.FULL, "A5", True, 0, 1, True, True, True),
        (GraphMode.NONE, "A5", True, 0, 1, True, True, False),
        (GraphMode.PIECEWISE, "A5", True, 0, 1, True, True, False),
        (GraphMode.FULL, "A3", True, 0, 1, True, False, False),
        (GraphMode.FULL, "A2", True, 0, 1, True, False, False),
        (GraphMode.FULL, "A5", False, 0, 1, True, False, False),
        (GraphMode.FULL, "A5", True, 1, 1, True, False, False),
        (GraphMode.FULL, "A5", True, 1, 0, True, False, False),
        (GraphMode.FULL, "A5", True, 0, 0, True, False, False),
        (GraphMode.FULL, "A5", True, 0, 1, False, False, False),
        (GraphMode.FULL, "A5", True, 0, 1, None, False, False),
    ],
)
def test_query_and_key_preserve_native_fallbacks(
    mode, hardware, has_triton, prefills, decode_tokens, use_rope, query_fused, key_fused
):
    decide = load_method(
        "vllm_ascend/attention/sfa_v1.py",
        "AscendSFAImpl",
        "_use_mistral_decode_fusion",
        {
            "HAS_TRITON": has_triton,
            "HardwareCapability": SimpleNamespace(MISTRAL_BF16_PREPARATION_FUSION="mistral_preparation"),
            "get_current_hardware_profile": lambda: SimpleNamespace(supports=lambda capability: hardware == "A5"),
            "get_forward_context": lambda: SimpleNamespace(cudagraph_runtime_mode=mode),
            "CUDAGraphMode": GraphMode,
        },
    )
    impl = SimpleNamespace()
    if use_rope is not None:
        impl.mistral_use_rope = use_rope
    metadata = SimpleNamespace(num_prefills=prefills, num_decode_tokens=decode_tokens)
    assert decide(impl, metadata) is query_fused
    assert decide(impl, metadata, graph_only=True) is key_fused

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
    assert fused.call_args.kwargs["try_fused_k_rope"] is key_fused


@pytest.mark.parametrize(
    "has_triton,hardware,dcp,pcp,sparse,cache_dtype,rope_dim,ssmax_kind,expected",
    [
        (True, "A5", 1, False, True, torch.float8_e4m3fn, 64, "plain", True),
        (False, "A5", 1, False, True, torch.float8_e4m3fn, 64, "plain", False),
        (True, "A3", 1, False, True, torch.float8_e4m3fn, 64, "plain", False),
        (True, "A2", 1, False, True, torch.float8_e4m3fn, 64, "plain", False),
        (True, "A5", 2, False, True, torch.float8_e4m3fn, 64, "plain", False),
        (True, "A5", 1, True, True, torch.float8_e4m3fn, 64, "plain", False),
        (True, "A5", 1, False, False, torch.float8_e4m3fn, 64, "plain", False),
        (True, "A5", 1, False, True, torch.bfloat16, 64, "plain", False),
        (True, "A5", 1, False, True, torch.float8_e4m3fn, 32, "plain", False),
        (True, "A5", 1, False, True, torch.float8_e4m3fn, 64, "none", False),
        (True, "A5", 1, False, True, torch.float8_e4m3fn, 64, "fused", False),
    ],
)
def test_indexer_default_preserves_existing_eligibility(
    has_triton, hardware, dcp, pcp, sparse, cache_dtype, rope_dim, ssmax_kind, expected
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
    scope = {
        "Backend": Backend,
        "AscendMistralIndexer": object,
        "torch": torch,
        "HAS_TRITON": has_triton,
        "HardwareCapability": SimpleNamespace(MISTRAL_BF16_PREPARATION_FUSION="mistral_preparation"),
        "get_current_hardware_profile": lambda: SimpleNamespace(supports=lambda capability: hardware == "A5"),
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

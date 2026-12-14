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

from vllm_ascend.device import device_op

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
    "overrides,eligible",
    [
        ({}, True),
        ({"mode": GraphMode.NONE}, False),
        ({"mode": GraphMode.PIECEWISE}, False),
        ({"prefills": 1}, False),
        ({"decode_tokens": 0}, False),
        ({"use_rope": False}, False),
        ({"use_rope": None}, False),
        ({"latent_dim": 256}, False),
        ({"rope_dim": 32}, False),
        ({"cache_dtype": torch.int8}, False),
    ],
)
def test_key_fusion_dispatch(overrides, eligible):
    mode = overrides.get("mode", GraphMode.FULL)
    use_rope = overrides.get("use_rope", True)
    latent_dim = overrides.get("latent_dim", 512)
    rope_dim = overrides.get("rope_dim", 64)
    cache_dtype = overrides.get("cache_dtype", torch.float8_e4m3fn)
    fuse_rope = Mock()
    select_fusion = load_method(
        "vllm_ascend/models/mistral_large4/model.py",
        "AscendMistralMLAAttention",
        "_select_k_rope_fusion",
        {
            "torch": torch,
            "DeviceOperator": SimpleNamespace(try_mistral_mla_key_rope=fuse_rope),
            "get_forward_context": lambda: SimpleNamespace(cudagraph_runtime_mode=mode),
            "CUDAGraphMode": GraphMode,
        },
    )
    adapter = SimpleNamespace(
        spec=SimpleNamespace(use_rope=use_rope), kv_lora_rank=latent_dim, qk_rope_head_dim=rope_dim
    )
    metadata = SimpleNamespace(
        num_prefills=overrides.get("prefills", 0), num_decode_tokens=overrides.get("decode_tokens", 1)
    )

    prepare_kv = Mock(return_value=("key", "content"))
    caller = load_method(
        "vllm_ascend/attention/sfa_v1.py",
        "AscendSFAImpl",
        "_exec_kv_local",
        {"torch": torch, "M": object, "custom_kv_rmsnorm_rope": prepare_kv},
    )
    impl = SimpleNamespace(
        select_k_rope_fusion_hook=MethodType(select_fusion, adapter) if use_rope is not None else None,
        kv_lora_rank=latent_dim,
        qk_rope_head_dim=rope_dim,
        num_kv_heads=1,
        enable_sparse_sfa_c8=True,
        enable_sparse_sfa_turboquant=False,
        kv_a_layernorm=SimpleNamespace(weight=torch.ones(latent_dim), variance_epsilon=1e-5),
        c8_cache_dtype=cache_dtype,
        sfa_qsfa_tile_size=128,
        use_rope=use_rope is not False,
    )
    kv = torch.zeros(1, latent_dim + rope_dim)
    assert caller(impl, kv, None, None, (), torch.zeros(1), metadata) == ("key", "content")
    assert prepare_kv.call_args.kwargs["try_fused_k_rope"] is (fuse_rope if eligible else None)


@pytest.mark.parametrize("use_rope,shares_kv", [(True, False), (False, False), (True, True)])
def test_mistral_native_inputs(use_rope, shares_kv):
    prepare = load_method(
        "vllm_ascend/models/mistral_large4/model.py",
        "AscendMistralMLAAttention",
        "_prepare_sfa_inputs",
        {"torch": torch},
    )
    hidden_states = torch.ones(2, 4)
    projected = torch.ones(2, 576 if use_rope else 512)
    adapter = SimpleNamespace(
        spec=SimpleNamespace(use_rope=use_rope, shares_kv=shares_kv),
        kv_a_proj_with_mqa=Mock(return_value=(projected, None)),
        qk_rope_head_dim=64,
    )
    query_input, kv_input = prepare(adapter, hidden_states)
    assert query_input is hidden_states
    if shares_kv:
        assert kv_input is None
        adapter.kv_a_proj_with_mqa.assert_not_called()
    else:
        adapter.kv_a_proj_with_mqa.assert_called_once_with(hidden_states)
        if use_rope:
            assert kv_input is projected
        else:
            torch.testing.assert_close(kv_input, torch.cat((projected, torch.zeros(2, 64)), dim=-1))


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

    relative = "vllm_ascend/models/mistral_large4/model.py"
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
    relative = "vllm_ascend/models/mistral_large4/model.py"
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


@pytest.mark.parametrize("adaptor", [device_op.BaseDeviceAdaptor, device_op.Ascend310PDeviceAdaptor])
def test_mistral_mla_query_requires_a5(adaptor):
    tensor = torch.empty(0)
    with pytest.raises(NotImplementedError, match="requires an Ascend 950"):
        adaptor.try_mistral_mla_query(tensor, tensor, tensor, tensor, None, None)


def test_a5_mistral_mla_query_uses_wrapper_fallback(monkeypatch):
    tensor = torch.empty(0)
    args = (tensor, tensor, tensor, tensor, None, None)
    fused = (tensor, tensor)
    wrapper = Mock(side_effect=[fused, None])
    monkeypatch.setattr(device_op, "HAS_TRITON", False)
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.ops.triton.mistral.mla_q", SimpleNamespace(try_ssmax_split_rope=wrapper)
    )

    assert device_op.A5DeviceAdaptor.try_mistral_mla_query(*args) is fused
    wrapper.assert_called_once_with(*args)
    assert device_op.A5DeviceAdaptor.try_mistral_mla_query(*args) is None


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
        "try_mistral_mla_key_rope": ("mla_k_rope", "try_slice_k_rope", 3),
        "try_mistral_indexer_query": ("indexer_q", "try_fused_indexer_query", 7),
    }
    monkeypatch.setattr(device_op, "HAS_TRITON", has_triton)
    adaptor = getattr(device_op, adaptor_name)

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

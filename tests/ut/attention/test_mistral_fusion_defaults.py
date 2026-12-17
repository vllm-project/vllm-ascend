# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise production fusion selection without loading NPU dependencies."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device import device_op

ROOT = Path(__file__).resolve().parents[3]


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
        ({"mode": "NONE"}, False),
        ({"mode": "PIECEWISE"}, False),
        ({"prefills": 1}, False),
        ({"decode_tokens": 0}, False),
        ({"mistral": False}, False),
        ({"latent_dim": 256}, False),
        ({"rope_dim": 32}, False),
        ({"cache_dtype": torch.int8}, False),
        ({"triton": False}, False),
    ],
)
def test_key_fusion_dispatch(monkeypatch, overrides, eligible):
    from vllm_ascend.attention import sfa_v1
    from vllm_ascend.ops.triton.mistral import mla_k_rope

    mode = overrides.get("mode", "FULL")
    latent_dim = overrides.get("latent_dim", 512)
    rope_dim = overrides.get("rope_dim", 64)
    cache_dtype = overrides.get("cache_dtype", torch.float8_e4m3fn)
    kv = torch.randn(1, latent_dim + rope_dim, dtype=torch.bfloat16)
    cos = torch.ones(1, 1, 1, rope_dim, dtype=kv.dtype)
    sin = torch.zeros_like(cos)
    metadata = SimpleNamespace(
        num_prefills=overrides.get("prefills", 0), num_decode_tokens=overrides.get("decode_tokens", 1)
    )
    context = SimpleNamespace(cudagraph_runtime_mode=sfa_v1.CUDAGraphMode[mode])
    impl = SimpleNamespace(
        use_mistral_k_rope=overrides.get("mistral", True),
        kv_lora_rank=latent_dim,
        qk_rope_head_dim=rope_dim,
        num_kv_heads=1,
        enable_sparse_sfa_c8=True,
        enable_sparse_sfa_turboquant=False,
        use_rope=True,
        kv_a_layernorm=SimpleNamespace(weight=torch.ones(latent_dim), variance_epsilon=1e-5),
        c8_cache_dtype=cache_dtype,
        sfa_qsfa_tile_size=128,
    )
    fused = Mock(return_value=torch.full_like(cos, 2))
    native = Mock(return_value=torch.full_like(cos, 3))
    quant = Mock(return_value=(torch.zeros(1, 1, latent_dim, dtype=cache_dtype), torch.ones(1, 1, 4)))
    monkeypatch.setattr(sfa_v1, "get_forward_context", lambda: context)
    monkeypatch.setattr(sfa_v1, "DeviceOperator", device_op.A5DeviceAdaptor)
    monkeypatch.setattr(device_op, "HAS_TRITON", overrides.get("triton", True))
    monkeypatch.setattr(mla_k_rope, "try_slice_k_rope", fused)
    monkeypatch.setattr(device_op.torch_npu, "npu_interleave_rope", native, raising=False)
    monkeypatch.setattr(device_op.torch_npu, "npu_rms_norm", lambda x, *a, **kw: (x, None), raising=False)
    monkeypatch.setattr(device_op.torch_npu, "npu_dynamic_block_quant", quant, raising=False)
    key, _, _ = sfa_v1.AscendSFAImpl._exec_kv_local(impl, kv, cos, sin, (), torch.zeros(1), metadata)
    torch.testing.assert_close(key.view(torch.bfloat16), fused.return_value if eligible else native.return_value)
    assert fused.called == eligible
    assert native.called != eligible
    if not eligible:
        torch.testing.assert_close(native.call_args.args[0], kv[:, None, None, latent_dim:])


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


@pytest.mark.parametrize("allow_fusion", [True, False])
def test_indexer_preserves_native_order_and_weights(monkeypatch, allow_fusion):
    from vllm_ascend.ops import rotary_embedding
    from vllm_ascend.ops.triton.mistral import indexer_q

    query = torch.ones(3, 32, 128)
    weights = torch.randn(3, 160)[:, 128:]
    log_positions = torch.arange(3, dtype=torch.float32)
    scale_weight = torch.ones(32)
    scale_bias = torch.full((32,), 2.0)
    kernel = Mock(return_value=None)
    monkeypatch.setattr(device_op, "HAS_TRITON", True)
    monkeypatch.setattr(indexer_q, "try_fused_indexer_query", kernel)
    monkeypatch.setattr(rotary_embedding, "HAS_TRITON", True)
    monkeypatch.setattr(rotary_embedding, "rope_forward_triton_siso", lambda q, *a, **kw: q + 1, raising=False)
    cos = torch.ones(3, 1, 1, 64)
    actual, actual_weights = device_op.A5DeviceAdaptor.mistral_indexer_query(
        query,
        weights,
        log_positions,
        scale_weight,
        scale_bias,
        cos,
        torch.zeros_like(cos),
        rope_dim=64,
        allow_fusion=allow_fusion,
    )
    assert kernel.called == allow_fusion
    torch.testing.assert_close(actual, query * (log_positions[:, None, None] + 2) + 1)
    assert actual_weights is weights


@pytest.mark.parametrize("tokens", [17, 129])
def test_decode_token_limit_uses_native_rope(monkeypatch, tokens):
    # Run the real wrappers up to the token guards. Neither case should launch Triton.
    monkeypatch.setattr(device_op, "HAS_TRITON", True)
    monkeypatch.setattr(device_op.torch_npu, "npu_interleave_rope", lambda x, c, s: x + 2, raising=False)
    cos = torch.ones(tokens, 1, 1, 64, dtype=torch.bfloat16)
    sin = torch.zeros_like(cos)
    if tokens == 17:
        query = torch.ones(tokens, 1, 128, dtype=cos.dtype)
        log_positions = torch.ones(tokens)
        weight = torch.ones(1)
        bias = torch.ones(1)
        content, rope = device_op.A5DeviceAdaptor.mistral_mla_query(
            query,
            log_positions,
            weight,
            bias,
            cos,
            sin,
            qk_nope_head_dim=64,
            qk_rope_head_dim=64,
            use_rope=True,
            decode_only=True,
        )
        torch.testing.assert_close(content, torch.full_like(content, 2))
        torch.testing.assert_close(rope, torch.full_like(rope, 6))
    else:
        kv = torch.randn(tokens, 1, 1, 576, dtype=cos.dtype)
        rope = device_op.A5DeviceAdaptor.mistral_mla_key_rope(
            kv, cos, sin, kv_lora_rank=512, cache_dtype=torch.float8_e4m3fn, full_decode=True
        )
        torch.testing.assert_close(rope, kv[..., 512:] + 2)


@pytest.mark.parametrize(
    "method,module,wrapper,kwargs",
    [
        (
            "mistral_mla_query",
            "mla_q",
            "try_ssmax_split_rope",
            dict(qk_nope_head_dim=64, qk_rope_head_dim=64, use_rope=True, decode_only=True),
        ),
        (
            "mistral_mla_key_rope",
            "mla_k_rope",
            "try_slice_k_rope",
            dict(kv_lora_rank=512, cache_dtype=torch.float8_e4m3fn, full_decode=True),
        ),
        ("mistral_indexer_query", "indexer_q", "try_fused_indexer_query", dict(rope_dim=64, allow_fusion=True)),
    ],
)
def test_mistral_device_operator_dispatch(monkeypatch, method, module, wrapper, kwargs):
    query = torch.ones(2, 32, 128)
    table = torch.ones(2, 1, 1, 64)
    log_positions = torch.zeros(2)
    weight = torch.ones(32)
    bias = torch.ones(32)
    args = {
        "mla_q": (query, log_positions, weight, bias, table, table),
        "mla_k_rope": (torch.ones(2, 1, 1, 576), table, table),
        "indexer_q": (query, torch.ones(2, 32), log_positions, weight, bias, table, table),
    }[module]
    for adaptor in (device_op.BaseDeviceAdaptor, device_op.Ascend310PDeviceAdaptor):
        with pytest.raises(NotImplementedError, match="requires an Ascend 950"):
            getattr(adaptor, method)(*args, **kwargs)

    fused = object()
    kernel = Mock(side_effect=[fused, RuntimeError("kernel failed")])
    monkeypatch.setattr(device_op, "HAS_TRITON", True)
    monkeypatch.setitem(sys.modules, f"vllm_ascend.ops.triton.mistral.{module}", SimpleNamespace(**{wrapper: kernel}))
    execute = getattr(device_op.A5DeviceAdaptor, method)
    assert execute(*args, **kwargs) is fused
    with pytest.raises(RuntimeError, match="kernel failed"):
        execute(*args, **kwargs)

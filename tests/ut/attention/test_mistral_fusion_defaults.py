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
    monkeypatch.setattr(mla_k_rope, "slice_k_rope", fused)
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
    "dcp,pcp_size,sparse,cache_dtype,rope_dim,ssmax_kind,expected",
    [
        (1, 1, True, torch.float8_e4m3fn, 64, "plain", True),
        (2, 1, True, torch.float8_e4m3fn, 64, "plain", False),
        (1, 2, True, torch.float8_e4m3fn, 64, "plain", False),
        (1, 1, False, torch.float8_e4m3fn, 64, "plain", False),
        (1, 1, True, torch.bfloat16, 64, "plain", False),
        (1, 1, True, torch.float8_e4m3fn, 32, "plain", False),
        (1, 1, True, torch.float8_e4m3fn, 64, "none", False),
        (1, 1, True, torch.float8_e4m3fn, 64, "fused", False),
    ],
)
def test_indexer_default_preserves_existing_eligibility(
    dcp, pcp_size, sparse, cache_dtype, rope_dim, ssmax_kind, expected
):
    class Backend:
        def __init__(self, _indexer, dimension):
            self.enable_sparse_li_c8 = sparse
            self.c8_k_cache_dtype = cache_dtype
            self.qk_rope_head_dim = dimension
            self.pcp_size = pcp_size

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


QUERY_FALLBACK_CASES = ["empty", "dtype", "query_layout", "cos_stride", "sin_stride", "rope_rows", "rope_dtype"]


def query_fallback_inputs(kind, tokens, heads):
    query = torch.ones(tokens, heads, 128, dtype=torch.float16 if kind == "dtype" else torch.bfloat16)
    cos = torch.ones(tokens, 1, 1, 64, dtype=query.dtype)
    sin = torch.zeros_like(cos)
    if kind == "query_layout":
        query = query.transpose(0, 1).contiguous().transpose(0, 1)
    elif kind == "cos_stride":
        cos = cos.repeat(1, 1, 1, 2)[..., ::2]
    elif kind == "sin_stride":
        sin = sin.repeat(1, 1, 1, 2)[..., ::2]
    elif kind == "rope_rows":
        sin = sin[:-1]
    elif kind == "rope_dtype":
        sin = sin.float()
    return query, cos, sin


@pytest.mark.parametrize(
    "kind",
    QUERY_FALLBACK_CASES + ["disabled", "heads", "weights_layout", "weights_dtype", "weights_shape", "rope_width"],
)
def test_indexer_preserves_native_order_and_weights(monkeypatch, kind):
    from vllm_ascend.ops import rotary_embedding
    from vllm_ascend.ops.triton.mistral import indexer_q

    tokens = 0 if kind == "empty" else 3
    heads = 16 if kind == "heads" else 32
    query, cos, sin = query_fallback_inputs(kind, tokens, heads)
    weights = torch.randn(tokens, 33 if kind == "weights_layout" else 160, dtype=torch.bfloat16)[:, :heads]
    if kind == "weights_dtype":
        weights = weights.float()
    elif kind == "weights_shape":
        weights = weights[:, :-1].contiguous()
    elif kind == "rope_width":
        cos = cos[..., :16]

    log_positions = torch.arange(tokens, dtype=torch.float32)
    ssmax = (log_positions, torch.ones(heads), torch.full((heads,), 2.0))
    args = (query, weights, cos, sin, *ssmax)
    before = tuple(x.clone() for x in args)
    kernel = Mock(side_effect=AssertionError("unexpected indexer fusion"))
    monkeypatch.setattr(indexer_q, "fused_indexer_query", kernel)
    monkeypatch.setattr(rotary_embedding, "HAS_TRITON", True)
    monkeypatch.setattr(rotary_embedding, "rope_forward_triton_siso", lambda q, *a, **kw: q + 1, raising=False)
    actual, actual_weights = device_op.A5DeviceAdaptor.mistral_indexer_query(
        query, weights, cos, sin, ssmax, rope_dim=64, allow_fusion=kind != "disabled"
    )
    torch.testing.assert_close(actual, query * (log_positions.to(query.dtype)[:, None, None] + 2) + 1)
    assert actual_weights is weights
    torch.testing.assert_close(args, before, rtol=0, atol=0)


@pytest.mark.parametrize(
    "kind",
    QUERY_FALLBACK_CASES + ["too_many_tokens", "too_many_heads", "rope_width", "missing_cos", "missing_sin"],
)
def test_mla_query_native_dispatch(monkeypatch, kind):
    from vllm_ascend.ops.triton.mistral import mla_q

    tokens = {"empty": 0, "too_many_tokens": 17}.get(kind, 3)
    heads = 65 if kind == "too_many_heads" else 2
    query, cos, sin = query_fallback_inputs(kind, tokens, heads)
    if kind == "rope_width":
        cos = cos[..., :32]
    elif kind == "missing_cos":
        cos = None
    elif kind == "missing_sin":
        sin = None

    monkeypatch.setattr(mla_q, "ssmax_split_rope", Mock(side_effect=AssertionError("unexpected MLA query fusion")))
    monkeypatch.setattr(device_op.torch_npu, "npu_interleave_rope", lambda x, c, s: x + 2, raising=False)
    ssmax = (torch.ones(tokens), torch.ones(heads), torch.ones(heads))
    args = (cos, sin, *ssmax)
    before = tuple(x.clone() if x is not None else None for x in args)
    content, rope = device_op.A5DeviceAdaptor.mistral_mla_query(
        query, cos, sin, ssmax, qk_nope_head_dim=64, qk_rope_head_dim=64, use_rope=True, decode_only=True
    )
    torch.testing.assert_close(content, torch.full_like(content, 2))
    torch.testing.assert_close(rope, torch.full_like(rope, 2 if cos is None or sin is None else 6))
    # Only the projected RoPE lane is updated in place.
    torch.testing.assert_close(query[..., :64], torch.ones_like(content))
    torch.testing.assert_close(query[..., 64:], rope / 2)
    torch.testing.assert_close(args, before, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["empty", "too_many_tokens", "dtype", "kv_layout", "rope_dtype", "rope_rows"])
def test_mla_key_native_dispatch(monkeypatch, kind):
    from vllm_ascend.ops.triton.mistral import mla_k_rope

    tokens = {"empty": 0, "too_many_tokens": 129}.get(kind, 3)
    kv = torch.randn(tokens, 1, 1, 576, dtype=torch.float16 if kind == "dtype" else torch.bfloat16)
    if kind == "kv_layout":
        kv = kv.repeat(1, 1, 1, 2)[..., ::2]
    cos = torch.ones(tokens, 1, 1, 64, dtype=kv.dtype)
    sin = torch.zeros_like(cos)
    if kind == "rope_dtype":
        cos = cos.float()
    elif kind == "rope_rows":
        sin = sin[:-1]
    args = (kv, cos, sin)
    before = tuple(x.clone() for x in args)
    monkeypatch.setattr(mla_k_rope, "slice_k_rope", Mock(side_effect=AssertionError("unexpected key fusion")))
    monkeypatch.setattr(device_op.torch_npu, "npu_interleave_rope", lambda x, c, s: x + 2, raising=False)
    rope = device_op.A5DeviceAdaptor.mistral_mla_key_rope(
        *args, kv_lora_rank=512, cache_dtype=torch.float8_e4m3fn, full_decode=True
    )
    torch.testing.assert_close(rope, kv[..., 512:] + 2)
    torch.testing.assert_close(args, before, rtol=0, atol=0)


@pytest.mark.parametrize(
    "method,module,wrapper,kwargs",
    [
        (
            "mistral_mla_query",
            "mla_q",
            "ssmax_split_rope",
            dict(qk_nope_head_dim=64, qk_rope_head_dim=64, use_rope=True, decode_only=True),
        ),
        (
            "mistral_mla_key_rope",
            "mla_k_rope",
            "slice_k_rope",
            dict(kv_lora_rank=512, cache_dtype=torch.float8_e4m3fn, full_decode=True),
        ),
        ("mistral_indexer_query", "indexer_q", "fused_indexer_query", dict(rope_dim=64, allow_fusion=True)),
    ],
)
def test_mistral_device_operator_dispatch(monkeypatch, method, module, wrapper, kwargs):
    tokens = {"mla_q": 16, "mla_k_rope": 128, "indexer_q": 3}[module]
    heads = 64 if module == "mla_q" else 32
    query = torch.ones(tokens, heads, 128, dtype=torch.bfloat16)
    table = torch.ones(tokens, 1, 1, 64, dtype=query.dtype)
    ssmax = (torch.zeros(tokens), torch.ones(heads), torch.full((heads,), 2.0))
    args: tuple[torch.Tensor | device_op.SSMaxInputs, ...]
    if module == "mla_q":
        args = (query, table, table, ssmax)
    elif module == "mla_k_rope":
        args = (torch.ones(tokens, 1, 1, 576, dtype=query.dtype), table, table)
    else:
        weights = torch.ones(tokens, 160, dtype=query.dtype)[:, :32]
        # The indexer accepts 32 or 64 lanes independently for each RoPE table.
        args = (query, weights, table[..., :32], table, ssmax)
    for adaptor in (device_op.BaseDeviceAdaptor, device_op.Ascend310PDeviceAdaptor):
        with pytest.raises(NotImplementedError) as exc_info:
            getattr(adaptor, method)(*args, **kwargs)
        assert str(exc_info.value) == "ONLY Ascend 950 (A5) is currently supported for Mistral Large 4."

    fused = object()
    kernel = Mock(side_effect=[fused, RuntimeError("kernel failed")])
    monkeypatch.setitem(sys.modules, f"vllm_ascend.ops.triton.mistral.{module}", SimpleNamespace(**{wrapper: kernel}))
    execute = getattr(device_op.A5DeviceAdaptor, method)
    assert execute(*args, **kwargs) is fused
    if module == "indexer_q":
        torch.testing.assert_close(kernel.call_args.args[2:5], ssmax, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="kernel failed"):
        execute(*args, **kwargs)

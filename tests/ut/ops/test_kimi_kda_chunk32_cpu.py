# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Execute Kimi's dispatch on CPU without importing the serving runtime.

Run with --confcutdir=tests/ut/ops. Device kernels are mocked here; the
production methods themselves are loaded unchanged from the source AST.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from einops import rearrange

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def methods():
    path = ROOT / "vllm_ascend/ops/kimi_kda.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "AscendKimiK3DeltaAttention")
    names = {"_forward_core", "_forward_projections", "_postprocess_bfg", "_run_prefill", "_run_recurrent"}
    functions = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    functions += [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_prepare_beta"]
    scope = dict(
        torch=torch,
        rearrange=rearrange,
        GDNAttentionMetadata=SimpleNamespace,
        _PACKED_CONV_WEIGHT_NAME="ascend_conv1d_weight",
        _KDA_FUSED_CHUNK_SIZE=32,
        KDA_CHUNK_SIZE=64,
        wait_for_kv_layer_from_connector=Mock(),
        maybe_save_kv_layer_to_connector=Mock(),
    )
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[future, *functions], type_ignores=[])), str(path), "exec"),
        scope,
    )
    return scope


@pytest.mark.parametrize("recover", [False, True])
@pytest.mark.parametrize("chunk32", [False, True])
def test_projection_preserves_raw_beta_for_fused_prefill(methods, recover, chunk32):
    layer = SimpleNamespace(use_recoverssm=recover, _use_chunk32=chunk32, _fused_bfg_output_sizes=(2, 8, 8), head_dim=4)
    projected = torch.linspace(-4, 4, 54).reshape(3, 18).to(torch.bfloat16)
    beta, gate, output_gate = methods["_postprocess_bfg"](layer, projected)
    expected = projected[:, :2]
    if not (recover or chunk32):
        expected = expected.float().sigmoid()
    torch.testing.assert_close(beta, expected.unsqueeze(0))
    torch.testing.assert_close(gate.flatten(2), projected[:, 2:10].unsqueeze(0))
    torch.testing.assert_close(output_gate.flatten(1), projected[:, 10:])
    layer.uses_mixed_projection = True
    layer.local_num_heads = 2
    layer._run_overlapped_qkv_bfg = lambda hidden: (hidden, beta, gate, output_gate)
    layer._forward = Mock()
    layer.o_proj = lambda x: (x, None)
    methods["_forward_projections"](layer, projected, torch.arange(3))
    assert layer._forward.call_args.kwargs["beta"] is beta
    assert layer._forward.call_args.kwargs["beta_is_preprocessed"] is not (recover or chunk32)


@pytest.mark.parametrize("recover", [False, True])
@pytest.mark.parametrize("mode", ["prefill", "decode", "mixed", "spec_prefill"])
def test_dispatch_sigmoids_only_decode_tokens(methods, recover, mode):
    tokens, heads, dim = 5, 2, 128
    raw_beta = torch.linspace(-3, 2, tokens * heads).reshape(1, tokens, heads).to(torch.bfloat16)
    spec = mode == "spec_prefill"
    prefill = mode != "decode"
    decode = mode in ("decode", "mixed")
    spec_indices = torch.tensor([1, 3]) if spec else None
    non_spec_indices = torch.tensor([0, 2, 4]) if spec else None
    conv = SimpleNamespace(query_start_loc=None, cache_indices=None, initial_state_mode=None, num_accepted_tokens=None)
    metadata = SimpleNamespace(
        num_actual_tokens=tokens,
        num_prefills=int(prefill),
        num_decodes=int(decode),
        num_decode_tokens=2 if mode == "mixed" else tokens if decode else 0,
        num_spec_decodes=int(spec),
        spec_sequence_masks=torch.tensor([True]) if spec else None,
        spec_token_indx=spec_indices,
        non_spec_token_indx=non_spec_indices,
        spec_state_indices_tensor=torch.tensor([[0]]) if spec else None,
        non_spec_state_indices_tensor=torch.tensor([1]),
        spec_query_start_loc=torch.tensor([0, 2]),
        non_spec_query_start_loc=torch.tensor([0, 2, 5]),
        spec_decode_metadata=SimpleNamespace(spec_causal_conv1d=conv),
        non_spec_prefill_metadata=SimpleNamespace(causal_conv1d=conv, chunk=None),
        non_spec_decode_metadata=SimpleNamespace(causal_conv1d=conv),
        prefill_state_indices=torch.tensor([1]),
        prefill_has_initial_state=torch.tensor([True]),
    )
    methods["get_forward_context"] = lambda: SimpleNamespace(attn_metadata={"kda": metadata})
    recurrent = Mock(side_effect=lambda q, k, v, *args, **kwargs: v.clone())
    verify = Mock(side_effect=lambda q, k, v, *args, **kwargs: v.clone())
    methods["run_recurrent_kda"] = recurrent
    methods["kda_recoverssm_verify"] = verify
    prefill_op = Mock(side_effect=lambda q, k, v, *args, **kwargs: v.clone())
    layer = SimpleNamespace(
        prefix="kda",
        _use_chunk32=True,
        use_recoverssm=recover,
        head_dim=dim,
        num_spec=1,
        kv_cache=(torch.empty(1), torch.empty(1)),
        get_parameter=lambda name: None,
        _run_causal_conv1d=lambda x, *args, **kwargs: x,
        _run_prefill=prefill_op,
        A_log=torch.zeros(heads),
        dt_bias=torch.zeros(heads * dim),
        gate_lower_bound=-5.0,
        recoverssm_records=SimpleNamespace(correction=None, key_gate=None, decay_cache=None, normalized_key_cache=None),
    )
    layer._run_recurrent = methods["_run_recurrent"].__get__(layer)
    # Distinct token values catch incorrect mixed-batch slicing/restoration.
    qkv = torch.arange(tokens, dtype=torch.bfloat16)[:, None].expand(tokens, 3 * heads * dim)
    result = methods["_forward_core"](
        layer,
        qkv,
        torch.zeros(1, tokens, heads, dim),
        raw_beta,
        torch.empty(1, tokens, heads, dim, dtype=torch.bfloat16),
    )
    torch.testing.assert_close(result[0, :, 0, 0], torch.arange(tokens, dtype=torch.bfloat16))
    if prefill:
        expected = raw_beta.index_select(1, non_spec_indices) if spec else raw_beta[:, 2:] if decode else raw_beta
        torch.testing.assert_close(prefill_op.call_args.args[4], expected)
        assert prefill_op.call_args.kwargs["beta_is_preprocessed"] is False
    else:
        prefill_op.assert_not_called()
    if decode or (spec and not recover):
        expected = raw_beta.index_select(1, spec_indices) if spec else raw_beta[:, :2] if prefill else raw_beta
        torch.testing.assert_close(recurrent.call_args.args[4], expected.float().sigmoid())
    else:
        recurrent.assert_not_called()
    if spec and recover:
        torch.testing.assert_close(verify.call_args.args[4], raw_beta.index_select(1, spec_indices))
    else:
        verify.assert_not_called()


@pytest.mark.parametrize("preprocessed", [False, True])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compact", [False, True])
def test_prefill_routes_metadata_and_preserves_cache_contract(methods, preprocessed, state_dtype, compact):
    heads, dim, tokens = 2, 128, 65
    q = torch.randn(1, tokens, heads, dim, dtype=torch.bfloat16)
    raw_beta = torch.randn(1, tokens, heads, dtype=torch.bfloat16)
    beta = raw_beta.float().sigmoid() if preprocessed else raw_beta
    cache = torch.randn(5, heads, dim, dim).to(state_dtype)
    saved = cache.clone()
    indices = torch.tensor([3, 1, 4]) if compact else torch.tensor([3, 1])
    flags = torch.tensor([True, True, False]) if compact else torch.tensor([True, False])
    keep = torch.tensor([0, 2]) if compact else None
    cu = (0, 33, 65)
    metadata = SimpleNamespace(
        keep_meta=keep,
        cu_seqlens_host=(0, 33, 33, 65) if compact else cu,
        cu_seqlens_kern=cu if compact else None,
        chunk_indices_chunk64_host=(0, 0, 1, 0),
        chunk_indices_chunk32_host=(0, 0, 0, 1, 1, 0),
    )

    def gather(state, slots, initial):
        return state[slots].masked_fill(~initial[:, None, None, None], 0).contiguous()

    def scatter(state, final, slots):
        state[slots] = final.to(state.dtype)

    chunk = Mock(side_effect=lambda q, k, v, g, b, h, *args, **kwargs: (v, h + 1))
    methods["run_chunk_kda"] = chunk
    layer = SimpleNamespace(
        _use_chunk32=True,
        _ascend_kda_state_copy=SimpleNamespace(gather=gather, scatter=scatter),
        _kda_state_copy_ready=True,
        A_log=torch.zeros(heads),
        dt_bias=torch.zeros(heads * dim),
        gate_lower_bound=-5.0,
    )
    result = methods["_run_prefill"](
        layer, q, q, q, q, beta, cache, indices, flags, metadata, beta_is_preprocessed=preprocessed
    )
    enabled = not preprocessed and state_dtype == torch.float32
    args, kwargs = chunk.call_args
    assert kwargs["chunk_size"] == (32 if enabled else 64)
    assert kwargs["use_qk_l2norm_in_kernel"] is enabled
    assert kwargs["use_beta_sigmoid_in_kernel"] is enabled
    assert args[6] is cu
    assert args[7] is (metadata.chunk_indices_chunk32_host if enabled else metadata.chunk_indices_chunk64_host)
    torch.testing.assert_close(args[4], raw_beta if enabled else raw_beta.float().sigmoid())
    torch.testing.assert_close(args[5][0], saved[3])
    assert torch.count_nonzero(args[5][1]) == 0
    torch.testing.assert_close(cache[3], (saved[3] + 1).to(state_dtype))
    torch.testing.assert_close(cache[4 if compact else 1], torch.ones_like(cache[0]))
    torch.testing.assert_close(cache[0], saved[0])
    torch.testing.assert_close(cache[2], saved[2])
    assert result is q

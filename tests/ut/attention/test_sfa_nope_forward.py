# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import local
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

import vllm_ascend.attention.sfa_v1 as sparse_mla
from tests.ut.models.test_glm5next_kda_input_projection_tp import CollectiveReference
from vllm_ascend import ascend_forward_context
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel.sfa_cp import AscendSFADCPImpl, AscendSFADCPMetadata
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl, AscendSFAMetadata, PreprocessType
from vllm_ascend.attention.utils import get_sfa_qsfa_packed_head_dim
from vllm_ascend.models.glm5next.attention import Glm5NextMLAAttention
from vllm_ascend.models.kimi_k3.kimi_k3 import _make_dsa_gate_projection
from vllm_ascend.ops import linear_op
from vllm_ascend.ops.linear import AscendColumnParallelLinear, AscendRowParallelLinear, AscendUnquantizedLinearMethod
from vllm_ascend.ops.tilelang.mla_preprocess import nope_decode_preprocess as nope_decode_norm
from vllm_ascend.quantization.methods import AscendFp8BlockLinearMethod, AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput
from vllm_ascend.quantization.utils import DynamicMXQuantScaleAlg


@pytest.fixture
def decode_norm_layer(monkeypatch):
    def executor(*_):
        pytest.fail("dispatch must defer execution")

    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    norm = nope_decode_norm.NoPEDecodeNorm.__new__(nope_decode_norm.NoPEDecodeNorm)
    norm.quantize_q = False
    norm._get_executor = lambda *_: executor
    impl._decode_norm = norm
    impl.sfa_qsfa_packed_kv_head_dim = get_sfa_qsfa_packed_head_dim(512, 0)
    context = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL, additional_kwargs={})
    monkeypatch.setattr(sparse_mla, "get_forward_context", lambda: context)
    return impl, context


def test_decode_norm_accepts_padded_graph_with_fewer_live_slots(decode_norm_layer):
    impl, _ = decode_norm_layer
    qkv = torch.empty(6, 2048, dtype=torch.bfloat16)
    slots = torch.tensor([127], dtype=torch.int32)
    cache = torch.empty(2, 128, 1, 528, dtype=torch.float8_e4m3fn)
    assert callable(impl._select_decode_norm(qkv, slots, cache))


@pytest.mark.parametrize(
    "mode,rows,extra,enabled",
    [
        (CUDAGraphMode.FULL, 6, {}, True),
        (CUDAGraphMode.PIECEWISE, 6, {}, False),
        (CUDAGraphMode.NONE, 6, {}, False),
        (CUDAGraphMode.NONE, 2, {"capturing": True, "is_draft_model": True}, True),
        (CUDAGraphMode.NONE, 2, {"is_draft_model": True}, False),
        (CUDAGraphMode.NONE, 2, {"capturing": True}, False),
        (CUDAGraphMode.NONE, 2, dict(capturing=True, is_draft_model=True, is_draft_model_prefill=True), False),
    ],
)
def test_decode_norm_graph_dispatch(decode_norm_layer, mode, rows, extra, enabled):
    impl, context = decode_norm_layer
    context.cudagraph_runtime_mode = mode
    context.additional_kwargs = extra
    qkv = torch.empty(rows, 2048, dtype=torch.bfloat16)
    slots = torch.full((max(1, rows),), -1, dtype=torch.int64)
    slots[0] = 127
    cache = torch.empty(2, 128, 1, 528, dtype=torch.float8_e4m3fn)
    assert (impl._select_decode_norm(qkv, slots, cache) is not None) == enabled


@pytest.mark.parametrize("hit", [True, False])
def test_decode_norm_forward_waits_for_connector_before_writing(monkeypatch, decode_norm_layer, hit):
    impl, _ = decode_norm_layer
    impl._parallel_o_proj = impl.g_proj = impl.o_proj = None
    impl.enable_sparse_sfa_c8 = True
    impl.enable_sparse_sfa_turboquant = impl.has_indexer = False
    impl.skip_topk = True
    impl.layer_name = "layer"
    impl.qk_rope_head_dim = 0
    impl.q_lora_rank, impl.kv_lora_rank = 1536, 512
    impl.preprocess_type = PreprocessType.NATIVE
    impl.q_a_layernorm = MagicMock(weight=torch.ones(1536, dtype=torch.bfloat16), side_effect=lambda q: q)
    impl.kv_a_layernorm = SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16))
    impl.exec_kv = MagicMock(return_value=(None, None, None))

    hidden = torch.empty(2, 1, dtype=torch.bfloat16)
    qkv = torch.empty(2, 2048, dtype=torch.bfloat16)
    slots = torch.tensor([127, -1], dtype=torch.int32)
    cache_bytes = torch.full((1, 128, 1, 528), 0x5A, dtype=torch.uint8)
    cache = cache_bytes.view(torch.float8_e4m3fn)
    expected = cache_bytes.clone()
    expected.view(torch.int32)[0, 127, 0, 0] = 1
    lengths = torch.tensor([2], dtype=torch.int32)
    metadata = SimpleNamespace(
        cos=None,
        sin=None,
        pcp_partitioned=False,
        slot_mapping=slots,
        cum_query_lens=lengths,
        seq_lens=lengths,
        num_actual_tokens=2,
    )
    impl.fused_qkv_a_proj = lambda _: (qkv,)
    impl._get_indexcache_topk_indices = lambda _: torch.zeros(2, 1, 1, dtype=torch.int32)
    impl._execute_sparse_flash_attention_process = lambda *_: hidden
    impl._v_up_proj = lambda value: value
    impl._finalize_o_proj = lambda value, output: output.copy_(value)

    trace = []

    def wait_for_connector(layer_name):
        assert layer_name == impl.layer_name
        assert cache_bytes.eq(0x5A).all()
        trace.append("wait_for_connector")

    def write_cache(_qkv, _gamma_q, _gamma_kv, write_slots, _norm, cache_rows, codes, _scales, *_dims):
        trace.append("write_cache")
        cache_rows[write_slots[write_slots >= 0], 0] = 1
        codes.view(torch.uint8)[0, 0] = 42

    def store_native(*_):
        trace.append("native_store")
        assert cache_bytes.eq(0x5A).all()
        cache_bytes.view(torch.int32)[0, 127, 0, 0] = 1

    impl._store_packed_kv_cache = store_native

    def project(_, activation, *, bias):
        assert isinstance(activation, PreparedLinearInput)
        assert activation.quantized.view(torch.uint8)[0, 0] == 42
        assert bias is None
        trace.append("project")
        return hidden

    projection = SimpleNamespace(
        custom_op=None,
        bias=None,
        skip_bias_add=False,
        gather_output=False,
        return_bias=True,
        quant_method=SimpleNamespace(apply=project),
    )

    def project_query(activation):
        if hit:
            return AscendColumnParallelLinear.forward(projection, activation)
        assert activation.data_ptr() == qkv.data_ptr()
        trace.append("project")
        return hidden, None

    impl._q_proj_and_k_up_proj = project_query
    impl.layerwise_kv_cache_hook = SimpleNamespace(wait_for_layer=lambda _: trace.append("wait_for_layer"))
    impl._decode_norm.quantize_q = True
    impl._decode_norm._get_executor = lambda *_: write_cache if hit else None

    monkeypatch.setattr(sparse_mla, "wait_for_kv_layer_from_connector", wait_for_connector)
    monkeypatch.setattr(sparse_mla, "attention_transfer_window", nullcontext)
    monkeypatch.setattr(sparse_mla, "notify_kv_cache_written", lambda _: trace.append("notify"))
    monkeypatch.setattr(sparse_mla, "maybe_save_kv_layer_to_connector", lambda *_: trace.append("save"))

    output = torch.empty_like(hidden)
    assert impl.forward(impl.layer_name, hidden, (cache,), metadata, output) is output
    operations = ["write_cache", "project"] if hit else ["project", "native_store"]
    assert trace == ["wait_for_connector", "wait_for_layer", *operations, "notify", "save"]
    assert impl.q_a_layernorm.call_count == impl.exec_kv.call_count == int(not hit)
    torch.testing.assert_close(cache_bytes, expected, rtol=0, atol=0)


@pytest.fixture(autouse=True)
def mock_scatter_nd_update(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: None)

    def scatter(cache, indices, updates):
        slots = indices[:, 0]
        valid = (slots >= 0) & (slots < cache.shape[0])
        cache[slots[valid]] = updates[valid]
        return cache

    monkeypatch.setattr(sparse_mla.torch_npu, "npu_scatter_nd_update_", scatter, raising=False)


@pytest.mark.parametrize("a5", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
def test_nope_attention_bounds_dummy_query_lengths_to_query_capacity(monkeypatch, a5, return_lse):
    query = torch.zeros(6, 2, 128)
    cache = torch.zeros(1, 128, 1, 128)
    indices = torch.full((6, 1, 2051), -1, dtype=torch.int32)
    metadata = SimpleNamespace(
        dcp_context=SimpleNamespace(),
        block_size=128,
        block_table=torch.zeros(2, 1, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 6, 12], dtype=torch.int32),
        seq_lens=torch.zeros(2, dtype=torch.int32),
        smla_metadata=torch.zeros(1024, dtype=torch.int32) if a5 else None,
        smla_topk_length=torch.zeros(6, 1, dtype=torch.int32),
        smla_valid_mask=torch.ones(6, 1, dtype=torch.bool),
        smla_sinks=torch.ones(2),
    )
    metadata.smla_valid_mask[-1] = False
    output = torch.full_like(query, torch.nan)
    operator = MagicMock(
        return_value=(output, torch.zeros(1, 6, 2)) if a5 else (output, torch.zeros(2, 6, 1), torch.ones(2, 6, 1))
    )
    plan = MagicMock()
    monkeypatch.setattr(sparse_mla, "build_smla_metadata", plan)
    if a5:
        monkeypatch.setattr(sparse_mla, "_get_sparse_flash_mla_ops", lambda: (operator, None))
    else:
        monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_attention", operator, raising=False)
    for query_ends in ([6, 12], [3, 12]):
        metadata.query_start_loc[1:].copy_(torch.tensor(query_ends))
        original_lengths = metadata.query_start_loc.clone()
        result = sparse_mla.sparse_mla(query, cache, indices, metadata, 1.0, return_lse=return_lse, sparse_mode=0)
        kwargs = operator.call_args.kwargs
        expected = torch.tensor([query_ends[0], 6], dtype=torch.int32)
        if a5:
            assert kwargs["ori_mask_mode"] == 0
            torch.testing.assert_close(kwargs["cu_seqlens_q"], torch.cat((torch.zeros(1, dtype=torch.int32), expected)))
            assert plan.call_args.args[-2] is kwargs["cu_seqlens_q"]
        else:
            assert kwargs["sparse_mode"] == 0
            torch.testing.assert_close(kwargs["actual_seq_lengths_query"], expected)
        torch.testing.assert_close(metadata.query_start_loc, original_lengths)
        if return_lse:
            assert result[0].eq(0).all()
            if a5:
                torch.testing.assert_close(result[1], torch.ones(6, 2, 1))
            else:
                assert result[1].isneginf().all()
        else:
            assert result[-1].eq(0).all()


@pytest.mark.parametrize("block_size", [128, 640])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
def test_nope_exec_kv_preserves_padding_and_special_values(block_size, dtype, slot_dtype):
    dim = 512
    backing = torch.randn(5, block_size, 1, dim, dtype=dtype)
    cache = backing[1:-1]
    before = backing.clone()
    slots = torch.tensor([0, block_size - 1, block_size, block_size + 1, 3 * block_size - 1, -1], dtype=slot_dtype)
    values = torch.randn(slots.numel(), dim, dtype=dtype)
    values[0, :4] = torch.tensor([-0.0, float("nan"), float("inf"), -float("inf")], dtype=dtype)
    expected = before.clone()
    for slot, value in zip(slots.tolist(), values):
        if slot >= 0:
            expected[1 + slot // block_size, slot % block_size, 0] = value
    impl = SimpleNamespace(
        is_pcp_decode_sharded=False,
        qk_rope_head_dim=0,
        kv_lora_rank=dim,
        kv_a_layernorm=lambda x: x,
        enable_sparse_sfa_c8=False,
        enable_sparse_sfa_hif8=False,
        uses_packed_sfa_main_cache=False,
    )
    impl._exec_kv_local = AscendSFAImpl._exec_kv_local.__get__(impl)
    native = sparse_mla.torch_npu.npu_scatter_nd_update_
    with patch.object(sparse_mla.torch_npu, "npu_scatter_nd_update_", wraps=native) as scatter:
        result = AscendSFAImpl.exec_kv(
            impl, values, None, None, (cache,), slots, SimpleNamespace(pcp_partitioned=False)
        )
    assert result == (None, None)
    scatter.assert_called_once()
    indices = scatter.call_args.args[1]
    assert indices.dtype == slot_dtype
    assert torch.equal(indices, slots.view(-1, 1))
    assert scatter.call_args.args[0].data_ptr() == cache.data_ptr()
    assert torch.equal(backing.view(torch.uint8), expected.view(torch.uint8))


def test_nope_exec_kv_trims_unused_slots_and_converts_values():
    cache = torch.zeros(2, 4, 1, 8, dtype=torch.bfloat16)
    values = torch.randn(2, 8, dtype=torch.float32)
    slots = torch.tensor([1, 4, 7], dtype=torch.int32)
    impl = SimpleNamespace(
        is_pcp_decode_sharded=False,
        qk_rope_head_dim=0,
        kv_lora_rank=8,
        kv_a_layernorm=lambda x: x,
        enable_sparse_sfa_c8=False,
        enable_sparse_sfa_hif8=False,
        uses_packed_sfa_main_cache=False,
    )
    impl._exec_kv_local = AscendSFAImpl._exec_kv_local.__get__(impl)
    AscendSFAImpl.exec_kv(impl, values, None, None, (cache,), slots, SimpleNamespace(pcp_partitioned=False))
    expected = torch.zeros_like(cache)
    expected[0, 1, 0] = values[0].to(cache.dtype)
    expected[1, 0, 0] = values[1].to(cache.dtype)
    assert torch.equal(cache, expected)


def test_nope_exec_kv_uses_write_dsa_cache_for_strided_pages():
    backing = torch.randn(3, 5, 1, 8)
    cache = backing[:, :4]
    before = backing.clone()
    values = torch.randn(1, 8)
    slots = torch.tensor([4], dtype=torch.int32)
    impl = SimpleNamespace(
        is_pcp_decode_sharded=False,
        qk_rope_head_dim=0,
        kv_lora_rank=8,
        kv_a_layernorm=lambda x: x,
        enable_sparse_sfa_c8=False,
        enable_sparse_sfa_hif8=False,
        uses_packed_sfa_main_cache=False,
    )
    impl._exec_kv_local = AscendSFAImpl._exec_kv_local.__get__(impl)
    with (
        patch.object(sparse_mla.torch_npu, "npu_scatter_nd_update_") as scatter,
        patch("vllm_ascend.attention.dsa_attn_kv_plan.write_dsa_cache") as write_dsa,
    ):
        result = AscendSFAImpl.exec_kv(
            impl, values, None, None, (cache,), slots, SimpleNamespace(pcp_partitioned=False)
        )
    assert result == (None, None)
    scatter.assert_not_called()
    write_dsa.assert_called_once()
    call_cache, call_values, call_slots = write_dsa.call_args.args
    assert call_cache.data_ptr() == cache.data_ptr()
    assert torch.equal(call_values, values)
    assert torch.equal(call_slots, slots)
    assert torch.equal(backing, before)


class _Linear:
    def __init__(self, weight: torch.Tensor) -> None:
        self.weight = weight
        self.calls: list[tuple[torch.Tensor, dict]] = []

    def __call__(self, x: torch.Tensor, **kwargs):
        self.calls.append((x.clone(), kwargs))
        return (x @ self.weight,)


class _RecordingIndexer:
    head_dim: int
    enable_sparse_li_c8: bool

    def __init__(self, indices: torch.Tensor) -> None:
        self.indices = indices
        self.call: tuple | None = None
        self.k_cache = SimpleNamespace(prefix="model.layers.0.self_attn.indexer.k_cache")

    def __call__(self, hidden, q_c, k_hidden, metadata, compute_topk):
        self.call = (hidden.clone(), q_c.clone(), k_hidden.clone(), metadata, compute_topk)
        return self.indices


class _PrefetchRecordingIndexer(_RecordingIndexer):
    def prepare_pcp_hidden(self, hidden, metadata):
        return hidden


def _rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def _dynamic_int8_block_quant(values, *, dst_type, row_block_size, col_block_size):
    assert dst_type == torch.int8
    assert row_block_size == 1
    assert col_block_size == 128
    tiles = values.float().reshape(*values.shape[:-1], -1, col_block_size)
    scale = tiles.abs().amax(dim=-1).clamp_min(1e-12) / 127
    quantized = (tiles / scale.unsqueeze(-1)).round().clamp(-127, 127).to(torch.int8)
    return quantized.reshape(values.shape), scale


def _pack_nope_int8(values):
    quantized, scales = _dynamic_int8_block_quant(values, dst_type=torch.int8, row_block_size=1, col_block_size=128)
    return torch.cat((quantized, scales.contiguous().view(torch.int8)), dim=-1)


def _unpack_nope_int8(cache):
    scales = cache[..., 512:].contiguous().view(torch.float32)
    values = cache[..., :512].reshape(*cache.shape[:-1], 4, 128).float()
    return (values * scales.unsqueeze(-1)).reshape(*cache.shape[:-1], 512)


def _reference_quantized_sparse_attention(**kwargs):
    assert kwargs["return_softmax_lse"] is True
    assert kwargs["rope_head_dim"] == 0
    assert kwargs["key"].dtype == torch.int8
    assert kwargs["key"].shape[-1] == 528
    assert kwargs["key_quant_mode"] == kwargs["value_quant_mode"] == 2
    assert kwargs["quant_scale_repo_mode"] == 1
    assert kwargs["tile_size"] == 128
    assert kwargs["key"] is kwargs["value"]
    cache = _unpack_nope_int8(kwargs["key"])
    # The forward consumes only the output; emulate the Kimi LSE-capable
    # operator's output using the same dense reference.
    return _reference_sparse_attention(
        **dict(kwargs, key=cache, value=cache, query_rope=None, key_rope=None, return_softmax_lse=False)
    )


def _reference_sparse_attention(**kwargs):
    query = kwargs["query"]
    cache = kwargs["key"]
    indices = kwargs["sparse_indices"].squeeze(1)
    block_table = kwargs["block_table"]
    query_ends = kwargs["actual_seq_lengths_query"]

    assert kwargs["value"] is cache
    assert kwargs["sparse_block_size"] == 1
    assert kwargs["layout_query"] == "TND"
    assert kwargs["layout_kv"] == "PA_BSND"
    assert kwargs["sparse_mode"] == 3
    assert kwargs["attention_mode"] == 2
    assert kwargs["return_softmax_lse"] is False
    assert kwargs["actual_seq_lengths_query"].dtype == torch.int32
    assert kwargs["actual_seq_lengths_kv"].dtype == torch.int32
    assert kwargs["query_rope"] is None
    assert kwargs["key_rope"] is None

    outputs = []
    for token_idx, token_indices in enumerate(indices):
        if token_idx >= int(query_ends[-1]):
            outputs.append(torch.zeros_like(query[token_idx]))
            continue
        request_idx = int(torch.searchsorted(query_ends, token_idx, right=True))
        physical_blocks = block_table[request_idx, token_indices.to(torch.int64)]
        selected = cache[physical_blocks, 0, 0]
        scores = torch.einsum("hd,kd->hk", query[token_idx], selected)
        probs = torch.softmax(scores * kwargs["scale_value"], dim=-1)
        outputs.append(torch.einsum("hk,kd->hd", probs, selected))
    latent_output = torch.stack(outputs)
    unused = latent_output.new_empty(0)
    return latent_output, unused, unused


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize("empty_rope_handle", [False, True])
@pytest.mark.parametrize("enable_c8", [False, True])
def test_sparse_mla_full_forward_uses_real_rows_and_latent_values(graph_mode, empty_rope_handle, enable_c8) -> None:
    prefetch = not enable_c8
    torch.manual_seed(7)
    num_tokens = 3
    padded_tokens = 4
    hidden_dim = 5
    num_heads = 2
    q_nope_dim = 4
    latent_dim = 512 if enable_c8 else 8
    value_dim = 3
    output_dim = 4

    hidden_states = torch.randn(padded_tokens, hidden_dim)
    fused_weight = torch.randn(hidden_dim, latent_dim * 2)
    q_weight = torch.randn(latent_dim, num_heads * q_nope_dim) * 0.25
    uk_weight = torch.randn(num_heads, q_nope_dim, latent_dim) * 0.25
    uv_weight = torch.randn(num_heads, latent_dim, value_dim) * 0.25
    gate_weight = torch.randn(hidden_dim, num_heads * value_dim)
    output_weight = torch.randn(num_heads * value_dim, output_dim)

    block_table = torch.tensor([[0, 1, 2], [3, 4, -1]], dtype=torch.int32)
    slot_mapping = torch.tensor([1, 2, 4, -1], dtype=torch.int64)
    positions = torch.tensor([1, 2, 1, 0], dtype=torch.int64)
    indices = torch.tensor([[[0, 1]], [[0, 2]], [[0, 1]]], dtype=torch.int32)
    if graph_mode:
        indices = torch.cat((indices, torch.full_like(indices[:1], -1)))
    initial_cache = torch.randn(5, 1, 1, latent_dim)
    if enable_c8:
        initial_cache = _pack_nope_int8(initial_cache)
    kv_cache: tuple[torch.Tensor, ...] = (initial_cache.clone(),)
    if empty_rope_handle:
        kv_cache = (*kv_cache, torch.empty(5, 1, 1, 0))
    metadata = AscendSFAMetadata(
        num_input_tokens=padded_tokens,
        cos=None,
        sin=None,
        seq_lens_cpu=torch.tensor([3, 2], dtype=torch.int32),
        cum_query_lens=torch.tensor([2, 3], dtype=torch.int32),
        num_actual_tokens=num_tokens,
        # Row ``num_tokens`` is graph padding; the mask is built from
        # num_actual_tokens exactly like SparseMLAMetadataState.prepare does.
        smla_valid_mask=torch.tensor([[True], [True], [True], [False]]),
        # One two-token prefill and one one-token decode share this TND call.
        num_prefills=2,
        max_query_len=2,
        max_seq_len=3,
        seq_lens=torch.tensor([3, 2], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 3], dtype=torch.int32),
        block_table=block_table,
        block_size=1,
        slot_mapping=slot_mapping,
        positions=positions,
    )

    fused_qkv = _Linear(fused_weight)
    gate_proj = _Linear(gate_weight)
    output_proj = _Linear(output_weight)
    indexer = _PrefetchRecordingIndexer(indices) if prefetch else _RecordingIndexer(indices)
    indexer_metadata = SimpleNamespace(
        block_table=torch.tensor([[7, 6], [4, 5]], dtype=torch.int32),
        slot_mapping=torch.full_like(slot_mapping, -1),
        seq_lens=torch.zeros(2, dtype=torch.int32),
        seq_lens_cpu=torch.zeros(2, dtype=torch.int32),
        positions=positions,
        block_size=1,
        tokens_per_state=4,
        cum_query_lens=metadata.query_start_loc[1:],
        raw_seq_lens=metadata.seq_lens,
        num_actual_tokens=num_tokens,
    )

    indexer.head_dim = latent_dim
    indexer.enable_sparse_li_c8 = False
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            pcp_shard_decode_requests=False,
        ),
        kv_transfer_config=None,
        weight_transfer_config=None,
        lora_config=None,
        model_config=SimpleNamespace(
            dtype=hidden_states.dtype,
            hf_config=SimpleNamespace(model_type="kimi_k31"),
            hf_text_config=SimpleNamespace(mla_use_nope=True),
        ),
        # Since #17448 the packed SFA C8 dtype comes from the cache_dtype CLI
        # field; indexer_kv_dtype now only drives the LI C8 indexer cache.
        # "int8" is what this test packs and what
        # _reference_quantized_sparse_attention asserts.
        cache_config=SimpleNamespace(cache_dtype="int8" if enable_c8 else "auto"),
        attention_config=SimpleNamespace(indexer_kv_dtype="int8"),
    )
    ascend_config = SimpleNamespace(
        enable_sparse_sfa_c8=enable_c8,
        enable_sparse_sfa_fp4=False,
        enable_sparse_sfa_turboquant=False,
        rl_config=SimpleNamespace(enabled=False),
        sparse_kv_offload_config=SimpleNamespace(enabled=False),
    )
    kv_norm = SimpleNamespace(weight=torch.ones(latent_dim), variance_epsilon=1e-6) if enable_c8 else _rms_norm
    with (
        patch.object(sparse_mla, "get_current_vllm_config", return_value=config),
        patch.object(sparse_mla, "get_ascend_config", return_value=ascend_config),
        # `AscendSFAImpl.__init__` asks `vllm_ascend.utils` whether RL pushes
        # weights into the live model, and that module holds its own reference
        # to the config singleton, so patching the `sfa_v1` name alone leaves
        # the predicate reading the real (uninitialised) config.
        patch("vllm_ascend.utils.get_ascend_config", return_value=ascend_config),
        patch.object(sparse_mla, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(sparse_mla, "enable_sp", return_value=False),
        patch.object(
            sparse_mla,
            "get_current_hardware_profile",
            return_value=SimpleNamespace(
                device_adaptor_family=sparse_mla.DeviceAdaptorFamily.STANDARD, supports=lambda capability: False
            ),
        ),
    ):
        impl = AscendSFAImpl(
            q_lora_rank=latent_dim,
            kv_lora_rank=latent_dim,
            num_heads=num_heads,
            head_size=latent_dim,
            v_head_dim=value_dim,
            scale=0.25,
            qk_rope_head_dim=0,
            qk_nope_head_dim=q_nope_dim,
            qk_head_dim=q_nope_dim,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            logits_soft_cap=None,
            attn_type=None,
            kv_sharing_target_layer_name=None,
            kv_a_layernorm=kv_norm,
            layer_name="model.layers.0.self_attn",
            fused_qkv_a_proj=fused_qkv,
            q_a_layernorm=_rms_norm,
            q_b_proj=_Linear(q_weight),
            kv_b_proj=None,
            indexer=indexer,
            g_proj=gate_proj,
            o_proj=output_proj,
        )
    impl.W_UK_T, impl.W_UV = uk_weight, uv_weight

    def prepare_hidden(hidden, metadata):
        assert metadata is indexer_metadata
        # BF16 stores main KV here; packed C8 defers its cache write.
        if not enable_c8:
            assert not torch.equal(kv_cache[0], initial_cache)
        return hidden.clone()

    prepare_pcp_hidden = MagicMock(side_effect=prepare_hidden)
    project_query = impl._q_proj_and_k_up_proj

    def start_o_proj_gather():
        if prefetch:
            prepare_pcp_hidden.assert_called_once()

    impl._prefetch_o_proj_in_preprocess = MagicMock(side_effect=start_o_proj_gather)

    def project_after_launch(q_c):
        impl._prefetch_o_proj_in_preprocess.assert_called_once()
        return project_query(q_c)

    impl._q_proj_and_k_up_proj = project_after_launch
    assert not impl.supports_dense_mha_prefill
    output = torch.full((padded_tokens, output_dim), 123.0)

    def save_after_output_projection(layer_name, _kv_cache):
        assert layer_name == impl.layer_name
        assert len(output_proj.calls) == 1

    with (
        patch.object(indexer, "prepare_pcp_hidden", prepare_pcp_hidden, create=True),
        patch.object(
            sparse_mla,
            "get_forward_context",
            return_value=SimpleNamespace(
                cudagraph_runtime_mode=CUDAGraphMode.FULL if graph_mode else CUDAGraphMode.NONE,
                attn_metadata={indexer.k_cache.prefix: indexer_metadata},
            ),
        ),
        patch.object(
            torch.ops._C_ascend,
            "npu_sparse_flash_attention",
            side_effect=_reference_sparse_attention,
            create=True,
        ) as sparse_attention,
        patch.object(
            torch.ops._C_ascend,
            "npu_kv_quant_sparse_flash_attention_vllm",
            side_effect=_reference_quantized_sparse_attention,
            create=True,
        ) as quantized_sparse_attention,
        patch.object(sparse_mla, "attention_transfer_window"),
        patch.object(sparse_mla, "flash_attention_gate", side_effect=lambda x, gate: x.mul_(torch.sigmoid(gate))),
        patch.object(sparse_mla, "wait_for_kv_layer_from_connector"),
        patch.object(sparse_mla, "notify_kv_cache_written", create=True) as notify,
        patch.object(
            sparse_mla,
            "maybe_save_kv_layer_to_connector",
            side_effect=save_after_output_projection,
        ) as save,
        patch.object(
            sparse_mla,
            "torch_npu",
            SimpleNamespace(
                npu_scatter_nd_update_=sparse_mla.torch_npu.npu_scatter_nd_update_,
                npu_rms_norm=lambda x, gamma, epsilon: (_rms_norm(x, epsilon) * gamma, None),
                npu_dynamic_block_quant=_dynamic_int8_block_quant,
            ),
        ),
    ):
        actual = AscendSFAImpl.forward(
            impl,
            "model.layers.0.self_attn",
            hidden_states,
            kv_cache,
            metadata,
            output=output,
        )
    assert prepare_pcp_hidden.call_count == int(prefetch)
    # PD cache-ready notification is independent of the layer-end Store PUT.
    notify.assert_called_once_with(impl.layer_name)
    save.assert_called_once()

    real_hidden = hidden_states[:num_tokens]
    # Graph mode projects the full padded batch; preserve its FP32 rounding
    # when checking the packed scale bytes exactly.
    projected_hidden = hidden_states if graph_mode else real_hidden
    expected_qkv = (projected_hidden @ fused_weight)[:num_tokens]
    expected_q_c = _rms_norm(expected_qkv[:, :latent_dim])
    expected_kv = _rms_norm(expected_qkv[:, latent_dim:])
    expected_cache = initial_cache.clone()
    expected_cache[slot_mapping[:num_tokens], 0, 0] = _pack_nope_int8(expected_kv) if enable_c8 else expected_kv
    reference_cache = _unpack_nope_int8(expected_cache) if enable_c8 else expected_cache
    expected_q_nope = (expected_q_c @ q_weight).view(-1, num_heads, q_nope_dim)
    expected_query = torch.einsum("thd,hdl->thl", expected_q_nope, uk_weight)
    expected_latent = _reference_sparse_attention(
        query=expected_query,
        key=reference_cache,
        value=reference_cache,
        sparse_indices=indices[:num_tokens],
        scale_value=impl.scale,
        sparse_block_size=1,
        block_table=block_table,
        actual_seq_lengths_query=metadata.query_start_loc[1:].to(torch.int32),
        actual_seq_lengths_kv=metadata.seq_lens.to(torch.int32),
        query_rope=None,
        key_rope=None,
        layout_query="TND",
        layout_kv="PA_BSND",
        sparse_mode=3,
        attention_mode=2,
        return_softmax_lse=False,
    )[0]
    expected_values = torch.einsum("thl,hlv->thv", expected_latent, uv_weight).reshape(
        num_tokens, num_heads * value_dim
    )
    expected_values *= torch.sigmoid(real_hidden @ gate_weight)
    expected_o_input = torch.zeros(padded_tokens, num_heads * value_dim)
    expected_o_input[:num_tokens] = expected_values
    expected_output = expected_o_input @ output_weight
    if not graph_mode:
        # Eager writes only the active output view; padding stays untouched.
        expected_output[num_tokens:] = 123.0

    assert actual is output
    torch.testing.assert_close(actual, expected_output)
    torch.testing.assert_close(kv_cache[0], expected_cache)
    assert fused_qkv.calls[0][0].shape[0] == (padded_tokens if graph_mode else num_tokens)
    assert indexer.call is not None
    torch.testing.assert_close(indexer.call[0][:num_tokens], real_hidden)
    torch.testing.assert_close(indexer.call[1][:num_tokens], expected_q_c)
    torch.testing.assert_close(indexer.call[2][:num_tokens], real_hidden)
    assert indexer.call[3] is indexer_metadata
    assert indexer.call[4] is True
    expected_o_rows = padded_tokens if graph_mode else num_tokens
    torch.testing.assert_close(output_proj.calls[0][0], expected_o_input[:expected_o_rows])
    assert output_proj.calls[0][1] == {}

    if enable_c8:
        sparse_attention.assert_not_called()
        kwargs = quantized_sparse_attention.call_args.kwargs
    else:
        quantized_sparse_attention.assert_not_called()
        kwargs = sparse_attention.call_args.kwargs
    torch.testing.assert_close(kwargs["query"][:num_tokens], expected_query)
    torch.testing.assert_close(kwargs["key"], expected_cache)
    torch.testing.assert_close(kwargs["actual_seq_lengths_query"], torch.tensor([2, 3], dtype=torch.int32))
    torch.testing.assert_close(kwargs["actual_seq_lengths_kv"], torch.tensor([3, 2], dtype=torch.int32))
    assert kwargs["query"].shape[-1] == latent_dim
    assert latent_dim != value_dim
    assert expected_values.shape[-1] == num_heads * value_dim
    assert metadata.smla_metadata is None


@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
@pytest.mark.parametrize("actual_tokens", [0, 1, 3])
@pytest.mark.parametrize("gate_tp_enabled,has_indexer", [(False, True), (True, True), (True, False)])
@pytest.mark.parametrize(
    "dcp_enabled,sharded_decode,global_prefill",
    [(False, False, True), (False, True, False), (True, False, True)],
)
def test_nope_pcp_forward_preserves_collective_rows_on_empty_and_uneven_ranks(
    dcp_enabled, sharded_decode, global_prefill, actual_tokens, graph_mode, gate_tp_enabled, has_indexer
):
    """Run the real forward entry; PCP peers need the same padded row count."""
    impl_cls = AscendSFADCPImpl if dcp_enabled else AscendSFAImpl
    impl = impl_cls.__new__(impl_cls)
    impl._sharded_indexer = False
    impl._local_topk = False
    impl.use_rope = False
    impl.use_pcp = True
    impl._parallel_o_proj = SimpleNamespace(
        batch=lambda **kwargs: nullcontext(), uses_full_weight=False, all_gather_weights=MagicMock()
    )
    impl.qk_rope_head_dim = 0
    impl.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=2))
    impl.is_pcp_decode_sharded = sharded_decode
    impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = False
    impl.q_lora_rank = impl.kv_lora_rank = impl.v_head_dim = 2
    impl.local_num_heads = 1
    impl.preprocess_type = PreprocessType.NATIVE
    impl.g_proj = impl.layerwise_kv_cache_hook = None
    impl.has_indexer = has_indexer
    impl.skip_topk = not has_indexer
    impl.use_index_cache = False
    impl.layer_name = "layer"
    impl._is_mtp_layer = False
    hidden = torch.ones(4, 2)
    metadata = SimpleNamespace(
        cos=None,
        sin=None,
        num_actual_tokens=actual_tokens,
        num_input_tokens=4,
        pcp_partitioned=True,
        slot_mapping=torch.tensor([0, 1, 2, -1]),
        pcp_has_global_prefill=global_prefill,
        attn_state=AscendAttentionState.ChunkedPrefill if global_prefill else AscendAttentionState.DecodeOnly,
        num_prefills=int(global_prefill and actual_tokens > 0),
        cum_query_lens=torch.tensor([actual_tokens]),
        seq_lens=torch.tensor([actual_tokens]),
    )
    if dcp_enabled:
        dcp_metadata = AscendSFADCPMetadata.__new__(AscendSFADCPMetadata)
        dcp_metadata.__dict__.update(vars(metadata))
        dcp_metadata.dcp_context = SimpleNamespace(kv_gather_block_ids=torch.arange(2), gather_context=None)
        metadata = dcp_metadata
    impl._compose_sfa_kv_cache = MagicMock(return_value=(torch.empty(1),))
    impl._get_sfa_kv_slot_mapping = MagicMock(return_value=metadata.slot_mapping)
    impl._get_indexer_attn_metadata = MagicMock(return_value=object())
    impl.fused_qkv_a_proj = MagicMock(return_value=(torch.zeros(4, 4),))
    impl.q_a_layernorm = lambda value: value
    # Cache exchange itself is covered by test_pcp_main_kv_overlap.
    impl.exec_kv = MagicMock(return_value=lambda: (None, torch.zeros(4, 2)))
    impl._q_proj_and_k_up_proj = MagicMock(return_value=(torch.zeros(4, 1, 2), None))
    impl._record_dcp_kv_gather_context = MagicMock()
    impl._prepare_indexer_metadata = MagicMock()
    trace = []
    indices = torch.zeros(4, 1, 1, dtype=torch.int32)

    def indexer(*args, **kwargs):
        trace.append("indexer-vector")
        return indices

    impl.indexer = MagicMock(side_effect=indexer)
    impl._get_indexcache_topk_indices = MagicMock(return_value=indices)

    def sparse_attention(*args):
        trace.append("SFA")
        return torch.ones(4, 2)

    impl._execute_sparse_flash_attention_process = MagicMock(side_effect=sparse_attention)

    def finish_gate():
        trace.append("join-G")
        return torch.zeros(4, 1, 2)

    if gate_tp_enabled:
        impl.g_proj = MagicMock()
        impl.begin_gate = MagicMock(return_value=MagicMock(return_value=finish_gate))
    impl._v_up_proj = lambda value: value
    impl.o_proj = None

    def project_output(value, output):
        trace.append("O-proj")
        output.copy_(value)

    impl._finalize_o_proj = MagicMock(side_effect=project_output)
    with (
        patch.object(
            sparse_mla, "get_forward_context", return_value=SimpleNamespace(cudagraph_runtime_mode=graph_mode)
        ),
        patch.object(sparse_mla, "wait_for_kv_layer_from_connector"),
        patch.object(sparse_mla, "notify_kv_cache_written", create=True) as notify,
        patch.object(sparse_mla, "attention_transfer_window"),
        patch.object(
            sparse_mla, "maybe_save_kv_layer_to_connector", side_effect=lambda *_args: trace.append("save")
        ) as save,
        patch.object(sparse_mla, "flash_attention_gate"),
    ):
        output = torch.empty_like(hidden)
        assert impl.forward("layer", hidden, (), metadata, output) is output
    impl._get_sfa_kv_slot_mapping.assert_called_once_with(metadata)
    assert impl.exec_kv.call_args.args[0].shape[0] == 4
    assert impl.exec_kv.call_args.args[4] is metadata.slot_mapping
    assert impl.exec_kv.call_args.kwargs == {"defer_wait": True}
    assert impl.fused_qkv_a_proj.call_args.args[0].shape[0] == 4
    impl._finalize_o_proj.assert_called_once()
    # PD cache-ready notification is independent of the layer-end Store PUT.
    notify.assert_called_once_with(impl.layer_name)
    save.assert_called_once()
    assert trace[-2:] == ["O-proj", "save"]
    assert impl._finalize_o_proj.call_args.args[0].shape[0] == 4
    if has_indexer:
        assert impl.indexer.call_args.kwargs["compute_topk"] == (actual_tokens > 0)
    else:
        impl.indexer.assert_not_called()
    if gate_tp_enabled:
        assert trace.count("join-G") == 1
        if has_indexer:
            assert trace.index("indexer-vector") < trace.index("join-G")
        if actual_tokens > 0:
            assert trace.index("SFA") < trace.index("join-G")
    assert impl._execute_sparse_flash_attention_process.call_count == int(actual_tokens > 0)
    assert impl._record_dcp_kv_gather_context.call_count == int(dcp_enabled)
    torch.testing.assert_close(output, torch.full_like(output, float(actual_tokens > 0)))


@pytest.mark.parametrize("graph_mode", [CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL])
@pytest.mark.parametrize("gate_tp_enabled", [False, True])
def test_sfa_oproj_tp_aligns_uneven_and_idle_owners(monkeypatch, graph_mode, gate_tp_enabled):
    # In PIECEWISE, rank 2 is idle without metadata, then idle with metadata, then active.
    # FULL supplies metadata on every step.
    steps = [(16, (12, 3, 0)), (8, (2, 7, 0)), (16, (0, 3, 9))]
    group_size, hidden_size, head_dim = 3, 4, 2
    width = group_size * head_dim
    generator = torch.Generator().manual_seed(51)
    weight = torch.randn(hidden_size, width, generator=generator)
    gate_weight = torch.randn(hidden_size, width, generator=generator)
    inputs = [[torch.randn(count, hidden_size, generator=generator) for count in counts] for _, counts in steps]
    collective = CollectiveReference(group_size)
    thread = local()
    monkeypatch.setattr(sparse_mla, "get_forward_context", lambda: thread.context)
    monkeypatch.setattr(ascend_forward_context, "get_forward_context", lambda: thread.context)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_tp_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0)
    )
    monkeypatch.setattr(linear_op, "oproj_tp_enable", lambda: True)
    monkeypatch.setattr(linear_op, "get_otp_group", lambda: thread.group)
    monkeypatch.setattr(
        AscendUnquantizedLinearMethod,
        "apply",
        lambda self, layer, x, bias=None: torch.nn.functional.linear(x, layer.weight, bias),
    )
    for hook in ("wait_for_kv_layer_from_connector", "maybe_save_kv_layer_to_connector"):
        monkeypatch.setattr(sparse_mla, hook, lambda *args: None)
    monkeypatch.setattr(sparse_mla, "attention_transfer_window", nullcontext)

    monkeypatch.setattr(sparse_mla, "flash_attention_gate", lambda values, gate: values.mul_(gate.sigmoid()))
    monkeypatch.setattr(torch.npu, "current_stream", MagicMock())
    monkeypatch.setattr(torch.npu, "Stream", MagicMock())
    monkeypatch.setattr(torch.npu, "stream", lambda _: nullcontext())

    def all_gather(recv, send, group, async_op):
        assert async_op and send.shape == (thread.capacity, hidden_size)
        thread.calls.append("G gather")
        return SimpleNamespace(wait=lambda: recv.copy_(collective.exchange(group.rank_in_group, "gather", send)))

    def all_to_all(recv, send, group, async_op=False):
        if async_op:
            assert send.shape == recv.shape == (thread.capacity * group_size, head_dim)
            thread.calls.append("G all_to_all")

            def wait():
                thread.calls.append("G wait")
                recv.copy_(collective.exchange(group.rank_in_group, "all_to_all", send))

            return SimpleNamespace(wait=wait)
        assert send.shape == recv.shape == (thread.capacity * width,)
        thread.calls.append("O all_to_all")
        recv.copy_(collective.exchange(group.rank_in_group, "all_to_all", send))

    monkeypatch.setattr(linear_op.dist, "all_gather_into_tensor", all_gather)
    monkeypatch.setattr(linear_op.dist, "all_to_all_single", all_to_all)

    @torch.no_grad()
    def worker(rank):
        def reduce_scatter(partial, dim):
            assert dim == 0 and partial.shape == (thread.capacity * group_size, hidden_size)
            thread.calls.append("O reduce_scatter")
            return collective.exchange(rank, "scatter", partial)

        thread.group = SimpleNamespace(world_size=group_size, rank_in_group=rank, reduce_scatter=reduce_scatter)
        thread.group.device_group = thread.group
        o_proj = AscendRowParallelLinear(width, hidden_size, bias=False, prefix="model.layers.0.self_attn.o_proj")
        assert isinstance(o_proj.custom_op, linear_op.OProjRowParallelOp)
        o_proj.weight.copy_(weight.chunk(group_size, dim=1)[rank])

        impl = AscendSFAImpl.__new__(AscendSFAImpl)
        impl.o_proj = o_proj
        impl._parallel_o_proj = None
        impl.is_pcp_decode_sharded = False
        impl.vllm_config = SimpleNamespace(parallel_config=SimpleNamespace(prefill_context_parallel_size=1))
        impl.qk_rope_head_dim = 0
        impl.q_lora_rank = impl.kv_lora_rank = impl.v_head_dim = head_dim
        impl.local_num_heads = group_size
        impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = False
        impl.preprocess_type = PreprocessType.NATIVE
        impl.g_proj = impl.layerwise_kv_cache_hook = None
        if gate_tp_enabled:
            impl.g_proj = _Linear(gate_weight.chunk(group_size, dim=1)[rank])
            impl.begin_gate = _make_dsa_gate_projection(impl.g_proj, thread.group, group_size, head_dim)
        impl.has_indexer = False
        impl.skip_topk = True
        impl.layer_name = "layer"
        impl.fused_qkv_a_proj = lambda x: (x,)
        impl.q_a_layernorm = lambda x: x
        impl.exec_kv = lambda *args: (None, args[0])
        impl._q_proj_and_k_up_proj = lambda q: (q, None)
        impl._get_indexcache_topk_indices = lambda rows: torch.zeros(rows, 1, 1, dtype=torch.int32)
        impl._execute_sparse_flash_attention_process = MagicMock(side_effect=lambda q, *args: q.repeat(1, group_size))
        impl._v_up_proj = lambda x: x

        for step, (capacity, counts) in enumerate(steps):
            count = counts[rank]
            thread.capacity = capacity
            thread.calls = []
            thread.context = SimpleNamespace(
                cudagraph_runtime_mode=graph_mode, additional_kwargs={"max_tokens_across_dp": max(counts)}
            )
            metadata = None
            if count or step > 0 or graph_mode == CUDAGraphMode.FULL:
                metadata = SimpleNamespace(
                    pcp_partitioned=False,
                    cos=None,
                    sin=None,
                    num_actual_tokens=count,
                    slot_mapping=torch.arange(capacity),
                    cum_query_lens=torch.tensor([count]),
                    seq_lens=torch.tensor([count]),
                )
            hidden = torch.nn.functional.pad(inputs[step][rank], (0, 0, 0, capacity - count))
            output = torch.full_like(hidden, 123.0)
            impl._execute_sparse_flash_attention_process.reset_mock()
            assert impl.forward("layer", hidden, (torch.empty(1),), metadata, output) is output
            gate_calls = ["G gather", "G all_to_all", "G wait"] if gate_tp_enabled else []
            assert thread.calls == [*gate_calls, "O all_to_all", "O reduce_scatter"]
            assert impl._execute_sparse_flash_attention_process.call_count == int(count > 0)

            values = hidden[:, :head_dim].repeat(1, group_size)
            if gate_tp_enabled:
                values *= (hidden @ gate_weight).sigmoid()
            expected = torch.nn.functional.linear(values, weight)
            if count and graph_mode == CUDAGraphMode.PIECEWISE:
                expected[count:] = 123.0
            torch.testing.assert_close(output, expected)

    with ThreadPoolExecutor(max_workers=group_size) as executor:
        list(executor.map(worker, range(group_size)))


@pytest.mark.parametrize(
    "scenario,quantized",
    [
        ("mxfp8", True),
        ("block_mxfp8", True),
        ("block_dense", False),
        ("other_scale", False),
        ("eager", None),
        ("no_extension", None),
        ("no_warmup", True),
    ],
)
def test_decode_norm_prepares_input_only_for_compatible_projection(monkeypatch, scenario, quantized):
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.is_kv_consumer = impl.enable_sparse_sfa_c8 = True
    impl.is_kv_producer = False
    impl.preprocess_type = PreprocessType.NATIVE
    impl.use_pcp = False
    mode = CUDAGraphMode.NONE if scenario == "eager" else CUDAGraphMode.FULL_DECODE_ONLY
    impl.vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(cudagraph_mode=mode),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        lora_config=None,
        kernel_config=SimpleNamespace(enable_jit_warmup=scenario != "no_warmup"),
    )
    impl.c8_cache_dtype = torch.float8_e4m3fn
    impl.q_lora_rank, impl.kv_lora_rank = 1536, 512
    impl.qk_rope_head_dim = 0
    impl.q_a_layernorm = SimpleNamespace(weight=torch.ones(1536, dtype=torch.bfloat16), variance_epsilon=1e-5)
    kv_weight = torch.ones(512, dtype=torch.bfloat16)
    impl.kv_a_layernorm = SimpleNamespace(weight=kv_weight, variance_epsilon=1e-6)
    scheme = object.__new__(AscendW8A8MXFP8DynamicLinearMethod)
    scheme.group_size = 32
    scheme.dynamic_mx_quant_scale_alg = (
        DynamicMXQuantScaleAlg.CEIL if scenario == "other_scale" else DynamicMXQuantScaleAlg.MAX_EXPONENT
    )
    if scenario.startswith("block_"):
        block = object.__new__(AscendFp8BlockLinearMethod)
        block.use_mxfp8 = scenario == "block_mxfp8"
        block.mxfp8_method = scheme
        scheme = block
    layer = Glm5NextMLAAttention.__new__(Glm5NextMLAAttention)
    torch.nn.Module.__init__(layer)
    layer.q_lora_rank, layer.qk_rope_head_dim = impl.q_lora_rank, impl.qk_rope_head_dim
    layer.vllm_config = impl.vllm_config
    layer.q_b_proj = SimpleNamespace(quant_method=SimpleNamespace(quant_method=scheme))
    layer.mla_attn = SimpleNamespace(mla_attn=SimpleNamespace(impl=impl, act_dtype=torch.bfloat16))
    hardware = SimpleNamespace(supports=lambda _: True)
    monkeypatch.setattr(sparse_mla, "get_current_hardware_profile", lambda: hardware)
    monkeypatch.setattr(sparse_mla, "is_ascend_tilelang_available", lambda: scenario != "no_extension")
    monkeypatch.setattr(torch.npu, "current_device", lambda: 0)
    factory = MagicMock()
    monkeypatch.setattr(nope_decode_norm, "get_nope_decode_norm", factory)

    finalize_model_weights(layer)
    kernel = impl._decode_norm
    if quantized is None:
        assert kernel is None
        factory.assert_not_called()
    else:
        assert kernel is factory.return_value
        factory.assert_called_once_with(0, 1e-5, 1e-6, quantized)
        assert kernel.register_warmup.call_count == int(scenario != "no_warmup")

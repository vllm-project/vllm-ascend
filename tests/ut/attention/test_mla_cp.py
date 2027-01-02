# SPDX-License-Identifier: Apache-2.0

import unittest
from contextlib import contextmanager
from dataclasses import fields
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config import AttentionConfig, CacheConfig, ParallelConfig, SchedulerConfig, set_current_vllm_config
from vllm.v1.attention.backends.mla.prefill.cpu_sdpa import CPUSDPAMLAPrefillBackend

from tests.ut.attention.utils import BatchSpec, create_common_attn_metadata
from tests.ut.kvpp_utils import layer_name, make_attention_cache_case
from vllm_ascend.attention import mla_v1
from vllm_ascend.attention.attention_v1 import AscendAttentionState
from vllm_ascend.attention.context_parallel import mla_cp
from vllm_ascend.attention.context_parallel.common_cp import CPKVScope
from vllm_ascend.attention.context_parallel.mla_cp import (
    AscendMLADCPDecodeMetadata,
    AscendMlaDCPImpl,
    AscendMlaDCPMetadataBuilder,
    DCPChunkedContextMetadata,
)
from vllm_ascend.attention.mla_v1 import (
    AscendMLADecodeMetadata,
    AscendMLAImpl,
    AscendMLAMetadata,
    AscendMLAMetadataBuilder,
    AscendMLAPrefillMetadata,
    DecodeMLAPreprocessResult,
)
from vllm_ascend.ops.linear import AscendDCPGroupColumnParallelLinear
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.36.0"):
    from vllm.v1.worker import cp_utils  # type: ignore[import-not-found]
else:
    from vllm.v1.worker.gpu import cp_utils


def test_mla_dcp_extends_v1_backend() -> None:
    assert issubclass(AscendMlaDCPImpl, AscendMLAImpl)
    assert issubclass(
        AscendMlaDCPMetadataBuilder,
        AscendMLAMetadataBuilder,
    )
    assert AscendMlaDCPMetadataBuilder.decode_metadata_cls is (AscendMLADCPDecodeMetadata)
    base_fields = {field.name for field in fields(AscendMLADecodeMetadata)}
    dcp_fields = {field.name for field in fields(AscendMLADCPDecodeMetadata)}
    assert {"cp_seq_len", "dcp_mtp_attn_mask"}.isdisjoint(base_fields)
    assert {"cp_seq_len", "dcp_mtp_attn_mask"} <= dcp_fields


@pytest.mark.parametrize("dcp_size", [1, 8])
def test_mla_dcp_passes_runner_v2_cp_compatibility(dcp_size) -> None:
    # vLLM main resolves the DCP group through
    # ``get_dcp_world_size_and_rank`` and computes the LSE capability from
    # its result inside ``__new__``.
    with patch(
        "vllm.distributed.parallel_state.get_dcp_world_size_and_rank",
        return_value=(dcp_size, 0),
    ):
        impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    assert impl.need_to_return_lse_for_decode == (dcp_size > 1)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1,
            decode_context_parallel_size=dcp_size,
            cp_kv_cache_interleave_size=1,
        ),
        speculative_config=None,
    )
    with patch.object(
        cp_utils,
        "get_layers_from_vllm_config",
        return_value={"attention": SimpleNamespace(impl=impl)},
    ):
        cp_utils.check_attention_cp_compatibility(config)


def _decode_builder(size, rank, interleave):
    config, specs, layers = make_attention_cache_case(packed=False)
    name = layer_name(9)
    layer = layers[name]
    config.compilation_config.static_forward_context = {name: layer}
    config.parallel_config = ParallelConfig(
        tensor_parallel_size=size, decode_context_parallel_size=size, cp_kv_cache_interleave_size=interleave
    )
    config.scheduler_config = SchedulerConfig.default_factory(
        max_model_len=128, enable_chunked_prefill=True, max_num_seqs=32, max_num_batched_tokens=256
    )
    config.cache_config = CacheConfig(block_size=specs[name].block_size)
    config.attention_config = AttentionConfig()
    config.model_config.max_model_len = 128
    config.model_config.dtype = torch.bfloat16
    config.model_config.hf_text_config = SimpleNamespace(qk_rope_head_dim=4)
    layer.kv_cache_dtype = config.cache_config.cache_dtype
    layer.q_lora_rank = None
    layer.qk_nope_head_dim = layer.v_head_dim = 8
    layer.impl = SimpleNamespace(num_heads=1, use_mla_rope=False, use_flashmla=False, use_quant_flashmla=False)
    layer.prefill_backend = CPUSDPAMLAPrefillBackend(1, 1.0, 8, 8, 4, 8, config)
    group = SimpleNamespace(world_size=size, rank_in_group=rank)
    with (
        set_current_vllm_config(config),
        patch("vllm_ascend.attention.context_parallel.common_cp.get_dcp_group", return_value=group),
    ):
        return AscendMlaDCPMetadataBuilder(specs[name], [name], config, torch.device("cpu"))


class TestMLADecodeLengths(unittest.TestCase):
    def test_padded_query_rows_have_no_history(self):
        # V1 adds a graph row to query ends. V2 may already have an empty KV row.
        for lengths in ([20], [20, 0]):
            with self.subTest(lengths=lengths):
                seq = torch.tensor(lengths, dtype=torch.int32)
                decode = AscendMLADCPDecodeMetadata(
                    input_positions=torch.arange(4 * len(lengths)),
                    block_table=torch.ones((len(lengths), 2), dtype=torch.int32),
                    seq_lens=seq,
                    max_seq_lens=20,
                    seq_lens_list=lengths,
                    actual_seq_lengths_q=[4, 8],
                )
                local = torch.tensor([11, 0][: len(lengths)], dtype=torch.int32)
                decode.update_dcp_seq_lens_cpu(
                    seq, local, torch.full_like(seq, 4), dcp_size=2, dcp_rank=0, cp_kv_cache_interleave_size=4
                )
                self.assertEqual(decode.cp_seq_len, [11, 0][: len(lengths)])
                self.assertEqual(decode.cp_history_seq_len, [8, 0])
                self.assertEqual(decode.actual_seq_lengths_q, [4, 8])
                self.assertIsNone(decode.dcp_mtp_attn_mask)

    def test_decode_uses_producer_lengths_or_partitions_global_history(self):
        # A producer can supply a length different from the naive partition.
        for size, rank, interleave, seq, queries, supplied, expected, history in (
            (2, 0, 4, [20, 28], [4, 8], [12, 16], [12], [8]),
            (2, 1, 4, [20, 28], [4, 8], [8, 12], [8], [8]),
            (2, 0, 4, [20, 28], [4, 8], [11, 16], [11], [8]),
            (2, 0, 4, [20, 0], [4, 4], None, [12, 0], [8, 0]),
            (2, 1, 4, [20, 0], [4, 4], None, [8, 0], [8, 0]),
            (2, 0, 1, [11, 18], [1, 5], [6, 9], [6], [5]),
            (8, 0, 1, [11] + [18] * 31, [1] + [5] * 31, [2] + [3] * 31, [2], [2]),
        ):
            with self.subTest(size=size, rank=rank, supplied=supplied):
                builder = _decode_builder(size, rank, interleave)
                common = create_common_attn_metadata(BatchSpec(seq, queries), 2, torch.device("cpu"))
                if supplied is not None:
                    common.dcp_local_seq_lens_cpu = torch.tensor(supplied, dtype=torch.int32)
                builder.num_decodes = len(expected)
                builder.num_decode_tokens = sum(queries[: len(expected)])
                builder.num_actual_tokens = sum(queries)
                builder.seq_lens = common.seq_lens
                builder.query_lens = common.query_start_loc_cpu.diff()
                builder.block_table = common.block_table_tensor
                builder.graph_pad_size = -1
                # A reused MTP mask must be detached without overwriting its storage.
                mask = torch.zeros((size, 8, 32), dtype=torch.bool)
                builder.decode_metadata_cls = partial(AscendMLADCPDecodeMetadata, dcp_mtp_attn_mask=mask)
                result = builder.build_decode_metadata(0, common)
                self.assertFalse(mask.any())
                self.assertEqual(result.cp_seq_len, expected)
                self.assertEqual(result.cp_history_seq_len, history)
                self.assertEqual(
                    result.actual_seq_lengths_q, common.query_start_loc_cpu[1 : len(expected) + 1].tolist()
                )
                self.assertIsNone(result.dcp_mtp_attn_mask)
                self.assertEqual(result.seq_lens.tolist(), seq[: len(expected)])
                self.assertEqual(builder.query_lens.tolist(), queries)
                if supplied is not None:
                    self.assertEqual(common.dcp_local_seq_lens_cpu.tolist(), supplied)


def test_mla_dcp_reorg_decode_query_gathers_fused_query() -> None:
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.dcp_size = 2
    impl.kv_lora_rank = 3
    impl.qk_rope_head_dim = 2
    q_nope = torch.arange(6, dtype=torch.float32).reshape(1, 2, 3)
    q_pe = torch.arange(4, dtype=torch.float32).reshape(1, 2, 2)

    group = SimpleNamespace(all_gather=lambda tensor, dim: torch.cat([tensor, tensor + 100], dim=dim))
    impl.dcp_group = group
    gathered_nope, gathered_pe = impl.reorg_decode_q(q_nope, q_pe)

    assert gathered_nope.shape == (1, 4, 3)
    assert gathered_pe.shape == (1, 4, 2)
    torch.testing.assert_close(gathered_nope[:, :2], q_nope)
    torch.testing.assert_close(gathered_pe[:, :2], q_pe)
    torch.testing.assert_close(gathered_nope[:, 2:], q_nope + 100)
    torch.testing.assert_close(gathered_pe[:, 2:], q_pe + 100)


def test_mla_dcp_uses_padded_local_chunk_lengths() -> None:
    padded_lengths = torch.tensor([[4, 2], [1, 0]], dtype=torch.int32)
    chunked = DCPChunkedContextMetadata(
        cu_seq_lens=torch.tensor([0, 2]),
        starts=torch.zeros(1, dtype=torch.int32),
        seq_tot=[6, 1],
        max_seq_lens=[4, 1],
        workspace=torch.empty(0),
        chunk_seq_lens=torch.empty(0, dtype=torch.int32),
        chunk_seq_lens_npu=torch.empty(0, dtype=torch.int32),
        chunk_actual_seq_lengths_kv_list=[[4, 6], [1, 1]],
        padded_chunk_seq_lens_npu=padded_lengths,
    )
    metadata = AscendMLAMetadata(
        num_actual_tokens=2,
        slot_mapping=torch.arange(2),
        query_start_loc=torch.tensor([0, 2]),
        seq_lens=torch.tensor([2]),
        seq_lens_cpu=torch.tensor([2]),
        block_tables=torch.zeros(1, 1, dtype=torch.int32),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        prefill=AscendMLAPrefillMetadata(
            attn_mask=None,
            query_lens=torch.tensor([2]),
            seq_lens=[2],
            context_lens=torch.tensor([0]),
            input_positions=torch.arange(2),
            query_start_loc=torch.tensor([0, 2]),
            block_table=torch.zeros(1, 1, dtype=torch.int32),
            max_query_len=2,
            max_seq_lens=2,
            chunked_context=chunked,
        ),
    )
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)

    torch.testing.assert_close(impl.get_context_seq_len_npu(1, metadata), padded_lengths[1])


@patch(
    "vllm_ascend.attention.context_parallel.mla_cp._EXTRA_CTX",
    SimpleNamespace(is_draft_model=False, is_draft_model_prefill=False, capturing=False),
)
@patch("vllm_ascend.attention.context_parallel.mla_cp.torch_npu.npu_fused_infer_attention_score_v2")
def test_mla_dcp_mixed_cache_hit_batch_uses_decode_bsnd_metadata(mock_fia) -> None:
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.dcp_size = 1
    impl.num_heads = 2
    impl.num_kv_heads = 1
    impl.kv_lora_rank = 3
    impl.qk_rope_head_dim = 2
    impl.scale = 1.0
    impl.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    impl._merge_dcp_attention_output = lambda output, _lse: output
    impl._v_up_proj_batch_major = lambda output: output

    decode = AscendMLADCPDecodeMetadata(
        input_positions=torch.arange(4),
        block_table=torch.ones((1, 2), dtype=torch.int32),
        seq_lens=torch.tensor([20]),
        max_seq_lens=20,
        seq_lens_list=[20],
        cp_seq_len=torch.tensor([10], dtype=torch.int32),
        dcp_mtp_attn_mask=torch.zeros((1, 1, 4, 4)),
    )
    metadata = AscendMLAMetadata(
        num_actual_tokens=102,
        slot_mapping=torch.arange(102),
        query_start_loc=torch.tensor([0, 4, 18, 32, 46, 60, 74, 88, 102]),
        seq_lens=torch.tensor([20, 14, 14, 14, 14, 14, 14, 14]),
        seq_lens_cpu=torch.tensor([20, 14, 14, 14, 14, 14, 14, 14]),
        block_tables=torch.ones((8, 2), dtype=torch.int32),
        num_decodes=1,
        num_decode_tokens=4,
        num_prefills=7,
        query_lens=[4, 14, 14, 14, 14, 14, 14, 14],
        attn_state=AscendAttentionState.PrefillCacheHit,
        decode=decode,
    )

    q_nope = torch.randn(4, 2, 3)
    q_pe = torch.randn(4, 2, 2)
    k_nope = torch.randn(2, 1, 2, 3)
    k_pe = torch.randn(2, 1, 2, 2)
    mock_fia.return_value = (
        torch.randn(1, 4, 2, 3),
        torch.randn(1, 2, 4, 1),
    )

    metadata.causal = False
    impl._forward_decode(
        DecodeMLAPreprocessResult(
            q_nope,
            q_pe,
            k_nope,
            k_pe,
        ),
        2,
        metadata,
    )

    call_args = mock_fia.call_args.args
    call_kwargs = mock_fia.call_args.kwargs
    assert call_args[0].shape == (1, 4, 2, 3)
    assert call_kwargs["input_layout"] == "BSND"
    assert call_kwargs["actual_seq_qlen"] == [4]
    assert call_kwargs["block_table"].shape[0] == 1
    assert call_kwargs["actual_seq_kvlen"].tolist() == [10]


@patch(
    "vllm_ascend.attention.context_parallel.mla_cp._EXTRA_CTX",
    SimpleNamespace(is_draft_model=False, is_draft_model_prefill=False, capturing=False),
)
@patch("vllm_ascend.attention.context_parallel.mla_cp.torch_npu.npu_fused_infer_attention_score_v2")
def test_mla_dcp_uses_native_global_query_heads_for_fia(mock_fia) -> None:
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.dcp_size = 8
    impl.num_heads = 12
    impl.num_kv_heads = 1
    impl.kv_lora_rank = 3
    impl.qk_rope_head_dim = 2
    impl.scale = 1.0
    impl.speculative_config = SimpleNamespace(num_speculative_tokens=3)

    merged = {}

    def merge(output, softmax_lse):
        merged["output_shape"] = output.shape
        merged["softmax_lse_shape"] = softmax_lse.shape
        return output

    impl._merge_dcp_attention_output = merge
    impl._v_up_proj_batch_major = lambda output: output

    decode = AscendMLADCPDecodeMetadata(
        input_positions=torch.arange(4),
        block_table=torch.ones((1, 2), dtype=torch.int32),
        seq_lens=torch.tensor([20]),
        max_seq_lens=20,
        seq_lens_list=[20],
        cp_seq_len=torch.tensor([10], dtype=torch.int32),
        dcp_mtp_attn_mask=torch.zeros((1, 1, 4, 4)),
    )
    metadata = AscendMLAMetadata(
        num_actual_tokens=4,
        slot_mapping=torch.arange(4),
        query_start_loc=torch.tensor([0, 4]),
        seq_lens=torch.tensor([20]),
        seq_lens_cpu=torch.tensor([20]),
        block_tables=torch.ones((1, 2), dtype=torch.int32),
        num_decodes=1,
        num_decode_tokens=4,
        num_prefills=0,
        query_lens=[4],
        attn_state=AscendAttentionState.DecodeOnly,
        decode=decode,
    )

    q_nope = torch.randn(4, 96, 3)
    q_pe = torch.randn(4, 96, 2)
    k_nope = torch.randn(2, 1, 2, 3)
    k_pe = torch.randn(2, 1, 2, 2)
    mock_fia.return_value = (
        torch.randn(1, 4, 96, 3),
        torch.randn(1, 96, 4, 1),
    )

    metadata.causal = False
    impl._forward_decode(
        DecodeMLAPreprocessResult(
            q_nope,
            q_pe,
            k_nope,
            k_pe,
        ),
        2,
        metadata,
    )

    call_args = mock_fia.call_args.args
    call_kwargs = mock_fia.call_args.kwargs
    assert call_args[0].shape == (1, 4, 96, 3)
    assert call_kwargs["query_rope"].shape == (1, 4, 96, 2)
    assert call_kwargs["num_query_heads"] == 96
    assert merged["output_shape"] == (4, 96, 3)
    assert merged["softmax_lse_shape"] == (4, 96, 1)


@pytest.fixture
def fia_v2_boundary(monkeypatch):
    """Model the v2 schema and LSE outputs without accepting legacy kwargs."""
    calls = []
    workspace_calls = []

    def fia(
        query,
        key,
        value,
        *,
        query_rope,
        key_rope,
        num_query_heads,
        num_key_value_heads,
        input_layout,
        atten_mask,
        sparse_mode,
        softmax_scale,
        actual_seq_qlen,
        actual_seq_kvlen,
        return_softmax_lse,
        block_table=None,
        block_size=0,
        workspace=None,
        out=None,
    ):
        assert return_softmax_lse is True
        assert value is key
        assert num_key_value_heads == 1
        assert softmax_scale == 0.5
        lse_shape: tuple[int, ...]
        if input_layout == "TND":
            lse_shape = (query.shape[0], num_query_heads, 1)
        else:
            seq_len = query.shape[1] if input_layout == "BSND" else query.shape[2]
            lse_shape = (query.shape[0], num_query_heads, seq_len, 1)
        calls.append(
            SimpleNamespace(
                query=query,
                key=key,
                query_rope=query_rope,
                key_rope=key_rope,
                num_query_heads=num_query_heads,
                input_layout=input_layout,
                atten_mask=atten_mask,
                sparse_mode=sparse_mode,
                actual_seq_qlen=actual_seq_qlen,
                actual_seq_kvlen=actual_seq_kvlen,
                block_table=block_table,
                block_size=block_size,
                workspace=workspace,
                out=out,
            )
        )
        if out is not None:
            assert tuple(out[0].shape) == tuple(query.shape)
            assert tuple(out[1].shape) == lse_shape
            assert out[1].dtype == torch.float32
            out[0].fill_(1)
            out[1].zero_()
            return tuple(out)
        return torch.ones_like(query), torch.zeros(lse_shape, dtype=torch.float32)

    def get_workspace(*args, **kwargs):
        fia(*args, **kwargs)
        workspace_calls.append(calls.pop())
        return torch.empty(128, dtype=torch.uint8)

    monkeypatch.setattr(fia, "out", fia, raising=False)
    monkeypatch.setattr(mla_cp.torch_npu, "npu_fused_infer_attention_score_v2", fia)
    monkeypatch.setattr(
        mla_cp.torch_npu, "_npu_fused_infer_attention_score_v2_get_max_workspace", get_workspace, raising=False
    )
    monkeypatch.setattr(
        mla_cp.torch_npu,
        "npu_fused_infer_attention_score",
        Mock(side_effect=AssertionError("DCP decode must use FIA v2")),
    )
    return SimpleNamespace(calls=calls, workspace_calls=workspace_calls)


@pytest.fixture
def mla_fia_graph(monkeypatch):
    graph = SimpleNamespace(resources={}, tasks=[])

    def get_resource(key, factory):
        if key not in graph.resources:
            graph.resources[key] = factory()
        return graph.resources[key]

    def register(operation, kwargs, provider):
        graph.tasks.append((kwargs, provider))
        operation(**kwargs)

    monkeypatch.setattr(mla_cp, "get_capture_resource", get_resource)
    monkeypatch.setattr(mla_cp, "register_task", register)
    return graph


def _make_page_strided_mla_cache():
    # Both components start inside a larger backing allocation, as with
    # component-major hybrid pages. The leading stride includes page padding.
    raw = torch.arange(64, dtype=torch.float32)
    nope = raw.as_strided((2, 2, 1, 4), (24, 4, 4, 1), storage_offset=3)
    rope = raw.as_strided((2, 2, 1, 2), (24, 2, 2, 1), storage_offset=11)
    return nope, rope


def _assert_cache_view_preserved(actual, original):
    assert actual.untyped_storage().data_ptr() == original.untyped_storage().data_ptr()
    assert actual.storage_offset() == original.storage_offset()
    assert actual.stride(0) == original.stride(0)
    assert not actual.is_contiguous()
    torch.testing.assert_close(actual, original.view(actual.shape))


@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "capture"])
@pytest.mark.parametrize("layout", ["BNSD", "BSND"])
def test_mla_dcp_fia_v2_preserves_strided_cache_and_lse(monkeypatch, fia_v2_boundary, mla_fia_graph, capturing, layout):
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.layer_name = "model.layers.0.self_attn.attn"
    impl.num_heads = 2
    impl.num_kv_heads = 1
    impl.kv_lora_rank = 4
    impl.qk_rope_head_dim = 2
    impl.scale = 0.5
    impl.speculative_config = object() if layout == "BSND" else None
    impl._v_up_proj_batch_major = lambda output: output
    merged = []

    def merge(output, lse):
        assert output.shape == (2, 2, 4)
        assert lse.shape == (2, 2, 1)
        assert lse.dtype == torch.float32
        merged.append(lse)
        return output

    impl._merge_dcp_attention_output = merge
    num_decodes = 1 if layout == "BSND" else 2
    query_lens = [2] if layout == "BSND" else [1, 1]
    decode = AscendMLADCPDecodeMetadata(
        input_positions=torch.arange(2),
        block_table=torch.zeros((num_decodes, 2), dtype=torch.int32),
        seq_lens=torch.tensor([4] * num_decodes),
        max_seq_lens=4,
        seq_lens_list=[4] * num_decodes,
        cp_seq_len=[4] * num_decodes,
    )
    metadata = SimpleNamespace(
        external_flashmla=None,
        causal=False,
        decode=decode,
        attn_state=AscendAttentionState.DecodeOnly,
        num_decodes=num_decodes,
        query_lens=query_lens,
    )
    monkeypatch.setattr(
        mla_cp,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=capturing, is_draft_model=False, is_draft_model_prefill=False),
    )
    nope, rope = _make_page_strided_mla_cache()
    fused_query = torch.randn(2, 2, 6)
    q_nope, q_pe = fused_query.split([4, 2], dim=-1)
    result = impl._forward_decode(DecodeMLAPreprocessResult(q_nope, q_pe, nope, rope), 2, metadata)

    assert result.shape == (2, 2, 4)
    assert len(merged) == 1
    assert len(fia_v2_boundary.calls) == 1
    assert len(fia_v2_boundary.workspace_calls) == int(capturing)
    for call in fia_v2_boundary.calls + fia_v2_boundary.workspace_calls:
        _assert_cache_view_preserved(call.key, nope)
        _assert_cache_view_preserved(call.key_rope, rope)
        assert call.query.is_contiguous()
        assert call.query_rope.untyped_storage().data_ptr() == fused_query.untyped_storage().data_ptr()
        assert call.query_rope.storage_offset() == q_pe.storage_offset()
        assert call.input_layout == layout
        assert call.num_query_heads == 2
        assert call.actual_seq_qlen == (query_lens if layout == "BSND" else None)
        assert call.actual_seq_kvlen == decode.cp_seq_len
        assert call.block_table is decode.block_table
        assert call.block_size == 2
    call = fia_v2_boundary.calls[0]
    if capturing:
        assert call.workspace is next(iter(mla_fia_graph.resources.values()))
        assert call.out is not None
        assert len(mla_fia_graph.tasks) == 1
        assert mla_fia_graph.tasks[0][1].layer_name == (impl.layer_name, CPKVScope.FULL)
    else:
        assert call.out is None
        assert not mla_fia_graph.tasks


@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "capture"])
@pytest.mark.parametrize("scope", [CPKVScope.HISTORY, CPKVScope.CURRENT])
def test_mla_dcp_split_fia_v2_returns_lse(monkeypatch, fia_v2_boundary, mla_fia_graph, capturing, scope):
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.num_kv_heads = 1
    impl.scale = 0.5
    impl.layer_name = "model.layers.0.self_attn.attn"
    monkeypatch.setattr(
        mla_cp,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=capturing, is_draft_model=False, is_draft_model_prefill=False),
    )
    q_nope, q_pe = torch.randn(2, 2, 4), torch.randn(2, 2, 2)
    if scope is CPKVScope.HISTORY:
        nope, rope = _make_page_strided_mla_cache()
        key, key_rope = nope.view(2, 1, 2, 4), rope.view(2, 1, 2, 2)
        block_table, block_size = torch.zeros(1, 2, dtype=torch.int32), 2
        mask, sparse_mode, kv_lengths = None, 0, [4]
    else:
        key, key_rope = torch.randn(2, 1, 4), torch.randn(2, 1, 2)
        block_table, block_size = None, 0
        mask, sparse_mode, kv_lengths = torch.zeros(2, 2, dtype=torch.bool), 3, [2]

    output, lse = impl._run_dcp_mtp_split_attention_op(
        q_nope,
        q_pe,
        key,
        key_rope,
        attn_mask=mask,
        sparse_mode=sparse_mode,
        block_table=block_table,
        block_size=block_size,
        actual_seq_lengths=[2],
        actual_seq_lengths_kv=kv_lengths,
        attention_kind=scope,
    )

    assert output.shape == (2, 2, 4)
    assert lse.shape == (2, 2, 1)
    assert lse.dtype == torch.float32
    assert len(fia_v2_boundary.calls) == 1
    call = fia_v2_boundary.calls[0]
    assert call.key is key and call.key_rope is key_rope
    assert call.input_layout == "TND"
    assert call.actual_seq_qlen == [2]
    assert call.actual_seq_kvlen == kv_lengths
    assert call.block_table is block_table
    assert call.block_size == block_size
    assert call.atten_mask is mask
    assert call.sparse_mode == sparse_mode
    if scope is CPKVScope.HISTORY:
        _assert_cache_view_preserved(call.key, nope)
        _assert_cache_view_preserved(call.key_rope, rope)
    if capturing:
        assert call.workspace is next(iter(mla_fia_graph.resources.values()))
        params, provider = mla_fia_graph.tasks[0]
        assert provider.layer_name == (impl.layer_name, scope)
        assert params["key"] is key
        assert params["key_rope"] is key_rope
    else:
        assert call.out is None
        assert not mla_fia_graph.tasks


@pytest.mark.parametrize(
    "use_spec_decode,is_draft,is_prefill,query_ends,expected",
    [
        pytest.param(True, False, False, [1, 2], True, id="speculative-target"),
        pytest.param(True, True, False, [1, 2], False, id="draft-decode"),
        pytest.param(True, True, False, [2, 3], True, id="multi-token-draft"),
        pytest.param(False, True, True, [1, 2], True, id="draft-prefill"),
        pytest.param(False, False, False, [1, 2], False, id="decode"),
        pytest.param(False, False, False, [1, 4], True, id="multi-token-decode"),
    ],
)
def test_mla_split_selection_matches_shared_policy(use_spec_decode, is_draft, is_prefill, query_ends, expected):
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.speculative_config = object() if use_spec_decode else None
    metadata = SimpleNamespace(
        external_flashmla=None, causal=True, decode=SimpleNamespace(actual_seq_lengths_q=query_ends)
    )
    with patch(
        "vllm_ascend.attention.context_parallel.mla_cp._EXTRA_CTX",
        SimpleNamespace(is_draft_model=is_draft, is_draft_model_prefill=is_prefill, capturing=True),
    ):
        assert impl._decode_requires_current_kv(metadata) is expected


# PCP ranks are a subset of the physical DCP group.
@pytest.mark.parametrize(
    "dcp_size,dcp_rank,pcp_size",
    [(1, 0, 1), (2, 0, 1), (2, 1, 1), (16, 15, 1), (2, 0, 2), (2, 1, 2), (16, 15, 2)],
)
@pytest.mark.parametrize("history_dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_split_decode_packs_on_main_overlapping_current_attention(dcp_size, dcp_rank, history_dtype, pcp_size):
    import vllm_ascend.attention.context_parallel.mla_cp as mla_cp

    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.use_quant_flashmla = False
    impl.scale = 0.5
    impl.speculative_config = None
    impl.num_heads = 2
    impl.num_kv_heads = 1
    impl.kv_lora_rank = 4
    impl.qk_rope_head_dim = 2
    impl.dcp_size = dcp_size
    impl.dcp_rank = dcp_rank
    impl.dcp_device_group = object()
    impl.dcp_group = SimpleNamespace(unique_name="dcp-test")
    tp_size = dcp_size // pcp_size
    tp_rank = dcp_rank % tp_size
    impl.pcp_group = SimpleNamespace(world_size=pcp_size, unique_name="pcp-test")
    impl.tp_group = SimpleNamespace(world_size=tp_size, rank_in_group=tp_rank, unique_name="tp-test")
    query_head_count = impl.num_heads * tp_size
    q_nope = torch.arange(2 * query_head_count * 4).float().view(2, query_head_count, 4)
    q_pe = torch.zeros(2, query_head_count, 2)
    current_k = torch.ones(2, 1, 4)
    current_pe = torch.ones(2, 1, 2)
    decode = AscendMLADCPDecodeMetadata(
        input_positions=torch.arange(2),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        seq_lens=torch.tensor([4]),
        max_seq_lens=4,
        seq_lens_list=[4],
        actual_seq_lengths_q=[2],
        cp_history_seq_len=[2],
    )
    decode.attn_mask = torch.zeros(2, 2, dtype=torch.bool)
    history_output = torch.ones(2, query_head_count, 4, dtype=history_dtype)
    history_lse = torch.zeros(2, query_head_count, 1)
    current_output = torch.full((2, 2, 4), 3.0)
    current_lse = torch.zeros(2, 2, 1)
    transferred = torch.ones(dcp_size, 2, 2, 5)
    transferred[..., 4] = 0.0
    transferred[:, :, 1, :4] = float("nan")
    transferred[:, :, 1, 4] = -torch.inf
    current_lse[1] = torch.inf
    current_output[1] = float("nan")
    expected = torch.full((2, 2, 4), (dcp_size + 3.0) / (dcp_size + 1.0))
    expected[1] = 0.0
    events: list[object] = []
    active = ["main"]
    main = Mock()
    attn = Mock()

    def record_history_ready() -> str:
        events.append("history_ready")
        return "ready"

    def record_attn_done() -> str:
        events.append("attn_done")
        return "done"

    main.record_event.side_effect = record_history_ready
    attn.wait_event.side_effect = lambda event: events.append(("attn_wait", event))
    attn.record_event.side_effect = record_attn_done
    main.wait_event.side_effect = lambda event: events.append(("main_wait", event))

    @contextmanager
    def on_stream(stream):
        assert stream is attn
        active[0] = "attn"
        yield
        active[0] = "main"

    def attention(q, q_rope, k, k_rope, **kwargs):
        expected_stream = "main" if kwargs["attention_kind"] == CPKVScope.HISTORY else "attn"
        assert active[0] == expected_stream
        events.append(kwargs["attention_kind"])
        if kwargs["attention_kind"] == CPKVScope.HISTORY:
            torch.testing.assert_close(q, q_nope)
            torch.testing.assert_close(q_rope, q_pe)
            assert kwargs["actual_seq_lengths_kv"] == [2]
            assert kwargs["actual_seq_lengths"] == [2]
            assert kwargs["block_table"] is decode.block_table
            assert kwargs["block_size"] == 2
            assert kwargs["attn_mask"] is None
            assert kwargs["sparse_mode"] == 0
            return history_output, history_lse
        start = (tp_rank if pcp_size > 1 else dcp_rank) * impl.num_heads
        torch.testing.assert_close(q, q_nope[:, start : start + impl.num_heads])
        torch.testing.assert_close(q_rope, q_pe[:, start : start + impl.num_heads])
        torch.testing.assert_close(k, current_k)
        torch.testing.assert_close(k_rope, current_pe)
        assert kwargs["actual_seq_lengths"] == [2]
        assert kwargs["actual_seq_lengths_kv"] == [2]
        assert kwargs["attn_mask"] is decode.attn_mask
        assert kwargs["block_size"] == 0
        assert kwargs["block_table"] is None
        assert kwargs["sparse_mode"] == 3
        return current_output, current_lse

    def communicate(out, lse, size, scatter_dim, group_name, pcp_group_name=None, defer_combine=False):
        assert active[0] == "main"
        assert out is history_output and lse is history_lse
        assert size == tp_size and scatter_dim == 1 and defer_combine
        if pcp_size > 1:
            assert group_name == "tp-test" and pcp_group_name == "pcp-test"
        else:
            assert group_name == ("dcp-test" if dcp_size > 1 else "")
            assert pcp_group_name is None
        events.append("history_collective")
        return transferred

    def merge(partials, head_dim, scatter_dim, local_output, local_lse):
        assert active[0] == "main"
        assert events[-1] == ("main_wait", "done")
        assert partials is transferred
        assert head_dim == 4 and scatter_dim == 1
        assert local_output is current_output and local_lse is current_lse
        events.append("merge")
        # Independent reference counts every history rank and current KV once.
        history = partials.transpose(1, 2)
        lses = torch.cat((history[..., 4:], local_lse.unsqueeze(0)), dim=0)
        values = torch.cat((history[..., :4], local_output.unsqueeze(0)), dim=0)
        valid = torch.isfinite(lses)
        weights = torch.softmax(lses.masked_fill(~valid, -torch.inf), dim=0)
        weights = torch.nan_to_num(weights, nan=0.0)
        return (torch.where(valid, values, 0.0) * weights).sum(0)

    impl._run_dcp_mtp_split_attention_op = attention
    impl._v_up_proj_batch_major = Mock(side_effect=lambda x: x)
    with (
        patch.object(
            mla_cp,
            "_EXTRA_CTX",
            SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False),
        ),
        patch.object(mla_cp, "cp_decode_comm_stream", return_value=attn),
        patch.object(torch.npu, "current_stream", return_value=main),
        patch.object(torch.npu, "stream", side_effect=on_stream),
        patch.object(torch.Tensor, "record_stream", autospec=True) as record_stream,
        patch("torch.ops.vllm.dcp_a2a_fused", side_effect=communicate) as history_update,
        patch.object(mla_cp, "fused_dcp_lse_combine", side_effect=merge) as update,
        patch("torch_npu.npu_attention_update", side_effect=AssertionError("unexpected NPU update")),
    ):
        metadata = SimpleNamespace(external_flashmla=None, decode=decode, causal=True)
        assert impl._decode_requires_current_kv(metadata)
        assert not AscendMLAImpl.__new__(AscendMLAImpl)._decode_requires_current_kv(metadata)
        actual = impl._forward_decode(
            DecodeMLAPreprocessResult(
                ql_nope=q_nope,
                q_pe=q_pe,
                k_nope=torch.zeros(1, 1, 2, 4),
                k_pe=torch.zeros(1, 1, 2, 2),
                current_k_nope=current_k,
                current_k_pe=current_pe,
            ),
            2,
            metadata,
        )
    torch.testing.assert_close(actual, expected)
    history_update.assert_called_once()
    update.assert_called_once()
    assert record_stream.call_count == 7
    assert events == [
        CPKVScope.HISTORY,
        "history_ready",
        ("attn_wait", "ready"),
        CPKVScope.CURRENT,
        "attn_done",
        "history_collective",
        ("main_wait", "done"),
        "merge",
    ]


class TestMLADCPQReplication(unittest.TestCase):
    @staticmethod
    def _make_impl(dcp=2, rank=0):
        impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
        impl.num_heads = 2
        impl.dcp_size = dcp
        impl.dcp_rank = rank
        impl.use_dcp = dcp > 1
        impl.use_pcp = False
        impl.is_pcp_decode_sharded = False
        impl.speculative_config = None
        impl.dcp_q_replicate_enabled = True
        impl.q_projection_heads = 2 * dcp
        impl.qk_nope_head_dim = 3
        impl.qk_rope_head_dim = 2
        impl.qk_head_dim = 5
        impl.kv_lora_rank = 2
        impl.v_head_dim = 3
        impl.num_kv_heads = 1
        impl.enable_mlapo = impl.fa_quant_layer = False
        impl.use_mla_rope = False
        return impl

    def test_direct_and_low_rank_preprocess_projects_prefill_and_decode_separately(self):
        for q_rank in (None, 4):
            with self.subTest(q_rank=q_rank):
                self._check_split_projection(q_rank)

    def _check_split_projection(self, q_rank):
        dcp, rank = 2, 1
        decode_tokens, prefill_tokens = 4, 3
        torch.manual_seed(31)
        impl = self._make_impl(dcp=dcp, rank=rank)
        impl.layerwise_kv_cache_hook = None
        num_tokens = decode_tokens + prefill_tokens
        hidden = torch.randn(num_tokens, 6)
        kv = torch.randn(num_tokens, 4)
        impl.q_lora_rank = q_rank
        impl.fused_qkv_a_proj = (lambda x: (torch.cat((x[:, :4], kv), -1),)) if q_rank else None
        impl.q_a_layernorm = lambda x: x * 2
        impl.kv_a_proj_with_mqa = lambda x: (kv,)
        q_c = hidden if q_rank is None else hidden[:, :4] * 2
        weight = torch.randn(impl.q_projection_heads * 5, q_c.shape[-1])

        class Projection:
            group_size = dcp
            rank_in_group = rank
            _local_view = AscendDCPGroupColumnParallelLinear._local_view

            def __call__(self, x):
                return project(x)

        project = Mock(side_effect=lambda x: (torch.nn.functional.linear(x, weight),))
        impl.q_proj = Projection()
        impl.W_UK_T = torch.randn(impl.q_projection_heads, 3, 2)
        impl.rope_single = lambda x, cos, sin: x
        impl._dcp_all_gather_fragments = Mock(side_effect=AssertionError("Unexpected Q gather"))
        impl.exec_kv_decode = Mock(return_value=tuple(torch.zeros(decode_tokens, 1, 2) for _ in range(4)))
        impl.exec_kv_prefill = Mock(return_value=(torch.zeros(prefill_tokens, 1, 2), torch.zeros(prefill_tokens, 2)))
        impl.kv_b_proj = lambda x: (torch.zeros(prefill_tokens, 12),)
        impl._get_num_prefill_kv_tokens = lambda _: prefill_tokens
        metadata = SimpleNamespace(
            external_flashmla=None,
            causal=True,
            num_decodes=2,
            num_prefills=1,
            num_decode_tokens=decode_tokens,
            num_actual_tokens=num_tokens,
            slot_mapping=torch.arange(num_tokens),
            decode=SimpleNamespace(cos=None, sin=None, actual_seq_lengths_q=[1, 4]),
            prefill=SimpleNamespace(cos=None, sin=None),
        )
        with (
            patch.object(mla_cp, "_EXTRA_CTX", SimpleNamespace(is_draft_model=False, is_draft_model_prefill=False)),
            patch.object(mla_v1, "wait_for_kv_layer_from_connector"),
            patch.object(mla_v1, "notify_kv_cache_written"),
        ):
            decode, prefill, _ = impl._mla_preprocess("layer", hidden, None, metadata)
        expected_inputs = [q_c[:decode_tokens], q_c[decode_tokens:num_tokens]]
        self.assertEqual(project.call_count, 2)
        for actual_call, expected_input in zip(project.call_args_list, expected_inputs):
            torch.testing.assert_close(actual_call.args[0], expected_input)
        projected = torch.nn.functional.linear(q_c, weight).view(num_tokens, impl.q_projection_heads, 5)
        expected = torch.einsum("thp,hpl->thl", projected[:decode_tokens, :, :3], impl.W_UK_T)
        torch.testing.assert_close(decode.ql_nope, expected)
        torch.testing.assert_close(decode.q_pe, projected[:decode_tokens, :, 3:])
        self.assertIs(impl.exec_kv_decode.call_args.kwargs["return_current_kv"], True)
        torch.testing.assert_close(impl.exec_kv_decode.call_args.args[0], kv[:decode_tokens])
        local = projected[decode_tokens:num_tokens, rank * 2 : (rank + 1) * 2]
        torch.testing.assert_close(prefill.q_nope, local[..., :3])
        torch.testing.assert_close(prefill.q_pe, local[..., 3:])
        torch.testing.assert_close(
            impl.exec_kv_prefill.call_args.args[4], metadata.slot_mapping[decode_tokens:num_tokens]
        )
        impl._dcp_all_gather_fragments.assert_not_called()


@pytest.mark.parametrize("capturing", [False, True], ids=["eager", "capture"])
def test_mla_dcp_decode_pads_padded_physical_kv_cache(monkeypatch, fia_v2_boundary, mla_fia_graph, capturing):
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.layer_name = "model.layers.0.self_attn.attn"
    impl.num_heads = 2
    impl.num_kv_heads = 1
    impl.kv_lora_rank = 4
    impl.kv_cache_lora_rank = 8
    impl.qk_rope_head_dim = 2
    impl.scale = 0.5
    impl.speculative_config = None
    impl._v_up_proj_batch_major = lambda output: output
    merged = []

    def merge(output, lse):
        assert output.shape == (2, 2, 8)
        assert lse.shape == (2, 2, 1)
        merged.append(output)
        return output

    impl._merge_dcp_attention_output = merge
    decode = AscendMLADCPDecodeMetadata(
        input_positions=torch.arange(2),
        block_table=torch.zeros((2, 2), dtype=torch.int32),
        seq_lens=torch.tensor([4, 4]),
        max_seq_lens=4,
        seq_lens_list=[4, 4],
        cp_seq_len=[4, 4],
    )
    metadata = SimpleNamespace(
        external_flashmla=None,
        causal=False,
        decode=decode,
        attn_state=AscendAttentionState.DecodeOnly,
        num_decodes=2,
        query_lens=[1, 1],
    )
    monkeypatch.setattr(
        mla_cp,
        "_EXTRA_CTX",
        SimpleNamespace(capturing=capturing, is_draft_model=False, is_draft_model_prefill=False),
    )
    q_nope, q_pe = torch.randn(2, 2, 6).split([4, 2], dim=-1)
    cache_nope = torch.randn(2, 1, 2, 8)
    cache_rope = torch.randn(2, 1, 2, 2)
    result = impl._forward_decode(DecodeMLAPreprocessResult(q_nope, q_pe, cache_nope, cache_rope), 2, metadata)

    assert result.shape == (2, 2, 4)
    assert len(merged) == 1
    for call in fia_v2_boundary.calls + fia_v2_boundary.workspace_calls:
        # The cache is reshaped at its physical width, without changing the block count.
        assert call.key.shape == (2, 1, 2, 8)
        torch.testing.assert_close(call.key, cache_nope)
        assert call.key.untyped_storage().data_ptr() == cache_nope.untyped_storage().data_ptr()
        # The absorbed query is zero-padded from the semantic to the physical rank.
        assert call.query.shape == (2, 2, 1, 8)
        torch.testing.assert_close(call.query[..., 0, :4], q_nope)
        assert torch.count_nonzero(call.query[..., 4:]) == 0
    torch.testing.assert_close(result, torch.ones(2, 2, 4))


def test_mla_dcp_decode_rejects_nope_cache_width_mismatch():
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.num_kv_heads = 1
    impl.kv_lora_rank = 4
    impl.kv_cache_lora_rank = 8

    # An 8-wide cache viewed as blocks of width 4 must fail instead of doubling the blocks.
    with pytest.raises(ValueError, match="NoPE KV cache of width 8, expected 4"):
        impl._view_dcp_decode_nope_cache(torch.zeros(3, 1, 2, 8), 2, 4)
    with pytest.raises(ValueError, match="NoPE KV cache of width 4, expected 8"):
        impl._view_dcp_decode_nope_cache(torch.zeros(3, 1, 2, 4), 2, 8)
    # Extra elements that do not belong to any block must fail instead of adding blocks.
    with pytest.raises(ValueError, match="does not hold 3 blocks"):
        impl._view_dcp_decode_nope_cache(torch.zeros(3, 2, 2, 8), 2, 8)
    # Both the paged [num_blocks, heads, block_size, rank] and the token-major
    # [num_blocks * block_size, heads, rank] layouts are accepted.
    assert impl._view_dcp_decode_nope_cache(torch.zeros(3, 1, 2, 8), 2, 8).shape == (3, 1, 2, 8)
    assert impl._view_dcp_decode_nope_cache(torch.zeros(6, 1, 8), 2, 8).shape == (3, 1, 2, 8)


def _split_decode_impl(cache_rank: int) -> AscendMlaDCPImpl:
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.use_quant_flashmla = False
    impl.scale = 0.5
    impl.speculative_config = None
    impl.num_heads = 2
    impl.num_kv_heads = 1
    impl.kv_lora_rank = 4
    impl.kv_cache_lora_rank = cache_rank
    impl.qk_rope_head_dim = 2
    impl.dcp_size = 1
    impl.dcp_rank = 0
    impl.dcp_device_group = object()
    impl.dcp_group = SimpleNamespace(unique_name="dcp-test")
    impl.tp_group = SimpleNamespace(world_size=1, rank_in_group=0, unique_name="tp-test")
    return impl


@pytest.mark.parametrize(
    ("cache_rank", "current_rank", "layout"),
    [
        pytest.param(4, 4, "TND", id="unpadded"),
        pytest.param(8, 4, "TND", id="padded-physical-cache"),
        pytest.param(8, 8, "TND", id="already-padded-current-kv"),
        pytest.param(8, 4, "flat", id="flat-semantic-current-kv"),
        pytest.param(8, 4, "BNSD", id="unfused-writer-current-kv"),
        pytest.param(8, 8, "BNSD", id="bnsd-physical-current-kv"),
        pytest.param(4, 4, "BNSD", id="bnsd-unpadded-current-kv"),
    ],
)
def test_mla_dcp_split_decode_pads_padded_physical_kv_cache(monkeypatch, cache_rank, current_rank, layout):
    num_tokens, block_size = 2, 2
    impl = _split_decode_impl(cache_rank)
    q_nope = torch.randn(num_tokens, impl.num_heads, 4)
    q_pe = torch.randn(num_tokens, impl.num_heads, 2)
    cache_k_nope = torch.randn(3, 1, block_size, cache_rank)
    cache_k_pe = torch.randn(3, 1, block_size, 2)
    current_k_nope = torch.nn.functional.pad(torch.randn(num_tokens, 1, 4), (0, current_rank - 4))
    current_k_pe = torch.randn(num_tokens, 1, 2)
    if layout == "flat":
        current_k_nope = current_k_nope.flatten(1)
    elif layout == "BNSD":
        # exec_kv_decode sets S=1. Only the paged write flattens the current KV to TND.
        current_k_nope = current_k_nope.unsqueeze(2)
        current_k_pe = current_k_pe.unsqueeze(2)
    decode = AscendMLADCPDecodeMetadata(
        input_positions=torch.arange(num_tokens),
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        seq_lens=torch.tensor([4]),
        max_seq_lens=4,
        seq_lens_list=[4],
        actual_seq_lengths_q=[num_tokens],
        cp_history_seq_len=[2],
    )
    decode.attn_mask = torch.zeros(num_tokens, num_tokens, dtype=torch.bool)
    combined = torch.randn(num_tokens, impl.num_heads, cache_rank)
    seen = {}

    def attention(q, q_rope, k, k_rope, **kwargs):
        seen[kwargs["attention_kind"]] = (q, k)
        return torch.ones(q.shape[0], q.shape[1], cache_rank), torch.zeros(q.shape[0], q.shape[1], 1)

    main, attn = Mock(), Mock()
    main.record_event.side_effect = lambda: "ready"
    attn.record_event.side_effect = lambda: "done"

    @contextmanager
    def on_stream(stream):
        yield

    monkeypatch.setattr(impl, "_run_dcp_mtp_split_attention_op", attention)
    monkeypatch.setattr(impl, "_merge_dcp_attention_output", lambda out, lse, **kwargs: "history")
    monkeypatch.setattr(impl, "_v_up_proj_batch_major", lambda output: output)
    combine = Mock(side_effect=lambda *args, **kwargs: combined)
    monkeypatch.setattr(mla_cp, "fused_dcp_lse_combine", combine)
    monkeypatch.setattr(mla_cp, "cp_decode_comm_stream", lambda: attn)
    monkeypatch.setattr(
        mla_cp, "_EXTRA_CTX", SimpleNamespace(capturing=False, is_draft_model=False, is_draft_model_prefill=False)
    )
    monkeypatch.setattr(torch.npu, "current_stream", lambda: main)
    monkeypatch.setattr(torch.npu, "stream", on_stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)

    metadata = SimpleNamespace(external_flashmla=None, decode=decode, causal=True)
    result = impl._forward_decode(
        DecodeMLAPreprocessResult(
            ql_nope=q_nope,
            q_pe=q_pe,
            k_nope=cache_k_nope,
            k_pe=cache_k_pe,
            current_k_nope=current_k_nope,
            current_k_pe=current_k_pe,
        ),
        block_size,
        metadata,
    )

    history_q, history_k = seen[CPKVScope.HISTORY]
    current_q, current_k = seen[CPKVScope.CURRENT]
    for query, key in ((history_q, history_k), (current_q, current_k)):
        assert query.shape == (num_tokens, impl.num_heads, cache_rank)
        torch.testing.assert_close(query[..., :4], q_nope)
        assert torch.count_nonzero(query[..., 4:]) == 0
        assert key.shape[-1] == cache_rank
    assert history_k.shape == (3, 1, block_size, cache_rank)
    torch.testing.assert_close(history_k, cache_k_nope)
    assert current_k.shape == (num_tokens, 1, cache_rank)
    torch.testing.assert_close(current_k[..., :current_rank], current_k_nope.view(num_tokens, 1, current_rank))
    assert torch.count_nonzero(current_k[..., 4:]) == 0
    # The LSE combine runs at the physical rank, and only its padding is dropped.
    assert combine.call_args.args == ("history", cache_rank)
    assert combine.call_args.kwargs["scatter_dim"] == 1
    assert combine.call_args.kwargs["local_output"].shape[-1] == cache_rank
    assert result.shape == (num_tokens, impl.num_heads, 4)
    torch.testing.assert_close(result, combined[..., :4])


@pytest.mark.parametrize(
    ("cache_rank", "current_shape", "message"),
    [
        (8, (4, 1, 4), "expected 2 tokens"),
        (8, (1, 2, 4), "expected 2 tokens"),
        (8, (2, 2, 4), "expected 2 tokens"),
        (8, (1, 2, 1, 4), "expected 2 tokens"),
        (8, (2, 1, 2, 4), "expected 2 tokens"),
        (8, (2, 1, 1, 1, 4), "expected 2 tokens"),
        (8, (2, 2, 2), "width 2, expected 4 or 8"),
        (2, (2, 1, 2), "cannot be smaller"),
    ],
)
def test_mla_dcp_split_decode_rejects_invalid_kv(cache_rank, current_shape, message):
    impl = _split_decode_impl(cache_rank)
    decode = Mock(spec=AscendMLADCPDecodeMetadata, actual_seq_lengths_q=[2], cp_history_seq_len=[2])
    with pytest.raises(ValueError, match=message):
        impl._forward_decode_split_attention(
            q_nope=torch.zeros(2, 2, 4),
            q_pe=torch.zeros(2, 2, 2),
            cache_k_nope=torch.zeros(3, 1, 2, cache_rank),
            cache_k_pe=torch.zeros(3, 1, 2, 2),
            current_k_nope=torch.zeros(current_shape),
            current_k_pe=torch.zeros(2, 1, 2),
            block_size=2,
            attn_metadata=SimpleNamespace(external_flashmla=None, decode=decode),
        )


def test_mla_dcp_reorg_splits_padded_latent_before_rope():
    impl = AscendMlaDCPImpl.__new__(AscendMlaDCPImpl)
    impl.kv_lora_rank = 256
    impl.kv_cache_lora_rank = 512
    impl.qk_rope_head_dim = 64
    impl.dcp_size = 2
    # Each rank contributes two rows. RoPE starts after the physical padding.
    rows = torch.arange(4 * 576, dtype=torch.float32).view(4, 1, 576)
    rows[..., 256:512] = 0
    impl.dcp_group = Mock()
    impl.dcp_group.all_gather.side_effect = lambda local, dim: torch.cat((local, rows[2:]), dim=dim)
    indices = torch.tensor([0, 2, 1, 3])
    chunked = Mock(spec=DCPChunkedContextMetadata, reorg_indices=(indices,))
    latent, rope = impl._reorg_kvcache(rows[:2, :, :512], rows[:2, :, 512:], chunked, chunk_idx=0, toks=2)
    torch.testing.assert_close(latent, rows[indices, :, :512])
    torch.testing.assert_close(rope, rows[indices, :, 512:])

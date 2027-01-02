# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for the MiniMax M3 MXFP4 index quantization helpers.

The native quantizer is replaced with a deterministic stand-in that returns
real uint8 buffers, so the tests pin the module's own contract: dimension
and dtype guards, empty-input shapes, the packed query/cache split layout,
slot slicing and the prequantized validation in the scoring dispatch.
"""

import sys
import types
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch_npu

from vllm_ascend.models.minimax_m3.ops import msa_m3_mxfp4 as mxfp4

_HAS_FP4 = hasattr(torch, "float4_e2m1fn_x2")
_HAS_E8M0 = hasattr(torch, "float8_e8m0fnu")


def _fake_quant(npu_mock):
    """npu_dynamic_mx_quant stand-in returning identifiable uint8 buffers."""

    def quantize(matrix, dst_type=None, block_size=None, scale_alg=None):
        quantize.calls.append((tuple(matrix.shape), dst_type, block_size, scale_alg, matrix.is_contiguous()))
        rows, width = matrix.shape
        packed = (torch.arange(rows * (width // 2)) % 251).to(torch.uint8).reshape(rows, width // 2)
        scales = (torch.arange(rows * (width // 32)) % 251).to(torch.uint8).reshape(rows, width // 32)
        return packed, scales

    quantize.calls = []
    npu_mock.npu_dynamic_mx_quant.side_effect = quantize
    return quantize


class TestPackMxfp4(unittest.TestCase):
    def test_rejects_unsupported_widths(self):
        for width in (16, 32, 256):
            with self.subTest(width=width):
                with self.assertRaisesRegex(ValueError, "64 and 128"):
                    mxfp4.pack_mxfp4(torch.zeros(2, width, dtype=torch.bfloat16))

    def test_rejects_unsupported_dtypes(self):
        with self.assertRaisesRegex(TypeError, "BF16 or FP16"):
            mxfp4.pack_mxfp4(torch.zeros(2, 64, dtype=torch.float32))

    def test_empty_input_skips_the_native_quantizer(self):
        with patch.object(torch_npu, "npu_dynamic_mx_quant") as quantize:
            packed, scales = mxfp4.pack_mxfp4(torch.zeros(0, 3, 64, dtype=torch.bfloat16))
        quantize.assert_not_called()
        self.assertEqual(packed.shape, (0, 3, 32))
        self.assertEqual(scales.shape, (0, 3, 2))
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(scales.dtype, torch.uint8)

    def test_quantizes_rows_and_preserves_logical_prefix(self):
        with patch.object(torch_npu, "npu_dynamic_mx_quant") as quantize:
            calls = _fake_quant(torch_npu)
            tensor = torch.zeros(2, 3, 128, dtype=torch.bfloat16)
            packed, scales = mxfp4.pack_mxfp4(tensor)
        # The matrix is flattened over the logical prefix before quantizing.
        shape, dst_type, block_size, scale_alg, contiguous = calls.calls[0]
        self.assertEqual(shape, (6, 128))
        self.assertTrue(contiguous)
        self.assertEqual(block_size, 32)
        self.assertEqual(scale_alg, 0)
        self.assertIs(dst_type, torch_npu.float4_e2m1fn_x2)
        self.assertEqual(packed.shape, (2, 3, 64))
        self.assertEqual(scales.shape, (2, 3, 4))
        # The deterministic fake data survives the view/reshape chain.
        self.assertEqual(packed[1, 2, 0].item(), (5 * 64) % 251)

    def test_fp16_input_is_supported(self):
        with patch.object(torch_npu, "npu_dynamic_mx_quant"):
            _fake_quant(torch_npu)
            packed, _ = mxfp4.pack_mxfp4(torch.zeros(1, 64, dtype=torch.float16))
        self.assertEqual(packed.shape, (1, 32))


class TestPackedIndexQueryShape(unittest.TestCase):
    def test_logical_shape_doubles_the_packed_tail(self):
        data = torch.zeros(2, 3, 64, dtype=torch.uint8)
        query = mxfp4._PackedIndexQuery(data, torch.zeros(2, 3, 2, dtype=torch.uint8))
        self.assertEqual(query.shape, torch.Size((2, 3, 128)))
        # A 1-D packed query keeps its leading dimensions.
        single = mxfp4._PackedIndexQuery(torch.zeros(32, dtype=torch.uint8), None)
        self.assertEqual(single.shape, torch.Size((64,)))


class TestInsertMxfp4IndexCache(unittest.TestCase):
    def test_scatters_only_the_quantized_new_keys(self):
        key_cache = torch.zeros(8, 1, 32, dtype=torch.uint8)
        scale_cache = torch.zeros(8, 1, 2, dtype=torch.uint8)
        index_key = torch.zeros(4, 64, dtype=torch.bfloat16)
        slots = torch.tensor([2, 5], dtype=torch.int32)
        with patch.object(torch_npu, "npu_dynamic_mx_quant"):
            calls = _fake_quant(torch_npu)
            with patch.object(mxfp4, "scatter_mxfp4_cache") as scatter:
                mxfp4.insert_mxfp4_index_cache((key_cache, scale_cache), index_key, slots)
        self.assertEqual(len(calls.calls), 1)
        packed, scales, scatter_slots, scatter_keys, scatter_scales = scatter.call_args[0]
        self.assertEqual(packed.shape, (4, 32))
        self.assertEqual(scales.shape, (4, 2))
        self.assertIs(scatter_slots, slots)
        self.assertIs(scatter_keys, key_cache)
        self.assertIs(scatter_scales, scale_cache)


class TestPackQueryAndInsertCache(unittest.TestCase):
    def test_rejects_invalid_row_matrices(self):
        # Rank other than 2.
        with self.assertRaisesRegex(ValueError, "contiguous Q/K row matrix"):
            mxfp4.pack_mxfp4_query_and_insert_cache(
                (torch.zeros(1, 1, 32), torch.zeros(1, 1, 2)),
                torch.zeros(3, 64, dtype=torch.bfloat16),
                0,
                torch.tensor([0]),
            )
        # A transposed view is not contiguous.
        base = torch.zeros(64, 3, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "contiguous Q/K row matrix"):
            mxfp4.pack_mxfp4_query_and_insert_cache(
                (torch.zeros(1, 1, 32), torch.zeros(1, 1, 2)),
                base.t()[:3],
                1,
                torch.tensor([0]),
            )

    def test_rejects_incompatible_row_and_slot_counts(self):
        cache = (torch.zeros(1, 1, 32), torch.zeros(1, 1, 2))
        # 5 rows do not divide into (heads + 1) row groups.
        with self.assertRaisesRegex(ValueError, "incompatible sizes"):
            mxfp4.pack_mxfp4_query_and_insert_cache(
                cache, torch.zeros(5, 64, dtype=torch.bfloat16), 1, torch.tensor([0])
            )
        # Slots must be a flat vector.
        with self.assertRaisesRegex(ValueError, "incompatible sizes"):
            mxfp4.pack_mxfp4_query_and_insert_cache(
                cache, torch.zeros(4, 64, dtype=torch.bfloat16), 1, torch.zeros(1, 1, dtype=torch.int32)
            )
        # More slots than decoded tokens.
        with self.assertRaisesRegex(ValueError, "incompatible sizes"):
            mxfp4.pack_mxfp4_query_and_insert_cache(
                cache, torch.zeros(4, 64, dtype=torch.bfloat16), 1, torch.tensor([0, 1])
            )

    def test_zero_slots_returns_empty_query_without_scatter(self):
        cache = (torch.zeros(1, 1, 32), torch.zeros(1, 1, 2))
        with patch.object(torch_npu, "npu_dynamic_mx_quant"):
            with patch.object(mxfp4, "scatter_mxfp4_cache") as scatter:
                packed, scales = mxfp4.pack_mxfp4_query_and_insert_cache(
                    cache, torch.zeros(4, 64, dtype=torch.bfloat16), 1, torch.zeros(0, dtype=torch.int32)
                )
        scatter.assert_not_called()
        self.assertEqual(packed.shape, (0, 1, 32))
        self.assertEqual(scales.shape, (0, 1, 2))

    def test_query_rows_precede_key_rows_in_one_launch(self):
        cache = (torch.zeros(8, 1, 32), torch.zeros(8, 1, 2))
        index_qk = torch.zeros(4, 64, dtype=torch.bfloat16)
        slots = torch.tensor([3, 6], dtype=torch.int32)
        with patch.object(torch_npu, "npu_dynamic_mx_quant"):
            _fake_quant(torch_npu)
            with patch.object(mxfp4, "scatter_mxfp4_cache") as scatter:
                packed, scales = mxfp4.pack_mxfp4_query_and_insert_cache(cache, index_qk, 1, slots)
        # tokens=2, heads=1: rows [0:2] are the query, rows [2:4] the keys.
        self.assertEqual(packed.shape, (2, 1, 32))
        self.assertEqual(scales.shape, (2, 1, 2))
        scatter_packed = scatter.call_args[0][0]
        self.assertEqual(scatter_packed.shape, (2, 32))
        # Verify against the deterministic fake encoding: the query keeps the
        # first rows, the scatter receives the key rows that follow them.
        rows = (torch.arange(4 * 32).reshape(4, 32) % 251).to(torch.uint8)
        self.assertTrue(torch.equal(packed.reshape(2, 32), rows[0:2]))
        self.assertTrue(torch.equal(scatter_packed, rows[2:4]))
        self.assertIs(scatter.call_args[0][2], slots)


def _stub_cann():
    cann = types.ModuleType("cann_ops_transformer")
    ops = types.ModuleType("cann_ops_transformer.ops")
    ops.msa_index_score = MagicMock(name="msa_index_score")
    cann.ops = ops
    return cann, ops


def _stub_msa_npu(*, with_sharded=False):
    stub = types.ModuleType("vllm_ascend.models.minimax_m3.ops.msa_m3_npu")
    stub.minimax_m3_index_decode = MagicMock(name="decode")
    stub.minimax_m3_index_prefill = MagicMock(name="prefill")
    if with_sharded:
        stub.minimax_m3_index_decode_sharded = MagicMock(name="decode_sharded")
    return stub


class TestMxfp4IndexScoreValidation(unittest.TestCase):
    def _score(self, query, cache=None, start_loc=None, **kwargs):
        if cache is None:
            cache = (torch.zeros(5, 1, 32, dtype=torch.uint8), torch.zeros(5, 1, 2, dtype=torch.uint8))
        if start_loc is None:
            start_loc = torch.tensor([1], dtype=torch.int32)
        cann, ops = _stub_cann()
        with patch.dict(sys.modules, {"cann_ops_transformer": cann, "cann_ops_transformer.ops": ops}):
            mxfp4.mxfp4_index_score(query, cache, start_loc, **kwargs)
        return ops.msa_index_score

    def test_prequantized_query_requires_byte_dtypes(self):
        with self.assertRaisesRegex(TypeError, "packed bytes and scale bytes"):
            self._score((torch.zeros(2, 32), torch.zeros(2, 2, dtype=torch.uint8)))

    def test_prequantized_scale_shape_must_match_packing(self):
        packed = torch.zeros(2, 32, dtype=torch.uint8)
        # 32 packed bytes imply 32 // 16 = 2 scale bytes per row.
        with self.assertRaisesRegex(ValueError, "query and scale shapes differ"):
            self._score((packed, torch.zeros(2, 3, dtype=torch.uint8)))
        with self.assertRaisesRegex(ValueError, "query and scale shapes differ"):
            self._score((torch.zeros(2, 16, dtype=torch.uint8), torch.zeros(2, 1, dtype=torch.uint8)))

    @unittest.skipUnless(_HAS_FP4 and _HAS_E8M0, "requires the FP4/E8M0 torch dtypes")
    def test_tuple_query_dispatches_packed_operands(self):
        packed = (torch.arange(64).reshape(2, 32) % 251).to(torch.uint8)
        scale = (torch.arange(4).reshape(2, 2) % 251).to(torch.uint8)
        key_cache = (torch.arange(160).reshape(5, 1, 32) % 251).to(torch.uint8)
        scale_cache = torch.zeros(5, 1, 2, dtype=torch.uint8)
        start_loc = torch.tensor([3], dtype=torch.int32)
        score = self._score((packed, scale), (key_cache, scale_cache), start_loc, topk=4)
        args, kwargs = score.call_args
        self.assertIs(args[2], start_loc)
        self.assertEqual(kwargs["topk"], 4)
        # logical width 64 -> 2 E8M0 scale bytes per key row.
        self.assertEqual(kwargs["query_scale"].shape, (2, 2))
        self.assertTrue(torch.equal(kwargs["query_scale"], scale))
        self.assertEqual(args[0].shape, (2, 32))
        self.assertEqual(args[1].shape, (5, 1, 1, 32))
        self.assertEqual(kwargs["key_scale"].shape, (5, 1, 1, 2))
        self.assertTrue(torch.equal(kwargs["key_scale"].reshape(5, 1, 2), scale_cache))

    @unittest.skipUnless(_HAS_FP4 and _HAS_E8M0, "requires the FP4/E8M0 torch dtypes")
    def test_logical_query_is_quantized_in_place(self):
        with patch.object(torch_npu, "npu_dynamic_mx_quant"):
            _fake_quant(torch_npu)
            query = torch.zeros(3, 64, dtype=torch.bfloat16)
            score = self._score(query)
        args, kwargs = score.call_args
        self.assertEqual(args[0].shape, (3, 32))
        self.assertEqual(kwargs["query_scale"].shape, (3, 2))


def _layer():
    return types.SimpleNamespace(
        num_index_heads=1,
        index_head_dim=64,
        topk_blocks=8,
        init_blocks=2,
        local_blocks=1,
        num_kv_heads=1,
    )


def _metadata(**overrides):
    base = dict(
        num_actual_tokens=2,
        num_decode_tokens=1,
        num_decodes=0,
        decode=None,
        num_prefills=0,
        prefill=None,
        causal_mask=None,
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


def _decode_meta(**overrides):
    base = dict(
        local_seq_lens=None,
        block_table=torch.zeros(1, 2, dtype=torch.int32),
        cu_seqlens_q=torch.zeros(2, dtype=torch.int32),
        seq_lens=torch.zeros(1, dtype=torch.int32),
        context_lens=torch.zeros(1, dtype=torch.int32),
        start_loc=torch.zeros(1, dtype=torch.int32),
        decode_query_len=1,
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


def _packed_query(tokens=2):
    data = (torch.arange(tokens * 32).reshape(tokens, 32) % 251).to(torch.uint8)
    scales = torch.zeros(tokens, 1, 2, dtype=torch.uint8)
    return data, scales


class TestMxfp4IndexForward(unittest.TestCase):
    def _forward(self, layer, metadata, iq, packed_query, cache, *, with_sharded=False):
        stub = _stub_msa_npu(with_sharded=with_sharded)
        import vllm_ascend.models.minimax_m3.ops as ops_pkg

        with patch.dict(sys.modules, {"vllm_ascend.models.minimax_m3.ops.msa_m3_npu": stub}), patch.object(
            ops_pkg, "msa_m3_npu", stub, create=True
        ):
            result = mxfp4.mxfp4_index_forward(layer, metadata, iq, packed_query, cache)
        return stub, result

    def _cache(self, pages=5):
        return (torch.zeros(pages, 1, 32, dtype=torch.uint8), torch.zeros(pages, 1, 2, dtype=torch.uint8))

    def test_rejects_non_mxfp4_cache(self):
        for bad in (torch.zeros(5, 1, 32), [self._cache()[0]], (torch.zeros(5, 1, 32, dtype=torch.float32), None)):
            with self.subTest(bad=type(bad)):
                with self.assertRaisesRegex(ValueError, "MXFP4 index cache"):
                    self._forward(_layer(), _metadata(), None, None, bad)

    def test_idle_metadata_returns_empty_triplet_and_packs_missing_query(self):
        with patch.object(torch_npu, "npu_dynamic_mx_quant"):
            calls = _fake_quant(torch_npu)
            # The raw indexer input carries the head dimension: [tokens, heads, dim].
            stub, result = self._forward(
                _layer(), _metadata(), torch.zeros(2, 1, 64, dtype=torch.bfloat16), None, self._cache()
            )
        # The missing packed query is quantized from the raw indexer input.
        self.assertEqual(calls.calls[0][0], (2, 64))
        stub.minimax_m3_index_decode.assert_not_called()
        stub.minimax_m3_index_prefill.assert_not_called()
        self.assertEqual(result, (None, None, None))

    def test_packed_query_shape_must_match_metadata(self):
        data, scales = _packed_query(tokens=3)
        with self.assertRaisesRegex(ValueError, "do not match indexer metadata"):
            self._forward(_layer(), _metadata(), None, (data, scales), self._cache())
        bad_scales = torch.zeros(2, 1, 4, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "do not match indexer metadata"):
            self._forward(_layer(), _metadata(), None, (_packed_query()[0], bad_scales), self._cache())

    def test_decode_receives_split_query_and_topk_arguments(self):
        data, scales = _packed_query()
        decode_meta = types.SimpleNamespace(
            local_seq_lens=None,
            block_table=torch.zeros(1, 2, dtype=torch.int32),
            cu_seqlens_q=torch.zeros(2, dtype=torch.int32),
            seq_lens=torch.zeros(1, dtype=torch.int32),
            context_lens=torch.zeros(1, dtype=torch.int32),
            start_loc=torch.zeros(1, dtype=torch.int32),
            decode_query_len=1,
        )
        metadata = _metadata(num_decodes=1, decode=decode_meta)
        cache = self._cache()
        stub, result = self._forward(_layer(), metadata, None, (data, scales), cache)
        decode = stub.minimax_m3_index_decode
        args, kwargs = decode.call_args
        # Only the decode rows reach the decode kernel.
        self.assertEqual(args[0].data.shape, (1, 1, 32))
        self.assertTrue(torch.equal(args[0].data, data[:1]))
        self.assertEqual(args[1], cache)
        self.assertIs(args[2], decode_meta.block_table)
        self.assertIs(args[7], metadata.causal_mask)
        self.assertEqual(kwargs["decode_query_len"], 1)
        self.assertTrue(kwargs["sort_indices"])
        self.assertEqual(kwargs["topk"], 8)
        self.assertEqual(kwargs["init_blocks"], 2)
        self.assertEqual(kwargs["local_blocks"], 1)
        # The single decode call feeds both the decode result and the counts.
        self.assertIs(result[0], decode.return_value)
        self.assertIsNone(result[1])
        self.assertIs(result[2], decode.return_value)

    def test_cp_decode_requires_the_sharded_implementation(self):
        data, scales = _packed_query()
        decode_meta = types.SimpleNamespace(local_seq_lens=torch.tensor([4], dtype=torch.int32))
        metadata = _metadata(num_decodes=1, decode=decode_meta)
        with self.assertRaisesRegex(RuntimeError, "Indexer CP support"):
            self._forward(_layer(), metadata, None, (data, scales), self._cache(), with_sharded=False)

    def test_cp_decode_forwards_local_page_arguments(self):
        data, scales = _packed_query()
        decode_meta = types.SimpleNamespace(
            local_seq_lens=torch.tensor([4], dtype=torch.int32),
            block_table=torch.zeros(1, 2, dtype=torch.int32),
            cu_seqlens_q=torch.zeros(2, dtype=torch.int32),
            seq_lens=torch.zeros(1, dtype=torch.int32),
            decode_query_len=2,
            local_page_limits=torch.tensor([1], dtype=torch.int32),
            start_loc=torch.zeros(1, dtype=torch.int32),
        )
        metadata = _metadata(num_decodes=1, decode=decode_meta)
        stub, _ = self._forward(_layer(), metadata, None, (data, scales), self._cache(), with_sharded=True)
        sharded = stub.minimax_m3_index_decode_sharded
        args, kwargs = sharded.call_args
        # The sharded implementation replaces seq_lens with the local view and
        # receives the decode query length positionally.
        self.assertIs(args[3], decode_meta.local_seq_lens)
        self.assertEqual(args[6], 2)
        self.assertEqual(kwargs["local_page_limits"], decode_meta.local_page_limits)
        self.assertIs(kwargs["local_start_loc"], decode_meta.start_loc)

    def test_prefill_receives_the_remaining_rows(self):
        data, scales = _packed_query()
        prefill_meta = types.SimpleNamespace(
            gather_page_ids=None,
            block_table=torch.zeros(1, 2, dtype=torch.int32),
            cu_seqlens_q=torch.zeros(2, dtype=torch.int32),
            seq_lens=torch.zeros(1, dtype=torch.int32),
            context_lens=torch.zeros(1, dtype=torch.int32),
            start_loc=torch.zeros(1, dtype=torch.int32),
            max_query_len=1,
            max_seq_len=128,
        )
        metadata = _metadata(
            num_decode_tokens=1, num_decodes=1, decode=_decode_meta(), num_prefills=1, prefill=prefill_meta
        )
        stub, _ = self._forward(_layer(), metadata, None, (data, scales), self._cache())
        args, kwargs = stub.minimax_m3_index_prefill.call_args
        prefill_query = args[0]
        # Rows after the decode split belong to the prefill query.
        self.assertTrue(torch.equal(prefill_query[0], data[1:]))
        self.assertEqual(kwargs["max_query_len"], 1)
        self.assertEqual(kwargs["max_seq_len"], 128)
        self.assertEqual(kwargs["topk"], 8)

    def test_gather_pages_shard_prefill_heads_across_tp(self):
        data, scales = _packed_query()
        pages = torch.tensor([0, 1], dtype=torch.int64)
        prefill_meta = types.SimpleNamespace(
            gather_page_ids=pages,
            block_table=torch.zeros(1, 2, dtype=torch.int32),
            cu_seqlens_q=torch.zeros(2, dtype=torch.int32),
            seq_lens=torch.zeros(1, dtype=torch.int32),
            context_lens=torch.zeros(1, dtype=torch.int32),
            start_loc=torch.zeros(1, dtype=torch.int32),
            max_query_len=1,
            max_seq_len=128,
        )
        metadata = _metadata(num_decode_tokens=0, num_decodes=0, num_prefills=1, prefill=prefill_meta)
        cache = self._cache(pages=4)
        group = types.SimpleNamespace(
            rank_in_group=0,
            world_size=1,
            all_gather=lambda tensor, dim=0: tensor,
        )
        # Run inside the patched get_tp_group so the gather branch executes.
        stub = _stub_msa_npu()
        import vllm_ascend.models.minimax_m3.ops as ops_pkg

        with patch.dict(sys.modules, {"vllm_ascend.models.minimax_m3.ops.msa_m3_npu": stub}), patch.object(
            ops_pkg, "msa_m3_npu", stub, create=True
        ), patch("vllm.distributed.get_tp_group", return_value=group):
            mxfp4.mxfp4_index_forward(_layer(), metadata, None, (data, scales), cache)
        args, _ = stub.minimax_m3_index_prefill.call_args
        gathered_cache = args[1]
        # World size 1 keeps the page-selected rows unchanged.
        self.assertEqual(gathered_cache[0].shape, (2, 1, 32))
        # num_kv_heads=1 slices the single head column.
        self.assertEqual(args[0][0].shape[1], 1)


if __name__ == "__main__":
    unittest.main()
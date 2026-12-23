# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cache alias and metadata contracts; no Ascend device is required."""

import gc
import unittest
import weakref
from dataclasses import dataclass, replace
from types import SimpleNamespace

import torch

from vllm_ascend.hisparse.indexer_pages import IndexerPages, install_indexer_page_adapter


@dataclass
class Metadata:
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    common_slot_mapping: torch.Tensor
    storage_block_size: int
    compress_ratio: int


@dataclass
class Common:
    block_table_tensor: torch.Tensor
    slot_mapping: torch.Tensor

    def replace(self, **kwargs):
        return replace(self, **kwargs)


class Builder:
    def __init__(self, spec, layer_names, vllm_config, device):
        self.storage_block_size = spec.num_states
        self.compress_ratio = spec.tokens_per_state

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False) -> Metadata:
        table = common_attn_metadata.block_table_tensor
        positions = torch.arange(common_attn_metadata.slot_mapping.numel())
        slots = table[0, positions // self.storage_block_size] * self.storage_block_size
        slots = (slots + positions % self.storage_block_size).masked_fill(common_attn_metadata.slot_mapping < 0, -1)
        return Metadata(table, slots, common_attn_metadata.slot_mapping, self.storage_block_size, self.compress_ratio)

    def update_draft_decode_metadata(self, metadata):
        # The inherited updater must see the current physical row geometry.
        return self.storage_block_size, metadata.block_table


class Backend:
    @staticmethod
    def get_builder_cls():
        return Builder

    @staticmethod
    def get_supported_kernel_block_sizes(spec):
        return [SimpleNamespace(base=16)]


class Layer:
    def get_attn_backend(self):
        return Backend

    def bind_kv_cache(self, cache):
        self.kv_cache = cache.transpose(1, 2)


def cache_view(rows, stride, width=4, blocks=4, offset=32):
    storage = torch.arange(offset + ((blocks - 1) * stride + rows) * width, dtype=torch.int32)
    return storage.as_strided((blocks, 1, rows, width), (stride * width, rows * width, width, 1), offset)


class TestIndexerPages(unittest.TestCase):
    def test_aliases_preserve_reads_writes_and_transfer_pages(self):
        for rows, stride in [(544, 7168), (544, 8192), (96, 640), (128, 2048)]:
            with self.subTest(rows=rows, stride=stride):
                cache = cache_view(rows, stride)
                plan = IndexerPages.from_cache(cache, 16)
                self.assertIsNotNone(plan)
                dense = plan.dense_view(cache)
                self.assertTrue(dense.is_contiguous())
                self.assertEqual(cache.data_ptr(), dense.data_ptr())
                table = torch.tensor([[2, 0, 3, -1]], dtype=torch.int32)
                expanded = plan.expand_table(table)
                self.assertTrue(torch.all(expanded[0, -plan.pages_per_block :] == -1))
                for block in [0, 1, 2]:
                    for row in [0, plan.kernel_rows - 1, rows - 1]:
                        page = int(expanded[0, block * plan.pages_per_block + row // plan.kernel_rows])
                        reference = cache[int(table[0, block]), 0, row]
                        actual = dense[page, 0, row % plan.kernel_rows]
                        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                        actual.fill_(-23)
                        torch.testing.assert_close(reference, torch.full_like(reference, -23), rtol=0, atol=0)
                for value in [dense, dense.transpose(1, 2)]:
                    restored = plan.transfer_view(value)
                    expected = cache if value.shape[1] == 1 else cache.transpose(1, 2)
                    torch.testing.assert_close(restored, expected, rtol=0, atol=0)
                    self.assertEqual(restored.data_ptr(), cache.data_ptr())
                    self.assertIs(plan.transfer_view(restored), restored)

    def test_binding_metadata_draft_updates_and_rebinding_agree(self):
        layer = Layer()
        spec = SimpleNamespace(num_states=544, tokens_per_state=4)
        config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={"cache": layer}))
        install_indexer_page_adapter(layer, spec, 16)
        builder = layer.get_attn_backend().get_builder_cls()(spec, ["cache"], config, "cpu")
        original = cache_view(544, 7168)
        original_shape, original_stride = original.shape, original.stride()
        layer.bind_kv_cache(original)
        zeroing = layer.get_kv_cache_zeroing_views()
        self.assertEqual(zeroing.shape, original.transpose(1, 2).shape)
        self.assertEqual(zeroing.stride(0), original.stride(0))
        # Clear one logical page through the zeroer's view. Every other byte,
        # including shared-bank gaps occupied by other cache layers, survives.
        raw = original.as_strided((original.untyped_storage().nbytes() // original.element_size(),), (1,), 0)
        before = raw.clone()
        zeroing[1].zero_()
        first = original.storage_offset() + original.stride(0)
        last = first + original.shape[2] * original.shape[3]
        torch.testing.assert_close(raw[:first], before[:first], rtol=0, atol=0)
        torch.testing.assert_close(raw[last:], before[last:], rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(original[1]).item(), 0)
        common = Common(torch.tensor([[2, 0]], dtype=torch.int32), torch.ones(550, dtype=torch.int64))
        common.slot_mapping[-1] = -1
        metadata = builder.build(0, common)
        expected = torch.cat((torch.arange(544) + 2 * 7168, torch.arange(6))).to(torch.int64)
        expected[-1] = -1
        torch.testing.assert_close(metadata.slot_mapping, expected, rtol=0, atol=0)
        self.assertEqual(metadata.storage_block_size, layer.kv_cache.shape[1])
        self.assertEqual(builder.update_draft_decode_metadata(metadata)[0], metadata.storage_block_size)
        self.assertEqual(original.shape, original_shape)
        self.assertEqual(original.stride(), original_stride)
        self.assertEqual(common.block_table_tensor.shape, (1, 2))
        self.assertIs(metadata.common_slot_mapping, common.slot_mapping)
        # A profiling-cache replacement must not retain the former geometry.
        replacement = torch.zeros((4, 1, 544, 4), dtype=torch.int32)
        layer.bind_kv_cache(replacement)
        after = builder.build(0, common)
        self.assertEqual(after.storage_block_size, 544)
        self.assertIs(after.block_table, common.block_table_tensor)
        self.assertEqual(layer.get_kv_cache_zeroing_views().shape, replacement.transpose(1, 2).shape)
        cleared = torch.empty(0)
        layer.kv_cache = cleared
        self.assertIs(layer.get_kv_cache_zeroing_views(), cleared)
        ref = weakref.ref(layer)
        config.compilation_config.static_forward_context.clear()
        del layer
        gc.collect()
        self.assertIsNone(ref(), "A cached backend/builder must not retain its cache owner")

    def test_captured_table_sees_subsequent_request_updates(self):
        layer = Layer()
        spec = SimpleNamespace(num_states=544, tokens_per_state=4)
        config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={"cache": layer}))
        install_indexer_page_adapter(layer, spec, 16)
        builder = layer.get_attn_backend().get_builder_cls()(spec, ["cache"], config, "cpu")
        layer.bind_kv_cache(cache_view(544, 7168))
        common = Common(torch.tensor([[2, 0]], dtype=torch.int32), torch.ones(1, dtype=torch.int64))
        captured = builder.build(0, common).block_table
        pointer = captured.data_ptr()
        # Interleaved batch shapes must update each shape's captured storage.
        for ids in [[[1, -1]], [[3, 0], [2, -1]], [[0, 3]]]:
            with self.subTest(ids=ids):
                current = Common(torch.tensor(ids, dtype=torch.int32), common.slot_mapping)
                metadata = builder.build(0, current)
                expected = layer._ascend_hisparse_indexer_pages.expand_table(current.block_table_tensor)
                torch.testing.assert_close(metadata.block_table, expected, rtol=0, atol=0)
                if len(ids) == 1:
                    self.assertEqual(metadata.block_table.data_ptr(), pointer)
                    torch.testing.assert_close(captured, expected, rtol=0, atol=0)
        # A different cache binding must not reuse a former graph's table.
        layer.bind_kv_cache(cache_view(544, 8192))
        rebound = builder.build(0, common).block_table
        self.assertNotEqual(rebound.data_ptr(), pointer)
        expected = layer._ascend_hisparse_indexer_pages.expand_table(common.block_table_tensor)
        torch.testing.assert_close(rebound, expected, rtol=0, atol=0)

    def test_incompatible_geometry_keeps_the_existing_view(self):
        for cache in [torch.zeros((2, 1, 32, 4)), cache_view(15, 17), torch.zeros((2, 2, 16, 4))]:
            with self.subTest(shape=cache.shape):
                self.assertIsNone(IndexerPages.from_cache(cache, 16))

    def test_unsupported_backend_contract_or_page_size_keeps_original_binding(self):
        class OtherBuilder(Builder):
            def build(self, common_prefix_len, common_attn_metadata, fast_build=False) -> None:
                return None

        for builder_type, sizes in [(OtherBuilder, [128]), (Builder, [256])]:
            with self.subTest(builder=builder_type, sizes=sizes):

                class OtherBackend(Backend):
                    @staticmethod
                    def get_builder_cls(selected_builder=builder_type):
                        return selected_builder

                    @staticmethod
                    def get_supported_kernel_block_sizes(spec, selected_sizes=sizes):
                        return selected_sizes

                class OtherLayer(Layer):
                    def get_attn_backend(self):
                        return OtherBackend

                layer = OtherLayer()
                install_indexer_page_adapter(layer, SimpleNamespace(tokens_per_state=4), 16)
                source = cache_view(544, 7168)
                layer.bind_kv_cache(source)
                self.assertIsNone(getattr(layer, "_ascend_hisparse_indexer_pages", None))
                self.assertEqual(layer.kv_cache.shape, source.transpose(1, 2).shape)
                self.assertEqual(layer.kv_cache.stride(0), source.stride(0))


if __name__ == "__main__":
    unittest.main()

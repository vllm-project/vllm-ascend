# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""CPU-safe coverage for MiniMax M3 DSpark placement and FP8 wire finalize.

Pins the backing-layout eligibility matrix (spec-type completeness, indexer
consistency, owner/window pairing) and the page-table normalization that
prepares the transfer handshake for vLLM.
"""

import unittest
from types import SimpleNamespace

import torch
from vllm.v1.kv_cache_interface import KVCacheSpec

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.core.kv_cache_interface import (
    AscendMiniMaxM3Int8CacheSpec,
    AscendSFAIndexerCacheSpec,
)

from vllm_ascend.models.minimax_m3 import cache_config
from vllm_ascend.models.minimax_m3.fp8_wire import WIRE_PAGE_BYTES, WireWriter


def _spec(cls, **attrs):
    """Bare spec instance of the right type without running dataclass init."""
    spec = object.__new__(cls)
    attrs.setdefault("dtype", torch.bfloat16)
    attrs.setdefault("is_draft", False)
    for name, value in attrs.items():
        setattr(spec, name, value)
    return spec


def _complete_specs(*, window_count=2, owner_count=2):
    specs = {}
    for i in range(owner_count):
        specs[f"owner{i}"] = _spec(FullAttentionSpec)
    specs["int8"] = _spec(AscendMiniMaxM3Int8CacheSpec)
    specs["indexer"] = _spec(AscendSFAIndexerCacheSpec, block_size=128, indexer_cp_size=2)
    for i in range(window_count):
        specs[f"window{i}"] = _spec(SlidingWindowSpec)
    return specs


class TestGetDsparkBackingLayout(unittest.TestCase):
    def test_incomplete_spec_type_sets_are_rejected(self):
        # Empty input and any missing spec type cannot back a layout.
        self.assertIsNone(cache_config.get_dspark_backing_layout({}))
        specs = _complete_specs()
        del specs["int8"]
        self.assertIsNone(cache_config.get_dspark_backing_layout(specs))
        # An extra unrelated spec type also breaks the exact set.
        specs = _complete_specs()
        specs["extra"] = object.__new__(KVCacheSpec)
        self.assertIsNone(cache_config.get_dspark_backing_layout(specs))

    def test_indexer_requirements(self):
        # CP size must exceed one for DSpark splitting.
        specs = _complete_specs()
        specs["indexer"] = _spec(AscendSFAIndexerCacheSpec, block_size=128, indexer_cp_size=1)
        self.assertIsNone(cache_config.get_dspark_backing_layout(specs))
        # All indexers must agree on the block span.
        specs = _complete_specs()
        specs["indexer2"] = _spec(AscendSFAIndexerCacheSpec, block_size=64, indexer_cp_size=2)
        self.assertIsNone(cache_config.get_dspark_backing_layout(specs))

    def test_owner_and_window_pairing(self):
        # More windows than unquantized target owners cannot be backed.
        specs = _complete_specs(window_count=2, owner_count=1)
        self.assertIsNone(cache_config.get_dspark_backing_layout(specs))
        # C8 layers inherit FullAttentionSpec but are draft/quantized: neither backs windows.
        specs = _complete_specs()
        specs["owner0"] = _spec(FullAttentionSpec, is_draft=True)
        self.assertIsNone(cache_config.get_dspark_backing_layout(specs))
        specs = _complete_specs()
        specs["owner1"] = _spec(FullAttentionSpec, dtype=torch.float8_e4m3fn)
        self.assertIsNone(cache_config.get_dspark_backing_layout(specs))

    def test_pairs_windows_with_unquantized_owners_in_order(self):
        specs = _complete_specs()
        layout = cache_config.get_dspark_backing_layout(specs)
        self.assertIsNotNone(layout)
        self.assertEqual(layout.block_size, 128)
        self.assertEqual(
            layout.backing_layers,
            {"window0": "owner0", "window1": "owner1"},
        )

    def test_extra_owners_are_allowed(self):
        specs = _complete_specs(window_count=1, owner_count=2)
        layout = cache_config.get_dspark_backing_layout(specs)
        self.assertEqual(layout.backing_layers, {"window0": "owner0"})


class TestWireWriterFinalizeLayout(unittest.TestCase):
    def _writer(self, *names):
        return WireWriter({name: object() for name in names})

    @staticmethod
    def _metadata(layer_names):
        return SimpleNamespace(
            layer_names=list(layer_names),
            block_lens=[[WIRE_PAGE_BYTES] * 2 for _ in layer_names],
            block_strides=[[WIRE_PAGE_BYTES] * 2 for _ in layer_names],
            block_size_scales=[[0, 0] for _ in layer_names],
            group_indices=[0] * len(layer_names),
        )

    def test_missing_metadata_or_layers_is_rejected(self):
        writer = self._writer("layer0")
        with self.assertRaisesRegex(ValueError, "Missing MiniMax wire layers"):
            writer.finalize_layout(None)
        with self.assertRaisesRegex(ValueError, "Missing MiniMax wire layers"):
            writer.finalize_layout(self._metadata(["other"]))

    def test_normalizes_registered_pages_and_skips_extras(self):
        writer = self._writer("layer0", "layer1")
        metadata = self._metadata(["extra", "layer0", "layer1"])
        writer.finalize_layout(metadata)
        # The unregistered handshake entry stays untouched.
        self.assertEqual(metadata.block_size_scales[0], [0, 0])
        self.assertEqual(metadata.group_indices[0], 0)
        # Registered pages index the compact slot group with unit scales.
        for index in (1, 2):
            self.assertEqual(metadata.block_size_scales[index], [1, 1])
            self.assertEqual(metadata.group_indices[index], 1)

    def test_incompatible_page_geometry_is_rejected(self):
        writer = self._writer("layer0")
        # One plane instead of the expected two.
        metadata = self._metadata(["layer0"])
        metadata.block_lens[0] = [WIRE_PAGE_BYTES]
        with self.assertRaisesRegex(ValueError, "incompatible transfer page"):
            writer.finalize_layout(metadata)
        # Wrong stride for a registered layer.
        metadata = self._metadata(["layer0"])
        metadata.block_strides[0] = [WIRE_PAGE_BYTES * 2] * 2
        with self.assertRaisesRegex(ValueError, "incompatible transfer page"):
            writer.finalize_layout(metadata)

    def test_unregistered_geometry_errors_do_not_fire(self):
        # Extra layers with wrong geometry are skipped before validation.
        writer = self._writer("layer0")
        metadata = self._metadata(["other", "layer0"])
        metadata.block_lens[0] = [1]
        metadata.block_strides[0] = [1]
        writer.finalize_layout(metadata)
        self.assertEqual(metadata.group_indices[1], 1)


if __name__ == "__main__":
    unittest.main()
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU byte-range checks for Step5 cache planning across pipeline stages.

The 92-layer fixture fixes the official three-SWA/one-full pattern. It tests
cache geometry without loading a checkpoint or importing vLLM/device modules.
Only framework metadata types are stubbed; the planner functions are real.
"""

import __future__

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SOURCE = Path(__file__).resolve().parents[3] / "vllm_ascend/models/step5/cache_config.py"
MAIN_PAGE = 128 * 2 * 192 * 2
INT8_SUMMARY_PAGE = 16 * 288
FP8_SUMMARY_PAGE = 16 * 256
LAYER_GEOMETRY = ("sliding", "sliding", "sliding", "full") * 23


class PageSpec:
    def __init__(self, page_size):
        self.page_size_bytes = page_size


class UniformSpecs:
    def __init__(self, specs):
        self.kv_cache_specs = specs


def _group(specs):
    return SimpleNamespace(layer_names=list(specs), kv_cache_spec=UniformSpecs(specs))


def _stage_groups(start, end, summary_page=INT8_SUMMARY_PAGE):
    # Geometry fixture for Core's global 23-layer groups, projected onto
    # the PP interval. A default 46/46 split gives unequal local widths.
    full = [index for index, kind in enumerate(LAYER_GEOMETRY) if kind == "full"]
    sliding = [index for index, kind in enumerate(LAYER_GEOMETRY) if kind == "sliding"]
    main_groups = [full] + [sliding[index::3] for index in range(3)]
    groups = []
    for ordinal, indices in enumerate(main_groups):
        local = [index for index in indices if start <= index < end]
        specs = {f"layer.{index}.attn": PageSpec(MAIN_PAGE) for index in local}
        if ordinal == 0:
            specs.update({f"layer.{index}.attn.sparse_summary_cache": PageSpec(summary_page) for index in local})
        groups.append(_group(specs))
    groups.append(
        _group({f"layer.{index}.attn.csa_tail_ring": PageSpec(MAIN_PAGE) for index in full if start <= index < end})
    )
    return groups


class TestStep5PPCachePlanes(unittest.TestCase):
    def setUp(self):
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        names = {
            "_layer_specs",
            "_page_alignment",
            "_padded_page",
            "_step5_group_width",
            "_step5_backing_layout",
            "get_step5_pool_bytes_per_block",
            "get_step5_kv_cache_config_from_groups",
        }
        functions: list[ast.stmt] = [
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        self.profile = SimpleNamespace(step5_indexer_dtype="int8")
        self.scope: dict[str, Any] = {
            "get_current_hardware_profile": lambda: self.profile,
            "KVCacheGroupSpec": SimpleNamespace,
            "UniformTypeKVCacheSpecs": UniformSpecs,
            "KVCacheTensor": SimpleNamespace,
            "KVCacheConfig": SimpleNamespace,
            "logger": SimpleNamespace(debug=lambda *args: None),
        }
        exec(
            compile(
                ast.Module(body=functions, type_ignores=[]),
                str(SOURCE),
                "exec",
                flags=__future__.annotations.compiler_flag,
            ),
            self.scope,
        )

    def _check_layout(self, groups):
        blocks = 5
        config = SimpleNamespace(cache_config=SimpleNamespace(prefix_cache_retention_interval=None))
        result = self.scope["get_step5_kv_cache_config_from_groups"](config, groups, blocks)
        envelope = self.scope["get_step5_pool_bytes_per_block"](groups)
        tensors = result.kv_cache_tensors
        owners = {name: index for index, group in enumerate(groups) for name in group.layer_names}
        self.assertEqual(result.num_blocks, blocks)
        self.assertEqual(len(tensors), len(owners))
        self.assertTrue(all(tensor.size == blocks * envelope for tensor in tensors))
        starts: dict[int, int] = {}
        spans = []
        for tensor in tensors:
            self.assertEqual(starts.setdefault(tensor.offset, tensor.block_stride), tensor.block_stride)
            for block in range(blocks):
                begin = tensor.offset + block * tensor.block_stride
                end = begin + tensor.block_stride
                self.assertGreaterEqual(begin, 0)
                self.assertLessEqual(end, tensor.size)
                spans.append((begin, end, block, owners[tensor.layers[0]], tensor.layers[0]))
        for index, left in enumerate(spans):
            for right in spans[index + 1 :]:
                # Different groups may alias only an identical physical
                # block ID; the exclusive scheduler pool never shares it live.
                if left[2] == right[2] and left[3] != right[3]:
                    continue
                self.assertFalse(max(left[0], right[0]) < min(left[1], right[1]), (left, right))
        return envelope

    def test_default_pp2_int8_summary_has_disjoint_page_planes(self):
        self.assertEqual(self._check_layout(_stage_groups(0, 46)), 12 * MAIN_PAGE + 11 * INT8_SUMMARY_PAGE)
        self.assertEqual(self._check_layout(_stage_groups(46, 92)), 12 * MAIN_PAGE + 12 * INT8_SUMMARY_PAGE)

    def test_aligned_pp2_and_pp1_preserve_compact_layout(self):
        self.assertEqual(self._check_layout(_stage_groups(0, 48)), 12 * (MAIN_PAGE + INT8_SUMMARY_PAGE))
        self.assertEqual(self._check_layout(_stage_groups(48, 92)), 11 * (MAIN_PAGE + INT8_SUMMARY_PAGE))
        self.assertEqual(self._check_layout(_stage_groups(0, 92)), 23 * (MAIN_PAGE + INT8_SUMMARY_PAGE))

    def test_a5_fp8_uses_widest_group_and_sequential_offsets(self):
        self.profile.step5_indexer_dtype = "fp8"
        groups = [
            _group({"summary": PageSpec(FP8_SUMMARY_PAGE), "main": PageSpec(MAIN_PAGE)}),
            _group({"other_summary": PageSpec(FP8_SUMMARY_PAGE)}),
        ]
        blocks = 3
        envelope = FP8_SUMMARY_PAGE + MAIN_PAGE
        config = SimpleNamespace(cache_config=SimpleNamespace(prefix_cache_retention_interval=None))
        self.assertEqual(self.scope["get_step5_pool_bytes_per_block"](groups), envelope)
        tensors = self.scope["get_step5_kv_cache_config_from_groups"](config, groups, blocks).kv_cache_tensors
        self.assertEqual(
            [(t.layers[0], t.offset, t.layer_stride, t.block_stride, t.size) for t in tensors],
            [
                ("summary", 0, blocks * FP8_SUMMARY_PAGE, FP8_SUMMARY_PAGE, blocks * envelope),
                ("main", blocks * FP8_SUMMARY_PAGE, blocks * MAIN_PAGE, MAIN_PAGE, blocks * envelope),
                ("other_summary", 0, blocks * FP8_SUMMARY_PAGE, FP8_SUMMARY_PAGE, blocks * envelope),
            ],
        )

    def test_a5_fp8_preserves_uneven_pp2_alias_check(self):
        self.profile.step5_indexer_dtype = "fp8"
        groups = _stage_groups(0, 46, FP8_SUMMARY_PAGE)
        self.assertEqual(self.scope["get_step5_pool_bytes_per_block"](groups), 12 * MAIN_PAGE)
        config = SimpleNamespace(cache_config=SimpleNamespace(prefix_cache_retention_interval=None))
        with self.assertRaisesRegex(ValueError, "Step5 envelope aliasing"):
            self.scope["get_step5_kv_cache_config_from_groups"](config, groups, 5)

    def test_three_page_classes_and_different_layer_order(self):
        groups = [
            _group({"a": PageSpec(MAIN_PAGE), "s": PageSpec(INT8_SUMMARY_PAGE), "t": PageSpec(FP8_SUMMARY_PAGE)}),
            _group({"u": PageSpec(FP8_SUMMARY_PAGE), "b": PageSpec(MAIN_PAGE), "c": PageSpec(MAIN_PAGE)}),
            _group({"r": PageSpec(MAIN_PAGE)}),
        ]
        self.assertEqual(self._check_layout(groups), 2 * MAIN_PAGE + INT8_SUMMARY_PAGE + FP8_SUMMARY_PAGE)

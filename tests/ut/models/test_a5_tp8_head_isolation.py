# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""TP8 head-isolation regressions for the A5 SMLA path.

Covers the boundary guards added so 8-head (TP8) and 64-head (TP1) plans can
never be confused: the runtime q head count must match both the sinks shape and
the metadata plan's recorded ``a5_smla_num_heads`` sidecar.
"""

from __future__ import annotations

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

from vllm_ascend.models.deepseek_v41 import mixed_quant_attention as mqa


def _metadata(num_heads: int, ratio: int = 0, tokens: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        swa=SimpleNamespace(
            a5_smla_plans={ratio: torch.zeros(1024, dtype=torch.int32)},
            a5_smla_num_heads=num_heads,
            ori_sparse_indices=torch.zeros((tokens, 1, 128), dtype=torch.int32),
            ori_topk_length=torch.full((tokens, 1), 6, dtype=torch.int32),
            block_table=torch.zeros((1, 1), dtype=torch.int32),
            query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
            seq_lens=torch.tensor([6], dtype=torch.int32),
        ),
        attention=SimpleNamespace(compress_ratio=ratio, block_table=None, cache_seq_lens=None),
    )


@contextmanager
def _patch_smla(captured: dict[str, Any]):
    def fake_mla(query, **kwargs):
        captured["q_heads"] = query.shape[1]
        captured["metadata"] = kwargs["metadata"]
        captured["cmp_ratio"] = kwargs.get("cmp_ratio")
        return query, None

    with (
        patch.object(mqa, "wait_for_device_metadata", lambda *a, **k: None),
        patch.object(mqa.ops, "mixed_quant_sparse_flash_mla", fake_mla),
    ):
        yield


class TestA5Tp8HeadIsolation(unittest.TestCase):
    def test_qsmla_rejects_sink_head_mismatch(self):
        captured: dict[str, Any] = {}
        metadata = _metadata(num_heads=8)
        # q has 8 heads but sinks declares 64 -> must reject before the kernel runs.
        with _patch_smla(captured), self.assertRaisesRegex(ValueError, "qsmla sinks shape"):
            mqa.qsmla(
                torch.zeros((1, 8, 512)),
                torch.empty(1),
                None,
                metadata,
                None,
                window_size=128,
                sinks=torch.zeros(64),
                softmax_scale=1,
            )
        self.assertFalse(captured)  # kernel never invoked

    def test_qsmla_rejects_sidecar_head_mismatch(self):
        captured: dict[str, Any] = {}
        metadata = _metadata(num_heads=64)
        # Plan was built for 64 heads but runtime q has 8 -> stale/cross-head plan.
        with _patch_smla(captured), self.assertRaisesRegex(RuntimeError, "plan head count mismatch"):
            mqa.qsmla(
                torch.zeros((1, 8, 512)),
                torch.empty(1),
                None,
                metadata,
                None,
                window_size=128,
                sinks=torch.zeros(8),
                softmax_scale=1,
            )
        self.assertFalse(captured)

    def test_qsmla_accepts_matching_8_head_plan(self):
        captured: dict[str, Any] = {}
        metadata = _metadata(num_heads=8)
        q = torch.zeros((3, 8, 512))
        with _patch_smla(captured):
            out = mqa.qsmla(
                q,
                torch.empty(1),
                None,
                metadata,
                None,
                window_size=128,
                sinks=torch.zeros(8),
                softmax_scale=1,
            )
        self.assertIs(out, q)
        self.assertEqual(captured["q_heads"], 8)
        self.assertIs(captured["metadata"], metadata.swa.a5_smla_plans[0])
        self.assertEqual(captured["cmp_ratio"], 1)

    def test_qsmla_forwards_compressed_plan_ratio(self):
        captured: dict[str, Any] = {}
        metadata = _metadata(num_heads=8, ratio=2, tokens=3)
        q = torch.zeros((3, 8, 512))
        cmp_kv = torch.empty((2, 128, 1, 320), dtype=torch.uint8)
        cmp_indices = torch.zeros((3, 512), dtype=torch.int32)
        cmp_lengths = torch.full((3, 1), 16, dtype=torch.int32)
        with _patch_smla(captured):
            out = mqa.qsmla(
                q,
                torch.empty(1),
                cmp_kv,
                metadata,
                cmp_indices,
                compressed_lengths=cmp_lengths,
                window_size=128,
                sinks=torch.zeros(8),
                softmax_scale=1,
            )
        self.assertIs(out, q)
        self.assertIs(captured["metadata"], metadata.swa.a5_smla_plans[2])
        self.assertEqual(captured["cmp_ratio"], 2)

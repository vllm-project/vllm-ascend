# SPDX-License-Identifier: Apache-2.0
"""CPU native planning, slot mapping and real byte-copy prototypes for equal PD rings."""

import ast
import ctypes
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace

import torch
from vllm.models.qwen4_exp.common import qsa_indexer
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager
from vllm.v1.kv_cache_interface import AttentionSpec

ROOT = Path(__file__).resolve().parents[4]
PACKAGE = ModuleType("qwen4_pd_capacity_under_test")
PACKAGE.__path__ = [str(ROOT / "vllm_ascend/models/qwen4_exp")]
sys.modules[PACKAGE.__name__] = PACKAGE
source = ROOT / "vllm_ascend/models/qwen4_exp/qsa.py"
tree = ast.parse(source.read_text(encoding="utf-8"))
definitions = [
    node
    for node in tree.body
    if isinstance(node, ast.ClassDef) and node.name in ("_QSAIndexerCacheBinding", "AscendQSARawKeyCache")
]
namespace = {
    "__name__": PACKAGE.__name__ + ".qsa",
    "__package__": PACKAGE.__name__,
    "QSARawKeyCache": qsa_indexer.QSARawKeyCache,
    "torch": torch,
    "AttentionSpec": AttentionSpec,
    "CircularBufferManager": CircularBufferManager,
}
module = ast.Module(
    body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *definitions],
    type_ignores=[],
)
exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
AscendRaw = namespace["AscendQSARawKeyCache"]


class NativeRawPDContractTest(unittest.TestCase):
    def make(self, ratio, budget, contract):
        config = SimpleNamespace(
            num_speculative_tokens=budget,
            additional_config={"qsa_raw_cache_config": contract},
            compilation_config=SimpleNamespace(static_forward_context={}),
            speculative_config=SimpleNamespace(num_speculative_tokens=budget, max_num_new_slots_for_drafting=0),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=4),
        )
        raw = AscendRaw(
            head_size=8,
            dtype=torch.bfloat16,
            cache_config=SimpleNamespace(block_size=512),
            prefix="model.raw_key_cache",
            vllm_config=config,
            compress_ratio=ratio,
            cache_rope_positions=True,
        )
        return raw, config

    def test_actual_native_planning_and_slot_mapping_share_capacity(self):
        for ratio in (4, 128):
            for budget in (0, 1, 2, 4, 7):
                raw, config = self.make(ratio, budget, {"capacities_by_ratio": {"4": 16, "128": 256}})
                actual = raw.get_kv_cache_config(config)
                capacity = 16 if ratio == 4 else 256
                self.assertEqual(raw.get_block_size_alignment(config), capacity)
                self.assertEqual(actual.spec.block_size, capacity)
                self.assertIs(actual.manager_cls, CircularBufferManager)
                self.assertEqual(actual.spec.head_size, 20)  # key8 + three exact int64 positions
                builder = qsa_indexer.QSAIndexerMetadataBuilder(actual.spec, [raw.prefix], config, torch.device("cpu"))
                self.assertEqual(builder.storage_block_size, capacity)
                self.assertTrue(builder.is_circular_buffer)
                positions = torch.tensor([capacity - 1, capacity, capacity + 1, -1, 7, 9])
                requests = torch.tensor([0, 0, 0, 0, 1, -1])
                slots = qsa_indexer.circular_qsa_slot_mapping(
                    torch.tensor([[2], [0]]), requests, positions, actual.spec.block_size
                )
                torch.testing.assert_close(
                    slots, torch.tensor([3 * capacity - 1, 2 * capacity, 2 * capacity + 1, -1, -1, -1])
                )
        for ratio in (4, 128):
            raw, config = self.make(ratio, 128, {"minimum_capacity": 256})
            self.assertEqual(raw.get_kv_cache_config(config).spec.block_size, 256)
        p, pc = self.make(128, 0, {})
        d, dc = self.make(128, 1, {})
        self.assertEqual(
            (p.get_kv_cache_config(pc).spec.block_size, d.get_kv_cache_config(dc).spec.block_size), (128, 256)
        )

    def test_equal_page_bytes_preserve_open_group_keys_and_int64_rope_at_replay_endpoint(self):
        for ratio, capacity in ((4, 16), (4, 256), (128, 256)):
            for layout in ("HND", "NHD"):
                for endpoint in (0, 1, 3, 4, 5, 127, 128, 129, 255, 256, 257, 16383, 131071):
                    with self.subTest(ratio=ratio, layout=layout, endpoint=endpoint):
                        # Different nonzero page strides model separate packed backing banks.
                        src = torch.empty_strided((3, capacity, 20), (capacity * 20 + 24, 20, 1), dtype=torch.bfloat16)
                        dst = torch.empty_strided((3, capacity, 20), (capacity * 20 + 48, 20, 1), dtype=torch.bfloat16)
                        src.zero_()
                        dst.fill_(999)
                        p = src[1]
                        d = dst[2]
                        key = p[:, :8]
                        rope = p[:, 8:].view(torch.int64)
                        for position in range(max(0, endpoint - capacity), endpoint):
                            key[position % capacity].fill_(position % 127)
                            rope[position % capacity] = torch.tensor(
                                [position, position + (1 << 40), position + (1 << 48)]
                            )
                        # HND/NHD contain one KV head; published component page is contiguous.
                        published = p.unsqueeze(0) if layout == "HND" else p.unsqueeze(1)
                        self.assertEqual(published.numel() * published.element_size(), capacity * 20 * 2)
                        apc_snapshot = p.clone()
                        ctypes.memmove(d.data_ptr(), p.data_ptr(), capacity * 20 * 2)
                        self.assertTrue(torch.equal(d.view(torch.int16), p.view(torch.int16)))
                        # P covers positions [0,E). D replays absolute position E (L=E+1).
                        open_start = endpoint // ratio * ratio
                        for position in range(open_start, endpoint):
                            torch.testing.assert_close(
                                d[position % capacity, :8], torch.full((8,), position % 127, dtype=torch.bfloat16)
                            )
                            self.assertEqual(
                                d[position % capacity, 8:].view(torch.int64).tolist(),
                                [position, position + (1 << 40), position + (1 << 48)],
                            )
                        d[endpoint % capacity, :8].fill_(endpoint % 127)
                        d[endpoint % capacity, 8:].view(torch.int64).copy_(
                            torch.tensor([endpoint, endpoint + (1 << 40), endpoint + (1 << 48)])
                        )
                        for position in range(open_start, endpoint + 1):
                            self.assertEqual(d[position % capacity, 8:].view(torch.int64)[0].item(), position)
                        # A cached prefix at E must survive reuse of the original producer page.
                        p.fill_(777)
                        adopted = torch.zeros_like(d)
                        ctypes.memmove(adopted.data_ptr(), apc_snapshot.data_ptr(), capacity * 20 * 2)
                        for position in range(open_start, endpoint):
                            self.assertEqual(
                                adopted[position % capacity, 8:].view(torch.int64).tolist(),
                                [position, position + (1 << 40), position + (1 << 48)],
                            )


if __name__ == "__main__":
    unittest.main()

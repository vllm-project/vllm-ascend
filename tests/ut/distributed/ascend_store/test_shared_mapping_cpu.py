# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Production sequence mapping and component inventory without vLLM/NPU imports."""

import ast
import hashlib
import importlib.util
import json
import struct
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[4]
_STORE = _ROOT / "vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store"
_SPEC = importlib.util.spec_from_file_location("shared_mapping_under_test", _STORE / "shared_mapping.py")
_MAPPING = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MAPPING
_SPEC.loader.exec_module(_MAPPING)
SequenceLayout = _MAPPING.SequenceLayout
map_sequence_range = _MAPPING.map_sequence_range


@dataclass
class _Attention:
    tokens_per_state: int = 1
    dcp_sharded: bool = True


class _Mla(_Attention):
    pass


@dataclass
class _Indexer(_Mla):
    sfa_dcp_replicated_indexer_size: int = 1
    indexer_cp_size: int = 1


@dataclass
class _State:
    tp_replicated: bool = False


class _Circular:
    pass


class _Uniform:
    pass


def load_inventory():
    # Use the actual dispatch and DCP helper bodies, not a test reimplementation.
    # Only their external cache-spec types are stand-ins in this CPU harness.
    namespace = {
        "hashlib": hashlib,
        "FullAttentionSpec": _Attention,
        "MLAAttentionSpec": _Mla,
        "AscendSFAIndexerCacheSpec": _Indexer,
        "MambaSpec": _State,
        "CircularBufferSpec": _Circular,
        "UniformTypeKVCacheSpecs": _Uniform,
    }

    def load(path, functions, methods=()):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in functions]
        if methods:
            owner = next(
                node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SharedPoolTransfer"
            )
            owner.body = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name in methods]
            nodes.append(owner)
        code = "from __future__ import annotations\n" + ast.unparse(ast.Module(body=nodes, type_ignores=[]))
        exec(compile(code, str(path), "exec"), namespace)

    load(_ROOT / "vllm_ascend/core/kv_cache_interface.py", {"is_circular_kv_cache_spec"})
    load(_ROOT / "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/utils.py", {"get_spec_dcp_size"})
    load(
        _STORE / "shared_transfer.py",
        {"describe_shared_component", "shared_pcp_replica_spec", "shared_pcp_component_kind"},
        {"describe_groups", "prefix_layouts"},
    )
    load(_STORE / "lookup_key.py", {"validate_shared_groups"})
    return SimpleNamespace(**namespace)


def shard_tokens(tokens, size, interleave):
    """Reference placement by physically distributing consecutive token chunks."""
    shards = [[] for _ in range(size)]
    for stripe, first in enumerate(range(0, len(tokens), interleave)):
        shards[stripe % size].extend(tokens[first : first + interleave])
    return shards


class TestSharedSequenceMapping(unittest.TestCase):
    def test_known_token_owners_and_local_offsets(self):
        layout = SequenceLayout(2, 2)
        self.assertEqual(
            [layout.locate(t) for t in range(8)], [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]
        )

    def test_mapping_reconstructs_payload_without_touching_other_tokens(self):
        pairs = [
            ((1, 1), (2, 1)),
            ((2, 1), (1, 1)),
            ((4, 2), (2, 3)),
            ((2, 3), (4, 2)),
            ((2, 8), (2, 1)),
            ((1, 8), (1, 3)),
        ]
        width = 8
        for source_config, destination_config in pairs:
            source, destination = SequenceLayout(*source_config), SequenceLayout(*destination_config)
            for length in (15, 16, 17, 33):
                tokens = list(range(length))
                payload = [struct.pack(">II", t, t ^ 0x55AA) for t in tokens]
                source_bytes = [b"".join(shard) for shard in shard_tokens(payload, *source_config)]
                destination_tokens = shard_tokens(tokens, *destination_config)
                for first, last in ((0, length), (3, length - 1), (7, 7)):
                    for rank, expected in enumerate(destination_tokens):
                        with self.subTest(
                            source=source_config,
                            destination=destination_config,
                            length=length,
                            interval=(first, last),
                            rank=rank,
                        ):
                            output = bytearray(b"\xcc" * (len(expected) * width))
                            touched = set()
                            for copy in map_sequence_range(source, destination, rank, first, last):
                                self.assertGreater(copy.token_count, 0)
                                self.assertGreaterEqual(copy.global_start, first)
                                self.assertLessEqual(copy.global_start + copy.token_count, last)
                                indices = set(range(copy.destination_start, copy.destination_start + copy.token_count))
                                self.assertFalse(touched & indices)
                                touched.update(indices)
                                data = source_bytes[copy.source_rank][
                                    copy.source_start * width : (copy.source_start + copy.token_count) * width
                                ]
                                self.assertEqual(len(data), copy.token_count * width)
                                output[
                                    copy.destination_start * width : (copy.destination_start + copy.token_count) * width
                                ] = data
                            expected_bytes = b"".join(
                                payload[t] if first <= t < last else b"\xcc" * width for t in expected
                            )
                            self.assertEqual(output, expected_bytes)

    def test_replicated_sequence_maps_large_interval_without_token_expansion(self):
        copies = map_sequence_range(SequenceLayout(1, 128), SequenceLayout(), 0, 10**9, 10**9 + 10**7)
        self.assertEqual(len(copies), 1)
        self.assertEqual(
            (copies[0].source_start, copies[0].destination_start, copies[0].token_count), (10**9, 10**9, 10**7)
        )
        self.assertEqual(map_sequence_range(SequenceLayout(2), SequenceLayout(4), 3, 0, 1), ())

    def test_invalid_layout_rank_or_interval_is_rejected(self):
        for value in (True, False, 0, -1, 1.5, "2"):
            for args in ((value, 1), (1, value)):
                with self.subTest(args=args), self.assertRaises(ValueError):
                    SequenceLayout(*args)
        for args in ((True, 0, 1), (-1, 0, 1), (2, 0, 1), (0, -1, 1), (0, 2, 1), (0, 0, 1.5), (0, False, 1)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                map_sequence_range(SequenceLayout(), SequenceLayout(2), *args)
        with self.assertRaises(ValueError):
            SequenceLayout().locate(-1)


class TestSharedComponentInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.production = load_inventory()

    def test_effective_sharding_and_required_adapters_follow_concrete_spec(self):
        cases = [
            (_Mla(), "mla", 4, "token_interleave"),
            (_Mla(dcp_sharded=False), "mla", 1, "token_interleave"),
            (_Mla(tokens_per_state=4), "mla", 4, "component_adapter"),
            (_Indexer(sfa_dcp_replicated_indexer_size=4), "indexer", 1, "component_adapter"),
            (_Indexer(indexer_cp_size=2), "indexer", 2, "component_adapter"),
            (_Attention(), "attention", 4, "component_adapter"),
            (_State(), "recurrent", 1, "state"),
            (_Circular(), "circular", 1, "snapshot"),
        ]
        for spec, kind, shards, mapping in cases:
            with self.subTest(spec=spec):
                result = self.production.describe_shared_component(spec, 4)
                self.assertEqual(
                    (result["kind"], result["sequence_shards"], result["mapping"]), (kind, shards, mapping)
                )
        self.assertTrue(self.production.describe_shared_component(_State(tp_replicated=True), 4)["tp_replicated"])
        for spec in (object(), _Mla(tokens_per_state=0), _Mla(tokens_per_state=1.5)):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                self.production.describe_shared_component(spec, 4)

    def test_manifest_keeps_target_draft_and_mixed_group_ownership(self):
        transfer = self.production.SharedPoolTransfer()
        transfer._registered = True
        transfer.worker = SimpleNamespace(
            kv_cache_config=SimpleNamespace(kv_cache_groups=[None] * 3),
            vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=4)),
        )
        transfer.layouts = {
            0: SimpleNamespace(
                family="attention", specs={"main": _Mla(), "indexer": _Indexer(sfa_dcp_replicated_indexer_size=4)}
            ),
            1: SimpleNamespace(family="state", specs={"kda": _State()}),
        }
        transfer.draft_layouts = {0: SimpleNamespace(family="draft", specs={"draft": _Mla(dcp_sharded=False)})}
        transfer.request_states = {
            2: SimpleNamespace(metadata=SimpleNamespace(cache_family="ring"), specs={"tail": _Circular()})
        }
        transfer.draft_request_states = {}
        manifest = json.loads(json.dumps(transfer.describe_groups()))
        self.assertEqual(self.production.validate_shared_groups(manifest, 3), manifest)
        entries = {(item["group_id"], item["owner"], item["is_draft"]): item for item in manifest["components"]}
        self.assertEqual(
            set(entries),
            {(0, "main", False), (0, "indexer", False), (0, "draft", True), (1, "kda", False), (2, "tail", False)},
        )
        self.assertEqual(entries[0, "main", False]["sequence_shards"], 4)
        self.assertEqual(entries[0, "indexer", False]["sequence_shards"], 1)
        self.assertEqual(entries[0, "draft", True]["sequence_shards"], 1)
        # The inventory is additive. Existing v1 descriptions remain accepted.
        legacy = {key: value for key, value in manifest.items() if key != "components"}
        self.assertEqual(self.production.validate_shared_groups(legacy, 3), legacy)


if __name__ == "__main__":
    unittest.main()

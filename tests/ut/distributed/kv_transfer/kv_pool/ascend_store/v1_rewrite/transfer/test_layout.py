# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from vllm.v1.kv_cache_interface import AttentionSpec

from tests.ut.kvpp_utils import make_cache_config
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.config import resolve_config
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.transfer import layout, partitions

from ..fixtures import engine_config


class TestLayout(TestCase):
    def test_split_heads_on_packed_kv_views_keep_layer_offsets(self):
        target, draft = "model.layers.3.attn", "draft.layers.0.attn"
        spec = AttentionSpec(block_size=2, num_kv_heads=2, head_size=1, dtype=torch.uint8)
        # [block, token, head, K/V] shares storage between the two component views.
        buffers = {name: torch.empty(3, 2, 2, 2, dtype=torch.uint8) for name in (draft, target)}
        views = {name: raw.split(1, dim=-1) for name, raw in buffers.items()}
        cache = SimpleNamespace(
            transfer_group_ids=(0,),
            kv_cache_groups=[SimpleNamespace(host_resident=False)],
            num_blocks=3,
            kv_cache_layout="NHD",
            dspark_draft_layer_names=(draft,),
        )
        keys = (("head0@", ""), ("head1@", ""))
        partitions = [(0, dict.fromkeys(views, spec), keys, [(key, i, True) for i, key in enumerate(keys)])]
        with patch.object(layout, "iter_group_partitions", return_value=partitions):
            lookup, local = layout.build_transfer_layout(None, cache, views, {})

        self.assertEqual(local.draft_layers, (4,))
        for head, entry in enumerate(local.entries[0]):
            self.assertEqual(layout.object_key(entry, b"\xab"), lookup[0][head][0] + "ab")
            expected: list[tuple[int, int, int]] = []
            for layer, name in ((3, target), (4, draft)):
                raw = buffers[name]
                segments = tuple((raw[2, token, head].data_ptr(), 2, len(expected) * 2 + token * 2) for token in (0, 1))
                self.assertEqual(layout.local_segments(entry, block_id=2, layer_id=layer), segments)
                expected.extend(segments)
            self.assertEqual(entry["size_bytes"], 8)
            self.assertEqual(layout.local_segments(entry, block_id=2), tuple(expected))

    def test_decode_write_matches_each_prefill_stage_key_and_payload(self):
        names = tuple(f"model.layers.{i}.attn" for i in range(5))
        spec = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=8, dtype=torch.float16)
        views = {name: torch.empty((3, 2, 8), dtype=torch.float16) for name in names}
        decode = engine_config("kv_consumer", prefill_pp_size=2, save_decode_cache=True)
        prefill = engine_config("kv_producer", decode_pp_size=1)
        prefill.parallel_config.pipeline_parallel_size = 2
        for config in (decode, prefill):
            config.model_config.get_total_num_hidden_layers.return_value = len(names)
        pp = Mock(rank_in_group=0, world_size=1)
        rank0 = Mock(rank_in_group=0)
        with patch.multiple(
            partitions, get_pp_group=lambda: pp, get_tp_group=lambda: rank0, get_pcp_group=lambda: rank0
        ):
            for split, first in ((None, 3), ("1,4", 1)):
                with self.subTest(partition=split):
                    pp.rank_in_group, pp.world_size = 0, 1
                    decode.kv_transfer_config.kv_connector_extra_config["prefill_pp_layer_partition"] = split
                    cache = make_cache_config(dict.fromkeys(names, spec))
                    lookup, writer = layout.build_transfer_layout(decode, cache, views, resolve_config(decode, cache))
                    stage_names = (names[:first], names[first:])

                    def gather(stages, local, group, stage_names=stage_names):
                        signature = next(iter(local[0][0].values()))
                        stages[:] = [({0: dict.fromkeys(layers, signature)}, {}) for layers in stage_names]

                    settings = resolve_config(decode, cache) | {"enable_lookup": True}
                    own_keys, mixed = layout.build_transfer_layout(decode, cache, views, settings)
                    (own_entry,) = mixed.load_entries[0]
                    self.assertEqual((own_entry["key_parts"],), own_keys[0])
                    self.assertTrue(set(own_keys[0]).isdisjoint(lookup[0]))
                    self.assertEqual(mixed.entries, writer.entries)
                    self.assertEqual(own_entry["size_bytes"], 32 * len(names))
                    pp.world_size = 2
                    for stage, entry in enumerate(writer.entries[0]):
                        pp.rank_in_group = stage
                        layers = stage_names[stage]
                        cache = make_cache_config(dict.fromkeys(layers, spec))
                        with patch.object(partitions.dist, "all_gather_object", side_effect=gather):
                            keys, reader = layout.build_transfer_layout(
                                prefill, cache, {n: views[n] for n in layers}, resolve_config(prefill, cache)
                            )
                        (remote,) = reader.entries[0]
                        self.assertEqual(keys, lookup)
                        self.assertEqual(layout.object_key(entry, b"h"), layout.object_key(remote, b"h"))
                        expected = tuple((views[n][1].data_ptr(), 32, i * 32) for i, n in enumerate(layers))
                        self.assertEqual(layout.local_segments(entry, 1), expected)
                        self.assertEqual((entry["size_bytes"], remote["size_bytes"]), (len(layers) * 32,) * 2)
                    self.assertEqual(len(writer.entries[0]), 2)
        decode.kv_transfer_config.kv_connector_extra_config["use_layerwise"] = True
        with self.assertRaisesRegex(NotImplementedError, "PP layouts"):
            resolve_config(decode, cache)

    def test_unaligned_store_reads_only_the_written_prefix_of_each_component(self):
        name = "model.layers.0.attn"
        spec = FullAttentionSpec(block_size=8, num_kv_heads=1, head_size=8, dtype=torch.uint8)
        cache = make_cache_config({name: spec})
        cache.num_blocks = 3
        config = engine_config(discard_partial_chunks=False)
        raw = torch.empty(6, 6, 2, dtype=torch.uint8)
        views = {name: (raw[:, :4, 0], raw[:, :4, 1])}
        key = ("g/", "")
        parts = [(0, {name: spec}, (key,), [(key, 0, True)])]
        settings = resolve_config(config, cache)
        with patch.object(layout, "iter_group_partitions", return_value=parts):
            _, worker = layout.build_transfer_layout(config, cache, views, settings)
            _, complete = layout.build_transfer_layout(
                config, cache, views, settings | {"discard_partial_chunks": True}
            )
        (entry,) = worker.entries[0]
        self.assertEqual(layout.local_segments(entry, 1), layout.local_segments(complete.entries[0][0], 1))
        shortened = layout.partial_store_entry(entry, 5, 8)
        pieces = layout.local_segments(shortened, 1)
        self.assertEqual(shortened["size_bytes"], 10)
        addresses = [ptr + i for ptr, n, _ in pieces for i in range(n)]
        expected = [raw[2 + t // 4, t % 4, component].data_ptr() for component in range(2) for t in range(5)]
        self.assertEqual(addresses, expected)

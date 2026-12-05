# SPDX-License-Identifier: Apache-2.0
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from tests.ut.kvpp_utils import layer_name, make_cache_config, make_kvpp_config, make_kvpp_specs
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.v1_rewrite.transfer import partitions


class TestPartitions(TestCase):
    def test_pp_handshake_includes_all_heads_and_each_tp_replica_has_one_writer(self):
        config = make_kvpp_config(tp=4)
        config.additional_config = {}
        config.speculative_config = None
        config.parallel_config.pipeline_parallel_size = 2
        config.parallel_config.cp_kv_cache_interleave_size = 1
        model = config.model_config = Mock(
            use_mla=False, model="tiny", revision=None, dtype=torch.float16, quantization=None
        )
        model.get_total_num_kv_heads.return_value = 2
        model.hf_config.to_json_string.return_value = "{}"
        spec = FullAttentionSpec(block_size=2, num_kv_heads=1, head_size=8, dtype=torch.float16)
        cache = make_cache_config({layer_name(1): spec})

        def gather(stages, local, group):
            stage, owners = local
            stages[:] = [({0: {layer_name(0): stage[0][layer_name(1)]}}, owners), local]

        tp = Mock()
        with (
            patch.object(partitions, "get_tp_group", return_value=tp),
            patch.object(partitions, "get_pcp_group", return_value=Mock(rank_in_group=0)),
            patch.object(partitions, "get_pp_group", return_value=Mock(rank_in_group=1, world_size=2)),
            patch.object(partitions.dist, "all_gather_object", side_effect=gather),
        ):
            for backend, stage_tag in (("mooncake", "@pp_rank:1@"), ("memcache", "@pp1@")):
                settings = {"peer_tp": 4, "backend": backend, "use_layerwise": True}
                handshake = None
                for rank in range(4):
                    with self.subTest(backend=backend, rank=rank):
                        tp.rank_in_group = rank
                        (group,) = partitions.iter_group_partitions(config, cache, settings)
                        gid, _, keys, local = group
                        if handshake is None:
                            handshake = keys
                        self.assertEqual((gid, keys, len(set(keys))), (0, handshake, 4))
                        ((key, head_slice, writer),) = local
                        self.assertIn(key, keys)
                        self.assertIn(stage_tag, key[0])
                        self.assertEqual((key[1], head_slice, writer), (f"@{rank // 2}", 0, rank % 2 == 0))

    def test_kvpp_only_local_targets_and_replicated_draft_contribute_to_each_writer(self):
        config = make_kvpp_config(tp=2)
        config.parallel_config.cp_kv_cache_interleave_size = 1
        config.speculative_config.draft_model_config = None
        model = config.model_config
        model.model, model.revision, model.dtype, model.quantization = "tiny", None, torch.float16, None
        model.hf_config.to_json_string = Mock(return_value="{}")
        specs = make_kvpp_specs()
        target, other, draft = map(layer_name, (9, 10, 17))
        cache = make_cache_config({target: specs[target]})
        cache.kv_cache_groups.extend(make_cache_config({other: specs[other], draft: specs[draft]}).kv_cache_groups)
        tp = Mock(rank_in_group=1)
        with (
            patch.object(partitions, "get_tp_group", return_value=tp),
            patch.object(partitions, "get_pcp_group", return_value=Mock(rank_in_group=0)),
            patch.object(partitions, "get_pp_group", return_value=Mock(rank_in_group=0, world_size=1)),
            patch("vllm_ascend.core.kv_cache_placement.map_kvpp_layers_to_owners", return_value={target: 0, other: 1}),
        ):
            for rank in (0, 1):
                with self.subTest(rank=rank):
                    tp.rank_in_group = rank
                    first, second = partitions.iter_group_partitions(
                        config, cache, {"peer_tp": 2, "use_layerwise": False}
                    )
                    gid, resident, (only_key,), local = first
                    self.assertEqual((gid, set(resident)), (0, {target} if rank == 0 else set()))
                    self.assertIn("@head_or_tp_rank:0@", only_key[0])
                    self.assertEqual(local, [(only_key, 0, True)] if rank == 0 else [])
                    gid, resident, (key0, key1), local = second
                    self.assertEqual((gid, set(resident)), (1, {draft} if rank == 0 else {other, draft}))
                    key = (key0, key1)[rank]
                    self.assertIn(f"@head_or_tp_rank:{rank}@", key[0])
                    self.assertEqual(local, [(key, 0, True)])

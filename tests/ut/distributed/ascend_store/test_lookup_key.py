import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401

# isort: split
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheGroup, MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import AscendStoreCoordinator
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key import (
    LookupKeyClient,
    LookupKeyServer,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import StoreLookupResult
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker


def _config():
    return SimpleNamespace(
        parallel_config=SimpleNamespace(data_parallel_index=0),
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={}),
    )


class TestBoundedLookup(unittest.TestCase):
    def test_bounded_lookup_requires_all_replicas(self):
        """Exercise client, server, worker and managers with only store I/O faked."""
        for ranks in (1, 2, 4):
            with self.subTest(ranks=ranks), tempfile.TemporaryDirectory(prefix="kv-lookup-") as rpc_dir:
                groups = [
                    KVCacheGroup.from_layers(
                        {
                            "layer.0": FullAttentionManager.layer_config(
                                AttentionSpec(
                                    block_size=16,
                                    num_kv_heads=1,
                                    head_size=1,
                                    dtype=torch.float32,
                                )
                            )
                        }
                    ),
                    KVCacheGroup.from_layers(
                        {
                            "layer.1": MambaManager.layer_config(
                                MambaSpec(
                                    block_size=16,
                                    shapes=((4,),),
                                    dtypes=(torch.float32,),
                                ),
                                enable_prefix_caching=True,
                            )
                        }
                    ),
                ]
                worker = KVPoolWorker.__new__(KVPoolWorker)
                worker.cache_coordinator = AscendStoreCoordinator(
                    groups,
                    16,
                    16,
                    [16, 16],
                    ["default", "default"],
                )
                worker.num_kv_cache_groups = 2
                worker.max_model_len = 64
                worker.kv_send_thread = None
                worker.token_database = MagicMock()
                worker.m_store = MagicMock()
                hashes = [bytes([i]) * 32 for i in range(4)]
                present = {
                    f"g{group}:{h.hex()}@{rank}"
                    for group, blocks in ((0, range(4)), (1, (1, 3)))
                    for h in (hashes[i] for i in blocks)
                    for rank in range(ranks)
                }

                def keys(token_len, block_hashes, mask_num, kv_cache_group_id, chunk_mask):
                    for i, h in enumerate(block_hashes[: token_len // 16]):
                        if i * 16 >= mask_num and (chunk_mask is None or chunk_mask[i]):
                            value = h if isinstance(h, str) else h.hex()
                            yield i * 16, (i + 1) * 16, f"g{kv_cache_group_id}:{value}", h

                worker.token_database.process_token_key_strings.side_effect = keys
                key_variants = MagicMock(
                    side_effect=lambda key, group, all_ranks, ranks=ranks: [f"{key}@{rank}" for rank in range(ranks)]
                )
                worker.m_store.exists.side_effect = lambda values, present=present: [
                    int(key in present) for key in values
                ]
                with (
                    patch.object(worker, "_expand_lookup_key_variants", key_variants),
                    patch(
                        "vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_key.envs.VLLM_RPC_BASE_PATH",
                        rpc_dir,
                    ),
                ):
                    server = LookupKeyServer(worker, _config())
                    client = LookupKeyClient(_config())
                    try:
                        self.assertEqual(
                            client.lookup(48, hashes, [0, 1]),
                            StoreLookupResult(32),
                        )
                        self.assertEqual(worker.m_store.exists.call_count, 2)
                        self.assertTrue(all(c.args[2] for c in key_variants.call_args_list))
                        present.remove(f"g1:{hashes[1].hex()}@{ranks - 1}")
                        self.assertEqual(
                            client.lookup(48, hashes, [0, 1]),
                            StoreLookupResult(0),
                        )
                        self.assertEqual(worker.m_store.exists.call_count, 4)
                    finally:
                        client.close()
                        server.close()

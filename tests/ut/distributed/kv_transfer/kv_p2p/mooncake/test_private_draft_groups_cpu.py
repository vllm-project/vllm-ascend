# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Exercise the real Mooncake control/address paths without importing devices."""

import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[6]
MODULE = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/"


def definitions(file, names, namespace, cls=None):
    source = ROOT / (MODULE + file)
    nodes = ast.parse(source.read_text(encoding="utf-8")).body
    if cls is not None:
        nodes = next(n for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls).body
    nodes = [n for n in nodes if getattr(n, "name", None) in names]
    for node in nodes:
        node.decorator_list = []
    body = [ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes]
    exec(compile(ast.fix_missing_locations(ast.Module(body=body, type_ignores=[])), str(source), "exec"), namespace)
    return namespace


class Tensor:
    shape = (4, 16, 1, 8)

    def __init__(self, address):
        self.address = address

    def numel(self):
        return math.prod(self.shape)

    def data_ptr(self):
        return self.address

    def stride(self, axis=None):
        strides = (160, 8, 8, 1)  # Per-block padding remains part of registration.
        return strides if axis is None else strides[axis]

    def element_size(self):
        return 2

    def untyped_storage(self):
        return NS(nbytes=lambda: 1280)


class FullManager:
    pass


class SlidingManager:
    class Params:
        sliding_window = 16
        extra_retained_tokens = 1


class StateManager:
    class Params:
        num_speculative_blocks = 1
        enable_prefix_caching = False
        num_prefill_checkpoint_blocks = 0


class RingManager:
    pass


class FullSpec:
    dcp_sharded = False


def group(names, *, transfer=True, manager=FullManager):
    spec = FullSpec()
    params = manager.Params() if hasattr(manager, "Params") else NS()
    return NS(
        kv_cache_specs={name: spec for name in names},
        enable_kv_transfer=transfer,
        block_size=16,
        dcp_sharded=False,
        manager_cls=manager,
        manager_config=NS(params=params),
        sliding_window_reach=int(manager is SlidingManager),
    )


class TestPrivateDraftGroups(unittest.TestCase):
    def setUp(self):
        self.namespace = {
            "torch": NS(Tensor=Tensor),
            "RegisterRegions": NS,
            "KV_CACHE_BUFFER_ALIGNMENT": 256,
            "get_kv_cache_tensor_layers": lambda t: t.layers,
            "tensor_storage_key": lambda t: t.address,
        }
        definitions("canonical_conv.py", {"canonical_components"}, self.namespace)
        definitions(
            "utils.py",
            {
                "is_kv_transfer_group",
                "as_kv_cache_tensors",
                "_get_storage_nbytes",
                "_get_tensor_span_nbytes",
                "collect_configured_register_regions",
            },
            self.namespace,
        )
        self.namespace.update(
            {
                "math": math,
                "logger": NS(info=lambda *a: None, debug=lambda *a: None),
                "MambaSpec": type("MambaSpec", (), {}),
                "MLAAttentionSpec": type("MLA", (), {}),
                "SlidingWindowMLASpec": type("SWMLA", (), {}),
                "AscendSFAIndexerCacheSpec": type("Indexer", (), {}),
                "CircularBufferManager": RingManager,
                "MambaManager": StateManager,
                "SlidingWindowManager": SlidingManager,
                "get_spec_dcp_size": lambda *a, **k: 1,
                "MooncakeTransferMetadata": NS,
                "validate_register_region_count": lambda regions: None,
                "cdiv": lambda a, b: (a + b - 1) // b,
            }
        )
        definitions(
            "base_worker.py",
            {"_build_kv_cache_spec_mappings", "register_kv_caches"},
            self.namespace,
            "MooncakeBaseConnectorWorker",
        )
        definitions(
            "base_scheduler.py",
            {"_get_transfer_block_ids", "_needs_prefill_token_truncation"},
            self.namespace,
            "MooncakeBaseConnectorScheduler",
        )
        definitions("connector.py", {"get_loaded_kv_cache_group_ids"}, self.namespace, "MooncakeBaseConnector")

    def worker(self, groups, address_bias=0):
        caches = {
            name: Tensor(address_bias + 4096 * (index + 1))
            for index, name in enumerate(name for g in groups for name in g.kv_cache_specs)
        }
        config = NS(
            num_blocks=4,
            kv_cache_groups=groups,
            kv_cache_layout="HND",
            kv_cache_tensors=[NS(layers=[name], size=1280) for name in caches],
        )
        worker = NS(
            kv_cache_config=config,
            ascend_config=NS(kvpp_config=NS(size=1)),
            vllm_config=NS(parallel_config=NS(cp_kv_cache_interleave_size=16)),
            pcp_rank=0,
            tp_rank=0,
            tp_size=1,
            dcp_size=1,
            engine_id="peer",
            te_rpc_port=9000,
            block_size=16,
            side_channel_host="local",
            handshake_port=9001,
            _validate_kv_sharing_layers=lambda c: None,
            _get_transfer_block_layout=lambda *a, **k: ((16, 1, 8), False),
        )
        worker._build_kv_cache_spec_mappings = lambda: self.namespace["_build_kv_cache_spec_mappings"](worker)
        worker._register_transfer_buffers = lambda ptrs, lengths: setattr(worker, "registered", (ptrs, lengths))
        self.namespace["register_kv_caches"](worker, caches)
        return worker

    def test_pp_projection_and_two_decode_replicas_keep_local_wire_slots(self):
        # P PP2 has no drafter. Its projection preserves an empty group slot.
        p0 = self.worker([group(["target.a"]), group([]), group(["target.c"])])
        p1 = self.worker([group([]), group(["target.b"]), group([])])
        self.assertEqual(p0.transfer_metadata.group_indices, [0, 2])
        self.assertEqual(p1.transfer_metadata.group_indices, [1])
        for rank in (0, 1):
            with self.subTest(decode_dp_rank=rank):
                # A private group in the middle proves no implicit tail-only rule.
                decode = self.worker(
                    [
                        group(["target.a"]),
                        group(["draft.private"], transfer=False),
                        group(["target.b"]),
                        group(["target.c"]),
                    ],
                    address_bias=rank * 65536,
                )
                self.assertEqual(decode.transfer_metadata.layer_names, ["target.a", "target.b", "target.c"])
                self.assertEqual(decode.transfer_metadata.group_indices, [0, 2, 3])
                self.assertEqual(decode.registered[1], [1280] * 3)
                self.assertNotIn(decode.kv_caches["draft.private"].data_ptr(), decode.registered[0])
                by_name = dict(zip(decode.transfer_metadata.layer_names, decode.transfer_metadata.group_indices))
                for peer in (p0, p1):
                    for name, remote_group in zip(
                        peer.transfer_metadata.layer_names, peer.transfer_metadata.group_indices
                    ):
                        self.assertIn(name, by_name)
                        self.assertIn(remote_group, (0, 1, 2))
                loaded = self.namespace["get_loaded_kv_cache_group_ids"](
                    NS(_kv_cache_config=decode.kv_cache_config), NS(kv_transfer_params={})
                )
                self.assertEqual(loaded, (0, 2, 3))  # The draft bank must still be zeroed.

    def test_scheduler_private_slots_and_target_policies_do_not_drift(self):
        groups = [
            group(["full"]),
            group(["private"], transfer=False, manager=SlidingManager),
            group(["window"], manager=SlidingManager),
            group(["state"], manager=StateManager),
            group(["ring"], manager=RingManager),
        ]
        scheduler = NS(kv_cache_groups=groups, dcp_size=1)
        ids = ([1, 2, 3, 4], [91, 92, 93, 94], [5, 6, 7, 8], [10, 11], [20])
        wire = self.namespace["_get_transfer_block_ids"](scheduler, ids, 64)
        self.assertEqual(wire, ([1, 2, 3, 4], [], [6, 7, 8], [10], [20]))
        self.assertEqual(ids[1], [91, 92, 93, 94])
        scheduler.kv_cache_groups = groups[:2]
        scheduler.vllm_config = NS(model_config=NS(hf_config=NS(compress_ratios=None)))
        self.assertFalse(self.namespace["_needs_prefill_token_truncation"](scheduler))

    def test_legacy_groups_default_to_transfer_and_virtual_loads_none(self):
        legacy = group(["target"])
        del legacy.enable_kv_transfer
        worker = self.worker([legacy])
        self.assertEqual(worker.transfer_metadata.group_indices, [0])
        self.assertEqual(worker.registered[1], [1280])
        adapter = NS(_kv_cache_config=NS(transfer_group_ids=(0, 2)))
        self.assertEqual(self.namespace["get_loaded_kv_cache_group_ids"](adapter, NS(kv_transfer_params={})), (0, 2))
        connector = NS(_kv_cache_config=worker.kv_cache_config)
        self.assertEqual(self.namespace["get_loaded_kv_cache_group_ids"](connector, NS(kv_transfer_params={})), (0,))
        self.assertEqual(
            self.namespace["get_loaded_kv_cache_group_ids"](connector, NS(kv_transfer_params={"do_virtual": True})), ()
        )


if __name__ == "__main__":
    unittest.main()

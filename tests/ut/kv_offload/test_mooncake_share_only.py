# SPDX-License-Identifier: Apache-2.0
"""share_only (offload_shared_indexer_only) support in MooncakeConnectorV1.

Under share_only the D-side splits main layers into shared (host-pool) and
full-resident (per-rank NPU paged) layers. The MemFabric READ layout must
route only the shared layers through the sparse Host GVA destinations;
full-resident layers return None so the normal tensor registration provides
their per-rank NPU caches as READ destinations (MLA replicated pulls).
"""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

pytest.importorskip("vllm")

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import (  # noqa: E402
    MooncakeConnectorWorker,
)

_MANAGER_GETTER = (
    "vllm_ascend.distributed.kv_transfer.sparse_kv_offload.sparse_kv_offload_manager.get_sparse_kv_offload_manager"
)


def _make_worker(*, sparse_enabled: bool = True) -> MooncakeConnectorWorker:
    worker = MooncakeConnectorWorker.__new__(MooncakeConnectorWorker)
    worker.transfer_backend = "memfabric"
    worker.kv_role = "kv_consumer"
    worker.sparse_kv_offload_enabled = sparse_enabled
    worker.num_blocks = 16
    worker._is_index_cache_layer = lambda _: False
    return worker


def _share_only_manager():
    return SimpleNamespace(
        layer_name_to_offload_id={"model.layers.1.self_attn": 0},
        full_resident_layer_names=["model.layers.0.self_attn"],
        gvas_k_bases=[0x100000],
        gvas_v_bases=[0x200000],
        cpu_block_lens=[(1024, 512)],
    )


def test_full_resident_layer_returns_none_for_per_rank_npu_routing():
    worker = _make_worker()
    with patch(_MANAGER_GETTER, return_value=_share_only_manager()):
        assert worker._get_sparse_offload_main_layout("model.layers.0.self_attn") is None


def test_shared_layer_still_routes_to_host_gvas_under_share_only():
    worker = _make_worker()
    with patch(_MANAGER_GETTER, return_value=_share_only_manager()):
        layout = worker._get_sparse_offload_main_layout("model.layers.1.self_attn")
    assert layout == [
        (0x100000, 1024, 1024, (16, 1024), 1),
        (0x200000, 512, 512, (16, 512), 1),
    ]


def test_unknown_layer_without_share_only_still_raises():
    worker = _make_worker()
    manager = SimpleNamespace(
        layer_name_to_offload_id={},
        full_resident_layer_names=[],
        gvas_k_bases=[0x100000],
        gvas_v_bases=[0x200000],
        cpu_block_lens=[(1024, 512)],
    )
    with (
        patch(_MANAGER_GETTER, return_value=manager),
        pytest.raises(KeyError, match="no Host layout"),
    ):
        worker._get_sparse_offload_main_layout("model.layers.0.self_attn")


def test_manager_without_full_resident_attr_keeps_legacy_behavior():
    # Older/partial managers (e.g. before share_only) do not expose the
    # attribute; shared layers must keep working.
    worker = _make_worker()
    manager = SimpleNamespace(
        layer_name_to_offload_id={"model.layers.1.self_attn": 0},
        gvas_k_bases=[0x100000],
        gvas_v_bases=[0x200000],
        cpu_block_lens=[(1024, 512)],
    )
    with patch(_MANAGER_GETTER, return_value=manager):
        layout = worker._get_sparse_offload_main_layout("model.layers.1.self_attn")
    assert layout is not None and layout[0][0] == 0x100000


def _make_registration_worker(kv_caches, manager):
    """Worker with just enough state for register_kv_caches's layer loop.

    Thread startup and region publication are patched out; the test asserts
    the per-layer destination routing decisions only.
    """
    from vllm.v1.kv_cache_interface import MLAAttentionSpec, UniformTypeKVCacheSpecs

    worker = _make_worker()
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            is_deepseek_mla=True,
            hf_text_config=SimpleNamespace(index_topk=2048, model_type="glm5_moe"),
            get_total_num_kv_heads=MagicMock(return_value=1),
        ),
        speculative_config=None,
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
    )
    shared_spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    full_spec = MLAAttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    worker.total_layers = 2
    worker.kv_cache_config = SimpleNamespace(
        num_blocks=16,
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=["model.layers.1.self_attn"],
                kv_cache_spec=UniformTypeKVCacheSpecs(
                    block_size=16, kv_cache_specs={"model.layers.1.self_attn": shared_spec}
                ),
            ),
            SimpleNamespace(
                layer_names=["model.layers.0.self_attn"],
                kv_cache_spec=UniformTypeKVCacheSpecs(
                    block_size=16, kv_cache_specs={"model.layers.0.self_attn": full_spec}
                ),
            ),
        ],
    )
    worker._layer_specs = {
        "model.layers.1.self_attn": shared_spec,
        "model.layers.0.self_attn": full_spec,
    }
    worker._is_hma_required = False
    worker.use_hybrid = False
    worker.tp_rank = 0
    worker.tp_size = 1
    worker.block_size = 16
    worker.pcp_size = 1
    worker.dcp_size = 1
    worker.engine = "engine"
    worker.engine_id = "decode-0"
    worker.local_engine_id = "decode-0"
    worker.local_handshake_port = 21000
    worker.handshake_port = 21000
    worker.side_channel_port = 21001
    worker.te_rpc_port = 21002
    worker.transfer_session = ""
    worker._prefill_tp_size = 8
    worker._prefill_pp_size = 1
    worker._prefill_pp_layer_partition = [(0, 2)]
    worker.pp_layer_indices = [(0, 2)]
    worker.kv_caches = kv_caches
    worker._sync_sparse_shared_main_across_tp = False
    worker.sparse_shared_main_group_ids = set()
    return worker


@pytest.mark.skipif(
    os.environ.get("FSA_CPU_STUB_RUN") == "1",
    reason="register_kv_caches serialization needs real vllm/msgspec; run in CI",
)
def test_register_routes_full_resident_to_npu_and_shared_to_gva():
    full_k = torch.zeros(16, 16, 1, 576, dtype=torch.bfloat16)
    full_v = torch.zeros(16, 16, 1, 576, dtype=torch.bfloat16)
    kv_caches = {
        # Shared offload layer: the six-element runtime tuple (NPU entries are
        # None in pure PD mode; only the host pools and workspaces exist).
        "model.layers.1.self_attn": (None, None, "cpu_k", "cpu_v", "tk", "tv"),
        # Full-resident layer: standard per-rank paged (k, v) pair.
        "model.layers.0.self_attn": (full_k, full_v),
    }
    worker = _make_registration_worker(kv_caches, _share_only_manager())
    with (
        patch(_MANAGER_GETTER, return_value=_share_only_manager()),
        patch(
            "vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector.enable_sfa_dcp_replicated_indexer",
            return_value=False,
        ),
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector.KVCacheRecvingThread") as recv_thread_cls,
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector.validate_register_region_count"),
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector.RegisterRegions") as regions_cls,
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector.global_memfabric_te"),
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector.get_ip", return_value="127.0.0.1"),
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector.MooncakeAgentMetadata"),
    ):
        regions_cls.return_value = SimpleNamespace(ptrs=[], lengths=[])
        fake_thread = MagicMock()
        fake_thread.ready_event.is_set.return_value = True
        recv_thread_cls.return_value = fake_thread
        worker.register_kv_caches(kv_caches)

    # Shared layer: registered destinations are the manager's Host GVAs.
    shared_layer_idx = next(
        idx for idx, (spec, layers) in worker.kv_group2layeridx.items() if "model.layers.1.self_attn" in layers
    )
    full_layer_idx = next(
        idx for idx, (spec, layers) in worker.kv_group2layeridx.items() if "model.layers.0.self_attn" in layers
    )
    # Destination arrays are indexed by metadata layer position, not group id:
    # rebuild the layer-name -> metadata index from the registration order.
    metadata_idx = {}
    for group_id, (spec, layer_indices) in worker.kv_group2layeridx.items():
        for layer_name, layer_idx in zip(spec["layer_names"], layer_indices):
            metadata_idx[layer_name] = layer_idx
    shared_meta = metadata_idx["model.layers.1.self_attn"]
    full_meta = metadata_idx["model.layers.0.self_attn"]

    assert worker.kv_caches_base_addr[shared_meta] == [0x100000, 0x200000]
    assert worker.block_len_per_addr[shared_meta] == [1024, 512]
    assert worker.kv_caches_base_addr[full_meta] == [full_k.data_ptr(), full_v.data_ptr()]
    assert worker.block_len_per_addr[full_meta] == [
        full_k.element_size() * 16 * 1 * 576,
        full_v.element_size() * 16 * 1 * 576,
    ]
    # Only the shared group is marked as sparse shared main.
    assert shared_layer_idx in worker.sparse_shared_main_group_ids
    assert full_layer_idx not in worker.sparse_shared_main_group_ids

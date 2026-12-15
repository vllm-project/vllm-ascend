# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Unit tests for Kimi K3.1 feature stack (AscendStore layerwise + KV offload + MultiConnector)."""

from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole, SupportsHMA
from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import OffloadingConnector
from vllm.v1.hisparse.types import SparseKVResidencyUpdate
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheTensor, MambaSpec

from vllm_ascend.core.kv_cache_compat import KVCacheGroupSpec
from vllm_ascend.core.kv_cache_interface import AscendMLAAttentionSpec, AscendSFAIndexerCacheSpec
from vllm_ascend.distributed.kv_transfer import ascend_multi_connector as amc
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.cache_planner import (
    get_cache_reuse_policy,
    plan_layerwise_cache_reuse,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.kv_offload.native.offloading_connector import (
    AscendOffloadingConnector,
    _canonicalize_split_cache,
)
from vllm_ascend.models.kimi_k3.cache_reuse import KIMI_K31_CACHE_REUSE_POLICY
from vllm_ascend.models.kimi_k3.paired_sfa_cache import paired_sfa_cache_config, paired_sfa_cache_groups
from vllm_ascend.patch.worker.patch_hisparse_runtime import update_hisparse_residency
from vllm_ascend.worker.v2 import utils as v2_utils


def test_kimi_k31_cache_reuse_policy_and_planner():
    vllm_config = NS(
        model_config=NS(
            hf_config=NS(model_type="kimi_k31"),
            hf_text_config=NS(model_type="kimi_linear"),
            get_total_num_hidden_layers=lambda: 16,
        ),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=False),
        cache_config=NS(
            prefix_cache_retention_interval=None,
            num_gpu_blocks_override=None,
        ),
        kv_transfer_config=NS(
            kv_connector="AscendStoreConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "use_layerwise": True,
                "backend": "memcache",
                "layerwise_num_shared_buffers": 2,
                "layerwise_independent_layers": [0],
            },
        ),
    )

    policy = get_cache_reuse_policy(vllm_config)
    assert policy is KIMI_K31_CACHE_REUSE_POLICY

    main_spec = AscendMLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=576, dtype=torch.bfloat16)
    indexer_spec = AscendSFAIndexerCacheSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )
    mamba_spec = MambaSpec(
        shapes=((4, 128), (128, 128)),
        dtypes=(torch.bfloat16, torch.bfloat16),
        block_size=128,
        page_size_padded=main_spec.real_page_size_bytes,
        mamba_cache_mode="align",
    )
    specs = {}
    for layer_id in range(16):
        if layer_id % 4 == 3:
            specs[f"language_model.model.layers.{layer_id}.self_attn.attn"] = main_spec
            specs[f"language_model.model.layers.{layer_id}.self_attn.indexer"] = indexer_spec
        else:
            specs[f"language_model.model.layers.{layer_id}.self_attn.attn"] = mamba_spec
    groups = paired_sfa_cache_groups(vllm_config, specs)
    kv_cache_config = paired_sfa_cache_config(vllm_config, groups, num_blocks=16)

    layout = plan_layerwise_cache_reuse(kv_cache_config, vllm_config)
    assert layout is not None
    assert layout.has_layer_reuse
    assert layout.independent_layers == [0]
    assert len(layout.kv_cache_tensors) > 0
    assert layout.kv_cache_tensors[0].size < kv_cache_config.kv_cache_tensors[0].size


def test_native_offload_coalesces_adjacent_packed_dcp_indexer():
    # Simulate DCP=2 replicated C8 indexer: 2 physical blocks per manager block,
    # each physical block packs [key (16B) | scale (8B)] contiguously (stride=24B).
    num_blocks = 4
    factor = 2
    k_bytes = 16
    s_bytes = 8
    phys_bytes = k_bytes + s_bytes
    raw = torch.arange(num_blocks * factor * phys_bytes, dtype=torch.uint8)
    pages = raw.view(num_blocks * factor, phys_bytes)
    k_view = pages[:, :k_bytes].view(num_blocks * factor, 4, 4)
    s_view = pages[:, k_bytes:].view(torch.float32).view(num_blocks * factor, 2)

    views = _canonicalize_split_cache(
        (k_view, s_view),
        num_blocks=num_blocks,
        unpadded_page_size_bytes=phys_bytes * factor,
    )
    assert len(views) == 1
    view, copy_bytes = views[0]
    assert copy_bytes == phys_bytes * factor
    assert view.shape == (num_blocks, phys_bytes * factor)
    assert view.stride() == (phys_bytes * factor, 1)
    assert view.data_ptr() == raw.data_ptr()


def test_multi_connector_rejects_shared_buffer_reuse_with_offloading_connector(monkeypatch):
    class FakeOffloading(OffloadingConnector):
        def __init__(self):
            pass

        def request_finished_all_groups(self, request, block_ids):
            return False, None

    class FakeStore(SupportsHMA):
        def set_external_slot_release_waiter(self, waiter):
            return True

        def request_finished_all_groups(self, request, block_ids):
            return False, None

    class FakePD(SupportsHMA):
        is_producer = True
        connector_worker = object()
        supports_layerwise_buffer_reuse = True

        def wait_for_layer_reuse(self, layer_idx: int) -> None:
            pass

        def request_finished_all_groups(self, request, block_ids):
            return False, None

    def fake_super_init(self, vllm_config, role, kv_cache_config):
        self._connectors = [FakePD(), FakeStore(), FakeOffloading()]
        self._kv_transfer_config = vllm_config.kv_transfer_config

    monkeypatch.setattr(amc.MultiConnector, "__init__", fake_super_init)
    monkeypatch.setattr(amc, "get_layerwise_reuse_layout", lambda cfg: object())
    monkeypatch.setattr(amc, "uses_sfa_dspark_kv_transfer", lambda cfg: False)
    monkeypatch.setattr(amc, "has_hisparse_cache_layout", lambda cfg: False)

    vllm_config = NS(
        kv_transfer_config=NS(
            kv_role="kv_producer",
            is_kv_producer=True,
            is_kv_consumer=False,
            kv_connector_extra_config={"connectors": []},
        ),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=False),
        speculative_config=None,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=4,
        kv_cache_tensors=[KVCacheTensor(64, ["l0"], 64, 16)],
        kv_cache_groups=[KVCacheGroupSpec(["l0"], MambaSpec(((2,),), (torch.float16,), 16))],
    )

    with pytest.raises(ValueError, match="layerwise_num_shared_buffers.*OffloadingConnector"):
        amc.AscendMultiConnector(vllm_config, KVConnectorRole.WORKER, kv_cache_config)


def test_ascend_v2_kv_block_zeroer_slices_hisparse_strided_indexer(monkeypatch):
    @dataclass
    class FakeGroup:
        layer_names: list[str]

    captured: list[tuple[torch.Tensor, int]] = []

    class FakeZeroer:
        def __init__(self, device, attn_groups_iter, kernel_block_sizes, static_forward_context, num_blocks, **kw):
            for grp in attn_groups_iter:
                for name in grp.layer_names:
                    kv = static_forward_context[name].kv_cache
                    assert kv.shape[0] % num_blocks == 0
                    captured.append((kv, num_blocks))

    monkeypatch.setattr(v2_utils, "KVBlockZeroer", FakeZeroer)
    num_blocks, stride = 8, 5
    dense_indexer = torch.zeros(((num_blocks - 1) * stride + 1, 16, 1, 4), dtype=torch.bfloat16)
    group = FakeGroup(layer_names=["indexer.0"])
    ctx = {"indexer.0": NS(kv_cache=(dense_indexer,), hisparse_block_stride=stride)}

    v2_utils.AscendV2KVBlockZeroer(
        device=torch.device("cpu"),
        attn_groups_iter=[group],
        kernel_block_sizes=[16],
        static_forward_context=ctx,
        num_blocks=num_blocks,
    )
    assert len(captured) == 1
    assert captured[0][0].shape[0] == num_blocks
    assert captured[0][0].stride(0) == dense_indexer.stride(0) * stride


def test_patch_hisparse_residency_updates_contiguously():
    residency = torch.zeros((2, 4, 6), dtype=torch.int32)
    request_state_indices = torch.tensor([3, 1], dtype=torch.int32)
    updates = {
        "req-a": SparseKVResidencyUpdate(pages=(0, 2), block_ids=((11, 12), (21, 22))),
        "req-b": SparseKVResidencyUpdate(pages=(4,), block_ids=((13,), (23,))),
    }

    update_hisparse_residency(residency, updates, ["req-a", "req-b"], request_state_indices)

    assert residency[0, 3, 0].item() == 11
    assert residency[0, 3, 2].item() == 12
    assert residency[1, 3, 0].item() == 21
    assert residency[1, 3, 2].item() == 22
    assert residency[0, 1, 4].item() == 13
    assert residency[1, 1, 4].item() == 23
    assert residency.sum().item() == 11 + 12 + 21 + 22 + 13 + 23


def test_ascend_offloading_connector_ignores_pp_handshake_metadata():
    connector = AscendOffloadingConnector.__new__(AscendOffloadingConnector)
    connector.set_xfer_handshake_metadata_pp_aware({(0, 0): NS(), (1, 0): NS()})

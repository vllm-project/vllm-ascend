# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3 indexer pages must follow the kernel block table."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_compat import (
    KVCacheGroupSpec,
    SlidingWindowSpec,
    get_group_layer_layouts,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec
from vllm_ascend.models.minimax_m3 import MiniMaxM3SparseAttention
from vllm_ascend.models.minimax_m3.msa_m3 import AscendMiniMaxM3IndexerBackend, get_indexer_cp_size
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import get_kv_cache_coordinator
from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.v2 import attn_utils

if not vllm_version_is("0.34.0"):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager


@pytest.mark.parametrize(
    ("scheduler_block_size", "indexer_cp_size", "expected_pages"),
    [(128, 1, 2), (256, 1, 4), (512, 1, 8), (256, 2, 2), (512, 4, 2), (512, 2, 4), (1024, 4, 4)],
)
@pytest.mark.parametrize("scale_dim", [0, 1])
def test_indexer_views_split_scheduler_blocks_into_kernel_pages(
    monkeypatch, scheduler_block_size, indexer_cp_size, expected_pages, scale_dim
):
    name = "model.layers.3.self_attn.indexer.k_cache"
    spec = AscendSFAIndexerCacheSpec(
        block_size=scheduler_block_size,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        scale_dim=scale_dim,
        scale_dtype=torch.float32,
        indexer_cp_size=indexer_cp_size,
    )
    config = KVCacheConfig(
        num_blocks=2,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec)],
    )
    group = SimpleNamespace(
        kernel_block_size=None,
        kv_cache_spec=spec,
        kv_cache_group_id=0,
        layer_names=[name],
        backend=AscendMiniMaxM3IndexerBackend,
    )
    local_block_size = scheduler_block_size // indexer_cp_size
    key = torch.arange(2 * local_block_size * 128).to(torch.bfloat16)
    raw = [key.view(torch.uint8)]
    if scale_dim:
        scales = torch.arange(2 * local_block_size, dtype=torch.float32)
        raw.append(scales.view(torch.uint8))
    expected_page_bytes = expected_pages // 2 * 128 * (128 * torch.bfloat16.itemsize + scale_dim * 4)
    assert spec.block_size == scheduler_block_size
    assert spec.page_size_bytes == expected_page_bytes
    assert sum(t.numel() for t in raw) == 2 * expected_page_bytes
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: SimpleNamespace())

    cache = attn_utils._reshape_kv_cache_v2([group], {name: tuple(raw)}, "auto", [128], {}, kv_cache_config=config)[
        name
    ]

    assert cache[0].shape == (expected_pages, 128, 128)
    assert cache[0].data_ptr() == key.data_ptr()
    torch.testing.assert_close(cache[0].flatten(), key)
    if scale_dim:
        assert cache[1].shape == (expected_pages, 128, 1)
        assert cache[1].data_ptr() == scales.data_ptr()
        torch.testing.assert_close(cache[1].flatten(), scales)


def _minimax_groups(config, tp):
    args = dict(num_kv_heads=1, head_size=128, dtype=torch.bfloat16)
    attention = SimpleNamespace(
        num_kv_heads=1, head_dim=128, kv_cache_torch_dtype=torch.bfloat16, kv_cache_dtype="auto"
    )
    shards = tp if config.attention_config.indexer_decode_cp else 1
    specs = {
        "main": MiniMaxM3SparseAttention.get_kv_cache_spec(attention, config),  # type: ignore[arg-type]
        "draft": SlidingWindowSpec(block_size=128, sliding_window=128, **args),
        "main.index_cache": AscendSFAIndexerCacheSpec(
            block_size=128 * shards, indexer_cp_size=shards, max_tp_shards=shards, **args
        ),
    }
    assert specs["main"].block_size == (  # type: ignore[union-attr]
        128 * shards if config.scheduler_config.disable_hybrid_kv_cache_manager else 128
    )
    if not vllm_version_is("0.34.0"):
        draft = specs["draft"]
        specs = {name: FullAttentionManager.layer_config(spec) for name, spec in specs.items()}
        specs["draft"] = SlidingWindowManager.layer_config(draft, sliding_window=128)
    return AscendKVCacheConfigBuilder().get_kv_cache_groups(config, specs, resolve_dcp_interleave=False)


def _config(tp, max_len):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=max_len,
            use_mla=False,
            supports_kv_cache_grouping=False,
            hf_config=SimpleNamespace(model_type="minimax_m3", architectures=["MiniMaxM3SparseForCausalLM"]),
            hf_text_config=SimpleNamespace(num_hidden_layers=1, index_n_heads=4, layer_types=["minimax_m3_sparse"]),
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            tensor_parallel_size=tp,
            cp_kv_cache_interleave_size=128,
        ),
        max_in_flight_tokens=512,
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        cache_config=SimpleNamespace(
            cache_dtype="auto",
            prefix_match_unit=None,
            enable_prefix_caching=True,
            block_size=128,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
            prefix_cache_retention_interval=None,
            num_gpu_blocks_override=None,
        ),
        attention_config=SimpleNamespace(hisparse_config=None, indexer_decode_cp=True),
        kv_transfer_config=None,
        additional_config={},
        quant_config=None,
    )


@pytest.mark.parametrize("tp", [2, 4])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("layout", [KVCacheLayout.BLHNC, KVCacheLayout.BLNHC, KVCacheLayout.LBNHC])
def test_minimax_dcp_physical_page_budget(tp, enabled, layout, monkeypatch):
    config = _config(tp, 131073)
    config.attention_config.indexer_decode_cp = enabled
    hybrid = layout != KVCacheLayout.BLHNC
    config.scheduler_config.disable_hybrid_kv_cache_manager = not hybrid
    config.cache_config.get_resolved_kv_cache_layout = lambda: layout
    shards = tp if enabled else 1
    groups = _minimax_groups(config, tp)
    layouts = {name: spec for group in groups for name, spec in get_group_layer_layouts(group).items()}
    by_name = {name: group for group in groups for name in group.layer_names}
    page_bytes = 128 * 128 * torch.bfloat16.itemsize
    if not hybrid:
        assert len(groups) == 1 and all(s.block_size == 128 * shards for s in layouts.values())
        assert {name: spec.page_size_bytes for name, spec in layouts.items()} == {
            "main": 2 * shards * page_bytes,
            "draft": 2 * shards * page_bytes,
            "main.index_cache": page_bytes,
        }
    else:
        assert by_name["draft"] is not by_name["main"]
        assert layouts["main"].block_size == layouts["draft"].block_size == layouts["draft"].sliding_window == 128
        if not vllm_version_is("0.34.0"):
            assert issubclass(by_name["main"].manager_cls, FullAttentionManager)
            assert issubclass(by_name["draft"].manager_cls, SlidingWindowManager)
        if layout == KVCacheLayout.LBNHC:
            assert by_name["main"] is not by_name["main.index_cache"]
            assert layouts["main.index_cache"].block_size == 256 * shards
            assert layouts["main"].page_size_bytes == layouts["main.index_cache"].page_size_bytes == 2 * page_bytes
    built = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(config, groups, 5)
    if vllm_version_is("0.34.0"):
        from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config  # type: ignore[attr-defined]

        scheduler_cache = generate_scheduler_kv_cache_config([built])
    else:
        scheduler_cache = deepcopy(built)
    assert scheduler_cache.num_blocks == built.num_blocks == 5
    config.cache_config.block_size = min(spec.block_size for spec in layouts.values())
    assert get_indexer_cp_size(config) == shards  # Final scheduling spans may exceed the initial 128-token page.
    if not hybrid:
        assert resolve_kv_cache_block_sizes(scheduler_cache, config) == (128 * shards, 128 * shards)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: config)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: {})
    for name, tensors in attn_utils._allocate_kv_cache(built, {}, torch.device("meta")).items():
        tensors = (tensors,) if isinstance(tensors, torch.Tensor) else tensors
        assert sum(t.untyped_storage().nbytes() for t in tensors) == 5 * layouts[name].page_size_bytes
    assert config.parallel_config.decode_context_parallel_size == 1


@pytest.mark.parametrize("tp", [2, 4])
def test_minimax_group_admission_prefix_reuse_and_recycling(tp):
    config = _config(tp, 512)
    plan = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(config, _minimax_groups(config, tp), 8)
    if vllm_version_is("0.34.0"):
        from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config  # type: ignore[attr-defined]

        plan = generate_scheduler_kv_cache_config([plan])
    else:
        plan = deepcopy(plan)
    block_size = 128 * tp
    coordinator = get_kv_cache_coordinator(
        kv_cache_config=plan,
        max_model_len=512,
        max_in_flight_tokens=512,
        enable_caching=True,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        hash_block_size=block_size,
        scheduler_block_size=block_size,
    )
    pool = coordinator.block_pool
    (manager,) = coordinator.single_type_managers
    assert manager.block_pool is pool and manager._null_block is pool.null_block
    capacity = pool.get_num_free_blocks()
    block_count = 512 // block_size
    assert coordinator.get_num_blocks_to_allocate("cold", 512, ([],), 0, 0, 0, 512) == block_count
    (blocks,) = coordinator.allocate_new_blocks("cold", 512, 512)
    assert pool.get_num_free_blocks() == capacity - block_count
    hashes = [n.to_bytes(4, "big") for n in range(block_count)]
    request = SimpleNamespace(request_id="cold", block_hashes=hashes)
    pool.cache_full_blocks(request, blocks, 0, block_count, block_size, 0)
    coordinator.free("cold" if vllm_version_is("0.34.0") else request)
    hits, length, *_ = coordinator.find_longest_cache_hit(hashes, 512)
    assert length == 512 and hits == (blocks,)
    kwargs = {} if vllm_version_is("0.34.0") else {"num_tokens_main_model": 512}
    coordinator.allocate_new_computed_blocks("reuse", hits, 512, 0, **kwargs)
    assert all(b.ref_cnt == 1 for group in hits for b in group)
    request.request_id = "reuse"
    coordinator.free("reuse" if vllm_version_is("0.34.0") else request)
    assert pool.get_num_free_blocks() == capacity and coordinator.reset_prefix_cache()
    assert coordinator.find_longest_cache_hit(hashes, 512)[1] == 0

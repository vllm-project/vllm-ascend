# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch
from vllm.config import CacheConfig
from vllm.v1.core import kv_cache_planning, kv_cache_utils
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec

from tests.ut.kvpp_utils import cache_model_config
from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec
from vllm_ascend.models.deepseek_v41.cache_config import (
    DSV41_INT8_CACHE_DTYPE,
    DeepseekV41CacheMixin,
    get_deepseek_v41_pool_bytes_per_block,
    group_layer_configs,
    place_deepseek_v41_cache,
)
from vllm_ascend.utils import vllm_version_is

INT8_BLOCK_BYTES = 2 * (128 << 10)


def _cache_configs(int8_long_kv=False):
    configs = {}
    for layer in range(40):
        prefix = f"model.layers.{layer}.self_attn"
        configs[prefix + ".swa_cache"] = SlidingWindowManager.layer_config(
            AscendMLAAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=512,
                dtype=torch.bfloat16,
                model_version="deepseek_v41",
            ),
            sliding_window=128,
        )
        if layer not in (2, 8, 14, 20):
            continue
        ratio = 1 if layer == 20 else 2
        common = dict(block_size=128, num_kv_heads=1, tokens_per_state=ratio, model_version="deepseek_v41")
        configs[prefix + ".long_kv_cache"] = FullAttentionManager.layer_config(
            AscendMLAAttentionSpec(
                **common,
                head_size=544,
                dtype=torch.int8,
                scale_dtype=torch.float32,
                cache_dtype_str=DSV41_INT8_CACHE_DTYPE if int8_long_kv else None,
            )
        )
        configs[prefix + ".indexer.k_cache"] = FullAttentionManager.layer_config(
            AscendMLAAttentionSpec(**common, head_size=128, dtype=torch.int8, scale_dim=1, scale_dtype=torch.float16)
        )
        if ratio == 2:
            configs[prefix + ".compressor.state_cache"] = CircularBufferManager.layer_config(
                AttentionSpec(block_size=32, num_kv_heads=1, head_size=1024, dtype=torch.float32, head_size_v=0)
            )
    return configs


def _cache_groups(configs):
    return group_layer_configs(configs)


@pytest.mark.parametrize("a5,head_size", [(True, 512), (False, 256)])
def test_int8_long_kv_rejects_unsupported_layout(monkeypatch, a5, head_size):
    from vllm_ascend.models.deepseek_v41 import cache_config

    monkeypatch.setattr(cache_config, "uses_a5_packed_cache", lambda: a5)
    with pytest.raises(ValueError, match="INT8 long KV requires A2/A3 and head size 512"):
        cache_config.make_mla_cache_spec(block_size=128, head_size=head_size, compress_ratio=2, int8_long_kv=True)


@pytest.mark.parametrize("draft_layers", [0, 3])
def test_int8_long_kv_views_and_capacity(draft_layers):
    from tests.deepseek_v41_utils import allocate_cache_views

    configs = _cache_configs(int8_long_kv=True)
    for layer in range(draft_layers):
        configs[f"model.mtp.{layer}.swa_cache"] = configs["model.layers.0.self_attn.swa_cache"]
    groups = _cache_groups(dict(reversed(list(configs.items()))))
    assert [len(g.layer_names) for g in groups] == [8, 2, 1] + [2] * 20 + ([2, 1] if draft_layers else [])
    assert groups == _cache_groups(configs)
    assert len({name for g in groups for name in g.layer_names}) == len(configs)
    page = INT8_BLOCK_BYTES
    assert _pool_bytes_per_block(groups) == page
    runtime = NS(cache_config=CacheConfig(prefix_cache_retention_interval=None))
    cfg = place_deepseek_v41_cache(runtime, groups, num_blocks=3)
    assert cfg.num_blocks == 3 and cfg.has_mixed_precision_kv_cache
    assert all(d.size == 3 * page and d.block_stride == page // 2 for d in cfg.kv_cache_tensors)
    (raw,), caches = allocate_cache_views(cfg)
    assert raw.numel() == 3 * page
    for group in groups:
        # The members of one table are simultaneous owners of the same ID.
        page_views = []
        for name in group.layer_names:
            view = caches[name]
            for component in view if isinstance(view, tuple) else (view,):
                assert component.shape[0] == cfg.num_blocks
                assert component.stride(0) * component.element_size() == page // 2
                page_views.append(component)
        for i, view in enumerate(page_views, 1):
            view[-1].fill_(i)
        for i, view in enumerate(page_views, 1):
            assert torch.all(view[-1] == i)
            assert torch.count_nonzero(view[:-1]) == 0

    legacy = _cache_groups(_cache_configs())
    assert get_deepseek_v41_pool_bytes_per_block(legacy) == 4 * (128 << 10)


def test_int8_long_kv_rejects_padded_ring_pages():
    configs = _cache_configs(int8_long_kv=True)
    # An extra C1 source overflows a ring slot even with 128-token blocks.
    for suffix in ("long_kv_cache", "indexer.k_cache"):
        configs[f"model.layers.24.self_attn.{suffix}"] = configs[f"model.layers.20.self_attn.{suffix}"]
    groups = _cache_groups(configs)
    runtime = NS(cache_config=CacheConfig(prefix_cache_retention_interval=None))
    with pytest.raises(ValueError, match="contiguous C2 ring pages"):
        place_deepseek_v41_cache(runtime, groups, num_blocks=3)


def test_int8_long_kv_block_copy():
    from tests.deepseek_v41_utils import allocate_cache_views
    from vllm_ascend.worker.utils import copy_kv_cache_blocks_inplace

    groups = _cache_groups(_cache_configs(int8_long_kv=True))
    runtime = NS(cache_config=CacheConfig(prefix_cache_retention_interval=None))
    cfg = place_deepseek_v41_cache(runtime, groups, num_blocks=3)
    (raw,), caches = allocate_cache_views(cfg)
    raw.fill_(1)
    slots = raw.view(2, cfg.num_blocks, -1)
    slots[:, 1].fill_(7)
    slots[:, 2].fill_(13)
    copy_kv_cache_blocks_inplace(caches.values(), cfg.num_blocks, [KVCacheBlockCopy(1, 2), KVCacheBlockCopy(2, 1)])
    assert torch.all(slots[:, 1] == 13) and torch.all(slots[:, 2] == 7)
    assert torch.all(slots[:, 0] == 1)


@pytest.mark.parametrize("owner,ratio", [(20, 1), (2, 2)])
def test_four_pcp_replicas_restore_and_store_int8_kv_in_their_packed_slots(monkeypatch, owner, ratio):
    from tests.deepseek_v41_utils import allocate_cache_views
    from vllm_ascend.attention import dsa_v41
    from vllm_ascend.attention.context_parallel import dsa_v41_cp

    configs = _cache_configs(int8_long_kv=True)
    groups = _cache_groups(configs)
    cfg = place_deepseek_v41_cache(NS(cache_config=CacheConfig()), groups, num_blocks=6)
    # Each PCP peer owns the front and back chunk of a prefill. Two physical
    # blocks in reverse order catch any accidental use of a local position.
    ranks = [[0, 7], [1, 6], [2, 5], [3, 4]]
    tokens = torch.arange(1, 9, dtype=torch.float32)
    scales = tokens[:, None] * torch.arange(1, 9)[None, :]
    codes = torch.arange(-32, 32, dtype=torch.int8).expand(8, 8, 64)
    latent = (codes.float() * scales[:, :, None]).view(8, 512)
    gathered = latent[sum(ranks, [])]
    restore = torch.argsort(torch.tensor(sum(ranks, [])))
    rows = torch.arange(128 - 4, 128 + 4)
    coords = torch.stack((torch.where(rows < 128, 4, 1), rows.remainder(128) // ratio), 1).int()
    if ratio == 2:
        coords[rows % 2 == 0] = -1
    meta = NS(
        swa=NS(num_input_tokens=8),
        rope=lambda *_: (rows, rows),
        indexer=NS(cache=NS(slot_mapping=coords)),
        compressor=NS(cache=NS(slot_mapping=coords), state=NS(c2_source_cos=rows, c2_source_sin=rows)),
    )
    local_swa = object.__new__(dsa_v41_cp.AscendDSAV41PCPMetadata)
    local_swa.local_num_tokens_after_padding = 2
    local_swa.hidden_restore_idx = restore

    def quantize(groups, *, dst_type):
        scale = groups.abs().amax(1) / 32
        return (groups / scale[:, None]).round().to(dst_type), scale

    def scatter(view, slots, updates):
        valid = slots[:, 0] >= 0
        view[slots[valid, 0].long(), slots[valid, 1].long()] = updates[valid]

    monkeypatch.setattr("torch_npu.npu_dynamic_quant", quantize, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_scatter_nd_update_sk", scatter, raising=False)
    monkeypatch.setattr(dsa_v41.AscendDSAV41Impl, "_apply_rotary", lambda *_: None)
    impl = object.__new__(dsa_v41_cp.AscendDSAV41PCPImpl)
    impl.role = NS(compress_ratio=ratio)
    impl._quantize_indexer_query = lambda *_: None
    impl._compress_local_c2 = lambda attn, hidden, *_: hidden
    expected_rows = torch.cat((codes.reshape(8, 512), scales.contiguous().view(torch.int8)), dim=-1)
    for rank_rows in ranks:
        (backing,), views = allocate_cache_views(cfg)
        backing.fill_(29)
        name = f"model.layers.{owner}.self_attn.long_kv_cache"
        view = views[name]

        def all_gather(local, dim, rank_rows=rank_rows):
            assert dim == 0 and torch.equal(local, latent[rank_rows])
            return gathered

        group = NS(all_gather=all_gather)
        monkeypatch.setattr(dsa_v41_cp, "get_pcp_group", lambda group=group: group)
        attn = NS(
            head_dim=512,
            rotary_emb=NS(layername="rope"),
            compressor=torch.nn.Identity(),
            indexer=NS(update_keys=lambda *_: None),
            long_kv_cache=NS(kv_cache=view, spec=configs[name].spec),
        )
        impl._compress_and_write_caches(attn, latent[rank_rows], None, None, NS(swa=local_swa), meta)
        expected = torch.full_like(backing, 29)
        for row, (block, slot) in enumerate(coords.tolist()):
            if block >= 0:
                start = view.storage_offset() + block * view.stride(0) + slot * 544
                expected[start : start + 544] = expected_rows[row]
        # Includes both slots, all ring/index aliases and the null page.
        assert torch.equal(backing, expected)


def test_h8_smoke_maps_long_and_swa_rows_into_the_shared_pool(monkeypatch):
    from tests.deepseek_v41_utils import pack_test_caches
    from vllm_ascend.models.deepseek_v41 import cache_config

    monkeypatch.setattr(cache_config, "uses_a5_packed_cache", lambda: False)
    table = torch.tensor([[1, 0]], dtype=torch.int32)
    slots = torch.tensor([[0, 3], [-1, -1], [1, 0]], dtype=torch.int32)
    caches = {
        layer: (torch.full((2, 128 if layer == 20 else 64, 1, 544), layer, dtype=torch.int8), slots, None)
        for layer in (2, 8, 14, 20)
    }
    layers = {i: (None, None, None, torch.full((1, 128, 1, 512), i, dtype=torch.bfloat16)) for i in range(2, 40)}
    long, long_ids, swa = pack_test_caches(caches, layers, table, torch.zeros_like(table), 1)
    assert long_ids.tolist() == [[2, 1]]
    assert set(swa) == set(layers)
    for layer, (view, mapped, _) in long.items():
        assert mapped.tolist() == [[1, 3], [-1, -1], [2, 0]]
        assert torch.equal(view[1:3], caches[layer][0])
        assert torch.count_nonzero(view[0]) == 0
    for layer, (view, ids) in swa.items():
        assert ids.min() > 2 and ids[0, 0] == ids[0, 1]
        assert torch.equal(view[ids[0, 0]].unsqueeze(0), layers[layer][3])
        assert torch.count_nonzero(view[0]) == 0


def _plan_int8_long_kv(pcp, tp):
    from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder

    layer_configs = _cache_configs(int8_long_kv=True)
    runtime = NS(
        model_config=cache_model_config(
            DeepseekV41CacheMixin,
            max_model_len=1024,
            original_max_model_len=1024,
            hf_config=NS(model_type="deepseek_v41"),
        ),
        max_in_flight_tokens=256,
        scheduler_config=NS(disable_hybrid_kv_cache_manager=False, max_num_seqs=2),
        parallel_config=NS(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=1,
            max_dcp_size=1,
            tensor_parallel_size=tp,
        ),
        cache_config=CacheConfig(prefix_cache_retention_interval=None),
        attention_config=NS(hisparse_config=None),
        kv_transfer_config=None,
        speculative_config=None,
    )
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(runtime, layer_configs)
    assert kv_cache_planning._pool_bytes_per_block_from_builder(builder, runtime, groups) == INT8_BLOCK_BYTES
    budgets = [(256 + i) * INT8_BLOCK_BYTES + 17 for i in range(8)]
    with patch(
        "vllm.platforms.current_platform.get_kv_cache_config_builder_cls",
        return_value="vllm_ascend.core.kv_cache_config_builder.AscendKVCacheConfigBuilder",
    ):
        if vllm_version_is("0.35.0"):
            ranks = kv_cache_planning.get_kv_cache_configs(runtime, [layer_configs] * 8, budgets, groups)
            return kv_cache_utils.generate_scheduler_kv_cache_config(ranks), ranks
        return kv_cache_planning.plan_kv_cache(runtime, [layer_configs] * 8, budgets, groups)


@pytest.mark.parametrize("pcp,tp", [(1, 8), (4, 2)])
def test_int8_long_kv_rank_planner(pcp, tp):
    scheduler, ranks = _plan_int8_long_kv(pcp, tp)
    assert scheduler.num_blocks == 256 and len(scheduler.kv_cache_groups) == 23
    assert scheduler.needs_kv_cache_zeroing
    assert len(ranks) == 8
    for rank in ranks:
        assert rank.num_blocks == scheduler.num_blocks and rank.needs_kv_cache_zeroing
        assert rank.kv_cache_tensors == ranks[0].kv_cache_tensors
        assert {d.size for d in rank.kv_cache_tensors} == {rank.num_blocks * INT8_BLOCK_BYTES}


def test_all_groups_share_one_block_pool_and_reuse_prefix():
    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    scheduler, _ = _plan_int8_long_kv(pcp=1, tp=8)
    mgr = KVCacheManager(
        scheduler,
        1024,
        128,
        128,
        max_in_flight_tokens=256,
        enable_caching=True,
    )
    pool = mgr.block_pool
    assert len(mgr.coordinator.single_type_managers) == 23
    assert all(m.block_pool is pool for m in mgr.coordinator.single_type_managers)
    initial = pool.get_num_free_blocks()
    hashes = [bytes([i]) * 32 for i in range(1, 5)]
    first = Request("first", [1] * 512, SamplingParams(max_tokens=1), None, block_hasher=lambda _: hashes)
    allocated = mgr.allocate_slots(first, 512)
    assert allocated is not None
    ids = [b.block_id for group in allocated.blocks for b in group if not b.is_null]
    assert len(ids) == len(set(ids)) == initial - pool.get_num_free_blocks()
    mgr.free(first)
    assert pool.get_num_free_blocks() == initial
    revisit = Request("revisit", [1] * 512, SamplingParams(max_tokens=1), None, block_hasher=lambda _: hashes)
    hits, tokens, _ = mgr.get_computed_blocks(revisit)
    assert tokens == 384
    assert all(b is pool.blocks[b.block_id] for group in hits.blocks for b in group if not b.is_null)
    assert mgr.allocate_slots(revisit, 128, num_new_computed_tokens=tokens, new_computed_blocks=hits) is not None
    mgr.free(revisit)
    assert mgr.reset_prefix_cache() and pool.get_num_free_blocks() == initial

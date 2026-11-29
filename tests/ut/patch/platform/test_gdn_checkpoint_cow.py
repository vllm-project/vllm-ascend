# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointBuilder
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from vllm_ascend.attention import gdn_attn_builder as worker
from vllm_ascend.core.kv_cache_interface import can_reuse_cow_checkpoint
from vllm_ascend.patch.platform import patch_mamba_block_aligned_split as platform


def _mamba_spec(block_size):
    return MambaSpec(
        block_size=block_size,
        shapes=((4, 4),),
        dtypes=(torch.bfloat16,),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        mamba_cache_mode="align",
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=64,
    )


def _qwen3_sched(block_size):
    model = SimpleNamespace(
        is_hybrid=True,
        hf_config=SimpleNamespace(model_type="qwen3_5"),
        architectures=("Qwen3_5MoeForCausalLM",),
    )
    groups = [
        SimpleNamespace(
            kv_cache_spec=FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.bfloat16)
        ),
        SimpleNamespace(kv_cache_spec=_mamba_spec(block_size)),
    ]
    return SimpleNamespace(
        mamba_has_prefill_checkpoint_blocks=True,
        mamba_partial_cache_hit=True,
        block_size=block_size,
        vllm_config=SimpleNamespace(use_v2_model_runner=True, model_config=model, kv_transfer_config=None),
        kv_cache_config=SimpleNamespace(kv_cache_groups=groups),
        cache_config=SimpleNamespace(block_size=block_size),
        hash_block_size=128,
        num_hash_lookahead_tokens=0,
        mamba_prefill_checkpoint_alignment=64,
    )


def test_same_column_requires_a_scoped_cow_plan():
    geometry = (1152, 1800, 1792, 128, 640, 64)
    assert not platform._is_checkpoint_valid(*geometry)
    with platform.allow_gdn_cow_checkpoint():
        assert platform._is_checkpoint_valid(*geometry)
        assert not platform._is_checkpoint_valid(1152, 1800, 1791, 128, 640, 64)
    assert not platform._is_checkpoint_valid(*geometry)


def test_block_aligned_checkpoint_stays_on_the_split_export():
    # 1280 is a 640-token block boundary inside a same-column query.
    assert not can_reuse_cow_checkpoint(1024, 1800, 1280, 128, 640, 64)


def test_earlier_shared_page_is_a_cow_checkpoint():
    # TP2 2K: hit 1280, block 1152, checkpoint 1920. The write column is the
    # shared 1152-token page, one page before the restored partial page.
    assert can_reuse_cow_checkpoint(1280, 2048, 1920, 128, 1152, 64)


@pytest.mark.parametrize("block_size", [640, 1152])
def test_scheduler_defers_to_native_mid_block_reuse(monkeypatch, block_size):
    # Both cases hit 1152 and reach the prompt end. #66938 handles the 640
    # geometry. The 1152 boundary is a shared page and stays on the Ascend plan.
    def native(start, end, position, hash_size, block, alignment):
        return (end + block - 1) // block - 2 >= start // block

    monkeypatch.setattr(platform, "_original_valid", native)
    sched = _qwen3_sched(block_size)
    fresh = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=1800, num_tokens=1800)
    resumed = SimpleNamespace(num_computed_tokens=1152, num_prompt_tokens=1800, num_tokens=1800)
    other = SimpleNamespace(
        is_hybrid=True,
        hf_config=SimpleNamespace(model_type="kimi_linear"),
        architectures=("KimiLinearForCausalLM",),
    )
    scope = platform._planned_cow.set({})
    try:
        plan = platform.should_allow_scheduler_cow(sched, fresh, 648, 1152, 0)
        assert plan == ((1152, 1800, 1792) if block_size == 1152 else None)
        assert platform.should_allow_scheduler_cow(sched, resumed, 648, 0, 0) == plan
        assert platform.should_allow_scheduler_cow(sched, fresh, 648, 1152, 8) is None
        assert platform.should_allow_scheduler_cow(sched, fresh, 640, 1152, 0) is None
        sched.mamba_partial_cache_hit = False
        assert platform.should_allow_scheduler_cow(sched, fresh, 648, 1152, 0) is None
        if block_size == 1152:
            sched.mamba_partial_cache_hit = True
            longer = SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=2048, num_tokens=2048)
            assert platform.should_allow_scheduler_cow(sched, longer, 768, 1280, 0) == (1280, 2048, 1920)
        sched.vllm_config.model_config = other
        assert platform.should_allow_scheduler_cow(sched, fresh, 648, 1152, 0) is None
    finally:
        platform._planned_cow.reset(scope)


def test_earlier_page_is_copied_without_replacing_the_partial_hit(monkeypatch):
    source = SimpleNamespace(is_null=False)
    partial = SimpleNamespace(is_null=False)
    cow = SimpleNamespace(is_null=False)
    calls = []

    def apply_cow(manager, request_id, block_idx, source_block, cow_block):
        calls.append((block_idx, source_block, cow_block))
        manager.req_to_blocks[request_id][block_idx] = cow_block

    monkeypatch.setattr(platform, "_original_add_local", lambda *args: None)
    monkeypatch.setattr(platform, "_original_allocate_new_blocks", lambda *args: ["running"])
    monkeypatch.setattr(platform, "_apply_cow", apply_cow)
    manager = SimpleNamespace(
        block_size=1152,
        req_to_blocks={"hot": [source, partial]},
        _checkpoints={"hot": (1920, 0)},
        _partial_hit_reqs={"hot": (1, partial)},
        num_cached_block={"hot": 1},
        block_pool=SimpleNamespace(get_new_blocks=lambda n: [cow]),
    )
    scope = platform._planned_cow.set({"hot": (1280, 2048, 1920)})
    try:
        platform._add_local_computed_blocks(manager, "hot", (source, partial), 1280, 0)
        allocated = platform._allocate_new_blocks(manager, "hot", 2048, 2048)
    finally:
        platform._planned_cow.reset(scope)
    assert manager._partial_hit_reqs == {"hot": (1, partial)}
    assert calls == [(0, source, cow)]
    assert manager.req_to_blocks["hot"][0] is cow
    assert allocated == [cow, "running"]


def test_unplanned_request_keeps_native_cache_bookkeeping(monkeypatch):
    calls = []
    monkeypatch.setattr(platform, "_original_add_local", lambda *args: calls.append("add"))
    monkeypatch.setattr(platform, "_original_apply_cow", lambda *args: calls.append("copy"))
    manager = SimpleNamespace(
        block_size=1152,
        req_to_blocks={"native": [object()]},
        _checkpoints={"native": (1792, 0)},
        _partial_hit_reqs={},
        num_cached_block={"native": 0},
    )
    scope = platform._planned_cow.set({"other": (1152, 1800)})
    try:
        platform._add_local_computed_blocks(manager, "native", (), 1152, 0)
        platform._apply_cow(manager, "native", 0, None, None)
    finally:
        platform._planned_cow.reset(scope)
    assert calls == ["add", "copy"]
    assert manager._partial_hit_reqs == {}
    assert manager.num_cached_block == {"native": 0}


def test_checkpoint_exports_inside_the_prefill_chunk(monkeypatch):
    spec = _mamba_spec(640)
    config = SimpleNamespace(
        cache_config=SimpleNamespace(hash_block_size=128, cache_hit_alignment_tokens=128),
        speculative_config=None,
        num_hash_lookahead_tokens=0,
        kv_transfer_config=None,
    )
    monkeypatch.setattr(MambaPrefillCheckpointBuilder, "build", lambda *args: None)
    monkeypatch.setattr(worker, "async_tensor_h2d", torch.tensor)
    builder = worker.AscendMambaPrefillCheckpointBuilder(config, spec)
    starts = torch.tensor([0, 648, 1296])
    # Row 1 ends at 700. Its checkpoint is the block boundary 640, so the
    # split export remains and this row stays at offset 0.
    common = SimpleNamespace(
        query_start_loc=starts,
        query_start_loc_cpu=starts,
        seq_lens_cpu_upper_bound=torch.tensor([1800, 700]),
        block_table_tensor=torch.tensor([[0, 21, 26], [0, 12, 27]]),
    )
    result = builder.build(common, [0, 1])
    assert result.offsets == [640, 0]
    assert result.state_indices[0].item() == 21
    assert result.state_indices[1].item() != 12


@pytest.mark.parametrize("block_size", [640, 1152])
def test_allocator_preserves_the_cached_source_and_exact_checkpoint(block_size):
    from dataclasses import replace

    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import init_none_hash

    from tests.v1.core.prefix_cache.test_partial_prefix_cache_hits import make_full_mamba_manager
    from tests.v1.core.test_prefix_caching import make_request

    init_none_hash(sha256)
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=128,
        full_block_size=block_size,
        mamba_block_size=block_size,
        num_prefill_checkpoint_blocks=1,
    )
    mamba = manager.coordinator.single_type_managers[1]
    mamba.kv_cache_spec = replace(mamba.kv_cache_spec, mamba_type=MambaAttentionBackendEnum.GDN_ATTN)
    assert mamba.cache_hit_alignment_tokens == 128
    assert mamba.has_prefill_checkpoint_blocks
    assert platform.supports_gdn_checkpoint_cow(mamba.kv_cache_spec)
    assert mamba._apply_cow.__func__ is platform._apply_cow
    shared = list(range(1170))
    seed = make_request("seed", shared + [39999], 128, sha256)
    assert manager.allocate_slots(seed, 1171) is not None
    manager.free(seed)
    manager.new_step_starts()

    prompt = shared + list(range(3000, 3630))
    hot = make_request("hot", prompt, 128, sha256)
    hits, start, _ = manager.get_computed_blocks(hot)
    assert start == 1152
    source = hits.blocks[1][-1]
    token = platform._planned_cow.set({"hot": (1152, 1800, 1792)})
    try:
        assert manager.allocate_slots(hot, 648, start, hits) is not None
    finally:
        platform._planned_cow.reset(token)
    col = (1152 - 1) // block_size
    assert mamba._checkpoints.get("hot") == (1792, col)
    checkpoint, running = manager.get_blocks("hot").blocks[1][col : col + 2]
    assert len({source.block_id, checkpoint.block_id, running.block_id}) == 3
    copies, retained = manager.take_kv_cache_block_copies()
    assert KVCacheBlockCopy(source.block_id, checkpoint.block_id) in copies
    manager.block_pool.free_blocks(retained)
    assert source.block_hash_num_tokens == 1152
    assert checkpoint.block_hash_num_tokens == 1792
    manager.free(hot)
    manager.new_step_starts()

    replay = make_request("replay", prompt, 128, sha256)
    sibling = make_request("sibling", shared + list(range(4000, 4630)), 128, sha256)
    assert manager.get_computed_blocks(replay)[1] == 1792
    assert manager.get_computed_blocks(sibling)[1] == 1152

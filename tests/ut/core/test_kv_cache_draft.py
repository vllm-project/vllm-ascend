# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder, _pool_bytes_per_block_from_builder
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import KVQuantMode, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

import vllm_ascend.patch.platform.patch_single_type_kv_cache_manager  # noqa: F401
from tests.ut.distributed.kv_transfer.kv_connector_utils import create_request
from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_draft import compact_draft_pages, get_native_draft_pools

BLOCK = 4608


def _hybrid(tp=2, block_size=BLOCK, draft_dtype=torch.bfloat16):
    hf_config = SimpleNamespace(model_type="qwen3_5_moe")
    config = SimpleNamespace(
        model_config=SimpleNamespace(supports_kv_cache_grouping=False, hf_config=hf_config, hf_text_config=hf_config),
        cache_config=SimpleNamespace(
            prefix_match_unit=None,
            enable_prefix_caching=True,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout[config.cache_config.kv_cache_layout],
            kv_cache_layout="LBHNC",
            prefix_cache_retention_interval=0,
            cache_dtype="int8",
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        speculative_config=SimpleNamespace(method="dflash", num_speculative_tokens=5),
        kv_transfer_config=None,
        additional_config={},
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    target = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=256,
        dtype=torch.int8,
        kv_quant_mode=KVQuantMode.CUSTOM,
        state_content_bytes=516,
        block_stride_alignment=MultipleOf(128),
    )
    draft = dict(
        num_kv_heads=8 // tp, head_size=128, dtype=draft_dtype, is_draft=True, block_stride_alignment=MultipleOf(128)
    )
    full = FullAttentionSpec(block_size=block_size, **draft)
    state = MambaSpec(
        block_size=block_size,
        shapes=((8, 12288 // tp), (64 // tp, 128, 128), (64 // tp, 6, 257)),
        dtypes=(torch.bfloat16, torch.float32, torch.float32),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        page_size_padded=full.real_page_size_bytes // 2,
    )
    swa = DFlashSlidingWindowManager.layer_config(
        SlidingWindowSpec(block_size=128, sliding_window=4096, **draft),
        sliding_window=4096,
        num_speculative_tokens=5,
        max_in_flight_steps=2,
        num_lookahead_tokens=5,
    )
    return config, {
        "draft": replace(FullAttentionManager.layer_config(full), is_draft=True),
        **{f"target{i}": FullAttentionManager.layer_config(target) for i in range(15)},
        **{f"state{i}": MambaManager.layer_config(state, enable_prefix_caching=True) for i in range(45)},
        **{f"swa{i}": replace(swa, is_draft=True) for i in range(5)},
    }


def _plan(config, layers, num_blocks=2):
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
    plan = builder.get_kv_cache_config_from_groups(config, groups, num_blocks=num_blocks)
    budget = _pool_bytes_per_block_from_builder(builder, config, groups)
    assert {t.size for t in plan.kv_cache_tensors} == {num_blocks * budget}
    return plan


@pytest.mark.parametrize(
    "tp,connector,window,heads",
    [(2, "MooncakeConnectorV2", 1152, 4), (4, "MooncakePullConnector", 2304, 2), (2, "MooncakePushConnector", 1152, 2)],
)
@pytest.mark.parametrize("draft_dtype", [torch.bfloat16, torch.float16])
def test_draft_storage_and_budget(tp, connector, window, heads, draft_dtype):
    config, layers = _hybrid(tp, draft_dtype=draft_dtype)
    config.kv_transfer_config = KVTransferConfig(kv_connector=connector, kv_role="kv_consumer")
    # A narrower first layer must keep its own shape and respect the widest layer's capacity.
    first = layers["swa0"]
    spec = replace(
        first.spec, block_size=BLOCK, num_kv_heads=heads, page_size_padded=layers["draft"].spec.page_size_bytes
    )
    layers["swa0"] = replace(first, spec=spec)
    plan = _plan(config, layers)
    groups = plan.kv_cache_groups
    assert {"draft", "target0"} <= groups[0].kv_cache_specs.keys()
    assert [g.block_size for g in groups] == [BLOCK] * 4 + [window]
    assert [groups[-1].kv_cache_specs[name].num_kv_heads for name in ("swa0", "swa1")] == [heads, 8 // tp]

    # SWA and GDN reuse target slots at different IDs. The full draft needs its own slot.
    target = 2_392_848 if tp == 2 else BLOCK * 516  # At TP2 the GDN replay state sets the aligned stride.
    full = layers["draft"].spec.real_page_size_bytes
    slots = {
        name: (d.offset + i * d.layer_stride, d.block_stride)
        for d in plan.kv_cache_tensors
        for i, name in enumerate(d.layers)
    }
    assert slots["swa0"] == slots["target0"] == slots["state0"]
    assert slots["draft"][1] == full
    end = 0
    for offset, stride in sorted(set(slots.values())):
        assert offset == end
        end += plan.num_blocks * stride
    assert end == plan.kv_cache_tensors[0].size == plan.num_blocks * (15 * target + full)


@pytest.mark.parametrize(
    "tp,block_size,unit,window,prompt,ids",
    [
        (2, 2432, None, 2432, 2048, 5),  # 19 kernel pages: shrinking to one would cost 21 IDs.
        (2, 2432, 64, 2432, 2048, 5),
        (2, BLOCK, 128, 1152, 4096, 8),
        (2, 6400, 64, 1280, 4096, 8),
        (4, BLOCK, 1152, 2304, 4608, 8),
        (2, BLOCK, 2304, 2304, 4608, 8),
        (2, BLOCK, None, 1152, 4608, 10),
    ],
)
def test_window_cost_and_prefix_hit(tp, block_size, unit, window, prompt, ids):
    config, layers = _hybrid(tp, block_size=block_size)
    config.cache_config.prefix_match_unit = unit
    plan = _plan(config, layers, num_blocks=24)
    assert plan.kv_cache_groups[-1].block_size == window
    scheduler, hashing = resolve_kv_cache_block_sizes(plan, config)
    assert (scheduler, hashing) == (block_size, unit or window)
    manager = KVCacheManager(plan, max_model_len=8192, scheduler_block_size=scheduler, hash_block_size=hashing)
    request = create_request(request_id=1, num_tokens=prompt + 1, block_size=hashing)
    free = manager.block_pool.get_num_free_blocks()
    lookahead = config.speculative_config.num_speculative_tokens
    assert manager.allocate_slots(request, prompt, num_lookahead_tokens=lookahead) is not None
    assert free - manager.block_pool.get_num_free_blocks() == ids
    native = DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, layers)
    native_cost = len(native) * max(g.page_size_bytes for g in native)
    assert ids * plan.kv_cache_tensors[0].size < plan.num_blocks * native_cost

    manager.coordinator.new_step_starts()
    _, matched, *_ = manager.coordinator.find_longest_cache_hit(request.block_hashes, prompt, prompt + 1)
    assert matched == prompt // hashing * hashing


def _assert_native(config, layers):
    builder = AscendKVCacheConfigBuilder()
    groups = builder.get_kv_cache_groups(config, layers, resolve_dcp_interleave=False)
    assert groups == DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, layers)
    assert get_native_draft_pools(config, groups) is None


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("speculative_config", "method", "mtp"),
        ("cache_config", "kv_cache_layout", "BLHNC"),
        ("parallel_config", "pipeline_parallel_size", 2),
        (None, "additional_config", {"enable_kvpp": True}),
        (None, "kv_transfer_config", KVTransferConfig(kv_connector="other", kv_role="kv_consumer")),
    ],
)
def test_native_fallback(section, field, value):
    config, layers = _hybrid()
    setattr(getattr(config, section) if section else config, field, value)
    _assert_native(config, layers)


def test_int8_target_without_descale_keeps_native_layout():
    config, layers = _hybrid()
    target = layers["target0"]
    layers["target0"] = replace(target, spec=replace(target.spec, state_content_bytes=None))
    _assert_native(config, layers)


def test_no_savings():
    config, layers = _hybrid()
    _assert_native(config, {k: v for k, v in layers.items() if v.is_draft or k in ("state0", "target0")})


def test_replicated_draft_keeps_separate_storage():
    config, layers = _hybrid()
    draft = layers["draft"]
    layers["draft"] = replace(draft, spec=replace(draft.spec, dcp_sharded=False))
    plan = _plan(config, {name: layers[name] for name in ("target0", "state0", "draft")})
    offsets = {name: t.offset for t in plan.kv_cache_tensors for name in t.layers}
    assert offsets["target0"] == offsets["state0"] == 0
    assert offsets["draft"] == plan.num_blocks * draft.spec.page_size_bytes


def test_preexisting_mixed_pages_keep_their_layout():
    config, layers = _hybrid()
    groups = DefaultKVCacheConfigBuilder().get_kv_cache_groups(config, layers)
    for group in groups:
        for name, spec in group.kv_cache_specs.items():
            if name.startswith(("state", "target")):
                group.kv_cache_specs[name] = replace(spec, page_size_padded=4 << 20)
    assert compact_draft_pages(config, groups) is groups
    assert get_native_draft_pools(config, groups) is None

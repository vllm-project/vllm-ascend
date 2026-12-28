# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from dataclasses import replace
from types import SimpleNamespace

import torch
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode, MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.core.kv_cache_compat import FullAttentionSpec, SlidingWindowSpec
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.models.qwen_gdn_recoverssm import gdn_mamba_state_dtype_from_config, gdn_mamba_state_shape_from_config


def replay(tp=2, *, replay=True, prefix=False, block_size=1536):
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            supports_kv_cache_grouping=False,
            hf_config=SimpleNamespace(model_type="qwen3_5_moe"),
            dtype=torch.bfloat16,
            use_mla=False,
            hf_text_config=SimpleNamespace(
                model_type="qwen3_5_moe_text",
                linear_num_key_heads=16,
                linear_num_value_heads=64,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
                linear_conv_kernel_dim=4,
            ),
        ),
        cache_config=SimpleNamespace(
            prefix_match_unit=None,
            enable_prefix_caching=prefix,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout[config.cache_config.kv_cache_layout],
            kv_cache_layout="LBHNC",
            prefix_cache_retention_interval=0,
            cache_dtype="mxfp8",
            use_replayssm=replay,
            mamba_cache_dtype="bfloat16",
            mamba_ssm_cache_dtype="bfloat16",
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
        quant_config=SimpleNamespace(enable_qfa_int8_quant=True),
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    target = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=256, dtype=torch.int8, kv_quant_mode=KVQuantMode.CUSTOM
    )
    draft = AttentionSpec(block_size=block_size, num_kv_heads=8 // tp, head_size=128, dtype=torch.bfloat16)
    window = replace(draft, block_size=128)
    state = MambaSpec(
        block_size=block_size,
        shapes=gdn_mamba_state_shape_from_config(config),
        dtypes=gdn_mamba_state_dtype_from_config(config),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        # Recreate the initial padded layout before regrouping.
        page_size_padded=draft.real_page_size_bytes // 2,
    )
    window_config = DFlashSlidingWindowManager.layer_config(
        window, sliding_window=4096, num_speculative_tokens=5, max_in_flight_steps=2, num_lookahead_tokens=5
    )
    layers = {
        **{f"target{i}": FullAttentionManager.layer_config(target) for i in range(15)},
        **{f"state{i}": MambaManager.layer_config(state, enable_prefix_caching=prefix) for i in range(45)},
        "draft": FullAttentionManager.layer_config(draft),
        **{f"swa{i}": window_config for i in range(5)},
    }
    from vllm.v1.kv_cache_interface import KVCacheGroup

    from vllm_ascend.core.dflash_kv_cache import share_full_block_table

    config.cache_config.enable_prefix_caching = False
    page = 1536 * 2048

    def mk(n):
        if n.startswith("target"):
            return FullAttentionSpec(
                block_size=1536,
                num_kv_heads=1,
                head_size=256,
                dtype=torch.float8_e4m3fn,
                state_content_bytes=528,
                page_size_padded=page,
                block_stride_alignment=MultipleOf(512),
            )
        if n.startswith("state"):
            return replace(state, block_size=133120, page_size_padded=page)
        if n.startswith("swa"):
            return SlidingWindowSpec(
                block_size=1536,
                num_kv_heads=4,
                head_size=128,
                dtype=torch.bfloat16,
                sliding_window=4096,
                page_size_padded=page,
                block_stride_alignment=MultipleOf(128),
            )
        return FullAttentionSpec(
            block_size=1536,
            num_kv_heads=4,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=page,
            block_stride_alignment=MultipleOf(128),
        )

    layers = {n: replace(layer, spec=mk(n), is_draft=n.startswith(("draft", "swa"))) for n, layer in layers.items()}

    def group(names):
        return KVCacheGroup.from_layers({n: layers[n] for n in names})

    groups = [group([f"state{i}" for i in range(j, j + 15)]) for j in [0, 15, 30]] + [
        group([f"target{i}" for i in range(15)]),
        group(["draft"]),
        group([f"swa{i}" for i in range(5)]),
    ]

    config.scheduler_config.max_num_seqs = 35
    config.model_config.max_model_len = 133120
    config.max_in_flight_tokens = 600

    from vllm_ascend.patch.platform.patch_kv_cache_coordinator import get_kv_cache_coordinator

    gs = share_full_block_table(config, groups, layers)
    assert [len(g.layer_names) for g in gs] == [12, 11, 11, 11, 16, 5]
    assert [g.block_size for g in gs] == [133120] * 4 + [2560, 640]
    from vllm_ascend.core.dflash_kv_cache import split_cost

    main, window, m, w = split_cost(config, gs)
    assert (m, w) == (1961, 316)
    budget = 52_273_520_640
    assert main * m + window * w == 52_111_892_480
    assert main * (m + 56) + window * (w + 9) > budget
    b = AscendKVCacheConfigBuilder()
    n = budget // b._get_native_pool_bytes_per_block(config, gs)
    cfg = b.get_kv_cache_config_from_groups(config, gs, n)
    assert max(t.size for t in cfg.kv_cache_tensors) <= budget
    assert cfg.window_blocks == 316
    co = get_kv_cache_coordinator(cfg, 133120, 600, False, False, 1, 133120, 128)
    window = co.single_type_managers[-1]
    assert cfg.num_blocks_of(cfg.kv_cache_tensors[-1]) == 316
    assert cfg.num_blocks_of(cfg.kv_cache_tensors[0]) == n
    for span, expected in ((128, 1331), (256, 701), (640, 316)):
        variant = share_full_block_table(config, groups, layers, window_span=span)
        cost = split_cost(config, variant)
        assert cost == (main, 5 * 2048 * span, m, expected)
        print("window", span, cost)
    assert share_full_block_table(config, groups, layers, window_span=127) is groups
    config.cache_config.enable_prefix_caching = True
    assert share_full_block_table(config, groups, layers) is groups
    config.cache_config.enable_prefix_caching = False
    for i in range(35):
        req = str(i)
        need = co.get_num_blocks_to_allocate(req, 132101, ([],) * 6, 0, 0, 0, 132096, True)
        assert need <= co.block_pool.get_num_free_blocks(), need
        for m in co.single_type_managers:
            m.allocate_new_blocks(req, 132101, 132096)
    assert co.block_pool.get_num_free_blocks() == n - 1961
    ids = window.take_new_block_ids()
    assert ids and all(n <= bid < n + cfg.window_blocks for bid in ids)
    held = window.block_pool.get_new_blocks(window.block_pool.get_num_free_blocks())
    for cap in (False, True):
        assert co.get_num_blocks_to_allocate("overflow", 132101, ([],) * 6, 0, 0, 0, 132096, cap) > n
    window.block_pool.free_blocks(held)
    deferred = co.pop_blocks_for_free(SimpleNamespace(request_id="0"))
    co.block_pool.free_blocks(reversed(deferred))
    for i in range(1, 35):
        for manager in co.single_type_managers:
            manager.free(str(i))
    assert co.block_pool.get_num_free_blocks() == n - 1
    assert window.block_pool.get_num_free_blocks() == cfg.window_blocks - 1
    print("35 requests admitted and released")


if __name__ == "__main__":
    replay()

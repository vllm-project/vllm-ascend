# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Unit tests for Step5 BLNHC KV cache layout declaration and upstream planning.

Step5 DSA declares ``KVCacheLayout.BLNHC`` and GBSA's ``block_stride_alignment``
on ``AscendStep5DSABackend`` so ``AscendKVCacheConfigBuilder`` delegates
grouping, block-stride alignment, and descriptor materialization directly to
upstream vLLM's block-outermost planner with no Step5-specific planner code.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.kv_cache_utils import bind_cache
from vllm_ascend.attention.kv_cache_interface import CircularBufferSpec
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.models.step5.sparse_attention import AscendStep5DSABackend

BLOCK = 128
NUM_KV_HEADS = 1
HEAD_DIM = 192
# GBSA requires dim0 stride in elements to be a multiple of num_kv_heads * head_dim.
GBSA_ALIGNMENT_BYTES = NUM_KV_HEADS * HEAD_DIM * torch.bfloat16.itemsize  # 384
RING_ALIGNMENT_BYTES = 1024
MAIN_PAGE_BYTES = 2 * BLOCK * NUM_KV_HEADS * HEAD_DIM * torch.bfloat16.itemsize  # 98304
SUMMARY_PAGE_BYTES = (BLOCK // 8) * 256  # 4096


def _dsa_spec() -> AttentionSpec:
    base = AttentionSpec(
        block_size=BLOCK,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_DIM,
        head_size_v=HEAD_DIM,
        dtype=torch.bfloat16,
    )
    return AscendStep5DSABackend.customize_spec(base)


def _swa_layer(*, is_draft: bool = False) -> KVCacheLayerConfig:
    spec = AttentionSpec(
        block_size=BLOCK,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_DIM,
        head_size_v=HEAD_DIM,
        dtype=torch.bfloat16,
    )
    return replace(SlidingWindowManager.layer_config(spec, sliding_window=512), is_draft=is_draft)


def _summary_spec() -> AttentionSpec:
    return AttentionSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=256,
        head_size_v=0,
        dtype=torch.uint8,
        tokens_per_state=8,
    )


def _ring_spec() -> CircularBufferSpec:
    return CircularBufferSpec(
        block_size=BLOCK,
        num_kv_heads=1,
        head_size=MAIN_PAGE_BYTES // (BLOCK * torch.bfloat16.itemsize),
        head_size_v=0,
        dtype=torch.bfloat16,
        block_stride_alignment=RING_ALIGNMENT_BYTES,
    )


def _step5_layer_configs(num_dsa: int = 23, num_swa: int = 69, num_mtp: int = 0) -> dict[str, KVCacheLayerConfig]:
    configs: dict[str, KVCacheLayerConfig] = {}
    for i in range(num_dsa):
        prefix = f"model.layers.{i * 4}.self_attn.attn"
        configs[prefix] = FullAttentionManager.layer_config(_dsa_spec())
        configs[f"{prefix}.sparse_summary_cache"] = FullAttentionManager.layer_config(_summary_spec())
        configs[f"{prefix}.csa_tail_ring"] = CircularBufferManager.layer_config(_ring_spec())
    for j in range(num_swa):
        configs[f"model.layers.swa_{j}.self_attn.attn"] = _swa_layer()
    for m in range(num_mtp):
        configs[f"mtp.layers.{m}.self_attn.attn"] = _swa_layer(is_draft=True)
    return configs


def _vllm_config(*, num_gpu_blocks_override: int | None = None):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            max_model_len=8192,
            hf_config=SimpleNamespace(model_type="step5"),
            hf_text_config=SimpleNamespace(model_type="step5"),
            supports_kv_cache_grouping=False,
            use_mla=False,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, max_dcp_size=1),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC,
            num_gpu_blocks_override=num_gpu_blocks_override,
            prefix_cache_retention_interval=None,
            cache_dtype="auto",
        ),
        kv_transfer_config=None,
        speculative_config=None,
    )


def test_dsa_backend_declares_blnhc_and_gbsa_block_stride_alignment() -> None:
    assert AscendStep5DSABackend.supported_kv_cache_layouts() == (KVCacheLayout.BLNHC,)
    spec = _dsa_spec()
    assert spec.block_stride_alignment == GBSA_ALIGNMENT_BYTES
    assert spec.get_block_stride_alignment() == GBSA_ALIGNMENT_BYTES
    aligned = AscendStep5DSABackend.customize_spec(replace(spec, block_stride_alignment=1024))
    assert aligned.get_block_stride_alignment() == 3072
    page = torch.empty((3, NUM_KV_HEADS, BLOCK, 2 * HEAD_DIM * torch.bfloat16.itemsize), dtype=torch.uint8)
    with pytest.raises(ValueError, match="ASCEND_STEP5_DSA"):
        bind_cache(AscendStep5DSABackend, spec, page, layout=KVCacheLayout.LBNHC)


@pytest.mark.parametrize(
    "num_dsa,num_swa,num_mtp,expected_block_stride",
    [
        # 23 * (96 KiB + 4 KiB) = 2,355,200 -> rounded up to lcm(1024, 384) = 3072 -> 2,356,224.
        (23, 69, 0, 2_356_224),
        # Adding 1 or 3 MTP SWA layers widens the largest SWA group to 24 * 96 KiB = 2,359,296.
        (23, 69, 1, 2_359_296),
        (23, 69, 3, 2_359_296),
        # Uneven PP rank slice: 6 * 100 KiB = 614,400 (already divisible by 3072).
        (6, 17, 0, 614_400),
        # Uneven PP rank slice: 6 * 96 KiB = 589,824 (already divisible by 3072).
        (5, 18, 0, 589_824),
    ],
)
def test_builder_delegates_step5_to_upstream_blnhc_planner(
    num_dsa: int,
    num_swa: int,
    num_mtp: int,
    expected_block_stride: int,
) -> None:
    builder = AscendKVCacheConfigBuilder()
    vllm_config = _vllm_config()
    layer_configs = _step5_layer_configs(num_dsa=num_dsa, num_swa=num_swa, num_mtp=num_mtp)

    groups = builder.get_kv_cache_groups(vllm_config, layer_configs)
    assert len(groups) == 5
    # Group 0 pairs every DSA layer with its sparse summary cache.
    assert set(groups[0].kv_cache_specs.values()) == {_dsa_spec(), _summary_spec()}
    assert len(groups[0].layer_names) == 2 * num_dsa
    # Group 1 holds all CSA tail rings.
    assert len(groups[1].layer_names) == num_dsa
    # Groups 2..4 hold the SWA (+ optional MTP) layers.
    assert sum(len(group.layer_names) for group in groups[2:]) == num_swa + num_mtp

    # Builder delegates pool-bytes accounting to upstream (no Step5 override).
    assert builder._get_pool_bytes_per_block(vllm_config, groups) is None

    config = builder.get_kv_cache_config_from_groups(vllm_config, groups, num_blocks=4)
    assert config.num_blocks == 4
    assert len(config.kv_cache_tensors) == 6
    assert {tensor.size for tensor in config.kv_cache_tensors} == {4 * expected_block_stride}
    for tensor in config.kv_cache_tensors:
        assert tensor.block_stride == expected_block_stride
        assert tensor.block_stride % GBSA_ALIGNMENT_BYTES == 0
        assert tensor.block_stride % RING_ALIGNMENT_BYTES == 0

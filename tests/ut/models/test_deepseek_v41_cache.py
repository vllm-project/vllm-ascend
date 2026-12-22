# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest

pytest.importorskip(
    "vllm.transformers_utils.configs.deepseek_v41",
    reason="DeepSeek V4.1 is unavailable on this vLLM release",
)


import torch
import torch_npu
from vllm import envs as vllm_envs
from vllm.config import CacheConfig, CUDAGraphMode, set_current_vllm_config
from vllm.transformers_utils.configs.deepseek_v41 import DeepseekV41Config
from vllm.v1.attention.backends.utils import (
    get_supported_kv_cache_layouts,
    record_kv_cache_layout,
    resolve_kv_cache_layout,
)

# vLLM #61183 moved the KV-cache planning helpers to `kv_cache_planning` on main.
from vllm.v1.core import kv_cache_planning, kv_cache_utils
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.worker.gpu.input_batch import set_dummy_context
from vllm.v1.worker.gpu.spec_decode import adaptive_verification
from vllm.v1.worker.utils import AttentionGroup

from tests.deepseek_v41_utils import (
    allocate_cache_views,
    build_v41_cache_specs,
    compressor_ratio2_reference,
    gather_cache_rows,
    make_cache_config,
    scatter_cache,
    select_candidate_blocks,
    select_index_topk,
)
from tests.ut.kvpp_utils import make_layer_cache_configs
from vllm_ascend.attention import dsa_v41
from vllm_ascend.attention.dsa_v41 import (
    AscendDSAV41Impl,
    AscendDSAV41MetadataBuilder,
    DeepseekV41CacheLayer,
    compressed_slot_mapping,
    pad_sparse_indices,
    scatter_cache_sk,
)
from vllm_ascend.core.kv_cache_compat import CircularBufferSpec, KVCacheGroupSpec, get_group_layer_layouts
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_interface import (
    AscendMLAAttentionSpec,
    AscendSlidingWindowMLASpec,
    declared_kwarg,
)
from vllm_ascend.models.deepseek_v41.cache_config import (
    STATE_RING_ROWS,
    get_deepseek_v41_kv_cache_config,
    get_deepseek_v41_pool_bytes_per_block,
    get_layer_tuples,
    group_cache_specs,
    is_deepseek_v41_cache,
    make_cache_groups,
    make_folded_index_cache_spec,
    make_index_cache_spec,
    make_mla_cache_spec,
    make_swa_cache_spec,
    validate_producer_dcp_cache_layout,
)
from vllm_ascend.models.deepseek_v41.calibration import C2Calibration
from vllm_ascend.models.deepseek_v41.compressor import DeepseekV41Compressor
from vllm_ascend.models.deepseek_v41.model import AscendDeepseekV41SWACache, build_layer_plan
from vllm_ascend.worker.device_metadata import DeviceMetadataStage, DeviceMetadataTask
from vllm_ascend.worker.v2.input_batch import AscendInputBatch, AscendInputBuffers
from vllm_ascend.worker.v2.model_states.default import AscendModelState


def _planner_groups(groups):
    from vllm.v1.kv_cache_interface import KVCacheGroup

    return [
        group
        if isinstance(group, KVCacheGroup)
        else KVCacheGroup.from_layers(make_layer_cache_configs(get_group_layer_layouts(group)))
        for group in groups
    ]


def _pool_bytes_per_block(runtime, groups):
    return kv_cache_planning._pool_bytes_per_block_from_builder(
        AscendKVCacheConfigBuilder(), runtime, _planner_groups(groups)
    )


def _plan_from_bytes(runtime, groups, available_bytes):
    blocks = available_bytes // _pool_bytes_per_block(runtime, groups)
    return AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(runtime, _planner_groups(groups), blocks)


def _max_memory_usage_bytes_from_groups(runtime, groups):
    builder = AscendKVCacheConfigBuilder()
    return kv_cache_planning._max_memory_usage_bytes_from_groups(builder, runtime, _planner_groups(groups))


@pytest.fixture(autouse=True)
def mock_npu_rms_norm(monkeypatch):
    # Keep cache/state tests on CPU; operator accuracy is covered on NPU.
    def rms_norm(x, gamma, epsilon=1e-6):
        rstd = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + epsilon)
        return (x.float() * rstd).to(x.dtype) * gamma, rstd

    monkeypatch.setattr(torch_npu, "npu_rms_norm", rms_norm)
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(dsa_v41, "get_ascend_config", lambda: SimpleNamespace(multistream_dsv4_dsa_overlap=True))
    vllm_config = MagicMock()
    vllm_config.compilation_config.custom_ops = ["all"]
    vllm_config.quant_config = None
    vllm_config.parallel_config.prefill_context_parallel_size = 1
    vllm_config.parallel_config.decode_context_parallel_size = 1
    with set_current_vllm_config(vllm_config):
        yield


@pytest.fixture
def config():
    # Deliberately small parameter dimensions; source topology matches the backbone.
    return SimpleNamespace(
        num_hidden_layers=40,
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        candidate_source_layer_id=20,
        candidate_topk_blocks=16,
        candidate_block_size=8,
        index_topk=8,
        engram_layer_ids=[1, 14],
        sliding_window=128,
        head_dim=8,
        index_head_dim=4,
        hidden_size=16,
        num_attention_heads=4,
        index_n_heads=2,
        q_lora_rank=8,
        o_lora_rank=4,
        o_groups=2,
        rms_norm_eps=1e-6,
    )


@pytest.fixture
def runtime(config):
    return SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41"),
            hf_text_config=config,
            enforce_eager=True,
        ),
        cache_config=SimpleNamespace(
            kv_cache_layout=None,
            block_size=64,
            enable_prefix_caching=False,
            cache_dtype="auto",
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            tensor_parallel_size=1,
        ),
        speculative_config=None,
        kv_transfer_config=None,
        # vLLM main reads attention_config.hisparse_config in the KV cache
        # config helpers; Ascend does not enable HiSparse.
        attention_config=SimpleNamespace(hisparse_config=None, backend=None),
    )


def collect_specs(runtime, prefix="model"):
    return build_v41_cache_specs(runtime.model_config.hf_text_config, runtime, prefix)


@pytest.mark.parametrize("packed", [False, True])
def test_compressor_registers_state_cache_and_preserves_norm_weights(config, runtime, monkeypatch, packed):
    from vllm_ascend.core.kv_cache_interface import AscendCircularBufferSpec

    monkeypatch.setattr("vllm_ascend.models.deepseek_v41.compressor.uses_a5_packed_cache", lambda: packed)
    runtime.scheduler_config.max_num_batched_tokens = 8
    compressor = DeepseekV41Compressor(config, 2, runtime, prefix="compressor")
    state = compressor.state_cache
    assert type(state) is DeepseekV41CacheLayer
    assert runtime.compilation_config.static_forward_context["compressor.state_cache"] is state
    spec = state.get_kv_cache_spec(runtime)
    assert spec.dtype == torch.float32
    assert spec.block_size == 32
    assert spec.head_size == 2 * config.head_dim
    assert type(spec) is (AscendCircularBufferSpec if packed else CircularBufferSpec)
    assert compressor.norm.weight.dtype == torch.bfloat16
    assert set(compressor.state_dict()) == {"wkv.weight", "wgate.weight", "norm.weight"}


@pytest.mark.parametrize("drafts,rows", [(0, 8), (5, 8), (6, 8), (7, 16), (15, 32), (31, 64), (32, 64)])
def test_blhnc_compressor_rollback_capacity(config, runtime, monkeypatch, drafts, rows):
    from vllm_ascend.models.deepseek_v41 import cache_config

    monkeypatch.setattr(vllm_envs, "VLLM_KV_CACHE_LAYOUT", "BLHNC")
    monkeypatch.setattr(cache_config, "uses_a5_packed_cache", lambda: True)
    runtime.cache_config = CacheConfig(block_size=128)
    runtime.num_speculative_tokens = drafts
    compressor = DeepseekV41Compressor(config, 2, runtime)
    spec = compressor.state_cache.get_kv_cache_spec(runtime)
    assert spec.block_size == rows
    assert spec.page_size_bytes == rows * 2 * config.head_dim * torch.float32.itemsize


def test_owner_counts_nested_config_and_source_resolution(config, runtime):
    topology = build_layer_plan(DeepseekV41Config(text_config=vars(config)))
    specs = collect_specs(runtime)
    assert len(specs) == 51
    assert is_deepseek_v41_cache(specs)
    assert topology.kv_consumers(2) == tuple(range(2, 8))
    assert topology.kv_consumers(20) == tuple(range(20, 40))
    assert topology.layer(26).kv_source_layer == 20
    assert topology.layer(26).index_source_layer == 24
    assert specs["model.layers.20.self_attn.long_kv_cache"].num_states == 64
    assert specs["model.layers.2.self_attn.long_kv_cache"].num_states == 32
    assert "model.layers.20.self_attn.compressor.state_cache" not in specs
    assert type(specs["model.layers.2.self_attn.long_kv_cache"]) is AscendMLAAttentionSpec
    assert type(specs["model.layers.2.self_attn.indexer.k_cache"]) is AscendMLAAttentionSpec
    assert type(specs["model.layers.2.self_attn.swa_cache"]) is AscendSlidingWindowMLASpec
    assert type(specs["model.layers.2.self_attn.compressor.state_cache"]) is CircularBufferSpec


@pytest.mark.parametrize("packed_groups", [False, True])
def test_swa_only_reduced_backbone_uses_independent_slots(config, runtime, packed_groups):
    config.num_hidden_layers = 2
    config.compress_ratios = [0, 0]
    config.kv_source_layer_ids = []
    config.index_source_layer_ids = []
    specs = collect_specs(runtime)
    assert len(specs) == 2
    assert all(isinstance(spec, AscendSlidingWindowMLASpec) for spec in specs.values())
    assert is_deepseek_v41_cache(specs)

    if packed_groups:
        groups = make_cache_groups(group_cache_specs(specs))
    else:
        groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, make_layer_cache_configs(specs))
    assert is_deepseek_v41_cache(groups)
    page_bytes = sum(spec.page_size_bytes for spec in specs.values())
    assert _pool_bytes_per_block(runtime, groups) == page_bytes
    cache_config = _plan_from_bytes(runtime, groups, 10 * page_bytes + 1)
    assert cache_config.num_blocks == 10
    assert len(cache_config.kv_cache_tensors) == 2
    assert {tuple(tensor.layers) for tensor in cache_config.kv_cache_tensors} == {(name,) for name in specs}
    assert {tensor.size for tensor in cache_config.kv_cache_tensors} == {10 * page_bytes}
    offset = 0
    for tensor in cache_config.kv_cache_tensors:
        assert tensor.block_stride == specs[tensor.layers[0]].page_size_bytes
        assert tensor.offset == offset
        assert tensor.layer_stride == 10 * tensor.block_stride
        offset += tensor.layer_stride


def test_twelve_groups_share_four_layer_slots(config, runtime):
    original = collect_specs(runtime)
    uniform = group_cache_specs(original)
    assert [len(g.kv_cache_specs) for g in uniform] == [8, 3] + [4] * 10
    assert [g.block_size for g in uniform] == [64, 32] + [64] * 10
    groups = make_cache_groups(uniform)
    assert is_deepseek_v41_cache(groups)
    for row, group in enumerate(groups[2:]):
        assert group.layer_names == [
            f"model.layers.{layer}.self_attn.swa_cache" for layer in range(row * 4, row * 4 + 4)
        ]
    specs = {n: s for g in uniform for n, s in g.kv_cache_specs.items()}
    assert all(s.page_size_padded is None for s in original.values())
    assert group_cache_specs(specs) == uniform  # Replanning cannot accumulate padding.
    assert group_cache_specs(dict(reversed(list(original.items())))) == uniform
    page_sizes, layer_tuples = get_layer_tuples(specs)
    cache_config = get_deepseek_v41_kv_cache_config(runtime, groups, num_blocks=10)
    blocks = cache_config.num_blocks
    placements = {d.layers[0]: d for d in cache_config.kv_cache_tensors}
    assert blocks == 10 and len(placements) == len(original)
    raw, caches = allocate_cache_views(cache_config)
    assert len(raw) == 1
    backing = raw[0]
    assert backing.numel() == blocks * get_deepseek_v41_pool_bytes_per_block(groups)
    assert set(caches) == set(original)
    slot_offset = 0
    for page_size, layer_tuple in zip(page_sizes, layer_tuples):
        for name in layer_tuple:
            spec = specs[name]
            cache = caches[name]
            views = cache if isinstance(cache, tuple) else (cache,)
            num_states = spec.num_states
            assert views[0].shape == (blocks, num_states, 1, spec.head_size)
            is_index = isinstance(spec, AscendMLAAttentionSpec) and spec.scale_dim
            expected_offset = slot_offset + (specs[layer_tuple[0]].unpadded_page_size_bytes if is_index else 0)
            assert placements[name].offset == expected_offset
            assert placements[name].size == backing.numel()
            assert views[0].data_ptr() == backing.data_ptr() + expected_offset
            assert all(v.stride(0) * v.element_size() == page_size for v in views)
            if is_index:
                key, scale = cache
                assert key.dtype == torch.int8 and scale.dtype == torch.float16
                assert scale.data_ptr() - key.data_ptr() == num_states * spec.head_size
                assert scale.shape == (blocks, num_states, 1, 1)
        slot_offset += blocks * page_size


def test_candidate_source_folded_index_cache_is_in_same_physical_slot(runtime):
    specs = collect_specs(runtime)
    name = "model.layers.20.self_attn.indexer.k_cache_folded"
    specs[name] = make_folded_index_cache_spec(block_size=runtime.cache_config.block_size)
    index_name = name.removesuffix("_folded")
    long_name = name.removesuffix(".indexer.k_cache_folded") + ".long_kv_cache"
    page_sizes, tuples = get_layer_tuples(specs)
    source_slot = next(i for i, slot in enumerate(tuples) if long_name in slot)
    assert tuples[source_slot][:3] == (long_name, index_name, name)
    assert page_sizes[source_slot] >= sum(specs[layer].unpadded_page_size_bytes for layer in tuples[source_slot][:3])
    groups = make_cache_groups(group_cache_specs(specs))
    planned = get_deepseek_v41_kv_cache_config(runtime, groups, num_blocks=2)
    placements = {d.layers[0]: d for d in planned.kv_cache_tensors}
    slot_offset = planned.num_blocks * sum(page_sizes[:source_slot])
    assert placements[long_name].offset == slot_offset
    assert placements[index_name].offset == slot_offset + specs[long_name].unpadded_page_size_bytes
    assert placements[name].offset == slot_offset + sum(
        specs[n].unpadded_page_size_bytes for n in (long_name, index_name)
    )
    assert placements[name].block_stride == page_sizes[source_slot]


@pytest.mark.parametrize("block_size", [32, 64, 128])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("kv_transfer", [False, True])
def test_mrv2_unified_pool_preserves_slot_layout(runtime, monkeypatch, block_size, packed, kv_transfer):
    from vllm_ascend.worker.v2 import attn_utils

    runtime.cache_config.block_size = block_size
    specs = collect_specs(runtime)
    runtime.kv_transfer_config = object() if kv_transfer else None
    if packed:
        monkeypatch.setattr("vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache", lambda: True)
        for name, spec in specs.items():
            if isinstance(spec, AscendSlidingWindowMLASpec):
                specs[name] = make_swa_cache_spec(
                    block_size=spec.block_size,
                    window_size=128,
                    head_size=512,
                    dtype=torch.bfloat16,
                    cache_dtype="auto",
                )
            elif isinstance(spec, AscendMLAAttentionSpec):
                specs[name] = (
                    make_index_cache_spec(block_size=spec.block_size, head_size=128, compress_ratio=2)
                    if spec.scale_dim
                    else make_mla_cache_spec(block_size=spec.block_size, head_size=512, compress_ratio=2)
                )
    folded = "model.layers.20.self_attn.indexer.k_cache_folded"
    index = folded.removesuffix("_folded")
    long_kv = folded.removesuffix(".indexer.k_cache_folded") + ".long_kv_cache"
    specs[folded] = make_folded_index_cache_spec(block_size=runtime.cache_config.block_size)
    groups = make_cache_groups(group_cache_specs(specs))
    planned = get_deepseek_v41_kv_cache_config(runtime, groups, num_blocks=2)
    layer_specs = attn_utils._get_layer_kv_cache_specs(planned)
    layers = {name: DeepseekV41CacheLayer(runtime, name, spec) for name, spec in layer_specs.items()}
    runtime.model_config.hf_text_config.model_type = "deepseek_v41_text"
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    allocations = []
    allocate = attn_utils._allocate_int8_cache_tensor

    def record_allocation(size, alignment, device):
        backing = allocate(size, alignment, device)
        allocations.append(backing)
        return backing

    monkeypatch.setattr(attn_utils, "_allocate_int8_cache_tensor", record_allocation)
    monkeypatch.setattr(attn_utils, "_allocate_kv_cache", Mock(side_effect=AssertionError("legacy allocation")))
    monkeypatch.setattr(attn_utils, "_reshape_kv_cache_v2", Mock(side_effect=AssertionError("legacy reshape")))
    monkeypatch.setattr(
        dsa_v41.DeepseekV41CacheBackend,
        "get_kv_cache_shape",
        Mock(side_effect=AssertionError("legacy backend shapes")),
    )
    caches = attn_utils.allocate_kv_cache_main(
        planned, torch.device("cpu"), KVCacheLayout.LBNHC, [g.kv_cache_spec.block_size for g in groups]
    )
    assert len(allocations) == 1
    backing = allocations[0]
    assert backing.numel() == planned.num_blocks * get_deepseek_v41_pool_bytes_per_block(groups)
    if kv_transfer:
        assert backing.data_ptr() % (2 * 1024 * 1024) == 0
    placements = {d.layers[0]: d for d in planned.kv_cache_tensors}
    for name, cache in caches.items():
        assert isinstance(cache, tuple)
        assert len(cache) == (2 if getattr(layer_specs[name], "scale_dim", 0) else 1)
        layers[name].bind_kv_cache(cache)
        expected_type = tuple if getattr(layer_specs[name], "scale_dim", 0) else torch.Tensor
        assert isinstance(layers[name].kv_cache, expected_type)
        first = cache[0]
        assert first.untyped_storage().data_ptr() == backing.untyped_storage().data_ptr()
        assert first.data_ptr() - backing.data_ptr() == placements[name].offset
    views = {name: layer.kv_cache for name, layer in layers.items()}
    assert views[folded].stride(0) * views[folded].element_size() == placements[folded].block_stride
    views[folded][1].fill_(7)
    assert torch.count_nonzero(views[long_kv]) == 0
    assert all(torch.count_nonzero(part) == 0 for part in views[index])
    expected = torch.zeros_like(backing)
    start = placements[folded].offset + placements[folded].block_stride
    expected[start : start + layer_specs[folded].unpadded_page_size_bytes].fill_(7)
    torch.testing.assert_close(backing, expected)
    data, scales = views[index]
    assert data.dtype == (torch.uint8 if packed else torch.int8)
    assert scales.dtype == (torch.uint8 if packed else torch.float16)
    data[0].fill_(3)
    scales[0].fill_(5)
    index_start = placements[index].offset
    data_bytes = data[0].numel() * data.element_size()
    scale_bytes = scales[0].numel() * scales.element_size()
    expected[index_start : index_start + data_bytes].view(data.dtype).fill_(3)
    expected[index_start + data_bytes : index_start + data_bytes + scale_bytes].view(scales.dtype).fill_(5)
    torch.testing.assert_close(backing, expected)


def test_producer_dcp_resolves_layer_major_layout_and_allocates_unified_pool(runtime, monkeypatch):
    from vllm_ascend.worker.v2 import attn_utils

    monkeypatch.setattr("vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache", lambda: True)
    monkeypatch.setattr(vllm_envs, "VLLM_KV_CACHE_LAYOUT", None)
    runtime.cache_config = CacheConfig(block_size=128)
    runtime.parallel_config.prefill_context_parallel_size = 2
    runtime.parallel_config.decode_context_parallel_size = 2
    runtime.attention_config.backend = None
    runtime.model_config.hf_text_config.model_type = "deepseek_v41_text"

    specs = collect_specs(runtime)
    for name, spec in specs.items():
        if isinstance(spec, AscendSlidingWindowMLASpec):
            specs[name] = make_swa_cache_spec(
                block_size=spec.block_size,
                window_size=128,
                head_size=512,
                dtype=torch.bfloat16,
                cache_dtype="auto",
            )
        elif isinstance(spec, AscendMLAAttentionSpec):
            ratio = spec.tokens_per_state
            specs[name] = (
                make_index_cache_spec(block_size=spec.block_size, head_size=128, compress_ratio=ratio)
                if spec.scale_dim
                else make_mla_cache_spec(block_size=spec.block_size, head_size=512, compress_ratio=ratio)
            )
    folded = "model.layers.20.self_attn.indexer.k_cache_folded"
    index = folded.removesuffix("_folded")
    long_kv = folded.removesuffix(".indexer.k_cache_folded") + ".long_kv_cache"
    swa = "model.layers.0.self_attn.swa_cache"
    specs[folded] = make_folded_index_cache_spec(block_size=runtime.cache_config.block_size)

    layers = {name: DeepseekV41CacheLayer(runtime, name, spec) for name, spec in specs.items()}
    assert layers[long_kv].spec.dcp_sharded is True
    assert layers[index].spec.dcp_sharded is True
    assert layers[folded].spec.dcp_sharded is True
    assert layers[swa].spec.dcp_sharded is False
    layer_configs = [layer.get_kv_cache_config(runtime) for layer in layers.values()]
    backends = [layer.get_attn_backend() for layer in layers.values()]
    supported_layouts = [[layout.name for layout in get_supported_kv_cache_layouts(backends)]]
    assert supported_layouts == [["LBNHC", "LBHNC"]]

    # Without pinning the layer-major layout, upstream misclassifies mixed
    # dcp_sharded specs (sharded long KV/index + replicated SWA) as needing a
    # block-outermost layout that DeepseekV41CacheBackend rejects.
    with pytest.raises(ValueError, match="block-outer KV cache layout"):
        resolve_kv_cache_layout(runtime, supported_layouts, layer_configs)

    validate_producer_dcp_cache_layout(runtime)
    layout = resolve_kv_cache_layout(runtime, supported_layouts, layer_configs)
    assert layout is KVCacheLayout.LBNHC
    # Worker set_kv_cache_layout RPC records the same resolved layout idempotently.
    record_kv_cache_layout(runtime.cache_config, layout.name)

    dcp_specs = {name: layer.spec for name, layer in layers.items()}
    groups = make_cache_groups(group_cache_specs(dcp_specs))
    planned = get_deepseek_v41_kv_cache_config(runtime, groups, num_blocks=2)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    monkeypatch.setattr(attn_utils, "_allocate_kv_cache", Mock(side_effect=AssertionError("legacy allocation")))
    monkeypatch.setattr(attn_utils, "_reshape_kv_cache_v2", Mock(side_effect=AssertionError("legacy reshape")))

    caches = attn_utils.allocate_kv_cache_main(
        planned, torch.device("cpu"), layout, [g.kv_cache_spec.block_size for g in groups]
    )
    placements = {d.layers[0]: d for d in planned.kv_cache_tensors}
    backing_ptrs = {cache[0].untyped_storage().data_ptr() for cache in caches.values()}
    assert len(backing_ptrs) == 1
    backing_ptr = next(iter(backing_ptrs))
    for name, cache in caches.items():
        layers[name].bind_kv_cache(cache)
        assert cache[0].data_ptr() - backing_ptr == placements[name].offset
    assert layers[folded].kv_cache.stride(0) * layers[folded].kv_cache.element_size() == placements[folded].block_stride
    layers[folded].kv_cache[1].fill_(7)
    assert torch.count_nonzero(layers[long_kv].kv_cache) == 0
    assert all(torch.count_nonzero(part) == 0 for part in layers[index].kv_cache)


@pytest.mark.parametrize("packed,flashmla", [(True, False), (False, False), (False, True)])
def test_v41_planner_keeps_ascend_groups_outside_a5_flashmla(runtime, monkeypatch, packed, flashmla):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    runtime.attention_config.backend = AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41 if flashmla else None
    monkeypatch.setattr("vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache", lambda: packed)
    specs = collect_specs(runtime)
    inputs = make_layer_cache_configs(specs)
    groups = AscendKVCacheConfigBuilder().get_kv_cache_groups(runtime, inputs, resolve_dcp_interleave=False)
    assert [list(get_group_layer_layouts(g)) for g in groups] == [
        list(g.kv_cache_specs) for g in group_cache_specs(specs)
    ]


@pytest.mark.parametrize("flashmla", [False, True])
def test_a5_uses_upstream_cache_plan(runtime, monkeypatch, flashmla):
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
    from vllm.v1.kv_cache_layout import KVCacheLayout

    from vllm_ascend.attention.dsa_v41_flashmla_metadata import FlashMLASWABackend
    from vllm_ascend.core.kv_cache_interface import AscendCircularBufferSpec
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.models.deepseek_v41 import cache_config
    from vllm_ascend.worker.v2 import attn_utils

    runtime.attention_config.backend = AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41 if flashmla else None
    monkeypatch.setattr(vllm_envs, "VLLM_KV_CACHE_LAYOUT", None if flashmla else "BLHNC")
    runtime.model_config.supports_kv_cache_grouping = False
    monkeypatch.setattr(cache_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    swa_backend = FlashMLASWABackend if flashmla else dsa_v41.DeepseekV41SWABackend
    supported = get_supported_kv_cache_layouts([swa_backend, dsa_v41.DeepseekV41IndexerBackend])
    runtime.cache_config = CacheConfig(block_size=128)

    prefix = "model.layers.2.self_attn."
    runtime.num_speculative_tokens = 5
    runtime.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=5)
    swa = make_swa_cache_spec(
        block_size=128, window_size=128, head_size=512, dtype=torch.bfloat16, cache_dtype="auto", use_flashmla=flashmla
    )
    assert swa.block_size == 32
    drafts = [f"mtp.{i}.self_attn.swa_cache" for i in range(3)]
    specs = dict.fromkeys(drafts, swa)
    c2 = []
    states = []
    for role in build_layer_plan(runtime.model_config.hf_text_config).layers:
        name = f"model.layers.{role.layer_idx}.self_attn."
        specs[name + "swa_cache"] = swa
        if not role.is_kv_source:
            continue
        ratio = role.compress_ratio
        specs[name + "long_kv_cache"] = make_mla_cache_spec(
            block_size=128, head_size=512, compress_ratio=ratio, use_flashmla=flashmla
        )
        specs[name + "indexer.k_cache"] = make_index_cache_spec(block_size=128, head_size=128, compress_ratio=ratio)
        if role.is_candidate_source:
            specs[name + "indexer.k_cache_folded"] = make_folded_index_cache_spec(block_size=128)
        if ratio == 2:
            c2.append(name + "indexer.k_cache")
            states.append(name + "compressor.state_cache")
            specs[states[-1]] = AscendCircularBufferSpec(
                block_size=cache_config.compressor_ring_rows(runtime),
                num_kv_heads=1,
                head_size=1024,
                dtype=torch.float32,
                head_size_v=0,
            )
    inputs = make_layer_cache_configs(specs, drafts)
    layout = resolve_kv_cache_layout(runtime, [[m.name for m in supported]], inputs.values())
    assert layout is KVCacheLayout.BLHNC
    upstream = DefaultKVCacheConfigBuilder()
    ascend = AscendKVCacheConfigBuilder()
    groups = ascend.get_kv_cache_groups(runtime, inputs, resolve_dcp_interleave=False)
    expected_groups = upstream.get_kv_cache_groups(runtime, inputs)
    assert len(groups) == 9
    assert sum(bool(set(states).intersection(g.layer_names)) for g in groups) == 1
    assert _pool_bytes_per_block(runtime, groups) == (122624 if flashmla else 132864)
    for group, reference in zip(groups, expected_groups, strict=True):
        assert group.kv_cache_specs == reference.kv_cache_specs
        assert group.manager_config == reference.manager_config
    actual = ascend.get_kv_cache_config_from_groups(runtime, groups, num_blocks=3)
    expected = upstream.get_kv_cache_config_from_groups(runtime, expected_groups, num_blocks=3)
    assert actual.kv_cache_tensors == expected.kv_cache_tensors
    assert (
        kv_cache_planning._pool_bytes_per_block_from_builder(ascend, runtime, groups)
        == expected.kv_cache_tensors[0].size // 3
    )

    # The indexer's scale plane and the long KV page both live inside a
    # physical block. A write to the next block must use the planner's stride.
    layers = {name: DeepseekV41CacheLayer(runtime, name, spec) for name, spec in specs.items()}
    runtime.model_config.hf_text_config.model_type = "deepseek_v41_text"
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    block_sizes = [next(iter(get_group_layer_layouts(group).values())).block_size for group in groups]
    caches = attn_utils.allocate_kv_cache_main(actual, torch.device("cpu"), layout, block_sizes)
    (long_kv,) = caches[prefix + "long_kv_cache"]
    for i, name in enumerate(states):
        (state,) = caches[name]
        assert state.shape[1:] == (8, 1, 1024)
        state[1].fill_(i + 1)
    for i, name in enumerate(states):
        (state,) = caches[name]
        assert (state[1] == i + 1).all()
        assert not state[0].any() and not state[2].any()
    long_kv.zero_()
    for i, name in enumerate(c2):
        key, scales = caches[name]
        assert key.data_ptr() - caches[c2[0]][0].data_ptr() == i * 4352
        assert scales.data_ptr() - key.data_ptr() == 4096
        key.zero_()
        scales.zero_()
        key[1].fill_(i + 1)
        scales[1].fill_(i + 4)
    for i, name in enumerate(c2):
        key, scales = caches[name]
        assert torch.all(key[1] == i + 1)
        assert torch.all(scales[1] == i + 4)
        assert not any(t.count_nonzero() for t in (key[0], key[2], scales[0], scales[2]))
    assert not long_kv.count_nonzero()


def test_production_layout_matches_design(config, runtime):
    runtime.cache_config.block_size = 128
    specs = build_v41_cache_specs(SimpleNamespace(**(vars(config) | {"head_dim": 512, "index_head_dim": 128})), runtime)
    groups = make_cache_groups(group_cache_specs(specs))
    assert len(groups) == 12
    assert [g.kv_cache_spec.page_size_bytes for g in groups] == [540928, 393216] + [540928] * 10
    assert get_deepseek_v41_pool_bytes_per_block(groups) == 540928
    padded = {name: spec for group in groups for name, spec in group.kv_cache_spec.kv_cache_specs.items()}
    page_sizes, layer_tuples = get_layer_tuples(padded)
    assert page_sizes == [131072] * 3 + [147712]
    assert [len(layer_tuple) for layer_tuple in layer_tuples] == [13, 13, 13, 12]
    for i, layer_tuple in enumerate(layer_tuples):
        tuple_specs = [padded[name] for name in layer_tuple]
        assert sum(isinstance(spec, AscendMLAAttentionSpec) and not spec.scale_dim for spec in tuple_specs) == 1
        assert sum(isinstance(spec, AscendMLAAttentionSpec) and spec.scale_dim for spec in tuple_specs) == 1
        assert sum(isinstance(spec, CircularBufferSpec) for spec in tuple_specs) == int(i < 3)
        assert sum(isinstance(spec, AscendSlidingWindowMLASpec) for spec in tuple_specs) == 10
        assert padded[layer_tuple[0]].unpadded_page_size_bytes == (65536 if i < 3 else 131072)
        assert padded[layer_tuple[1]].page_size_bytes == (65536 if i < 3 else 16640)
    swa_padding = [
        s.page_size_bytes - s.real_page_size_bytes
        for n, s in padded.items()
        if n.endswith(".swa_cache") and ".mtp." not in f".{n}"
    ]
    assert swa_padding.count(0) == 30 and swa_padding.count(16640) == 10
    cache_config = get_deepseek_v41_kv_cache_config(runtime, groups, num_blocks=3)
    assert cache_config.num_blocks == 3
    _, caches = allocate_cache_views(cache_config)
    assert sum(caches[n].is_contiguous() for n in padded if n.endswith(".swa_cache") and ".mtp." not in f".{n}") == 30


def test_shared_slots_isolate_groups_and_recycled_ids(config, runtime):
    groups = make_cache_groups(group_cache_specs(collect_specs(runtime)))
    count = len(groups) + 1
    cfg = get_deepseek_v41_kv_cache_config(runtime, groups, num_blocks=count)
    _, caches = allocate_cache_views(cfg)
    expected = []
    for group_idx, group in enumerate(groups):
        block_id = group_idx + 1
        for resource_idx, name in enumerate(group.layer_names):
            cache = caches[name]
            for plane_idx, view in enumerate(cache if isinstance(cache, tuple) else (cache,)):
                slots = block_id * view.shape[1] + torch.arange(view.shape[1])
                value = torch.full(
                    (view.shape[1], view.shape[-1]), 1 + group_idx + resource_idx + plane_idx, dtype=view.dtype
                )
                scatter_cache(view, slots, value)
                expected.append((group_idx, view, slots, value))
    for _, view, slots, value in expected:
        torch.testing.assert_close(gather_cache_rows(view, slots), value)
        assert not view[0].any()
    # Simulate release of group 0's ID and reassignment to a SWA group.
    # The released full-context views are no longer valid; all other IDs remain intact.
    for name in groups[2].layer_names:
        caches[name][1].fill_(99)
    for group_idx, view, slots, value in expected:
        if group_idx != 0:
            torch.testing.assert_close(gather_cache_rows(view, slots), value)


def test_v2_view_with_nonzero_component_storage_offset():
    from vllm_ascend.worker.v2.attn_utils import create_cache_component_views

    backing = torch.zeros(16 + 2 * 256, dtype=torch.uint8)
    raw = backing[48:]
    cache = create_cache_component_views(
        raw,
        [(2, 16, 1, 4)],
        [torch.bfloat16],
        256,
    )[0]
    cache[1].fill_(7)
    assert cache.data_ptr() == backing.data_ptr() + 48
    torch.testing.assert_close(backing[304:432].view(torch.bfloat16), torch.full((64,), 7, dtype=torch.bfloat16))
    assert not backing[:48].any()


def test_request_accounting_counts_merged_full_context_once(runtime):
    runtime.model_config.max_model_len = 1024
    runtime.max_in_flight_tokens = 128
    groups = make_cache_groups(group_cache_specs(collect_specs(runtime)))
    bounded = sum(
        max(s.max_memory_usage_bytes(runtime) // s.page_size_bytes for s in g.kv_cache_spec.kv_cache_specs.values())
        for g in groups[1:]
    )
    page = get_deepseek_v41_pool_bytes_per_block(groups)
    required = _max_memory_usage_bytes_from_groups(runtime, groups)
    assert required // page == 1024 // 64 + bounded


def test_materialization_preserves_core_capacity(runtime):
    groups = make_cache_groups(group_cache_specs(collect_specs(runtime)))
    page = get_deepseek_v41_pool_bytes_per_block(groups)
    runtime.cache_config.num_gpu_blocks_override = 3
    config = get_deepseek_v41_kv_cache_config(runtime, groups, num_blocks=5)
    assert config.num_blocks == 5 and {t.size for t in config.kv_cache_tensors} == {5 * page}


def test_upstream_entrypoint_and_admission_use_slot_reservation(runtime):
    runtime.model_config.max_model_len = 1024
    runtime.max_in_flight_tokens = 128
    groups = make_cache_groups(group_cache_specs(collect_specs(runtime)))
    page = get_deepseek_v41_pool_bytes_per_block(groups)
    config = _plan_from_bytes(runtime, groups, 100 * page)
    assert config.num_blocks == 100
    assert {t.size for t in config.kv_cache_tensors} == {100 * page}
    demand = _max_memory_usage_bytes_from_groups(runtime, groups) // page
    assert _pool_bytes_per_block(runtime, groups) == page
    assert _max_memory_usage_bytes_from_groups(runtime, groups) == demand * page
    assert kv_cache_utils.get_max_concurrency_for_kv_cache_config(runtime, config) == 100 / demand
    scheduler_config = replace(config, kv_cache_tensors=[])
    assert kv_cache_utils.get_max_concurrency_for_kv_cache_config(runtime, scheduler_config) == 100 / demand


def test_model_registration_and_binding(runtime):
    specs = collect_specs(runtime, "language_model.model")
    context = runtime.compilation_config.static_forward_context
    modules = torch.nn.ModuleDict()
    for index, (name, spec) in enumerate(specs.items()):
        modules[str(index)] = DeepseekV41CacheLayer(runtime, name, spec)
    assert len(context) == 51
    assert all(module.kv_cache.numel() == 0 for module in context.values())
    state = context["language_model.model.layers.2.self_attn.compressor.state_cache"]
    assert state is context["language_model.model.layers.2.self_attn.compressor.state_cache"]
    assert not state.spec.prefix_cacheable
    assert state.spec.num_states == 32
    owned_names = [name for name, module in modules.named_modules() if hasattr(module, "kv_cache")]
    assert len(owned_names) == 51


def test_dspark_is_one_additional_group_in_existing_slots(runtime):
    runtime.model_config.max_model_len = 4096
    runtime.max_in_flight_tokens = 256
    target = make_cache_config(17)
    draft = make_cache_config(17, draft_layers=3)
    groups = draft.kv_cache_groups
    assert len(groups) == 13 and sum(len(g.layer_names) for g in groups) == 54
    assert groups[:12] == target.kv_cache_groups
    assert groups[12].layer_names == [f"mtp.{i}.self_attn.swa_cache" for i in range(3)]
    assert all(isinstance(s, AscendSlidingWindowMLASpec) for s in groups[12].kv_cache_spec.kv_cache_specs.values())
    assert len(draft.kv_cache_tensors) == len(target.kv_cache_tensors) + 3
    assert {t.size for t in draft.kv_cache_tensors} == {t.size for t in target.kv_cache_tensors}
    assert get_deepseek_v41_pool_bytes_per_block(groups) == 540928
    added = (
        _max_memory_usage_bytes_from_groups(runtime, groups)
        - _max_memory_usage_bytes_from_groups(runtime, target.kv_cache_groups)
    ) // get_deepseek_v41_pool_bytes_per_block(groups)
    spec = next(iter(groups[12].kv_cache_spec.kv_cache_specs.values()))
    assert added == (spec.max_memory_usage_bytes(runtime) + spec.page_size_bytes - 1) // spec.page_size_bytes
    padded = {n: s for g in groups for n, s in g.kv_cache_spec.kv_cache_specs.items()}
    assert get_layer_tuples(padded) == get_layer_tuples(dict(reversed(list(padded.items()))))
    backings, views = allocate_cache_views(draft)
    assert sum(b.numel() for b in backings) == 17 * 540928
    for stage in range(3):
        name = f"mtp.{stage}.self_attn.swa_cache"
        placement = next(d for d in draft.kv_cache_tensors if name in d.layers)
        assert views[name].data_ptr() == backings[0].data_ptr() + placement.offset
        assert views[name].shape == (17, 128, 1, 512)
        assert views[name].stride() == (65536, 512, 512, 1)


def test_dspark_slots_isolate_groups_and_reuse_released_ids():
    cfg = make_cache_config(17, draft_layers=3)
    _, views = allocate_cache_views(cfg)
    # Each group owns a different live global ID, including the draft group.
    for gid, group in enumerate(cfg.kv_cache_groups):
        for name in group.layer_names:
            planes = views[name] if isinstance(views[name], tuple) else (views[name],)
            for plane in planes:
                plane[gid + 1].fill_(gid + 1)
    for gid, group in enumerate(cfg.kv_cache_groups):
        for name in group.layer_names:
            planes = views[name] if isinstance(views[name], tuple) else (views[name],)
            for plane in planes:
                assert (plane[gid + 1] == gid + 1).all()
                assert (plane[0] == 0).all()
    # After target G0 releases ID 1, G12 may use it without touching live IDs.
    for stage in range(3):
        view = views[f"mtp.{stage}.self_attn.swa_cache"]
        view[1].fill_(7)
        assert (view[13] == 13).all()
        assert (view[0] == 0).all()


@pytest.mark.parametrize("full_graph_mode", [False, True])
def test_c2_builder_keeps_fixed_rows_for_mixed_parity_and_padding(config, runtime, full_graph_mode):
    spec = collect_specs(runtime)["model.layers.2.self_attn.compressor.state_cache"]
    builder = AscendDSAV41MetadataBuilder(spec, [], runtime, torch.device("cpu"))
    common = SimpleNamespace(
        slot_mapping=torch.tensor([10, 11, -1]),
        block_table_tensor=torch.tensor([[1], [2], [0]]),
        query_start_loc=torch.tensor([0, 1, 2, 3]),
        query_start_loc_cpu=torch.tensor([0, 1, 2, 3]),
        seq_lens=torch.tensor([3, 4, 9]),
        seq_lens_cpu=torch.tensor([3, 4, 9]),
        positions=torch.tensor([2, 3, 0]),
        num_reqs=3,
        num_actual_tokens=2,
        num_input_tokens=3,
        max_query_len=1,
        max_seq_len=9,
        is_prefilling=torch.tensor([False, False, False]),
    )

    metadata = builder.build(0, common, num_actual_reqs=2, full_graph_mode=full_graph_mode)

    assert metadata.num_actual_reqs == 2
    assert metadata.seq_lens.tolist() == [3, 4, 0]
    assert metadata.c2_complete_mask.tolist() == [False, True, False]
    assert metadata.c2_ring_metadata.tolist() == [[2, 3, 0], [1, 1, 0], [0, 1, 2], [0, 1, 2], [1, 2, 0]]
    assert metadata.slot_mapping.tolist() == [-1, -1, -1]
    assert metadata.c2_source_positions.tolist() == [0, 2, 0]
    assert metadata.c2_metadata_group_id == id(builder._c2_complete_mask)
    pointer = metadata.c2_ring_metadata.data_ptr()
    common.seq_lens = torch.tensor([4, 5, 8])
    common.seq_lens_cpu = common.seq_lens
    common.positions = torch.tensor([3, 4, 0])
    common.block_table_tensor = torch.tensor([[7], [3], [0]])
    replay = builder.build(0, common, num_actual_reqs=2, full_graph_mode=full_graph_mode)
    assert replay.c2_ring_metadata.data_ptr() == pointer
    assert replay.c2_complete_mask.tolist() == [True, False, False]
    assert replay.c2_ring_metadata[4].tolist() == [7, 3, 0]
    common.block_table_tensor = torch.zeros_like(common.block_table_tensor)
    idle = builder.build(0, common, num_actual_reqs=2)
    assert idle.c2_ring_metadata[1].tolist() == [0, 0, 0]
    assert idle.c2_ring_metadata[4].tolist() == [0, 0, 0]
    assert not idle.c2_complete_mask.any()


@pytest.mark.parametrize("plane", ["swa_cache", "long_kv_cache", "indexer.k_cache", "compressor.state_cache"])
def test_adaptive_v41_cache_planes_follow_device_boundaries(runtime, monkeypatch, plane):
    monkeypatch.setattr(dsa_v41.DeviceOperator, "get_dsv41_packed_cache_ops", lambda: None)
    monkeypatch.setattr(dsa_v41, "get_cos_and_sin_dsa", lambda *args, **kwargs: ({}, {}))
    spec = collect_specs(runtime)[f"model.layers.2.self_attn.{plane}"]
    builder = AscendDSAV41MetadataBuilder(spec, [], runtime, torch.device("cpu"))
    pointers = []
    # Keep the physical graph at 16 rows while changing actual query ownership.
    # Host scheduling evenly splits the budget; device confidence ranking does not.
    for lengths, host_lengths in (([6, 1], [4, 3]), ([1, 1], [1, 1]), ([1, 6], [3, 4])):
        histories = [121, 255]
        starts = [0, lengths[0], sum(lengths), sum(lengths), sum(lengths)]
        host_starts = [0, host_lengths[0], sum(lengths), sum(lengths), sum(lengths)]
        positions = [p for h, n in zip(histories, lengths) for p in range(h, h + n)]
        live_tokens = len(positions)
        # Slot mappings follow the common producer's PAD contract. Keep stale
        # odd positions to verify C2 state updates also respect device lengths.
        positions += [299] * (16 - live_tokens)
        slots = [128 * (r + 1) + p % 64 for r, (h, n) in enumerate(zip(histories, lengths)) for p in range(h, h + n)]
        slots += [-1] * (16 - live_tokens)
        common = SimpleNamespace(
            slot_mapping=torch.tensor(slots),
            block_table_tensor=torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [0] * 5, [0] * 5]),
            query_start_loc=torch.tensor(starts, dtype=torch.int32),
            query_start_loc_cpu=torch.tensor(host_starts, dtype=torch.int32),
            seq_lens=torch.tensor([h + n for h, n in zip(histories, lengths)] + [999, 999], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([h + n for h, n in zip(histories, host_lengths)] + [0, 0], dtype=torch.int32),
            positions=torch.tensor(positions),
            num_reqs=4,
            num_actual_tokens=live_tokens,
            num_input_tokens=16,
            max_query_len=6,
            max_seq_len=512,
            is_prefilling=torch.zeros(4, dtype=torch.bool),
        )
        metadata = builder.build(0, common, num_actual_reqs=2, full_graph_mode=True)
        assert metadata.max_query_len == 6
        assert metadata.seq_lens.tolist() == [h + n for h, n in zip(histories, lengths)] + [0, 0]
        if plane == "compressor.state_cache":
            assert metadata.c2_ring_metadata[0].tolist() == [121, 255, 0, 0]
            assert metadata.c2_ring_metadata[1].tolist() == lengths + [0, 0]
            expected = [p % 2 == 1 for p in positions[:live_tokens]] + [False] * (16 - live_tokens)
            assert metadata.c2_complete_mask.tolist() == expected
            pointers.append(metadata.c2_ring_metadata.data_ptr())
        else:
            ratio = 1 if plane == "swa_cache" else 2
            expected_slots = [
                s // ratio if ratio == 1 or p % 2 == 1 else -1 for s, p in zip(slots[:live_tokens], positions)
            ]
            assert metadata.flat_slot_mapping.tolist() == expected_slots + [-1] * (16 - live_tokens)
            if ratio == 2:
                assert metadata.cache_seq_lens.tolist() == [(h + n) // 2 for h, n in zip(histories, lengths)] + [0, 0]
                assert metadata.cmp_residual.tolist() == [(h + n) % 2 for h, n in zip(histories, lengths)] + [0, 0]
            pointers.append(metadata.flat_slot_mapping.data_ptr())
    assert len(set(pointers)) == 1


@pytest.mark.parametrize("full_graph_mode", [False, True])
@pytest.mark.parametrize("index_first", [False, True])
@pytest.mark.parametrize(
    "num_actual_reqs,num_actual_tokens,stored_rows",
    [(3, 5, [1, 2, 3, 4]), (2, 5, [1, 2]), (3, 3, [1, 2]), (0, 5, []), (3, 0, [])],
)
def test_c2_builder_prepares_shared_store_mask(
    runtime, full_graph_mode, index_first, num_actual_reqs, num_actual_tokens, stored_rows
):
    specs = collect_specs(runtime)
    names = ["model.layers.2.self_attn.long_kv_cache", "model.layers.2.self_attn.indexer.k_cache"]
    if index_first:
        names.reverse()
    builders = [AscendDSAV41MetadataBuilder(specs[name], [name], runtime, torch.device("cpu")) for name in names]
    common = SimpleNamespace(
        slot_mapping=torch.tensor([10, 11, 15, 129, 131]),
        block_table_tensor=torch.tensor([[1], [2], [4]]),
        query_start_loc=torch.tensor([0, 2, 3, 5]),
        query_start_loc_cpu=torch.tensor([0, 2, 3, 5]),
        seq_lens=torch.tensor([4, 6, 10]),
        seq_lens_cpu=torch.tensor([4, 6, 10]),
        positions=torch.tensor([2, 3, 5, 7, 9]),
        num_reqs=3,
        num_actual_tokens=num_actual_tokens,
        num_input_tokens=5,
        max_query_len=2,
        max_seq_len=10,
        is_prefilling=torch.tensor([True, False, True]),
    )
    original_slots = common.slot_mapping.clone()
    shared: dict[str, Any] = {}
    metadata = [
        builder.build(
            0, common, num_actual_reqs=num_actual_reqs, full_graph_mode=full_graph_mode, common_v41_metadata=shared
        )
        for builder in builders
    ]
    expected = torch.full((5, 2), -1, dtype=torch.int32)
    coordinates = torch.tensor([[-1, -1], [0, 5], [0, 7], [2, 0], [2, 1]], dtype=torch.int32)
    expected[stored_rows] = coordinates[stored_rows]
    pointer = metadata[0].slot_mapping.data_ptr()
    for result in metadata:
        assert result.slot_mapping.data_ptr() == pointer
        torch.testing.assert_close(result.slot_mapping, expected)
    torch.testing.assert_close(common.slot_mapping, original_slots)

    # New metadata must update the captured address and retain position parity
    # even when a padded slot happens to contain a valid physical coordinate.
    common.positions = torch.tensor([3, 4, 6, 8, 10])
    common.slot_mapping = torch.tensor([11, 11, 15, 129, 131])
    common.num_actual_tokens = 5
    replay = builders[0].build(0, common, full_graph_mode=full_graph_mode)
    assert replay.slot_mapping.data_ptr() == pointer
    assert replay.slot_mapping.tolist() == [[0, 5], [-1, -1], [-1, -1], [-1, -1], [-1, -1]]
    common.slot_mapping = torch.full_like(common.slot_mapping, -1)
    idle = builders[0].build(0, common)
    assert idle.slot_mapping.data_ptr() == pointer
    assert idle.slot_mapping.tolist() == [[-1, -1]] * 5


def test_scatter_cache_redirects_invalid_rows_to_null_row():
    cache = torch.full((1, 8, 1, 2), -3.0)
    values = torch.tensor([[9.0, 9.0], [7.0, 8.0]])

    scatter_cache(cache, torch.tensor([-1, 3]), values)

    assert cache[0, 0, 0].tolist() == [0.0, 0.0]
    assert cache[0, 3, 0].tolist() == [7.0, 8.0]


def test_scatter_cache_sk_consumes_prepared_coordinates_and_preserves_stride(
    monkeypatch,
):
    backing = torch.zeros(3 * 128, dtype=torch.uint8)
    cache = torch.as_strided(
        backing.view(torch.float32),
        size=(3, 4, 1, 2),
        stride=(32, 2, 2, 1),
    )
    values = torch.tensor([[9.0, 9.0], [7.0, 8.0]])
    indices = torch.tensor([[-1, -1], [1, 3]], dtype=torch.int32)
    calls = []

    def scatter(var, indices, updates):
        calls.append((var, indices, updates))

    monkeypatch.setattr(
        torch.ops._C_ascend,
        "npu_scatter_nd_update_sk",
        scatter,
        raising=False,
    )
    scatter_cache_sk(cache, indices, values)

    var, actual_indices, updates = calls[0]
    assert var.shape == (3, 4, 2)
    assert var.stride() == (32, 2, 1)
    assert actual_indices.data_ptr() == indices.data_ptr()
    torch.testing.assert_close(actual_indices, indices)
    assert updates.tolist() == [[9.0, 9.0], [7.0, 8.0]]


def test_compression_slot_mapping():
    slots = torch.tensor([-1, 0, 1, 62, 63, 320, 321, 383])
    assert compressed_slot_mapping(slots, 2).tolist() == [-1, -1, 0, -1, 31, -1, 160, 191]
    assert torch.equal(compressed_slot_mapping(slots, 1), slots)


def test_candidate_blocks_pin_partial_tail_and_drop_unreachable_blocks():
    scores = torch.tensor([[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, -torch.inf, -torch.inf]])
    # With two candidate blocks, the best old block and the partially filled
    # newest block must survive. The unreachable final block must not.
    mask = select_candidate_blocks(scores, torch.tensor([[6]]), topk_blocks=2, block_size=2)
    assert mask.tolist() == [[True, True, False, False, True, True, False, False]]


def test_index_topk_is_chronological_and_marks_unreachable_slots():
    scores = torch.tensor([[1.0, 7.0, 3.0, -torch.inf, -torch.inf]])
    selected = select_index_topk(scores, torch.tensor([[3]]), index_topk=4)
    assert selected.tolist() == [[0, 1, 2, -1]]


def test_sparse_indices_are_padded_for_native_mla():
    selected = torch.tensor([[2, 7], [1, -1]], dtype=torch.int32)
    padded = pad_sparse_indices(selected, 4)
    assert padded.shape == (2, 1, 4)
    assert padded.tolist() == [[[2, 7, -1, -1]], [[1, -1, -1, -1]]]


def test_state_metadata_disables_ordinary_token_slots(config, runtime):
    specs = collect_specs(runtime)
    spec = specs["model.layers.2.self_attn.compressor.state_cache"]
    builder = AscendDSAV41MetadataBuilder(spec, [], runtime, torch.device("cpu"))
    slots = torch.tensor([7 * 16 + 15, 3 * 16, -1])
    common = SimpleNamespace(
        slot_mapping=slots,
        positions=None,
        block_table_tensor=torch.tensor([[7, 3]]),
        query_start_loc=torch.tensor([0, 2]),
        query_start_loc_cpu=torch.tensor([0, 2]),
        seq_lens=torch.tensor([17]),
        seq_lens_cpu=torch.tensor([17]),
        num_reqs=1,
        num_actual_tokens=2,
        num_input_tokens=2,
        max_query_len=2,
        max_seq_len=17,
        is_prefilling=torch.tensor([True]),
    )
    metadata = builder.build(0, common)
    assert metadata.is_compressor_state
    assert (metadata.slot_mapping == -1).all()
    assert metadata.compress_ratio == 1
    assert metadata.storage_block_size == 32
    assert metadata.max_query_len == 2
    assert metadata.max_seq_len == 17
    assert metadata.query_start_loc.tolist() == [0, 2]
    assert metadata.cache_seq_lens.tolist() == [17]
    assert metadata.cache_seq_lens is metadata.seq_lens
    assert metadata.num_prefills == 1
    assert metadata.num_prefill_tokens == 2


def test_slot_mapping_is_shared_per_compatible_cache_group(config, runtime):
    specs = collect_specs(runtime)
    common = SimpleNamespace(
        slot_mapping=torch.tensor([1, 2, 65, -1]),
        positions=None,
        block_table_tensor=torch.tensor([[5, 7]]),
        query_start_loc=torch.tensor([0, 4]),
        query_start_loc_cpu=torch.tensor([0, 4]),
        seq_lens=torch.tensor([4]),
        seq_lens_cpu=torch.tensor([4]),
        num_reqs=1,
        num_actual_tokens=3,
        num_input_tokens=4,
        max_query_len=4,
        max_seq_len=4,
        is_prefilling=torch.tensor([True]),
    )
    full_group_metadata: dict[str, Any] = {}
    long_metadata = AscendDSAV41MetadataBuilder(
        specs["model.layers.2.self_attn.long_kv_cache"],
        ["model.layers.2.self_attn.long_kv_cache"],
        runtime,
        torch.device("cpu"),
    ).build(0, common, common_v41_metadata=full_group_metadata)
    index_metadata = AscendDSAV41MetadataBuilder(
        specs["model.layers.2.self_attn.indexer.k_cache"],
        ["model.layers.2.self_attn.indexer.k_cache"],
        runtime,
        torch.device("cpu"),
    ).build(0, common, common_v41_metadata=full_group_metadata)

    assert long_metadata.slot_mapping.data_ptr() == index_metadata.slot_mapping.data_ptr()
    assert long_metadata.slot_mapping.tolist() == [
        [0, 0],
        [-1, -1],
        [1, 0],
        [-1, -1],
    ]

    # The SWA builder receives a different per-group publication dictionary,
    # so it owns an independent mapping computed from that group's flat slots.
    swa_metadata = AscendDSAV41MetadataBuilder(
        specs["model.layers.3.self_attn.swa_cache"],
        ["model.layers.3.self_attn.swa_cache"],
        runtime,
        torch.device("cpu"),
    ).build(0, common, common_v41_metadata={})
    assert swa_metadata.slot_mapping.data_ptr() != long_metadata.slot_mapping.data_ptr()
    assert swa_metadata.slot_mapping.tolist() == [
        [0, 1],
        [0, 2],
        [1, 1],
        [-1, -1],
    ]


def test_builder_restores_v41_logical_block_size(runtime):
    spec = collect_specs(runtime)["model.layers.2.self_attn.indexer.k_cache"]
    expected_num_states = spec.num_states
    physical_spec = spec.copy_with_new_block_size(expected_num_states)
    assert physical_spec.num_states < expected_num_states

    builder = AscendDSAV41MetadataBuilder(
        physical_spec,
        ["model.layers.2.self_attn.indexer.k_cache"],
        runtime,
        torch.device("cpu"),
    )

    assert builder.kv_cache_spec.block_size == runtime.cache_config.block_size
    assert builder.kv_cache_spec.num_states == expected_num_states


def test_compressed_metadata_exposes_original_and_cache_coordinates(config, runtime):
    specs = collect_specs(runtime)
    spec = specs["model.layers.2.self_attn.long_kv_cache"]
    builder = AscendDSAV41MetadataBuilder(spec, [], runtime, torch.device("cpu"))
    # Request 0 starts halfway through a compression pair; request 1 ends
    # with an incomplete pair. Only completed pairs become cache rows.
    common = SimpleNamespace(
        slot_mapping=torch.tensor([1, 2, 3, 65, 66]),
        positions=torch.tensor([1, 2, 3, 1, 2]),
        block_table_tensor=torch.tensor([[5, 7], [9, 0]]),
        query_start_loc=torch.tensor([0, 3, 5]),
        query_start_loc_cpu=torch.tensor([0, 3, 5]),
        seq_lens=torch.tensor([4, 3]),
        seq_lens_cpu=torch.tensor([4, 3]),
        num_reqs=2,
        num_actual_tokens=5,
        num_input_tokens=5,
        max_query_len=3,
        max_seq_len=4,
        is_prefilling=torch.tensor([True, False]),
    )
    metadata = builder.build(0, common)
    assert metadata.seq_lens.tolist() == [4, 3]
    assert metadata.query_start_loc.tolist() == [0, 3, 5]
    assert metadata.cache_seq_lens.tolist() == [2, 1]
    assert metadata.cmp_residual.tolist() == [0, 1]
    assert metadata.max_cache_seq_len == 2
    assert metadata.slot_mapping.tolist() == [
        [0, 0],
        [-1, -1],
        [0, 1],
        [1, 0],
        [-1, -1],
    ]
    assert metadata.num_prefills == 1
    assert metadata.num_prefill_tokens == 3
    assert metadata.num_decodes == 1
    assert metadata.num_decode_tokens == 2


@pytest.mark.parametrize(
    "name",
    [
        "model.layers.2.self_attn.long_kv_cache",
        "model.layers.2.self_attn.indexer.k_cache",
        "model.layers.20.self_attn.long_kv_cache",
        "model.layers.20.self_attn.indexer.k_cache",
    ],
)
def test_full_graph_capture_keeps_empty_compressed_descriptor_nonzero(runtime, name):
    """FULL capture must include QLI even when the dummy cache is empty.

    The descriptor passed to native metadata is the maximum compressed cache
    length, while ``cache_seq_lens`` remains the exact per-request length.
    This covers both C2 and C1 layers and the zero-cache dummy decode used by
    FULL_DECODE_ONLY capture.
    """
    spec = collect_specs(runtime)[name]
    assert spec.tokens_per_state in (1, 2)
    builder = AscendDSAV41MetadataBuilder(spec, [], runtime, torch.device("cpu"))
    common = SimpleNamespace(
        slot_mapping=torch.tensor([-1]),
        block_table_tensor=torch.tensor([[0]]),
        query_start_loc=torch.tensor([0, 1]),
        query_start_loc_cpu=torch.tensor([0, 1]),
        seq_lens=torch.tensor([0]),
        seq_lens_cpu=torch.tensor([0]),
        positions=torch.tensor([0]),
        num_reqs=1,
        num_actual_tokens=1,
        num_input_tokens=1,
        max_query_len=1,
        max_seq_len=0,
        is_prefilling=torch.tensor([False]),
    )

    metadata = builder.build(0, common, full_graph_mode=True)

    assert metadata.max_cache_seq_len == 1
    assert metadata.cache_seq_lens.tolist() == [0]
    assert metadata.seq_lens.tolist() == [0]


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("seq_len", [1, 2, 3])
def test_async_compressed_lengths_use_device_values_at_rejection_boundary(runtime, deferred, seq_len):
    spec = collect_specs(runtime)["model.layers.2.self_attn.long_kv_cache"]
    builder = AscendDSAV41MetadataBuilder(spec, [], runtime, torch.device("cpu"))
    if deferred:
        builder.enable_device_metadata()
    common = SimpleNamespace(
        slot_mapping=torch.tensor([seq_len - 1]),
        block_table_tensor=torch.tensor([[0], [1]]),
        query_start_loc=torch.tensor([0, 1, 1]),
        query_start_loc_cpu=torch.tensor([0, 1, 1]),
        seq_lens=torch.tensor([seq_len, 999]),
        seq_lens_cpu=None,
        _seq_lens_cpu=torch.tensor([seq_len + 5, 999]),
        positions=torch.tensor([seq_len - 1]),
        num_reqs=2,
        num_actual_tokens=1,
        num_input_tokens=1,
        max_query_len=1,
        max_seq_len=seq_len + 5,
        is_prefilling=torch.tensor([False, False]),
    )
    metadata = builder.build(0, common, num_actual_reqs=1)
    for task in builder.take_device_metadata_tasks():
        task.run()

    # An optimistic C2 bound can be nonzero while no complete pair exists.
    # Padding and rejected tokens must never become readable cache entries.
    assert metadata.max_cache_seq_len == (seq_len + 5) // 2
    assert metadata.seq_lens.tolist() == [seq_len, 0]
    assert metadata.cache_seq_lens.tolist() == [seq_len // 2, 0]
    assert metadata.cmp_residual.tolist() == [seq_len % 2, 0]


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("query_len", [1, 3])
def test_batch_metadata_reuses_work_and_keeps_group_slots_separate(runtime, monkeypatch, deferred, query_len):
    # This test mocks the CANN metadata ABI; packed A5 planning has separate coverage.
    monkeypatch.setattr(dsa_v41.DeviceOperator, "get_dsv41_packed_cache_ops", lambda: None)
    groups = make_cache_config(17).kv_cache_groups
    builders = []
    for group in groups:
        layers_by_spec: dict[Any, list[str]] = {}
        for name, spec in group.kv_cache_spec.kv_cache_specs.items():
            layers_by_spec.setdefault(spec, []).append(name)
        builders.append(
            [
                AscendDSAV41MetadataBuilder(spec, names, runtime, torch.device("cpu"))
                for spec, names in layers_by_spec.items()
            ]
        )
    assert sum(map(len, builders)) == 25
    counts = Mock(wraps=dsa_v41._request_counts)
    compressed_slots = Mock(wraps=dsa_v41.compressed_slot_mapping)
    rope = Mock(side_effect=lambda positions, **kwargs: (positions.float().clone(), -positions.float()))
    monkeypatch.setattr(dsa_v41, "_request_counts", counts)
    monkeypatch.setattr(dsa_v41, "compressed_slot_mapping", compressed_slots)
    monkeypatch.setattr(dsa_v41, "get_cos_and_sin_dsa", rope)

    def native_metadata(*args, **kwargs):
        lengths = kwargs.get("seqused_ori_kv", kwargs.get("seqused_k"))
        assert lengths is not None
        return torch.full(
            (dsa_v41.V41_METADATA_BUFFER_SIZE,), int(lengths.sum()) + kwargs["cmp_ratio"], dtype=torch.int32
        )

    smla = Mock(side_effect=native_metadata)
    qli = Mock(side_effect=native_metadata)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_mla_metadata", smla, raising=False)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", qli, raising=False)
    for group_builders in builders:
        for builder in group_builders:
            # Only native operator dispatch is mocked; all coordinates use CPU torch.
            builder._supports_device_ops = builder._cache_kind != "compressor_state"
            builder._device_metadata_enabled = deferred

    def build_batch(lengths, block_offset=0, idle=False):
        batch_shared: dict[str, Any] = {}
        results = []
        tasks: list[DeviceMetadataTask] = []
        positions = torch.tensor(
            [*range(lengths[0] - query_len, lengths[0]), *range(lengths[1] - query_len, lengths[1]), 0]
        )
        query_start_loc = torch.tensor([0, query_len, 2 * query_len, 2 * query_len + 1], dtype=torch.int32)
        for gid, group_builders in enumerate(builders):
            if idle:
                block_ids = torch.zeros(3, dtype=torch.int32)
                flat_slots = torch.full((len(positions),), -1, dtype=torch.int64)
            else:
                block_ids = torch.tensor([gid + 1 + block_offset, gid + 2 + block_offset, 0], dtype=torch.int32)
                flat_slots = torch.cat(
                    (
                        block_ids[0] * 128 + positions[:query_len],
                        block_ids[1] * 128 + positions[query_len : 2 * query_len],
                        torch.tensor([-1]),
                    )
                )
            common = SimpleNamespace(
                query_start_loc=query_start_loc,
                query_start_loc_cpu=query_start_loc,
                seq_lens=torch.tensor([*lengths, 999], dtype=torch.int32),
                seq_lens_cpu=None,
                _seq_lens_cpu=torch.tensor([*lengths, 999], dtype=torch.int32),
                positions=positions,
                slot_mapping=flat_slots,
                block_table_tensor=block_ids[:, None],
                num_reqs=3,
                num_input_tokens=len(positions),
                num_actual_tokens=2 * query_len,
                max_query_len=query_len,
                max_seq_len=max(lengths),
                is_prefilling=torch.tensor([query_len > 1, query_len > 1, False]),
            )
            group_shared: dict[str, Any] = {}
            group_results = []
            for builder in group_builders:
                metadata = builder.build(
                    0,
                    common,
                    num_actual_reqs=2,
                    full_graph_mode=query_len == 1,
                    common_v41_metadata=group_shared,
                    common_v41_batch_metadata=batch_shared,
                )
                group_results.append(metadata)
                tasks.extend(builder.take_device_metadata_tasks())
            results.append(group_results)
            # Building later groups must never modify an earlier group's slots.
            if gid >= 2:
                if idle:
                    expected = torch.full((len(positions), 2), -1, dtype=torch.int32)
                else:
                    expected = torch.stack((flat_slots.clamp_min(0) // 128, flat_slots.clamp_min(0) % 128), dim=1).int()
                    expected[-1] = -1
                torch.testing.assert_close(group_results[0].slot_mapping, expected)
        for task in sorted(tasks, key=lambda task: task.stage):
            task.run()
        if deferred:
            assert [task.stage for task in tasks].count(DeviceMetadataStage.ATTENTION) == 3
            assert [task.stage for task in tasks].count(DeviceMetadataStage.INDEXER) == 2
            assert [task.stage for task in tasks].count(DeviceMetadataStage.COMPRESSOR) == 1
        else:
            assert not tasks
        return results, tuple((task.stage, task.group_id) for task in tasks)

    previous_pointers = previous_frontiers = None
    for iteration, (lengths, idle) in enumerate([([7, 8], False), ([10, 11], False), ([10, 11], True)]):
        results, frontiers = build_batch(lengths, block_offset=iteration, idle=idle)
        all_metadata = [metadata for group_results in results for metadata in group_results]
        assert counts.call_count == iteration + 1
        assert rope.call_count == iteration + 1
        assert compressed_slots.call_count == iteration + 1
        assert smla.call_count == 3 * (iteration + 1)
        assert qli.call_count == 2 * (iteration + 1)
        for metadata in all_metadata:
            assert metadata.seq_lens.tolist() == [*lengths, 0]
            assert metadata.seq_lens is all_metadata[0].seq_lens
        c2 = [metadata for metadata in results[0] if metadata.compress_ratio == 2]
        assert c2[0].cache_seq_lens is c2[1].cache_seq_lens
        assert c2[0].cmp_residual is c2[1].cmp_residual
        assert c2[0].cache_seq_lens.tolist() == [n // 2 for n in lengths] + [0]
        assert c2[0].cmp_residual.tolist() == [n % 2 for n in lengths] + [0]
        assert c2[0].max_cache_seq_len == max(lengths) // 2
        for metadata in results[0]:
            if metadata.compress_ratio == 1:
                assert metadata.cache_seq_lens is metadata.seq_lens
        swa = [metadata for group_results in results[2:] for metadata in group_results]
        assert all(metadata.cos is swa[0].cos and metadata.sin is swa[0].sin for metadata in swa)
        assert all(metadata.smla_metadata is swa[0].smla_metadata for metadata in swa)
        assert int(swa[0].smla_metadata[0]) == sum(lengths)
        assert len({group_results[0].slot_mapping.data_ptr() for group_results in results[2:]}) == 10
        for group_results in results[2:]:
            assert group_results[0].slot_mapping is group_results[1].slot_mapping
        if idle:
            assert (c2[0].slot_mapping == -1).all()
            assert (results[1][0].c2_ring_metadata[1] == 0).all()
        pointers = tuple(
            (
                metadata.seq_lens.data_ptr(),
                metadata.cache_seq_lens.data_ptr(),
                metadata.slot_mapping.data_ptr(),
                None if metadata.smla_metadata is None else metadata.smla_metadata.data_ptr(),
            )
            for metadata in all_metadata
        )
        if previous_pointers is not None:
            assert pointers == previous_pointers
            assert frontiers == previous_frontiers
        previous_pointers, previous_frontiers = pointers, frontiers


@pytest.mark.parametrize("end", [127, 128, 129, 255, 256, 257])
def test_merged_metadata_preserves_nonconsecutive_block_ids(runtime, end):
    runtime.cache_config.block_size = 128
    group = group_cache_specs(collect_specs(runtime))[0]
    table = torch.tensor([[7, 19, 3]], dtype=torch.int32)
    positions = torch.arange(end - 3, end)
    original_slots = table[0, positions // 128] * 128 + positions % 128
    common = SimpleNamespace(
        slot_mapping=original_slots,
        positions=positions,
        block_table_tensor=table,
        query_start_loc=torch.tensor([0, 3]),
        query_start_loc_cpu=torch.tensor([0, 3]),
        seq_lens=torch.tensor([end]),
        seq_lens_cpu=torch.tensor([end]),
        num_reqs=1,
        num_actual_tokens=3,
        num_input_tokens=3,
        max_query_len=3,
        max_seq_len=end,
        is_prefilling=torch.tensor([True]),
    )
    for name, spec in group.kv_cache_specs.items():
        metadata = AscendDSAV41MetadataBuilder(spec, [name], runtime, torch.device("cpu")).build(0, common)
        ratio = spec.tokens_per_state
        rows = 128 // ratio
        expected = table[0, positions // 128] * rows + (positions % 128) // ratio
        expected = torch.where((positions + 1) % ratio == 0, expected, -1)
        valid = expected >= 0
        physical = expected.clamp_min(0)
        expected_2d = torch.stack(
            (physical // spec.num_states, physical % spec.num_states),
            dim=-1,
        ).to(torch.int32)
        expected_2d[~valid] = -1
        torch.testing.assert_close(metadata.slot_mapping, expected_2d)
        assert metadata.logical_block_size == 128
        assert metadata.storage_block_size == rows
        assert metadata.cache_seq_lens.tolist() == [end // ratio]
        torch.testing.assert_close(metadata.block_table, table)
    torch.testing.assert_close(common.slot_mapping, original_slots)


@pytest.mark.parametrize("end", [15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257])
def test_state_boundary_mapping_with_padded_pages(runtime, end):
    group = group_cache_specs(collect_specs(runtime))[1]
    positions = torch.arange(end - 2, end)
    common = SimpleNamespace(
        slot_mapping=torch.full((2,), -1),
        block_table_tensor=torch.tensor([[7]], dtype=torch.int32),
        positions=positions,
        query_start_loc=torch.tensor([0, 2]),
        query_start_loc_cpu=torch.tensor([0, 2]),
        seq_lens=torch.tensor([end]),
        seq_lens_cpu=torch.tensor([end]),
        num_reqs=1,
        num_actual_tokens=2,
        num_input_tokens=2,
        max_query_len=2,
        max_seq_len=end,
        is_prefilling=torch.tensor([True]),
    )
    spec = next(iter(group.kv_cache_specs.values()))
    metadata = AscendDSAV41MetadataBuilder(spec, [], runtime, torch.device("cpu")).build(0, common)
    assert metadata.slot_mapping.tolist() == [-1, -1]
    assert metadata.storage_block_size == metadata.logical_block_size == 32
    assert metadata.c2_ring_metadata[:, 0].tolist() == [end - 2, 2, 0, 0, 7]
    assert metadata.c2_source_positions.tolist() == [int(p - 1) if p % 2 else 0 for p in positions]


def test_actual_attention_parameter_ownership(config, runtime):
    topology = build_layer_plan(config)
    assert not topology.layer(0).has_long_context
    assert topology.layer(2).is_kv_source and topology.layer(2).is_index_source
    assert topology.layer(20).is_kv_source and topology.layer(20).compress_ratio == 1
    assert topology.layer(24).is_index_source and not topology.layer(24).is_kv_source
    assert not topology.layer(26).is_index_source
    assert topology.layer(26).kv_source_layer == 20


@pytest.mark.parametrize("chunks", [(1, 1, 1, 2, 2), (3, 4), (2, 2, 3), (7,)])
@torch.inference_mode()
def test_compressor_chunk_boundary_matches_vector_reference(config, chunks):
    torch.manual_seed(7)
    compressor = DeepseekV41Compressor(config, 2)
    x = torch.randn(7, 16, dtype=torch.bfloat16)
    kv = compressor.wkv(x.float())[:6].reshape(3, 2, 8)
    gate = compressor.wgate(x.float())[:6].reshape(3, 2, 8)
    expected = compressor.norm((kv * gate.softmax(dim=1)).sum(dim=1).to(x.dtype))
    state = torch.full((6, 32, 16), float("nan"), dtype=torch.float32)
    block_table = [4]
    actual = []
    start = 0
    for size in chunks:
        actual.append(compressor_ratio2_reference(compressor, x[start : start + size], start, state, block_table))
        start += size
    torch.testing.assert_close(torch.cat(actual), expected)
    torch.testing.assert_close(state[4, 6, :8], compressor.wkv(x[-1:].float())[0])


@pytest.mark.parametrize(
    "num_tokens,start,dtype",
    [
        (1, 0, torch.float32),
        (1, 1, torch.bfloat16),
        (2, 0, torch.float16),
        (3, 1, torch.float32),
        (5, 0, torch.bfloat16),
    ],
)
def test_ring_source_reuses_prepared_store_coordinates(monkeypatch, num_tokens, start, dtype):
    from vllm_ascend.attention import dsa_v41

    positions = torch.arange(start, start + num_tokens)
    completed = positions.remainder(2) == 1
    slots = torch.tensor([[7, 63], [19, 0], [19, 1], [3, 0], [3, 1]], dtype=torch.int32)[:num_tokens]
    slots[~completed] = -1
    original_slots = slots.clone()
    rope = torch.zeros(num_tokens, 1, 2)
    state = SimpleNamespace(
        c2_ring_metadata=torch.zeros(5, 1, dtype=torch.int32),
        c2_metadata_group_id="ring",
        c2_source_cos=rope,
        c2_source_sin=rope,
    )
    events = []
    hidden_states = torch.randn(num_tokens, 8, dtype=dtype)
    original_hidden_states = hidden_states.clone()

    def pool(kv, score, metadata, *, prev_rows, prev_row_indices):
        assert prev_rows is prev_row_indices is None
        assert kv.dtype == score.dtype == torch.float32
        # Identity projections must receive the same FP32 conversion.
        assert kv is score
        torch.testing.assert_close(kv, hidden_states.float(), rtol=0, atol=0)
        if dtype == torch.float32:
            assert kv is hidden_states
        assert metadata is state
        events.append("pool")
        return kv.to(torch.bfloat16)

    expected = slots.clone()

    def update_keys(latent, coordinates, cos, sin):
        events.append("index")
        assert coordinates.data_ptr() == slots.data_ptr()
        torch.testing.assert_close(coordinates, expected)

    def store(cache, coordinates, values):
        events.append("kv")
        assert coordinates.data_ptr() == slots.data_ptr()
        torch.testing.assert_close(coordinates, expected)

    monkeypatch.setattr(dsa_v41, "wait_for_device_metadata", lambda *args: events.append("wait"))
    monkeypatch.setattr(dsa_v41, "scatter_cache_sk", store)
    monkeypatch.setattr(torch.ops._C_ascend, "inplace_partial_rotary_mul", lambda *args, **kwargs: None, raising=False)
    attn = SimpleNamespace(
        compressor=SimpleNamespace(wkv=lambda x: x, wgate=lambda x: x, pool_projected=pool),
        indexer=SimpleNamespace(update_keys=update_keys),
        long_kv_cache=SimpleNamespace(kv_cache=torch.empty(0)),
        head_dim=8,
        nope_head_dim=6,
    )
    cache = SimpleNamespace(slot_mapping=slots)
    metadata = SimpleNamespace(
        compressor=SimpleNamespace(cache=cache, state=state),
        indexer=SimpleNamespace(cache=cache),
    )
    impl = object.__new__(AscendDSAV41Impl)
    impl.role = SimpleNamespace(compress_ratio=2)
    AscendDSAV41Impl._compress_and_write_caches(
        impl,
        attn,
        hidden_states,
        rope,
        rope,
        metadata,
        metadata,
    )
    assert events == ["wait", "pool", "index", "kv"]
    torch.testing.assert_close(slots, original_slots)
    torch.testing.assert_close(hidden_states, original_hidden_states, rtol=0, atol=0)


def test_state_uses_one_ring_page_and_block_table_entry(config, runtime):
    from vllm_ascend.core.kv_cache_compat import CircularBufferSpec

    spec = collect_specs(runtime)["model.layers.2.self_attn.compressor.state_cache"]
    assert isinstance(spec, CircularBufferSpec)
    assert spec.tokens_per_state == 1 and not spec.prefix_cacheable
    assert spec.num_states == 32
    assert spec.page_size_bytes == 32 * 16 * 4
    assert spec.max_num_blocks_per_req(runtime, 1024) == 1
    assert spec.max_memory_usage_bytes(runtime) == spec.page_size_bytes


@pytest.mark.parametrize("pcp", [False, True])
def test_projected_model_entry_keeps_fp32_state_and_existing_norm(config, monkeypatch, pcp):
    compressor = DeepseekV41Compressor(config, 2)
    compressor.register_buffer("_ring_pooled", torch.empty(4, 8, dtype=torch.bfloat16), persistent=False)
    compressor._ring_num_cores = 1
    state = torch.zeros(3, 32, 1, 16, dtype=torch.float32)
    monkeypatch.setattr(compressor, "state_cache", SimpleNamespace(kv_cache=state), raising=False)
    metadata = SimpleNamespace(c2_ring_metadata=torch.zeros(5, 1, dtype=torch.int32), max_query_len=2)
    pooled = torch.randn(2, 8, dtype=torch.bfloat16)
    expected = compressor.norm(pooled).clone()
    pointer = compressor._ring_pooled.data_ptr()
    prev_rows = torch.randn(2, 16) if pcp else None
    prev_row_indices = torch.tensor([1]) if pcp else None

    def kernel(kv, scores, state_view, controls, out, **kwargs):
        assert kv.dtype == scores.dtype == state_view.dtype == torch.float32
        assert state_view.data_ptr() == state.data_ptr()
        assert controls is metadata.c2_ring_metadata
        assert out.data_ptr() == pointer and out.dtype == torch.bfloat16
        assert kwargs["prev_rows"] is prev_rows
        assert kwargs["prev_row_indices"] is prev_row_indices
        out.copy_(pooled)
        return out

    monkeypatch.setattr("vllm_ascend.ops.triton.compressor.compressor_triton.compressor_from_projected", kernel)
    hidden = torch.randn(2, 16, dtype=torch.bfloat16)
    actual = compressor.pool_projected(
        compressor.wkv(hidden.float()),
        compressor.wgate(hidden.float()),
        metadata,
        prev_rows=prev_rows,
        prev_row_indices=prev_row_indices,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert compressor.wkv.weight.dtype == compressor.wgate.weight.dtype == torch.float32


@torch.inference_mode()
def test_compressor_rejects_missing_previous_state_page(config):
    compressor = DeepseekV41Compressor(config, 2)
    state = torch.full((3, 32, 16), float("nan"), dtype=torch.float32)
    with pytest.raises(ValueError, match="absent/null"):
        compressor_ratio2_reference(
            compressor,
            torch.zeros(1, 16, dtype=torch.bfloat16),
            1,
            state,
            [0],
        )


@torch.inference_mode()
def test_state_page_reuse_does_not_require_request_reset(config):
    compressor = DeepseekV41Compressor(config, 2)
    state = torch.full((3, 32, 16), float("nan"), dtype=torch.float32)
    x = torch.randn(2, 16, dtype=torch.bfloat16)
    expected = compressor_ratio2_reference(compressor, x, 0, state, [1]).clone()
    state[1].fill_(12345)
    actual = compressor_ratio2_reference(compressor, x, 0, state, [1])
    torch.testing.assert_close(actual, expected)


def test_state_registers_circular_manager(runtime):
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager

    spec = CircularBufferSpec(block_size=32, num_kv_heads=1, head_size=16, head_size_v=0, dtype=torch.float32)
    layer = DeepseekV41CacheLayer(runtime, "compressor.state_cache", spec)
    assert layer.get_kv_cache_config(runtime).manager_cls is CircularBufferManager


@torch.inference_mode()
def test_interleaved_request_state_isolation(config):
    compressor = DeepseekV41Compressor(config, 2)
    state = torch.full((3, 32, 16), float("nan"), dtype=torch.float32)
    first = torch.randn(2, 16, dtype=torch.bfloat16)
    second = torch.randn(2, 16, dtype=torch.bfloat16)
    compressor_ratio2_reference(compressor, first[:1], 0, state, [1])
    saved = state[1, 0].clone()
    compressor_ratio2_reference(compressor, second, 0, state, [2])
    torch.testing.assert_close(state[1, 0], saved)
    actual = compressor_ratio2_reference(compressor, first[1:], 1, state, [1])
    expected = compressor_ratio2_reference(compressor, first, 0, state, [1])
    torch.testing.assert_close(actual, expected)


class _CPCommon(SimpleNamespace):
    def replace(self, **kwargs):
        return type(self)(**(vars(self) | kwargs))


def _cp_common():
    # The second request resumes in the middle of a ratio-2 pair.
    return _CPCommon(
        slot_mapping=torch.tensor([0, 1, 2, 68]),
        block_table_tensor=torch.tensor([[0, 1], [1, 2]]),
        query_start_loc=torch.tensor([0, 3, 4], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 3, 4], dtype=torch.int32),
        seq_lens=torch.tensor([3, 5], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([3, 5], dtype=torch.int32),
        num_reqs=2,
        num_actual_tokens=4,
        num_input_tokens=4,
        max_query_len=3,
        max_seq_len=5,
        positions=torch.tensor([0, 1, 2, 4]),
        is_prefilling=torch.tensor([True, True]),
        causal=True,
    )


def test_dspark_v41_indices_keep_capture_addresses(runtime):
    runtime.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    spec = AscendSlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.bfloat16,
        sliding_window=128,
        cache_dtype_str="bfloat16",
        model_version="deepseek_v41",
    )
    builder = AscendDSAV41MetadataBuilder(spec, [], runtime, torch.device("cpu"))
    common = _cp_common().replace(causal=False)
    first = builder.build_for_drafting(common, 1)
    indices_ptr = first.ori_sparse_indices.data_ptr()
    lengths_ptr = first.ori_topk_length.data_ptr()
    old_indices = first.ori_sparse_indices.clone()
    common = common.replace(
        seq_lens=torch.tensor([260, 5], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([260, 5], dtype=torch.int32),
        max_seq_len=260,
    )
    second = builder.build_for_drafting(common, 1)
    assert second.ori_sparse_indices.data_ptr() == indices_ptr
    assert second.ori_topk_length.data_ptr() == lengths_ptr
    assert not torch.equal(old_indices, second.ori_sparse_indices)
    assert second.ori_sparse_indices[0, 0, 0] == 129
    assert first.ori_topk_length.tolist() == [131, 131, 131, 5]


@pytest.mark.parametrize("device", ["A3", "A5"])
@pytest.mark.parametrize("layout", [None, "BLHNC"])
def test_dspark_swa_shares_logical_window_across_groups(runtime, monkeypatch, device, layout):
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.models.deepseek_v41 import cache_config

    runtime.speculative_config = SimpleNamespace(method="dspark", num_speculative_tokens=3)
    runtime.cache_config = CacheConfig(block_size=128)
    monkeypatch.setattr(vllm_envs, "VLLM_KV_CACHE_LAYOUT", layout)
    profile = get_hardware_profile(AscendDeviceType[device])
    monkeypatch.setattr(cache_config, "get_current_hardware_profile", lambda: profile)
    smla = Mock(return_value=torch.zeros(dsa_v41.V41_METADATA_BUFFER_SIZE, dtype=torch.int32))
    packed = SimpleNamespace(mixed_quant_sparse_flash_mla_metadata=smla) if device == "A5" else None
    monkeypatch.setattr(dsa_v41.DeviceOperator, "get_dsv41_packed_cache_ops", lambda: packed)
    monkeypatch.setattr(torch.ops._C_ascend, "npu_sparse_flash_mla_metadata", smla, raising=False)
    spec = make_swa_cache_spec(block_size=128, window_size=128, head_size=512, dtype=torch.bfloat16, cache_dtype="auto")
    builders = [AscendDSAV41MetadataBuilder(spec, [], runtime, torch.device("cpu")) for _ in range(3)]
    for builder in builders:
        if packed is None:
            builder._supports_device_ops = True
        else:
            # CPU builders skip allocation of the A5 plan buffers.
            builder._a5_smla_metadata = torch.empty_like(smla.return_value)
            builder._a5_smla_length_rows = torch.empty((builder._max_tokens, 1), dtype=torch.int32)
    indices = Mock(wraps=dsa_v41.build_dspark_swa_indices)
    monkeypatch.setattr(dsa_v41, "build_dspark_swa_indices", indices)
    common = _cp_common().replace(causal=False)
    for step in range(2):
        shared = {}
        results = []
        for i, builder in enumerate(builders):
            group = common.replace(
                block_table_tensor=common.block_table_tensor + i,
                slot_mapping=common.slot_mapping + spec.block_size * i,
            )
            results.append(builder.build(0, group, common_v41_metadata={}, common_v41_batch_metadata=shared))
        assert indices.call_count == smla.call_count == step + 1
        for i, req in enumerate(results):
            assert req.ori_sparse_indices is results[0].ori_sparse_indices
            assert req.ori_topk_length is results[0].ori_topk_length
            assert req.smla_metadata is results[0].smla_metadata
            assert torch.equal(req.block_table, common.block_table_tensor + i)
            assert torch.equal(req.flat_slot_mapping, common.slot_mapping + spec.block_size * i)
        if step == 0:
            captured = results[0].ori_sparse_indices
            previous = captured.clone()
            common = common.replace(
                seq_lens=common.seq_lens + 256, seq_lens_cpu=common.seq_lens_cpu + 256, max_seq_len=261
            )
        else:
            assert results[0].ori_sparse_indices.data_ptr() == captured.data_ptr()
            assert not torch.equal(previous, captured)


# --- SWA bounded replay: the read side's floor (vLLM #56227) ------------------
#
# A replayed request recomputes the hit's last window, so the sliding-window
# group holds no KV of its own below ``replay_start``: those blocks were retired
# and replaced by the null block, whose KV upstream documents as all-zero. The
# window therefore has to be floored there, through ``ori_topk_length``, since
# the operator bounds a window with one scalar for the whole call.


REPLAY_WINDOW = 32  # upstream's own SWA geometry
REPLAY_START = 64  # a 96-token hit, whose last window is recomputed
REPLAY_SEQ_LEN = 100


def _replay_common(replay_starts, *, query_lens, seq_lens):
    """A prefill batch, whose requests replay whatever ``replay_starts`` says."""
    query_start_loc = torch.tensor([0, *query_lens], dtype=torch.int32).cumsum(0).to(torch.int32)
    return _cp_common().replace(
        slot_mapping=torch.full((sum(query_lens),), -1, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.int32),
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        num_reqs=len(seq_lens),
        num_actual_tokens=sum(query_lens),
        num_input_tokens=sum(query_lens),
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        positions=torch.cat([torch.arange(seq - qlen, seq) for seq, qlen in zip(seq_lens, query_lens)]),
        is_prefilling=torch.tensor([True] * len(seq_lens)),
        causal=True,
        replay_start=None if replay_starts is None else torch.tensor(replay_starts, dtype=torch.int32),
    )


def _swa_builder(runtime, window=REPLAY_WINDOW):
    # The builder reads the window off the model config, which is the same value
    # the operator's own band uses, so the two cannot drift; the spec is only
    # there for the cache geometry. Set both to the geometry under test.
    runtime.model_config.hf_text_config.sliding_window = window
    spec = AscendSlidingWindowMLASpec(
        block_size=128,
        num_kv_heads=1,
        head_size=8,
        dtype=torch.bfloat16,
        sliding_window=window,
        cache_dtype_str="bfloat16",
        model_version="deepseek_v41",
    )
    return AscendDSAV41MetadataBuilder(spec, [], runtime, torch.device("cpu"))


def _expected_lens(window: int, replay_start: int, positions) -> list[int]:
    """Upstream's row, as a count: ``position - max(position - window + 1, replay_start) + 1``."""
    return [p - max(p - window + 1, replay_start, 0) + 1 for p in positions]


def _built_lens(metadata) -> list[int]:
    return metadata.ori_topk_length[:, 0].tolist()


def test_a_replayed_window_is_floored_at_the_replay_start(runtime):
    """The floor is the whole point: below ``replay_start`` the sliding-window
    group holds nothing, so no count may cover it."""
    builder = _swa_builder(runtime)
    query_len = REPLAY_SEQ_LEN - REPLAY_START
    common = _replay_common([REPLAY_START], query_lens=[query_len], seq_lens=[REPLAY_SEQ_LEN])

    metadata = builder.build(0, common)

    positions = range(REPLAY_START, REPLAY_SEQ_LEN)
    assert _built_lens(metadata) == _expected_lens(REPLAY_WINDOW, REPLAY_START, positions)
    # The first replayed token sees itself and nothing else: the rest of the
    # window it would have asked for is below the replay start.
    assert _built_lens(metadata)[0] == 1
    # Rows stay floored while the query is inside the window it is rebuilding,
    # and are the full window once it has run past it.
    assert _built_lens(metadata)[REPLAY_WINDOW - 1] == REPLAY_WINDOW
    assert _built_lens(metadata)[REPLAY_WINDOW] == REPLAY_WINDOW
    # The band is still what bounds the window from above, and nothing else
    # about the call changed.
    assert metadata.ori_mask_mode == 4
    assert metadata.ori_win_left == REPLAY_WINDOW - 1
    assert metadata.ori_sparse_indices is None


def test_a_window_that_drifts_between_the_spec_and_the_config_is_rejected(runtime):
    """The write side pads out the spec's window and this mask floors on the text
    config's. Both are read from the model today, so they agree -- but they are
    two sources, and a drift would pad one window while bounding another, which
    shows up as precision rather than as a failure. Initialization refuses it."""
    builder = _swa_builder(runtime)
    runtime.model_config.hf_text_config.sliding_window = REPLAY_WINDOW + 1
    with pytest.raises(AssertionError):
        AscendDSAV41MetadataBuilder(builder.kv_cache_spec, [], runtime, torch.device("cpu"))


def test_only_the_request_that_replays_is_floored(runtime):
    """A replay step is one step of a batch: the requests that are not replaying
    have a lower bound of zero, and their count is the one the operator's own
    band would have produced."""
    builder = _swa_builder(runtime)
    common = _replay_common(
        [REPLAY_START, 0],
        query_lens=[REPLAY_SEQ_LEN - REPLAY_START, 5],
        seq_lens=[REPLAY_SEQ_LEN, 20],
    )

    metadata = builder.build(0, common)

    lens = _built_lens(metadata)
    assert lens[: REPLAY_SEQ_LEN - REPLAY_START] == _expected_lens(
        REPLAY_WINDOW, REPLAY_START, range(REPLAY_START, REPLAY_SEQ_LEN)
    )
    assert lens[REPLAY_SEQ_LEN - REPLAY_START :] == _expected_lens(REPLAY_WINDOW, 0, range(15, 20))


@pytest.mark.parametrize("drop_field", [False, True])
def test_a_step_that_does_not_replay_reports_no_length(runtime, drop_field):
    """The runner reports "nothing replays" as ``None`` rather than as zeros, and
    a lane without the field does not report at all. Both have to leave the
    operator exactly as it was configured before this feature."""
    builder = _swa_builder(runtime)
    common = _replay_common(None, query_lens=[REPLAY_SEQ_LEN], seq_lens=[REPLAY_SEQ_LEN])
    if drop_field:
        del common.replay_start

    metadata = builder.build(0, common)

    assert metadata.ori_topk_length is None
    assert metadata.ori_sparse_indices is None
    assert metadata.ori_mask_mode == 4


def test_an_all_zero_replay_start_reproduces_the_band(runtime):
    """The builder cannot tell zeros from a real replay without reading a device
    tensor, and must not: the runner's ``None`` is the only "does not replay".
    So an all-zero vector has to be *equivalent* to the band rather than skipped
    -- which is what makes this a floor and nothing else."""
    builder = _swa_builder(runtime)
    common = _replay_common([0], query_lens=[6], seq_lens=[REPLAY_SEQ_LEN])

    metadata = builder.build(0, common)

    assert _built_lens(metadata) == _expected_lens(REPLAY_WINDOW, 0, range(REPLAY_SEQ_LEN - 6, REPLAY_SEQ_LEN))


def test_only_the_sliding_window_group_carries_the_length(runtime):
    """The length is read off the sliding-window group's metadata whichever
    group's loop ranges the layer is handed, so no other group has any use for
    it -- and a long-KV group that reported one would be masking a window it
    does not read."""
    long_kv = AscendDSAV41MetadataBuilder(
        AscendMLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.bfloat16,
            tokens_per_state=2,
            model_version="deepseek_v41",
        ),
        [],
        runtime,
        torch.device("cpu"),
    )
    common = _replay_common([REPLAY_START], query_lens=[4], seq_lens=[REPLAY_SEQ_LEN])

    metadata = long_kv.build(0, common)

    assert metadata.ori_topk_length is None
    assert metadata.ori_mask_mode == 4


def test_the_swa_cache_carries_the_replay_flag_into_its_spec(monkeypatch):
    """Where the switch becomes a spec field, and the field becomes the two
    properties the scheduler and the worker read. On a lane pinned before
    #56227 there is no field to carry, and then there is no flag either."""
    if not declared_kwarg(AscendSlidingWindowMLASpec, "bounded_replay", True):
        pytest.skip("bounded_replay is absent from this baseline's SlidingWindowMLASpec.")
    monkeypatch.setattr("vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache", lambda: False)

    cache = AscendDeepseekV41SWACache(
        head_dim=8,
        window_size=REPLAY_WINDOW,
        dtype=torch.bfloat16,
        prefix="model.layers.0.self_attn.swa_cache",
        cache_config=SimpleNamespace(block_size=64, cache_dtype="bfloat16"),
        bounded_replay=True,
    )

    spec = cache.get_kv_cache_spec(None)
    assert spec.bounded_replay
    assert not spec.prefix_cacheable
    assert spec.prefix_replay_tokens == REPLAY_WINDOW


@pytest.mark.parametrize("block_size", [16, 256])
def test_swa_cache_uses_configured_block_size(block_size, monkeypatch):
    monkeypatch.setattr("vllm_ascend.models.deepseek_v41.cache_config.uses_a5_packed_cache", lambda: False)
    cache = AscendDeepseekV41SWACache(
        head_dim=8,
        window_size=128,
        dtype=torch.bfloat16,
        prefix="model.layers.0.self_attn.swa_cache",
        cache_config=SimpleNamespace(block_size=block_size, cache_dtype="bfloat16"),
    )

    assert cache.block_size == block_size
    assert cache.get_kv_cache_spec(None).block_size == block_size


@pytest.mark.parametrize("rows", [1, 16])
def test_c2_launch_bounds_do_not_change_graph_metadata(monkeypatch, rows):
    """A small physical carrier limits only the compressor, not shared metadata."""
    from vllm_ascend.ops.triton.compressor import compressor_triton

    launch = Mock(side_effect=lambda *args, **kwargs: args[4])
    monkeypatch.setattr(compressor_triton, "compressor_from_projected", launch)
    compressor = SimpleNamespace(
        state_cache=SimpleNamespace(kv_cache=torch.empty(1, 32, 1, 16)),
        _ring_pooled=torch.empty(rows, 8, dtype=torch.bfloat16),
        _ring_num_cores=1,
        norm=lambda x: x,
    )
    metadata = SimpleNamespace(max_query_len=6, c2_ring_metadata=torch.empty(5, 1, dtype=torch.int32))
    kv = torch.empty(rows, 8)
    DeepseekV41Compressor.pool_projected(compressor, kv, kv, metadata, prev_rows=None, prev_row_indices=None)
    assert launch.call_args.kwargs["max_query_len"] == min(6, rows)
    assert metadata.max_query_len == 6


@pytest.mark.parametrize("method", ["dspark", "mtp"])
@pytest.mark.parametrize("num_drafts", [5, 7, 15, STATE_RING_ROWS - 1, STATE_RING_ROWS])
def test_v41_adaptive_real_initialization_gate(num_drafts, method):
    # All five role backends inherit the bounded graph capability. Exercise the real
    # upstream checks; only construction of device-side manager buffers is mocked.
    config = SimpleNamespace(
        max_concurrent_batches=2,
        speculative_config=SimpleNamespace(
            method=method,
            enable_adaptive_verification=True,
            num_speculative_tokens=num_drafts,
            max_num_new_slots_for_drafting=0,
            parallel_drafting=False,
        ),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )
    groups = [
        [
            SimpleNamespace(
                backend=getattr(dsa_v41, f"DeepseekV41{role}Backend"),
                layer_names=[role],
                kv_cache_spec=CircularBufferSpec(
                    block_size=STATE_RING_ROWS, num_kv_heads=1, head_size=1024, dtype=torch.float32
                )
                if role == "State"
                else object(),
                metadata_builders=[getattr(dsa_v41, f"AscendDSAV41{role}MetadataBuilder")],
                get_metadata_builder=lambda index, role=role: getattr(dsa_v41, f"AscendDSAV41{role}MetadataBuilder"),
            )
        ]
        for role in ("SWA", "Attention", "Indexer", "State", "FoldedIndex")
    ]
    kwargs = dict(
        enable_adaptive_verification=True,
        attn_groups=groups,
        req_states=SimpleNamespace(num_speculative_steps=num_drafts),
        query_start_loc=torch.zeros(5, dtype=torch.int32),
        num_bonus_tokens=1,
        max_total_logits=128,
        vllm_config=config,
    )
    with patch.object(adaptive_verification, "AdaptiveVerificationManager") as manager:
        if num_drafts >= STATE_RING_ROWS:
            with pytest.raises(ValueError, match="per-request query lengths vary"):
                adaptive_verification.maybe_create_adaptive_verification_manager(**kwargs)
            manager.assert_not_called()
            return
        assert adaptive_verification.maybe_create_adaptive_verification_manager(**kwargs) is manager.return_value
        manager.assert_called_once()
        kwargs["req_states"].num_speculative_steps += 1
        with pytest.raises(ValueError, match="per-request query lengths vary"):
            adaptive_verification.maybe_create_adaptive_verification_manager(**kwargs)
        assert manager.call_count == 1


@pytest.mark.parametrize("method", ["dspark", "mtp", "dflash"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("num_drafts,expected", [(None, 1), (5, 6), (STATE_RING_ROWS, STATE_RING_ROWS)])
def test_v41_query_bound_is_independent_of_adaptive_policy(method, enabled, num_drafts, expected):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(
            method=method,
            enable_adaptive_verification=enabled,
            num_speculative_tokens=num_drafts,
            max_num_new_slots_for_drafting=0,
            parallel_drafting=False,
        ),
    )
    # No parallel_config is needed to report the backend's query-width bound.
    # Unsupported CP combinations are rejected at platform config validation.
    spec = CircularBufferSpec(block_size=STATE_RING_ROWS, num_kv_heads=1, head_size=1024, dtype=torch.float32)
    assert AscendDSAV41MetadataBuilder.get_varlen_cudagraph_max_query_len(config, spec) == expected


def test_v41_query_bound_without_speculation():
    config = SimpleNamespace(speculative_config=None)
    assert AscendDSAV41MetadataBuilder.get_varlen_cudagraph_max_query_len(config, object()) == 1


@pytest.mark.parametrize(
    "mode,history,tokens,max_len,expected",
    [
        (CUDAGraphMode.FULL, 128, 4, 130, [65, 65]),
        (CUDAGraphMode.FULL, 8192, 2, 8194, [4096, 4096]),
        (CUDAGraphMode.PIECEWISE, 129, 3, 131, [65, 65]),
        (CUDAGraphMode.NONE, 8192, 3, 130, [64, 65]),
    ],
)
def test_c2_calibration_history_and_ring_pages(runtime, monkeypatch, mode, history, tokens, max_len, expected):
    monkeypatch.setattr(dsa_v41.DeviceOperator, "get_dsv41_packed_cache_ops", lambda: None)
    monkeypatch.setattr(dsa_v41, "get_cos_and_sin_dsa", lambda *args, **kwargs: ({}, {}))
    monkeypatch.setattr(
        "vllm_ascend.worker.v2.model_states.default.get_ascend_config", lambda: SimpleNamespace(xlite_graph_config=None)
    )
    runtime.model_config.max_model_len = max_len
    specs = collect_specs(runtime)
    runtime.speculative_config = SimpleNamespace(enable_adaptive_verification=True, num_speculative_tokens=2)
    state = AscendModelState.__new__(AscendModelState)
    state.model = state.decoder_replay = None
    state.vllm_config = runtime
    state.model_config = runtime.model_config
    prefix = "model.layers.2.self_attn."
    roles = (
        ("long_kv_cache", dsa_v41.DeepseekV41AttentionBackend, dsa_v41.AscendDSAV41AttentionMetadataBuilder),
        ("indexer.k_cache", dsa_v41.DeepseekV41IndexerBackend, dsa_v41.AscendDSAV41IndexerMetadataBuilder),
        ("swa_cache", dsa_v41.DeepseekV41SWABackend, dsa_v41.AscendDSAV41SWAMetadataBuilder),
        ("compressor.state_cache", dsa_v41.DeepseekV41StateBackend, dsa_v41.AscendDSAV41StateMetadataBuilder),
    )
    groups, attn_groups = [], []
    for i, (suffix, backend, builder_cls) in enumerate(roles):
        name = prefix + suffix
        spec = specs[name]
        groups.append(KVCacheGroupSpec(layer_names=[name], kv_cache_spec=spec))
        builder = builder_cls(spec, [name], runtime, torch.device("cpu"))
        attn_groups.append(
            [
                AttentionGroup(
                    backend=backend,
                    layer_names=[name],
                    kv_cache_spec=spec,
                    kv_cache_group_id=i,
                    metadata_builders=[builder],
                )
            ]
        )
    config = KVCacheConfig(num_blocks=5, kv_cache_tensors=[], kv_cache_groups=groups)
    buffers = AscendInputBuffers(4, 8, torch.device("cpu"))
    full = mode == CUDAGraphMode.FULL
    padded = full and tokens == 4
    if mode == CUDAGraphMode.PIECEWISE:
        buffers.dummy_batch_shape = (2, tokens)
    with patch("vllm_ascend.worker.v2.input_batch.update_cos_sin"):
        batch = AscendInputBatch.make_dummy(
            3 if padded else 2,
            5 if padded or buffers.dummy_batch_shape else tokens,
            buffers,
            max_query_len=2,
            uniform_token_count=2 if padded else None,
        )
    tables = tuple(torch.zeros((batch.num_reqs_after_padding, width), dtype=torch.int32) for width in (3, 3, 3, 1))
    slots = torch.full((4, batch.num_tokens_after_padding), -1, dtype=torch.int64)

    def build():
        with patch("vllm_ascend.worker.v2.model_states.default.expert_offload.prepare_capture"):
            return state.prepare_attn(batch, mode, tables, slots, attn_groups, config, for_capture=full)

    build()
    scheduled = batch.num_scheduled_tokens.copy()
    set_dummy_context(
        batch,
        SimpleNamespace(block_sizes=[64, 64, 64, 32]),
        history,
        [5] * 4,
        state.max_model_len,
        input_block_tables=tables,
    )
    calibration = C2Calibration((3,), 5)
    state.c2_calibration = calibration
    metadata = build()
    assert batch.num_scheduled_tokens.tolist() == scheduled.tolist()
    assert batch.seq_lens_np.tolist() == batch.seq_lens.tolist()
    for suffix in ("long_kv_cache", "indexer.k_cache"):
        cache = metadata[prefix + suffix]
        assert cache.cache_seq_lens.tolist() == expected + [0] * padded
        assert cache.max_cache_seq_len == max(expected)
    ring = metadata[prefix + "compressor.state_cache"]
    assert ring.c2_ring_metadata[1].tolist() == scheduled.tolist() + [0] * padded
    assert ring.c2_ring_metadata[4].tolist() == [3, 4] + [0] * padded
    assert ring.c2_complete_mask.tolist() == (batch.positions % 2 == 1).tolist()
    assert all(table.max() < 3 for table in tables[:-1])
    swa = metadata[prefix + "swa_cache"]
    assert (slots == -1).all() and (swa.flat_slot_mapping == -1).all()
    if full:
        # Neither an idle DP rank during profiling nor a later dummy replay
        # should acquire scratch pages.
        for active_calibration, idle_dp in ((calibration, True), (None, False)):
            state.c2_calibration = active_calibration
            state.is_runtime_idle_dp_run = idle_dp
            tables[-1].zero_()
            replay = build()
            assert not tables[-1].any()
            assert not replay[prefix + "compressor.state_cache"].c2_complete_mask.any()


@pytest.mark.parametrize(
    "device,layout,enabled",
    [("A3", None, False), ("A3", "BLHNC", True), ("A5", "BLHNC", True), ("A5", None, False), ("A2", "BLHNC", False)],
)
def test_native_blhnc_selection(runtime, monkeypatch, device, layout, enabled):
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.models.deepseek_v41 import cache_config

    profile = get_hardware_profile(AscendDeviceType[device])
    monkeypatch.setattr(cache_config, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(vllm_envs, "VLLM_KV_CACHE_LAYOUT", layout)
    runtime.cache_config = CacheConfig(block_size=128)
    assert (KVCacheLayout.BLHNC in dsa_v41.DeepseekV41SWABackend.supported_kv_cache_layouts()) is enabled
    assert cache_config.uses_v41_block_outermost(runtime) is enabled
    if enabled:
        runtime.kv_transfer_config = object()
        if device == "A3":
            with pytest.raises(ValueError, match="without KV transfer"):
                cache_config.uses_v41_block_outermost(runtime)
        else:
            assert cache_config.uses_v41_block_outermost(runtime)


@pytest.mark.parametrize("with_dspark", [False, True])
def test_a3_blhnc_upstream_placement(runtime, monkeypatch, with_dspark):
    from vllm_ascend.device.hardware import AscendDeviceType
    from vllm_ascend.device.hardware_profile import get_hardware_profile
    from vllm_ascend.models.deepseek_v41 import cache_config, model
    from vllm_ascend.models.deepseek_v41.dspark import DeepseekV41DSparkSWACache
    from vllm_ascend.worker.v2 import attn_utils

    monkeypatch.setattr(cache_config, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3))
    monkeypatch.setattr(vllm_envs, "VLLM_KV_CACHE_LAYOUT", "BLHNC")
    monkeypatch.setattr(model, "get_current_vllm_config", lambda: runtime)
    runtime.model_config.hf_text_config.model_type = "deepseek_v41_text"
    runtime.model_config.hf_text_config.head_dim = 512
    runtime.model_config.hf_text_config.index_head_dim = 128
    runtime.model_config.supports_kv_cache_grouping = False
    runtime.cache_config = CacheConfig(block_size=128)
    runtime.num_speculative_tokens = 5 if with_dspark else 0
    specs = collect_specs(runtime)
    c1 = "model.layers.20.self_attn.indexer.k_cache"
    long_kv = "model.layers.20.self_attn.long_kv_cache"
    c2 = [f"model.layers.{layer}.self_attn.indexer.k_cache" for layer in (2, 8, 14)]
    for name in [*c2, c1]:
        specs[name] = make_index_cache_spec(block_size=128, head_size=128, compress_ratio=specs[name].tokens_per_state)
    layers = {}
    for name, spec in specs.items():
        if isinstance(spec, AscendSlidingWindowMLASpec):
            layer = AscendDeepseekV41SWACache(512, 128, torch.bfloat16, name, runtime.cache_config)
            specs[name] = layer.spec
            assert layer.spec.block_size == 32
        else:
            if isinstance(spec, CircularBufferSpec):
                spec = specs[name] = replace(spec, block_size=cache_config.compressor_ring_rows(runtime))
            layer = DeepseekV41CacheLayer(runtime, name, spec)
        layers[name] = layer
    builder = AscendKVCacheConfigBuilder()
    drafts = []
    if with_dspark:
        runtime.speculative_config = SimpleNamespace(method="dspark")
        for i in range(3):
            name = f"mtp.{i}.self_attn.swa_cache"
            drafts.append(name)
            layers[name] = DeepseekV41DSparkSWACache(512, 128, torch.bfloat16, name, runtime.cache_config)
            specs[name] = layers[name].spec
            layers[name].is_draft_layer = True
    monkeypatch.setattr(attn_utils, "get_layers_from_vllm_config", lambda *_: layers)
    inputs = attn_utils.get_kv_cache_layer_configs(runtime)
    assert {name for name, conf in inputs.items() if conf.is_draft} == set(drafts)
    supported = get_supported_kv_cache_layouts([layer.get_attn_backend() for layer in layers.values()])
    assert resolve_kv_cache_layout(runtime, [[m.name for m in supported]], inputs.values()) is KVCacheLayout.BLHNC
    groups = builder.get_kv_cache_groups(runtime, inputs, resolve_dcp_interleave=False)
    upstream = kv_cache_planning.DefaultKVCacheConfigBuilder()
    baseline = upstream.get_kv_cache_groups(runtime, inputs)
    assert [g.layer_names for g in groups] == [g.layer_names for g in baseline]
    if with_dspark:
        assert len(groups) == 6
        assert sum(bool(set(drafts).intersection(g.layer_names)) for g in groups) == 3
    else:
        assert groups == baseline
    planned = builder.get_kv_cache_config_from_groups(runtime, groups, 3)
    original = upstream.get_kv_cache_config_from_groups(runtime, groups, 3)
    assert planned.kv_cache_tensors == original.kv_cache_tensors
    assert next(t for t in planned.kv_cache_tensors if c2[0] in t.layers).layer_stride == 8320
    stride = _pool_bytes_per_block(runtime, groups)
    assert stride == 369280
    assert all(d.size == 3 * stride and d.block_stride == stride for d in planned.kv_cache_tensors)
    monkeypatch.setattr(attn_utils, "get_current_vllm_config", lambda: runtime)
    monkeypatch.setattr(attn_utils, "_allocate_kv_cache", Mock(side_effect=AssertionError("legacy allocation")))
    caches = attn_utils.allocate_kv_cache_main(
        planned, torch.device("cpu"), KVCacheLayout.BLHNC, [g.block_size for g in groups]
    )
    assert caches.keys() == specs.keys()
    for components in caches.values():
        for view in components:
            assert view.stride(0) * view.element_size() == stride
    # Later C2 writes must preserve all earlier scales on the same block.
    for i, name in enumerate(c2):
        key, scale = caches[name]
        assert key.storage_offset() == 196608 + i * 8320
        assert scale.data_ptr() - key.data_ptr() == 64 * 128
        key[1].fill_(i + 1)
        scale[1].fill_(i + 4)
    (long_cache,) = caches[long_kv]
    assert long_cache.storage_offset() * long_cache.element_size() == 221568
    long_cache[1].fill_(7)
    key, scale = caches[c1]
    assert key.storage_offset() == 352640
    assert scale.data_ptr() - key.data_ptr() == 128 * 128
    assert scale.storage_offset() * scale.element_size() + scale[0].nbytes == stride
    key[1].fill_(3)
    scale[1].fill_(5)
    assert (key[1] == 3).all() and (scale[1] == 5).all()
    assert not key[2].any() and not scale[2].any()
    assert (long_cache[1] == 7).all()
    for i, name in enumerate(c2):
        key, scale = caches[name]
        assert (key[1] == i + 1).all() and (scale[1] == i + 4).all()
        assert not key[2].any() and not scale[2].any()

    # The three groups use distinct live block IDs in the shared pool.
    for i, name in enumerate(drafts):
        caches[name][0][i].fill_(i + 1)
    for i, name in enumerate(drafts):
        assert (caches[name][0][i] == i + 1).all()

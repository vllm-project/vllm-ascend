# SPDX-License-Identifier: Apache-2.0
"""Exercise the real vLLM concurrency formula with mixed DS cache geometry.

PageSpec supplies physical byte sizes independently of version-specific MLA
storage fields. The upstream grouping, admission and concurrency methods are
used without mocks.
"""

from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core import kv_cache_planning as planning
from vllm.v1.core.kv_cache_utils import get_max_concurrency_for_kv_cache_config
from vllm.v1.kv_cache_interface import KVCacheGroup, MLAAttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

from tests.ut.kvpp_utils import cache_model_config, make_layer_cache_configs
from vllm_ascend.attention.kv_cache_interface import AscendMLAAttentionSpec, AscendSlidingWindowMLASpec
from vllm_ascend.models.deepseek_v4.cache_config import DeepseekV4CacheMixin, get_deepseek_v4_groups
from vllm_ascend.models.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.quantization.methods.kv_cache.turboquant import cache


@dataclass(frozen=True, kw_only=True)
class PageSpec(MLAAttentionSpec):
    payload_bytes: int
    scale_dim: int = 0
    scale_dtype: torch.dtype = torch.float16

    @property
    def real_page_size_bytes(self):
        return self.payload_bytes

    @property
    def unpadded_page_size_bytes(self):
        return self.payload_bytes


def mixed_specs(tq, block_size=128):
    cache_dtype = "turboquant_4bit_nc" if tq else "bfloat16"
    c4 = {}
    for i in range(21):
        c4[f"c4.{i}"] = PageSpec(
            block_size=block_size * 4,
            num_kv_heads=1,
            head_size=258 if tq else 512,
            dtype=torch.uint8 if tq else torch.bfloat16,
            model_version="deepseek_v4",
            cache_dtype_str=cache_dtype,
            payload_bytes=block_size * (258 if tq else 1024),
        )
        c4[f"index.{i}"] = PageSpec(
            block_size=block_size * 4,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.int8,
            model_version="deepseek_v4",
            cache_dtype_str=cache_dtype,
            payload_bytes=block_size * 130,
            scale_dim=1,
        )
    c128 = {
        f"c128.{i}": PageSpec(
            block_size=block_size * 128,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.bfloat16,
            model_version="deepseek_v4",
            cache_dtype_str=cache_dtype,
            payload_bytes=block_size * 1024,
        )
        for i in range(20)
    }
    swa = {
        f"swa.{i}": AscendSlidingWindowMLASpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.bfloat16,
            sliding_window=128,
        )
        for i in range(43)
    }
    state4 = {
        f"state4.{i}": AscendSlidingWindowMLASpec(
            block_size=block_size // 16,
            num_kv_heads=1,
            head_size=2048,
            dtype=torch.float32,
            sliding_window=8,
            page_size_padded=block_size * 1024,
        )
        for i in range(21)
    }
    index_state = {
        f"index_state.{i}": AscendSlidingWindowMLASpec(
            block_size=block_size // 16,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.float32,
            sliding_window=8,
            page_size_padded=block_size * 130,
        )
        for i in range(21)
    }
    state128 = {
        f"state128.{i}": AscendSlidingWindowMLASpec(
            block_size=block_size // 4,
            num_kv_heads=1,
            head_size=1024,
            dtype=torch.float32,
            sliding_window=128,
        )
        for i in range(20)
    }
    return [
        KVCacheGroup.from_layers(make_layer_cache_configs(specs))
        for specs in (c4, c128, swa, {**state4, **index_state}, state128)
    ]


def test_glm_turboquant_keeps_manager_pages_splittable():
    # The high-precision MTP layer raises the manager block size to 256,
    # while SFA kernels still address two consecutive 128-token pages.
    spec = AscendMLAAttentionSpec(
        block_size=256,
        num_kv_heads=1,
        head_size=386,
        dtype=torch.int8,
        cache_dtype_str="turboquant_4bit_nc",
        cache_sparse_sfa_turboquant=True,
    )
    group = KVCacheGroup.from_layers(make_layer_cache_configs({"layer.0": spec, "layer.1": spec}))
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="glm_moe_dsa")),
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None, get_resolved_kv_cache_layout=lambda: KVCacheLayout.LBNHC
        ),
    )
    plan = AscendKVCacheConfigBuilder().get_kv_cache_config_from_groups(config, [group], 3)
    assert {tensor.block_stride for tensor in plan.kv_cache_tensors} == {spec.page_size_bytes}


def test_tq_planner_detects_pipeline_rank_without_c4():
    specs = {k: spec for g in mixed_specs(tq=True) for k, spec in g.kv_cache_specs.items()}
    configs = make_layer_cache_configs(specs)
    groups = get_deepseek_v4_groups(configs)
    assert groups is not None
    owned = {"c128.0": configs["c128.0"], "c128.1": configs["c128.1"]}
    if vllm_version_is("0.35.0"):
        groups = planning._project_kv_cache_groups_to_worker(groups, owned)
    else:
        groups = [group.for_layers(owned) for group in groups]
    assert not groups[0].kv_cache_specs
    assert cache.uses_turboquant_groups(groups)
    assert all(spec.head_size == 512 for group in groups for spec in group.kv_cache_specs.values())
    config = SimpleNamespace(
        model_config=cache_model_config(DeepseekV4CacheMixin, hf_config=SimpleNamespace(model_type="deepseek_v4")),
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(prefix_cache_retention_interval=None),
    )
    builder = AscendKVCacheConfigBuilder()
    stride = planning._pool_bytes_per_block_from_builder(builder, config, groups)
    tensors = builder.get_kv_cache_config_from_groups(config, groups, 3).kv_cache_tensors
    assert stride == 2 * 128 * 1024
    assert {t.layers[0]: (t.offset, t.size, t.block_stride) for t in tensors} == {
        "c128.0": (0, 3 * stride, stride),
        "c128.1": (stride // 2, 3 * stride, stride),
    }
    baseline = cache.group_specs([mixed_specs(tq=False)[1]])
    assert not cache.uses_turboquant_groups(baseline)


def test_tq_planner_ignores_unmaterialized_groups():
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    tq_uniform, base_uniform = mixed_specs(tq=True)[1], mixed_specs(tq=False)[1]
    c128_spec = next(iter(tq_uniform.kv_cache_specs.values()))
    base_spec = next(iter(base_uniform.kv_cache_specs.values()))
    c128_group = cache.group_specs([tq_uniform])[0]
    baseline_group = cache.group_specs([base_uniform])[0]
    native_tq = KVCacheGroup.from_layers({"l1": FullAttentionManager.layer_config(c128_spec)})
    native_base = KVCacheGroup.from_layers({"l0": FullAttentionManager.layer_config(base_spec)})

    assert cache.uses_turboquant_groups([None, c128_group, None])
    assert not cache.uses_turboquant_groups([None, baseline_group, None])
    assert cache.uses_turboquant_groups([None, native_tq])
    assert not cache.uses_turboquant_groups([None, native_base])
    assert not cache.uses_turboquant_groups([native_base, native_tq.for_layers(set())])


def test_c4_grouping_preserves_nonquantized_specs_and_state_padding():
    grouped = mixed_specs(tq=True)
    states = {
        name: replace(spec, page_size_padded=128 * (130 if name.startswith("index_state") else 1024))
        for name, spec in grouped[3].kv_cache_specs.items()
    }
    grouped[3] = replace(grouped[3], kv_cache_specs=states)
    before = {name: spec for group in grouped for name, spec in group.kv_cache_specs.items()}
    groups = cache.group_specs(grouped)
    after = {name: spec for group in groups for name, spec in group.kv_cache_specs.items()}
    assert before.keys() == after.keys()
    assert all(after[name] is spec for name, spec in before.items())
    c4_names = set(grouped[0].kv_cache_specs)
    assert sum(bool(c4_names.intersection(group.layer_names)) for group in groups) == 1
    assert len(groups) == 16


def test_common_stride_uses_largest_group_without_page_bin_fragmentation():
    groups = cache.group_specs(mixed_specs(tq=True))
    largest_group = max(group.page_size_bytes for group in groups)
    # lcm(256-byte PA alignment, 258-byte compact row) = 33024 bytes.
    stride = cache.pool_bytes_per_block(groups)
    assert stride == ((largest_group + 33023) // 33024) * 33024
    assert stride % 256 == stride % 258 == 0


@pytest.mark.parametrize("block_size", [32, 64, 128])
@pytest.mark.parametrize("max_model_len", [131072, 1048576])
def test_mixed_cache_capacity_and_normalization(block_size, max_model_len):
    config = SimpleNamespace(
        model_config=cache_model_config(
            DeepseekV4CacheMixin, max_model_len=max_model_len, hf_config=SimpleNamespace(model_type="deepseek_v4")
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(num_gpu_blocks_override=None, prefix_cache_retention_interval=None),
        max_in_flight_tokens=8192,
    )
    available_memory = 32 * 1024**3
    capacities = []
    for tq in (False, True):
        grouped = mixed_specs(tq, block_size)
        if tq:
            groups = cache.group_specs(grouped)
            divisor = cache.pool_bytes_per_block(groups)
        else:
            # Existing BF16 planner: 21 tuples, each with a main and index
            # page. State pages are padded to those two canonical widths.
            groups = grouped[:2]
            for index, group in enumerate(grouped[2:], start=2):
                names = list(group.kv_cache_specs)
                chunk_size = len(names) if index == 3 else 21
                for start in range(0, len(names), chunk_size):
                    specs = {
                        name: replace(
                            group.kv_cache_specs[name],
                            page_size_padded=block_size
                            * (130 if index == 3 and name.startswith("index_state") else 1024),
                        )
                        for name in names[start : start + chunk_size]
                    }
                    groups.append(replace(group, kv_cache_specs=specs))
            divisor = 21 * block_size * (1024 + 130)
        num_blocks = available_memory // divisor
        runtime = SimpleNamespace(num_blocks=num_blocks, kv_cache_groups=groups)
        capacities.append(get_max_concurrency_for_kv_cache_config(config, runtime))
        blocks_per_request = sum(group.max_allocated_blocks_per_request(config) for group in groups)
        assert capacities[-1] == num_blocks / blocks_per_request
        if tq:
            assert planning._max_memory_usage_bytes_from_groups(AscendKVCacheConfigBuilder(), config, groups) == (
                divisor * blocks_per_request
            )
            # Compare the physical pool with identical groups and non-C4
            # specs, restoring only the C4 main cache to BF16. This isolates
            # quantization from changes to state padding or group counts.
            unquantized_groups = []
            for group in groups:
                specs = {
                    name: replace(
                        spec,
                        head_size=512,
                        dtype=torch.bfloat16,
                        cache_dtype_str="bfloat16",
                        payload_bytes=block_size * 1024,
                    )
                    if name.startswith("c4.")
                    else spec
                    for name, spec in group.kv_cache_specs.items()
                }
                unquantized_groups.append(replace(group, kv_cache_specs=specs))
            assert divisor < cache.pool_bytes_per_block(unquantized_groups)
        # Rank normalization must reproduce the chosen block count exactly.
        if tq:
            assert (num_blocks * divisor) // cache.pool_bytes_per_block(groups) == num_blocks
    # State precision/padding is retained. The total capacity gain includes
    # pool slack and cannot be inferred from the C4-only 1024/258 ratio.
    assert capacities[1] > capacities[0]
    print(f"length={max_model_len}, block={block_size}: baseline={capacities[0]:.3f}x, TQ={capacities[1]:.3f}x")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

import runpy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.kv_cache_interface import KVCacheGroup

from vllm_ascend.core.dflash_kv_cache import share_full_block_table, split_cost
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.worker.utils import prepare_ascend_kernel_block_sizes

# Avoid importing an unrelated installed "examples" package in worker images.
_example = runpy.run_path(
    str(Path(__file__).resolve().parents[3] / "examples/disaggregated_prefill_v1/dflash_split_pool/replay.py")
)
make_case = _example["make_case"]


def test_admission_recycling_and_kernel_views():
    cfg = _example["replay"]()
    for name, count in (("swa0", cfg.window_blocks), ("target0", cfg.num_blocks)):
        with pytest.raises(ValueError, match="Invalid DFlash block count"):
            cfg.kernel_block_scale(name, count + 1)
    shared = replace(cfg, kv_cache_groups=[cfg.kv_cache_groups[-2]])
    assert prepare_ascend_kernel_block_sizes(shared, [[]]) == [2560]


@pytest.mark.parametrize(("budget", "span"), [(52_273_520_640, 640), (51_000_000_000, 256), (50_900_000_000, 128)])
def test_window_budget(budget, span):
    config, groups, layers = make_case()
    config.cache_config.kv_cache_memory_bytes = budget
    plan = share_full_block_table(config, groups, layers)
    assert plan[-1].block_size == span
    cost = split_cost(config, plan)
    builder = AscendKVCacheConfigBuilder()
    count = budget // builder._get_native_pool_bytes_per_block(config, plan)
    cfg = builder.get_kv_cache_config_from_groups(config, plan, count)
    assert cfg.num_blocks >= cost.main_blocks and cfg.window_blocks >= cost.window_blocks
    assert cost.capacity(count, config.scheduler_config.max_num_seqs) == 35
    assert cost.capacity(cost.main_blocks - 1, config.scheduler_config.max_num_seqs) < 35
    assert max(t.size for t in cfg.kv_cache_tensors) <= budget
    with pytest.raises(ValueError, match="Insufficient DFlash blocks"):
        builder.get_kv_cache_config_from_groups(config, plan, 1)


def test_scheduler_limit_is_not_a_memory_guarantee():
    config, groups, layers = make_case()
    config.scheduler_config.max_num_seqs = 100
    config.cache_config.kv_cache_memory_bytes = 52_273_520_640
    plan = share_full_block_table(config, groups, layers)
    cost = split_cost(config, plan)
    assert cost.capacity(config.cache_config.kv_cache_memory_bytes // cost.bytes_per_main_block, 100) == 35
    assert plan[-1].block_size == 640


def test_grouping_and_fallback():
    config, groups, layers = make_case()
    gs = share_full_block_table(config, groups, layers)

    def group(names):
        return KVCacheGroup.from_layers({n: layers[n] for n in names})

    assert share_full_block_table(config, groups, layers, window_span=127) is groups
    # Different input grouping and layer order must give the same physical layout.
    varied = [
        group([f"state{i}" for i in range(45)]),
        group(["draft", *groups[-3].layer_names]),
        group(["swa0"]),
        group([f"swa{i}" for i in range(1, 5)]),
    ]
    assert share_full_block_table(config, varied, layers) == gs
    short = [group([f"state{i}" for i in range(16)]), *groups[-3:]]
    assert [len(g.layer_names) for g in share_full_block_table(config, short, layers)] == [15, 1, 16, 5]
    # A mixed full table still requires a matching dtype for each layer role.
    wrong_role = dict(layers, draft=replace(layers["draft"], is_draft=False))
    assert share_full_block_table(config, varied, wrong_role) is varied
    # The runner requires a uniform kernel view for each full-attention role.
    mixed_layers = dict(layers, draft2=replace(layers["draft"], spec=replace(layers["draft"].spec, num_kv_heads=2)))
    mixed = [*groups, KVCacheGroup.from_layers({"draft2": mixed_layers["draft2"]})]
    assert share_full_block_table(config, mixed, mixed_layers) is mixed
    config.cache_config.enable_extensible_kv_cache = True
    assert share_full_block_table(config, groups, layers) is groups
    config.cache_config.enable_extensible_kv_cache = False
    duplicate = [*groups, groups[-1]]
    assert share_full_block_table(config, duplicate, layers) is duplicate
    no_draft = [*groups[:-2], groups[-1]]
    assert share_full_block_table(config, no_draft, layers) is no_draft
    mismatched = [*varied[:-1], replace(varied[-1], enable_kv_transfer=False)]
    assert share_full_block_table(config, mismatched, layers) is mismatched
    config.cache_config.enable_prefix_caching = True
    assert share_full_block_table(config, groups, layers) is groups


def test_kernel_alignment_and_state_size():
    config, groups, layers = make_case()
    # A smaller state changes both token spans without altering the planner.
    small_state = replace(layers["state0"].spec, shapes=((1,),), dtypes=(torch.bfloat16,), block_size=65536)
    small = [replace(groups[0], block_size=65536, kv_cache_specs={"state0": small_state}), *groups[-3:]]
    compact = share_full_block_table(config, small, layers)
    assert [g.block_size for g in compact] == [65536, 1536, 384]
    # A different backend kernel size must change the available window divisors.
    aligned = [
        *groups[:-1],
        replace(
            groups[-1],
            kv_cache_specs={
                n: replace(s, block_stride_alignment=MultipleOf(256)) for n, s in groups[-1].kv_cache_specs.items()
            },
        ),
    ]
    assert share_full_block_table(config, aligned, layers)[-1].block_size == 512
    incompatible = [
        *groups[:-1],
        replace(
            groups[-1],
            kv_cache_specs={
                n: replace(s, block_stride_alignment=MultipleOf(192)) for n, s in groups[-1].kv_cache_specs.items()
            },
        ),
    ]
    assert share_full_block_table(config, incompatible, layers) is incompatible

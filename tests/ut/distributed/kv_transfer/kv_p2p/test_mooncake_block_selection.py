# SPDX-License-Identifier: Apache-2.0
"""Block selection and prompt truncation shared by Mooncake pull and layerwise."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_connector import MooncakeConnectorScheduler
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.block_selection import (
    GroupTransferInfo,
    build_group_transfer_info,
    has_attn_mamba_hybrid_cache,
    iter_kv_cache_specs,
    swa_transfer_block_ids,
    transfer_block_ids,
    trim_hybrid_remote_block_ids,
    truncate_request_for_hybrid_prefill,
)

_ATTENTION = GroupTransferInfo(16, 0, is_state_group=False)
_STATE = GroupTransferInfo(16, 0, is_state_group=True)
_SWA = GroupTransferInfo(16, 3, is_state_group=False)


@pytest.mark.parametrize(
    "blocks,prompt_len,group,mode,dcp,expected",
    [
        pytest.param([10, 11, 12, 13, 14], 33, _ATTENTION, None, 1, [10, 11, 12], id="attention-mtp"),
        pytest.param([20, 21, 22, 23, 24], 33, _STATE, "align", 1, [22], id="aligned-state"),
        pytest.param([20, 21, 22, 23], 16, _STATE, "none", 1, [20, 21, 22, 23], id="full-state"),
        pytest.param([30, 31, 32, 33], 64, GroupTransferInfo(32, 0, False), None, 1, [30, 31], id="compressed"),
        pytest.param([50, 51, 52], 32, _ATTENTION, None, 2, [50], id="dcp"),
        pytest.param([40, 41, 42, 43, 44], 48, _SWA, None, 1, [40, 41, 42], id="swa-mtp"),
    ],
)
def test_transfer_block_ids(blocks, prompt_len, group, mode, dcp, expected):
    result = transfer_block_ids((blocks,), prompt_len, group_transfer_info=[group], mamba_cache_mode=mode, dcp_size=dcp)
    assert result == (expected,)


@pytest.mark.parametrize("prompt_len,required_blocks", [(0, 0), (48, 3)])
def test_transfer_block_ids_rejects_invalid_aligned_state(prompt_len, required_blocks):
    with pytest.raises(RuntimeError, match=f"required_block_count={required_blocks}"):
        transfer_block_ids(([20, 21],), prompt_len, group_transfer_info=[_STATE], mamba_cache_mode="align", dcp_size=1)


@pytest.mark.parametrize(
    "blocks,window,expected",
    [([40, 41, 42, 43, 44], 3, [42, 43, 44]), ([0, 10], 2, [10])],
    ids=["window-tail", "drop-null-block"],
)
def test_swa_transfer_block_ids(blocks, window, expected):
    result = swa_transfer_block_ids((blocks,), group_transfer_info=[GroupTransferInfo(16, window, False)])
    assert result == (expected,)


def test_transfer_then_swa_trims_mtp_before_zero_filter():
    blocks = ([0, 10, 11, 12, 13],)
    prompt = transfer_block_ids(blocks, 32, group_transfer_info=[_SWA], mamba_cache_mode=None, dcp_size=1)
    assert prompt == ([0, 10],)
    assert swa_transfer_block_ids(prompt, group_transfer_info=[_SWA]) == ([10],)


@pytest.mark.parametrize(
    "select,options",
    [
        (transfer_block_ids, dict(prompt_len=16, mamba_cache_mode=None, dcp_size=1)),
        (swa_transfer_block_ids, {}),
    ],
)
def test_selection_rejects_group_count_mismatch(select, options):
    with pytest.raises(AssertionError, match="Number of KV cache groups must match"):
        select(([1],), group_transfer_info=[_ATTENTION, _ATTENTION], **options)


def test_prefill_truncates_hashes_without_request_hook():
    class LegacyRequest(SimpleNamespace):
        @property
        def num_tokens(self):
            return len(self._all_token_ids)

    request = LegacyRequest(
        kv_transfer_params={"do_remote_decode": True},
        prompt_token_ids=list(range(5)),
        _all_token_ids=list(range(5)),
        num_prompt_tokens=5,
        block_hashes=["valid", "stale"],
        _prompt_embeds_per_block_hashes={0: "stale"},
    )
    scheduler = MooncakeConnectorScheduler.__new__(MooncakeConnectorScheduler)
    scheduler.kv_cache_config = SimpleNamespace(hash_block_size=2)
    scheduler.vllm_config = SimpleNamespace(num_hash_lookahead_tokens=1)
    scheduler.need_truncate = True
    scheduler.on_new_request(request)
    assert request.num_tokens == 4
    assert request.block_hashes == ["valid"]
    assert not request._prompt_embeds_per_block_hashes


@pytest.mark.parametrize("need_truncate", [True, False])
def test_hybrid_prefill_embeds_only_truncate_once(need_truncate):
    request = SimpleNamespace(
        kv_transfer_params={},
        prompt_token_ids=None,
        prompt_embeds=[0.1, 0.2, 0.3],
        _all_token_ids=[1, 2, 3],
        num_prompt_tokens=3,
        max_tokens=16,
    )
    for _ in range(2):
        truncate_request_for_hybrid_prefill(request, need_truncate=need_truncate)
        assert request.prompt_embeds == ([0.1, 0.2] if need_truncate else [0.1, 0.2, 0.3])
        assert request._all_token_ids == ([1, 2] if need_truncate else [1, 2, 3])
        assert request.num_prompt_tokens == (2 if need_truncate else 3)
        assert request.max_tokens == (1 if need_truncate else 16)


@pytest.mark.parametrize(
    "prompt_len,need_truncate,expected",
    [
        (17, True, ([1, 2], [4])),
        (32, True, ([1, 2, 3], [4, 5])),
        (1, True, ([1, 2, 3], [4, 5])),
        (17, False, ([1, 2, 3], [4, 5])),
    ],
    ids=["remainder-one", "whole-block", "single-token", "disabled"],
)
def test_trim_hybrid_remote_block_ids(prompt_len, need_truncate, expected):
    block_ids = ([1, 2, 3], [4, 5])
    trimmed = trim_hybrid_remote_block_ids(block_ids, prompt_len, need_truncate=need_truncate, block_sizes=[16, 16])
    assert trimmed == expected
    assert block_ids == ([1, 2, 3], [4, 5])


_ATTN_SPEC = AttentionSpec(block_size=16, num_kv_heads=1, head_size=2, dtype=torch.float16)
_MAMBA_SPEC = MambaSpec(block_size=16, shapes=((16,), (16,)), dtypes=(torch.uint8, torch.uint8))


@pytest.mark.parametrize(
    "layer_config,expected",
    [
        (FullAttentionManager.layer_config(_ATTN_SPEC), _ATTENTION),
        (SlidingWindowManager.layer_config(_ATTN_SPEC, sliding_window=32), _SWA),
        (MambaManager.layer_config(_MAMBA_SPEC), GroupTransferInfo(16, 0, is_state_group=True, dcp_sharded=False)),
        (MambaManager.layer_config(replace(_MAMBA_SPEC, dcp_sharded=True)), _STATE),
    ],
    ids=["attention", "sliding-window", "replicated-mamba", "sharded-mamba"],
)
def test_build_group_transfer_info(layer_config, expected):
    assert build_group_transfer_info(KVCacheGroup.from_layers({"layer": layer_config})) == expected


@pytest.mark.parametrize(
    "attention,state,flattened,hybrid",
    [
        (True, True, [_ATTN_SPEC, _ATTN_SPEC, _MAMBA_SPEC, _MAMBA_SPEC], True),
        (True, False, [_ATTN_SPEC, _ATTN_SPEC], False),
        (False, True, [_MAMBA_SPEC, _MAMBA_SPEC], False),
    ],
    ids=["hybrid", "attention-only", "mamba-only"],
)
def test_iter_kv_cache_specs_flattens_groups_and_detects_hybrid_cache(attention, state, flattened, hybrid):
    groups = []
    if attention:
        groups.append(
            KVCacheGroup.from_layers(dict.fromkeys(("a", "b"), FullAttentionManager.layer_config(_ATTN_SPEC)))
        )
    if state:
        groups.append(KVCacheGroup.from_layers(dict.fromkeys(("c", "d"), MambaManager.layer_config(_MAMBA_SPEC))))
    config = KVCacheConfig(32, [], groups)
    assert list(iter_kv_cache_specs(config)) == flattened
    assert has_attn_mamba_hybrid_cache(config) is hybrid

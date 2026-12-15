# SPDX-License-Identifier: Apache-2.0
"""Block selection and prompt truncation shared by Mooncake pull and layerwise."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.kv_cache_interface import MambaSpec

from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common import block_selection
from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake_v1.common.block_selection import (
    GroupTransferInfo,
    build_group_transfer_info,
    group_unique_specs,
    has_attn_mamba_hybrid_cache,
    hybrid_prefill_token_count,
    iter_kv_cache_specs,
    state_prefill_token_count,
    swa_transfer_block_ids,
    transfer_block_ids,
    trim_hybrid_remote_block_ids,
    truncate_request_for_hybrid_prefill,
    truncate_request_for_prefill,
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
    with pytest.raises(RuntimeError) as excinfo:
        transfer_block_ids(([20, 21],), prompt_len, group_transfer_info=[_STATE], mamba_cache_mode="align", dcp_size=1)
    assert str(excinfo.value) == (
        f"Invalid aligned Mamba state block metadata: prompt_len={prompt_len}, tokens_per_block=16, "
        f"required_block_count={required_blocks}, available_block_count=2."
    )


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


@pytest.mark.parametrize("tokens,truncated", [(0, 0), (1, 1), (2, 1), (32, 31)])
def test_state_prefill_token_count_boundary(tokens, truncated):
    for count in (state_prefill_token_count, hybrid_prefill_token_count):
        assert count(tokens, need_truncate=False) == tokens
        assert count(tokens, need_truncate=True) == truncated


class FakeRequest:
    def __init__(self, params, tokens, *, embeds=None, num_prompt_tokens=None):
        self.kv_transfer_params = None if params is None else params.copy()
        self.prompt_token_ids = None if embeds is not None or tokens is None else tokens.copy()
        self.prompt_embeds = embeds
        self._all_token_ids = list(tokens or [])
        self.num_prompt_tokens = len(self._all_token_ids) if num_prompt_tokens is None else num_prompt_tokens
        self.max_tokens = 16
        self.block_hashes = ["old-prompt-hash"]
        self.truncate_calls = []

    def truncate_block_hashes(self, hash_block_size, num_hash_lookahead_tokens):
        self.truncate_calls.append((hash_block_size, num_hash_lookahead_tokens))
        self.block_hashes = ["trimmed-hash"]


@pytest.mark.parametrize(
    "embeds,params,options,expected_hash_calls",
    [
        (None, {"do_remote_decode": True}, dict(hash_block_size=128, num_hash_lookahead_tokens=2), [(128, 2)]),
        ([0.1, 0.2, 0.3, 0.4], {}, dict(hash_block_size=64), [(64, 0)]),
    ],
    ids=["token-ids", "embeddings"],
)
def test_truncate_request_for_prefill_truncates_once(embeds, params, options, expected_hash_calls):
    request = FakeRequest(params, [1, 2, 3, 4], embeds=embeds)
    # Rescheduling must preserve the shortened prompt and trim the hash tail only once.
    for _ in range(2):
        truncate_request_for_prefill(request, **options)
        assert request.prompt_token_ids == ([1, 2, 3] if embeds is None else None)
        assert request.prompt_embeds == (None if embeds is None else [0.1, 0.2, 0.3])
        assert request._all_token_ids == [1, 2, 3]
        assert request.num_prompt_tokens == 3
        assert request.max_tokens == 1
        assert request.truncate_calls == expected_hash_calls
        assert request.block_hashes == ["trimmed-hash"]
        assert request.kv_transfer_params == {**params, "_p_side_truncated": True}


def test_truncate_request_for_prefill_falls_back_without_request_hook(monkeypatch):
    request = FakeRequest({}, [1, 2, 3])
    monkeypatch.setattr(request, "truncate_block_hashes", None)
    fallback = Mock()
    monkeypatch.setattr(block_selection, "truncate_block_hashes_fallback", fallback)
    truncate_request_for_prefill(request, hash_block_size=128, num_hash_lookahead_tokens=3)
    fallback.assert_called_once_with(request, 128, 3)
    assert request.num_prompt_tokens == 2


@pytest.mark.parametrize(
    "truncate,options,params,tokens,count",
    [
        (truncate_request_for_prefill, {}, None, [1, 2, 3], 3),
        (truncate_request_for_prefill, {}, {"_p_side_truncated": True}, [1, 2, 3], 3),
        (truncate_request_for_prefill, {}, {}, [1], 1),
        (truncate_request_for_prefill, {}, {}, None, 3),
        (truncate_request_for_hybrid_prefill, dict(need_truncate=False), {}, [1, 2, 3], 3),
        (truncate_request_for_hybrid_prefill, dict(need_truncate=True), {"_p_side_truncated": True}, [1, 2, 3], 3),
    ],
    ids=["no-params", "already-truncated", "single-token", "no-payload", "hybrid-off", "hybrid-already-truncated"],
)
def test_truncation_guards(truncate, options, params, tokens, count):
    request = FakeRequest(params, tokens, num_prompt_tokens=count)
    truncate(request, **options)
    assert request.prompt_token_ids == tokens
    assert request._all_token_ids == list(tokens or [])
    assert request.num_prompt_tokens == count
    assert request.max_tokens == 16
    assert request.block_hashes == ["old-prompt-hash"]
    assert request.kv_transfer_params == params
    if params is not None:
        assert request.kv_transfer_params.get("_p_side_truncated") is params.get("_p_side_truncated")


def test_truncate_request_for_hybrid_prefill_prompt_embeds_path():
    request = FakeRequest({}, [1, 2, 3], embeds=[0.1, 0.2, 0.3])
    truncate_request_for_hybrid_prefill(request, need_truncate=True)
    assert request.prompt_embeds == [0.1, 0.2]
    assert request._all_token_ids == [1, 2]
    assert request.num_prompt_tokens == 2
    assert request.max_tokens == 1
    assert request.kv_transfer_params == {"_p_side_truncated": True}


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
    if not need_truncate:
        assert trimmed is block_ids


_ATTN_SPEC = FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=2, dtype=torch.float16)
_MAMBA_SPEC = MambaSpec(block_size=16, shapes=((16,), (16,)), dtypes=(torch.uint8, torch.uint8))
_HYBRID_SPEC = UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs={"attn": _ATTN_SPEC, "mamba": _MAMBA_SPEC})


@pytest.mark.parametrize(
    "layers,spec,expected",
    [
        (["attn"], _ATTN_SPEC, _ATTENTION),
        (
            ["swa"],
            SlidingWindowSpec(block_size=16, num_kv_heads=1, head_size=2, dtype=torch.float16, sliding_window=32),
            _SWA,
        ),
        (["mamba"], _MAMBA_SPEC, GroupTransferInfo(16, 0, is_state_group=True, dcp_sharded=False)),
        # The first layer determines DCP sharding even when a later layer holds state.
        (["attn", "mamba"], _HYBRID_SPEC, _STATE),
    ],
    ids=["attention", "sliding-window", "replicated-mamba", "uniform-hybrid"],
)
def test_build_group_transfer_info(layers, spec, expected):
    assert build_group_transfer_info(KVCacheGroupSpec(layers, spec), default_block_size=8) == expected


def test_group_unique_specs_deduplicates_uniform_specs():
    sliding = SlidingWindowSpec(block_size=16, num_kv_heads=1, head_size=2, dtype=torch.float16, sliding_window=16)
    uniform = UniformTypeKVCacheSpecs(block_size=16, kv_cache_specs={"a": _ATTN_SPEC, "b": _ATTN_SPEC, "c": sliding})
    assert group_unique_specs(KVCacheGroupSpec(["a", "b", "c"], uniform)) == [_ATTN_SPEC, sliding]


@pytest.mark.parametrize(
    "specs,flattened,hybrid",
    [
        ([_ATTN_SPEC, _HYBRID_SPEC, _MAMBA_SPEC], [_ATTN_SPEC, _ATTN_SPEC, _MAMBA_SPEC, _MAMBA_SPEC], True),
        ([_ATTN_SPEC, _ATTN_SPEC], [_ATTN_SPEC, _ATTN_SPEC], False),
        ([_MAMBA_SPEC], [_MAMBA_SPEC], False),
    ],
    ids=["uniform-hybrid", "attention-only", "mamba-only"],
)
def test_iter_kv_cache_specs_flattens_uniform_and_detects_hybrid_cache(specs, flattened, hybrid):
    config = SimpleNamespace(kv_cache_groups=[KVCacheGroupSpec([], spec) for spec in specs])
    assert list(iter_kv_cache_specs(config)) == flattened
    assert has_attn_mamba_hybrid_cache(config) is hybrid

#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# mypy: ignore-errors
"""UT: dump_kv shards record content_check + write_plan provenance.

Issue #24607: DeepSeek-V4 C128 ``…self_attn.attn`` pools only gain a state
every ``tokens_per_state`` (128) tokens, so a dump early in a request's life
legitimately reads all-zero pages. Consumers must be able to tell that apart
from a pool that was never written.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm_ascend.observability.runtime_guard.dump import (
    KvCacheReader,
    _page_zero_stats,
    _pool_tokens_per_state,
    _slice_blocks,
    request_computed_tokens,
)

# ---- _page_zero_stats ------------------------------------------------------


def test_page_zero_stats_all_zero_pages():
    t = torch.zeros(1, 64, 1, 16, dtype=torch.bfloat16)
    total, nonzero = _page_zero_stats(t)
    assert (total, nonzero) == (64, 0)


def test_page_zero_stats_partial_pages():
    t = torch.zeros(2, 64, 1, 16, dtype=torch.bfloat16)
    t[0, 3] = 1.0  # one non-zero state in block 0
    t[1, 63] = 2.0  # one non-zero state in block 1
    total, nonzero = _page_zero_stats(t)
    assert (total, nonzero) == (128, 2)


def test_page_zero_stats_2d_and_1d_pools():
    t2 = torch.zeros(4, 8)
    t2[1] = 1.0
    assert _page_zero_stats(t2) == (4, 1)
    assert _page_zero_stats(torch.zeros(7)) == (1, 0)
    assert _page_zero_stats(torch.ones(7)) == (1, 1)


def test_page_zero_stats_uint8_pool():
    t = torch.zeros(1, 32, 2, 8, dtype=torch.uint8)
    t[0, 5, 0, 0] = 255
    assert _page_zero_stats(t) == (32, 1)


def test_page_zero_stats_none_when_content_cannot_be_scanned():
    # Both scan attempts fail (content unreadable): the answer is None so the
    # caller records a content_check error. ``(0, 0)`` would be read by
    # offline consumers as "this shard holds no written page".
    class _Unreadable:
        def dim(self):
            raise RuntimeError("content unreadable")

        def reshape(self, *shape):
            raise RuntimeError("content unreadable")

        def __eq__(self, other):
            raise RuntimeError("content unreadable")

    assert _page_zero_stats(_Unreadable()) is None  # type: ignore[arg-type]


# ---- _pool_tokens_per_state ------------------------------------------------


def _spec_runner(groups):
    return SimpleNamespace(kv_cache_config=SimpleNamespace(kv_cache_groups=groups))


class _Spec:
    def __init__(self, *, tokens_per_state=None, block_size=0, num_states=0, layer_specs=None):
        self.tokens_per_state = tokens_per_state
        self.block_size = block_size
        self.num_states = num_states
        self.kv_cache_specs = layer_specs or {}


class _Group:
    def __init__(self, spec, layer_names=()):
        self.kv_cache_spec = spec
        self.layer_names = layer_names


def test_pool_tokens_per_state_explicit_ratio():
    # DeepSeek-V4 C128 …self_attn.attn style spec.
    runner = _spec_runner([_Group(_Spec(tokens_per_state=128, block_size=8192, num_states=64))])
    assert _pool_tokens_per_state(runner, 0) == 128


def test_pool_tokens_per_state_derived_from_block_geometry():
    # Spec without tokens_per_state: block_size tokens / num_states rows.
    runner = _spec_runner([_Group(_Spec(block_size=64, num_states=64))])
    assert _pool_tokens_per_state(runner, 0) == 1


def test_pool_tokens_per_state_layer_override_and_missing():
    layer_spec = _Spec(tokens_per_state=128, block_size=8192, num_states=64)
    base = _Spec(tokens_per_state=4, layer_specs={"a.attn": layer_spec})
    runner = _spec_runner([_Group(base, layer_names=("a.attn",))])
    assert _pool_tokens_per_state(runner, 0, "a.attn") == 128
    # Missing group index / spec stays unknown (never "written").
    assert _pool_tokens_per_state(runner, 7) is None
    empty = SimpleNamespace(kv_cache_config=SimpleNamespace(kv_cache_groups=[]))
    assert _pool_tokens_per_state(empty, 0) is None


def test_pool_tokens_per_state_explicit_nonpositive_is_unknown():
    # Upstream KVCacheSpec.tokens_per_state defaults to -1 for specs whose
    # states do NOT follow block tokens (e.g. MambaSpec). Zero / negative
    # ratios are therefore an explicit "not token-aligned" marker: the plan
    # must stay unknown rather than be mislabelled by the block-geometry
    # derivation (which would claim block_size tokens per state) or reach
    # the state-count division (ZeroDivisionError / negative state counts).
    for bad in ("0", 0, -1, -128):
        runner = _spec_runner([_Group(_Spec(tokens_per_state=bad, block_size=64, num_states=64))])
        assert _pool_tokens_per_state(runner, 0) is None
    # No geometry either -> still unknown, never 0 or negative.
    runner = _spec_runner([_Group(_Spec(tokens_per_state="0"))])
    assert _pool_tokens_per_state(runner, 0) is None
    runner = _spec_runner([_Group(_Spec(tokens_per_state=-5))])
    assert _pool_tokens_per_state(runner, 0) is None
    # Unparsable explicit value -> unknown (never falls back to geometry).
    runner = _spec_runner([_Group(_Spec(tokens_per_state="abc", block_size=64, num_states=64))])
    assert _pool_tokens_per_state(runner, 0) is None


def test_pool_tokens_per_state_fraction_ratio():
    # Fraction(1, N) means N states per token (Whisper-style block pooling):
    # computed_tokens // tokens_per_state has no integral meaning, so the
    # plan is unknown instead of being int()-truncated to 0.
    runner = _spec_runner([_Group(_Spec(tokens_per_state=Fraction(1, 4), block_size=64, num_states=64))])
    assert _pool_tokens_per_state(runner, 0) is None
    # Denominator 1 is an exact integer ratio and is honoured as such.
    runner = _spec_runner([_Group(_Spec(tokens_per_state=Fraction(128, 1), block_size=8192, num_states=64))])
    assert _pool_tokens_per_state(runner, 0) == 128
    # Non-positive Fractions behave exactly like non-positive ints.
    for bad in (Fraction(0, 1), Fraction(-3, 1)):
        runner = _spec_runner([_Group(_Spec(tokens_per_state=bad, block_size=64, num_states=64))])
        assert _pool_tokens_per_state(runner, 0) is None


def test_pool_tokens_per_state_derived_requires_exact_geometry():
    # Geometry fallback (attribute missing) only applies when block_size is
    # an exact multiple of num_states; otherwise the ratio is not integral.
    runner = _spec_runner([_Group(_Spec(block_size=64, num_states=48))])
    assert _pool_tokens_per_state(runner, 0) is None
    runner = _spec_runner([_Group(_Spec(block_size=0, num_states=64))])
    assert _pool_tokens_per_state(runner, 0) is None


# ---- _slice_blocks zero stats -----------------------------------------------


def test_slice_blocks_zero_stats_matches_page_zero_stats():
    t = torch.zeros(8, 64, 1, 16, dtype=torch.bfloat16)
    t[1, 0] = 1.0
    t[1, 63] = 1.0  # block 1: 2 non-zero states
    t[3, 5] = 1.0  # block 3: 1 non-zero state
    t[5, 0] = 1.0  # block 5: not selected, must not be counted

    sliced = _slice_blocks(t, [1, 3], collect_zero_stats=True)
    assert sliced is not None
    payload, used_ids, stats = sliced
    assert used_ids == [1, 3]
    assert stats == (128, 3)
    assert stats == _page_zero_stats(payload)
    assert torch.equal(payload, t[[1, 3]])


def test_slice_blocks_zero_stats_filters_out_of_range_ids():
    t = torch.zeros(8, 64, 1, 16, dtype=torch.bfloat16)
    t[1, 0] = 1.0
    t[2, 0] = 1.0

    sliced = _slice_blocks(t, [1, 2, 99, -1], collect_zero_stats=True)
    assert sliced is not None
    payload, used_ids, stats = sliced
    assert used_ids == [1, 2]
    assert stats == (128, 2)
    assert stats == _page_zero_stats(payload)


def test_slice_blocks_zero_stats_2d_pool():
    # 2-D pool: each selected block is a single page.
    t = torch.zeros(4, 8)
    t[1] = 1.0
    t[3, 0] = 1.0
    sliced = _slice_blocks(t, [0, 1, 3], collect_zero_stats=True)
    assert sliced is not None
    payload, used_ids, stats = sliced
    assert used_ids == [0, 1, 3]
    assert stats == (3, 2)
    assert stats == _page_zero_stats(payload)


def test_slice_blocks_zero_stats_1d_pool_delegates_to_page_zero_stats():
    t = torch.zeros(7)
    sliced = _slice_blocks(t, [0], collect_zero_stats=True)
    assert sliced is not None
    payload, used_ids, stats = sliced
    assert used_ids == [0]
    assert stats == (1, 0)
    assert stats == _page_zero_stats(payload)


def test_slice_blocks_default_return_shape_unchanged():
    # Without the flag the historical 2-tuple contract is preserved.
    t = torch.zeros(8, 64, 1, 16, dtype=torch.bfloat16)
    sliced = _slice_blocks(t, [1, 3])
    assert sliced is not None
    payload, used_ids = sliced
    assert used_ids == [1, 3]
    assert _page_zero_stats(payload) == (128, 0)
    # Empty ids refuse a full-cache copy with or without the flag.
    assert _slice_blocks(t, [], collect_zero_stats=True) is None
    assert _slice_blocks(t, []) is None


def test_slice_blocks_zero_stats_falls_back_to_full_scan_when_block_stats_fail():
    # Defensive contract: if the per-block hot-path stats raise, the drain
    # must still report correct zero stats via the full-page fallback while
    # the copied payload itself stays unaffected.
    t = torch.zeros(8, 64, 1, 16, dtype=torch.bfloat16)
    t[1, 0] = 1.0
    t[3, 5] = 1.0

    with patch(
        "vllm_ascend.observability.runtime_guard.dump._block_zero_stats",
        side_effect=RuntimeError("block stats unavailable"),
    ):
        sliced = _slice_blocks(t, [1, 3], collect_zero_stats=True)
    assert sliced is not None
    payload, used_ids, stats = sliced
    assert used_ids == [1, 3]
    assert stats == (128, 2)
    assert stats == _page_zero_stats(payload)
    assert torch.equal(payload, t[[1, 3]])


def test_slice_blocks_zero_stats_none_when_every_scan_fails():
    # Defensive contract: when the per-block stats and the full-page fallback
    # both fail, the third element is None — never ``(0, 0)``, which would
    # claim "nothing written" about a payload copied regardless. The fallback
    # is patched with its documented failure mode (None), not an exception.
    t = torch.zeros(8, 64, 1, 16, dtype=torch.bfloat16)
    t[1, 0] = 1.0
    t[3, 5] = 1.0

    with (
        patch(
            "vllm_ascend.observability.runtime_guard.dump._block_zero_stats",
            side_effect=RuntimeError("block stats unavailable"),
        ),
        patch(
            "vllm_ascend.observability.runtime_guard.dump._page_zero_stats",
            return_value=None,
        ),
    ):
        sliced = _slice_blocks(t, [1, 3], collect_zero_stats=True)
    assert sliced is not None
    payload, used_ids, stats = sliced
    assert used_ids == [1, 3]
    assert stats is None
    assert torch.equal(payload, t[[1, 3]])


# ---- iter_request_snapshots payload fields ---------------------------------


def _fake_runner():
    runner = MagicMock()
    for attr in ("dp_rank", "tp_rank", "pp_rank", "pcp_rank", "dcp_rank"):
        setattr(runner, attr, 0)
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=[])
    return runner


def _pool_tensor(nonzero_states: int) -> torch.Tensor:
    t = torch.zeros(8, 64, 1, 16, dtype=torch.bfloat16)
    for i in range(nonzero_states):
        t[1, i] = 1.0  # block 1 is the one the dump slices
    return t


def _write_plan_shard(tensor: torch.Tensor, computed_tokens: int | None) -> dict:
    """Payload of the single C128 shard sliced from block 1 of ``tensor``."""
    reader = KvCacheReader(_fake_runner())
    yielded = [
        ("static_forward_context", "model.layers.11.self_attn.attn", tensor, 1, [1], False),
    ]
    with (
        patch.object(KvCacheReader, "_request_tensors", return_value=iter(yielded)),
        patch(
            "vllm_ascend.observability.runtime_guard.dump._pool_tokens_per_state",
            return_value=128,
        ),
    ):
        return list(
            reader.iter_request_snapshots(
                req_id="cmpl-x",
                manager_block_ids_by_group=[[1]],
                out_dir=Path("/tmp/ut-dump-write-plan"),
                computed_tokens_at_dump=computed_tokens,
            )
        )[0].payload


@pytest.mark.parametrize(
    "computed_tokens,expected_states",
    [
        (70, 0),  # #24607 case: <128 tokens → no complete state yet
        (128, 1),
        (700, 5),
    ],
)
def test_iter_request_snapshots_records_write_plan(computed_tokens, expected_states):
    reader = KvCacheReader(_fake_runner())
    tensor = _pool_tensor(nonzero_states=max(expected_states, 1))
    rows = [[1]]
    yielded = [
        ("static_forward_context", "model.layers.11.self_attn.attn", tensor, 1, [1], False),
    ]
    with (
        patch.object(KvCacheReader, "_request_tensors", return_value=iter(yielded)),
        patch(
            "vllm_ascend.observability.runtime_guard.dump._pool_tokens_per_state",
            return_value=128,
        ),
    ):
        snaps = list(
            reader.iter_request_snapshots(
                req_id="cmpl-x",
                manager_block_ids_by_group=rows,
                out_dir=Path("/tmp/ut-dump-write-plan"),
                computed_tokens_at_dump=computed_tokens,
            )
        )
    assert len(snaps) == 1
    payload = snaps[0].payload
    assert payload["write_plan"]["tokens_per_state"] == 128
    assert payload["write_plan"]["computed_tokens_at_dump"] == computed_tokens
    assert payload["write_plan"]["expected_written_states"] == expected_states
    assert payload["write_plan"]["states_dumped"] == 64
    assert payload["content_check"]["pages_total"] == 64
    assert payload["content_check"]["pages_nonzero"] == max(expected_states, 1)


def test_iter_request_snapshots_write_plan_unknown_without_computed_tokens():
    reader = KvCacheReader(_fake_runner())
    tensor = _pool_tensor(nonzero_states=1)
    yielded = [
        ("static_forward_context", "model.layers.11.self_attn.attn", tensor, 1, [1], False),
    ]
    with (
        patch.object(KvCacheReader, "_request_tensors", return_value=iter(yielded)),
        patch(
            "vllm_ascend.observability.runtime_guard.dump._pool_tokens_per_state",
            return_value=128,
        ),
    ):
        snaps = list(
            reader.iter_request_snapshots(
                req_id="cmpl-x",
                manager_block_ids_by_group=[[1]],
                out_dir=Path("/tmp/ut-dump-write-plan"),
            )
        )
    plan = snaps[0].payload["write_plan"]
    assert plan["computed_tokens_at_dump"] is None
    assert plan["expected_written_states"] is None
    # Content check is still recorded so consumers can fall back to it.
    assert snaps[0].payload["content_check"]["pages_nonzero"] == 1


def test_iter_request_snapshots_all_zero_pool_is_consistent_when_no_state_expected():
    # End-to-end #24607: 70 computed tokens on a 128-token pool → no complete
    # state yet, and the dumped pages are all zero. The documented consumer
    # comparison classifies this as consistent, not as a lost write.
    payload = _write_plan_shard(_pool_tensor(nonzero_states=0), 70)
    plan = payload["write_plan"]
    check = payload["content_check"]
    assert plan["expected_written_states"] == 0
    assert plan["states_dumped"] == 64
    assert check == {"pages_total": 64, "pages_nonzero": 0}
    assert check["pages_nonzero"] >= min(plan["expected_written_states"], plan["states_dumped"])


def test_iter_request_snapshots_zero_page_inside_expected_prefix_is_flagged():
    # 256 computed tokens → 2 states expected, but state 0 is a zero page
    # inside the expected prefix (only state 1 was written). The documented
    # comparison must flag it — that anomaly is what the metadata exists for.
    tensor = _pool_tensor(nonzero_states=0)
    tensor[1, 1] = 1.0
    payload = _write_plan_shard(tensor, 256)
    plan = payload["write_plan"]
    check = payload["content_check"]
    assert plan["expected_written_states"] == 2
    assert check["pages_nonzero"] == 1
    assert check["pages_nonzero"] < min(plan["expected_written_states"], plan["states_dumped"])


def test_iter_request_snapshots_records_scan_failure_instead_of_zero_counts():
    # The shard is still produced when the zero scan fails, but the failure is
    # recorded as such and states_dumped (shape-derived) stays truthful — a
    # saved shard must never be described as holding zero written pages.
    tensor = _pool_tensor(nonzero_states=1)
    yielded = [
        ("static_forward_context", "model.layers.11.self_attn.attn", tensor, 1, [1], False),
    ]
    with (
        patch.object(KvCacheReader, "_request_tensors", return_value=iter(yielded)),
        patch(
            "vllm_ascend.observability.runtime_guard.dump._pool_tokens_per_state",
            return_value=128,
        ),
        patch(
            "vllm_ascend.observability.runtime_guard.dump._block_zero_stats",
            side_effect=RuntimeError("block stats unavailable"),
        ),
        patch(
            "vllm_ascend.observability.runtime_guard.dump._page_zero_stats",
            return_value=None,
        ),
    ):
        snaps = list(
            KvCacheReader(_fake_runner()).iter_request_snapshots(
                req_id="cmpl-x",
                manager_block_ids_by_group=[[1]],
                out_dir=Path("/tmp/ut-dump-write-plan"),
                computed_tokens_at_dump=128,
            )
        )
    assert len(snaps) == 1
    payload = snaps[0].payload
    assert torch.equal(payload["tensor"], tensor[[1]])
    assert payload["content_check"] == {"pages_total": None, "pages_nonzero": None, "error": "zero_scan_failed"}
    assert payload["write_plan"] == {
        "tokens_per_state": 128,
        "computed_tokens_at_dump": 128,
        "expected_written_states": 1,
        "states_dumped": 64,
    }


# ---- request_computed_tokens -----------------------------------------------


def _fake_req_states_runner(index: dict[str, int] | None, computed: torch.Tensor | None) -> SimpleNamespace:
    req_states = SimpleNamespace(
        req_id_to_index=index if index is not None else "not-a-dict",
        num_computed_tokens_cpu=computed,
    )
    return SimpleNamespace(req_states=req_states)


def test_request_computed_tokens_reads_boundary_progress():
    # Slot 2 holds the request: 128 tokens whose KV is written at boundary.
    runner = _fake_req_states_runner({"cmpl-x": 2}, torch.tensor([0, 5, 128]))
    assert request_computed_tokens(runner, "cmpl-x") == 128
    # Defensive clamp: a negative slot value must never leak into write_plan.
    runner = _fake_req_states_runner({"cmpl-x": 0}, torch.tensor([-3, 5]))
    assert request_computed_tokens(runner, "cmpl-x") == 0


def test_request_computed_tokens_unknown_without_layout():
    # Slot already freed (id unknown) → unknown, never 0.
    runner = _fake_req_states_runner({}, torch.tensor([1]))
    assert request_computed_tokens(runner, "cmpl-gone") is None
    # Mapping not a dict (layout drift / hot reload) → unknown.
    runner = _fake_req_states_runner(None, torch.tensor([1]))
    assert request_computed_tokens(runner, "cmpl-x") is None
    # Persistent tensor missing → unknown.
    runner = SimpleNamespace(req_states=SimpleNamespace(req_id_to_index={"cmpl-x": 0}))
    assert request_computed_tokens(runner, "cmpl-x") is None
    # No req_states at all → unknown.
    assert request_computed_tokens(SimpleNamespace(), "cmpl-x") is None

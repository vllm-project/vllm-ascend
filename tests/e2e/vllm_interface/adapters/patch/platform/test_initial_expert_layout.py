# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Thin adapter re-pinning the EPLB initial-expert-layout sentinel to the real
upstream contract in the vLLM interface channel.

The test bodies stay in ``tests/ut/patch/platform/test_initial_expert_layout.py``
and are reused here verbatim, so the interface channel exercises the same
behavior against the vLLM revision installed by the upstream Ascend NPU job.
``pytest.importorskip`` is the skew guard: if the skewed vllm@main breaks the
platform imports behind the original module, this adapter skips gracefully
instead of erroring at collection time.
"""

import pytest

pytestmark = pytest.mark.cpu_test

_orig = pytest.importorskip("tests.ut.patch.platform.test_initial_expert_layout")

test_initial_replicas_are_spread_across_ep_ranks = _orig.test_initial_replicas_are_spread_across_ep_ranks
test_initial_layout_handles_single_rank_and_zero_redundancy = (
    _orig.test_initial_layout_handles_single_rank_and_zero_redundancy
)
test_routed_weight_mapping_uses_distributed_initial_layout = (
    _orig.test_routed_weight_mapping_uses_distributed_initial_layout
)
test_weight_mapping_ep_size_is_scoped_to_the_call = _orig.test_weight_mapping_ep_size_is_scoped_to_the_call

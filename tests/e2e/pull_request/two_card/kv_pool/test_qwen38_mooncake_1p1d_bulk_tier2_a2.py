# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A2 Qwen3.8-27B W8A8 1P1D mooncake KV-pool case (bulk, tier-2 DRAM).

Two A2 cards run one prefill and one decode instance (TP1 each) with the pool
on the mooncake store; the same pair is also run with the pool off for the A/B
comparison. Local prefix caches on both P and D are cleared before every
measured request, so a hit can only come from the pool. See
``kv_pool_1p1d_helpers.py`` for the full description.
"""

import pytest

from tests.e2e.conftest import wait_until_npu_memory_free
from tests.e2e.pull_request.two_card.kv_pool.kv_pool_1p1d_helpers import POOL_MODEL, run_pd


@pytest.mark.e2e_model(POOL_MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="kvpp,prefix_caching,chunked_prefill",
    parallel="TP",
    deploy="pd_disaggregation",
    hardware="A2",
    quantization="W8A8",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free()
def test_qwen38_mooncake_1p1d_bulk_tier2_a2() -> None:
    run_pd(use_layerwise=False)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A2 Qwen3.8-27B W8A8 1P1D mooncake KV-pool case (layerwise, tier-3 SSD).

Same two-card 1P1D topology as the bulk tier-2 case, plus the store-side
layerwise connector and the mooncake SSD offload tier on a per-run directory.
The sequence cold-writes the shared prefix (R1), overflows the DRAM tier with
pressure prefixes, asserts bucket files landed on the SSD medium, then reads
the prefix back in R2/R3 (hits can only come from the pool after the local
caches are cleared) and asserts R4 isolation. See ``kv_pool_1p1d_helpers.py``
for the full description.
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
def test_qwen38_mooncake_1p1d_layerwise_tier3_a2() -> None:
    run_pd(use_layerwise=True)

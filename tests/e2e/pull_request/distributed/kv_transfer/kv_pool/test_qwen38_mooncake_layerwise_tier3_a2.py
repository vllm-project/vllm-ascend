# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A2 mooncake KV-pool A/B case (layerwise tier-3 DRAM+SSD) for the hybrid-GDN
Qwen3.8-27B W8A8 model.

The scenario runs on the shared a2-1 pool, where the NUMA cpuset binding keeps
the A/B ratios stable. Each mooncake scenario lives in its own driver file so
CI schedules, times and watchdogs it on its own. The full scenario matrix and
measurement criteria are documented in ``kv_pool_helpers.py``.
"""

from unittest.mock import patch

import pytest

from tests.e2e.pull_request.distributed.kv_transfer.kv_pool.kv_pool_helpers import MODEL, run


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="kvpp,chunked_prefill,prefix_caching",
    parallel="TP",
    deploy="pd_mix",
    hardware="A2",
    quantization="W8A8",
    graph_mode="piecewise",
)
@patch.dict("os.environ", {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
def test_qwen38_mooncake_layerwise_tier3_a2() -> None:
    run("mooncake", use_layerwise=True)

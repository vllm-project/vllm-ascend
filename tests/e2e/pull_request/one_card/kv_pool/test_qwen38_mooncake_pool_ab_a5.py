# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""A5 single-card mooncake KV-pool A/B watch for Qwen3.8-27B W8A8.

Reuses the A2 single-card driver, but selects the in-board full-mesh path
that the single-node 950 pod exposes (``link_priority=PEER2PEER``). The case
runs TP1 on the a5-4 runner and only claims one die.
"""

import os
from unittest.mock import patch

import pytest

from tests.e2e.pull_request.one_card.kv_pool.kv_pool_helpers import MODEL, run

pytestmark = pytest.mark.skipif(
    MODEL.startswith("/") and not os.path.exists(MODEL),
    reason=f"Qwen3.8 weights not found at {MODEL}",
)


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="kvpp,chunked_prefill,prefix_caching",
    parallel="TP",
    deploy="pd_mix",
    hardware="A5",
    quantization="W8A8",
    graph_mode="full_and_piecewise",
)
@pytest.mark.parametrize(
    ("backend", "use_layerwise"),
    [
        ("mooncake", False),
    ],
    ids=["mooncake_bulk_tier2"],
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "ASCEND_LOCAL_COMM_RES": '{"version":"1.3"}',
        # The single-node 950 pod has no usable out-of-frame CLOS plane, so
        # select the in-board full-mesh path for the Mooncake store.
        "ASCEND_GLOBAL_RESOURCE_CONFIG": '{"comm_resource_config.link_priority":"PEER2PEER"}',
    },
)
def test_qwen38_mooncake_pool_ab_a5(backend: str, use_layerwise: bool) -> None:
    run(backend, use_layerwise)

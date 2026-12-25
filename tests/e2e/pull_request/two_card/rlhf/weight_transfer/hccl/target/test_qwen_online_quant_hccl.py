# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""BF16 HCCL updates into a Qwen3.5 MXFP8 rollout model."""

from dataclasses import replace

import pytest

from tests.e2e.common.rlhf.common import post_control
from tests.e2e.common.rlhf.weight_transfer.case import QWEN35_CASE
from tests.e2e.common.rlhf.weight_transfer.hccl import run_hccl_weight_transfer_transaction
from vllm_ascend.utils import is_950


@pytest.mark.skipif(not is_950(), reason="Online MXFP8 requires Ascend 950")
@pytest.mark.parametrize("reload_mode", ["direct", "layerwise"])
def test_qwen_hccl_online_mxfp8(reload_mode: str):
    # Both cold references and the live worker receive BF16 from the same source.
    case = replace(
        QWEN35_CASE,
        id="qwen3.5-35b-a3b-online-mxfp8",
        extra_server_args=(
            *QWEN35_CASE.extra_server_args,
            "--quantization",
            "mxfp8",
            "--no-enable-prefix-caching",
            "--worker-extension-cls",
            "tests.e2e.common.rlhf.weight_transfer.reference_check.WeightUpdateTestWorkerExtension",
        ),
    )
    snapshots = []

    def check_weights(server):
        response = post_control(server, "collective_rpc", json={"method": "snapshot_online_mxfp8"})
        (snapshot,) = response.json()["results"]
        assert snapshot["direct"] == (reload_mode == "direct")
        addresses = snapshot["addresses"]
        for name in ("weight", "w13_weight", "w2_weight"):
            assert any(key.endswith(f".{name}") for key in addresses), f"No online MXFP8 {name}"
        if snapshots:
            assert addresses == snapshots[0], "MXFP8 weight or scale storage changed on reload"
        snapshots.append(addresses)

    run_hccl_weight_transfer_transaction(
        case, packed=False, reload_mode=reload_mode, distinct_updates=True, check_weights=check_weights
    )
    assert len(snapshots) == 4  # dummy, A, B, A

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""BF16 HCCL updates into a Qwen3.5 MXFP8 rollout model."""

from dataclasses import replace

import pytest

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
        ),
    )
    run_hccl_weight_transfer_transaction(
        case,
        packed=False,
        reload_mode=reload_mode,
        distinct_updates=True,
        snapshot_method="snapshot_online_mxfp8",
    )

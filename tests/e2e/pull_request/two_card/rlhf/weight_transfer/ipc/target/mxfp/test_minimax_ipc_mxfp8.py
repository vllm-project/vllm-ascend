# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""MiniMax M3 MXFP8 weight updates over TP2 NPU IPC."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import MINIMAX_M3_W8A8_MXFP_CASE
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from vllm_ascend.utils import is_950


@pytest.mark.skipif(not is_950(), reason="MXFP weight transfer requires Ascend 950")
@pytest.mark.e2e_model(MINIMAX_M3_W8A8_MXFP_CASE.model)
def test_minimax_m3_ipc_mxfp8_unpacked_direct():
    # A second, distinct payload detects stale projections after sleep and reload.
    run_npu_ipc_weight_transfer_transaction(
        MINIMAX_M3_W8A8_MXFP_CASE, packed=False, reload_mode="direct", distinct_updates=True
    )

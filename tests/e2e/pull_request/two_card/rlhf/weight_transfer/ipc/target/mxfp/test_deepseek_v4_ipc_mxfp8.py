# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek-V4-Flash MXFP8 direct reload over unpacked TP2 NPU IPC."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V4_W8A8_MXFP_CASE
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from vllm_ascend.utils import is_950


@pytest.mark.skipif(not is_950(), reason="MXFP weight transfer requires Ascend 950")
@pytest.mark.e2e_model(DEEPSEEK_V4_W8A8_MXFP_CASE.model)
def test_deepseek_v4_npu_ipc_mxfp8_direct_reload():
    run_npu_ipc_weight_transfer_transaction(
        DEEPSEEK_V4_W8A8_MXFP_CASE,
        packed=False,
        reload_mode="direct",
        distinct_updates=True,
        check_graph_reuse=True,
    )

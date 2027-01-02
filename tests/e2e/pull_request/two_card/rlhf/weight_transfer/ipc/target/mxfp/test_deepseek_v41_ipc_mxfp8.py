# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek-V4.1 W8A8 MXFP8 target weight transfer over NPU IPC."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    WeightUpdateModelCase,
    pytest_deepseek_v41_mxfp8_direct_cases,
)
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from vllm_ascend.utils import is_950


@pytest.mark.skipif(not is_950(), reason="MXFP8 weight transfer requires Ascend 950")
@pytest.mark.parametrize(("case", "packed", "reload_mode"), pytest_deepseek_v41_mxfp8_direct_cases("npu_ipc"))
def test_npu_ipc_deepseek_v41_mxfp8_weight_transfer(case: WeightUpdateModelCase, packed: bool, reload_mode: str):
    # The A5 mixed-quant attention kernel used by V4.1 requires all 64 query
    # heads on a rank, so the reduced DeepSeek transaction runs at TP1.
    run_npu_ipc_weight_transfer_transaction(
        case, packed, reload_mode=reload_mode, distinct_updates=True, tensor_parallel_size=1
    )

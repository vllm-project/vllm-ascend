# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen MXFP4 target weight transfer over NPU IPC."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    QWEN35_W4A8_MXFP_CASE,
    WeightUpdateModelCase,
    pytest_qwen_mxfp_reload_cases,
)
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from vllm_ascend.utils import is_950


@pytest.mark.skipif(not is_950(), reason="MXFP weight transfer requires Ascend 950")
@pytest.mark.parametrize(
    ("case", "packed", "reload_mode"), pytest_qwen_mxfp_reload_cases("npu_ipc", model_cases=(QWEN35_W4A8_MXFP_CASE,))
)
def test_npu_ipc_quant_weight_transfer(case: WeightUpdateModelCase, packed: bool, reload_mode: str):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode=reload_mode, distinct_updates=True)

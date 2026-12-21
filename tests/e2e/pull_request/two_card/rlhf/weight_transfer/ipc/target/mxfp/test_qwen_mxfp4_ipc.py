# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Qwen3.5 W4A8 MXFP4 direct reload over NPU IPC."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import QWEN35_W4A8_MXFP_CASE, WeightUpdateModelCase, pytest_model_cases
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from vllm_ascend.utils import is_950


@pytest.mark.skipif(not is_950(), reason="MXFP4 weight transfer requires Ascend 950")
@pytest.mark.parametrize(("case", "packed"), pytest_model_cases("npu_ipc", model_cases=(QWEN35_W4A8_MXFP_CASE,)))
def test_qwen35_mxfp4_ipc_direct_reload(case: WeightUpdateModelCase, packed: bool):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode="direct", distinct_updates=True)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek-V4 vision IPC coverage using the shared TP2 transaction."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    DEEPSEEK_V4_VISION_CASE,
    WeightUpdateModelCase,
    pytest_model_cases,
)
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import (
    run_npu_ipc_weight_transfer_transaction,
)


@pytest.mark.parametrize(
    ("case", "packed", "reload_mode"),
    pytest_model_cases(
        backend="npu_ipc",
        model_cases=(DEEPSEEK_V4_VISION_CASE,),
        packed_modes=(False, True),
        reload_modes=(None,),
    ),
)
def test_npu_ipc_weight_transfer_transaction(case: WeightUpdateModelCase, packed: bool, reload_mode: str | None):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode=reload_mode)

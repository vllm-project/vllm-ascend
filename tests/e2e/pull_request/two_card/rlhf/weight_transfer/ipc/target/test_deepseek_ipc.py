# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek-V4.1 Engram host-offload over unpacked NPU IPC, timed independently.

The scope is documented above ``DEEPSEEK_V41_CASE``: this lane covers
sleep/restore and the non-Engram updates, not an Engram value update.
"""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    DEEPSEEK_V41_CASE,
    WeightUpdateModelCase,
    pytest_model_cases,
)
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import (
    run_npu_ipc_weight_transfer_transaction,
)


@pytest.mark.parametrize(("case", "packed", "reload_mode"), pytest_model_cases(DEEPSEEK_V41_CASE))
def test_npu_ipc_weight_transfer_transaction(case: WeightUpdateModelCase, packed: bool, reload_mode: str | None):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode=reload_mode)

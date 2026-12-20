# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek-V4.1 Engram host-offload updates over unpacked NPU IPC."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    DEEPSEEK_V41_CASE,
    WeightUpdateModelCase,
    pytest_model_cases,
)
from tests.e2e.common.rlhf.weight_transfer.target import run_weight_transfer_transaction


# Auto reload can choose direct even when the Engram table is CPU-offloaded.
@pytest.mark.parametrize(
    ("case", "backend", "packed", "reload_mode"),
    pytest_model_cases(DEEPSEEK_V41_CASE, reload_modes=("direct", "layerwise")),
)
def test_npu_ipc_weight_transfer_transaction(
    case: WeightUpdateModelCase, backend: str, packed: bool, reload_mode: str | None
):
    run_weight_transfer_transaction(case, backend, packed, reload_mode)

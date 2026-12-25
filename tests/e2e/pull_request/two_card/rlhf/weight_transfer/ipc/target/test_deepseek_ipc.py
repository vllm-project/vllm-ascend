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
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import (
    run_npu_ipc_weight_transfer_transaction,
)


# Auto reload can choose direct even when the Engram table is CPU-offloaded.
@pytest.mark.parametrize(
    ("case", "packed", "reload_mode", "update_sequence"),
    pytest_model_cases(
        backend="npu_ipc",
        model_cases=(DEEPSEEK_V41_CASE,),
        packed_modes=(False,),
        reload_modes=("direct", "layerwise"),
        update_sequence=(0, 0),
    ),
)
def test_npu_ipc_weight_transfer_transaction(
    case: WeightUpdateModelCase, packed: bool, reload_mode: str, update_sequence: tuple[int, ...]
):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode=reload_mode, update_sequence=update_sequence)

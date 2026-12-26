# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4-Flash BF16 direct reload over TP2 NPU IPC on Ascend 950."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V4_CASE, WeightUpdateModelCase, pytest_model_cases
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction


@pytest.mark.parametrize(
    ("case", "packed", "reload_mode", "update_sequence"),
    pytest_model_cases(
        backend="npu_ipc",
        model_cases=(DEEPSEEK_V4_CASE,),
        packed_modes=(False,),
        reload_modes=("direct",),
        update_sequence=(0, 1),
    ),
)
def test_deepseek_v4_npu_ipc_direct_reload(
    case: WeightUpdateModelCase, packed: bool, reload_mode: str, update_sequence: tuple[int, ...]
):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode=reload_mode, update_sequence=update_sequence)

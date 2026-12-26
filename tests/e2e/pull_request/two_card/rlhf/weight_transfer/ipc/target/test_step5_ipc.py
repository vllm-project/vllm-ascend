# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 VL unpacked IPC using the sleep/reload/startup-load oracle from #16959."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import STEP5_CASE, WeightUpdateModelCase, pytest_model_cases
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction


@pytest.mark.parametrize(
    ("case", "packed", "reload_mode", "update_sequence"),
    pytest_model_cases(
        backend="npu_ipc",
        model_cases=(STEP5_CASE,),
        packed_modes=(False,),
        reload_modes=("layerwise",),
        update_sequence=(0, 0),
    ),
)
def test_step5_vl_ipc_unpacked(
    case: WeightUpdateModelCase, packed: bool, reload_mode: str, update_sequence: tuple[int, ...]
):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode=reload_mode, update_sequence=update_sequence)

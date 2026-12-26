# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 and K3.1 TP2 unpacked IPC: startup loading versus two live weight updates."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    KIMI_K3_CASE,
    KIMI_K31_CASE,
    WeightUpdateModelCase,
    pytest_model_cases,
)
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction


@pytest.mark.parametrize(
    ("case", "packed", "reload_mode", "update_sequence"),
    pytest_model_cases(
        backend="npu_ipc",
        model_cases=(KIMI_K3_CASE, KIMI_K31_CASE),
        packed_modes=(False,),
        reload_modes=("layerwise",),
        update_sequence=(0, 1),
    ),
)
def test_npu_ipc_weight_transfer_transaction(
    case: WeightUpdateModelCase, packed: bool, reload_mode: str, update_sequence: tuple[int, ...]
):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode=reload_mode, update_sequence=update_sequence)

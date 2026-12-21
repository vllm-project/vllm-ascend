# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 TP2 unpacked IPC: startup loading versus two live weight updates."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import KIMI_K3_CASE, WeightUpdateModelCase, pytest_model_cases
from tests.e2e.common.rlhf.weight_transfer.target import run_weight_transfer_transaction


@pytest.mark.parametrize(
    ("case", "backend", "packed", "reload_mode"),
    pytest_model_cases(KIMI_K3_CASE, reload_modes=("layerwise",)),
)
def test_npu_ipc_weight_transfer_transaction(case: WeightUpdateModelCase, backend: str, packed: bool, reload_mode: str):
    run_weight_transfer_transaction(case, backend, packed, reload_mode, distinct_updates=True)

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


@pytest.mark.parametrize(("case", "packed"), pytest_model_cases("npu_ipc", model_cases=(KIMI_K3_CASE,)))
def test_npu_ipc_weight_transfer_transaction(case: WeightUpdateModelCase, packed: bool):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode="layerwise", distinct_updates=True)


@pytest.mark.parametrize(("case", "packed"), pytest_model_cases("npu_ipc", model_cases=(KIMI_K31_CASE,)))
def test_kimi_k31_layerwise_ipc(case: WeightUpdateModelCase, packed: bool):
    run_npu_ipc_weight_transfer_transaction(case, packed, reload_mode="layerwise", distinct_updates=True)

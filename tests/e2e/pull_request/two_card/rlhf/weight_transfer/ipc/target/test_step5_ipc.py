# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 VL unpacked IPC using the sleep/reload/startup-load oracle from #16959."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import STEP5_CASE, WeightUpdateModelCase, pytest_model_cases
from tests.e2e.common.rlhf.weight_transfer.target import run_weight_transfer_transaction


@pytest.mark.parametrize(
    ("case", "backend", "packed", "reload_mode"), pytest_model_cases(STEP5_CASE, reload_modes=("layerwise",))
)
def test_step5_vl_ipc_unpacked(case: WeightUpdateModelCase, backend: str, packed: bool, reload_mode: str | None):
    run_weight_transfer_transaction(case, backend, packed, reload_mode)

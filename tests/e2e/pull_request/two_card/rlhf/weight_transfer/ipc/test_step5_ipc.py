# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 VL unpacked IPC using the sleep/reload/startup-load oracle from #16959."""

from dataclasses import replace

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import STEP5_VL_CASE, WeightUpdateModelCase, pytest_model_cases
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from tests.e2e.common.rlhf.weight_transfer.weight_source import prepare_step5_assets


@pytest.fixture
def local_case(case, tmp_path) -> WeightUpdateModelCase:
    prepare_step5_assets(tmp_path, case)
    return replace(case, model=str(tmp_path))


@pytest.mark.parametrize(("case", "packed"), pytest_model_cases("npu_ipc", model_cases=(STEP5_VL_CASE,)))
def test_step5_vl_ipc_unpacked(local_case: WeightUpdateModelCase, packed: bool):
    run_npu_ipc_weight_transfer_transaction(local_case, packed, reload_mode="layerwise")

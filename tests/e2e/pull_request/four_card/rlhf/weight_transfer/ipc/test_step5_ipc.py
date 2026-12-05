# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 text/VL reloads using the shared IPC transaction with native TP4 geometry."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from tests.e2e.common.rlhf.weight_transfer.step5 import step5_case_from_request


@pytest.mark.parametrize("multimodal", [pytest.param(False, id="text"), pytest.param(True, id="vl")])
def test_step5_ipc_update_matches_reference(request, multimodal):
    step5_case = step5_case_from_request(request, multimodal=multimodal)
    run_npu_ipc_weight_transfer_transaction(step5_case, packed=False, reload_mode="layerwise")

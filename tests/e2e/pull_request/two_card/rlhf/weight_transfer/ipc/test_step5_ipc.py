# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 VL unpacked IPC using the sleep/reload/startup-load oracle from #16959."""

from tests.e2e.common.rlhf.weight_transfer.case import step5_vl_case
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction


def test_step5_vl_ipc_unpacked(tmp_path):
    run_npu_ipc_weight_transfer_transaction(step5_vl_case(tmp_path), packed=False, reload_mode="layerwise")

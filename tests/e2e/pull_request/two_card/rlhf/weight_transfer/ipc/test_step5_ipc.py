# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step5 VL unpacked IPC using the sleep/reload/startup-load oracle from #16959."""

from dataclasses import replace

from tests.e2e.common.rlhf.weight_transfer.case import STEP5_VL_CASE
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from tests.e2e.common.rlhf.weight_transfer.weight_source import write_step5_checkpoint


def test_step5_vl_ipc_unpacked(tmp_path):
    write_step5_checkpoint(tmp_path, STEP5_VL_CASE.model)
    case = replace(STEP5_VL_CASE, model=str(tmp_path), id=f"{STEP5_VL_CASE.id}:{tmp_path}")
    run_npu_ipc_weight_transfer_transaction(case, packed=False, reload_mode="layerwise")

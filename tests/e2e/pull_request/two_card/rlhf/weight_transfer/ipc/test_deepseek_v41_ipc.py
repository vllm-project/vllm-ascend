# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 direct reload over unpacked NPU IPC, TP2 with sleep/wake."""

from tests.e2e.common.rlhf.weight_transfer.deepseek_v41 import direct_case, require_model_dir
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction


def test_deepseek_v41_unpacked_ipc_direct_reload(monkeypatch):
    case = direct_case(monkeypatch)
    require_model_dir(case)
    run_npu_ipc_weight_transfer_transaction(case, packed=False, reload_mode="direct")

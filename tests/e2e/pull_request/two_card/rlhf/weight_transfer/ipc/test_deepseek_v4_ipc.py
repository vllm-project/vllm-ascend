# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V4_CASE
from tests.e2e.common.rlhf.weight_transfer.deepseek_v4 import direct_case
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction


@pytest.mark.e2e_model(DEEPSEEK_V4_CASE.model)
def test_deepseek_v4_unpacked_ipc_direct_reload(monkeypatch):
    case = direct_case(monkeypatch)
    run_npu_ipc_weight_transfer_transaction(case, packed=False, reload_mode="direct")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V4_CASE, deepseek_v4_direct_case
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction


@pytest.mark.e2e_model(DEEPSEEK_V4_CASE.model)
@pytest.mark.parametrize("packed", [False, True], ids=["unpacked", "packed"])
def test_deepseek_v4_npu_ipc_direct_reload(packed):
    run_npu_ipc_weight_transfer_transaction(
        deepseek_v4_direct_case(), packed, reload_mode="direct", alternate_checkpoints=True, check_packed=packed
    )

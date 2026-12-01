# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicitly invoked matrix; preserves the shared packed CI skip policy."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.hccl import run_hccl_weight_transfer_transaction
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from tests.e2e.common.rlhf.weight_transfer.step5 import step5_case_from_request


@pytest.mark.parametrize(
    ("backend", "packed", "multimodal"),
    [
        pytest.param("ipc", True, False, id="ipc-packed-text"),
        pytest.param("ipc", True, True, id="ipc-packed-vl"),
        pytest.param("hccl", False, False, id="hccl-unpacked-text"),
        pytest.param("hccl", True, False, id="hccl-packed-text"),
    ],
)
def test_step5_transfer_matrix(request, backend, packed, multimodal):
    case = step5_case_from_request(request, multimodal=multimodal)
    runner = run_npu_ipc_weight_transfer_transaction if backend == "ipc" else run_hccl_weight_transfer_transaction
    runner(case, packed, reload_mode="layerwise")

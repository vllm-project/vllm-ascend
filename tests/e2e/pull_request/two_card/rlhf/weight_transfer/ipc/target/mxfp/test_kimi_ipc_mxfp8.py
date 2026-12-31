# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Kimi K3.1 MXFP8 direct reload over unpacked NPU IPC."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import KIMI_K31_MXFP8_CASE
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction
from vllm_ascend.utils import is_950


@pytest.mark.skipif(not is_950(), reason="MXFP weight transfer requires Ascend 950")
@pytest.mark.e2e_model(KIMI_K31_MXFP8_CASE.model)
def test_kimi_k31_ipc_mxfp8_unpacked_direct():
    run_npu_ipc_weight_transfer_transaction(
        KIMI_K31_MXFP8_CASE, packed=False, reload_mode="direct", distinct_updates=True
    )

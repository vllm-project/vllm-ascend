# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""DeepSeek TP2 draft IPC coverage, pending native validation."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import DEEPSEEK_V4_DSPARK_CASE, DEEPSEEK_V4_MTP_CASE
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_draft_npu_ipc_weight_transfer

# #23930 validates TP1 HCCL with a separate trainer, not TP2 same-device IPC.
# Enable both MTP/DSpark cases after native IPC validation and remove this
# module from test_config.yaml's skip_tests at the same time.
pytestmark = pytest.mark.skip(reason="DeepSeek-V4 MTP/DSpark TP2 NPU IPC draft weight updates await native validation")


@pytest.mark.parametrize(
    "speculative_case",
    [
        pytest.param(case, id=case.id, marks=pytest.mark.e2e_model(case.target.model))
        for case in (DEEPSEEK_V4_MTP_CASE, DEEPSEEK_V4_DSPARK_CASE)
    ],
)
def test_npu_ipc_draft_weight_updates(tmp_path, monkeypatch, speculative_case):
    run_draft_npu_ipc_weight_transfer(tmp_path, monkeypatch, speculative_case)

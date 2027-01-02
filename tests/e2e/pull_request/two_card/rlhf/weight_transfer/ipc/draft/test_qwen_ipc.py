# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""TP2 unpacked IPC draft update and restoration under FULL_DECODE_ONLY."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    QWEN3_DFLASH_CASE,
    QWEN3_EAGLE3_CASE,
    pytest_draft_model_cases,
)
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_draft_npu_ipc_weight_transfer


@pytest.mark.parametrize(
    "speculative_case",
    pytest_draft_model_cases(
        backend="npu_ipc",
        model_cases=(QWEN3_EAGLE3_CASE, QWEN3_DFLASH_CASE),
    ),
)
def test_npu_ipc_draft_weight_updates(tmp_path, monkeypatch, speculative_case):
    run_draft_npu_ipc_weight_transfer(tmp_path, monkeypatch, speculative_case)

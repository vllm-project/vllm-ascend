# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""TP2 unpacked IPC draft update and restoration under FULL_DECODE_ONLY."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import (
    QWEN35_DFLASH_CASE,
    QWEN35_EAGLE3_CASE,
    prepare_qwen35_draft_case,
)
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_draft_npu_ipc_weight_transfer


@pytest.mark.parametrize(
    "speculative_case",
    [
        pytest.param(case, id=case.id, marks=pytest.mark.e2e_model(case.target.model))
        for case in (QWEN35_EAGLE3_CASE, QWEN35_DFLASH_CASE)
    ],
)
def test_npu_ipc_draft_weight_updates(tmp_path, monkeypatch, speculative_case):
    speculative_case = prepare_qwen35_draft_case(speculative_case, tmp_path)
    run_draft_npu_ipc_weight_transfer(tmp_path, monkeypatch, speculative_case)

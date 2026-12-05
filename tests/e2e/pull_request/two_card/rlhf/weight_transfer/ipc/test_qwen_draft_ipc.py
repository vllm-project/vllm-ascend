# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""TP2, unpacked IPC updates of speculative Qwen target/draft models."""

import pytest

from tests.e2e.common.rlhf.weight_transfer.case import QWEN3_DFLASH_CASE, QWEN3_EAGLE3_CASE
from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_draft_npu_ipc_weight_transfer


@pytest.mark.parametrize("enforce_eager", [True, False], ids=["eager", "aclgraph"])
@pytest.mark.parametrize(
    "speculative_case",
    [
        pytest.param(case, id=case.id, marks=pytest.mark.e2e_model(case.target.model))
        for case in (QWEN3_EAGLE3_CASE, QWEN3_DFLASH_CASE)
    ],
)
def test_npu_ipc_draft_then_target_update(tmp_path, monkeypatch, enforce_eager, speculative_case):
    run_draft_npu_ipc_weight_transfer(tmp_path, monkeypatch, enforce_eager, speculative_case)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Dispatch target weight updates without importing the unused backend."""

from tests.e2e.common.rlhf.weight_transfer.case import WeightUpdateModelCase


def run_weight_transfer_transaction(
    case: WeightUpdateModelCase, backend: str, packed: bool, reload_mode: str | None
) -> None:
    if backend == "npu_ipc":
        from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction as run
    elif backend == "hccl":
        from tests.e2e.common.rlhf.weight_transfer.hccl import run_hccl_weight_transfer_transaction as run
    else:
        raise ValueError(f"Unsupported weight transfer backend: {backend}")

    run(case, packed, reload_mode=reload_mode)

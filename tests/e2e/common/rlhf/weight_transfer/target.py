# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Dispatch target weight updates without importing the unused backend."""

from tests.e2e.common.rlhf.weight_transfer.case import WeightUpdateModelCase


def run_weight_transfer_transaction(
    case: WeightUpdateModelCase, backend: str, packed: bool, reload_mode: str | None, *, distinct_updates: bool = False
) -> None:
    if backend == "npu_ipc":
        from tests.e2e.common.rlhf.weight_transfer.npu_ipc import run_npu_ipc_weight_transfer_transaction as run

        run(case, packed, reload_mode=reload_mode, distinct_updates=distinct_updates)
    elif backend == "hccl":
        if distinct_updates:
            raise ValueError("distinct_updates is only supported by the IPC runner")
        from tests.e2e.common.rlhf.weight_transfer.hccl import run_hccl_weight_transfer_transaction as run

        run(case, packed, reload_mode=reload_mode)
    else:
        raise ValueError(f"Unsupported weight transfer backend: {backend}")

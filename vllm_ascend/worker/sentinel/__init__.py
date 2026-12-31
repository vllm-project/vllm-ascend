# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recovery RPC result without worker or device dependencies."""

from dataclasses import dataclass


@dataclass(frozen=True)
class WorkerRecoveryResult:
    reset_prefix_cache: bool
    kv_transfer_recovered: bool
    error: str | None = None

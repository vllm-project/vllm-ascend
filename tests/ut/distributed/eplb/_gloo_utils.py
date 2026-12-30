# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Shared two-rank Gloo helpers for EPLB unit tests."""

import sys
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist

requires_gloo = pytest.mark.skipif(not dist.is_gloo_available(), reason="requires CPU Gloo")


def init_two_rank_group(rank: int, path: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )


def run_two_ranks(entrypoint, *args) -> None:
    start_method = "spawn" if sys.platform == "win32" else "fork"
    torch.multiprocessing.start_processes(entrypoint, args=args, nprocs=2, start_method=start_method)

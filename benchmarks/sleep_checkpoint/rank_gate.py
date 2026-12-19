# SPDX-License-Identifier: Apache-2.0
"""Keep snapshots until every worker is ready. Requires an existing Gloo group."""

import datetime

import torch
import torch.distributed as dist


class GroupFailure(RuntimeError):
    pass


def unanimous(group, ok, seconds=60):
    # Stay entirely on CPU, including when no process has a device context.
    dist.monitored_barrier(group=group, timeout=datetime.timedelta(seconds=seconds), wait_all_ranks=True)
    vote = torch.tensor([int(ok)], device="cpu", dtype=torch.int32)
    dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=group)
    return bool(vote.item())


def coordinated(lib, group, operation, budget):
    if operation == "backup":
        action, undo, state, previous = lib.ckpt_backup, lib.ckpt_cancel, 1, 0
    elif operation == "restore":
        action, undo, state, previous = (
            lib.ckpt_restore,
            lib.ckpt_rollback_restore,
            3,
            2,
        )
    else:
        raise ValueError(operation)
    rc = action(budget)
    success = rc == 0 and lib.ckpt_state_get() == state
    if unanimous(group, success):
        return
    rollback = undo() if success else 0
    if not unanimous(group, rollback == 0 and lib.ckpt_state_get() == previous):
        raise RuntimeError(("group rollback incomplete", operation, rc, rollback, lib.ckpt_state_get()))
    raise GroupFailure((operation, "all ranks rolled back", rc))

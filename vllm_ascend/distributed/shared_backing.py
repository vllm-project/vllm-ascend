# SPDX-License-Identifier: Apache-2.0
"""Publish a host backing name until every local rank has finished attaching."""

from contextlib import ExitStack, contextmanager

import torch.distributed as dist


@contextmanager
def shared_backing(group, create):
    """Rank zero owns create()'s context. Keep it open across both collectives."""
    pg = group.cpu_group if group is not None else None
    with ExitStack() as owner:
        descriptor = [None, None]
        if group is None or group.rank_in_group == 0:
            try:
                descriptor[0] = owner.enter_context(create())
            except Exception as exc:
                descriptor[1] = repr(exc)
        if group is not None:
            dist.broadcast_object_list(descriptor, src=dist.get_global_rank(pg, 0), group=pg)
        name, error = descriptor
        if error is not None:
            raise RuntimeError(f"Engram shared backing creation failed: {error}")

        try:
            yield name
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        errors = [error]
        if group is not None:
            errors = [None] * group.world_size
            dist.all_gather_object(errors, error, group=pg)
        if any(errors):
            failures = "; ".join(
                f"rank {dist.get_global_rank(pg, i) if group is not None else i}: {err}"
                for i, err in enumerate(errors)
                if err is not None
            )
            raise RuntimeError(f"Engram shared-memory initialization failed: {failures}")

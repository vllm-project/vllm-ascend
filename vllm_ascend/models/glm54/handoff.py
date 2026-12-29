# SPDX-License-Identifier: Apache-2.0

"""Moving one tensor between two stages of a pipeline, without metadata: a GLM-5.4 loop's gate."""

import torch


def receive_tensor(group, buffer, src):
    """Posts the receive of one tensor of a known shape into ``buffer`` and returns the work.

    Nothing goes ahead of it on the link, so posting it does not wait for the sender.
    """
    return torch.distributed.irecv(buffer, src=group.ranks[src], group=group.device_group)


def send_tensor(group, tensor, dst):
    """Posts the send of one tensor, without metadata; the caller keeps ``tensor`` alive until it has gone."""
    return torch.distributed.isend(tensor, dst=group.ranks[dst], group=group.device_group)

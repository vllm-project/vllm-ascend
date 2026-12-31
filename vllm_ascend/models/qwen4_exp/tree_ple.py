# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Branch-local PLE convolution and acceptance-state reference operations.

These functions do not mutate the committed prefix during verification. They
are deliberately independent of attention metadata so tree state transitions
can be checked against independently executed causal branches.
"""

import torch
import torch.nn.functional as F


def tree_ple_convolution(inputs, parents, prefix, weights, dilation):
    """Return activated convolution for [request, node, channel] inputs.

    Prefix is the committed [request, history, channel] window immediately
    before node zero. Weight taps follow PyTorch cross-correlation order.
    """
    if inputs.ndim != 3 or parents.shape != inputs.shape[:2]:
        raise ValueError("inputs and parents must share request and node dimensions")
    if weights.ndim != 2 or weights.shape[0] != inputs.shape[-1]:
        raise ValueError("weights must have shape [channels, kernel taps]")
    history = (weights.shape[1] - 1) * dilation
    if dilation < 1 or prefix.shape != (inputs.shape[0], history, inputs.shape[-1]):
        raise ValueError("prefix size must match the dilated convolution history")
    ancestor = torch.arange(inputs.shape[1], device=inputs.device).expand(inputs.shape[:2])
    samples = []
    for distance in range(history + 1):
        positive = ancestor >= 0
        source = inputs.gather(1, ancestor.clamp_min(0).unsqueeze(-1).expand_as(inputs))
        if history:
            prior = prefix.gather(1, (history + ancestor).clamp(0, history - 1).unsqueeze(-1).expand_as(inputs))
            source = torch.where(positive.unsqueeze(-1), source, prior)
        if distance % dilation == 0:
            samples.append(source)
        ancestor = torch.where(positive, parents.gather(1, ancestor.clamp_min(0)), ancestor - 1)
    acc = torch.zeros_like(inputs, dtype=torch.float32)
    for tap, sample in enumerate(reversed(samples)):
        acc.add_(sample.float() * weights[:, tap].float())
    return F.silu(acc.to(inputs.dtype))


def accepted_ple_prefix(inputs, prefix, path, num_sampled):
    """Select the final history after committing root plus accepted drafts.

    ``path`` stores tree node indices in causal order. The sampled bonus token
    has not entered the target model and is excluded from ``num_sampled``.
    Unused path entries may contain arbitrary in-range indices.
    """
    if inputs.ndim != 3 or prefix.ndim != 3 or path.shape != inputs.shape[:2]:
        raise ValueError("invalid PLE acceptance tensor shapes")
    if num_sampled.shape != inputs.shape[:1]:
        raise ValueError("one sampled count is required per request")
    history = prefix.shape[1]
    offsets = torch.arange(history, device=inputs.device)
    timeline = num_sampled[:, None] + offsets[None, :]
    in_tree = timeline >= history
    path_column = (timeline - history).clamp(0, path.shape[1] - 1).long()
    node = path.gather(1, path_column).long()
    proposed = inputs.gather(1, node.unsqueeze(-1).expand(-1, -1, inputs.shape[-1]))
    previous = prefix.gather(1, timeline.clamp(0, history - 1).long().unsqueeze(-1).expand_as(proposed))
    return torch.where(in_tree.unsqueeze(-1), proposed, previous)

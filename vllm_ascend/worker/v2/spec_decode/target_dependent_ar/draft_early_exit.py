# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Device-tensor reference for the batch stop decision in vLLM #63030."""

import torch


def should_continue_drafting(
    confidences: torch.Tensor,
    idx_mapping: torch.Tensor,
    current_draft_step: torch.Tensor,
    stop_params: torch.Tensor,
) -> torch.Tensor:
    """Return a scalar device predicate after at least one draft position.

    Pass batch-ordered confidences sliced to the captured batch and K.
    The step, threshold and budget can change between graph replays.
    This computes only the predicate, not the conditional graph loop.
    """
    k = confidences.shape[1]
    positions = torch.arange(k, device=confidences.device)
    real = idx_mapping >= 0
    drafted = real[:, None] & (positions < current_draft_step)
    # Unwritten columns and graph padding can contain stale values or NaNs.
    probs = torch.where(drafted, confidences.float(), 1.0)
    survival = probs.cumprod(dim=1)
    newest = positions == current_draft_step - 1
    predicted = torch.where(newest, survival * probs, 0.0).sum(dim=1)

    # The next draft must beat the lowest survival admitted by the budget.
    # A spare slot has zero cost. Keep the rank on device during replay.
    threshold, budget = stop_params.unbind()
    ranked = survival.masked_fill(~drafted, 0.0).flatten().sort(descending=True).values
    rank = (budget.long() - 1).clamp(0, ranked.numel() - 1)
    edge = ranked.gather(0, rank.reshape(1)).squeeze(0)
    edge = torch.where(budget > drafted.sum(), 0.0, edge)
    gain = torch.where(real, (predicted - edge).clamp_min(0), 0.0).sum()
    # A NaN from a real draft conservatively keeps the batch running.
    return (current_draft_step < k) & (budget > 0) & ~(gain < threshold)

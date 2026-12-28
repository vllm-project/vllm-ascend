# SPDX-License-Identifier: Apache-2.0
"""Serve missing routed experts from resident slots during offloaded decode.

Unrelated to vLLM's ``expert_substitution``, which is checkpoint compression: the experts it
lists are absent from the checkpoint and each is replaced by one constant output. This
substitutes one real expert for another real one, only on the expert offload path, and only to
spare a host-to-device transfer the step would otherwise wait for.

The scores experts are ranked by are computed where the logits are, which for a captured decode
step is the device, and reach the host as one asynchronous copy. What the host does with them —
the boundary, the band and the pairing — is a selection and a search, which it is better at.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from vllm.logger import logger

SUPPORTED_SCORING_FUNCS = ("softmax", "sigmoid", "sqrtsoftplus")
# Masks a routed column out of a row's scores: below every band, and never a row's maximum.
NOT_A_CANDIDATE = np.float32(-np.inf)


def biased_routing_scores(logits: torch.Tensor, scoring_func: str, bias: torch.Tensor | None) -> torch.Tensor:
    """The fp32 scores experts are ranked by, correction bias included.

    Runs wherever the logits already are. For a captured decode step that is the device, so the
    chain is recorded once and a replay executes a few elementwise kernels over
    ``[rows, num_experts]`` fp32 rather than leaving the arithmetic to the host callback, which
    runs with the compute stream waiting on it.
    """
    scores = logits.float()
    # Each branch returns a tensor of its own, so the square root and the bias are taken in
    # place: the chain holds one buffer rather than three, and the logits are never written.
    if scoring_func == "sqrtsoftplus":
        scores = torch.nn.functional.softplus(scores).sqrt_()
    elif scoring_func == "sigmoid":
        scores = scores.sigmoid()
    elif scoring_func == "softmax":
        scores = scores.softmax(dim=-1)
    else:
        raise ValueError(f"resident substitution does not support scoring function {scoring_func!r}")
    return scores if bias is None else scores.add_(bias)


@dataclass
class SubstitutionScratch:
    """Buffers one layer's rule reuses, so a captured decode step allocates nothing to classify.

    A layer has one live plan at a time — ``apply`` consumes it — so a plan may hand these on
    rather than copy out of them.
    """

    # [max_rows, num_experts] fp32: the step's scores with every routed column masked out. Both
    # the boundary and the stand-in band are read from it.
    work: np.ndarray
    # [max_rows, 1] intp, each row's base into a flat view of ``work``, so a route's own score is
    # one flat fancy index instead of a ``take_along_axis`` over the full width.
    row_offsets: np.ndarray
    # [num_experts] bool: sources held back from substitution because some row transfers them.
    blocked: np.ndarray

    @classmethod
    def for_rows(cls, rows: int, num_experts: int) -> SubstitutionScratch:
        return cls(
            work=np.empty((rows, num_experts), dtype=np.float32),
            row_offsets=(np.arange(rows, dtype=np.intp) * num_experts).reshape(-1, 1),
            blocked=np.zeros(num_experts, dtype=bool),
        )


@dataclass(eq=False, repr=False)
class SubstitutionPlan:
    """One step's missing routes and its resident stand-in band, before any route is rewritten.

    ``apply`` consumes the plan, writing back into ``blocked``, so it runs once. The band fields
    are unset when no route is replaceable, which is exactly the step on which every miss has to
    be transferred.
    """

    miss: np.ndarray
    eligible: np.ndarray
    selected: np.ndarray
    blocked: np.ndarray
    # Flat positions into ``band_scores`` of the residents a row may stand in with. Ascending
    # position is ascending row then ascending expert id, which is the order pairing wants.
    band: np.ndarray | None = None
    band_scores: np.ndarray | None = None

    def apply(self, topk_ids: np.ndarray) -> int:
        """Pair replaceable routes with stand-ins and rewrite ``topk_ids`` in place.

        With fewer stand-ins than replaceable routes, the least important routes are replaced and
        the strongest of them takes the best stand-in. A source expert is replaced at every
        reference or at none, since one kept reference still needs its transfer. Routing weights
        are untouched. Returns the number of replaced routes.

        Rewrites through a flat view, so ``topk_ids`` is contiguous: it is the layer's own pinned
        route buffer, or a copy of one.
        """
        if self.band is None or self.band_scores is None:
            # The band is populated exactly when some route is replaceable, so its absence is the
            # answer: nothing can be paired and no route is rewritten.
            return 0
        top_k = topk_ids.shape[1]
        num_experts = self.band_scores.shape[1]
        routes = topk_ids.reshape(-1)
        band_scores = self.band_scores.reshape(-1)
        # Each row's replaceable routes, strongest first; equal scores keep the lower position.
        spots = np.flatnonzero(self.eligible)
        scores = self.selected.reshape(-1)[spots].tolist()
        sources: dict[int, list[tuple[float, int]]] = {}
        for index, spot in enumerate(spots.tolist()):
            row, column = divmod(spot, top_k)
            sources.setdefault(row, []).append((-scores[index], column))
        # Each row's stand-ins, best first; equal scores keep the lower expert id. A row holds no
        # more than it has replaceable routes to spend them on.
        stand_ins: dict[int, list[int]] = {}
        for position in np.lexsort((self.band, -band_scores[self.band])).tolist():
            row, expert_id = divmod(int(self.band[position]), num_experts)
            wanted = sources.get(row)
            if wanted is None:
                continue
            held = stand_ins.get(row)
            if held is None:
                stand_ins[row] = [expert_id]
            elif len(held) < len(wanted):
                held.append(expert_id)
        # The weakest min(routes, stand-ins) routes of a row are replaced, paired by rank. A route
        # the row could not replace is transferred anyway, so its source is kept in every row and
        # every replacement of it is given up, which is why the rewrite is a second pass.
        proposals: list[tuple[int, int]] = []
        for row, entries in sources.items():
            entries.sort()
            held = stand_ins.get(row, [])
            kept = len(entries) - min(len(entries), len(held))
            for rank, (_score, column) in enumerate(entries):
                spot = row * top_k + column
                if rank < kept:
                    self.blocked[routes[spot]] = True
                else:
                    proposals.append((spot, held[rank - kept]))
        replaced = 0
        for spot, stand_in in proposals:
            if not self.blocked[routes[spot]]:
                routes[spot] = stand_in
                replaced += 1
        return replaced


def plan_substitution(
    scores: np.ndarray,
    topk_ids: np.ndarray,
    expert_to_slot: np.ndarray,
    threshold: float,
    *,
    miss: np.ndarray | None = None,
    scratch: SubstitutionScratch | None = None,
    forced_rows: np.ndarray | None = None,
) -> SubstitutionPlan | None:
    """Classify one step's routes against residency, rewriting none of them.

    ``scores`` is [rows, E] fp32 biased routing scores and is not modified, ``topk_ids`` [rows, k]
    routed ids with ``k < E``, and ``expert_to_slot`` [E] holds -1 for experts that are not
    resident. ``boundary`` is a row's (k+1)-th score clamped at 0. A missing route is replaceable
    when its score is below ``boundary * (1 + threshold)``; stand-ins are resident experts the row
    has not selected that score within ``[boundary * (1 - threshold), boundary]``. ``None`` means
    every route is resident, and then the scores are never read.

    ``forced_rows`` is an optional [rows] mask of rows whose routes are not their own best by
    score. Every miss such a row holds is treated as one that has to be transferred.
    """
    rows, top_k = topk_ids.shape
    num_experts = expert_to_slot.shape[0]
    resident = expert_to_slot >= 0
    if miss is None:
        miss = ~resident[topk_ids]
        if not miss.any():
            return None
    if scratch is None:
        scratch = SubstitutionScratch.for_rows(rows, num_experts)
    blocked = scratch.blocked
    blocked.fill(False)
    work = scratch.work[:rows]
    flat_work = scratch.work.reshape(-1)
    # A route's own score, and the same positions masked out of the row they came from.
    where = topk_ids + scratch.row_offsets[:rows]
    selected = scores.reshape(-1)[where]
    np.copyto(work, scores)
    flat_work[where] = NOT_A_CANDIDATE
    # The (k+1)-th largest score is the largest the row did not select, so a row maximum over the
    # masked scores is the boundary without ordering every expert. A captured replay gives a padded
    # row the first row's ids with its own scores, so the routed ids are not always a row's own
    # top_k and the identity is verified rather than assumed: if no unselected score beats a
    # selected one, the mask provably covered the top_k, ties included.
    peak = work.max(axis=1)
    ranked = bool((peak <= selected.min(axis=1)).all())
    if ranked:
        boundary = np.maximum(peak, np.float32(0.0))
    else:
        # Selecting the (k+1)-th score reorders its input, so the mask is laid down again after.
        np.copyto(work, scores)
        work.partition(num_experts - top_k - 1, axis=1)
        boundary = np.maximum(work[:, num_experts - top_k - 1], np.float32(0.0))
        np.copyto(work, scores)
        flat_work[where] = NOT_A_CANDIDATE

    # A confident miss is transferred anyway, so its source is kept in every row, which also
    # keeps it out of `eligible` below. A row in `forced_rows` is kept the same way: its routes
    # are not its own best by score, so they cannot be ranked against the boundary at all.
    kept = selected >= (boundary * np.float32(1.0 + threshold))[:, None]
    if forced_rows is not None:
        kept = kept | forced_rows[:, None]
    blocked[topk_ids[miss & kept]] = True
    eligible = miss & ~blocked[topk_ids]
    if not eligible.any():
        # Nothing is replaceable, so no resident is held back as a stand-in.
        return SubstitutionPlan(miss, eligible, selected, blocked)
    # The band is read from the masked scores, so a row's own picks cannot stand in for it.
    band = work >= (boundary * np.float32(1.0 - threshold))[:, None]
    if not ranked:
        # Only a row whose routes were not its own top_k can leave an unselected score above the
        # boundary. Where the mask provably covered the top_k, the boundary is that row's masked
        # maximum, so no masked score can exceed it and the upper bound holds everywhere.
        band &= work <= boundary[:, None]
    band &= resident
    return SubstitutionPlan(miss, eligible, selected, blocked, np.flatnonzero(band), scratch.work)


def substitute_with_resident_experts(
    scores: np.ndarray,
    topk_ids: np.ndarray,
    expert_to_slot: np.ndarray,
    threshold: float,
    *,
    miss: np.ndarray | None = None,
    scratch: SubstitutionScratch | None = None,
    forced_rows: np.ndarray | None = None,
) -> int:
    """Classify and pair in one call, which is the whole rule and the reference for its phases.

    ``plan_substitution`` states which routes are replaceable and which residents may stand in;
    ``SubstitutionPlan.apply`` pairs them and rewrites ``topk_ids`` in place. Callers that need to
    act between the two phases drive them separately. Returns the number of replaced routes.
    """
    plan = plan_substitution(
        scores, topk_ids, expert_to_slot, threshold, miss=miss, scratch=scratch, forced_rows=forced_rows
    )
    return 0 if plan is None else plan.apply(topk_ids)


class ResidentSubstitution:
    """Scores and staging one offloaded layer needs to substitute missing experts during decode."""

    def __init__(self, router, threshold: float, num_experts: int, top_k: int, max_rows: int, device: torch.device):
        self.threshold = threshold
        self.scoring_func = router.scoring_func
        self.num_experts = num_experts
        bias = getattr(router, "e_score_correction_bias", None)
        # One cast at startup: the checkpoint stores the bias in the model dtype, and the scores it
        # is added to are fp32. Copied so the layer's own parameter cannot change underneath it.
        self.bias = None if bias is None else bias.detach().to(device=device, dtype=torch.float32).clone()
        self._pin_memory = device.type == "npu"
        # Captured copies bake these addresses, so they are allocated once and never replaced.
        self.scores_cpu = torch.empty(
            (max_rows, num_experts), dtype=torch.float32, device="cpu", pin_memory=self._pin_memory
        )
        self.slot_ids_cpu = torch.empty(max_rows * top_k, dtype=torch.int32, device="cpu", pin_memory=self._pin_memory)
        self.roles_cpu = torch.empty(max_rows, dtype=torch.int32, device="cpu", pin_memory=self._pin_memory)
        self.slot_ids = torch.empty(max_rows * top_k, dtype=torch.int32, device=device)
        self._scores = self.scores_cpu.numpy()
        self._slot_ids = self.slot_ids_cpu.numpy()
        self._roles = self.roles_cpu.numpy()
        # Eager decode can exceed the graph row bound, so it stages into its own growable buffer.
        self._eager_scores_cpu: torch.Tensor | None = None
        # The rule's buffers, so a captured layer-step allocates nothing to classify or to pair.
        self._scratch = SubstitutionScratch.for_rows(max_rows, num_experts)

    @classmethod
    def for_layer(
        cls, layer, threshold: float | None, num_experts: int, top_k: int, num_slots: int, device: torch.device
    ) -> ResidentSubstitution | None:
        """Return substitution state for a learned-routing layer, or None when it does not apply."""
        if threshold is None:
            return None
        if getattr(layer, "expert_substitution", None) is not None:
            # TODO: support experts substituted by a constant upstream. Their routes are compact
            # physical rows, which no longer index the scores a stand-in is chosen by.
            logger.info_once("expert offload stays exact on layers whose experts are constant-substituted")
            return None
        router = getattr(layer, "router", None)
        if (
            router is None
            or getattr(router, "scoring_func", None) not in SUPPORTED_SCORING_FUNCS
            or getattr(router, "tid2eid", None) is not None
            or getattr(router, "bias_vl", None) is not None
        ):
            # Hash-routed and vision-biased layers do not rank every row by one shared score.
            logger.info_once("resident-expert substitution needs one routing score per expert; disabled for this layer")
            return None
        # Group selection narrows the router to its best expert groups, so neither the stand-in
        # band nor the (top_k+1)-th score it is measured against spans the experts it ranked.
        if (getattr(router, "topk_group", None) or 1) < (getattr(router, "num_expert_group", None) or 1):
            logger.info_once("resident-expert substitution is disabled for group-selected routing")
            return None
        # A custom routing function chooses the routes itself, so the scores computed here never
        # ranked them and cannot say which route a resident expert is close enough to serve.
        if getattr(router, "custom_routing_function", None) is not None:
            logger.info_once("resident-expert substitution is disabled for custom routing functions")
            return None
        # Expert remapping renumbers routes into physical positions, which no longer index the
        # scores a stand-in is chosen by. Offload already rejects EPLB when the config is
        # validated; these keep the rule exact for any layer that reaches it another way.
        if getattr(layer, "log2phy", None) is not None or getattr(router, "eplb_state", None) is not None:
            logger.info_once("resident-expert substitution is disabled for remapped experts")
            return None
        # A captured decode step has at most num_slots // top_k rows.
        return cls(router, threshold, num_experts, top_k, num_slots // top_k, device)

    def _device_scores(self, router_logits: torch.Tensor | None) -> torch.Tensor:
        if router_logits is None:
            raise RuntimeError("resident substitution requires the router logits of the offloaded layer")
        return biased_routing_scores(router_logits, self.scoring_func, self.bias)

    def _scratch_for(self, rows: int) -> SubstitutionScratch:
        """The rule's buffers for this many rows, grown only by an eager step wider than a graph."""
        if self._scratch.work.shape[0] < rows:
            self._scratch = SubstitutionScratch.for_rows(rows, self.num_experts)
        return self._scratch

    def _staged(self, router_logits: torch.Tensor | None, rows: int) -> torch.Tensor:
        """This step's scores for exactly the rows that will be classified.

        Checked rather than trusted: the rule indexes the staged scores by row, so scores
        covering fewer rows than the step routes would read whatever the previous step left.
        Raised here, on the launching thread, rather than inside the graph callback.
        """
        scores = self._device_scores(router_logits)
        if scores.shape[0] < rows:
            raise ValueError(
                f"resident substitution needs one row of router logits per routed row, "
                f"got {scores.shape[0]} for {rows} rows"
            )
        return scores[:rows]

    def stage_scores(self, router_logits: torch.Tensor | None, rows: int) -> None:
        """Queue this step's biased routing scores into the graph staging buffer on the current stream."""
        self.scores_cpu[:rows].copy_(self._staged(router_logits, rows), non_blocking=True)

    def stage_eager_scores(self, router_logits: torch.Tensor | None, rows: int) -> np.ndarray:
        """Queue this step's scores for eager decode; readable once the stream reaches this point."""
        scores = self._staged(router_logits, rows)
        if self._eager_scores_cpu is None or self._eager_scores_cpu.shape[0] < rows:
            self._eager_scores_cpu = torch.empty(
                (rows, scores.shape[1]), dtype=torch.float32, device="cpu", pin_memory=self._pin_memory
            )
        staged = self._eager_scores_cpu[:rows]
        staged.copy_(scores, non_blocking=True)
        return staged.numpy()

    def stage_roles(self, roles: torch.Tensor, rows: int) -> None:
        """Queue this step's token roles; readable once the stream reaches this point.

        Checked on the launching thread for the same reason the scores are: a replay reads these
        rows inside the graph callback, where a raise terminates the worker.
        """
        if roles.shape[0] < rows:
            raise ValueError(
                f"resident substitution needs one token role per routed row, got {roles.shape[0]} for {rows} rows"
            )
        self.roles_cpu[:rows].copy_(roles[:rows], non_blocking=True)

    def staged_roles(self, rows: int) -> np.ndarray:
        """The token roles staged for the replay now being reported."""
        return self._roles[:rows]

    def plan(
        self,
        scores: np.ndarray,
        routes: np.ndarray,
        expert_to_slot: np.ndarray,
        forced_rows: np.ndarray | None = None,
    ) -> SubstitutionPlan | None:
        """Classify this step's routes, reading the staged scores only if something is missing."""
        miss = expert_to_slot[routes] < 0
        if not miss.any():
            return None
        return plan_substitution(
            scores,
            routes,
            expert_to_slot,
            self.threshold,
            miss=miss,
            scratch=self._scratch_for(routes.shape[0]),
            forced_rows=forced_rows,
        )

    def substitute(
        self,
        scores: np.ndarray,
        routes: np.ndarray,
        expert_to_slot: np.ndarray,
        forced_rows: np.ndarray | None = None,
    ) -> int:
        """Rewrite this step's missing routes in place, reading the scores only if something is missing."""
        plan = self.plan(scores, routes, expert_to_slot, forced_rows)
        return 0 if plan is None else plan.apply(routes)

    def plan_staged(
        self, routes: np.ndarray, expert_to_slot: np.ndarray, forced_rows: np.ndarray | None = None
    ) -> SubstitutionPlan | None:
        """Classify graph routes against the scores staged for the same replay."""
        return self.plan(self._scores[: routes.shape[0]], routes, expert_to_slot, forced_rows)

    def stage_slot_ids(self, routes: np.ndarray, expert_to_slot: np.ndarray) -> None:
        """Write each route's slot for the device copy queued after the callback."""
        self._slot_ids[: routes.size] = expert_to_slot[routes.reshape(-1)]

    def slot_ids_like(self, topk_ids: torch.Tensor) -> torch.Tensor:
        """Device slot ids published by the callback, shaped and typed like ``topk_ids``."""
        num_routes = topk_ids.numel()
        slot_ids = self.slot_ids[:num_routes]
        slot_ids.copy_(self.slot_ids_cpu[:num_routes], non_blocking=True)
        return slot_ids.view(topk_ids.shape).to(topk_ids.dtype)

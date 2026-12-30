# SPDX-License-Identifier: Apache-2.0
"""Region cuts and step-local GLM Loop relay, following vLLM #77220.

On the receiving stage the decoder builder registers real, indexer-free
source layers under their original names. Their MLA modules own the full KV
replicas. The later-cycle wrappers still own only their sliding windows.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PipelineCut:
    kv_slots: tuple[int, ...] = ()
    topk_anchors: tuple[int, ...] = ()


def topk_anchor(layout, pattern: str, slot: int) -> int:
    """Find the full indexer for a first-cycle layer replicated downstream."""
    if not layout.start <= slot < layout.first_loop_end:
        raise ValueError(f"Slot {slot} is outside cycle 0")
    anchor = pattern.rfind("F", layout.start, slot + 1)
    if anchor < 0:
        raise ValueError(f"Slot {slot} has no cycle-0 Top-K anchor")
    return anchor


def plan_pipeline_cuts(layout, pattern: str, stage_ranges: list[tuple[int, int]]) -> tuple[PipelineCut, ...]:
    """Partition execution slots, with at most one cut between loop cycles."""
    if (
        not stage_ranges
        or stage_ranges[0][0] != 0
        or stage_ranges[-1][1] != layout.effective_layers
        or any(start >= end for start, end in stage_ranges)
        or any(a[1] != b[0] for a, b in zip(stage_ranges, stage_ranges[1:]))
    ):
        raise ValueError("GLM-5.4 pipeline stages must partition all execution slots")
    if len(pattern) != layout.effective_layers:
        raise ValueError("Expected the expanded indexer pattern")
    boundaries = set(range(layout.start, layout.coda_start + 1, layout.loop_layers))
    cuts = []
    for cut, end in stage_ranges[1:]:
        if cut not in boundaries:
            raise ValueError(f"Set VLLM_PP_LAYER_PARTITION to cut at region boundaries {sorted(boundaries)}, got {cut}")
        if layout.first_loop_end <= cut < layout.coda_start:
            if end < layout.coda_start:
                raise ValueError("GLM-5.4 later cycles must share one stage")
            slots = tuple(range(layout.start, layout.first_loop_end))
            anchors = tuple(sorted({topk_anchor(layout, pattern, slot) for slot in slots}))
            cuts.append(PipelineCut(slots, anchors))
        else:
            # Neither the prelude nor coda boundary carries the previous
            # region's indexer output in the hidden-state-only protocol.
            if pattern[cut] != "F":
                raise ValueError(f"Region at slot {cut} needs its own full indexer")
            cuts.append(PipelineCut())
    return tuple(cuts)


def copy_cache_rows(
    kv_cache: tuple[torch.Tensor, ...],
    rows: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scatter: bool,
    indices: dict[tuple[int, int, int], torch.Tensor] | None = None,
) -> None:
    """Copy only the current step's rows, preserving KV bits across HCCL.

    MRv2 binds a packed [blocks, block_size, 1, 656] C8 tensor or
    separate [blocks, block_size, 1, dim] latent and rotary tensors.
    In both cases the two leading dimensions are contiguous. A view is
    required on scatter so that the writes reach the paged cache.
    """
    if len(kv_cache) not in (1, 2) or rows.dtype != torch.uint8 or rows.ndim != 2:
        raise ValueError("Expected a packed or split MLA cache and a byte matrix")
    pages = kv_cache[0].shape[:2]
    if any(part.ndim != 4 or part.shape[:2] != pages for part in kv_cache):
        raise ValueError("Inconsistent MLA cache page layout")
    widths = [part.shape[2] * part.shape[3] * part.element_size() for part in kv_cache]
    if sum(widths) != rows.shape[1]:
        raise ValueError("Pipeline KV row size does not match the local MLA cache")
    count = min(rows.shape[0], slot_mapping.numel())
    # The same mapping generally serves all cycle-0 layers. Reuse the
    # converted indices within this call to the relay, never across steps.
    capacity = pages[0] * pages[1]
    key = id(slot_mapping), capacity, count
    index = indices.get(key) if indices is not None else None
    if index is None:
        slots = slot_mapping.reshape(-1)[:count].long()
        # Padded / dummy tokens may have no slot. Block 0 is the null block.
        index = torch.where((slots >= 0) & (slots < capacity), slots, 0)
        if indices is not None:
            indices[key] = index
    for part, segment in zip(kv_cache, rows[:count].split(widths, dim=1)):
        flat = part.view(torch.uint8).view(capacity, segment.shape[1])
        if scatter:
            # The runner only refreshes real rows of the receive buffer. A
            # shorter replay must not copy stale tail data into the null block.
            flat.index_copy_(0, index, torch.where(index[:, None] != 0, segment, flat[:1]))
        elif segment.is_contiguous():
            torch.index_select(flat, 0, index, out=segment)
        else:
            segment.copy_(flat.index_select(0, index))


def _step_metadata():
    # Loaded only during a model forward. Layout planning also runs in CPU
    # processes without the worker's vLLM runtime.
    from vllm.forward_context import get_forward_context

    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, list):
        if len(metadata) != 1:
            raise ValueError("GLM-5.4 PP requires one metadata batch per forward")
        metadata = metadata[0]
    return metadata


def _within_requests(topk: torch.Tensor, metadata) -> torch.Tensor:
    """Align received selections with the local dummy or graph-capture batch."""
    starts, lengths = metadata.query_start_loc, metadata.seq_lens
    if starts is None or lengths is None or not topk.shape[0]:
        return topk
    # Ascend SFA supplies query offsets instead of upstream's req_id_per_token.
    # Exclude graph padding and keep offsets on device.
    starts = starts.clamp_max(topk.shape[0])
    # A capture bucket can also have more rows than the real requests.
    counts = torch.diff(starts, append=starts.new_full((1,), topk.shape[0]))
    limits = torch.repeat_interleave(torch.cat((lengths, lengths.new_zeros(1))), counts, output_size=topk.shape[0])
    rows = torch.where(topk < limits[:, None], topk, -1)
    empty = (rows < 0).all(dim=1)
    rows[:, 0] = torch.where(empty, 0, rows[:, 0])
    return rows


class PipelineRelay:
    """Pack and restore full-cache rows plus one Top-K per distinct anchor.

    Keep references to the decoder's existing attention layers. The runner
    binds their KV tensors after model construction, and the ordinary PP
    worker transports the resulting IntermediateTensors dictionary.
    """

    def __init__(self, vllm_config, incoming, outgoing, sources, buffers):
        self.incoming = incoming or PipelineCut()
        self.outgoing = outgoing or PipelineCut()
        self.layers = {
            slot: sources[slot].self_attn.mla_attn.mla_attn for slot in self.incoming.kv_slots + self.outgoing.kv_slots
        }
        self.topk = {anchor: buffers[anchor] for anchor in self.incoming.topk_anchors + self.outgoing.topk_anchors}
        self.widths = {}
        for slot, layer in self.layers.items():
            spec = layer.get_kv_cache_spec(vllm_config)
            self.widths[slot] = spec.num_kv_heads * spec.head_size * spec.dtype.itemsize

    def _allocate(self, cut, batch_size, device):
        tensors = {
            f"pp_kv_{slot}": torch.zeros((batch_size, self.widths[slot]), dtype=torch.uint8, device=device)
            for slot in cut.kv_slots
        }
        for anchor in cut.topk_anchors:
            topk = torch.full((batch_size, self.topk[anchor].shape[-1]), -1, dtype=torch.int32, device=device)
            topk[:, 0] = 0
            tensors[f"pp_topk_{anchor}"] = topk
        return tensors

    def empty_tensors(self, batch_size, device):
        """Incoming fields for profile, capture and the runner's static buffers."""
        return self._allocate(self.incoming, batch_size, device)

    def send(self, tensors):
        if self.outgoing.kv_slots:
            hidden = tensors["hidden_states"]
            tensors.update(self._allocate(self.outgoing, hidden.shape[0], hidden.device))
            self._copy(self.outgoing, tensors, scatter=False)

    def receive(self, tensors):
        if self.incoming.kv_slots:
            self._copy(self.incoming, tensors, scatter=True)

    def _copy(self, cut, tensors, *, scatter):
        metadata = _step_metadata()
        if not metadata:  # Profile runs do not have cache pages yet.
            if scatter:
                for anchor in cut.topk_anchors:
                    rows = tensors[f"pp_topk_{anchor}"]
                    self.topk[anchor][: rows.shape[0]].copy_(rows)
            return
        indices = {}
        for slot in cut.kv_slots:
            layer = self.layers[slot]
            meta = metadata[layer.layer_name]
            rows = tensors[f"pp_kv_{slot}"][: meta.num_actual_tokens]
            # Prolog writes local rows first. The replicated cache on the receiver
            # must also include rows produced on the other PCP ranks.
            local_slots = getattr(meta, "pcp_prolog_local_slots", None)
            slots = meta.slot_mapping if local_slots is None else local_slots
            copy_cache_rows(layer.kv_cache, rows, slots, scatter=scatter, indices=indices)
            if scatter and local_slots is not None:
                layer.impl._sync_pcp_kv_cache(layer.kv_cache, meta)
        for anchor in cut.topk_anchors:
            meta = metadata[self.layers[anchor].layer_name]
            rows = tensors[f"pp_topk_{anchor}"][: meta.num_actual_tokens]
            local = self.topk[anchor][: rows.shape[0]]
            if scatter:
                local.copy_(_within_requests(rows, meta))
            else:
                rows.copy_(local)

# SPDX-License-Identifier: Apache-2.0
"""PP4 draft features are indexed by execution boundary, not physical layer."""

import torch
import torch.distributed as dist
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.sequence import IntermediateTensors

from vllm_ascend.ascend_forward_context import loop_pass
from vllm_ascend.models.glm54_spec_decode import ImageAuxCapture, active_capture


def owner(layout, boundary):
    if boundary < layout.start:
        return 0
    if boundary >= layout.coda_start:
        return 3
    return 1 if layout.physical_layer(boundary) < layout.start + layout.loop_layers // 2 else 2


def key(idx):
    return f"glm54_aux_{idx}"


def make_buffers(model):
    # The runner chooses the draft boundaries after loading the target.
    def allocate(batch_size, dtype, device):
        keys = ["hidden_states"]
        if model.stage in (1, 3):
            keys.extend(key(i) for i in model.aux_hidden_state_layers if owner(model.loop_layout, i) < model.stage)
        return IntermediateTensors(
            {k: torch.zeros((batch_size, model.hidden_size), dtype=dtype, device=device) for k in keys}
        )

    return allocate


def relay_positions(model, positions):
    # The worker skips 1 -> 2, including MRope coordinates from the encoder.
    if positions.ndim == 2 and model.stage in (1, 2):
        route = model.route
        if model.stage == 1:
            dist.isend(positions.contiguous(), dst=route.peer, group=route.group).wait()
        else:
            received = torch.empty_like(positions, memory_format=torch.contiguous_format)
            dist.irecv(received, src=route.peer, group=route.group).wait()
            positions.copy_(received)


def run_loop(model, positions, hidden):
    # Keep all verification tokens and the original attention metadata intact.
    # Each lane executes a single slot, so its pass-0 index buffers survive.
    size = positions.shape[0]

    def run_pass(slot, cycle, states, residual, incoming):
        if incoming is not None:
            model.boundary_indices[:size].copy_(incoming)
        offset = cycle * model.loop_layout.loop_layers
        with loop_pass(cycle):
            h, r = model._run_layers(positions, states, residual, model.start_layer + offset, model.end_layer + offset)
        if model.stage == 2:
            return model._finish_region(h, r, size), None, None
        if h.shape[0] != size:
            pair = tensor_model_parallel_all_gather(torch.cat((h, r), dim=-1), 0)[:size]
            h, r = pair.chunk(2, dim=-1)
        return h, r, model.boundary_indices[:size]

    def gate(cycle, anchor, candidate):
        return model.damp_gates[cycle](anchor, candidate)

    return model.route.run(hidden, [size], run_pass, gate)


def pipeline_forward(model, positions, hidden, incoming):
    stage = model.stage
    ids = model.aux_hidden_state_layers
    owners = {i: owner(model.loop_layout, i) for i in ids}
    capture = ImageAuxCapture(model)
    capture.ids = tuple(i for i in ids if owners[i] == stage)
    token = active_capture.set(capture)
    try:
        if stage in (1, 2):
            output = run_loop(model, positions, hidden)
        else:
            h, r = model._run_layers(positions, hidden, None, model.start_layer, model.end_layer)
            if stage == 3:
                if model.end_layer in capture.ids:
                    capture.capture(h, r, len(positions))
                h = model.norm(h) if r is None else model.norm(h, r)[0]
                r = None
            output = model._finish_region(h, r, len(positions))
    finally:
        active_capture.reset(token)

    _, local = capture.finish(output)
    features = dict(zip(capture.ids, local, strict=True))
    if stage in (1, 3):
        features.update({i: incoming[key(i)] for i in ids if owners[i] < stage})
    if stage in (1, 2):
        # Finish the feedback exchange before using the same communicator
        # for features. Rank 1 also owns the forwarded prelude features.
        route = model.route
        for i in ids:
            if owners[i] < 2:
                if stage == 1:
                    dist.isend(features[i].contiguous(), dst=route.peer, group=route.group).wait()
                else:
                    features[i] = hidden.new_empty(hidden.shape)
                    dist.irecv(features[i], src=route.peer, group=route.group).wait()
    if stage == 3:
        return (output, [features[i] for i in ids]) if ids else output
    tensors = {"hidden_states": output}
    if stage != 1:
        tensors.update({key(i): features[i] for i in ids if owners[i] <= stage})
    return IntermediateTensors(tensors)

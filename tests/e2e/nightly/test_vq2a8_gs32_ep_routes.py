# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Real NPU padded-route capture for each EP2/4/8 local-bank geometry.

These tests use one NPU; they validate routing, not distributed collectives.
"""

import json

import pytest

from tests.e2e.nightly.test_vq2a8_gs32_activation import activation_runtime  # noqa: F401
from tests.e2e.nightly.test_vq2a8_gs32_device_routes import route_runtime  # noqa: F401
from tests.ut.quantization.test_vq2a8_gs32_device_routes import route_reference

pytestmark = pytest.mark.filterwarnings(r"error:tl\.where with a non-boolean condition is deprecated.*:UserWarning")

METADATA_MISMATCH_LIMIT = 8
CAPTURE_SCRATCH_TENSORS = 3


def _snapshot_metadata(result):
    """Own each CPU result before a later launch can reuse device storage."""
    return tuple(tensor.detach().cpu().clone() for tensor in result)


def _check_metadata(torch, result_cpu, expected, *, context):
    """Collect all metadata differences so eager and replay diagnostics survive."""
    physical, source, inverse, valid = expected
    # The oracle uses a dummy source row for invalid routes; the device's gather
    # buffer keeps its -1 sentinel because no row task writes an invalid route.
    expected_gather = source if valid else [-1] * len(source)
    fields = (
        ("physical_counts", physical),
        ("gather", expected_gather),
        ("inverse", inverse),
        ("flags", [valid]),
        ("restore_metadata", [sum(physical), valid]),
    )
    failures = []
    for actual, (name, values) in zip(result_cpu, fields, strict=True):
        reference = torch.tensor(values, dtype=actual.dtype, device="cpu")
        if torch.equal(actual, reference):
            continue
        actual_values = actual.reshape(-1).tolist()
        differences = [
            (index, observed, wanted)
            for index, (observed, wanted) in enumerate(zip(actual_values, values))
            if observed != wanted
        ]
        failures.append(
            f"{context} field={name} actual_shape={tuple(actual.shape)} expected_shape={tuple(reference.shape)} "
            f"mismatches={len(differences)} first(index,actual,expected)={differences[:METADATA_MISMATCH_LIMIT]}"
        )
    return failures


def _check_route_case(torch, eager_cpu, graph_cpu, expected, *, context, owners_stable):
    results = {"eager": eager_cpu, "graph": graph_cpu}
    failures = {
        phase: _check_metadata(torch, result, expected, context=f"{context} phase={phase}")
        for phase, result in results.items()
    }
    counts = {"expected": expected[0], **{phase: result[0].tolist() for phase, result in results.items()}}
    print(
        "VQ2A8_EP_ROUTE_CASE="
        + json.dumps(
            {
                "context": context,
                "flags": {
                    "expected": [expected[3]],
                    **{phase: result[3].tolist() for phase, result in results.items()},
                },
                "restore_metadata": {
                    "expected": [sum(expected[0]), expected[3]],
                    **{phase: result[4].tolist() for phase, result in results.items()},
                },
                "nonzero_counts": {
                    phase: [(slot, count) for slot, count in enumerate(values) if count]
                    for phase, values in counts.items()
                },
                "metadata_mismatches": {phase: len(errors) for phase, errors in failures.items()},
                "capture_owners_stable": owners_stable,
            }
        ),
        flush=True,
    )
    errors = failures["eager"] + failures["graph"]
    if not owners_stable:
        errors.append(f"{context} phase=graph capture input/output/scratch addresses changed")
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize("ep_size", [2, 4, 8])
@pytest.mark.parametrize("capacity", [8, 256])
@pytest.mark.parametrize("group_type", [0, 1])
@pytest.mark.parametrize("dtype_name", ["int32", "int64"])
def test_gs32_ep_routes_padding_graph_dynamic_empty_and_recovery(
    route_runtime,  # noqa: F811 - imported pytest fixture
    ep_size,
    capacity,
    group_type,
    dtype_name,
):
    runtime, torch = route_runtime, route_runtime.torch
    local_experts = 256 // ep_size
    first = 256 - local_experts
    experts = list(reversed(range(first, 256)))
    slots = [-1] * 256
    for slot, expert in enumerate(experts):
        slots[expert] = slot
    hidden = torch.arange(capacity * 64).reshape(capacity, 64).bfloat16()
    expert_ids = torch.tensor(experts, dtype=torch.int64)
    logical_slots = torch.tensor(slots, dtype=torch.int64)
    dtype = getattr(torch, dtype_name)
    partial = torch.zeros(256, dtype=dtype)
    partial[first], partial[-1] = 1, 2
    empty = torch.zeros_like(partial)
    full = torch.zeros_like(partial)
    full[first], full[-1] = min(capacity, 128), max(0, capacity - 128)
    missing = partial.clone()
    missing[0] = 1
    count_129 = partial.clone()
    count_129[first] = 129
    over_capacity = full.clone()
    over_capacity[first + 1] = 1
    cases = (
        ("partial", partial),
        ("full", full),
        ("empty", empty),
        ("missing_expert", missing),
        ("count_129", count_129),
        ("over_capacity", over_capacity),
        ("recovery", partial),
    )

    def host_group(counts):
        return counts.cumsum(0).to(dtype) if group_type == 0 else counts

    tensors = tuple(value.to(runtime.device) for value in (hidden, host_group(partial), expert_ids, logical_slots))

    def forward(retained=None):
        return runtime.metadata(
            tensors[0], tensors[1], group_type, tensors[2], tensors[3], allow_padding=True, retained=retained
        )

    stream = torch.npu.Stream(device=runtime.device)
    stream.wait_stream(torch.npu.current_stream(runtime.device))
    with torch.npu.stream(stream):
        for _ in range(2):
            forward()
    stream.synchronize()
    graph = torch.npu.NPUGraph()
    capture_scratch = []
    with torch.npu.graph(graph, stream=stream):
        result = forward(retained=capture_scratch)
    stream.synchronize()
    captured_addresses = tuple(tensor.data_ptr() for tensor in (*tensors, *result, *capture_scratch))
    geometry = f"ep_size={ep_size} capacity={capacity} group_type={group_type} dtype={dtype_name}"
    assert len(capture_scratch) == CAPTURE_SCRATCH_TENSORS, (
        f"{geometry} phase=capture expected {CAPTURE_SCRATCH_TENSORS} retained scratch tensors, "
        f"got {len(capture_scratch)}"
    )
    for index, (case, counts) in enumerate(cases):
        context = f"{geometry} case={case} index={index}"
        current_hidden = hidden + index
        group = host_group(counts)
        with torch.npu.stream(stream):
            tensors[0].copy_(current_hidden)
            tensors[1].copy_(group)
            graph.replay()
        stream.synchronize()
        graph_cpu = _snapshot_metadata(result)
        # Always obtain eager diagnostics for the same input before checking the
        # graph result. A replay validity failure must not hide an eager failure.
        eager_scratch = []
        with torch.npu.stream(stream):
            eager_result = forward(retained=eager_scratch)
        stream.synchronize()
        eager_cpu = _snapshot_metadata(eager_result)
        expected_metadata = route_reference(
            group.tolist(), group_type, experts, slots, capacity, allow_padding=True, max_count=None
        )
        _, source, inverse, valid = expected_metadata
        owners_stable = captured_addresses == tuple(
            tensor.data_ptr() for tensor in (*tensors, *result, *capture_scratch)
        )
        _check_route_case(torch, eager_cpu, graph_cpu, expected_metadata, context=context, owners_stable=owners_stable)
        expected = torch.zeros_like(hidden)
        for destination, source_row in enumerate(source):
            if valid and source_row >= 0:
                expected[destination] = current_hidden[source_row]
        gather = graph_cpu[1]
        actual = torch.zeros_like(current_hidden)
        if valid:
            selected = gather >= 0
            actual[selected] = current_hidden[gather[selected]]
        assert torch.equal(actual, expected), f"{context} phase=graph gathered output mismatch"
        if valid:
            live_rows = int(counts.sum())
            assert torch.equal(actual[inverse][:live_rows], current_hidden[:live_rows]), (
                f"{context} phase=graph inverse recovery mismatch"
            )
            assert torch.equal(actual[live_rows:], torch.zeros_like(actual[live_rows:])), (
                f"{context} phase=graph padding must remain zero"
            )
    print(f"VQ2A8_EP_ROUTE_SUMMARY={geometry} cases={len(cases)} status=passed", flush=True)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for EP route arithmetic and diagnostics; no NPU execution proof."""

import pytest
import torch

from tests.e2e.nightly.test_vq2a8_gs32_ep_routes import _check_metadata, _check_route_case, _snapshot_metadata
from tests.ut.quantization.test_vq2a8_gs32_device_routes import prefill_register_expressions, route_reference

GLOBAL_EXPERTS = 256
ROUTE_CASES = ("partial", "full", "empty", "invalid_count", "count_129", "over_capacity", "recovery")


def metadata_tensors(expected):
    counts, source, inverse, valid = expected
    return (
        torch.tensor(counts, dtype=torch.int64),
        torch.tensor(source if valid else [-1] * len(source), dtype=torch.int64),
        torch.tensor(inverse, dtype=torch.int64),
        torch.tensor([valid], dtype=torch.int32),
        torch.tensor([sum(counts), valid], dtype=torch.int64),
    )


def test_ep_metadata_snapshot_survives_replay_buffer_updates():
    expected = ([2, 1], [1, 2, 0, -1], [2, 0, 1, -1], 1)
    result = metadata_tensors(expected)
    snapshot = _snapshot_metadata(result)
    assert isinstance(snapshot, tuple)
    assert len(snapshot) == len(result)
    for original, saved in zip(result, snapshot, strict=True):
        assert original.data_ptr() != saved.data_ptr()
        original.fill_(99)
    assert _check_metadata(torch, snapshot, expected, context="saved eager output") == []


@pytest.mark.parametrize(
    "expected",
    [
        ([2, 1], [1, 2, 0, -1], [2, 0, 1, -1], 1),
        ([0, 0], [-1] * 4, [-1] * 4, 1),
        ([0, 0], [0] * 4, [-1] * 4, 0),
    ],
    ids=("valid_partial", "valid_empty", "invalid"),
)
def test_ep_metadata_check_accepts_valid_empty_and_invalid_routes(expected):
    assert _check_metadata(torch, metadata_tensors(expected), expected, context="eager") == []


def test_ep_metadata_check_rejects_zero_gather_on_invalid_route():
    expected = ([0, 0], [0] * 4, [-1] * 4, 0)
    result = metadata_tensors(expected)
    result[1].zero_()
    errors = _check_metadata(torch, result, expected, context="invalid replay")
    assert len(errors) == 1
    assert "invalid replay" in errors[0]
    assert "gather" in errors[0]


@pytest.mark.parametrize(
    "field_index,field_name", tuple(enumerate(("physical_counts", "gather", "inverse", "flags", "restore_metadata")))
)
def test_ep_metadata_check_identifies_field_and_route_context(field_index, field_name):
    expected = ([2, 1], [1, 2, 0, -1], [2, 0, 1, -1], 1)
    result = metadata_tensors(expected)
    result[field_index][0] = 99
    context = "ep2 capacity8 prefix partial graph"
    errors = _check_metadata(torch, result, expected, context=context)
    assert len(errors) == 1
    assert context in errors[0]
    assert field_name in errors[0]


def test_ep_metadata_diagnostics_preserve_both_eager_and_graph_failures(capsys):
    expected = ([2, 1], [1, 2, 0, -1], [2, 0, 1, -1], 1)
    eager = metadata_tensors(expected)
    graph = metadata_tensors(expected)
    eager[3].zero_()
    graph[0].zero_()
    with pytest.raises(AssertionError) as error:
        _check_route_case(torch, eager, graph, expected, context="partial", owners_stable=True)
    message = str(error.value)
    assert "partial phase=eager field=flags" in message
    assert "partial phase=graph field=physical_counts" in message
    assert "VQ2A8_EP_ROUTE_CASE=" in capsys.readouterr().out


def test_ep_metadata_diagnostics_reject_capture_address_change():
    expected = ([2, 1], [1, 2, 0, -1], [2, 0, 1, -1], 1)
    result = metadata_tensors(expected)
    with pytest.raises(AssertionError, match="capture input/output/scratch addresses changed"):
        _check_route_case(torch, result, result, expected, context="recovery", owners_stable=False)


@pytest.mark.parametrize("ep_size", (2, 4, 8))
@pytest.mark.parametrize("capacity", (8, 256))
@pytest.mark.parametrize("group_type", (0, 1), ids=("prefix", "counts"))
@pytest.mark.parametrize("case", ROUTE_CASES)
@pytest.mark.parametrize("identity", (False, True), ids=("reversed_generic", "ordered_identity"))
def test_ep_metadata_register_arithmetic_matches_oracle(ep_size, capacity, group_type, case, identity):
    """Check complete EP-local banks and general mappings using CPU arithmetic."""
    local_count = GLOBAL_EXPERTS // ep_size
    logical_count = local_count if identity else GLOBAL_EXPERTS
    first = logical_count - local_count
    experts = list(range(first, logical_count))
    if not identity:
        experts.reverse()
    slots = [-1] * logical_count
    for slot, expert in enumerate(experts):
        slots[expert] = slot
    counts = [0] * logical_count
    counts[first], counts[-1] = 1, 2
    if case in ("full", "over_capacity"):
        counts[first], counts[-1] = min(capacity, 128), max(0, capacity - 128)
    if case == "empty":
        counts = [0] * logical_count
    elif case == "invalid_count":
        counts[first] = -1
    elif case == "count_129":
        counts[first] = 129
    elif case == "over_capacity":
        counts[first + 1] = 1
    groups = counts if group_type == 1 else torch.tensor(counts, dtype=torch.int64).cumsum(0).tolist()
    expected_counts, _, _, valid = route_reference(
        groups, group_type, experts, slots, capacity, allow_padding=True, max_count=None
    )
    # A 129-row expert remains valid when the total fits the row capacity.
    expected_valid = case not in ("invalid_count", "over_capacity") and (case != "count_129" or capacity == 256)
    assert bool(valid) == expected_valid
    actual = prefill_register_expressions(
        groups, group_type, experts, slots, capacity, allow_padding=True, identity=identity
    )
    assert bool(actual["valid"]) == bool(valid)
    assert actual["safe_counts"][: len(experts)].tolist() == expected_counts

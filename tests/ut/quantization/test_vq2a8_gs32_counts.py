# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Merged route metadata count bounds, checked against arbitrary precision sums."""

import random

import pytest

from tests.ut.quantization.test_vq2a8_gs32_device_routes import prefill_register_expressions

INT64_MAX = (1 << 63) - 1


def production_register_arithmetic(counts, rows, allow_padding, group_type=1):
    ids = list(range(len(counts)))
    actual = prefill_register_expressions(
        counts, group_type, ids, ids, rows, allow_padding=allow_padding, identity=True
    )
    launch = actual["launch_counts"][: len(counts)].tolist()
    expected_counts, _ = integer_oracle(counts, rows, allow_padding, group_type)
    expected_launch = expected_counts.copy()
    expected_launch[-1] += rows - sum(expected_counts)
    assert launch == expected_launch
    assert all(value >= 0 for value in launch) and sum(launch) == rows
    return actual["safe_counts"][: len(counts)].tolist(), int(actual["valid"])


def integer_oracle(counts, rows, allow_padding, group_type=1):
    # Python integers do not overflow; this is independent of split-word math.
    if group_type == 0:
        counts = [right - left for left, right in zip([0, *counts], counts)]
    total = sum(counts)
    valid = all(0 <= count <= rows for count in counts)
    valid = valid and (total <= rows if allow_padding else total == rows)
    return (counts if valid else [0] * len(counts)), int(valid)


@pytest.mark.parametrize("groups", (1, 2, 3, 7, 255, 256))
@pytest.mark.parametrize("rows", (0, 1, 8, 128, 129, 2**24 + 1, 2**32 + 3, 2**62, INT64_MAX))
@pytest.mark.parametrize("allow_padding", (False, True))
@pytest.mark.parametrize("group_type", (0, 1))
def test_count_sanitizer_matches_big_integer_oracle(groups, rows, allow_padding, group_type):
    cases = [[0] * groups, [rows] + [0] * (groups - 1), [rows] * groups]
    for first in (-1, -(1 << 63), INT64_MAX):
        cases.append([first] + [0] * (groups - 1))
    if groups > 1:
        cases.extend(([rows - 1, 1] + [0] * (groups - 2), [rows, 1] + [0] * (groups - 2)))
    for counts in cases:
        if group_type == 0:
            # Model signed int64 prefix storage, including wrapped cumulative
            # sums. The independent oracle checks those stored values in Python.
            counts = [((sum(counts[: index + 1]) + (1 << 63)) % (1 << 64)) - (1 << 63) for index in range(groups)]
        assert production_register_arithmetic(counts, rows, allow_padding, group_type) == integer_oracle(
            counts, rows, allow_padding, group_type
        )


def test_count_sanitizer_random_extremes_do_not_wrap_into_valid_routes():
    generator = random.Random(95032)
    for _ in range(200):
        rows = generator.choice((129, 2**32 + 7, 2**62 + 1, INT64_MAX))
        counts = [
            generator.choice((0, 1, -1, -(1 << 63), INT64_MAX, rows, generator.randrange(rows)))
            for _ in range(generator.randint(1, 256))
        ]
        allow_padding = bool(generator.randrange(2))
        assert production_register_arithmetic(counts, rows, allow_padding) == integer_oracle(
            counts, rows, allow_padding
        )

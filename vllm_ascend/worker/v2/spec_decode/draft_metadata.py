# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


def active_draft_request_count(speculator: Any) -> int:
    """Return the request count prepared for the draft replay in flight.

    Falls back to the live batch when no proposal published a count, so eager
    and non-replay paths keep reading the batch they are about to build for.
    """
    num_reqs = getattr(speculator, "_draft_metadata_num_reqs", None)
    if num_reqs is None:
        num_reqs = speculator.input_batch.num_reqs
    return num_reqs


@contextmanager
def draft_metadata_request_count(speculator: Any, num_reqs: int, *, reset_fia_lengths: bool = True) -> Iterator[None]:
    """Publish the prepared request count for the draft replay in flight.

    ``reset_fia_lengths`` keeps the per-proposal host-length cache that DFlash and
    DSpark fill through ``prepare_draft_fia_lengths()``. Replay paths that only
    need the count pass ``False``, so they do not allocate an unused cache.
    """
    previous_count = getattr(speculator, "_draft_metadata_num_reqs", None)
    speculator._draft_metadata_num_reqs = num_reqs
    previous_lengths = None
    if reset_fia_lengths:
        previous_lengths = getattr(speculator, "_proposal_host_lengths", None)
        speculator._proposal_host_lengths = {}
    try:
        yield
    finally:
        speculator._draft_metadata_num_reqs = previous_count
        if reset_fia_lengths:
            speculator._proposal_host_lengths = previous_lengths

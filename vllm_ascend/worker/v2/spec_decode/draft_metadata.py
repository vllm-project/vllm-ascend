# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


@contextmanager
def draft_metadata_request_count(speculator: Any, num_reqs: int) -> Iterator[None]:
    """Share the live request count and FIA lengths across builds within one proposal."""
    previous_count = getattr(speculator, "_draft_metadata_num_reqs", None)
    previous_lengths = getattr(speculator, "_proposal_host_lengths", None)
    speculator._draft_metadata_num_reqs = num_reqs
    speculator._proposal_host_lengths = {}
    try:
        yield
    finally:
        speculator._draft_metadata_num_reqs = previous_count
        speculator._proposal_host_lengths = previous_lengths


def active_draft_request_count(speculator: Any, fallback: int) -> int:
    """Request count published by the proposal in flight, or the fallback outside one."""
    count = getattr(speculator, "_draft_metadata_num_reqs", None)
    return fallback if count is None else count

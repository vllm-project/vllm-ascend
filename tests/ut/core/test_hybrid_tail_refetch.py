# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vllm_ascend.core.recompute_scheduler import RecomputeScheduler


class MooncakePullConnector:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def get_num_new_matched_tokens(self, request, prefix):
        request.kv_transfer_params["num_computed_tokens"] = prefix
        self.calls.append(prefix)
        return self.result


@pytest.mark.parametrize(
    "case", ["full", "last", "virtual", "missing", "empty", "partial", "other", "common", "short", "sync", "defer"]
)
def test_refetch_requires_one_complete_remote_block(case):
    params = dict(
        do_remote_prefill=True,
        remote_host="host",
        remote_port=1,
        remote_engine_id="p",
        remote_request_id="r",
        remote_block_ids=[[1, 2]],
        num_computed_tokens=32,
    )
    if case == "missing":
        del params["remote_request_id"]
    if case == "empty":
        params["remote_block_ids"] = []
    params["do_virtual"] = case == "virtual"
    request = SimpleNamespace(num_prompt_tokens=33 if case == "last" else 32, kv_transfer_params=params)
    result = {"short": (15, True), "sync": (16, False), "defer": (None, False)}.get(case, (16, True))
    connector = MooncakePullConnector(result)
    state = SimpleNamespace(block_size=16, connector=Mock() if case == "other" else connector)
    ok = RecomputeScheduler._can_refetch_hybrid_tail(
        state, request, 31 if case == "partial" else 32, 32 if case == "common" else 0
    )
    assert ok == (case in ("full", "last"))
    assert connector.calls == ([16] if case in ("full", "last", "short", "sync", "defer") else [])
    assert params["num_computed_tokens"] == (16 if ok else 32)

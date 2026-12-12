# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import DraftTokenIds

from tests.ut.spec_decode.test_gaad import FakeManager, ids, make_request
from vllm_ascend.patch.platform import patch_gaad

FORCED = ids('{"a":')
make_req = lambda req_id, **kw: make_request(template='{"a":', req_id=req_id, max_tokens=64, **kw)


def make_scheduler(requests: dict[str, Any], gaad: dict[str, Any] | None) -> Any:
    sched: Any = object.__new__(Scheduler)
    sched.__dict__.update(requests=requests, structured_output_manager=FakeManager(), num_spec_tokens=4)
    sched.vllm_config = SimpleNamespace(additional_config=None if gaad is None else {"gaad": gaad})
    sched.scheduler_config = SimpleNamespace(async_scheduling=False)
    return sched


def test_patch_is_idempotent_and_delegates_without_gaad():
    assert getattr(Scheduler, patch_gaad._PATCHED_ATTR)
    orig_update, orig_bitmask = Scheduler.update_draft_token_ids, Scheduler.get_grammar_bitmask
    patch_gaad._patch_scheduler_for_gaad()
    assert Scheduler.update_draft_token_ids is orig_update and Scheduler.get_grammar_bitmask is orig_bitmask

    requests = {"s": make_req("s")}
    scheduler = make_scheduler(requests, gaad=None)
    scheduler.update_draft_token_ids(DraftTokenIds(["s"], [[ord("{"), ord("x")]]))
    assert scheduler.structured_output_manager.trim_calls == [("s", [ord("{"), ord("x")])]
    assert requests["s"].spec_token_ids == [ord("{")]


def test_gaad_plans_eligible_structured_rows_and_falls_back_for_ineligible():
    reqs = {"s": make_req("s"), "ineligible": make_req("ineligible", logprobs=1), "p": make_req("p", structured=False)}
    reqs["chunk"] = make_req("chunk", is_prefill_chunk=True, spec=[1, 2])
    scheduler = make_scheduler(reqs, gaad={"draft_tokens": 1})
    scheduler.update_draft_token_ids(
        DraftTokenIds(["s", "ineligible", "p", "chunk"], [[ord("{"), ord("x")], [ord("{"), ord("x")], [-1, -1], [9]])
    )
    assert reqs["s"].spec_token_ids == FORCED[:4] and reqs["ineligible"].spec_token_ids == [ord("{")]
    assert reqs["p"].spec_token_ids == [-1, -1] and reqs["chunk"].spec_token_ids == []
    assert scheduler.structured_output_manager.trim_calls == [("ineligible", [ord("{"), ord("x")])]


@pytest.mark.parametrize("gaad_cfg,expect_forced", [({}, True), ({"mode": "lossless"}, False)])
def test_bitmask_fast_and_lossless_modes(gaad_cfg, expect_forced):
    requests = {"s": make_req("s")}
    scheduler = make_scheduler(requests, gaad=gaad_cfg)
    scheduler.update_draft_token_ids(DraftTokenIds(["s"], [[ord("{")]]))
    row = requests["s"].spec_token_ids
    assert row == FORCED[:4]
    mask: Any = np.full((5, 4), -1, dtype=np.int32)
    scheduler.structured_output_manager.grammar_bitmask = lambda reqs, req_ids, spec: mask
    sched_out = SimpleNamespace(
        has_structured_output_requests=True, num_scheduled_tokens={"s": 5}, scheduled_spec_decode_tokens={"s": row}
    )
    out = scheduler.get_grammar_bitmask(sched_out)
    words: Any = mask.view(np.uint32)
    if expect_forced:
        assert out.structured_output_request_ids == ["s"] and words[4].all()
        for slot, token in enumerate(row):
            assert int(np.count_nonzero(words[slot])) == 1 and words[slot, token >> 5] == np.uint32(1 << (token & 31))
    else:
        assert words.all()

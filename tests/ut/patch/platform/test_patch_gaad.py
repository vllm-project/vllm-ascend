# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace

import numpy as np
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import DraftTokenIds

from vllm_ascend.patch.platform import patch_gaad

FORCED = [ord(c) for c in '{"a":']


class ForcedMatcher:
    """Forces '{"a":' and then terminates."""

    def __init__(self, pos=0):
        self.pos = pos

    def accept_token(self, token):
        if self.pos < len(FORCED) and token == FORCED[self.pos]:
            self.pos += 1
            return True
        return False

    def rollback(self, n):
        self.pos -= n

    def is_terminated(self):
        return self.pos >= len(FORCED)

    def find_jump_forward_string(self):
        return "".join(map(chr, FORCED[self.pos :]))

    def fork(self):
        return ForcedMatcher(self.pos)


class Manager:
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False: [ord(c) for c in text])

    def __init__(self) -> None:
        self.trim_calls: list[tuple[str, list[int]]] = []

    def _get_constraint_bounds(self, request, spec_tokens):
        return SimpleNamespace(constraint_start=0)

    def trim_spec_tokens(self, request, spec_tokens):
        self.trim_calls.append((request.request_id, list(spec_tokens)))
        return spec_tokens[:1]


def make_request(req_id, structured=True, logprobs=None, is_prefill_chunk=False, spec_token_ids=None):
    matcher = ForcedMatcher()
    return SimpleNamespace(
        request_id=req_id,
        use_structured_output=structured,
        is_prefill_chunk=is_prefill_chunk,
        is_finished=lambda: False,
        num_output_placeholders=0,
        structured_output_request=SimpleNamespace(
            grammar=SimpleNamespace(matcher=matcher, is_terminated=matcher.is_terminated)
        ),
        sampling_params=SimpleNamespace(
            logprobs=logprobs, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0
        ),
        max_tokens=64,
        num_output_tokens=1,
        spec_token_ids=[] if spec_token_ids is None else list(spec_token_ids),
        all_token_ids=[1],
    )


def make_scheduler(requests, gaad):
    scheduler = object.__new__(Scheduler)
    scheduler.requests = requests
    scheduler.structured_output_manager = Manager()
    scheduler.num_spec_tokens = 4
    scheduler.vllm_config = SimpleNamespace(additional_config=None if gaad is None else {"gaad": gaad})
    scheduler.scheduler_config = SimpleNamespace(async_scheduling=False)
    return scheduler


def test_patch_is_idempotent():
    assert getattr(Scheduler, patch_gaad._PATCHED_ATTR)
    patched_update = Scheduler.update_draft_token_ids
    patched_bitmask = Scheduler.get_grammar_bitmask
    patch_gaad._patch_scheduler_for_gaad()
    assert Scheduler.update_draft_token_ids is patched_update
    assert Scheduler.get_grammar_bitmask is patched_bitmask


def test_without_gaad_delegates_to_upstream_trim_spec_tokens():
    requests = {"s": make_request("s")}
    scheduler = make_scheduler(requests, gaad=None)
    scheduler.update_draft_token_ids(DraftTokenIds(["s"], [[ord("{"), ord("x")]]))
    assert scheduler.structured_output_manager.trim_calls == [("s", [ord("{"), ord("x")])]
    assert requests["s"].spec_token_ids == [ord("{")]


def test_gaad_plans_eligible_structured_rows_and_falls_back_for_ineligible():
    requests = {
        "s": make_request("s"),
        "ineligible": make_request("ineligible", logprobs=1),
        "p": make_request("p", structured=False),
        "chunk": make_request("chunk", is_prefill_chunk=True, spec_token_ids=[1, 2]),
    }
    scheduler = make_scheduler(requests, gaad={"draft_tokens": 1})
    scheduler.update_draft_token_ids(
        DraftTokenIds(
            ["s", "ineligible", "p", "chunk"],
            [[ord("{"), ord("x")], [ord("{"), ord("x")], [-1, -1], [9]],
        )
    )
    assert requests["s"].spec_token_ids == FORCED[:4]
    assert requests["ineligible"].spec_token_ids == [ord("{")]
    assert requests["p"].spec_token_ids == [-1, -1]
    assert requests["chunk"].spec_token_ids == []
    assert scheduler.structured_output_manager.trim_calls == [("ineligible", [ord("{"), ord("x")])]


def test_fast_mode_forces_grammar_slots_in_the_bitmask():
    requests = {"s": make_request("s")}
    scheduler = make_scheduler(requests, gaad={})
    scheduler.update_draft_token_ids(DraftTokenIds(["s"], [[ord("{")]]))
    row = requests["s"].spec_token_ids
    assert row == FORCED[:4]
    mask = np.full((5, 4), -1, dtype=np.int32)
    scheduler.structured_output_manager.grammar_bitmask = lambda reqs, req_ids, spec: mask
    scheduler_output = SimpleNamespace(
        has_structured_output_requests=True,
        num_scheduled_tokens={"s": 5},
        scheduled_spec_decode_tokens={"s": row},
    )
    output = scheduler.get_grammar_bitmask(scheduler_output)
    assert output.structured_output_request_ids == ["s"]
    words = mask.view(np.uint32)
    for slot, token in enumerate(row):
        assert int(np.count_nonzero(words[slot])) == 1
        assert words[slot, token >> 5] == np.uint32(1 << (token & 31))
    assert words[4].all()  # the bonus row keeps the grammar's mask


def test_lossless_mode_keeps_the_bitmask():
    requests = {"s": make_request("s")}
    scheduler = make_scheduler(requests, gaad={"mode": "lossless"})
    scheduler.update_draft_token_ids(DraftTokenIds(["s"], [[ord("{")]]))
    mask = np.full((5, 4), -1, dtype=np.int32)
    scheduler.structured_output_manager.grammar_bitmask = lambda reqs, req_ids, spec: mask
    scheduler_output = SimpleNamespace(
        has_structured_output_requests=True,
        num_scheduled_tokens={"s": 5},
        scheduled_spec_decode_tokens={"s": requests["s"].spec_token_ids},
    )
    scheduler.get_grammar_bitmask(scheduler_output)
    assert mask.view(np.uint32).all()

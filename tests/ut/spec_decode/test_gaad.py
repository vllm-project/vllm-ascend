# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grammar-as-a-Drafter: planner, config and runner helpers (CPU)."""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any, Literal, NamedTuple

import numpy as np
import pytest
import torch
from vllm.config.speculative import SpeculativeConfig

from vllm_ascend.ascend_config import _validate_gaad_config
from vllm_ascend.gaad import planner as gp
from vllm_ascend.gaad.gaad_config import SUPPORTED_GAAD_METHODS, GaadConfig

FREE = "*"
CHAR_TOK: Any = SimpleNamespace(encode=lambda text, add_special_tokens=False: [ord(c) for c in text])
E, M, G = gp.DRAFT_FLAG_EMPTY, gp.DRAFT_FLAG_MODEL, gp.DRAFT_FLAG_GRAMMAR
ids = lambda text: [ord(c) for c in text]


class TemplateMatcher:
    """1-char grammar (id = ``ord(c)``) or explicit token-id sequence; ``*`` accepts a digit."""

    def __init__(self, template: str | Sequence[int], pos: int = 0):
        self.template, self.pos = template, pos

    def accept_token(self, token: int) -> bool:
        if self.pos >= len(self.template):
            return False
        slot = self.template[self.pos]
        if isinstance(slot, str):
            ok = (0 <= token <= 0x10FFFF and chr(token).isdigit()) if slot == FREE else token == ord(slot)
        else:
            ok = token == slot
        self.pos += int(ok)
        return ok

    def rollback(self, n: int) -> None:
        self.pos -= n

    def is_terminated(self) -> bool:
        return self.pos >= len(self.template)

    def find_jump_forward_string(self) -> str:
        if isinstance(self.template, str):
            return self.template[self.pos :].split(FREE, 1)[0]
        return "jump" if not self.pos else ""

    def fork(self) -> TemplateMatcher:
        return TemplateMatcher(self.template, self.pos)


class FakeManager:
    def __init__(self, constraint_start: int = 0, backend: Any = None, tokenizer: Any = None):
        self.constraint_start, self.backend = constraint_start, backend
        self.tokenizer: Any = CHAR_TOK if tokenizer is None else tokenizer
        self.trim_calls: list[tuple[str, list[int]]] = []
        self.grammar_bitmask: Any = None

    def _get_constraint_bounds(self, request: Any, spec_tokens: Any) -> SimpleNamespace:
        return SimpleNamespace(constraint_start=self.constraint_start)

    def trim_spec_tokens(self, request: Any, spec_tokens: list[int]) -> list[int]:
        self.trim_calls.append((request.request_id, list(spec_tokens)))
        return spec_tokens[:1]


def make_request(template: str | Sequence[int] = '{"a":*}', pos: int = 0, spec: str | Sequence[int] = "", **kw: Any):
    m = TemplateMatcher(template, pos)
    g = kw.pop("grammar", SimpleNamespace(matcher=m, is_terminated=m.is_terminated))
    p = SimpleNamespace(logprobs=kw.pop("logprobs", None), presence_penalty=0.0, frequency_penalty=0.0)
    p.repetition_penalty = kw.pop("repetition_penalty", 1.0)
    req = SimpleNamespace(request_id=kw.pop("req_id", "r"), use_structured_output=kw.pop("structured", True))
    req.__dict__.update(is_finished=lambda: False, is_prefill_chunk=False, num_output_placeholders=0, max_tokens=100)
    req.__dict__.update(num_output_tokens=1, structured_output_request=SimpleNamespace(grammar=g), sampling_params=p)
    spec_ids = ids(spec) if isinstance(spec, str) else list(spec)
    req.__dict__.update({"spec_token_ids": spec_ids, "all_token_ids": ids("x")} | kw)
    return req


def make_vllm_config(num_spec: int = 8, async_sched: bool = False, **spec_kw: Any) -> Any:
    sc = object.__new__(SpeculativeConfig) if num_spec else None
    if sc is not None:
        sc.__dict__.update(method="mtp", custom_method=None, num_speculative_tokens=num_spec)
        sc.__dict__.update(num_speculative_tokens_per_batch_size=None, draft_sample_method="greedy")
        sc.__dict__.update({"rejection_sample_method": "standard"} | spec_kw)
    return SimpleNamespace(speculative_config=sc, scheduler_config=SimpleNamespace(async_scheduling=async_sched))


@pytest.mark.parametrize(
    "draft,template,pos,width,expected",
    [
        (ids("{"), '{"a":*}', 0, 5, (ids('{"a":'), [G] * 5)),
        (ids("7"), '{"a":*}', 5, 3, (ids("7}"), [M, G])),
        (ids("{x"), '{"a":*}', 0, 4, (ids('{"a"'), [G] * 4)),
        (ids("x5"), '{"a":*}', 5, 3, ([], [])),
        ([], '"a":*}', 0, 8, (ids('"a":'), [G] * 4)),
        ([ord("{"), -1, ord('"')], '{"a":*}', 0, 2, (ids('{"'), [G] * 2)),
    ],
)
def test_plan_draft_row(draft, template, pos, width, expected):
    assert gp.plan_draft_row(draft, gp.GrammarCursor(TemplateMatcher(template, pos), CHAR_TOK), width) == expected


def test_cursor_rollback_rejected_jump_and_pad():
    c = gp.GrammarCursor(TemplateMatcher('{"a":*}'), CHAR_TOK)
    gp.plan_draft_row(ids("{"), c, 6)
    c.rollback()
    assert c._matcher.pos == 0
    bad_tok = SimpleNamespace(encode=lambda text, add_special_tokens=False: [ord("?")])
    assert gp.GrammarCursor(TemplateMatcher('{"a":*}'), bad_tok).forced_next() is None

    for tokens, flags, width, exp in (
        (ids("ab"), [G, M], 4, (ids("abbb"), [G, M, E, E])),
        ([], [], 2, (ids("zz"), [E, E])),
    ):
        gp.pad_draft_row(tokens, flags, width, filler=ord("z"))
        assert (tokens, flags) == exp


def test_drafter_planning_and_ineligible_skips():
    req, req_cap = make_request(pos=5, spec="7"), make_request(spec="", max_tokens=4, num_output_tokens=1)
    assert gp.GrammarDrafter(4, fast=True, structured_output_manager=FakeManager()).plan(req)
    assert req.spec_token_ids == ids("7}}}") and req.structured_output_request.grammar.matcher.pos == 5
    assert gp.GrammarDrafter(8, fast=True, structured_output_manager=FakeManager()).plan(req_cap)
    assert req_cap.spec_token_ids == ids('{"')
    no_fork = SimpleNamespace(find_jump_forward_string=lambda: "{", is_terminated=lambda: False)
    for kw in (
        {"is_prefill_chunk": True},
        {"grammar": object()},
        {"grammar": SimpleNamespace(matcher=no_fork, is_terminated=no_fork.is_terminated)},
        {"pos": 7},
        {"logprobs": 1},
        {"repetition_penalty": 1.1},
        {"max_tokens": 2, "num_output_tokens": 1},
        {"constraint_start": 1},
    ):
        case: dict[str, Any] = dict(kw)
        start = case.pop("constraint_start", 0)
        r = make_request(spec="{", **case)
        assert not gp.GrammarDrafter(4, fast=True, structured_output_manager=FakeManager(start)).plan(r)
        assert r.spec_token_ids == ids("{")


def test_bitmask_forcing_fast_prefix_lossless_and_oob():
    mk = lambda w, fast=True, mgr=None: gp.GrammarDrafter(w, fast=fast, structured_output_manager=mgr or FakeManager())
    bitmask = lambda n, vocab=256: np.full((n, vocab // 32), -1, dtype=np.int32)
    allowed = lambda row: [
        t for t in range(row.size * 32) if row.view(np.uint32)[t >> 5] >> np.uint32(t & 31) & np.uint32(1)
    ]

    d3, req = mk(3), make_request(pos=4, spec="")
    d3.plan(req)
    assert req.spec_token_ids == ids(":::")
    mask = bitmask(8)
    assert d3.force_grammar_slots(mask, ["other", "r"], {"r": req.spec_token_ids}) == 1
    assert allowed(mask[4]) == [ord(":")] and all(mask[i].view(np.uint32).all() for i in (0, 1, 2, 3, 5, 6, 7))

    d4, mask = mk(4), bitmask(5)
    d4.plan(make_request(spec=""))
    assert d4.force_grammar_slots(mask, ["r"], {"r": ids('{"')}) == 2
    assert allowed(mask[1]) == [ord('"')] and mask[2].view(np.uint32).all()
    assert d4.force_grammar_slots(bitmask(5), ["r"], {"r": ids("{x")}) == 0
    d4.begin_round()
    assert d4.force_grammar_slots(bitmask(5), ["r"], {"r": ids('{"')}) == 0

    ll, req_ll, mask_ll = mk(4, fast=False), make_request(spec=""), bitmask(5)
    ll.plan(req_ll)
    assert ll.force_grammar_slots(mask_ll, ["r"], {"r": req_ll.spec_token_ids}) == 0 and mask_ll.view(np.uint32).all()

    forced = [ord(":"), -1, 256, 110]
    tok_oob = SimpleNamespace(encode=lambda text, add_special_tokens=False: list(forced))
    d_oob = mk(4, mgr=FakeManager(backend=SimpleNamespace(vocab_size=100), tokenizer=tok_oob))
    req_oob, mask_oob = make_request(template=forced, spec=""), bitmask(5, vocab=128)
    orig = mask_oob.copy()
    assert d_oob.plan(req_oob) and req_oob.spec_token_ids == forced
    assert d_oob.force_grammar_slots(mask_oob, ["r"], {"r": req_oob.spec_token_ids}) == 1
    assert allowed(mask_oob[0]) == [ord(":")] and all(np.array_equal(mask_oob[i], orig[i]) for i in (1, 2, 3, 4))


def test_gaad_config_parse_and_validation(monkeypatch):
    import vllm_ascend.ascend_config as ascend_config_mod
    from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily

    assert GaadConfig.from_vllm_config(SimpleNamespace(additional_config={})) is None
    assert GaadConfig.from_vllm_config(None) is None
    cfg = GaadConfig.from_vllm_config(SimpleNamespace(additional_config={"gaad": {}}))
    assert cfg is not None and cfg.fast and cfg.num_draft_tokens(8) == 8
    cfg_ll = GaadConfig(draft_tokens=3, mode="lossless")
    assert not cfg_ll.fast and cfg_ll.num_draft_tokens(8) == 3
    for bad in ({"draft_tokens": 0}, {"draft_tokens": True}, {"mode": "greedy"}, {"draft_tokens": "3"}, {"unknown": 1}):
        with pytest.raises(ValueError):
            GaadConfig(**bad)

    vc = make_vllm_config(async_sched=True)
    _validate_gaad_config(GaadConfig(draft_tokens=3), vc)
    assert vc.scheduler_config.async_scheduling is False
    for method in SUPPORTED_GAAD_METHODS:
        _validate_gaad_config(GaadConfig(draft_tokens=3), make_vllm_config(method=method))

    bad_m = ("dflash", "dflash2", "dspark", "ngram", "ngram_gpu", "suffix", "draft_model", "extract_hidden_states")
    bad_cases: list[tuple[str | None, str | None, str]] = [*((m, None, m) for m in bad_m), (None, None, "None")]
    bad_cases.append(("mtp", "custom_mtp", "custom_mtp"))
    for bad_method, custom, expected in bad_cases:
        with pytest.raises(ValueError, match=expected) as exc_info:
            _validate_gaad_config(GaadConfig(draft_tokens=3), make_vllm_config(method=bad_method, custom_method=custom))
        assert "mtp" in str(exc_info.value)

    modes: tuple[Literal["fast", "lossless"], ...] = ("fast", "lossless")
    invalid: list[tuple[GaadConfig, dict[str, Any], str]] = [
        (GaadConfig(), {"num_spec": 0}, "speculative decoding"),
        (GaadConfig(draft_tokens=9), {"num_spec": 8}, "must not exceed"),
        (GaadConfig(), {"num_speculative_tokens_per_batch_size": [(1, 16, 3)]}, "per_batch_size"),
    ]
    for m in modes:
        invalid.append((GaadConfig(draft_tokens=3, mode=m), {"draft_sample_method": "probabilistic"}, "draft_logits"))
        invalid.append((GaadConfig(draft_tokens=3, mode=m), {"rejection_sample_method": "synthetic"}, "EMPTY"))
    for gaad, kw, match in invalid:
        with pytest.raises(ValueError, match=match):
            _validate_gaad_config(gaad, make_vllm_config(**kw))

    compat = lambda: SimpleNamespace(device_adaptor_family=DeviceAdaptorFamily.COMPATIBILITY)
    monkeypatch.setattr(ascend_config_mod, "get_current_hardware_profile", compat)
    with pytest.raises(ValueError, match="Atlas 300I DUO"):
        _validate_gaad_config(GaadConfig(draft_tokens=3), make_vllm_config())


def test_runner_draft_buffer_and_step_cap(monkeypatch):
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    real_from_numpy = torch.from_numpy
    seen: list[torch.dtype] = []

    def record(arr: Any) -> torch.Tensor:
        t = real_from_numpy(arr)
        if t.ndim == 2:
            seen.append(t.dtype)
        return t

    monkeypatch.setattr(torch, "from_numpy", record)
    for dtype in (torch.int64, torch.int32):
        seen.clear()
        runner: Any = SimpleNamespace(req_states=SimpleNamespace(draft_tokens=torch.full((4, 3), 7, dtype=dtype)))
        NPUModelRunner._write_scheduled_draft_tokens(
            runner, ["a", "b", "c", "u"], np.array([2, 0, 3, 1]), {"a": [1, 2, 3], "b": [], "c": [5], "u": [-1, -1, -1]}
        )
        expected = [[7, 7, 7], [7, 7, 7], [1, 2, 3], [5, -1, -1]]
        assert seen == [dtype] and runner.req_states.draft_tokens.dtype == dtype
        assert runner.req_states.draft_tokens.tolist() == expected
        NPUModelRunner._write_scheduled_draft_tokens(runner, ["b", "u"], np.array([0, 1]), {"b": [], "u": [-1, -1, -1]})
        assert runner.req_states.draft_tokens.tolist() == expected

    class State(NamedTuple):
        num_spec_tokens_to_schedule: int

    for draft_tokens, scheduled, exp_steps in ((3, 8, 3), (3, 2, 2), (None, 8, 8)):
        runner = SimpleNamespace(gaad_draft_tokens=draft_tokens, execute_model_state=State(scheduled))
        NPUModelRunner._cap_gaad_draft_steps(runner)
        assert runner.execute_model_state.num_spec_tokens_to_schedule == exp_steps
    uninit = NPUModelRunner.__new__(NPUModelRunner)
    uninit._cap_gaad_draft_steps()
    assert getattr(uninit, "execute_model_state", None) is None

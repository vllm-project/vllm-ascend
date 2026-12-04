# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grammar-as-a-Drafter: planner, config and runner helpers (CPU)."""

from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pytest
import torch
from vllm.config.speculative import SpeculativeConfig

from vllm_ascend.ascend_config import _validate_gaad_config
from vllm_ascend.gaad.gaad_config import SUPPORTED_GAAD_METHODS, GaadConfig
from vllm_ascend.gaad.planner import (
    DRAFT_FLAG_EMPTY,
    DRAFT_FLAG_GRAMMAR,
    DRAFT_FLAG_MODEL,
    GrammarCursor,
    GrammarDrafter,
    pad_draft_row,
    plan_draft_row,
)

FREE = "*"


class TemplateMatcher:
    """A grammar over one-character tokens (token id = ``ord(char)``).

    A template character must appear as is; ``*`` accepts one digit.
    """

    def __init__(self, template: str, pos: int = 0):
        self.template = template
        self.pos = pos

    def _ok(self, token: int) -> bool:
        if self.pos >= len(self.template):
            return False
        slot = self.template[self.pos]
        return chr(token).isdigit() if slot == FREE else token == ord(slot)

    def accept_token(self, token: int) -> bool:
        if not self._ok(token):
            return False
        self.pos += 1
        return True

    def rollback(self, num_tokens: int) -> None:
        self.pos -= num_tokens

    def is_terminated(self) -> bool:
        return self.pos >= len(self.template)

    def find_jump_forward_string(self) -> str:
        rest = self.template[self.pos :]
        return rest.split(FREE, 1)[0]

    def fork(self) -> "TemplateMatcher":
        return TemplateMatcher(self.template, self.pos)


class CharTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]


def ids(text: str) -> list[int]:
    return [ord(c) for c in text]


def cursor(template: str, pos: int = 0) -> GrammarCursor:
    return GrammarCursor(TemplateMatcher(template, pos), CharTokenizer())


# ------------------------------------------------------------------ planner


def test_plan_fills_the_row_with_forced_tokens_after_the_model_draft():
    # '{"a":' is forced, then a digit, then '}'.
    tokens, flags = plan_draft_row(ids("{"), cursor('{"a":*}'), 5)
    assert tokens == ids('{"a":')
    assert flags == [DRAFT_FLAG_GRAMMAR] * 5


def test_plan_flags_model_drafts_at_free_positions():
    tokens, flags = plan_draft_row(ids("7"), cursor('{"a":*}', pos=5), 3)
    assert tokens == ids("7}")
    assert flags == [DRAFT_FLAG_MODEL, DRAFT_FLAG_GRAMMAR]


def test_plan_cuts_the_model_draft_at_a_disagreement():
    # The drafter writes 'x' where the grammar forces '"'; the forced run takes over.
    tokens, flags = plan_draft_row(ids("{x"), cursor('{"a":*}'), 4)
    assert tokens == ids('{"a"')
    assert flags == [DRAFT_FLAG_GRAMMAR] * 4


def test_plan_cuts_a_grammar_invalid_model_draft_at_a_free_position():
    tokens, flags = plan_draft_row(ids("x5"), cursor('{"a":*}', pos=5), 3)
    assert tokens == []
    assert flags == []


def test_plan_stops_at_a_free_position_without_a_model_draft():
    tokens, flags = plan_draft_row([], cursor('"a":*}'), 8)
    assert tokens == ids('"a":')
    assert flags == [DRAFT_FLAG_GRAMMAR] * 4


def test_plan_ignores_padding_and_respects_the_width():
    tokens, _ = plan_draft_row([ord("{"), -1, ord('"')], cursor('{"a":*}'), 2)
    assert tokens == ids('{"')


def test_cursor_rollback_restores_the_matcher():
    c = cursor('{"a":*}')
    plan_draft_row(ids("{"), c, 6)
    c.rollback()
    assert c._matcher.pos == 0


def test_cursor_forces_nothing_when_the_jump_encoding_is_rejected():
    class SplitTokenizer(CharTokenizer):
        def encode(self, text, add_special_tokens=False):
            return [ord("?")]

    c = GrammarCursor(TemplateMatcher('{"a":*}'), SplitTokenizer())
    assert c.forced_next() is None


def test_pad_repeats_the_last_token_as_empty_slots():
    tokens, flags = ids("ab"), [DRAFT_FLAG_GRAMMAR, DRAFT_FLAG_MODEL]
    pad_draft_row(tokens, flags, 4, filler=ord("z"))
    assert tokens == ids("abbb")
    assert flags == [DRAFT_FLAG_GRAMMAR, DRAFT_FLAG_MODEL, DRAFT_FLAG_EMPTY, DRAFT_FLAG_EMPTY]

    tokens, flags = [], []
    pad_draft_row(tokens, flags, 2, filler=ord("z"))
    assert tokens == ids("zz")
    assert flags == [DRAFT_FLAG_EMPTY] * 2


# ------------------------------------------------------------------ drafter


class FakeGrammar:
    def __init__(self, matcher):
        self.matcher = matcher

    def is_terminated(self):
        return self.matcher.is_terminated()


class FakeManager:
    tokenizer: Any = CharTokenizer()

    def __init__(self, constraint_start=0):
        self.constraint_start = constraint_start

    def _get_constraint_bounds(self, request, spec_tokens):
        return SimpleNamespace(constraint_start=self.constraint_start)


def make_params(**kwargs):
    params = dict(logprobs=None, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0)
    params.update(kwargs)
    return SimpleNamespace(**params)


def make_request(template='{"a":*}', pos=0, spec="", req_id="r", max_tokens=100, num_output_tokens=1, **kwargs):
    grammar = kwargs.pop("grammar", FakeGrammar(TemplateMatcher(template, pos)))
    return SimpleNamespace(
        request_id=req_id,
        is_prefill_chunk=kwargs.pop("is_prefill_chunk", False),
        num_output_placeholders=0,
        structured_output_request=SimpleNamespace(grammar=grammar),
        sampling_params=kwargs.pop("sampling_params", make_params()),
        max_tokens=max_tokens,
        num_output_tokens=num_output_tokens,
        spec_token_ids=ids(spec),
        all_token_ids=ids("x"),
    )


def test_drafter_plans_and_pads_the_row():
    drafter = GrammarDrafter(4, fast=True, structured_output_manager=FakeManager())
    request = make_request(pos=5, spec="7")
    assert drafter.plan(request)
    assert request.spec_token_ids == ids("7}}}")
    # The grammar's own state is untouched.
    assert request.structured_output_request.grammar.matcher.pos == 5


def test_drafter_row_width_leaves_room_for_the_bonus_token():
    drafter = GrammarDrafter(8, fast=True, structured_output_manager=FakeManager())
    request = make_request(spec="", max_tokens=4, num_output_tokens=1)
    assert drafter.plan(request)
    assert request.spec_token_ids == ids('{"')


@pytest.mark.parametrize(
    "kwargs,manager",
    [
        ({"is_prefill_chunk": True}, FakeManager()),
        ({"grammar": object()}, FakeManager()),  # compiling (Future) or not xgrammar
        (
            {
                "grammar": FakeGrammar(
                    SimpleNamespace(find_jump_forward_string=lambda: "{", is_terminated=lambda: False)
                )
            },
            FakeManager(),
        ),  # matcher missing fork
        ({"pos": 7}, FakeManager()),  # terminated
        ({"sampling_params": make_params(logprobs=1)}, FakeManager()),
        ({"sampling_params": make_params(repetition_penalty=1.1)}, FakeManager()),
        ({"max_tokens": 2, "num_output_tokens": 1}, FakeManager()),
        ({}, FakeManager(constraint_start=1)),  # still reasoning
    ],
)
def test_drafter_skips_ineligible_requests(kwargs, manager):
    drafter = GrammarDrafter(4, fast=True, structured_output_manager=manager)
    request = make_request(spec="{", **kwargs)
    assert not drafter.plan(request)
    assert request.spec_token_ids == ids("{")


def bitmask(num_rows, vocab=256):
    return np.full((num_rows, vocab // 32), -1, dtype=np.int32)


def allowed(row):
    words = row.view(np.uint32)
    return [t for t in range(words.size * 32) if words[t >> 5] >> np.uint32(t & 31) & np.uint32(1)]


def test_fast_mode_forces_only_grammar_slots():
    drafter = GrammarDrafter(3, fast=True, structured_output_manager=FakeManager())
    request = make_request(pos=4, spec="", req_id="r")  # ':' forced, then a free digit
    drafter.plan(request)
    assert request.spec_token_ids == ids(":::")  # ':' then two EMPTY pads
    mask = bitmask(2 * 4)
    num = drafter.force_grammar_slots(mask, ["other", "r"], {"r": request.spec_token_ids})
    assert num == 1
    assert allowed(mask[4]) == [ord(":")]
    # EMPTY slots and the bonus row keep the grammar's mask; other requests too.
    assert all(mask[i].view(np.uint32).all() for i in (0, 1, 2, 3, 5, 6, 7))


def test_fast_mode_uses_a_scheduled_prefix_and_skips_other_rows():
    drafter = GrammarDrafter(4, fast=True, structured_output_manager=FakeManager())
    request = make_request(spec="")
    drafter.plan(request)  # '{"a:' all GRAMMAR
    mask = bitmask(5)
    assert drafter.force_grammar_slots(mask, ["r"], {"r": ids('{"')}) == 2
    assert allowed(mask[1]) == [ord('"')]
    assert mask[2].view(np.uint32).all()

    mask = bitmask(5)
    assert drafter.force_grammar_slots(mask, ["r"], {"r": ids("{x")}) == 0
    drafter.begin_round()
    assert drafter.force_grammar_slots(mask, ["r"], {"r": ids('{"')}) == 0


def test_lossless_mode_leaves_the_bitmask_alone():
    drafter = GrammarDrafter(4, fast=False, structured_output_manager=FakeManager())
    request = make_request(spec="")
    drafter.plan(request)
    mask = bitmask(5)
    assert drafter.force_grammar_slots(mask, ["r"], {"r": request.spec_token_ids}) == 0
    assert mask.view(np.uint32).all()


def test_fast_mode_skips_out_of_range_and_negative_tokens():
    """Negative, word-OOB, and vocab-OOB tokens must neither crash nor corrupt the bitmask."""
    forced_tokens = [ord(":"), -1, 256, 110]

    class FixedTokenMatcher:
        def __init__(self, pos=0):
            self.pos = pos

        def accept_token(self, token):
            if self.pos < len(forced_tokens) and token == forced_tokens[self.pos]:
                self.pos += 1
                return True
            return False

        def rollback(self, n):
            self.pos -= n

        def is_terminated(self):
            return self.pos >= len(forced_tokens)

        def find_jump_forward_string(self):
            return "jump" if self.pos == 0 else ""

        def fork(self):
            return FixedTokenMatcher(self.pos)

    class FixedManager(FakeManager):
        backend = SimpleNamespace(vocab_size=100)
        tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens=False: list(forced_tokens))

    drafter = GrammarDrafter(4, fast=True, structured_output_manager=FixedManager())
    request = make_request(spec="", grammar=FakeGrammar(FixedTokenMatcher()))
    assert drafter.plan(request)
    assert request.spec_token_ids == forced_tokens

    mask = bitmask(5, vocab=128)
    original = mask.copy()
    num = drafter.force_grammar_slots(mask, ["r"], {"r": request.spec_token_ids})
    assert num == 1
    assert allowed(mask[0]) == [ord(":")]
    # Negative (-1), out-of-row-bounds (256), out-of-vocab (110), and bonus row remain untouched.
    for row_idx in (1, 2, 3, 4):
        assert np.array_equal(mask[row_idx], original[row_idx])


# ------------------------------------------------------------------ config


def test_gaad_config_parse():
    assert GaadConfig.from_vllm_config(SimpleNamespace(additional_config={})) is None
    assert GaadConfig.from_vllm_config(None) is None
    config = GaadConfig.from_vllm_config(SimpleNamespace(additional_config={"gaad": {}}))
    assert config is not None
    assert config.fast and config.num_draft_tokens(8) == 8
    config = GaadConfig(draft_tokens=3, mode="lossless")
    assert not config.fast and config.num_draft_tokens(8) == 3
    for bad in ({"draft_tokens": 0}, {"draft_tokens": True}, {"mode": "greedy"}, {"draft_tokens": "3"}, {"unknown": 1}):
        with pytest.raises(ValueError):
            GaadConfig(**bad)


def make_vllm_config(num_speculative_tokens=8, schedule=None, async_scheduling=False, method="mtp", custom_method=None):
    speculative_config = None
    if num_speculative_tokens:
        speculative_config = object.__new__(SpeculativeConfig)
        speculative_config.method = method
        speculative_config.custom_method = custom_method
        speculative_config.num_speculative_tokens = num_speculative_tokens
        speculative_config.num_speculative_tokens_per_batch_size = schedule
    return SimpleNamespace(
        speculative_config=speculative_config,
        scheduler_config=SimpleNamespace(async_scheduling=async_scheduling),
    )


def test_validate_gaad_config_turns_async_scheduling_off():
    vllm_config = make_vllm_config(async_scheduling=True)
    _validate_gaad_config(GaadConfig(draft_tokens=3), vllm_config)
    assert vllm_config.scheduler_config.async_scheduling is False


@pytest.mark.parametrize("method", SUPPORTED_GAAD_METHODS)
def test_validate_gaad_config_accepts_supported_methods(method):
    vllm_config = make_vllm_config(method=method)
    _validate_gaad_config(GaadConfig(draft_tokens=3), vllm_config)


@pytest.mark.parametrize(
    "method,custom_method,expected_name",
    [
        ("dflash", None, "dflash"),
        ("dflash2", None, "dflash2"),
        ("dspark", None, "dspark"),
        ("ngram", None, "ngram"),
        ("ngram_gpu", None, "ngram_gpu"),
        ("suffix", None, "suffix"),
        ("draft_model", None, "draft_model"),
        ("extract_hidden_states", None, "extract_hidden_states"),
        (None, None, "None"),
        ("mtp", "custom_mtp", "custom_mtp"),
    ],
)
def test_validate_gaad_config_rejects_unsupported_methods(method, custom_method, expected_name):
    vllm_config = make_vllm_config(method=method, custom_method=custom_method)
    with pytest.raises(ValueError, match=expected_name) as exc_info:
        _validate_gaad_config(GaadConfig(draft_tokens=3), vllm_config)
    assert "mtp" in str(exc_info.value)


@pytest.mark.parametrize(
    "gaad,vllm_config",
    [
        (GaadConfig(), make_vllm_config(num_speculative_tokens=0)),
        (GaadConfig(draft_tokens=9), make_vllm_config(num_speculative_tokens=8)),
        (GaadConfig(), make_vllm_config(schedule=[(1, 16, 3)])),
    ],
)
def test_validate_gaad_config_rejects(gaad, vllm_config):
    with pytest.raises(ValueError):
        _validate_gaad_config(gaad, vllm_config)


def test_validate_gaad_config_rejects_atlas_300i_duo(monkeypatch):
    import vllm_ascend.ascend_config as ascend_config_mod
    from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily

    monkeypatch.setattr(
        ascend_config_mod,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(device_adaptor_family=DeviceAdaptorFamily.COMPATIBILITY),
    )
    with pytest.raises(ValueError, match="Atlas 300I DUO"):
        _validate_gaad_config(GaadConfig(draft_tokens=3), make_vllm_config())


# ------------------------------------------------------------------ runner


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
def test_runner_writes_scheduled_rows_into_the_draft_buffer(dtype, monkeypatch):
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    real_from_numpy = torch.from_numpy
    seen_row_dtypes: list[torch.dtype] = []

    def record_from_numpy(arr):
        tensor = real_from_numpy(arr)
        if tensor.ndim == 2:
            seen_row_dtypes.append(tensor.dtype)
        return tensor

    monkeypatch.setattr(torch, "from_numpy", record_from_numpy)
    runner = SimpleNamespace(req_states=SimpleNamespace(draft_tokens=torch.full((4, 3), 7, dtype=dtype)))
    NPUModelRunner._write_scheduled_draft_tokens(
        runner,
        ["a", "b", "c", "u"],
        np.array([2, 0, 3, 1]),
        {"a": [1, 2, 3], "b": [], "c": [5], "u": [-1, -1, -1]},
    )
    assert seen_row_dtypes == [dtype]
    assert runner.req_states.draft_tokens.dtype == dtype
    assert runner.req_states.draft_tokens.tolist() == [[7, 7, 7], [7, 7, 7], [1, 2, 3], [5, -1, -1]]
    NPUModelRunner._write_scheduled_draft_tokens(runner, ["b", "u"], np.array([0, 1]), {"b": [], "u": [-1, -1, -1]})
    assert runner.req_states.draft_tokens.tolist() == [[7, 7, 7], [7, 7, 7], [1, 2, 3], [5, -1, -1]]


class State(NamedTuple):
    num_spec_tokens_to_schedule: int


@pytest.mark.parametrize("draft_tokens,scheduled,expected", [(3, 8, 3), (3, 2, 2), (None, 8, 8)])
def test_runner_caps_the_drafter_steps(draft_tokens, scheduled, expected):
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    runner = SimpleNamespace(gaad_draft_tokens=draft_tokens, execute_model_state=State(scheduled))
    NPUModelRunner._cap_gaad_draft_steps(runner)
    assert runner.execute_model_state.num_spec_tokens_to_schedule == expected


def test_runner_gaad_helpers_tolerate_uninitialized_instance():
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner._cap_gaad_draft_steps()
    assert getattr(runner, "execute_model_state", None) is None

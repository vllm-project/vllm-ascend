"""Unit tests for :mod:`veriflow.runners.prefix_repeat` and its wiring into
the orchestrator's request-rate tuning.

Covers the main-phase request-count chain (an explicit ``num_prompts`` in
the merged bench args — e.g. the project's ``vllm_bench:`` common block —
beats the case's ``limit``; nothing pinned → the flag is OMITTED and the
corpus is sized at the mirrored vllm bench default), the two-phase
bench command builder (warmup closed-loop, main open-loop under a request
rate), and ``prepare_rate_tune_setup``: the probe-corpus + cache-warmup +
protocol swap that makes ``request_rate: tune_max`` on a prefix_repeat
case tune on the REAL workload (prefix-length inputs, warm prefix cache)
instead of the raw corpus.
"""
from __future__ import annotations

import dataclasses
import logging
import os

import pytest

from veriflow.config import (Criterion, DatasetConfig, ModelConfig,
                             NodeConfig, SpecMethod, TestCase as VFTestCase)
from veriflow.request_rate_tuner import PROBE_NUM_PROMPTS, TuneResult
from veriflow.runners import prefix_repeat as pr
from veriflow.runners.base import CaseResult, bench_arg
from veriflow.runners.prefix_repeat import (PrefixRepeatRunner,
                                            VLLM_BENCH_DEFAULT_NUM_PROMPTS,
                                            _drop_request_rate,
                                            _resolve_prefix_knobs,
                                            _set_main_concurrency,
                                            effective_main_count,
                                            main_prompt_count,
                                            prepare_rate_tune_setup)

MODEL = ModelConfig(name="m", path="/models/m")
SPEC = SpecMethod(name="baseline", method="none")


def _prefix_ds(tmp_path, **kw) -> DatasetConfig:
    """A prefix_repeat dataset over a tiny existing jsonl corpus."""
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text('{"question": "q1"}\n{"question": "q2"}\n',
                      encoding="utf-8")
    defaults = dict(name="gsm8k_prefix", dataset_path=str(corpus),
                    repeat_rate=0.8, prefix_input_len=512,
                    prefix_output_len=16, prefix_num=1, prefix_dp=1)
    defaults.update(kw)
    return DatasetConfig(**defaults)


def _case(**kw) -> VFTestCase:
    defaults = dict(name="p1", model="m", test_tool="prefix_repeat",
                    dataset="gsm8k_prefix",
                    criteria=[Criterion("mean_ttft_ms", "<=", 10000)])
    defaults.update(kw)
    return VFTestCase(**defaults)


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


# --------------------------------------------------------------------------- #
# explicit-args-win helpers
# --------------------------------------------------------------------------- #
def test_bench_arg_lookup():
    args = {"num-prompts": 10, "request_rate": 2.0}
    assert bench_arg(args, "num_prompts") == 10
    assert bench_arg(args, "request_rate") == 2.0
    assert bench_arg(args, "max_concurrency") is None
    assert bench_arg(None, "num_prompts") is None
    # two spellings coexisting (case key merged after the common block's):
    # LAST wins, mirroring argparse on the emitted command line
    assert bench_arg({"max_concurrency": 3, "max-concurrency": 7},
                     "max_concurrency") == 7


def test_main_prompt_count_explicit_wins():
    """An explicit num_prompts in the merged bench args (the vllm_bench:
    common block or case-level args) beats the case's `limit` fallback."""
    case = _case(limit=3)
    for key in ("num_prompts", "num-prompts"):
        assert main_prompt_count(case, {key: 10}) == 10
        assert main_prompt_count(case, {key: "10"}) == 10
    # a falsy explicit value (0/None) falls through to the limit
    assert main_prompt_count(case, {"num_prompts": 0}) == 3


def test_main_prompt_count_fallback_chain():
    """explicit bench arg > case `limit` (CLI --limit) > None (nothing pins
    a count — the main phase then omits --num-prompts entirely and vllm
    bench's own default applies; effective_main_count mirrors it)."""
    assert main_prompt_count(_case(), {"num_prompts": 7}) == 7
    assert main_prompt_count(_case(limit=6), {}) == 6
    assert main_prompt_count(_case(), {}) is None
    # effective = the corpus row count: pinned or the mirrored default
    assert effective_main_count(_case(), {}) == VLLM_BENCH_DEFAULT_NUM_PROMPTS
    assert effective_main_count(_case(), {}) == 1000
    assert effective_main_count(_case(limit=6), {}) == 6
    assert effective_main_count(_case(), {"num_prompts": 7}) == 7


def test_set_main_concurrency():
    args = {}
    _set_main_concurrency(args, dp=4)
    assert args == {"max_concurrency": 4}          # nothing explicit: dp
    capped = {}
    _set_main_concurrency(capped)                  # default dp = 1
    assert capped == {"max_concurrency": 1}
    args = {"max_concurrency": 3}
    _set_main_concurrency(args, dp=4)
    assert args["max_concurrency"] == 3            # explicit wins
    args = {"request_rate": 2.0}
    _set_main_concurrency(args, dp=4)
    assert "max_concurrency" not in args           # open loop: no cap


def test_drop_request_rate():
    args = {"request_rate": 2.0, "request-rate": 3.0, "num_prompts": 4}
    _drop_request_rate(args)
    assert args == {"num_prompts": 4}


# --------------------------------------------------------------------------- #
# _resolve_prefix_knobs: random_range_ratio derivation
# --------------------------------------------------------------------------- #
def test_resolve_knobs_random_range_ratio(tmp_path):
    """The ratio expands prefix_input_len into the vllm-bench-parity
    uniform band [len - int(len*ratio), len + int(len*ratio)] — feeding
    the existing variable-length machinery (input_len stays the base)."""
    rr, pn, dp, seed, input_len, kw, rng = _resolve_prefix_knobs(
        _prefix_ds(tmp_path, prefix_input_len=21500,
                   random_range_ratio=0.2))
    assert input_len == 21500
    assert kw == {"length_mean": None, "length_std": None,
                  "length_min": 17200, "length_max": 25800}
    assert rng == (17200, 25800)


def test_resolve_knobs_ratio_zero_and_none_are_fixed(tmp_path):
    for ratio in (None, 0.0):
        _rr, _pn, _dp, _seed, _input_len, kw, rng = _resolve_prefix_knobs(
            _prefix_ds(tmp_path, random_range_ratio=ratio))
        assert kw == {"length_mean": None, "length_std": None,
                      "length_min": None, "length_max": None}
        assert rng is None


def test_resolve_knobs_ratio_conflict_explicit_wins(tmp_path, caplog):
    """An explicit prefix_length_* knob beats the ratio (warned); NO range
    is recorded — a reported band the corpus doesn't use would be a lie."""
    with caplog.at_level(logging.WARNING,
                         logger="veriflow.runners.prefix_repeat"):
        _rr, _pn, _dp, _seed, _input_len, kw, rng = _resolve_prefix_knobs(
            _prefix_ds(tmp_path, prefix_input_len=21500,
                       random_range_ratio=0.2,
                       prefix_length_min=100, prefix_length_max=200))
    assert any("random_range_ratio" in r.getMessage() for r in caplog.records)
    assert (kw["length_min"], kw["length_max"]) == (100, 200)
    assert rng is None


def test_resolve_knobs_ratio_needs_input_len(tmp_path):
    with pytest.raises(ValueError, match="prefix_input_len"):
        _resolve_prefix_knobs(_prefix_ds(tmp_path, prefix_input_len=0,
                                         random_range_ratio=0.2))


# --------------------------------------------------------------------------- #
# _phase_command (the two bench commands, dry-run style)
# --------------------------------------------------------------------------- #
@pytest.fixture
def capture_filenames(monkeypatch):
    """Capture the `number` handed to the dataset-filename builder (the
    main file must carry exactly the benched request count)."""
    seen = {}
    real = pr.prefix_dataset_filenames

    def spy(corpus, tokenizer, input_len, number, rr, seed, pn, dp, **kw):
        seen["number"] = number
        return real(corpus, tokenizer, input_len, number, rr, seed, pn, dp,
                    **kw)

    monkeypatch.setattr(pr, "prefix_dataset_filenames", spy)
    return seen


def _runner() -> PrefixRepeatRunner:
    return PrefixRepeatRunner(NodeConfig(name="local"),
                              "http://127.0.0.1:8000", 8000)


def test_phase_command_main_honors_explicit_args(tmp_path, capture_filenames):
    """Explicit bench args are the whole story: num_prompts sets both the
    bench count and the file rows; max_concurrency passes verbatim (no
    mapped copy to conflict with)."""
    case = _case(vllm_bench_args={"num_prompts": 10, "max_concurrency": 3})
    cmd = _runner()._phase_command(case, MODEL, _prefix_ds(tmp_path), SPEC,
                                   warmup=False, save=False,
                                   output_dir=str(tmp_path))
    assert _flag(cmd, "--num_prompts") == "10"
    assert _flag(cmd, "--max_concurrency") == "3"
    assert "--max-concurrency" not in cmd    # no duplicate mapped emission
    assert capture_filenames["number"] == 10  # file rows == bench count


def test_phase_command_main_open_loop(tmp_path, capture_filenames):
    """A request rate means open loop: no concurrency cap at all."""
    case = _case(vllm_bench_args={"request_rate": 2.0, "num_prompts": 10})
    cmd = _runner()._phase_command(case, MODEL, _prefix_ds(tmp_path), SPEC,
                                   warmup=False, save=False,
                                   output_dir=str(tmp_path))
    assert _flag(cmd, "--request_rate") == "2.0"
    assert "--max_concurrency" not in cmd
    assert "--max-concurrency" not in cmd
    assert _flag(cmd, "--num_prompts") == "10"


def test_phase_command_warmup_is_closed_loop(tmp_path, capture_filenames):
    """Warmup is a cache-filling protocol: rate dropped, capped at dp,
    output_len 1, dp*prefix_num requests."""
    case = _case(vllm_bench_args={"request_rate": 2.0, "num_prompts": 10,
                                  "max_concurrency": 5})
    cmd = _runner()._phase_command(case, MODEL, _prefix_ds(tmp_path), SPEC,
                                   warmup=True, save=False,
                                   output_dir=str(tmp_path))
    assert "--request_rate" not in cmd and "--request-rate" not in cmd
    assert _flag(cmd, "--max_concurrency") == "1"   # dp, not 5, not case's
    assert _flag(cmd, "--output_len") == "1"
    assert _flag(cmd, "--num_prompts") == "1"       # dp * prefix_num
    assert "--skip_chat_template" in cmd


def test_phase_command_unpinned_omits_num_prompts(tmp_path, capture_filenames):
    """Nothing pins a count (no bench num_prompts, no limit): the command
    carries NO --num-prompts in either spelling — vllm bench's own default
    applies — while the generated file is sized for the mirrored default
    (1000 rows, so the tool never oversamples) and concurrency still caps
    at dp (=1 here)."""
    case = _case()
    cmd = _runner()._phase_command(case, MODEL, _prefix_ds(tmp_path), SPEC,
                                   warmup=False, save=False,
                                   output_dir=str(tmp_path))
    assert "--num_prompts" not in cmd and "--num-prompts" not in cmd
    assert capture_filenames["number"] == VLLM_BENCH_DEFAULT_NUM_PROMPTS
    assert capture_filenames["number"] == 1000
    assert _flag(cmd, "--max_concurrency") == "1"


def test_run_unpinned_omits_num_prompts_flag(tmp_path, monkeypatch, fake_bench,
                                             fake_ensure):
    """Full run() with nothing pinning a count: the corpus is generated at
    the mirrored vllm bench default (1000 rows — no oversampled duplicate
    requests inflating the hit rate), the main phase's bench args carry NO
    num_prompts key (the flag is omitted, vllm bench's own default applies),
    the warmup protocol count is untouched, and the raw record still knows
    the effective count."""
    class _NoMetrics:
        def __init__(self, base_url):
            pass

        def collect_prefix_cache(self):
            return {}          # metrics.py tolerates empty snapshots

    monkeypatch.setattr(pr, "PrometheusCollector", _NoMetrics)
    res = PrefixRepeatRunner(NodeConfig(name="local"),
                             "http://127.0.0.1:8000", 8000).run(
        _case(), MODEL, _prefix_ds(tmp_path), SPEC, str(tmp_path / "out"))

    assert res.error is None
    assert fake_ensure["number"] == VLLM_BENCH_DEFAULT_NUM_PROMPTS == 1000
    warm_case, main_case = fake_bench[0][0], fake_bench[1][0]
    # warmup: protocol count, unchanged
    assert warm_case.vllm_bench_args["num_prompts"] == 1    # dp * prefix_num
    assert warm_case.vllm_bench_args["output_len"] == 1
    # main: no num_prompts AT ALL (not even a None — its presence would
    # trigger the limit fallback in build_command)
    assert "num_prompts" not in main_case.vllm_bench_args
    assert main_case.vllm_bench_args["max_concurrency"] == 1
    assert main_case.vllm_bench_args["output_len"] == 16
    # raw records the effective count the corpus was sized for
    assert res.raw["_prefix"]["number"] == 1000


# --------------------------------------------------------------------------- #
# prepare_rate_tune_setup
# --------------------------------------------------------------------------- #
@pytest.fixture
def fake_bench(monkeypatch):
    """Patch out VLLMBenchRunner inside prefix_repeat: record every run."""
    runs = []

    class FakeBench:
        def __init__(self, node, base_url, port, api_base_url=None,
                     api_key=None):
            pass

        def run(self, case, model_config, dataset_config, spec_method,
                output_dir):
            runs.append((case, dataset_config, output_dir))
            return CaseResult(case_name=case.name, tool="vllm_bench",
                              raw={}, duration_s=0.1)

    monkeypatch.setattr(pr, "VLLMBenchRunner", FakeBench)
    return runs


@pytest.fixture
def fake_ensure(monkeypatch, tmp_path):
    """Patch out corpus generation: record knobs, return tmp file paths."""
    warm = tmp_path / "warm.jsonl"
    main = tmp_path / "main.jsonl"
    warm.write_text("w\n", encoding="utf-8")
    main.write_text("m\n", encoding="utf-8")
    seen = {}

    def fake(corpus, tokenizer, input_len, number, rr, prefix_num, dp, seed,
             **kw):
        seen.update(corpus=corpus, input_len=input_len, number=number, rr=rr,
                    prefix_num=prefix_num, dp=dp, seed=seed, **kw)
        return str(warm), str(main), {"reused": False}

    monkeypatch.setattr(pr, "ensure_prefix_datasets", fake)
    return seen


def test_prepare_rate_tune_setup_happy_path(tmp_path, fake_bench, fake_ensure):
    ds = _prefix_ds(tmp_path)
    case = _case(vllm_bench_args={"num_prompts": 10})
    probe_case, probe_ds = prepare_rate_tune_setup(
        case, MODEL, ds, SPEC, NodeConfig(name="local"),
        "http://127.0.0.1:8000", 8000, str(tmp_path / "tune"))

    # probe corpus: the case's exact knobs, rows >= probe prompt count
    assert fake_ensure["number"] == max(10, PROBE_NUM_PROMPTS)
    assert fake_ensure["input_len"] == 512
    assert fake_ensure["rr"] == 0.8
    assert fake_ensure["prefix_num"] == 1 and fake_ensure["dp"] == 1

    # one warmup run over the warmup file — closed loop at dp, raw prompts
    ((wcase, wds, wdir),) = fake_bench
    assert wds.dataset_name == "custom"
    assert os.path.basename(wds.dataset_path) == "warm.jsonl"
    assert wdir.endswith(os.path.join("tune", "warmup"))
    wargs = wcase.vllm_bench_args
    assert wargs["output_len"] == 1
    assert wargs["max_concurrency"] == 1
    assert wargs["num_prompts"] == 1
    assert wargs["skip_chat_template"] is True

    # probe case/dataset: the real workload + phase protocol; the tuner
    # pins request_rate / num_prompts per probe itself
    pargs = probe_case.vllm_bench_args
    assert pargs["temperature"] == 0 and pargs["ignore_eos"] is True
    assert pargs["output_len"] == 16            # dataset prefix_output_len
    assert pargs["skip_chat_template"] is True
    assert pargs["num_prompts"] == 10           # untouched by the setup
    assert probe_ds.dataset_name == "custom"
    assert os.path.basename(probe_ds.dataset_path) == "main.jsonl"
    # the original case is not mutated
    assert "temperature" not in case.vllm_bench_args


def test_prepare_probe_rows_cover_case_count(tmp_path, fake_bench,
                                             fake_ensure):
    """More configured prompts than PROBE_NUM_PROMPTS: the probe corpus
    keeps the case's count (probes send PROBE_NUM_PROMPTS of them)."""
    ds = _prefix_ds(tmp_path)
    prepare_rate_tune_setup(_case(vllm_bench_args={"num_prompts": 100}),
                            MODEL, ds, SPEC, NodeConfig(name="local"),
                            "http://127.0.0.1:8000", 8000,
                            str(tmp_path / "tune"))
    assert fake_ensure["number"] == 100


def test_prepare_rate_tune_setup_unpinned_probe_rows(tmp_path, fake_bench,
                                                     fake_ensure):
    """Unpinned count: the probe corpus is sized at the mirrored vllm bench
    default (1000 rows — a full-scale-confirm probe at 1000 prompts must
    not oversample the file), and the probe case's args carry no
    num_prompts of their own (the tuner pins it per probe)."""
    probe_case, probe_ds = prepare_rate_tune_setup(
        _case(), MODEL, _prefix_ds(tmp_path), SPEC, NodeConfig(name="local"),
        "http://127.0.0.1:8000", 8000, str(tmp_path / "tune"))
    assert fake_ensure["number"] == max(VLLM_BENCH_DEFAULT_NUM_PROMPTS,
                                        PROBE_NUM_PROMPTS) == 1000
    assert "num_prompts" not in probe_case.vllm_bench_args
    assert probe_ds.dataset_name == "custom"


def test_prepare_probe_corpus_carries_ratio_band(tmp_path, fake_bench,
                                                 fake_ensure):
    """prepare_rate_tune_setup derives the same uniform band for the probe
    corpus — the tuner's probes hit the real variable-length workload, not
    a fixed-length stand-in."""
    ds = _prefix_ds(tmp_path, prefix_input_len=21500, random_range_ratio=0.2)
    prepare_rate_tune_setup(_case(vllm_bench_args={"num_prompts": 10}),
                            MODEL, ds, SPEC, NodeConfig(name="local"),
                            "http://127.0.0.1:8000", 8000,
                            str(tmp_path / "tune"))
    assert fake_ensure["length_min"] == 17200
    assert fake_ensure["length_max"] == 25800
    assert fake_ensure["length_mean"] is None
    assert fake_ensure["length_std"] is None


def test_prepare_warmup_failure_warns_but_continues(
        tmp_path, monkeypatch, fake_ensure, caplog):
    class FlakyBench:
        def __init__(self, node, base_url, port, api_base_url=None,
                     api_key=None):
            pass

        def run(self, *a, **kw):
            return CaseResult(case_name="p1", tool="vllm_bench",
                              error="server hiccup", duration_s=0.1)

    monkeypatch.setattr(pr, "VLLMBenchRunner", FlakyBench)
    with caplog.at_level(logging.WARNING,
                         logger="veriflow.runners.prefix_repeat"):
        probe_case, probe_ds = prepare_rate_tune_setup(
            _case(), MODEL, _prefix_ds(tmp_path), SPEC,
            NodeConfig(name="local"), "http://127.0.0.1:8000", 8000,
            str(tmp_path / "tune"))
    assert any("warmup failed" in r.getMessage() for r in caplog.records)
    assert probe_ds.dataset_name == "custom"     # setup still delivered


def test_prepare_rate_tune_setup_errors(tmp_path, fake_bench):
    node = NodeConfig(name="local")
    url, port = "http://127.0.0.1:8000", 8000
    out = str(tmp_path / "tune")
    # no dataset at all
    with pytest.raises(ValueError, match="needs a dataset"):
        prepare_rate_tune_setup(_case(), MODEL, None, SPEC, node, url, port,
                                out)
    # no length mode
    with pytest.raises(ValueError, match="prefix_input_len"):
        prepare_rate_tune_setup(_case(), MODEL,
                                _prefix_ds(tmp_path, prefix_input_len=0),
                                SPEC, node, url, port, out)
    # bad prefix_num (0 means "unset -> default 1"; negative is the error)
    with pytest.raises(ValueError, match="prefix_num/dp"):
        prepare_rate_tune_setup(_case(), MODEL,
                                _prefix_ds(tmp_path, prefix_num=-1),
                                SPEC, node, url, port, out)
    # no prompt corpus
    with pytest.raises(ValueError, match="corpus"):
        prepare_rate_tune_setup(_case(), MODEL,
                                DatasetConfig(name="d", repeat_rate=0.8,
                                              prefix_input_len=512),
                                SPEC, node, url, port, out)
    # no local model path for tokenization
    with pytest.raises(ValueError, match="tokenization"):
        prepare_rate_tune_setup(_case(), ModelConfig(name="m", path=""),
                                _prefix_ds(tmp_path), SPEC, node, url, port,
                                out)


# --------------------------------------------------------------------------- #
# orchestrator wiring: _maybe_tune_request_rate
# --------------------------------------------------------------------------- #
def test_orchestrator_prefix_tune_wiring(tmp_path, monkeypatch):
    """A prefix_repeat tune_max case tunes over the prepared probe pair (not
    the raw case/dataset); an identical later case reuses the cached rate
    without re-preparing; other tools never trigger the prefix setup."""
    from veriflow import orchestrator as orch_mod
    from veriflow.orchestrator import VeriflowOrchestrator

    orch = VeriflowOrchestrator(None, str(tmp_path))
    ds = _prefix_ds(tmp_path)
    node = NodeConfig(name="local")
    url, port = "http://127.0.0.1:8000", 8000

    probe_case = dataclasses.replace(_case(), vllm_bench_args={
        "num_prompts": 10, "output_len": 16, "temperature": 0})
    probe_ds = dataclasses.replace(ds, dataset_name="custom",
                                   dataset_path="/cache/main.jsonl")

    prepared, tuned = [], []

    def fake_prepare(case, mc, dsc, spec, node_, url_, port_, outdir):
        prepared.append(case.name)
        return probe_case, probe_ds

    class FakeTuner:
        def __init__(self, runner, metrics_endpoints=None):
            pass

        def tune(self, case, mc, dsc, spec, outdir):
            tuned.append((case, dsc))
            return TuneResult(best_rate=3.5, num_probes=5)

    class _NoopRunner:
        def __init__(self, node, base_url, port, api_base_url=None,
                     api_key=None):
            pass

    monkeypatch.setattr(orch_mod, "prepare_rate_tune_setup", fake_prepare)
    monkeypatch.setattr(orch_mod, "RequestRateTuner", FakeTuner)
    monkeypatch.setattr(orch_mod, "VLLMBenchRunner", _NoopRunner)

    def run(case):
        return orch._maybe_tune_request_rate(
            case, MODEL, ds, SPEC, node, url, port, str(tmp_path),
            ("serve", "cmd"))

    t = run(_case(vllm_bench_args={"num_prompts": 10},
                  request_rate="tune_max"))
    assert t.ok and t.best_rate == 3.5
    assert prepared == ["p1"]
    assert tuned[0][0] is probe_case and tuned[0][1] is probe_ds

    # identical second case: cache hit — no re-prepare, no re-tune
    t2 = run(_case(vllm_bench_args={"num_prompts": 10},
                   request_rate="tune_max"))
    assert t2.reused is True and t2.best_rate == 3.5
    assert prepared == ["p1"] and len(tuned) == 1

    # a vllm_bench case never triggers the prefix setup
    bench_case = VFTestCase(name="b1", model="m", test_tool="vllm_bench",
                            dataset="gsm8k_prefix",
                            request_rate="tune_max",
                            vllm_bench_args={"num_prompts": 10},
                            criteria=[Criterion("mean_ttft_ms", "<=", 10000)])
    t3 = run(bench_case)
    assert t3.best_rate == 3.5          # different workload key: re-tuned
    assert tuned[1][0] is bench_case and tuned[1][1] is ds
    assert prepared == ["p1"]


def test_orchestrator_prefix_tune_setup_failure(tmp_path, monkeypatch):
    """A broken prefix setup fails the tuning (and so the case) cleanly."""
    from veriflow import orchestrator as orch_mod
    from veriflow.orchestrator import VeriflowOrchestrator

    def boom(*a, **kw):
        raise RuntimeError("no corpus")

    monkeypatch.setattr(orch_mod, "prepare_rate_tune_setup", boom)
    orch = VeriflowOrchestrator(None, str(tmp_path))
    t = orch._maybe_tune_request_rate(
        _case(request_rate="tune_max"), MODEL, _prefix_ds(tmp_path), SPEC,
        NodeConfig(name="local"), "http://127.0.0.1:8000", 8000,
        str(tmp_path), ("serve", "cmd"))
    assert t.ok is False
    assert "setup failed" in t.error and "no corpus" in t.error


# --------------------------------------------------------------------------- #
# case-level prefix: overrides (effective dataset)
# --------------------------------------------------------------------------- #
def test_effective_dataset_merges_case_overrides(tmp_path):
    """effective_dataset resolves a case's dataset WITH its prefix: overrides:
    each overriding case gets its own effective copy (shared entry pristine),
    a case without overrides gets the shared object itself."""
    from veriflow.config import Project
    from veriflow.orchestrator import effective_dataset

    ds = _prefix_ds(tmp_path)      # prefix_input_len=512
    project = Project(name="p", datasets={"gsm8k_prefix": ds})

    eff21 = effective_dataset(project, _case(prefix={"prefix_input_len": 21500}))
    eff128 = effective_dataset(project, _case(prefix={"prefix_input_len": 131000}))
    assert eff21.prefix_input_len == 21500
    assert eff128.prefix_input_len == 131000
    assert eff21 is not ds and eff128 is not ds and eff21 is not eff128
    # untouched knobs inherited, shared dataset unmutated
    assert eff21.repeat_rate == 0.8 and eff21.dataset_path == ds.dataset_path
    assert ds.prefix_input_len == 512
    # no overrides -> the shared object itself
    assert effective_dataset(project, _case()) is ds


def test_orchestrator_run_path_uses_effective_dataset(tmp_path, monkeypatch):
    """The run paths resolve the dataset via effective_dataset(): the
    case-level prefix: overrides reach the runner (and with them the tune
    setup / probe corpus), not just the shared dataset entry."""
    from veriflow.config import ExternalServer, Project
    from veriflow.orchestrator import VeriflowOrchestrator

    ds = _prefix_ds(tmp_path)      # prefix_input_len=512
    project = Project(name="p", models={"m": MODEL},
                      datasets={"gsm8k_prefix": ds},
                      nodes={"local": NodeConfig(name="local")})
    case = _case(prefix={"prefix_input_len": 21500},
                 external_server=ExternalServer(host="127.0.0.1", port=8000))
    plain = _case(external_server=ExternalServer(host="127.0.0.1", port=8000))

    seen = []

    def fake_run_tool(_self, case, mc, dsc, spec, node, base_url, port,
                      case_dir, serve_key):
        seen.append(dsc)
        return CaseResult(case_name=case.name, tool=case.test_tool, raw={}), None

    monkeypatch.setattr(VeriflowOrchestrator, "_run_case_tool_with_tuning",
                        fake_run_tool)
    monkeypatch.setattr(VeriflowOrchestrator, "_record_case",
                        lambda *a, **kw: None)
    monkeypatch.setattr(VeriflowOrchestrator, "_wait_external_ready",
                        staticmethod(lambda ext, t: (True, "")))
    orch = VeriflowOrchestrator(None, str(tmp_path))

    orch._run_case_external(project, case)
    orch._run_case_external(project, plain)
    assert [d.prefix_input_len for d in seen] == [21500, 512]
    assert seen[0] is not ds and seen[1] is ds
    assert ds.prefix_input_len == 512          # shared entry never mutated


def test_dry_run_prefix_override_in_command(tmp_path):
    """--dry-run builds both phase commands from the effective dataset: the
    case's prefix_input_len override shows up in the generated corpus
    filenames (main at input_len, warmup at prefix_len = input_len × rr)."""
    from veriflow.config import Project, VeriflowConfig
    from veriflow.orchestrator import VeriflowOrchestrator

    ds = _prefix_ds(tmp_path)      # input 512, rr 0.8
    project = Project(name="p", models={"m": MODEL},
                      datasets={"gsm8k_prefix": ds},
                      nodes={"local": NodeConfig(name="local")})
    orch = VeriflowOrchestrator(VeriflowConfig(projects=[project]),
                                str(tmp_path))
    res = orch.dry_run_case(project, _case(prefix={"prefix_input_len": 21500}))
    main_cmd = " ".join(res["bench"])
    warm_cmd = " ".join(res.get("bench_warmup", []))
    assert "in21500" in main_cmd          # main corpus at the overridden length
    assert "in17200" in warm_cmd          # warmup file: 21500 × 0.8 = 17200
    assert "in512" not in main_cmd        # the dataset's own length is gone


def test_dry_run_random_range_ratio_filenames(tmp_path):
    """--dry-run previews the U-tagged variable-length corpus the ratio mode
    will generate (not the fixed-length in<tag> name), and the warmup name
    encodes the seeded max common prefix — same names
    ensure_prefix_datasets will produce."""
    from veriflow.config import Project, VeriflowConfig
    from veriflow.orchestrator import VeriflowOrchestrator
    from veriflow.prefix_dataset import derived_prefix_len

    ds = _prefix_ds(tmp_path)      # input 512, rr 0.8, seed -> 1024
    project = Project(name="p", models={"m": MODEL},
                      datasets={"gsm8k_prefix": ds},
                      nodes={"local": NodeConfig(name="local")})
    orch = VeriflowOrchestrator(VeriflowConfig(projects=[project]),
                                str(tmp_path))
    res = orch.dry_run_case(
        project, _case(prefix={"prefix_input_len": 21500,
                               "random_range_ratio": 0.2}))
    main_cmd = " ".join(res["bench"])
    warm_cmd = " ".join(res.get("bench_warmup", []))
    assert "U17200_25800" in main_cmd     # the ratio-derived uniform band
    assert "in21500" not in main_cmd      # not the fixed-length name
    assert "in512" not in main_cmd
    # warmup at the seeded max common prefix — computed, not hardcoded
    plen = derived_prefix_len(21500, VLLM_BENCH_DEFAULT_NUM_PROMPTS, 0.8,
                              1024, length_min=17200, length_max=25800)
    assert f"in{plen}" in warm_cmd

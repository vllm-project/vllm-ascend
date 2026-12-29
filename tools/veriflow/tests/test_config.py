"""Unit tests for :mod:`veriflow.config` — YAML → dataclasses.

Covers the evalscope config deep-merge helper and the unified
``evalscope_args:`` block (one schema at the top-level ``evalscope:``
common block, the dataset level, and the test-case level; CLI-mirror
semantics with old-spelling / managed-flag / payload-hint guards), the
request-rate / repeat-rate parsers, test-case defaults (node=local,
spec_method=baseline, tool_timeout=0), the project-level common blocks
(``vllm_bench:`` merged into each case's args, ``evalscope:`` deep-merged
into each dataset's ``evalscope_args``),
and the external-server / deploy test-case forms (incl. the project-level
``external_server:`` defaults block: empty ``{}`` marker inherits; per-key
case wins). The ``env:`` block itself is
covered by ``tests/test_env_config.py``.
"""
from __future__ import annotations

import logging

import pytest

from veriflow.config import (Criterion, DatasetConfig,
                             ExternalServer, MultiNodeDeploy, PDDeploy,
                             TestCase as VFTestCase,
                             apply_prefix_overrides,
                             merge_evalscope_config)


# --------------------------------------------------------------------------- #
# merge_evalscope_config
# --------------------------------------------------------------------------- #
def test_merge_scalars_override():
    base = {"eval_batch_size": 5, "dataset_dir": "/a"}
    out = merge_evalscope_config(base, {"eval_batch_size": 8})
    assert out["eval_batch_size"] == 8
    assert out["dataset_dir"] == "/a"
    # inputs untouched
    assert base["eval_batch_size"] == 5


def test_merge_nested_dicts_deep():
    base = {"generation_config": {"max_tokens": 100, "retries": 2}}
    out = merge_evalscope_config(
        base, {"generation_config": {"max_tokens": 512}})
    assert out["generation_config"] == {"max_tokens": 512, "retries": 2}


def test_merge_empty_sides():
    assert merge_evalscope_config({}, {"a": 1}) == {"a": 1}
    assert merge_evalscope_config({"a": 1}, {}) == {"a": 1}
    assert merge_evalscope_config({}, {}) == {}


def test_merge_non_dict_replaces_dict():
    out = merge_evalscope_config({"cfg": {"a": 1}}, {"cfg": None})
    assert out["cfg"] is None
    # a dict over a string replaces it WHOLE (string = verbatim form: no merge)
    out2 = merge_evalscope_config({"dataset_args": '{"t": {}}'},
                                  {"dataset_args": {"subset_list": ["x"]}})
    assert out2["dataset_args"] == {"subset_list": ["x"]}
    out3 = merge_evalscope_config({"dataset_args": {"subset_list": ["x"]}},
                                  {"dataset_args": '{"t": {}}'})
    assert out3["dataset_args"] == '{"t": {}}'


# --------------------------------------------------------------------------- #
# test-case defaults and parsing (through load_config)
# --------------------------------------------------------------------------- #
def test_minimal_project_loads(load_yaml):
    cfg = load_yaml("""
        name: mini
        models:
          m:
            path: /models/m
        test_cases:
          - name: c1
            model: m
            test_tool: vllm_bench
    """)
    (project,) = cfg.projects
    assert project.name == "mini"
    assert project.description == ""
    # implicit local node + implicit baseline spec method always exist
    assert "local" in project.nodes
    assert "baseline" in project.spec_methods
    assert project.spec_methods["baseline"].method == "none"


def test_project_name_defaults_to_file_stem(load_yaml):
    """No `name:` in YAML -> the config filename's stem names the project."""
    cfg = load_yaml("""
        models: {}
        test_cases: []
    """)
    (project,) = cfg.projects
    assert project.name                    # the random temp-file stem
    assert project.name.endswith(".yaml") is False


def test_test_case_defaults(load_yaml):
    cfg = load_yaml("""
        test_cases:
          - name: c1
            model: m
            test_tool: vllm_bench
    """)
    tc = cfg.projects[0].test_cases[0]
    assert tc.spec_method == "baseline"
    assert tc.node == "local"
    assert tc.tool_timeout == 0
    assert tc.criteria == []
    assert tc.request_rate is None
    assert tc.deploy is None
    assert tc.external_server is None


def test_display_concurrency_reads_tool_args_blocks(load_yaml):
    """The report's 并发 column source: the tool's real concurrency knob in
    its args block (bench family: vllm_bench_args.max_concurrency,
    dash spelling too; evalscope_perf: merged evalscope_perf_args.parallel,
    case over dataset; accuracy tools: None → rendered as "-")."""
    cfg = load_yaml("""
        vllm_bench:
          max_concurrency: 3
        datasets:
          ds:
            evalscope_perf_args:
              parallel: 2
        test_cases:
          - name: b1
            model: m
            test_tool: vllm_bench
          - name: b2
            model: m
            test_tool: vllm_bench
            vllm_bench_args:
              max-concurrency: 7
          - name: p1
            model: m
            test_tool: evalscope_perf
            dataset: ds
          - name: p2
            model: m
            test_tool: evalscope_perf
            dataset: ds
            evalscope_perf_args:
              parallel: 9
          - name: a1
            model: m
            test_tool: evalscope
    """)
    cases = {tc.name: tc for tc in cfg.projects[0].test_cases}
    assert cases["b1"].display_concurrency() == 3        # from common block
    assert cases["b2"].display_concurrency() == 7        # dash spelling works
    assert cases["p1"].display_concurrency(
        cfg.projects[0].datasets["ds"]) == 2             # dataset level
    assert cases["p2"].display_concurrency(
        cfg.projects[0].datasets["ds"]) == 9             # case wins
    assert cases["a1"].display_concurrency() is None
    # a bench case with no concurrency anywhere → None
    cfg2 = load_yaml("""
        test_cases:
          - name: b3
            model: m
            test_tool: vllm_bench
    """)
    assert cfg2.projects[0].test_cases[0].display_concurrency() is None


def test_tool_timeout_explicit_values(load_yaml):
    cfg = load_yaml("""
        test_cases:
          - name: c1
            model: m
            test_tool: vllm_bench
            tool_timeout: 7200
          - name: c2
            model: m
            test_tool: vllm_bench
            tool_timeout: null
    """)
    t1, t2 = cfg.projects[0].test_cases
    assert t1.tool_timeout == 7200
    assert t2.tool_timeout is None       # null also means unbounded


def test_criterion_defaults_and_coercion(load_yaml):
    cfg = load_yaml("""
        test_cases:
          - name: c1
            model: m
            test_tool: vllm_bench
            criteria:
              - metric: output_throughput
                value: "0.5"     # numeric string coerced to float
              - metric: mean_ttft_ms
                op: "<="
                value: 200
    """)
    c1, c2 = cfg.projects[0].test_cases[0].criteria
    assert c1.op == ">="               # the default operator
    assert c1.value == 0.5
    assert c2.op == "<="
    assert c2.value == 200.0


def test_criterion_requires_metric_and_value(load_yaml):
    with pytest.raises(KeyError):
        load_yaml("""
            test_cases:
              - name: c1
                model: m
                test_tool: vllm_bench
                criteria:
                  - metric: only_metric
        """)


# --------------------------------------------------------------------------- #
# request_rate parsing (only "tune_max" is a case field — D3)
# --------------------------------------------------------------------------- #
def test_request_rate_tune_max(load_yaml):
    cfg = load_yaml("""
        test_cases:
          - name: c1
            model: m
            test_tool: long_stability
            request_rate: tune_max
    """)
    tc = cfg.projects[0].test_cases[0]
    assert tc.request_rate == "tune_max"
    assert "request_rate" not in tc.vllm_bench_args


def test_request_rate_on_prefix_repeat(load_yaml, caplog):
    """prefix_repeat understands request_rate too (tunes over its generated
    prefix corpus — runners/prefix_repeat.py prepare_rate_tune_setup):
    tune_max kept with no warning; a fixed number is a bench arg, not a
    case field (silently ignored here)."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            test_cases:
              - name: t1
                model: m
                test_tool: prefix_repeat
                request_rate: tune_max
              - name: t2
                model: m
                test_tool: prefix_repeat
                request_rate: 2.5
        """)
    assert not any("only applies" in r.getMessage() for r in caplog.records)
    t1, t2 = cfg.projects[0].test_cases
    assert t1.request_rate == "tune_max"
    assert t2.request_rate is None           # numeric → ignored, no tuning
    assert "request_rate" not in t2.vllm_bench_args


def test_request_rate_bench_arg_passthrough(load_yaml):
    """A fixed rate written in vllm_bench_args passes through verbatim
    (the runner emits it; the case field stays out of it)."""
    cfg = load_yaml("""
        test_cases:
          - name: c1
            model: m
            test_tool: vllm_bench
            vllm_bench_args:
              request_rate: 0.5
    """)
    tc = cfg.projects[0].test_cases[0]
    assert tc.request_rate is None
    assert tc.vllm_bench_args["request_rate"] == 0.5


def test_request_rate_on_evalscope_tool_warns_and_ignores(load_yaml, caplog):
    """request_rate (tune_max) only applies to vllm_bench / long_stability /
    prefix_repeat: on other tools it warns and is ignored."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            test_cases:
              - name: c1
                model: m
                test_tool: evalscope
                request_rate: tune_max
        """)
    assert any("only applies" in r.getMessage() for r in caplog.records)
    assert cfg.projects[0].test_cases[0].request_rate is None


# --------------------------------------------------------------------------- #
# repeat_rate parsing (prefix_repeat datasets)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    (0.9, 0.9), ("90%", 0.9), (1, 1.0), ("0%", 0.0), ("12.5%", 0.125),
])
def test_repeat_rate_forms(load_yaml, raw, expected):
    cfg = load_yaml(f"""
        datasets:
          ds:
            repeat_rate: {raw!r}
        test_cases: []
    """)
    assert cfg.projects[0].datasets["ds"].repeat_rate == expected


@pytest.mark.parametrize("bad", [1.5, "150%", "-10%", "abc"])
def test_repeat_rate_out_of_range_raises(load_yaml, bad):
    with pytest.raises(ValueError):
        load_yaml(f"""
            datasets:
              ds:
                repeat_rate: {bad!r}
            test_cases: []
        """)


# --------------------------------------------------------------------------- #
# case-level `prefix:` block (prefix_repeat knob overrides)
# --------------------------------------------------------------------------- #
def test_prefix_case_block_parses_and_coerces(load_yaml):
    """A prefix_repeat case's `prefix:` block parses with the SAME coercion
    as the dataset's own prefix knobs."""
    cfg = load_yaml("""
        test_cases:
          - name: p1
            model: m
            test_tool: prefix_repeat
            prefix:
              prefix_input_len: 21500
              repeat_rate: "80%"
              prefix_num: 4
              prefix_apply_chat_template: true
    """)
    assert cfg.projects[0].test_cases[0].prefix == {
        "prefix_input_len": 21500, "repeat_rate": 0.8,
        "prefix_num": 4, "prefix_apply_chat_template": True}


def test_prefix_case_block_default_none(load_yaml):
    cfg = load_yaml("""
        test_cases:
          - name: p1
            model: m
            test_tool: prefix_repeat
    """)
    assert cfg.projects[0].test_cases[0].prefix is None


def test_prefix_case_block_unknown_keys_warn_and_dropped(load_yaml, caplog):
    """Unknown keys warn and are DROPPED (unlike the evalscope_args block,
    which keeps every key: its keys feed a CLI passthrough, while these feed
    dataclasses.replace, where an unknown key would TypeError at resolution
    time). Corpus-source fields point the user at a second dataset entry."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            test_cases:
              - name: p1
                model: m
                test_tool: prefix_repeat
                prefix:
                  prefix_input_len: 512
                  dataset_path: other/corpus
        """)
    assert any("unknown prefix key" in r.getMessage() for r in caplog.records)
    assert cfg.projects[0].test_cases[0].prefix == {"prefix_input_len": 512}


def test_prefix_case_block_wrong_tool_warns_and_dropped(load_yaml, caplog):
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            test_cases:
              - name: b1
                model: m
                test_tool: vllm_bench
                prefix:
                  prefix_input_len: 512
        """)
    assert any("only applies to the prefix_repeat tool" in r.getMessage()
               for r in caplog.records)
    assert cfg.projects[0].test_cases[0].prefix is None


def test_prefix_case_block_repeat_rate_invalid_raises(load_yaml):
    """A bad case-level repeat_rate raises naming the TEST CASE (where the
    bad key lives), not "dataset"."""
    with pytest.raises(ValueError, match=r"test case 'p1': prefix"):
        load_yaml("""
            test_cases:
              - name: p1
                model: m
                test_tool: prefix_repeat
                prefix:
                  repeat_rate: "150%"
        """)


# --------------------------------------------------------------------------- #
# random_range_ratio parsing (vllm-bench-parity length band)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,expected", [
    (0.2, 0.2), ("0.2", 0.2), (0, 0.0), (1, 1.0),
])
def test_random_range_ratio_forms(load_yaml, raw, expected):
    cfg = load_yaml(f"""
        datasets:
          ds:
            random_range_ratio: {raw!r}
        test_cases: []
    """)
    assert cfg.projects[0].datasets["ds"].random_range_ratio == expected


@pytest.mark.parametrize("bad", [1.5, -0.1, "abc", True])
def test_random_range_ratio_out_of_range_raises(load_yaml, bad):
    # True is rejected outright: float(True) == 1.0 would silently pass
    with pytest.raises(ValueError):
        load_yaml(f"""
            datasets:
              ds:
                random_range_ratio: {bad!r}
            test_cases: []
        """)


def test_prefix_case_block_random_range_ratio(load_yaml, caplog):
    """random_range_ratio rides the `prefix:` block like every other knob.
    Paired with prefix_input_len (the intended usage — it expands that
    base length into a uniform band) it stays warning-free."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            test_cases:
              - name: p1
                model: m
                test_tool: prefix_repeat
                prefix:
                  prefix_input_len: 21500
                  random_range_ratio: 0.2
        """)
    assert cfg.projects[0].test_cases[0].prefix == {
        "prefix_input_len": 21500, "random_range_ratio": 0.2}
    assert not [r for r in caplog.records if "prefix block" in r.getMessage()]


def test_prefix_case_block_random_range_ratio_null_clears(load_yaml):
    """A present null clears a dataset's ratio (present-key-wins semantics,
    same as repeat_rate) instead of inheriting it."""
    cfg = load_yaml("""
        datasets:
          ds:
            random_range_ratio: 0.2
        test_cases:
          - name: p1
            model: m
            test_tool: prefix_repeat
            dataset: ds
            prefix:
              random_range_ratio: null
    """)
    assert cfg.projects[0].test_cases[0].prefix == {"random_range_ratio": None}


def test_prefix_case_block_ratio_length_conflict_warns(load_yaml, caplog):
    """random_range_ratio + an explicit prefix_length_* knob in the SAME
    block warns at load time: the explicit knobs win, the ratio is ignored
    (the runner-level check also covers cross-level conflicts)."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            test_cases:
              - name: p1
                model: m
                test_tool: prefix_repeat
                prefix:
                  random_range_ratio: 0.2
                  prefix_length_min: 100
                  prefix_length_max: 200
        """)
    assert any("random_range_ratio and a prefix_length_* knob"
               in r.getMessage() for r in caplog.records)
    # both keys kept — the precedence is resolved at run time
    assert cfg.projects[0].test_cases[0].prefix["random_range_ratio"] == 0.2


def test_prefix_case_block_random_range_ratio_invalid_raises(load_yaml):
    with pytest.raises(ValueError, match=r"test case 'p1': prefix"):
        load_yaml("""
            test_cases:
              - name: p1
                model: m
                test_tool: prefix_repeat
                prefix:
                  random_range_ratio: 1.5
        """)


def test_apply_prefix_overrides_semantics():
    """apply_prefix_overrides: case wins per key, absent keys inherit, the
    shared dataset object is never mutated, nothing-to-override returns the
    SAME object, and a present key always overrides (null/0 = clear to the
    tool default / switch length mode)."""
    ds = DatasetConfig(name="ds", repeat_rate=0.8, prefix_input_len=160,
                       prefix_output_len=16, prefix_num=1, prefix_dp=1)
    eff = apply_prefix_overrides(ds, {"prefix_input_len": 21500}, "c1")
    assert eff is not ds
    assert eff.prefix_input_len == 21500
    assert (eff.repeat_rate, eff.prefix_output_len, eff.name) == (0.8, 16, "ds")
    assert ds.prefix_input_len == 160           # shared entry untouched

    assert apply_prefix_overrides(ds, None) is ds
    assert apply_prefix_overrides(ds, {}) is ds
    assert apply_prefix_overrides(None, {"prefix_num": 4}) is None

    # present-null/0 semantics: clear the fixed length, switch to variable
    eff2 = apply_prefix_overrides(
        ds, {"prefix_input_len": 0, "prefix_length_mean": 200,
             "prefix_length_std": 10}, "c2")
    assert eff2.prefix_input_len == 0
    assert (eff2.prefix_length_mean, eff2.prefix_length_std) == (200, 10)
    assert ds.prefix_length_mean is None and ds.prefix_input_len == 160

    # the ratio override flows through like any scalar knob
    eff3 = apply_prefix_overrides(ds, {"random_range_ratio": 0.2}, "c3")
    assert eff3.random_range_ratio == 0.2
    assert ds.random_range_ratio is None


# --------------------------------------------------------------------------- #
# project-level common blocks
# --------------------------------------------------------------------------- #
def test_vllm_bench_common_block_merges_into_cases(load_yaml):
    """The project's `vllm_bench:` block lands in every case's
    vllm_bench_args; case-level values win."""
    cfg = load_yaml("""
        vllm_bench:
          max_concurrency: 1
          num_prompts: 8
          ignore_eos: true
        test_cases:
          - name: c1
            model: m
            test_tool: vllm_bench
          - name: c2
            model: m
            test_tool: vllm_bench
            vllm_bench_args:
              num_prompts: 16
    """)
    c1, c2 = cfg.projects[0].test_cases
    assert c1.vllm_bench_args == {"max_concurrency": 1, "num_prompts": 8,
                                  "ignore_eos": True}
    assert c2.vllm_bench_args == {"max_concurrency": 1, "num_prompts": 16,
                                  "ignore_eos": True}   # case-level wins


def test_vllm_bench_common_block_not_merging_into_non_bench_tools(
        load_yaml, caplog):
    """The common block only feeds the bench-family tools; an evalscope /
    evalscope_perf / lm_eval case gets an empty vllm_bench_args (with a
    warning when it carries its own block)."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            vllm_bench:
              max_concurrency: 1
            test_cases:
              - name: acc
                model: m
                test_tool: evalscope
              - name: acc2
                model: m
                test_tool: evalscope
                vllm_bench_args:
                  num_prompts: 4
        """)
    acc, acc2 = cfg.projects[0].test_cases
    assert acc.vllm_bench_args == {}
    assert acc2.vllm_bench_args == {}          # wrong tool → dropped entirely
    assert any("`vllm_bench_args` set but test_tool is 'evalscope'"
               in r.getMessage() for r in caplog.records)


def test_case_vllm_bench_args_wrong_tool_warns_and_drops(load_yaml, caplog):
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            test_cases:
              - name: acc
                model: m
                test_tool: lm_eval
                vllm_bench_args:
                  num_prompts: 4
        """)
    assert cfg.projects[0].test_cases[0].vllm_bench_args == {}
    assert any("`vllm_bench_args` set but test_tool is 'lm_eval'"
               in r.getMessage() for r in caplog.records)


def test_evalscope_perf_args_blocks_parse(load_yaml):
    """Case-level `evalscope_perf_args:` parses like the dataset level
    (verbatim keys); the runner merges them with the case winning per key."""
    cfg = load_yaml("""
        datasets:
          ds:
            evalscope_perf_args:
              max_tokens: 256
              stream: false
        test_cases:
          - name: p1
            model: m
            test_tool: evalscope_perf
            dataset: ds
            evalscope_perf_args:
              max_tokens: 512
              parallel: 4
    """)
    p = cfg.projects[0]
    assert p.datasets["ds"].evalscope_perf_args == {"max_tokens": 256,
                                                    "stream": False}
    assert p.test_cases[0].evalscope_perf_args == {"max_tokens": 512,
                                                   "parallel": 4}


def test_evalscope_perf_args_managed_flags_dropped(load_yaml, caplog):
    """Veriflow-managed perf flags (model/url/...) warn and are dropped at
    BOTH block levels; number/parallel are NOT managed (they are the load
    knobs and belong in the block)."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            datasets:
              ds:
                evalscope_perf_args:
                  url: http://evil/
                  number: 5
            test_cases:
              - name: p1
                model: m
                test_tool: evalscope_perf
                dataset: ds
                evalscope_perf_args:
                  tokenizer_path: /evil
                  parallel: 2
        """)
    p = cfg.projects[0]
    assert p.datasets["ds"].evalscope_perf_args == {"number": 5}
    assert p.test_cases[0].evalscope_perf_args == {"parallel": 2}
    msgs = [r.getMessage() for r in caplog.records]
    assert any("key 'url' is managed by veriflow" in m for m in msgs)
    assert any("key 'tokenizer_path' is managed by veriflow" in m for m in msgs)


def test_evalscope_perf_args_wrong_tool_and_type(load_yaml, caplog):
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            test_cases:
              - name: acc
                model: m
                test_tool: evalscope
                evalscope_perf_args:
                  parallel: 2
        """)
    assert cfg.projects[0].test_cases[0].evalscope_perf_args is None
    assert any("`evalscope_perf_args:` block set but test_tool is 'evalscope'"
               in r.getMessage() for r in caplog.records)
    with pytest.raises(ValueError, match="must be a mapping"):
        load_yaml("""
            datasets:
              ds:
                evalscope_perf_args: nope
            test_cases: []
        """)


def test_evalscope_common_block_merges_into_every_dataset(load_yaml, caplog):
    """The top-level `evalscope:` common block (same schema as the
    dataset/case `evalscope_args:` blocks) deep-merges into EVERY dataset's
    `evalscope_args` (dataset wins per key) — and nothing of it leaks into
    the evalscope_perf channels (a different command)."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            evalscope:
              eval_batch_size: 5
              generation_config:
                max_tokens: 100
                retries: 2
              limit: 10
            datasets:
              ds1:
                evalscope_args:
                  generation_config:
                    max_tokens: 512
              ds2: {}
            test_cases:
              - name: acc
                model: m
                test_tool: evalscope
                dataset: ds1
              - name: perf
                model: m
                test_tool: evalscope_perf
                dataset: ds2
                evalscope_perf_args:
                  parallel: 3
              - name: bench
                model: m
                test_tool: vllm_bench
                dataset: ds1
        """)
    p = cfg.projects[0]
    # common block deep-merged into EVERY dataset, dataset wins per key
    assert p.datasets["ds1"].evalscope_args == {
        "eval_batch_size": 5, "limit": 10,
        "generation_config": {"max_tokens": 512, "retries": 2}}
    assert p.datasets["ds2"].evalscope_args == {
        "eval_batch_size": 5, "limit": 10,
        "generation_config": {"max_tokens": 100, "retries": 2}}
    # nothing flows into the perf case's channel (or the bench case's)
    assert p.test_cases[1].evalscope_perf_args == {"parallel": 3}
    assert p.test_cases[0].evalscope_perf_args is None
    assert not caplog.records


def test_evalscope_case_block_passthrough_keys(load_yaml):
    """A case-level `evalscope_args:` block takes any evalscope eval
    parameter verbatim (CLI-mirror semantics — there are no 'structured
    only' keys anymore)."""
    cfg = load_yaml("""
        test_cases:
          - name: acc
            model: m
            test_tool: evalscope
            evalscope_args:
              eval_batch_size: 9
              some_unknown_flag: 1
              dataset_args:
                subset_list: [high]
    """)
    tc = cfg.projects[0].test_cases[0]
    assert tc.evalscope_args == {"eval_batch_size": 9,
                                 "some_unknown_flag": 1,
                                 "dataset_args": {"subset_list": ["high"]}}


def test_evalscope_case_block_wrong_tools_warn_and_drop(load_yaml, caplog):
    """The case-level block only applies to the evalscope accuracy tool —
    vllm_bench drops it with a generic hint, evalscope_perf with a pointer
    at its own block (evalscope_perf_args)."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            test_cases:
              - name: b1
                model: m
                test_tool: vllm_bench
                evalscope_args:
                  limit: 2
              - name: p1
                model: m
                test_tool: evalscope_perf
                evalscope_args:
                  limit: 2
        """)
    assert cfg.projects[0].test_cases[0].evalscope_args is None
    assert cfg.projects[0].test_cases[1].evalscope_args is None
    msgs = [r.getMessage() for r in caplog.records]
    assert any("only applies to the evalscope accuracy tool" in m for m in msgs)
    assert any("evalscope perf takes its case-level flags in "
               "`evalscope_perf_args:`" in m for m in msgs)


def test_evalscope_case_block_wrong_tool_absent_defaults_to_vllm_bench(
        load_yaml, caplog):
    """A case without `test_tool` defaults to vllm_bench — its
    `evalscope_args:` block must warn too (the absent-tool hole)."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            test_cases:
              - name: b1
                model: m
                evalscope_args:
                  limit: 2
        """)
    assert cfg.projects[0].test_cases[0].evalscope_args is None
    assert any("`evalscope_args:` block set but test_tool is 'vllm_bench'"
               in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------- #
# evalscope_args block guards (managed flags / payload hints / dataset_id)
# --------------------------------------------------------------------------- #
def test_evalscope_block_dataset_id_in_block_raises(load_yaml):
    """`modelscope_dataset_id` is a dataset-level FIELD (raw-store source),
    not a block key — even when the same key is legitimate outside it."""
    with pytest.raises(ValueError,
                       match="dataset-level field.*not an evalscope_args"):
        load_yaml("""
            datasets:
              ds1:
                evalscope_args:
                  modelscope_dataset_id: AI-ModelScope/gsm8k
        """)
    # ...while the dataset-level field itself still parses
    cfg = load_yaml("""
        datasets:
          ds1:
            modelscope_dataset_id: AI-ModelScope/gsm8k
    """)
    assert cfg.projects[0].datasets["ds1"].modelscope_dataset_id == \
        "AI-ModelScope/gsm8k"


def test_evalscope_block_managed_flags_warn_and_drop(load_yaml, caplog):
    """Flags veriflow itself builds (model/api-url/...) are dropped from
    the block with a warning — they would silently fight the runner."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            datasets:
              ds1:
                evalscope_args:
                  model: rogue
                  api_url: http://elsewhere
                  limit: 3
        """)
    assert cfg.projects[0].datasets["ds1"].evalscope_args == {"limit": 3}
    assert sum("managed by veriflow" in r.getMessage()
               for r in caplog.records) == 2


def test_evalscope_block_evalscope_prefixed_keys_warn_and_drop(load_yaml,
                                                               caplog):
    """Other evalscope_-prefixed keys look like old spellings/typos —
    dropped with a warning."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            datasets:
              ds1:
                evalscope_args:
                  evalscope_something: 1
                  limit: 3
        """)
    assert cfg.projects[0].datasets["ds1"].evalscope_args == {"limit": 3}
    assert any("looks like an old evalscope_* spelling" in r.getMessage()
               for r in caplog.records)


def test_evalscope_block_payload_hint_keys_warn_but_kept(load_yaml, caplog):
    """Keys that only make sense INSIDE dataset_args warn when written flat
    at block top level but are KEPT — dropping would silently eval the
    wrong subset (a late argparse error beats a wrong result)."""
    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg = load_yaml("""
            datasets:
              ds1:
                evalscope_args:
                  subset_list: [high]
                  eval_split: validation
                  limit: 3
        """)
    assert cfg.projects[0].datasets["ds1"].evalscope_args == {
        "subset_list": ["high"], "eval_split": "validation", "limit": 3}
    assert sum("INSIDE the dataset_args payload" in r.getMessage()
               for r in caplog.records) == 2
    # `few_shot_num` is dual-use (a real CLI flag AND a payload key): no warn
    with caplog.at_level("WARNING", logger="veriflow.config"):
        load_yaml("""
            datasets:
              ds1:
                evalscope_args:
                  few_shot_num: 3
        """)
    assert not any("few_shot_num" in r.getMessage() for r in caplog.records)


def test_evalscope_block_key_normalization(load_yaml, caplog):
    """Leading `--` stripped and dashes -> underscores: `--dataset-args` and
    `dataset_args` are the same key; a post-normalization collision warns
    (later spelling wins)."""
    cfg = load_yaml("""
        datasets:
          ds1:
            evalscope_args:
              --eval-batch-size: 7
              judge-strategy: normal
    """)
    assert cfg.projects[0].datasets["ds1"].evalscope_args == {
        "eval_batch_size": 7, "judge_strategy": "normal"}

    with caplog.at_level("WARNING", logger="veriflow.config"):
        cfg2 = load_yaml("""
            datasets:
              ds1:
                evalscope_args:
                  eval_batch_size: 7
                  eval-batch-size: 9
        """)
    assert cfg2.projects[0].datasets["ds1"].evalscope_args == {
        "eval_batch_size": 9}
    assert any("normalize to the same key" in r.getMessage()
               for r in caplog.records)


def test_evalscope_block_non_mapping_raises(load_yaml):
    with pytest.raises(ValueError, match="must be a mapping"):
        load_yaml("""
            datasets:
              ds1:
                evalscope_args: just a string
        """)
    with pytest.raises(ValueError, match="must be a mapping"):
        load_yaml("""
            evalscope: 42
        """)


def test_evalscope_block_json_flags_take_dict_or_string(load_yaml):
    """generation_config / dataset_args take a dict (structured) or a string
    (verbatim CLI value); anything else raises."""
    cfg = load_yaml("""
        datasets:
          ds1:
            evalscope_args:
              generation_config: '{"max_tokens": 100}'
              dataset_args: '{"ds1": {"subset_list": ["high"]}}'
    """)
    assert cfg.projects[0].datasets["ds1"].evalscope_args == {
        "generation_config": '{"max_tokens": 100}',
        "dataset_args": '{"ds1": {"subset_list": ["high"]}}'}
    with pytest.raises(ValueError, match="'generation_config' takes"):
        load_yaml("""
            datasets:
              ds1:
                evalscope_args:
                  generation_config: 42
        """)
    with pytest.raises(ValueError, match="'dataset_args' takes"):
        load_yaml("""
            datasets:
              ds1:
                evalscope_args:
                  dataset_args: [1, 2]
        """)


def test_evalscope_three_level_merge_plain_flags_too(load_yaml):
    """The three-level precedence applies to EVERY key — plain CLI flags
    included — and a common-block dataset_args payload is shared by every
    task (deep-merged per key)."""
    cfg = load_yaml("""
        evalscope:
          limit: 100
          dataset_args:
            trust_remote_code: true
        datasets:
          ds1:
            evalscope_args:
              limit: 50
              dataset_args:
                subset_list: [high]
        test_cases:
          - name: acc1
            model: m
            test_tool: evalscope
            dataset: ds1
            evalscope_args:
              limit: 2
              generation_config:
                temperature: 0.0
    """)
    p = cfg.projects[0]
    # load-time bake: common < dataset
    assert p.datasets["ds1"].evalscope_args == {
        "limit": 50,
        "dataset_args": {"trust_remote_code": True,
                         "subset_list": ["high"]}}
    # case block parsed separately (runner merges: dataset < extra < block)
    assert p.test_cases[0].evalscope_args == {
        "limit": 2, "generation_config": {"temperature": 0.0}}


# --------------------------------------------------------------------------- #
# nodes / models
# --------------------------------------------------------------------------- #
def test_node_parsing_and_defaults(load_yaml):
    cfg = load_yaml("""
        nodes:
          local:
            host: localhost
          box2:
            host: 192.168.1.2
            user: root
            port: 2222
            key_path: /home/me/.ssh/id_rsa
            vllm_bin: /opt/vllm
            env:
              OMP_NUM_THREADS: "8"
    """)
    nodes = cfg.projects[0].nodes
    assert nodes["local"].is_local
    n2 = nodes["box2"]
    assert not n2.is_local
    assert n2.host == "192.168.1.2"
    assert n2.user == "root"
    assert n2.port == 2222
    assert n2.key_path == "/home/me/.ssh/id_rsa"
    assert n2.vllm_bin == "/opt/vllm"
    assert n2.env["OMP_NUM_THREADS"] == "8"


def test_model_parsing_defaults(load_yaml):
    cfg = load_yaml("""
        models:
          m:
            path: /models/m
    """)
    m = cfg.projects[0].models["m"]
    assert m.path == "/models/m"
    assert m.trust_remote_code is True   # default
    assert m.tensor_parallel_size == 0
    assert m.served_model_name == ""


def test_vllm_block_becomes_flags(load_yaml):
    cfg = load_yaml("""
        vllm:
          port: 8123
          enable_prefix_caching: true
        test_cases: []
    """)
    assert cfg.projects[0].vllm.flags == {"port": 8123,
                                          "enable_prefix_caching": True}


# --------------------------------------------------------------------------- #
# external_server and deploy cases
# --------------------------------------------------------------------------- #
def test_external_server_case(load_yaml):
    cfg = load_yaml("""
        external_server: {}
        test_cases:
          - name: ext
            model: m
            test_tool: vllm_bench
            external_server:
              host: 10.0.0.10
              port: 9000
              wait_timeout: 60
    """)
    ext = cfg.projects[0].test_cases[0].external_server
    assert isinstance(ext, ExternalServer)
    assert ext.host == "10.0.0.10"
    assert ext.port == 9000
    assert ext.wait_timeout == 60
    assert ext.base_url == "http://10.0.0.10:9000"
    assert str(ext) == "10.0.0.10:9000"


def test_external_server_defaults(load_yaml):
    """Only port is required; host defaults to 127.0.0.1, wait_timeout to
    600s."""
    cfg = load_yaml("""
        external_server: {}
        test_cases:
          - name: ext
            model: m
            test_tool: vllm_bench
            external_server:
              port: 8000
    """)
    ext = cfg.projects[0].test_cases[0].external_server
    assert ext.host == "127.0.0.1"
    assert ext.port == 8000
    assert ext.wait_timeout == 600


@pytest.mark.parametrize("raw", ["just-a-string", 5, [1, 2]])
def test_external_server_non_mapping_raises(load_yaml, raw):
    with pytest.raises(ValueError):
        load_yaml(f"""
            external_server: {{}}
            test_cases:
              - name: ext
                model: m
                test_tool: vllm_bench
                external_server: {raw!r}
        """)


def test_external_server_missing_port_raises(load_yaml):
    with pytest.raises(ValueError, match="port is required"):
        load_yaml("""
            external_server: {}
            test_cases:
              - name: ext
                model: m
                test_tool: vllm_bench
                external_server: {}
        """)


# --- online-service flavor (base_url / api_key / model) -------------- #
def test_external_server_base_url_flavor(load_yaml):
    """base_url mode: host/port parse from the URL, token/model round-trip,
    and the URL helpers reflect the online service."""
    cfg = load_yaml("""
        external_server: {}
        test_cases:
          - name: ext
            model: m
            test_tool: evalscope
            external_server:
              base_url: https://api.example.com/compatible-mode/v1/
              api_key: sk-secret
              model: deepseek-chat
              wait_timeout: 30
    """)
    ext = cfg.projects[0].test_cases[0].external_server
    assert ext.api_base_url == "https://api.example.com/compatible-mode/v1"
    assert ext.host == "api.example.com"
    assert ext.port == 443                       # https default
    assert ext.api_key == "sk-secret"
    assert ext.model == "deepseek-chat"
    assert ext.wait_timeout == 30
    # display root / API root / readiness probe
    assert ext.base_url == "https://api.example.com/compatible-mode/v1"
    assert ext.api_url == "https://api.example.com/compatible-mode/v1"
    assert ext.probe_url == \
        "https://api.example.com/compatible-mode/v1/models"
    assert str(ext) == "https://api.example.com/compatible-mode/v1"


def test_external_server_base_url_http_default_port(load_yaml):
    cfg = load_yaml("""
        external_server: {}
        test_cases:
          - name: ext
            model: m
            test_tool: evalscope
            external_server:
              base_url: http://10.0.0.5:8080/v1
    """)
    ext = cfg.projects[0].test_cases[0].external_server
    assert ext.host == "10.0.0.5"
    assert ext.port == 8080
    assert ext.api_base_url == "http://10.0.0.5:8080/v1"


def test_external_server_base_url_bad_scheme_raises(load_yaml):
    with pytest.raises(ValueError, match="full http\\(s\\) URL"):
        load_yaml("""
            external_server: {}
            test_cases:
              - name: ext
                model: m
                test_tool: evalscope
                external_server:
                  base_url: api.example.com/v1
        """)


def test_external_server_base_url_wins_over_port(load_yaml, caplog):
    """base_url and port in the merged block: base_url wins, with a
    warning (the port typically leaks in from the project defaults)."""
    with caplog.at_level(logging.WARNING, logger="veriflow.config"):
        cfg = load_yaml("""
            external_server: {}
            test_cases:
              - name: ext
                model: m
                test_tool: evalscope
                external_server:
                  base_url: https://api.example.com/v1
                  port: 8000
        """)
    ext = cfg.projects[0].test_cases[0].external_server
    assert ext.api_base_url == "https://api.example.com/v1"
    assert ext.port == 443                       # parsed from the URL
    assert "base_url wins" in caplog.text


def test_external_server_unknown_key_raises(load_yaml):
    with pytest.raises(ValueError, match="unknown external_server key"):
        load_yaml("""
            external_server: {}
            test_cases:
              - name: ext
                model: m
                test_tool: evalscope
                external_server:
                  base-url: https://api.example.com/v1
        """)


def test_external_server_base_url_project_defaults(load_yaml):
    """Project block carries base_url/api_key; the case adds only its
    model override (the empty-marker inheritance of the online flavor)."""
    cfg = load_yaml("""
        external_server:
          base_url: https://api.siliconflow.cn/v1
          api_key: sk-top
        test_cases:
          - name: a
            model: m
            test_tool: evalscope
            external_server:
              model: Qwen/Qwen3-8B
          - name: b
            model: m
            test_tool: evalscope
            external_server: {}
    """)
    a, b = cfg.projects[0].test_cases
    assert a.external_server.api_base_url == "https://api.siliconflow.cn/v1"
    assert a.external_server.api_key == "sk-top"
    assert a.external_server.model == "Qwen/Qwen3-8B"
    assert b.external_server.model is None       # not inherited from a


def test_external_server_case_without_any_model_name_warns(
        load_yaml, caplog):
    """External case with no ext.model and a model entry carrying neither
    served_model_name nor path: nothing to put in the requests' model
    field — a loud warning at load (bench would auto-pick; other tools
    send an empty name)."""
    with caplog.at_level(logging.WARNING, logger="veriflow.config"):
        load_yaml("""
            external_server: {}
            models:
              bare: {}
            test_cases:
              - name: ext
                model: bare
                test_tool: evalscope
                external_server:
                  base_url: https://api.example.com/v1
                  model: has-one
              - name: ext2
                model: bare
                test_tool: evalscope
                external_server:
                  base_url: https://api.example.com/v1
    """)
    assert "no model name to request" in caplog.text
    assert "ext2" in caplog.text and "'ext'" not in caplog.text


# --------------------------------------------------------------------------- #
# external-server readiness probe (online base_url flavor)
# --------------------------------------------------------------------------- #
class _Resp:
    def __init__(self, status_code):
        self.status_code = status_code


def _probe_ext(**kw):
    """An online-service ExternalServer (base_url flavor)."""
    return ExternalServer(api_base_url="https://api.example.com/v1",
                          **kw)


def test_wait_external_ready_online_ok(monkeypatch):
    """Any HTTP response from GET {base_url}/models = ready (with the
    Bearer header when a token is configured)."""
    from veriflow.orchestrator import VeriflowOrchestrator

    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append((url, headers))
        return _Resp(200)

    monkeypatch.setattr("veriflow.orchestrator.requests.get", fake_get)
    ext = _probe_ext(api_key="sk-x")
    ready, err = VeriflowOrchestrator._wait_external_ready(ext, 10)
    assert ready and err == ""
    assert calls == [("https://api.example.com/v1/models",
                      {"Authorization": "Bearer sk-x"})]


def test_wait_external_ready_online_token_rejected(monkeypatch):
    """401/403 from an online service = the token is bad → fail FAST (no
    retry loop): a reachable service rejecting auth dooms every test
    request identically."""
    from veriflow.orchestrator import VeriflowOrchestrator

    calls = []

    def fake_get(url, headers=None, timeout=None):
        calls.append(url)
        return _Resp(401)

    monkeypatch.setattr("veriflow.orchestrator.requests.get", fake_get)
    ready, err = VeriflowOrchestrator._wait_external_ready(
        _probe_ext(api_key="sk-bad"), 10)
    assert not ready
    assert "API_KEY rejected" in err and "401" in err
    assert len(calls) == 1            # fast-fail: no second probe


def test_wait_external_ready_online_unreachable_then_ok(monkeypatch):
    """Connection errors keep polling until the deadline (the service may
    still be spinning up); then any response is ready."""
    import time as _time

    import requests as _requests

    from veriflow.orchestrator import VeriflowOrchestrator

    replies = [_requests.RequestException("conn refused"),
               _requests.RequestException("conn refused"),
               _Resp(404)]

    def fake_get(url, headers=None, timeout=None):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    sleeps = []
    monkeypatch.setattr("veriflow.orchestrator.requests.get", fake_get)
    monkeypatch.setattr(_time, "sleep", lambda s: sleeps.append(s))
    ready, _ = VeriflowOrchestrator._wait_external_ready(_probe_ext(), 10)
    assert ready and len(sleeps) == 2        # one sleep per failed probe


def test_wait_external_ready_hostport_401_is_ready(monkeypatch):
    """host:port servers probe /health and ANY response counts as ready —
    the 401/403 fast-fail applies to online services only (a local vLLM
    /health never authenticates)."""
    from veriflow.orchestrator import VeriflowOrchestrator

    monkeypatch.setattr("veriflow.orchestrator.requests.get",
                        lambda url, headers=None, timeout=None:
                        _Resp(401))
    ext = ExternalServer(host="10.0.0.1", port=8000)
    ready, err = VeriflowOrchestrator._wait_external_ready(ext, 10)
    assert ready and err == ""


def test_deploy_multinode_parsing(load_yaml):
    cfg = load_yaml("""
        test_cases:
          - name: dp
            model: m
            test_tool: vllm_bench
            deploy:
              nodes:
                - node: n0
                  role: master
                - node: n1
                  role: worker
                  vllm_flags:
                    headless: true
    """)
    deploy = cfg.projects[0].test_cases[0].deploy
    assert isinstance(deploy, MultiNodeDeploy)
    assert [r.node for r in deploy.nodes] == ["n0", "n1"]
    assert deploy.nodes[1].vllm_flags == {"headless": True}


def test_deploy_pd_disaggregation_parsing(load_yaml):
    cfg = load_yaml("""
        test_cases:
          - name: pd
            model: m
            test_tool: vllm_bench
            deploy:
              kind: pd_disaggregation
              groups:
                - role: prefill
                  dp_size: 1
                  tp_size: 4
                  placements:
                    - node: p0
                - role: decode
              proxy:
                script: /opt/proxy.py
                port: 1999
    """)
    deploy = cfg.projects[0].test_cases[0].deploy
    assert isinstance(deploy, PDDeploy)
    assert [g.role for g in deploy.groups] == ["prefill", "decode"]
    assert deploy.groups[0].placements[0].node == "p0"
    assert deploy.proxy.script == "/opt/proxy.py"
    assert deploy.proxy.port == 1999


def test_deploy_and_external_server_both_set_now_rejected(load_yaml):
    """A vllm-managed project (no project-level external_server block)
    carrying a case-level `external_server` key is now a hard config error
    — engines cannot be mixed in one project (the old 'deploy wins'
    fallback is gone)."""
    with pytest.raises(ValueError, match="vllm-managed project.*case-level "
                                         "'external_server' key"):
        load_yaml("""
            test_cases:
              - name: c
                model: m
                test_tool: vllm_bench
                deploy:
                  nodes: [{node: n0}]
                external_server:
                  host: 10.0.0.9
                  port: 8000
        """)


def test_external_project_rejects_vllm_serving_fields(load_yaml):
    """In an external_server project, a case configuring vllm-managed
    serving fields (vllm_flags / deploy / non-baseline spec_method) is a
    hard config error — one engine per project."""
    with pytest.raises(ValueError, match="external_server project.*vllm_flags"):
        load_yaml("""
            external_server: {host: 127.0.0.1, port: 8000}
            test_cases:
              - name: c
                model: m
                test_tool: vllm_bench
                dataset: d
                vllm_flags: {port: 9000}
        """)
    with pytest.raises(ValueError, match="external_server project.*deploy"):
        load_yaml("""
            external_server: {host: 127.0.0.1, port: 8000}
            test_cases:
              - name: c
                model: m
                test_tool: vllm_bench
                dataset: d
                deploy:
                  nodes: [{node: n0}]
        """)
    with pytest.raises(ValueError,
                       match=r"external_server project.*spec_method"):
        load_yaml("""
            external_server: {host: 127.0.0.1, port: 8000}
            test_cases:
              - name: c
                model: m
                test_tool: vllm_bench
                dataset: d
                spec_method: eagle3
        """)


def test_external_project_default_flip(load_yaml):
    """In an external_server project, a case with NO case-level
    external_server key defaults to external — it inherits the project
    block (the implicit `external_server: {}` marker). This is the key
    behavior flip vs the old 'project block alone never flips a case'."""
    cfg = load_yaml("""
        external_server:
          host: 10.0.0.5
          port: 8123
          wait_timeout: 90
        test_cases:
          - name: ext
            model: m
            test_tool: vllm_bench
            dataset: d
    """)
    ext = cfg.projects[0].test_cases[0].external_server
    assert isinstance(ext, ExternalServer)
    assert ext.host == "10.0.0.5"
    assert ext.port == 8123
    assert ext.wait_timeout == 90


def test_project_engine_field(load_yaml):
    """Project.engine reflects the declared engine."""
    cfg_vllm = load_yaml("""
        vllm: {port: 8000}
        test_cases: []
    """)
    assert cfg_vllm.projects[0].engine == "vllm"
    cfg_default = load_yaml("test_cases: []")
    assert cfg_default.projects[0].engine == "vllm"   # no block -> default vllm
    cfg_ext = load_yaml("""
        external_server: {host: 127.0.0.1, port: 8000}
        test_cases: []
    """)
    assert cfg_ext.projects[0].engine == "external_server"


def test_engine_mutual_exclusivity(load_yaml):
    """vllm: + external_server: cannot coexist; sglang: is a peer for the
    check but a pure sglang project is rejected (serving not implemented)."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        load_yaml("""
            vllm: {port: 8000}
            external_server: {host: 127.0.0.1, port: 9000}
            test_cases: []
        """)
    with pytest.raises(ValueError, match="mutually exclusive"):
        load_yaml("""
            vllm: {port: 8000}
            sglang: {port: 8001}
            test_cases: []
        """)
    with pytest.raises(ValueError, match="mutually exclusive"):
        load_yaml("""
            external_server: {host: 127.0.0.1, port: 9000}
            sglang: {port: 8001}
            test_cases: []
        """)
    with pytest.raises(ValueError, match="sglang serving is not yet "
                                         "implemented"):
        load_yaml("""
            sglang: {port: 8001}
            test_cases: []
        """)


# --------------------------------------------------------------------------- #
# project-level `external_server:` defaults block
# --------------------------------------------------------------------------- #
def test_external_server_project_defaults_empty_marker(load_yaml):
    """Project block + empty `{}` case marker: all three values inherited."""
    cfg = load_yaml("""
        external_server:
          host: 10.0.0.5
          port: 8123
          wait_timeout: 90
        test_cases:
          - name: ext
            model: m
            test_tool: vllm_bench
            external_server: {}
    """)
    ext = cfg.projects[0].test_cases[0].external_server
    assert isinstance(ext, ExternalServer)
    assert ext.host == "10.0.0.5"
    assert ext.port == 8123
    assert ext.wait_timeout == 90
    assert ext.base_url == "http://10.0.0.5:8123"
    assert str(ext) == "10.0.0.5:8123"


def test_external_server_project_defaults_per_key_override(load_yaml):
    """Case-level keys win per key; absent keys inherit the project value."""
    cfg = load_yaml("""
        external_server:
          host: 10.0.0.5
          port: 8123
          wait_timeout: 90
        test_cases:
          - name: ext
            model: m
            test_tool: vllm_bench
            external_server: {port: 9001, wait_timeout: 30}
    """)
    ext = cfg.projects[0].test_cases[0].external_server
    assert ext.host == "10.0.0.5"        # inherited
    assert ext.port == 9001              # case wins
    assert ext.wait_timeout == 30        # case wins


def test_external_server_project_block_flips_all_cases(load_yaml):
    """The project block flips EVERY case to external: a case with the
    `{}` marker inherits the project defaults, AND a case with NO
    case-level key also inherits them (the implicit `external_server: {}`
    marker). One engine per project — there is no 'managed' case in an
    external_server project."""
    cfg = load_yaml("""
        external_server: {host: 10.0.0.5, port: 8123}
        test_cases:
          - name: ext
            model: m
            test_tool: vllm_bench
            external_server: {}
          - name: inherited
            model: m
            test_tool: vllm_bench
    """)
    tcs = cfg.projects[0].test_cases
    assert tcs[0].external_server is not None
    assert tcs[0].external_server.port == 8123
    assert tcs[1].external_server is not None          # flipped, not None
    assert tcs[1].external_server.port == 8123         # inherited defaults


def test_external_server_project_partial_block_case_supplies_port(load_yaml):
    """The project block may be partial (host only); the case supplies the
    port; wait_timeout falls back to the built-in default."""
    cfg = load_yaml("""
        external_server:
          host: 10.0.0.5
        test_cases:
          - name: ext
            model: m
            test_tool: vllm_bench
            external_server: {port: 8000}
    """)
    ext = cfg.projects[0].test_cases[0].external_server
    assert ext.host == "10.0.0.5"
    assert ext.port == 8000
    assert ext.wait_timeout == 600


def test_external_server_project_block_without_port_raises(load_yaml):
    with pytest.raises(ValueError, match="port is required"):
        load_yaml("""
            external_server:
              host: 10.0.0.5
            test_cases:
              - name: ext
                model: m
                test_tool: vllm_bench
                external_server: {}
        """)


@pytest.mark.parametrize("raw", ["oops", 5])
def test_external_server_project_block_non_mapping_raises(load_yaml, raw):
    with pytest.raises(ValueError, match="must be a mapping"):
        load_yaml(f"""
            external_server: {raw!r}
            test_cases:
              - name: ext
                model: m
                test_tool: vllm_bench
                external_server: {{}}
        """)


def test_external_server_project_empty_block_is_no_defaults(load_yaml):
    """An empty project block means no defaults (same as absent)."""
    cfg = load_yaml("""
        external_server: {}
        test_cases:
          - name: ext
            model: m
            test_tool: vllm_bench
            external_server: {port: 8000}
    """)
    ext = cfg.projects[0].test_cases[0].external_server
    assert ext.host == "127.0.0.1"
    assert ext.port == 8000
    assert ext.wait_timeout == 600


def test_external_server_case_null_host_wins_as_null(load_yaml):
    """An explicitly-null case key does NOT re-inherit the project value —
    it wins as null and falls back to the built-in default."""
    cfg = load_yaml("""
        external_server: {host: 10.0.0.5, port: 8123}
        test_cases:
          - name: ext
            model: m
            test_tool: vllm_bench
            external_server: {host: null}
    """)
    ext = cfg.projects[0].test_cases[0].external_server
    assert ext.host == "127.0.0.1"
    assert ext.port == 8123


def test_external_server_case_null_port_wins_and_raises(load_yaml):
    with pytest.raises(ValueError, match="port is required"):
        load_yaml("""
            external_server: {port: 8123}
            test_cases:
              - name: ext
                model: m
                test_tool: vllm_bench
                external_server: {port: null}
        """)


def test_external_server_project_port_string_coerces(load_yaml):
    cfg = load_yaml("""
        external_server: {port: "8000"}
        test_cases:
          - name: ext
            model: m
            test_tool: vllm_bench
            external_server: {}
    """)
    ext = cfg.projects[0].test_cases[0].external_server
    assert ext.port == 8000
    assert ext.base_url == "http://127.0.0.1:8000"


def test_external_server_project_block_deploy_case_now_rejected(load_yaml):
    """An external_server project cannot carry a deploy case — that is
    vllm-managed serving mixed with the external engine, now a hard
    config error (the old 'project block never flips a case, deploy
    stays managed, no warning' behavior is gone)."""
    with pytest.raises(ValueError, match="external_server project.*deploy"):
        load_yaml("""
            external_server: {host: 10.0.0.5, port: 8123}
            test_cases:
              - name: dp
                model: m
                test_tool: vllm_bench
                deploy:
                  nodes: [{node: n0}]
        """)


# --------------------------------------------------------------------------- #
# mooncake_master block — the Mooncake master /metrics source for the
# per-case DRAM/SSD prefix-cache hit rates (PREFERRED when configured)
# --------------------------------------------------------------------------- #
def test_mooncake_master_block_parses(load_yaml):
    """host/port round-trip; works for an external_server project AND a
    vllm-managed one (the block is engine-agnostic — a metrics source
    only, never a routing target)."""
    from veriflow.config import MooncakeMaster
    cfg = load_yaml("""
        external_server: {}
        mooncake_master:
          host: 10.246.63.49
          port: 9003
        test_cases:
          - name: ext
            model: m
            test_tool: prefix_repeat
            external_server: {port: 8636}
    """)
    mm = cfg.projects[0].mooncake_master
    assert isinstance(mm, MooncakeMaster)
    assert mm.host == "10.246.63.49"
    assert mm.port == 9003
    assert str(mm) == "10.246.63.49:9003"
    # a vllm-managed project may configure it just the same
    cfg2 = load_yaml("""
        mooncake_master: {host: 10.0.0.9, port: 9003}
        test_cases: []
    """)
    assert cfg2.projects[0].mooncake_master.port == 9003
    assert cfg2.projects[0].engine == "vllm"


def test_mooncake_master_host_defaults(load_yaml):
    """Only port is required; host defaults to 127.0.0.1."""
    cfg = load_yaml("""
        mooncake_master: {port: 9003}
        test_cases: []
    """)
    mm = cfg.projects[0].mooncake_master
    assert mm.host == "127.0.0.1"
    assert mm.port == 9003


def test_mooncake_master_absent_or_null(load_yaml):
    """No block, or a present-but-null block (a natural mid-edit state,
    same tolerance as the engine blocks) → None: DRAM/SSD keep coming from
    the server's own /metrics tier counters."""
    cfg = load_yaml("""
        test_cases: []
    """)
    assert cfg.projects[0].mooncake_master is None
    cfg = load_yaml("""
        mooncake_master:
        test_cases: []
    """)
    assert cfg.projects[0].mooncake_master is None


@pytest.mark.parametrize("raw", ["just-a-string", 5, [1, 2]])
def test_mooncake_master_non_mapping_raises(load_yaml, raw):
    with pytest.raises(ValueError, match="mooncake_master must be a mapping"):
        load_yaml(f"""
            mooncake_master: {raw!r}
            test_cases: []
        """)


def test_mooncake_master_unknown_key_raises(load_yaml):
    with pytest.raises(ValueError, match="mooncake_master.*unknown key"):
        load_yaml("""
            mooncake_master: {host: h, port: 9003, uri: http://x}
            test_cases: []
        """)


def test_mooncake_master_missing_port_raises(load_yaml):
    with pytest.raises(ValueError, match="mooncake_master.port is required"):
        load_yaml("""
            mooncake_master: {host: 10.246.63.49}
            test_cases: []
        """)


@pytest.mark.parametrize("port", ["abc", 0, -1, None])
def test_mooncake_master_bad_port_raises(load_yaml, port):
    with pytest.raises(ValueError, match="mooncake_master.port"):
        load_yaml(f"""
            mooncake_master: {{port: {port!r}}}
            test_cases: []
        """)


# --------------------------------------------------------------------------- #
# VeriflowConfig
# --------------------------------------------------------------------------- #
def test_missing_config_file_raises():
    from veriflow.config import load_config
    with pytest.raises(FileNotFoundError):
        load_config("/nonexistent/vf/config.yaml")


def test_non_mapping_config_raises(tmp_path):
    from veriflow.config import load_config
    p = tmp_path / "bad.yaml"
    p.write_text("- just\n- a\n- list\n")
    with pytest.raises(ValueError):
        load_config(str(p))


def test_test_case_dataclass_direct_construction():
    """The dataclasses are importable and constructible directly (runners'
    tests build TestCases by hand)."""
    tc = VFTestCase(name="c", model="m", test_tool="vllm_bench")
    assert tc.name == "c"
    c = Criterion(metric="x", op=">=", value=1.0)
    assert (c.metric, c.op, c.value) == ("x", ">=", 1.0)


# --------------------------------------------------------------------------- #
# text_quality enable toggle (report-only scan gate)
# --------------------------------------------------------------------------- #
def test_text_quality_default_off(load_yaml):
    cfg = load_yaml("""
        test_cases:
          - {name: c1, model: m, test_tool: evalscope, dataset: d}
    """)
    assert cfg.projects[0].test_cases[0].text_quality_enabled is False


def test_text_quality_enabled(load_yaml):
    cfg = load_yaml("""
        test_cases:
          - {name: c1, model: m, test_tool: evalscope, dataset: d, text_quality: true}
    """)
    assert cfg.projects[0].test_cases[0].text_quality_enabled is True


def test_text_quality_per_case_mixed(load_yaml):
    # The switch is per test case: enabling one does not affect the others.
    cfg = load_yaml("""
        test_cases:
          - {name: c1, model: m, test_tool: evalscope, dataset: d, text_quality: true}
          - {name: c2, model: m, test_tool: evalscope, dataset: d}
    """)
    tc = cfg.projects[0].test_cases
    assert tc[0].text_quality_enabled is True
    assert tc[1].text_quality_enabled is False

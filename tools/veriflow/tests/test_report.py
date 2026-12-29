"""Unit tests for :mod:`veriflow.report` — the three report artifacts.

Covers ``TestCaseRecord.as_dict``'s optional-field semantics, the markdown
report's summary table (pass/fail icons, the 测试数据量 / request-rate
columns, prefix-cache line, criteria table, pipe escaping), the per-tool
``_data_counts`` mapping behind the 测试数据量 fields, the 测试环境配置
chapter (serve
command dedup across warm-server reuse, external-server entries, the
configured ``env:`` block section with secret redaction), the per-case
测试命令 section, the full JSON, and the tiny agent summary
(failure reasons, failed criteria, server log paths). The in-progress
snapshot (``planned_total``) covers the ⚠️ progress marker and the
``planned_total``/``complete`` JSON fields; the interim-report tests drive
``run_project`` (resolution-failure cases — no server) to check the
artifacts are rewritten after every case and survive an interruption.
"""
from __future__ import annotations

import json
import os

import pytest

from veriflow.config import Criterion
from veriflow.criteria import evaluate_criteria
from veriflow.metrics import MetricSet
from veriflow.report import (ReportGenerator, _fmt_num, _fmt_pct,
                             TestCaseRecord as VFTestCaseRecord)
from veriflow.runners.base import CaseResult
from veriflow.runners.prefix_repeat import VLLM_BENCH_DEFAULT_NUM_PROMPTS


def test_fmt_num():
    """Compact table rendering: trailing zeros trimmed, 6 significant
    digits, None -> '-'."""
    assert _fmt_num(None) == "-"
    assert _fmt_num(60000.0) == "60000"
    assert _fmt_num(679.4064278749943) == "679.406"
    assert _fmt_num(8) == "8"
    assert _fmt_num(0.8823529411764706) == "0.882353"
    assert _fmt_num("not-a-num") == "not-a-num"


def _metrics(**kv) -> MetricSet:
    ms = MetricSet()
    for k, v in kv.items():
        ms.set(k, v)
    return ms


def _verdict(criteria, **kv):
    return evaluate_criteria(criteria, _metrics(**kv))


def _record(**kw) -> VFTestCaseRecord:
    """A passing vllm_bench record by default; override via kwargs."""
    defaults = dict(
        project="proj", case_name="c1", model="m", node="local",
        test_tool="vllm_bench", dataset="ds",
        concurrency=1,
        result=CaseResult(case_name="c1", tool="vllm_bench",
                          raw={"output_throughput": 120.0}, duration_s=1.234),
        verdict=_verdict([Criterion("output_throughput", ">=", 100)],
                         output_throughput=120.0),
        metrics={"output_throughput": 120.0},
    )
    defaults.update(kw)
    return VFTestCaseRecord(**defaults)


@pytest.fixture
def report(tmp_path):
    def _generate(records, run_id="run-x", planned_total=None,
                  env_config=None):
        rg = ReportGenerator(records, str(tmp_path), run_id,
                             planned_total=planned_total,
                             env_config=env_config)
        return rg.generate(), tmp_path
    return _generate


# --------------------------------------------------------------------------- #
# TestCaseRecord.as_dict
# --------------------------------------------------------------------------- #
def test_record_as_dict_required_fields():
    d = _record().as_dict()
    assert d["project"] == "proj"
    assert d["test_case"] == "c1"
    assert d["passed"] is True
    assert d["summary"] == "PASS"
    assert d["duration_s"] == 1.23
    assert d["concurrency"] == 1
    assert d["criteria"][0]["metric"] == "output_throughput"
    assert d["server_log"] == ""
    # 投机方法 is not reported anymore (markdown nor JSON)
    assert "spec_method" not in d
    # optional sections absent when unset
    assert "request_rate" not in d
    assert "request_rate_note" not in d
    assert "prefix_repeat" not in d
    assert "error" not in d


def test_record_as_dict_optional_sections():
    d = _record(request_rate=8.0, request_rate_note="auto-tuned (3 probes)",
                prefix_summary={"repeat_rate": 0.9,
                                "input_len_range": (17200, 25800)},
                data_count=60, data_count_planned=64,
                data_count_note="6 轮 × 64 条/轮",
                result=CaseResult(case_name="c1", tool="vllm_bench",
                                  error="boom"),
                server_log="/logs/serve.log").as_dict()
    assert d["request_rate"] == 8.0
    assert d["request_rate_note"] == "auto-tuned (3 probes)"
    assert d["prefix_repeat"] == {"repeat_rate": 0.9,
                                  "input_len_range": (17200, 25800)}
    assert d["data_count"] == 60
    assert d["data_count_planned"] == 64
    assert d["data_count_note"] == "6 轮 × 64 条/轮"
    assert d["error"] == "boom"
    assert d["server_log"] == "/logs/serve.log"


# --------------------------------------------------------------------------- #
# markdown report
# --------------------------------------------------------------------------- #
def test_markdown_summary_table(report):
    md_path, out = report([_record(), _record(case_name="c2")])
    assert md_path == str(out / "veriflow_report.md")
    md = open(md_path, encoding="utf-8").read()
    assert md.startswith("# Veriflow 验收报告")
    assert "用例总数: 2" in md
    # summary table: no 项目/节点 columns (kept: case/model/tool/
    # dataset/count/concurrency/rate/result/reason); 投机方法 is not
    # reported anywhere in the report anymore
    header = ("| 测试用例 | 模型 | 测试工具 | 数据集 | 测试数据量 | 并发 | "
              "请求速率 | 结果 | 失败原因 |")
    assert header in md
    assert "| 项目 |" not in md
    assert "投机方法" not in md
    # no data count / request rate -> "-", passing -> empty reason cell
    assert ("| c1 | m | vllm_bench | ds | - | 1 | - | ✅ PASS |  |") in md


def test_markdown_summary_table_concurrency_none_renders_dash(report):
    """A case whose tool has no concurrency knob (concurrency=None, e.g.
    evalscope accuracy) renders '-' in the 并发 column instead of an
    inherited default."""
    _, out = report([_record(case_name="acc", concurrency=None)])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert ("| acc | m | vllm_bench | ds | - | - | - | ✅ PASS |  |") in md


def test_markdown_data_count_column_and_line(report):
    """The 测试数据量 column (chapter 1) and info line (chapter 3): a
    single number when actual == planned (or only planned is known),
    ``实际/配置`` dual display on partial completion, the long_stability
    rounds note, and '-' when nothing is known."""
    _, out = report([
        _record(case_name="partial", data_count=60, data_count_planned=64),
        _record(case_name="normal", data_count=64, data_count_planned=64),
        # never ran (config error / crash): the configured count only
        _record(case_name="never-ran", data_count_planned=64),
        _record(case_name="stability", data_count=384,
                data_count_planned=384, data_count_note="6 轮 × 64 条/轮"),
        _record(case_name="unknown"),
    ])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    # chapter 1 column (between 数据集 and 并发)
    assert ("| partial | m | vllm_bench | ds | 60/64 | 1 | - | "
            "✅ PASS |  |") in md
    assert ("| normal | m | vllm_bench | ds | 64 | 1 | - | "
            "✅ PASS |  |") in md
    assert ("| never-ran | m | vllm_bench | ds | 64 | 1 | - | "
            "✅ PASS |  |") in md
    assert ("| stability | m | vllm_bench | ds | 384 | 1 | - | "
            "✅ PASS |  |") in md
    assert ("| unknown | m | vllm_bench | ds | - | 1 | - | "
            "✅ PASS |  |") in md
    # chapter 3 info line
    assert "测试数据量: 60/64 条（实际/配置）" in md
    assert "测试数据量: 64 条" in md
    assert "测试数据量: 384 条（6 轮 × 64 条/轮）" in md
    assert "测试数据量: -" in md          # unknown -> no 条 suffix


def test_markdown_overview_criteria_rollup(report):
    """Chapter 1 carries a per-criterion rollup: the CONFIGURED criterion
    expression next to the measured value, one row per (case, criterion)."""
    crits = [Criterion("output_throughput", ">=", 100),
             Criterion("mean_ttft_ms", "<=", 60000.0)]
    verdict = evaluate_criteria(crits,
                                _metrics(output_throughput=120.0,
                                         mean_ttft_ms=679.4064278749943))
    fail_verdict = _verdict([Criterion("ghost", ">=", 1)])
    _, out = report([_record(verdict=verdict),
                     _record(case_name="bad", verdict=fail_verdict),
                     _record(case_name="nocrit",
                             verdict=evaluate_criteria([], MetricSet()))])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    rollup = md.split("### 指标与验收准则汇总")[1].split("## 2.")[0]
    assert ("| c1 | output_throughput | >= 100 | 120 | ✅ |") in rollup
    assert ("| c1 | mean_ttft_ms | <= 60000 | 679.406 | ✅ |") in rollup
    # a criterion with no measured value shows "-"
    assert "| bad | ghost | >= 1 | - | ❌ |" in rollup
    # a case without criteria gets an explicit no-criteria row
    assert "| nocrit | — | 无（未配置验收准则） | — | ✅ |" in rollup


def test_markdown_request_rate_and_prefix_line(report):
    rec = _record(request_rate=8.5, request_rate_note="auto-tuned (2 probes)",
                  prefix_summary={"repeat_rate": 0.9, "prefix_num": 4,
                                  "dp": 4, "warmup_hit_rate": 0.75,
                                  "main_hit_rate": 0.88})
    _, out = report([rec])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "| 8.5/s |" in md
    assert "请求速率: **8.5/s**（auto-tuned (2 probes)）" in md
    assert "repeat_rate=**0.9**" in md
    assert "预热 **75.0%**" in md
    assert "正式 **88.0%**" in md


def test_markdown_prefix_line_length_range(report):
    """random_range_ratio mode: the 前缀缓存 line shows the base length
    plus the uniform band the lengths were actually sampled from; without
    a range the plain input_len=… rendering is unchanged."""
    ranged = _record(prefix_summary={
        "repeat_rate": 0.2, "input_len": 21500,
        "input_len_range": (17200, 25800), "output_len": 380,
        "prefix_num": 1, "dp": 1, "warmup_hit_rate": 0.2,
        "main_hit_rate": 0.19})
    fixed = _record(prefix_summary={
        "repeat_rate": 0.9, "input_len": 512, "output_len": 16,
        "prefix_num": 1, "dp": 1})
    _, out = report([ranged, fixed])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "input_len=21500（17200~25800）" in md
    assert "input_len=512 " in md           # plain form keeps its spacing


def test_markdown_criteria_table_and_metrics(report):
    _, out = report([_record()])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    # per-case table: the configured criterion as one expression
    assert "| 指标 | 验收准则（配置） | 实测值 | 结果 |" in md
    assert "| output_throughput | >= 100 | 120 | ✅ |" in md
    assert "<details><summary>实测指标</summary>" in md
    assert "| output_throughput | 120.0 |" in md   # details keep raw values


# --------------------------------------------------------------------------- #
# Cache-hierarchy 命中率 rows (HBM / 外部 / DRAM / SSD)
# --------------------------------------------------------------------------- #
def test_fmt_pct():
    """0–1 ratio -> percentage; None/unmeasurable -> '-'."""
    assert _fmt_pct(None) == "-"
    assert _fmt_pct(0.785) == "78.5%"
    assert _fmt_pct(0) == "0.0%"
    assert _fmt_pct(1.0) == "100.0%"


def test_markdown_cache_hit_rates_shown(report):
    """When the case carried cache-hierarchy rates, the 实测指标 table shows the
    four 命中率 rows as percentages above the tool metrics."""
    rec = _record(cache_hierarchy={
        "hbm_hit_rate": 0.0372, "external_hit_rate": 0.8145,
        "dram_hit_rate": 0.1460, "ssd_hit_rate": 0.6685,
        "cache_tier": "ucm", "prefix_cache_queries": 42012019.0,
    })
    _, out = report([rec])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "| HBM命中率 | 3.7% |" in md
    assert "| 外部命中率 | 81.5% |" in md
    assert "| DRAM命中率 | 14.6% |" in md
    assert "| SSD命中率 | 66.8% |" in md
    # the four rows sit ABOVE the tool's own metrics, inside the 实测指标
    # section (chapter 1's criteria rollup also mentions output_throughput,
    # so scope the search to after the 实测指标 heading)
    detail_idx = md.index("<details><summary>实测指标</summary>")
    hbm_idx = md.index("| HBM命中率 |", detail_idx)
    out_idx = md.index("| output_throughput |", detail_idx)
    assert hbm_idx < out_idx


def test_markdown_cache_hit_rates_dash_when_unavailable(report):
    """No connector tier / online service -> all rates None -> the four rows
    render '-' (never a misleading 0%). The section still shows when the
    case has other metrics."""
    rec = _record(cache_hierarchy={
        "hbm_hit_rate": None, "external_hit_rate": None,
        "dram_hit_rate": None, "ssd_hit_rate": None,
        "cache_tier": None, "prefix_cache_queries": 0.0,
    })
    _, out = report([rec])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "| HBM命中率 | - |" in md
    assert "| 外部命中率 | - |" in md
    assert "| DRAM命中率 | - |" in md
    assert "| SSD命中率 | - |" in md


def test_markdown_cache_hit_rates_dash_when_none(report):
    """Tool never ran / no snapshot -> cache_hierarchy is None entirely; the four
    rows still render '-' so the metrics table shape is stable, as long as
    the case has SOME metric to open the section."""
    _, out = report([_record(cache_hierarchy=None)])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "| HBM命中率 | - |" in md
    assert "| 外部命中率 | - |" in md
    assert "| DRAM命中率 | - |" in md
    assert "| SSD命中率 | - |" in md


def test_json_report_carries_cache_hierarchy(report):
    rec = _record(cache_hierarchy={
        "hbm_hit_rate": 0.0372, "external_hit_rate": 0.8145,
        "dram_hit_rate": 0.1460, "ssd_hit_rate": 0.6685,
        "cache_tier": "ucm", "prefix_cache_queries": 42012019.0,
    })
    _, out = report([rec])
    data = json.loads(open(out / "veriflow_report.json", encoding="utf-8").read())
    hier = data["test_cases"][0]["cache_hierarchy"]
    assert hier["hbm_hit_rate"] == 0.0372
    assert hier["ssd_hit_rate"] == 0.6685
    assert hier["cache_tier"] == "ucm"



def test_markdown_no_criteria_line(report):
    _, out = report([_record(case_name="free",
                             verdict=evaluate_criteria([], MetricSet()))])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "- 验收准则: 未配置（工具运行成功即通过）" in md


def test_markdown_failure_reason_and_escaping(report):
    """A failing record shows its reason in the table; a '|' in the reason
    is escaped so it cannot break the markdown table."""
    crit = Criterion("output_throughput", ">=", 999)
    verdict = _verdict([crit], output_throughput=120.0)
    rec = _record(case_name="bad", verdict=verdict,
                  result=CaseResult(case_name="bad", tool="vllm_bench",
                                    error="line one | pipe\nline two",
                                    duration_s=2.0))
    _, out = report([rec])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "❌ FAIL" in md
    assert "line one \\| pipe" in md
    # the full error text is in the per-case error details block
    assert "<details><summary>错误信息</summary>" in md
    assert "line two" in md


def test_markdown_missing_metric_shows_dash(report):
    crit = Criterion("ghost_metric", ">=", 1)
    verdict = _verdict([crit])            # no metric produced
    _, out = report([_record(verdict=verdict)])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "| ghost_metric | >= 1 | - | ❌ |" in md


# --------------------------------------------------------------------------- #
# JSON report + agent summary
# --------------------------------------------------------------------------- #
def test_json_report_counts_and_cases(report):
    _, out = report([_record(), _record(case_name="c2", request_rate=4.0)])
    data = json.loads(open(out / "veriflow_report.json", encoding="utf-8").read())
    assert data["run_id"] == "run-x"
    assert (data["total"], data["passed"], data["failed"]) == (2, 2, 0)
    assert data["test_cases"][1]["request_rate"] == 4.0


def test_summary_json_only_failures(report):
    fail_crit = Criterion("output_throughput", ">=", 999)
    fail_verdict = _verdict([fail_crit], output_throughput=120.0)
    bad = _record(case_name="bad", verdict=fail_verdict,
                  server_log="/logs/serve.log",
                  result=CaseResult(case_name="bad", tool="vllm_bench",
                                    error="tool exploded", duration_s=5.0))
    _, out = report([_record(), bad])
    s = json.loads(open(out / "veriflow_summary.json", encoding="utf-8").read())
    assert (s["total"], s["passed"], s["failed"]) == (2, 1, 1)
    (failure,) = s["failures"]
    assert failure["test_case"] == "bad"
    assert failure["reason"] == "tool exploded"
    assert failure["server_log"] == "/logs/serve.log"
    assert failure["failed_criteria"][0]["metric"] == "output_throughput"
    assert failure["failed_criteria"][0]["actual"] == 120.0


def test_summary_json_reason_falls_back_to_verdict(report):
    """No tool error: the criterion failure message is the reason."""
    fail_verdict = _verdict([Criterion("x", ">=", 10)], x=1.0)
    _, out = report([_record(case_name="bad", verdict=fail_verdict)])
    s = json.loads(open(out / "veriflow_summary.json", encoding="utf-8").read())
    assert "x=1.0 >= 10 -> FAIL" in s["failures"][0]["reason"]


def test_generate_creates_all_three_files(report):
    md_path, out = report([])
    assert os.path.basename(md_path) == "veriflow_report.md"
    for name in ("veriflow_report.md", "veriflow_report.json",
                 "veriflow_summary.json"):
        assert (out / name).exists()
    s = json.loads(open(out / "veriflow_summary.json", encoding="utf-8").read())
    assert s["failures"] == []


# --------------------------------------------------------------------------- #
# in-progress snapshots (planned_total)
# --------------------------------------------------------------------------- #
def test_markdown_in_progress_marker(report):
    """planned_total above the record count → the report marks itself as a
    progress snapshot of a run that was interrupted or is still going."""
    _, out = report([_record(), _record(case_name="c2")], planned_total=5)
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "⚠️ 运行未结束: 已完成 2/5 个用例" in md
    assert "用例总数: 2" in md


def test_markdown_no_marker_when_complete_or_unknown(report):
    """planned_total reached (or unknown) → no progress marker: the report
    reads exactly like before the feature."""
    for planned in (2, None):
        _, out = report([_record(), _record(case_name="c2")],
                        planned_total=planned)
        md = open(out / "veriflow_report.md", encoding="utf-8").read()
        assert "运行未结束" not in md
        assert "用例总数: 2" in md


def test_json_planned_total_and_complete(report):
    _, out = report([_record()], planned_total=4)
    data = json.loads(open(out / "veriflow_report.json", encoding="utf-8").read())
    assert data["planned_total"] == 4
    assert data["complete"] is False
    s = json.loads(open(out / "veriflow_summary.json", encoding="utf-8").read())
    assert s["planned_total"] == 4
    assert s["complete"] is False
    # all planned cases recorded → complete
    _, out = report([_record(), _record(case_name="c2")], planned_total=2)
    data = json.loads(open(out / "veriflow_report.json", encoding="utf-8").read())
    assert data["complete"] is True
    # unknown plan → the keys stay absent (old callers see the old schema)
    _, out = report([_record()])
    data = json.loads(open(out / "veriflow_report.json", encoding="utf-8").read())
    s = json.loads(open(out / "veriflow_summary.json", encoding="utf-8").read())
    assert "planned_total" not in data and "complete" not in data
    assert "planned_total" not in s and "complete" not in s


# --------------------------------------------------------------------------- #
# interim reports — the orchestrator rewrites the artifacts after every case
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _no_startup_stale_detect(monkeypatch):
    """The interim-report tests drive ``run_project`` on a vllm project,
    which now runs ``detect_stale_serve_processes`` (pgrep on the local
    node) as a startup guard. On a dev box with a live ``vllm serve`` that
    would abort the run spuriously — so neuter detection to return [] for
    these unit tests (they exercise report generation, not startup hygiene).
    """
    monkeypatch.setattr("veriflow.orchestrator.detect_stale_serve_processes",
                        lambda node: [])


def _orch_project():
    """A project whose 2 cases fail config resolution (undefined model) —
    exercises the full run_project loop without starting any server."""
    from veriflow.config import Project, TestCase
    return Project(name="p", models={}, datasets={}, nodes={},
                   test_cases=[TestCase(name="c1", model="ghost",
                                        test_tool="vllm_bench"),
                               TestCase(name="c2", model="ghost",
                                        test_tool="vllm_bench")])


def _read_report(run_dir: str, name: str = "veriflow_report.md") -> str:
    return open(os.path.join(run_dir, name), encoding="utf-8").read()


def test_orchestrator_writes_interim_report_per_case(tmp_path):
    """run_project leaves the report artifacts on disk after EVERY completed
    case — here both (failed) cases end up in the report the loop wrote."""
    from veriflow.orchestrator import VeriflowOrchestrator
    orch = VeriflowOrchestrator(None, str(tmp_path), planned_total=2)
    records = orch.run_project(_orch_project())
    assert len(records) == 2
    md = _read_report(orch.run_dir)
    assert "| c1 |" in md and "| c2 |" in md
    assert "运行未结束" not in md        # all planned cases recorded
    s = json.loads(_read_report(orch.run_dir, "veriflow_summary.json"))
    assert s["planned_total"] == 2 and s["complete"] is True


def test_interim_report_survives_interruption(tmp_path, monkeypatch):
    """Ctrl-C during the 2nd case: run_project propagates the interrupt, and
    the interim report written after the 1st case is already on disk — with
    the in-progress marker (1/2) and only the finished case in it."""
    from veriflow.orchestrator import VeriflowOrchestrator
    orch = VeriflowOrchestrator(None, str(tmp_path), planned_total=2)
    real_run = orch._run_case

    def interrupt_on_second(project, case, ctx):
        if case.name == "c2":
            raise KeyboardInterrupt
        return real_run(project, case, ctx)

    monkeypatch.setattr(orch, "_run_case", interrupt_on_second)
    with pytest.raises(KeyboardInterrupt):
        orch.run_project(_orch_project())
    md = _read_report(orch.run_dir)
    assert "| c1 |" in md
    assert "c2" not in md
    assert "⚠️ 运行未结束: 已完成 1/2 个用例" in md
    s = json.loads(_read_report(orch.run_dir, "veriflow_summary.json"))
    assert s["total"] == 1 and s["complete"] is False


def test_interim_report_failure_never_fails_run(tmp_path, monkeypatch, caplog):
    """A broken report write (e.g. disk full) only warns — the run continues
    and the next case's interim report gets another chance."""
    import logging
    from veriflow import orchestrator as orch_mod
    from veriflow.orchestrator import VeriflowOrchestrator

    calls = {"n": 0}
    monkeypatch.setattr(orch_mod, "ReportGenerator",
                        lambda *a, **kw: _FlakyGenerator(calls, *a, **kw))
    orch = VeriflowOrchestrator(None, str(tmp_path), planned_total=2)
    with caplog.at_level(logging.WARNING, logger="veriflow.orchestrator"):
        records = orch.run_project(_orch_project())
    assert len(records) == 2                     # both cases still ran
    assert any("Interim report generation failed" in r.getMessage()
               for r in caplog.records)
    assert "| c2 |" in _read_report(orch.run_dir)   # 2nd write succeeded


class _FlakyGenerator:
    """Stands in for ReportGenerator: fails the first generate(), then
    delegates to the real one."""

    def __init__(self, calls, *args, **kwargs):
        from veriflow.report import ReportGenerator
        self._inner = ReportGenerator(*args, **kwargs)
        self._calls = calls

    def generate(self):
        self._calls["n"] += 1
        if self._calls["n"] == 1:
            raise OSError("disk full")
        return self._inner.generate()


def test_interim_report_carries_env_config(tmp_path):
    """The env: block flows through the orchestrator too: interim reports
    (written after every case — and superseded by the final one) show it
    whenever the run's config carries one. A None config (direct callers)
    stays a no-op."""
    from veriflow.config import VeriflowConfig
    from veriflow.orchestrator import VeriflowOrchestrator
    cfg = VeriflowConfig(projects=[_orch_project()], env={
        "vars": {"HCCL_OP_EXPANSION_MODE": "AIV"}})
    orch = VeriflowOrchestrator(cfg, str(tmp_path))
    orch.run_project(_orch_project())
    md = _read_report(orch.run_dir)
    assert "### 环境变量配置（来自配置文件）" in md
    assert "export HCCL_OP_EXPANSION_MODE=AIV" in md


# --------------------------------------------------------------------------- #
# chapter 2 测试环境配置 — serve commands + external servers
# --------------------------------------------------------------------------- #
def _serve(kind="vllm", commands=None, reused=False, **kw):
    """A record's ``serve`` dict (see TestCaseRecord)."""
    d: dict = {"kind": kind}
    if kind == "vllm":
        d["commands"] = commands or [("local", ["vllm", "serve", "/m",
                                                 "--port", "8000"])]
        d["reused"] = reused
    d.update(kw)
    return d


def test_markdown_environment_chapter(report):
    """Chapter 2 lists the vllm serve command veriflow launched — one
    entry for a launch plus the cases that reused the warm server — and
    the external pre-started servers; 用例详情 moves to chapter 3."""
    _, out = report([
        _record(serve=_serve()),
        _record(case_name="c2", serve=_serve(reused=True)),
        _record(case_name="ext", test_tool="evalscope",
                serve=_serve(kind="external", host="10.0.0.1", port=8000,
                             base_url="http://10.0.0.1:8000")),
    ])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "## 2. 测试环境配置" in md
    assert "## 3. 用例详情" in md
    assert "## 2. 用例详情" not in md
    # one launch serving c1 + c2 (warm reuse = no second entry)
    assert "### vLLM 服务 1（启动 1 次，服务 2 个用例: c1、c2）" in md
    assert "vLLM 服务 2" not in md or "外部服务 2" in md
    # the command itself, with its node label
    assert "vllm serve /m --port 8000" in md
    assert "# local" in md
    # the external server entry: where it lives, which cases used it
    assert "### 外部服务 2: `http://10.0.0.1:8000`" in md
    assert "服务用例: ext" in md


def test_environment_relaunch_after_different_deploy(report):
    """A deploy repeated after a different one is its own entry — veriflow
    stopped the warm server in between, so it really launched again."""
    other = _serve(commands=[("local", ["vllm", "serve", "/m2"])])
    _, out = report([
        _record(serve=_serve()),
        _record(case_name="c2", serve=_serve(reused=True)),
        _record(case_name="c3", serve=other),
        _record(case_name="c4", serve=_serve()),
    ])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "### vLLM 服务 1（启动 1 次，服务 2 个用例: c1、c2）" in md
    assert "### vLLM 服务 2（启动 1 次，服务 1 个用例: c3）" in md
    assert "### vLLM 服务 3（启动 1 次，服务 1 个用例: c4）" in md
    assert "vllm serve /m2" in md


def test_environment_external_deduped_across_run(report):
    """External servers are keyed by base_url for the whole run (veriflow
    never restarts them), even with a managed deploy in between."""
    _, out = report([
        _record(case_name="e1", serve=_serve(kind="external", host="h",
                                             port=8000,
                                             base_url="http://h:8000")),
        _record(case_name="v1", serve=_serve()),
        _record(case_name="e2", serve=_serve(kind="external", host="h",
                                             port=8000,
                                             base_url="http://h:8000")),
    ])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "### 外部服务 1: `http://h:8000`" in md
    assert "服务用例: e1、e2" in md
    assert "外部服务 2" not in md


def test_environment_reuse_across_external_case(report):
    """An external-server case does NOT restart the warm vllm server — a
    managed case after it reusing the same command set belongs to the
    earlier launch's entry, not a phantom second one."""
    _, out = report([
        _record(serve=_serve()),
        _record(case_name="ext", serve=_serve(kind="external", host="h",
                                              port=8000,
                                              base_url="http://h:8000")),
        _record(case_name="c3", serve=_serve(reused=True)),
    ])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "### vLLM 服务 1（启动 1 次，服务 2 个用例: c1、c3）" in md
    assert "vLLM 服务 2" not in md


def _serve_online(model=None, auth=False, **kw):
    """An online-service case's serve dict (base_url flavor): host/port are
    parsed from the URL, the probe is GET {base_url}/models, ``model`` /
    ``auth`` flag the override and token (the value is never recorded)."""
    return _serve(kind="external", host="api.example.com", port=443,
                  base_url="https://api.example.com/v1",
                  probe="https://api.example.com/v1/models",
                  model=model, auth=auth, **kw)


def test_environment_online_service_group(report):
    """Online services (base_url flavor) roll up their model override(s)
    and API_KEY state; the token value itself never appears."""
    _, out = report([
        _record(case_name="acc", test_tool="evalscope",
                serve=_serve_online(model="Qwen/Qwen3-8B", auth=True)),
        _record(case_name="bench", test_tool="vllm_bench",
                serve=_serve_online(model="deepseek-chat", auth=True)),
    ])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    # one group for the whole service, probe = /models not /health
    assert "### 外部服务 1: `https://api.example.com/v1`" in md
    assert "外部服务 2" not in md
    assert "GET https://api.example.com/v1/models" in md
    # both model overrides listed, token flagged but never shown
    assert "- 请求模型: `Qwen/Qwen3-8B`, `deepseek-chat`" \
           "（external_server.model 覆盖）" in md
    assert "API_KEY 已配置" in md
    assert "sk-" not in md


def test_environment_online_group_json(report):
    _, out = report([_record(case_name="acc", serve=_serve_online(
        model="Qwen/Qwen3-8B", auth=True))])
    data = json.loads(open(out / "veriflow_report.json",
                           encoding="utf-8").read())
    (env,) = data["environment"]
    assert env["kind"] == "external"
    assert env["base_url"] == "https://api.example.com/v1"
    assert env["models"] == ["Qwen/Qwen3-8B"]
    assert env["auth"] is True
    assert env["probe"] == "https://api.example.com/v1/models"
    # no token value anywhere in the JSON either
    assert "api_key" not in json.dumps(data)


def test_markdown_environment_absent_when_no_servers(report):
    """No serve info on any record → the chapter still exists, saying so."""
    _, out = report([_record()])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "## 2. 测试环境配置" in md
    assert "未启动 vLLM 服务，也未使用外部服务" in md


def test_json_environment_and_commands(report):
    """The report JSON mirrors the chapter: a top-level ``environment``
    list (only when there is something to show) and per-case ``serve`` +
    ``tool_commands`` (only when set)."""
    rec = _record(serve=_serve(),
                  tool_commands=[("", ["vllm", "bench", "serve"])])
    _, out = report([rec])
    data = json.loads(open(out / "veriflow_report.json",
                           encoding="utf-8").read())
    assert data["test_cases"][0]["serve"]["kind"] == "vllm"
    assert data["test_cases"][0]["tool_commands"] == [
        {"label": "", "command": "vllm bench serve"}]
    (env,) = data["environment"]
    assert env["kind"] == "vllm"
    assert env["started"] == 1 and env["cases"] == ["c1"]
    assert env["commands"] == [
        ["local", ["vllm", "serve", "/m", "--port", "8000"]]]
    # nothing recorded → the keys stay absent (old schema untouched)
    _, out = report([_record()])
    data = json.loads(open(out / "veriflow_report.json",
                           encoding="utf-8").read())
    assert "environment" not in data
    assert "serve" not in data["test_cases"][0]
    assert "tool_commands" not in data["test_cases"][0]


# --------------------------------------------------------------------------- #
# chapter 2 — Mooncake master (the preferred DRAM/SSD hit-rate source)
# --------------------------------------------------------------------------- #
def test_markdown_mooncake_master_section(report):
    """A run whose cases recorded a Mooncake master (the project-level
    `mooncake_master:` block — stamped on serve info by the orchestrator)
    renders it ONCE in chapter 2 as the DRAM/SSD 命中率采集源, for managed
    AND external serve entries alike."""
    _, out = report([
        _record(serve=_serve(metrics_mooncake_master=["10.246.63.49", 9003])),
        _record(case_name="ext", serve=_serve(kind="external", host="h",
                                              port=8000,
                                              base_url="http://h:8000",
                                              metrics_mooncake_master=[
                                                  "10.246.63.49", 9003])),
    ])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "### Mooncake master（DRAM/SSD 命中率采集源）" in md
    assert "`10.246.63.49:9003`" in md
    # the priority + the why, right in the line
    assert "优先" in md and "mem_cache_hit_nums_" in md
    # once for the whole run, not once per serve group
    assert md.count("Mooncake master（DRAM/SSD") == 1


def test_json_mooncake_master_rollup(report):
    """The JSON carries a top-level mooncake_master rollup, and the per-case
    serve stamps stay on each case's serve dict."""
    _, out = report([_record(serve=_serve(
        metrics_mooncake_master=["10.246.63.49", 9003]))])
    data = json.loads(open(out / "veriflow_report.json",
                           encoding="utf-8").read())
    assert data["mooncake_master"] == {"host": "10.246.63.49",
                                       "port": 9003}
    assert data["test_cases"][0]["serve"]["metrics_mooncake_master"] == \
        ["10.246.63.49", 9003]


def test_mooncake_master_section_absent_when_unset(report):
    """No stamp on any record → no chapter-2 section, no JSON key (old
    schema untouched)."""
    _, out = report([_record(serve=_serve()), _record()])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    data = json.loads(open(out / "veriflow_report.json",
                           encoding="utf-8").read())
    assert "Mooncake master" not in md
    assert "mooncake_master" not in data


# --------------------------------------------------------------------------- #
# chapter 2 测试环境配置 — the configured `env:` block
# --------------------------------------------------------------------------- #
def _env_config():
    """A config's env block as ``load_config`` records it (multi-node
    flavor: scripts + shared vars incl. a secret + per-node overrides)."""
    return {
        "ascend_scripts":
            ["/usr/local/Ascend/cann-8.5.1/aarch64-linux/bin/setenv.bash"],
        "vars": {"HCCL_OP_EXPANSION_MODE": "AIV",
                 "VLLM_RPC_TIMEOUT": "360000",
                 "HF_TOKEN": "sk-secret-value"},
        "node_env": {"node0": {"nic_name": "eth0", "local_ip": "10.0.0.1"}},
    }


def test_markdown_env_config_section(report):
    """Chapter 2 opens with the configured env: block — export lines for
    the shared vars, source lines for the CANN scripts, per-node overrides —
    with secret-looking values masked."""
    _, out = report([_record(serve=_serve())], env_config=_env_config())
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "### 环境变量配置（来自配置文件）" in md
    # it comes first — it is the environment the serve entries run under
    assert md.index("### 环境变量配置") < md.index("### vLLM 服务 1")
    assert "export HCCL_OP_EXPANSION_MODE=AIV" in md
    assert "export VLLM_RPC_TIMEOUT=360000" in md
    assert ("source /usr/local/Ascend/cann-8.5.1/aarch64-linux/bin/setenv.bash"
            in md)
    assert "节点独有覆盖（`nodes.<name>.env`，优先于上面的共用变量）" in md
    assert "- `node0`: `nic_name=eth0` `local_ip=10.0.0.1`" in md
    # secret values are masked, never echoed (shlex.quote keeps the mask
    # shell-safe)
    assert "sk-secret-value" not in md
    assert "export HF_TOKEN='<redacted>'" in md


def test_env_config_absent_or_empty_renders_nothing(report):
    """No env: block (or one configured entirely empty) → no section and no
    JSON key: chapter 2 looks exactly like before the feature existed."""
    for cfg in (None, {},
                {"ascend_scripts": [], "vars": {}, "node_env": {}}):
        _, out = report([_record(serve=_serve())], env_config=cfg)
        md = open(out / "veriflow_report.md", encoding="utf-8").read()
        assert "### 环境变量配置" not in md
        data = json.loads(open(out / "veriflow_report.json",
                               encoding="utf-8").read())
        assert "env_config" not in data


def test_json_env_config_redacted(report):
    """The JSON mirrors the section as a top-level env_config — same
    redaction: the token value never appears anywhere in the artifact."""
    _, out = report([_record()], env_config=_env_config())
    data = json.loads(open(out / "veriflow_report.json",
                           encoding="utf-8").read())
    assert data["env_config"]["ascend_scripts"] == \
        ["/usr/local/Ascend/cann-8.5.1/aarch64-linux/bin/setenv.bash"]
    assert data["env_config"]["vars"]["HCCL_OP_EXPANSION_MODE"] == "AIV"
    assert data["env_config"]["vars"]["HF_TOKEN"] == "<redacted>"
    assert data["env_config"]["node_env"] == \
        {"node0": {"nic_name": "eth0", "local_ip": "10.0.0.1"}}
    assert "sk-secret-value" not in json.dumps(data)


# --------------------------------------------------------------------------- #
# per-case 测试命令 — the tool's execution command
# --------------------------------------------------------------------------- #
def test_markdown_tool_commands_section(report):
    """Each case detail lists the tool's execution command(s) right before
    the measured metrics; multi-phase tools carry one labeled block each."""
    rec = _record(tool_commands=[
        ("warmup", ["vllm", "bench", "serve", "--output-len", "1"]),
        ("main", ["vllm", "bench", "serve", "--output-len", "16"]),
    ])
    _, out = report([rec])
    md = open(out / "veriflow_report.md", encoding="utf-8").read()
    assert "<details><summary>测试命令</summary>" in md
    assert "**warmup**" in md and "**main**" in md
    assert "vllm bench serve --output-len 1" in md
    assert "vllm bench serve --output-len 16" in md
    # placed before the metrics of the same case
    assert md.index("<details><summary>测试命令") < \
        md.index("<details><summary>实测指标")


def test_record_case_flows_serve_and_commands(tmp_path):
    """_record_case passes the serve info through and copies the tool
    commands from the CaseResult into the report record."""
    from veriflow.config import (ModelConfig, NodeConfig, Project,
                                 SpecMethod, TestCase)
    from veriflow.metrics import MetricSet
    from veriflow.orchestrator import VeriflowOrchestrator

    orch = VeriflowOrchestrator(None, str(tmp_path))
    project = Project(name="p", models={}, datasets={}, nodes={},
                      test_cases=[])
    case = TestCase(name="c1", model="m", test_tool="vllm_bench", limit=64)
    case_dir = tmp_path / "c"
    case_dir.mkdir()                     # _record_case writes here
    sr = CaseResult(case_name="c1", tool="vllm_bench",
                    raw={"completed": 60, "num_prompts": 64},
                    commands=[("", ["vllm", "bench", "serve"])])
    serve_info = {"kind": "vllm",
                  "commands": [("local", ["vllm", "serve", "/m"])],
                  "reused": False}
    rec = orch._record_case(
        project, case, node=NodeConfig(name="local"),
        model_config=ModelConfig(name="m", path="/m"),
        spec_method=SpecMethod(name="baseline"),
        case_result=sr, metrics=MetricSet(), serve_error=None,
        server_log="/logs/serve.log",
        case_dir=str(case_dir), serve_info=serve_info)
    assert rec.serve == serve_info
    assert rec.tool_commands == [("", ["vllm", "bench", "serve"])]
    # 测试数据量 flows from the tool's raw output (actual vs configured)
    assert rec.data_count == 60
    assert rec.data_count_planned == 64
    assert rec.data_count_note == ""
    # absent when neither was provided (resolve-failure records) — but the
    # case's configured count (limit) still shows as the planned volume
    bare = orch._fail_resolve(project, case, "model not defined")
    assert bare.serve is None and bare.tool_commands == []
    assert bare.data_count is None
    assert bare.data_count_planned == 64


def test_data_counts_per_tool():
    """The module-level _data_counts maps each tool's raw output to
    (actual, planned, note): completed-vs-configured requests for the
    bench family, evaluated samples for the accuracy tools, sums over
    per-task / per-iteration entries, config-only fallbacks for runs that
    never produced raw, and None (never a crash) on malformed values."""
    from veriflow.config import DatasetConfig, TestCase
    from veriflow.orchestrator import _data_counts

    # --- vllm_bench: completed vs num_prompts; explicit bench arg over
    # the case limit; nothing configured -> unknown
    c = TestCase(name="b", model="m", test_tool="vllm_bench", limit=64)
    assert _data_counts(c, None,
                        {"completed": 60, "num_prompts": 64}) == (60, 64, "")
    assert _data_counts(c, None, {}) == (None, 64, "")    # limit fallback
    assert _data_counts(c, None, {"completed": "?"}) == (None, 64, "")
    c2 = TestCase(name="b", model="m", test_tool="vllm_bench", limit=64,
                  vllm_bench_args={"num_prompts": 100})
    assert _data_counts(c2, None, {}) == (None, 100, "")  # explicit wins
    c3 = TestCase(name="b", model="m", test_tool="vllm_bench")
    assert _data_counts(c3, None, {}) == (None, None, "")  # tool default

    # --- long_stability: sum of completed per round; num_iterations counts
    # every attempt (a failed round counts toward planned, contributes no
    # completed); the note carries the rounds breakdown
    ls = TestCase(name="ls", model="m", test_tool="long_stability", limit=64)
    assert _data_counts(ls, None, {
        "num_iterations": 6,
        "iterations": [{"completed": 64, "num_prompts": 64}] * 6,
    }) == (384, 384, "6 轮 × 64 条/轮")
    assert _data_counts(ls, None, {
        "num_iterations": 7,   # the 7th attempt timed out mid-round
        "iterations": [{"completed": 64, "num_prompts": 64}] * 6
                      + [{"num_prompts": 64, "error": "timeout"}],
    }) == (384, 448, "7 轮 × 64 条/轮")
    assert _data_counts(ls, None, {}) == (None, 64, "")   # per-round from limit

    # --- prefix_repeat: the MAIN phase only; _prefix.number when the
    # bench result lacks num_prompts; veriflow's own default when unset
    pr = TestCase(name="pr", model="m", test_tool="prefix_repeat", limit=32)
    assert _data_counts(pr, None,
                        {"completed": 30, "num_prompts": 32}) == (30, 32, "")
    assert _data_counts(pr, None,
                        {"completed": 30,
                         "_prefix": {"number": 32}}) == (30, 32, "")
    assert _data_counts(pr, None, {}) == (None, 32, "")
    pr2 = TestCase(name="pr", model="m", test_tool="prefix_repeat")
    # nothing pinned → the mirrored vllm bench default (flag omitted, the
    # tool sends its own default count)
    assert _data_counts(pr2, None, {}) == \
        (None, VLLM_BENCH_DEFAULT_NUM_PROMPTS, "")

    # --- evalscope: sum of per-task evaluated samples; planned from the
    # merged evalscope_args limit > case limit > dataset limit; None =
    # full dataset
    ec = TestCase(name="e", model="m", test_tool="evalscope", limit=50)
    ds = DatasetConfig(name="d", evalscope_args={"limit": 100})
    assert _data_counts(ec, ds, {"task_results": {
        "gsm8k": {"num": 98}, "math_500": {"num": 50}}}) == (148, 100, "")
    ec2 = TestCase(name="e", model="m", test_tool="evalscope",
                   evalscope_args={"limit": 2})
    assert _data_counts(ec2, ds, {}) == (None, 2, "")     # case block wins
    ds2 = DatasetConfig(name="d", limit=30)
    assert _data_counts(ec, ds2, {}) == (None, 50, "")    # case limit
    ec3 = TestCase(name="e", model="m", test_tool="evalscope")
    assert _data_counts(ec3, ds2, {}) == (None, 30, "")   # dataset limit
    assert _data_counts(ec3, None,
                        {"task_results": {"gsm8k": {"num": 500}}}) \
        == (500, None, "")                                # full dataset

    # --- evalscope_perf: completed vs total_requests; merged number arg
    # over the case limit
    pc = TestCase(name="p", model="m", test_tool="evalscope_perf", limit=32)
    ds3 = DatasetConfig(name="d", evalscope_perf_args={"number": 100})
    assert _data_counts(pc, ds3, {"completed": 90,
                                  "total_requests": 100}) == (90, 100, "")
    assert _data_counts(pc, ds3, {}) == (None, 100, "")   # from dataset args
    pc2 = TestCase(name="p", model="m", test_tool="evalscope_perf",
                   evalscope_perf_args={"number": 50})
    assert _data_counts(pc2, ds3, {}) == (None, 50, "")   # case wins
    assert _data_counts(pc, None, {}) == (None, 32, "")   # limit fallback

    # --- lm_eval: sum of per-task effective samples from the lm-eval
    # results file; planned from case limit > dataset limit
    lc = TestCase(name="l", model="m", test_tool="lm_eval", limit=100)
    assert _data_counts(lc, None, {"results_json": {"n-samples": {
        "gsm8k": {"effective": 100, "total": 100},
        "mmlu": {"effective": 50, "total": 50}}}}) == (150, 100, "")
    assert _data_counts(lc, None, {}) == (None, 100, "")  # case limit
    lc2 = TestCase(name="l", model="m", test_tool="lm_eval")
    ds4 = DatasetConfig(name="d", limit=30)
    assert _data_counts(lc2, ds4, {}) == (None, 30, "")   # dataset limit
    assert _data_counts(lc2, None, {}) == (None, None, "")  # full dataset


def test_vllm_bench_runner_records_command(tmp_path, monkeypatch):
    """The runner captures its command on the CaseResult BEFORE the tool
    runs — a failed run still reports what was executed (here the tool
    'succeeds' but produces no result JSON)."""
    from veriflow.config import (DatasetConfig, ModelConfig, NodeConfig,
                                 SpecMethod, TestCase)
    from veriflow.runners.base import ToolRun
    from veriflow.runners.vllm_bench import VLLMBenchRunner

    runner = VLLMBenchRunner(NodeConfig(name="local"),
                             "http://127.0.0.1:8000", 8000)
    monkeypatch.setattr(
        runner, "_run_tool",
        lambda cmd, log_dir, timeout=None, tail_bytes=8192: ToolRun(
            returncode=0, log_path=str(tmp_path / "bench.log"), output=""))
    res = runner.run(
        TestCase(name="c", model="m", test_tool="vllm_bench"),
        ModelConfig(name="m", path="/models/m"),
        DatasetConfig(name="d"),
        SpecMethod(name="baseline"),
        str(tmp_path / "out"))
    assert res.error                       # no result JSON was produced
    (label, cmd), = res.commands
    assert label == ""
    assert cmd[:3] == ["vllm", "bench", "serve"]

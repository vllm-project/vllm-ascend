"""Veriflow report generator.

Produces three artifacts per run:
  * ``veriflow_report.md``    — human-readable pass/fail report
  * ``veriflow_report.json``   — full machine-readable detail
  * ``veriflow_summary.json``  — tiny agent-friendly summary

The summary is intentionally small so an AI agent (e.g. Claude Code)
can ingest it cheaply, see which test cases passed/failed, read each
failure's error message, and decide what model code to fix.

The markdown report has three chapters: ``1. 用例验收总览`` (per-case
result table incl. the 测试数据量 column — items actually processed, with
the configured count alongside on partial completion — plus a
per-criterion rollup), ``2. 测试环境配置`` (how each case's
model server was provided: the deduped ``vllm serve`` command(s) veriflow
launched — consecutive cases reusing a warm server count as ONE launch —
or the external pre-started servers it tested against; plus the configured
``env:`` block — export-equivalent vars, CANN scripts, per-node overrides,
secrets redacted), ``3. 用例详情`` (per-case detail, incl. the 测试数据量
line and the tool's 测试命令 before the measured metrics).

The three artifacts are REGENERATED after every completed test case
(see ``VeriflowOrchestrator._write_interim_report``), so a run that is
interrupted — kill, power loss, Ctrl-C — still leaves a report of the
cases finished so far on disk. While fewer cases are recorded than the
run planned, the artifacts mark themselves as an in-progress snapshot:
a ⚠️ progress line in the markdown, ``planned_total`` + ``complete``
in the JSONs.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from veriflow.criteria import Verdict
from veriflow.nodes import redact_env
from veriflow.runners.base import CaseResult
from veriflow.text_quality import CATEGORY_LABELS, SOURCE_LABELS, format_summary_zh

logger = logging.getLogger(__name__)


def _fmt_num(v) -> str:
    """Compact number rendering for the markdown tables: ``60000.0`` ->
    ``60000``, ``679.4064278749943`` -> ``679.406``, ``None`` -> ``-``.

    The full-precision values stay in veriflow_report.json — the markdown
    tables are for eyeballing, and untrimmed floats make every column wide.
    """
    if v is None:
        return "-"
    try:
        return f"{float(v):g}"
    except (TypeError, ValueError):
        return str(v)


def _fmt_cmd(cmd) -> str:
    """A command argv as a copy-pasteable shell line (quotes only the
    tokens that need it, like the tool-log headers do)."""
    return " ".join(shlex.quote(str(c)) for c in cmd)


def _fmt_pct(v) -> str:
    """A 0–1 ratio as ``78.5%``, ``None`` / unmeasurable as ``-``.

    Used for the per-case cache-hierarchy 命中率 (HBM / 外部 / DRAM / SSD)
    which are absent when the server exposes no ``/metrics`` or no connector
    tier was active — '-' is "unavailable", never a misleading 0%.
    """
    if v is None:
        return "-"
    try:
        return f"{float(v) * 100:.1f}%"
    except (TypeError, ValueError):
        return str(v)


def _fmt_tq_cell(source_summary: Optional[dict]) -> str:
    """One text-quality rollup cell: ``-`` (not scanned) / ``✅ 正常`` /
    ``乱码2、重复1`` (per-category flagged-text counts, biggest first)."""
    s = source_summary or {}
    cats = s.get("categories") or {}
    if cats:
        return "、".join(
            f"{CATEGORY_LABELS.get(c, c)}{n}"
            for c, n in sorted(cats.items(), key=lambda kv: -kv[1])
        )
    return "✅ 正常" if (s.get("checked") or 0) else "-"


def _fmt_count(r: "TestCaseRecord") -> str:
    """The 测试数据量 cell: actual completed count, with the configured
    count alongside when the run processed less than planned —
    ``64`` normally, ``60/64`` under partial completion, ``64`` when
    nothing ran (planned only), ``-`` when neither is known."""
    a, p = r.data_count, r.data_count_planned
    if a is not None and p is not None and a != p:
        return f"{_fmt_num(a)}/{_fmt_num(p)}"
    if a is not None:
        return _fmt_num(a)
    if p is not None:
        return _fmt_num(p)
    return "-"


@dataclass
class TestCaseRecord:
    """Everything the report needs about one executed test case."""

    project: str
    case_name: str
    model: str
    node: str
    test_tool: str
    dataset: str
    # The tool's concurrency knob as configured (bench family:
    # vllm_bench_args.max_concurrency; evalscope_perf: the merged
    # evalscope_perf_args.parallel) — None when the case sets none
    # (open-loop / tool default), rendered as "-".
    concurrency: Optional[int]
    result: CaseResult
    verdict: Verdict
    metrics: dict
    server_log: str = ""
    # 测试数据量: how many data items the case actually processed (requests
    # for the bench family, evaluated samples for the accuracy tools) and
    # the configured/planned count. Equal in a normal run -> one number;
    # actual < planned (overload, failures) -> rendered "actual/planned";
    # nothing ran (config error / crash) -> planned only; unknown -> "-".
    # Set by the orchestrator's _data_counts from the tool's raw output.
    data_count: Optional[int] = None
    data_count_planned: Optional[int] = None
    data_count_note: str = ""  # e.g. "6 轮 × 64 条/轮" (long_stability)
    # Request rate the case ran at, when it was set: a tuned rate
    # (request_rate: tune_max — see request_rate_tuner.py) or a fixed
    # number from the case's vllm_bench_args.request_rate. None = closed
    # loop (concurrency-driven).
    request_rate: Optional[float] = None
    request_rate_note: str = (
        ""  # e.g. "auto-tuned (9 probes)" / "reused from an earlier identical case"
    )
    # prefix-repeat outcome (test_tool: prefix_repeat): repeat_rate /
    # prefix_num / dp + the measured prefix-cache hit rates per phase.
    prefix_summary: Optional[dict] = None
    # Cache-hierarchy hit rates for THIS case (HBM / 外部 /
    # DRAM / SSD 命中率), from before/after ``/metrics`` deltas (see
    # orchestrator _attach_cache_hierarchy / metrics.cache_hit_info). A rate
    # is None when the server exposes no /metrics or no connector tier
    # connector — rendered as '-'. None (the whole dict) when the tool
    # never ran (server failed to start / tuning failed before the test).
    cache_hierarchy: Optional[dict] = None
    # text-quality scan (乱码 / 重复 / 火星文) over the case's evaluated
    # samples — report-only. Produced by the evalscope runner
    # (``raw["text_quality"]``) and copied here by the orchestrator; see
    # :mod:`veriflow.text_quality`. None = not scanned (non-evalscope tool).
    text_quality: Optional[dict] = None
    # badcase regression detail (test_tool: badcase) — the per-badcase curl
    # commands / response excerpts / failure reasons, produced by the badcase
    # runner (``raw["badcase"]``) and copied here by the orchestrator. None
    # = not a badcase case. Report-only: it never feeds the PASS/FAIL verdict
    # (the aggregate pass_rate, a top-level metric, does).
    badcase: Optional[dict] = None
    # How the case's model server was provided (chapter 2 测试环境配置).
    # Managed deploys: ``{"kind": "vllm", "commands": [(label, argv), …],
    # "reused": bool}`` — one entry per node/instance (+ proxy);
    # ``reused=True`` marks a case served by an already-warm server (no
    # new launch). External servers: ``{"kind": "external", host, port,
    # base_url, probe}`` (+ ``model``/``auth`` flags for online services —
    # the API_KEY value itself is never recorded). None = nothing
    # recorded (config-resolution failure — no server was ever started).
    serve: Optional[dict] = None
    # The test tool's execution command line(s) as (label, argv) pairs —
    # one for single-shot tools, one per phase for multi-phase ones
    # (prefix_repeat: warmup + main; long_stability: round 1). Shown in
    # the case detail's 测试命令 section.
    tool_commands: list = field(default_factory=list)

    def as_dict(self) -> dict:
        d = {
            "project": self.project,
            "test_case": self.case_name,
            "model": self.model,
            "node": self.node,
            "test_tool": self.test_tool,
            "dataset": self.dataset,
            "concurrency": self.concurrency,
            "passed": self.verdict.passed,
            "summary": self.verdict.summary,
            "duration_s": round(self.result.duration_s, 2),
            "metrics": self.metrics,
            "criteria": self.verdict.as_dict()["criteria"],
            "server_log": self.server_log,
        }
        if self.request_rate is not None:
            d["request_rate"] = self.request_rate
            d["request_rate_note"] = self.request_rate_note
        if self.data_count is not None:
            d["data_count"] = self.data_count
        if self.data_count_planned is not None:
            d["data_count_planned"] = self.data_count_planned
        if self.data_count_note:
            d["data_count_note"] = self.data_count_note
        if self.prefix_summary:
            d["prefix_repeat"] = self.prefix_summary
        if self.cache_hierarchy:
            d["cache_hierarchy"] = self.cache_hierarchy
        if self.text_quality:
            d["text_quality"] = self.text_quality
        if self.badcase:
            d["badcase"] = self.badcase
        if self.serve:
            d["serve"] = self.serve
        if self.tool_commands:
            d["tool_commands"] = [
                {"label": label, "command": _fmt_cmd(cmd)}
                for label, cmd in self.tool_commands
            ]
        if self.result.error:
            d["error"] = self.result.error
        return d


class ReportGenerator:
    def __init__(
        self,
        records: list[TestCaseRecord],
        output_dir: str,
        run_id: str,
        planned_total: Optional[int] = None,
        env_config: Optional[dict] = None,
    ):
        self.records = records
        self.output_dir = output_dir
        self.run_id = run_id
        # Number of test cases the run PLANS to execute (from the config,
        # after --test-case filtering). None = unknown (direct callers):
        # no progress marker. While len(records) < planned_total the
        # artifacts are an in-progress snapshot of a run that was
        # interrupted or is still going.
        self.planned_total = planned_total
        # The parsed `env:` block from the config (VeriflowConfig.env):
        # {"ascend_scripts": [...], "vars": {...}, "node_env": {...}}.
        # Rendered (secrets redacted) at the top of chapter 2 and mirrored
        # into the JSON's top-level env_config. None/empty = nothing
        # configured — the section is skipped entirely.
        self.env_config = env_config
        os.makedirs(output_dir, exist_ok=True)

    @property
    def _complete(self) -> bool:
        """Every planned case recorded (or the plan is unknown)."""
        return self.planned_total is None or len(self.records) >= self.planned_total

    def generate(self) -> str:
        md = self._markdown()
        js = self._json()
        summ = self._summary()
        logger.info("Reports: %s | %s | %s", md, js, summ)
        return md

    # ------------------------------------------------------------------ #
    def _serve_groups(self) -> list[dict]:
        """Group the records' server usage for chapter 2 测试环境配置.

        * veriflow-managed deploys (single-node / multinode / PD): a record
          that started a server (``reused=False``) opens a new group — a
          launch; records that reuse the identical command set (warm-server
          reuse) join that launch's group, so one launch shows as one entry
          no matter how many cases it served. A deploy repeated after a
          different one is its own group: the server really was launched
          again. Reuse merges into the LAST matching launch — an
          external-server case in between doesn't restart the warm server.
        * external servers: one group per base_url — veriflow never starts
          or stops them, so the reuse spans the whole run. Online services
          (``base_url`` configured) additionally roll up their model
          override(s) and whether an API_KEY was configured (the token
          itself is never recorded).
        """
        groups: list[dict] = []
        for r in self.records:
            s = r.serve
            if not s:
                continue
            if s.get("kind") == "external":
                g = next(
                    (
                        x
                        for x in groups
                        if x["kind"] == "external"
                        and x["base_url"] == s.get("base_url")
                    ),
                    None,
                )
                if g is None:
                    g = {
                        "kind": "external",
                        "base_url": s.get("base_url"),
                        "host": s.get("host"),
                        "port": s.get("port"),
                        "probe": s.get("probe"),
                        "metrics_prefillers": [],
                        "models": [],
                        "auth": False,
                        "cases": [],
                    }
                    groups.append(g)
                if s.get("model") and s["model"] not in g["models"]:
                    g["models"].append(s["model"])
                if s.get("auth"):
                    g["auth"] = True
                for ep in s.get("metrics_prefillers") or []:
                    if ep not in g["metrics_prefillers"]:
                        g["metrics_prefillers"].append(ep)
                g["cases"].append(r.case_name)
                continue
            cmds = [(lab, tuple(cmd)) for lab, cmd in (s.get("commands") or [])]
            if s.get("reused"):
                # served by an already-warm server: merge into that launch's
                # entry (searched from the end — see docstring)
                for g in reversed(groups):
                    if (
                        g["kind"] == "vllm"
                        and [(lab, tuple(c)) for lab, c in g["commands"]] == cmds
                    ):
                        g["cases"].append(r.case_name)
                        break
                else:
                    # no matching launch on record (cannot happen for a
                    # real run) — keep the case visible in its own entry
                    groups.append(
                        {
                            "kind": "vllm",
                            "commands": [(lab, list(c)) for lab, c in cmds],
                            "started": 0,
                            "cases": [r.case_name],
                        }
                    )
                continue
            # a launch: always its own entry, even when an earlier group
            # carries the same commands (the server was started again)
            groups.append(
                {
                    "kind": "vllm",
                    "commands": [(lab, list(c)) for lab, c in cmds],
                    "started": 1,
                    "cases": [r.case_name],
                }
            )
        return groups

    # ------------------------------------------------------------------ #
    def _env_sections(self) -> tuple:
        """The configured ``env:`` block split for chapter 2 / the JSON:
        (script list, redacted shared vars, redacted per-node overrides).

        All-empty tuple = nothing configured (or configured empty) — both
        the markdown section and the JSON key are skipped, so the two
        artifacts can never disagree about whether env config exists.
        """
        cfg = self.env_config or {}
        scripts = [s for s in (cfg.get("ascend_scripts") or []) if s]
        # secret-looking values never reach either artifact
        vars_ = redact_env(cfg.get("vars") or {})
        node_env = {
            name: redact_env(v) for name, v in (cfg.get("node_env") or {}).items() if v
        }
        return scripts, vars_, node_env

    # ------------------------------------------------------------------ #
    def _markdown(self) -> str:
        L: list[str] = []
        passed = sum(1 for r in self.records if r.verdict.passed)
        failed = len(self.records) - passed
        L.append("# Veriflow 验收报告")
        L.append("")
        L.append(f"- 运行ID: `{self.run_id}`")
        L.append(f"- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        if not self._complete:
            L.append(
                f"- ⚠️ 运行未结束: 已完成 {len(self.records)}/"
                f"{self.planned_total} 个用例 — 本报告为进度快照"
                f"（运行仍在进行或已被中断），未运行的用例不在本报告内"
            )
        L.append(
            f"- 用例总数: {len(self.records)}  ✅ 通过: {passed}  ❌ 失败: {failed}"
        )
        L.append("")

        # --- Summary table ---
        L.append("## 1. 用例验收总览")
        L.append("")
        L.append(
            "| 测试用例 | 模型 | 测试工具 | 数据集 | 测试数据量 | 并发 | "
            "请求速率 | 结果 | 失败原因 |"
        )
        L.append(
            "|----------|------|----------|--------|------------|------|"
            "----------|------|----------|"
        )
        for r in self.records:
            icon = "✅ PASS" if r.verdict.passed else "❌ FAIL"
            reason = ""
            if not r.verdict.passed:
                reason = (
                    r.result.error.splitlines()[0][:200]
                    if r.result.error
                    else (
                        r.verdict.summary.split("FAIL: ")[-1][:200]
                        if "FAIL:" in r.verdict.summary
                        else r.verdict.summary[:200]
                    )
                )
            reason_escaped = reason.replace("|", "\\|")
            rate = f"{r.request_rate:g}/s" if r.request_rate is not None else "-"
            conc = r.concurrency if r.concurrency is not None else "-"
            L.append(
                f"| {r.case_name} | {r.model} | {r.test_tool} | {r.dataset} "
                f"| {_fmt_count(r)} | {conc} | {rate} | {icon} | "
                f"{reason_escaped} |"
            )
        L.append("")

        # --- Criteria rollup: configured criterion vs measured value ---
        # One row per (case, criterion) — a case may carry several criteria,
        # which doesn't fit the summary table above.
        L.append("### 指标与验收准则汇总")
        L.append("")
        L.append("| 测试用例 | 指标 | 验收准则（配置） | 实测值 | 结果 |")
        L.append("|----------|------|------------------|--------|------|")
        for r in self.records:
            if not r.verdict.criteria_results:
                icon = "✅" if r.verdict.passed else "❌"
                L.append(f"| {r.case_name} | — | 无（未配置验收准则） | — | {icon} |")
                continue
            for c in r.verdict.criteria_results:
                cicon = "✅" if c.passed else "❌"
                L.append(
                    f"| {r.case_name} | {c.metric} "
                    f"| {c.op} {_fmt_num(c.threshold)} "
                    f"| {_fmt_num(c.actual)} | {cicon} |"
                )
        L.append("")

        # --- Text-quality rollup (乱码/重复/火星文) — evalscope accuracy
        # cases only. Report-only: it never feeds the PASS/FAIL verdict.
        tq_records = [r for r in self.records if r.text_quality]
        if tq_records:
            L.append("### 文本质量检测汇总（乱码 / 重复 / 火星文 / 协议标记）")
            L.append("")
            L.append("| 测试用例 | 检查样本 | 输出（模型最终回答） | 结论 |")
            L.append("|----------|----------|----------------------|------|")
            for r in tq_records:
                tq = r.text_quality or {}
                src = tq.get("sources") or {}
                if tq.get("clean", True):
                    conclusion = "✅ 正常"
                else:
                    conclusion = (
                        f"⚠️ 异常 {tq.get('flagged_samples', 0)} 条"
                        f"（{tq.get('flagged_texts', 0)} 处）"
                    )
                L.append(
                    f"| {r.case_name} | {tq.get('samples_checked', '-')} "
                    f"| {_fmt_tq_cell(src.get('output'))} "
                    f"| {conclusion} |"
                )
            L.append("")
            L.append(
                "> 说明：文本质量检测为**观察项**，只影响报告呈现，"
                "不改变上方验收结论（PASS/FAIL）。异常判定为启发式，"
                "详见第 3 章各用例的样例片段。"
            )
            L.append("")

        # --- Badcase regression rollup — badcase cases only. Report-only:
        # the aggregate pass_rate metric (a top-level metric, in the 实测指标
        # table) feeds the verdict; this table summarizes the per-badcase
        # outcome and points at the chapter-3 detail for the failed ones.
        bc_records = [r for r in self.records if r.badcase]
        if bc_records:
            L.append("### Badcase 回归汇总")
            L.append("")
            L.append("| 测试用例 | badcase 总数 | 通过 | 失败 | 通过率 | 判定 |")
            L.append("|----------|-------------|------|------|--------|------|")
            for r in bc_records:
                bc = r.badcase or {}
                total = bc.get("total", "-")
                passed = bc.get("passed", "-")
                failed = bc.get("failed", "-")
                rate = bc.get("pass_rate")
                rate_str = f"{float(rate) * 100:.1f}%" if rate is not None else "-"
                # The case's overall PASS/FAIL already reflects the pass_rate
                # criterion — echo it here so the rollup reads at a glance.
                icon = "✅ 通过" if r.verdict.passed else "❌ 未达标"
                L.append(
                    f"| {r.case_name} | {total} | {passed} | {failed} "
                    f"| {rate_str} | {icon} |"
                )
            L.append("")
            L.append(
                "> 说明：每个 badcase = 一份历史坏输出回归用例（完整请求"
                "体 + 验证器）。通过率 = 全部验证器在所有重复运行中均通过"
                "的 badcase 占比；失败 badcase 的 curl 命令、响应原文与"
                "不通过原因见第 3 章用例详情。"
            )
            L.append("")

        # --- Test environment: how each case's model server was provided --
        L.append("## 2. 测试环境配置")
        L.append("")
        # The environment every serve/tool process ran under, as configured
        # (the `env:` block + per-node overrides) — the serve commands below
        # carry their env in the process environment, not on the command
        # line, so this is the only place it is visible.
        scripts, shared_vars, node_env = self._env_sections()
        if scripts or shared_vars or node_env:
            L.append("### 环境变量配置（来自配置文件）")
            L.append("")
            if shared_vars:
                L.append(
                    "共用变量以 `export K=V` 等效语义作用于 veriflow 自身进程、"
                    "每个节点的 vllm serve 进程与本地运行的测试工具"
                    "（敏感值已脱敏）："
                )
                L.append("")
                L.append("```bash")
                for k, v in shared_vars.items():
                    L.append(f"export {k}={shlex.quote(str(v))}")
                L.append("```")
                L.append("")
            if scripts:
                L.append(
                    "CANN/NPU 环境脚本（`source` 而非 `export`；未配置则不 source）："
                )
                L.append("")
                L.append("```bash")
                for s in scripts:
                    L.append(f"source {s}")
                L.append("```")
                L.append("")
            if node_env:
                L.append("节点独有覆盖（`nodes.<name>.env`，优先于上面的共用变量）：")
                L.append("")
                for name, nv in node_env.items():
                    pairs = " ".join(f"`{k}={v}`" for k, v in nv.items())
                    L.append(f"- `{name}`: {pairs}")
                L.append("")
        groups = self._serve_groups()
        if not groups:
            L.append("本次运行的用例未启动 vLLM 服务，也未使用外部服务。")
            L.append("")
        else:
            for i, g in enumerate(groups, 1):
                cases = "、".join(g["cases"])
                if g["kind"] == "external":
                    L.append(f"### 外部服务 {i}: `{g['base_url']}`")
                    L.append("")
                    probe = g.get("probe") or f"{g['base_url']}/health"
                    L.append(
                        f"- 服务地址: `{g['base_url']}`（在 veriflow 之外"
                        f"提供 — 手工预启动的服务或在线模型服务，本框架"
                        f"不启动也不停止它；就绪探测 "
                        f"`GET {probe}`）"
                    )
                    if g.get("models"):
                        L.append(
                            f"- 请求模型: `{'`, `'.join(g['models'])}`"
                            f"（external_server.model 覆盖）"
                        )
                    if g.get("auth"):
                        L.append(
                            "- 认证: API_KEY 已配置（Bearer；报告中"
                            "已脱敏，不会出现明文）"
                        )
                    mps = g.get("metrics_prefillers") or []
                    if mps:
                        eps = ", ".join(f"`{h}:{p}`" for h, p in mps)
                        L.append(
                            f"- 命中率采集源: {eps}（PD 分离部署的 "
                            f"prefiller engine /metrics 端点；veriflow "
                            f"跨端口求和后取 before/after delta 得 "
                            f"HBM/外部/DRAM/SSD 命中率；decode 侧不"
                            f"采集）"
                        )
                    L.append(f"- 服务用例: {cases}")
                else:
                    started = g["started"]
                    launches = "启动 1 次" if started == 1 else f"启动 {started} 次"
                    L.append(
                        f"### vLLM 服务 {i}（{launches}，"
                        f"服务 {len(g['cases'])} 个用例: {cases}）"
                    )
                    L.append("")
                    L.append("```bash")
                    for label, cmd in g["commands"]:
                        L.append(f"# {label}")
                        L.append(_fmt_cmd(cmd))
                        L.append("")
                    L.append("```")
                L.append("")

        # Mooncake master (project-level `mooncake_master:` block): the
        # PREFERRED /metrics source for the per-case DRAM/SSD prefix-cache
        # hit rates. Rendered once for the run — it is project-level,
        # applying to every case whose server is Mooncake-wired. Derived
        # from the per-case serve stamps (orchestrator _record_case), so it
        # appears exactly when at least one case ran with it configured.
        mm = next(
            (
                r.serve.get("metrics_mooncake_master")
                for r in self.records
                if r.serve and r.serve.get("metrics_mooncake_master")
            ),
            None,
        )
        if mm:
            L.append("### Mooncake master（DRAM/SSD 命中率采集源）")
            L.append("")
            L.append(
                f"- 地址: `{mm[0]}:{mm[1]}`（`mooncake_master:` 配置的 "
                f"master `/metrics`；各用例的 DRAM/SSD 前缀命中率优先"
                f"取自其 `mem_cache_hit_nums_` / `file_cache_hit_nums_` "
                f"的 before/after delta —— vLLM 自身 `/metrics` 未暴露 "
                f"Mooncake 层计数器时也能采集；master 为全局服务，delta "
                f"覆盖用例窗口内连接它的全部引擎）"
            )
            L.append("")

        # --- Per-case detail ---
        L.append("## 3. 用例详情")
        L.append("")
        for r in self.records:
            icon = "✅" if r.verdict.passed else "❌"
            L.append(f"### {icon} {r.project} / {r.case_name}")
            L.append("")
            # 测试数据量 cell + its legend/rounds note, e.g.
            # "测试数据量: 384 条（6 轮 × 64 条/轮）" / "60/64 条（实际/配置）"
            count_bits = _fmt_count(r)
            dual = (
                r.data_count is not None
                and r.data_count_planned is not None
                and r.data_count != r.data_count_planned
            )
            if count_bits != "-":
                count_bits += " 条（实际/配置）" if dual else " 条"
            if r.data_count_note:
                count_bits += f"（{r.data_count_note}）"
            L.append(
                f"- 模型: `{r.model}`  节点: `{r.node}`  工具: `{r.test_tool}`  "
                f"数据集: `{r.dataset}`  测试数据量: {count_bits}  并发: "
                f"{r.concurrency if r.concurrency is not None else '-'}"
            )
            if r.request_rate is not None:
                L.append(
                    f"- 请求速率: **{r.request_rate:g}/s**（{r.request_rate_note}）"
                )
            if r.prefix_summary:
                ps = r.prefix_summary

                def _pct(x):
                    return "-" if x is None else f"{x * 100:.1f}%"

                # random_range_ratio mode: input_len is the BASE — append the
                # uniform band the lengths were actually sampled from
                len_bit = f"input_len={ps.get('input_len')}"
                rng = ps.get("input_len_range")
                if rng:
                    len_bit += f"（{rng[0]}~{rng[1]}）"
                L.append(
                    f"- 前缀缓存: repeat_rate=**{ps.get('repeat_rate')}** "
                    f"{len_bit} "
                    f"output_len={ps.get('output_len')} "
                    f"prefix_num={ps.get('prefix_num')} dp={ps.get('dp')} → "
                    f"实测命中率 预热 **{_pct(ps.get('warmup_hit_rate'))}** / "
                    f"正式 **{_pct(ps.get('main_hit_rate'))}**（应≈repeat_rate）"
                )
            L.append(f"- 结果: **{r.verdict.summary}**")
            L.append(f"- 耗时: {r.result.duration_s:.1f}s")
            if r.server_log:
                L.append(f"- 服务端日志: `{r.server_log}`")
            if r.text_quality:
                L.append(f"- 文本质量: {format_summary_zh(r.text_quality)}")
                examples = r.text_quality.get("examples") or []
                if examples:
                    L.append("")
                    L.append("<details><summary>文本质量异常样例</summary>")
                    L.append("")
                    L.append("| 来源 | 样本# | 类型 | 说明 | 样例片段 |")
                    L.append("|------|-------|------|------|----------|")
                    for e in examples:
                        src_label = SOURCE_LABELS.get(
                            e.get("source"), e.get("source", "-")
                        )
                        cat = CATEGORY_LABELS.get(
                            e.get("category"), e.get("category", "-")
                        )
                        detail = str(e.get("detail", "")).replace("|", "\\|")
                        evidence = (
                            str(e.get("evidence", ""))
                            .replace("|", "\\|")
                            .replace("\n", " ")
                            .replace("\r", " ")
                        )
                        L.append(
                            f"| {src_label} | {e.get('index')} | {cat} "
                            f"| {detail} | `{evidence}` |"
                        )
                    L.append("")
                    L.append("</details>")
                    L.append("")
            if r.badcase:
                L.extend(self._badcase_detail_lines(r))
            if r.verdict.criteria_results:
                L.append("")
                L.append("| 指标 | 验收准则（配置） | 实测值 | 结果 |")
                L.append("|------|------------------|--------|------|")
                for c in r.verdict.criteria_results:
                    cicon = "✅" if c.passed else "❌"
                    L.append(
                        f"| {c.metric} | {c.op} {_fmt_num(c.threshold)} "
                        f"| {_fmt_num(c.actual)} | {cicon} |"
                    )
            else:
                L.append("- 验收准则: 未配置（工具运行成功即通过）")
            if r.tool_commands:
                L.append("")
                L.append("<details><summary>测试命令</summary>")
                L.append("")
                for label, cmd in r.tool_commands:
                    if label:
                        L.append(f"**{label}**")
                        L.append("")
                    L.append("```bash")
                    L.append(_fmt_cmd(cmd))
                    L.append("```")
                    L.append("")
                L.append("</details>")
            if r.metrics or r.cache_hierarchy:
                L.append("")
                L.append("<details><summary>实测指标</summary>")
                L.append("")
                L.append("| 指标 | 值 |")
                L.append("|------|----|")
                # Per-case cache-hierarchy 命中率 (HBM / 外部 / DRAM / SSD),
                # from before/after /metrics deltas. Always shown when the
                # tool ran (so every case carries them); '-' when the server
                # exposes no /metrics or no connector tier was active.
                hier = r.cache_hierarchy or {}
                L.append(f"| HBM命中率 | {_fmt_pct(hier.get('hbm_hit_rate'))} |")
                L.append(f"| 外部命中率 | {_fmt_pct(hier.get('external_hit_rate'))} |")
                L.append(f"| DRAM命中率 | {_fmt_pct(hier.get('dram_hit_rate'))} |")
                L.append(f"| SSD命中率 | {_fmt_pct(hier.get('ssd_hit_rate'))} |")
                for k, v in r.metrics.items():
                    L.append(f"| {k} | {v} |")
                L.append("")
                L.append("</details>")
                L.append("")
            if not r.verdict.passed and r.result.error:
                L.append("")
                L.append("<details><summary>错误信息</summary>")
                L.append("")
                L.append("```")
                L.append(r.result.error)
                L.append("```")
                L.append("")
                L.append("</details>")
            L.append("")

        path = os.path.join(self.output_dir, "veriflow_report.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(L))
        return path

    # ------------------------------------------------------------------ #
    def _badcase_detail_lines(self, r: "TestCaseRecord") -> list:
        """Chapter-3 block for a ``badcase`` case: a one-line summary, a
        per-badcase outcome table (all badcases), then one collapsible
        ``<details>`` per FAILED badcase carrying the curl command, the
        response excerpt and the per-verifier failure reasons."""
        bc = r.badcase or {}
        cases = bc.get("cases") or []
        total = bc.get("total", len(cases))
        passed = bc.get("passed", 0)
        rate = bc.get("pass_rate")
        rate_str = f"{float(rate) * 100:.1f}%" if rate is not None else "-"
        judge_bit = (
            "（judge: 已跳过，仅确定性验证器）"
            if bc.get("skip_judge")
            else f"（judge: `{bc.get('judge_model', '-')}` @ "
            f"`{bc.get('judge_endpoint', '-')}`）"
        )
        L: list = []
        L.append(
            f"- Badcase 回归: **{passed}/{total} 通过**（通过率 {rate_str}）{judge_bit}"
        )
        if not cases:
            return L
        L.append("")
        L.append("| badcase | 分类 | 通过率 | 判定 | 失败项 |")
        L.append("|---------|------|--------|------|--------|")
        for c in cases:
            cicon = "✅" if c.get("overall") == "PASS" else "❌"
            fails = []
            for run in c.get("failed_runs") or []:
                for v in run.get("failed_verifiers") or []:
                    fails.append(v.get("name"))
            fail_desc = ", ".join(sorted(set(fails))) or "—"
            L.append(
                f"| `{c.get('id')}` | {c.get('category', '-')} "
                f"| {c.get('runs_passed', 0)}/{c.get('k', 0)} "
                f"| {cicon} | {fail_desc} |"
            )
        L.append("")
        # Per-failed-badcase detail: curl + response + failure reasons.
        failed_cases = [c for c in cases if c.get("overall") != "PASS"]
        for c in failed_cases:
            L.append(
                f"<details><summary>❌ `{c.get('id')}` — "
                f"{c.get('category', '')} 失败详情</summary>"
            )
            L.append("")
            L.append(f"- 缺陷特征: {c.get('feature', '-')}")
            L.append(
                f"- 通过率: {c.get('runs_passed', 0)}/{c.get('k', 0)} "
                f"（阈值 {c.get('pass_threshold', '-')}）"
            )
            if c.get("max_tokens_capped"):
                L.append(
                    f"- ⚠️ max_tokens 已限流: {c['max_tokens_capped']}"
                    f"（`badcase_args.max_tokens_cap` 截断，可能影响"
                    f"长输出类断言；移除该旋钮可恢复原始请求）"
                )
            if c.get("evidence_dir"):
                L.append(
                    f"- 📁 完整请求体/响应体已保存: "
                    f"`{c['evidence_dir']}/`（每个失败 run 一对 "
                    f"`run_N_request.json` + `run_N_response.json`，"
                    f"含完整 content/reasoning/tool_calls/验证器判定）"
                )
            for run in c.get("failed_runs") or []:
                L.append("")
                L.append(
                    f"**run {run.get('run')}** "
                    f"（finish={run.get('finish_reason')}, "
                    f"len={run.get('content_len')}）"
                )
                if run.get("error"):
                    L.append(f"- 请求失败: `{run['error']}`")
                if run.get("truncated_input"):
                    L.append("- 请求体已按 token 上限截断（保留尾部上下文）")
                # curl command (redacted api_key) — the reproducible request.
                L.append("- 测试命令（curl）:")
                L.append("")
                L.append("```bash")
                L.append(_fmt_cmd(run.get("curl") or c.get("curl") or []))
                L.append("```")
                L.append("")
                # Response excerpt — the model output that triggered the fail.
                excerpt = (run.get("content_excerpt") or "").strip()
                if excerpt:
                    L.append("- 响应文本（前 500 字符）:")
                    L.append("")
                    L.append("```text")
                    L.append(excerpt[:500])
                    L.append("```")
                    L.append("")
                if run.get("tool_calls_excerpt"):
                    L.append("- tool_calls:")
                    for tc in run["tool_calls_excerpt"]:
                        L.append(
                            f"  - `{tc.get('name')}`: {str(tc.get('arguments'))[:200]}"
                        )
                    L.append("")
                # Per-verifier failure reasons — the "why".
                L.append("- 检测不通过原因:")
                L.append("")
                L.append("| 验证器 | 类型 | 实测值 | 说明 |")
                L.append("|--------|------|--------|------|")
                for v in run.get("failed_verifiers") or []:
                    actual = v.get("actual")
                    actual_str = "—（失活）" if actual is None else str(actual)
                    detail = (
                        str(v.get("expected", ""))
                        .replace("|", "\\|")
                        .replace("\n", " ")
                    )
                    L.append(
                        f"| `{v.get('name')}` | {v.get('type')} "
                        f"| {actual_str} | {detail} |"
                    )
                L.append("")
            L.append("</details>")
            L.append("")
        return L

    # ------------------------------------------------------------------ #
    def _json(self) -> str:
        report = {
            "run_id": self.run_id,
            "generated_at": datetime.now().isoformat(),
            "total": len(self.records),
            "passed": sum(1 for r in self.records if r.verdict.passed),
            "failed": sum(1 for r in self.records if not r.verdict.passed),
            "test_cases": [r.as_dict() for r in self.records],
        }
        # the servers behind the cases (chapter 2 of the markdown report):
        # deduped vllm serve commands + external-server entries
        env = self._serve_groups()
        if env:
            report["environment"] = env
        # Mooncake master (project-level `mooncake_master:` block), when any
        # case recorded one — the preferred /metrics source for the per-case
        # DRAM/SSD prefix-cache hit rates (mirrors the markdown's chapter 2
        # section; per-case stamps also live on each serve dict).
        mm = next(
            (
                r.serve.get("metrics_mooncake_master")
                for r in self.records
                if r.serve and r.serve.get("metrics_mooncake_master")
            ),
            None,
        )
        if mm:
            report["mooncake_master"] = {"host": mm[0], "port": mm[1]}
        # the configured env: block, also chapter 2 — secrets redacted
        scripts, shared_vars, node_env = self._env_sections()
        if scripts or shared_vars or node_env:
            report["env_config"] = {
                "ascend_scripts": scripts,
                "vars": shared_vars,
                "node_env": node_env,
            }
        if self.planned_total is not None:
            # progress marker: an agent reading a report of an interrupted
            # run can tell `total` is only the cases DONE, not the whole plan
            report["planned_total"] = self.planned_total
            report["complete"] = self._complete
        path = os.path.join(self.output_dir, "veriflow_report.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        return path

    # ------------------------------------------------------------------ #
    def _summary(self) -> str:
        """Tiny agent-readable summary: pass/fail + concise failure reasons."""
        summary = {
            "run_id": self.run_id,
            "total": len(self.records),
            "passed": sum(1 for r in self.records if r.verdict.passed),
            "failed": sum(1 for r in self.records if not r.verdict.passed),
        }
        if self.planned_total is not None:
            summary["planned_total"] = self.planned_total
            summary["complete"] = self._complete
        summary["failures"] = []
        for r in self.records:
            if r.verdict.passed:
                continue
            reason = r.result.error if r.result.error else r.verdict.summary
            failed_criteria = [
                {
                    "metric": c.metric,
                    "op": c.op,
                    "threshold": c.threshold,
                    "actual": c.actual,
                    "message": c.message,
                }
                for c in r.verdict.criteria_results
                if not c.passed
            ]
            summary["failures"].append(
                {
                    "project": r.project,
                    "test_case": r.case_name,
                    "model": r.model,
                    "node": r.node,
                    "test_tool": r.test_tool,
                    "dataset": r.dataset,
                    "reason": reason,
                    "failed_criteria": failed_criteria,
                    "server_log": r.server_log,
                }
            )

        # report-only text-quality flags (乱码/重复/火星文) — deliberately
        # NOT under `failures`: they never affect a case's PASS/FAIL, they
        # are an observation layer over the evaluated samples.
        tq_cases = []
        for r in self.records:
            tq = r.text_quality
            if tq and not tq.get("clean", True):
                tq_cases.append(
                    {
                        "project": r.project,
                        "test_case": r.case_name,
                        "model": r.model,
                        "flagged_samples": tq.get("flagged_samples"),
                        "flagged_texts": tq.get("flagged_texts"),
                        "sources": tq.get("sources"),
                        "examples": tq.get("examples"),
                    }
                )
        if tq_cases:
            summary["text_quality"] = tq_cases

        # badcase regression detail — the failed badcases (curl + response +
        # reasons) so an agent reading the summary can decide fixes. Deliberately
        # NOT under `failures`: a single badcase case carries MANY sub-cases,
        # and the per-sub-case evidence is what's actionable.
        bc_cases = []
        for r in self.records:
            bc = r.badcase
            if not bc:
                continue
            failed = [c for c in (bc.get("cases") or []) if c.get("overall") != "PASS"]
            if not failed:
                continue
            bc_cases.append(
                {
                    "project": r.project,
                    "test_case": r.case_name,
                    "model": r.model,
                    "total": bc.get("total"),
                    "passed": bc.get("passed"),
                    "failed": bc.get("failed"),
                    "pass_rate": bc.get("pass_rate"),
                    "failed_badcases": [
                        {
                            "id": c.get("id"),
                            "category": c.get("category"),
                            "feature": c.get("feature"),
                            "runs_passed": c.get("runs_passed"),
                            "k": c.get("k"),
                            "curl": _fmt_cmd(c.get("curl") or []),
                            "evidence_dir": c.get("evidence_dir"),
                            "failed_runs": [
                                {
                                    "run": fr.get("run"),
                                    "finish_reason": fr.get("finish_reason"),
                                    "content_excerpt": fr.get("content_excerpt"),
                                    "failed_verifiers": fr.get("failed_verifiers"),
                                }
                                for fr in (c.get("failed_runs") or [])
                            ],
                        }
                        for c in failed
                    ],
                }
            )
        if bc_cases:
            summary["badcase"] = bc_cases
        path = os.path.join(self.output_dir, "veriflow_summary.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return path

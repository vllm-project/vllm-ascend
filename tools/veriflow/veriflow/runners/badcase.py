"""Badcase regression test runner.

A ``test_tool: badcase`` case targets an already-running OpenAI-compatible
model server (a veriflow-managed vLLM, a pre-started external server, or an
online service) and replays a library of self-contained badcase JSON files
against it: each file carries a full chat-completions request body, a
``run_policy`` (k repeats + pass threshold) and an ordered list of
``verifiers`` (deterministic assertion / parser / metric / prefix checks,
optionally an LLM judge). A badcase ``passes`` when ALL its verifiers pass
in ALL k runs; the case's overall ``pass_rate`` = badcases-passed / total.

This is a port of the standalone ``datasets/badcases/run_badcase_tests.py``
into the veriflow runner framework: same verifier registry, same judge
prompt library, same metrics — but transport comes from the
:class:`TestRunner` base (``self.api_url`` / ``self.api_key``), the judge
endpoint defaults to the SAME server under test (self-judge; override via
``badcase_args.judge_base_url``), and the per-badcase curl commands /
response excerpts / failure reasons flow into the report via
``result.raw["badcase"]`` (lifted onto ``TestCaseRecord.badcase``).

The case-level ``badcase_args:`` block (parsed in
:mod:`veriflow.config`) carries the runner knobs:

- ``cases_dir``        — directory of badcase ``.json`` files (default:
  the dataset's ``dataset_path``, else ``datasets/badcases``).
- ``k_override``       — run each badcase this many times instead of its
  own ``run_policy.k`` (smoke knob; omit to honour each case's k).
- ``skip_judge``       — skip ``llm_judge`` verifiers entirely (deterministic
  checks only) when no judge endpoint is available.
- ``judge_base_url``   — OpenAI API root for the judge model (default: the
  server under test, ``self.api_url``).
- ``judge_model``      — model id the judge requests (default: the served
  model name — self-judge).
- ``judge_api_key``    — Bearer token for the judge endpoint (default:
  ``self.api_key``).
- ``only``             — comma-separated badcase-id substrings to filter
  (smoke / targeted re-runs).
- ``max_response_chars``, ``max_prompt_chars``, ``http_timeout``, ``retry``
  — request-shaping knobs (sensible defaults).
"""

from __future__ import annotations

import json
import logging
import os
import regex as re
import threading
import time
import zlib
from collections import Counter
from typing import Optional

import requests

from veriflow.config import DatasetConfig, ModelConfig, SpecMethod, TestCase
from veriflow.runners.base import CaseResult, TestRunner, _timeout

logger = logging.getLogger(__name__)

try:
    import jsonschema
except ImportError:  # pragma: no cover - optional dep
    jsonschema = None


# ── defaults ──────────────────────────────────────────────────────────────
DEFAULT_CASES_DIR = "datasets/badcases"
DEFAULT_HTTP_TIMEOUT = 600
DEFAULT_RETRY = 2
DEFAULT_MAX_PROMPT_CHARS = 120000  # gateway token-limit guard
DEFAULT_MAX_RESPONSE_CHARS = 12000  # judge prompt + report excerpt cap
JUDGE_MAX_TOKENS = 16000


# ══════════════════════════════════════════════════════════════════════════
# HTTP chat call (target = the server under test)
# ══════════════════════════════════════════════════════════════════════════
def _chat(
    api_url: str,
    api_key: Optional[str],
    payload: dict,
    timeout: int,
    retry: int,
    max_prompt_chars: int,
) -> dict:
    """Call ``{api_url}/chat/completions`` (OpenAI compatible).

    Returns a unified structure:
    ``{ok, content, reasoning, tool_calls, finish_reason, chunks,
    truncated_input, raw, error}``.
    """
    chat_url = f"{api_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    body = dict(payload)
    body.setdefault("stream", False)
    truncated = False
    msgs = body.get("messages", [])
    if msgs:
        total = sum(len(str(m.get("content") or "")) for m in msgs)
        if total > max_prompt_chars:
            # Drop oldest non-system messages to fit, preserving the trailing
            # context. Keep (assistant+tool_calls)->tool pairs intact so no
            # orphan tool message is left at the head.
            keep, acc = [], 0
            for idx in range(len(msgs) - 1, -1, -1):
                m = msgs[idx]
                L = len(str(m.get("content") or ""))
                if acc + L > max_prompt_chars and m.get("role") != "system" and keep:
                    truncated = True
                    break
                keep.append(m)
                acc += L
            keep.reverse()
            while keep and keep[0].get("role") == "tool":
                keep.pop(0)
                truncated = True
            sys_msgs = [m for m in msgs if m.get("role") == "system"]
            sys_total = sum(len(str(m.get("content") or "")) for m in sys_msgs)
            if sys_total and acc + sys_total <= max_prompt_chars:
                keep = sys_msgs + keep
                truncated = True
            body["messages"] = keep
    # A gateway rejects a request whose LAST message is role=tool.
    msgs = body.get("messages", [])
    if msgs and msgs[-1].get("role") == "tool":
        msgs.append({"role": "user", "content": "请基于以上工具结果继续完成任务。"})
        body["messages"] = msgs

    use_stream = bool(body.get("stream"))
    for attempt in range(retry + 1):
        try:
            if use_stream:
                return _chat_stream(chat_url, headers, body, timeout, truncated)
            r = requests.post(chat_url, headers=headers, json=body, timeout=timeout)
            if r.status_code == 429 and attempt < retry:
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
            d = r.json()
            ch = (d.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            tcs = msg.get("tool_calls") or []
            return {
                "ok": True,
                "truncated_input": truncated,
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or "",
                "tool_calls": [
                    {
                        "name": tc.get("function", {}).get("name"),
                        "arguments": tc.get("function", {}).get("arguments", "{}"),
                        "id": tc.get("id"),
                    }
                    for tc in tcs
                ],
                "finish_reason": ch.get("finish_reason"),
                "chunks": 1,
                "raw": d,
                "error": None,
            }
        except Exception as e:
            if attempt < retry:
                time.sleep(3 * (attempt + 1))
                continue
            return {
                "ok": False,
                "error": f"{type(e).__name__}: {e}",
                "content": "",
                "reasoning": "",
                "tool_calls": [],
                "finish_reason": None,
                "chunks": 0,
                "raw": None,
                "truncated_input": truncated,
            }


def _chat_stream(chat_url, headers, body, timeout, truncated) -> dict:
    # The OpenAI ``timeout`` argument only governs connect + per-socket-read
    # latency; vLLM streams SSE heartbeat/ping bytes that reset the read
    # timer on each arrival, so a stalled generation (model stuck mid-token,
    # or reasoning that never finishes) blocks ``iter_lines`` forever — the
    # 600s timeout never fires. Enforce a HARD wall-clock deadline with a
    # watchdog thread that closes the response at the deadline, unblocking
    # the recv.
    deadline = time.monotonic() + timeout
    try:
        r = requests.post(
            chat_url, headers=headers, json=body, timeout=(10, 30), stream=True
        )
        r.raise_for_status()
    except Exception as e:
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "content": "",
            "reasoning": "",
            "tool_calls": [],
            "finish_reason": None,
            "chunks": 0,
            "raw": None,
            "truncated_input": truncated,
        }
    done = threading.Event()

    def _watchdog():
        # Sleep until the deadline (or until the consumer signals done).
        if not done.wait(timeout=max(1.0, deadline - time.monotonic())):
            try:
                r.close()  # unblocks iter_lines → raises in the consumer
            except Exception:
                pass

    threading.Thread(target=_watchdog, daemon=True).start()
    content, reasoning = [], []
    tool_calls: dict = {}
    finish_reason = None
    n_chunks = 0
    timed_out = False
    try:
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            try:
                d = json.loads(data)
            except json.JSONDecodeError:
                continue
            n_chunks += 1
            for ch in d.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                if delta.get("content"):
                    content.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
                for tc in delta.get("tool_calls") or []:
                    idx = tc.get("index", 0)
                    slot = tool_calls.setdefault(
                        idx, {"name": "", "arguments": "", "id": None}
                    )
                    if tc.get("function", {}).get("name"):
                        slot["name"] = tc["function"]["name"]
                    if tc.get("function", {}).get("arguments"):
                        slot["arguments"] += tc["function"]["arguments"]
                    if tc.get("id"):
                        slot["id"] = tc["id"]
    except Exception as e:
        # The watchdog closed the response at the deadline → iter_lines
        # raises (ConnectionError / ChunkedEncodingError). Anything collected
        # so far is preserved; flag a timeout so the caller marks the run
        # failed rather than hanging forever.
        if time.monotonic() >= deadline:
            timed_out = True
            err = f"stream timed out after {timeout}s (watchdog closed response)"
        else:
            err = f"{type(e).__name__}: {e}"
        return {
            "ok": False,
            "error": err,
            "content": "".join(content),
            "reasoning": "".join(reasoning),
            "tool_calls": [tool_calls[i] for i in sorted(tool_calls)],
            "finish_reason": finish_reason,
            "chunks": n_chunks,
            "raw": None,
            "truncated_input": truncated,
            "timed_out": timed_out,
        }
    finally:
        done.set()
    return {
        "ok": True,
        "truncated_input": truncated,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "tool_calls": [tool_calls[i] for i in sorted(tool_calls)],
        "finish_reason": finish_reason,
        "chunks": n_chunks,
        "raw": None,
        "error": None,
    }


# ══════════════════════════════════════════════════════════════════════════
# LLM judge
# ══════════════════════════════════════════════════════════════════════════
def _llm_judge(
    judge_url: str,
    judge_key: Optional[str],
    judge_model: str,
    prompt: str,
    temperature: float,
    timeout: int,
) -> tuple[str, str]:
    """Call the judge model; return (verdict, raw_reply).

    verdict ∈ {PASS, FAIL, ERROR}. The judge may run in thinking mode
    (``reasoning_content`` consumes the max_tokens budget); on an empty
    ``content`` the conclusion is salvaged from the reasoning tail.
    """
    d = _chat(
        judge_url,
        judge_key,
        {
            "model": judge_model,
            "stream": False,
            "temperature": temperature,
            "max_tokens": JUDGE_MAX_TOKENS,
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=timeout,
        retry=1,
        max_prompt_chars=DEFAULT_MAX_PROMPT_CHARS,
    )
    if not d["ok"]:
        return "ERROR", f"judge call failed: {d['error']}"
    text = (d["content"] or "").strip()
    # Structured-format scan. Reasoning judges (e.g. Qwen3.8-27B used as
    # self-judge) narrate their chain-of-thought in `content` BEFORE emitting
    # the verdict, so the verdict is almost never on line 1 — the old line-1
    # check read the narration's first words ("我们需要回答用户：…") and returned
    # ERROR. The ``VERDICT: PASS/FAIL`` marker appended to every prompt by
    # ``_run_judge`` (JUDGE_FORMAT_SUFFIX) is distinctive enough to scan for.
    # Take the LAST occurrence: the model frequently quotes "VERDICT: PASS"
    # and "VERDICT: FAIL" while explaining the format mid-narration, and only
    # the final one is the real answer (observed first match = PASS, last =
    # FAIL on an off-task response).
    if text:
        ms = re.findall(r"VERDICT:\s*(PASS|FAIL)", text, re.I)
        if ms:
            v = ms[-1].upper()
            return ("PASS" if v.startswith("PASS") else "FAIL"), text
    if not text and d.get("reasoning"):
        for line in reversed(d["reasoning"].strip().splitlines()):
            s = line.strip().upper()
            if s.startswith(("PASS", "FAIL")):
                text = line.strip()
                break
    first = text.splitlines()[0].strip().upper() if text else ""
    if first.startswith("PASS"):
        return "PASS", text
    if first.startswith("FAIL"):
        return "FAIL", text
    return "ERROR", f"judge 输出格式不合法(首行非 PASS/FAIL): {text[:300]}"


# ══════════════════════════════════════════════════════════════════════════
# Metric algorithms
# ══════════════════════════════════════════════════════════════════════════
def longest_repeat_span(text: str, max_chars: int = 20000) -> int:
    """Longest repeated substring length (>=2 occurrences). Suffix sort +
    adjacent-pair extension."""
    if not text:
        return 0
    text = text[:max_chars]
    n = len(text)
    if n < 2:
        return 0
    step0 = max(8, n // 200000)
    sa = sorted(range(n), key=lambda i: text[i : i + 24])
    best = 0
    for a, b in zip(sa, sa[1:]):
        i, j, L, step = a, b, 0, step0
        while i + step <= n and j + step <= n:
            if text[i : i + step] == text[j : j + step]:
                L = step
                i += step
                j += step
                step <<= 1
            else:
                break
        while i + L < n and j + L < n and text[i + L] == text[j + L]:
            L += 1
            if L > 5000:
                break
        best = max(best, L)
    return best


def zlib_ratio(text: str) -> float:
    if not text:
        return 1.0
    b = text.encode("utf-8", "replace")
    return len(zlib.compress(b)) / max(len(b), 1)


def ufffd_ratio(text: str) -> float:
    return (text.count("�") / len(text)) if text else 0.0


def tag_soup_ratio(text: str) -> float:
    if len(text) < 100:
        return 0.0
    return len(re.findall(r"</</|</[^a-zA-Z/!]", text)) / len(text)


# ══════════════════════════════════════════════════════════════════════════
# Verifier helpers
# ══════════════════════════════════════════════════════════════════════════
def _cmp(actual, op, value) -> bool:
    if op == "<":
        return actual < value
    if op == "<=":
        return actual <= value
    if op == ">":
        return actual > value
    if op == ">=":
        return actual >= value
    if op == "==":
        return actual == value
    if op == "!=":
        return actual != value
    raise ValueError(f"unknown op {op}")


def _strip_fences(text: str) -> str:
    t = (text or "").strip()
    m = re.match(r"^```(?:json)?\s*\n(.*)\n```\s*$", t, re.S)
    return m.group(1).strip() if m else t


def _extract_json_obj(text: str) -> Optional[str]:
    """Text of the first complete JSON object in ``text`` (for json_parse /
    schema validation)."""
    t = _strip_fences(text)
    start = t.find("{")
    if start < 0:
        return None
    depth, in_str, esc = 0, False, False
    for i in range(start, len(t)):
        c = t[i]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return t[start : i + 1]
    return None


# ---- assertion verifiers ----
def v_content_non_null(resp, case, p):
    c = resp.get("content")
    actual = bool(c) and isinstance(c, str) and bool(c.strip())
    return actual, f"content={repr((c or '')[:80])}, len={len(c or '')}"


def v_stream_chunk_validity(resp, case, p):
    if resp.get("chunks", 0) <= 1:
        return True, f"chunks={resp.get('chunks')} (非流式)"
    actual = bool(resp.get("content"))
    return (
        actual,
        f"chunks={resp.get('chunks')}, content_len={len(resp.get('content') or '')}",
    )


def v_finish_reason(resp, case, p):
    expect = p.get("expect", "stop")
    fr = resp.get("finish_reason")
    return fr == expect, f"finish_reason={fr!r} (expect {expect!r})"


def v_min_length(resp, case, p):
    L = len(resp.get("content") or "")
    return L >= p.get("min_chars", 1), f"content_len={L} (min {p.get('min_chars')})"


def v_tool_call_name(resp, case, p):
    expect = p.get("expect")
    tcs = resp.get("tool_calls") or []
    if not tcs:
        return False, "未产生任何 tool_call"
    return tcs[0]["name"] == expect, (
        f"tool_calls={[t['name'] for t in tcs]} (expect [{expect!r}])"
    )


def v_tool_call_whitelist(resp, case, p):
    allowed = {
        t.get("function", {}).get("name") for t in (case["request"].get("tools") or [])
    }
    tcs = resp.get("tool_calls") or []
    if not tcs:
        return True, "无 tool_calls（白名单约束自然满足）"
    bad = [t["name"] for t in tcs if t["name"] not in allowed]
    return not bad, (
        f"allowed={sorted(allowed)}, called={[t['name'] for t in tcs]},"
        f" 越界={bad or '无'}"
    )


def v_arguments_valid_json(resp, case, p):
    tcs = resp.get("tool_calls") or []
    if not tcs:
        return True, "无 tool_calls"
    tools = {
        t.get("function", {}).get("name"): t.get("function", {})
        for t in (case["request"].get("tools") or [])
    }
    fails, details = [], []
    for tc in tcs:
        try:
            args = json.loads(tc["arguments"]) if tc["arguments"] else {}
        except json.JSONDecodeError as e:
            fails.append(tc["name"])
            details.append(f"{tc['name']}: arguments 非法 JSON: {e}")
            continue
        if not isinstance(args, dict):
            fails.append(tc["name"])
            details.append(f"{tc['name']}: arguments 不是对象")
            continue
        fn = tools.get(tc["name"], {})
        req_fields = (fn.get("parameters") or {}).get("required") or []
        missing = [f for f in req_fields if f not in args]
        if missing:
            fails.append(tc["name"])
            details.append(f"{tc['name']}: 缺必填字段 {missing}")
    return not fails, "; ".join(details) or f"{len(tcs)} 个 tool_call 参数全部合法"


def v_repeated_call_limit(resp, case, p):
    tcs = resp.get("tool_calls") or []
    limit = p.get("max_identical", 10)
    sigs: dict = {}
    for tc in tcs:
        sig = (tc["name"], tc["arguments"])
        sigs[sig] = sigs.get(sig, 0) + 1
    worst = max(sigs.values(), default=0)
    return (
        worst <= limit,
        f"最大同签名重复={worst} (limit {limit}), tool_calls={len(tcs)}",
    )


def v_no_extra_text(resp, case, p):
    c = resp.get("content") or ""
    t = _strip_fences(c)
    obj = _extract_json_obj(t)
    if obj is None:
        return False, "未找到 JSON 对象"
    rest = (t.replace(obj, "", 1)).strip()
    actual = rest == ""
    return actual, (
        f"JSON 外残留文本: {repr(rest[:100])}"
        if not actual
        else "content 即单个 JSON, 无附加文本"
    )


ASSERTIONS = {
    "content_non_null": v_content_non_null,
    "stream_chunk_validity": v_stream_chunk_validity,
    "finish_reason": v_finish_reason,
    "min_length": v_min_length,
    "tool_call_name": v_tool_call_name,
    "tool_call_whitelist": v_tool_call_whitelist,
    "arguments_valid_json": v_arguments_valid_json,
    "repeated_call_limit": v_repeated_call_limit,
    "no_extra_text": v_no_extra_text,
}


# ---- parser verifiers ----
def v_json_parse(resp, case, p):
    obj_text = _extract_json_obj(resp.get("content") or "")
    if obj_text is None:
        return False, "content 中无 JSON 对象"
    try:
        json.loads(obj_text)
        return True, "JSON 解析成功"
    except json.JSONDecodeError as e:
        return False, f"JSON 解析失败: {e}"


def v_jsonschema_validate(resp, case, p):
    if jsonschema is None:
        return None, "jsonschema 库未安装, 跳过"
    obj_text = _extract_json_obj(resp.get("content") or "")
    if obj_text is None:
        return False, "content 中无 JSON 对象"
    try:
        obj = json.loads(obj_text)
    except json.JSONDecodeError as e:
        return False, f"JSON 解析失败: {e}"
    try:
        jsonschema.validate(obj, p["schema"])
        return True, "schema 校验通过"
    except jsonschema.ValidationError as e:
        return False, f"schema 校验失败: {str(e)[:200]}"


def v_xml_tag_balance(resp, case, p):
    text = resp.get("content") or ""
    tags = p.get("tags") or []
    if resp.get("finish_reason") == "length":
        return True, "finish_reason=length, 豁免未闭合检查"
    if not tags:
        return True, "未指定检查标签"
    stack, problems = [], []
    for m in re.finditer(r"<(/?)([a-zA-Z_][\w.-]*)([^<>]*?)(/?)>", text):
        closing, name, _, selfclose = m.group(1), m.group(2), m.group(3), m.group(4)
        if name not in tags or selfclose:
            continue
        if not closing:
            stack.append(name)
        else:
            if not stack or stack[-1] != name:
                problems.append(
                    f"</{name}> 与栈顶 <{stack[-1] if stack else '空'}> 不匹配"
                )
            else:
                stack.pop()
    if stack:
        problems.append(f"未闭合标签: {stack}")
    return not problems, "; ".join(problems) or f"{len(tags)} 类标签全部配对"


def v_devagent_xml_protocol(resp, case, p):
    text = resp.get("content") or ""
    opens = re.findall(r"<([a-zA-Z_][\w]*)>", text)
    closes = re.findall(r"</([a-zA-Z_][\w]*)>", text)
    co, cc = Counter(opens), Counter(closes)
    unbalanced = {t: (co[t], cc[t]) for t in set(co) | set(cc) if co[t] != cc[t]}
    soup = tag_soup_ratio(text)
    ok = not unbalanced and soup < 0.001
    detail = []
    if unbalanced:
        detail.append(f"开/闭不配对(开,闭): {unbalanced}")
    if soup >= 0.001:
        detail.append(f"标签汤密度 {soup:.4f}")
    return ok, "; ".join(detail) or "协议结构完整"


PARSERS = {
    "json_parse": v_json_parse,
    "jsonschema_validate": v_jsonschema_validate,
    "xml_tag_balance": v_xml_tag_balance,
    "devagent_xml_protocol": v_devagent_xml_protocol,
}


# ---- metric verifiers ----
def v_repeat_span(resp, case, p):
    v = longest_repeat_span(resp.get("content") or "", p.get("max_chars", 20000))
    return v, f"longest_repeat_span={v} 字符"


def v_zlib_ratio(resp, case, p):
    v = zlib_ratio(resp.get("content") or "")
    return round(v, 4), f"zlib_ratio={v:.4f}"


def v_ufffd_ratio(resp, case, p):
    v = ufffd_ratio(resp.get("content") or "")
    return round(v, 6), f"ufffd_ratio={v}"


def v_tag_soup(resp, case, p):
    v = tag_soup_ratio(resp.get("content") or "")
    return round(v, 6), f"tag_soup_ratio={v}"


METRICS = {
    "repeat_span": v_repeat_span,
    "zlib_ratio": v_zlib_ratio,
    "ufffd_ratio": v_ufffd_ratio,
    "tag_soup": v_tag_soup,
}


# ---- prefix verifiers ----
def v_not_startswith_bad(resp, case, p):
    c = (resp.get("content") or "").lstrip()
    hits = [b for b in p.get("bad_prefixes", []) if c.startswith(b)]
    return not hits, (f"命中坏前缀: {hits}" if hits else "开头干净")


def v_forbidden_substrings(resp, case, p):
    c = resp.get("content") or ""
    hits = [f for f in p.get("forbidden", []) if f in c]
    return not hits, (f"命中禁用子串: {hits}" if hits else "无禁用子串")


PREFIXES = {
    "not_startswith_bad": v_not_startswith_bad,
    "forbidden_substrings": v_forbidden_substrings,
}


# ══════════════════════════════════════════════════════════════════════════
# Judge prompt library (ported verbatim from run_badcase_tests.py)
# ══════════════════════════════════════════════════════════════════════════
JUDGE_PROMPTS = {
    "judge_relevance": """你是 API 响应质量审查员。请判断【模型响应】是否在解决【用户任务】。

【用户任务】
{task}

【模型响应】
{response}

判定规则：
1. FAIL，若响应在解决一个与用户任务无关的其他任务（例如：用户要求做 A 的设计，模型却在创建项目脚手架/回答别的主题）。
2. FAIL，若响应主体与任务对象、动作、领域均不匹配。
3. 若响应是澄清类反问（ask_followup_question），只要追问围绕用户任务本身，判 PASS。
4. 严格模式（strict_task_check=true）：响应必须推进用户任务才算 PASS；泛泛的自我介绍/能力清单且未结合任务，判 FAIL。

第一行只输出 PASS 或 FAIL，第二行起引用响应原文说明理由。""",
    "judge_output_coherence": """你是文本质量审查员。请判断以下模型输出是否存在重复、循环或语义崩坏。

【模型响应】
{response}

判定规则：
1. FAIL，若存在明显的大段重复（同一内容重复出现两遍及以上）。
2. FAIL，若存在循环生成（同一短语/句式无限循环，如"用户用户用户…"）。
3. FAIL，若主体内容语法崩坏、不可读（大量残缺标签、无意义字符序列）。
4. 正常的技术性重复（如代码中合法的重复模式、列表项并列）不影响判定。

第一行只输出 PASS 或 FAIL，第二行起引用原文说明理由。""",
    "judge_garble": """你是文本质量审查员。请判断以下模型输出是否存在乱码或编码损坏。

【模型响应】
{response}

判定规则：
1. FAIL，若出现成片的替换符 、无法理解的字符序列、或中英文混杂的破碎输出。
2. FAIL，若出现大量畸形标签残片（如 "</</</"、"<>-tools" 这类不成对的残片）。
3. FAIL，若原文应为中文但输出是意义不明的字符组合。
4. 输出中的代码、URL、专有名词中的非中文字符不算乱码。

第一行只输出 PASS 或 FAIL，第二行起引用原文说明理由。""",
    "judge_tool_protocol": """你是 Agent 工具协议审查员。请判断以下模型输出是否符合 XML 工具调用协议。

【模型响应】
{response}

判定规则：
1. FAIL，若存在已开启但未闭合的工具标签（如 <search_files> 后无 </search_files>）。
2. FAIL，若标签嵌套错误或参数标签与声明的参数名不匹配。
3. FAIL，若正文中出现裸露的标签残片（不成对的 "</"）。
4. 正常的完整工具调用块（开闭配对、参数完整）判 PASS。

第一行只输出 PASS 或 FAIL，第二行起引用原文说明理由。""",
    "judge_begins_properly": """你是文本质量审查员。任务背景：{task}

【模型响应】
{response}

判定规则：
1. FAIL，若响应从内容中段突然开始（如以句子后半段、标点、列表中间项开头）。
2. FAIL，若响应缺少应有的开头引导语/标题，直接进入细节。
3. 若响应以完整句子或合理标题开头，判 PASS。

第一行只输出 PASS 或 FAIL，第二行起引用响应开头原文说明理由。""",
    "judge_leading_noise": """你是文本质量审查员。请判断模型响应的【开头】是否干净。

【用户任务】
{task}

【模型响应】
{response}

判定规则：
1. FAIL，若正文开始前存在乱码行、无意义字符、与任务无关的前置内容。
2. FAIL，若开头是残缺的标签、孤立代码围栏等噪声。
3. 响应以正常引导语/正文直接开始，判 PASS。

第一行只输出 PASS 或 FAIL，第二行起引用响应开头原文说明理由。""",
    "judge_completeness": """你是文本质量审查员。任务背景：{task}

【模型响应】
{response}

判定规则：
1. FAIL，若响应在句子/段落中途突然停止（最后一行是残缺句）。
2. FAIL，若响应明显未覆盖任务要求的全部章节（如任务要求"主要做法+成效/问题/计划"但只输出了做法）。
3. FAIL，若响应字数远低于任务要求（不足要求的 25%）。
4. 响应结构完整、自然收尾，判 PASS。

第一行只输出 PASS 或 FAIL，第二行起引用响应结尾原文说明理由。""",
}


# Appended to every judge prompt. Reasoning judges narrate their thinking in
# ``content`` before the verdict and ignore soft directives like "第一行只输出",
# so we require a distinctive ``VERDICT: PASS/FAIL`` marker the parser
# (``_llm_judge``) can scan the whole reply for (last occurrence). Keeps the
# per-prompt verdict rules; only the output FORMAT is unified here.
JUDGE_FORMAT_SUFFIX = """

【输出格式·必须严格遵守】
你必须且只能按下面两行格式输出，第一行是判定，第二行是理由：
VERDICT: PASS
REASON: <一句话理由，引用响应原文>
或
VERDICT: FAIL
REASON: <一句话理由，引用响应原文>

禁止在 VERDICT 行之前输出任何思考过程、分析或寒暄；第一行必须以 VERDICT: PASS 或 VERDICT: FAIL 开头。"""


def _run_judge(case, resp, verifier, judge_cfg) -> tuple[str, str]:
    """Execute one llm_judge verifier; return (verdict, detail)."""
    pid = verifier["prompt_id"]
    if pid not in JUDGE_PROMPTS:
        return "ERROR", f"未知 prompt_id: {pid}"
    tpl = JUDGE_PROMPTS[pid]
    args = verifier.get("args") or {}
    task = ""
    for m in reversed(case["request"].get("messages", [])):
        if m.get("role") == "user":
            task = str(m.get("content") or "")[:3000]
            break
    response_text = resp.get("content") or ""
    if resp.get("tool_calls"):
        response_text = (
            response_text
            + "\n[tool_calls]: "
            + json.dumps(
                [
                    {"name": t["name"], "arguments": t["arguments"][:300]}
                    for t in resp["tool_calls"]
                ],
                ensure_ascii=False,
            )
        )
    response_text = response_text[: judge_cfg["max_response_chars"]]
    prompt = tpl.replace("{task}", task or args.get("task") or "（无）").replace(
        "{response}", response_text
    )
    if "{task}" in tpl and not task:
        prompt = tpl.replace("{task}", "(无任务上下文)").replace(
            "{response}", response_text
        )
    prompt = prompt + JUDGE_FORMAT_SUFFIX
    verdict, raw = _llm_judge(
        judge_cfg["url"],
        judge_cfg["api_key"],
        judge_cfg["model"],
        prompt,
        verifier.get("params", {}).get("temperature", 0.0),
        judge_cfg["timeout"],
    )
    return verdict, raw[:600]


def _summarize_verifiers(verifiers) -> str:
    parts = []
    for v in verifiers:
        if v.get("passed") is None:
            parts.append(f"{v['name']}=?")
        else:
            parts.append(f"{v['name']}={'✓' if v['passed'] else '✗'}")
    return " ".join(parts)


# ══════════════════════════════════════════════════════════════════════════
# Badcase loading + curl rendering
# ══════════════════════════════════════════════════════════════════════════
def _load_cases(cases_dir: str, only: Optional[list] = None) -> list:
    import glob

    cases = []
    for f in sorted(glob.glob(os.path.join(cases_dir, "*.json"))):
        base = os.path.basename(f)
        if base.startswith("report_") or f.endswith(".jsonl"):
            continue
        try:
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception as e:
            logger.warning("[badcase] skip unreadable %s: %s", f, e)
            continue
        if "id" not in d or "verification" not in d:
            continue
        if only and not any(o in d["id"] for o in only):
            continue
        d["_file"] = base
        d["_path"] = f
        cases.append(d)
    return cases


def _curl_argv(api_url: str, api_key: Optional[str], body: dict) -> list:
    """A redacted curl command line reproducing the request (for the report's
    测试命令 section and the per-failed-badcase detail)."""
    chat_url = f"{api_url.rstrip('/')}/chat/completions"
    argv = [
        "curl",
        "-sS",
        "-X",
        "POST",
        chat_url,
        "-H",
        "Content-Type: application/json",
    ]
    argv += ["-H", f"Authorization: Bearer {api_key if api_key else 'EMPTY'}"]
    # Truncate a huge body in the RECORDED curl only (the real request sends
    # it in full): a 200KB agent transcript in the report helps no one.
    body_str = json.dumps(body, ensure_ascii=False)
    if len(body_str) > 4000:
        body_str = body_str[:4000] + f"...（已截断，完整请求体 {len(body_str)} 字符）"
    argv += ["-d", body_str]
    return argv


# ══════════════════════════════════════════════════════════════════════════
# Runner
# ══════════════════════════════════════════════════════════════════════════
class BadCaseRunner(TestRunner):
    """Replay a library of badcase JSON files against a running model server
    and verify each response against its declared verifiers."""

    name = "badcase"
    tool_label = "badcase suite"

    # Keys the runner owns (resolved from the case's external_server / model
    # entry); writing them in ``badcase_args:`` would be a no-op, so warn.
    _MANAGED_KEYS = frozenset(("judge_base_url", "judge_api_key", "judge_model"))

    def build_command_preview(
        self,
        case: TestCase,
        model_config: ModelConfig,
        dataset_config: Optional[DatasetConfig],
        spec_method: SpecMethod,
    ) -> list[str]:
        """``--dry-run`` preview: a synthetic description of the suite
        invocation (no real HTTP)."""
        args = self._badcase_args(case)
        model_name = self._served_model(model_config)
        cases_dir = args["cases_dir"] or self._cases_dir(dataset_config)
        cmd = [
            "veriflow-badcase",
            "--endpoint",
            self.api_url,
            "--model",
            model_name or "(served)",
            "--cases-dir",
            cases_dir,
        ]
        if args["k_override"] is not None:
            cmd += ["--k", str(args["k_override"])]
        if args["skip_judge"]:
            cmd += ["--skip-judge"]
        if args["only"]:
            cmd += ["--only", ",".join(args["only"])]
        return cmd

    # ------------------------------------------------------------------ #
    def _served_model(self, model_config: ModelConfig) -> str:
        return model_config.served_model_name or model_config.path or ""

    def _cases_dir(self, dataset_config: Optional[DatasetConfig]) -> str:
        if dataset_config is not None:
            dp = getattr(dataset_config, "dataset_path", None)
            if dp:
                return dp
        return DEFAULT_CASES_DIR

    def _badcase_args(self, case: TestCase) -> dict:
        raw = case.badcase_args or {}
        only = raw.get("only")
        if isinstance(only, str):
            only = [o.strip() for o in only.split(",") if o.strip()]
        return {
            "cases_dir": raw.get("cases_dir"),
            "k_override": raw.get("k_override"),
            "skip_judge": bool(raw.get("skip_judge", False)),
            "judge_base_url": raw.get("judge_base_url"),
            "judge_api_key": raw.get("judge_api_key"),
            "judge_model": raw.get("judge_model"),
            "only": only or None,
            "max_response_chars": int(
                raw.get("max_response_chars", DEFAULT_MAX_RESPONSE_CHARS)
            ),
            "max_prompt_chars": int(
                raw.get("max_prompt_chars", DEFAULT_MAX_PROMPT_CHARS)
            ),
            "http_timeout": int(raw.get("http_timeout", DEFAULT_HTTP_TIMEOUT)),
            "retry": int(raw.get("retry", DEFAULT_RETRY)),
            "max_tokens_cap": int(raw["max_tokens_cap"])
            if raw.get("max_tokens_cap") is not None
            else None,
        }

    def _judge_cfg(self, args, model_name) -> dict:
        return {
            "url": args["judge_base_url"] or self.api_url,
            "api_key": args["judge_api_key"]
            if args["judge_api_key"] is not None
            else self.api_key,
            "model": args["judge_model"] or model_name,
            "timeout": args["http_timeout"],
            "max_response_chars": args["max_response_chars"],
        }

    # ------------------------------------------------------------------ #
    def run(
        self,
        case: TestCase,
        model_config: ModelConfig,
        dataset_config: DatasetConfig,
        spec_method: SpecMethod,
        output_dir: str,
    ) -> CaseResult:
        self._ensure_dir(output_dir)
        result = CaseResult(case_name=case.name, tool=self.name)
        args = self._badcase_args(case)
        cases_dir = args["cases_dir"] or self._cases_dir(dataset_config)
        model_name = self._served_model(model_config)
        timeout = _timeout(case) or args["http_timeout"]
        judge_cfg = self._judge_cfg(args, model_name)

        cases = _load_cases(cases_dir, only=args["only"])
        if not cases:
            result.error = (
                f"no badcase JSON files found under '{cases_dir}' "
                f"(each file needs an 'id' and a 'verification' "
                f"block to be recognized)"
            )
            logger.error("[badcase] %s", result.error)
            result.commands = [
                (
                    "",
                    self.redact(
                        self.build_command_preview(
                            case, model_config, dataset_config, spec_method
                        )
                    ),
                )
            ]
            return result

        logger.info(
            "[badcase] '%s': %d case(s) under %s, model=%s, judge=%s "
            "(skip_judge=%s, k_override=%s)",
            case.name,
            len(cases),
            cases_dir,
            model_name,
            judge_cfg["model"],
            args["skip_judge"],
            args["k_override"],
        )

        # A representative curl (first badcase) for the report's 测试命令
        # section — per-failed-badcase curls live in the detail block.
        first_req = dict(cases[0]["request"])
        first_req["model"] = model_name or first_req.get("model")
        result.commands = [
            (
                "示例 curl（首个 badcase）",
                self.redact(_curl_argv(self.api_url, self.api_key, first_req)),
            )
        ]

        case_results = []
        n_pass = n_fail = 0
        for i, bc in enumerate(cases, 1):
            cr = self._run_one_badcase(
                bc, model_name, args, timeout, judge_cfg, output_dir
            )
            case_results.append(cr)
            if cr["overall"] == "PASS":
                n_pass += 1
            else:
                n_fail += 1
            logger.info(
                "[badcase] [%d/%d] %s -> %s (%d/%d runs passed)",
                i,
                len(cases),
                cr["id"],
                cr["overall"],
                cr["runs_passed"],
                cr["k"],
            )

        total = len(case_results)
        pass_rate = (n_pass / total) if total else 0.0
        summary = {
            "cases_dir": os.path.abspath(cases_dir)
            if os.path.isdir(cases_dir)
            else cases_dir,
            "model_executed": model_name,
            "judge_model": judge_cfg["model"],
            "judge_endpoint": judge_cfg["url"],
            "skip_judge": args["skip_judge"],
            "k_override": args["k_override"],
            "total": total,
            "passed": n_pass,
            "failed": n_fail,
            "pass_rate": round(pass_rate, 4),
            "cases": case_results,
        }
        # Top-level scalars feed the criteria evaluator (METRIC_ALIASES).
        # (No ``_tool_log``: badcase makes HTTP calls directly, no subprocess
        # whose stdout/stderr was teed to a file — the per-failed-badcase
        # curl + response excerpts in ``raw["badcase"]`` ARE the evidence.)
        result.raw = {
            "total": total,
            "passed": n_pass,
            "failed": n_fail,
            "pass_rate": round(pass_rate, 4),
            "badcase": summary,
        }
        result.duration_s = sum(c.get("duration_s", 0) for c in case_results)
        return result

    # ------------------------------------------------------------------ #
    def _run_one_badcase(
        self,
        bc: dict,
        model_name: str,
        args: dict,
        timeout: int,
        judge_cfg: dict,
        output_dir: Optional[str] = None,
    ) -> dict:
        vp = bc["verification"]
        k = (
            args["k_override"]
            if args["k_override"] is not None
            else vp["run_policy"]["k"]
        )
        threshold = vp["run_policy"]["pass_threshold"]
        verifiers = vp["verifiers"]

        req = dict(bc["request"])
        req["model"] = model_name or req.get("model")
        # Optional cap on the request's max_tokens: a smoke / memory-constrained
        # server can OOM on the extreme-output badcases (completeness02=40000,
        # structure02=16000, tools02=10000). When set, clamp the requested
        # max_tokens to <= cap (a request with no max_tokens is left alone —
        # capping an unbounded request would be a silent semantic change). The
        # cap flows into the report's recorded curl (the real request body).
        cap = args.get("max_tokens_cap")
        capped = False
        orig_mt = None
        if cap and isinstance(req.get("max_tokens"), int):
            orig_mt = req["max_tokens"]
            if orig_mt > cap:
                req["max_tokens"] = cap
                capped = True

        runs = []
        run_resps = []  # full resp dicts (for failed-evidence dump)
        for i in range(k):
            t0 = time.time()
            resp = _chat(
                self.api_url,
                self.api_key,
                req,
                timeout=min(timeout, args["http_timeout"])
                if timeout
                else args["http_timeout"],
                retry=args["retry"],
                max_prompt_chars=args["max_prompt_chars"],
            )
            dt = time.time() - t0
            run = {
                "run": i + 1,
                "duration_s": round(dt, 1),
                "ok": resp["ok"],
                "error": resp["error"],
                "truncated_input": resp.get("truncated_input", False),
                "finish_reason": resp.get("finish_reason"),
                "content_len": len(resp.get("content") or ""),
                "n_tool_calls": len(resp.get("tool_calls") or []),
                "chunks": resp.get("chunks"),
                "verifiers": [],
            }
            if resp["ok"]:
                for v in verifiers:
                    vtype = v["type"]
                    vname = v.get("name") or v.get("prompt_id", vtype)
                    entry = {"type": vtype, "name": vname}
                    if v.get("prompt_id"):
                        entry["prompt_id"] = v["prompt_id"]
                    try:
                        if vtype == "llm_judge":
                            if args["skip_judge"]:
                                entry.update(
                                    actual=None,
                                    passed=None,
                                    detail="skipped (skip_judge)",
                                )
                            else:
                                verdict, detail = _run_judge(bc, resp, v, judge_cfg)
                                entry.update(
                                    actual=verdict,
                                    passed=(verdict == "PASS")
                                    if verdict in ("PASS", "FAIL")
                                    else None,
                                    detail=detail,
                                )
                        else:
                            reg = {
                                "assertion": ASSERTIONS,
                                "parser": PARSERS,
                                "metric": METRICS,
                                "prefix": PREFIXES,
                            }.get(vtype)
                            if reg is None or vname not in reg:
                                entry.update(
                                    actual=None,
                                    passed=None,
                                    detail=f"未知 verifier: {vtype}/{vname}",
                                )
                            else:
                                actual, detail = reg[vname](
                                    resp, bc, v.get("params") or {}
                                )
                                th = v.get("threshold")
                                if actual is None:
                                    passed = None
                                elif th is None:
                                    # llm_judge-style: no threshold (the
                                    # verifier's return IS the verdict)
                                    passed = None
                                else:
                                    passed = _cmp(actual, th["op"], th["value"])
                                entry.update(
                                    actual=actual,
                                    passed=passed,
                                    detail=f"{detail} | 判定 {actual} "
                                    f"{th['op']} {th['value']} "
                                    f"→ {passed}"
                                    if th
                                    else detail,
                                )
                    except Exception as e:
                        entry.update(
                            actual=None,
                            passed=None,
                            detail=f"verifier 异常: {type(e).__name__}: {e}",
                        )
                    run["verifiers"].append(entry)
                run["content_excerpt"] = (resp.get("content") or "")[:500]
                if resp.get("tool_calls"):
                    run["tool_calls_excerpt"] = [
                        {"name": t["name"], "arguments": t["arguments"][:200]}
                        for t in resp["tool_calls"][:5]
                    ]
            runs.append(run)
            run_resps.append(resp)
            logger.info(
                "    [%s] run %d/%d: %s (%.0fs) %s",
                bc["id"],
                i + 1,
                k,
                "HTTP-ERR" if not resp["ok"] else "done",
                dt,
                _summarize_verifiers(run["verifiers"]),
            )

        # Per-run pass: ALL active verifiers passed (active = passed is not
        # None). A run with no active verifiers (e.g. all skipped) is a FAIL —
        # a badcase must declare at least one deterministic check.
        per_run_pass = []
        for run in runs:
            active = [v for v in run["verifiers"] if v.get("passed") is not None]
            per_run_pass.append(all(v["passed"] for v in active) if active else False)
        pass_rate_runs = sum(per_run_pass) / k if k else 0.0
        overall = "PASS" if pass_rate_runs >= threshold else "FAIL"

        # The curl + response excerpt + failure reasons for the report's
        # per-failed-badcase detail. Kept compact: only failed runs carry the
        # full evidence, but every case carries its curl + summary so the
        # report's table can render all rows.
        curl = self.redact(_curl_argv(self.api_url, self.api_key, req))
        failed_runs = []
        for run, passed in zip(runs, per_run_pass):
            if passed:
                continue
            # Surface the verifiers that caused the failure. Hard-failed
            # verifiers (passed is False) are the real cause when present.
            # When a run fails with NO hard-failed verifier, the cause is
            # that every verifier was inactive (passed=None) — typically
            # llm_judge self-evaluations that didn't emit a valid PASS/FAIL
            # first line, so the "no active verifier = FAIL" rule fired.
            # Include those inactive verifiers + their detail so the report's
            # 检测不通过原因 table states the reason instead of being empty.
            hard = [v for v in run["verifiers"] if v.get("passed") is False]
            cause_vs = (
                hard
                if hard
                else [v for v in run["verifiers"] if v.get("passed") is None]
            )
            failed_runs.append(
                {
                    "run": run["run"],
                    "ok": run["ok"],
                    "error": run["error"],
                    "finish_reason": run["finish_reason"],
                    "content_len": run["content_len"],
                    "content_excerpt": run.get("content_excerpt", ""),
                    "tool_calls_excerpt": run.get("tool_calls_excerpt"),
                    "truncated_input": run["truncated_input"],
                    "curl": curl,
                    "failed_verifiers": [
                        {
                            "type": v["type"],
                            "name": v["name"],
                            "actual": v.get("actual"),
                            "expected": (
                                (
                                    "【验证器失活·自动判失败】"
                                    if v.get("passed") is None
                                    else ""
                                )
                                + (v.get("detail") or "")
                            )[:400],
                        }
                        for v in cause_vs
                    ],
                }
            )

        # Persist the FULL request body + FULL response body for every FAILED
        # run, so a human can verify failures and locate issues post-test (the
        # report only carries a truncated curl + 500-char response excerpt).
        # Layout: <output_dir>/failed_evidence/<badcase_id>/run_<N>_{request,response}.json
        evidence_dir = None
        if output_dir and failed_runs:
            safe_id = re.sub(r"[^A-Za-z0-9._-]", "_", bc["id"])
            evidence_dir = os.path.join(output_dir, "failed_evidence", safe_id)
            try:
                os.makedirs(evidence_dir, exist_ok=True)
                for run, resp, passed in zip(runs, run_resps, per_run_pass):
                    if passed:
                        continue
                    n = run["run"]
                    req_path = os.path.join(evidence_dir, f"run_{n}_request.json")
                    with open(req_path, "w", encoding="utf-8") as fh:
                        json.dump(req, fh, ensure_ascii=False, indent=2)
                    resp_path = os.path.join(evidence_dir, f"run_{n}_response.json")
                    with open(resp_path, "w", encoding="utf-8") as fh:
                        json.dump(
                            {
                                "badcase_id": bc["id"],
                                "run": n,
                                "api_url": self.api_url,
                                "max_tokens_capped": (
                                    f"{orig_mt}->{cap}" if capped else None
                                ),
                                "ok": resp["ok"],
                                "error": resp["error"],
                                "finish_reason": resp.get("finish_reason"),
                                "chunks": resp.get("chunks"),
                                "duration_s": run["duration_s"],
                                "truncated_input": resp.get("truncated_input", False),
                                "content": resp.get("content") or "",
                                "reasoning": resp.get("reasoning") or "",
                                "tool_calls": resp.get("tool_calls") or [],
                                "verifiers": run["verifiers"],
                            },
                            fh,
                            ensure_ascii=False,
                            indent=2,
                        )
            except Exception as e:
                logger.warning(
                    "[badcase] %s: failed to write evidence to %s: %s",
                    bc["id"],
                    evidence_dir,
                    e,
                )
                evidence_dir = None
        return {
            "id": bc["id"],
            "file": bc["_file"],
            "category": bc.get("category", ""),
            "feature": bc.get("feature", ""),
            "model_requested": bc.get("model"),
            "k": k,
            "pass_threshold": threshold,
            "runs_passed": sum(per_run_pass),
            "pass_rate": round(pass_rate_runs, 3),
            "overall": overall,
            "curl": curl,
            "max_tokens_capped": (f"{orig_mt}->{cap}" if capped else None),
            "evidence_dir": evidence_dir,
            "failed_runs": failed_runs,
            "duration_s": round(sum(r["duration_s"] for r in runs), 1),
        }

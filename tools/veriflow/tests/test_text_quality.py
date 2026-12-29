"""Unit tests for :mod:`veriflow.text_quality` and the evalscope scan hook.

Covers the three detectors (乱码 / 重复 / 火星文) on positive and negative
inputs, the collector aggregation + the Chinese summary formatter, the
input-text extractor, and the end-to-end ``EvalScopeRunner.analyze_text_quality``
over a synthetic ``reviews/`` jsonl tree.
"""
from __future__ import annotations

import json

from veriflow.config import ModelConfig, NodeConfig, SpecMethod
from veriflow.runners.evalscope import (EvalScopeRunner, extract_input_text,
                                        extract_sample_texts,
                                        find_review_files)
from veriflow.text_quality import (GARBLED, REPETITION, SPECIAL, WEIRD,
                                   TextQualityCollector, detect_text,
                                   format_summary_zh)

LOCAL = NodeConfig(name="local")
BASE_SPEC = SpecMethod(name="baseline", method="none")


def cats(text):
    return {f.category for f in detect_text(text)}


# --------------------------------------------------------------------------- #
# detectors
# --------------------------------------------------------------------------- #
def test_clean_text_no_findings():
    assert detect_text("今天天气很好，我们一起去公园散步吧。") == []
    assert detect_text("The answer is 42.") == []
    assert detect_text("") == []
    assert detect_text(None) == []  # type: ignore[arg-type]


def test_garbled_replacement_char():
    assert GARBLED in cats("模型输出出现乱码：答�案是 2")


def test_garbled_control_char():
    assert GARBLED in cats("hello\x07world\x00 end")


def test_garbled_mojibake_markers():
    assert GARBLED in cats("这是锟斤拷锟斤拷的错误")
    assert GARBLED in cats("cafÃ© au lait Ã©tÃ©")


def test_weird_private_use_and_rare_blocks():
    assert WEIRD in cats("\ue000\ue001\ue002\ue003\ue004\ue005")
    # CJK Extension B: 5 rare codepoints trip the bulk threshold
    assert WEIRD in cats("\U00020000\U00020001\U00020002\U00020003\U00020004")


def test_weird_few_rare_chars_flagged():
    # medium-sensitivity: 2 rare-block codepoints (was >=5) now count
    assert WEIRD in cats("\ue000\ue001 正常文本补充")


def test_weird_variation_selectors_still_conservative():
    # emoji VS16 sequences must NOT be flagged by the lowered rare-block rule
    assert WEIRD not in cats("答案 ❤️ 👍 很好")


def test_special_placeholder_and_control_tokens():
    assert SPECIAL in cats("输出泄漏了 <unk> 和 [MASK] 占位符")
    assert SPECIAL in cats("<think>让我想想</think>")
    assert SPECIAL in cats("<|im_start|>assistant<|im_end|>")
    assert SPECIAL in cats("<｜begin▁of▁sentence｜>残留")


def test_special_not_flagged_on_code_or_html():
    # ordinary HTML/XML-ish tags and {placeholders} are NOT protocol tokens
    assert SPECIAL not in cats("<div class='x'>hello</div><br/>")
    assert SPECIAL not in cats("use {name} and <value> in the template")


def test_special_boundary_markers():
    assert SPECIAL in cats("<|endofprompt|>")
    assert SPECIAL in cats("答案<sep>下一段")
    assert SPECIAL in cats("<cls>")
    assert SPECIAL in cats("<|begin_of_text|>...<|end_of_text|>")


def test_weird_combining_zalgo():
    assert WEIRD in cats("a" + "\u0301" * 12)


def test_repetition_char_run():
    assert REPETITION in cats("答案" + "。" * 60)


def test_repetition_char_run_sensitive():
    # medium-sensitivity: a 12-char run is now enough (was 20)
    assert REPETITION in cats("答案结果" + "。" * 12)


def test_repetition_periodic_loop():
    f = [x for x in detect_text("是的是的" * 30) if x.category == REPETITION]
    assert f, "periodic loop not detected"
    assert "周期" in f[0].detail


def test_repetition_long_block_echo():
    # a >PERIOD_MAX-char unit replayed: outside the short-period check,
    # caught by the tail-block detector (what a forced-echo loop looks like)
    unit = ("甲公司实行全面预算管理，子公司预算需经母公司批准后执行；"
            "此外还需关注编制流程与审批权限。"
            "预算编制应遵循自上而下与自下而上相结合的原则，明确各部门职责分工。")
    assert len(unit) > 64
    f = [x for x in detect_text(unit * 3) if x.category == REPETITION]
    assert f and "块复读" in f[0].detail


def test_repetition_identical_lines():
    text = "\n".join(["重复的一行内容"] * 8)
    assert REPETITION in cats(text)


def test_repetition_not_flagged_on_normal_paragraph():
    text = ("这是一段普通的、内容足够长的中文字符串，用来确认重复检测"
            "不会在正常文本上误报。它含有多种不同的汉字与标点。")
    assert REPETITION not in cats(text)


# --------------------------------------------------------------------------- #
# collector + formatter
# --------------------------------------------------------------------------- #
def test_collector_aggregation_and_clean():
    c = TextQualityCollector()
    c.note_sample()
    c.add("output", "正常输出")
    c.note_sample()
    c.add("output", "坏" + "\ufffd" + "乱码", index=1)
    c.add("input", "正常输入")
    s = c.summary()
    assert s["samples_checked"] == 2
    assert s["clean"] is False
    assert s["flagged_samples"] == 1
    assert s["sources"]["output"]["flagged"] == 1
    assert s["sources"]["output"]["categories"][GARBLED] == 1
    assert s["sources"]["input"]["flagged"] == 0
    assert s["examples"] and s["examples"][0]["source"] == "output"


def test_format_summary_zh():
    c = TextQualityCollector()
    c.note_sample()
    c.add("output", "正常")
    assert "正常" in format_summary_zh(c.summary())
    c.add("output", "是的是的" * 30)
    zh = format_summary_zh(c.summary())
    assert "输出" in zh and "重复" in zh
    assert format_summary_zh(None) == "-"


# --------------------------------------------------------------------------- #
# input extraction + file discovery
# --------------------------------------------------------------------------- #
def test_extract_input_text_prefers_origin_prompt():
    entry = {"origin_prompt": {"data": ["真正的提示"]},
             "raw_input": {"question": "旧字段"}}
    assert extract_input_text(entry) == "真正的提示"
    entry2 = {"raw_input": {"question": "题目", "answer": "3"}}
    assert "题目" in extract_input_text(entry2)
    assert extract_input_text({}) == ""


def test_extract_sample_texts_messages_schema():
    """The collections-evaluator review schema: messages + structured
    assistant parts + sample_score — the shape evalscope 0.14 actually
    writes (the earlier choices/raw_input assumption was wrong)."""
    entry = {
        "index": 3,
        "target": ["A"],
        "messages": [
            {"role": "system", "content": "你是助手"},
            {"role": "user", "content": "问题：1+1=?"},
            {"role": "assistant", "content": [
                {"type": "reasoning", "reasoning": "让我想想"},
                {"type": "text", "text": "答案：2"},
            ]},
        ],
        "sample_score": {"score": {"prediction": "答案：2",
                                   "extracted_prediction": "2"}},
    }
    inputs, outputs, reasonings = extract_sample_texts(entry)
    assert inputs == ["你是助手", "问题：1+1=?"]
    assert outputs == ["答案：2"]
    assert reasonings == ["让我想想"]
    assert extract_input_text(entry) == "你是助手\n问题：1+1=?"


def test_extract_sample_texts_prediction_fallback():
    entry = {"index": 1,
             "messages": [{"role": "user", "content": "hi"},
                          {"role": "assistant", "content": ""}],
             "sample_score": {"score": {"prediction": "hello"}}}
    _ins, outputs, _rs = extract_sample_texts(entry)
    assert outputs == ["hello"]


def test_find_review_files_prefers_reviews(tmp_path):
    (tmp_path / "reviews" / "m").mkdir(parents=True)
    (tmp_path / "reviews" / "m" / "gsm8k_main.jsonl").write_text("{}")
    (tmp_path / "predictions" / "m").mkdir(parents=True)
    (tmp_path / "predictions" / "m" / "gsm8k_main.jsonl").write_text("{}")
    files, kind = find_review_files(str(tmp_path))
    assert kind == "reviews"
    assert files[0].endswith("gsm8k_main.jsonl")

    empty = tmp_path / "empty"
    empty.mkdir()
    assert find_review_files(str(empty)) == ([], None)


# --------------------------------------------------------------------------- #
# runner integration
# --------------------------------------------------------------------------- #
def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _runner():
    return EvalScopeRunner(LOCAL, "http://127.0.0.1:8000", 8000)


def test_analyze_text_quality_end_to_end(tmp_path):
    rows = [
        {"index": 0, "raw_input": {"question": "1+1=?"},
         "choices": [{"index": 0,
                      "message": {"role": "assistant", "content": "答案是 2"},
                      "finish_reason": "stop"}]},
        {"index": 1, "raw_input": {"question": "讲个笑话"},
         "choices": [{"index": 1,
                      "message": {"role": "assistant", "content": "是的是的" * 40,
                                  "reasoning_content": "正常思考" + "\ufffd"},
                      "finish_reason": "stop"}]},
    ]
    _write_jsonl(tmp_path / "reviews" / "smn" / "gsm8k_main.jsonl", rows)

    summary = _runner().analyze_text_quality(str(tmp_path))
    assert summary is not None
    assert summary["samples_checked"] == 2
    assert summary["source_dir"] == "reviews"
    assert summary["clean"] is False
    # only the model OUTPUT is scanned (inputs / reasoning are ignored)
    assert set(summary["sources"]) == {"output"}
    assert summary["sources"]["output"]["categories"].get(REPETITION) == 1
    assert summary["examples"]


def test_analyze_text_quality_no_files(tmp_path):
    assert _runner().analyze_text_quality(str(tmp_path)) is None

"""Unit tests for the ``--download-dataset`` task enumeration (cli).

``_collect_download_tasks`` maps a project's test cases to raw-store
download tasks. It must cover not only evalscope accuracy tasks and
evalscope_perf corpora but also **prefix_repeat** corpus sources: those
flow through the same ``resolve_perf_corpus`` channel, which
auto-downloads a missing ``datasets/<task>/`` dir at run time — without
the enumeration, ``--download-dataset all`` would leave the prefix
corpus unfetched, and a subsequent run would hit the network (or fail
cleanly on an air-gapped machine).
"""
from __future__ import annotations

from veriflow.cli import _collect_download_tasks


# --------------------------------------------------------------------------- #
# 1) a prefix_repeat case's raw-store corpus source is enumerated
# --------------------------------------------------------------------------- #
def test_prefix_repeat_corpus_is_enumerated(load_yaml):
    cfg = load_yaml("""
        name: dl
        models:
          m: {path: /models/m}
        datasets:
          ceval: {}
          gsm8k_prefix:
            dataset_path: datasets/gsm8k
            dataset_subset: main
            dataset_split: test
          gsm8k_perf:
            dataset_path: datasets/gsm8k
            dataset_subset: main
            dataset_split: test
            evalscope_perf_dataset: openqa
        test_cases:
          - name: acc-ceval
            model: m
            test_tool: evalscope
            dataset: ceval
            criteria: [{metric: ceval.score, op: ">=", value: 0.0}]
          - name: perf-gsm8k
            model: m
            test_tool: evalscope_perf
            dataset: gsm8k_perf
            criteria: [{metric: output_throughput, op: ">", value: 0}]
          - name: prefix-rr
            model: m
            test_tool: prefix_repeat
            dataset: gsm8k_prefix
            criteria: [{metric: prefix_cache_hit_rate, op: ">=", value: 0.5}]
        """)
    tasks, by_name = _collect_download_tasks(cfg.projects)
    assert "ceval" in tasks
    assert "gsm8k" in tasks             # the shared raw-store corpus source
    assert tasks["gsm8k"] is None       # no modelscope_dataset_id -> registry default
    assert by_name["ceval"] == "ceval"
    assert by_name["gsm8k_perf"] == "gsm8k"
    assert by_name["gsm8k_prefix"] == "gsm8k"


# --------------------------------------------------------------------------- #
# 2) plain corpus FILES (jsonl/txt) are nothing to prefetch — skipped
# --------------------------------------------------------------------------- #
def test_plain_corpus_files_are_not_enumerated(load_yaml):
    cfg = load_yaml("""
        name: dl
        models:
          m: {path: /models/m}
        datasets:
          plain:
            dataset_path: corpus.jsonl
          tracked:
            dataset_path: datasets/spec_bench/question.jsonl
        test_cases:
          - name: p1
            model: m
            test_tool: prefix_repeat
            dataset: plain
            criteria: [{metric: prefix_cache_hit_rate, op: ">=", value: 0.5}]
          - name: p2
            model: m
            test_tool: prefix_repeat
            dataset: tracked
            criteria: [{metric: prefix_cache_hit_rate, op: ">=", value: 0.5}]
        """)
    tasks, by_name = _collect_download_tasks(cfg.projects)
    assert tasks == {}
    assert by_name == {}


# --------------------------------------------------------------------------- #
# 3) an evalscope case's explicit repo id for a shared task survives the
#    prefix_repeat branch (setdefault), regardless of case order
# --------------------------------------------------------------------------- #
def test_shared_task_keeps_accuracy_repo_id(load_yaml):
    # accuracy case first: its explicit repo id must survive the prefix
    # case's setdefault
    tasks, by_name = _collect_download_tasks(load_yaml("""
        name: dl
        models:
          m: {path: /models/m}
        datasets:
          gsm8k:
            modelscope_dataset_id: AI-ModelScope/gsm8k-custom
          gsm8k_prefix:
            dataset_path: datasets/gsm8k
        test_cases:
          - name: acc-gsm8k
            model: m
            test_tool: evalscope
            dataset: gsm8k
            criteria: [{metric: gsm8k.score, op: ">=", value: 0.0}]
          - name: prefix-rr
            model: m
            test_tool: prefix_repeat
            dataset: gsm8k_prefix
            criteria: [{metric: prefix_cache_hit_rate, op: ">=", value: 0.5}]
        """).projects)
    assert tasks["gsm8k"] == "AI-ModelScope/gsm8k-custom"
    assert by_name["gsm8k_prefix"] == "gsm8k"

    # prefix case first: holds None until the accuracy case's explicit id
    # overwrites it — either order, the explicit id wins
    tasks, by_name = _collect_download_tasks(load_yaml("""
        name: dl
        models:
          m: {path: /models/m}
        datasets:
          gsm8k:
            modelscope_dataset_id: AI-ModelScope/gsm8k-custom
          gsm8k_prefix:
            dataset_path: datasets/gsm8k
        test_cases:
          - name: prefix-rr
            model: m
            test_tool: prefix_repeat
            dataset: gsm8k_prefix
            criteria: [{metric: prefix_cache_hit_rate, op: ">=", value: 0.5}]
          - name: acc-gsm8k
            model: m
            test_tool: evalscope
            dataset: gsm8k
            criteria: [{metric: gsm8k.score, op: ">=", value: 0.0}]
        """).projects)
    assert tasks["gsm8k"] == "AI-ModelScope/gsm8k-custom"

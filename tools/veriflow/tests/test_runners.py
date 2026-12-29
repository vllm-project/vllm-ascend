"""Unit tests for the test-tool runners' command building.

Covers ``VLLMBenchRunner.build_command`` (model/dataset resolution,
explicit-args + ``limit`` fallback dedup, remote hosts, spec_bench
extras), ``LMEvalRunner.build_command`` (default vs verbatim model_args,
``{base_url}`` substitution, fewshot/limit), ``EvalScopePerfRunner
.build_command`` (plugin, number/parallel from the args blocks emitted
once, tokenizer, passthrough), and ``TestRunner._run_tool`` (log teeing,
return codes, timeouts).
"""
from __future__ import annotations

import os

from veriflow.config import (DatasetConfig, ModelConfig, NodeConfig,
                             SpecMethod, TestCase as VFTestCase)
from veriflow.runners.base import (CaseResult, ToolRun, _read_tail,
                                   append_flags,
                                   TestRunner as VFTestRunner)
from veriflow.runners.lm_eval import LMEvalRunner
from veriflow.runners.vllm_bench import VLLMBenchRunner
from veriflow.runners.evalscope import EvalScopeRunner
from veriflow.runners.evalscope_perf import EvalScopePerfRunner

LOCAL = NodeConfig(name="local")
REMOTE = NodeConfig(name="n1", host="192.168.1.5")
BASE_SPEC = SpecMethod(name="baseline", method="none")
MODEL = ModelConfig(name="m", path="/models/m")
OUT = "/tmp/vf-out"


def _case(**kw) -> VFTestCase:
    defaults = dict(name="c", model="m", test_tool="vllm_bench")
    defaults.update(kw)
    return VFTestCase(**defaults)


def _bench(node=LOCAL, port=8000) -> VLLMBenchRunner:
    return VLLMBenchRunner(node, f"http://127.0.0.1:{port}", port)


def flag_value(cmd: list[str], flag: str):
    """Value following ``flag`` in a command list, or None."""
    return cmd[cmd.index(flag) + 1] if flag in cmd else None


# --------------------------------------------------------------------------- #
# VLLMBenchRunner.build_command
# --------------------------------------------------------------------------- #
def test_bench_basic_local():
    cmd = _bench().build_command(_case(), MODEL,
                                 DatasetConfig(name="ds"), BASE_SPEC, OUT)
    assert cmd[:7] == ["vllm", "bench", "serve", "--model", "/models/m",
                       "--dataset-name", "spec_bench"]
    # no mapped concurrency anymore: without an explicit max_concurrency
    # arg the flag is absent (vllm bench's own default applies)
    assert "--max-concurrency" not in cmd
    assert "--max_concurrency" not in cmd
    assert flag_value(cmd, "--port") == "8000"
    assert "--host" not in cmd                       # local server
    assert flag_value(cmd, "--result-filename") == "vllm_bench_result.json"
    assert flag_value(cmd, "--result-dir") == OUT
    assert "--trust-remote-code" in cmd              # model default True


def test_bench_served_model_name_preferred():
    m = ModelConfig(name="m", path="/models/m", served_model_name="smn")
    cmd = _bench().build_command(_case(), m, DatasetConfig(name="ds"),
                                 BASE_SPEC, OUT)
    assert flag_value(cmd, "--model") == "smn"


def test_bench_no_model_when_unknown():
    m = ModelConfig(name="m", path="", served_model_name="",
                    trust_remote_code=False)
    cmd = _bench().build_command(_case(), m, DatasetConfig(name="ds"),
                                 BASE_SPEC, OUT)
    assert "--model" not in cmd
    assert "--trust-remote-code" not in cmd


def test_bench_dataset_name_default_and_override():
    ds = DatasetConfig(name="myds")             # no dataset_name
    cmd = _bench().build_command(_case(), MODEL, ds, BASE_SPEC, OUT)
    assert flag_value(cmd, "--dataset-name") == "spec_bench"
    ds2 = DatasetConfig(name="myds", dataset_name="random")
    cmd = _bench().build_command(_case(), MODEL, ds2, BASE_SPEC, OUT)
    assert flag_value(cmd, "--dataset-name") == "random"


def test_bench_explicit_args_and_limit_dedup():
    """An explicit num_prompts in vllm_bench_args suppresses the `limit`
    fallback (the CLI --limit landing spot) — no duplicate flag;
    max_concurrency is pure block content, dash spelling included."""
    case = _case(vllm_bench_args={"max_concurrency": 2, "num-prompts": 8},
                 limit=99)
    cmd = _bench().build_command(case, MODEL, DatasetConfig(name="ds"),
                                 BASE_SPEC, OUT)
    assert cmd.count("--num-prompts") + cmd.count("--num_prompts") == 1
    assert cmd.count("--max-concurrency") + cmd.count("--max_concurrency") == 1
    assert flag_value(cmd, "--max_concurrency") == "2"
    assert flag_value(cmd, "--num-prompts") == "8"


def test_bench_request_rate_arg_passthrough():
    """A fixed open-loop rate is a bench arg like any other — passed
    verbatim, and nothing else adds a concurrency cap; an explicit
    max_concurrency still passes (the user asked for it)."""
    case = _case(vllm_bench_args={"request_rate": 5})
    cmd = _bench().build_command(case, MODEL, DatasetConfig(name="ds"),
                                 BASE_SPEC, OUT)
    assert flag_value(cmd, "--request_rate") == "5"
    assert "--max-concurrency" not in cmd
    assert "--max_concurrency" not in cmd

    case2 = _case(vllm_bench_args={"request_rate": 5, "max_concurrency": 3})
    cmd2 = _bench().build_command(case2, MODEL, DatasetConfig(name="ds"),
                                  BASE_SPEC, OUT)
    assert flag_value(cmd2, "--max_concurrency") == "3"


def test_bench_num_prompts_sources():
    """--num-prompts sources: an explicit bench arg (either spelling,
    emitted verbatim) > the case's `limit` (the CLI --limit fallback) >
    omitted."""

    def np(**kw):
        case = _case(**kw)
        cmd = _bench().build_command(case, MODEL, DatasetConfig(name="ds"),
                                     BASE_SPEC, OUT)
        # last occurrence wins across both spellings (argparse semantics)
        vals = [cmd[i + 1] for i, t in enumerate(cmd)
                if t in ("--num-prompts", "--num_prompts")]
        return vals[-1] if vals else None

    assert np(vllm_bench_args={"num_prompts": 16}) == "16"  # explicit arg
    assert np(vllm_bench_args={"num-prompts": 16}) == "16"  # either spelling
    assert np(limit=8) == "8"              # CLI --limit fallback
    assert np() is None                    # nothing set -> flag omitted


def test_bench_remote_node_gets_host_flag():
    cmd = _bench(REMOTE).build_command(_case(), MODEL, DatasetConfig(name="ds"),
                                       BASE_SPEC, OUT)
    assert flag_value(cmd, "--host") == "192.168.1.5"


def test_bench_save_false_omits_result_flags():
    cmd = _bench().build_command(_case(), MODEL, DatasetConfig(name="ds"),
                                 BASE_SPEC, OUT, save=False)
    assert "--save-result" not in cmd
    assert "--result-dir" not in cmd


def test_bench_spec_bench_extras():
    ds = DatasetConfig(name="sb", dataset_name="spec_bench",
                       dataset_category="math", spec_bench_output_len=256)
    cmd = _bench().build_command(_case(), MODEL, ds, BASE_SPEC, OUT)
    assert flag_value(cmd, "--spec-bench-category") == "math"
    assert flag_value(cmd, "--spec-bench-output-len") == "256"
    # non-spec_bench datasets never get them
    cmd2 = _bench().build_command(_case(), MODEL,
                                  DatasetConfig(name="ds",
                                                dataset_name="random"),
                                  BASE_SPEC, OUT)
    assert "--spec-bench-category" not in cmd2


def test_bench_relative_dataset_path_absolutized():
    ds = DatasetConfig(name="ds", dataset_path="data/q.jsonl")
    cmd = _bench().build_command(_case(), MODEL, ds, BASE_SPEC, OUT)
    assert os.path.isabs(flag_value(cmd, "--dataset-path"))
    assert flag_value(cmd, "--dataset-path").endswith("data/q.jsonl")


def test_bench_arg_value_forms():
    case = _case(vllm_bench_args={"ignore_eos": True, "seed": None,
                                  "percentile_metrics": "ttft,tpot"})
    cmd = _bench().build_command(case, MODEL, DatasetConfig(name="ds"),
                                 BASE_SPEC, OUT)
    assert "--ignore_eos" in cmd                # True -> bare flag
    assert "--seed" not in cmd                  # None -> skipped
    assert flag_value(cmd, "--percentile_metrics") == "ttft,tpot"


def test_append_flags_value_forms():
    cmd = []
    append_flags(cmd, {"on": True, "off": False, "nul": None, "num": 5,
                       "--raw": "x", "max_tokens": 3},
                 skip={"num"})
    # True -> bare flag; False/None -> skipped; skipped keys left out;
    # underscores -> dashes by default; --prefixed keys pass through.
    assert cmd == ["--on", "--raw", "x", "--max-tokens", "3"]


# --------------------------------------------------------------------------- #
# LMEvalRunner.build_command
# --------------------------------------------------------------------------- #
def test_lm_eval_default_model_args():
    runner = LMEvalRunner(LOCAL, "http://127.0.0.1:8000", 8000)
    ds = DatasetConfig(name="gsm8k", lm_eval_task="gsm8k", num_fewshot=5)
    cmd = runner.build_command(_case(test_tool="lm_eval"), MODEL, ds,
                               BASE_SPEC, "/tmp/lmout")
    assert cmd[:4] == ["lm_eval", "run", "--model", "local-completions"]
    margs = flag_value(cmd, "--model_args")
    assert "model=/models/m" in margs
    assert "base_url=http://127.0.0.1:8000/v1/completions" in margs
    # concurrency is NOT part of the default model_args — it is a
    # num_concurrent= entry in the dataset's verbatim lm_eval_model_args
    assert "num_concurrent" not in margs
    assert "tokenizer=/models/m" in margs
    assert flag_value(cmd, "--tasks") == "gsm8k"
    assert flag_value(cmd, "--num_fewshot") == "5"
    assert "--log_samples" in cmd


def test_lm_eval_verbatim_model_args_with_base_url_placeholder():
    runner = LMEvalRunner(LOCAL, "http://127.0.0.1:8000", 8000)
    ds = DatasetConfig(
        name="gsm8k", lm_eval_task="gsm8k",
        lm_eval_model_args=("model=Qwen/Qwen3-0.6B,base_url={base_url},"
                            "tokenized_requests=False"))
    cmd = runner.build_command(_case(test_tool="lm_eval"), MODEL, ds,
                               BASE_SPEC, "/tmp/lmout")
    margs = flag_value(cmd, "--model_args")
    assert margs == ("model=Qwen/Qwen3-0.6B,"
                     "base_url=http://127.0.0.1:8000/v1/completions,"
                     "tokenized_requests=False")


def test_lm_eval_limit_and_gen_kwargs():
    runner = LMEvalRunner(LOCAL, "http://127.0.0.1:8000", 8000)
    ds = DatasetConfig(name="t", lm_eval_task="t", limit=20,
                       gen_kwargs="temperature=0")
    # case limit wins over the dataset limit
    cmd = runner.build_command(_case(test_tool="lm_eval", limit=8), MODEL,
                               ds, BASE_SPEC, "/tmp/lmout")
    assert flag_value(cmd, "--limit") == "8"
    assert flag_value(cmd, "--gen_kwargs") == "temperature=0"
    # no case limit -> dataset limit
    cmd2 = runner.build_command(_case(test_tool="lm_eval"), MODEL, ds,
                                BASE_SPEC, "/tmp/lmout")
    assert flag_value(cmd2, "--limit") == "20"
    # neither -> no flag
    ds2 = DatasetConfig(name="t", lm_eval_task="t")
    cmd3 = runner.build_command(_case(test_tool="lm_eval"), MODEL, ds2,
                                BASE_SPEC, "/tmp/lmout")
    assert "--limit" not in cmd3


def test_lm_eval_remote_url_and_no_log_samples():
    runner = LMEvalRunner(REMOTE, "http://192.168.1.5:8000", 8000)
    ds = DatasetConfig(name="t", lm_eval_task="t")
    cmd = runner.build_command(_case(test_tool="lm_eval"), MODEL, ds,
                               BASE_SPEC, "/tmp/lmout", log_samples=False)
    assert "base_url=http://192.168.1.5:8000/v1/completions" in \
        flag_value(cmd, "--model_args")
    assert "--log_samples" not in cmd


# --------------------------------------------------------------------------- #
# EvalScopePerfRunner.build_command
# --------------------------------------------------------------------------- #
def test_perf_basic_defaults():
    runner = EvalScopePerfRunner(LOCAL, "http://127.0.0.1:8000", 8000)
    cmd = runner.build_command(_case(test_tool="evalscope_perf"), MODEL,
                               DatasetConfig(name="d"), BASE_SPEC,
                               "/tmp/pout", derive=False)
    assert cmd[:12] == ["evalscope", "perf", "--model", "/models/m",
                        "--api", "openai",
                        "--url", "http://127.0.0.1:8000/v1",
                        "--api-key", "EMPTY",
                        "--dataset", "openqa"]
    assert flag_value(cmd, "--number") == "8"      # default num_prompts
    assert flag_value(cmd, "--parallel") == "1"    # default concurrency
    assert flag_value(cmd, "--tokenizer-path") == "/models/m"
    assert "--no-timestamp" in cmd


def test_perf_load_knob_blocks_and_single_emission():
    """number/parallel live in the evalscope_perf_args blocks (case level
    wins over dataset level) and are emitted EXACTLY ONCE — the head flag
    carries the merged value, the generic tail skips them (the old
    two-tail path emitted a duplicate flag when both levels set a key)."""
    runner = EvalScopePerfRunner(LOCAL, "http://127.0.0.1:8000", 8000)
    ds = DatasetConfig(name="d", evalscope_perf_args={"number": 5})
    case = _case(test_tool="evalscope_perf",
                 evalscope_perf_args={"number": 4, "parallel": 2})
    cmd = runner.build_command(case, MODEL, ds, BASE_SPEC, "/tmp/pout",
                               derive=False)
    assert cmd.count("--number") == 1         # both levels set it — one flag
    assert flag_value(cmd, "--number") == "4"  # case wins
    assert cmd.count("--parallel") == 1
    assert flag_value(cmd, "--parallel") == "2"

    # dataset level alone
    cmd2 = runner.build_command(_case(test_tool="evalscope_perf"), MODEL, ds,
                                BASE_SPEC, "/tmp/pout", derive=False)
    assert flag_value(cmd2, "--number") == "5"
    assert flag_value(cmd2, "--parallel") == "1"    # default

    # `limit` (the CLI --limit landing spot) feeds number when no block
    # sets one
    cmd3 = runner.build_command(_case(test_tool="evalscope_perf", limit=16),
                                MODEL, DatasetConfig(name="d"), BASE_SPEC,
                                "/tmp/pout", derive=False)
    assert flag_value(cmd3, "--number") == "16"


def test_perf_plugin_and_tokenizer():
    runner = EvalScopePerfRunner(LOCAL, "http://127.0.0.1:8000", 8000)
    ds = DatasetConfig(name="d", evalscope_perf_dataset="custom")
    cmd = runner.build_command(_case(test_tool="evalscope_perf"), MODEL, ds,
                               BASE_SPEC, "/tmp/pout", derive=False)
    assert flag_value(cmd, "--dataset") == "custom"
    # no model path (external server, no local copy) -> no tokenizer flag
    m = ModelConfig(name="m", path="", served_model_name="smn")
    cmd2 = runner.build_command(_case(test_tool="evalscope_perf"), m, ds,
                                BASE_SPEC, "/tmp/pout", derive=False)
    assert "--tokenizer-path" not in cmd2
    assert flag_value(cmd2, "--model") == "smn"


def test_perf_passthrough_underscores_to_dashes(tmp_path):
    corpus = tmp_path / "q.jsonl"
    corpus.write_text('{"question": "hi"}\n')
    runner = EvalScopePerfRunner(LOCAL, "http://127.0.0.1:8000", 8000)
    ds = DatasetConfig(name="d", dataset_path=str(corpus),
                       evalscope_perf_args={"max_tokens": 100})
    case = _case(test_tool="evalscope_perf",
                 evalscope_perf_args={"few_shot_num": 2, "stream": True,
                                      "skip": False})
    cmd = runner.build_command(case, MODEL, ds, BASE_SPEC, "/tmp/pout",
                               derive=False)
    assert flag_value(cmd, "--max-tokens") == "100"
    assert flag_value(cmd, "--few-shot-num") == "2"
    assert "--stream" in cmd                     # True -> bare flag
    assert "--skip" not in cmd                   # False -> skipped
    assert flag_value(cmd, "--dataset-path") == str(corpus)


# --------------------------------------------------------------------------- #
# Online-service endpoints (external base_url / api_key)
# --------------------------------------------------------------------------- #
ONLINE = "https://api.example.com/compatible-mode/v1"


def test_bench_online_base_url_flag():
    """bench targets --base-url (one trailing /v1 stripped — bench appends
    its --endpoint itself) instead of --host/--port."""
    runner = VLLMBenchRunner(LOCAL, ONLINE, 443,
                             api_base_url=ONLINE, api_key="sk-x")
    model = ModelConfig(name="m", path="", served_model_name="deepseek-chat")
    cmd = runner.build_command(_case(), model, DatasetConfig(name="ds"),
                               BASE_SPEC, OUT)
    assert flag_value(cmd, "--base-url") == \
        "https://api.example.com/compatible-mode"
    assert "--port" not in cmd and "--host" not in cmd
    assert flag_value(cmd, "--model") == "deepseek-chat"


def test_bench_online_base_url_without_v1_kept_verbatim():
    runner = VLLMBenchRunner(LOCAL, "https://api.deepseek.com", 443,
                             api_base_url="https://api.deepseek.com")
    cmd = runner.build_command(_case(), MODEL, DatasetConfig(name="ds"),
                               BASE_SPEC, OUT)
    assert flag_value(cmd, "--base-url") == "https://api.deepseek.com"
    assert "--port" not in cmd


def test_evalscope_online_api_url_and_key():
    runner = EvalScopeRunner(LOCAL, ONLINE, 443,
                             api_base_url=ONLINE, api_key="sk-x")
    model = ModelConfig(name="m", path="", served_model_name="deepseek-chat")
    cmd = runner.build_command(_case(test_tool="evalscope"), model,
                               DatasetConfig(name="gsm8k"), BASE_SPEC, OUT,
                               download=False)
    assert flag_value(cmd, "--api-url") == ONLINE
    assert flag_value(cmd, "--api-key") == "sk-x"
    assert flag_value(cmd, "--model") == "deepseek-chat"
    # the recorded copy is masked; the real command keeps the token
    redacted = runner.redact(cmd)
    assert flag_value(redacted, "--api-key") == "***"
    assert cmd is not redacted


def test_evalscope_perf_online_url_and_key():
    runner = EvalScopePerfRunner(LOCAL, ONLINE, 443,
                                 api_base_url=ONLINE, api_key="sk-x")
    model = ModelConfig(name="m", path="", served_model_name="deepseek-chat")
    cmd = runner.build_command(_case(test_tool="evalscope_perf"), model,
                               DatasetConfig(name="d"), BASE_SPEC, OUT,
                               derive=False)
    assert flag_value(cmd, "--url") == ONLINE
    assert flag_value(cmd, "--api-key") == "sk-x"


def test_lm_eval_online_completions_url_and_served_model():
    runner = LMEvalRunner(LOCAL, ONLINE, 443,
                          api_base_url=ONLINE, api_key="sk-x")
    model = ModelConfig(name="m", path="/models/local",
                        served_model_name="deepseek-chat")
    ds = DatasetConfig(name="t", lm_eval_task="t")
    cmd = runner.build_command(_case(test_tool="lm_eval"), model, ds,
                               BASE_SPEC, "/tmp/lmout")
    margs = flag_value(cmd, "--model_args")
    assert "model=deepseek-chat" in margs          # served name preferred
    assert f"base_url={ONLINE}/completions" in margs


def test_runner_api_key_env_and_redact():
    runner = VFTestRunner(LOCAL, ONLINE, api_key="sk-secret")
    assert runner.env.get("OPENAI_API_KEY") == "sk-secret"
    masked = runner.redact(["--api-key", "sk-secret", "--model",
                            "prefix-sk-secret-suffix"])
    assert masked == ["--api-key", "***", "--model", "prefix-***-suffix"]
    # no token configured -> plain (copied) command
    plain = VFTestRunner(LOCAL, ONLINE)
    assert plain.env.get("OPENAI_API_KEY") is None
    cmd = ["--api-key", "x"]
    assert plain.redact(cmd) == cmd and plain.redact(cmd) is not cmd


# --------------------------------------------------------------------------- #
# TestRunner._run_tool / _read_tail
# --------------------------------------------------------------------------- #
def test_read_tail(tmp_path):
    f = tmp_path / "log.txt"
    f.write_text("x" * 300)
    assert _read_tail(str(f), 100) == "x" * 100
    assert _read_tail(str(tmp_path / "missing.txt"), 100) == ""


def test_run_tool_success_and_log_header(tmp_path):
    runner = VFTestRunner(LOCAL, "http://127.0.0.1:8000")
    run = runner._run_tool(["true"], str(tmp_path))
    assert isinstance(run, ToolRun)
    assert run.returncode == 0
    log = open(run.log_path, encoding="utf-8").read()
    assert log.startswith("\n=====")               # header with timestamp
    assert "$ true" in log                         # + the command line
    assert os.path.basename(run.log_path) == "base.log"


def test_run_tool_nonzero_returncode(tmp_path):
    runner = VFTestRunner(LOCAL, "http://127.0.0.1:8000")
    run = runner._run_tool(["false"], str(tmp_path))
    assert run.returncode == 1
    assert run.log_path


def test_run_tool_timeout_returns_none_and_keeps_log(tmp_path):
    """A timeout kills the process: returncode None + a marker line in the
    log; everything printed before the kill is preserved."""
    runner = VFTestRunner(LOCAL, "http://127.0.0.1:8000")
    run = runner._run_tool(
        ["bash", "-c", "echo before-timeout; sleep 30"], str(tmp_path),
        timeout=1)
    assert run.returncode is None
    assert "before-timeout" in run.output
    assert "timed out after 1s" in run.output


def test_run_tool_appends_across_invocations(tmp_path):
    runner = VFTestRunner(LOCAL, "http://127.0.0.1:8000")
    runner._run_tool(["true"], str(tmp_path))
    runner._run_tool(["true"], str(tmp_path))
    log = open(os.path.join(str(tmp_path), "base.log"),
               encoding="utf-8").read()
    assert log.count("veriflow base run") == 2     # two headers


def test_case_result_defaults():
    r = CaseResult(case_name="c", tool="vllm_bench")
    assert r.raw == {}
    assert r.duration_s == 0.0
    r.error = "boom"


def test_runner_env_for_remote_node_is_local():
    """Tools always run locally: a remote serve node still gets the local
    machine's env for the tool subprocess."""
    runner = VFTestRunner(REMOTE, "http://192.168.1.5:8000")
    assert "PATH" in runner.env


# --------------------------------------------------------------------------- #
# LongStabilityRunner — per-iteration seed variation
# --------------------------------------------------------------------------- #
class _FakeTime:
    """Deterministic clock for the stability loop (each fake iteration
    advances it 60s of the 0.1h=360s window -> exactly 6 rounds)."""

    def __init__(self):
        self.now = 1_000_000.0

    def time(self):
        return self.now

    @staticmethod
    def localtime(ts):
        import time as _t
        return _t.localtime(ts)

    @staticmethod
    def strftime(fmt, lt):
        import time as _t
        return _t.strftime(fmt, lt)


def _run_long_stability(monkeypatch, tmp_path, **case_kw):
    """Drive LongStabilityRunner with a fake inner bench runner that records
    each iteration's case; returns (cases, result)."""
    import veriflow.runners.long_stability as ls

    clock = _FakeTime()
    cases = []

    class FakeInner:
        def __init__(self, node, base_url, port, api_base_url=None,
                     api_key=None):
            pass

        def run(self, case, model_config, dataset_config, spec_method,
                output_dir):
            cases.append(case)
            clock.now += 60.0            # each iteration "takes" a minute
            return CaseResult(case_name=case.name, tool="vllm_bench",
                              raw={"completed": 8}, duration_s=60.0)

    monkeypatch.setattr(ls, "VLLMBenchRunner", FakeInner)
    monkeypatch.setattr(ls, "time", clock)
    case = _case(test_tool="long_stability", duration_hours=0.1, **case_kw)
    runner = ls.LongStabilityRunner(LOCAL, "http://127.0.0.1:8000", 8000)
    res = runner.run(case, MODEL, DatasetConfig(name="random"), BASE_SPEC,
                     str(tmp_path))
    return cases, res


def test_long_stability_varies_seed_per_iteration(monkeypatch, tmp_path):
    """vllm bench seeds its dataset sampling from --seed (fixed default 0),
    so identical args would send byte-identical requests every round. Each
    iteration must run with an incrementing seed, starting at 0 (the
    unset-seed default) so iteration 1 keeps the old behaviour."""
    cases, res = _run_long_stability(monkeypatch, tmp_path)
    assert res.error is None
    assert res.raw["num_iterations"] == 6
    assert res.raw["errors"] == []
    assert [s.vllm_bench_args["seed"] for s in cases] == [0, 1, 2, 3, 4, 5]


def test_long_stability_explicit_seed_is_the_base(monkeypatch, tmp_path):
    """An explicit seed arg is the BASE (iteration i = base + i - 1), other
    args pass through untouched, and the injected seed is the only
    seed-spelled key (no duplicate --seed flags on the command line)."""
    cases, _ = _run_long_stability(
        monkeypatch, tmp_path,
        vllm_bench_args={"seed": 42, "random_input_len": 256})
    assert [s.vllm_bench_args["seed"] for s in cases] == \
        [42, 43, 44, 45, 46, 47]
    for s in cases:
        assert s.vllm_bench_args["random_input_len"] == 256
        seed_keys = [k for k in s.vllm_bench_args
                     if str(k).lstrip("-").replace("-", "_") == "seed"]
        assert seed_keys == ["seed"]


def test_long_stability_dashed_seed_spelling_replaced(monkeypatch, tmp_path):
    """A dashed spelling (``--seed``) is still recognized as the base and is
    replaced by the canonical injected key, never left alongside it."""
    cases, _ = _run_long_stability(
        monkeypatch, tmp_path, vllm_bench_args={"--seed": 7})
    assert [s.vllm_bench_args["seed"] for s in cases][:2] == [7, 8]
    assert all("--seed" not in s.vllm_bench_args for s in cases)

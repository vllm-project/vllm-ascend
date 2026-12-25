import os
from dataclasses import dataclass

import lm_eval
import numpy as np
import pytest
import yaml
from jinja2 import Environment, FileSystemLoader

RTOL = 0.05
TEST_DIR = os.path.dirname(__file__)


@dataclass
class EnvConfig:
    vllm_version: str
    vllm_commit: str
    vllm_ascend_version: str
    vllm_ascend_commit: str
    cann_version: str
    torch_version: str
    torch_npu_version: str


@pytest.fixture
def env_config() -> EnvConfig:
    return EnvConfig(
        vllm_version=os.getenv("VLLM_VERSION", "unknown"),
        vllm_commit=os.getenv("VLLM_COMMIT", "unknown"),
        vllm_ascend_version=os.getenv("VLLM_ASCEND_VERSION", "unknown"),
        vllm_ascend_commit=os.getenv("VLLM_ASCEND_COMMIT", "unknown"),
        cann_version=os.getenv("CANN_VERSION", "unknown"),
        torch_version=os.getenv("TORCH_VERSION", "unknown"),
        torch_npu_version=os.getenv("TORCH_NPU_VERSION", "unknown"),
    )


def build_model_args(eval_config, tp_size):
    serve_cfg = eval_config.get("serve", {})
    trust_remote_code = serve_cfg.get("trust_remote_code", False)
    max_model_len = serve_cfg.get("max_model_len", 4096)
    dtype = serve_cfg.get("dtype", "auto")
    model_args = {
        "pretrained": eval_config["model_name"],
        "tensor_parallel_size": tp_size,
        "dtype": dtype,
        "trust_remote_code": trust_remote_code,
        "max_model_len": max_model_len,
    }
    for s in [
        "max_images",
        "gpu_memory_utilization",
        "enable_expert_parallel",
        "tensor_parallel_size",
        "enforce_eager",
        "enable_thinking",
        "quantization",
        "hf_overrides",
    ]:
        val = serve_cfg.get(s, None)
        if val is not None:
            model_args[s] = val

    print("Model Parameters:")
    print(model_args)

    return model_args


def generate_report(tp_size, eval_config, report_data, report_dir, env_config):
    env = Environment(loader=FileSystemLoader(TEST_DIR))
    template = env.get_template("report_template.md")
    model_args = build_model_args(eval_config, tp_size)

    parallel_mode = f"TP{model_args.get('tensor_parallel_size', 1)}"
    if model_args.get("enable_expert_parallel", False):
        parallel_mode += " + EP"

    execution_model = f"{'Eager' if model_args.get('enforce_eager', False) else 'ACLGraph'}"

    report_content = template.render(
        vllm_version=env_config.vllm_version,
        vllm_commit=env_config.vllm_commit,
        vllm_ascend_version=env_config.vllm_ascend_version,
        vllm_ascend_commit=env_config.vllm_ascend_commit,
        cann_version=env_config.cann_version,
        torch_version=env_config.torch_version,
        torch_npu_version=env_config.torch_npu_version,
        hardware=eval_config.get("hardware", "unknown"),
        model_name=eval_config["model_name"],
        model_args=f"'{','.join(f'{k}={v}' for k, v in model_args.items())}'",
        model_type=eval_config.get("model_type", "vllm"),
        datasets=",".join([task["name"] for task in eval_config["tasks"]]),
        apply_chat_template=eval_config.get("apply_chat_template", True),
        fewshot_as_multiturn=eval_config.get("fewshot_as_multiturn", True),
        limit=eval_config.get("limit", "N/A"),
        batch_size=eval_config.get("batch_size", "auto"),
        num_fewshot=eval_config.get("num_fewshot", "N/A"),
        rows=report_data["rows"],
        parallel_mode=parallel_mode,
        execution_model=execution_model,
    )

    report_output = os.path.join(report_dir, f"{os.path.basename(eval_config['model_name'])}.md")
    os.makedirs(os.path.dirname(report_output), exist_ok=True)
    with open(report_output, "w", encoding="utf-8") as f:
        f.write(report_content)


def test_lm_eval_correctness_param(config_filename, tp_size, report_dir, env_config):
    eval_config = yaml.safe_load(config_filename.read_text(encoding="utf-8"))

    if eval_config.get("model_type", "vllm") == "vllm-asr":
        pytest.skip("Skipping ASR config, use test_asr_eval.py instead")

    model_args = build_model_args(eval_config, tp_size)
    success = True
    report_data: dict[str, list[dict]] = {"rows": []}

    eval_params = {
        "model": eval_config.get("model_type", "vllm"),
        "model_args": model_args,
        "tasks": [task["name"] for task in eval_config["tasks"]],
        "apply_chat_template": eval_config.get("apply_chat_template", True),
        "fewshot_as_multiturn": eval_config.get("fewshot_as_multiturn", True),
        "limit": eval_config.get("limit", None),
        "batch_size": eval_config.get("batch_size", "auto"),
        # humaneval/mbpp metric (code_eval) executes model-generated code;
        # only enable for code-eval tasks, keep the default (False) elsewhere
        # so the flag does not leak to non-code tasks through this harness.
        "confirm_run_unsafe_code": any(
            t["name"] in ("humaneval", "mbpp") for t in eval_config["tasks"]
        ),
    }
    for s in ["num_fewshot", "fewshot_as_multiturn", "apply_chat_template"]:
        val = eval_config.get(s, None)
        if val is not None:
            eval_params[s] = val

    print("Eval Parameters:")
    print(eval_params)

    results = lm_eval.simple_evaluate(**eval_params)

    for task in eval_config["tasks"]:
        task_name = task["name"]
        task_result = results["results"][task_name]
        for metric in task["metrics"]:
            metric_name = metric["name"]
            ground_truth = metric["value"]
            if metric_name not in task_result:
                # lm_eval metric keys differ across versions (pass@1 vs
                # pass_at_1) and suffixes (,none / ,create_test). Normalize
                # notation and match on the metric stem only, so that any
                # suffix variant of the same metric is accepted.
                print(f"WARNING: metric {metric_name!r} not in results keys {sorted(task_result)!r}")
                stem = metric_name.split(",")[0].replace("_at_", "@")
                matched = [k for k in task_result if k.split(",")[0].replace("_at_", "@") == stem]
                if not matched:
                    raise KeyError(f"metric {metric_name!r} not found; have {sorted(task_result)!r}")
                if len(matched) > 1:
                    # Prefer the exact suffix from the config if present,
                    # otherwise take the first (deterministic: sorted keys).
                    exact_suffix = metric_name.split(",", 1)[1] if "," in metric_name else None
                    preferred = [k for k in matched if exact_suffix and k.split(",", 1)[1] == exact_suffix]
                    matched = preferred or sorted(matched)
                metric_name = matched[0]
            measured_value = round(task_result[metric_name], 4)
            task_success = bool(np.isclose(ground_truth, measured_value, rtol=RTOL))
            success = success and task_success

            print(
                f"{task_name} | {metric_name}: "
                f"ground_truth={ground_truth} | measured={measured_value} | "
                f"success={'✅' if task_success else '❌'}"
            )

            report_data["rows"].append(
                {
                    "task": task_name,
                    "metric": metric_name,
                    "value": f"✅{measured_value}" if success else f"❌{measured_value}",
                    "stderr": task_result[
                        metric_name.replace(",", "_stderr,")
                        if metric_name == "acc,none"
                        else metric_name.replace(",", "_stderr,")
                    ],
                }
            )
    generate_report(tp_size, eval_config, report_data, report_dir, env_config)
    assert success

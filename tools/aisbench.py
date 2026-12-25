# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright 2023 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#
import hashlib
import json
import logging
import os
import pprint
import signal
import subprocess
import tempfile
from contextlib import suppress
from pathlib import Path

import filelock
import huggingface_hub
import pandas as pd
import regex as re
from modelscope import snapshot_download  # type: ignore

from tools.profiling import safe_name
from tools.profiling.capture import (
    ProfileController,
    ProfileSpec,
    ServeManifest,
    collect_raw_artifacts,
    prepare_capture,
    profile_root,
)
from tools.profiling.storage import ArtifactError

BENCHMARK_HOME = os.getenv("BENCHMARK_HOME", os.path.abspath("./benchmark"))
DATASET_CONF_DIR = os.path.join(BENCHMARK_HOME, "ais_bench", "benchmark", "configs", "datasets")
REQUEST_CONF_DIR = os.path.join(BENCHMARK_HOME, "ais_bench", "benchmark", "configs", "models", "vllm_api")
DATASET_DIR = os.path.join(BENCHMARK_HOME, "ais_bench", "datasets")
AISBENCH_STOP_TIMEOUT_SECONDS = 8
AISBENCH_ERROR_TAIL_CHARS = 4000


class AisbenchCleanupError(RuntimeError):
    """A failed cleanup must stop scheduling further benchmark cases."""


def build_qwen4_synthetic_dataset(**kwargs):
    """Adapt AISBench's CPU token tensors to the sequences required by Qwen4's tiktoken decoder."""
    from ais_bench.benchmark.datasets import SyntheticDataset

    class Qwen4SyntheticDataset(SyntheticDataset):
        @staticmethod
        def generate_valid_random_ids(valid_indices, request_size):
            ids = SyntheticDataset.generate_valid_random_ids(valid_indices, request_size)
            return ids.tolist() if hasattr(ids, "tolist") else ids

    return Qwen4SyntheticDataset(**kwargs)


class AisbenchRunner:
    RESULT_MSG = {
        "performance": "Performance Result files located in ",
        "accuracy": "write csv to ",
        "spec_decode": "write csv to ",
    }
    DATASET_RENAME = {
        "aime2024": "aime",
        "gsm8k-lite": "gsm8k",
        "textvqa-lite": "textvqa",
        "longbenchv2": "longbenchv2",
    }

    def _run_aisbench_task(self):
        dataset_conf = self.dataset_conf.split("/")[-1]
        if self.task_type in ("accuracy", "spec_decode"):
            aisbench_cmd = ["ais_bench", "--models", f"{self.request_conf}_custom", "--datasets", f"{dataset_conf}"]
        if self.task_type == "performance":
            aisbench_cmd = [
                "ais_bench",
                "--models",
                f"{self.request_conf}_custom",
                "--datasets",
                f"{dataset_conf}_custom",
                "--mode",
                "perf",
            ]
        if self.num_prompts:
            aisbench_cmd.extend(["--num-prompts", str(self.num_prompts)])
        output_root = Path("outputs/aisbench_runs").resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        self.work_dir = Path(tempfile.mkdtemp(prefix=f"{safe_name(self.benchmark_artifact_name)}-", dir=output_root))
        self.stdout_file = self.work_dir / f"output_{self.task_type}.txt"
        aisbench_cmd.extend(["--work-dir", str(self.work_dir), "--debug"])
        print(f"running aisbench cmd: {aisbench_cmd}")
        print(f"AISBench log: {self.stdout_file}", flush=True)
        env = None
        if self.profile_marker is not None or self._uses_qwen4_token_ids():
            env = os.environ.copy()
            repo_root = str(Path(__file__).resolve().parents[1])
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (repo_root, env.get("PYTHONPATH", ""))))
        if self.profile_marker is not None:
            env["ASCEND_PROFILE_REQUEST_MARKER"] = str(self.profile_marker)
            env["ASCEND_PROFILE_ENABLED"] = str(bool(self.profile_targets)).lower()
        self._process_cleaned_up = False
        with self.stdout_file.open("wb") as output:
            self.proc = subprocess.Popen(
                aisbench_cmd,
                stdout=output,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=os.name == "posix",
            )

    def __init__(self, model: str, port: int, aisbench_config: dict, host_ip: str = "localhost", verify=True):
        self.model = model
        self.port = port
        self.host_ip = host_ip
        self.proc: subprocess.Popen | None = None
        self.task_type = aisbench_config["case_type"]
        self.exp_folder = None
        self.result_line = None
        if self.task_type == "curl_cmd":
            cmds = aisbench_config.get("cmds", [])
            print(f"[INFO] Running custom curl commands for task: {self.task_type}")
            for cmd in cmds:
                formatted_cmd = cmd.replace("${SERVER_PORT}", str(self.port)).replace("$SERVER_PORT", str(self.port))
                print(f"Executing: {formatted_cmd}")
                try:
                    res = subprocess.run(formatted_cmd, shell=True, check=True, capture_output=True, text=True)
                    if res.stdout:
                        print(f"Response: {res.stdout.strip()}")
                except subprocess.CalledProcessError as e:
                    print(f"Failed to execute cmd: {formatted_cmd}\nError: {e.stderr}")
                    raise e
            self.result = "SUCCESS"
            return
        self.benchmark_name = str(aisbench_config.get("benchmark_name", "unknown"))
        self.benchmark_artifact_name = str(aisbench_config.get("benchmark_artifact_name", self.benchmark_name))
        self.dataset_conf = aisbench_config.get("dataset_conf")
        self.synthetic_config = aisbench_config.get("synthetic_config")
        if self._is_synthetic_dataset():
            if self.task_type != "performance":
                raise ValueError("Synthetic datasets only support the performance task type")
            if not isinstance(self.synthetic_config, dict):
                raise ValueError("synthetic_config is required for a synthetic dataset benchmark")
            self.dataset_path = None
        else:
            self.dataset_path = aisbench_config.get("dataset_path_local")
            if not self.dataset_path:
                self.dataset_path = maybe_download_from_modelscope(aisbench_config["dataset_path"], repo_type="dataset")
        self.model_path = aisbench_config.get("model_path")
        if not self.model_path:
            self.model_path = maybe_download_from_modelscope(model)
        assert self.model_path is not None, f"Failed to download model: model={self.model_path}"
        if not self._is_synthetic_dataset():
            assert self.dataset_path is not None, f"Failed to download dataset: dataset={self.dataset_path}"
        self._prepare_profiling()
        self.request_conf = aisbench_config["request_conf"]
        self.num_prompts = aisbench_config.get("num_prompts")
        if self._is_synthetic_dataset() and self.num_prompts is None:
            self.num_prompts = self.synthetic_config.get("num_prompts")
        self.max_out_len = aisbench_config["max_out_len"]
        self.batch_size = aisbench_config["batch_size"]
        self.request_rate = aisbench_config.get("request_rate", 0)
        self.trust_remote_code = aisbench_config.get("trust_remote_code", True)
        self.temperature = aisbench_config.get("temperature")
        self.top_k = aisbench_config.get("top_k")
        self.top_p = aisbench_config.get("top_p")
        self.seed = aisbench_config.get("seed")
        self.min_p = aisbench_config.get("min_p")
        self.presence_penalty = aisbench_config.get("presence_penalty")
        self.repetition_penalty = aisbench_config.get("repetition_penalty")
        self.no_pred = aisbench_config.get("no_pred")
        self.thinking = aisbench_config.get("thinking")
        self.reasoning_effort = aisbench_config.get("reasoning_effort")
        self.input_throughput_threshold = aisbench_config.get("input_throughput_threshold")
        self.tpot_threshold = aisbench_config.get("tpot_threshold")
        self.spec_decode_baseline = aisbench_config.get("baseline", [])
        self.exp_folder = None
        self.result_line = None
        self._init_dataset_conf()
        self._init_request_conf()
        if self.task_type == "spec_decode":
            assert self.spec_decode_baseline, "spec_decode baseline must contain a rate for every position"
            from tools.spec_decode_metrics import capture_baseline

            self.metrics_server = _MetricsServer(self.host_ip, self.port)
            self.metrics_baseline = capture_baseline(self.metrics_server, len(self.spec_decode_baseline))
        controller = self._start_profiling()
        try:
            self._run_aisbench_task()
            self._wait_for_task()
        except BaseException:
            self._stop_aisbench_task()
            try:
                self._finish_profiling(controller)
            except Exception as exc:
                logging.error("Profiling cleanup also failed: %s", exc)
            raise
        else:
            self._finish_profiling(controller)
        if verify:
            self.baseline = aisbench_config.get("baseline", 1)
            self.input_throughput_baseline = aisbench_config.get("input_throughput_baseline", 1)
            if self.task_type == "accuracy":
                self.threshold = aisbench_config.get("threshold", 1)
                self.verify_mode = aisbench_config.get("verify_mode", "ge")
                if self.verify_mode == "range":
                    self._accuracy_verify()
                elif self.verify_mode == "ge":
                    self._accuracy_verify_ge()
                else:
                    raise ValueError(f"Invalid verify_mode: {self.verify_mode}. Expected 'ge' or 'range'.")
            if self.task_type == "performance":
                self.threshold = aisbench_config.get("threshold")
                self.input_throughput_threshold = aisbench_config.get("input_throughput_threshold")
                self._performance_verify()
            if self.task_type == "spec_decode":
                self.threshold = aisbench_config.get("threshold", 0.05)
                self._spec_decode_verify()

    def _prepare_profiling(self) -> None:
        """Prepare capture and its time origin only for selected benchmarks."""
        self.profile_spec = ProfileSpec.from_env()
        self.profile_targets = ()
        self.profile_marker: Path | None = None
        if not self.profile_spec.includes_benchmark(self.benchmark_name, self.task_type):
            return
        self.profile_targets = ServeManifest.read(profile_root() / "serve_manifest.json").instances
        if not self.profile_targets:
            raise ArtifactError("Profiling is enabled but the serve manifest has no targets")
        prepare_capture(profile_root(), self.benchmark_name, self.benchmark_artifact_name, self.profile_targets)
        marker = profile_root() / "benchmarks" / safe_name(self.benchmark_artifact_name) / "first_request"
        self.profile_marker = marker
        if self.profile_spec.start_after_requests is not None:
            progress = marker.parent / "completed_requests"
            progress.mkdir()

    def _start_profiling(self) -> ProfileController | None:
        """Start the controller for a selected profiling case."""
        if not self.profile_targets:
            return None
        target_names = ", ".join(target.name for target in self.profile_targets)
        trigger = (
            f"{self.profile_spec.start_after_requests} successful requests"
            if self.profile_spec.start_after_requests is not None
            else f"{self.profile_spec.start_after}s"
        )
        print(
            f"Profiling benchmark {self.benchmark_artifact_name}: targets={target_names}, "
            f"start-after={trigger}, duration={self.profile_spec.duration}s",
            flush=True,
        )
        controller = ProfileController(self.profile_spec, self.profile_targets, self.profile_marker)
        controller.start()
        return controller

    def _finish_profiling(self, controller: ProfileController | None) -> None:
        """Stop profiling, save artifacts, and propagate capture/collection failures."""
        if controller is None:
            return
        result = controller.finish()
        collect_raw_artifacts(profile_root(), self.benchmark_artifact_name, self.profile_targets, result)

    def _is_synthetic_dataset(self) -> bool:
        return isinstance(self.dataset_conf, str) and self.dataset_conf.startswith("synthetic/")

    def _uses_qwen4_token_ids(self) -> bool:
        return self.dataset_conf == "synthetic/synthetic_gen_tokenid" and Path(self.model).name.lower().startswith(
            "qwen4-"
        )

    def _render_synthetic_dataset_conf(self, content: str) -> str:
        """Replace the inline tokenid template config with values from the SIT YAML."""
        config = self.synthetic_config
        if not isinstance(config, dict):
            raise ValueError("synthetic_config must be a mapping for synthetic dataset benchmarks")
        if self.dataset_conf != "synthetic/synthetic_gen_tokenid":
            raise ValueError(
                "Only synthetic/synthetic_gen_tokenid is supported; "
                "the legacy synthetic/synthetic_gen template reads a shared config file"
            )
        input_len = config.get("input_len")
        if not isinstance(input_len, int) or isinstance(input_len, bool) or input_len <= 0:
            raise ValueError(f"synthetic_config.input_len must be a positive integer, got {input_len!r}")
        prefix_len = config.get("prefix_len", 0)
        if not isinstance(prefix_len, int) or isinstance(prefix_len, bool) or not 0 <= prefix_len <= input_len:
            raise ValueError(f"synthetic_config.prefix_len must be in [0, input_len], got {prefix_len!r}")
        output_len = config.get("output_len", self.max_out_len)
        if output_len != self.max_out_len:
            raise ValueError(
                f"synthetic_config.output_len ({output_len!r}) must equal max_out_len ({self.max_out_len!r})"
            )
        num_prompts = config.get("num_prompts", self.num_prompts)
        if not isinstance(num_prompts, int) or isinstance(num_prompts, bool) or num_prompts <= 0:
            raise ValueError(f"synthetic_config.num_prompts must be a positive integer, got {num_prompts!r}")
        if self.num_prompts is not None and num_prompts != self.num_prompts:
            raise ValueError(
                f"synthetic_config.num_prompts ({num_prompts!r}) must equal num_prompts ({self.num_prompts!r})"
            )

        synthetic_config = {
            "Type": "tokenid",
            "RequestCount": num_prompts,
            "TrustRemoteCode": False,
            "TokenIdConfig": {"RequestSize": input_len, "PrefixLen": prefix_len},
        }
        if "seed" in config:
            raise ValueError(
                "AISBench synthetic_gen_tokenid does not support a prompt-generation seed; "
                "use the top-level seed for inference sampling and remove synthetic_config.seed"
            )
        replacement = "synthetic_config = " + pprint.pformat(synthetic_config, width=120)
        content, count = re.subn(
            r"^synthetic_config\s*=\s*\{.*?^\}",
            lambda _: replacement,
            content,
            count=1,
            flags=re.MULTILINE | re.DOTALL,
        )
        if count != 1:
            raise ValueError(f"Could not find synthetic_config in AISBench dataset config: {self.dataset_conf}")
        if self._uses_qwen4_token_ids():
            # AISBench only fills the tokenizer settings automatically for its built-in dataset type.
            content, count = re.subn(
                r"\btype\s*=\s*SyntheticDataset\b",
                lambda _: (
                    "type='tools.aisbench.build_qwen4_synthetic_dataset', "
                    f"model_path={str(self.model_path)!r}, trust_remote_code={self.trust_remote_code!r}"
                ),
                content,
            )
            if count != 1:
                raise ValueError("Expected one SyntheticDataset in the AISBench token ID template")
        return content

    def _init_dataset_conf(self):
        if self.task_type in ("accuracy", "spec_decode"):
            dataset_name = os.path.basename(self.dataset_path)
            dataset_rename = self.DATASET_RENAME.get(dataset_name, dataset_name)
            dst_dir = os.path.join(DATASET_DIR, dataset_rename)
            command = ["cp", "-r", self.dataset_path, dst_dir]
            subprocess.call(command)
        if self.task_type == "performance":
            conf_path = os.path.join(DATASET_CONF_DIR, f"{self.dataset_conf}.py")
            if self.dataset_conf.startswith("textvqa"):
                self.dataset_path = os.path.join(self.dataset_path, "textvqa_val.jsonl")
            with open(conf_path, encoding="utf-8") as f:
                content = f.read()
            if self._is_synthetic_dataset():
                content = self._render_synthetic_dataset_conf(content)
            else:
                content = re.sub(r"path=.*", f'path="{self.dataset_path}",', content)
            if self.profile_marker is not None:
                content, replacements = re.subn(r"\btype\s*=\s*GenInferencer\b", "type=TimedGenInferencer", content)
                if replacements == 0:
                    raise ArtifactError("Unsupported AISBench inferencer type for profiling")
                content = "from tools.profiling.aisbench_request_marker import TimedGenInferencer\n" + content
            conf_path_new = os.path.join(DATASET_CONF_DIR, f"{self.dataset_conf}_custom.py")
            with open(conf_path_new, "w", encoding="utf-8") as f:
                f.write(content)

    def _init_request_conf(self):
        conf_path = os.path.join(REQUEST_CONF_DIR, f"{self.request_conf}.py")
        with open(conf_path, encoding="utf-8") as f:
            content = f.read()
        content = re.sub(r"model=.*", f'model="{self.model}",', content)
        content = re.sub(r"host_port.*", f"host_port={self.port},", content)
        content = re.sub(r"host_ip.*", f'host_ip="{self.host_ip}",', content)
        content = re.sub(r"max_out_len.*", f"max_out_len={self.max_out_len},", content)
        content = re.sub(r"batch_size.*", f"batch_size={self.batch_size},", content)
        content = re.sub(r"trust_remote_code=.*", f"trust_remote_code={self.trust_remote_code},", content)
        if self.top_p:
            content = re.sub(r"ignore_eos.*", f"ignore_eos=False,\n            top_p={self.top_p},", content)
        if self.top_k:
            content = re.sub(r"ignore_eos.*", f"ignore_eos=False,\n            top_k={self.top_k},", content)
        if self.seed:
            content = re.sub(r"ignore_eos.*", f"ignore_eos=False,\n            seed={self.seed},", content)
        if self.min_p:
            content = re.sub(r"ignore_eos.*", f"ignore_eos=False,\n            min_p={self.min_p},", content)
        if self.presence_penalty:
            content = re.sub(
                r"ignore_eos.*", f"ignore_eos=False,\n            presence_penalty={self.presence_penalty},", content
            )
        if self.repetition_penalty:
            content = re.sub(
                r"ignore_eos.*",
                f"ignore_eos=False,\n            repetition_penalty={self.repetition_penalty},",
                content,
            )
        if self.thinking:
            field_thinking = 'chat_template_kwargs={"thinking": True}'
            content = re.sub(r"ignore_eos.*", f"ignore_eos=False,\n            {field_thinking},", content)
        if self.reasoning_effort is not None:
            content = re.sub(
                r"ignore_eos.*",
                f'ignore_eos=False,\n            reasoning_effort="{self.reasoning_effort}",',
                content,
            )
        if self.task_type == "performance":
            content = re.sub(r"path=.*", f'path="{self.model_path}",', content)
            content = re.sub(r"request_rate.*", f"request_rate={self.request_rate},", content)
            content = re.sub(r"temperature.*", "temperature=0,", content)
            content = re.sub(r"ignore_eos.*", "ignore_eos=True,", content)
        if self.task_type in ("accuracy", "spec_decode"):
            content = re.sub(r"temperature.*", "temperature=0.6,", content)
        if self.temperature is not None:
            content = re.sub(r"temperature.*", f"temperature={self.temperature},", content)
        if self.no_pred:
            content = re.sub(r"pred_postprocessor.*", "#pred_postprocessor", content)
        conf_path_new = os.path.join(REQUEST_CONF_DIR, f"{self.request_conf}_custom.py")
        with open(conf_path_new, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"The request config is\n {content}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._stop_aisbench_task()

    def _stop_aisbench_task(self):
        """Reap the CLI and stop its process group, including orphaned workers."""
        if self.proc is None or self._process_cleaned_up:
            return
        try:
            if os.name == "posix":
                with suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGTERM)
            elif self.proc.poll() is None:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=AISBENCH_STOP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            finally:
                # The CLI may already have exited while its workers are still alive.
                if os.name == "posix":
                    with suppress(ProcessLookupError):
                        os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait(timeout=AISBENCH_STOP_TIMEOUT_SECONDS)
                self._process_cleaned_up = True
        except Exception as exc:
            raise AisbenchCleanupError(f"Failed to clean up AISBench pid={self.proc.pid}") from exc

    def _result_path(self, value):
        path = Path(value.strip()).resolve()
        if not path.is_relative_to(self.work_dir):
            raise RuntimeError(f"AISBench result path is outside this run: {path}; expected {self.work_dir}")
        return path

    def _wait_for_task(self):
        assert self.proc is not None
        try:
            returncode = self.proc.wait()
        finally:
            self._stop_aisbench_task()
        output = self._check_runtime_stdout()
        if returncode != 0:
            raise RuntimeError(
                f"AISBench exited with code {returncode}; log: {self.stdout_file}\n"
                f"{output[-AISBENCH_ERROR_TAIL_CHARS:]}"
            )
        self._check_runtime_error(output)
        folder = re.search(r"Current exp folder: (.*)", output)
        if folder is None:
            raise RuntimeError(f"AISBench exited without an experiment directory; log: {self.stdout_file}")
        self.exp_folder = str(self._result_path(folder.group(1)))
        result_msg = self.RESULT_MSG[self.task_type]
        results = [line for line in output.splitlines() if result_msg in line]
        if not results:
            raise RuntimeError(f"AISBench exited without a {self.task_type} result; log: {self.stdout_file}")
        self.result_line = results[-1]
        print(output, end="" if output.endswith("\n") else "\n", flush=True)

    def _check_runtime_stdout(self):
        output = self.stdout_file.read_text(encoding="utf-8", errors="replace")
        return re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", output)

    @staticmethod
    def _check_runtime_error(line):
        if "ERROR" in line:
            print(line)
            error_msg = "Some errors happened to Aisbench runtime"
            raise RuntimeError(error_msg) from None

    def _get_result_performance(self):
        result_dir = self._result_path(
            re.search(r"Performance Result files located in (.*)", self.result_line).group(1).removesuffix(".")
        )
        dataset_type = self.dataset_conf.split("/")[0]
        result_csv_file = os.path.join(result_dir, f"{dataset_type}.csv")
        result_json_file = os.path.join(result_dir, f"{dataset_type}.json")
        self.result_csv = pd.read_csv(result_csv_file, index_col=0)
        print("Getting performance results from file: ", result_json_file)
        with open(result_json_file, encoding="utf-8") as f:
            self.result_json = json.load(f)
        self.result = [self.result_csv, self.result_json]

    def _get_result_accuracy(self):
        acc_file = self._result_path(re.search(r"write csv to (.*)", self.result_line).group(1))
        df = pd.read_csv(acc_file)
        self.result = float(df.iloc[0, -1])

        if "longbenchv2" in str(self.dataset_conf):
            self.result = float(df["accuracy"].mean())
        else:
            self.result = float(df.iloc[0, -1])

    def _performance_verify(self):
        self._get_result_performance()
        if self.threshold is not None:
            output_throughput = self.result_json["Output Token Throughput"]["total"].replace("token/s", "")
            assert float(output_throughput) >= self.threshold * self.baseline, (
                "Performance verification failed. "
                f"The current Output Token Throughput is {output_throughput} token/s, "
                f"which is not greater than or equal to {self.threshold} * baseline {self.baseline}."
            )
        if self.input_throughput_threshold is not None:
            input_throughput = self.result_json["Input Token Throughput"]["total"].replace("token/s", "")
            assert float(input_throughput) >= float(self.input_throughput_threshold) * float(
                self.input_throughput_baseline
            ), (
                "Input Token verification failed. "
                f"The current Input Token Throughput is {input_throughput} token/s, "
                f"which is not greater than or equal to "
                f"{self.input_throughput_threshold} * baseline {self.input_throughput_baseline}."
            )
        if self.tpot_threshold is not None:
            tpot = float(str(self.result_csv.loc["TPOT", "Average"]).replace("ms", ""))
            assert tpot <= float(self.tpot_threshold), (
                f"TPOT verification failed. The current TPOT is {tpot} ms, "
                f"which is greater than {self.tpot_threshold} ms."
            )

    def _accuracy_verify(self):
        self._get_result_accuracy()
        acc_value = self.result
        assert self.baseline - self.threshold <= acc_value <= self.baseline + self.threshold, (
            "Accuracy verification failed. "
            f"The accuracy of {self.dataset_path} is {acc_value}, "
            f"which is not within {self.threshold} relative to baseline {self.baseline}."
        )

    def _accuracy_verify_ge(self):
        self._get_result_accuracy()
        acc_value = self.result
        # threshold widens the lower bound only (baseline - threshold); the
        # upper bound is never enforced - a result above baseline only logs a
        # re-baselining hint, per the team review decision that accuracy
        # exceeding the upper bound should not fail a case.
        lower_bound = self.baseline - self.threshold if self.threshold is not None else self.baseline
        assert acc_value >= lower_bound, (
            "Accuracy verification failed. "
            f"The accuracy of {self.dataset_path} is {acc_value}, "
            f"which is not greater than or equal to the lower bound {lower_bound}."
        )
        if self.threshold is not None and acc_value > self.baseline + self.threshold:
            logging.warning(
                "Accuracy of %s is %s, above baseline %s + threshold %s; consider re-baselining this case.",
                self.dataset_path,
                acc_value,
                self.baseline,
                self.threshold,
            )

    def _spec_decode_verify(self):
        from tools.spec_decode_metrics import (
            measure_acceptance_rate,
            validate_acceptance_rates,
        )

        _, self.result = measure_acceptance_rate(
            self.metrics_server,
            len(self.spec_decode_baseline),
            self.metrics_baseline,
        )
        validate_acceptance_rates(self.result, self.spec_decode_baseline, self.threshold)


class _MetricsServer:
    """Minimal URL adapter used by the shared speculative-decoding metrics helpers."""

    def __init__(self, host: str, port: int):
        self.host = host
        self.port = port

    def url_for(self, *parts: str) -> str:
        path = "/".join(part.strip("/") for part in parts)
        return f"http://{self.host}:{self.port}/{path}"


def run_aisbench_cases(model, port, aisbench_cases, server_args="", host_ip="localhost"):
    aisbench_results = []
    aisbench_errors = []
    total = sum(1 for c in aisbench_cases if c)
    idx = 0
    for aisbench_case in aisbench_cases:
        if not aisbench_case:
            continue
        idx += 1
        benchmark_name = aisbench_case.get("benchmark_name", "unknown")
        case_type = aisbench_case.get("case_type", "unknown")
        logging.info("=" * 60)
        logging.info("[%d/%d] Starting benchmark: %s (type=%s)", idx, total, benchmark_name, case_type)
        logging.info("=" * 60)
        try:
            with AisbenchRunner(model=model, port=port, host_ip=host_ip, aisbench_config=aisbench_case) as aisbench:
                aisbench_results.append(aisbench.result)
            logging.info("[%d/%d] Finished benchmark: %s", idx, total, benchmark_name)
        except AisbenchCleanupError:
            raise
        except Exception as e:
            aisbench_results.append("")
            aisbench_errors.append([aisbench_case, e])
            logging.error("[%d/%d] Benchmark failed: %s, reason: %s", idx, total, benchmark_name, e)
            print(e)
    for failed_case, error_info in aisbench_errors:
        error_msg = f"The following aisbench case failed: {failed_case}, reason is {error_info}"
        if server_args:
            error_msg += f"\nserver_args are {server_args}"
        logging.error(error_msg)
    assert not aisbench_errors, "some aisbench cases failed, info were shown above."
    return aisbench_results


def get_TTFT(results):
    TTFT = []
    for i in range(len(results)):
        TTFT.append(float(results[i][0].loc["TTFT", "Average"][:-3]))
    return TTFT


temp_dir = tempfile.gettempdir()


def get_lock(model_name_or_path: str | Path, cache_dir: str | None = None):
    lock_dir = cache_dir or temp_dir
    model_name_or_path = str(model_name_or_path)
    os.makedirs(os.path.dirname(lock_dir), exist_ok=True)
    model_name = model_name_or_path.replace("/", "-")
    hash_name = hashlib.sha256(model_name.encode()).hexdigest()
    # add hash to avoid conflict with old users' lock files
    lock_file_name = hash_name + model_name + ".lock"
    # mode 0o666 is required for the filelock to be shared across users
    lock = filelock.FileLock(os.path.join(lock_dir, lock_file_name), mode=0o666)
    return lock


def maybe_download_from_modelscope(
    model: str,
    repo_type: str = "model",
    revision: str | None = None,
    download_dir: str | None = None,
    ignore_patterns: str | list[str] | None = None,
    allow_patterns: list[str] | str | None = None,
) -> str:
    """
    Download model/dataset from ModelScope hub.
    Returns the path to the downloaded model, or None if the model is not
    downloaded from ModelScope.
    """
    # Use file lock to prevent multiple processes from
    # downloading the same model weights at the same time.
    with get_lock(model, download_dir):
        if not os.path.exists(model):
            model_path = snapshot_download(
                model_id=model,
                repo_type=repo_type,
                cache_dir=download_dir,
                local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
                revision=revision,
                ignore_file_pattern=ignore_patterns,
                allow_patterns=allow_patterns,
            )
        else:
            model_path = model
    return model_path

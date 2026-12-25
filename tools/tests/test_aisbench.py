import runpy
import sys
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import aisbench


@pytest.mark.parametrize("reasoning_effort", [None, "low"])
def test_request_config_reasoning_effort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reasoning_effort: str | None):
    request_conf = tmp_path / "vllm_api_general_chat.py"
    request_conf.write_text(
        "model='test',\n"
        "host_port=8000,\n"
        "host_ip='localhost',\n"
        "max_out_len=1024,\n"
        "batch_size=1,\n"
        "trust_remote_code=True,\n"
        "generation_kwargs=dict(\n"
        "    temperature=0,\n"
        "    ignore_eos=False,\n"
        "),\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(aisbench, "REQUEST_CONF_DIR", str(tmp_path))
    runner = aisbench.AisbenchRunner.__new__(aisbench.AisbenchRunner)
    runner.__dict__.update(
        model="test-model",
        port=8001,
        host_ip="localhost",
        max_out_len=65536,
        batch_size=32,
        trust_remote_code=True,
        request_conf="vllm_api_general_chat",
        top_p=None,
        top_k=None,
        seed=None,
        min_p=None,
        presence_penalty=None,
        repetition_penalty=None,
        thinking=True,
        reasoning_effort=reasoning_effort,
        task_type="accuracy",
        temperature=None,
        no_pred=False,
    )

    runner._init_request_conf()

    content = (tmp_path / "vllm_api_general_chat_custom.py").read_text(encoding="utf-8")
    assert 'chat_template_kwargs={"thinking": True}' in content
    if reasoning_effort is None:
        assert "reasoning_effort=" not in content
    else:
        assert 'reasoning_effort="low"' in content


_SYNTHETIC_TOKENID_TEMPLATE = """from ais_bench.benchmark.datasets import SyntheticDataset

synthetic_config = {
    "Type": "tokenid",
    "RequestCount": 10,
    "TrustRemoteCode": False,
    "TokenIdConfig": {
        "RequestSize": 10,
        "PrefixLen": 0,
    },
}

synthetic_datasets = [
    dict(
        abbr="synthetic",
        type=SyntheticDataset,
        config=synthetic_config,
    )
]
"""


def _make_synthetic_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, synthetic_config: dict
) -> aisbench.AisbenchRunner:
    dataset_dir = tmp_path / "synthetic"
    dataset_dir.mkdir(exist_ok=True)
    (dataset_dir / "synthetic_gen_tokenid.py").write_text(_SYNTHETIC_TOKENID_TEMPLATE, encoding="utf-8")
    monkeypatch.setattr(aisbench, "DATASET_CONF_DIR", str(tmp_path))
    runner = aisbench.AisbenchRunner.__new__(aisbench.AisbenchRunner)
    runner.__dict__.update(
        task_type="performance",
        model="deepseek-ai/DeepSeek-V4-Flash",
        dataset_conf="synthetic/synthetic_gen_tokenid",
        dataset_path=None,
        synthetic_config=synthetic_config,
        num_prompts=32,
        max_out_len=2048,
        profile_marker=None,
    )
    return runner


def test_synthetic_dataset_config_is_rendered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runner = _make_synthetic_runner(
        tmp_path,
        monkeypatch,
        {"input_len": 16384, "output_len": 2048, "num_prompts": 32},
    )

    runner._init_dataset_conf()

    content = (tmp_path / "synthetic" / "synthetic_gen_tokenid_custom.py").read_text(encoding="utf-8")
    assert "'Type': 'tokenid'" in content
    assert "'RequestCount': 32" in content
    assert "'RequestSize': 16384" in content
    assert "'PrefixLen': 0" in content
    assert content.count("synthetic_config = ") == 1
    assert "config=synthetic_config" in content
    assert "type=SyntheticDataset," in content


def test_qwen4_synthetic_ids_are_sequences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class SyntheticDataset:
        @staticmethod
        def generate_valid_random_ids(valid_indices, request_size):
            return array("q", valid_indices[:request_size])

        def __init__(self, config, model_path, trust_remote_code, **kwargs):
            assert model_path == str(tmp_path)
            assert trust_remote_code is False
            sizes = config["TokenIdConfig"]
            self.prefix = self.generate_valid_random_ids([5, 7], sizes["PrefixLen"])
            self.prompt = self.generate_valid_random_ids([5, 7], sizes["RequestSize"])

    monkeypatch.setitem(sys.modules, "ais_bench.benchmark.datasets", SimpleNamespace(SyntheticDataset=SyntheticDataset))
    runner = _make_synthetic_runner(tmp_path, monkeypatch, {"input_len": 2, "prefix_len": 0})
    runner.model = "Qwen/Qwen4-35B-A3B"
    runner.model_path = tmp_path
    runner.trust_remote_code = False
    runner._init_dataset_conf()

    config = tmp_path / "synthetic" / "synthetic_gen_tokenid_custom.py"
    dataset_config = runpy.run_path(str(config))["synthetic_datasets"][0]
    assert dataset_config.pop("type") == "tools.aisbench.build_qwen4_synthetic_dataset"
    dataset = aisbench.build_qwen4_synthetic_dataset(**dataset_config)
    assert dataset.prefix == []
    assert dataset.prompt == [5, 7]
    assert SyntheticDataset.generate_valid_random_ids([5], 1).tolist() == [5]


@pytest.mark.parametrize(
    "override, match",
    [
        ({"output_len": 1024}, "output_len"),
        ({"input_len": 0}, "input_len"),
        ({"prefix_len": 16385}, "prefix_len"),
        ({"seed": 42}, "seed"),
    ],
)
def test_synthetic_dataset_config_rejects_invalid_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: dict, match: str
):
    synthetic_config = {"input_len": 16384, "output_len": 2048, "num_prompts": 32}
    synthetic_config.update(override)
    runner = _make_synthetic_runner(tmp_path, monkeypatch, synthetic_config)

    with pytest.raises(ValueError, match=match):
        runner._init_dataset_conf()


def test_synthetic_dataset_skips_dataset_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls = []

    def fake_download(repo, repo_type="model", **kwargs):
        calls.append((repo, repo_type))
        return repo

    monkeypatch.setattr(aisbench, "maybe_download_from_modelscope", fake_download)
    for method_name in (
        "_prepare_profiling",
        "_init_dataset_conf",
        "_init_request_conf",
        "_run_aisbench_task",
        "_wait_for_task",
    ):
        monkeypatch.setattr(aisbench.AisbenchRunner, method_name, lambda self: None)
    monkeypatch.setattr(aisbench.AisbenchRunner, "_start_profiling", lambda self: None)

    config = dict(
        case_type="performance",
        benchmark_name="random_16k_2k",
        dataset_conf="synthetic/synthetic_gen_tokenid",
        synthetic_config={"input_len": 16384, "output_len": 2048, "num_prompts": 32},
        request_conf="vllm_api_stream_chat",
        model_path=str(tmp_path),
        num_prompts=32,
        max_out_len=2048,
        batch_size=8,
        request_rate=0,
    )

    runner = aisbench.AisbenchRunner("vllm-ascend/model", 8000, config, verify=False)

    assert runner.dataset_path is None
    assert calls == []

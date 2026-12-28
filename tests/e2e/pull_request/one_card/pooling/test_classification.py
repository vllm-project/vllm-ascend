from pathlib import Path

import huggingface_hub
import torch
from modelscope import snapshot_download  # type: ignore[import-untyped]
from transformers import AutoModelForSequenceClassification

from tests.e2e.conftest import (
    HfRunner,
    VllmRunner,
    wait_until_npu_memory_free,
)
from tests.e2e.pull_request.utils import golden_reference


@wait_until_npu_memory_free(target_free_percentage=0.7)
def test_qwen_pooling_classify_correctness(tmp_path: Path) -> None:
    model = "Howeee/Qwen2.5-1.5B-apeach"
    model_name = snapshot_download(
        model,
        local_files_only=huggingface_hub.constants.HF_HUB_OFFLINE,
    )

    prompts = [
        "Hello, my name is",
        "The president of the United States is",
        "The capital of France is",
        "The future of AI is what",
    ]

    def classify_reference():
        with HfRunner(model_name, dtype="float32", auto_cls=AutoModelForSequenceClassification) as hf_runner:
            return hf_runner.classify(prompts)

    inputs = dict(model=model, prompts=prompts, dtype="float32")
    with golden_reference("qwen_apeach_classify", tmp_path, inputs, classify_reference) as hf_outputs:
        with VllmRunner(
            model_name,
            runner="pooling",
            max_model_len=None,
            max_num_seqs=len(prompts),
            cudagraph_capture_sizes=[4],
        ) as vllm_runner:
            vllm_outputs = vllm_runner.classify(prompts)

        assert len(hf_outputs) == len(vllm_outputs) == len(prompts)
        for expected, actual in zip(hf_outputs, vllm_outputs):
            assert len(expected) == len(actual) > 0
            assert torch.allclose(torch.tensor(expected), torch.tensor(actual), rtol=1e-2)

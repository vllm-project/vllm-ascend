from __future__ import annotations

import os

from tests.e2e.pull_request.one_card.model_runner_v2.utils import (
    calculate_acceptance_per_pos as calculate_acceptance_per_pos,
)

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

MODELS = {
    "eagle3": {
        "main": "Qwen/Qwen3-8B",
        "spec": "RedHatAI/Qwen3-8B-speculator.eagle3",
    },
}

DFLASH = {
    "dflash": {
        "main": "Qwen/Qwen3-8B",
        "spec": "z-lab/Qwen3-8B-DFlash-b16",
    }
}

DSPARK = {
    "dspark": {
        "main": "Qwen/Qwen3-8B",
        "spec": "deepseek-ai/dspark_qwen3_8b_block7",
    }
}

BASELINES = {
    "eagle": [0.74, 0.44, 0.29],
    "eagle3": [0.68, 0.40, 0.18],
    "dflash": [0.60, 0.50, 0.30, 0.20, 0.20, 0.10, 0.00, 0.00],
    "dspark": [1.0, 0.8, 0.6, 0.6, 0.6, 0.6, 0.6],
}


def eagle_model_name():
    return "vllm-ascend/EAGLE-LLaMA3.1-Instruct-8B"


def eagle3_model_name():
    return "vllm-ascend/EAGLE3-LLaMA3.1-Instruct-8B"


def vl_eagle3_model_name():
    return "MNN/Qwen3-VL-8B-Instruct-Eagle3"

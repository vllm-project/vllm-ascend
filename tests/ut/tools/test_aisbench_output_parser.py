# Copyright (c) 2026 vLLM Ascend contributors.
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

from __future__ import annotations

import io
import json
import zipfile

from tools.aisbench_output_parser import parse_aisbench_archive
from tools.performance_results import enrich_with_raw_aisbench


def _build_aisbench_artifact() -> bytes:
    buffer = io.BytesIO()
    base = "aisbench_runs/Qwen3.5-397B-A17B-w4a8-mtp__perf/20260101_000000"
    config = """models=[
    dict(model='Eco-Tech/Qwen3.5-397B-A17B-w4a8-mtp', batch_size=64, max_out_len=1500, request_rate=0),
]
datasets=[
    dict(path='/root/.cache/modelscope/hub/datasets/vllm-ascend/GSM8K-in3500-bs8000-qwen3'),
]
"""
    performance = {
        "Benchmark Duration": {"total": "244197.3482 ms"},
        "Total Requests": {"total": 256},
        "Failed Requests": {"total": 0},
        "Success Requests": {"total": 256},
        "Concurrency": {"total": 62.3385},
        "Max Concurrency": {"total": 64},
        "Request Throughput": {"total": "1.0483 req/s"},
        "Total Input Tokens": {"total": 896721},
        "Total Generated Tokens": {"total": 384000},
        "Input Token Throughput": {"total": "3672.116 token/s"},
        "Output Token Throughput": {"total": "1572.4986 token/s"},
        "Total Token Throughput": {"total": "5244.6147 token/s"},
    }
    csv_text = """Performance Parameters,Stage,Average,Min,Max,Median,P75,P90,P99,N
TTFT,total,3619.1 ms,861.7 ms,16197.3 ms,2219.5 ms,3467.1 ms,10796.5 ms,16182.5 ms,256
TPOT,total,37.3 ms,20.7 ms,54.4 ms,38.1 ms,41.3 ms,44.7 ms,50.3 ms,256
InputTokens,total,3502.8164,3129.0,3604.0,3510.0,3510.0,3510.0,3510.0,256
OutputTokens,total,1500.0,1500.0,1500.0,1500.0,1500.0,1500.0,1500.0,256
"""
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(f"{base}/configs/20260101_000000_1.py", config)
        archive.writestr(
            f"{base}/performances/vllm-api-stream-chat/gsm8k.json",
            json.dumps(performance),
        )
        archive.writestr(f"{base}/performances/vllm-api-stream-chat/gsm8k.csv", csv_text)
    return buffer.getvalue()


def test_parse_aisbench_archive_extracts_latency_and_concurrency():
    records = parse_aisbench_archive(_build_aisbench_artifact())

    assert len(records) == 1
    record = records[0]
    assert record["model"] == "Eco-Tech/Qwen3.5-397B-A17B-w4a8-mtp"
    assert record["task"] == "GSM8K-in3500-bs8000-qwen3"
    assert record["metrics"]["concurrency"] == {"average": 62.3385, "max": 64.0}
    assert record["metrics"]["ttft_ms"]["median"] == 2219.5
    assert record["metrics"]["ttft_ms"]["p99"] == 16182.5
    assert record["metrics"]["tpot_ms"]["median"] == 38.1
    assert record["metrics"]["input_tokens"]["average"] == 3502.8164
    assert record["metrics"]["output_tokens"]["average"] == 1500.0


def test_enrich_with_raw_aisbench_matches_model_and_task_basename():
    records = parse_aisbench_archive(_build_aisbench_artifact())
    observation = {
        "model": "Eco-Tech/Qwen3.5-397B-A17B-w4a8-mtp",
        "task": "GSM8K-in3500-bs8000-qwen3",
        "test_input": {"max_out_len": 1500, "batch_size": 64, "request_rate": 0},
    }

    enriched = enrich_with_raw_aisbench([observation], records)

    assert enriched[0]["aisbench"]["ttft_ms"]["p99"] == 16182.5
    assert enriched[0]["aisbench"]["concurrency"]["max"] == 64.0

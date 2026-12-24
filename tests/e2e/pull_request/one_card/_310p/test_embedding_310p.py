#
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
# Adapted from vllm/tests/basic_correctness/test_basic_correctness.py
#
import pytest
import torch
import torch_npu
from modelscope import snapshot_download  # type: ignore[import-untyped]

from tests.e2e.conftest import HfRunner, VllmRunner, wait_until_npu_memory_free
from tests.e2e.utils import check_embeddings_close
from vllm_ascend._310p.ops.vocab_parallel_embedding import _make_nz_lookup
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

MODELS = [
    "Qwen/Qwen3-Embedding-0.6B",  # lasttoken
    "intfloat/multilingual-e5-small",  # mean_tokens
]


@pytest.mark.parametrize("model", MODELS)
def test_embed_models_correctness(model: str):
    queries = ["What is the capital of China?", "Explain gravity"]

    model_name = snapshot_download(model)
    with VllmRunner(
        model_name,
        runner="pooling",
        max_model_len=512,
        enforce_eager=True,
        dtype="float16",
        gpu_memory_utilization=0.6,
    ) as vllm_runner:
        vllm_outputs = vllm_runner.embed(queries)

    with HfRunner(
        model_name,
        dtype="float16",
        is_sentence_transformer=True,
    ) as hf_runner:
        hf_outputs = hf_runner.encode(queries)

    check_embeddings_close(
        embeddings_0_lst=hf_outputs,
        embeddings_1_lst=vllm_outputs,
        name_0="hf",
        name_1="vllm",
        tol=1e-2,
    )


@wait_until_npu_memory_free(target_free_percentage=0.7)
def test_qwen3_vl_embedding_pooling():
    """Verify Qwen3-VL-Embedding pooling execution on 310P.

    Pooling models run on Model Runner V2, so this exercises the decoder
    pooling path next to the encoder-only models above.
    """
    queries = [
        "The capital of China is Beijing.",
        "Gravity is a force that attracts two bodies towards each other.",
    ]
    model_name = snapshot_download("Qwen/Qwen3-VL-Embedding-2B")

    with VllmRunner(
        model_name,
        runner="pooling",
        max_model_len=1024,
        dtype="float16",
        gpu_memory_utilization=0.6,
        compilation_config={"cudagraph_capture_sizes": [1024, 512]},
        additional_config={"ascend_compilation_config": {"fuse_norm_quant": False}},
    ) as vllm_runner:
        outputs = vllm_runner.embed(queries)

    assert len(outputs) == len(queries)
    assert all(embedding for embedding in outputs)


def test_bge_m3_correctness():
    queries = ["What is the capital of China?", "Explain gravity"]

    model_name = snapshot_download("BAAI/bge-m3")
    with VllmRunner(
        model_name,
        runner="pooling",
        max_model_len=1024,
        dtype="float16",
        cudagraph_capture_sizes=[512, 1024],
        additional_config={"ascend_compilation_config": {"fuse_norm_quant": False}},
    ) as vllm_aclgraph_runner:
        vllm_aclgraph_outputs = vllm_aclgraph_runner.embed(queries)

    with VllmRunner(
        model_name,
        runner="pooling",
        max_model_len=1024,
        dtype="float16",
        enforce_eager=True,
    ) as vllm_runner:
        vllm_eager_outputs = vllm_runner.embed(queries)

    with HfRunner(
        model_name,
        dtype="float16",
        is_sentence_transformer=True,
    ) as hf_runner:
        hf_outputs = hf_runner.encode(queries)

    check_embeddings_close(
        embeddings_0_lst=hf_outputs,
        embeddings_1_lst=vllm_eager_outputs,
        name_0="hf",
        name_1="vllm",
        tol=1e-2,
    )

    check_embeddings_close(
        embeddings_0_lst=vllm_eager_outputs,
        embeddings_1_lst=vllm_aclgraph_outputs,
        name_0="eager",
        name_1="aclgraph",
        tol=1e-2,
    )


@torch.inference_mode()
def test_nz_lookup_peak_and_graph_replay():
    torch.npu.config.allow_internal_format = True
    torch.npu.set_compile_mode(jit_compile=False)
    weight = torch.randn(8192, 2048, device="npu", dtype=torch.float16)
    nz = torch_npu.npu_format_cast(weight, ACL_FORMAT_FRACTAL_NZ)
    lookup = _make_nz_lookup(nz)
    assert lookup is not None
    assert lookup.blocks.data_ptr() == nz.data_ptr()

    ids = torch.arange(1024, device="npu", dtype=torch.int64)
    expected = torch.nn.functional.embedding(ids, weight)
    lookup(ids)
    torch.npu.synchronize()
    before = torch.npu.memory_allocated()
    torch.npu.reset_peak_memory_stats()
    actual = lookup(ids)
    torch.npu.synchronize()
    # Allow index buffers and allocator rounding, but no second output-sized copy.
    assert torch.npu.max_memory_allocated() - before < 2 * actual.nbytes
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = lookup(ids)
    ids.copy_(ids.flip(0))
    graph.replay()
    torch.testing.assert_close(output, expected.flip(0), atol=0, rtol=0)

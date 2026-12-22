#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
#
"""MLA context parallelism with speculative decoding, Q replication, KV pool and PD."""

import json
import os
from contextlib import ExitStack
from typing import Any
from unittest.mock import patch

import pytest
from vllm.utils.network_utils import get_open_ports_list
from vllm.v1.metrics.reader import Counter

from tests.e2e.common.cp_test_utils import (
    CPTopologyProbe,
    MooncakeReadTracker,
    check_cp_accuracy,
    check_cp_scheduling_and_cache,
    check_mooncake_pd_transfer,
)
from tests.e2e.common.kv_pool.config import MemcacheKVPoolConfig
from tests.e2e.common.multi_node.utils import get_available_port
from tests.e2e.common.single_node.kv_pool_runtime import SingleNodeMemcacheManager
from tests.e2e.conftest import RemotePDServer, VllmRunner, wait_until_npu_memory_free

MTP_MODEL = "wemaster/deepseek_mtp_main_random_bf16"
MTP_PROMPTS = [
    "The capital of France is",
    "Hello, my name is Tom, I am",
    "The president of United States is",
]
# The random MTP model provides an output-consistency baseline, not semantic accuracy.
MTP_GOLDENS = [
    "The capital of France is Salmonella团团 elsewhereッγκ",
    "Hello, my name is Tom, I amEiSlowukt Analysis sprouts",
    "The president of United States is Salmonella团团 elsewhereッγκ",
]

MLA_MODEL = "deepseek-ai/DeepSeek-V2-Lite"
MLA_BLOCK_SIZE = 128
DCP_ONLY_SIZE = 2
MLA_PROMPTS = [
    "The capital of France is",
    "Explain how context parallel attention works. " * 40,
    "A computer scientist studies algorithms. " * 70,
]
# Greedy BF16 reference on A3 with TP2, CP and Q replication disabled.
MLA_GOLDENS = [
    MLA_PROMPTS[0] + " Paris.\nThe currency of France is the Euro.\nThe languages spoken in",
    MLA_PROMPTS[1] + "\n\n## 1. Introduction\n\nThe ability to understand and use language",
    MLA_PROMPTS[2] + "\n\n## 1.1.1.1.1.1.",
]


def _check_mtp_accuracy(runner: VllmRunner) -> tuple[str, ...]:
    return check_cp_accuracy(
        runner,
        prompts=MTP_PROMPTS,
        max_tokens=32,
        output_prefix_tokens=5,
        expected=(MTP_GOLDENS,),
    )


def _check_mla_accuracy(runner: VllmRunner) -> tuple[str, ...]:
    return check_cp_accuracy(runner, prompts=MLA_PROMPTS, max_tokens=16, expected=(MLA_GOLDENS,))


def _counter_value(runner: VllmRunner, name: str) -> int:
    return sum(
        metric.value for metric in runner.model.get_metrics() if isinstance(metric, Counter) and metric.name == name
    )


# The static coverage report reads literal arguments on function decorators.
@pytest.mark.e2e_model("wemaster/deepseek_mtp_main_random_bf16")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="mtp,chunked_prefill",
    parallel="TP,PCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "HCCL_BUFFSIZE": "1024",
    },
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_mtp_mla_spec_decode_with_pcp() -> None:
    """Verify MRV2 MTP MLA PCP output consistency against its reference golden."""
    with VllmRunner(
        MTP_MODEL,
        tensor_parallel_size=2,
        prefill_context_parallel_size=2,
        max_model_len=1024,
        max_num_batched_tokens=64,
        max_num_seqs=4,
        disable_log_stats=False,
        distributed_executor_backend="mp",
        enable_chunked_prefill=True,
        seed=0,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4, 8]},
        speculative_config={"method": "mtp", "num_speculative_tokens": 3},
    ) as runner:
        drafts = "vllm:spec_decode_num_drafts"
        before = _counter_value(runner, drafts)
        _check_mtp_accuracy(runner)
        # A random MTP head can propose drafts without accepting any.
        assert _counter_value(runner, drafts) > before, "No MTP drafts proposed during generation"


class MLACPProbe(CPTopologyProbe):
    """Inspect the MLA implementation selected on each worker."""

    def _mla_layers(self) -> list[Any]:
        config = self.model_runner.vllm_config
        # The MLA wrapper and its attention layer can expose the same backend.
        implementations = {}
        for layer in config.compilation_config.static_forward_context.values():
            impl = getattr(layer, "impl", None)
            if impl is not None and hasattr(impl, "dcp_q_replicate_enabled"):
                implementations[id(impl)] = impl
        assert len(implementations) == config.model_config.hf_text_config.num_hidden_layers
        return list(implementations.values())

    def check_dcp_q_replication(self) -> None:
        assert all(impl.dcp_q_replicate_enabled is True for impl in self._mla_layers())

    def get_mla_cp_topology(self) -> dict[str, list[int] | int]:
        groups = self.get_cp_topology()
        for impl in self._mla_layers():
            assert impl.dcp_group.ranks == groups["dcp"]
            assert not impl.dcp_q_replicate_enabled
        return groups


@pytest.mark.e2e_model("deepseek-ai/DeepSeek-V2-Lite")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="chunked_prefill,prefix_caching",
    parallel="TP,DCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@patch.dict(
    os.environ,
    {"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_mla_dcp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MLA DCP with Q replication and prefix reuse on one engine."""
    monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    with VllmRunner(
        MLA_MODEL,
        dtype="bfloat16",
        tensor_parallel_size=2,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=DCP_ONLY_SIZE,
        dcp_q_replicate=True,
        worker_extension_cls=f"{__name__}.MLACPProbe",
        max_model_len=2048,
        max_num_seqs=4,
        max_num_batched_tokens=128,
        block_size=MLA_BLOCK_SIZE,
        disable_log_stats=False,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        cp_kv_cache_interleave_size=1,
        additional_config={"enable_mlapo": False},
        seed=0,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]},
    ) as runner:
        runner.model.collective_rpc("check_dcp_q_replication")

        cold = _check_mla_accuracy(runner)
        hits = "vllm:prefix_cache_hits"
        before = _counter_value(runner, hits)
        warm = _check_mla_accuracy(runner)
        assert warm == cold, "MLA outputs changed on the repeated DCP batch"
        # APC reuses full virtual blocks, leaving at least the last prompt token for computation.
        block = MLA_BLOCK_SIZE * DCP_ONLY_SIZE
        tokenizer = runner.model.get_tokenizer()
        expected = sum((len(tokenizer.encode(p)) - 1) // block * block for p in MLA_PROMPTS)
        actual = _counter_value(runner, hits) - before
        assert actual == expected > 0, f"DCP prefix cache hits: {actual=}, {expected=}"


def _mla_pool(stack: ExitStack) -> dict:
    meta_port, store_port = get_open_ports_list(2)
    config = MemcacheKVPoolConfig(
        meta_service_port=meta_port,
        config_store_port=store_port,
        standalone_dram_size="20GB",
        config={
            "meta": {"ock.mmc.log_level": "error"},
            "local": {
                "ock.mmc.log_level": "error",
                "ock.mmc.local_service.world_size": 256,
                "ock.mmc.local_service.protocol": "device_sdma",
                "ock.mmc.local_service.dram.size": "5GB",
            },
        },
    )
    pool = stack.enter_context(SingleNodeMemcacheManager(config, "mla_pcp2_dcp2"))
    stack.enter_context(patch.dict(os.environ, pool.server_envs))
    return {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"backend": "memcache", "lookup_rpc_port": "1", "use_layerwise": False},
    }


@pytest.mark.e2e_model("deepseek-ai/DeepSeek-V2-Lite")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="chunked_prefill,prefix_caching,mixed_lengths",
    parallel="TP,PCP,DCP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_and_piecewise,full_decode_only",
)
@pytest.mark.parametrize(
    "dcp,graph_mode,use_pool",
    [
        pytest.param(2, "FULL_AND_PIECEWISE", True, id="pcp2-dcp2-pool"),
        pytest.param(4, "FULL_DECODE_ONLY", False, id="pcp2-dcp4"),
    ],
)
@patch.dict(os.environ, {"VLLM_WORKER_MULTIPROC_METHOD": "spawn", "HCCL_BUFFSIZE": "1024"})
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_mla_pcp_dcp(monkeypatch: pytest.MonkeyPatch, dcp: int, graph_mode: str, use_pool: bool) -> None:
    """M3 keeps TP-local heads, M4 gathers distinct heads across TP."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    piecewise = graph_mode == "FULL_AND_PIECEWISE"
    with ExitStack() as stack:
        transfer = _mla_pool(stack) if use_pool else None
        runner = stack.enter_context(
            VllmRunner(
                MLA_MODEL,
                dtype="bfloat16",
                tensor_parallel_size=2,
                prefill_context_parallel_size=2,
                decode_context_parallel_size=dcp,
                dcp_q_replicate=False,
                worker_extension_cls=f"{__name__}.MLACPProbe",
                max_model_len=4096,
                max_num_seqs=4,
                max_num_batched_tokens=512,
                block_size=MLA_BLOCK_SIZE,
                cp_kv_cache_interleave_size=MLA_BLOCK_SIZE,
                disable_log_stats=False,
                enable_logging_iteration_details=True,
                cudagraph_metrics=True,
                enable_chunked_prefill=True,
                enable_prefix_caching=True,
                kv_transfer_config=transfer,
                additional_config={"enable_mlapo": False},
                seed=0,
                compilation_config={
                    "cudagraph_mode": graph_mode,
                    "cudagraph_capture_sizes": [1, 2, 4, 256, 512] if piecewise else [1, 2, 4],
                },
            )
        )
        states = runner.model.collective_rpc("get_mla_cp_topology")
        pcp_groups = [[0, 2], [1, 3]] * 2
        assert [s["tp"] for s in states] == [[0, 1], [0, 1], [2, 3], [2, 3]]
        assert [s["pcp"] for s in states] == pcp_groups
        assert [s["dcp"] for s in states] == (pcp_groups if dcp == 2 else [[0, 1, 2, 3]] * 4)
        assert all(s["interleave"] == MLA_BLOCK_SIZE for s in states)
        _check_mla_accuracy(runner)
        check_cp_scheduling_and_cache(
            runner, virtual_block_size=MLA_BLOCK_SIZE * dcp, use_pool=use_pool, piecewise=piecewise
        )


class _MLAPDServer(RemotePDServer):
    def __init__(self, *args, **kwargs):
        self.reads = MooncakeReadTracker(dcp_size=DCP_ONLY_SIZE, interleave=MLA_BLOCK_SIZE)
        try:
            super().__init__(*args, **kwargs)
        except BaseException:
            # A failure while starting D happens before the context manager can stop P.
            self._terminate_server()
            raise

    def _read_output(self, pipe, prefix):
        with pipe:
            for line in pipe:
                if prefix.strip() == "[PD_1]":
                    self.reads.record(line)
                print(f"{prefix}: {line}", end="")


def _mla_pd_ports() -> tuple[int, int, int, int]:
    # Each two-rank engine needs three consecutive KV ports (two workers and a scheduler).
    ports = []
    start = 26770
    while len(ports) < 8:
        port = get_available_port(start, 28000, host="0.0.0.0")
        if port != start:
            ports.clear()
        ports.append(port)
        start = port + 1
    return ports[0], ports[3], ports[6], ports[7]


def _mla_pd_args(port: int, kv_port: int, *, producer: bool) -> list[str]:
    prefill = {"tp_size": 1, "pcp_size": 2, "dcp_size": 1, "dp_size": 1}
    decode = {"tp_size": 2, "pcp_size": 1, "dcp_size": DCP_ONLY_SIZE, "dp_size": 1}
    parallel = prefill if producer else decode
    transfer = {
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_producer" if producer else "kv_consumer",
        "kv_port": kv_port,
        "kv_load_failure_policy": "fail",
        "kv_connector_extra_config": {"prefill": prefill, "decode": decode},
    }
    return [
        MLA_MODEL,
        "--port",
        str(port),
        "--trust-remote-code",
        "--dtype",
        "bfloat16",
        "--tensor-parallel-size",
        str(parallel["tp_size"]),
        "--prefill-context-parallel-size",
        str(parallel["pcp_size"]),
        "--decode-context-parallel-size",
        str(parallel["dcp_size"]),
        "--block-size",
        str(MLA_BLOCK_SIZE),
        "--cp-kv-cache-interleave-size",
        str(MLA_BLOCK_SIZE),
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "512",
        "--max-num-seqs",
        "4",
        "--seed",
        "0",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--additional-config",
        json.dumps({"enable_mlapo": False}),
        "--compilation-config",
        json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]}),
        "--kv-transfer-config",
        json.dumps(transfer),
    ]


@pytest.mark.e2e_model("deepseek-ai/DeepSeek-V2-Lite")
@pytest.mark.e2e_coverage(
    arch="moe",
    feature="chunked_prefill,prefix_caching",
    parallel="TP,PCP,DCP",
    deploy="pd_disaggregation",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free(target_free_percentage=0.8)
def test_mla_pcp_dcp_pd(monkeypatch: pytest.MonkeyPatch) -> None:
    """M5 transfers replicated KV from a PCP2 producer to a DCP2 consumer."""
    monkeypatch.delenv("VLLM_DCP_Q_REPLICATE", raising=False)
    p_kv, d_kv, p_port, d_port = _mla_pd_ports()
    servers = [_mla_pd_args(p_port, p_kv, producer=True), _mla_pd_args(d_port, d_kv, producer=False)]
    env = {"LD_LIBRARY_PATH": f"/usr/local/lib:{os.environ.get('LD_LIBRARY_PATH', '')}", "VLLM_LOGGING_LEVEL": "INFO"}
    with _MLAPDServer(servers, env_dict=env) as server:
        check_mooncake_pd_transfer(
            MLA_MODEL,
            f"http://127.0.0.1:{p_port}",
            f"http://127.0.0.1:{d_port}",
            reads=server.reads,
            golden_prompts=MLA_PROMPTS,
            expected=MLA_GOLDENS,
            # Keep the 281-token shape with a prompt stable under single-request decoding.
            transfer_prompts=[MLA_PROMPTS[0], "We study efficient attention for long sequences. " * 35, MLA_PROMPTS[2]],
            max_tokens=16,
        )

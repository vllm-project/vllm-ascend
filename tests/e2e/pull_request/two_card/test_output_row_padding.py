# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.multiprocessing as mp
import torch_npu  # noqa: F401
from torch.fx.experimental.proxy_tensor import make_fx
from vllm.compilation.passes.inductor_pass import pass_context
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.config.utils import Range
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.triton_utils import HAS_TRITON
from vllm.utils.network_utils import get_open_port

from vllm_ascend.ascend_config import get_ascend_config, init_ascend_config
from vllm_ascend.compilation.compiler_interface import AscendCompiler
from vllm_ascend.compilation.graph_fusion_pass_manager import GraphFusionPassManager
from vllm_ascend.compilation.passes.output_row_padding import OutputRowPaddingPass
from vllm_ascend.ops.triton import pad_rows
from vllm_ascend.utils import COMPILATION_PASS_KEY

_WORLD_SIZE = 2
_INPUT_ROWS = 2
_OUTPUT_ROWS = 16
_HIDDEN_SIZE = 6144


@torch.library.custom_op("row_padding_npu_test::write_output", mutates_args=("output",))
def _write_output(x: torch.Tensor, output: torch.Tensor) -> None:
    output.copy_(x)


@_write_output.register_fake
def _write_output_fake(x, output):
    return None


def _check_output(fn, value, expected):
    kernel = pad_rows._pad_rows_kernel
    with patch.object(kernel, "run", wraps=kernel.run) as launched:
        actual = fn(value)
    equal = torch.equal(actual.cpu().view(torch.int16), expected.view(torch.int16))
    flag = torch.tensor(int(equal and launched.call_count == 1), device=value.device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    assert flag.item() == 1, (equal, launched.call_count)


def _worker(rank, port, cache_dir):
    """Exercise the same opaque-output shape as the Attention call site."""
    torch.npu.set_device(rank)
    cfg = VllmConfig()
    cfg.additional_config = {
        "ascend_compilation_config": {
            "fuse_norm_quant": False,
            "fuse_qknorm_rope": False,
            "fuse_muls_add": False,
        }
    }
    with torch.inference_mode(), set_current_vllm_config(cfg):
        init_ascend_config(cfg)
        cfg.parallel_config.tensor_parallel_size = _WORLD_SIZE
        init_distributed_environment(
            _WORLD_SIZE, rank, f"tcp://127.0.0.1:{port}", rank, "hccl", timeout=timedelta(seconds=90)
        )
        try:
            initialize_model_parallel(tensor_model_parallel_size=_WORLD_SIZE, backend="hccl")
            cfg.model_config = SimpleNamespace(
                dtype=torch.bfloat16, is_moe=False, hf_text_config=SimpleNamespace(model_type="deepseek_v2")
            )
            group = get_tp_group()
            manager = GraphFusionPassManager()
            manager.configure(cfg)
            row_pass = next(p for p in manager.passes if isinstance(p, OutputRowPaddingPass))
            compiler = AscendCompiler()
            assert compiler.compile_factors(cfg)["enable_npugraph_ex"]
            compiler.initialize_cache(str(Path(cache_dir) / str(rank)))

            def original(x):
                output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
                _write_output(x, output)
                output = output.detach().reshape(-1, x.shape[1])
                padded = torch.nn.functional.pad(output, (0, 0, 0, _OUTPUT_ROWS - _INPUT_ROWS))
                return torch.ops.vllm.reduce_scatter.default(padded, 0, _WORLD_SIZE, group.unique_name)

            host = torch.arange(_INPUT_ROWS * _HIDDEN_SIZE).reshape(_INPUT_ROWS, _HIDDEN_SIZE) % 7
            value = (host + rank).to(torch.bfloat16).to(f"npu:{rank}")
            graph = make_fx(original, tracing_mode="fake")(value)
            with (
                pass_context(Range(1, _OUTPUT_ROWS)),
                patch.object(get_ascend_config().ascend_compilation_config, "enable_npugraph_ex", False),
            ):
                ordinary, _ = compiler.compile(graph, [value], {COMPILATION_PASS_KEY: manager}, Range(1, _OUTPUT_ROWS))
            assert row_pass.matched_count == 1
            compiled, handle = compiler.compile(graph, [value], {}, Range(1, _OUTPUT_ROWS), key="bf16")
            assert handle is not None
            missing = str(Path(cache_dir) / str(rank) / "missing-bf16")
            restored = compiler.load(("bf16", missing), graph, [value], 0, Range(1, _OUTPUT_ROWS))
            total = (host * _WORLD_SIZE + 1).to(torch.bfloat16)
            expected = torch.nn.functional.pad(total, (0, 0, 0, _OUTPUT_ROWS - _INPUT_ROWS))
            for fn in (ordinary, compiled, restored):
                _check_output(fn, value, expected.chunk(_WORLD_SIZE)[rank])
            captured_graph = torch.npu.NPUGraph()
            with torch.npu.graph(captured_graph):
                captured = compiled(value)
            value.add_(3)
            captured_graph.replay()
            expected = torch.nn.functional.pad(total + 3 * _WORLD_SIZE, (0, 0, 0, _OUTPUT_ROWS - _INPUT_ROWS))
            torch.testing.assert_close(captured.cpu(), expected.chunk(_WORLD_SIZE)[rank], rtol=0, atol=0)

            value = value.to(torch.float16)
            graph = make_fx(original, tracing_mode="fake")(value)
            compiled, _ = compiler.compile(graph, [value], {}, Range(1, _OUTPUT_ROWS), key="fp16")
            _check_output(compiled, value, expected.to(torch.float16).chunk(_WORLD_SIZE)[rank])
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


@pytest.mark.skipif(not HAS_TRITON or torch.npu.device_count() < _WORLD_SIZE, reason="requires Triton and two NPUs")
def test_output_row_padding_pattern(tmp_path):
    mp.spawn(_worker, args=(get_open_port(), str(tmp_path)), nprocs=_WORLD_SIZE, join=True)

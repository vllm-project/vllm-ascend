# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for W2A8 graph memory gating, DSA KV dtype, and DSV4 native ops."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from vllm.config import CompilationMode, CUDAGraphMode

from tests.ut.base import TestBase
from vllm_ascend.attention.dsa_attn_kv_plan import get_dsv4_attn_kv_dtype
from vllm_ascend.models.deepseek_v4 import native_ops
from vllm_ascend.worker.v2.graph_memory import (
    W2A8_MAX_GRAPH_MEMORY_RESERVE_BYTES,
    W2A8_MIN_GRAPH_MEMORY_RESERVE_BYTES,
    estimate_w2a8_decode_graph_reserve,
    supports_w2a8_graph_memory_profile,
    uses_w2a8_decode_graph_reserve,
)


class TestW2A8WorkerAndAuxiliary(TestBase):
    def test_graph_memory_gating_and_reserve_bounds(self):
        def make_runner(
            *,
            w2a8=True,
            eager=False,
            cg_mode=CUDAGraphMode.FULL_DECODE_ONLY,
            kv_bytes=None,
            kv_transfer=None,
            capture_sizes=(1, 2, 4, 8),
        ):
            parallel = NS(
                pipeline_parallel_size=1,
                data_parallel_size=1,
                prefill_context_parallel_size=1,
                decode_context_parallel_size=1,
                enable_eplb=False,
            )
            finegrained = NS(
                lmhead_tensor_parallel_size=1,
                oproj_tensor_parallel_size=1,
                mlp_tensor_parallel_size=1,
            )
            compilation = NS(
                mode=CompilationMode.NONE,
                cudagraph_mode=cg_mode,
                decode_cudagraph_capture_request_sizes=capture_sizes,
            )
            return NS(
                vllm_config=NS(
                    quant_config=NS(quant_description={"model_quant_type": "W2A8" if w2a8 else "W8A8"}),
                    parallel_config=parallel,
                    speculative_config=None,
                    lora_config=None,
                    kv_transfer_config=kv_transfer,
                ),
                model_config=NS(enforce_eager=eager, hf_text_config=NS(model_type="deepseek_v4")),
                compilation_config=compilation,
                cache_config=NS(kv_cache_memory_bytes=kv_bytes),
                cudagraph_manager=None,
                ascend_config=NS(
                    finegrained_tp_config=finegrained,
                    sparse_kv_offload_config=NS(enabled=False),
                    multistream_dsv4_dsa_overlap=False,
                    dump_config_path=None,
                ),
            )

        with patch(
            "vllm_ascend.worker.v2.graph_memory.breakable_cudagraph.is_breakable_cudagraph_enabled", return_value=False
        ):
            self.assertTrue(supports_w2a8_graph_memory_profile(make_runner()))
            self.assertFalse(supports_w2a8_graph_memory_profile(make_runner(w2a8=False)))
            self.assertFalse(supports_w2a8_graph_memory_profile(make_runner(eager=True)))
            self.assertFalse(supports_w2a8_graph_memory_profile(make_runner(cg_mode=CUDAGraphMode.NONE)))
            self.assertFalse(supports_w2a8_graph_memory_profile(make_runner(kv_bytes=1 << 30)))
            self.assertFalse(supports_w2a8_graph_memory_profile(make_runner(kv_transfer=object())))

        self.assertTrue(uses_w2a8_decode_graph_reserve(make_runner(kv_transfer=object())))
        self.assertFalse(uses_w2a8_decode_graph_reserve(make_runner(w2a8=False)))
        self.assertEqual(
            estimate_w2a8_decode_graph_reserve(make_runner(capture_sizes=())), W2A8_MIN_GRAPH_MEMORY_RESERVE_BYTES
        )
        self.assertEqual(
            estimate_w2a8_decode_graph_reserve(make_runner(capture_sizes=tuple(range(100)))),
            W2A8_MAX_GRAPH_MEMORY_RESERVE_BYTES,
        )

    def test_get_dsv4_attn_kv_dtype_matches_compressed_cache_plan(self):
        cfg_fp8 = NS(cache_config=NS(cache_dtype="fp8"), model_config=NS(dtype=torch.bfloat16))
        cfg_bf16 = NS(cache_config=NS(cache_dtype="bfloat16"), model_config=NS(dtype=torch.bfloat16))
        with patch("vllm_ascend.attention.dsa_attn_kv_plan._supports_dsv4_compressed_cache", return_value=True):
            self.assertEqual(get_dsv4_attn_kv_dtype(cfg_fp8), torch.float8_e4m3fn)
            self.assertEqual(get_dsv4_attn_kv_dtype(cfg_bf16), torch.bfloat16)

    def test_require_deepseek_v4_native_ops_checks_missing_bindings(self):
        fake_ext = NS(__file__="/tmp/fake_vllm_ascend_C.so")
        present_ops = NS(**{name: object() for name in native_ops.DEEPSEEK_V4_REQUIRED_OPS})

        with (
            patch("vllm_ascend.utils.bootstrap_custom_op_env"),
            patch("importlib.import_module", return_value=fake_ext),
            patch.object(torch.ops, "_C_ascend", present_ops, create=True),
            patch.object(torch._C, "_dispatch_has_kernel_for_dispatch_key", return_value=True, create=True),
        ):
            self.assertEqual(native_ops.require_deepseek_v4_native_ops(), "/tmp/fake_vllm_ascend_C.so")

        with (
            patch("vllm_ascend.utils.bootstrap_custom_op_env"),
            patch("importlib.import_module", return_value=fake_ext),
            patch.object(torch.ops, "_C_ascend", NS(), create=True),
            self.assertRaises(RuntimeError),
        ):
            native_ops.require_deepseek_v4_native_ops()

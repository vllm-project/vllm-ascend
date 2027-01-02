# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Startup coverage and native launch contracts of categorical resampling."""

import importlib
import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

kw = importlib.import_module("vllm_ascend.model_executor.warmup.kernel_warmup")
resample_ops = importlib.import_module("vllm_ascend.ops.triton.spec_decode.resample")


class TestResampleWarmup(unittest.TestCase):
    def test_keys_cover_masking_dtypes_and_chunk_alignment(self):
        draft = TritonWarmupTensor(torch.bfloat16, shape=(8, 3, 1025), strides=(3075, 1025, 1))
        owner = resample_ops.TritonResampleKernel()
        for vocab, dtype, cache, block, expected_count in (
            (4096, torch.float32, None, False, 1),
            (4096, torch.bfloat16, draft, False, 4),
            (4133, torch.float16, draft, True, 8),
            (4133, torch.bfloat16, None, False, 4),
        ):
            with self.subTest(vocab=vocab, dtype=dtype, block=block, draft=cache is not None):
                keys = owner.get_warmup_keys(
                    vocab_size=vocab,
                    logits_dtype=dtype,
                    draft_logits=cache,
                    token_dtype=torch.int32,
                    mapping_dtype=torch.int64,
                    use_block_verification=block,
                )
                self.assertEqual(len(set(keys)), expected_count)
                self.assertEqual({key.dtype for key in keys}, {dtype, torch.float32})
                for key in keys:
                    if cache is not None:
                        self.assertIn(
                            type(key)(
                                key.vocab_size,
                                key.dtype,
                                key.target_aligned,
                                key.draft_logits,
                                key.token_dtype,
                                key.mapping_dtype,
                                key.has_draft_logits,
                                key.use_block_verification,
                                not key.skip_masked_vocab_blocks,
                            ),
                            keys,
                        )
                    else:
                        self.assertFalse(key.skip_masked_vocab_blocks)
                    self.assertEqual(key.has_draft_logits, cache is not None)
                    self.assertEqual(key.use_block_verification, block)
                    self.assertEqual(key.draft_logits.dtype, cache.dtype if cache is not None else key.dtype)
                    inputs = owner.warmup_inputs(key)
                    self.assertEqual(inputs["vocab_size"], vocab)
                    self.assertEqual(inputs["num_blocks"], (vocab + 1023) // 1024)
                    self.assertEqual(inputs["target_logits"].stride(0), vocab)
                expected_alignments = {True} if vocab == 4096 else {False, True}
                self.assertEqual({key.target_aligned for key in keys}, expected_alignments)

    def test_compile_and_runtime_use_the_same_complete_native_launch(self):
        owner = resample_ops.TritonResampleKernel()
        native = resample_ops._resample_kernel
        source = getattr(native, "fn", native)
        kernel = MagicMock()
        kernel.arg_names = list(inspect.signature(source).parameters)
        owner.kernel = kernel
        for is_v036 in (False, True):
            with patch.object(resample_ops, "vllm_version_is", return_value=is_v036) as mock_version:
                for cache, block in (
                    (None, False),
                    (TritonWarmupTensor(torch.bfloat16, shape=(8, 3, 1025)), False),
                    (TritonWarmupTensor(torch.bfloat16, shape=(8, 3, 1025)), True),
                ):
                    keys = owner.get_warmup_keys(
                        vocab_size=4133,
                        logits_dtype=torch.bfloat16,
                        draft_logits=cache,
                        token_dtype=torch.int64,
                        mapping_dtype=torch.int32,
                        use_block_verification=block,
                    )
                    for key in keys:
                        with self.subTest(is_v036=is_v036, draft=cache is not None, block=block, key=key):
                            inputs = owner.warmup_inputs(key)
                            owner.compile(key)
                            compiled = kernel.warmup.call_args.kwargs
                            requested_skip = key.skip_masked_vocab_blocks if cache is not None else True
                            owner(**dict(inputs, num_reqs=17, num_workers=24, skip_masked_vocab_blocks=requested_skip))
                            launched = kernel.__getitem__.return_value.call_args.kwargs
                            self.assertEqual(set(launched), set(kernel.arg_names) | {"has_auto_blockify_blacklist_op"})
                            expected = {name: value for name, value in compiled.items() if name != "grid"}
                            expected["num_reqs"] = 17
                            self.assertEqual(launched, expected)
                            self.assertEqual(compiled["grid"], (1,))
                            self.assertEqual(kernel.__getitem__.call_args.args, ((24,),))
                            self.assertEqual(launched["target_logits_stride"], 4133)
                            self.assertEqual(launched["draft_logits_stride_0"], 3075 if cache else 1)
                            self.assertEqual(launched["draft_logits_stride_1"], 1025 if cache else 1)
                            self.assertEqual(launched["num_blocks"], 5)
                            self.assertEqual(launched["draft_vocab_size"], 1025 if cache else 4133)
                            self.assertEqual(launched["NAN_SAFE"], not is_v036)
                            self.assertEqual(launched["SKIP_MASKED_BLOCKS"], key.skip_masked_vocab_blocks)
                            self.assertEqual(launched["draft_sampled_ptr"].dtype, torch.int64)
                            self.assertEqual(launched["expanded_idx_mapping_ptr"].dtype, torch.int32)
                            self.assertEqual(launched["cumulative_log_p_ptr"] is not None, block)
                mock_version.assert_called_with("0.36.0")

    def test_selected_runner_registers_metadata_in_its_active_registry(self):
        runner = NPUModelRunner.__new__(NPUModelRunner)
        runner.vocab_size = 4133
        runner.dtype = torch.bfloat16
        runner.input_buffers = SimpleNamespace(input_ids=torch.empty(0, dtype=torch.int32))
        for has_draft in (False, True):
            for block in (False, True):
                with self.subTest(draft=has_draft, block=block):
                    runner.jit_warmup_registry = make_registry()
                    runner.rejection_sampler = MagicMock(spec=RejectionSampler)
                    runner.rejection_sampler.use_block_verification = block
                    if has_draft:
                        speculator = MagicMock(spec=DraftModelSpeculator)
                        speculator.draft_logits = SimpleNamespace(values=torch.empty(8, 3, 1025))
                        runner.speculator = speculator
                    else:
                        runner.speculator = None
                    # Registration outside an active window is a no-op.
                    resample_ops.register_resample_warmup(runner)
                    self.assertEqual(len(runner.jit_warmup_registry), 0)
                    with runner.jit_warmup_registry.activate():
                        resample_ops.register_resample_warmup(runner)
                    registry = runner.jit_warmup_registry
                    self.assertEqual(len(registry), 1)
                    owner = resample_ops._RESAMPLE_KERNEL
                    args, kwargs = registry._registrations[owner][0]
                    keys = owner.get_warmup_keys(*args, **kwargs)
                    self.assertEqual({key.has_draft_logits for key in keys}, {has_draft})
                    self.assertEqual({key.use_block_verification for key in keys}, {block})
                    self.assertEqual(
                        {key.skip_masked_vocab_blocks for key in keys}, {False, True} if has_draft else {False}
                    )
                    self.assertEqual({key.token_dtype for key in keys}, {torch.int32})
                    self.assertEqual({key.mapping_dtype for key in keys}, {torch.int64})
        for sampler in (None, object()):
            with self.subTest(sampler=sampler):
                runner.jit_warmup_registry = make_registry()
                runner.rejection_sampler = sampler
                with runner.jit_warmup_registry.activate():
                    resample_ops.register_resample_warmup(runner)
                self.assertEqual(len(runner.jit_warmup_registry), 0)
        bare_runner = NPUModelRunner.__new__(NPUModelRunner)
        bare_registry = make_registry()
        with bare_registry.activate():
            resample_ops.register_resample_warmup(bare_runner)
        self.assertEqual(len(bare_registry), 0)

    def test_kernel_warmup_registers_resample_respecting_enable_flag(self):
        owner = resample_ops._RESAMPLE_KERNEL
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                config = make_mock_vllm_config(enable_jit_warmup=enabled)
                registry = make_registry(config)
                rejection_sampler = MagicMock(spec=RejectionSampler)
                rejection_sampler.use_block_verification = False
                runner = SimpleNamespace(
                    vllm_config=config,
                    jit_warmup_registry=registry,
                    vocab_size=4133,
                    dtype=torch.bfloat16,
                    input_buffers=SimpleNamespace(input_ids=torch.empty(0, dtype=torch.int32)),
                    rejection_sampler=rejection_sampler,
                    speculator=None,
                )
                worker = SimpleNamespace(vllm_config=config, model_runner=runner)
                with (
                    patch.object(kw, "HAS_TRITON", True),
                    patch.object(kw, "_register_dspark_swa_indices_warmup", return_value=0),
                    patch.object(registry, "warmup") as compile_kernels,
                ):
                    kw.kernel_warmup(worker)
                self.assertEqual(compile_kernels.call_count, int(enabled))
                self.assertEqual(owner in registry._registrations, enabled)

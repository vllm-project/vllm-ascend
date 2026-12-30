# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from inspect import signature
from types import SimpleNamespace

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.triton import apply_grammar_bitmask as op


def test_grammar_registration(monkeypatch):
    config = make_mock_vllm_config()
    registry = make_registry(config)
    runner = SimpleNamespace(vllm_config=config)
    monkeypatch.setattr(op, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2))
    with registry.activate():
        op.register_grammar_bitmask_warmup(runner)
    assert len(registry) == 0

    runner.structured_outputs_worker = SimpleNamespace(mask_stride=4)
    op.register_grammar_bitmask_warmup(runner)
    assert len(registry) == 0
    with registry.activate():
        op.register_grammar_bitmask_warmup(runner)
    assert op._GRAMMAR_BITMASK_KERNEL in registry._registrations

    monkeypatch.setattr(op, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType._310P))
    skipped = make_registry(config)
    with skipped.activate():
        op.register_grammar_bitmask_warmup(runner)
    assert len(skipped) == 0


@pytest.mark.parametrize(
    "max_reqs, stride, widths",
    [(2, 1, [8192, 8192]), (4, 1, [8192, 8192, 12288, 8192]), (2, 4, [8192, 12288])],
)
def test_grammar_warmup_covers_runtime(monkeypatch, max_reqs, stride, widths):
    config = make_mock_vllm_config(vocab_size=151936, max_num_seqs=max_reqs)
    config.model_config.head_dtype = torch.bfloat16
    monkeypatch.setattr(op, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(op, "get_ub_size_bytes", lambda: 192 * 1024)
    monkeypatch.setattr(op, "get_vectorcore_num", lambda: 40)
    wrapper = op._GRAMMAR_BITMASK_KERNEL
    # The CPU Triton stub returns a plain function, which would bind to the instance.
    definition = type(wrapper).kernel

    def static_args(args):
        # Only total_tasks varies between the warmup row and the runtime batch.
        return tuple(sorted((k, getattr(v, "dtype", v)) for k, v in args.items() if k != "total_tasks"))

    compiled = []

    class RecordingKernel:
        arg_names = tuple(signature(getattr(definition, "fn", definition)).parameters)

        def warmup(self, grid, **kwargs):
            compiled.append(static_args(kwargs))

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                return grid, dict(zip(self.arg_names, args, strict=True), **kwargs)

            return launch

    monkeypatch.setattr(wrapper, "kernel", RecordingKernel())
    for key in wrapper.get_warmup_keys(config, stride):
        wrapper.compile(key)

    actual = set()
    index = torch.empty(1, dtype=torch.int32)
    for n, width in enumerate(widths, 1):
        masks = torch.empty(n * stride, 4748, dtype=torch.int32)
        grid, args = op.apply_grammar_bitmask_npu(
            torch.empty(1, dtype=torch.bfloat16), 151936, index, index, masks, 4748, 151936, stride
        )
        assert args["BLOCK_SIZE"] == width
        assert args["total_tasks"] == n * stride * args["NUM_VOCAB_BLOCKS"]
        assert grid == (min(40, args["total_tasks"]),)
        actual.add(static_args(args))
    assert len(compiled) == len(actual)
    assert set(compiled) == actual

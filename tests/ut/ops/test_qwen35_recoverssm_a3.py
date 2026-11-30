# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from vllm_ascend.ascend_config import GDNRecoverSSMExecutionConfig
from vllm_ascend.ops.gdn_recoverssm_backend import load_gdn_recoverssm_backend
from vllm_ascend.ops.tilelang_recoverssm_a3 import backend


@pytest.mark.parametrize("method", ["mtp", "qwen3_5_mtp"])
def test_qwen35_async_config(method):
    vc = NS(
        model_config=NS(architecture="Qwen3_5MoeForConditionalGeneration"),
        cache_config=NS(use_replayssm=True),
        speculative_config=NS(method=method),
        parallel_config=NS(pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1),
    )
    GDNRecoverSSMExecutionConfig(capture_commit=True, async_commit=True).validate(vc)


def test_a3_provider_resolves_without_fallback():
    with patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile", return_value=NS(supports=lambda _: True)
    ):
        ops = load_gdn_recoverssm_backend("tilelang")
    assert ops.verify is backend.verify_step
    assert ops.commit is backend.commit and ops.compact is backend.compact


def test_qwen35_initializer_binds_provider():
    # Static contract complements CPU execution tests: actual constructor is NPU-only.
    import vllm_ascend

    p = Path(vllm_ascend.__file__).parent / "patch/worker/patch_qwen3_5.py"
    s = p.read_text()
    assert s.index("self.use_gdn_recoverssm =") < s.index("initialize_gdn_recoverssm_backend(self)")


@pytest.mark.parametrize("heads,key_heads", [(8, 2), (16, 4)])
def test_fp32_shape_validation_before_launch(heads, key_heads):
    tokens = 8
    pages = 4
    q = torch.zeros(1, tokens, key_heads, 128, dtype=torch.bfloat16)
    v = torch.zeros(1, tokens, heads, 128, dtype=torch.bfloat16)
    kwargs = dict(
        checkpoint_state=torch.zeros(pages, heads, 128, 128),
        replay_cache=torch.zeros(pages, heads, 4, 257),
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        state_indices=torch.tensor([1, 2], dtype=torch.int32),
        spec_query_len=4,
        use_qk_l2norm_in_kernel=False,
    )
    with patch.object(backend, "_verify") as build, patch.object(backend, "_launch") as launch:
        out = backend.verify_step(
            torch.zeros(heads),
            torch.zeros(tokens, heads, dtype=torch.bfloat16),
            torch.zeros(tokens, heads, dtype=torch.bfloat16),
            torch.zeros(heads, dtype=torch.bfloat16),
            q,
            q,
            v,
            **kwargs,
        )
        assert out.shape == v.shape
        assert build.call_args.args[-2:] == (heads, key_heads)
        assert launch.call_count == 1
    kwargs["checkpoint_state"] = kwargs["checkpoint_state"].bfloat16()
    with pytest.raises(ValueError, match="FP32"):
        backend.verify_step(
            torch.zeros(heads),
            torch.zeros(tokens, heads, dtype=torch.bfloat16),
            torch.zeros(tokens, heads, dtype=torch.bfloat16),
            torch.zeros(heads, dtype=torch.bfloat16),
            q,
            q,
            v,
            **kwargs,
        )


def test_unsupported_hardware_does_not_fall_back():
    with (
        patch(
            "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
            return_value=NS(supports=lambda _: False),
        ),
        pytest.raises(ValueError, match="Ascend A3"),
    ):
        load_gdn_recoverssm_backend("tilelang")


def test_unknown_provider_is_rejected():
    with pytest.raises(ValueError, match="Unknown"):
        load_gdn_recoverssm_backend("typo")


def test_default_triton_provider_is_unchanged():
    from vllm_ascend.ops.triton.gdn.gdn_recoverssm_verify import gdn_recoverssm_verify

    assert load_gdn_recoverssm_backend("triton").verify is gdn_recoverssm_verify

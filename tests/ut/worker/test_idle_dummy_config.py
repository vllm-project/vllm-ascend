# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from vllm.config import VllmConfig, get_current_vllm_config, set_current_vllm_config
from vllm.lora.layers import LoRAMappingType
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_ascend.utils import vllm_version_is
from vllm_ascend.worker.utils import dummy_run_num_active_loras, get_dummy_run_num_active_loras
from vllm_ascend.worker.v2.model_runner import NPUModelRunner
from vllm_ascend.worker.worker import NPUWorker


@pytest.mark.parametrize("fails", [False, True])
def test_idle_dummy_batch_scopes_and_restores_config(fails):
    config = VllmConfig()
    outer_config = VllmConfig()

    def dummy(num_tokens, **kwargs):
        assert get_current_vllm_config() is config
        assert num_tokens == 2
        # The idle dummy forward keeps the EPLB record gate alive so the
        # tokens its experts execute for the busy ranks reach the window,
        # and passes num_active_loras=0 so loaded adapters are not rebuilt
        # or evicted on every idle DP step.
        expected = {
            "uniform_decode": True,
            "num_active_loras": 0,
            "skip_gdn_state_update": True,
            "keep_eplb_recording": True,
        }
        if not vllm_version_is("0.34.0"):
            expected["allow_skip_drafts"] = True
        assert kwargs == expected
        if fails:
            raise RuntimeError("dummy failed")

    worker = SimpleNamespace(
        vllm_config=config,
        log_memory_stats=Mock(),
        model_runner=SimpleNamespace(uniform_decode_query_len=2, decode_query_len=2, _dummy_run=dummy),
    )
    with set_current_vllm_config(outer_config):
        if fails:
            with pytest.raises(RuntimeError, match="dummy failed"):
                NPUWorker.execute_dummy_batch(worker)
        else:
            NPUWorker.execute_dummy_batch(worker)
        assert get_current_vllm_config() is outer_config


@pytest.mark.parametrize(
    ("num_active_loras", "is_profile", "expected_override"),
    [
        (0, False, 0),
        (0, True, None),
        (None, False, None),
        (2, False, None),
    ],
)
def test_dummy_run_scopes_zero_lora_override_only_for_runtime_idle_steps(
    num_active_loras,
    is_profile,
    expected_override,
):
    observed = {}

    def fake_super_dummy_run(self, num_tokens, *args, **kwargs):
        observed["override"] = get_dummy_run_num_active_loras()
        observed["kwargs"] = kwargs
        return ("hs", "sample")

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.eplb = SimpleNamespace(idle_dummy_recording=lambda: nullcontext(), suppress=lambda: nullcontext())
    runner.adaptive_verification = None
    runner._preserve_dummy_query_tokens = lambda *_args, **_kwargs: nullcontext()
    runner._finalize_dump_data = Mock()
    extra = {} if num_active_loras is None else {"num_active_loras": num_active_loras}
    with patch.object(GPUModelRunner, "_dummy_run", fake_super_dummy_run):
        result = runner._dummy_run(
            1,
            uniform_decode=True,
            is_profile=is_profile,
            skip_eplb=True,
            **extra,
        )

    assert result == ("hs", "sample")
    assert observed["override"] == expected_override
    assert get_dummy_run_num_active_loras() is None
    if num_active_loras is not None:
        assert observed["kwargs"]["num_active_loras"] == num_active_loras


@pytest.mark.parametrize(
    ("is_034", "override", "expect_zero_select"),
    [
        (True, 0, True),
        (True, None, False),
        (False, 0, False),
    ],
)
def test_maybe_dummy_run_with_lora_034_zero_lora_compat(is_034, override, expect_zero_select):
    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.maybe_select_dummy_loras = Mock(return_value=nullcontext())
    lora_config = object()
    scheduled = np.array([1], dtype=np.int32)

    with (
        patch("vllm_ascend.worker.v2.model_runner.vllm_version_is", return_value=is_034),
        patch.object(GPUModelRunner, "maybe_dummy_run_with_lora", return_value=nullcontext()) as parent_ctx,
        dummy_run_num_active_loras(override),
        runner.maybe_dummy_run_with_lora(
            lora_config,
            scheduled,
            None,
            remove_lora=True,
            num_active_loras=4,
            mapping_type=LoRAMappingType.LANGUAGE,
        ),
    ):
        pass

    if expect_zero_select:
        runner.maybe_select_dummy_loras.assert_called_once_with(
            lora_config,
            scheduled,
            LoRAMappingType.LANGUAGE,
            None,
            num_active_loras=0,
        )
        parent_ctx.assert_not_called()
    else:
        runner.maybe_select_dummy_loras.assert_not_called()
        parent_ctx.assert_called_once_with(
            lora_config,
            scheduled,
            None,
            remove_lora=True,
            num_active_loras=4,
            mapping_type=LoRAMappingType.LANGUAGE,
        )

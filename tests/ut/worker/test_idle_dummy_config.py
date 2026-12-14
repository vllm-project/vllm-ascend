# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
from vllm.config import VllmConfig, get_current_vllm_config, set_current_vllm_config
from vllm.lora.layers import LoRAMapping, LoRAMappingType
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from vllm_ascend.lora.fused_moe import prepare_lora_indices, preprocess_lora_indices
from vllm_ascend.utils import vllm_version_is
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
        # tokens its experts execute for the busy ranks reach the window.
        expected = {
            "uniform_decode": True,
            "skip_gdn_state_update": True,
            "keep_eplb_recording": True,
            "preserve_active_loras": True,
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


@pytest.mark.parametrize("preserve", [True, False])
def test_maybe_dummy_run_with_lora_preserves_active_loras(preserve: bool) -> None:
    runner = object.__new__(NPUModelRunner)
    set_mapping = Mock()
    runner.lora_manager = SimpleNamespace(_adapter_manager=SimpleNamespace(set_adapter_mapping=set_mapping))
    runner._preserve_active_loras_in_dummy_run = preserve
    super_calls: list[tuple[tuple, dict]] = []

    @contextmanager
    def _fake_super(self, *args, **kwargs):
        super_calls.append((args, kwargs))
        yield

    lora_config = object()
    num_scheduled = np.array([2, 3], dtype=np.int32)
    with (
        patch.object(GPUModelRunner, "maybe_dummy_run_with_lora", _fake_super),
        NPUModelRunner.maybe_dummy_run_with_lora(
            runner,
            lora_config,
            num_scheduled,
            None,
            remove_lora=True,
            num_active_loras=0,
            mapping_type=LoRAMappingType.LANGUAGE,
        ),
    ):
        pass

    if preserve:
        assert not super_calls
        set_mapping.assert_called_once()
        mapping = set_mapping.call_args.args[0]
        assert isinstance(mapping, LoRAMapping)
        assert mapping.index_mapping == (0, 0, 0, 0, 0)
        assert mapping.prompt_mapping == (0, 0)
        assert mapping.is_prefill is True
    else:
        assert len(super_calls) == 1
        set_mapping.assert_not_called()


def test_prepare_dummy_attn_refreshes_padded_zero_lora_mapping() -> None:
    runner = object.__new__(NPUModelRunner)
    punica = SimpleNamespace(
        _token_lora_indices=torch.tensor([0, 0, 1, 1, 0, 0, 1, 1], dtype=torch.int64),
        _single_lora_mask=torch.ones((8, 1), dtype=torch.bfloat16),
        indices_len=[1, 1, 1, 1],
        _ep_has_lora=True,
    )
    recorded_mappings: list[LoRAMapping] = []

    def _set_adapter_mapping(mapping: LoRAMapping) -> None:
        recorded_mappings.append(mapping)
        n = len(mapping.index_mapping)
        punica._token_lora_indices[:n].fill_(-1)
        punica._single_lora_mask[:n].zero_()
        punica.indices_len[0] = n
        punica.token_lora_indices = punica._token_lora_indices[:n]

    runner.lora_config = object()
    runner.lora_manager = SimpleNamespace(
        _adapter_manager=SimpleNamespace(
            set_adapter_mapping=_set_adapter_mapping,
            punica_wrapper=punica,
        )
    )
    runner._preserve_active_loras_in_dummy_run = True
    input_batch = SimpleNamespace(num_tokens=1, num_tokens_after_padding=8, num_reqs=4)

    with (
        patch.object(GPUModelRunner, "prepare_dummy_attn", return_value=((), torch.zeros(8, dtype=torch.int64))),
        patch("vllm_ascend.worker.v2.model_runner.prepare_v41_dummy_ring_state"),
        patch.object(NPUModelRunner, "_maybe_extend_slot_mappings", side_effect=lambda _b, slots: slots),
    ):
        NPUModelRunner.prepare_dummy_attn(runner, input_batch)

    assert len(recorded_mappings) == 1
    assert recorded_mappings[0].index_mapping == (0,) * 8
    assert recorded_mappings[0].prompt_mapping == (0,) * 4
    assert recorded_mappings[0].is_prefill is True
    assert punica._ep_has_lora is None
    assert torch.equal(punica._token_lora_indices, torch.full((8,), -1, dtype=torch.int64))
    assert torch.equal(punica._single_lora_mask, torch.zeros((8, 1), dtype=torch.bfloat16))

    # Verify padded multi-token MoE LoRA index preparation no longer raises IndexError.
    lora_context = SimpleNamespace(punica_wrapper=punica)
    prepare_lora_indices(lora_context, num_tokens=8, pad_size=0, tp_size=2, tp_rank=0)
    preprocess_lora_indices(
        lora_context,
        topk_ids=torch.zeros((4, 2), dtype=torch.int64),
        reversed_permutation_mapping=torch.arange(8, dtype=torch.int32),
    )
    assert torch.equal(lora_context.permuted_lora_indices, torch.full((8,), -1, dtype=torch.int64))


def test_set_active_loras_resets_ep_lora_cache() -> None:
    runner = object.__new__(NPUModelRunner)
    punica = SimpleNamespace(_ep_has_lora=True)
    runner.lora_manager = SimpleNamespace(_adapter_manager=SimpleNamespace(punica_wrapper=punica))

    with patch.object(GPUModelRunner, "_set_active_loras") as mock_super:
        NPUModelRunner._set_active_loras(runner, (1,), (1,), set(), LoRAMappingType.LANGUAGE)

    assert punica._ep_has_lora is None
    mock_super.assert_called_once_with((1,), (1,), set(), LoRAMappingType.LANGUAGE)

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
# This file is a part of the vllm-ascend project.
#
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
import torch
from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

from vllm_ascend.worker.v2 import spec_decode as v2_spec_decode
from vllm_ascend.worker.v2.spec_decode.gemma4.speculator import (
    AscendGemma4Speculator,
)
from vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator import (
    AscendTargetDependentARSpeculator,
)


def _speculative_config():
    config = MagicMock()
    config.method = "mtp"
    config.custom_method = None
    config.speculator_config = SimpleNamespace(
        speculator_class="vllm.v1.worker.gpu.spec_decode.gemma4.speculator.Gemma4Speculator"
    )
    # Falsy: init_speculator's enforce_eager branch copies compilation_config,
    # which the stub vllm_config does not carry.
    config.enforce_eager = None
    config.use_gemma4_mtp.return_value = True
    config.use_step3p5_mtp.return_value = False
    config.use_dspark.return_value = False
    config.use_dflash.return_value = False
    config.use_eagle.return_value = True
    return config


def _make_fake_fa3_backend():
    class _FakeFA3Backend:
        @staticmethod
        def get_name():
            return "CUSTOM"

        @staticmethod
        def get_impl_cls():
            return object

        @staticmethod
        def full_cls_name():
            return ("vllm_ascend.attention.flash_attention_v3", "AscendFlashAttentionBackend")

    return _FakeFA3Backend


def test_routes_gemma4_mtp_to_ascend_gemma4_speculator():
    vllm_config = SimpleNamespace(speculative_config=_speculative_config())
    expected = object()
    with patch(
        "vllm_ascend.worker.v2.spec_decode.gemma4.speculator.AscendGemma4Speculator",
        return_value=expected,
    ) as speculator_cls:
        result = v2_spec_decode.init_speculator(vllm_config, torch.device("cpu"))

    assert result is expected
    speculator_cls.assert_called_once()


def test_eagle_speculator_is_not_reached_for_gemma4():
    vllm_config = SimpleNamespace(speculative_config=_speculative_config())
    with patch(
        "vllm_ascend.worker.v2.spec_decode.gemma4.speculator.AscendGemma4Speculator",
        return_value=object(),
    ):
        v2_spec_decode.init_speculator(vllm_config, torch.device("cpu"))

    vllm_config.speculative_config.use_eagle.assert_not_called()


def test_gemma4_speculator_mro():
    # Order invariants, not a fixed tuple: main may insert extra bases between
    # ours (e.g. LmheadTPDraftSamplingMixin) without breaking this contract.
    mro = AscendGemma4Speculator.__mro__
    order = (
        AscendGemma4Speculator,
        AscendTargetDependentARSpeculator,
        Gemma4Speculator,
        TargetDependentARSpeculator,
    )
    indices = [mro.index(cls) for cls in order]
    assert indices == sorted(indices), f"MRO order broken: {mro}"
    assert AscendGemma4Speculator.advance_draft_positions is Gemma4Speculator.advance_draft_positions
    assert AscendGemma4Speculator._share_embeddings is Gemma4Speculator._share_embeddings
    # All Gemma 4 MTP draft layers use FA3; no FIA-specific prefill/param overrides remain.
    assert AscendGemma4Speculator._prefill is AscendTargetDependentARSpeculator._prefill
    assert AscendGemma4Speculator.build_fia_params is AscendTargetDependentARSpeculator.build_fia_params


def test_create_draft_vllm_config_disables_pcp_ep_and_eplb():
    from dataclasses import dataclass

    @dataclass
    class _Parallel:
        prefill_context_parallel_size: int = 2
        enable_expert_parallel: bool = True
        enable_eplb: bool = True

    @dataclass
    class _Config:
        parallel_config: _Parallel

    speculator = AscendGemma4Speculator.__new__(AscendGemma4Speculator)
    base_draft_config = _Config(parallel_config=_Parallel())
    with patch.object(AscendTargetDependentARSpeculator, "_create_draft_vllm_config", return_value=base_draft_config):
        draft_config = speculator._create_draft_vllm_config()

    assert draft_config.parallel_config.prefill_context_parallel_size == 1
    assert draft_config.parallel_config.enable_expert_parallel is False
    assert draft_config.parallel_config.enable_eplb is False


def test_all_fa3_gemma4_draft_uses_fa3_architecture_and_enables_fused_decode_update():
    fa3_backend = _make_fake_fa3_backend()
    speculator = AscendGemma4Speculator.__new__(AscendGemma4Speculator)
    speculator.num_speculative_steps = 3
    speculator.idx_mapping = torch.zeros(4, dtype=torch.int64)
    speculator.attn_groups = [
        [
            SimpleNamespace(
                backend=fa3_backend,
                layer_names=["full"],
                metadata_builders=[object()],
                supports_draft_decode_metadata_update=True,
            )
        ],
        [
            SimpleNamespace(
                backend=fa3_backend,
                layer_names=["swa"],
                metadata_builders=[object()],
                supports_draft_decode_metadata_update=True,
            )
        ],
    ]

    def fake_parent_set_attn(*_args, **_kwargs):
        speculator._configure_decode_metadata_update()

    model_state = SimpleNamespace()
    with (
        patch.object(
            AscendTargetDependentARSpeculator,
            "attn_vllm_config",
            new_callable=PropertyMock,
            return_value=SimpleNamespace(),
        ),
        patch("vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.set_current_vllm_config"),
        patch.object(TargetDependentARSpeculator, "set_attn", side_effect=fake_parent_set_attn),
    ):
        speculator.set_attn(model_state, SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), [], [128, 128])

    assert speculator.attn_architecture == "FA3"
    assert speculator.supports_decode_metadata_update is True
    assert speculator.advance_draft_positions is False
    assert model_state.draft_idx_mapping is speculator.idx_mapping


@pytest.mark.parametrize("mixed", [False, True])
def test_gemma4_speculator_rejects_non_fa3_draft_backends(mixed):
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackend

    fa3_backend = _make_fake_fa3_backend()
    speculator = AscendGemma4Speculator.__new__(AscendGemma4Speculator)
    speculator.num_speculative_steps = 3
    speculator.idx_mapping = torch.zeros(4, dtype=torch.int64)
    first_backend = fa3_backend if mixed else AscendAttentionBackend
    speculator.attn_groups = [
        [
            SimpleNamespace(
                backend=first_backend,
                layer_names=["full"],
                metadata_builders=[object()],
                supports_draft_decode_metadata_update=mixed,
            )
        ],
        [
            SimpleNamespace(
                backend=AscendAttentionBackend,
                layer_names=["swa"],
                metadata_builders=[object()],
                supports_draft_decode_metadata_update=False,
            )
        ],
    ]

    model_state = SimpleNamespace()
    with (
        patch.object(
            AscendTargetDependentARSpeculator,
            "attn_vllm_config",
            new_callable=PropertyMock,
            return_value=SimpleNamespace(),
        ),
        patch("vllm_ascend.worker.v2.spec_decode.target_dependent_ar.speculator.set_current_vllm_config"),
        patch.object(TargetDependentARSpeculator, "set_attn"),
        pytest.raises(ValueError, match="requires all Gemma 4 draft attention layers to use FA3"),
    ):
        speculator.set_attn(model_state, SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), [], [128, 128])

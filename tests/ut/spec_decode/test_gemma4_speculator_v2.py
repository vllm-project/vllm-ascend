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
from unittest.mock import MagicMock, patch

import torch
from vllm.v1.worker.gpu.spec_decode.gemma4.speculator import Gemma4Speculator
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    TargetDependentARSpeculator,
)

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend, AscendAttentionState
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


def test_prefill_rebinds_prefill_nocache_state():
    speculator = AscendGemma4Speculator.__new__(AscendGemma4Speculator)
    original = {
        "shared": SimpleNamespace(attn_state=AscendAttentionState.PrefillNoCache),
        "other": SimpleNamespace(attn_state=AscendAttentionState.DecodeOnly),
    }
    with patch.object(AscendTargetDependentARSpeculator, "_prefill") as parent_prefill:
        speculator._prefill(2, 8, original, None)

    passed = parent_prefill.call_args[0][2]
    assert passed is not original
    assert passed["shared"].attn_state is AscendAttentionState.PrefillCacheHit
    assert passed["other"].attn_state is AscendAttentionState.DecodeOnly
    assert original["shared"].attn_state is AscendAttentionState.PrefillNoCache


def test_prefill_keeps_cache_reading_states():
    speculator = AscendGemma4Speculator.__new__(AscendGemma4Speculator)
    original = {"shared": SimpleNamespace(attn_state=AscendAttentionState.DecodeOnly)}
    with patch.object(AscendTargetDependentARSpeculator, "_prefill") as parent_prefill:
        speculator._prefill(2, 8, original, None)

    assert parent_prefill.call_args[0][2] is original


def test_prefill_handles_mixed_fia_and_fa3_metadata():
    speculator = AscendGemma4Speculator.__new__(AscendGemma4Speculator)
    fa3_meta = SimpleNamespace()
    original = {
        "fia_sliding": SimpleNamespace(attn_state=AscendAttentionState.PrefillNoCache),
        "fa3_full": fa3_meta,
    }
    with patch.object(AscendTargetDependentARSpeculator, "_prefill") as parent_prefill:
        speculator._prefill(2, 8, original, None)

    passed = parent_prefill.call_args[0][2]
    assert passed is not original
    assert passed["fia_sliding"].attn_state is AscendAttentionState.PrefillCacheHit
    assert original["fia_sliding"].attn_state is AscendAttentionState.PrefillNoCache
    assert not hasattr(passed["fa3_full"], "attn_state")


def test_mixed_draft_updates_only_fia_and_reuses_target_lengths():
    class _FiaSubclass(AscendAttentionBackend):
        pass

    speculator = AscendGemma4Speculator.__new__(AscendGemma4Speculator)
    speculator.attn_architecture = "FA3"
    speculator.attn_groups = [
        [SimpleNamespace(backend=object, layer_names=["full"])],
        [SimpleNamespace(backend=_FiaSubclass, layer_names=["swa"])],
    ]
    speculator.draft_attn_layer_names = {"full", "swa"}
    speculator.use_dcp = False
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32))
    # Target CPU lengths still include rejected draft tokens, whereas draft input_buffers.seq_lens
    # holds the rejection-adjusted lengths consumed by FA3.
    speculator._get_seq_lens_cpu = MagicMock(return_value=torch.tensor([10, 20, 7], dtype=torch.int32))
    speculator.input_buffers = SimpleNamespace(seq_lens=torch.tensor([8, 19, 0], dtype=torch.int32))
    with patch.object(AscendTargetDependentARSpeculator, "set_attn"):
        speculator.set_attn()
    assert speculator.attn_architecture == "GQA"

    fia = SimpleNamespace(
        actual_seq_lengths_q=[2, 5],
        seq_lens_list=[10, 20],
        seq_lens_cpu=torch.zeros(3, dtype=torch.int32),
        block_tables=torch.arange(6).reshape(3, 2),
    )
    metadata = {"full": SimpleNamespace(), "swa": fia}
    prefill = speculator.build_fia_params(2, metadata, True)
    assert [(p["layer_name"], p["actual_seq_lengths"]) for p in prefill] == [("swa", [2, 5])]

    with patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), create=True):
        speculator._update_decode_attn_metadata(metadata, step=2, num_reqs=2)
    assert fia.seq_lens_cpu.tolist() == [8, 19, 0]
    assert fia.seq_lens_list == [8, 19, 0]
    assert not hasattr(metadata["full"], "seq_lens_cpu")
    decode = speculator.build_fia_params(3, metadata, False)
    assert [(p["layer_name"], p["actual_seq_lengths_kv"]) for p in decode] == [("swa", [8, 19, 0])] * 2
    assert all(p["block_table"] is fia.block_tables for p in decode)


def test_all_fia_draft_reuses_fixed_target_lengths():
    speculator = AscendGemma4Speculator.__new__(AscendGemma4Speculator)
    speculator.attn_architecture = "GQA"
    speculator.attn_groups = [
        [SimpleNamespace(backend=AscendAttentionBackend, layer_names=["full", "swa"])],
    ]
    speculator.draft_attn_layer_names = {"full", "swa"}
    speculator.use_dcp = False
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32))
    speculator._get_seq_lens_cpu = MagicMock(return_value=torch.tensor([10, 20, 7], dtype=torch.int32))
    speculator.input_buffers = SimpleNamespace(seq_lens=torch.tensor([9, 18, 0], dtype=torch.int32))
    with patch.object(AscendTargetDependentARSpeculator, "set_attn"):
        speculator.set_attn()

    full = SimpleNamespace(
        actual_seq_lengths_q=[1, 2, 3],
        seq_lens_list=[10, 20, 0],
        seq_lens_cpu=torch.zeros(3, dtype=torch.int32),
        block_tables=torch.arange(6).reshape(3, 2),
    )
    swa = SimpleNamespace(
        actual_seq_lengths_q=[1, 2, 3],
        seq_lens_list=[10, 20, 0],
        seq_lens_cpu=torch.zeros(3, dtype=torch.int32),
        block_tables=torch.arange(6, 12).reshape(3, 2),
    )
    metadata = {"full": full, "swa": swa}
    with patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), create=True):
        speculator._update_decode_attn_metadata(metadata, step=2, num_reqs=2)
    assert full.seq_lens_cpu.tolist() == [9, 18, 0]
    assert swa.seq_lens_cpu.tolist() == [9, 18, 0]
    decode = speculator.build_fia_params(3, metadata, False)
    assert [(p["layer_name"], p["actual_seq_lengths_kv"]) for p in decode] == [
        ("full", [9, 18, 0]),
        ("swa", [9, 18, 0]),
    ] * 2


def test_decode_metadata_update_skips_d2h_during_capture():
    speculator = AscendGemma4Speculator.__new__(AscendGemma4Speculator)
    speculator.attn_architecture = "GQA"
    speculator.attn_groups = [
        [SimpleNamespace(backend=AscendAttentionBackend, layer_names=["swa"])],
    ]
    speculator.draft_attn_layer_names = {"swa"}
    speculator.use_dcp = False
    speculator.num_speculative_steps = 3
    speculator.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=32))
    speculator._get_seq_lens_cpu = MagicMock(return_value=torch.tensor([10, 20, 7], dtype=torch.int32))
    speculator.input_buffers = SimpleNamespace(seq_lens=torch.tensor([8, 19, 0], dtype=torch.int32))
    with patch.object(AscendTargetDependentARSpeculator, "set_attn"):
        speculator.set_attn()

    swa = SimpleNamespace(
        actual_seq_lengths_q=[1, 2, 3],
        seq_lens_list=[0, 0, 0],
        seq_lens_cpu=torch.zeros(3, dtype=torch.int32),
        block_tables=torch.arange(6).reshape(3, 2),
    )
    with (
        patch.object(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: True), create=True),
        patch("vllm_ascend.worker.v2.spec_decode.gemma4.speculator.prepare_draft_fia_lengths") as mock_prepare,
    ):
        speculator._update_decode_attn_metadata({"swa": swa}, step=2, num_reqs=2)

    mock_prepare.assert_not_called()
    assert swa.seq_lens_cpu.tolist() == [10, 20, 0]
    assert swa.seq_lens_list == [10, 20, 0]

    # A bare mocked torch.npu on CPU-only runners must not trigger the capture branch.
    with patch.object(torch, "npu", MagicMock(), create=True):
        speculator._update_decode_attn_metadata({"swa": swa}, step=2, num_reqs=2)

    assert swa.seq_lens_cpu.tolist() == [8, 19, 0]
    assert swa.seq_lens_list == [8, 19, 0]

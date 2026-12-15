# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn.functional as F
import vllm.lora.utils as lora_utils
from vllm.config import LoRAConfig
from vllm.lora.layers import (
    LoRAMapping,
    MergedColumnParallelLinearVariableSliceWithLoRA,
    ReplicatedLinearWithLoRA,
)
from vllm.model_executor.layers.linear import MergedColumnParallelLinear, ReplicatedLinear

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.lora.fused_moe import AscendFusedMoE3DWithLoRA, AscendFusedMoEWithLoRA
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.lora.utils import (
    AscendColumnParallelLinearWithLoRA,
    AscendMergedColumnParallelLinearVariableSliceWithLoRA,
    AscendMergedColumnParallelLinearWithLoRA,
    AscendMergedQKVParallelLinearWithLoRA,
    AscendReplicatedMergedVariableSliceWithLoRA,
    AscendRowParallelLinearWithLoRA,
    refresh_all_lora_classes,
)
from vllm_ascend.models.qwen4_exp.hc_fused import AscendTextGatedResidual


def test_refresh_all_lora_classes_prepends_ascend_wrappers() -> None:
    sentinel = object()
    original = lora_utils._all_lora_classes
    try:
        lora_utils._all_lora_classes = (sentinel,)
        refresh_all_lora_classes()
        classes = list(lora_utils._all_lora_classes)
        expected_prefix = [
            AscendRowParallelLinearWithLoRA,
            AscendColumnParallelLinearWithLoRA,
            AscendMergedColumnParallelLinearWithLoRA,
            AscendMergedColumnParallelLinearVariableSliceWithLoRA,
            AscendReplicatedMergedVariableSliceWithLoRA,
            AscendMergedQKVParallelLinearWithLoRA,
            AscendFusedMoEWithLoRA,
            AscendFusedMoE3DWithLoRA,
        ]
        assert classes[: len(expected_prefix)] == expected_prefix
        assert classes[-1] is sentinel
        # Upstream model_manager still matches the GPU class names.
        assert AscendFusedMoEWithLoRA.__name__ == "FusedMoEWithLoRA"
        assert AscendFusedMoE3DWithLoRA.__name__ == "FusedMoE3DWithLoRA"
    finally:
        lora_utils._all_lora_classes = original


def _make_real_merged_layer(
    input_size: int,
    output_sizes: list[int],
    *,
    dtype: torch.dtype = torch.bfloat16,
    tp_size: int = 1,
) -> MergedColumnParallelLinear:
    with patch("vllm.distributed.parallel_state._TP", SimpleNamespace(rank_in_group=0, world_size=tp_size)):
        layer = MergedColumnParallelLinear(
            input_size,
            output_sizes,
            bias=False,
            params_dtype=dtype,
            disable_tp=(tp_size == 1),
            return_bias=False,
        )
    with torch.no_grad():
        layer.weight.zero_()
    # AscendUnquantizedLinearMethod dispatches to PrivateUse1-only unquantized_gemm;
    # bind standard F.linear on the base layer so CPU tests run the full LoRA forward path.
    layer.quant_method = SimpleNamespace(apply=lambda m, x, bias=None: F.linear(x, m.weight, bias))
    return layer


def _make_real_punica(lora_config: LoRAConfig, *, max_tokens: int = 8) -> PunicaWrapperNPU:
    with (
        patch(
            "vllm_ascend.lora.punica_npu.get_current_hardware_profile",
            return_value=get_hardware_profile(AscendDeviceType.A2),
        ),
        patch(
            "vllm_ascend.lora.punica_npu.get_ascend_device_type",
            return_value=AscendDeviceType.A2,
        ),
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
        patch.object(torch.ops, "_C_ascend", SimpleNamespace(), create=True),
    ):
        return PunicaWrapperNPU(max_tokens, max_tokens, torch.device("cpu"), lora_config=lora_config)


@pytest.mark.parametrize(
    ("wrapper_cls", "max_loras", "fully_sharded"),
    [
        (AscendMergedColumnParallelLinearVariableSliceWithLoRA, 1, False),
        (AscendReplicatedMergedVariableSliceWithLoRA, 2, True),
    ],
)
def test_variable_slice_wrapper_full_lifecycle(
    wrapper_cls: type[MergedColumnParallelLinearVariableSliceWithLoRA],
    max_loras: int,
    fully_sharded: bool,
) -> None:
    """Exercise can_replace -> from_layer -> create/set_lora -> forward -> reset -> reload."""
    packed = ["input_mix_weight_down", "block_inject_weight", "_input_mix_padding"]
    output_sizes = [256, 4, 12]
    input_size, rank = 32, 8

    base_layer = _make_real_merged_layer(input_size, output_sizes, dtype=torch.bfloat16, tp_size=1)
    cfg = LoRAConfig(
        max_lora_rank=rank,
        max_loras=max_loras,
        lora_dtype=torch.bfloat16,
        fully_sharded_loras=fully_sharded,
    )
    cfg_fp16 = LoRAConfig(
        max_lora_rank=rank,
        max_loras=1,
        lora_dtype=torch.float16,
        fully_sharded_loras=False,
    )
    assert wrapper_cls.can_replace_layer(
        source_layer=base_layer, lora_config=cfg, packed_modules_list=packed, model_config=None
    )
    assert not AscendMergedColumnParallelLinearVariableSliceWithLoRA.can_replace_layer(
        source_layer=base_layer, lora_config=cfg_fp16, packed_modules_list=packed, model_config=None
    )
    if fully_sharded:
        tp4_layer = _make_real_merged_layer(input_size, output_sizes, dtype=torch.bfloat16, tp_size=4)
        assert not AscendReplicatedMergedVariableSliceWithLoRA.can_replace_layer(
            source_layer=tp4_layer, lora_config=cfg, packed_modules_list=packed, model_config=None
        )

    punica = _make_real_punica(cfg)
    original_classes = lora_utils._all_lora_classes
    try:
        refresh_all_lora_classes()
        wrapped = lora_utils.from_layer(base_layer, max_loras, cfg, packed, None)
    finally:
        lora_utils._all_lora_classes = original_classes
    assert isinstance(wrapped, wrapper_cls)
    wrapped.set_mapping(punica)

    rng = torch.Generator().manual_seed(42)
    x = torch.randn((2, input_size), generator=rng, dtype=torch.bfloat16) * 0.25
    a0 = torch.randn((rank, input_size), generator=rng, dtype=torch.bfloat16) * 0.25
    a1 = torch.randn((rank, input_size), generator=rng, dtype=torch.bfloat16) * 0.25
    b0 = torch.randn((output_sizes[0], rank), generator=rng, dtype=torch.bfloat16) * 0.25
    b1 = torch.randn((output_sizes[1], rank), generator=rng, dtype=torch.bfloat16) * 0.25

    # Third slice is None (padding), mirroring Qwen4Exp HC checkpoints.
    wrapped.set_lora(0, [a0, a1, None], [b0, b1, None])
    mapping = LoRAMapping(index_mapping=[1, 0], prompt_mapping=[1, 0], is_prefill=False)
    punica.update_metadata(mapping, [1], max_loras=max_loras, vocab_size=32)

    out = wrapped(x)
    if isinstance(out, tuple):
        out = out[0]
    ref0 = (x[0:1].float() @ a0.float().t() @ b0.float().t()).to(torch.bfloat16)
    ref1 = (x[0:1].float() @ a1.float().t() @ b1.float().t()).to(torch.bfloat16)
    torch.testing.assert_close(out[0:1, :256], ref0, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out[0:1, 256:260], ref1, atol=2e-2, rtol=2e-2)
    assert torch.equal(out[0:1, 260:], torch.zeros((1, 12), dtype=torch.bfloat16))
    assert torch.equal(out[1:2], torch.zeros((1, sum(output_sizes)), dtype=torch.bfloat16))

    # Reset must clear both stacked and packed weights so output returns to zero base.
    wrapped.reset_lora(0)
    out_reset = wrapped(x)
    if isinstance(out_reset, tuple):
        out_reset = out_reset[0]
    assert torch.equal(out_reset, torch.zeros_like(out_reset))

    # Reload with new adapter weights and verify updated delta.
    a0_v2 = a0 * -2.0
    b0_v2 = b0 * 0.5
    wrapped.set_lora(0, [a0_v2, None, None], [b0_v2, None, None])
    out_reload = wrapped(x)
    if isinstance(out_reload, tuple):
        out_reload = out_reload[0]
    ref0_v2 = (x[0:1].float() @ a0_v2.float().t() @ b0_v2.float().t()).to(torch.bfloat16)
    torch.testing.assert_close(out_reload[0:1, :256], ref0_v2, atol=2e-2, rtol=2e-2)
    assert torch.equal(out_reload[0:1, 256:], torch.zeros((1, 16), dtype=torch.bfloat16))


def test_qwen4_exp_textgr_applies_lora_instead_of_bypassing_fused_path() -> None:
    """AscendTextGatedResidual must invoke LoRA-wrapped HC projections and keep final-injection ABI."""
    hc_count, hidden_size, hc_lowrank = 2, 8, 16
    hyper_hidden = hc_count * hidden_size
    output_sizes = [hc_lowrank, hc_count, 14]
    packed = ["input_mix_weight_down", "block_inject_weight", "_input_mix_padding"]

    base_down = _make_real_merged_layer(hyper_hidden, output_sizes, dtype=torch.bfloat16, tp_size=1)
    base_up = torch.nn.Linear(hc_lowrank, hyper_hidden, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        base_down.weight.fill_(0.05)
        base_down.weight[hc_lowrank + hc_count :].zero_()
        base_up.weight.fill_(0.1)

    cfg = LoRAConfig(max_lora_rank=8, max_loras=1, lora_dtype=torch.bfloat16, fully_sharded_loras=False)
    punica = _make_real_punica(cfg)
    original_classes = lora_utils._all_lora_classes
    try:
        refresh_all_lora_classes()
        lora_down = lora_utils.from_layer(base_down, 1, cfg, packed, None)
    finally:
        lora_utils._all_lora_classes = original_classes
    assert isinstance(lora_down, AscendMergedColumnParallelLinearVariableSliceWithLoRA)
    lora_down.set_mapping(punica)

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=True, hc_lowrank=hc_lowrank, rms_norm_eps=1e-6)
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        self.hidden_size = hidden_size
        self.use_combine = True
        self.pad_size = 14
        self.hc_norm = torch.nn.RMSNorm(hyper_hidden, dtype=torch.bfloat16)
        with torch.no_grad():
            self.hc_norm.weight.zero_()
        self.input_mix_weight_down_block_inject = base_down
        self.input_mix_weight_up = base_up

    with patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_init):
        hc = AscendTextGatedResidual()

    # Simulate vLLM wrapping the HC projection after model construction / weight prep.
    # Use an NPU-tagged fake weight so only _has_lora_projections() blocks NZ preparation.
    fake_npu_weight = SimpleNamespace(
        dtype=torch.bfloat16,
        device=SimpleNamespace(type="npu"),
        ndim=2,
        shape=(16, 16),
        contiguous=lambda: None,
    )
    hc._textgr_gamma = torch.zeros((hyper_hidden,), dtype=torch.float32)
    hc._textgr_up = fake_npu_weight  # type: ignore[assignment]
    hc.input_mix_weight_down_block_inject = lora_down
    with (
        patch("vllm_ascend.models.qwen4_exp.hc_fused._textgr_decomposed_nz_supported", return_value=True),
        patch.object(hc, "_merged_textgr_down", return_value=fake_npu_weight),
        patch("torch_npu.npu_format_cast", side_effect=AssertionError("LoRA-wrapped HC must not cast NZ weights")),
    ):
        assert hc.prepare_textgr_nz_weights() is False
    hc._textgr_up = base_up.weight.detach().contiguous()

    a_down = torch.full((8, hyper_hidden), 0.1, dtype=torch.bfloat16)
    a_inj = torch.full((8, hyper_hidden), 0.05, dtype=torch.bfloat16)
    b_down = torch.full((hc_lowrank, 8), 0.1, dtype=torch.bfloat16)
    b_inj = torch.full((hc_count, 8), 0.1, dtype=torch.bfloat16)
    lora_down.set_lora(0, [a_down, a_inj, None], [b_down, b_inj, None])

    hidden_states = torch.arange(1, 2 * hyper_hidden + 1, dtype=torch.bfloat16).reshape(2, hyper_hidden) * 0.1
    forbidden_op = Mock(side_effect=AssertionError("LoRA-wrapped HC must not bypass to fused CANN op"))

    with patch.object(
        torch.ops, "cann_ops_transformer", SimpleNamespace(text_gated_residual=forbidden_op), create=True
    ):
        # Row 0 active (adapter 0), Row 1 inactive (base only)
        punica.update_metadata(LoRAMapping([1, 0], [1, 0], is_prefill=False), [1], max_loras=1, vocab_size=32)
        _, mixed_active, inj_active = hc.mix(hidden_states)
        _, mixed_decomp, inj_decomp = hc.mix_textgr_decomposed(hidden_states, use_nz=False)

        # Also exercise combine_and_mix through the LoRA-safe final-injection ABI.
        prev_block = torch.full((2, hidden_size), 0.25, dtype=torch.bfloat16)
        _, mixed_cm, inj_cm = hc.combine_and_mix(hidden_states, prev_block, inj_active)

        # Compare against all-inactive baseline
        punica.update_metadata(LoRAMapping([0, 0], [0, 0], is_prefill=False), [1], max_loras=1, vocab_size=32)
        _, mixed_base, inj_base = hc.mix(hidden_states)

    forbidden_op.assert_not_called()
    assert inj_active is not None and inj_base is not None and inj_cm is not None and inj_decomp is not None
    # Direct decomposed entry must match LoRA mix identically.
    torch.testing.assert_close(mixed_decomp, mixed_active, atol=0.0, rtol=0.0)
    torch.testing.assert_close(inj_decomp, inj_active, atol=0.0, rtol=0.0)
    # Inactive row 1 must match base identically; active row 0 must reflect LoRA delta on both mixed and injection.
    torch.testing.assert_close(mixed_active[1], mixed_base[1], atol=0.0, rtol=0.0)
    torch.testing.assert_close(inj_active[1], inj_base[1], atol=0.0, rtol=0.0)
    assert not torch.allclose(mixed_active[0], mixed_base[0])
    assert not torch.allclose(inj_active[0], inj_base[0])

    # Independent FP32 reference for active row 0 injection (final weight ABI: 2 * sigmoid(logits / hc_count)).
    row0_groups = hidden_states[0:1].float().reshape(1, hc_count, hidden_size)
    row0_norm = (row0_groups * torch.rsqrt(row0_groups.pow(2).mean(dim=-1, keepdim=True) + 1e-6)).reshape(
        1, hyper_hidden
    )
    row0_norm_bf16 = row0_norm.to(torch.bfloat16).float()
    base_logits = row0_norm_bf16 @ base_down.weight[hc_lowrank : hc_lowrank + hc_count].float().t()
    lora_logits = row0_norm_bf16 @ a_inj.float().t() @ b_inj.float().t()
    expected_inj0 = (2.0 * torch.sigmoid((base_logits + lora_logits) / hc_count)).to(torch.bfloat16).squeeze(0)
    torch.testing.assert_close(inj_active[0], expected_inj0, atol=2e-2, rtol=2e-2)
    assert torch.isfinite(mixed_cm).all() and torch.isfinite(inj_cm).all()

    # Up-only LoRA on final mixer (use_combine=False): plain down + LoRA-wrapped up
    # must consume previous layer's final injection weights and return injection=None.
    plain_down = torch.nn.Linear(hyper_hidden, hc_lowrank, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        plain_down.weight.fill_(0.05)
    with patch("vllm.distributed.parallel_state._TP", SimpleNamespace(rank_in_group=0, world_size=1)):
        base_rep_up = ReplicatedLinear(
            hc_lowrank, hyper_hidden, bias=False, params_dtype=torch.bfloat16, return_bias=False
        )
    with torch.no_grad():
        base_rep_up.weight.fill_(0.1)
    base_rep_up.quant_method = SimpleNamespace(apply=lambda m, x, bias=None: F.linear(x, m.weight, bias))
    base_rep_up.forward = lambda x: F.linear(x, base_rep_up.weight)  # type: ignore[method-assign]
    lora_up = ReplicatedLinearWithLoRA(base_rep_up)
    lora_up.create_lora_weights(1, cfg)
    lora_up.set_mapping(punica)
    lora_up.set_lora(
        0,
        torch.full((8, hc_lowrank), 0.2, dtype=torch.bfloat16),
        torch.full((hyper_hidden, 8), 0.25, dtype=torch.bfloat16),
    )

    def fake_final_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=True, hc_lowrank=hc_lowrank, rms_norm_eps=1e-6)
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        self.hidden_size = hidden_size
        self.use_combine = False
        self.pad_size = 0
        self.hc_norm = torch.nn.RMSNorm(hyper_hidden, dtype=torch.bfloat16)
        with torch.no_grad():
            self.hc_norm.weight.zero_()
        self.input_mix_weight_down = plain_down
        self.input_mix_weight_up = base_rep_up

    with patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_final_init):
        final_mixer = AscendTextGatedResidual()
    final_mixer._textgr_gamma = torch.zeros((hyper_hidden,), dtype=torch.float32)
    final_mixer.input_mix_weight_up = lora_up
    with patch.object(
        torch.ops, "cann_ops_transformer", SimpleNamespace(text_gated_residual=forbidden_op), create=True
    ):
        punica.update_metadata(LoRAMapping([1, 0], [1, 0], is_prefill=False), [1], max_loras=1, vocab_size=32)
        _, final_active, final_inj = final_mixer.combine_and_mix(hidden_states, prev_block, inj_active)
        punica.update_metadata(LoRAMapping([0, 0], [0, 0], is_prefill=False), [1], max_loras=1, vocab_size=32)
        _, final_base, _ = final_mixer.combine_and_mix(hidden_states, prev_block, inj_active)
    assert final_inj is None
    torch.testing.assert_close(final_active[1], final_base[1], atol=0.0, rtol=0.0)
    assert not torch.allclose(final_active[0], final_base[0])


@pytest.mark.parametrize(
    ("max_loras", "global_mapping", "is_prefill"),
    [
        (1, [1, 1, 0, 0], False),
        (1, [0, 0, 1, 1], True),
        (2, [1, 0, 2, 1], False),
        (2, [1, 0, 2, 1], True),
    ],
)
def test_qwen4_exp_hc_sequence_parallel_aligns_rank_local_lora_indices(
    max_loras: int,
    global_mapping: list[int],
    is_prefill: bool,
) -> None:
    """Under TP=2 HC SP, rank 0 and rank 1 must each consume their own token slice of LoRA slots."""
    hc_count, hidden_size, hc_lowrank = 2, 8, 16
    hyper_hidden = hc_count * hidden_size
    output_sizes = [hc_lowrank, hc_count, 14]
    packed = ["input_mix_weight_down", "block_inject_weight", "_input_mix_padding"]

    base_down = _make_real_merged_layer(hyper_hidden, output_sizes, dtype=torch.bfloat16, tp_size=1)
    base_up = torch.nn.Linear(hc_lowrank, hyper_hidden, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        base_down.weight.fill_(0.05)
        base_down.weight[hc_lowrank + hc_count :].zero_()
        base_up.weight.fill_(0.1)

    cfg = LoRAConfig(
        max_lora_rank=8,
        max_loras=max_loras,
        lora_dtype=torch.bfloat16,
        fully_sharded_loras=(max_loras > 1),
    )
    punica = _make_real_punica(cfg, max_tokens=8)
    original_classes = lora_utils._all_lora_classes
    try:
        refresh_all_lora_classes()
        lora_down = lora_utils.from_layer(base_down, max_loras, cfg, packed, None)
    finally:
        lora_utils._all_lora_classes = original_classes
    assert isinstance(lora_down, MergedColumnParallelLinearVariableSliceWithLoRA)
    lora_down.set_mapping(punica)
    lora_down.set_lora(
        0,
        [
            torch.full((8, hyper_hidden), 0.1, dtype=torch.bfloat16),
            torch.full((8, hyper_hidden), 0.08, dtype=torch.bfloat16),
            None,
        ],
        [
            torch.full((hc_lowrank, 8), 0.1, dtype=torch.bfloat16),
            torch.full((hc_count, 8), 0.12, dtype=torch.bfloat16),
            None,
        ],
    )
    if max_loras > 1:
        lora_down.set_lora(
            1,
            [
                torch.full((8, hyper_hidden), -0.12, dtype=torch.bfloat16),
                torch.full((8, hyper_hidden), -0.09, dtype=torch.bfloat16),
                None,
            ],
            [
                torch.full((hc_lowrank, 8), 0.15, dtype=torch.bfloat16),
                torch.full((hc_count, 8), 0.14, dtype=torch.bfloat16),
                None,
            ],
        )

    def fake_init(self, *_args, **_kwargs):
        torch.nn.Module.__init__(self)
        self.config = SimpleNamespace(hc_per_branch_norm=True, hc_lowrank=hc_lowrank, rms_norm_eps=1e-6)
        self.hc_count = hc_count
        self.hc_lowrank = hc_lowrank
        self.hidden_size = hidden_size
        self.use_combine = True
        self.pad_size = 14
        self.hc_norm = torch.nn.RMSNorm(hyper_hidden, dtype=torch.bfloat16)
        with torch.no_grad():
            self.hc_norm.weight.zero_()
        self.input_mix_weight_down_block_inject = base_down
        self.input_mix_weight_up = base_up

    sp_vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=2, enable_hc_sp=False, use_sequence_parallel_moe=True)
    )
    with (
        patch.object(AscendTextGatedResidual.__bases__[0], "__init__", fake_init),
        patch("vllm.config.get_current_vllm_config", return_value=sp_vllm_config),
    ):
        hc = AscendTextGatedResidual()
    assert hc._use_hc_sequence_parallel is True
    hc._textgr_gamma = torch.zeros((hyper_hidden,), dtype=torch.float32)
    hc.input_mix_weight_down_block_inject = lora_down

    # Unsharded reference on all 4 tokens
    global_x = torch.arange(1, 4 * hyper_hidden + 1, dtype=torch.bfloat16).reshape(4, hyper_hidden) * 0.05
    lora_ids = list(range(1, max_loras + 1))
    punica.update_metadata(LoRAMapping(global_mapping, global_mapping, is_prefill=is_prefill), lora_ids, max_loras, 32)
    with patch("vllm.distributed.get_tensor_model_parallel_world_size", return_value=1):
        _, ref_mixed, ref_inj = hc.mix(global_x)
    assert ref_inj is not None

    # Sharded TP=2: each rank runs on its own 2-token chunk and must match the global slice exactly.
    for tp_rank in (0, 1):
        chunk_x = global_x[tp_rank * 2 : (tp_rank + 1) * 2]
        with (
            patch("vllm.distributed.get_tensor_model_parallel_world_size", return_value=2),
            patch("vllm.distributed.get_tensor_model_parallel_rank", return_value=tp_rank),
        ):
            _, shard_mixed, shard_inj = hc.mix(chunk_x)
        assert shard_inj is not None
        torch.testing.assert_close(shard_mixed, ref_mixed[tp_rank * 2 : (tp_rank + 1) * 2], atol=0.0, rtol=0.0)
        torch.testing.assert_close(shard_inj, ref_inj[tp_rank * 2 : (tp_rank + 1) * 2], atol=0.0, rtol=0.0)
    assert punica._token_offset == 0 and punica._token_sharded is False

    # Verify fullgraph=True torch.compile preserves rank-1 token_offset across the custom_op boundary.
    chunk_rank1 = global_x[2:4]
    with patch("vllm.distributed.parallel_state._TP", SimpleNamespace(rank_in_group=1, world_size=2)):
        compiled_mix = torch.compile(lambda t: hc.mix(t), backend="eager", fullgraph=True)
        _, comp_mixed, comp_inj = compiled_mix(chunk_rank1)
    assert comp_inj is not None
    torch.testing.assert_close(comp_mixed, ref_mixed[2:4], atol=0.0, rtol=0.0)
    torch.testing.assert_close(comp_inj, ref_inj[2:4], atol=0.0, rtol=0.0)
    assert punica._token_offset == 0 and punica._token_sharded is False


def test_shared_experts_dp_and_sp_lora_rank_local_routing() -> None:
    """Shared-expert DP and SP+DP must apply rank-local Punica token offsets across
    gate_up_proj, down_proj, and scalar (1,) expert_gate while SP-only preserves global indexing."""
    from vllm_ascend.ops.fused_moe.dataclass.shared_experts import PreparedSharedExpertInput, RoutedMoEMilestones
    from vllm_ascend.ops.fused_moe.shared_experts import AscendSharedExperts, SharedExpertParallelMode
    from vllm_ascend.quantization.quant_type import QuantType

    hidden_size, inter_size, rank = 16, 16, 8
    lora_config = LoRAConfig(
        max_lora_rank=rank,
        max_loras=2,
        fully_sharded_loras=False,
        lora_dtype=torch.bfloat16,
    )
    with (
        patch("vllm_ascend.lora.punica_npu.refresh_all_lora_classes"),
        patch.object(torch.ops, "_C_ascend", SimpleNamespace(), create=True),
    ):
        punica = PunicaWrapperNPU(16, 8, torch.device("cpu"), lora_config=lora_config)

    rng = torch.Generator().manual_seed(314)

    def _make_lora_linear(in_dim: int, out_dim: int, a0: float, b0: float, a1: float, b1: float):
        with patch("vllm.distributed.parallel_state._TP", SimpleNamespace(rank_in_group=0, world_size=1)):
            base = ReplicatedLinear(in_dim, out_dim, bias=False, params_dtype=torch.bfloat16)
            with torch.no_grad():
                base.weight.copy_(torch.randn(base.weight.shape, generator=rng, dtype=torch.bfloat16) * 0.1)
            cpu_qm = SimpleNamespace(apply=lambda m, x, bias=None: F.linear(x, m.weight, bias))
            base.quant_method = cpu_qm
            base.custom_op.quant_method = cpu_qm
            wrapped = lora_utils.from_layer(base, 2, lora_config, [], None)
        assert isinstance(wrapped, ReplicatedLinearWithLoRA)
        wrapped.set_mapping(punica)
        wrapped.set_lora(
            0,
            torch.full((rank, in_dim), a0, dtype=torch.bfloat16),
            torch.full((out_dim, rank), b0, dtype=torch.bfloat16),
        )
        wrapped.set_lora(
            1,
            torch.full((rank, in_dim), a1, dtype=torch.bfloat16),
            torch.full((out_dim, rank), b1, dtype=torch.bfloat16),
        )
        return wrapped

    class _SharedLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = _make_lora_linear(hidden_size, inter_size, 0.08, 0.06, -0.05, 0.07)
            self.act_fn = torch.nn.SiLU()
            self.down_proj = _make_lora_linear(inter_size, hidden_size, 0.07, 0.05, -0.06, 0.04)
            self.expert_gate = _make_lora_linear(hidden_size, 1, 0.15, 0.2, -0.12, 0.18)

    shared_layer = _SharedLayer()
    shared_layer_no_gate_lora = _SharedLayer()
    shared_layer_no_gate_lora.load_state_dict(shared_layer.state_dict())
    shared_layer_no_gate_lora.expert_gate.reset_lora(0)
    shared_layer_no_gate_lora.expert_gate.reset_lora(1)

    def _make_executor(
        layer: torch.nn.Module,
        *,
        tp_rank: int,
        tp_size: int,
        weights_replicated: bool,
        is_sp: bool,
    ) -> AscendSharedExperts:
        tp_group = SimpleNamespace(
            rank_in_group=tp_rank,
            world_size=tp_size,
            all_gather=lambda t, dim=0: t,
        )
        moe_config = SimpleNamespace(
            hidden_dim=hidden_size,
            in_dtype=torch.bfloat16,
            swiglu_limit=None,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            is_sequence_parallel=is_sp,
            tp_group=tp_group,
        )
        ascend_cfg = SimpleNamespace(
            multistream_overlap_shared_expert=False,
            enable_shared_expert_dp=weights_replicated,
        )
        with (
            patch("vllm_ascend.ops.fused_moe.shared_experts.get_ascend_config", return_value=ascend_cfg),
            patch("vllm_ascend.ops.fused_moe.shared_experts.shared_expert_tp_enable", return_value=False),
            patch("vllm_ascend.ops.fused_moe.shared_experts.get_current_vllm_config", return_value=None),
            patch("vllm_ascend.ops.fused_moe.shared_experts.use_cann_megamoe", return_value=False),
        ):
            return AscendSharedExperts(layer, moe_config, QuantType.NONE, None)  # type: ignore[arg-type]

    def _run_sharded_dp(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        rank_outputs: list[torch.Tensor] = []
        for tp_rank in (0, 1):
            ex = _make_executor(layer, tp_rank=tp_rank, tp_size=2, weights_replicated=True, is_sp=False)
            assert ex.parallel_mode() is SharedExpertParallelMode.SHARED_EXPERT_DATA_PARALLEL_ONLY
            milestones = RoutedMoEMilestones()
            prepared = PreparedSharedExpertInput(hidden_states=x, is_gathered=False)
            local_x, local_dp_meta = ex._prepare_execution_input(prepared, milestones, ex.parallel_mode())
            assert local_dp_meta is not None
            ex.moe_config.tp_group.all_gather = lambda t, dim=0: t
            submitted = ex.enqueue_gate_up_after_router(
                SimpleNamespace(hidden_states=local_x, gate_up_input=local_x, local_dp_metadata=local_dp_meta),  # type: ignore[arg-type]
                None,
            )
            assert punica._token_offset == 0 and punica._token_sharded is False
            local_out = ex._finish_shared_mlp(submitted, milestones)
            assert punica._token_offset == 0 and punica._token_sharded is False
            rank_outputs.append(local_out)
        return torch.cat(rank_outputs, dim=0)[: x.shape[0]]

    # 1. Exact DP counterexample: 4 tokens [inactive, inactive, active0, active0],
    # plus mixed 4 tokens and odd padded 3 tokens [active0, inactive, active1].
    for index_mapping in ([0, 0, 1, 1], [1, 0, 2, 1], [1, 0, 2]):
        num_tokens = len(index_mapping)
        global_x = torch.arange(1, num_tokens * hidden_size + 1, dtype=torch.bfloat16).reshape(num_tokens, hidden_size)
        global_x = global_x * 0.05
        punica.update_metadata(
            LoRAMapping(index_mapping, index_mapping, is_prefill=True),
            [1, 2],
            max_loras=2,
            vocab_size=32,
        )
        ref_ex = _make_executor(shared_layer, tp_rank=0, tp_size=1, weights_replicated=False, is_sp=False)
        ref_out = ref_ex.forward(
            PreparedSharedExpertInput(hidden_states=global_x, is_gathered=False), RoutedMoEMilestones()
        )

        dp_out = _run_sharded_dp(shared_layer, global_x)
        torch.testing.assert_close(dp_out, ref_out, atol=0.0, rtol=0.0)

        # Mutation guard: rank-1 active rows must reflect expert_gate LoRA delta (differs when gate LoRA is reset).
        dp_no_gate = _run_sharded_dp(shared_layer_no_gate_lora, global_x)
        assert not torch.allclose(dp_out[-1], dp_no_gate[-1], atol=1e-4, rtol=1e-4)

    # 2. SEQUENCE_PARALLEL_SEDP (TP=2, SP + replicated weights): rank shards match global reference.
    global_x4 = torch.arange(1, 4 * hidden_size + 1, dtype=torch.bfloat16).reshape(4, hidden_size) * 0.05
    punica.update_metadata(LoRAMapping([0, 0, 1, 2], [0, 0, 1, 2], is_prefill=True), [1, 2], max_loras=2, vocab_size=32)
    ref_ex = _make_executor(shared_layer, tp_rank=0, tp_size=1, weights_replicated=False, is_sp=False)
    ref_out4 = ref_ex.forward(
        PreparedSharedExpertInput(hidden_states=global_x4, is_gathered=False), RoutedMoEMilestones()
    )
    sedp_chunks: list[torch.Tensor] = []
    for tp_rank in (0, 1):
        ex = _make_executor(shared_layer, tp_rank=tp_rank, tp_size=2, weights_replicated=True, is_sp=True)
        assert ex.parallel_mode() is SharedExpertParallelMode.SEQUENCE_PARALLEL_SEDP
        shard_x = global_x4[tp_rank * 2 : (tp_rank + 1) * 2]
        shard_out = ex.forward(
            PreparedSharedExpertInput(hidden_states=shard_x, is_gathered=False), RoutedMoEMilestones()
        )
        sedp_chunks.append(shard_out)
    torch.testing.assert_close(torch.cat(sedp_chunks, dim=0), ref_out4, atol=0.0, rtol=0.0)

    # 3. SEQUENCE_PARALLEL_ONLY (gathered to full activations before projection): keeps global offset=0.
    sp_only_ex = _make_executor(shared_layer, tp_rank=1, tp_size=2, weights_replicated=False, is_sp=True)
    assert sp_only_ex.parallel_mode() is SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY
    with (
        patch.object(sp_only_ex, "_gather_sp_input", return_value=global_x4),
        patch.object(sp_only_ex, "_pad_and_reduce_scatter", side_effect=lambda t: t),
    ):
        sp_only_out = sp_only_ex.forward(
            PreparedSharedExpertInput(hidden_states=global_x4[2:4], is_gathered=False),
            RoutedMoEMilestones(),
        )
    torch.testing.assert_close(sp_only_out, ref_out4, atol=0.0, rtol=0.0)

    # 4. fullgraph=True + mark_dynamic(dim=0) on TP=2 rank-1 SEQUENCE_PARALLEL_SEDP across varying shard lengths.
    ex_rank1 = _make_executor(shared_layer, tp_rank=1, tp_size=2, weights_replicated=True, is_sp=True)
    compile_count = 0
    inner_backend = torch._dynamo.lookup_backend("eager")

    def _counting_backend(gm, example_inputs):
        nonlocal compile_count
        compile_count += 1
        return inner_backend(gm, example_inputs)

    def _sedp_rank1_forward(shard_x: torch.Tensor) -> torch.Tensor:
        return ex_rank1.forward(
            PreparedSharedExpertInput(hidden_states=shard_x, is_gathered=False), RoutedMoEMilestones()
        )

    torch._dynamo.reset()
    compiled_sedp = torch.compile(_sedp_rank1_forward, backend=_counting_backend, fullgraph=True)
    for mapping in ([0, 0, 1, 2], [1, 2, 0, 2, 1, 0]):
        half = len(mapping) // 2
        x_full = torch.arange(1, len(mapping) * hidden_size + 1, dtype=torch.bfloat16)
        x_full = x_full.reshape(len(mapping), hidden_size) * 0.03
        punica.update_metadata(LoRAMapping(mapping, mapping, is_prefill=True), [1, 2], max_loras=2, vocab_size=32)
        ref_full = ref_ex.forward(
            PreparedSharedExpertInput(hidden_states=x_full, is_gathered=False), RoutedMoEMilestones()
        )
        shard_rank1 = x_full[half : 2 * half].clone()
        torch._dynamo.mark_dynamic(shard_rank1, 0)
        got_rank1 = compiled_sedp(shard_rank1)
        torch.testing.assert_close(got_rank1, ref_full[half : 2 * half], atol=0.0, rtol=0.0)
        assert punica._token_offset == 0 and punica._token_sharded is False
    assert compile_count == 1
    torch._dynamo.reset()

    # 5. Targeted shared-only W8A8 LoRA (down_proj wrapped, routed lora_context=None) and
    # expert_gate-only LoRA (gate_up_proj/down_proj unwrapped) must stay on LINEAR_WRAPPER,
    # skip overlap pre-quantization, and apply rank-1 DP LoRA deltas accurately.
    from vllm_ascend.ops.fused_moe.shared_experts import SharedExpertMLPPath

    def _make_plain_w8a8_linear(in_dim: int, out_dim: int) -> ReplicatedLinear:
        with patch("vllm.distributed.parallel_state._TP", SimpleNamespace(rank_in_group=0, world_size=1)):
            base = ReplicatedLinear(in_dim, out_dim, bias=False, params_dtype=torch.bfloat16)
        with torch.no_grad():
            base.weight.copy_(torch.randn(base.weight.shape, generator=rng, dtype=torch.bfloat16) * 0.1)
        forbidden_prep = Mock(side_effect=AssertionError("LoRA-wrapped shared expert must skip overlap prep"))
        qm = SimpleNamespace(
            apply=lambda m, x, bias=None: F.linear(x, m.weight, bias),
            quant_type=QuantType.W8A8,
            prepare_input_for_overlap=forbidden_prep,
        )
        base.quant_method = qm
        base.custom_op.quant_method = qm
        base.weight_scale = torch.ones((out_dim,), dtype=torch.float32)
        base.output_size_per_partition = out_dim
        return base

    w8a8_gate_up = _make_plain_w8a8_linear(hidden_size, 128)
    w8a8_down_base = _make_plain_w8a8_linear(128, hidden_size)
    with patch("vllm.distributed.parallel_state._TP", SimpleNamespace(rank_in_group=0, world_size=1)):
        w8a8_down_lora = lora_utils.from_layer(w8a8_down_base, 2, lora_config, [], None)
    assert isinstance(w8a8_down_lora, ReplicatedLinearWithLoRA)
    assert hasattr(w8a8_down_lora, "weight_scale")
    w8a8_down_lora.set_mapping(punica)
    w8a8_down_lora.set_lora(
        0,
        torch.full((rank, 128), 0.08, dtype=torch.bfloat16),
        torch.full((hidden_size, rank), 0.07, dtype=torch.bfloat16),
    )

    w8a8_shared_only = torch.nn.Module()
    w8a8_shared_only.gate_up_proj = w8a8_gate_up
    w8a8_shared_only.act_fn = torch.nn.SiLU()
    w8a8_shared_only.down_proj = w8a8_down_lora

    def _make_quant_executor(
        layer: torch.nn.Module, *, tp_rank: int, tp_size: int, overlap: bool
    ) -> AscendSharedExperts:
        tp_group = SimpleNamespace(rank_in_group=tp_rank, world_size=tp_size, all_gather=lambda t, dim=0: t)
        moe_config = SimpleNamespace(
            hidden_dim=hidden_size,
            in_dtype=torch.bfloat16,
            swiglu_limit=None,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            is_sequence_parallel=False,
            tp_group=tp_group,
        )
        ascend_cfg = SimpleNamespace(
            multistream_overlap_shared_expert=overlap,
            enable_shared_expert_dp=(tp_size > 1),
        )
        dummy_qm = SimpleNamespace(process_weights_after_loading=lambda *a, **kw: None)
        with (
            patch("vllm_ascend.ops.fused_moe.shared_experts.get_ascend_config", return_value=ascend_cfg),
            patch("vllm_ascend.ops.fused_moe.shared_experts.shared_expert_tp_enable", return_value=False),
            patch("vllm_ascend.ops.fused_moe.shared_experts.get_current_vllm_config", return_value=None),
            patch("vllm_ascend.ops.fused_moe.shared_experts.use_cann_megamoe", return_value=False),
        ):
            return AscendSharedExperts(layer, moe_config, QuantType.W8A8, dummy_qm)  # type: ignore[arg-type]

    w8a8_ex_overlap = _make_quant_executor(w8a8_shared_only, tp_rank=1, tp_size=2, overlap=True)
    assert w8a8_ex_overlap.lora_context is None
    assert w8a8_ex_overlap._select_mlp_path() is SharedExpertMLPPath.LINEAR_WRAPPER
    probe = torch.ones((2, 128), dtype=torch.bfloat16)
    assert w8a8_ex_overlap._prepare_linear_input_for_overlap(w8a8_down_lora, probe) is probe

    punica.update_metadata(LoRAMapping([0, 0, 1, 1], [0, 0, 1, 1], is_prefill=True), [1, 2], max_loras=2, vocab_size=32)
    w8a8_ref_ex = _make_quant_executor(w8a8_shared_only, tp_rank=0, tp_size=1, overlap=False)
    with (
        patch("torch_npu.npu_dynamic_quant", side_effect=AssertionError("must not bypass to A8_INT_FUSED")),
        patch("torch_npu.npu_quant_matmul", side_effect=AssertionError("must not bypass to A8_INT_FUSED")),
    ):
        w8a8_ref = w8a8_ref_ex.forward(
            PreparedSharedExpertInput(hidden_states=global_x4, is_gathered=False), RoutedMoEMilestones()
        )
        w8a8_dp_chunks: list[torch.Tensor] = []
        for tp_rank in (0, 1):
            ex = _make_quant_executor(w8a8_shared_only, tp_rank=tp_rank, tp_size=2, overlap=False)
            local_x, dp_meta = ex._prepare_execution_input(
                PreparedSharedExpertInput(hidden_states=global_x4, is_gathered=False),
                RoutedMoEMilestones(),
                ex.parallel_mode(),
            )
            sub = ex.enqueue_gate_up_after_router(
                SimpleNamespace(hidden_states=local_x, gate_up_input=local_x, local_dp_metadata=dp_meta),  # type: ignore[arg-type]
                None,
            )
            w8a8_dp_chunks.append(ex._finish_shared_mlp(sub, RoutedMoEMilestones()))
    w8a8_dp_out = torch.cat(w8a8_dp_chunks, dim=0)
    torch.testing.assert_close(w8a8_dp_out, w8a8_ref, atol=0.0, rtol=0.0)
    w8a8_down_lora.reset_lora(0)
    w8a8_no_lora = w8a8_ref_ex.forward(
        PreparedSharedExpertInput(hidden_states=global_x4, is_gathered=False), RoutedMoEMilestones()
    )
    assert not torch.allclose(w8a8_dp_out[2:], w8a8_no_lora[2:], atol=1e-4, rtol=1e-4)

    # 6. Targeted expert_gate-only adapter (gate_up_proj and down_proj unwrapped) must be discovered independently.
    gate_only_layer = torch.nn.Module()
    gate_only_layer.gate_up_proj = _make_plain_w8a8_linear(hidden_size, 128)
    gate_only_layer.act_fn = torch.nn.SiLU()
    gate_only_layer.down_proj = _make_plain_w8a8_linear(128, hidden_size)
    gate_only_layer.expert_gate = _make_lora_linear(hidden_size, 1, 0.15, 0.2, -0.12, 0.18)
    gate_only_ex = _make_quant_executor(gate_only_layer, tp_rank=1, tp_size=2, overlap=True)
    assert gate_only_ex._has_lora() is True
    assert gate_only_ex._select_mlp_path() is SharedExpertMLPPath.LINEAR_WRAPPER
    gate_only_ref = _make_quant_executor(gate_only_layer, tp_rank=0, tp_size=1, overlap=False).forward(
        PreparedSharedExpertInput(hidden_states=global_x4, is_gathered=False), RoutedMoEMilestones()
    )
    gate_only_chunks: list[torch.Tensor] = []
    for tp_rank in (0, 1):
        ex = _make_quant_executor(gate_only_layer, tp_rank=tp_rank, tp_size=2, overlap=False)
        local_x, dp_meta = ex._prepare_execution_input(
            PreparedSharedExpertInput(hidden_states=global_x4, is_gathered=False),
            RoutedMoEMilestones(),
            ex.parallel_mode(),
        )
        sub = ex.enqueue_gate_up_after_router(
            SimpleNamespace(hidden_states=local_x, gate_up_input=local_x, local_dp_metadata=dp_meta),  # type: ignore[arg-type]
            None,
        )
        gate_only_chunks.append(ex._finish_shared_mlp(sub, RoutedMoEMilestones()))
    gate_only_dp = torch.cat(gate_only_chunks, dim=0)
    torch.testing.assert_close(gate_only_dp, gate_only_ref, atol=0.0, rtol=0.0)
    gate_only_layer.expert_gate.reset_lora(0)
    gate_only_no_lora = _make_quant_executor(gate_only_layer, tp_rank=0, tp_size=1, overlap=False).forward(
        PreparedSharedExpertInput(hidden_states=global_x4, is_gathered=False), RoutedMoEMilestones()
    )
    assert not torch.allclose(gate_only_dp[2:], gate_only_no_lora[2:], atol=1e-4, rtol=1e-4)

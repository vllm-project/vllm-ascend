# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CompilationMode

from vllm_ascend.attention import gdn
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import HardwareCapability, get_hardware_profile
from vllm_ascend.models.qwen4_exp import model
from vllm_ascend.ops import head_parallel


@pytest.mark.parametrize("device_type", list(AscendDeviceType))
@pytest.mark.parametrize(
    ("tp", "pcp", "hc_sp", "moe_sp", "has_gdn", "local_gdn", "expect_mode"),
    [
        (2, 2, True, False, True, True, "combined"),
        (2, 2, True, False, True, False, "combined"),
        (2, 2, False, True, True, False, "combined"),
        (2, 2, False, False, True, True, "pcp"),
        (2, 2, True, False, False, False, "none"),
        (2, 1, True, False, True, True, "none"),
        (1, 2, True, False, True, True, "pcp"),
    ],
)
def test_head_parallel_group_uses_global_model_config(
    tp, pcp, hc_sp, moe_sp, has_gdn, local_gdn, expect_mode, device_type, monkeypatch
):
    profile = get_hardware_profile(device_type)
    if not profile.supports(HardwareCapability.STANDARD_MAMBA_PATCH):
        expect_mode = "none"
    build_combined = expect_mode == "combined"
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=1,
            enable_hc_sp=hc_sp,
            use_sequence_parallel_moe=moe_sp,
            use_ubatching=False,
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                layer_types=["linear_attention" if has_gdn else "full_attention", "full_attention"],
                linear_num_key_heads=16,
                linear_num_value_heads=24,
            ),
        ),
    )
    stage_layer = SimpleNamespace(linear_attn=SimpleNamespace()) if local_gdn else SimpleNamespace()
    pcp_group = SimpleNamespace(world_size=pcp)
    combined_group = SimpleNamespace(world_size=tp * pcp)
    create_group = Mock(return_value=combined_group)
    shard_layer = Mock()

    def init_layers(self, **kwargs):
        torch.nn.Module.__init__(self)
        assert create_group.call_count == int(build_combined)
        self.layers = [stage_layer]
        self.start_layer, self.end_layer = 0, 1

    monkeypatch.setattr(model, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(model, "get_pcp_group", lambda: pcp_group)
    monkeypatch.setattr(head_parallel, "get_tp_group", lambda: SimpleNamespace(world_size=tp))
    monkeypatch.setattr(head_parallel, "get_pcp_group", lambda: pcp_group)
    monkeypatch.setattr(head_parallel, "get_world_group", lambda: SimpleNamespace(local_rank=0, backend="hccl"))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: tp * pcp * 2)
    monkeypatch.setattr(head_parallel, "init_model_parallel_group", create_group)
    monkeypatch.setattr(gdn, "shard_gdn_heads_over_pcp", shard_layer)
    monkeypatch.setattr(model.AscendQwen4ExpModel.__bases__[0], "__init__", init_layers)

    backbone = model.AscendQwen4ExpModel(vllm_config=config)
    expected_group = {"combined": combined_group, "pcp": pcp_group, "none": None}[expect_mode]
    assert backbone._head_parallel_group is expected_group
    if local_gdn:
        assert stage_layer.linear_attn.use_contiguous_conv_indices is True
        assert stage_layer.linear_attn.use_packed_gdn is True
    if build_combined:
        create_group.assert_called_once_with([[0, 1, 2, 3], [4, 5, 6, 7]], 0, "hccl", group_name="head_parallel")
    if pcp > 1 and local_gdn:
        shard_layer.assert_called_once_with(
            stage_layer.linear_attn, config.parallel_config, head_parallel_group=expected_group
        )
    else:
        shard_layer.assert_not_called()


@pytest.mark.parametrize(
    ("dp", "pcp", "expected"),
    [(1, 1, ["base"]), (4, 1, ["base"]), (1, 2, ["PCP"]), (2, 2, ["PCP"]), (4, 2, ["PCP"]), (1, 4, ["PCP"])],
)
def test_ple_construction_and_registration(monkeypatch, dp, pcp, expected):
    calls = []
    registry: dict[str, object] = {}
    text = SimpleNamespace(layer_types=[], linear_num_key_heads=16, linear_num_value_heads=24)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text),
        parallel_config=SimpleNamespace(
            use_ubatching=False,
            data_parallel_size=dp,
            prefill_context_parallel_size=pcp,
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(mode=CompilationMode.NONE, static_forward_context=registry),
    )
    prefix = "model.layers.2.ple"

    class RecordingPLE:
        def __init__(self, cfg, vllm_config, *, prefix, layer_idx, ple_dense_layer_id, use_sequence_parallel):
            assert cfg is text and vllm_config is config
            assert (layer_idx, ple_dense_layer_id, use_sequence_parallel) == (2, 1, False)
            assert prefix not in registry
            self.prefix = prefix
            self.ple_dense_layer_id = ple_dense_layer_id
            registry[prefix] = self
            calls.append("base" if type(self) is RecordingPLE else "PCP")

    class RecordingPCPPLE(RecordingPLE):
        pass

    def init_decoder(self, *, vllm_config, prefix):
        torch.nn.Module.__init__(self)
        self.config = text
        ple = model.upstream_model.Qwen4ExpPLELayer(
            text, vllm_config=vllm_config, prefix=prefix, layer_idx=2, ple_dense_layer_id=1, use_sequence_parallel=False
        )
        self.layers = [SimpleNamespace(ple=ple, layer_idx=2, use_hc_sequence_parallel=False), SimpleNamespace(ple=None)]
        self.start_layer, self.end_layer = 0, len(self.layers)

    monkeypatch.setattr(model, "Qwen4ExpPLELayer", RecordingPLE)
    monkeypatch.setattr(model, "AscendPCPPLELayer", RecordingPCPPLE)
    monkeypatch.setattr(model.AscendQwen4ExpModel.__bases__[0], "__init__", init_decoder)
    backbone = model.AscendQwen4ExpModel(vllm_config=config, prefix=prefix)
    assert calls == expected
    assert registry[prefix] is backbone.layers[0].ple
    assert backbone.layers[1].ple is None

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.config import CUDAGraphMode

from vllm_ascend.attention import gdn
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.qwen4_exp import model
from vllm_ascend.ops import head_parallel


@pytest.mark.parametrize(
    ("enforce_eager", "cudagraph_mode", "expected"),
    [
        (True, None, True),
        (True, CUDAGraphMode.NONE, True),
        (False, None, False),
        (False, CUDAGraphMode.NONE, True),
        (False, CUDAGraphMode.FULL_DECODE_ONLY, True),
        (False, CUDAGraphMode.PIECEWISE, False),
        (False, CUDAGraphMode.FULL_AND_PIECEWISE, False),
        (False, CUDAGraphMode.FULL, False),
    ],
)
def test_reverse_pcp_group_allowed_whenever_prefill_is_eager(enforce_eager, cudagraph_mode, expected, monkeypatch):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
            enable_hc_sp=False,
            use_sequence_parallel_moe=False,
            use_ubatching=False,
        ),
        model_config=SimpleNamespace(
            enforce_eager=enforce_eager,
            hf_text_config=SimpleNamespace(
                layer_types=["linear_attention"], linear_num_key_heads=8, linear_num_value_heads=8
            ),
        ),
        compilation_config=SimpleNamespace(cudagraph_mode=cudagraph_mode),
    )
    create_reverse = Mock()
    shard_layer = Mock()

    def init_layers(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.layers = [SimpleNamespace(linear_attn=SimpleNamespace())]
        self.start_layer, self.end_layer = 0, 1

    monkeypatch.setattr(head_parallel, "create_reverse_pcp_group", create_reverse)
    monkeypatch.setattr(gdn, "shard_gdn_heads_over_pcp", shard_layer)
    monkeypatch.setattr(model.AscendQwen4ExpModel.__bases__[0], "__init__", init_layers)

    backbone = model.AscendQwen4ExpModel(vllm_config=config)
    assert create_reverse.call_count == int(expected)
    assert backbone._reverse_pcp_group is (create_reverse.return_value if expected else None)


@pytest.mark.parametrize("device_type", list(AscendDeviceType))
@pytest.mark.parametrize(
    ("tp", "pcp", "hc_sp", "moe_sp", "has_gdn", "local_gdn", "build_group"),
    [
        (2, 2, True, False, True, True, True),
        (2, 2, True, False, True, False, True),
        (2, 2, False, True, True, False, True),
        (2, 2, False, False, True, True, False),
        (2, 2, True, False, False, False, False),
        (2, 1, True, False, True, True, False),
        (1, 2, True, False, True, True, False),
        (1, 4, False, False, True, False, False),
        (1, 4, False, False, False, False, False),
    ],
)
def test_head_parallel_group_uses_global_model_config(
    tp, pcp, hc_sp, moe_sp, has_gdn, local_gdn, build_group, device_type, monkeypatch
):
    build_group = build_group and device_type in (AscendDeviceType.A2, AscendDeviceType.A3)
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=1,
            enable_hc_sp=hc_sp,
            use_sequence_parallel_moe=moe_sp,
            use_ubatching=False,
        ),
        model_config=SimpleNamespace(
            enforce_eager=True,
            hf_text_config=SimpleNamespace(
                layer_types=["linear_attention" if has_gdn else "full_attention", "full_attention"],
                linear_num_key_heads=16,
                linear_num_value_heads=24,
            ),
        ),
    )
    stage_layer = SimpleNamespace(linear_attn=SimpleNamespace()) if local_gdn else SimpleNamespace()
    group = SimpleNamespace(world_size=tp * pcp)
    create_group = Mock(return_value=group)
    create_reverse = Mock()
    shard_layer = Mock()

    def init_layers(self, **kwargs):
        torch.nn.Module.__init__(self)
        assert create_group.call_count == int(build_group)
        self.layers = [stage_layer]
        self.start_layer, self.end_layer = 0, 1

    monkeypatch.setattr(model, "get_ascend_device_type", lambda: device_type)
    monkeypatch.setattr(head_parallel, "get_tp_group", lambda: SimpleNamespace(world_size=tp))
    monkeypatch.setattr(head_parallel, "get_pcp_group", lambda: SimpleNamespace(world_size=pcp))
    monkeypatch.setattr(head_parallel, "get_world_group", lambda: SimpleNamespace(local_rank=0, backend="hccl"))
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: tp * pcp * 2)
    monkeypatch.setattr(head_parallel, "init_model_parallel_group", create_group)
    monkeypatch.setattr(head_parallel, "create_reverse_pcp_group", create_reverse)
    monkeypatch.setattr(gdn, "shard_gdn_heads_over_pcp", shard_layer)
    monkeypatch.setattr(model.AscendQwen4ExpModel.__bases__[0], "__init__", init_layers)

    backbone = model.AscendQwen4ExpModel(vllm_config=config)
    expected_group = group if build_group else None
    assert backbone._head_parallel_group is expected_group
    use_reverse = tp == 1 and pcp > 1 and has_gdn
    assert create_reverse.call_count == int(use_reverse)
    expected_reverse = create_reverse.return_value if use_reverse else None
    assert backbone._reverse_pcp_group is expected_reverse
    if local_gdn:
        assert stage_layer.linear_attn.use_contiguous_conv_indices is True
        assert stage_layer.linear_attn.use_packed_gdn is True
    if build_group:
        create_group.assert_called_once_with([[0, 1, 2, 3], [4, 5, 6, 7]], 0, "hccl", group_name="head_parallel")
    if pcp > 1 and local_gdn:
        assert stage_layer.linear_attn.reverse_pcp_group is expected_reverse
        shard_layer.assert_called_once_with(
            stage_layer.linear_attn, config.parallel_config, head_parallel_group=expected_group
        )
    else:
        shard_layer.assert_not_called()


@pytest.mark.parametrize("failure", [None, "missing_topology", "no_sort_flag", "peer", "wrong_order", "transport"])
def test_reverse_group_uses_actual_pcp_membership(monkeypatch, failure):
    pcp = SimpleNamespace(group_ranks=[[0, 2], [1, 3]], ranks=[1, 3])
    reverse = Mock(ranks=[3, 1])
    init = Mock(return_value=reverse)
    if failure == "missing_topology":
        del pcp.group_ranks
    if failure == "no_sort_flag":
        monkeypatch.setattr(torch.distributed, "new_group", lambda ranks: None)
    if failure == "wrong_order":
        init.side_effect = head_parallel.GroupRankOrderError("order mismatch")
    if failure == "transport":
        init.side_effect = RuntimeError("HCCL initialization failed")
    world = SimpleNamespace(local_rank=1, backend="hccl", cpu_group=object())
    vote = Mock(side_effect=lambda ready, group: ready and failure != "peer")
    monkeypatch.setattr(head_parallel, "get_pcp_group", lambda: pcp)
    monkeypatch.setattr(head_parallel, "get_world_group", lambda: world)
    monkeypatch.setattr(head_parallel, "all_ranks_agree", vote)
    monkeypatch.setattr(head_parallel, "init_model_parallel_group", init)
    if failure == "transport":
        with pytest.raises(RuntimeError, match="HCCL initialization failed"):
            head_parallel.create_reverse_pcp_group()
    else:
        assert head_parallel.create_reverse_pcp_group() is (reverse if failure is None else None)
    vote.assert_called_once_with(failure not in ("missing_topology", "no_sort_flag"), world.cpu_group)
    if failure in ("missing_topology", "no_sort_flag", "peer"):
        init.assert_not_called()
    else:
        init.assert_called_once_with([[2, 0], [3, 1]], 1, "hccl", group_name="gdn_input", use_device_communicator=False)


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("fail_during_sharding", [False, True])
def test_model_init_releases_owned_groups_on_error(monkeypatch, tp, fail_during_sharding):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=1,
            enable_hc_sp=True,
            use_sequence_parallel_moe=False,
        ),
        model_config=SimpleNamespace(
            enforce_eager=True,
            hf_text_config=SimpleNamespace(
                layer_types=["linear_attention"], linear_num_key_heads=8, linear_num_value_heads=8
            ),
        ),
    )
    reverse, combined = Mock(), Mock()
    monkeypatch.setattr(model, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    monkeypatch.setattr(head_parallel, "create_reverse_pcp_group", lambda: reverse)
    monkeypatch.setattr(head_parallel, "create_head_parallel_group", lambda: combined)

    def fail(*args, **kwargs):
        raise ValueError("injected model error")

    def init_layers(self, **kwargs):
        torch.nn.Module.__init__(self)
        self.layers = [SimpleNamespace(linear_attn=SimpleNamespace())]
        self.start_layer, self.end_layer = 0, 1

    monkeypatch.setattr(
        model.AscendQwen4ExpModel.__bases__[0], "__init__", init_layers if fail_during_sharding else fail
    )
    monkeypatch.setattr(gdn, "shard_gdn_heads_over_pcp", fail)
    if fail_during_sharding:
        (reverse if tp == 1 else combined).destroy.side_effect = RuntimeError("cleanup failed")
    with pytest.raises(ValueError, match="injected model error"):
        model.AscendQwen4ExpModel(vllm_config=config)
    assert reverse.destroy.call_count == int(tp == 1)
    assert combined.destroy.call_count == int(tp == 2)


def test_pcp_gather_validates_local_extent_before_collectives(monkeypatch):
    single = SimpleNamespace(world_size=1)
    two = SimpleNamespace(world_size=2)
    gather = Mock()
    monkeypatch.setattr(head_parallel, "all_gather_async", gather)
    data = torch.ones(3, 8)
    assert head_parallel.gather_pcp_head_tail(data, single, single) is data
    for local, reverse in ((data, two), (data[:0], two), (data[:2], single)):
        with pytest.raises(ValueError, match="equal nonempty chunks"):
            head_parallel.gather_pcp_head_tail(local, two, reverse)
    gather.assert_not_called()


@pytest.mark.parametrize(
    ("dp", "pcp", "expected"),
    [(1, 1, ["base"]), (4, 1, ["base"]), (1, 2, ["PCP"]), (2, 2, ["PCP"]), (4, 2, ["PCP"]), (1, 4, ["PCP"])],
)
def test_ple_construction_and_registration(monkeypatch, dp, pcp, expected):
    calls = []
    registry: dict[str, object] = {}
    text = SimpleNamespace(linear_num_key_heads=16, linear_num_value_heads=24)
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=text),
        parallel_config=SimpleNamespace(
            use_ubatching=False,
            data_parallel_size=dp,
            prefill_context_parallel_size=pcp,
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        compilation_config=SimpleNamespace(static_forward_context=registry),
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
